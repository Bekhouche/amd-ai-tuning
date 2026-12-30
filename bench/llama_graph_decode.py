"""Batch-1 decode of a Llama-3-8B-shaped model in plain torch, eager against HIP graph replay.

llama_decode.py (HF generate, eager) gave 27.3 tok/s with and without TunableOp, although
TunableOp lifts the batch-1 GEMV from 30-50% to 85-92% of DRAM bandwidth (gemv_bandwidth.py).
This script asks whether host launch overhead hides that gain. It runs the same layer shapes
(F.linear on [N, K] weights, as nn.Linear does), with a preallocated KV cache and static shapes,
so one decode step can be captured once into a graph and replayed.

    python llama_graph_decode.py --json ../results/<card>_<os>/llama8b_graph_<card>_<os>.json [--tunableop]

Weights are random FP16 built on the GPU; speed does not depend on their values.
With --tunableop, tuning happens in the eager warm-up, before capture (it cannot tune inside a capture).
"""
import argparse
import json
import os
import platform
import statistics
import time

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=32)
ap.add_argument("--ctx", type=int, default=256, help="KV cache length; the step attends over all of it, masked")
ap.add_argument("--steps", type=int, default=128, help="decode steps per timed rep")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--tunableop", action="store_true")
ap.add_argument("--tunableop-file", default="tunableop_llama8b_graph.csv")
ap.add_argument("--pad-elems", type=int, default=0,
                help="pad each weight row stride by this many elements (vLLM does 64 on gfx11 to stop cache aliasing)")
ap.add_argument("--json")
ap.add_argument("--marks", help="append unix times of the timed eager and graph phases, to line up with smi_sample.py")
a = ap.parse_args()

if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_FILENAME"] = a.tunableop_file

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

H, I, NH, NKV, V = 4096, 14336, 32, 8, 128256
HD = H // NH
dev, dt = "cuda", torch.float16


def w(n, k):
    return (torch.randn(n, k + a.pad_elems, device=dev, dtype=dt) * 0.02)[:, :k]


class Model:
    def __init__(self):
        torch.manual_seed(0)
        self.emb = w(V, H)
        self.layers = [dict(q=w(H, H), k=w(NKV * HD, H), v=w(NKV * HD, H), o=w(H, H),
                            g=w(I, H), u=w(I, H), d=w(H, I),
                            n1=torch.ones(H, device=dev, dtype=dt), n2=torch.ones(H, device=dev, dtype=dt))
                       for _ in range(a.layers)]
        self.norm = torch.ones(H, device=dev, dtype=dt)
        self.head = w(V, H)
        self.kc = [torch.zeros(1, NKV, a.ctx, HD, device=dev, dtype=dt) for _ in range(a.layers)]
        self.vc = [torch.zeros(1, NKV, a.ctx, HD, device=dev, dtype=dt) for _ in range(a.layers)]
        inv = 1.0 / (500000.0 ** (torch.arange(0, HD, 2, device=dev).float() / HD))
        f = torch.outer(torch.arange(a.ctx, device=dev).float(), inv)
        self.cos, self.sin = f.cos().to(dt), f.sin().to(dt)
        self.ar = torch.arange(a.ctx, device=dev)
        # static inputs, updated in place between steps
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)

    def nbytes(self):
        n = H + self.head.numel() + self.norm.numel()  # only one embedding row is read per token
        for L in self.layers:
            n += sum(t.numel() for t in L.values())
        return n * 2

    @staticmethod
    def rms(x, g):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * g

    def rope(self, x):  # x: [1, h, 1, HD]
        c = self.cos.index_select(0, self.pos)[None, None]
        s = self.sin.index_select(0, self.pos)[None, None]
        x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def step(self):
        x = self.emb.index_select(0, self.tok)  # [1, H]
        mask = (self.ar <= self.pos).view(1, 1, 1, a.ctx)
        for L, kc, vc in zip(self.layers, self.kc, self.vc):
            h = self.rms(x, L["n1"])
            q = F.linear(h, L["q"]).view(1, NH, 1, HD)
            k = F.linear(h, L["k"]).view(1, NKV, 1, HD)
            v = F.linear(h, L["v"]).view(1, NKV, 1, HD)
            q, k = self.rope(q), self.rope(k)
            kc.index_copy_(2, self.pos, k)
            vc.index_copy_(2, self.pos, v)
            att = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, enable_gqa=True)
            x = x + F.linear(att.reshape(1, H), L["o"])
            h = self.rms(x, L["n2"])
            x = x + F.linear(F.silu(F.linear(h, L["g"])) * F.linear(h, L["u"]), L["d"])
        return F.linear(self.rms(x, self.norm), self.head)  # [1, V] logits


def run(m, fn, steps):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(steps):
        m.pos.fill_(i % a.ctx)
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / steps


def main():
    m = Model()
    p = torch.cuda.get_device_properties(0)
    gb = m.nbytes() / 1e9
    print(f"device: {p.name} ({p.gcnArchName}), torch {torch.__version__}; "
          f"{a.layers} layers, {gb:.2f} GB of weights read per token; TunableOp {'on' if a.tunableop else 'off'}")

    with torch.inference_mode():
        for _ in range(3):  # warm-up, and TunableOp tuning if enabled
            run(m, m.step, 16)
        t_e0 = time.time()
        eager = [run(m, m.step, a.steps) for _ in range(a.reps)]
        t_e1 = time.time()

        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            m.step()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            out = m.step()
        ref = m.step()
        # same inputs (pos unchanged), so the replay must match eager
        g.replay()
        torch.cuda.synchronize()
        diff = (out.float() - ref.float()).abs().max().item()
        run(m, g.replay, 16)
        t_g0 = time.time()
        graph = [run(m, g.replay, a.steps) for _ in range(a.reps)]
        t_g1 = time.time()
    if a.marks:
        with open(a.marks, "a") as f:
            f.write(f"eager {t_e0:.3f} {t_e1:.3f}\ngraph {t_g0:.3f} {t_g1:.3f}\n")

    res = {}
    for name, ts in (("eager", eager), ("graph", graph)):
        ms = statistics.median(ts) * 1e3
        res[name] = dict(ms_per_token=ms, tok_s=1e3 / ms, gb_s=gb / (ms / 1e3), reps_ms=[t * 1e3 for t in ts])
        print(f"{name:5s}: {ms:6.2f} ms/token, {1e3 / ms:5.1f} tok/s, {gb / (ms / 1e3):5.0f} GB/s of weights")
    print(f"graph vs eager max |logit diff| on the same step: {diff:.3g}")
    print(f"graph speed-up: {res['eager']['ms_per_token'] / res['graph']['ms_per_token']:.2f}x")

    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(device=p.name, arch=p.gcnArchName, torch=torch.__version__, os=platform.platform(),
                           layers=a.layers, ctx=a.ctx, pad_elems=a.pad_elems, steps=a.steps, reps=a.reps, tunableop=a.tunableop,
                           weight_gb=gb, logit_diff=diff, **res), f, indent=1)


if __name__ == "__main__":
    main()
    os._exit(0)  # shortcut: skips interpreter teardown, which hangs on some ROCm Windows exits
