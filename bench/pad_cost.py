"""One-time cost of padding the weight rows, against the TunableOp alternative.

The row-stride map (notes 8) shows that a 16-byte pad on each weight row lifts the
default batch-1 GEMV from ~50% to ~87% of DRAM bandwidth. This script measures what
the pad costs to make, for the Llama-3-8B shapes, one layer at a time:

  repad   W already on the GPU, contiguous: copy it into a new [N, K + pad] buffer
          and free the old one. Peak extra VRAM is one tensor.
  load    W on the host (pageable, as after reading a checkpoint): copy it to the GPU
          into a contiguous tensor, and into the [:, :K] view of a padded buffer.
          The difference is the load-time overhead of padding.
  tune    TunableOp tuning time of the same shapes at batch 1 (fresh process,
          512 MB rotating buffer), for comparison: the alternative to padding.

    python pad_cost.py --pad-elems 8 --json ../results/7900xtx_windows/pad_cost/pad8.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--pad-elems", type=int, default=8)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--no-tune", action="store_true")
ap.add_argument("--model-layers", type=int, default=16, help="layers for the whole-model repad (0 skips)")
ap.add_argument("--json")
ap.add_argument("--tune-child", help=argparse.SUPPRESS)  # "N,K": time one tuned call
a = ap.parse_args()

dev, dt = "cuda", torch.float16
H, I, KV = 4096, 14336, 1024
LAYER = dict(q=(H, H), k=(KV, H), v=(KV, H), o=(H, H), g=(I, H), u=(I, H), d=(H, I))
HEAD = (128256, H)


def sync_ms(t0):
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


if a.tune_child:
    n, k = map(int, a.tune_child.split(","))
    W = torch.randn(n, k, device=dev, dtype=dt) * 0.02
    x = torch.randn(1, k, device=dev, dtype=dt)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = x @ W.T  # first call with TUNING=1 runs the tuner for this shape
    first = sync_ms(t0)
    t0 = time.perf_counter()
    y = x @ W.T
    second = sync_ms(t0)
    print(json.dumps(dict(n=n, k=k, first_ms=first, second_ms=second)))
    sys.stdout.flush()
    os._exit(0)  # Windows ROCm exit hang


def time_repad(shapes, p):
    out = {}
    for name, (n, k) in shapes.items():
        ts, peaks = [], []
        for _ in range(a.reps):
            W = torch.randn(n, k, device=dev, dtype=dt)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            Wp = torch.empty(n, k + p, device=dev, dtype=dt)
            ta = sync_ms(t0)
            t1 = time.perf_counter()
            Wp[:, :k].copy_(W)
            tc = sync_ms(t1)
            del W
            W = Wp[:, :k]
            ts.append((ta + tc, ta, tc))
            peaks.append(torch.cuda.max_memory_allocated() - base)
            assert W.stride(0) == k + p
            del W, Wp
        med = lambda i: sorted(t[i] for t in ts)[len(ts) // 2]
        out[name] = dict(n=n, k=k, ms=med(0), alloc_ms=med(1), copy_ms=med(2),
                         copy_gbs=2 * n * k * 2 / med(2) / 1e6, peak_extra_mb=max(peaks) / 2**20,
                         all_ms=[round(t[0], 3) for t in ts])
    return out


def time_model(layers, p):
    """Whole model on the GPU (layers + lm_head, contiguous), then repad every tensor in turn."""
    ts = [torch.randn(n, k, device=dev, dtype=dt) for _ in range(layers) for n, k in LAYER.values()]
    ts.append(torch.randn(*HEAD, device=dev, dtype=dt))
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for i, W in enumerate(ts):
        n, k = W.shape
        Wp = torch.empty(n, k + p, device=dev, dtype=dt)
        Wp[:, :k].copy_(W)
        ts[i] = Wp[:, :k]
        del W, Wp
    ms = sync_ms(t0)
    gb = sum(t.numel() for t in ts) * 2 / 1e9
    return dict(layers=layers, weight_gb=gb, ms=ms, peak_extra_mb=(torch.cuda.max_memory_allocated() - base) / 2**20)


def time_load(shapes, p):
    out = {}
    for name, (n, k) in shapes.items():
        Wh = torch.randn(n, k, dtype=dt)
        plain, padded = [], []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            Wd = Wh.to(dev)
            plain.append(sync_ms(t0))
            del Wd
            t0 = time.perf_counter()
            Wp = torch.empty(n, k + p, device=dev, dtype=dt)
            Wp[:, :k].copy_(Wh)
            padded.append(sync_ms(t0))
            assert torch.equal(Wp[:1, :k].cpu(), Wh[:1])
            del Wp
        out[name] = dict(n=n, k=k, plain_ms=sorted(plain)[len(plain) // 2], padded_ms=sorted(padded)[len(padded) // 2])
    return out


def tune(shapes):
    env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED="1", PYTORCH_TUNABLEOP_TUNING="1",
               PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE="512",
               PYTORCH_TUNABLEOP_FILENAME=os.path.join(os.environ.get("TEMP", "."), "pad_cost_tune.csv"))
    out = {}
    for name, (n, k) in shapes.items():
        for f in (env["PYTORCH_TUNABLEOP_FILENAME"], env["PYTORCH_TUNABLEOP_FILENAME"].replace(".csv", "0.csv")):
            if os.path.exists(f):
                os.remove(f)  # a left-over CSV would replay instead of tune
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, __file__, "--tune-child", f"{n},{k}"], env=env,
                           capture_output=True, text=True, timeout=1800)
        wall = time.perf_counter() - t0
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        out[name] = dict(json.loads(line[-1]), process_s=wall) if line else dict(n=n, k=k, error=r.stdout[-500:] + r.stderr[-500:])
    return out


torch.cuda.init()
p = a.pad_elems
shapes = dict(LAYER, head=HEAD)
res = dict(device=torch.cuda.get_device_name(), arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0],
           torch=torch.__version__, pad_elems=p, reps=a.reps)
res["repad"] = time_repad(shapes, p)
res["load"] = time_load(shapes, p)
torch.cuda.empty_cache()
if a.model_layers:
    res["model"] = time_model(a.model_layers, p)
if not a.no_tune:
    uniq = {f"{n}x{k}": (n, k) for n, k in dict.fromkeys(shapes.values())}
    res["tune"] = tune(uniq)

lay = [v for kk, v in res["repad"].items() if kk != "head"]
res["summary"] = dict(
    repad_ms_per_layer=sum(v["ms"] for v in lay),
    repad_copy_ms_per_layer=sum(v["copy_ms"] for v in lay),
    repad_alloc_ms_per_layer=sum(v["alloc_ms"] for v in lay),
    repad_first_ms_per_layer=sum(v["all_ms"][0] for v in lay),
    repad_ms_head=res["repad"]["head"]["ms"],
    repad_peak_extra_mb=max(v["peak_extra_mb"] for v in res["repad"].values()),
    load_extra_ms_per_layer=sum(v["padded_ms"] - v["plain_ms"] for kk, v in res["load"].items() if kk != "head"),
    load_plain_ms_per_layer=sum(v["plain_ms"] for kk, v in res["load"].items() if kk != "head"),
    pad_mib_per_layer=sum(n * p * 2 for n, k in LAYER.values()) / 2**20,
    pad_mib_head=HEAD[0] * p * 2 / 2**20,
)
if "tune" in res:
    res["summary"]["tune_s_total"] = sum(v.get("first_ms", 0) for v in res["tune"].values()) / 1e3
print(json.dumps(res["summary"], indent=1))
if a.json:
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1)
sys.stdout.flush()
os._exit(0)  # Windows ROCm exit hang
