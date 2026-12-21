"""Is an FP32 GEMM really FP32? Compare torch.matmul against an FP64 reference.

The inputs are rounded to the tested dtype first and the FP64 reference uses those
rounded inputs, so the error measures only the GEMM itself. Plain FP32 should give a
relative error around 1e-7 to 1e-6; TF32-style math gives about 1e-4 to 1e-3.

    python fp32_accuracy.py --json ../results/fp32acc_<card>_<os>.json
"""
import argparse
import json
import platform

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()

SHAPES = [(4096, 4096, 4096), (4096, 4096, 11008), (8192, 8192, 2048)]
# (label, dtype, allow_tf32)
MODES = [("fp32", torch.float32, False), ("fp32 allow_tf32", torch.float32, True),
         ("bf16", torch.bfloat16, False), ("fp16", torch.float16, False)]


def timed(x, w):
    for _ in range(5):
        torch.matmul(x, w)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    for _ in range(a.reps):
        e0.record(); torch.matmul(x, w); e1.record(); e1.synchronize()
        t.append(e0.elapsed_time(e1))
    return sorted(t)[len(t) // 2]


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name} ({p.gcnArchName}), torch {torch.__version__}, HIP {torch.version.hip}")
    print(f"default: allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
          f"precision={torch.get_float32_matmul_precision()}\n")
    print(f"{'mode':16s}{'M':>6s}{'N':>7s}{'K':>7s}{'rel. error':>12s}{'ms':>9s}{'TFLOPS':>8s}")
    rows = []
    g = torch.Generator(device="cuda").manual_seed(0)
    for m, n, k in SHAPES:
        x32 = torch.randn(m, k, device="cuda", generator=g)
        w32 = torch.randn(k, n, device="cuda", generator=g)
        for label, dt, tf32 in MODES:
            x, w = x32.to(dt), w32.to(dt)
            ref = x.double() @ w.double()
            torch.backends.cuda.matmul.allow_tf32 = tf32
            out = torch.matmul(x, w)
            err = ((out.double() - ref).norm() / ref.norm()).item()
            ms = timed(x, w)
            torch.backends.cuda.matmul.allow_tf32 = False
            tflops = 2.0 * m * n * k / (ms * 1e-3) / 1e12
            print(f"{label:16s}{m:6d}{n:7d}{k:7d}{err:12.2e}{ms:9.3f}{tflops:8.1f}")
            rows.append({"mode": label, "m": m, "n": n, "k": k, "rel_error": err, "ms": ms, "tflops": tflops})
            del ref, out
        torch.cuda.empty_cache()
    if a.json:
        meta = {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__,
                "hip": torch.version.hip, "os": platform.platform()}
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
