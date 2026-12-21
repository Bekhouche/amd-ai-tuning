"""Why is one FP16 LLM shape slow? Time the MLP shapes in the layouts real models use,
and name the GPU kernel each call runs.

gemm_sweep.py times x @ w with w stored K x N. nn.Linear stores its weight N x K and
computes x @ W.T, which is a different GEMM layout for the BLAS library.

    python layout_check.py [--tunableop] --json ../results/layout_<card>_<os>[_tunableop].json
"""
import argparse
import json
import os
import platform

ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--tunableop", action="store_true")
a = ap.parse_args()
if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ.setdefault("PYTORCH_TUNABLEOP_FILENAME", "tunableop_results_dev0.csv")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

SHAPES = [(4096, 4096, 11008), (4096, 11008, 4096), (4096, 4096, 4096)]  # M, N, K
DT = {"fp16": torch.float16, "bf16": torch.bfloat16}


def timed(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    for _ in range(a.reps):
        e0.record(); fn(); e1.record(); e1.synchronize()
        t.append(e0.elapsed_time(e1))
    return sorted(t)[len(t) // 2]


def kernel_name(fn):
    """Name of the longest GPU kernel in one call, or '?' if the profiler gives none."""
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(); torch.cuda.synchronize()
        ev = [e for e in prof.key_averages() if e.device_time_total > 0]
        return max(ev, key=lambda e: e.device_time_total).key if ev else "?"
    except Exception as e:  # noqa: BLE001
        return f"? ({type(e).__name__})"


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name} ({p.gcnArchName}), torch {torch.__version__}, TunableOp {'on' if a.tunableop else 'off'}\n")
    rows = []
    for dname, dt in DT.items():
        for m, n, k in SHAPES:
            x = torch.randn(m, k, device="cuda", dtype=dt) * 0.1
            w_kn = torch.randn(k, n, device="cuda", dtype=dt) * 0.1   # as in gemm_sweep.py
            w_nk = w_kn.t().contiguous()                               # as stored by nn.Linear
            cases = {"x @ w (w: KxN)": lambda: torch.matmul(x, w_kn),
                     "F.linear (W: NxK)": lambda: F.linear(x, w_nk)}
            for label, fn in cases.items():
                ms = timed(fn)
                tf = 2.0 * m * n * k / (ms * 1e-3) / 1e12
                kern = kernel_name(fn)
                print(f"{dname} {m}x{n}x{k} {label:18s} {ms:7.3f} ms {tf:7.1f} TFLOPS  {kern[:90]}")
                rows.append({"dtype": dname, "m": m, "n": n, "k": k, "case": label,
                             "ms": ms, "tflops": tf, "kernel": kern})
    if a.json:
        meta = {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__,
                "hip": torch.version.hip, "os": platform.platform(), "tunableop": a.tunableop}
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
