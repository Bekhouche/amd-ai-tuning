"""Isolate the FP16 slowdown: hold the matmul fixed, vary ONLY the weight layout.

Requested by William_Anthony on the devcommunity thread. layout_check.py compared
torch.matmul against F.linear, which changes the call AND the layout at once. Here the
call is always torch.matmul(x, .) and the only difference is how the right operand is
stored in memory:

  W is one [N, K] contiguous weight (the layout nn.Linear keeps).
    A  x @ W.T            right operand is W.t(): a KxN *view* with NxK strides (what F.linear does)
    B  x @ w_packed       w_packed = W.t().contiguous(): the SAME values, now KxN contiguous
    ref F.linear(x, W)    sanity reference, should match A

Same input and weight values across A/B/ref (checked numerically). TunableOp forced OFF.
Warm up 5, median of --reps, GPU-event timing. Prints the GPU kernel of each call so a
layout-sensitive kernel choice (e.g. LDSB0 vs LDSB1) is visible.

    python layout_isolation.py --json ../results/layout_isolation_<card>_<os>.json
"""
import argparse, json, os, platform

ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--reps", type=int, default=50)
a = ap.parse_args()
os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"  # William's condition: TunableOp off

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

SHAPES = [(4096, 4096, 11008),   # the slow MLP shape from the original post
          (4096, 11008, 4096),   # its partner
          (4096, 4096, 4096)]    # square control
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
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(); torch.cuda.synchronize()
        ev = [e for e in prof.key_averages() if e.device_time_total > 0]
        return max(ev, key=lambda e: e.device_time_total).key if ev else "?"
    except Exception as e:  # noqa: BLE001
        return f"? ({type(e).__name__})"


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name} ({p.gcnArchName}), torch {torch.__version__}, hip {torch.version.hip}, "
          f"TunableOp off, reps {a.reps}\n")
    rows = []
    for dname, dt in DT.items():
        for m, n, k in SHAPES:
            x = (torch.randn(m, k, device="cuda", dtype=dt) * 0.1)
            W = (torch.randn(n, k, device="cuda", dtype=dt) * 0.1)   # [N, K] contiguous (nn.Linear layout)
            wt = W.t()                                               # KxN view, NxK strides
            w_packed = W.t().contiguous()                           # KxN contiguous, same values
            cases = {
                "A x @ W.T (view)":     lambda: torch.matmul(x, wt),
                "B x @ w_packed (KxN)": lambda: torch.matmul(x, w_packed),
                "ref F.linear(x,W)":    lambda: F.linear(x, W),
            }
            # same math? compare to the reference once
            ref = F.linear(x, W)
            for label, fn in cases.items():
                maxdiff = float((fn() - ref).abs().max())
                ms = timed(fn)
                tf = 2.0 * m * n * k / (ms * 1e-3) / 1e12
                kern = kernel_name(fn)
                print(f"{dname} {m}x{n}x{k} {label:22s} {ms:8.3f} ms {tf:8.1f} TFLOPS "
                      f"maxdiff {maxdiff:.1e}  {kern[:80]}")
                rows.append({"dtype": dname, "m": m, "n": n, "k": k, "case": label,
                             "ms": ms, "tflops": tf, "maxdiff": maxdiff, "kernel": kern})
            print()
    if a.json:
        meta = {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__,
                "hip": torch.version.hip, "os": platform.platform(),
                "tunableop": False, "reps": a.reps}
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)
        print("wrote", a.json)


if __name__ == "__main__":
    main()
