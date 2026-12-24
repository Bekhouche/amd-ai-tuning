"""Which GPU kernel does torch.matmul run for one GEMV/GEMM shape, on any OS?

The torch profiler on the Windows ROCm build reports only aten ops, but the HIP runtime
log names every kernel it launches (AMD_LOG_LEVEL=3, a "kernel : <name>" line per
launch). This script re-runs itself with that log level, calls x @ W.T a few times
between two markers, and prints the kernels launched in between.

    python hip_kernel_log.py --n 14336 --k 4096 --pad-elems 0 [--batch 1] [--json out.json]

TunableOp settings (PYTORCH_TUNABLEOP_*) pass through the environment, so a saved CSV
can be replayed with PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--pad-elems", type=int, default=0, help="row stride K + pad, as in gemv_bandwidth.py")
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
ap.add_argument("--calls", type=int, default=3)
ap.add_argument("--json")
ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
MARK0, MARK1 = "=== hip_kernel_log start", "=== hip_kernel_log end"

if a.child:
    import torch
    dt = getattr(torch, a.dtype)
    W = (torch.randn(a.n, a.k + a.pad_elems, device="cuda", dtype=dt) * 0.02)[:, :a.k]
    x = torch.randn(a.batch, a.k, device="cuda", dtype=dt)
    torch.matmul(x, W.t()); torch.cuda.synchronize()  # first call: library load, TunableOp lookup
    print(MARK0, file=sys.stderr, flush=True)  # same stream as the HIP log, so the order holds
    for _ in range(a.calls):
        torch.matmul(x, W.t())
    torch.cuda.synchronize()
    print(MARK1, file=sys.stderr, flush=True)
    os._exit(0)  # shortcut: skips interpreter teardown, which hangs on some ROCm Windows exits

env = dict(os.environ, AMD_LOG_LEVEL="3")
cmd = [sys.executable, os.path.abspath(__file__), "--child"] + [v for v in sys.argv[1:] if v != "--child"]
p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=600)
log = p.stdout
if MARK0 not in log or MARK1 not in log:
    sys.exit(f"child run failed (rc {p.returncode}):\n{log[-2000:]}")
inside = log.split(MARK0, 1)[1].split(MARK1, 1)[0]
names = collections.Counter(re.findall(r"kernel : (\S+)", inside))
names.pop("__amd_rocclr_fillBufferAligned", None)  # runtime buffer fill, not the GEMM
for name, c in names.most_common():
    print(f"{c:3d}  {name}")
if a.json:
    with open(a.json, "w") as f:
        json.dump({"n": a.n, "k": a.k, "pad_elems": a.pad_elems, "batch": a.batch, "dtype": a.dtype,
                   "tunableop": {k: v for k, v in os.environ.items() if k.startswith("PYTORCH_TUNABLEOP")},
                   "kernels": dict(names)}, f, indent=2)
