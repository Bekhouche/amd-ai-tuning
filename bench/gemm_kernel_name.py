"""Print the GPU kernel(s) that torch.matmul runs for given shapes, with their times.

    python gemm_kernel_name.py --dtype fp32 --shapes 4096,4096,4096 8192,8192,8192 \
        [--blas default|rocblas|hipblaslt] [--tunableop]

Uses torch.profiler (CUDA activity = HIP on ROCm). With --tunableop the existing CSV is
reused and tuning is turned off, so no retuning happens.
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--dtype", default="fp32", choices=["fp16", "bf16", "fp32"])
ap.add_argument("--shapes", nargs="+", required=True, metavar="M,N,K")
ap.add_argument("--blas", choices=["default", "rocblas", "hipblaslt"], default="default")
ap.add_argument("--tunableop", action="store_true")
ap.add_argument("--csv", help="TunableOp results file to reuse (needs --tunableop)")
ap.add_argument("--iters", type=int, default=3)
a = ap.parse_args()

if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_TUNING"] = "0"
    if a.csv:
        os.environ["PYTORCH_TUNABLEOP_FILENAME"] = a.csv

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

if a.blas != "default":
    torch.backends.cuda.preferred_blas_library({"rocblas": "cublas", "hipblaslt": "cublaslt"}[a.blas])
dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
torch.cuda.set_device(a.device)

print(f"dtype {a.dtype}, blas {a.blas} (torch reports {torch.backends.cuda.preferred_blas_library()}), "
      f"tunableop {'on, tuning off' if a.tunableop else 'off'}")
for sh in a.shapes:
    m, n, k = (int(v) for v in sh.split(","))
    x = torch.randn(m, k, device="cuda", dtype=dt) * 0.1
    w = torch.randn(k, n, device="cuda", dtype=dt) * 0.1
    for _ in range(3):
        torch.matmul(x, w)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(a.iters):
            torch.matmul(x, w)
        torch.cuda.synchronize()
    print(f"\n== {m} x {n} x {k}")
    for e in prof.key_averages():
        if e.device_time_total > 0:
            print(f"  {e.device_time / 1000:10.3f} ms avg  x{e.count}  {e.key}")
