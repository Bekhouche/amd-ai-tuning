"""Run the largest FP16 GEMM in a loop for a fixed time, for clock/power sampling.

    python gemm_loop.py --device 0 --seconds 30

Run amd-smi in another shell (see smi_sample.sh); this script only keeps the GPU busy
and prints the achieved TFLOPS per second.
"""
import argparse
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--n", type=int, default=8192)
a = ap.parse_args()

torch.cuda.set_device(a.device)
x = torch.randn(a.n, a.n, device="cuda", dtype=torch.float16) * 0.1
w = torch.randn(a.n, a.n, device="cuda", dtype=torch.float16) * 0.1
for _ in range(5):
    torch.matmul(x, w)
torch.cuda.synchronize()
flop = 2 * a.n ** 3
t_end = time.time() + a.seconds
while time.time() < t_end:
    t0, n = time.time(), 0
    while time.time() - t0 < 1.0:
        for _ in range(5):
            torch.matmul(x, w)
        torch.cuda.synchronize()  # keep the host from queueing far ahead of the GPU
        n += 5
    torch.cuda.synchronize()
    print(f"{n * flop / (time.time() - t0) / 1e12:.1f} TFLOPS", flush=True)
