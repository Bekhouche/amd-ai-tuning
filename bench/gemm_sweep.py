"""GEMM throughput through torch.matmul (hipBLASLt / rocBLAS underneath) on an AMD GPU.

Compare the output against the WMMA/MFMA peak from wmma_peak.py to see how much
of the matrix-unit rate real GEMMs reach.

    python gemm_sweep.py --json ../results/gemm_<card>_<os>.json [--tunableop] [--peak 122]

--tunableop enables PyTorch TunableOp (it must be set before torch is imported,
which this script does). Run once without and once with it, to separate files.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--dtypes", nargs="+", default=["fp16", "bf16", "fp32"])
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--peak", type=float, help="measured matrix peak in TFLOPS, for the %% column")
ap.add_argument("--tunableop", action="store_true")
ap.add_argument("--blas", choices=["default", "rocblas", "hipblaslt"], default="default",
                help="force the BLAS library via torch.backends.cuda.preferred_blas_library "
                     "(rocblas = 'cublas', hipblaslt = 'cublaslt' on ROCm); default keeps torch's choice")
ap.add_argument("--shapes", nargs="+", metavar="M,N,K",
                help="override the shape list, e.g. --shapes 4096,4096,4096 8192,8192,8192")
a = ap.parse_args()

if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ.setdefault("PYTORCH_TUNABLEOP_FILENAME", f"tunableop_results_dev{a.device}.csv")

import torch  # noqa: E402

BLAS = {"rocblas": "cublas", "hipblaslt": "cublaslt"}
if a.blas != "default":
    torch.backends.cuda.preferred_blas_library(BLAS[a.blas])

DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

# Square sizes, then shapes typical of LLM layers (M = tokens, N x K = weight).
SHAPES = [(n, n, n) for n in (1024, 2048, 4096, 8192)] + [
    (4096, 4096, 11008), (4096, 11008, 4096),  # 7B-class MLP, prefill of 4096 tokens
    (2048, 8192, 8192), (8192, 8192, 2048),
    (16, 4096, 4096), (1, 4096, 4096),         # decode-like, memory bound
]


if a.shapes:
    SHAPES = [tuple(int(v) for v in s.split(",")) for s in a.shapes]


def smi(args):
    """Raw amd-smi output, or None. Stored as-is; its JSON layout differs across versions."""
    exe = shutil.which("amd-smi")
    if not exe:
        return None
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def bench(m, n, k, dt):
    x = torch.randn(m, k, device="cuda", dtype=dt) * 0.1
    w = torch.randn(k, n, device="cuda", dtype=dt) * 0.1
    for _ in range(5):
        torch.matmul(x, w)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(a.reps):
        e0.record(); torch.matmul(x, w); e1.record(); e1.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    med = times[len(times) // 2]
    return 2.0 * m * n * k / (med * 1e-3) / 1e12, med


def main():
    torch.cuda.set_device(a.device)
    p = torch.cuda.get_device_properties(a.device)
    print(f"device {a.device}: {p.name} ({p.gcnArchName}), torch {torch.__version__}, HIP {torch.version.hip}")
    print(f"TunableOp: {'on' if a.tunableop else 'off'}, BLAS: {a.blas} (torch reports {torch.backends.cuda.preferred_blas_library()})\n")
    meta = {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__, "hip": torch.version.hip,
            "os": platform.platform(), "python": sys.version.split()[0], "tunableop": a.tunableop, "blas": a.blas,
            "smi_before": smi(["metric", "-g", str(a.device)])}
    rows = []
    print(f"{'dtype':6s}{'M':>7s}{'N':>7s}{'K':>7s}{'ms':>10s}{'TFLOPS':>9s}" + ("   % of peak" if a.peak else ""))
    for dname in a.dtypes:
        for m, n, k in SHAPES:
            tf, ms = bench(m, n, k, DT[dname])
            pct = f"{100 * tf / a.peak:11.1f}" if a.peak and dname != "fp32" else ""
            print(f"{dname:6s}{m:7d}{n:7d}{k:7d}{ms:10.3f}{tf:9.1f}{pct}")
            rows.append({"dtype": dname, "m": m, "n": n, "k": k, "ms": ms, "tflops": tf})
    meta["smi_after"] = smi(["metric", "-g", str(a.device)])
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
