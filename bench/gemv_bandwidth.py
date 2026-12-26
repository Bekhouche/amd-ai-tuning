"""Batch-1 FP16 GEMV bandwidth: how close does LLM decode get to peak memory bandwidth?

At batch 1 a linear layer is y = W x with W [N, K]: every weight byte is read once
per token and used for 2 FLOPs, so the right unit is GB/s, not TFLOPS. Two modes:

  hot       the same W every call. If W fits in the Infinity Cache (96 MB on the
            RX 7900 XTX) this measures the cache, not GDDR6.
  rotating  a pool of distinct W copies, at least --pool-mb in total, used in turn,
            so each call reads W from DRAM, as in real decode across layers.

Backends: torch.matmul (whatever BLAS torch picks; on Windows the choice cannot be
forced, preferred_blas_library is ignored there), a hand-written HIP kernel
(gemv_gfx11.hip, launched through the HIP module API) and, with --vllm-dll, vLLM's
wvSplitK skinny GEMM (vllm_skinny/, batch 1 to 5, the tile vLLM picks on gfx11).

Timing: wall clock, not HIP events. On Windows, events around single short kernels
gave negative and 1 us readings. Two numbers per case:
  graph  the calls are captured in a HIP graph and replayed, so CPU launch cost is
         removed: this is the kernel's own bandwidth.
  eager  the same calls launched one by one from Python: what a plain decode loop sees.
A device-to-device copy gives the practical DRAM ceiling.

    python gemv_bandwidth.py --hsaco build/<host>/gemv_gfx1100.hsaco --peak-gbs 960 \
        --json ../results/gemv_<card>_<os>.json
"""
import argparse
import ctypes as C
import json
import math
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--hsaco", help="code object from gemv_gfx11.hip; omit to skip the HIP kernel")
ap.add_argument("--peak-gbs", type=float, default=960.0, help="spec DRAM bandwidth, for the %% column")
ap.add_argument("--pool-mb", type=int, default=2048, help="rotating pool size, well above the last-level cache")
ap.add_argument("--seconds", type=float, default=0.3, help="target wall time per measurement")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--shapes", nargs="+", metavar="N,K")
ap.add_argument("--pad-elems", type=int, default=0,
                help="pad each weight row stride by this many elements (vLLM pads gfx11 rows by 64 FP16 when K*2 %% 2048 == 0, to stop cache aliasing); the torch path and the HIP kernel then read a strided [N, K] view; must be a multiple of 8")
ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="torch path only; the HIP kernels are FP16")
ap.add_argument("--hip-kernel", default="gemv_f16", choices=["gemv_f16", "gemv_f16_rowthread", "gemv_f16_batch", "gemv_f16_batch_lds", "gemv_f16_batch_wmma"], help="gemv_f16: one wave per row; gemv_f16_rowthread: one thread per row, K split --splits ways (stride probe); gemv_f16_batch: batch 1, 2, 4, 8 or 16, --rows-per-wave rows per wave; gemv_f16_batch_lds: the same with x staged in LDS, K a multiple of 1024; gemv_f16_batch_wmma: WMMA tiles of 16 rows, K a multiple of 1024")
ap.add_argument("--rows-per-wave", type=int, default=1, choices=[1, 2, 4], help="gemv_f16_batch: rows of W per wave")
ap.add_argument("--splits", type=int, default=8, help="K splits for gemv_f16_rowthread")
ap.add_argument("--batch", type=int, default=1, help="rows of x (M); gemv_f16 and gemv_f16_rowthread need 1, gemv_f16_batch takes 1, 2, 4, 8 or 16")
ap.add_argument("--modes", nargs="+", default=["hot", "rotating"], choices=["hot", "rotating"])
ap.add_argument("--vllm-dll", help="vllm_skinny.dll from vllm_skinny/build.bat; adds vLLM's wvSplitK as a backend (FP16, --batch 1 to 5)")
ap.add_argument("--json")
a = ap.parse_args()

# Llama-3-8B decode layers (N = out, K = in: qkv, o, gate/up, down, gate+up fused, lm_head)
# plus a K=4096 ladder across the 96 MB cache.
SHAPES = [(1024, 4096), (4096, 4096), (6144, 4096), (14336, 4096), (4096, 14336),
          (28672, 4096), (65536, 4096), (128256, 4096)]
if a.shapes:
    SHAPES = [tuple(int(v) for v in s.split(",")) for s in a.shapes]


def load_hip():
    for n in (["amdhip64_7.dll", "amdhip64_6.dll"] if os.name == "nt" else ["libamdhip64.so"]):
        try:
            return C.CDLL(n)
        except OSError:
            continue
    sys.exit("could not load the HIP runtime")


def hip_kernel(path):
    hip = load_hip()
    mod, fn = C.c_void_p(), C.c_void_p()
    name = {"gemv_f16_batch": f"gemv_f16_m{a.batch}_r{a.rows_per_wave}", "gemv_f16_batch_lds": f"gemv_f16_m{a.batch}_lds", "gemv_f16_batch_wmma": f"gemv_f16_m{a.batch}_wmma"}.get(a.hip_kernel, a.hip_kernel)
    for err, what in ((hip.hipModuleLoad(C.byref(mod), os.path.abspath(path).encode()), "hipModuleLoad"),
                      (hip.hipModuleGetFunction(C.byref(fn), mod, name.encode()), "get " + name)):
        if err:
            sys.exit(f"{what} failed with HIP error {err}")

    def run(W, x, y):
        n, k = W.shape
        pw, px, py = C.c_void_p(W.data_ptr()), C.c_void_p(x.data_ptr()), C.c_void_p(y.data_ptr())
        assert W.stride(1) == 1 and W.stride(0) % 8 == 0, "HIP kernel needs unit column stride and a row stride multiple of 8"
        assert x.is_contiguous(), "HIP kernel needs a contiguous x [M, K]"
        cn, ck8, cld8 = C.c_int(n), C.c_int(k // 8), C.c_int(W.stride(0) // 8)
        args = (C.c_void_p * 6)(*(C.addressof(v) for v in (pw, px, py, cn, ck8, cld8)))
        # Current stream at call time, so graph capture on a side stream records the launch.
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        if a.hip_kernel == "gemv_f16":
            err = hip.hipModuleLaunchKernel(fn, (n + 7) // 8, 1, 1, 256, 1, 1, 0, stream, args, None)
        elif a.hip_kernel == "gemv_f16_batch":  # 8 waves per block, rows_per_wave rows per wave
            rpb = 8 * a.rows_per_wave
            err = hip.hipModuleLaunchKernel(fn, (n + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, stream, args, None)
        elif a.hip_kernel == "gemv_f16_batch_lds":  # one wave per row, K walked in 1024-element chunks
            assert k % 1024 == 0, "gemv_f16_batch_lds needs K a multiple of 1024"
            err = hip.hipModuleLaunchKernel(fn, (n + 7) // 8, 1, 1, 256, 1, 1, 0, stream, args, None)
        elif a.hip_kernel == "gemv_f16_batch_wmma":  # 16 rows per block, K split over its 8 waves
            assert k % 1024 == 0, "gemv_f16_batch_wmma needs K a multiple of 1024"
            err = hip.hipModuleLaunchKernel(fn, (n + 15) // 16, 1, 1, 256, 1, 1, 0, stream, args, None)
        else:  # y is the FP32 partial buffer [splits, N]
            err = hip.hipModuleLaunchKernel(fn, (n + 255) // 256, a.splits, 1, 256, 1, 1, 0, stream, args, None)
        if err:
            sys.exit(f"launch failed with HIP error {err}")
    return run


def vllm_kernel(path, cu):
    """vLLM's wvSplitK, launched through the C entry point in vllm_skinny/wvsplitk_launch.hip."""
    lib = C.CDLL(os.path.abspath(path))  # imports amdhip64_7.dll by name, so it shares torch's HIP runtime
    f = lib.vllm_wvsplitk_f16
    f.argtypes = [C.c_void_p] * 3 + [C.c_int] * 5 + [C.c_void_p, C.POINTER(C.c_int)]
    choice = C.c_int(-1)

    def run(W, x, y):
        n, k = W.shape
        assert W.stride(1) == 1 and x.is_contiguous()
        err = f(W.data_ptr(), x.data_ptr(), y.data_ptr(), n, k, W.stride(0), x.shape[0], cu,
                torch.cuda.current_stream().cuda_stream, C.byref(choice))
        if err:
            sys.exit(f"vllm_wvsplitk_f16 failed with error {err}")
    run.choice = choice  # YTILE * 100 + UNRL * 10 + variant (0 sml_, 1 hf_, 2 big_)
    return run


def wall_per_call(fn, calls_per_fn):
    """Median wall seconds per call over --reps runs of fn(); fn issues calls_per_fn calls."""
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
    loops = max(1, int(a.seconds / max(time.perf_counter() - t0, 1e-6)))
    out = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        for _ in range(loops):
            fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) / (loops * calls_per_fn))
    return statistics.median(out)


def measure(call, pool, side):
    """(graph, eager) seconds per call, cycling through pool."""
    per = max(len(pool), 32)

    def body():
        for i in range(per):
            call(*pool[i % len(pool)])

    eager = wall_per_call(body, per)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=side):
            body()
    graph = wall_per_call(g.replay, per)
    del g
    return graph, eager


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} ({p.gcnArchName}), torch {torch.__version__}, HIP {torch.version.hip}, {platform.system()}")
    if a.pad_elems % 8:
        sys.exit("--pad-elems must be a multiple of 8 (16-byte row alignment)")
    dt = getattr(torch, a.dtype)
    batched = a.hip_kernel.startswith("gemv_f16_batch")
    if a.hsaco and batched and a.batch not in (1, 2, 4, 8, 16):
        sys.exit("gemv_f16_batch is built for --batch 1, 2, 4, 8 or 16")
    hipk = hip_kernel(a.hsaco) if a.hsaco and dt == torch.float16 and (a.batch == 1 or batched) else None
    vk = vllm_kernel(a.vllm_dll, p.multi_processor_count) if a.vllm_dll and dt == torch.float16 and 1 <= a.batch <= 5 else None
    if a.vllm_dll and not vk:
        sys.exit("--vllm-dll needs --dtype float16 and --batch 1 to 5, as vLLM's wvSplitK")
    side = torch.cuda.Stream()

    src = torch.empty(a.pool_mb * 2**20 // 2, dtype=dt, device="cuda").normal_()
    dst = torch.empty_like(src)
    copy_s = wall_per_call(lambda: dst.copy_(src), 1)
    copy_gbs = 2 * src.numel() * 2 / copy_s / 1e9  # read + write
    del src, dst
    torch.cuda.empty_cache()
    print(f"device copy {a.pool_mb} MB: {copy_gbs:.0f} GB/s ({100 * copy_gbs / a.peak_gbs:.0f}% of {a.peak_gbs:.0f})\n")

    backends = ["torch"] + (["hip"] if hipk else []) + (["vllm"] if vk else [])
    rows = []
    hdr = "".join(f"{b + ' ' + t:>13s}" for b in backends for t in ("graph", "eager"))
    print(f"{'N':>7s}{'K':>7s}{'W MB':>7s}  {'mode':9s}{hdr}   GB/s (% of peak)")
    for n, k in SHAPES:
        wbytes = n * k * 2
        bytes_call = wbytes + 2 * a.batch * (k + n)
        gen = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(a.batch, k, device="cuda", dtype=dt, generator=gen)
        copies = max(2, math.ceil(a.pool_mb * 2**20 / wbytes))
        Ws = [(torch.randn(n, k + a.pad_elems, device="cuda", dtype=dt, generator=gen) * 0.02)[:, :k]
              for _ in range(copies)]
        ys = [torch.empty(a.batch * n, device="cuda", dtype=dt) for _ in range(copies)]

        calls = {"torch": lambda W, y: torch.matmul(x, W.t(), out=y.view(a.batch, -1))}
        if hipk:
            if a.hip_kernel != "gemv_f16_rowthread":
                yh = ys
                out = lambda y: y
            else:  # FP32 partials, summed only for the check; the timed call is the GEMV pass
                yh = [torch.empty(a.splits * n, device="cuda", dtype=torch.float32) for _ in range(copies)]
                out = lambda y: y.view(a.splits, n).sum(0)
            yidx = {id(y): i for i, y in enumerate(ys)}
            calls["hip"] = lambda W, y: hipk(W, x, yh[yidx[id(y)]])
            hipk(Ws[0], x, yh[0]); torch.cuda.synchronize()
            ref = F.linear(x.float(), Ws[0].float()).reshape(-1)  # [M * N], the layout of y
            err = (out(yh[0]).float() - ref).abs().max().item() / ref.abs().max().item()
            assert err < 1e-2, f"HIP GEMV mismatch at {n}x{k}: rel err {err:.3g}"

        vchoice = None
        if vk:
            calls["vllm"] = lambda W, y: vk(W, x, y)
            vk(Ws[0], x, ys[0]); torch.cuda.synchronize()
            vchoice = vk.choice.value
            ref = F.linear(x.float(), Ws[0].float()).reshape(-1)
            err = (ys[0].float() - ref).abs().max().item() / ref.abs().max().item()
            assert err < 1e-2, f"vLLM wvSplitK mismatch at {n}x{k}: rel err {err:.3g}"

        for mode in a.modes:
            pool = [(Ws[0], ys[0])] if mode == "hot" else list(zip(Ws, ys))
            res, cells = {}, ""
            for b in backends:
                g, e = measure(calls[b], pool, side)
                res[b] = {t: {"us": s * 1e6, "gbs": bytes_call / s / 1e9, "pct_peak": 100 * bytes_call / s / 1e9 / a.peak_gbs}
                          for t, s in (("graph", g), ("eager", e))}
                cells += "".join(f"{res[b][t]['gbs']:7.0f} ({res[b][t]['pct_peak']:3.0f}%)" for t in ("graph", "eager"))
            print(f"{n:7d}{k:7d}{wbytes / 2**20:7.0f}  {mode:9s}{cells}")
            rows.append({"n": n, "k": k, "weight_mb": wbytes / 2**20, "mode": mode, "pool_copies": len(pool), "vllm_choice": vchoice, "results": res})
        del Ws, ys, calls
        torch.cuda.empty_cache()

    meta = {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__, "hip": torch.version.hip,
            "os": platform.platform(), "python": sys.version.split()[0], "peak_gbs": a.peak_gbs,
            "pool_mb": a.pool_mb, "pad_elems": a.pad_elems, "modes": a.modes, "dtype": a.dtype, "batch": a.batch, "hip_kernel": a.hip_kernel if hipk else None, "splits": a.splits if hipk and a.hip_kernel == "gemv_f16_rowthread" else None, "rows_per_wave": a.rows_per_wave if hipk and a.hip_kernel == "gemv_f16_batch" else None, "vllm": bool(vk), "cu_count": p.multi_processor_count, "seconds": a.seconds, "reps": a.reps, "copy_gbs": copy_gbs,
            "note": "GB/s = (W + x + y bytes) / median wall time per call; graph = HIP graph replay, eager = Python launches"}
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # shortcut: skips interpreter teardown, which hangs on some ROCm Windows exits
