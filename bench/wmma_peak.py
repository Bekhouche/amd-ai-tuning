"""Measure WMMA issue rates on an AMD GPU and compare accumulator precisions.

Loads a device code object built from wmma_gfx11.hip and launches its kernels
through the HIP module API (ctypes over amdhip64), so no host compiler is needed.

Two measurements per case:
  * cycles per WMMA for a single wave, from the shader cycle counter. This is
    clock-independent and is the number that shows a rate cap if one exists.
  * whole-GPU throughput in TFLOPS/TOPS, timed with HIP events. This depends on
    the clock the card holds under that load.

    python wmma_peak.py --hsaco wmma_gfx1100.hsaco [--json out.json]
"""
import argparse
import ctypes as C
import json
import os
import platform
import statistics
import sys

import torch  # loads the HIP runtime and gives device info

FLOP_PER_WMMA = 2 * 16 * 16 * 16  # one 16x16x16 WMMA per wave
SIMDS_PER_CU = 2                  # RDNA3: 2 SIMD32 per CU, 2 CUs per WGP

CASES = [  # kernel, label, unit, input kind
    ("f16_f32acc", "FP16 x FP16 -> FP32 acc", "TFLOPS", "f16"),
    ("f16_f16acc", "FP16 x FP16 -> FP16 acc", "TFLOPS", "f16"),
    ("bf16_f32acc", "BF16 x BF16 -> FP32 acc", "TFLOPS", "bf16"),
    ("bf16_bf16acc", "BF16 x BF16 -> BF16 acc", "TFLOPS", "bf16"),
    ("i8_i32acc", "INT8 x INT8 -> INT32 acc", "TOPS", "i8"),
]
# RDNA4 (gfx12) has the same five cases plus FP8; same 16x16x16 shape, wave32, 2 SIMDs per CU.
CASES_RDNA4 = CASES + [
    ("fp8_f32acc", "FP8 x FP8 -> FP32 acc", "TFLOPS", "fp8"),
]
PROFILES = {"rdna3": CASES, "rdna4": CASES_RDNA4}


def make_input(kind, gen):
    """32 lanes x 32 bytes of realistic, finite operands (no denormals, no zeros-only)."""
    if kind == "f16":
        t = (torch.randn(32 * 16, generator=gen) * 0.01).half()
    elif kind == "fp8":
        t = (torch.randn(32 * 8, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    elif kind == "bf16":
        t = (torch.randn(32 * 16, generator=gen) * 0.01).bfloat16()
    else:
        t = torch.randint(-8, 9, (32 * 32,), generator=gen, dtype=torch.int8)
    return t.contiguous().view(torch.uint8).cuda()


def load_hip():
    names = ["amdhip64_7.dll", "amdhip64_6.dll"] if os.name == "nt" else ["libamdhip64.so"]
    for n in names:
        try:
            return C.CDLL(n)
        except OSError:
            continue
    sys.exit("could not load the HIP runtime")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsaco", required=True)
    ap.add_argument("--iters", type=int, default=4096, help="loop trips for the throughput run")
    ap.add_argument("--cyc-iters", type=int, default=64, help="loop trips for the cycle run (keep < 2^20 cycles)")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--nacc", type=int, default=8, help="must match NACC the code object was built with")
    ap.add_argument("--blocks-per-wgp", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--arch-profile", choices=sorted(PROFILES), default="rdna3",
                    help="case list: rdna3 (gfx11) or rdna4 (gfx12, adds FP8)")
    ap.add_argument("--json")
    a = ap.parse_args()

    torch.cuda.init()
    p = torch.cuda.get_device_properties(0)
    wgps = p.multi_processor_count            # RDNA reports WGPs here
    cus = 2 * wgps
    hip = load_hip()

    def ck(err, what):
        if err != 0:
            sys.exit(f"{what} failed with HIP error {err}")

    mod = C.c_void_p()
    ck(hip.hipModuleLoad(C.byref(mod), os.path.abspath(a.hsaco).encode()), "hipModuleLoad")
    threads = 256
    buf_out = torch.zeros(max(a.blocks_per_wgp) * wgps * threads, dtype=torch.int32, device="cuda")
    gen = torch.Generator().manual_seed(0)
    torch.cuda.synchronize()

    ev0, ev1 = C.c_void_p(), C.c_void_p()
    ck(hip.hipEventCreate(C.byref(ev0)), "hipEventCreate")
    ck(hip.hipEventCreate(C.byref(ev1)), "hipEventCreate")

    def launch(fn, blocks, tpb, buf_in, iters):
        p_in, p_out, p_it = C.c_void_p(buf_in.data_ptr()), C.c_void_p(buf_out.data_ptr()), C.c_int(iters)
        args = (C.c_void_p * 3)(C.addressof(p_in), C.addressof(p_out), C.addressof(p_it))
        ck(hip.hipModuleLaunchKernel(fn, blocks, 1, 1, tpb, 1, 1, 0, None, args, None), "launch")

    def timed(fn, blocks, tpb, buf_in, iters):
        launch(fn, blocks, tpb, buf_in, iters); ck(hip.hipDeviceSynchronize(), "sync")  # warm-up
        best = float("inf")
        for _ in range(a.reps):
            ck(hip.hipEventRecord(ev0, None), "record")
            launch(fn, blocks, tpb, buf_in, iters)
            ck(hip.hipEventRecord(ev1, None), "record")
            ck(hip.hipEventSynchronize(ev1), "event sync")
            ms = C.c_float()
            ck(hip.hipEventElapsedTime(C.byref(ms), ev0, ev1), "elapsed")
            best = min(best, ms.value)
        return best

    print(f"device: {p.name} ({p.gcnArchName}), {wgps} WGPs = {cus} CUs")
    print(f"torch {torch.__version__}, HIP {torch.version.hip}, {platform.system()}")
    print(f"{a.nacc} accumulators/wave; throughput {a.iters} iters, best of {a.reps}; cycle run {a.cyc_iters} iters\n")

    results = []
    cols = "".join(f"{f'{b}/WGP':>9s}" for b in a.blocks_per_wgp)
    print(f"{'case':26s}{'cyc/WMMA':>9s}{'FLOP/clk/CU':>12s}{cols}{'implied GHz':>12s}")
    for kname, label, unit, kind in PROFILES[a.arch_profile]:
        buf_in = make_input(kind, gen)
        fn, fc = C.c_void_p(), C.c_void_p()
        ck(hip.hipModuleGetFunction(C.byref(fn), mod, kname.encode()), f"get {kname}")
        ck(hip.hipModuleGetFunction(C.byref(fc), mod, (kname + "_cyc").encode()), f"get {kname}_cyc")

        # Cycle run: one wave alone on the GPU, so nothing shares its SIMD.
        samples = []
        for _ in range(a.reps):
            launch(fc, 1, 32, buf_in, a.cyc_iters); ck(hip.hipDeviceSynchronize(), "sync")
            samples.append(int(buf_out[0].item()) & ~1)
        cyc = statistics.median(samples) / (a.cyc_iters * a.nacc)
        per_clk_cu = FLOP_PER_WMMA / cyc * SIMDS_PER_CU

        row = []
        for bpw in a.blocks_per_wgp:
            blocks = wgps * bpw
            ms = timed(fn, blocks, threads, buf_in, a.iters)
            waves = blocks * threads / 32
            row.append(waves * a.iters * a.nacc * FLOP_PER_WMMA / (ms * 1e-3) / 1e12)
        peak = max(row)
        ghz = peak * 1e12 / (per_clk_cu * cus) / 1e9
        print(f"{label:26s}{cyc:9.2f}{per_clk_cu:12.0f}" + "".join(f"{r:9.1f}" for r in row) + f"{ghz:12.2f}")
        results.append({"kernel": kname, "label": label, "unit": unit, "cycles_per_wmma": cyc,
                        "flop_per_clk_per_cu": per_clk_cu, "rates": dict(zip(map(str, a.blocks_per_wgp), row)),
                        "peak": peak, "implied_ghz": ghz, "cyc_samples": samples})

    print(f"\nrates in TFLOPS (INT8: TOPS). RDNA3 spec: 512 FLOP/clk/CU dense FP16/BF16 (RDNA4: 1024).")
    r = {x["kernel"]: x for x in results}
    for lo, hi in [("f16_f32acc", "f16_f16acc"), ("bf16_f32acc", "bf16_bf16acc")]:
        print(f"{lo} vs {hi}: cycles/WMMA {r[lo]['cycles_per_wmma']:.2f} vs {r[hi]['cycles_per_wmma']:.2f}")

    if a.json:
        meta = {"device": p.name, "arch": p.gcnArchName, "cus": cus, "torch": torch.__version__,
                "hip": torch.version.hip, "os": platform.platform(), "iters": a.iters,
                "cyc_iters": a.cyc_iters, "nacc": a.nacc, "arch_profile": a.arch_profile}
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
