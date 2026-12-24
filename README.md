# amd-ai-tuning

Benchmarks and tuning for AI workloads on AMD GPUs, starting with consumer Radeon cards.

This project is inspired by [zagitta/gpu-unlock](https://github.com/zagitta/gpu-unlock), which removes the half-rate cap NVIDIA places on FP16/BF16/TF32 tensor math with FP32 accumulation on GeForce cards.
The first question here is whether AMD consumer cards have a similar cap.
On the RX 7900 XTX (RDNA3), they do not: WMMA with FP32 accumulation issues at the same rate as WMMA with 16-bit accumulation.
The work therefore moves to what can actually be tuned: clocks and power, GEMM library selection, and kernels.

## Contents

1. `bench/wmma_gfx11.hip`, `bench/wmma_gfx12.hip`: WMMA kernels for RDNA3 (gfx11) and RDNA4 (gfx12), one per data type and accumulator precision, with a cycle-counter variant of each.
2. `bench/wmma_peak.py`: launcher that loads the compiled code object through the HIP module API and reports cycles per WMMA and whole-GPU throughput.
3. `bench/gemm_sweep.py`: `torch.matmul` throughput over square and LLM-layer shapes, with `--blas` and `--shapes` options and optional PyTorch TunableOp.
4. `bench/gemm_kernel_name.py`: the GPU kernel each shape runs, from `torch.profiler` (works on Linux; the Windows ROCm build reports only the aten op). `bench/hip_kernel_log.py`: the same from the HIP runtime log (`AMD_LOG_LEVEL=3`), which also works on Windows.
5. `bench/fp32_accuracy.py`: relative error of each GEMM against an FP64 reference, to separate real FP32 from a reduced-precision mode under `allow_tf32`.
6. `bench/layout_check.py`, `bench/layout_isolation.py`: the effect of the weight layout on FP16/BF16 GEMM speed; `layout_isolation.py` holds `torch.matmul` fixed and varies only whether the weight is a transposed view (TN) or a contiguous K x N tensor (NN).
7. `bench/gemv_gfx11.hip` and `bench/gemv_bandwidth.py`: batch-1 FP16 GEMV (LLM decode) in GB/s, torch against a hand-written HIP kernel, with cache-resident and rotating weights, timed by HIP graph replay and by eager launches. `--pad-elems` reads the weights through a padded row stride (both backends), for the row-stride map in the 7900 XTX notes; `--hip-kernel gemv_f16_rowthread` is a one-thread-per-row probe for stride-sensitive access, and `--dtype bfloat16` runs the torch path in BF16.
8. `bench/llama_decode.py`, `bench/llama_step_cpu.py`: end-to-end decode rate of a Llama model on the GPU and on the CPU. `bench/llama_graph_decode.py`: the same layer shapes in plain torch, eager against HIP graph replay. `bench/hf_host_probe.py`: host enqueue time against wall time per HF decode step.
9. `bench/gemm_loop.py`, `bench/smi_sample.py`: a sustained GEMM loop and an amd-smi sampler for clock, power and temperature under load.
10. `results/`: raw JSON output, one subfolder per card (`7900xtx_windows/`, `r9700_linux/`, `mi300x_devcloud/`).
11. `notes/`: one report per card (see the Cards table).

## How the measurement works

Each wave keeps eight independent accumulator chains in registers and issues WMMA back to back, with no memory traffic in the loop.
Two numbers are reported for each case:

1. **Cycles per WMMA**, read from the shader cycle counter by a single wave alone on the GPU. This does not depend on the clock, so it is the number that separates a rate cap from a lower clock.
2. **Throughput** in TFLOPS (TOPS for INT8) over the whole GPU, timed with HIP events, at several occupancies. This depends on the clock the card holds under that load.

The kernels are compiled for the device only, without HIP headers.
This avoids a header conflict between clang's HIP wrappers and MSVC 14.51 on Windows, and the same commands work on Linux.

## Usage

Requirements: a ROCm PyTorch build and the ROCm SDK compiler (the `rocm-sdk-devel` wheel provides `clang`).

```sh
cd bench
clang -x hip --offload-arch=gfx1100 --offload-device-only -nogpuinc -nohipwrapperinc -nogpulib \
      -O3 -o build/<host>/wmma_gfx1100.hsaco wmma_gfx11.hip
python wmma_peak.py --hsaco build/<host>/wmma_gfx1100.hsaco --json ../results/<card>_<os>/wmma_<card>_<os>.json
```

## Cards

Each card has a full report in `notes/` with its WMMA, GEMM and other tables. The headline per card is the WMMA FP32-accumulation peak (the matrix-unit rate) and whether FP32 accumulation is rate-capped the way GeForce caps it.

| Card | Arch | WMMA FP32-acc peak | FP32-acc cap? | Report |
|---|---|---|---|---|
| RX 7900 XTX | RDNA3 (gfx1100) | 120 TFLOPS | none | [notes/7900xtx_windows.md](notes/7900xtx_windows.md) |
| Radeon AI PRO R9700 | RDNA4 (gfx1201) | 165 TFLOPS | none | [notes/r9700_linux.md](notes/r9700_linux.md) |
| Instinct MI300X | CDNA3 (gfx942) | not measured yet (MFMA) | n/a | [notes/mi300x_devcloud.md](notes/mi300x_devcloud.md) |

On both RDNA cards, WMMA with FP32 accumulation issues at the same per-wave rate as 16-bit accumulation, so there is nothing comparable to the GeForce FP32-accumulate cap to remove. Large FP16/BF16 GEMMs then reach 77 to 87% of the measured WMMA peak on the 7900 XTX and 71 to 82% on the R9700. The MI300X has no cycle kernel yet (its matrix unit is MFMA, not WMMA), but its large FP16/BF16 GEMMs run at 520 to 655 TFLOPS and its FP32 question is answered below.

Adding a card is one row here and one file in `notes/`; the per-card numbers live in that file, not in this README.

## Cross-card findings

Two things that only show up by comparing cards. The numbers and raw files are in the per-card notes.

### FP32: is it real FP32?

The MI300X runs FP32 at 115 to 120 TFLOPS. Against an FP64 reference (`bench/fp32_accuracy.py`) the default relative error is about 1e-6, so that is real FP32 on the matrix unit. Setting `torch.backends.cuda.matmul.allow_tf32 = True` switches it to a reduced-precision mode, 2.7 times faster (310 TFLOPS) at an error of 7.7e-4; the reduced mode is opt-in. The 7900 XTX ignores the flag (it has no TF32 path) and keeps FP32 near 25 TFLOPS at a 1e-6 error.

### Weight layout (TN vs NN)

`nn.Linear` holds its weight as `[N, K]` and computes `x @ W.T` (a TN GEMM). Packing the weight as a contiguous `[K, N]` and computing `x @ w` runs a different GEMM (NN) with the same math. Which one is faster flips by architecture and BLAS backend:

| Card | Fast layout | Slow layout | Backend |
|---|---|---|---|
| Instinct MI300X (CDNA3) | TN (`F.linear`) | NN (`x @ w`), up to 1.8x slower | hipBLASLt |
| RX 7900 XTX (RDNA3) | NN (`x @ w`) | TN (`F.linear`), 1.2 to 1.7x slower | rocBLAS |

On the MI300X this is why one FP16 shape (4096 x 4096 x 11008) reads 349 TFLOPS as `x @ w` but 604 as `F.linear`: the same macro-tile, `LDSB1` against `LDSB0`. `F.linear`, the call real models make, is on the fast path on the MI300X; on the 7900 XTX the contiguous NN weight is the fast one instead. `bench/layout_isolation.py` isolates the effect by holding `torch.matmul` fixed and varying only the layout.

## Limitations

1. Three cards: RDNA3 (7900 XTX), RDNA4 (R9700) and CDNA3 (MI300X). The WMMA cycle measurement covers the two RDNA cards; the MI300X has GEMM, FP32-accuracy and layout results but no MFMA cycle kernel yet.
2. The cycle measurement uses one wave; it gives the issue interval, not the behavior of a fully loaded CU.
3. On Windows (7900 XTX), clocks are inferred, not read. On Linux (R9700), they were read with amd-smi.
4. These are register-resident issue rates, not GEMM or model throughput.
5. On the 7900 XTX, each GEMM configuration was run once. The R9700 was run three times; its note reports the first-run values and the three-run medians.

## Next steps

1. R9700 FP32: find out why the default heuristic picks the `MT8x8x16` kernel from 4608 up (heuristic or gfx1201 solution tables), for example with the rocBLAS and hipBLASLt logs, and check whether a newer torch or ROCm fixes it.
2. Write the MFMA cycle kernel for CDNA (`bench/mfma_gfx9.hip`, not written yet) to get the MI300X matrix-unit peak, as the WMMA kernels do for RDNA.
3. Repeat the 7900 XTX GEMM sweep with TunableOp, and on Linux with clock and power logged.
4. Measure what can be changed: power limit and undervolting, PyTorch TunableOp, and attention kernels.

## Acknowledgment

The question and the method of reporting results per card come from [zagitta/gpu-unlock](https://github.com/zagitta/gpu-unlock).
No code from that project is used here.

## License

MIT. See [LICENSE](LICENSE).
