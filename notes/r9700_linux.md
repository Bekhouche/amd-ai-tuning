# Radeon AI PRO R9700

Run date: 2026-11-25. Work was done in `~/amd-ai-tuning` (a copy of this folder) and the results were copied back here.

## 1. Environment

1. Host: a Linux desktop (amd-X870E-AORUS-ELITE-WIFI7 motherboard), Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic.
2. CPU: AMD Ryzen 9 9950X3D. Its iGPU is GPU 1 (gfx1036, 2 CUs) and was not used.
3. GPU used: index 0, AMD Radeon AI PRO R9700, gfx1201 (RDNA4), 32 WGPs = 64 CUs, 32 GB GDDR6, power limit 300 W (min 210 W, max 300 W), max shader clock 3371 MHz.
4. ROCm: 10.0.0 (amdrocm-core 10.0.0-4 packages, amd-smi 27.0.0). The compiler is `/opt/rocm/llvm/bin/clang` (AMD clang 23.0.0git). amd-smi reports the amdgpu driver version as N/A.
5. Python: 3.12.14 in a conda env (`rocm`). torch 2.10.0+rocm7.0, `torch.version.hip` 7.0.51831. The torch ROCm runtime (7.0) is older than the system ROCm (10.0); both were used as installed.
6. Every job ran in tmux with `HIP_VISIBLE_DEVICES=0`. The GPU was idle before the runs (no processes in `amd-smi process`).

## 2. Matrix-unit peak (Step 1)

Kernel file: `bench/wmma_gfx12.hip` (new). Launcher: `bench/wmma_peak.py --arch-profile rdna4`.
Build: `clang -x hip --offload-arch=gfx1201 --offload-device-only -nogpuinc -nohipwrapperinc -nogpulib -O3 -o build/r9700_linux/wmma_gfx1201.hsaco wmma_gfx12.hip`.
Raw output: `results/r9700_linux/wmma_r9700_linux.json` and `.log`.

| Case | Cycles per WMMA (1 wave) | Peak throughput | Implied clock |
|---|---|---|---|
| FP16 x FP16, FP32 accumulation | 17.9 | 165.0 TFLOPS | 2.82 GHz |
| FP16 x FP16, FP16 accumulation | 17.0 | 159.6 TFLOPS | 2.59 GHz |
| BF16 x BF16, FP32 accumulation | 17.8 | 165.6 TFLOPS | 2.81 GHz |
| BF16 x BF16, BF16 accumulation | 17.7 | 174.4 TFLOPS | 2.94 GHz |
| INT8 x INT8, INT32 accumulation | 9.9 | 356.7 TOPS | 3.35 GHz |
| FP8 x FP8, FP32 accumulation | 9.7 | 338.6 TFLOPS | 3.13 GHz |

1. Expected per the brief: about 16 cycles per 16x16x16 FP16 WMMA on RDNA4. Measured 17 to 18, so the extra cycles are loop overhead, as on RDNA3 (35 against an ideal 32).
2. INT8 and FP8 issue at about 10 cycles, twice the 16-bit rate.
3. Spec peak: not looked up. For reference, 16 cycles per WMMA means 1024 FLOP per clock per CU, so at the 3371 MHz maximum clock the ideal is 64 x 1024 x 3.371 GHz = 221 TFLOPS. The measured 165 to 174 TFLOPS is the whole-GPU rate at the clock the card held, not a spec value.
4. The implied clock is computed from the single-wave cycle count, so it is only as accurate as that count. The INT8 figure (3.35 GHz, close to the 3371 MHz maximum) is plausible; the 16-bit figures are lower because the card is power-limited under load (see section 4).
5. The first cycle-count sample of each case is about 7% lower than the other six; the median is used.

## 3. Cap verdict

There is no rate cap on FP32 accumulation on the R9700: FP16 with FP32 accumulation takes 17.9 cycles per WMMA against 17.0 with FP16 accumulation, and BF16 takes 17.8 against 17.7, whereas a half-rate cap would show about 2x.

## 4. GEMM sweep (Step 2)

Command: `python gemm_sweep.py --device 0 --peak 165.0 [--tunableop] --json ...`. Percentages are against 165.0 TFLOPS, the FP16 FP32-accumulation peak from section 2. Each cell is TunableOp off / on, in TFLOPS.

| Shape (M x N x K) | FP16 off / on | BF16 off / on | FP32 off / on |
|---|---|---|---|
| 1024 x 1024 x 1024 | 72.7 (44%) / 71.2 (43%) | 76.3 (46%) / 61.0 (37%) | 11.3 / 10.1 |
| 2048 x 2048 x 2048 | 120.6 (73%) / 111.6 (68%) | 119.3 (72%) / 115.0 (70%) | 14.9 / 14.2 |
| 4096 x 4096 x 4096 | 131.5 (80%) / 135.2 (82%) | 127.2 (77%) / 126.0 (76%) | 15.2 / 14.6 |
| 8192 x 8192 x 8192 | 119.8 (73%) / 121.4 (74%) | 123.6 (75%) / 126.2 (76%) | 1.2 / 14.1 |
| 4096 x 4096 x 11008 | 124.5 (75%) / 118.1 (72%) | 128.0 (78%) / 121.5 (74%) | 1.2 / 14.0 |
| 4096 x 11008 x 4096 | 123.1 (75%) / 117.3 (71%) | 124.2 (75%) / 121.1 (73%) | 2.1 / 13.9 |
| 2048 x 8192 x 8192 | 124.8 (76%) / 130.0 (79%) | 126.3 (77%) / 126.8 (77%) | 1.2 / 14.0 |
| 8192 x 8192 x 2048 | 118.5 (72%) / 117.4 (71%) | 119.0 (72%) / 117.8 (71%) | 2.4 / 14.8 |
| 16 x 4096 x 4096 | 8.2 (5%) / 18.8 (11%) | 8.3 (5%) / 18.4 (11%) | 1.9 / 3.8 |
| 1 x 4096 x 4096 | 0.5 (0%) / 1.2 (1%) | 0.5 (0%) / 1.2 (1%) | 0.3 / 0.8 |

1. Large FP16 and BF16 GEMMs reach 71 to 82% of the measured WMMA peak, with or without TunableOp. TunableOp changes large shapes by a few percent in either direction (each configuration was run once, so the spread between runs was not measured), so there is no clear gain on them.
2. TunableOp more than doubles the 16 x 4096 x 4096 and 1 x 4096 x 4096 cases (8.2 to 18.8 and 0.5 to 1.2 TFLOPS). These are memory bound, so the gain is from a better kernel for skinny shapes, not from the matrix unit.
3. **FP32 anomaly.** Without TunableOp, FP32 GEMMs at 8192 x 8192 x 8192, 4096 x 4096 x 11008, 2048 x 8192 x 8192 and similar large shapes run at 1.2 to 2.4 TFLOPS (for example 895 ms for the 8192 cube), while 4096 and smaller run at 15 TFLOPS. With TunableOp the same shapes run at about 14 TFLOPS. A second run of `gemm_sweep.py --dtypes fp32` gave the same numbers (879 ms for the 8192 cube), so it is reproducible and not a one-off. The default hipBLASLt/rocBLAS choice for large FP32 on gfx1201 with this torch build appears to be a very slow kernel. The cause was not investigated.
4. TunableOp tuning took about 40 minutes for the 30 cases. The tuned kernels are in `bench/build/r9700_linux/tunableop_results_dev00.csv`.

## 5. Clocks and power (Step 3)

Command: `python gemm_loop.py --device 0 --seconds 35` (8192 x 8192 x 8192 FP16 in a loop) while `amd-smi metric -g 0 --power --clock --temperature` was sampled once per second for 30 s. Raw samples: `results/r9700_linux/smi_r9700_linux.txt`.

1. Shader clock under load: 2259 MHz at the start, falling to 2214 MHz after 25 s (the first 25 samples are under load, the last 5 after it ended). Maximum clock is 3371 MHz.
2. Socket power: 299 to 300 W in every loaded sample. The limit is 300 W, so the card is **power-limited** on large FP16 GEMMs. amd-smi reports THROTTLE_STATUS: THROTTLED throughout.
3. GEMM throughput during the loop: 116.3 TFLOPS falling to 113.8 TFLOPS over 35 s, in step with the clock.
4. Edge temperature after the run: 67 C (hotspot 70 C, memory 73 C), far from the 110 C slowdown threshold. The temperature was not sampled during the loop; the amd-smi temperature fields did not parse in the sampling script.
5. The WMMA test (no memory traffic) implies 2.6 to 2.9 GHz for the 16-bit cases, higher than the 2.2 GHz held under the GEMM loop, so the GEMM gap to the WMMA peak is partly a clock gap caused by the power limit, not only a kernel-efficiency gap.
6. The power limit was not changed (brief rule 5), so the effect of a higher or lower limit is not measured.

## 6. Problems and deviations

1. The path in the request, `/path/to/...`, does not exist. The folder is at `/path/to/...` on the WSL host (WSL).
2. That machine could not see this folder, so the folder was copied to `~/amd-ai-tuning` there (without `.git` and `bench/build`) and the results were copied back here.
3. `wmma_gfx12.hip` compiled on the first attempt; the `_gfx12` builtin names and argument lists in the brief were correct for this clang (the 16-bit accumulator variants take no `opsel`). The cycle counter on gfx12 compiles to `s_getreg_b32 SHADER_CYCLES_LO/HI`; the 20-bit mask was kept, and the timed loop is about 9000 cycles, well under 2^20.
4. TunableOp CSV name: I set `PYTORCH_TUNABLEOP_FILENAME=build/r9700_linux/tunableop_results_dev0.csv`, and torch appended the device index, so the file is `tunableop_results_dev00.csv`.
5. The first version of `gemm_loop.py` queued GEMMs on the GPU without synchronizing, so it printed one number for the whole run. It was fixed (a synchronize inside the loop) and the Step 3 run was repeated. The reported numbers are from the second run. The first run's average was 114.4 TFLOPS, consistent with the second.
6. The system compiler and ROCm (10.0) differ from the ROCm that torch ships (7.0). The code object built with the system clang loaded and ran under the torch runtime without error.

## 7. Files added or changed

1. New: `bench/wmma_gfx12.hip`, `bench/gemm_loop.py`.
2. Changed outside `results/r9700_linux/` and `notes/`: `bench/wmma_peak.py` (added `--arch-profile {rdna3,rdna4}`, an FP8 input kind, and `arch_profile` in the JSON metadata; the default behavior is unchanged), `README.md` (results block for this card).
3. New in `results/r9700_linux/`: `wmma_r9700_linux.{json,log}`, `gemm_r9700_linux.{json,log}`, `gemm_r9700_linux_tunableop.{json,log}`, `smi_r9700_linux.txt`.
4. New in `bench/build/r9700_linux/` (gitignored): `wmma_gfx1201.hsaco`, `wmma_gfx1201.s`, `tunableop_results_dev00.csv`, `loop.log`.
5. The Windows 7900 XTX results were not touched. No commits or pushes were made.

## 8. Follow-up (2026-11-25)

Follow-up run (2026-11-25), same machine and GPU. Sections 1 to 7 above are unchanged; where a finding here corrects one of them, it says so.

### 8.1 FP32 anomaly

**What was run.** FP32 sweep (the 10 README shapes, TunableOp off) with five backend settings. Kernel names with `torch.profiler` for 4096 and 8192 cubes. FP32 square-size sweep from 4096 to 8192.

**Backend choice.** Result: no setting changed anything.

| Setting | 4096 cube | 8192 cube | 4096 x 4096 x 11008 | 2048 x 8192 x 8192 |
|---|---|---|---|---|
| default (first run) | 15.2 | 1.2 | 1.2 | 1.2 |
| `TORCH_BLAS_PREFER_HIPBLASLT=0` | 15.0 | 1.2 | 1.2 | 1.2 |
| `TORCH_BLAS_PREFER_HIPBLASLT=1` | 14.6 | 1.2 | 1.2 | 1.2 |
| `--blas rocblas` (`preferred_blas_library("cublas")`) | 14.4 | 1.2 | 1.2 | 1.2 |
| `--blas hipblaslt` (`preferred_blas_library("cublaslt")`) | 14.3 | 1.2 | 1.2 | 1.2 |

TFLOPS, one run each. Files: `results/r9700_linux/gemm_r9700_linux_fp32_{envvar0,envvar1,rocblas,hipblaslt}.{json,log}`.

1. The torch 2.10 header `ATen/Context.h` confirms `TORCH_BLAS_PREFER_HIPBLASLT` is an alias of `TORCH_BLAS_PREFER_CUBLASLT` and is true only when set to 1. Setting it to 0 is the same as the default.
2. `torch.backends.cuda.preferred_blas_library()` reports `Cublaslt` for the default setting in this build, so the default already goes through hipBLASLt. Forcing `"cublas"` reports `Cublas`, but the kernel that runs is the same (next table). I cannot tell from this whether the setting has no effect on FP32 here, or whether rocBLAS and hipBLASLt call the same Tensile kernels for it.
3. Both methods were accepted without error. Neither changed the result. `gemm_sweep.py` now has `--blas {default,rocblas,hipblaslt}`; `default` keeps the old behavior.

**Kernel names.** `bench/gemm_kernel_name.py`, 3 calls per shape, time per call. Full log: `bench/build/r9700_linux/kernel_names_fp32.log`. The names are shortened here; the part after `MT` is the macro-tile.

| Setting | 4096 cube | 8192 cube |
|---|---|---|
| default | `Cijk_Ailk_Bljk_S_B_UserArgs_MT32x64x16_...`, 9.74 ms | `Cijk_Ailk_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT8x8x16_...`, 921.5 ms |
| rocblas | same kernel, 9.36 ms | same MT8x8x16 kernel, 906.1 ms |
| hipblaslt | same kernel, 9.33 ms | same MT8x8x16 kernel, 901.3 ms |
| TunableOp on (existing CSV, tuning off) | same MT32x64x16 kernel, 9.26 ms | `Cijk_Ailk_Bljk_S_B_UserArgs_MT32x64x16_...`, 75.7 ms |

1. The slow case is a Tensile kernel with an 8 x 8 x 16 macro-tile (`MT8x8x16`, with `Bias_HA_S_SAV` in its name, which suggests a generic fallback variant). It is used for the 8192 cube by every setting except TunableOp.
2. At 4096, every setting uses the `MT32x64x16` kernel (about 14 to 15 TFLOPS). TunableOp makes the 8192 cube use that same `MT32x64x16` kernel, which takes 75.7 ms, 12 times faster.
3. The 8192 cube in the TunableOp run is 75.7 ms here against 66.2 ms in the CSV, a 14% difference between the tuner's measurement and the profiler run. Not investigated.

**Threshold.** `results/r9700_linux/gemm_r9700_linux_fp32_threshold.{json,log}`, default backend.

| Size (cube) | 4096 | 4608 | 5120 | 5632 | 6144 | 6656 | 7168 | 7680 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| ms | 9.6 | 88.3 | 135.9 | 177.2 | 273.4 | 291.9 | 364.9 | 454.6 | 891.0 |
| TFLOPS | 14.3 | 2.2 | 2.0 | 2.0 | 1.7 | 2.0 | 2.0 | 2.0 | 1.2 |

1. The change is a cliff between 4096 and 4608, not a gradual drop. I did not narrow it further, and I did not record kernel names for 4608 to 7680, so I do not know whether they use the same `MT8x8x16` kernel. Two slow levels appear: about 2 TFLOPS from 4608 to 7680 and 1.2 at 8192.
2. All non-square shapes in the first sweep that are large (4096 x 4096 x 11008 and similar) fall in the slow range too.

**TunableOp choice for FP32** (from `tunableop_results_dev00.csv`; the last number is the tuner's time in ms):

```
GemmTunableOp_float_NN,nn_1024_1024_1024_ld_1024_1024_1024,Default,0.194913
GemmTunableOp_float_NN,nn_2048_2048_2048_ld_2048_2048_2048,Gemm_Hipblaslt_61577,1.1805
GemmTunableOp_float_NN,nn_4096_4096_4096_ld_4096_4096_4096,Default,9.26667
GemmTunableOp_float_NN,nn_8192_8192_8192_ld_8192_8192_8192,Gemm_Rocblas_61578,66.1761
GemmTunableOp_float_NN,nn_4096_4096_11008_ld_4096_11008_4096,Gemm_Hipblaslt_61577,26.3101
GemmTunableOp_float_NN,nn_11008_4096_4096_ld_11008_4096_11008,Gemm_Rocblas_61578,26.4235
GemmTunableOp_float_NN,nn_8192_2048_8192_ld_8192_8192_8192,Gemm_Hipblaslt_61577,19.6973
GemmTunableOp_float_NN,nn_8192_8192_2048_ld_8192_2048_8192,Gemm_Hipblaslt_61577,18.6241
GemmTunableOp_float_NN,nn_4096_16_4096_ld_4096_4096_4096,Gemm_Rocblas_61566,0.140878
GemmTunableOp_float_NN,nn_4096_1_4096_ld_4096_4096_4096,Gemm_Rocblas_-9,0.0440752
```

1. For 1024 and 4096 the tuner kept `Default`: the default kernel is already the best there. For all large shapes it picked a hipBLASLt or rocBLAS solution, and both libraries gave a good one (rocBLAS 61578 for the 8192 cube, hipBLASLt 61577 for the others). The default heuristic is what picks the bad kernel, not a missing kernel.
2. Library logs (`ROCBLAS_LAYER`, `HIPBLASLT_LOG_*`) were not used.

**Conclusion.** For large FP32 GEMMs on gfx1201 with torch 2.10 + ROCm 7.0, the default heuristic selects a tiny-macro-tile Tensile kernel (`MT8x8x16`) from 4608 up, which runs at 1.2 to 2.4 TFLOPS. Switching library does not help. TunableOp fixes it (about 14 TFLOPS). Whether the fault is in the heuristic or in the solution tables for gfx1201 was not determined.

### 8.2 Run-to-run spread

Three runs each: TunableOp off (`_run2`, `_run3`), TunableOp on with the existing CSV and `PYTORCH_TUNABLEOP_TUNING=0` (`_tunableop_run2`, `_run3`), and `wmma_peak.py` (`_run2`, `_run3`). The first run counts as run 1. TFLOPS, min / median / max.

| Shape | FP16 off | FP16 on | BF16 off | BF16 on |
|---|---|---|---|---|
| 8192 x 8192 x 8192 | 116.6 / 117.5 / 119.8 | 121.4 / 123.7 / 124.1 | 119.1 / 119.3 / 123.6 | 124.9 / 126.2 / 127.2 |
| 4096 x 4096 x 4096 | 126.5 / 127.5 / 131.5 | 122.6 / 130.0 / 135.2 | 123.6 / 127.2 / 127.4 | 125.4 / 126.0 / 128.4 |
| 4096 x 4096 x 11008 | 124.5 / 128.1 / 131.5 | 118.1 / 124.4 / 129.6 | 123.9 / 128.0 / 133.1 | 121.5 / 123.3 / 124.0 |
| 4096 x 11008 x 4096 | 114.1 / 116.0 / 123.1 | 113.8 / 115.0 / 117.3 | 118.6 / 119.9 / 124.2 | 116.6 / 117.8 / 121.1 |
| 2048 x 8192 x 8192 | 117.7 / 120.8 / 124.8 | 115.7 / 118.2 / 130.0 | 122.7 / 124.1 / 126.3 | 118.9 / 124.2 / 126.8 |
| 8192 x 8192 x 2048 | 115.3 / 115.8 / 118.5 | 113.1 / 116.7 / 117.4 | 114.8 / 116.1 / 119.0 | 112.1 / 114.2 / 117.8 |

| WMMA case | Cycles per WMMA | Peak throughput |
|---|---|---|
| FP16, FP32 acc | 17.88 / 17.89 / 17.90 | 162.8 / 164.8 / 165.0 |
| FP16, FP16 acc | 17.00 / 17.03 / 17.57 | 154.7 / 155.2 / 159.6 |
| BF16, FP32 acc | 17.72 / 17.77 / 17.77 | 156.3 / 160.6 / 165.6 |
| BF16, BF16 acc | 17.04 / 17.05 / 17.68 | 164.9 / 165.1 / 174.4 |
| INT8, INT32 acc | 9.76 / 9.86 / 9.92 | 320.3 / 331.1 / 356.7 |
| FP8, FP32 acc | 9.58 / 9.60 / 9.68 | 318.8 / 322.6 / 338.6 |

1. **TunableOp against the spread.** The median differences on large shapes are between -3.7% and +2.0%, except the 8192 cube. They lie inside the three-run spread (the off and on ranges overlap), so they are not distinguishable from noise. The 8192 cube is the exception: +5.3% for FP16 and +5.8% for BF16, and the off and on ranges do not overlap, so this gain is real. TunableOp picked rocBLAS solutions for it.
2. TunableOp's gain on the skinny shapes is far outside the spread: 16 x 4096 x 4096 goes from 7.9 to 8.2 (off) to 18.8 to 19.9 (on) for FP16, and 1 x 4096 x 4096 from 0.53 to 0.54 to 1.16 to 1.25.
3. FP32 is stable across runs: 1.22 to 1.23 off against 14.1 to 14.3 on for the 8192 cube.
4. **Correction to section 2.** The first cycle-count and throughput numbers hold up: cycles per WMMA vary by under 1% for the FP32-accumulation cases. The 16-bit-accumulation cases have a high outlier (17.57 and 17.68 cycles) from one run each. The cap verdict is unchanged: FP32 accumulation is not slower than 16-bit accumulation (17.89 against 17.03 for FP16, 17.77 against 17.05 for BF16, medians).
5. Peak throughput varies by up to 11% between runs for INT8 (320 to 357 TOPS), and the first run was the highest in most cases. Use the medians in the README block, not the maxima. The README table keeps run-1 values; the medians are in the table above.
6. **Overhead bias in the implied clock.** The "implied clock" in section 2 divides the throughput by FLOP per clock computed from the measured cycles, which include about 2 cycles of loop overhead per WMMA. If the ideal is 16 cycles (FP16) or 8 (INT8), the clock implied by the ideal rate is lower: 165.0 TFLOPS / (64 CUs x 1024) = 2.52 GHz for FP16 and 356.7 / (64 x 2048) = 2.72 GHz for INT8. Treat the section 2 clock column as an upper bound by that factor. This is my own arithmetic, not a reading from the card.

### 8.3 Temperature under load

New script `bench/smi_sample.py` parses `amd-smi metric --json` (the text output did not parse). Run: `gemm_loop.py --seconds 60` with the sampler once per second for 60 samples. Files: `results/r9700_linux/smi_r9700_linux_run2.csv` (parsed), `results/r9700_linux/smi_r9700_linux_run2.txt` (raw JSON of every sample), `bench/build/r9700_linux/loop_run2.log`.

| Time | Clock (MHz) | Power (W) | Edge (C) | Hotspot (C) | Memory (C) | GEMM (TFLOPS) |
|---|---|---|---|---|---|---|
| 0 s (ramping up) | 744 | 104 | 64 | 93 | 74 | |
| 5 s | 2259 | 300 | 67 | 93 | 76 | 116.9 (first second) |
| 30 s | 2219 | 300 | 72 | 97 | 84 | 114.4 |
| 50 s | 2203 | 299 | 74 | 98 | 86 | |
| after the loop (55 s) | 2006 | 262 | 74 | 95 | 88 | |

1. Power stays at 299 to 300 W for the whole loaded period. The clock falls slowly from 2259 to 2203 MHz (2.5%) while the edge temperature rises from 67 to 74 C, hotspot from 93 to 98 C and memory from 76 to 88 C. The clock drop and the temperature rise happen together, but power is flat at the limit, so this run cannot tell whether the drop is caused by temperature (leakage rising and so lowering the clock the 300 W budget allows) or follows from something else. A run with a lower fixed temperature, for example a higher fan speed, would separate them; not done, because clocks and fans were not to be changed.
2. **Correction to section 5.** Section 5 said the temperature was "far from the 110 C slowdown threshold" using the edge value of 67 C read after the run. The hotspot reached 98 C during the loop, 12 C below the 110 C threshold, and memory reached 88 C (threshold 108 C). The card is not at its temperature limit, but the margin is smaller than stated.
3. **Correction to section 5.** `THROTTLE_STATUS: THROTTLED` appears in every sample of this run, including idle samples (clock 6 MHz, power 16 W). That field is not evidence of power throttling on this card and driver. The evidence for the power limit is the 299 to 300 W reading against the 300 W limit.
4. **Correction to section 1.** I gave a maximum shader clock of 3371 MHz. That value came from one amd-smi reading taken while the GPU was busy. A reading at idle shows `MAX_CLK: 2350`. The maximum clock is therefore not established; AMD's boost clock is the better reference (section 8.4).

### 8.4 Spec peak

**Not verified on AMD's page.** The page `https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700_linux.html` timed out twice when fetched (60 s each), and `curl` from r9700_linux failed with an HTTP/2 error. The numbers below come from a web-search summary of that page and of third-party articles, so treat them as unconfirmed until someone opens the page.

1. The search summary gives AMD's dense peaks for the R9700 as FP16 matrix 191 TFLOPS, FP8 matrix 383 TFLOPS and INT8 matrix 383 TOPS (sparse figures twice that). Wccftech reports 191.4 TFLOPS for FP16 and BF16 (`https://wccftech.com/amd-radeon-ai-pro-r9700_linux-gpu-32-gb-vram-128-ai-cores-300w-2x-faster-deepseek-r1/amp/`). Some outlets (Gigabyte, Heise, ServeTheHome, TechRadar) list about 96 TFLOPS for FP16; I do not know their counting basis.
2. Consistency check (my arithmetic): 64 CUs x 1024 FLOP per clock x 2.92 GHz = 191.4 TFLOPS, so 191 TFLOPS corresponds to a 2.92 GHz clock at the 16-cycle FP16 rate I measured. This matches the 191 figure and not the 96 figure, which would need the rate to be half of what was measured.
3. Measured medians against the 191 figure (dense): FP16 164.8 TFLOPS (86%), BF16 with FP32 accumulation 160.6 (84%), BF16 with BF16 accumulation 165.1 (86%). Against 383: FP8 322.6 (84%), INT8 331.1 (86%). Run-1 peaks (165.0, 165.6, 174.4, 338.6, 356.7) are 86 to 93%.
4. The 221 TFLOPS in the brief (3.371 GHz) is not a published peak; the 3371 MHz it assumes is the unverified clock from section 8.3 item 4.
5. The GEMM peak of 131 to 135 TFLOPS (best FP16 shape, 4096 cube) is 69 to 71% of 191.

### 8.5 Files and problems

1. New or changed scripts: `bench/gemm_sweep.py` (`--blas`, `--shapes`; defaults unchanged), `bench/gemm_kernel_name.py` (new), `bench/smi_sample.py` (new). `bench/gemm_loop.py` and `bench/wmma_peak.py` are unchanged since section 7.
2. New results: `results/r9700_linux/gemm_r9700_linux_fp32_{envvar0,envvar1,rocblas,hipblaslt,threshold}.{json,log}`, `gemm_r9700_linux_run{2,3}.{json,log}`, `gemm_r9700_linux_tunableop_run{2,3}.{json,log}`, `wmma_r9700_linux_run{2,3}.{json,log}`, `smi_r9700_linux_run2.{csv,txt}`.
3. New in `bench/build/r9700_linux/` (gitignored): `kernel_names_fp32.log`, `loop_run2.log`, `run_fu1.sh`, `run_fu2.sh`, `fu2.done`.
4. The `--blas default` and `TORCH_BLAS_PREFER_HIPBLASLT` runs print `torch reports _BlasBackend.Cublaslt` for default; this is torch's name for hipBLASLt on ROCm.
5. torch warnings seen and not acted on: "Attempting to use CK on an unsupported architecture" when setting `preferred_blas_library`, and "ROCTracer produced duplicate flow start" from the profiler.
6. Not done: item 1.5 (library logs, so the chosen solution for the default heuristic was not read from a log); the spec page was not read directly (section 8.4).
7. Failed commands: `curl` to the AMD product page from r9700_linux (`curl: (92) HTTP/2 stream 1 was not closed cleanly: INTERNAL_ERROR`); two WebFetch attempts on the same page timed out after 60 s. Nothing else failed.
8. No commits or pushes were made.
