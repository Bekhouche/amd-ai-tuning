# RX 7900 XTX (Windows)

RX 7900 XTX (gfx1100, 96 CUs), Windows 11, driver 32.0.32029.2010, PyTorch 2.9.1 + ROCm 7.2.1.
This is the reference card the method was built on. Results: `results/7900xtx_windows/`.

## 1. Environment

1. GPU: AMD Radeon RX 7900 XTX, gfx1100 (RDNA3), 96 CUs, 24 GB GDDR6.
2. OS: Windows 11. Driver 32.0.32029.2010.
3. Python: PyTorch 2.9.1+rocm7.2.1. The `python` on PATH is a CPU-only torch, so a conda env with the ROCm build was used.
4. On Windows, clocks and power are not read from the card; the clock column below is inferred from the single-wave cycle count.

## 2. Matrix-unit peak (WMMA)

Kernel: `bench/wmma_gfx11.hip`. Launcher: `bench/wmma_peak.py`. Raw output: `results/7900xtx_windows/wmma_7900xtx_windows.json`.

| Case | Cycles per WMMA (1 wave) | Peak throughput | Implied clock |
|---|---|---|---|
| FP16 x FP16, FP32 accumulation | 34.9 | 120.3 TFLOPS | 2.67 GHz |
| FP16 x FP16, FP16 accumulation | 35.4 | 121.3 TFLOPS | 2.73 GHz |
| BF16 x BF16, FP32 accumulation | 35.9 | 128.3 TFLOPS | 2.92 GHz |
| BF16 x BF16, BF16 accumulation | 35.6 | 130.7 TFLOPS | 2.96 GHz |
| INT8 x INT8, INT32 accumulation | 35.2 | 127.6 TOPS | 2.85 GHz |

1. All five cases cost about 35 cycles per 16x16x16 WMMA per wave. The ideal is 32 cycles (512 FLOP per clock per CU, the RDNA3 rate AMD lists); the extra 3 cycles are loop overhead and the latency of the last chains.
2. The differences in throughput between cases come from the clock, which varies with power draw and cannot be locked on Windows. They are not differences in the matrix unit.

## 3. Cap verdict

There is no rate cap on FP32 accumulation on this card: FP16 with FP32 accumulation issues at 34.9 cycles per WMMA against 35.4 with FP16 accumulation, so the two accumulate at the same rate. There is nothing comparable to the GeForce FP32-accumulate cap to remove.

## 4. GEMM sweep

`bench/gemm_sweep.py`, TunableOp off, median of 20 runs. Percentages are of the 122 TFLOPS WMMA peak above. Raw output: `results/7900xtx_windows/gemm_7900xtx_windows.json`.

| Shape (M x N x K) | FP16 | BF16 | FP32 |
|---|---|---|---|
| 1024 x 1024 x 1024 | 20.2 (17%) | 19.6 (16%) | 7.1 |
| 4096 x 4096 x 4096 | 95.6 (78%) | 98.2 (80%) | 26.1 |
| 8192 x 8192 x 8192 | 93.7 (77%) | 95.7 (78%) | 22.6 |
| 4096 x 4096 x 11008 | 102.0 (84%) | 102.6 (84%) | 25.1 |
| 8192 x 8192 x 2048 | 104.5 (86%) | 105.9 (87%) | 25.2 |
| 16 x 4096 x 4096 | 6.7 (6%) | 4.6 (4%) | 3.3 |
| 1 x 4096 x 4096 | 0.4 | 0.4 | 0.2 |

1. Large FP16/BF16 GEMMs reach 77 to 87% of the measured WMMA peak.
2. The last two rows are bound by memory bandwidth, not by the matrix unit, which is why decode-like shapes gain nothing from a higher matrix rate.
3. FP32 does not use WMMA on RDNA3 and stays near 25 TFLOPS.

## 5. Batch-1 GEMV bandwidth

`bench/gemv_bandwidth.py`: one FP16 matrix-vector product per weight (the LLM decode shape), timed by HIP graph replay, reported as a fraction of the 960 GB/s DRAM peak. Rotating weights (a pool larger than the 96 MB Infinity Cache) are the case that measures DRAM, not cache. torch default against torch with TunableOp against the hand-written HIP kernel. Raw output: `results/7900xtx_windows/gemv_7900xtx_windows*.json`.

| Weight (N x 4096) | torch default | torch + TunableOp | HIP kernel |
|---|---|---|---|
| 4096 (32 MB) | 79% | 79% | 83% |
| 6144 (48 MB) | 47% | 86% | 85% |
| 14336 (112 MB) | 48% | 87% | 90% |
| 4096 x 14336 (112 MB) | 63% | 71% | 88% |
| 28672 (224 MB) | 30% | 87% | 92% |
| 65536 (512 MB) | 40% | 89% | 89% |
| 128256 (1 GB) | 50% | 85% | 87% |

1. Once the weight exceeds the Infinity Cache, torch default at batch 1 drops to 30 to 50% of DRAM peak. TunableOp and the HIP kernel both recover it to 85 to 92%, so the default rocBLAS path for an n=1 GEMM is the limit, not the bandwidth.
2. The end-to-end effect is in section 6.

## 6. Batch-1 decode: where the GEMV gain shows

Llama-3-8B shape (32 layers, random FP16 weights, 15.0 GB read per token), batch 1, 128-token prompt. Five ways of running the same decode, each with TunableOp off and on:

| Decode path | TunableOp off | TunableOp on | Gain |
|---|---|---|---|
| HF `generate()` (`bench/llama_decode.py`) | 36.6 ms/token (27.3 tok/s) | 36.6 ms/token (27.3 tok/s) | none |
| HF forward loop with `DynamicCache`, no sync (`bench/hf_host_probe.py`) | 32.4 ms (30.9 tok/s) | 23.7 ms (42.2 tok/s) | 1.37x |
| Same, synchronize every step | 34.2 ms | 26.0 ms | 1.31x |
| Plain-torch decoder, eager (`bench/llama_graph_decode.py`) | 34.6 ms (28.9 tok/s) | 26.5 ms (37.7 tok/s) | 1.30x |
| Plain-torch decoder, HIP graph replay | 35.5 ms | 25.9 ms | 1.37x |

Host time for one HF forward call to return, without synchronizing: 20.9 ms (off) and 20.5 ms (on).

1. The TunableOp GEMV gain does reach the model: the HF forward pass goes from 30.9 to 42.2 tok/s, about 630 GB/s of weights against 460 before.
2. The forward pass is GPU-bound: the host needs about 20.5 ms to enqueue a step, less than the GPU time in both cases. A HIP graph therefore changes little (the plain-torch decoder is within 3% eager or replayed; replay and eager logits match exactly).
3. `generate()` is the exception. It stays at 36.6 ms with and without TunableOp, above both GPU times, so the limit there is its own per-step host work and synchronization, not the GEMV. This is inferred from the numbers above; `generate()` itself was not profiled.
4. In brief: on this card, the default rocBLAS batch-1 GEMV costs about 30% of decode speed, TunableOp recovers it, and HF `generate()` hides the result. To see it, time the forward loop, or use a serving stack with a lighter decode loop.

Raw output: `results/7900xtx_windows/llama8b_graph_7900xtx_windows*.json`, `hf_host_probe_7900xtx_windows*.json`, with logs.

## 7. Row-stride padding (gfx11 cache aliasing)

vLLM pads gfx11 weight rows by one 128-byte cache line when the row length in bytes is a multiple of 2048 (`maybe_pad_weight_avoid_cache_aliasing` in `vllm/model_executor/layers/utils.py`), to stop rows aliasing in the cache. Every Llama-3-8B weight meets that condition (K = 4096 and K = 14336 in FP16). `bench/gemv_bandwidth.py --pad-elems 64` and `bench/llama_graph_decode.py --pad-elems 64` read the same `[N, K]` weights through a view with row stride K + 64. Single runs on one boot; raw output: `results/7900xtx_windows/gemv_pad*_7900xtx_windows.json`, `llama8b_graph_pad64_7900xtx_windows*.json`.

Batch-1 FP16 GEMV, rotating weights (DRAM), HIP graph replay, % of 960 GB/s:

| Weight (N x K) | default | default + pad 64 | TunableOp | TunableOp + pad 64 |
|---|---|---|---|---|
| 4096 x 4096 (32 MB) | 79% | 75% | 38% (69%, 79% on reruns) | 76% |
| 6144 x 4096 (48 MB) | 49% | 82% | 88% | 84% |
| 14336 x 4096 (112 MB) | 48% | 85% | 89% | 86% |
| 4096 x 14336 (112 MB) | 64% | 68% | 72% | 75% |
| 28672 x 4096 (224 MB) | 32% | 83% | 89% | 88% |
| 65536 x 4096 (512 MB) | 40% | 80% | 93% | 88% |
| 128256 x 4096 (1 GB) | 50% | 79% | 85% | 82% |

Llama-3-8B plain-torch decode (section 6 setup), tok/s:

| Weights | eager | HIP graph |
|---|---|---|
| contiguous, TunableOp off | 28.9 | 28.2 |
| pad 64, TunableOp off | 29.1 | 34.8 |
| contiguous, TunableOp on | 37.7 | 38.6 |
| pad 64, TunableOp on | 26.9 | 36.7 |

1. With the default rocBLAS path, padding alone lifts the K = 4096 GEMVs from 32 to 50% to 79 to 85% of DRAM peak, close to TunableOp. Aliasing of the 8192-byte rows is therefore a large part of the default GEMV gap on this card.
2. The K = 14336 down projection barely changes (64 to 68%), so its gap has another cause.
3. End to end, padding alone gives 34.8 tok/s under graph replay (+23% over 28.2); TunableOp alone stays the fastest (38.6), and combining the two adds nothing.
4. Eager decode does not gain from padding and gets slower with TunableOp (26.9 tok/s), while graph replay of the same work is fast. The strided weights therefore seem to add host cost per call; this is inferred, not profiled.
5. TunableOp's choice is not stable from run to run: three tuned runs of 4096 x 4096 gave 38, 69 and 79%.

## 8. Row-stride map: which strides slow the default GEMV

Section 7 showed that padding the rows by 64 elements lifts the default GEMV. This section maps which row strides are slow, and checks whether the memory system or the rocBLAS kernel is the cause. `gemv_gfx11.hip` now takes a row stride, so the hand-written kernel reads the same padded `[N, K]` views as torch. Runs used `bench/gemv_bandwidth.py --modes rotating --pad-elems P` with TunableOp off (default rocBLAS path) and HIP graph replay, reported as % of 960 GB/s. Raw output: `results/7900xtx_windows/stride_sweep/`. Table 8.1 is from single runs (`gemv_n*_pad*.json`). Table 8.2 is the median of 3 runs (`pow2_rep*_pad*.json`), and the spread across runs is at most 4 points.

Table 8.1: N = 14336 rows. Contiguous weights (pad 0) against the same weights read with the row stride padded by 8 or 64 elements.

| K | row bytes | multiple of 2048 B? | torch, pad 0 | torch, pad 8 | torch, pad 64 | HIP kernel, pad 0 |
|---|---|---|---|---|---|---|
| 2048 | 4096 | yes | 38 | 80 | 73 | 88 |
| 3072 | 6144 | yes | 36 | 77 | 76 | 89 |
| 4096 | 8192 | yes | 49 | 87 | 85 | 91 |
| 5120 | 10240 | yes | 51 | 77 | 77 | 93 |
| 8192 | 16384 | yes | 65 | 87 | 85 | 94 |
| 14336 | 28672 | yes | 66 | 79 | 78 | 94 |
| 4160 | 8320 | no | 85 | 83 | 74 | 91 |
| 11008 | 22016 | no | 76 | 75 | 76 | 94 |
| 14400 | 28800 | no | 77 | 77 | 78 | 91 |

Table 8.2: N = 14336, padding ladder. "Alignment" is the largest power of two that divides the row stride in bytes.

| pad | K = 4096: stride B | alignment | torch | HIP kernel | K = 2048: stride B | alignment | torch | HIP kernel |
|---|---|---|---|---|---|---|---|---|
| 0 | 8192 | 8192 | 53 | 92 | 4096 | 4096 | 39 | 88 |
| 8 | 8208 | 16 | 88 | 90 | 4112 | 16 | 81 | 89 |
| 16 | 8224 | 32 | 85 | 90 | 4128 | 32 | 78 | 88 |
| 32 | 8256 | 64 | 83 | 90 | 4160 | 64 | 81 | 88 |
| 64 | 8320 | 128 | 86 | 91 | 4224 | 128 | 73 | 88 |
| 128 | 8448 | 256 | 74 | 92 | 4352 | 256 | 74 | 90 |
| 256 | 8704 | 512 | 72 | 93 | 4608 | 512 | 61 | 87 |
| 512 | 9216 | 1024 | 55 | 90 | 5120 | 1024 | 48 | 90 |
| 1024 | 10240 | 2048 | 49 | 92 | 6144 | 2048 | 30 | 79 |
| 1032 | 10256 | 16 | 76 | 89 | 6160 | 16 | 75 | 86 |
| 2048 | 12288 | 4096 | 40 | 81 | 8192 | 8192 | 39 | 87 |

1. The slow case is a row stride that is a multiple of 2048 bytes, the exact condition vLLM pads for on gfx11. Such rows run at 36 to 66% on N = 14336. Contiguous rows that are not 2048-byte multiples (K = 4160, 11008, 14400) run at 76 to 85% without any padding.
2. A 16-byte pad (8 elements) is enough: it gives 77 to 88%, the same as or better than vLLM's 128-byte pad (73 to 86%).
3. A larger pad is not better. On both K values, torch bandwidth falls as the stride's power-of-two alignment grows: 73 to 88% at 16 to 128 B, 61 to 74% at 256 to 512 B, 48 to 55% at 1 KB, and 30 to 53% at 2 KB and above. Pad 1024 makes the stride a 2 KB multiple again (10240 = 5 x 2048) and brings back the slowdown (49%), and pad 1032 removes it again (76%). What counts is the alignment, not the size of the pad.
4. The hand-written kernel (one wave per row) stays at 86 to 94% for every stride except two points (79 and 81%, at 6144- and 12288-byte strides). The memory system therefore does not penalize these strides on its own. The penalty depends on the access pattern of the kernel that rocBLAS selects. One reading is that the kernel reads the same column offset of many rows at once, and with a large power-of-two stride these addresses fall on few memory channels. This is inferred: the kernel name and its tiling cannot be read on Windows (README, item 4).
5. With N = 4096 rows the effect is smaller and less regular: K = 2048 goes from 40% to 67% with pad 8, and K = 8192 from 61 to 78%, but 4096 x 4096 is not slow at pad 0 (79%). Raw numbers are in `gemv_n4096_pad*.json`.

### 8.1 Access-pattern probe and BF16

Finding 4 above is a guess about the rocBLAS access pattern, so it was tested with a second kernel in `gemv_gfx11.hip`, `gemv_f16_rowthread` (`--hip-kernel gemv_f16_rowthread`). It uses one thread per output row, so at each step the 32 lanes of a wave read the same column offset of 32 consecutive rows, and their addresses differ by exactly the row stride. For occupancy, its K loop is split 8 ways over the grid, with FP32 partial sums. It is a probe, not a fast kernel. The same ladder was also run with BF16 weights on the torch path (`--dtype bfloat16`). Raw output: `stride_sweep/rowthread_rep*_pad*.json` (2 runs, spread at most 2 points) and `stride_sweep/bf16_pad*.json` (single runs). N = 14336, graph replay, % of 960 GB/s. The torch FP16 and one-wave-per-row columns are from table 8.2.

| pad | K = 4096: alignment | torch FP16 | torch BF16 | HIP, one wave per row | HIP, one thread per row | K = 2048: alignment | torch FP16 | torch BF16 | HIP, one wave per row | HIP, one thread per row |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 KB | 53 | 49 | 92 | 6 | 4 KB | 39 | 38 | 88 | 10 |
| 8 | 16 B | 88 | 87 | 90 | 32 | 16 B | 81 | 79 | 89 | 32 |
| 16 | 32 B | 85 | 84 | 90 | 33 | 32 B | 78 | 77 | 88 | 32 |
| 32 | 64 B | 83 | 82 | 90 | 34 | 64 B | 81 | 79 | 88 | 33 |
| 64 | 128 B | 86 | 84 | 91 | 34 | 128 B | 73 | 72 | 88 | 32 |
| 128 | 256 B | 74 | 73 | 92 | 31 | 256 B | 74 | 73 | 90 | 32 |
| 256 | 512 B | 72 | 71 | 93 | 16 | 512 B | 61 | 57 | 87 | 15 |
| 512 | 1 KB | 55 | 53 | 90 | 5 | 1 KB | 48 | 47 | 90 | 15 |
| 1024 | 2 KB | 49 | 46 | 92 | 5 | 2 KB | 30 | 29 | 79 | 7 |
| 1032 | 16 B | 76 | 76 | 89 | 31 | 16 B | 75 | 73 | 86 | 31 |
| 2048 | 4 KB | 40 | 40 | 81 | 5 | 8 KB | 39 | 37 | 87 | 11 |

1. The one-thread-per-row probe reproduces the stride penalty in a much stronger form: 31 to 34% while the alignment is 256 B or less, 15 to 16% at 512 B, 5 to 15% at 1 KB, and 5 to 11% at 2 KB and above. The same weights read one row per wave stay at 79 to 93%. The penalty therefore comes from reading the same column offset of many rows at once, which with a large power-of-two stride sends all of these requests to few memory channels. That the default rocBLAS kernel reads in this way is still inferred, since its name is not visible on Windows, but its curve has the same steps as the probe.
2. BF16 follows FP16 to within 4 points at every stride, so the effect does not depend on the data type.

### 8.2 End to end: decode with pad 8 against pad 64 and pad 1024

`bench/llama_graph_decode.py --layers 16 --pad-elems P` (the section 6 setup with 16 of the 32 layers, 8.0 GB of weights, TunableOp off), 2 runs per pad, logit diff 0 between eager and graph in every run. Raw output: `results/7900xtx_windows/stride_decode/llama8b_l16_pad*_rep*.json`.

| pad | stride alignment (K = 4096 rows) | eager tok/s | HIP graph tok/s |
|---|---|---|---|
| 0 | 8 KB | 49.8 / 51.8 | 53.5 / 53.4 |
| 8 | 16 B | 55.6 / 52.9 | 69.3 / 69.4 |
| 64 | 128 B | 64.3 / 65.3 | 68.8 / 69.1 |
| 1024 | 2 KB | 46.4 / 46.0 | 49.6 / 49.3 |

1. Under graph replay, a 16-byte pad gives the same decode rate as vLLM's 128-byte pad (69.4 against 69.0 tok/s), 30% above no padding. A 2 KB pad makes decode slower than no padding (49.5 tok/s), as the GEMV ladder predicts.
2. In eager mode pad 8 gains less than pad 64 (53 to 56 against 64 to 65 tok/s), although both run at the same speed on the GPU. The host cost per call is not profiled here (see section 7, finding 4).
3. The same test with all 32 layers was first run with the Windows desktop compositor (`dwm.exe`) holding 9.5 GB of the 24 GB, which pushed the 15 to 18 GB of weights over the VRAM limit. Those runs were unstable (pad 0: 39 to 69 ms per token across reps) and are kept only for the record in `stride_decode/llama8b_graph_pad*_stride_*.json`. Check free VRAM before a full-model run on this card.

### 8.3 The kernel behind it: one Tensile GEMM without StaggerU

The torch profiler on Windows reports only `aten::mm`, but the HIP runtime log names every kernel it launches (`AMD_LOG_LEVEL=3`). `bench/hip_kernel_log.py` re-runs a `x @ W.T` call with that log level and prints the kernels between two markers; TunableOp settings pass through the environment. Raw output: `stride_sweep/kernel_default_pad*_k*.json`, `kernel_tuned_rep*_pad*_k*.json`, `kernel_default_batch*_k4096.json`.

1. The default path for the batch-1 GEMV is a Tensile GEMM, `Cijk_Alik_Bljk_HHS_BH_MT64x64x32_MI16x16x16x1_..._GSU1_..._SU0_SUM0_SUS0_..._WG32_4_1_WGM8` for K = 4096 (the K = 2048 kernel differs only in vector widths). The same kernel runs at every pad in table 8.2, from 0 to 2048, and at batch 2 to 16. The stride penalty is therefore not a kernel-selection effect: one fixed kernel gets slower as the stride alignment grows.
2. `MT64x64x32` with `GSU1` means each workgroup covers 64 rows of W over the whole K, loading a 64-row by 32-element tile per step: 64 rows at the same column offset, one stride apart. This is the access pattern of the probe in 8.1.
3. `SU0` means StaggerU is off. In Tensile, StaggerU shifts the start of each workgroup's summation (K) loop, and its comment in `Tensile/Common.py` (ROCm/Tensile, develop) describes exactly this case: matrices "where the K dimension is a large power-of-2", where "the start of each row of the tile is separated by an exact power-of-2 which causes poor dram, cache, and tlb behavior". Tensile's own default is `StaggerU = 32`, `StaggerUStride = 256`.
4. The kernels TunableOp picks at pad 0 (512 MB rotating buffer, section 9) all have StaggerU on, and they run at 84 to 89% without any padding:

| K | pad | default kernel (SU0) | TunableOp, run 1 | TunableOp, run 2 |
|---|---|---|---|---|
| 4096 | 0 | 53 | 89, MT32x32x16 SU32 SUS128 | 88, MT32x32x32 SU32 SUS256 |
| 4096 | 8 | 88 | 86, MT64x64x32 SU32 SUS128 | 87, MT64x64x32 SU0 |
| 4096 | 1024 | 49 | 79, MT64x64x32 SU32 SUS128 | 82, MT64x64x16 SU32 SUS128 |
| 2048 | 0 | 39 | 84, MT64x64x32 SU32 SUS256 | 85, MT32x32x32 SU32 SUS256 |
| 2048 | 8 | 81 | 74, MT64x64x32 SU0 | 79, MT32x32x32 SU32 SUS128 |
| 2048 | 1024 | 30 | 73, MT64x64x16 SU32 SUS256 | 72, MT64x64x16 SU32 SUS128 |

N = 14336, graph replay, % of 960 GB/s; the default column is from table 8.2. Raw output: `stride_sweep/tuned_rep*_pad*.json` and the CSVs next to them.

5. Even at the worst strides (pad 1024, 2 KB alignment), the staggered kernels recover most of the loss: 79 to 82% against 49% on K = 4096, and 72 to 73% against 30% on K = 2048. They stay a few points below the good strides. With a 16-byte pad, stagger is not needed: TunableOp picked an `SU0` kernel there in one of two runs, and it ran at 87% and 74%.
6. Two fixes therefore work on this card, either one alone: pad the rows by at least 16 bytes so the stride is not a large power-of-two multiple, or use a kernel with StaggerU on (TunableOp finds one). The default kernel selection on gfx1100 for these n = 1 shapes has neither.

### 8.4 Small batches: the penalty does not go away

Decode servers run batches of a few sequences, not one. This section repeats the default path at batch M = 1 to 16 (`gemv_bandwidth.py --batch M --modes rotating`, torch only), at pads 0, 8 and 1024, N = 14336, two runs each. Bytes per call count the weight plus 2M(K + N) for the activations. Raw output: `stride_sweep/batch*_pad*_rep*.json`.

| M | K = 4096, pad 0 | pad 8 | pad 1024 | K = 2048, pad 0 | pad 8 | pad 1024 |
|---|---|---|---|---|---|---|
| 1 | 48 / 48 | 87 / 87 | 46 / 46 | 38 / 38 | 79 / 79 | 29 / 28 |
| 2 | 48 / 50 | 87 / 86 | 46 / 46 | 39 / 38 | 80 / 79 | 29 / 29 |
| 4 | 48 / 48 | 86 / 87 | 45 / 45 | 38 / 39 | 79 / 79 | 28 / 28 |
| 8 | 47 / 46 | 86 / 86 | 44 / 44 | 37 / 37 | 79 / 79 | 28 / 28 |
| 16 | 45 / 46 | 86 / 86 | 43 / 43 | 36 / 36 | 78 / 79 | 26 / 26 |

Graph replay, % of 960 GB/s, run 1 / run 2.

1. The stride penalty holds across the whole range. At every M, the 16-byte pad gives 1.7 to 1.9x on K = 4096 and 2.0 to 2.2x on K = 2048, and the two runs agree to within 2 points.
2. The kernel log (`kernel_default_batch*_k4096.json`) shows the same `MT64x64x32 ... SU0` kernel at M = 1 to 16, so nothing in the default selection changes with batch here. Each extra sequence costs the unpadded case 0 to 3 points, and the padded case at most 1.
3. In practice, padding the weight rows (or a StaggerU kernel) helps a small-batch server on this card as much as it helps batch 1.

### 8.5 StaggerU alone: two solutions that differ only in SU

The two TunableOp runs at pad 8 (K = 4096) picked two `MT64x64x32` rocBLAS solutions whose kernel names differ only in `SU0_..._SUS0` against `SU32_..._SUS128`: same tile, same `GSU1`, same `WGM4`, same vector widths. Their solution indices are `-1140856344` (SU0) and `-1140856353` (SU32). Each was forced at pads 0, 8, 64 and 1024 by writing a one-line TunableOp CSV with that index and replaying it with `PYTORCH_TUNABLEOP_TUNING=0`, on the same rotating weight pool, two runs each. `hip_kernel_log.py` confirmed the forced kernel ran in every case. Raw output and the CSVs: `results/7900xtx_windows/su_pair/`.

| pad (stride) | SU0 | SU32, SUS128 |
|---|---|---|
| 0 (8 KB) | 55 / 55 | 89 / 89 |
| 8 (8 KB + 16 B) | 88 / 88 | 87 / 87 |
| 64 (8 KB + 128 B) | 85 / 85 | 84 / 86 |
| 1024 (10 KB, 2 KB-aligned) | 52 / 51 | 80 / 80 |

N = 14336, K = 4096, graph replay, % of 960 GB/s, run 1 / run 2.

1. With everything else fixed, StaggerU alone moves the unpadded case from 55 to 89%, and the 2 KB-aligned case from 51 to 80%. At the padded strides, the two solutions are within 2 points of each other.
2. The SU0 solution here is not the default kernel: the default (section 8.3) also differs in `1LDSB`, `IU`, `SIA` and `WGM`, and it runs at 53% at pad 0 (table 8.2), close to this SU0 solution. The gap therefore follows SU, not those other parameters.
3. The SU32 solution exists in the rocBLAS library that ships with torch for gfx1100, so a different default selection for these n = 1 shapes would remove most of the stride penalty without padding.

### 8.6 What the pad costs: memory, time, and against tuning

`bench/pad_cost.py` measures the one-time cost of padding the Llama-3-8B weights on this card, at pads 8 and 64, three runs each. Raw output: `results/7900xtx_windows/pad_cost/`.

| | pad 8 | pad 64 |
|---|---|---|
| Extra VRAM, 32 layers + lm_head | 23 MiB (0.16%) | 184 MiB (1.3%) |
| Re-pad on the GPU, 16 layers + lm_head (8.03 GB) | 192 to 195 ms | 193 to 195 ms |
| Peak extra VRAM during that re-pad | 1.0 GB | 1.1 GB |
| Pad at load time (host to GPU), extra per layer | 0.8 to 1.9 ms on 27 ms | 0.9 to 1.9 ms on 27 ms |

"Re-pad" copies each tensor already on the GPU into a new padded buffer and frees the old one, one tensor at a time, so the peak is one extra lm_head (128256 x 4096, 1.05 GB). "At load time" copies a host tensor straight into the `[:, :K]` view of a padded GPU buffer instead of into a contiguous one.

1. The decode gain from section 8.2 (16 layers, graph replay) is 18.70 to 14.42 ms per token with pad 8, so 4.28 ms per token. A full re-pad of the same 16-layer model (193 ms) is paid back after about 45 tokens. Both sides scale with the layer count, so the break-even stays near 45 tokens for 32 layers. In eager mode the gain is smaller (19.7 to 18.4 ms), and the break-even is about 150 tokens.
2. Padding while the weights are loaded costs almost nothing: 1 to 2 ms per layer on top of a 27 ms host-to-GPU copy, about 15 to 35 ms for the 16-layer model, paid back within about 8 tokens. It also needs no extra peak memory.
3. pad 8 and pad 64 cost the same time; only the memory differs (23 against 184 MiB for the full model).
4. TunableOp (512 MB rotating buffer) took 6 to 7 s to tune the four layer shapes, and 78 to 208 s for the lm_head shape alone. That is a one-time cost too, but it is paid per shape and per stride (the CSV key includes `ld`), so a saved CSV is only valid for the same layout. Padding is cheaper to apply, needs no tuning file, and works with the default kernel selection.

## 9. TunableOp: why tuned runs differ, and how to make them stable

Section 7 found that three tuned runs of 4096 x 4096 gave 38, 69 and 79%. This section checks whether the spread comes from TunableOp picking a different kernel each time, or from one kernel running at different speeds. TunableOp tuned the four Llama-3-8B decode shapes three times, each run writing its own CSV (`PYTORCH_TUNABLEOP_FILENAME`). Each CSV was then replayed with `PYTORCH_TUNABLEOP_TUNING=0`, which uses the stored choice without tuning again. All runs used `bench/gemv_bandwidth.py --modes rotating` on the same rotating weight pool (2 GB, `--pool-mb 2048`, well above the 96 MB cache, recorded as `pool_mb` in each result file) and seed, with HIP graph replay, reported as % of 960 GB/s. The procedure was then repeated with `PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE=512` (MB) during tuning. Raw output and the six CSVs: `results/7900xtx_windows/tunableop_replay/`.

| Shape (N x K) | Default tuning: replay of CSV 1 / 2 / 3 | Rotating buffer 512 MB: replay of CSV 1 / 2 / 3 |
|---|---|---|
| 4096 x 4096 | 68 / 51 / 79 | 81 / 81 / 80 |
| 6144 x 4096 | 83 / 87 / 87 | 88 / 89 / 89 |
| 14336 x 4096 | 90 / 88 / 88 | 90 / 89 / 89 |
| 4096 x 14336 | 61 / 73 / 73 | 74 / 74 / 74 |

Each cell is the median of 3 replays (default tuning) or 2 replays (512 MB). Replays of the same CSV agree to within 1 point.

1. The spread is kernel selection. With default settings, the three tuning runs chose 12 different rocBLAS solutions for 4 shapes. Each CSV replays at the same speed every time, but the CSVs differ from each other by up to 28 points (4096 x 4096: 51 to 79%).
2. The tuner's own times show why. With default settings, several of the times it recorded imply more than the DRAM can deliver: 4096 x 14336 at 0.048 ms (2.45 TB/s), 6144 x 4096 at 0.040 ms (1.27 TB/s), 14336 x 4096 at 0.104 ms (1.13 TB/s), against 960 GB/s. These weights are 32 to 112 MB, and the card has a 96 MB Infinity Cache, so the tuner timed the candidates with the weight at least partly in cache. It ranked kernels for a case that decode never sees, and in one case it picked the slowest kernel for DRAM (4096 x 14336, CSV 1: 61%).
3. With a 512 MB rotating buffer, the recorded times match DRAM speeds (for example 0.172 ms for 4096 x 14336, 682 GB/s), and the three runs give the same result to within 1 point on every shape, within 1 point of the best default-tuned CSV or above it. The solution IDs still differ in some runs, but the kernels chosen perform the same.
4. One recorded time is not physical (4096 x 4096, 512 MB CSV 1: 0.0043 ms for a 32 MB weight). That run kept rocBLAS's default solution, which replays at 81%, so the result was not affected.
5. In practice: for memory-bound shapes on a card with a large last-level cache, set `PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE` above the cache size when tuning, and keep the CSV, since a saved CSV replays exactly.

## 10. Small-batch HIP GEMV: batch 1 to 16 without padding or tuning

Section 8.4 shows the default path stays at 36 to 65% unpadded for batch M = 1 to 16, and needs a 16-byte row pad to reach 72 to 88%. This section asks whether hand-written HIP kernels can hold DRAM speed across that range with the weights as they are. Three kernel families in `bench/gemv_gfx11.hip`, all FP16 in, FP32 accumulate, launched by `gemv_bandwidth.py --hip-kernel <name> --batch M`:

- `gemv_f16_m<M>_r<R>` (`--hip-kernel gemv_f16_batch`): one wave per row (R rows per wave), each lane loads a 16-byte slice of W once and multiplies it against all M rows of x with `v_dot2_f32_f16`.
- `gemv_f16_m<M>_lds` (`gemv_f16_batch_lds`): the same with R = 1, four W loads per lane issued first, and x staged in LDS once per block for each 1024-element K chunk.
- `gemv_f16_m<M>_wmma` (`gemv_f16_batch_wmma`): `v_wmma_f32_16x16x16_f16` with a 16-row tile of W as A and X^T as B (batch columns above M are zero). One block covers 16 rows; its 8 waves split K, unroll 8 K steps, and the 8 partial tiles are summed through LDS. Each block starts its K range at its own offset and wraps (a StaggerU-style rotation).

All runs: rotating weights (2 GB pool), HIP graph replay, % of 960 GB/s, N x K = 14336 x 4096 / 4096 x 14336 / 14336 x 2048, two runs each (they agree to within 1 point except one LDS cell, M = 8, K = 2048, run 2: 28%). Every HIP result is checked against `F.linear` in FP32. Raw output: `results/7900xtx_windows/batch_hip/`.

| M | torch, pad 0 | torch, pad 8 | dot (R = 1) | dot + LDS | WMMA |
|---|---|---|---|---|---|
| 1 | 49 / 65 / 39 | 88 / 73 / 80 | 86 / 87 / 79 | **91 / 92 / 87** | 89 / 76 / 85 |
| 2 | 48 / 65 / 39 | 88 / 73 / 80 | 86 / 87 / 77 | **90 / 91 / 87** | 89 / 76 / 85 |
| 4 | 48 / 64 / 38 | 87 / 73 / 80 | 85 / 81 / 77 | **89 / 88 / 83** | 88 / 76 / 83 |
| 8 | 47 / 63 / 37 | 87 / 73 / 79 | 79 / 77 / 68 | 82 / 76 / 72 | **84 / 74 / 80** |
| 16 | 46 / 62 / 36 | 87 / 72 / 79 | 50 / 58 / 46 | 59 / 56 / 52 | **81 / 74 / 67** |

All HIP columns are unpadded. Run 1 shown; run 2 in the raw files.

1. Without padding and without tuning, the best HIP kernel at each M reaches 81 to 91% on the K = 4096 shape and 67 to 92% over all three, against 36 to 65% for the default path. Up to M = 4 it also beats the padded default path on every shape. At M = 8 it is within 3 points of it (ahead on two shapes); at M = 16 it is 6 and 12 points behind on the K = 4096 and K = 2048 shapes and 2 points ahead on 4096 x 14336.
2. The dot kernels lose speed as M grows, because every 16-byte W vector needs M reads of x. At M = 16 that is about 15 TB/s of x traffic at full DRAM speed, through L2 (dot) or LDS (dot + LDS); staging x in LDS did not fix it (59% at best). WMMA reuses each x element across 16 rows inside the instruction, which is why it is flat from M = 1 to 16.
3. Points 3 and 4 come from shorter exploratory runs (0.1 s per measurement, two repeats, 1 GB pool), not saved in `results/`. The first WMMA version (no rotation, one K step per loop) ran at 23 / 37 / 31% unpadded at M = 16 and 65 / 67 / 64% with a 16-byte pad: it reads 16 rows at the same column offset, one 8 KB stride apart, the same pattern as the Tensile kernel in section 8.3, and it hit the same penalty. Rotating each block's K start removed it (66 / 71 / 67% unpadded), the in-kernel equivalent of StaggerU in section 8.5. With the rotation on, padding no longer helps the WMMA kernel (81 / 71 / 75% at pad 8, M = 16).
4. Unrolling the WMMA K loop mattered as much as the rotation. With 2, 4 and 8 K steps per iteration, M = 16 gave 76 / 70 / 64, 79 / 71 / 66 and 80 / 74 / 67%; 16 steps collapsed M < 16 to about 37%.
5. In practice, on this card: for M <= 4 the LDS dot kernel, for M = 8 to 16 the WMMA kernel. Both need K to be a multiple of 1024, which holds for every Llama-3 linear layer.

## 11. llama.cpp HIP kernels at decode shapes

Sections 5 to 10 time torch and our own kernels. This section asks how llama.cpp's own MUL_MAT kernels do on the same card, with weights read from DRAM, for F16, Q8_0, Q4_0 and Q4_K at batch 1 to 16.

**Build** (llama.cpp commit `9835ebd`, 2026-12-26, source unmodified). The pip ROCm SDK (`rocm-sdk[devel]` 7.2.1, unpacked by `python -m rocm_sdk init` into `site-packages/_rocm_sdk_devel`) is a complete Windows HIP SDK with gfx1100 targets. From a VS 2026 x64 prompt, with `HIP_PATH` set to that folder, `HIP_PLATFORM=amd`, and its `bin` and `lib/llvm/bin` on `PATH`:

```
cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ^
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=%HIP_PATH% -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON ^
  -DCMAKE_CXX_FLAGS="-I<repo>/bench/msvc_shim"
cmake --build build-hip --target test-backend-ops llama-bench
```

The include flag is a local workaround for MSVC 14.51: its `<cmath>` adds constexpr `isgreater`, `isless` and four related overloads under `__clang__`, which HIP mode makes `__host__ __device__`, so they clash with clang's HIP math wrapper. `bench/msvc_shim/cmath` renames them around the real header. With it, `test-backend-ops test -o MUL_MAT -b ROCm0` passes 3940/3940 against the CPU backend.

**Harness.** `test-backend-ops perf` repeats one MUL_MAT node on the same weight, so any weight below the 96 MB Infinity Cache is timed from cache. `bench/ggml_mulmat_bw.cpp` builds one ggml graph holding 2 GB of distinct weight copies, each used once, as decode walks the layers, with x in F32 as llama.cpp keeps it. It checks the first output against a host FP32 product, warms up 0.3 s, and reports the median of 9 samples of at least 50 ms. GB/s counts the weight in its stored format plus x and y in F32. Kernel names come from the HIP runtime log (`AMD_LOG_LEVEL=3`). HIP graphs are on: `GGML_HIP_GRAPHS` defaults to ON at this commit (an earlier version of this note said off; the HIP log of a later run shows `hipGraphLaunch` calls from this harness too). Section 13.1 measures graphs on against off: under 1% at decode. Raw output: `results/7900xtx_windows/llamacpp/`. Two runs agree within 1.6 points on every cell.

% of 960 GB/s, N x K = 14336 x 4096 / 4096 x 14336 / 4096 x 4096 (run 1):

| Batch | F16 | Q8_0 | Q4_0 | Q4_K |
|---|---|---|---|---|
| 1 | 88 / 87 / 79 | 85 / 85 / 73 | 78 / 76 / 63 | 77 / 71 / 60 |
| 2 | 86 / 86 / 77 | 83 / 78 / 72 | 77 / 72 / 62 | 67 / 64 / 52 |
| 3 | 80 / 83 / 73 | 81 / 76 / 69 | 74 / 68 / 56 | 66 / 64 / 52 |
| 4 | 79 / 73 / 72 | 80 / 75 / 65 | 71 / 65 / 54 | 66 / 63 / 52 |
| 5 | 78 / 73 / 70 | 79 / 72 / 63 | 64 / 60 / 52 | 65 / 63 / 52 |
| 8 | 77 / 72 / 70 | 67 / 61 / 57 | 46 / 44 / 40 | 64 / 63 / 51 |
| 16 | 46 / 57 / 41 | 72 / 63 / 57 | 53 / 38 / 34 | 52 / 46 / 40 |

Kernels on 14336 x 4096, by batch:

| Type | Batch 1 | 2 to 3 | 4 to 8 | 16 |
|---|---|---|---|---|
| F16 | `mul_mat_vec_f` | `mul_mat_vec_f` | `mul_mat_f` | x converted to F16, then hipBLAS (`Cijk_Alik_Bljk_HB_MT64x64x32_MI16x16x16`) |
| Q8_0, Q4_0 | `mul_mat_vec_q` | `mul_mat_vec_q` | `mul_mat_vec_q` | `mul_mat_q` |
| Q4_K | `mul_mat_vec_q` | `mul_mat_q_few_wmma` | `mul_mat_q_few_wmma` | `mul_mat_q_few_wmma` |

Quantized types also run one kernel per call that quantizes x to Q8_1.

1. llama.cpp's F16 vector kernel does not show the 2 KB-stride penalty: 88 / 87 / 79% at batch 1 on unpadded rows, against 49 / 65% for torch on the same weights (section 10). It is within 3 to 5 points of our LDS kernel on the two large shapes.
2. The penalty appears where llama.cpp hands F16 to hipBLAS. At batch 16 on 14336 x 4096 the call takes 267 us against 159 us at batch 8, and reaches 46%, the same as torch unpadded at M = 16 (46%, section 10). The kernel is the `MT64x64x32` Tensile family of section 8.3.
3. Q4_K loses 10 points from batch 1 to batch 2 on the large shapes (77 to 67%), where it switches from the vector kernel to the WMMA tile kernel. Q8_0 and Q4_0 stay on the vector kernel to batch 8, and lose the most at batch 8 itself (Q4_0: 46 / 44 / 40%).
4. In bandwidth terms the quantized types are below F16, but they read less: at batch 1 on 14336 x 4096, F16 takes 139 us, Q8_0 76 us, Q4_0 and Q4_K 44 to 45 us. Q4 is 3.1x faster than F16 while its weight is 3.6x smaller.
5. The cache-hot numbers are not decode numbers. llama.cpp's own perf cases on 4096 x 14336 (`test-backend-ops perf -o MUL_MAT`, output in `test_backend_ops_perf_4096x14336.txt`) agree with this harness for F16 (112 MiB, larger than the cache: ratio 0.99 to 1.08). For the quantized types, whose weights fit in the cache, they report Q8_0 2.5x, Q4_0 2.1x and Q4_K 1.6x faster at batch 1 than with weights from DRAM (217%, 161% and 111% of DRAM peak by weight bytes alone).
6. The per-node floor is small: a 64 x 1024 F16 MUL_MAT costs 2.1 us per node in one ggml graph of 512 nodes (HIP graphs on, the default).

## 12. vLLM's ROCm skinny GEMM (wvSplitK) on gfx1100

vLLM routes FP16 and BF16 decode GEMMs on ROCm through `rocm_unquantized_gemm_impl` (`vllm/model_executor/layers/utils.py`, commit `c75d81d160`). On gfx11, for n tokens and an [m, k] weight:

- `wvSplitK` (`csrc/rocm/skinny_gemms.cuh`) when 0 < n <= 5, m == 1 or m > 8, k % 8 == 0, and the weight is contiguous or, on gfx11 only, has unit column stride (padded rows allowed).
- For 1 < n <= 5, `lmhead_skinny_guard_permits` keeps wvSplitK only when the weight is below the L3 size, read through amdsmi (fallback 256 MiB if amdsmi cannot be read). On a 7900 XTX that limit would be 96 MB.
- `LLMM1` (n == 1, k <= 8192) is tested after wvSplitK, so on gfx11 at n = 1 it does not run.
- Otherwise `F.linear`. `swmmac_gemm` (n = 5 to 8) is RDNA4 only.
- `maybe_pad_weight_avoid_cache_aliasing` pads gfx11 weight rows by one 128 B line (64 FP16) when the row is a multiple of 2 KB.

We have no Linux on this box, so we ran the kernels outside vLLM. `bench/vllm_skinny/build.bat` downloads `skinny_gemms.cuh` at that commit (nothing from vLLM is stored in this repo), compiles it with stand-in headers for its torch includes, and builds `vllm_skinny.dll` with one C entry point. `wvsplitk_launch.hip` repeats vLLM's host-side tile choice for wave32 FP16 (YTILE, UNRL and the sml_ / hf_ / big_ variant, from the per-CU row count and the LDS fit), with the CU count torch reports (48). `gemv_bandwidth.py --vllm-dll` times it next to torch and checks it against `F.linear`. Rotating 2 GB pool, HIP graph replay, two runs, which agree within 2 points except on 128256 x 4096 (up to 9 points). Raw output, with the kernel each case used: `results/7900xtx_windows/vllm_skinny/`.

% of 960 GB/s, run 1; pad = 64 FP16 per row, as vLLM pads on gfx11:

| N x K | torch, pad 0 | torch, pad 64 | wvSplitK n = 1, pad 0 | wvSplitK n = 2 to 5, pad 0 | wvSplitK n = 2 to 5, pad 64 |
|---|---|---|---|---|---|
| 14336 x 4096 | 47 to 51 | 83 to 85 | 92 | 87 to 89 | 91 to 94 |
| 4096 x 14336 | 63 to 64 | 66 to 67 | 92 | 90 to 91 | 92 to 93 |
| 14336 x 2048 | 37 to 39 | 71 to 72 | 88 | 80 to 83 | 87 to 88 |
| 128256 x 4096 | 48 to 52 | 77 to 85 | 87 | 85 to 94 | 87 to 88 |
| 4096 x 4096 | 79 to 80 | 74 to 75 | 83 | 74 to 80 | 84 to 86 |

1. wvSplitK does not need the pad: unpadded it reaches 80 to 92% on the shapes larger than the cache, where torch drops to 37 to 64%. vLLM's 128 B pad adds 1 to 7 points on the three layer shapes; on lm_head it changes the result by -8 to +2 points, within the run-to-run spread there.
2. At n = 1 to 4 it is level with our kernels of section 10 (dot + LDS: 91 / 92 / 87 at n = 1, 89 / 88 / 83 at n = 4; wvSplitK 92 / 92 / 88 and 87 / 90 / 80), not ahead.
3. With eager launches from Python it stays at 76 to 92% on the four large shapes.
4. The L3 guard works against this card. At n = 2 to 5 every Llama-3-8B layer above 96 MB (gate, up and down at 112 MiB, lm_head) would leave wvSplitK, which holds 85 to 94% there unpadded, for `F.linear`, which gave 47 to 64% unpadded and 66 to 85% with the pad. Whether amdsmi reports the 96 MB Infinity Cache as an L3 data cache on Linux, we could not check here; if it does not, the guard uses 256 MiB and only lm_head leaves.
5. The tile choice on this card: YTILE 2 at n = 1, YTILE 4 at n = 2 to 5 (UNRL 1 at n = 4), all the `sml_` variant, except 4096 x 14336 at n = 3 to 5, where x no longer fits in LDS and the `big_` variant runs.

### 12.1 In vLLM itself: v0.19.0 under WSL2, skinny GEMM on and off

The kernels above ran outside vLLM. This runs vLLM, with `VLLM_ROCM_USE_SKINNY_GEMM=1` and `=0`, on the same card under WSL2 (Ubuntu 24.04), the closest this box gets to Linux.

**Setup.** ROCm 7.2.4 user space, with `librocdxg` and the HSA runtime built from source as in section 13.5; PyTorch 2.10.0 and Triton 3.6.0 ROCm 7.2.4 wheels (Triton's bundled `libhsa-runtime64.so` replaced by the source-built one); vLLM v0.19.0 (`2a69949`) built from source with `PYTORCH_ROCM_ARCH=gfx1100`. v0.19.0 is the first release whose skinny path accepts gfx11 (`on_gfx9() or on_gfx1x()`); v0.16.0 tests `on_gfx9()` only, so there the flag does nothing on this card. Under WSL2 the GPU is reached through `/dev/dxg` and amdsmi finds no device, and vLLM detects ROCm only through amdsmi. A local patch (`results/7900xtx_windows/vllm_wsl_v0.19.0.patch`, 3 changes, +17/-2) falls back to torch for the platform check and the device name, and breaks an import cycle in a warning; it does not touch the GEMM path.

**Dispatch in v0.19.0** (`rocm_unquantized_gemm_impl`): with the flag on, FP16 and BF16 with k % 8 == 0 go to `wvSplitK` when m > 8 and 0 < n <= 4, else to `LLMM1` when n == 1 and k <= 8192, else to `F.linear`. This release has neither the L3 guard nor the gfx11 row pad of the commit studied above (`c75d81d160`), so point 4 above is not tested here.

**Run.** `bench/vllm_skinny_ab.py`: Llama-3-8B config, FP16, random weights (`load_format="dummy"`, nothing downloaded), `max_model_len` 1024, CUDA graphs on (vLLM's default; decode graphs captured for 1, 2, 4, 8 and more). A 128-token prompt, 129 tokens generated with `ignore_eos`; time per decode step = (t(129 tokens) - t(1 token)) / 128, so the prompt is left out. Batch 1, 2, 4 and 8, 3 repetitions per run, 3 runs per setting, the settings alternating; runs that overlapped other GPU or CPU load were thrown away and repeated (two). Raw: `results/7900xtx_windows/vllm_wsl/skinny{1,0}_pass{1,2,3}.*`.

**Kernels.** Eager mode, torch profiler, 9 tokens (`--check`, `vllm_wsl/kernel_check.txt`): at batch 1 with the flag on, the decode GEMMs run as `wvSplitK_hf_sml_<__half,32,2,16,8,2,1>` (904 calls), and the 128 hipBLASLt `Cijk_..._MT96x96x32` calls are the prompt (32 layers x 4 GEMMs). At batch 8 with the flag on, and at both batches with it off, every GEMM is the hipBLASLt kernel.

Median ms per decode step over 9 samples (min to max), and the DRAM bandwidth this implies for the 15.01 GB of weights read per step (section 13; the KV cache at 128 to 257 tokens adds under 0.1 GB):

| Batch | Skinny on | Skinny off | On faster by |
|---|---|---|---|
| 1 | 17.33 (16.93 to 19.20), 90% | 28.95 (28.35 to 31.79), 54% | 40% |
| 2 | 18.42 (17.66 to 18.88), 85% | 29.78 (29.11 to 30.46), 53% | 38% |
| 4 | 19.87 (19.23 to 20.82), 79% | 31.42 (31.11 to 32.80), 50% | 37% |
| 8 | 34.56 (33.17 to 35.55), 45% | 34.94 (34.59 to 36.25), 45% | 1% |

1. On gfx1100 the flag is worth 37 to 40% per decode step at batch 1 to 4 in v0.19.0, and the ranges do not overlap. At batch 8 both settings run the same kernel and agree within the spread.
2. With the flag on, batch-1 decode reaches 90% of DRAM peak, at the level of wvSplitK alone above (87 to 92%) and above llama.cpp's F16 decode in section 13 (18.6 ms, 84%, native Windows, different engine). With it off, `F.linear` on these unpadded 2 KB-stride weights gives 54%, in the range of the default path on the large shapes in sections 5 and 12 (37 to 64%).
3. Batch 2 to 4 cost 1.1 to 2.5 ms more than batch 1 with the flag on, and batch 8 doubles the step time: in v0.19.0, batch 5 and up leave the skinny path.
4. Not measured here: native Linux (WSL2 adds its own layer), real weights and the tokenizer, and the L3 guard of later commits, which this release does not have.

### 12.2 Is the bias added once?

A split-K kernel can pass every zero-bias test and still add the bias to each partial sum. `bench/vllm_skinny/wvsplitk_bias_check.cpp` runs the wvSplitK kernels of section 12 (`skinny_gemms.cuh` at `c75d81d160`, built under WSL2 with ROCm 7.2.4 by `wvsplitk_bias_check.sh`) with and without a bias, in the layouts vLLM passes: a zero bias, a per-row [M] bias (`Bx = M, By = 1`) and a per-token [N, M] bias (`Bx = M, By = N`). Six shapes: Llama-3-8B q/o, gate/up and down, Qwen2-7B q_proj (3584 x 3584) and k/v_proj (512 x 3584), which carry a bias, and an uneven one (M 4097, K 4104); batch 1 to 5; biases uniform in ±8. For each case it reports max |y_bias - (y_nobias + bias)|, which leaves out the dot-product rounding, and the error against an FP64 host product of the same FP16 inputs. Output: `results/7900xtx_windows/vllm_skinny/bias_check.txt`.

1. All 90 cases pass, in all three variants (`sml_`, `hf_` for the uneven M, `big_` for K = 14336 at batch 3 to 5). The first difference is at most 0.12, the FP16 rounding of outputs near 120, so a second bias (up to 8) would show. Against FP64 the error is at most 4.4e-4 of the largest output.
2. In these kernels K is split across the 32 lanes of a wave, reduced with DPP and shuffles, and the last lane adds the bias. vLLM's split across waves is `swmmacGemmSplitK` (gfx12 only): from the source, it sums the K shards from LDS and then adds the bias once. It was not run here.

## 13. llama-bench end to end: Llama-3-8B shape, F16 to Q4

Section 11 times llama.cpp's matrix kernels alone. This section runs the whole model with `llama-bench` (same build, commit `9835ebd`), to see how much of the kernel bandwidth reaches decode.

**Model.** No download: `bench/llama_random_gguf.py` writes a Llama-3-8B-shaped F16 GGUF with random weights. It takes the hyperparameters and the Llama-3 tokenizer from llama.cpp's own `models/ggml-vocab-llama-bpe.gguf` (32 layers, 4096 / 14336, 32 heads, 8 KV heads, vocabulary 128256) and streams the tensors to disk. `llama-quantize` then makes Q8_0, Q4_0 and Q4_K_M. Speed depends on the shapes and the formats, not on the weight values; the file sizes match the published Llama-3-8B GGUFs (Q4_K_M 4.58 GiB). Q4_K_M keeps `attn_v` and `ffn_down` in Q6_K, and Q4_0 and Q4_K_M keep `output` in Q6_K, as `llama-quantize` does for the real model.

**Runs.** `llama-bench -p 512 -n 128 -d 0,4096 -fa 0,1 -r 5 --prio 2`, all layers on the GPU, F16 KV cache, Ryzen 7 5800X3D. Four passes were made; in passes 1 and 2 another session and Xbox Game Bar were active on the machine, and several tests lost 25 to 83% (F16 prefill at depth 0: 596 against 3618 tok/s). Passes 3 and 4 (high priority, quiet machine) agree within 1% on decode and 3% on prefill, and the tables use their mean. All four passes are in `results/7900xtx_windows/llama_bench/`.

Decode (tg128), tokens per second, and the DRAM bandwidth this implies: bytes read per token = all weights except the embedding table (one row is read), plus the F16 KV cache at depth 4096 (0.54 GB):

| Format | Weights per token | Depth 0, FA off | Depth 0, FA on | Depth 4096, FA off | Depth 4096, FA on |
|---|---|---|---|---|---|
| F16 | 15.01 GB | 52.9 (83%) | 53.8 (84%) | 41.1 (67%) | 50.4 (82%) |
| Q8_0 | 7.97 GB | 90.2 (75%) | 93.1 (77%) | 60.6 (54%) | 82.5 (73%) |
| Q4_K_M | 4.62 GB | 130.0 (63%) | 135.8 (65%) | 76.6 (41%) | 115.8 (62%) |
| Q4_0 | 4.36 GB | 136.9 (62%) | 143.6 (65%) | 79.0 (40%) | 122.0 (62%) |

Prefill (pp512), tokens per second, FA off / on: F16 3618 / 3597, Q8_0 3742 / 3881, Q4_K_M 3643 / 3747, Q4_0 3803 / 3966 at depth 0; 2207 / 2805, 2257 / 2979, 2215 / 2907, 2279 / 2978 at depth 4096.

1. Decode at depth 0 reaches 84% of DRAM peak in F16, 77% in Q8_0 and 65% in Q4, each close to the low end of its matrix kernels at batch 1 in section 11 (F16 79 to 88%, Q8_0 73 to 85%, Q4_0 63 to 78%, Q4_K 60 to 77%). Most of the gap to the spec bandwidth is in the matrix kernels themselves, and the smaller formats lose more of it.
2. Above the time the weights would take at 960 GB/s, every format pays 2.4 to 3.0 ms per token (F16 18.6 against 15.6 ms; Q4_0 7.0 against 4.5 ms). Q4 reads 3.4x fewer bytes than F16 and is 2.7x faster.
3. Flash attention matters once the context grows. At depth 4096 it is worth 1.23x in F16, 1.36x in Q8_0, and 1.51x in Q4_K_M and 1.54x in Q4_0: with FA off, the Q4 models drop to 40 to 41% of DRAM peak. At depth 0 it gives 2 to 5%.
4. Prefill is close across formats, 3597 to 3966 tok/s at depth 0, so on this card prefill speed does not depend on the weight format. FA is worth 1.27 to 1.32x at depth 4096.

### 13.1 HIP graphs: launch cost is not the residual

Point 2 above leaves 2.4 to 3.0 ms per token above the time the weights take at 960 GB/s. To see how much of it is CPU launch cost, graphs were switched on and off in one binary. `GGML_HIP_GRAPHS` defaults to ON at this commit, so `build-hip` above already ran with graphs; a second build with the flag set explicitly (folder `build-hip-graphs`, same commit) was used for this test. The same binary runs with graphs on, and with graphs off when `GGML_CUDA_DISABLE_GRAPHS=1` is set, so the pair differs only in that switch; the two settings run back to back for each model. The HIP runtime log confirms graph launches with graphs on (64 `hipGraphLaunch` calls in a 16-token run) and none with them off. `llama-bench -p 0 -n 128 -d 0,4096 -fa 0,1 -r 5 --prio 2`, two passes; pass 2 reproduces the clean numbers above within 1%, while pass 1 ran 1 to 4% lower in both settings, with paired differences of -4.9 to +3.3% (raw: `graphs{on,off}_*`).

Pass 2, graphs on against off:

| Format | Depth 0, FA off | Depth 0, FA on | Depth 4096, FA off | Depth 4096, FA on |
|---|---|---|---|---|
| F16 | +0.5% | +0.4% | +0.4% | +0.5% |
| Q8_0 | +0.8% | +0.6% | +0.4% | +0.5% |
| Q4_K_M | +1.0% | +0.8% | +0.4% | +0.8% |
| Q4_0 | +1.0% | +0.5% | +0.7% | +0.6% |

1. HIP graphs save 35 to 103 us per token, at most 1%. Launch cost is not where the 2.4 to 3.0 ms goes: eager launches run ahead of the GPU, so the GPU rarely waits for the CPU at batch 1 on this machine.
2. What remains is mostly the matrix kernels themselves, which read DRAM at 60 to 88% of peak at batch 1 (section 11), plus the small ops between them.

### 13.2 Quantized KV cache

`-ctk` / `-ctv` set to F16, Q8_0 or Q4_0 (both the same), FA on (required for a quantized V cache), baseline build, two passes that agree within 2.2% (raw: `kv_*`). Tokens per second, mean of the two passes, and the change in time per token:

| Model | Depth 0: F16 / Q8_0 / Q4_0 KV | Depth 4096: F16 / Q8_0 / Q4_0 KV |
|---|---|---|
| F16 | 53.9 / 52.8 / 52.6 (-0.39, -0.44 ms) | 50.6 / 51.3 / 51.5 (+0.30, +0.36 ms) |
| Q4_K_M | 136.3 / 129.0 / 128.8 (-0.41, -0.43 ms) | 116.0 / 117.7 / 120.6 (+0.13, +0.33 ms) |
| Q4_0 | 142.6 / 136.3 / 136.7 (-0.32, -0.30 ms) | 121.4 / 127.7 / 128.9 (+0.41, +0.48 ms) |

1. A quantized KV cache costs 0.30 to 0.44 ms per token at depth 0, where there is little KV to read, and saves 0.13 to 0.48 ms at depth 4096. At 960 GB/s, reading 4096 tokens of Q8_0 or Q4_0 KV instead of F16 would save 0.26 or 0.40 ms, the same order as the measured savings.
2. At depth 4096 the F16 KV cache is 0.54 GB against 4.36 GB of Q4_0 weights; reading it takes about 0.56 ms of the 8.2 ms per token. KV reads are part of the cost of depth, but the weights still dominate decode at this context length.
3. For Q4 models on this card, a Q4_0 KV cache gains 4 to 6% at 4096 tokens and loses 4 to 6% at short context.

### 13.3 Where a quantized KV cache starts to pay

Section 13.2 measured only depth 0 and 4096. Interpolating linearly between them puts the break-even of a Q4_0 KV cache near 1.6k tokens for the Q4_0 model and near 2.3k for Q4_K_M. Here decode is measured at seven depths: `llama-bench -p 0 -n 64 -d 0,512,1024,1536,2048,3072,4096 -fa 1 -ctk X -ctv X -r 3 --prio 2`, baseline build, two passes, run with the CPU idle (raw: `kvdepth_*`). The passes agree within 4.6% (median 1.7%). With 64 generated tokens instead of 128, the depth-0 F16 numbers are 2% below section 13.2. Tokens per second, mean of the two passes, F16 / Q8_0 / Q4_0 KV, and the change in ms per token against F16 (positive: slower):

| Depth | Q4_0 model | ms vs F16 | Q4_K_M model | ms vs F16 |
|---|---|---|---|---|
| 0 | 139.8 / 130.1 / 133.1 | +0.54 / +0.36 | 133.3 / 126.6 / 125.9 | +0.40 / +0.44 |
| 512 | 136.0 / 134.6 / 132.2 | +0.07 / +0.21 | 130.9 / 123.2 / 124.1 | +0.48 / +0.42 |
| 1024 | 135.3 / 133.9 / 132.8 | +0.08 / +0.14 | 130.1 / 122.8 / 122.8 | +0.46 / +0.46 |
| 1536 | 135.2 / 131.6 / 131.7 | +0.20 / +0.19 | 127.3 / 121.6 / 121.3 | +0.37 / +0.39 |
| 2048 | 133.3 / 131.1 / 131.1 | +0.13 / +0.13 | 125.0 / 118.9 / 122.6 | +0.41 / +0.16 |
| 3072 | 130.0 / 127.5 / 128.1 | +0.15 / +0.12 | 121.7 / 119.3 / 120.9 | +0.17 / +0.06 |
| 4096 | 120.2 / 126.4 / 126.0 | -0.40 / -0.38 | 114.5 / 116.3 / 116.7 | -0.14 / -0.16 |

Q4_0 model, F16 KV, finer depths (one run, `-r 5`, stddev 0.2 to 1.5 tok/s, raw: `kvstep_q4_0_kvf16.*`):

| Depth | 3072 | 3328 | 3584 | 3712 | 3840 | 3968 | 4096 |
|---|---|---|---|---|---|---|---|
| tok/s | 130.0 | 127.9 | 127.3 | 127.4 | 123.3 | 124.0 | 120.5 |

1. On this card both quantized caches pay off only between 3072 and 4096 tokens, for both models. Up to 3072 they are slower than F16 or level with it. The linear estimate from two depths (1.6k to 2.3k) is too early.
2. The F16 cost of depth is not linear. For the Q4_0 model, going from depth 0 to 3072 adds 0.54 ms per token, close to the 0.43 ms that reading 3072 tokens of F16 KV takes at 960 GB/s; going from 3072 to 4096 adds another 0.63 ms, against 0.14 ms of extra bytes. The finer sweep shows two drops of about 3%, between 3712 and 3840 and between 3968 and 4096, rather than a smooth slope. The quantized caches grow smoothly over the same range.
3. The decode attention kernel is the same at depth 3072 and 4096 (`flash_attn_tile<128,128,1,4>` with `flash_attn_combine_results`, from the HIP runtime log). Its grid grows with the context: 52 x 8 blocks at 3072 and 66 x 8 at 4096, one block per 64-token KV tile and KV head. Why the cost rises in steps is not identified here; the HIP log gives no kernel times on Windows.
4. So the depth-4096 saving of a quantized cache in section 13.2 comes mostly from the F16 path getting slower past about 3.7k tokens, not from a constant overhead that the bytes saved must first pay back. For the Q4_0 model the penalty of a quantized cache falls from 0.36 to 0.54 ms at depth 0 to 0.07 to 0.21 ms from 512 to 3072 tokens; for Q4_K_M it stays at 0.37 to 0.48 ms up to 1536 tokens, then falls. Differences under about 0.2 ms are within the pass-to-pass spread.

`GGML_HIP_GRAPHS` defaults to ON at this commit, so `build-hip` (the baseline build in sections 11 and 13) runs with HIP graphs; section 13.1 shows that switching them off changes decode by under 1%.

### 13.4 The F16 steps: padding sets where, something outside the bytes sets how big

Three checks of the steps in section 13.3. All after a Windows update (build 26300.10253) and with the hypervisor on for WSL2; a control run of the section 13.3 setting (Q4_0 model, F16 KV, `-n 64`, depth 0 and 4096) gives 141.7 and 121.9 tok/s against 139.8 and 120.2 before, so the change does not slow decode (raw: `control_postupdate_*`).

**Which kernel each KV type runs.** From the HIP runtime log at `-d 3840` and `-d 4096`, all three KV types run the same decode kernel, `flash_attn_tile<128,128,1,4>`, specialized only by the KV type (`ggml_type` 1, 8 and 2 for F16, Q8_0 and Q4_0): at this commit the tile kernel reads quantized K and V as stored. The grid is the same for the three types at each depth, `{1,64,8}` at 3840 and `{1,66,8}` at 4096 (raw logs not kept: one 10 MB log per run).

**Padding.** `llama-bench -p 0 -n 16 -d 2048..4608 step 64 -fa 1 -r 5`, Q4_0 model, F16 and Q4_0 KV, two passes (median pass difference 0.5% and 0.3%; raw: `e2_*`). The KV cache length is padded to a multiple of 256, so with 16 generated tokens each depth attends over `n_kv = ceil((d + 16) / 256) * 256`. Within each padded length the time is flat (for example 123.2 to 123.8 tok/s at depths 3840 to 4032, all `n_kv` = 4096), and it moves only from one padded length to the next. Median ms per token over the four depths of each padded length, and the step from the previous one:

| n_kv | 2560 | 2816 | 3072 | 3328 | 3584 | 3840 | 4096 | 4352 | 4608 |
|---|---|---|---|---|---|---|---|---|---|
| F16 KV step (ms) | +0.031 | +0.058 | +0.112 | +0.040 | +0.069 | +0.111 | +0.222 | +0.163 | +0.042 |
| Q4_0 KV step (ms) | +0.018 | +0.041 | +0.005 | +0.070 | +0.026 | +0.032 | +0.070 | +0.016 | +0.017 |

Reading 256 more tokens of KV over 32 layers takes 0.035 ms in F16 and 0.010 ms in Q4_0 at 960 GB/s.

**Same KV cache, different weights.** `-n 16 -d 3072..4352 step 128 -r 5`, F16 KV, F16 and Q8_0 models, one run each (raw: `e8_*`). The attention work is identical for the three models (same KV length, heads and kernel); only the weights differ.

| Model | ms per token, 3072 to 4352 tokens of context |
|---|---|
| F16 | +0.37 |
| Q8_0 | +0.68 |
| Q4_0 (E2 data) | +0.56 |

1. Padding to 256 sets where the steps are: the time is flat within a padded length and moves only between them.
2. With F16 KV the step size is not constant: up to 2816 the steps cost 0.9 to 1.6 times the extra bytes, the steps into 3072 and 3840 about 3 times, the steps into 4096 and 4352 0.22 and 0.16 ms (6.3 and 4.6 times), and the next one (4608) 1.2 times. With Q4_0 KV no step is larger than 0.07 ms.
3. The same F16 attention costs 0.37 ms more over this range in the F16 model and 0.56 to 0.68 ms more in the Q4_0 and Q8_0 models. If the cost lived only in the attention kernel it would not depend on the weight format, so part of it seems to come from how the attention runs alongside the rest of the decode step (this is inferred from one run per model, not measured per kernel).
4. Kernel times would separate the two. rocprofv3 is not available on native Windows; under WSL2 the `rocprofiler-sdk` 1.1.0 of ROCm 7.2.4 aborts with `Found 0 rocprofiler agents and 2 HSA agents`, while HIP itself runs there.

### 13.5 The F16 steps follow the number of attention blocks

Two checks of what section 13.4 left open, in a separate copy of llama.cpp (same commit `9835ebd`, the clone used above stays unmodified). The patch adds two environment variables to `launch_fattn` in `ggml/src/ggml-cuda/fattn-common.cuh`: `GGML_FA_LOG` prints the launch choice when it changes, and `GGML_FA_PB` fixes `parallel_blocks` (capped at the number of KV tiles). Unset, the copy is the stock code. Patch: `results/7900xtx_windows/llama_bench/e4e6_llamacpp_exp.patch`.

**Launch choice.** Q4_0 model, `-p 0 -n 16 -r 1`, `n_kv` 3072 to 4608 (raw: `e4_*`). At decode the kernel splits each head's KV cache into tiles of 64 tokens (`nbatch_fa`) and gives each block a share of the tiles; the 8 KV heads make 8 output tiles. The HIP occupancy query reports 11 blocks per WGP, so 48 x 11 = 528 blocks count as one wave, and the loop that picks `parallel_blocks` stops at the best fill of that wave:

| n_kv | 3072 | 3328 | 3584 | 3840 | 4096 | 4352 | 4608 |
|---|---|---|---|---|---|---|---|
| KV tiles | 48 | 52 | 56 | 60 | 64 | 68 | 72 |
| `parallel_blocks` | 48 | 52 | 56 | 60 | 64 | 66 | 66 |
| blocks (x 8 heads) | 384 | 416 | 448 | 480 | 512 | 528 | 528 |
| wave fill | 72% | 78% | 84% | 90% | 96% | 100% | 100% |

The choice is the same for F16 and Q4_0 KV at every length. Up to 4096 each block reads one tile; from 4352 the count stops at 66 and some blocks read two.

**Fixed `parallel_blocks`.** Same model, `-p 0 -n 16 -r 5`, the same seven lengths, arms default, 32 and 48, F16 and Q4_0 KV, six passes; within a pass the arms run one after the other in about two minutes (raw: `e6_*`). Passes with any point above 9.5 ms are left out as disturbed (other jobs started on the machine during some of them), which leaves 4 to 6 passes per arm. Median ms per token, and the rise from 3072 to 4352 computed within each pass:

| F16 KV | 3072 | 4352 | 4608 | rise 3072 to 4352 (range) |
|---|---|---|---|---|
| default | 7.781 | 8.372 | 8.571 | +0.553 (+0.45 to +0.80) |
| `parallel_blocks` 32 | 7.770 | 7.977 | 8.078 | +0.199 (+0.12 to +0.24) |
| `parallel_blocks` 48 | 7.884 | 8.104 | 8.183 | +0.214 (-0.07 to +0.52) |

With Q4_0 KV the rise is +0.184 ms by default and +0.091 ms with 32. Reading 1,280 more tokens of F16 KV over 32 layers takes 0.175 ms at 960 GB/s.

**Kernel times under WSL2.** rocprofv3 now runs under WSL2 with a source build: rocprofiler-sdk 1.6.0 with its WSL agent, and `librocdxg` plus the HSA runtime built from the same `rocm-systems` tree, so that their headers match (the stock `librocdxg` 1.2.2 corrupts the heap with the newer SDK). The Linux build of the same commit, compiled by the clang of ROCm 7.2.4, gets 6 blocks per WGP from the occupancy query and launches 36 blocks per head at every length, so each block reads several tiles. There the decode attention kernel takes 0.687, 0.704, 0.747, 0.800 and 0.835 ms per token at `n_kv` 3328 to 4352 (F16 KV), a rise of 0.148 ms for 0.140 ms of extra bytes, and the other kernels stay at 7.5 to 7.7 ms per token in total (raw: `e7_wsl_*`). Decode under WSL2 is slower and noisier than on Windows (91 to 103 tok/s, about 3 ms per token outside the kernels), so these runs are used for kernel times only.

**Ubatch size.** Unmodified build, Q4_0 model, F16 KV, `-p 0 -n 16 -r 5`, the same seven lengths at `-ub` 256, 512 and 1024, two passes (raw: `ub_*`). The rise from 3072 to 4352 is 0.57 and 0.67 ms at 256, 0.98 and 0.55 ms at 512, and 0.68 ms at 1024 (the other pass at 1024 has an outlier at 3072 and is left out), against 0.553 ms for the default in the six passes above. The ubatch size only splits the prompt; at decode each step is one token, and within the noise of two passes the rise does not move with it.

1. The steps follow the number of blocks. With `parallel_blocks` fixed, the F16 cost rises at about the rate of the extra bytes (+0.20 ms against 0.175 ms); with the default choice, which adds blocks as the context grows, it rises about three times as fast. The WSL2 build, which keeps the block count fixed, shows the same: its attention kernel rises with the bytes.
2. Fixing `parallel_blocks` at 32 costs nothing at 3072 (7.770 against 7.781 ms) and is 4.7% faster at 4352 and 5.8% faster at 4608, on this card, this model shape and this commit.
3. Why more blocks cost more is not measured. The 11 blocks per WGP come from the occupancy query, not from the hardware, and more blocks also mean more partial results to combine afterwards. The dependence on the weight format in section 13.4 was not tested again.

### 13.6 Where the extra time goes: the F16 tile kernel past 480 blocks

Section 13.5 left open why more blocks cost more. The obvious candidate is the second kernel: with `parallel_blocks` > 1, each block writes a partial result and `flash_attn_combine_results` merges them, so its cost grows with the block count. Two checks, with the patched copy of section 13.5.

**Tile and combine kernels apart.** The patched copy built under WSL2 (ROCm 7.2.4, as in section 13.5), rocprofv3 kernel trace, Q4_0 model, `-p 0 -n 16 -r 1`, `n_kv` 3072 to 4608, two passes (summaries: `e9_*`, `e9b_*`). Two arms: `GGML_FA_PB=36`, and `GGML_FA_PB=66`, which with the cap at the number of KV tiles gives exactly the Windows choice of section 13.5 (48, 52, 56, 60, 64, 66, 66; the log confirms it in every run). In the first pass the Q4_0 runs of the second arm overlapped other GPU load (all other kernels 9 to 15 ms per token instead of 6.8) and are left out. Time per token of the decode attention kernel (`flash_attn_tile<128,128,1,4>`, 32 layers); F16 rows are the mean of the two passes, Q4_0 rows the second pass:

| n_kv | 3072 | 3328 | 3584 | 3840 | 4096 | 4352 | 4608 |
|---|---|---|---|---|---|---|---|
| blocks, Windows choice | 384 | 416 | 448 | 480 | 512 | 528 | 528 |
| F16 KV, 36 blocks per head (us) | 624 | 664 | 693 | 730 | 779 | 823 | 857 |
| F16 KV, Windows choice (us) | 627 | 665 | 707 | 759 | 1119 | 1273 | 1307 |
| Q4_0 KV, 36 blocks per head (us) | 581 | 624 | 622 | 628 | 667 | 675 | 753 |
| Q4_0 KV, Windows choice (us) | 575 | 545 | 561 | 557 | 631 | 657 | 663 |

The combine kernel takes 167 to 202 us per token in every clean run, in both arms and for both KV types. The two tile kernels use nearly the same resources: 128 VGPRs for F16 and 136 for Q4_0, 128 SGPRs and 10,752 bytes of LDS for both (`e9_wsl_kernel_resources.txt`).

**A cap below the jump, on Windows.** Native Windows build, Q4_0 model, `-p 0 -n 16 -r 5`, the same lengths, arms default, `GGML_FA_PB=60` and `GGML_FA_PB=32`, four passes with the arms one after the other (raw: `e10_*`; one point of one pass at 32 is above 9.5 ms). Capped at 60, the copy launches at most 480 blocks and is identical to the default up to 3840, where the two arms agree within 0.03 to 0.08 ms. Median ms per token with F16 KV:

| | 3072 | 3840 | 4096 | 4352 | 4608 | step into 4096 | step into 4352 |
|---|---|---|---|---|---|---|---|
| default | 7.711 | 7.909 | 8.138 | 8.312 | 8.378 | +0.229 | +0.174 |
| capped at 60 | 7.669 | 7.883 | 7.992 | 8.001 | 8.074 | +0.108 | +0.009 |
| fixed at 32 | 7.603 | 7.738 | 7.821 | 7.883 | 8.023 | +0.083 | +0.062 |

With Q4_0 KV the three arms stay within about 0.05 ms of each other at every length (`e10_summary.txt`).

1. The combine step is not where the time goes: it stays at about 0.18 ms per token whatever the block count.
2. The extra time is in the F16 tile kernel once it launches 512 or more blocks. Up to 480 blocks the Windows choice costs 1 to 29 us per token more than 36 blocks; at 512 and 528 it costs 340 and 450 us more. The Q4_0 kernel shows no such jump at the same block counts.
3. On Windows, capping `parallel_blocks` at 60 removes the step into 4352 and halves the one into 4096: decode at 4352 is 0.31 ms (3.7%) faster than the default. Fixing it at 32 is faster again in this run, also at 3072 (by 0.11 ms, where section 13.5 found no difference).
4. The cause of the jump is not shown. It is not a smaller residency for the F16 kernel, since the Q4_0 kernel uses more registers and the same LDS and has no jump; a guess is the F16 kernel's 3.6 times larger KV reads when 512 or more blocks run together, which would need memory counters to check.

### 13.7 Long context: the F16 cost up to 32k, and `parallel_blocks` 32

Sections 13.3 to 13.6 stop at 4608 tokens. This sweep runs to 32k, with the default choice and with `parallel_blocks` fixed at 32, for F16, Q8_0 and Q4_0 KV. Patched copy of section 13.5, native Windows, Q4_0 model, `llama-bench -p 0 -n 16 -d 0,4080,8176,...,32752 -fa 1 -r 3 --prio 2` (each depth plus the 16 generated tokens ends on a multiple of 4096), two passes per arm (raw: `ctx_pb{def,32}_kv{f16,q8_0,q4_0}_rep{1,2}.*`). One F16 run at 32 stopped with an access violation in `amdhip64_7.dll` and was run again. `GGML_FA_LOG` with the default choice (`ctx_falog_kvf16.log`): `parallel_blocks` 64 (512 blocks) at `n_kv` 4096, and 66 (528 blocks, the cap of section 13.5) from 8192 to 32768.

Mean ms per token over 2 passes x 3 repetitions (the first repetition at each depth runs 0.3 to 0.5 ms slow and is included):

| Depth | F16, default | F16, 32 | Q8_0, default | Q8_0, 32 | Q4_0, default | Q4_0, 32 |
|---|---|---|---|---|---|---|
| 0 | 6.996 | 7.074 | 7.371 | 7.474 | 7.377 | 7.466 |
| 4080 | 8.117 | 7.712 | 7.939 | 7.921 | 7.823 | 7.910 |
| 8176 | 9.223 | 8.329 | 8.381 | 8.509 | 8.298 | 8.342 |
| 12272 | 10.184 | 8.906 | 8.843 | 8.780 | 8.589 | 8.908 |
| 16368 | 11.435 | 9.528 | 9.257 | 9.187 | 8.989 | 9.020 |
| 20464 | 12.381 | 10.098 | 9.635 | 9.537 | 9.322 | 9.562 |
| 24560 | 13.177 | 10.691 | 10.025 | 9.902 | 9.619 | 9.853 |
| 28656 | 14.361 | 11.978 | 10.464 | 10.401 | 9.995 | 10.221 |
| 32752 | 15.107 | 11.921 | 10.924 | 10.703 | 10.272 | 10.567 |

Cost of the context, ms(depth) - ms(0), at 32752 tokens, against the time to read the KV cache once at 960 GB/s (4.29 GB in F16, 2.28 GB in Q8_0, 1.21 GB in Q4_0): F16 8.11 (default) and 4.85 (32) against 4.47 ms; Q8_0 3.55 and 3.23 against 2.37 ms; Q4_0 2.90 and 3.10 against 1.26 ms.

1. With the default choice the F16 cache costs 1.8 times its bytes at 32k; with `parallel_blocks` 32 it costs 1.08 times, and decode at 32752 tokens is 21% faster (11.92 against 15.11 ms). From 8k on, the gain grows with the context: 0.89 ms at 8176, 1.91 at 16368, 3.19 at 32752. The 528 blocks of the default choice stay in the range where section 13.6 found the F16 tile kernel slow.
2. With the default choice, the F16 context costs more than the whole model at depth 0 (7.0 ms) from about 28k tokens. With 32, or with a quantized cache, it does not within 32k.
3. For the quantized caches the two choices differ by 0.1 to 0.3 ms either way, within the spread of these runs. Q4_0 KV is the fastest from 8k on (10.27 ms at 32752 against 11.92 for F16 with 32), but costs 2.4 to 2.6 times its bytes, so most of its time is not reading the cache.
4. Compared with F16 at 32, a quantized cache no longer pays at 4080 (7.92 and 7.82 against 7.71 ms) is level at 8176 and pays from about 12k; with the default choice Q8_0 is already ahead at 4080, as in section 13.3.
5. Not explained: F16 with 32 rises 1.29 ms from 24560 to 28656 and then stays flat to 32752, in both passes (pass 1: 11.93 and 11.95 ms; pass 2: 12.02 and 11.90 ms); its other steps are 0.57 to 0.64 ms. The default F16 arm (steps of 0.75 to 1.25 ms) and the quantized caches show no such step.

### 13.8 Q8_0 in the trace, and the bytes the F16 kernel fetches

Two checks of what section 13.6 left open: whether the F16 jump at 512 blocks scales with the bytes per block (a Q8_0 cache has about half the bytes of F16, with the same kernel specialization and the same grid), and whether the F16 kernel reads more bytes when it runs more blocks. Patched copy under WSL2 as in section 13.6, Q4_0 model, `-p 0 -n 16 -r 1`, `GGML_FA_PB` 36 and 66 (the Windows choice). Script, summariser and summary: `e11_wsl_run.sh`, `e11_wsl_sum.py`, `e11_wsl_q8_trace_fetch_size.txt`.

**Trace.** rocprofv3 kernel trace, two passes, which agree within 2.5% on every tile time. Q8_0 at the seven lengths of section 13.6, and F16 and Q4_0 again at the three lengths where the Windows choice launches 480, 512 and 528 blocks, in the same session. All three KV types run `flash_attn_tile<128,128,1,4>`. The other kernels take 7.1 to 7.8 ms per token in this session, against 6.4 to 6.7 ms in section 13.6, and the F16 tile times are 11 to 13% higher at 36 per head, so only the rows of this session are compared with each other. Median of the two passes, decode tile kernel, us per token (32 layers), and the share of 960 GB/s for the K and V bytes:

| n_kv | blocks, Windows choice | F16, 36 / 66 per head | Q8_0, 36 / 66 | Q4_0, 36 / 66 |
|---|---|---|---|---|
| 3072 | 384 | | 732 / 679 | |
| 3328 | 416 | | 762 / 685 | |
| 3584 | 448 | | 768 / 700 | |
| 3840 | 480 | 803 / 823 (65% / 64%) | 771 / 717 (36% / 39%) | 705 / 629 (21% / 23%) |
| 4096 | 512 | 868 / 1226 (64% / 46%) | 842 / 840 (35% / 35%) | 747 / 711 (21% / 22%) |
| 4352 | 528 | 908 / 1421 (65% / 42%) | 850 / 860 (37% / 37%) | 762 / 739 (22% / 23%) |
| 4608 | 528 | | 868 / 868 | |

**Fetched bytes.** One pass with `--pmc FETCH_SIZE` at the three lengths, both arms, all three KV types. `FETCH_SIZE` sums the GL2C to EA read requests, so it counts what leaves L2, including reads the 96 MB Infinity Cache serves. `WRITE_SIZE` could not be collected (the run aborted), and counter collection runs one dispatch at a time, so these runs give bytes only. MB per token over 32 layers:

| n_kv | KV | K + V bytes | tile kernel fetch, 36 / 66 per head | combine fetch, 36 / 66 |
|---|---|---|---|---|
| 3840 | F16 | 503.3 | 504.4 / 504.4 | 19.3 / 32.0 |
| 4096 | F16 | 536.9 | 538.0 / 538.1 | 19.3 / 34.2 |
| 4352 | F16 | 570.4 | 571.5 / 571.8 | 19.3 / 35.2 |
| 4096 | Q8_0 | 285.2 | 286.4 / 295.0 | 19.3 / 34.2 |
| 4352 | Q8_0 | 303.0 | 304.3 / 316.7 | 19.3 / 35.2 |
| 4096 | Q4_0 | 151.0 | 152.2 / 152.3 | 19.3 / 34.2 |

1. The F16 tile kernel fetches the K and V bytes once, within 0.3%, with 288 blocks and with 512 or 528. The jump is the same bytes taking 1.41 and 1.57 times longer, not extra reads.
2. Q8_0 does not sit between F16 and Q4_0. Up to 480 blocks the Windows choice makes Q8_0 54 to 77 us faster than 36 per head, as for Q4_0; at 512 and 528 blocks the two arms are level (-2 and +10 us). Going from 480 to 512 blocks, the Windows choice loses 339 us against 36 per head with F16, 52 us with Q8_0 and 40 us with Q4_0, while the bytes per block are in the ratio 2 : 1.06 : 0.56. All three types lose something past 480 blocks, but the F16 loss is 6.5 to 8.5 times the others, far more than its bytes.
3. The step is therefore in the F16 path of the kernel, not in the memory system alone. With 36 per head the F16 kernel holds 64 to 65% of 960 GB/s in this session, Q8_0 35 to 37% and Q4_0 21 to 22%, so only F16 is near the bandwidth the card delivers here; how the F16 loads are scheduled with 512 or more blocks is not measured.
4. Q8_0 is the one type whose tile kernel fetches more with the Windows choice: 3% more at 512 blocks and 5% more at 528 (F16 and Q4_0: under 0.3%). The combine kernel reads 19 MB per token with 36 per head and 32 to 35 MB with the Windows choice, the partial results, for all three types.

### 13.9 The F16 step block by block, wave counters, and how the tile kernels load K and V

Section 13.8 shows the F16 tile kernel reads the same bytes with 480 and 512 blocks and still takes longer. Two follow-up questions from the forum thread: does the time rise gradually or jump at one grid size, and does the F16 kernel load K and V differently from the quantized ones? Patched copy under WSL2 as in section 13.8, Q4_0 model, `-p 0 -n 16 -d 3968 -r 1` (n_kv 4096), `GGML_FA_PB` 58 to 66, F16 and Q8_0 KV. Script, summariser and summary: `e12_wsl_run.sh`, `e12_wsl_sum.py`, `e12_wsl_pb_sweep_counters.txt`; instruction counts: `e12_wsl_isa.sh`, `e12_tile_isa_loads.txt`.

**Sweep.** rocprofv3 kernel trace, two passes. Blocks = 8 heads x `parallel_blocks`; at n_kv 4096 the kernel caps it at 64 per head (64 tokens per block), so 64, 65 and 66 all launch 512 blocks and serve as repeats. Decode tile kernel, us per token (32 layers), median of the two passes, and the share of 960 GB/s for the K and V bytes:

| Blocks | F16 | step | Q8_0 | step |
|---|---|---|---|---|
| 464 | 857.0 (65%) | | 750.3 (40%) | |
| 472 | 880.0 (64%) | +23.0 | 762.2 (39%) | +11.9 |
| 480 | 900.8 (62%) | +20.8 | 799.9 (37%) | +37.7 |
| 488 | 895.7 (62%) | -5.1 | 763.2 (39%) | -36.7 |
| 496 | 962.0 (58%) | +66.4 | 761.3 (39%) | -1.9 |
| 504 | 1055.5 (53%) | +93.4 | 785.2 (38%) | +23.9 |
| 512 (64, 65, 66 per head) | 1154.5 / 1134.8 / 1120.3 (48 to 50%) | +99.1 | 815.0 / 779.1 / 760.3 (36 to 39%) | +29.8 |

1. The two passes differ by up to 9% on one setting (F16 at 488 blocks: 934 and 857 us), so steps under about 40 us are within the spread.
2. F16 is flat from 464 to 488 blocks (+39 us over 24 blocks) and then rises over three steps, 496, 504 and 512, by 259 us in all. It is a ramp that starts after 488 blocks, not a single jump at 512.
3. Q8_0 stays within 750 to 815 us at every block count.

**Counters.** One rocprofv3 run per counter group (`SQ_WAVES SQ_WAVE_CYCLES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE`, `SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_INST_CYCLES_VMEM SQ_INSTS_TEX_LOAD`, `GL2C_HIT GL2C_MISS GL2C_MC_RDREQ TA_TA_BUSY`) at 464, 480, 496, 504 and 512 blocks; all collected under WSL2. Median per tile dispatch (one layer), 464 against 512 blocks:

| Counter | F16 464 | F16 512 | change | Q8_0 464 | Q8_0 512 | change |
|---|---|---|---|---|---|---|
| `SQ_WAVES` | 1856 | 2048 | +10.3% | 1856 | 2048 | +10.3% |
| `SQ_WAVE_CYCLES` per wave | 32,478 | 33,364 | +2.7% | 33,534 | 31,963 | -4.7% |
| `GRBM_GUI_ACTIVE` | 72,900 | 84,100 | +15.4% | 74,690 | 74,110 | -0.8% |
| `SQ_WAVE_CYCLES` / `SQ_BUSY_CYCLES` | 34.6 | 32.0 | -7.5% | 34.3 | 34.5 | +0.6% |
| `GL2C_MC_RDREQ` | 131,300 | 131,400 | +0.08% | 70,130 | 72,000 | +2.7% |
| L2 hit rate | 9.2% | 9.7% | | 58.6% | 58.1% | |
| `SQ_WAIT_ANY` / `SQ_WAVE_CYCLES` | 0.862 | 0.871 | | 0.748 | 0.752 | |
| `TA_TA_BUSY` | 2.93 M | 3.39 M | +15.7% | 2.34 M | 2.34 M | 0% |

1. DRAM read requests are the same with 464 and 512 blocks (+0.08%), and each is 128 bytes (16.78 MB of K and V per layer / 131,400 requests = 127.7 B), so the bytes are read once, as `FETCH_SIZE` showed in section 13.8. The L2 hit rate does not change either.
2. Each F16 block covers 9% fewer tokens at 512 blocks than at 464 (64 against 70.6), yet each F16 wave lives 2.7% longer, so its time per token rises by about 13%. Q8_0 waves get 4.7% shorter, about in line with their 9% less work.
3. For F16 the GPU is busy 15% longer per dispatch with counters on (`GRBM_GUI_ACTIVE`), against 37% longer in the trace (26.0 to 35.5 us per dispatch). Counter collection runs one dispatch at a time, so the two are not the same measurement; both rise for F16 and not for Q8_0.
4. F16 waves spend 86 to 87% of their cycles waiting (`SQ_WAIT_ANY`), Q8_0 75 to 76%, at every block count. The texture addresser (`TA_TA_BUSY`) is 16% busier at 512 blocks for F16 and unchanged for Q8_0.
5. `SQ_INSTS_TEX_LOAD` is 0 for both: on gfx11 the `global_load` instructions are not counted there. The VMEM issue counter was therefore not measured.
6. Reading: at 496 and more blocks, each F16 wave takes longer per byte, with the same DRAM requests and the same L2 hit rate, and the texture-address path gets busier. The rise is gradual over the last three steps, so it grows with the number of live blocks rather than appearing at one count. What saturates is not identified by these counters.

**How the kernels load K and V.** The decode kernels, `flash_attn_tile<128, 128, 1, 4, false, false, T, T, false, false>`, were taken out of `libggml-hip.so` (`roc-obj`) and disassembled (`llvm-objdump`). In the source (`fattn-common.cuh`, commit `9835ebd`) F16 goes through `flash_attn_load_tile_impl<..., half2, half2>`, plain 16-byte copies, and Q8_0 and Q4_0 through `flash_attn_load_tile_dequant`, which reads the blocks and writes F16 into the shared tile. Static counts in the kernel bodies:

| Kernel | K and V loads from memory | Bytes per lane per load | Instructions | VGPR | Spills |
|---|---|---|---|---|---|
| F16 | 16 x `global_load_b128` | 16 for 8 values | 1367 | 128 | 0 |
| Q8_0 | 16 x `global_load_b64` + 16 x `global_load_u16` (scales) | 10 for 8 values | 2106 | 130 | 0 |
| Q4_0 | 16 x `global_load_b64` + 16 x `global_load_u16` (scales) | 10 for 16 values | 2180 | 129 | 0 |

The three kernels write the same shared tile (16 `ds_store_b128` each) and run the same dot products from it (56 `ds_load_b128`, 32 `ds_load_2addr_b64`). They differ in the load: F16 issues half as many memory instructions, each 16 bytes wide, back to back, while Q8_0 and Q4_0 interleave 8-byte and 2-byte loads with the conversion (the Q8_0 kernel has 54% more instructions). This is a static count, not a measurement; it is consistent with F16 being the only type with more requests in flight per wave, and with only F16 slowing as the number of blocks grows, but it does not show it.
