# amd-ai-tuning

Benchmarks and tuning for AI workloads on AMD GPUs, starting with consumer Radeon cards.

This project is inspired by [zagitta/gpu-unlock](https://github.com/zagitta/gpu-unlock), which removes the half-rate cap NVIDIA places on FP16/BF16/TF32 tensor math with FP32 accumulation on GeForce cards.
The first question here is whether AMD consumer cards have a similar cap.
On the RX 7900 XTX (RDNA3), they do not: WMMA with FP32 accumulation issues at the same rate as WMMA with 16-bit accumulation.
The work therefore moves to what can actually be tuned: clocks and power, GEMM library selection, and kernels.

## Findings

One line per result, with its measured effect. Each links to the section with the tables, raw files and method.

1. **No FP32-accumulation cap on Radeon.** WMMA with FP32 accumulation issues at the same rate as 16-bit accumulation on RDNA3 (RX 7900 XTX, 120 TFLOPS) and RDNA4 (R9700, 165 TFLOPS). See [Cards](#cards).
2. **MI300X FP32 is real FP32.** 115 to 120 TFLOPS at a relative error of about 1e-6 against FP64; `allow_tf32=True` gives 310 TFLOPS at 7.7e-4, and only when set on purpose. [MI300X §3](notes/mi300x_devcloud.md#3-fp32-is-it-real-fp32)
3. **The fast weight layout flips between cards.** `F.linear` (TN) is fast on the MI300X, where `x @ w` (NN) is up to 1.8x slower; on the 7900 XTX, NN is 1.2 to 1.7x faster. [Weight layout](#weight-layout-tn-vs-nn)
4. **The default batch-1 GEMV on the 7900 XTX reaches only 30 to 50% of DRAM bandwidth** once the weight is larger than the 96 MB Infinity Cache. On those K = 4096 shapes, TunableOp reaches 85 to 89% and a simple one-wave-per-row HIP kernel 87 to 92%. [7900 XTX §5](notes/7900xtx_windows.md#5-batch-1-gemv-bandwidth)
5. **That gap costs about 30% of Llama-3-8B decode speed**, and HF `generate()` hides it: TunableOp gives 1.37x in a forward loop and nothing in `generate()`. [7900 XTX §6](notes/7900xtx_windows.md#6-batch-1-decode-where-the-gemv-gain-shows)
6. **The cause is the row stride.** When the weight row stride is a multiple of 2 KB (every Llama-3-8B layer), rocBLAS runs one Tensile kernel (`MT64x64x32`) with StaggerU off, and its bandwidth halves. The same holds at batch 2 to 16, and forcing the same solution with StaggerU on (SU32) lifts the unpadded case from 55 to 89%. A 16-byte pad is enough (+30% decode on 16 layers, 23 MiB for the whole model, paid back after about 45 tokens); a larger pad can be worse, since what counts is the stride's power-of-two alignment. [7900 XTX §8](notes/7900xtx_windows.md#8-row-stride-map-which-strides-slow-the-default-gemv), [§8.3](notes/7900xtx_windows.md#83-the-kernel-behind-it-one-tensile-gemm-without-staggeru), [§8.4](notes/7900xtx_windows.md#84-small-batches-the-penalty-does-not-go-away), [§8.5](notes/7900xtx_windows.md#85-staggeru-alone-two-solutions-that-differ-only-in-su), [§8.6](notes/7900xtx_windows.md#86-what-the-pad-costs-memory-time-and-against-tuning)
7. **TunableOp results differ from run to run because it tunes with the weight in cache.** Each saved CSV replays within 1 point, but three tuning runs gave 51 to 79% on 4096 x 4096. With `PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE` above the cache size, the runs agree within 1 point. [7900 XTX §9](notes/7900xtx_windows.md#9-tunableop-why-tuned-runs-differ-and-how-to-make-them-stable)
8. **Hand-written HIP kernels hold DRAM speed at batch 1 to 16 without padding or tuning**: 81 to 91% on 14336 x 4096 (dot2 kernels up to batch 4, WMMA above), against 46 to 49% for the default path. Our first WMMA kernel hit the same 2 KB-stride penalty as Tensile, and a StaggerU-style rotation fixed it. [7900 XTX §10](notes/7900xtx_windows.md#10-small-batch-hip-gemv-batch-1-to-16-without-padding-or-tuning)
9. **llama.cpp's own kernels, with weights from DRAM**: its F16 vector kernel avoids the 2 KB-stride penalty (88% at batch 1 on 14336 x 4096), until batch 16 hands F16 to hipBLAS and the same Tensile kernel drops it to 46%. `test-backend-ops perf` times quantized weights from cache and reports Q8_0 2.5x and Q4_0 2.1x faster than decode sees at batch 1. Built on Windows from the pip ROCm SDK. [7900 XTX §11](notes/7900xtx_windows.md#11-llamacpp-hip-kernels-at-decode-shapes)
10. **vLLM's wvSplitK skinny GEMM, built standalone on Windows**, holds 80 to 92% unpadded at batch 1 to 5, level with our kernels; its weight-size guard would send the 112 MiB Llama-3-8B layers at batch 2 to 5 to `F.linear` (47 to 64% unpadded) if amdsmi reports the 96 MB Infinity Cache as L3. [7900 XTX §12](notes/7900xtx_windows.md#12-vllms-rocm-skinny-gemm-wvsplitk-on-gfx1100). In vLLM v0.19.0 itself, under WSL2 (local patch for device detection only), `VLLM_ROCM_USE_SKINNY_GEMM=1` makes FP16 decode 37 to 40% faster at batch 1 to 4 (17.3 against 29.0 ms per step at batch 1, 90% of DRAM peak); at batch 8 both settings run hipBLASLt. [§12.1](notes/7900xtx_windows.md#121-in-vllm-itself-v0190-under-wsl2-skinny-gemm-on-and-off) With a nonzero bias it adds the bias once in all 90 cases checked (batch 1 to 5, [M] and [N, M] bias, all three variants). [§12.2](notes/7900xtx_windows.md#122-is-the-bias-added-once)
11. **llama-bench end to end** (Llama-3-8B shape, random weights generated locally): decode at batch 1 reaches 84% of DRAM peak in F16 (53.8 tok/s), 77% in Q8_0 and 65% in Q4 (136 to 144 tok/s), close to the low end of each format's matrix kernels; flash attention is worth 1.5x for Q4 decode at 4096 tokens of context. HIP graphs save at most 1% per token, so launch cost is not the gap; a Q4_0 KV cache gains 4 to 6% at 4096 tokens and loses 4 to 6% at short context, and a seven-depth sweep puts its break-even between 3072 and 4096 tokens, where the F16 cache's cost rises in steps; the steps follow the KV padding to 256 tokens, and near 4k they cost about 5 to 6 times their extra bytes; with the number of attention blocks fixed they cost about their bytes, and decode at 4352 tokens is 4.7% faster; the extra time sits in the F16 attention kernel once it launches 512 or more blocks, not in the step that merges the blocks' results. [7900 XTX §13](notes/7900xtx_windows.md#13-llama-bench-end-to-end-llama-3-8b-shape-f16-to-q4). Up to 32k tokens the default choice makes the F16 cache cost 1.8 times its bytes; with `parallel_blocks` fixed at 32 it costs 1.08 times and decode at 32k is 21% faster. [§13.7](notes/7900xtx_windows.md#137-long-context-the-f16-cost-up-to-32k-and-parallel_blocks-32). `FETCH_SIZE` shows the F16 attention kernel reads its KV bytes once at every block count, and a Q8_0 cache has no such jump, so the step is in the F16 path. [§13.8](notes/7900xtx_windows.md#138-q8_0-in-the-trace-and-the-bytes-the-f16-kernel-fetches). Swept block by block, the F16 time is flat to 488 blocks and rises over 496 to 512, with the same DRAM requests and L2 hit rate; the F16 kernel loads K and V with 16-byte loads, the quantized ones with 8- and 2-byte loads. [§13.9](notes/7900xtx_windows.md#139-the-f16-step-block-by-block-wave-counters-and-how-the-tile-kernels-load-k-and-v)
12. **Kernel names on Windows.** The torch profiler shows only aten ops there; `bench/hip_kernel_log.py` reads the kernel name from the HIP runtime log.

## Contents

1. `bench/wmma_gfx11.hip`, `bench/wmma_gfx12.hip`: WMMA kernels for RDNA3 (gfx11) and RDNA4 (gfx12), one per data type and accumulator precision, with a cycle-counter variant of each.
2. `bench/wmma_peak.py`: launcher that loads the compiled code object through the HIP module API and reports cycles per WMMA and whole-GPU throughput.
3. `bench/gemm_sweep.py`: `torch.matmul` throughput over square and LLM-layer shapes, with `--blas` and `--shapes` options and optional PyTorch TunableOp.
4. `bench/gemm_kernel_name.py`: the GPU kernel each shape runs, from `torch.profiler` (works on Linux; the Windows ROCm build reports only the aten op). `bench/hip_kernel_log.py`: the same from the HIP runtime log (`AMD_LOG_LEVEL=3`), which also works on Windows.
5. `bench/fp32_accuracy.py`: relative error of each GEMM against an FP64 reference, to separate real FP32 from a reduced-precision mode under `allow_tf32`.
6. `bench/layout_check.py`, `bench/layout_isolation.py`: the effect of the weight layout on FP16/BF16 GEMM speed; `layout_isolation.py` holds `torch.matmul` fixed and varies only whether the weight is a transposed view (TN) or a contiguous K x N tensor (NN).
7. `bench/gemv_gfx11.hip` and `bench/gemv_bandwidth.py`: batch-1 FP16 GEMV (LLM decode) in GB/s, torch against a hand-written HIP kernel, with cache-resident and rotating weights, timed by HIP graph replay and by eager launches. `--pad-elems` reads the weights through a padded row stride (both backends), for the row-stride map in the 7900 XTX notes; `--hip-kernel gemv_f16_rowthread` is a one-thread-per-row probe for stride-sensitive access, `gemv_f16_batch`, `gemv_f16_batch_lds` and `gemv_f16_batch_wmma` run batch 1 to 16 (`--batch`), and `--dtype bfloat16` runs the torch path in BF16. `bench/pad_cost.py` measures what the padding costs to make (GPU re-pad, load time, VRAM) against TunableOp tuning time.
8. `bench/llama_decode.py`, `bench/llama_step_cpu.py`: end-to-end decode rate of a Llama model on the GPU and on the CPU. `bench/llama_graph_decode.py`: the same layer shapes in plain torch, eager against HIP graph replay. `bench/hf_host_probe.py`: host enqueue time against wall time per HF decode step.
9. `bench/ggml_mulmat_bw.cpp`: llama.cpp's MUL_MAT kernels (ggml HIP backend) at decode shapes with a rotating pool of weight copies, for F16 and quantized types; `bench/msvc_shim/` is the local `<cmath>` workaround for building llama.cpp's HIP backend with MSVC 14.51. `bench/llama_random_gguf.py`: a Llama-3-8B-shaped GGUF with random weights for llama-bench, no download. `bench/vllm_skinny/`: builds vLLM's wvSplitK kernels into a DLL (source downloaded at a pinned commit) that `gemv_bandwidth.py --vllm-dll` times. `bench/vllm_skinny_ab.py`: vLLM decode with random Llama-3-8B weights, for the skinny GEMM on/off comparison.
10. `bench/gemm_loop.py`, `bench/smi_sample.py`: a sustained GEMM loop and an amd-smi sampler for clock, power and temperature under load.
11. `results/`: raw JSON output, one subfolder per card (`7900xtx_windows/`, `r9700_linux/`, `mi300x_devcloud/`).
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

On the R9700, batch-1 decode loses 1.4% at the 210 W cap and gains 18% in tokens per joule; vLLM main's skinny GEMM is worth 24% at batch 1 and 20% at batch 5 to 8 (RDNA4 `swmmac`), but its cache-size guard leaves only 4 to 5% at batch 2 to 4. [R9700 §9](notes/r9700_linux.md#9-power-limit-vllm-skinny-gemm-and-llamacpp-attention-2026-12-30)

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
4. Measure what can be changed: power limit and undervolting, and attention kernels.
5. Repeat the row-stride map on RDNA4 (R9700), since vLLM pads only gfx11 rows.

## Acknowledgment

The question and the method of reporting results per card come from [zagitta/gpu-unlock](https://github.com/zagitta/gpu-unlock).
No code from that project is used here.

## License

MIT. See [LICENSE](LICENSE).
