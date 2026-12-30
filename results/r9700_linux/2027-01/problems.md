# Problems and deviations

- The conda env named rocm (brief, runbook section 0) does not exist on this box. Env salah was used (Python 3.12.14, torch 2.10.0+rocm7.0), unmodified.
- The box could not SSH to the Windows machine (publickey denied). The bundle was relayed through Salah Mac; sha256 a9327b023526591b9a5d5819b6f44a600d0654d085194b1c69c7752d810717ca.
- Part A was run after Parts B and C, 13:12 to 13:53 (first attempt at 12:08 cancelled at the sudo prompt).
- vllm019 build not usable (rc=1, import failed); env renamed vllm019-failed and not run. See vllm019_build.log.
- vllmmain build not usable (rc=1, import failed); env renamed vllmmain-failed and not run. See vllmmain_build.log.
- Part C first run: all llama-bench timing runs failed, --prio 2 needs root (llama_prio2_failed/). Flag removed from bench/r9700_run.sh and Part C rerun at default priority. See r9700_bench.diff.
- Part B: pip install -r requirements/rocm.txt replaced torch 2.10.0+rocm7.0 with PyPI torch 2.16.0 in both clones (torchvision 0.29.2 pulled by timm); build then failed, CUDA_HOME not set. Stopped per brief rule 7; env salah unchanged.
- Part B retry: torch and torchvision pinned with a pip constraint (src/pin.txt: torch 2.10.0+rocm7.0, torchvision 0.25.0+rocm7.0).
- First pinned vllm019 build stopped by hand at 14:46: 32 compile jobs exhausted RAM and swap on this shared box (load above 800). Restarted with MAX_JOBS=4.
- Part B retry: torch and torchvision pinned with a pip constraint (src/pin.txt: torch 2.10.0+rocm7.0, torchvision 0.25.0+rocm7.0).
- vllm019 pinned build not usable (rc=1, import failed); not run. See vllm019_build_pinned.log.
- vllmmain pinned build failed to compile: csrc/hip_view.hip uses torch::stable APIs that torch 2.10 does not have (no member layout in torch::stable::Tensor). See vllmmain_build_pinned.log.
- vllm019 pinned build (4 jobs) failed to compile: call to atomicAdd is ambiguous in csrc/quantization/gptq/q_gemm.hip, with ROCm 10.0.0 clang. See vllm019_build_pinned.log. No vLLM benchmarks were run.
- v0.19.0 built with a one-line compile fix (vllm019_compile_fix.diff): vLLM atomicAdd wrappers in gptq/compat.cuh disabled on ROCm, they collide with ROCm 10 HIP. GPTQ code only. Its numbers are v0.19.0 plus this fix, not stock.
- First patched v0.19.0 run: every run failed with an empty device string, the amdsmi Python package was missing (vllm_vllm019_no_amdsmi/). Installed it from /opt/rocm/share/amd_smi into env vllm019 and reran.
- Machine load during the vLLM run was uneven (5-minute load average up to 43 on 32 cores, shared box).
- First vllmmain (torch 2.14.1) attempt: pip download of the torch wheel failed (connection dropped at 5.8 of 6.2 GB). Retried with resumable curl, sha256 checked.
- vLLM main was built with torch 2.14.1+rocm7.2 (torchvision 0.29.1+rocm7.2) in env vllmmain, at Salah request: main needs torch >= 2.14. Its numbers differ from v0.19.0 in torch as well as vLLM, so they are not a like-for-like comparison.
