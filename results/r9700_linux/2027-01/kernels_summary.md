# GEMM kernels seen

- vLLM main (torch profiler, check_skinny*.txt): skinny on uses wvSplitK_hf_sml at batch 1 and swmmacGemmRegular at batch 8; skinny off shows hipBLASLt (Cijk) kernels only.
- vLLM v0.19.0 plus fix (HIP runtime log, AMD_LOG_LEVEL=4, vllm_vllm019_trace/*.kernels.txt): wvSplitK launches appear with skinny on and none with skinny off; no swmmac kernels. The counts include engine start-up at several batch sizes, so they do not show which kernel serves batch 1 against batch 8.
- v0.19.0: the torch profiler lists were empty, and rocprofv3 segfaulted (rc 139) with torch 2.10.0+rocm7.0.
