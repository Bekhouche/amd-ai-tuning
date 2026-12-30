# R9700 runs, 2026-12-30

- Ran: env; Part C llama (rerun 12:29 to 12:37, about 8 min, without --prio 2); Part A power (13:12 to 13:53, about 41 min).
- Part B vllm: v0.19.0 plus a one-line compile fix (vllm_summary.md) and main f2d39f0a99 with torch 2.14.1+rocm7.2 (vllm_main_summary.md), 6 passes each. Kernels: kernels_summary.md.
- Power cap read back as 300 W after Part A.
- Counters: FETCH_SIZE collected; WRITE_SIZE is not available on gfx1201 (rocprofv3 reports it missing).
- Sources: llama.cpp 68ce80193, repo c748a6e plus r9700_bench.diff.
- Details: problems.md.
