# Part B summary: vLLM v0.19.0 plus compile fix (not stock)

tok/s as written by vllm_skinny_ab.py: median of 3 reps per pass, then median of 3 passes. Range = lowest to highest pass.

| Batch | skinny on | on range | skinny off | off range | on vs off |
|---|---|---|---|---|---|
| 1 | 36.5 | 36.1-36.5 | 28.4 | 28.3-30.9 | +28.5% |
| 2 | 72.4 | 71.6-72.5 | 57.4 | 56.9-57.5 | +26.1% |
| 3 | 107.4 | 107.3-107.4 | 84.4 | 84.4-84.4 | +27.3% |
| 4 | 143.1 | 143.1-143.2 | 112.5 | 112.5-112.6 | +27.2% |
| 5 | 137.2 | 136.7-137.3 | 137.2 | 136.9-137.2 | +0.0% |
| 6 | 164.6 | 164.5-164.8 | 164.7 | 164.4-164.7 | -0.1% |
| 7 | 191.7 | 191.7-191.7 | 191.6 | 191.2-191.7 | +0.1% |
| 8 | 219.7 | 219.6-219.8 | 219.2 | 217.8-219.3 | +0.2% |
