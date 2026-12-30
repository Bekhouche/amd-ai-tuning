# R9700 runbook (January 2027)

What to run on the Radeon AI PRO R9700 box (setup in `r9700_linux.md` section 1), how, and what comes back. One script does the measuring: `bench/r9700_run.sh`. Everything it writes goes to `results/r9700_linux/2027-01/`, so the whole result is one folder.

Three parts, independent. A is the most worth doing; B and C need a build first.

| Part | Question | Needs | Time |
|---|---|---|---|
| A `power` | Decode tokens per joule and GEMM TFLOPS per watt at 300, 270, 240, 210 W | sudo for the power cap | about 40 min |
| B `vllm` | vLLM skinny GEMM on/off natively on Linux, v0.19.0 and main, batch 1 to 8 | two vLLM builds | 1 to 2 h build, about 1 h run |
| C `llama` | llama.cpp decode to 32k on gfx1201, FETCH_SIZE and WRITE_SIZE natively | llama.cpp HIP build | 20 min build, about 40 min run |

## 0. Before anything

1. Get the repo from the Windows box (it has commits not on GitHub yet): `scp -P 1990 salah@fi.bekhouche.com:/mnt/d/Research/Salah_Eddine_Bekhouche/r9700_exchange/amd-ai-tuning.bundle ~/` then `git clone ~/amd-ai-tuning.bundle ~/amd-ai-tuning`. If `~/amd-ai-tuning` already exists from November and is not a clone, move it aside first (`mv ~/amd-ai-tuning ~/amd-ai-tuning-2026-11`). Run everything from `~/amd-ai-tuning`.
2. Work in tmux: `tmux new -s r9700`. The runs survive a closed terminal.
3. Nothing else on the GPU: `amd-smi process -g 0` should list no process. No game or other job while it runs; the script warns in `run.log` if it sees one.
4. Activate the torch env from last time: `conda activate rocm`.
5. Check how this amd-smi sets the power cap: `amd-smi set --help`. The script uses `sudo amd-smi set -g 0 -o <watts>`. If the option has another name, change the one line in `set_cap` in `bench/r9700_run.sh`.

## 1. Part A: power limit

No build. Run:

```
bash bench/r9700_run.sh env power
```

sudo asks for the password once at the start. What it does:

1. Writes `env.txt` (OS, amd-smi, ROCm, torch, repo commit).
2. Sets the cap to 300 W and tunes TunableOp once for the batch-1 decode (`llama_graph_decode.py`, the plain-torch Llama-3-8B decode with random weights, nothing downloaded). The same tuned file is reused at every cap, so only the cap changes.
3. At each cap: 30 s of 8192 FP16 GEMM (`gemm_loop.py`), then the batch-1 decode, eager and HIP graph, 15 repetitions of 128 steps each, with `smi_sample.py` logging clock, power and temperature the whole time. Times of each phase go to a `.marks` file so the power samples can be matched to the phase.
4. Two passes: 300, 270, 240, 210 W, then back up 210 to 300, with 60 s of cool-down between caps.
5. Puts the cap back to 300 W at the end. If the run is stopped early, put it back by hand: `sudo amd-smi set -g 0 -o 300`.

## 2. Part B: vLLM, v0.19.0 and main

Build two conda envs from the torch env, so that torch stays the one already installed (2.10.0+rocm7.0):

```
conda create -n vllm019 --clone rocm && conda activate vllm019
git clone https://github.com/vllm-project/vllm ~/src/vllm019 && cd ~/src/vllm019 && git checkout v0.19.0
pip install -r requirements/rocm.txt
PYTORCH_ROCM_ARCH=gfx1201 pip install -e . --no-build-isolation -v 2>&1 | tee ~/vllm019_build.log
python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"
```

Check that the last line still prints torch 2.10.0+rocm7.0. If pip replaced torch, stop there and keep the build log. Then the same for main:

```
conda create -n vllmmain --clone rocm && conda activate vllmmain
git clone https://github.com/vllm-project/vllm ~/src/vllmmain && cd ~/src/vllmmain
pip install -r requirements/rocm.txt
PYTORCH_ROCM_ARCH=gfx1201 pip install -e . --no-build-isolation -v 2>&1 | tee ~/vllmmain_build.log
```

The folder names must be `~/src/vllm019` and `~/src/vllmmain`; the script reads their commits from there. If a build fails, copy its log into `results/r9700_linux/2027-01/` and go on with the other parts; a failed build is a result too.

Then, back in `~/amd-ai-tuning`:

```
bash bench/r9700_run.sh vllm
```

Per env: one eager profiler run per setting (which GEMM kernel runs at batch 1 and 8), then 3 passes of skinny on and off, alternating, at batch 1 to 8. Random Llama-3-8B weights from a config file, nothing downloaded. Batch 5 to 8 is where main may take a different path on RDNA4 than v0.19.0.

## 3. Part C: llama.cpp

```
git clone https://github.com/ggml-org/llama.cpp ~/src/llama.cpp && cd ~/src/llama.cpp
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j 16
cd ~/amd-ai-tuning && bash bench/r9700_run.sh llama
```

It writes a random Llama-3-8B F16 GGUF (15 GB in `~/models`) and a Q4_0 copy, then:

1. Decode to 32k (depth 0 to 32752 in 4096 steps), F16, Q8_0 and Q4_0 KV cache, 2 passes.
2. Fine steps from 2800 to 4592, where the 7900 XTX has its F16 step on Windows.
3. A kernel trace and a FETCH_SIZE and WRITE_SIZE counter run at depth 3824, 4080 and 8176 for each KV type. WRITE_SIZE failed under WSL2 on the 7900 XTX; whether it works natively is part of the answer.

## 4. Bringing the results back

When `run.log` ends with `ALL DONE`, pack the folder as one archive and copy it to the Windows box over SSH (the exchange folder of `BRIEF.md`):

```
cd ~/amd-ai-tuning && tar czf ~/r9700_2027-01.tgz results/r9700_linux/2027-01
scp -P 1990 ~/r9700_2027-01.tgz salah@fi.bekhouche.com:/mnt/d/Research/Salah_Eddine_Bekhouche/r9700_exchange/inbox/
```

Copy any failed vLLM build log into the results folder before packing. Nothing else is needed; the summaries, notes section and post are written on the Windows box from that archive.
