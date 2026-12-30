#!/usr/bin/env bash
# R9700 runs for notes/r9700_runbook.md. Run from the repo root, inside tmux:
#   bash bench/r9700_run.sh env power vllm llama      (any subset, in this order)
# Every output goes under results/r9700_linux/2027-01/. Nothing outside the repo is written
# except ~/models (model config and GGUF files).
set -u
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0
R=results/r9700_linux/2027-01
mkdir -p $R
LOG=$R/run.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }

idle_check() {  # refuse to measure next to another GPU job
  amd-smi process -g 0 > $R/.proc.txt 2>&1
  if grep -qi "pid" $R/.proc.txt && ! grep -qi "no running processes" $R/.proc.txt; then
    say "WARNING: GPU 0 has processes:"; cat $R/.proc.txt | tee -a $LOG
  fi
}

part_env() {
  say "env"
  { uname -a; cat /etc/os-release; echo; amd-smi version; echo; amd-smi static -g 0; echo
    rocminfo | grep -E "Marketing Name|gfx" ; echo; python -c "import torch;print(torch.__version__, torch.version.hip)"
    git log -1 --format='repo %h %s'; } > $R/env.txt 2>&1
  amd-smi set --help > $R/amd_smi_set_help.txt 2>&1
  say "env done"
}

# ---- Part A: power limit against decode and GEMM ----------------------------------------
set_cap() {  # watts
  sudo amd-smi set -g 0 -o "$1" >> $R/power/cap_set.log 2>&1
  echo "### requested $1 W" >> $R/power/cap_read.txt
  amd-smi static -g 0 --limit >> $R/power/cap_read.txt 2>&1
}
power_one() {  # pass watts
  local p=$1 w=$2 o=$R/power/p$1_${2}w
  set_cap $w; sleep 20
  idle_check
  python bench/smi_sample.py --gpu 0 --seconds 100000 --csv $o.smi.csv --raw $o.smi_raw.txt & local sp=$!
  sleep 5
  echo "gemm $(date +%s.%N)" > $o.marks
  python bench/gemm_loop.py --device 0 --seconds 30 > $o.gemm.log 2>&1
  echo "gemm_end $(date +%s.%N)" >> $o.marks
  sleep 10
  python bench/llama_graph_decode.py --reps 15 --tunableop --tunableop-file $R/power/tunableop_graph.csv \
    --json $o.decode.json --marks $o.marks > $o.decode.log 2>&1
  sleep 5; kill $sp; wait $sp 2>/dev/null
  say "power pass $p ${w} W done: $(grep -E '^graph' $o.decode.log | head -1)"
  sleep 60  # cool down
}
part_power() {
  mkdir -p $R/power
  say "power: tune once at 300 W (TunableOp file reused at every limit)"
  set_cap 300; sleep 20
  python bench/llama_graph_decode.py --reps 3 --tunableop --tunableop-file $R/power/tunableop_graph.csv \
    --json $R/power/tune.json > $R/power/tune.log 2>&1
  for w in 300 270 240 210; do power_one 1 $w; done
  for w in 210 240 270 300; do power_one 2 $w; done
  set_cap 300
  say "power done, cap back to 300 W"
}

# ---- Part B: vLLM skinny GEMM on/off, v0.19.0 and main ----------------------------------
part_vllm() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  for env in vllm019 vllmmain; do
    local o=$R/vllm_$env; mkdir -p $o
    if ! conda activate $env 2>>$LOG; then say "no conda env $env, skipped"; continue; fi
    { python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__,torch.version.hip)"
      git -C ~/src/$env rev-parse HEAD; git -C ~/src/$env diff --stat; } > $o/version.txt 2>&1
    say "vllm $env: kernel check"
    for s in 1 0; do
      VLLM_ROCM_USE_SKINNY_GEMM=$s timeout 1800 python bench/vllm_skinny_ab.py --model-dir ~/models/llama3-8b-config \
        --gpu-mem 0.85 --check > $o/check_skinny$s.txt 2>&1 || say "check skinny$s rc=$?"
    done
    for p in 1 2 3; do for s in 1 0; do
      idle_check
      VLLM_ROCM_USE_SKINNY_GEMM=$s timeout 1800 python bench/vllm_skinny_ab.py --model-dir ~/models/llama3-8b-config \
        --batches 1,2,3,4,5,6,7,8 --gpu-mem 0.85 --out $o/skinny${s}_pass$p.jsonl > $o/skinny${s}_pass$p.log 2>&1
      say "vllm $env skinny$s pass$p rc=$?"
    done; done
    conda deactivate
  done
}

# ---- Part C: llama.cpp context sweep and memory counters (Linux, upstream build) ---------
part_llama() {
  local L=~/src/llama.cpp B=~/src/llama.cpp/build-hip/bin o=$R/llama
  local F16=~/models/llama3-8b-random-f16.gguf Q4=~/models/llama3-8b-random-q4_0.gguf
  mkdir -p $o ~/models
  git -C $L log -1 --format='llama.cpp %h %s' > $o/version.txt
  [ -f $F16 ] || python bench/llama_random_gguf.py $L $F16 > $o/gguf.log 2>&1
  [ -f $Q4 ] || $B/llama-quantize $F16 $Q4 Q4_0 >> $o/gguf.log 2>&1
  local D=0; for d in 4080 8176 12272 16368 20464 24560 28656 32752; do D=$D,$d; done
  for p in 1 2; do for kv in f16 q8_0 q4_0; do
    idle_check
    $B/llama-bench -m $Q4 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d $D -r 3 --prio 2 -o jsonl \
      > $o/ctx_kv${kv}_p$p.jsonl 2> $o/ctx_kv${kv}_p$p.log
    say "llama ctx kv $kv pass $p rc=$?"
  done; done
  # fine steps around 4096 (where the Windows card has its F16 step), 256-token n_kv pads
  for kv in f16 q8_0 q4_0; do
    $B/llama-bench -m $Q4 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d 2800,3056,3312,3568,3824,4080,4336,4592 \
      -r 5 --prio 2 -o jsonl > $o/fine_kv$kv.jsonl 2> $o/fine_kv$kv.log
    say "llama fine kv $kv rc=$?"
  done
  local RP; RP=$(command -v rocprofv3 || echo /opt/rocm/bin/rocprofv3)
  for kv in f16 q8_0 q4_0; do for d in 3824 4080 8176; do
    timeout 900 $RP --kernel-trace --output-format csv -d $o/trace_kv${kv}_d$d -- \
      $B/llama-bench -m $Q4 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d $d -r 1 > $o/trace_kv${kv}_d$d.log 2>&1
    timeout 900 $RP --pmc FETCH_SIZE WRITE_SIZE --output-format csv -d $o/pmc_kv${kv}_d$d -- \
      $B/llama-bench -m $Q4 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d $d -r 1 > $o/pmc_kv${kv}_d$d.log 2>&1
    say "llama rocprof kv $kv d $d rc=$?"
  done; done
}

for part in "$@"; do "part_$part"; done
say "ALL DONE: $*"
