# E12 (Ahmed #18, Sardor #20): parallel_blocks 58..66 at n_kv 4096 (464..528 blocks), F16 and Q8_0 KV,
# kernel trace x2, then wave / stall / cache counters per kernel.
export HSA_ENABLE_DXG_DETECTION=1 GGML_FA_LOG=1
P=$HOME/opt/rocprofiler-sdk
export LD_LIBRARY_PATH=$HOME/opt/rocr-dev/lib:$P/lib:/opt/rocm-7.2.4/lib
M=~/models/llama3-8b-random-q4_0.gguf
B=~/build/llama-exp/bin/llama-bench
D=3968   # + 16 generated tokens -> n_kv 4096
run() { # dir kv pb [rocprof args]
  o=$1; kv=$2; pb=$3; shift 3; rm -rf $o
  GGML_FA_PB=$pb timeout 600 $P/bin/rocprofv3 "$@" --output-format csv -d $o -- $B -m $M -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d $D -r 1 -o jsonl > $o.log 2>&1
  echo "$o rc=$? $(grep 'FA_LOG.*ntiles_x=1 ' $o.log | grep -v 'n_kv=256 ' | tail -1 | grep -o 'n_kv=[0-9]*\|parallel_blocks=[0-9]*' | tr '\n' ' ') $(date +%H:%M:%S)"
}
mkdir -p ~/e12 && cd ~/e12
for p in 1 2; do mkdir -p trace_p$p
  for kv in f16 q8_0; do for pb in 58 59 60 61 62 63 64 65 66; do run trace_p$p/pb${pb}_kv$kv $kv $pb --kernel-trace; done; done
done
mkdir -p pmc
G1="SQ_WAVES SQ_WAVE_CYCLES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE"
G2="SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_INST_CYCLES_VMEM SQ_INSTS_TEX_LOAD"
G3="GL2C_HIT GL2C_MISS GL2C_MC_RDREQ TA_TA_BUSY"
g=0; for G in "$G1" "$G2" "$G3"; do g=$((g+1))
  for kv in f16 q8_0; do for pb in 58 60 62 63 64 66; do run pmc/g${g}_pb${pb}_kv$kv $kv $pb --pmc $G; done; done
done
echo E12DONE
