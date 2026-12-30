# E11 (Sardor #16): Q8_0 rows in the tile/combine trace (dose test), plus FETCH_SIZE / WRITE_SIZE per kernel
export HSA_ENABLE_DXG_DETECTION=1 GGML_FA_LOG=1
P=$HOME/opt/rocprofiler-sdk
export LD_LIBRARY_PATH=$HOME/opt/rocr-dev/lib:$P/lib:/opt/rocm-7.2.4/lib
M=~/models/llama3-8b-random-q4_0.gguf
B=~/build/llama-exp/bin/llama-bench
run() { # dir kv pb d [extra rocprof args]
  o=$1; kv=$2; pb=$3; d=$4; shift 4; rm -rf $o
  GGML_FA_PB=$pb timeout 600 $P/bin/rocprofv3 "$@" --output-format csv -d $o -- $B -m $M -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 0 -n 16 -d $d -r 1 -o jsonl > $o.log 2>&1
  echo "$o rc=$? $(grep 'FA_LOG.*ntiles_x=1 ' $o.log | grep -v 'n_kv=256 ' | tail -1 | grep -o 'n_kv=[0-9]*\|parallel_blocks=[0-9]*' | tr '\n' ' ') $(date +%H:%M:%S)"
}
mkdir -p ~/e11 && cd ~/e11
for p in 1 2; do mkdir -p trace_p$p
  for pb in 36 66; do
    for d in 2944 3200 3456 3712 3968 4224 4480; do run trace_p$p/pb${pb}_kvq8_0_d$d q8_0 $pb $d --kernel-trace; done
    for kv in f16 q4_0; do for d in 3712 3968 4224; do run trace_p$p/pb${pb}_kv${kv}_d$d $kv $pb $d --kernel-trace; done; done
  done
done
mkdir -p pmc; PM="FETCH_SIZE WRITE_SIZE"
run pmc/test q4_0 36 3968 --pmc $PM; f=$(find pmc/test -name "*counter_collection.csv" | head -1)
if [ -z "$f" ] || ! grep -q WRITE_SIZE "$f"; then PM="FETCH_SIZE"; echo "WRITE_SIZE not available, FETCH_SIZE only"; fi
for kv in f16 q8_0 q4_0; do for pb in 36 66; do for d in 3712 3968 4224; do run pmc/pb${pb}_kv${kv}_d$d $kv $pb $d --pmc $PM; done; done; done
echo E11DONE
