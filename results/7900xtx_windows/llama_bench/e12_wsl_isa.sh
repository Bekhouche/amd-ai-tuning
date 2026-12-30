L=/opt/rocm-7.2.4/llvm/bin
cd ~/e12/dis
T='EvPK15HIP_vector_typeIfLj2EEPKcS6_PK6__halfPKfPKiSD_PfPS2_ffffjfiS1_IjLj3EEiiiiiiiiiiiliiliiiill18fattn_bias_indexed'
dis() { # bundle typecode label
  sym="_ZL15flash_attn_tileILi128ELi128ELi1ELi4ELb0ELb0EL9ggml_type$2ELS0_$2ELb0ELb0E$T"
  $L/llvm-objdump -d --no-show-raw-insn --disassemble-symbols="$sym" "libggml-hip.so:$1.hipv4-amdgcn-amd-amdhsa--gfx1100" > $3.s 2>$3.err
  echo "== $3: $(grep -cE '^\s+[a-z]' $3.s) instructions"
  grep -oE '^\s+(global|buffer|flat|scratch|ds)_(load|store)[a-z0-9_]*' $3.s | sed 's/^\s*//' | sort | uniq -c | sort -rn
  echo "waitcnt: $(grep -cE 's_waitcnt' $3.s)  vmcnt waits: $(grep -cE 's_waitcnt.*vmcnt|s_waitcnt_vmcnt' $3.s)"
  $L/llvm-readelf --notes "libggml-hip.so:$1.hipv4-amdgcn-amd-amdhsa--gfx1100" | awk -v s="$sym" '$0 ~ "\\.name: +"s"$" {f=1} f && /\.(vgpr_count|sgpr_count|private_segment_fixed_size|vgpr_spill_count|sgpr_spill_count|group_segment_fixed_size|max_flat_workgroup_size):/ {print "   "$0} f && /\.wavefront_size/ {exit}'
}
dis 112 1 f16
dis 154 8 q8_0
dis 145 2 q4_0
