# E12 summary: tile kernel time per token vs parallel_blocks at n_kv 4096 (trace, 2 passes), and counters per tile dispatch.
import csv, glob, os, sys, collections, statistics as st
root = sys.argv[1]
KVB = {"f16": 2.0, "q8_0": 34 / 32}
NK = 4096
dur = lambda x: (int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1e3
def after_prompt(seq):
    i0 = max(i for i, x in enumerate(seq) if x["Kernel_Name"].startswith("void flash_attn_ext_f16")) + 1
    return seq[i0:]

T = collections.defaultdict(list)
for d in sorted(glob.glob(os.path.join(root, "trace_p*", "pb*_kv*"))):
    if not os.path.isdir(d): continue
    f = glob.glob(os.path.join(d, "**", "*kernel_trace.csv"), recursive=True)[0]
    dec = after_prompt(sorted(csv.DictReader(open(f)), key=lambda x: int(x["Start_Timestamp"])))
    tile = [x for x in dec if x["Kernel_Name"].startswith("void flash_attn_tile")]
    comb = [x for x in dec if "flash_attn_combine" in x["Kernel_Name"]]
    n = len(tile) / 32
    b = os.path.basename(d); pb = int(b.split("_")[0][2:]); kv = b.split("_kv")[1]
    blocks = int(tile[0]["Grid_Size_Y"]) // int(tile[0]["Workgroup_Size_Y"]) * 8
    T[(kv, pb)].append((sum(map(dur, tile)) / n, sum(map(dur, comb)) / n, blocks, st.median(map(dur, tile))))

print("TRACE, n_kv 4096: tile us per token (32 layers), pass1 / pass2, median; share of 960 GB/s; combine; median single dispatch us")
for kv in ("f16", "q8_0"):
    kvgb = 32 * 2 * 8 * 128 * NK * KVB[kv] / 1e9
    prev = None
    for pb in sorted({k[1] for k in T if k[0] == kv}):
        v = T[(kv, pb)]; m = st.median([x[0] for x in v])
        step = f"{m - prev:+7.1f}" if prev is not None else "       "
        print(f"  {kv:5s} pb{pb} {v[0][2]:3d} blocks: {' / '.join(f'{x[0]:7.1f}' for x in v)}  med {m:7.1f} ({100*kvgb/(m*1e-6)/960:3.0f}%) step {step}  combine {st.median([x[1] for x in v]):5.1f}  dispatch {st.median([x[3] for x in v]):5.1f}")
        prev = m

P = collections.defaultdict(dict)
for d in sorted(glob.glob(os.path.join(root, "pmc", "g*_pb*_kv*"))):
    if not os.path.isdir(d): continue
    f = glob.glob(os.path.join(d, "**", "*counter_collection.csv"), recursive=True)
    if not f: print("no pmc", d); continue
    disp = collections.OrderedDict()
    for x in sorted(csv.DictReader(open(f[0])), key=lambda x: int(x["Dispatch_Id"])):
        disp.setdefault(x["Dispatch_Id"], {"Kernel_Name": x["Kernel_Name"]})[x["Counter_Name"]] = float(x["Counter_Value"])
    tile = [x for x in after_prompt(list(disp.values())) if x["Kernel_Name"].startswith("void flash_attn_tile")]
    b = os.path.basename(d); pb = int(b.split("_")[1][2:]); kv = b.split("_kv")[1]
    for c in tile[0]:
        if c != "Kernel_Name": P[(kv, pb)][c] = st.median(x[c] for x in tile)
print("\nPMC: median per tile dispatch (one layer)")
cs = sorted({c for v in P.values() for c in v})
print("  kv    pb  " + " ".join(f"{c[:18]:>18s}" for c in cs))
for k in sorted(P):
    print(f"  {k[0]:5s} {k[1]:3d} " + " ".join(f"{P[k].get(c, float('nan')):18.4g}" for c in cs))
print("\nDerived per tile dispatch: avg waves = SQ_WAVE_CYCLES/SQ_BUSY_CYCLES; wait share = SQ_WAIT_ANY/SQ_WAVE_CYCLES; L2 hit = HIT/(HIT+MISS)")
for k in sorted(P):
    v = P[k]; g = lambda c: v.get(c, float("nan"))
    print(f"  {k[0]:5s} pb{k[1]}: waves {g('SQ_WAVES'):6.0f}  avg waves {g('SQ_WAVE_CYCLES')/g('SQ_BUSY_CYCLES'):6.1f}  wait {g('SQ_WAIT_ANY')/g('SQ_WAVE_CYCLES'):.3f}  wait_inst {g('SQ_WAIT_INST_ANY')/g('SQ_WAVE_CYCLES'):.3f}  vmem_cyc/wave_cyc {g('SQ_INST_CYCLES_VMEM')/g('SQ_WAVE_CYCLES'):.3f}  L2 hit {g('GL2C_HIT')/(g('GL2C_HIT')+g('GL2C_MISS')):.3f}  MC_RDREQ {g('GL2C_MC_RDREQ'):.4g}  TA busy {g('TA_TA_BUSY'):.4g}  busy {g('SQ_BUSY_CYCLES'):.4g}  gui {g('GRBM_GUI_ACTIVE'):.4g}")
