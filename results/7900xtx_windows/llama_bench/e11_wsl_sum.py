# E11 summary. Trace: per-token decode time of flash_attn_tile / combine / other (as e9_sum.py), per pass.
# PMC: FETCH_SIZE (and WRITE_SIZE) per token of the decode tile and combine kernels, against the KV bytes.
import csv, glob, os, sys, collections, statistics as st
root = sys.argv[1]
KVB = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}  # bytes per element
def nkv(d): return -(-(d + 16) // 256) * 256
def parse(b):
    pb = b.split("_")[0][2:]; kv = b.split("_kv")[1].split("_d")[0]; d = int(b.split("_d")[1]); return kv, pb, nkv(d)
def decode(rows, key):
    r = sorted(rows, key=lambda x: int(x[key]))
    i0 = max(i for i, x in enumerate(r) if x["Kernel_Name"].startswith("void flash_attn_ext_f16")) + 1
    return r[i0:]
dur = lambda x: (int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1e3

T = collections.defaultdict(list)
for d in sorted(glob.glob(os.path.join(root, "trace_p*", "pb*_kv*_d*"))):
    if not os.path.isdir(d): continue
    f = glob.glob(os.path.join(d, "**", "*kernel_trace.csv"), recursive=True)
    if not f: print("no trace", d); continue
    dec = decode(list(csv.DictReader(open(f[0]))), "Start_Timestamp")
    tile = [x for x in dec if x["Kernel_Name"].startswith("void flash_attn_tile")]
    comb = [x for x in dec if "flash_attn_combine" in x["Kernel_Name"]]
    n = len(tile) // 32
    t, c, a = sum(map(dur, tile)) / n, sum(map(dur, comb)) / n, sum(map(dur, dec)) / n
    blocks = int(tile[0]["Grid_Size_Y"]) // int(tile[0]["Workgroup_Size_Y"]) * 8
    T[parse(os.path.basename(d))].append((os.path.basename(os.path.dirname(d)), t, c, a - t - c, blocks, tile[0]["Kernel_Name"][:40]))

print("TRACE: us per token over 32 layers, per pass (tile / combine / other); blocks = tile grid y x 8 heads")
for kv in ("f16", "q8_0", "q4_0"):
    print(f"\nKV {kv}")
    for nk in sorted({k[2] for k in T if k[0] == kv}):
        for pb in ("36", "66"):
            for p, t, c, o, bl, kn in sorted(T.get((kv, pb, nk), [])):
                print(f"  n_kv {nk} pb{pb} {p}: tile {t:7.1f}  combine {c:6.1f}  other {o:7.1f}  blocks {bl}  {kn}")
print("\nTRACE medians of the tile kernel (us per token), and pb66 - pb36:")
for kv in ("f16", "q8_0", "q4_0"):
    for nk in sorted({k[2] for k in T if k[0] == kv}):
        m = {pb: st.median([v[1] for v in T[(kv, pb, nk)]]) for pb in ("36", "66") if T.get((kv, pb, nk))}
        bl = T[(kv, "66", nk)][0][4] if T.get((kv, "66", nk)) else "-"
        kvgb = 32 * 2 * 8 * 128 * nk * KVB[kv] / 1e9
        if len(m) == 2:
            print(f"  {kv:5s} n_kv {nk}  pb36 {m['36']:7.1f} ({100*kvgb/(m['36']*1e-6)/960:.0f}%)  pb66 {m['66']:7.1f} ({100*kvgb/(m['66']*1e-6)/960:.0f}%, {bl} blocks)  diff {m['66']-m['36']:+7.1f}")

P = {}
for d in sorted(glob.glob(os.path.join(root, "pmc", "pb*_kv*_d*"))):
    if not os.path.isdir(d): continue
    f = glob.glob(os.path.join(d, "**", "*counter_collection.csv"), recursive=True)
    if not f: print("no pmc", d); continue
    rows = list(csv.DictReader(open(f[0])))
    # one row per (dispatch, counter); order dispatches by Dispatch_Id
    disp = collections.OrderedDict()
    for x in sorted(rows, key=lambda x: int(x["Dispatch_Id"])):
        disp.setdefault(x["Dispatch_Id"], {"Kernel_Name": x["Kernel_Name"]})[x["Counter_Name"]] = float(x["Counter_Value"])
    seq = list(disp.values())
    i0 = max(i for i, x in enumerate(seq) if x["Kernel_Name"].startswith("void flash_attn_ext_f16")) + 1
    dec = seq[i0:]
    tile = [x for x in dec if x["Kernel_Name"].startswith("void flash_attn_tile")]
    comb = [x for x in dec if "flash_attn_combine" in x["Kernel_Name"]]
    n = len(tile) / 32
    s = lambda L, c: sum(x.get(c, 0) for x in L) * 1024 / n / 1e6  # MB per token
    P[parse(os.path.basename(d))] = (s(tile, "FETCH_SIZE"), s(tile, "WRITE_SIZE"), s(comb, "FETCH_SIZE"), s(comb, "WRITE_SIZE"), n)
if P:
    print("\nPMC: MB per token over 32 layers. KV = K+V bytes the tile kernel must read")
    for kv in ("f16", "q8_0", "q4_0"):
        for nk in sorted({k[2] for k in P if k[0] == kv}):
            kvmb = 32 * 2 * 8 * 128 * nk * KVB[kv] / 1e6
            for pb in ("36", "66"):
                v = P.get((kv, pb, nk))
                if v: print(f"  {kv:5s} n_kv {nk} pb{pb}: KV {kvmb:7.1f} | tile fetch {v[0]:7.1f} ({v[0]/kvmb:.2f}x) write {v[1]:6.1f} | combine fetch {v[2]:6.1f} write {v[3]:6.1f}  [tokens {v[4]:.0f}]")
