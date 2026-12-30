# R9700 Part C summary: llama-bench decode by depth (median of 2 passes x 3 reps), and the decode tile kernel
# from the rocprofv3 traces (traces and counter CSVs are not in the repo: 143 MB; this file's output is llama_summary.txt).
#   python llama_sum.py <unpacked results/r9700_linux/2027-01>
import csv, glob, json, os, sys, collections, statistics as st
root = sys.argv[1]
KVB = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
kvgb = lambda kv, nk: 32 * 2 * 8 * 128 * nk * KVB[kv] / 1e9

def bench(pat):
    rows = collections.defaultdict(list)
    for f in glob.glob(os.path.join(root, "llama", pat)):
        kv = os.path.basename(f).split("_kv")[1].split("_p")[0].replace(".jsonl", "")
        for l in open(f):
            if l.strip().startswith("{"):
                r = json.loads(l)
                if r.get("n_gen", 0) > 0: rows[(kv, r["n_depth"])] += [1e3 / s for s in r["samples_ts"]]
    return rows

for pat, title in (("ctx_kv*_p*.jsonl", "depth sweep, 2 passes x 3 reps"), ("fine_kv*.jsonl", "fine steps, 1 pass x 5 reps")):
    rows = bench(pat)
    print(f"llama-bench {title}: median ms per token (single samples spike up to 6x on this shared box, so medians)")
    for d in sorted({d for _, d in rows}):
        print(f"  {d:6d} " + "  ".join(f"{kv} {st.median(rows[(kv, d)]):6.2f}" for kv in ("f16", "q8_0", "q4_0")))
rows = bench("ctx_kv*_p*.jsonl")
print("context cost at 32752 against depth 0, and the K+V bytes it reads (n_kv 32768):")
for kv in ("f16", "q8_0", "q4_0"):
    c = st.median(rows[(kv, 32752)]) - st.median(rows[(kv, 0)])
    print(f"  {kv:5s} {c:5.2f} ms, {kvgb(kv, 32768):5.2f} GB, {kvgb(kv, 32768) / c * 1e3:4.0f} GB/s")

dur = lambda x: (int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1e3
print("decode tile kernel (last 15 tokens x 32 layers), us per token, and GB/s for the K+V bytes:")
for kv in ("f16", "q8_0", "q4_0"):
    for d in (3824, 4080, 8176):
        f = glob.glob(os.path.join(root, "llama", f"trace_kv{kv}_d{d}", "*", "*kernel_trace.csv"))[0]
        rows_ = list(csv.DictReader(open(f)))
        T = [r for r in rows_ if "flash_attn_tile" in r["Kernel_Name"]][-15 * 32:]
        C = [r for r in rows_ if "flash_attn_combine" in r["Kernel_Name"]][-15 * 32:]
        nk = -(-(d + 16) // 256) * 256; t = st.median(map(dur, T)) * 32
        bl = int(T[0]["Grid_Size_Y"]) // int(T[0]["Workgroup_Size_Y"]) * int(T[0]["Grid_Size_Z"])
        print(f"  {kv:5s} n_kv {nk}: tile {t:7.1f} us, {kvgb(kv, nk) / t * 1e6:4.0f} GB/s, {bl} blocks, VGPR {T[0]['VGPR_Count']}, combine {st.median(map(dur, C)) * 32:5.1f} us")
nz = tot = 0
for f in glob.glob(os.path.join(root, "llama", "pmc_*", "*", "*counter_collection.csv")):
    for r in csv.DictReader(open(f)):
        tot += 1; nz += float(r["Counter_Value"]) != 0
print(f"FETCH_SIZE rows: {tot}, non-zero: {nz} (WRITE_SIZE: not available on gfx1201)")
