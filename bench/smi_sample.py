"""Sample amd-smi once per second: shader clock, socket power, temperatures, throttle status.

    python smi_sample.py --gpu 0 --seconds 60 --csv out.csv --raw out_raw.txt

Parses `amd-smi metric --json` (the text output did not parse reliably). The raw JSON of
every sample is kept in --raw. Run next to gemm_loop.py.
"""
import argparse
import json
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--seconds", type=int, default=60)
ap.add_argument("--csv", required=True)
ap.add_argument("--raw", required=True)
a = ap.parse_args()


def val(d):
    return d["value"] if isinstance(d, dict) and "value" in d else d


with open(a.csv, "w") as fc, open(a.raw, "w") as fr:
    fc.write("t_s,gfx_clk_mhz,socket_power_w,edge_c,hotspot_c,mem_c,throttle,unix_s\n")
    t0 = time.time()
    for _ in range(a.seconds):
        now = time.time()
        t = now - t0
        out = subprocess.run(["amd-smi", "metric", "-g", str(a.gpu), "--json", "--power", "--clock", "--temperature"],
                             capture_output=True, text=True).stdout
        fr.write(f"### t={t:.1f}\n{out}\n")
        try:
            g = json.loads(out)["gpu_data"][0]
            row = [val(g["clock"]["gfx_0"]["clk"]), val(g["power"]["socket_power"]),
                   val(g["temperature"]["edge"]), val(g["temperature"]["hotspot"]),
                   val(g["temperature"]["mem"]), g["power"]["throttle_status"]]
        except Exception as e:  # noqa: BLE001
            row = [f"parse error: {e}"] + [""] * 5
        fc.write(f"{t:.1f}," + ",".join(str(r) for r in row) + f",{now:.3f}\n")
        fc.flush()
        time.sleep(max(0, 1 - (time.time() - t0 - t)))
