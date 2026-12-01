"""
Exports all 22 Option-1 (raw-pilot) dedicated model results, plus the
perfect-CSI reference ceilings, into one structured JSON for the
interactive web page.
"""
import os
import json
import glob
from scipy.io import loadmat
import numpy as np

HERE = os.path.dirname(__file__)

# ----------------------------- Option-1 (pilot-robust) results -----------------------------
option1_files = glob.glob(os.path.join(HERE, "transformer_dedicated_K*_option1_results.mat"))
data = {}
for f in option1_files:
    base = os.path.basename(f)
    # transformer_dedicated_K{K}_L{L}_bit{B}_option1_results.mat
    tag = base.replace("transformer_dedicated_", "").replace("_option1_results.mat", "")
    parts = tag.split("_")
    K = int(parts[0][1:])
    L = int(parts[1][1:])
    B = int(parts[2][3:])
    d = loadmat(f)
    snr = [int(x) for x in d["snr_grid_db"].flatten().tolist()]
    sumrate = [round(float(x), 4) for x in d["sumrate_by_snr"].flatten().tolist()]
    key = f"K{K}_L{L}_bit{B}"
    data[key] = {"K": K, "L": L, "bits": B, "snr_db": snr, "sumrate": sumrate}

print(f"Exported {len(data)} Option-1 (K, L, bits) combinations")

# ----------------------------- Perfect-CSI reference ceilings (from the dedicated, non-pilot models) -----------------------------
perfect_files = glob.glob(os.path.join(HERE, "transformer_dedicated_K*_results.mat"))
perfect_files = [f for f in perfect_files if "option1" not in f]
perfect = {}
for f in perfect_files:
    base = os.path.basename(f)
    tag = base.replace("transformer_dedicated_", "").replace("_results.mat", "")
    parts = tag.split("_")
    K = int(parts[0][1:])
    L = int(parts[1][1:])
    B = int(parts[2][3:])
    d = loadmat(f)
    sumrate = float(np.mean(d["sumrate"]))
    key = f"K{K}_L{L}_bit{B}"
    perfect[key] = round(sumrate, 4)

print(f"Exported {len(perfect)} perfect-CSI reference values")

out = {"option1": data, "perfect_csi": perfect}
out_path = os.path.join(HERE, "results_export.json")
with open(out_path, "w") as fp:
    json.dump(out, fp, indent=1)
print(f"Saved {out_path}")

# Print a quick sanity table
print("\nK | L | bits | perfect_csi | option1_30dB")
for key in sorted(data.keys()):
    e = data[key]
    pc = perfect.get(key, "-")
    print(f"{e['K']} | {e['L']} | {e['bits']} | {pc} | {e['sumrate'][-1]}")
