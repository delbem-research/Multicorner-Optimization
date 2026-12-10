import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy.stats import mannwhitneyu
from analysis import igd_plus, hypervolume, instance_corners, corners_found
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare.py")).read().split("PROBLEMS =")[0].split("def job")[0])
out = json.load(open("results.json"))
rows = []
for name in ["DTLZ2", "IDTLZ1", "MaF2", "DTLZ8"]:
    PF = pf(name); ideal, nadir = PF.min(0), PF.max(0); scale = np.maximum(nadir - ideal, 1e-12)
    Z = (PF - ideal) / scale
    C, origin = instance_corners(name, 3, Z, ideal, scale)
    res = {}
    for mode in ["angular", "reference"]:
        vals = {"igd": [], "hv": [], "cor": []}
        for n_, m_, s, F, t in out:
            if n_ == name and m_ == mode:
                F = (np.array(F) - ideal) / scale
                vals["igd"].append(igd_plus(F, Z)); vals["hv"].append(hypervolume(F, 3))
                vals["cor"].append(corners_found(C, F) if C is not None else np.nan)
        res[mode] = {k: np.array(v) for k, v in vals.items()}
    line = [name, origin, len(C) if C is not None else 0]
    for k, better in [("igd", "less"), ("hv", "greater"), ("cor", "greater")]:
        a, b = res["angular"][k], res["reference"][k]
        p = mannwhitneyu(b, a, alternative="two-sided").pvalue if np.ptp(np.r_[a, b]) > 0 else 1.0
        line += [np.median(a), np.median(b), p]
    rows.append(line)
print(f"{'problema':8} {'cantos':>7} | {'IGD+ ang':>9} {'IGD+ ref':>9} {'p':>7} | {'HV ang':>7} {'HV ref':>7} {'p':>7} | {'cant ang':>8} {'cant ref':>8} {'p':>7}")
for r in rows:
    print(f"{r[0]:8} {r[2]:>7} | {r[3]:9.4f} {r[4]:9.4f} {r[5]:7.3f} | {r[6]:7.4f} {r[7]:7.4f} {r[8]:7.3f} | {r[9]:8.2f} {r[10]:8.2f} {r[11]:7.3f}")
