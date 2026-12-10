"""Diagnostics of phase 1 and of the transition (3 objectives).

For every problem and seed, runs Corner Tables and measures the permanent anchors
(normalized by the ideal and nadir points of the reference front):

  * at the end of phase 1, before the transition;
  * after the transition;

for each configuration in CONFIGS (transition mode and duplicate_angle).

Metrics, with a corner counting as found within distance TOL:
  recall     fraction of the reference corners with an anchor within TOL;
  precision  fraction of the anchors within TOL of a reference corner;
  anchors    number of anchors; distinct = number after merging anchors within TOL.

Then compares the final populations of the configurations (IGD+, HV, corners found).

Usage: python diagnose.py [seeds] [processes] [comma-separated configurations]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from analysis import corners_found, hypervolume, igd_plus, instance_corners  # noqa: E402
from problems_extra import PROBLEMS, reference_front  # noqa: E402
from multicorner import corner_tables as ct  # noqa: E402

N, GEN, TOL = 91, 500, 0.02

# configuration name -> (transition, duplicate_angle, phase1_patience)
CONFIGS = {
    "published": ("discard", None, None),
    "replace": ("replace", None, None),
    "no duplicates": ("discard", 5.0, None),
    "no dup. + replace": ("replace", 5.0, None),
    "adaptive p=3": ("replace", 5.0, 3),
    "adaptive p=6": ("replace", 5.0, 6),
}


def run_once(args):
    name, seed, config = args
    mode, duplicate_angle, patience = CONFIGS[config]
    evaluate, n_var = PROBLEMS[name]()

    def ev(X):
        F, CV = evaluate(X)
        return np.asarray(F, float), np.asarray(CV, float).reshape(-1)

    search = ct._Run(ev, 3, n_var, N, GEN, seed, None, 0.1, 0.1, 0.7, 0.1, 0.1, None,
                     transition_mode=mode, duplicate_angle=duplicate_angle, phase1_patience=patience)
    search.initialize()
    search.phase1()
    before = np.array([p[0] for p in search.permanent]) if search.permanent else np.empty((0, 3))
    search.transition()
    after = np.array([p[0] for p in search.permanent]) if search.permanent else np.empty((0, 3))
    search.phase2()
    X, F, CV, _ = search.result()
    return name, seed, config, before.tolist(), after.tolist(), F[CV <= 0].tolist(), search.phase1_end / search.budget


def anchor_metrics(A, C):
    if len(A) == 0:
        return 0.0, np.nan, 0, 0
    d_ac, _ = cKDTree(C).query(A)
    d_ca, _ = cKDTree(A).query(C)
    # distinct anchors: greedy merge of anchors closer than TOL
    distinct = []
    for a in A:
        if not distinct or np.min(np.linalg.norm(np.array(distinct) - a, axis=1)) >= TOL:
            distinct.append(a)
    return (d_ca < TOL).mean(), (d_ac < TOL).mean(), len(A), len(distinct)


def main():
    seeds = range(1, int(sys.argv[1]) + 1) if len(sys.argv) > 1 else range(1, 16)
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    configs = sys.argv[3].split(",") if len(sys.argv) > 3 else list(CONFIGS)
    jobs = [(p, s, c) for p in PROBLEMS for s in seeds for c in configs]
    with Pool(procs) as pool:
        out = pool.map(run_once, jobs)
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"))

    print(f"Permanent anchors (medians over {len(seeds)} seeds; TOL = {TOL})\n")
    print(f"{'problem':8} {'configuration':18} {'stage':9} {'anchors':>7} {'distinct':>8} {'recall':>7} {'precision':>9}")
    final = {}
    for name in PROBLEMS:
        PF = reference_front(name)
        ideal, nadir = PF.min(0), PF.max(0)
        scale = np.maximum(nadir - ideal, 1e-12)
        Z = (PF - ideal) / scale
        C, _ = instance_corners(name, 3, Z, ideal, scale)
        stages = {}
        for n_, s, config, before, after, F, p1 in out:
            if n_ != name:
                continue
            norm = lambda X: (np.array(X).reshape(-1, 3) - ideal) / scale  # noqa: E731
            stages.setdefault((config, "phase 1"), []).append(anchor_metrics(norm(before), C))
            stages.setdefault((config, "after"), []).append(anchor_metrics(norm(after), C))
            Fn = norm(F)
            final.setdefault(name, {}).setdefault(config, []).append(
                (igd_plus(Fn, Z), hypervolume(Fn, 3), corners_found(C, Fn), p1))
        for (config, stage), vals in stages.items():
            v = np.array(vals, float)
            print(f"{name:8} {config:18} {stage:9} {np.median(v[:, 2]):7.0f} {np.median(v[:, 3]):8.0f} "
                  f"{np.median(v[:, 0]):7.2f} {np.nanmedian(v[:, 1]):9.2f}")
    print("\nFinal population (medians; p = two-sided Mann-Whitney against the published configuration)\n")
    print(f"{'problem':8} {'configuration':18} | {'IGD+':>7} {'p':>6} | {'HV':>7} {'p':>6} | {'corners':>7} | {'phase 1':>7}")
    for name, res in final.items():
        base = np.array(res[configs[0]])
        for config in configs:
            a = np.array(res[config])
            p = [mannwhitneyu(a[:, k], base[:, k]).pvalue if np.ptp(np.r_[a[:, k], base[:, k]]) > 0 else 1.0
                 for k in range(2)]
            print(f"{name:8} {config:18} | {np.median(a[:, 0]):7.4f} {p[0]:6.3f} | "
                  f"{np.median(a[:, 1]):7.4f} {p[1]:6.3f} | {np.median(a[:, 2]):7.2f} | {np.median(a[:, 3]):7.2f}")


if __name__ == "__main__":
    main()
