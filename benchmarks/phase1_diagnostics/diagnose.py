"""Diagnostics of phase 1 and of the transition (3 objectives).

For every problem and seed, runs Corner Tables and measures the permanent anchors
(normalized by the ideal and nadir points of the reference front):

  * at the end of phase 1, before the transition;
  * after the transition, with transition="discard" (published) and "replace".

Metrics, with a corner counting as found within distance TOL:
  recall     fraction of the reference corners with an anchor within TOL;
  precision  fraction of the anchors within TOL of a reference corner;
  anchors    number of anchors; distinct = number after merging anchors within TOL.

Then compares the final populations of both transitions (IGD+, HV, corners found).

Usage: python diagnose.py [seeds] [processes]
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


def run_once(args):
    name, seed, mode = args
    evaluate, n_var = PROBLEMS[name]()

    def ev(X):
        F, CV = evaluate(X)
        return np.asarray(F, float), np.asarray(CV, float).reshape(-1)

    search = ct._Run(ev, 3, n_var, N, GEN, seed, None, 0.1, 0.1, 0.7, 0.1, 0.1, None, transition_mode=mode)
    search.initialize()
    search.phase1()
    before = np.array([p[0] for p in search.permanent]) if search.permanent else np.empty((0, 3))
    search.transition()
    after = np.array([p[0] for p in search.permanent]) if search.permanent else np.empty((0, 3))
    search.phase2()
    X, F, CV, _ = search.result()
    return name, seed, mode, before.tolist(), after.tolist(), F[CV <= 0].tolist()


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
    jobs = [(p, s, m) for p in PROBLEMS for s in seeds for m in ("discard", "replace")]
    with Pool(procs) as pool:
        out = pool.map(run_once, jobs)
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"))

    print(f"Phase 1 and transition (medians over {len(seeds)} seeds; TOL = {TOL})\n")
    print(f"{'problem':8} {'stage':22} {'anchors':>7} {'distinct':>8} {'recall':>7} {'precision':>9}")
    final = {}
    for name in PROBLEMS:
        PF = reference_front(name)
        ideal, nadir = PF.min(0), PF.max(0)
        scale = np.maximum(nadir - ideal, 1e-12)
        Z = (PF - ideal) / scale
        C, _ = instance_corners(name, 3, Z, ideal, scale)
        stages = {"end of phase 1": [], "after discard": [], "after replace": []}
        for n_, s, mode, before, after, F in out:
            if n_ != name:
                continue
            norm = lambda X: (np.array(X).reshape(-1, 3) - ideal) / scale  # noqa: E731
            if mode == "discard":
                stages["end of phase 1"].append(anchor_metrics(norm(before), C))
            stages[f"after {mode}"].append(anchor_metrics(norm(after), C))
            Fn = norm(F)
            final.setdefault(name, {}).setdefault(mode, []).append(
                (igd_plus(Fn, Z), hypervolume(Fn, 3), corners_found(C, Fn)))
        for stage, vals in stages.items():
            v = np.array(vals, float)
            print(f"{name:8} {stage:22} {np.median(v[:, 2]):7.0f} {np.median(v[:, 3]):8.0f} "
                  f"{np.median(v[:, 0]):7.2f} {np.nanmedian(v[:, 1]):9.2f}")
    print(f"\nFinal population (medians; p = two-sided Mann-Whitney)\n")
    print(f"{'problem':8} | {'IGD+ disc':>9} {'IGD+ repl':>9} {'p':>6} | {'HV disc':>7} {'HV repl':>7} {'p':>6} | "
          f"{'corn disc':>9} {'corn repl':>9}")
    for name, res in final.items():
        a, b = np.array(res["discard"]), np.array(res["replace"])
        p = [mannwhitneyu(a[:, k], b[:, k]).pvalue if np.ptp(np.r_[a[:, k], b[:, k]]) > 0 else 1.0 for k in range(3)]
        print(f"{name:8} | {np.median(a[:, 0]):9.4f} {np.median(b[:, 0]):9.4f} {p[0]:6.3f} | "
              f"{np.median(a[:, 1]):7.4f} {np.median(b[:, 1]):7.4f} {p[1]:6.3f} | "
              f"{np.median(a[:, 2]):9.2f} {np.median(b[:, 2]):9.2f}")


if __name__ == "__main__":
    main()
