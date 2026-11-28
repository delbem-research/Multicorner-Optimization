"""MEAMT by corners on DTLZ2 and on the constrained DTLZ8, with the default options
and with the nadir taken from the non-dominated set.

Run from the repository root:  python research/examples/run_corners_meamt.py
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
sys.path.insert(0, os.path.join(here, "..", "..", "src"))
import independent_corners as ic  # noqa: E402
from multicorner import problems  # noqa: E402

for name, (evaluate, n_var) in (("DTLZ2", problems.dtlz2(3)), ("DTLZ8", problems.dtlz8(3))):
    for options in ({}, {"nadir_from": "nd", "sum_weight": 1e-4}):
        n_corners = []
        X, F, CV = ic.run(evaluate, 3, n_var, N=92, n_gen=300, seed=1,
                          callback=lambda X, F, CV, rank, k: n_corners.append(k), **options)
        print(f"{name} {str(options):40s} feasible {np.mean(CV <= 0):.0%} | "
              f"corners in the archive at the end: {n_corners[-1]} | "
              f"objective ranges: {np.round(F.min(0), 3)} to {np.round(F.max(0), 3)}")
