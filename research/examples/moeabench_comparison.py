"""Hierarchical MEAMT, MEAMT by corners and Corner Tables in the same MoeaBench study.

Requires DEAP and MoeaBench:
    pip install deap "git+https://github.com/monacofj/moeabench"
Run from the repository root:  python research/examples/moeabench_comparison.py
"""
import os
import sys

import moeabench as mb

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
sys.path.insert(0, os.path.join(here, "..", "..", "src"))
from moeabench_wrappers import CornersMEAMT, HierarchicalMEAMT  # noqa: E402
from multicorner.integrations.moeabench import CornerTables  # noqa: E402

algorithms = {
    "HierarchicalMEAMT (staged pairs)": HierarchicalMEAMT(population=92, generations=200, seed=1),
    "CornersMEAMT": CornersMEAMT(population=92, generations=200, seed=1),
    "CornerTables": CornerTables(population=92, generations=200, seed=1),
}

for name, moea in algorithms.items():
    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2(M=3)
    exp.moea = moea
    exp.run(repeat=3, silent=True)
    print(f"{name}: {[len(run.last_pop.objectives) for run in exp]} final points in 3 runs")
