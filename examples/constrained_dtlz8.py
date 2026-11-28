"""Constrained problem: three-objective DTLZ8, with bounds given explicitly.

DTLZ8's front is made of a line segment and a planar region, so its corners are not
the points aligned with the coordinate axes. The script also records the number of
feasible points per generation through the callback.

Run with:  python examples/constrained_dtlz8.py
"""
import numpy as np

import multicorner as mc
from multicorner import problems

evaluate, n_var = problems.dtlz8(n_obj=3)
feasible_per_generation = []


def record(X, F, CV):
    feasible_per_generation.append(int(np.sum(CV <= 0)))


result = mc.run(evaluate, n_obj=3, n_var=n_var, N=100, n_gen=400, seed=0,
                xl=0.0, xu=1.0, callback=record)

print(f"Feasible points: first generation {feasible_per_generation[0]}, "
      f"last generation {feasible_per_generation[-1]} of {len(result.F)}")
print("Permanent anchors (objectives):")
print(np.round(result.info["permanent_F"], 3))
