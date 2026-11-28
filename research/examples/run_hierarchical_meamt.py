"""Hierarchical MEAMT on the three-objective DTLZ2, comparing the level-by-level variants.

Requires DEAP:  pip install deap
Run from the repository root:  python research/examples/run_hierarchical_meamt.py
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hierarchical_meamt as hm  # noqa: E402

N_OBJ, N_VAR, POP_SIZE, N_GEN = 3, 12, 92, 200


def evaluate(individual):
    """DTLZ2 for one individual (a list of floats in [0, 1])."""
    x = np.asarray(individual)
    g = ((x[N_OBJ - 1:] - 0.5) ** 2).sum()
    f = []
    for i in range(N_OBJ):
        v = (1 + g) * np.prod(np.cos(x[:N_OBJ - 1 - i] * np.pi / 2))
        if i > 0:
            v *= np.sin(x[N_OBJ - 1 - i] * np.pi / 2)
        f.append(float(v))
    return tuple(f)


variants = {
    "staged": hm.run_staged,
    "staged_pairs": hm.run_staged_pairs,
    "cumulative": hm.run_cumulative_from_level1,
    "frozen": hm.run_staged_frozen_tournament,
    "frozen_hybrid": hm.run_staged_frozen_hybrid,
}

for name, run in variants.items():
    random.seed(1)
    toolbox = hm.build_toolbox(evaluate, N_VAR, POP_SIZE, N_OBJ)
    population = toolbox.population()
    for ind, fit in zip(population, map(toolbox.evaluate, population)):
        ind.fitness.values = fit
    tables = run(population, N_OBJ, POP_SIZE, N_GEN, toolbox, cxpb=0.9, mutpb=1.0)
    F = np.array([ind.fitness.values for ind in tables[0]])
    # On DTLZ2 the front is the unit sphere: the norm measures convergence, and the
    # angle to each axis measures how close the archive gets to each corner.
    U = F / np.linalg.norm(F, axis=1, keepdims=True)
    corners = [np.degrees(np.arccos(np.clip(U[:, i], -1, 1))).min() for i in range(N_OBJ)]
    print(f"{name:14s} archive {len(F):3d} points | mean norm {np.linalg.norm(F, axis=1).mean():.3f} "
          f"| angle to the corners (degrees): {', '.join(f'{c:.1f}' for c in corners)}")
