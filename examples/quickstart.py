"""Minimal example: two-objective ZDT1 with a user-defined evaluation function.

Run with:  python examples/quickstart.py
"""
import numpy as np

import multicorner as mc


def evaluate(X):
    # ZDT1: f1 = x1, f2 = g (1 - sqrt(f1 / g)); no constraints, so CV = 0.
    f1 = X[:, 0]
    g = 1.0 + 9.0 * X[:, 1:].mean(axis=1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2]), np.zeros(len(X))


result = mc.run(evaluate, n_obj=2, n_var=30, N=100, n_gen=200, seed=42)

print(f"Final population: {len(result.F)} points, {result.info['evaluations']} evaluations")
print(f"f1 range: [{result.F[:, 0].min():.3f}, {result.F[:, 0].max():.3f}]")
print(f"f2 range: [{result.F[:, 1].min():.3f}, {result.F[:, 1].max():.3f}]")
