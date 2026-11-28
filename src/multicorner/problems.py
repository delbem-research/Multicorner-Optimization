"""A few standard test problems, vectorized, in the format expected by :func:`run`.

Each factory returns ``(evaluate, n_var)``, where ``evaluate(X) -> (F, CV)`` takes
``X`` in ``[0, 1]^n_var``. They are provided for examples and tests; for systematic
benchmarking use a dedicated framework such as pymoo, PlatEMO or MoeaBench.

References: ZDT1 (Zitzler, Deb and Thiele, 2000); DTLZ2, DTLZ7 and DTLZ8 (Deb, Thiele,
Laumanns and Zitzler, 2005).
"""
import numpy as np

__all__ = ["zdt1", "dtlz2", "dtlz7", "dtlz8"]


def zdt1(n_var=30):
    """ZDT1: two objectives, convex front, no constraints."""
    def evaluate(X):
        f1 = X[:, 0]
        g = 1.0 + 9.0 * X[:, 1:].mean(axis=1)
        f2 = g * (1.0 - np.sqrt(f1 / g))
        return np.column_stack([f1, f2]), np.zeros(len(X))
    return evaluate, n_var


def dtlz2(n_obj=3, k=10):
    """DTLZ2: spherical front (sum of squares equal to 1), no constraints."""
    M = n_obj

    def evaluate(X):
        g = ((X[:, M - 1:] - 0.5) ** 2).sum(axis=1)
        F = np.empty((len(X), M))
        for i in range(M):
            f = (1 + g) * np.prod(np.cos(X[:, :M - 1 - i] * np.pi / 2), axis=1)
            if i > 0:
                f = f * np.sin(X[:, M - 1 - i] * np.pi / 2)
            F[:, i] = f
        return F, np.zeros(len(X))
    return evaluate, M + k - 1


def dtlz7(n_obj=3, k=20):
    """DTLZ7: disconnected front with 2^(M-1) regions, no constraints."""
    M = n_obj

    def evaluate(X):
        g = 1 + 9 * X[:, M - 1:].mean(axis=1)
        F = np.empty((len(X), M))
        F[:, :M - 1] = X[:, :M - 1]
        h = M - (F[:, :M - 1] / (1 + g[:, None]) * (1 + np.sin(3 * np.pi * F[:, :M - 1]))).sum(axis=1)
        F[:, M - 1] = (1 + g) * h
        return F, np.zeros(len(X))
    return evaluate, M + k - 1


def dtlz8(n_obj=3, vars_per_obj=10):
    """DTLZ8: constrained problem whose front is a line plus a region of the simplex.

    CV is the sum of the violated amounts of the M inequality constraints.
    """
    M = n_obj
    n_var = M * vars_per_obj

    def evaluate(X):
        k = n_var // M
        F = np.stack([X[:, i * k:(i + 1) * k].mean(axis=1) for i in range(M)], axis=1)
        G = [F[:, M - 1] + 4 * F[:, j] - 1 for j in range(M - 1)]
        if M > 2:
            pair_min = np.min([F[:, i] + F[:, j] for i in range(M - 1) for j in range(M - 1) if i != j], axis=0)
        else:
            pair_min = 2 * F[:, 0]
        G.append(2 * F[:, M - 1] + pair_min - 1)
        # Constraints are g >= 0; the violation is the negative part.
        CV = np.maximum(-np.stack(G, axis=1), 0).sum(axis=1)
        return F, CV
    return evaluate, n_var
