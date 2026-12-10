"""Problems and reference fronts (3 objectives) used by the quick diagnostics.

DTLZ1, IDTLZ1 and MaF2 are reimplemented from PlatEMO's definitions; DTLZ2 and DTLZ8
come from multicorner.problems. Reference fronts are analytical (MaF2: the image of
the distance variables at 0.5)."""
import numpy as np

from multicorner.problems import dtlz2, dtlz8


def _lattice(m, H):
    """Weight vectors with m non-negative components summing to 1, in steps of 1/H."""
    rows = [(i, j, H - i - j) for i in range(H + 1) for j in range(H + 1 - i)]
    assert m == 3
    return np.array(rows, dtype=float) / H


def _dtlz1_like(M, inverted):
    D = M + 4

    def evaluate(X):
        XM = X[:, M - 1:]
        g = 100 * (D - M + 1 + ((XM - 0.5) ** 2 - np.cos(20 * np.pi * (XM - 0.5))).sum(1))
        ones = np.ones((len(X), 1))
        F = 0.5 * np.fliplr(np.cumprod(np.hstack([ones, X[:, :M - 1]]), 1)) \
            * np.hstack([ones, 1 - X[:, M - 2::-1]]) * (1 + g)[:, None]
        if inverted:
            F = (1 + g)[:, None] / 2 - F
        return F, np.zeros(len(X))
    return evaluate, D


def maf2(M=3):
    D = M + 9

    def evaluate(X):
        n = len(X)
        g = np.zeros((n, M))
        step = (D - M + 1) // M
        for m in range(M):
            cols = X[:, M - 1 + m * step: M - 1 + (m + 1) * step] if m < M - 1 else X[:, M - 1 + (M - 1) * step:]
            g[:, m] = ((cols / 2 + 0.25 - 0.5) ** 2).sum(1)
        th = (X[:, :M - 1] / 2 + 0.25) * np.pi / 2
        ones = np.ones((n, 1))
        F = (1 + g) * np.fliplr(np.cumprod(np.hstack([ones, np.cos(th)]), 1)) * np.hstack([ones, np.sin(th[:, ::-1])])
        return F, np.zeros(n)
    return evaluate, D


def _non_dominated(F):
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i] and ((F <= F[i]).all(1) & (F < F[i]).any(1)).any():
            keep[i] = False
    return F[keep]


PROBLEMS = {
    "DTLZ1": lambda: _dtlz1_like(3, False),
    "DTLZ2": lambda: dtlz2(3),
    "IDTLZ1": lambda: _dtlz1_like(3, True),
    "MaF2": maf2,
    "DTLZ8": lambda: dtlz8(3),
}


def reference_front(name):
    W = _lattice(3, 60)
    if name == "DTLZ1":
        return W / 2
    if name == "DTLZ2":
        return W / np.linalg.norm(W, axis=1, keepdims=True)
    if name == "IDTLZ1":
        return (1 - W) / 2
    if name == "MaF2":
        evaluate, D = maf2()
        g = np.linspace(0, 1, 61)
        A, B = np.meshgrid(g, g)
        X = np.full((A.size, D), 0.5)
        X[:, 0], X[:, 1] = A.ravel(), B.ravel()
        return _non_dominated(evaluate(X)[0])
    if name == "DTLZ8":
        T, J = np.array([0, 0, 1.0]), np.array([1 / 6, 1 / 6, 1 / 3])
        B, C = np.array([0.75, 0.25, 0]), np.array([0.25, 0.75, 0])
        t = np.linspace(0, 1, 300)[:, None]
        return np.vstack([T + (J - T) * t, J + (B - J) * W[:, [0]] + (C - J) * W[:, [1]]])
    raise KeyError(name)
