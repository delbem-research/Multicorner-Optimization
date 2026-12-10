"""Comparação rápida: fase 2 angular (atual) x fase 2 com vetores de referência dos cantos."""
import sys, time, json, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import multicorner as mc
from multicorner.problems import dtlz2, dtlz8
from analysis import igd_plus, hypervolume, instance_corners, corners_found

M, N, GEN = 3, 91, 500

def idtlz1(M=3):
    D = M + 4
    def ev(X):
        XM = X[:, M - 1:]
        g = 100 * (D - M + 1 + ((XM - 0.5) ** 2 - np.cos(20 * np.pi * (XM - 0.5))).sum(1))
        ones = np.ones((len(X), 1))
        F = 0.5 * np.fliplr(np.cumprod(np.hstack([ones, X[:, :M - 1]]), 1)) * np.hstack([ones, 1 - X[:, M - 2::-1]]) * (1 + g)[:, None]
        F = (1 + g)[:, None] / 2 - F
        return F, np.zeros(len(X))
    return ev, D

def maf2(M=3):
    D = M + 9
    def ev(X):
        n = len(X); g = np.zeros((n, M)); step = (D - M + 1) // M
        for m in range(M):
            cols = X[:, M - 1 + m * step: M - 1 + (m + 1) * step] if m < M - 1 else X[:, M - 1 + (M - 1) * step:]
            g[:, m] = ((cols / 2 + 0.25 - 0.5) ** 2).sum(1)
        th = (X[:, :M - 1] / 2 + 0.25) * np.pi / 2
        ones = np.ones((n, 1))
        F = (1 + g) * np.fliplr(np.cumprod(np.hstack([ones, np.cos(th)]), 1)) * np.hstack([ones, np.sin(th[:, ::-1])])
        return F, np.zeros(n)
    return ev, D

def nd(F):
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i]:
            dom = (F <= F[i]).all(1) & (F < F[i]).any(1)
            if dom.any(): keep[i] = False
    return F[keep]

def pf(name):
    W = mc.corner_tables.das_dennis(3, 60)
    if name == "DTLZ2": return W / np.linalg.norm(W, axis=1, keepdims=True)
    if name == "IDTLZ1": return (1 - W) / 2
    if name == "MaF2":
        ev, D = maf2(); g = np.linspace(0, 1, 61); A, B = np.meshgrid(g, g)
        X = np.full((A.size, D), 0.5); X[:, 0] = A.ravel(); X[:, 1] = B.ravel()
        return nd(ev(X)[0])
    if name == "DTLZ8":
        T = np.array([0, 0, 1.]); J = np.array([1/6, 1/6, 1/3]); Bv = np.array([.75, .25, 0]); Cv = np.array([.25, .75, 0])
        t = np.linspace(0, 1, 300)[:, None]
        return np.vstack([T + (J - T) * t, J + (Bv - J) * W[:, [0]] + (Cv - J) * W[:, [1]]])

PROBLEMS = {"DTLZ2": lambda: dtlz2(3), "IDTLZ1": idtlz1, "MaF2": maf2, "DTLZ8": lambda: dtlz8(3)}

def job(args):
    name, mode, seed = args
    ev, nv = PROBLEMS[name]()
    t = time.time()
    r = mc.run(ev, 3, nv, N, GEN, seed=seed, phase2=mode)
    return name, mode, seed, r.F[r.CV <= 0].tolist(), time.time() - t

if __name__ == "__main__":
    seeds = range(1, int(sys.argv[1]) + 1) if len(sys.argv) > 1 else range(1, 6)
    jobs = [(p, m, s) for p in PROBLEMS for m in ("angular", "reference") for s in seeds]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        out = pool.map(job, jobs)
    json.dump(out, open("results.json", "w"))
    print("tempo médio por execução: %.1fs" % np.mean([o[4] for o in out]))
