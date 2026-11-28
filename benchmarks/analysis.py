"""Analysis of the benchmark: IGD+, HV and corners found, with statistical tests.

Usage:  python analysis.py                          (tests against Corner Tables)
        python analysis.py --reference MaOEACS      (tests against another algorithm)
Reads fronts/front_<problem>_M<m>.csv (from export_fronts.m) and
results/<algorithm>/<problem>_M<m>_r<run>.csv (from the run scripts).
Writes, to the folder analysis/:
  - table_<indicator>.csv: mean (standard deviation) of each algorithm on each instance, with
    the result of the test against the reference algorithm: "+" (reference better), "-"
    (reference worse) or "=" (no significant difference);
  - ranking_<indicator>.csv: mean Friedman rank of each algorithm, with the p-value of the test;
  - reference_corners.csv: how many corners each front has under the angular definition;
  - table_islands.csv: islands of the MaF7 front covered by each algorithm (out of 2^(M-1); the
    maximum possible is the smaller of the population size and 2^(M-1)).

All indicators use the objectives normalized by the ideal and nadir points of the reference
front, so that problems with different scales are comparable.
"""
import glob
import os
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata

from instances import ALGORITHMS, instance_list

REFERENCE = sys.argv[sys.argv.index("--reference") + 1] if "--reference" in sys.argv else "CornerTables"
ALPHA = 0.05
NEIGHBOURS = 15          # neighbours used to decide whether a front point is a local maximum of the angle
CORNER_TOL = 0.02        # maximum distance (normalized objectives) for a corner to count as found


# ---------------------------------------------------------------- indicators
def igd_plus(F, Z):
    """IGD+: mean, over the reference points Z, of the modified distance to the set F."""
    if len(F) == 0:
        return np.nan
    d = np.full(len(Z), np.inf)
    for i in range(0, len(Z), 2000):
        Zi = Z[i:i + 2000]
        diff = np.maximum(F[None, :, :] - Zi[:, None, :], 0)
        d[i:i + 2000] = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    return d.mean()


def hypervolume(F, M, ref=1.1, samples=200000, seed=0):
    """HV of the normalized objectives with reference point 1.1. Exact up to 5 objectives
    (pymoo); above that, Monte Carlo with fixed samples (the same seed for all algorithms)."""
    if len(F) == 0:
        return np.nan                     # no feasible solution
    F = F[(F < ref).all(axis=1)]
    if len(F) == 0:
        return 0.0
    if M <= 5:
        from pymoo.indicators.hv import HV
        return float(HV(ref_point=np.full(M, ref))(F))
    rng = np.random.default_rng(seed)
    lo = F.min(axis=0)
    P = lo + rng.random((samples, M)) * (ref - lo)
    dominated = np.zeros(samples, dtype=bool)
    for i in range(0, len(F), 50):
        dominated |= (F[i:i + 50, None, :] <= P[None]).all(axis=2).any(axis=0)
    return dominated.mean() * np.prod(ref - lo)


def reference_corners(Z, k=NEIGHBOURS):
    """Corners of the reference front under the angular definition: points more peripheral
    (larger angle to the central axis) than their k nearest neighbours, in normalized
    objectives."""
    M = Z.shape[1]
    U = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    ang = np.arccos(np.clip(U @ (np.ones(M) / np.sqrt(M)), -1, 1))
    _, nbr = cKDTree(Z).query(Z, k=k + 1)
    return Z[ang > ang[nbr[:, 1:]].max(axis=1)]


def corners_found(C, F, tol=CORNER_TOL):
    """Fraction of the corners C reached: a corner counts if some point of F is closer than
    tol to it and has it as its nearest corner (each point counts for at most one corner)."""
    if len(C) == 0 or len(F) == 0:
        return np.nan
    d, j = cKDTree(C).query(F)
    return len(np.unique(j[d < tol])) / len(C)


def maf7_islands(F, M, tol=0.05, slack=0.005):
    """Islands of the MaF7 front covered by F (original objectives).
    The MaF7 (= DTLZ7) front is made of 2^(M-1) islands: each of the first M-1 objectives lies in
    [0, 0.2514] or in [0.6316, 0.8594] (the only values x at which phi(x) = (x/2)(1 + sin 3 pi x)
    exceeds phi at all smaller values; since h = M - sum phi(f_i) is separable, the condition holds
    coordinate by coordinate). A point covers an island if each f_i (i < M) lies in one of these
    intervals (with a small slack) and the last objective is at most tol above 2 h(f), the value of
    the front at that point."""
    if len(F) == 0:
        return np.nan
    Y = F[:, :M - 1]
    in_a = (Y >= -slack) & (Y <= 0.2514 + slack)
    in_b = (Y >= 0.6316 - slack) & (Y <= 0.8594 + slack)
    h = M - (Y / 2 * (1 + np.sin(3 * np.pi * Y))).sum(axis=1)
    ok = (in_a | in_b).all(axis=1) & (F[:, -1] <= 2 * h * (1 + tol))
    return float(len(np.unique((in_b[ok].astype(int) * (2 ** np.arange(M - 1))).sum(axis=1))))


LINEAR_AND_CONCAVE = {"DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "MaF5"}   # normalized corners: e_i
INVERTED = {"MaF1", "MaF4", "IDTLZ1"}                               # normalized corners: 1 - e_i
DETECTION = {"DTLZ5", "DTLZ8", "DTLZ9"}                             # detected, if stable


def maf2_vertices(M):
    """The 2^(M-1) corners of MaF2 (original objectives): each angle at pi/8 or 3*pi/8."""
    from itertools import product
    th = np.array(list(product([np.pi / 8, 3 * np.pi / 8], repeat=M - 1)))
    F = np.ones((len(th), M))
    for i in range(M):
        F[:, i] = np.prod(np.cos(th[:, :M - 1 - i]), axis=1)
        if i > 0:
            F[:, i] *= np.sin(th[:, M - 1 - i])
    return F


def instance_corners(name, M, Z, ideal, scale):
    """Reference corners (normalized objectives) and their origin, or (None, reason)."""
    if name in LINEAR_AND_CONCAVE:
        return np.eye(M), "analytical"
    if name in INVERTED:
        return 1.0 - np.eye(M), "analytical"
    if name == "MaF2":
        return (maf2_vertices(M) - ideal) / scale, "analytical"
    if name in DETECTION:
        C15, C30 = reference_corners(Z), reference_corners(Z, k=2 * NEIGHBOURS)
        if len(C15) == len(C30):
            return C15, "detected"
        return None, "unstable detection"
    return None, "no known shape"


# ---------------------------------------------------------------- reading
def read_runs(alg, name, M):
    files = sorted(glob.glob(os.path.join("results", alg, "%s_M%d_r*.csv" % (name, M))))
    out = []
    for path in files:
        A = np.loadtxt(path, delimiter=",", ndmin=2)
        F, CV = A[:, :M], A[:, M]
        out.append(F[CV <= 0])
    return out


# ---------------------------------------------------------------- tests
def holm(pvalues):
    p = np.asarray(pvalues, dtype=float); order = np.argsort(p); adjusted = np.empty_like(p)
    running = 0.0
    for position, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - position) * p[i]))
        adjusted[i] = running
    return adjusted


def main():
    os.makedirs("analysis", exist_ok=True)
    indicators = {"igdp": ("IGD+", +1), "hv": ("HV", -1), "corners": ("corners found", -1),
                  "islands": ("islands covered on MaF7", -1)}   # +1: lower is better
    values = {ind: {} for ind in indicators}       # values[ind][(name, M)][alg] = list per run
    corner_rows = []
    for name, M in instance_list():
        path = os.path.join("fronts", "front_%s_M%d.csv" % (name, M))
        if not os.path.exists(path):
            print("warning: missing front of %s with %d objectives" % (name, M)); continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            PF = np.loadtxt(path, delimiter=",", ndmin=2)
        if PF.size == 0:
            print("warning: the front of %s with %d objectives is empty; instance ignored" % (name, M)); continue
        ideal, nadir = PF.min(axis=0), PF.max(axis=0); scale = np.maximum(nadir - ideal, 1e-12)
        Z = (PF - ideal) / scale
        C, origin = instance_corners(name, M, Z, ideal, scale)
        corner_rows.append("%s,%d,%s,%s" % (name, M, len(C) if C is not None else "", origin))
        for alg in ALGORITHMS:
            runs = read_runs(alg, name, M)
            if not runs:
                continue
            Fn = [(F - ideal) / scale for F in runs]
            values["igdp"].setdefault((name, M), {})[alg] = [igd_plus(F, Z) for F in Fn]
            values["hv"].setdefault((name, M), {})[alg] = [hypervolume(F, M) for F in Fn]
            if C is not None:
                values["corners"].setdefault((name, M), {})[alg] = [corners_found(C, F) for F in Fn]
            if name == "MaF7":                               # original objectives, not normalized
                values["islands"].setdefault((name, M), {})[alg] = [maf7_islands(F, M) for F in runs]
        print("%s, M = %d: reference corners %s (%s); algorithms with results: %s"
              % (name, M, len(C) if C is not None else "-", origin,
                 ", ".join(values["igdp"].get((name, M), {}).keys()) or "none"), flush=True)
    with open(os.path.join("analysis", "reference_corners.csv"), "w") as f:
        f.write("problem,M,reference corners,origin\n" + "\n".join(corner_rows) + "\n")

    for ind, (label, direction_sign) in indicators.items():
        algs = [a for a in ALGORITHMS if any(a in v for v in values[ind].values())]
        header = "problem,M," + ",".join(algs)
        rows, score = [], {a: [0, 0, 0] for a in algs if a != REFERENCE}
        complete_means = []
        for (name, M), per_alg in values[ind].items():
            cells = {}
            valid = {a: np.asarray(v, dtype=float)[np.isfinite(np.asarray(v, dtype=float))] for a, v in per_alg.items()}
            others = [a for a in algs if a != REFERENCE and a in per_alg and len(valid[a])]
            if REFERENCE in per_alg and len(valid[REFERENCE]) and others:
                ref = valid[REFERENCE]
                pv = []; direction = {}
                for a in others:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            test = mannwhitneyu(ref, valid[a], alternative="two-sided")
                            pv.append(test.pvalue)
                            # direction from the U statistic: U > n1*n2/2 means the reference tends to have larger values
                            direction[a] = np.sign(test.statistic - len(ref) * len(valid[a]) / 2.0)
                        except ValueError:
                            pv.append(1.0)
                for a, p in zip(others, holm(pv)):
                    x = valid[a]
                    if p >= ALPHA or np.isnan(p):
                        s_ = "="; score[a][1] += 1
                    elif direction_sign * direction.get(a, np.sign(np.mean(ref) - np.mean(x))) < 0:     # reference better
                        s_ = "+"; score[a][0] += 1
                    else:
                        s_ = "-"; score[a][2] += 1
                    cells[a] = s_
            parts = []
            for a in algs:
                if a not in per_alg:
                    parts.append("")
                elif len(valid[a]) == 0:
                    parts.append("no feasible")
                else:
                    v = valid[a]
                    extra = "" if len(v) == len(per_alg[a]) else " [%d/%d feasible]" % (len(v), len(per_alg[a]))
                    parts.append("%.4g (%.2g)%s%s" % (v.mean(), v.std(), extra, (" " + cells[a]) if a in cells else ""))
            rows.append("%s,%d,%s" % (name, M, ",".join(parts)))
            if all(a in per_alg and len(valid[a]) for a in algs):
                complete_means.append([direction_sign * valid[a].mean() for a in algs])
        with open(os.path.join("analysis", "table_%s.csv" % ind), "w") as f:
            f.write(header + "\n" + "\n".join(rows) + "\n")
            f.write("\n%s against each algorithm (+ better / = no difference / - worse):\n" % REFERENCE)
            for a, (plus, equal, minus) in score.items():
                f.write("%s,%d / %d / %d\n" % (a, plus, equal, minus))
        if len(complete_means) >= 2 and len(algs) >= 3:
            Mx = np.array(complete_means)
            ranks = np.array([rankdata(row) for row in Mx]).mean(axis=0)
            p = friedmanchisquare(*Mx.T).pvalue
            with open(os.path.join("analysis", "ranking_%s.csv" % ind), "w") as f:
                f.write("algorithm,mean rank (1 = best)\n")
                for a, r in sorted(zip(algs, ranks), key=lambda t: t[1]):
                    f.write("%s,%.2f\n" % (a, r))
                f.write("Friedman test (%d instances),p = %.3g\n" % (len(Mx), p))
        print("%s: table saved (%d instances)" % (label, len(rows)))


if __name__ == "__main__":
    main()
