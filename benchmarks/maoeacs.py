"""MaOEA-CS: reimplementation from the paper, as faithful as possible.

Cai, X.; Sun, H.; Zhu, C.; Li, Z.; Zhang, Q. Locating the boundaries of Pareto
fronts: a many-objective evolutionary algorithm based on corner solution search.
arXiv:1806.02967, 2018.

This is NOT the authors' code. Each step follows the text; the points where the paper
is ambiguous or silent are marked with [DECISION]:

 [DECISION 1] ABS, Algorithm 6, line 14: the paper writes theta_i = max{...}, but
     defines theta_i as the MINIMUM angle to the nearest already selected neighbour.
     Only "min" is consistent with that definition; we use min.
 [DECISION 2] Switch of delta (Eq. 11): the text does not say whether it happens only
     once. If it were re-evaluated every generation, delta would oscillate between 0.9
     and 0.1. We switch only once.
 [DECISION 3] Exploitative mutation (Eq. 10): implemented exactly as printed, with the
     two "rand" independent; values outside the bounds are clipped (the paper does not
     say what to do).
 [DECISION 4] Exploratory search: the paper does not specify the parent selection; we
     use pairs drawn from the population.
 [DECISION 5] "Solutions closest to z*" (Algorithm 5): Euclidean distance in the raw
     objectives, as written.
 [DECISION 6] Constraints: the paper does not handle them. As an extension, the
     non-dominated sorting uses Deb's rule (feasible beats infeasible; among infeasible,
     the smallest violation). Without constraints (CV = 0), the behaviour is the
     paper's.
 [DECISION 7] Division by zero: guarded with 1e-12 in Eq. 11 and Eq. 13.
 [DECISION 8] Corner search (Eq. 7): the perpendicular distance to each axis is
     computed in the raw objectives, without subtracting the ideal point (the paper
     does not say).
 [DECISION 9] Duplicate solutions in R = P U Q are removed before selection (the paper
     does not mention it); this prevents copies from filling the population.

Parameters from the paper (Section IV-B): delta = 0.9; SBX with p_c = 1 and
eta_c = 20; polynomial mutation with p_m = 1/D and eta_m = 20; switch threshold
0.001*m; len = 50; population 25*m; budget max(100000, 10000*D). In the benchmark, the
population and the budget follow the protocol and are the same for all algorithms.

Validation: on MaF2 with 5 objectives (population 125, 140 000 evaluations), IGD of
0.0996 and 0.0983 with two seeds, against 0.1006 in the paper.
"""
import numpy as np


def fronts(F):
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=int)
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    dom = le & lt
    count = dom.sum(0)
    rank = np.full(n, -1)
    r, current = 0, np.flatnonzero(count == 0)
    while len(current):
        rank[current] = r
        count = count - dom[current].sum(0)
        count[rank >= 0] = -1
        current = np.flatnonzero(count == 0)
        r += 1
    return rank


def constrained_fronts(F, CV):
    rank = np.empty(len(F), dtype=int)
    feasible = CV <= 0
    if feasible.any():
        rank[feasible] = fronts(F[feasible])
        base = rank[feasible].max() + 1
    else:
        base = 0
    if (~feasible).any():
        _, level = np.unique(CV[~feasible], return_inverse=True)
        rank[~feasible] = base + level
    return rank


def sbx(A, B, rng, eta=20.0, pc=1.0):
    x1, x2 = np.minimum(A, B), np.maximum(A, B)
    dx = np.maximum(x2 - x1, 1e-14)
    u = rng.random(A.shape)

    def bq(beta):
        alpha = 2.0 - beta ** -(eta + 1)
        return np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))
    c1 = np.clip(0.5 * (x1 + x2 - bq(1 + 2 * x1 / dx) * dx), 0, 1)
    c2 = np.clip(0.5 * (x1 + x2 + bq(1 + 2 * (1 - x2) / dx) * dx), 0, 1)
    swap = rng.random(A.shape) < 0.5
    c1, c2 = np.where(swap, c2, c1), np.where(swap, c1, c2)
    cross = (rng.random(A.shape) < 0.5) & (np.abs(A - B) > 1e-14) & (rng.random(A.shape[:-1] + (1,)) < pc)
    return np.where(cross, c1, A), np.where(cross, c2, B)


def polynomial_mutation(X, rng, eta=20.0):
    m = rng.random(X.shape) < 1.0 / X.shape[-1]
    u = rng.random(X.shape)
    dq1 = (2 * u + (1 - 2 * u) * (1 - X) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    dq2 = 1 - (2 * (1 - u) + 2 * (u - 0.5) * X ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(m, X + np.where(u < 0.5, dq1, dq2), X), 0, 1)


def exploitative_mutation(X, rng, fe, max_fe):
    alpha = 0.7 * (-(1.0 - fe / max_fe))
    m = rng.random(X.shape) < 1.0 / X.shape[-1]
    r1 = rng.random(X.shape)
    r2 = np.maximum(rng.random(X.shape), 1e-300)
    rnd = 0.5 * (r1 - 0.5) * (1.0 - r2 ** alpha)
    return np.clip(np.where(m, X + rnd, X), 0, 1)


def corner_search(F):
    """Corner Solution Search (Algorithm 1). F: objectives of a non-dominated set.
    Returns (indices of the corners in F, nadir estimated by Eq. 9). [DECISION 8]"""
    d = np.sqrt(np.maximum((F ** 2).sum(1, keepdims=True) - F ** 2, 0))
    P1 = list(dict.fromkeys(int(i) for i in np.argmin(d, 0)))
    nadir = F[P1].max(0)
    Pc = list(P1)
    for j in np.argmin(F, 0):
        if (F[j] > nadir).any() and int(j) not in Pc:
            Pc.append(int(j))
    Pc = np.array(Pc)
    return Pc, F[Pc].max(0)


def abs_selection(Fq, corner_idx, zst, znad, N):
    Fn = (Fq - zst) / np.maximum(znad - zst, 1e-12)
    U = Fn / np.maximum(np.linalg.norm(Fn, axis=1, keepdims=True), 1e-12)
    sel = list(dict.fromkeys(int(i) for i in corner_idx))
    if len(sel) >= N:
        return np.array(sel[:N])
    theta = np.arccos(np.clip(U @ U[sel].T, -1, 1)).min(1)
    theta[sel] = -1.0
    while len(sel) < N:
        k = int(np.argmax(theta))
        sel.append(k)
        theta = np.minimum(theta, np.arccos(np.clip(U @ U[k], -1, 1)))
        theta[sel] = -1.0
    return np.array(sel)


def dsa_selection(RX, RF, RC, N):
    rank = constrained_fronts(RF, RC)
    r1 = np.flatnonzero(rank == 0)
    F1 = RF[r1]
    zst = F1.min(0)
    pc_loc, znad = corner_search(F1)
    Pc = r1[pc_loc]
    if len(r1) > N:
        outside = (F1 > znad).any(1)
        p_out, p_in = r1[outside], r1[~outside]
        if len(p_in) > N:
            corner_pos = [int(np.flatnonzero(p_in == c)[0]) for c in Pc if c in p_in]
            idx = p_in[abs_selection(RF[p_in], corner_pos, zst, znad, N)]
        elif len(p_in) < N:
            d = np.linalg.norm(RF[p_out] - zst, axis=1)
            idx = np.concatenate([p_in, p_out[np.argsort(d)[:N - len(p_in)]]])
        else:
            idx = p_in
    elif len(r1) < N:
        rest = np.setdiff1d(np.arange(len(RF)), r1)
        d = np.linalg.norm(RF[rest] - zst, axis=1)
        idx = np.concatenate([r1, rest[np.argsort(d)[:N - len(r1)]]])
    else:
        idx = r1
    return idx, Pc, znad


def run(evaluate, n_obj, n_var, N, max_fe, seed=None, delta=0.9, threshold=None, len_=50, callback=None):
    """Run MaOEA-CS. evaluate(X) -> (F, CV) with X in [0, 1]^n_var; max_fe is the
    budget in evaluations. Returns (X, F, CV, info)."""
    M, D = n_obj, n_var
    rng = np.random.default_rng(seed)
    threshold = 0.001 * M if threshold is None else threshold
    fe = 0

    def evaluate_counted(X):
        nonlocal fe
        F, CV = evaluate(X)
        fe += len(X)
        return np.asarray(F, float), np.asarray(CV, float).reshape(-1)
    X = rng.random((N, D))
    F, CV = evaluate_counted(X)
    rank = constrained_fronts(F, CV)
    nd = np.flatnonzero(rank == 0)
    X, F, CV = X[nd], F[nd], CV[nd]
    pc_loc, znad = corner_search(F)
    Xc = X[pc_loc]
    nadir_history = [znad.copy()]
    switched, gen, switch_gen = False, 0, None
    while True:
        if rng.random() < delta:
            reps = len(X) // len(Xc)
            if reps == 0 or fe + reps * len(Xc) > max_fe:
                break
            QX = exploitative_mutation(np.repeat(Xc, reps, axis=0), rng, fe, max_fe)
        else:
            if fe + N > max_fe:
                break
            pa, pb = rng.integers(0, len(X), (2, (N + 1) // 2))
            c1, c2 = sbx(X[pa], X[pb], rng)
            QX = polynomial_mutation(np.vstack([c1, c2]), rng)[:N]
        QF, QC = evaluate_counted(QX)
        RX = np.vstack([X, QX]); RF = np.vstack([F, QF]); RC = np.concatenate([CV, QC])
        RX, ui = np.unique(RX, axis=0, return_index=True)                  # [DECISION 9]
        RF, RC = RF[ui], RC[ui]
        idx, Pc, znad = dsa_selection(RX, RF, RC, N)
        X, F, CV = RX[idx], RF[idx], RC[idx]
        Xc = RX[Pc]
        gen += 1
        nadir_history.append(znad.copy())
        if not switched and len(nadir_history) > len_:
            previous = nadir_history[-1 - len_]
            dt = np.max(np.abs(znad - previous) / np.maximum(np.abs(previous), 1e-12))
            if dt < threshold:
                delta = 1.0 - delta
                switched, switch_gen = True, gen
        if callback is not None:
            callback(X, F, CV, constrained_fronts(F, CV), len(Pc))
    return X, F, CV, dict(generations=gen, delta_switch=switch_gen, evaluations=fe)
