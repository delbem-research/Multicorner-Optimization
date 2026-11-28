"""MEAMT by corners: corners defined by subsets of objectives, kept in an archive.

Pure NumPy, independent of any framework.

Algorithm
---------
Phase 1 (fraction `phase1_fraction` of the budget):
    the 2M masks of levels 1 and M-1 are refined in isolation by criterion V2, each
    with a population of about N / 2M. Their union, completed with random individuals,
    is the initial population of phase 2.

Phase 2, every generation:
    1. N offspring by SBX and polynomial mutation, with parents drawn from the
       population;
    2. R = parents + offspring + archive of corners (duplicates removed);
    3. corners: for each of the 2^M - 1 masks, two slots, the best point of R by V0 and
       the best by V2 (a corner is only replaced by a point that is better on the same
       criterion, because the previous one is in R);
    4. the nadir is estimated from the corners of level M-1; a level-1 corner only
       enters if it extends that nadir;
    5. if there are more than N/2 distinct corners, the angle selection itself chooses
       the most spread subset among them, starting from those of level M-1;
    6. environmental selection: constrained dominance, solutions inside the nadir, and
       angle-based selection (ABS) with the corners entering first.

Mask criteria (S = active objectives), with the ideal point at the origin:
    V0(x) = max_{i in S} f_i + 0.01 * sum_{all} f_i
    V2(x) = max_{i in S} f_i + 0.01 * sum_{outside S} f_i + 0.003 * sum_{i in S} f_i
Both are strictly increasing in every objective, so their minimum over any set is
never dominated by another member of the set.

Constraints: a feasible solution always beats an infeasible one; among infeasible
solutions, the smallest violation wins. Negative objectives: the criteria are computed
on F - z_low, with z_low = min(0, smallest value seen of each objective), which is the
same as z = 0 when the objectives are non-negative (DTLZ, MaF, WFG).

This is research code: it is not part of the ``multicorner`` package. It is a
translation of the "masks" mode of the original Portuguese code
(research/original/meamt_cantos.py) and gives identical results for the same seed and
options. The original also has an "angular" promotion mode, which led to a separate
algorithm and is not translated here.
"""
import itertools

import numpy as np

ACTIVE_WEIGHT_V2 = 3e-3
SUM_WEIGHT = 0.01


# ======================================================================================
# Utilities
# ======================================================================================


def masks(M, levels=None):
    """All subsets of the M objectives (as tuples of indices) with the given numbers of
    active objectives (all levels by default)."""
    ks = range(1, M + 1) if levels is None else sorted(set(levels))
    return [S for k in ks for S in itertools.combinations(range(M), k)]


def active_matrix(ms, M):
    """Boolean matrix (number of masks, M): True where the objective is active."""
    A = np.zeros((len(ms), M), dtype=bool)
    for i, S in enumerate(ms):
        A[i, list(S)] = True
    return A


def criterion(F, ACT, var, rho=None, rho_a=None):
    """Value of criterion `var` ("V0" or "V2") of every solution for every mask.

    F: (n, M), non-negative; ACT: (K, M). Returns (K, n). rho: weight of the sum term
    (default SUM_WEIGHT); rho_a: weight of the active objectives in V2 (default
    ACTIVE_WEIGHT_V2)."""
    rho = SUM_WEIGHT if rho is None else rho
    rho_a = ACTIVE_WEIGHT_V2 if rho_a is None else rho_a
    b = np.where(ACT[:, None, :], F[None], -np.inf).max(2)
    if var == "V0":
        return b + rho * F.sum(1)[None]
    inactive = np.where(ACT[:, None, :], 0.0, F[None]).sum(2)
    active = np.where(ACT[:, None, :], F[None], 0.0).sum(2)
    return b + rho * inactive + rho_a * active


def criterion_parts(F, ACT, var, rho, rho_a):
    """The same terms as criterion(), separated: (main term, tie-breaking term)."""
    b = np.where(ACT[:, None, :], F[None], -np.inf).max(2)
    if var == "V0":
        return b, np.broadcast_to(rho * F.sum(1)[None], b.shape)
    inactive = np.where(ACT[:, None, :], 0.0, F[None]).sum(2)
    active = np.where(ACT[:, None, :], F[None], 0.0).sum(2)
    return b, rho * inactive + rho_a * active


def lexicographic_rank(P, S, tol=0.0):
    """P, S: (K, n). Returns, per row, the position of each solution in the
    lexicographic order (first P, then S). Values of P less than tol apart count as tied
    (P is rounded to multiples of tol)."""
    Pq = np.round(P / tol) if tol > 0 else P
    order = np.lexsort((S, Pq), axis=-1)
    pos = np.empty(P.shape, dtype=float)
    np.put_along_axis(pos, order, np.broadcast_to(np.arange(P.shape[1], dtype=float), P.shape), axis=1)
    return pos


def fronts(F):
    """Non-dominance ranks (0 = first front), vectorized."""
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=int)
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    dom = le & lt
    cnt = dom.sum(0)
    rank = np.full(n, -1)
    r = 0
    current = np.flatnonzero(cnt == 0)
    while len(current):
        rank[current] = r
        cnt = cnt - dom[current].sum(0)
        cnt[rank >= 0] = -1
        current = np.flatnonzero(cnt == 0)
        r += 1
    return rank


def constrained_fronts(F, CV):
    """Feasible solutions ranked in fronts; infeasible ones after them, by increasing
    violation."""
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


def sbx(A, B, rng, eta=20.0, pc=0.9):
    """Bounded SBX (Deb and Agrawal) on [0, 1], the same form as DEAP's
    tools.cxSimulatedBinaryBounded and PlatEMO's. The unbounded version followed by
    clipping does NOT reach the tips of DTLZ9 (measured: 17-22 degrees, against 2-3
    degrees with this version; the target is 0)."""
    x1, x2 = np.minimum(A, B), np.maximum(A, B)
    dx = np.maximum(x2 - x1, 1e-14)
    u = rng.random(A.shape)

    def beta_q(beta):
        alpha = 2.0 - beta ** -(eta + 1)
        return np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))

    c1 = np.clip(0.5 * (x1 + x2 - beta_q(1 + 2 * x1 / dx) * dx), 0, 1)
    c2 = np.clip(0.5 * (x1 + x2 + beta_q(1 + 2 * (1 - x2) / dx) * dx), 0, 1)
    swap = rng.random(A.shape) < 0.5
    c1, c2 = np.where(swap, c2, c1), np.where(swap, c1, c2)
    cross = (rng.random(A.shape) < 0.5) & (np.abs(A - B) > 1e-14) & (rng.random(A.shape[:-1] + (1,)) < pc)
    return np.where(cross, c1, A), np.where(cross, c2, B)


def polynomial_mutation(X, rng, eta=20.0):
    """Bounded polynomial mutation (Deb), probability 1/D per variable, the same form
    as DEAP's tools.mutPolynomialBounded."""
    m = rng.random(X.shape) < 1.0 / X.shape[-1]
    u = rng.random(X.shape)
    dq1 = (2 * u + (1 - 2 * u) * (1 - X) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    dq2 = 1 - (2 * (1 - u) + 2 * (u - 0.5) * X ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(m, X + np.where(u < 0.5, dq1, dq2), X), 0, 1)


def angle_selection(Fn, anchors, n):
    """ABS: insert, one at a time, the candidate with the largest angle to its nearest
    selected point (farthest-first). The anchors enter first. Fn: normalized
    objectives. Works with cosines: maximizing the smallest angle is minimizing the
    largest cosine."""
    U = Fn / np.maximum(np.linalg.norm(Fn, axis=1, keepdims=True), 1e-12)
    sel = list(dict.fromkeys(int(a) for a in anchors))[:n]
    if len(sel) >= n:
        return np.array(sel[:n])
    if not sel:
        sel = [int(np.argmin(np.linalg.norm(Fn, axis=1)))]
    cmax = (U @ U[sel].T).max(1)
    cmax[sel] = 2.0
    while len(sel) < n:
        j = int(np.argmin(cmax))
        sel.append(j)
        cmax = np.maximum(cmax, U @ U[j])
        cmax[j] = 2.0
    return np.array(sel)


# ======================================================================================
# Algorithm
# ======================================================================================


def run(evaluate, n_obj, n_var, N, n_gen, seed=None, phase1_fraction=0.3, mu_phase1=None,
        corner_rule="masks", mask_levels=None, normalize=False, callback=None,
        stable_anchor=0, corners_callback=None, nadir_from="corners",
        sum_weight=SUM_WEIGHT, active_weight_v2=None, lex_slots=False,
        tie_break="sum", tie_tol=0.0,
        elite_k=0, elite_fraction=0.0, persistent_elite=False, elite_slots="all",
        parent_selection="random"):
    """Run MEAMT by corners.

    evaluate(X01) -> (F, CV): X01 in [0, 1]^n_var (map it to the problem's bounds
        inside evaluate); F (n, M); CV (n,) >= 0 (0 = feasible).
    N: population size. n_gen: number of generations; the total budget is
        N * (n_gen + 1) evaluations, counting the initial population.
    phase1_fraction: fraction of the budget for phase 1.
    mu_phase1: population of each mask in phase 1 (default N // 2M). On DTLZ9 the tips
        were only reached with about 24 000 evaluations per mask (for instance 60
        individuals x 400 generations); with about 5 000, no split reached them.
    normalize: if True, the mask criteria use each objective divided by the range of
        the current non-dominated set (origin kept at zero). In phase 1 the range is
        estimated from the populations of all masks together. Needed on problems with
        objectives on different scales (MaF4, MaF5).
    stable_anchor: K > 0 makes only the corners that stay the same for K consecutive
        generations (in some slot) enter as anchors of the angle selection; the others
        stay in the archive and compete normally. 0 = all corners are anchors.
    nadir_from: "corners" (level M-1 extended by level 1) or "nd" (maximum of each
        objective over the non-dominated set). With "corners", solutions other than
        corners that have not reached the tips yet are outside the nadir and are
        discarded.
    sum_weight: rho, weight of the sum term of the criteria (default 0.01). Near a tip
        where the active objective is almost flat (DPF4, with squared objectives) or
        with different scales (MaF4), a large rho makes the corner stop before the tip;
        1e-4 fixed both cases in the tests.
    active_weight_v2: weight of the active objectives in V2 (default 0.3 * sum_weight).
    elite_k, elite_fraction: reproduction directed to the corners. For each slot, the
        elite is the elite_k best solutions of the population (plus the archive) on the
        criterion of that slot, the closest to its target. A fraction elite_fraction of
        the N offspring of each generation comes from crossovers inside the elite of a
        randomly drawn slot; the rest from parents drawn from the population. The
        number of offspring, and therefore the budget, does not change. 0 = off.
    persistent_elite: if True, the elites are chosen in R (after the evaluation) and
        kept in the archive, so they take part in R in the following generations even
        if the angle selection does not choose them, like a subpopulation per slot.
    elite_slots: "all" or "lex" (only the lexicographic slots, which require
        lex_slots).
    parent_selection: "random" (default) or "periphery": in phase 2, each parent is
        chosen by binary tournament, won by the one with the largest sum of angular
        distances to the corners of the previous generation (feasible beats
        infeasible).
    tie_break: "sum" (default: criterion = maximum of the active objectives + sum
        term) or "lexicographic" (compares only the maximum of the active objectives;
        the sum term only decides when the maximum ties). In the lexicographic mode the
        absolute value of rho does not matter, only the ratio between inactive and
        active objectives in V2.
    tie_tol: in the lexicographic mode, maxima less than tie_tol apart (on the scale of
        the objectives) count as tied. 0 = only exact ties.
    lex_slots: if True, adds, for each mask S and each inactive objective j, a slot with
        the criterion L_j = max_S f + rho * f_j + 1e-6 * sum(f). Resolves ties in which
        the sum of the objectives is constant (lower edge of DTLZ8): among the points
        with the smallest maximum, it chooses the one with the smallest f_j.
    corners_callback(F_corners, age): optional, called every generation of phase 2.
    corner_rule: "masks" (the proposal) or "maoeacs" (distance to the axis and minimum
        of each objective, for comparison).
    mask_levels: levels used in phase 2 (default: all up to 10 objectives; above that,
        1, 2, M-2 and M-1, because 2^M - 1 masks become expensive).
    callback(X01, F, CV, rank, n_corners): called once per generation.

    Returns (X01, F, CV) of the final population.
    """
    if corner_rule not in ("masks", "maoeacs"):
        raise ValueError("corner_rule must be 'masks' or 'maoeacs'")

    M, D = n_obj, n_var
    rng = np.random.default_rng(seed)
    maxfe = N * (n_gen + 1)
    fes = 0
    z_low = np.zeros(M)

    def evaluate_counted(X):
        nonlocal fes, z_low
        F, CV = evaluate(X)
        F = np.asarray(F, dtype=float)
        CV = np.asarray(CV, dtype=float).reshape(-1)
        fes += len(X)
        z_low = np.minimum(z_low, F.min(0))
        return F, CV

    scale = np.ones(M)

    def update_scale(F, CV):
        nonlocal scale
        if not normalize:
            return
        r = constrained_fronts(F, CV)
        Fn = F[r == 0] - z_low
        scale = np.maximum(Fn.max(0), 1e-12)

    rho_a = 0.3 * sum_weight if active_weight_v2 is None else active_weight_v2

    def key(F, CV, ACT, var):
        """Criterion of every solution for every mask, with feasibility first; lower is
        better. In the lexicographic mode, the rank in the lexicographic order."""
        if tie_break == "lexicographic":
            P, S = criterion_parts((F - z_low) / scale, ACT, var, sum_weight, rho_a)
            feasible = CV <= 0
            if feasible.any():
                P = np.where(feasible[None, :], P, np.inf); S = np.where(feasible[None, :], S, np.inf)
            else:
                P = np.broadcast_to(CV[None, :], P.shape).copy(); S = np.zeros_like(P)
            return lexicographic_rank(P, np.asarray(S, dtype=float), tie_tol)
        c = criterion((F - z_low) / scale, ACT, var, sum_weight, rho_a)
        feasible = CV <= 0
        if feasible.any():                                  # feasible always wins
            c = np.where(feasible[None, :], c, np.inf)
        else:                                               # none feasible: smallest violation
            c = np.broadcast_to(CV[None, :], c.shape).copy()
        return c

    # ---------------- phase 1: isolated refinement of levels 1 and M-1 by V2
    m1 = masks(M, {1, M - 1})
    A1 = active_matrix(m1, M)
    K = len(m1)
    mu = max(4, N // K) if mu_phase1 is None else int(mu_phase1)
    X = rng.random((K, mu, D))
    F, CV = evaluate_counted(X.reshape(-1, D))
    F = F.reshape(K, mu, M); CV = CV.reshape(K, mu)
    ar = np.arange(K)[:, None]
    gens1 = max(0, int(phase1_fraction * maxfe) // (K * mu) - 1)

    def phase1_keys(F, CV):
        update_scale(F.reshape(-1, M), CV.reshape(-1))
        return np.stack([key(F[i], CV[i], A1[i:i + 1], "V2")[0] for i in range(K)])

    for _ in range(gens1):
        if fes + K * mu > maxfe:
            break
        k = phase1_keys(F, CV)

        def tournament():
            i, j = rng.integers(0, mu, (2, K, mu))
            return np.where(k[ar, i] <= k[ar, j], i, j)

        C, _ = sbx(X[ar, tournament()], X[ar, tournament()], rng)
        C = polynomial_mutation(C, rng)
        FC, CVC = evaluate_counted(C.reshape(-1, D))
        X2 = np.concatenate([X, C], 1)
        F2 = np.concatenate([F, FC.reshape(K, mu, M)], 1)
        CV2 = np.concatenate([CV, CVC.reshape(K, mu)], 1)
        o = np.argsort(phase1_keys(F2, CV2), 1)[:, :mu]
        X, F, CV = X2[ar, o], F2[ar, o], CV2[ar, o]
        if callback is not None:
            PX, PF, PC = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
            callback(PX, PF, PC, constrained_fronts(PF, PC), 0)

    PX, PF, PCV = X.reshape(-1, D), F.reshape(-1, M), CV.reshape(-1)
    if len(PX) < N and fes + (N - len(PX)) <= maxfe:
        XR = rng.random((N - len(PX), D))
        FR, CR = evaluate_counted(XR)
        PX, PF, PCV = np.vstack([PX, XR]), np.vstack([PF, FR]), np.concatenate([PCV, CR])
    elif len(PX) > N:
        o = rng.choice(len(PX), N, replace=False)
        PX, PF, PCV = PX[o], PF[o], PCV[o]

    # ---------------- phase 2
    if mask_levels is None:
        mask_levels = range(1, M + 1) if M <= 10 else {1, 2, M - 2, M - 1}
    all_masks = masks(M, mask_levels)
    AT = active_matrix(all_masks, M)
    level = AT.sum(1)
    LEX_K = np.array([k for k in range(len(all_masks)) for j in range(M) if not AT[k, j]], dtype=int)
    LEX_J = np.array([j for k in range(len(all_masks)) for j in range(M) if not AT[k, j]], dtype=int)

    def lex_key(F, CV):
        """Criterion of the lexicographic slots (lex_slots), with feasibility first."""
        Fz = (F - z_low) / scale
        b = np.where(AT[LEX_K][:, None, :], Fz[None], -np.inf).max(2)
        if tie_break == "lexicographic":
            S = Fz[:, LEX_J].T + 1e-6 * Fz.sum(1)[None]
            feasible = CV <= 0
            if feasible.any():
                b = np.where(feasible[None, :], b, np.inf); S = np.where(feasible[None, :], S, np.inf)
            else:
                b = np.broadcast_to(CV[None, :], b.shape).copy(); S = np.zeros_like(b)
            return lexicographic_rank(b, S, tie_tol)
        c = b + sum_weight * Fz[:, LEX_J].T + 1e-6 * Fz.sum(1)[None]
        feasible = CV <= 0
        if feasible.any():
            return np.where(feasible[None, :], c, np.inf)
        return np.broadcast_to(CV[None, :], c.shape).copy()

    def elite_criteria(F, CV):
        rows = []
        if elite_slots != "lex":
            rows += [key(F, CV, AT, "V0"), key(F, CV, AT, "V2")]
        if lex_slots and len(LEX_K):
            rows.append(lex_key(F, CV))
        return np.vstack(rows) if rows else np.zeros((0, len(F)))

    stored_elites = None
    previous_corners = None    # (F of the corners, ideal, nadir) of the previous generation, for the tournament

    def choose_parents(n):
        if parent_selection != "periphery" or previous_corners is None:
            return rng.integers(0, len(PX), (2, n))
        Fc, z0, n0 = previous_corners
        scale0 = np.maximum(n0 - z0, 1e-12)
        U = (PF - z0) / scale0; U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        V = (Fc - z0) / scale0; V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        total = np.degrees(np.arccos(np.clip(U @ V.T, -1, 1))).sum(1)
        total = np.where(PCV <= 0, total, -1e9 - PCV)      # feasible wins; among infeasible, smallest violation
        i, j = rng.integers(0, len(PX), (2, 2, n))
        return np.where(total[i] >= total[j], i, j)

    archX = np.zeros((0, D)); archF = np.zeros((0, M)); archC = np.zeros(0)
    n_corners = 0
    slot_age = {}             # slot -> (solution that occupies it, consecutive generations)

    while fes + N <= maxfe:
        # ----- reproduction
        n_el = 2 * (int(round(elite_fraction * N)) // 2) if (elite_k > 0 and elite_fraction > 0) else 0
        n_un = N - n_el
        pa, pb = choose_parents((n_un + 1) // 2)
        c1, c2 = sbx(PX[pa], PX[pb], rng)
        QX = polynomial_mutation(np.vstack([c1, c2]), rng)[:n_un]
        if n_el > 0:
            if persistent_elite and stored_elites is not None:
                GX, valid = stored_elites
            else:
                GX = np.vstack([PX, archX]); GF = np.vstack([PF, archF]); GC = np.concatenate([PCV, archC])
                crit = elite_criteria(GF, GC)
                elites = np.argsort(crit, 1)[:, :elite_k]
                valid = [e[np.isfinite(crit[v, e])] for v, e in enumerate(elites)]
            valid = [e for e in valid if len(np.unique(e)) >= 2]
            if valid:
                ea, eb = [], []
                for _ in range(n_el // 2):
                    e = valid[rng.integers(len(valid))]
                    i, j = rng.choice(e, 2, replace=False); ea.append(i); eb.append(j)
                d1, d2 = sbx(GX[ea], GX[eb], rng)
                QX = np.vstack([QX, polynomial_mutation(np.vstack([d1, d2]), rng)])
            else:
                pa, pb = rng.integers(0, len(PX), (2, n_el // 2))
                d1, d2 = sbx(PX[pa], PX[pb], rng)
                QX = np.vstack([QX, polynomial_mutation(np.vstack([d1, d2]), rng)])
        QF, QC = evaluate_counted(QX)
        RX = np.vstack([PX, QX, archX]); RF = np.vstack([PF, QF, archF]); RC = np.concatenate([PCV, QC, archC])
        RX, ui = np.unique(RX, axis=0, return_index=True)
        RF, RC = RF[ui], RC[ui]
        rank = constrained_fronts(RF, RC)
        nd = np.flatnonzero(rank == 0)
        F1 = RF[nd]

        # ----- corners
        update_scale(RF, RC)
        if corner_rule == "masks":
            cand, lev = [], []
            for var in ("V0", "V2"):
                cand += list(np.argmin(key(RF, RC, AT, var), 1))
                lev += list(level)
            if lex_slots and len(LEX_K):
                cand += list(np.argmin(lex_key(RF, RC), 1))
                lev += list(level[LEX_K])
            cand = np.array(cand); lev = np.array(lev)
            new_age = {}
            for v_, c_ in enumerate(cand):
                x_key = RX[c_].tobytes()
                prev = slot_age.get(v_)
                new_age[v_] = (x_key, prev[1] + 1 if prev is not None and prev[0] == x_key else 0)
            slot_age = new_age
            solution_age = {}
            for v_, c_ in enumerate(cand):
                solution_age[int(c_)] = max(solution_age.get(int(c_), 0), slot_age[v_][1])
            top = cand[lev == M - 1] if (lev == M - 1).any() else cand
            nad = RF[top].max(0)
            for f in RF[cand[lev == 1]]:               # level 1 only enters if it extends the nadir
                if (f > nad + 1e-12).any():
                    nad = np.maximum(nad, f)
            corners = np.array(list(dict.fromkeys([int(c) for c in top] + [int(c) for c in cand])))
            n_anchors = len(set(int(c) for c in top))
        else:                                           # MaOEA-CS rule
            dist = np.sqrt(np.maximum((F1 ** 2).sum(1, keepdims=True) - F1 ** 2, 0))
            P1 = nd[np.argmin(dist, 0)]; P2 = nd[np.argmin(F1, 0)]
            nad = RF[P1].max(0)
            extra = [int(p) for p in P2 if (RF[p] > nad + 1e-12).any()]
            for p in extra:
                nad = np.maximum(nad, RF[p])
            corners = np.array(list(dict.fromkeys([int(p) for p in P1] + extra)))
            n_anchors = M

        if nadir_from == "nd":
            nad = F1.max(0)
        zst = F1.min(0)
        sc = np.maximum(nad - zst, 1e-12)
        if len(corners) > N // 2:                       # cap of N/2 corners
            sub = angle_selection((RF[corners] - zst) / sc, list(range(min(n_anchors, len(corners)))), N // 2)
            corners = corners[sub]
        n_corners = len(corners)
        archX, archF, archC = RX[corners].copy(), RF[corners].copy(), RC[corners].copy()
        previous_corners = (RF[corners].copy(), zst.copy(), nad.copy())
        if persistent_elite and elite_k > 0 and elite_fraction > 0:
            crit = elite_criteria(RF, RC)
            if len(crit):
                el = np.argsort(crit, 1)[:, :elite_k]
                members = np.unique(np.concatenate([e[np.isfinite(crit[v, e])] for v, e in enumerate(el)] + [np.array(corners, int)]))
                index_of = {int(m): p for p, m in enumerate(members)}
                stored_valid = [np.array([index_of[int(i)] for i in e[np.isfinite(crit[v, e])]], int) for v, e in enumerate(el)]
                stored_elites = (RX[members].copy(), stored_valid)
                extra = np.setdiff1d(members, np.array(corners, int))
                archX = np.vstack([archX, RX[extra]]); archF = np.vstack([archF, RF[extra]]); archC = np.concatenate([archC, RC[extra]])
        if corner_rule == "masks":
            ages = np.array([solution_age.get(int(c_), 0) for c_ in corners])
        else:
            ages = np.full(len(corners), 10 ** 9)
        if corners_callback is not None:
            corners_callback(RF[corners], ages)
        anchors = corners[ages >= stable_anchor] if stable_anchor > 0 else corners

        # ----- environmental selection
        if len(nd) <= N:
            chosen = list(nd)
            r = 1
            while len(chosen) < N:
                fr = np.flatnonzero(rank == r); r += 1
                if len(fr) == 0:
                    break
                if len(chosen) + len(fr) <= N:
                    chosen += list(fr)
                else:
                    pool = np.array(chosen + list(fr))
                    s = angle_selection((RF[pool] - zst) / sc, list(range(len(chosen))), N)
                    chosen = list(pool[s])
            idx = np.array(chosen)
        else:
            inside = nd[(RF[nd] <= nad + 1e-9).all(1)]
            outside = np.setdiff1d(nd, inside)
            base = np.array(list(dict.fromkeys(list(anchors) + list(corners) + list(inside))))
            if len(base) >= N:
                s = angle_selection((RF[base] - zst) / sc, list(range(len(anchors))), N)
                idx = base[s]
            else:
                d_out = np.linalg.norm((RF[outside] - zst) / sc, axis=1)
                idx = np.concatenate([base, outside[np.argsort(d_out)[:N - len(base)]]])
        PX, PF, PCV = RX[idx], RF[idx], RC[idx]
        if callback is not None:
            callback(PX, PF, PCV, constrained_fronts(PF, PCV), n_corners)

    return PX, PF, PCV
