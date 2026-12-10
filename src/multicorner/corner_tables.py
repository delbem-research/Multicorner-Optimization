"""Corner Tables: finding the corners of a Pareto front with adaptive tables.

IDEA
----
A corner is a non-dominated point whose angle to the central axis of the front is a
local maximum: no neighbour lies farther from the axis. The algorithm looks for these
points first (phase 1) and only then spreads the population over the front (phase 2).

HOW TO READ THIS FILE
---------------------
The entry point is run(), which calls four stages in order:

    initialize()  ->  phase1()  ->  transition()  ->  phase2()

Each stage is a method of the class _Run, and each step of a generation has its own
method (step1_..., steps2_3_..., step4_...). Above the class are the functions they
use, in the order in which they appear in the algorithm: genetic operators,
dominance fronts, geometry, anchor choice and table construction (phase 1), and
survivor selection (phase 2).

ONE GENERATION OF PHASE 1
-------------------------
    tables (K + 1 groups of mu points; each group follows one direction)
        |  step 1: each table produces mu offspring            -> make_offspring
        v
    candidates = table members + offspring
        |  step 2: the axis is re-estimated (every 10% of the budget) and each
        |          table chooses its new direction             -> build_tables
        |  step 3: each table keeps its mu best points         -> build_tables
        v
    new tables
        |  step 4: a table that stalled fixes a permanent anchor and is released
        v

FORMULAS (F~ = normalized objectives; theta = angle; e = central axis)
---------------------------------------------------------------------
Normalization     F~ = (F - ideal) / scale
                  ideal = smallest value of each objective among feasible points
                  scale = largest value of each objective on the first front, minus ideal

Angles            theta(u, v) = arccos(u . v),               u and v of unit length
                  theta_j     = arccos(F~_j . e / ||F~_j||)  angle of point j to the axis

Central axis      initial:       c = max(mean(F~), 1e-6),          e = c / ||c||
                  re-estimated:  m = mean(F~ of the extremes),     e = max(m, 1e-6) / ||.||
                  extremes = best point of each peripheral table + permanent anchors

Score             g(F~ | w) = max_i (F~_i / w_i) + rho * sum_i F~_i       (lower is better)
(augmented        infeasible: g = 1e12 + CV
Tchebycheff)

Directions        w_0 = e (central table);  w_k = max(F~_anchor_k / ||F~_anchor_k||, 1e-6)

Cell              cell(j) = argmin_k theta(F~_j, w_k of the previous generation)

Anchor            held:  maximizes sum(j) = theta_j + sum_p theta(j, p) + sum_a theta(j, a)
                         inside its own cell (p: permanent anchors; a: already chosen)
                  free:  maximizes theta_j + min(theta(j, p), theta(j, a)), over all points

Convergence       angle_rose     = record - old_record > TOLERANCE * |old_record|
(window of        score_improved = old_g - g          > TOLERANCE * |old_g|
WINDOW gens)      the anchor is fixed if neither is true

Truncation        the unprotected point with the smallest vector (d1, d2, d3), in
(phase 2)         lexicographic order, is removed; d_i = angle to the i-th nearest neighbour

CONVENTIONS
-----------
Decision variables are handled internally in [0, 1] and mapped to the user's bounds
before evaluation. F are the objectives (all minimized), one row per point; CV is the
constraint violation (CV <= 0 means feasible). Usage and parameters are documented in
the README and in docs/.
"""
from collections import namedtuple

import numpy as np

__all__ = [
    "run",
    "Result",
    "Table",
    "WINDOW",
    "TOLERANCE",
    "constrained_fronts",
    "angular_knn_truncation",
    "select_by_fronts",
]

# Phase 1 convergence test: a table is fixed when, over WINDOW generations, neither
# the angle record nor the score of its best point improved by more than TOLERANCE
# (relative).
WINDOW = 40
TOLERANCE = 1e-3


# A table: variables (X), objectives (F) and violation (CV) of its members, sorted by
# increasing score along the table's direction. The first member is always the best.
Table = namedtuple("Table", ["X", "F", "CV"])

# Output of run(): final population and diagnostic information.
Result = namedtuple("Result", ["X", "F", "CV", "info"])


# ======================================================================================
# Genetic operators
# ======================================================================================


def sbx_crossover(parents_a, parents_b, pc=0.9, eta=20):
    """Simulated binary crossover (SBX) with bounds [0, 1].

    Each pair crosses with probability pc and, within a pair, each variable crosses
    with probability 0.5, provided the parents differ in it. Returns both offspring;
    the algorithm uses only the first one.
    """
    x1, x2 = np.minimum(parents_a, parents_b), np.maximum(parents_a, parents_b)
    dx = np.maximum(x2 - x1, 1e-14)
    u = np.random.rand(*parents_a.shape)

    def beta_q(beta):
        alpha = 2.0 - beta ** -(eta + 1)
        return np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))

    # Bounded version: the spread factor of each child depends on the distance of the
    # pair to the bounds 0 and 1.
    c1 = np.clip(0.5 * (x1 + x2 - beta_q(1 + 2 * x1 / dx) * dx), 0, 1)
    c2 = np.clip(0.5 * (x1 + x2 + beta_q(1 + 2 * (1 - x2) / dx) * dx), 0, 1)
    # Swap variables between the two children with probability 0.5, so that there is
    # no positional bias.
    swap = np.random.rand(*parents_a.shape) < 0.5
    c1, c2 = np.where(swap, c2, c1), np.where(swap, c1, c2)
    # A variable only crosses if the pair crosses (probability pc) and the parents
    # differ in it.
    cross = (np.random.rand(*parents_a.shape) < 0.5) & (np.abs(parents_a - parents_b) > 1e-14)\
            & (np.random.rand(parents_a.shape[0], 1) < pc)
    return np.where(cross, c1, parents_a), np.where(cross, c2, parents_b)


def polynomial_mutation(X, eta=20):
    """Polynomial mutation with bounds [0, 1]: each variable mutates with probability
    1/n, with distribution index eta.
    """
    mutate = np.random.rand(*X.shape) < 1.0 / X.shape[1]
    u = np.random.rand(*X.shape)
    dq1 = (2 * u + (1 - 2 * u) * (1 - X) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    dq2 = 1 - (2 * (1 - u) + 2 * (u - 0.5) * X ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(mutate, X + np.where(u < 0.5, dq1, dq2), X), 0, 1)


# ======================================================================================
# Dominance and fronts
# ======================================================================================


def _fronts(F):
    """Index of the non-dominated front of each point (0 is the first front).

    Builds the dominance matrix at once and peels off the fronts. Cost O(n^2 M) in
    time and memory.
    """
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=int)
    less_or_equal = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    # dominates[a, b]: a is less than or equal to b in every objective, and b is not
    # less than or equal to a in every objective, that is, a dominates b.
    dominates = less_or_equal & ~less_or_equal.T
    dominated_by = dominates.sum(0)
    rank = np.full(n, -1)
    level = 0
    current = np.flatnonzero(dominated_by == 0)
    # The current front is the set of points with no remaining dominator. Removing it
    # discounts the dominations it exerted; already ranked points get -1 so that they
    # do not come back.
    while len(current):
        rank[current] = level
        dominated_by = dominated_by - dominates[current].sum(0)
        dominated_by[rank >= 0] = -1
        current = np.flatnonzero(dominated_by == 0)
        level += 1
    return rank


def constrained_fronts(F, CV):
    """Constrained front index of each point (0 is the first front).

    Feasible points are ranked by dominance and, after all of them, infeasible points
    are ranked in levels of increasing violation. Equal violations share a level.
    """
    rank = np.empty(len(F), dtype=int)
    feasible = CV <= 0
    if feasible.any():
        rank[feasible] = _fronts(F[feasible])
        next_level = rank[feasible].max() + 1
    else:
        next_level = 0
    if (~feasible).any():
        _, level = np.unique(CV[~feasible], return_inverse=True)
        rank[~feasible] = next_level + level
    return rank


# ======================================================================================
# Geometry and normalization
# ======================================================================================


def unit_vectors(V):
    """Divide each row by its own norm, with a floor of 1e-12 for null vectors."""
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def angles(U, V):
    """Angles, in radians, between the rows of U and the rows of V, which must be unit
    vectors: theta(u, v) = arccos(u . v).
    """
    return np.arccos(np.clip(U @ V.T, -1, 1))


def ideal_point(F, CV):
    """Smallest value of each objective among feasible points; among all points if
    none is feasible.
    """
    feasible = CV <= 0
    return (F[feasible] if feasible.any() else F).min(axis=0)


def first_front(F, CV):
    """Mask of the non-dominated points among the feasible ones. Without feasible
    points, marks those with the smallest violation.
    """
    feasible = CV <= 0
    mask = np.zeros(len(F), dtype=bool)
    if feasible.any():
        G = F[feasible]
        less_or_equal = (G[:, None, :] <= G[None, :, :]).all(axis=2)
        dominates = less_or_equal & ~less_or_equal.T
        mask[np.flatnonzero(feasible)] = ~dominates.any(axis=0)
    elif len(F):
        mask = CV == CV.min()
    return mask


def normalization(F, CV, front=None):
    """Ideal point and scale used to normalize the objectives.

    ideal: smallest value of each objective among feasible points. scale: largest
    value of each objective on the first front, minus the ideal, with a floor of
    1e-12. Using the first front, and not all points, prevents a dominated and distant
    point from stretching the scale. The mask `front` may be passed when it is already
    known.

    Returns (ideal, scale); normalize with (F - ideal) / scale.
    """
    ideal = ideal_point(F, CV)
    if front is None:
        front = first_front(F, CV)
    scale = np.maximum(F[front].max(axis=0) - ideal, 1e-12)
    return ideal, scale


def score(F_normalized, CV, w, rho):
    """Augmented Tchebycheff score of each point along direction w; lower is better.

    g = max_i (F_i / w_i) + rho * sum_i F_i, with F already normalized. The maximum
    places the minimum where direction w meets the front; the sum breaks ties between
    points on the same direction in favour of the more converged one.

    An infeasible point gets 1e12 + CV: it loses to any feasible point and, among
    infeasible points, the one with the smallest violation wins.
    """
    tchebycheff = (F_normalized / w).max(axis=1) + rho * F_normalized.sum(axis=1)
    return np.where(CV <= 0, tchebycheff, 1e12 + CV)


# ======================================================================================
# Phase 1: anchor choice and table construction
# ======================================================================================


def choose_anchors(F_normalized, K, previous_directions, free, repellers, axis=None):
    """Choose the anchor of each of the K peripheral tables and return the indices of
    the chosen points.

    Held tables (with a previous direction and not released) choose inside their
    cell: the candidates closest, in angle, to their previous direction. The largest
    "sum" score wins: angle to the axis, plus the angles to the permanent anchors
    (repellers), plus the angles to the anchors already chosen in this call.

    Free tables, and those with an empty cell, choose among all points: the largest
    angle to the axis plus the smallest angle to a permanent or already chosen anchor
    wins. This way a released table jumps to a peripheral region far from the corners
    already fixed.

    The order of the choices matters: each chosen anchor pushes the following ones
    away.
    """
    M = F_normalized.shape[1]
    U = unit_vectors(F_normalized)
    # Without an axis, use the diagonal (1, ..., 1) / sqrt(M). In practice run()
    # always passes the axis.
    axis = np.ones(M) / np.sqrt(M) if axis is None else axis
    to_axis = angles(U, axis[None])[:, 0]
    # total: score of held tables. nearest: angle to the closest anchor, used by free
    # tables (infinite while there is none).
    total = to_axis.copy()
    nearest = np.full(len(U), np.inf)
    # Permanent anchors repel: the farther from them, the larger the score.
    if len(repellers):
        A = angles(U, repellers)
        total += A.sum(axis=1)
        nearest = A.min(axis=1)

    # Each chosen anchor starts repelling the following choices.
    def register(new):
        nonlocal total, nearest
        a_ = angles(U, U[new:new + 1])[:, 0]
        total = total + a_
        nearest = np.minimum(nearest, a_)

    anchors = [-1] * K
    chosen = []

    # Held tables: those with a previous direction that were not released in the
    # previous generation.
    held = [k for k in range(K) if previous_directions is not None and k not in free]
    if held:
        D = previous_directions[held]
        # Coinciding previous directions (angle below 1e-6) form a single cell,
        # represented by the first of them.
        coincide = angles(D, D) < 1e-6
        np.fill_diagonal(coincide, True)
        group = np.array([int(np.flatnonzero(coincide[i])[0]) for i in range(len(held))])
        # Cell of each candidate: the previous direction closest to it in angle. This
        # way each table chooses only inside its own region and does not invade its
        # neighbour.
        cell = group[angles(U, D).argmin(axis=1)]
        for i, k in enumerate(held):
            candidates = np.flatnonzero(cell == group[i])
            candidates = candidates[~np.isin(candidates, chosen)]
            # Empty cell: the table is left to the greedy choice below.
            if len(candidates) == 0:
                continue
            new = int(candidates[np.argmax(total[candidates])])
            anchors[k] = new
            chosen.append(new)
            register(new)

    # Free tables and tables with an empty cell: the most peripheral point that is
    # farthest from all anchors.
    for k in range(K):
        if anchors[k] >= 0:
            continue
        value = to_axis + np.where(np.isfinite(nearest), nearest, 0.0)
        value[chosen] = -np.inf
        new = int(np.argmax(value))
        anchors[k] = new
        chosen.append(new)
        register(new)
    return np.array(anchors)


def build_tables(X, F, CV, K, mu, rho, previous_directions=None, free=(), F_permanent=None, axis=None):
    """Choose the K + 1 directions and fill each table with its mu best points.

    Inputs: the candidates (X, F, CV), K, mu and rho; and, optionally, the peripheral
    directions of the previous generation (for the cells), the released tables, the
    objectives of the permanent anchors and the central axis.

    Returns (directions, tables). directions has K + 1 rows: row 0 is the central
    axis and the others are the unit vectors of the anchors. tables is a list of K + 1
    Table, each sorted by increasing score along its direction.
    """
    M = F.shape[1]
    ideal, scale = normalization(F, CV)
    F_normalized = (F - ideal) / scale
    # Permanent anchors as directions. Clipping at 0 covers anchors that ended up
    # below the current ideal when the normalization changed.
    repellers = np.empty((0, M))
    if F_permanent is not None and len(F_permanent):
        repellers = unit_vectors(np.maximum((F_permanent - ideal) / scale, 0))
    # Anchors are drawn from the feasible points, if there are at least K of them.
    # Otherwise they are drawn from all points, and without memory of the previous
    # directions.
    feasible = np.flatnonzero(CV <= 0)
    eligible = feasible if len(feasible) >= K else np.arange(len(F))
    previous = previous_directions if len(eligible) >= K else None
    central_axis = np.ones(M) / np.sqrt(M) if axis is None else axis
    anchors = eligible[choose_anchors(F_normalized[eligible], K, previous, set(free), repellers, axis=central_axis)]
    # Table 0 follows the central axis; the others follow their anchors. Floor of
    # 1e-6 per component, because the score divides by w.
    directions = np.vstack([central_axis, np.maximum(unit_vectors(F_normalized[anchors]), 1e-6)])
    tables = []
    # Each table compares all candidates, so the same point may be in several tables.
    # The sort is stable: the first member is the best.
    for w in directions:
        best = np.argsort(score(F_normalized, CV, w, rho), kind="stable")[:mu]
        tables.append(Table(X[best], F[best], CV[best]))
    return directions, tables


def make_offspring(tables, directions, mu, rho, p_random, rng, norm=None):
    """Produce mu offspring per table, (K + 1) * mu in total.

    Parents come from binary tournaments on the score, among the members of the
    table, so offspring are born close to its direction. Each pair of parents is
    replaced, with probability p_random, by two individuals drawn from all tables,
    which mixes regions and helps escape local fronts.

    norm: (ideal, scale) used for the scores; if omitted, it is computed over the
    union of the tables.
    """
    if norm is None:
        norm = normalization(np.vstack([t.F for t in tables]), np.concatenate([t.CV for t in tables]))
    ideal, scale = norm
    # Union of the members of all tables, from which the random parents are drawn.
    population = np.vstack([t.X for t in tables])
    offspring = []
    for k, table in enumerate(tables):
        scores = score((table.F - ideal) / scale, table.CV, directions[k], rho)

        # Binary tournament: draw two members and keep the one with the lower score
        # (on ties, the first one). One tournament per parent.
        i, j = rng.integers(0, len(table.X), (2, mu))
        parents_a = table.X[np.where(scores[i] <= scores[j], i, j)].copy()
        i, j = rng.integers(0, len(table.X), (2, mu))
        parents_b = table.X[np.where(scores[i] <= scores[j], i, j)].copy()

        # Each pair is replaced with probability p_random: 10% of the pairs on
        # average, not exactly.
        for r in np.flatnonzero(rng.random(mu) < p_random):
            parents_a[r] = population[rng.integers(len(population))]
            parents_b[r] = population[rng.integers(len(population))]
        # SBX returns two children; only the first is used.
        child, _ = sbx_crossover(parents_a, parents_b)
        offspring.append(polynomial_mutation(child))
    return np.vstack(offspring)


def union(*sets):
    """Join (X, F, CV) sets and remove repeated points (same variables)."""
    X, positions = np.unique(np.vstack([s[0] for s in sets]), axis=0, return_index=True)
    F = np.vstack([s[1] for s in sets])[positions]
    CV = np.concatenate([s[2] for s in sets])[positions]
    return X, F, CV


# ======================================================================================
# Phase 1: convergence test and central axis
# ======================================================================================


def table_status(tables, axis=None):
    """Snapshot of the peripheral tables for the convergence test.

    Returns (angle_to_axis, best_point, norm): the angle, in degrees, of the best
    point of each peripheral table to the axis; the (F, CV, X) of that point; and the
    (ideal, scale) of the union of the tables.
    """
    M = tables[0].F.shape[1]
    ideal, scale = normalization(np.vstack([t.F for t in tables]), np.concatenate([t.CV for t in tables]))
    peripheral = tables[1:]
    best = np.array([t.F[0] for t in peripheral])
    central_axis = np.ones(M) / np.sqrt(M) if axis is None else axis
    angle_to_axis = np.degrees(angles(unit_vectors((best - ideal) / scale), central_axis[None])[:, 0])
    best_point = [(t.F[0], t.CV[0], t.X[0]) for t in peripheral]
    return angle_to_axis, best_point, (ideal, scale)


def point_score(point, w, norm, rho):
    """Score of a single point (F, CV, ...) along direction w, with the given
    normalization.
    """
    F, CV = point[0], point[1]
    ideal, scale = norm
    return score((F[None] - ideal) / scale, np.array([CV]), w, rho)[0]


def axis_from_extremes(F_extremes, F, CV):
    """New central axis: the direction of the mean of the normalized extremes (the
    best point of each peripheral table and the permanent anchors), with a floor of
    1e-6 per component.
    """
    ideal, scale = normalization(F, CV)
    return unit_vectors(np.maximum(((F_extremes - ideal) / scale).mean(axis=0), 1e-6)[None])[0]


# ======================================================================================
# Phase 2: survivor selection
# ======================================================================================


def select_by_fronts(F, CV, anchors, n):
    """Choose n indices of F by fronts, protecting the anchors.

    Adds whole fronts while they fit. On the first front that does not fit, the points
    already chosen and the anchors on that front are protected, and the rest goes
    through the angular k-NN truncation. If the protected points do not fit in the
    available slots, select_by_angle is used.
    """
    if n <= 0 or len(F) == 0:
        return []
    rank = constrained_fronts(F, CV)
    # Normalize by the first front, already known from the ranks.
    ideal, scale = normalization(F, CV, front=(rank == 0))
    F_normalized = (F - ideal) / scale
    chosen, r = [], 0
    while len(chosen) < n:
        front = np.flatnonzero(rank == r); r += 1
        if len(front) == 0:
            break
        # The whole front fits: it goes in entirely.
        if len(chosen) + len(front) <= n:
            chosen += [int(f) for f in front]
            continue
        # First front that does not fit: protected points come first, then the rest of
        # it. Points from previous fronts are protected, but they count as neighbours
        # in the truncation.
        on_front = set(int(f) for f in front)
        protected = list(dict.fromkeys(chosen + [a for a in anchors if a in on_front]))
        rest = [int(f) for f in front if int(f) not in set(protected)]
        group = np.array(protected + rest)
        if len(protected) <= n:
            chosen = [int(i) for i in group[angular_knn_truncation(F_normalized[group], len(protected), n)]]
        else:
            chosen = [int(i) for i in group[select_by_angle(F_normalized[group], list(range(len(protected))), n)]]
    return chosen


def angular_knn_truncation(F, n_protected, n, k=3):
    """SPEA2 truncation measured in angles: keep n of the points of F and return the
    indices kept.

    The first n_protected points never leave. At each step the unprotected point with
    the smallest vector (d1, d2, ..., dk) of angles to its k nearest neighbours, in
    lexicographic order, is removed, that is, the most crowded one. After each
    removal, only the points that had the removed point among their k neighbours have
    their list recomputed.
    """
    m = len(F)
    if m <= n:
        return np.arange(m)
    # With few slots, the naive version recomputes the neighbours from scratch.
    if n <= k:
        return angular_knn_truncation_naive(F, n_protected, n, k)
    # Matrix of angles between all pairs; the diagonal (the point itself) does not
    # count as a neighbour.
    U = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    D = np.arccos(np.clip(U @ U.T, -1, 1)); np.fill_diagonal(D, np.inf)
    # The k nearest neighbours of each point, in increasing order of angle.
    nbr = np.argpartition(D, k - 1, axis=1)[:, :k]
    dist = np.take_along_axis(D, nbr, axis=1)
    o = np.argsort(dist, axis=1); nbr = np.take_along_axis(nbr, o, axis=1); dist = np.take_along_axis(dist, o, axis=1)
    alive = np.ones(m, dtype=bool); remaining = m
    while remaining > n:
        cand = np.flatnonzero(alive[n_protected:]) + n_protected
        key = dist[cand]
        # lexsort uses the last key as the primary one, so the columns are reversed:
        # d1 decides, d2 and d3 break ties. The removed point stops being a neighbour
        # of everyone.
        r = cand[np.lexsort(tuple(key[:, j] for j in range(k - 1, -1, -1)))[0]]
        alive[r] = False; remaining -= 1; D[:, r] = np.inf
        # Recompute only the neighbours of those that had the removed point in their
        # list.
        affected = np.flatnonzero(alive & (nbr == r).any(axis=1))
        if len(affected):
            rows = D[affected]
            v = np.argpartition(rows, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(rows, v, axis=1); o = np.argsort(d, axis=1)
            nbr[affected] = np.take_along_axis(v, o, axis=1); dist[affected] = np.take_along_axis(d, o, axis=1)
    return np.flatnonzero(alive)


def angular_knn_truncation_naive(F, n_protected, n, k=3):
    """Same criterion as angular_knn_truncation, recomputing the neighbours from
    scratch after each removal. Used when there are at most k slots.
    """
    U = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    D = np.arccos(np.clip(U @ U.T, -1, 1)); np.fill_diagonal(D, np.inf)
    alive = np.ones(len(F), dtype=bool)
    while alive.sum() > n:
        cand = np.flatnonzero(alive[n_protected:]) + n_protected
        Dc = D[np.ix_(cand, np.flatnonzero(alive))]
        kk = min(k, Dc.shape[1] - 1)
        nbr = np.sort(np.partition(Dc, kk, axis=1)[:, :kk + 1], axis=1)[:, :k]
        order = np.lexsort(tuple(nbr[:, j] for j in range(nbr.shape[1] - 1, -1, -1)))
        alive[cand[order[0]]] = False
    return np.flatnonzero(alive)


def select_by_angle(F_normalized, initial, n):
    """Fallback selection, used when there are more protected points than slots:
    choose n points spread in angle.

    Starts from the initial points (cut to n) or, without any, from the point closest
    to the ideal. Then adds, one at a time, the point farthest in angle from all those
    already chosen, that is, the one with the smallest maximum cosine.
    """
    U = unit_vectors(F_normalized)
    chosen = list(dict.fromkeys(int(a) for a in initial))[:n]
    if len(chosen) >= n:
        return np.array(chosen[:n])
    if not chosen:
        chosen = [int(np.argmin(np.linalg.norm(F_normalized, axis=1)))]
    max_cosine = (U @ U[chosen].T).max(axis=1)
    # 2.0 is larger than any cosine: marks the points already chosen so that they are
    # not chosen again.
    max_cosine[chosen] = 2.0
    while len(chosen) < n:
        new = int(np.argmin(max_cosine))
        chosen.append(new)
        max_cosine = np.maximum(max_cosine, U @ U[new])
        max_cosine[new] = 2.0
    return np.array(chosen)


# ======================================================================================
# Experimental phase 2: reference directions spanned by the corners
# ======================================================================================


def das_dennis(m, H):
    """All weight vectors with m non-negative components that sum to 1, in steps of 1/H
    (the simplex-lattice design of Das and Dennis). Returns an array of shape
    (comb(H + m - 1, m - 1), m).
    """
    if m == 1:
        return np.ones((1, 1))
    rows = []

    def build(prefix, left):
        if len(prefix) == m - 1:
            rows.append(prefix + [left])
            return
        for i in range(left + 1):
            build(prefix + [i], left - i)

    build([], H)
    return np.array(rows, dtype=float) / H


def farthest_directions(P, n, n_first):
    """Choose n rows of the unit vectors P by farthest-point sampling in angle: the
    first n_first rows are always chosen; then, one at a time, the row whose smallest
    angle to the rows already chosen is largest.
    """
    n = min(n, len(P))
    chosen = list(range(min(max(n_first, 1), n)))
    nearest = angles(P, P[chosen]).min(axis=1)
    while len(chosen) < n:
        new = int(np.argmax(nearest))
        chosen.append(new)
        nearest = np.minimum(nearest, angles(P, P[new:new + 1])[:, 0])
    return P[chosen]


def corner_reference_vectors(C, n_ref, min_angle=np.radians(2.0)):
    """n_ref reference directions spread over the region of objective space spanned by
    the corners C (rows, normalized objectives).

    Corners closer than min_angle to an earlier one are dropped. With at most M
    corners, the directions are the Das-Dennis convex combinations of all of them (a
    deformed simplex; a segment with two corners). With more than M corners, each
    corner forms a local simplex with its M - 1 nearest corners in angle, and the
    combinations of every local simplex are pooled. The pool is thinned to n_ref
    directions by farthest-point sampling, starting from the corners themselves. With
    fewer than two corners, the unit simplex is used, as in NSGA-III.
    """
    M = C.shape[1]
    U = unit_vectors(C)
    keep = []
    for i in range(len(U)):
        if not keep or angles(U[i:i + 1], U[keep]).min() > min_angle:
            keep.append(i)
    C, U = C[keep], U[keep]
    if len(C) < 2:
        C, U = np.eye(M), np.eye(M)
    if len(C) <= M:
        groups = [np.arange(len(C))]
    else:
        A = angles(U, U)
        groups = [np.argsort(A[i])[:M] for i in range(len(C))]
    pool = [U]
    for g in groups:
        H = 1
        while _n_combinations(H + len(g) - 1, len(g) - 1) < n_ref:
            H += 1
        pool.append(unit_vectors(das_dennis(len(g), H) @ C[g]))
    return farthest_directions(np.vstack(pool), n_ref, len(U))


def _n_combinations(n, k):
    from math import comb
    return comb(n, k)


def reference_niching(F_normalized, chosen, rest, k, refs, rng):
    """NSGA-III niching: choose k indices from rest, given the indices already chosen.

    Every point is associated with the reference direction at the smallest
    perpendicular distance. Repeatedly, the direction with the fewest associated chosen
    points (ties broken at random) receives a point: the closest one if it has none
    yet, a random one otherwise. Directions without candidates are skipped.
    """
    def associate(idx):
        V = F_normalized[idx]
        projection = V @ refs.T
        d2 = (V ** 2).sum(axis=1)[:, None] - projection ** 2
        j = np.argmin(d2, axis=1)
        return j, np.sqrt(np.maximum(d2[np.arange(len(idx)), j], 0.0))

    count = np.zeros(len(refs), dtype=int)
    if chosen:
        j_chosen, _ = associate(chosen)
        np.add.at(count, j_chosen, 1)
    j_rest, d_rest = associate(rest)
    available = np.ones(len(rest), dtype=bool)
    active = np.ones(len(refs), dtype=bool)
    active[np.setdiff1d(np.arange(len(refs)), j_rest)] = False
    picked = []
    while len(picked) < k and active.any():
        candidates = np.flatnonzero(active)
        least = candidates[count[candidates] == count[candidates].min()]
        j = int(rng.choice(least))
        members = np.flatnonzero(available & (j_rest == j))
        if len(members) == 0:
            active[j] = False
            continue
        i = members[np.argmin(d_rest[members])] if count[j] == 0 else int(rng.choice(members))
        picked.append(rest[i])
        available[i] = False
        count[j] += 1
    return picked


def select_by_reference(F, CV, anchors, n, refs, rng):
    """Like select_by_fronts, but the first front that does not fit is truncated by
    NSGA-III niching on the reference directions refs (unit rows, normalized
    objectives) instead of the angular k-NN truncation. Anchors are protected in the
    same way.
    """
    if n <= 0 or len(F) == 0:
        return []
    rank = constrained_fronts(F, CV)
    ideal, scale = normalization(F, CV, front=(rank == 0))
    F_normalized = (F - ideal) / scale
    chosen, r = [], 0
    while len(chosen) < n:
        front = np.flatnonzero(rank == r); r += 1
        if len(front) == 0:
            break
        if len(chosen) + len(front) <= n:
            chosen += [int(f) for f in front]
            continue
        on_front = set(int(f) for f in front)
        protected = list(dict.fromkeys(chosen + [a for a in anchors if a in on_front]))
        rest = [int(f) for f in front if int(f) not in set(protected)]
        if len(protected) <= n:
            chosen = protected + reference_niching(F_normalized, protected, rest, n - len(protected), refs, rng)
        else:
            group = np.array(protected + rest)
            chosen = [int(i) for i in group[select_by_angle(F_normalized[group], list(range(len(protected))), n)]]
    return chosen


# ======================================================================================
# Complete algorithm
# ======================================================================================


class _Run:
    """State and stages of one run of Corner Tables.

    Main attributes, in order of appearance in the algorithm:

    axis, next_axis_update     central axis and the evaluation count at which it is
                               re-estimated next.
    directions, tables         the K + 1 directions (row 0 is the axis) and the K + 1
                               tables.
    norm                       (ideal, scale) of the last phase 1 generation.
    history[k]                 window of (record_holder, record) of peripheral table k.
    permanent                  fixed anchors, as (F, CV, X).
    permanent_directions       the fixed direction of each permanent anchor.
    free                       tables released in the previous generation.
    P                          main population of phase 2, as (X, F, CV).

    Normal use is through run(), which calls the stages in order.
    """

    def __init__(self, evaluate, n_obj, n_var, N, n_gen, seed, K, rho, p_random,
                 phase1_fraction, table_offspring_fraction, axis_interval, callback, phase2_mode="angular"):
        self.evaluate = evaluate
        self.phase2_mode = phase2_mode
        self.refs = self.next_refs_update = None
        self.n_obj, self.n_var, self.N = n_obj, n_var, N
        self.rho, self.p_random = rho, p_random
        self.phase1_fraction, self.table_offspring_fraction = phase1_fraction, table_offspring_fraction
        self.axis_interval = axis_interval
        self.callback = callback

        # rng draws what belongs to the algorithm; np.random feeds the genetic
        # operators. The same seed reproduces the same run.
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)

        # K + 1 tables of mu points: the phase 1 population may be slightly below N.
        # The budget is counted in evaluations.
        self.K = 2 * n_obj if K is None else int(K)
        self.n_tables = self.K + 1
        self.mu = max(2, N // self.n_tables)
        self.budget = N * (n_gen + 1)
        self.evaluations = 0

        self.axis = self.next_axis_update = None
        self.directions = self.tables = self.norm = self.history = None
        self.permanent, self.permanent_directions, self.free = [], [], set()
        self.phase1_end = self.n_permanent_before = None
        self.P = self.n_table_offspring = None

    # ----------------------------------------------------------------------------------
    # Utilities
    # ----------------------------------------------------------------------------------

    def evaluate_points(self, X):
        """Every evaluation goes through here, so that the budget is counted."""
        F, CV = self.evaluate(X)
        self.evaluations += len(X)
        return np.asarray(F, float), np.asarray(CV, float).reshape(-1)

    def table_members(self):
        """Members of all tables, as a list of (X, F, CV) sets."""
        return [(t.X, t.F, t.CV) for t in self.tables]

    def permanent_objectives(self):
        """Objectives of the permanent anchors, or None if there is none yet."""
        return np.array([p[0] for p in self.permanent]) if self.permanent else None

    def permanent_as_set(self):
        """Permanent anchors in (X, F, CV) format."""
        if not self.permanent:
            return (np.empty((0, self.n_var)), np.empty((0, self.n_obj)), np.empty(0))
        return (np.array([p[2] for p in self.permanent]), np.array([p[0] for p in self.permanent]),
                np.array([p[1] for p in self.permanent]))

    @staticmethod
    def join(*parts):
        """Union that ignores empty sets."""
        return union(*[p for p in parts if len(p[0])])

    def update_axis(self, F_current, CV_current):
        """Every axis_interval of the budget, the axis becomes the direction of the
        mean of the extremes: the best point of each peripheral table and the
        permanent anchors.
        """
        if self.evaluations >= self.next_axis_update:
            extremes = [t.F[0] for t in self.tables[1:]] + [p[0] for p in self.permanent]
            self.axis = axis_from_extremes(np.array(extremes), F_current, CV_current)
            # The loop covers the case of one generation crossing more than one interval.
            while self.next_axis_update <= self.evaluations:
                self.next_axis_update += self.axis_interval * self.budget

    # ----------------------------------------------------------------------------------
    # Initialization
    # ----------------------------------------------------------------------------------

    def initialize(self):
        """Sample the population, set the axis by the centroid and build the first
        tables.

        The initial axis is the direction of the centroid of all normalized points,
        feasible or not: c = max(mean(F~), 1e-6), e = c / ||c||. The floor avoids null
        or negative components.
        """
        # Uniform initial population in [0, 1]^n.
        X = self.rng.random((self.n_tables * self.mu, self.n_var))
        F, CV = self.evaluate_points(X)
        initial_ideal, initial_scale = normalization(F, CV)
        centroid = np.maximum(((F - initial_ideal) / initial_scale).mean(axis=0), 1e-6)
        self.axis = centroid / np.linalg.norm(centroid)
        self.next_axis_update = self.axis_interval * self.budget

        # First tables: without memory, all anchors come from the greedy choice.
        self.directions, self.tables = build_tables(X, F, CV, self.K, self.mu, self.rho, axis=self.axis)
        angle_to_axis, best_point, self.norm = table_status(self.tables, axis=self.directions[0])
        # history[k]: one (record_holder, record) pair per generation of table k.
        self.history = [[(best_point[k], angle_to_axis[k])] for k in range(self.K)]

    # ----------------------------------------------------------------------------------
    # Phase 1: corner search, up to phase1_fraction of the budget
    # ----------------------------------------------------------------------------------

    def phase1(self):
        """Repeat the four steps while the next generation fits in phase1_fraction.

        Each generation costs (K + 1) * mu evaluations.
        """
        while self.evaluations + self.n_tables * self.mu <= self.phase1_fraction * self.budget:
            candidates = self.step1_offspring()
            self.steps2_3_rebuild_tables(candidates)
            self.step4_convergence_test()
            # Per-generation record, used for instance by the moeabench integration.
            if self.callback is not None:
                self.callback(*union(*self.table_members()))
        self.phase1_end = self.evaluations

    def step1_offspring(self):
        """Step 1: each table produces mu offspring. The candidates are the members
        plus the offspring, without repetitions.
        """
        offspring = make_offspring(self.tables, self.directions, self.mu, self.rho, self.p_random,
                                   self.rng, norm=self.norm)
        F_off, CV_off = self.evaluate_points(offspring)
        return union(*self.table_members(), (offspring, F_off, CV_off))

    def steps2_3_rebuild_tables(self, candidates):
        """Steps 2 and 3: axis (when it is time), new directions and new members.

        Permanent anchors repel the choices; free tables choose without a cell. After
        the construction, no table is free any more.
        """
        F_perm = self.permanent_objectives()
        self.update_axis(candidates[1], candidates[2])
        self.directions, self.tables = build_tables(
            *candidates, self.K, self.mu, self.rho, previous_directions=unit_vectors(self.directions[1:]),
            free=self.free, F_permanent=F_perm, axis=self.axis)
        self.free = set()

    def step4_convergence_test(self):
        """Step 4: convergence test of each peripheral table.

        The history of each table is a sliding window of WINDOW generations. When
        neither the angle record nor the score of the record holder improved by more
        than TOLERANCE in that window, the record holder becomes a permanent anchor and
        the table is released.
        """
        angle_to_axis, best_point, self.norm = table_status(
            self.tables, axis=self.directions[0])
        norm, rho = self.norm, self.rho
        for k in range(self.K):
            w = self.directions[k + 1]
            # Table released in the previous generation: restart the history, no test.
            if not self.history[k]:
                self.history[k] = [(best_point[k], angle_to_axis[k])]
                continue
            # Record: the largest angle reached so far (running maximum). Record
            # holder: the best point by score, compared with the current
            # normalization and direction.
            previous_holder, previous_record = self.history[k][-1]
            record = max(angle_to_axis[k], previous_record)
            current = best_point[k]
            holder = current if point_score(current, w, norm, rho) <= point_score(previous_holder, w, norm, rho) else previous_holder
            self.history[k].append((holder, record))
            # With more than WINDOW entries, compare with the state WINDOW generations ago.
            if len(self.history[k]) > WINDOW:
                old_holder, old_record = self.history[k].pop(0)
                angle_rose = record - old_record > TOLERANCE * abs(old_record)
                # Both scores are recomputed with the current normalization and
                # direction: the scale changes every generation, and only this makes
                # the comparison fair.
                old_score = point_score(old_holder, w, norm, rho)
                score_improved = old_score - point_score(holder, w, norm, rho) > TOLERANCE * abs(old_score)
                # Neither the angle rose nor the score improved: the record holder
                # becomes a permanent anchor, with a fixed direction, and the table is
                # released to another region.
                if not (angle_rose or score_improved):
                    self.permanent.append(holder)
                    ideal_n, scale_n = norm
                    self.permanent_directions.append(np.maximum(unit_vectors(np.maximum((holder[0][None] - ideal_n) / scale_n, 0))[0], 1e-6))
                    self.history[k] = []
                    self.free.add(k)

    # ----------------------------------------------------------------------------------
    # Transition
    # ----------------------------------------------------------------------------------

    def transition(self):
        """Only permanent anchors not dominated by the tables or by other anchors move
        on to phase 2: an anchor fixed early may later be surpassed by a table point
        in the same region. The main population of phase 2 starts as the tables plus
        the remaining anchors.
        """
        self.n_permanent_before = len(self.permanent)
        if self.permanent:
            F_all = np.vstack([np.array([p[0] for p in self.permanent])] + [t.F for t in self.tables])
            CV_all = np.concatenate([np.array([p[1] for p in self.permanent])] + [t.CV for t in self.tables])
            on_front = first_front(F_all, CV_all)[:len(self.permanent)]
            self.permanent = [p for p, ok in zip(self.permanent, on_front) if ok]
            self.permanent_directions = [w for w, ok in zip(self.permanent_directions, on_front) if ok]

        # Initial main population: the tables and the permanent anchors.
        self.P = self.join(*self.table_members(), self.permanent_as_set())
        self.n_table_offspring = int(round(self.table_offspring_fraction * self.N))

    # ----------------------------------------------------------------------------------
    # Phase 2: distribution, until the end of the budget
    # ----------------------------------------------------------------------------------

    def phase2(self):
        """Spread the population over the front, protecting the anchors.

        Each generation costs N evaluations. The tables keep moving (steps 2 and 3 of
        phase 1), without releases and without new anchors.
        """
        while self.evaluations + self.N <= self.budget:
            Q = self.phase2_offspring()
            self.phase2_update_tables(Q)
            self.phase2_update_permanent(Q)
            self.phase2_select_survivors(Q)
            if self.callback is not None:
                self.callback(*self.P)

    def phase2_offspring(self):
        """Offspring: table_offspring_fraction * N of them drawn from those the tables
        produce (only these are evaluated), and the rest from pairs drawn from P,
        without tournament.
        """
        table_offspring = make_offspring(self.tables, self.directions, self.mu, self.rho, self.p_random, self.rng)
        table_offspring = table_offspring[self.rng.permutation(len(table_offspring))[:self.n_table_offspring]]

        # The rest of the offspring (90%) comes from random crossovers between members
        # of P, without tournament.
        i, j = self.rng.integers(0, len(self.P[0]), (2, self.N - len(table_offspring)))
        child, _ = sbx_crossover(self.P[0][i], self.P[0][j])
        offspring = np.vstack([table_offspring, polynomial_mutation(child)])
        F_off, CV_off = self.evaluate_points(offspring)
        return (offspring, F_off, CV_off)

    def phase2_update_tables(self, Q):
        """The tables keep moving (steps 2 and 3), without new anchors."""
        candidates = self.join(*self.table_members(), self.P, Q)
        F_perm = self.permanent_objectives()
        self.update_axis(candidates[1], candidates[2])
        self.directions, self.tables = build_tables(
            *candidates, self.K, self.mu, self.rho, previous_directions=unit_vectors(self.directions[1:]),
            free=set(), F_permanent=F_perm, axis=self.axis)

    def phase2_update_permanent(self, Q):
        """Each permanent anchor is only replaced by a point with a strictly lower
        score along its fixed direction. A point that dominates it always has a lower
        score.
        """
        R = self.join(self.P, Q, *self.table_members(), self.permanent_as_set())
        ideal, scale = normalization(R[1], R[2])
        R_normalized = (R[1] - ideal) / scale
        for p in range(len(self.permanent)):
            w = self.permanent_directions[p]
            scores_R = score(R_normalized, R[2], w, self.rho)
            best = int(np.argmin(scores_R))
            F_p, CV_p, X_p = self.permanent[p]
            if scores_R[best] < score((F_p[None] - ideal) / scale, np.array([CV_p]), w, self.rho)[0]:
                self.permanent[p] = (R[1][best], R[2][best], R[0][best])

    def reference_directions(self, S, table_best):
        """Reference directions of the experimental phase 2, spanned by the corners in
        the current normalization. The corners are the non-dominated points among the
        permanent anchors and the best point of each table. Regenerated every
        axis_interval of the budget, so that the niches stay stable between updates.
        """
        C_F = np.vstack([table_best[1]] + ([self.permanent_objectives()] if self.permanent else []))
        C_CV = np.concatenate([table_best[2]] + ([np.array([p[1] for p in self.permanent])] if self.permanent else []))
        corners = C_F[first_front(C_F, C_CV)]
        ideal, scale = normalization(S[1], S[2])
        return corner_reference_vectors((corners - ideal) / scale, self.N)

    def phase2_select_survivors(self, Q):
        """Selection of the N survivors: the best point of each table and the
        permanent anchors are protected.
        """
        table_best = (np.array([t.X[0] for t in self.tables[1:]]), np.array([t.F[0] for t in self.tables[1:]]),
                      np.array([t.CV[0] for t in self.tables[1:]]))
        S = self.join(self.P, Q, table_best, self.permanent_as_set())
        # Indices, in S, of the protected points, found by their variables.
        position = {S[0][k].tobytes(): k for k in range(len(S[0]))}
        anchors = [position[x.tobytes()] for x in table_best[0]] + [position[p[2].tobytes()] for p in self.permanent]
        anchors = list(dict.fromkeys(anchors))
        if self.phase2_mode == "reference":
            if self.refs is None or self.evaluations >= self.next_refs_update:
                self.refs = self.reference_directions(S, table_best)
                self.next_refs_update = self.evaluations + self.axis_interval * self.budget
            chosen = np.array(select_by_reference(S[1], S[2], anchors, self.N, self.refs, self.rng))
        else:
            chosen = np.array(select_by_fronts(S[1], S[2], anchors, self.N))
        self.P = (S[0][chosen], S[1][chosen], S[2][chosen])

    # ----------------------------------------------------------------------------------
    # Output
    # ----------------------------------------------------------------------------------

    def result(self):
        """Final population (in [0, 1]) and the info dictionary."""
        peripheral = self.tables[1:]
        info = dict(anchors_X=np.array([t.X[0] for t in peripheral]),
                    anchors_F=np.array([t.F[0] for t in peripheral]),
                    permanent_X=np.array([p[2] for p in self.permanent]) if self.permanent else np.empty((0, self.n_var)),
                    permanent_F=np.array([p[0] for p in self.permanent]) if self.permanent else np.empty((0, self.n_obj)),
                    phase1_end=self.phase1_end, discarded_permanent=self.n_permanent_before - len(self.permanent),
                    evaluations=self.evaluations, K=self.K)
        return self.P[0], self.P[1], self.P[2], info


def _check_parameters(n_obj, n_var, N, n_gen, K, rho, p_random, phase1_fraction,
                      table_offspring_fraction, axis_interval):
    if int(n_obj) < 2:
        raise ValueError("n_obj must be at least 2")
    if int(n_var) < 1:
        raise ValueError("n_var must be at least 1")
    if int(N) < 2:
        raise ValueError("N must be at least 2")
    if int(n_gen) < 0:
        raise ValueError("n_gen must be non-negative")
    if K is not None and int(K) < 1:
        raise ValueError("K must be at least 1")
    if rho < 0:
        raise ValueError("rho must be non-negative")
    for name, value in (("p_random", p_random), ("phase1_fraction", phase1_fraction),
                        ("table_offspring_fraction", table_offspring_fraction)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if not 0 < axis_interval:
        raise ValueError("axis_interval must be positive")


def _bounds(value, n_var, name):
    v = np.asarray(value, dtype=float)
    v = np.full(n_var, float(v)) if v.ndim == 0 else v.reshape(-1)
    if v.shape != (n_var,):
        raise ValueError(f"{name} must be a scalar or have length n_var={n_var}")
    return v


def run(evaluate, n_obj, n_var, N, n_gen, seed=0, K=None, rho=0.1, p_random=0.1,
        phase1_fraction=0.7, table_offspring_fraction=0.1, axis_interval=0.1,
        xl=0.0, xu=1.0, callback=None, phase2="angular"):
    """Run Corner Tables on a (possibly constrained) multi-objective problem.

    Parameters
    ----------
    evaluate : callable
        ``evaluate(X) -> (F, CV)``. ``X`` has shape ``(n, n_var)`` and lies inside the
        bounds ``[xl, xu]``. ``F`` must have shape ``(n, n_obj)`` (all objectives are
        minimized) and ``CV`` shape ``(n,)``, the total constraint violation
        (``CV <= 0`` means feasible; return zeros for unconstrained problems).
    n_obj, n_var : int
        Number of objectives and of decision variables.
    N : int
        Population size.
    n_gen : int
        Number of generations; the budget is ``N * (n_gen + 1)`` evaluations.
    seed : int, optional
        Seed. It initializes the algorithm's ``default_rng`` and also the global
        ``np.random`` state used by the genetic operators.
    K : int, optional
        Number of peripheral tables. Defaults to ``2 * n_obj``.
    rho : float, optional
        Weight of the sum term in the augmented Tchebycheff score.
    p_random : float, optional
        Probability that a pair of parents in phase 1 is drawn from all tables.
    phase1_fraction : float, optional
        Fraction of the budget given to phase 1 (corner search).
    table_offspring_fraction : float, optional
        Fraction of the phase 2 offspring produced by the tables.
    axis_interval : float, optional
        Period, as a fraction of the budget, of the central axis re-estimation.
    xl, xu : float or array_like, optional
        Lower and upper bounds of the decision variables (scalars or length
        ``n_var``).
    callback : callable, optional
        Called after every generation as ``callback(X, F, CV)`` with the current
        population (union of the tables in phase 1, main population in phase 2).
    phase2 : {"angular", "reference"}, optional
        Survivor selection of phase 2. ``"angular"`` (default) is the angular k-NN
        truncation described in the documentation. ``"reference"`` is experimental:
        NSGA-III niching on reference directions spread over the region spanned by
        the corners found (the non-dominated points among the permanent
        anchors and the best point of each table), regenerated every
        ``axis_interval`` of the budget.

    Returns
    -------
    Result
        Named tuple ``(X, F, CV, info)`` with the final population. ``info`` holds
        the anchors of the peripheral tables (``anchors_X``, ``anchors_F``), the
        permanent anchors (``permanent_X``, ``permanent_F``), the number of permanent
        anchors discarded at the transition (``discarded_permanent``), the evaluations
        spent at the end of phase 1 (``phase1_end``) and in total (``evaluations``),
        and ``K``. All ``X`` arrays are in the user's bounds.
    """
    _check_parameters(n_obj, n_var, N, n_gen, K, rho, p_random, phase1_fraction,
                      table_offspring_fraction, axis_interval)
    n_obj, n_var, N, n_gen = int(n_obj), int(n_var), int(N), int(n_gen)
    if phase2 not in ("angular", "reference"):
        raise ValueError('phase2 must be "angular" or "reference"')
    lower, upper = _bounds(xl, n_var, "xl"), _bounds(xu, n_var, "xu")
    if np.any(upper <= lower):
        raise ValueError("xu must be strictly greater than xl")
    width = upper - lower

    def to_bounds(X01):
        return lower + np.asarray(X01) * width

    def evaluate_unit(X01):
        n = len(X01)
        out = evaluate(to_bounds(X01))
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError("evaluate must return a pair (F, CV)")
        F = np.asarray(out[0], dtype=float)
        CV = np.asarray(out[1], dtype=float).reshape(-1)
        if F.shape != (n, n_obj):
            raise ValueError(f"evaluate returned F with shape {F.shape}; expected {(n, n_obj)}")
        if CV.shape != (n,):
            raise ValueError(f"evaluate returned CV with shape {CV.shape}; expected {(n,)}")
        if not (np.all(np.isfinite(F)) and np.all(np.isfinite(CV))):
            raise ValueError("evaluate returned non-finite values")
        return F, CV

    user_callback = None
    if callback is not None:
        def user_callback(X01, F, CV):
            callback(to_bounds(X01), F, CV)

    search = _Run(evaluate_unit, n_obj, n_var, N, n_gen, seed, K, rho, p_random,
                  phase1_fraction, table_offspring_fraction, axis_interval, user_callback, phase2)
    search.initialize()
    search.phase1()
    search.transition()
    search.phase2()
    X01, F, CV, info = search.result()
    info["anchors_X"] = to_bounds(info["anchors_X"]) if len(info["anchors_X"]) else info["anchors_X"]
    info["permanent_X"] = to_bounds(info["permanent_X"]) if len(info["permanent_X"]) else info["permanent_X"]
    return Result(to_bounds(X01), F, CV, info)
