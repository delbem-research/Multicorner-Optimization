import itertools

import numpy as np

from multicorner import angular_knn_truncation, constrained_fronts, select_by_fronts
from multicorner.corner_tables import angular_knn_truncation_naive, score, normalization


def brute_force_ranks(F):
    n = len(F)
    rank = np.full(n, -1)
    remaining = set(range(n))
    level = 0
    while remaining:
        front = [a for a in remaining
                 if not any(np.all(F[b] <= F[a]) and np.any(F[b] < F[a]) for b in remaining if b != a)]
        for a in front:
            rank[a] = level
        remaining -= set(front)
        level += 1
    return rank


def test_fronts_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        F = rng.integers(0, 5, size=(30, 3)).astype(float)
        np.testing.assert_array_equal(constrained_fronts(F, np.zeros(30)), brute_force_ranks(F))


def test_infeasible_points_come_after_feasible_ones_by_violation():
    F = np.array([[0.0, 1.0], [1.0, 0.0], [5.0, 5.0], [0.0, 0.0], [0.0, 0.0]])
    CV = np.array([0.0, 0.0, 0.0, 2.0, 1.0])
    rank = constrained_fronts(F, CV)
    assert rank[0] == rank[1] == 0
    assert rank[2] == 1
    assert rank[4] == 2 and rank[3] == 3


def test_score_penalizes_infeasible_points():
    F = np.array([[0.1, 0.1], [100.0, 100.0]])
    s = score(F, np.array([0.5, 0.0]), np.array([0.7, 0.7]), 0.1)
    assert s[1] < s[0]


def test_normalization_ignores_dominated_points():
    F = np.array([[0.0, 1.0], [1.0, 0.0], [50.0, 50.0]])
    ideal, scale = normalization(F, np.zeros(3))
    np.testing.assert_allclose(ideal, [0.0, 0.0])
    np.testing.assert_allclose(scale, [1.0, 1.0])


def test_truncation_keeps_protected_and_removes_crowded_points():
    theta = np.linspace(0, np.pi / 2, 11)
    F = np.column_stack([np.cos(theta), np.sin(theta)])
    # Duplicate direction of point 5: one of the two copies must go first.
    F = np.vstack([F, F[5] * 1.01])
    kept = angular_knn_truncation(F, n_protected=2, n=11)
    assert len(kept) == 11
    assert {0, 1} <= set(kept.tolist())
    assert not {5, 11} <= set(kept.tolist())


def test_naive_and_incremental_truncation_agree():
    rng = np.random.default_rng(1)
    for n in (4, 6, 8):
        F = rng.random((15, 3))
        np.testing.assert_array_equal(np.sort(angular_knn_truncation(F, 3, n)),
                                      np.sort(angular_knn_truncation_naive(F, 3, n)))


def test_select_by_fronts_protects_anchors():
    rng = np.random.default_rng(2)
    theta = rng.uniform(0, np.pi / 2, 40)
    F = np.column_stack([np.cos(theta), np.sin(theta)])
    anchors = [3, 7, 11]
    chosen = select_by_fronts(F, np.zeros(40), anchors, 10)
    assert len(chosen) == 10
    assert set(anchors) <= set(chosen)


def test_select_by_fronts_fills_from_later_fronts():
    F = np.array(list(itertools.product(range(3), repeat=2)), dtype=float)
    chosen = select_by_fronts(F, np.zeros(len(F)), [], 4)
    ranks = constrained_fronts(F, np.zeros(len(F)))
    assert len(chosen) == 4
    assert sorted(ranks[chosen].tolist()) == [0, 1, 1, 2]
