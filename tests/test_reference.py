"""Tests of the experimental phase 2 with reference directions spanned by the corners."""
from math import comb

import numpy as np
import pytest

import multicorner as mc
from multicorner import corner_tables as ct
from multicorner.problems import dtlz2


@pytest.mark.parametrize("m,H", [(2, 5), (3, 4), (5, 3)])
def test_das_dennis(m, H):
    W = ct.das_dennis(m, H)
    assert W.shape == (comb(H + m - 1, m - 1), m)
    assert np.allclose(W.sum(axis=1), 1)
    assert (W >= 0).all()
    assert len(np.unique(W.round(12), axis=0)) == len(W)


def test_inverted_triangle_directions_stay_inside_it():
    # Corners of an inverted triangle on the plane f1 + f2 + f3 = 2.
    C = np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])
    R = ct.corner_reference_vectors(C, 30)
    assert R.shape == (30, 3)
    on_plane = 2 * R / R.sum(axis=1, keepdims=True)
    # Inside the inverted triangle every component is at most 1.
    assert (on_plane <= 1 + 1e-9).all()
    # The corners are among the directions.
    for c in ct.unit_vectors(C):
        assert np.isclose(R @ c, 1).any()


def test_two_corners_give_a_segment():
    C = np.array([[1.0, 0, 0.5], [0, 1, 0.5]])
    R = ct.corner_reference_vectors(C, 10)
    normal = np.cross(C[0], C[1])
    assert np.allclose(R @ normal, 0)


def test_more_corners_than_objectives():
    rng = np.random.default_rng(0)
    C = np.abs(rng.normal(size=(7, 3)))
    R = ct.corner_reference_vectors(C, 40)
    assert R.shape == (40, 3)
    assert np.allclose(np.linalg.norm(R, axis=1), 1)


def test_fewer_than_two_corners_fall_back_to_the_simplex():
    R = ct.corner_reference_vectors(np.array([[1.0, 1, 1]]), 10)
    assert (R >= -1e-12).all() and R.shape == (10, 3)


def test_reference_niching_fills_the_slots():
    rng = np.random.default_rng(1)
    F = rng.random((40, 3))
    refs = ct.unit_vectors(ct.das_dennis(3, 4))
    picked = ct.reference_niching(F, [0, 1], list(range(2, 40)), 15, refs, rng)
    assert len(picked) == 15 and len(set(picked)) == 15
    assert not {0, 1} & set(picked)


def test_run_with_reference_phase2():
    evaluate, n_var = dtlz2(3)
    X, F, CV, info = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=3, phase2="reference")
    assert F.shape == (40, 3) and np.all(CV <= 0)
    # The permanent anchors survive, as in the default phase 2.
    for p in info["permanent_F"]:
        assert np.isclose(F, p).all(axis=1).any()


def test_default_phase2_unchanged():
    evaluate, n_var = dtlz2(3)
    a = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=5)
    b = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=5, phase2="angular")
    assert np.array_equal(a.F, b.F)


def test_invalid_phase2():
    evaluate, n_var = dtlz2(3)
    with pytest.raises(ValueError):
        mc.run(evaluate, 3, n_var, N=20, n_gen=5, phase2="other")
