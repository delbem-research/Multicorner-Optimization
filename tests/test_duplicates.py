"""Tests of duplicate_angle: no new permanent anchor next to an existing one."""
import numpy as np
import pytest

import multicorner as mc
from multicorner import corner_tables as ct
from multicorner.problems import dtlz2


def phase1(duplicate_angle, seed=2):
    evaluate, n_var = dtlz2(3)
    search = ct._Run(evaluate, 3, n_var, 91, 300, seed, None, 0.1, 0.1, 0.7, 0.1, 0.1, None,
                     duplicate_angle=duplicate_angle)
    search.initialize()
    search.phase1()
    return search


def test_default_is_unchanged():
    evaluate, n_var = dtlz2(3)
    a = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=6)
    b = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=6, duplicate_angle=None)
    assert np.array_equal(a.F, b.F)


def test_no_two_anchors_within_the_angle():
    search = phase1(5.0)
    D = ct.unit_vectors(np.array(search.permanent_directions))
    A = np.degrees(ct.angles(D, D))
    np.fill_diagonal(A, 180)
    assert (A >= 5.0).all()


def test_fewer_anchors_than_without():
    assert len(phase1(5.0).permanent) < len(phase1(None).permanent)


def test_invalid_duplicate_angle():
    evaluate, n_var = dtlz2(3)
    with pytest.raises(ValueError):
        mc.run(evaluate, 3, n_var, N=20, n_gen=5, duplicate_angle=-1)


def test_adaptive_phase1_ends_earlier():
    evaluate, n_var = dtlz2(3)
    fixed = mc.run(evaluate, 3, n_var, N=91, n_gen=300, seed=2, duplicate_angle=5.0)
    adaptive = mc.run(evaluate, 3, n_var, N=91, n_gen=300, seed=2, duplicate_angle=5.0, phase1_patience=3)
    assert adaptive.info["phase1_end"] < fixed.info["phase1_end"]
    assert adaptive.info["evaluations"] <= 91 * 301


def test_phase1_patience_requires_duplicate_angle():
    evaluate, n_var = dtlz2(3)
    with pytest.raises(ValueError):
        mc.run(evaluate, 3, n_var, N=20, n_gen=5, phase1_patience=2)
