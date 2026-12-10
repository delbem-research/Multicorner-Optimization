"""Tests of the transition between the phases (permanent anchors that move on)."""
import numpy as np
import pytest

import multicorner as mc
from multicorner import corner_tables as ct
from multicorner.problems import dtlz2


def anchor(f, x):
    return (np.array(f, float), 0.0, np.array(x, float))


def setup():
    # Anchor 0 is dominated by a table member; anchor 1 is not; anchor 2 is dominated
    # by the same table member as anchor 0.
    permanent = [anchor([1.0, 0.0, 0.1], [0.1]), anchor([0.0, 1.0, 0.0], [0.2]), anchor([1.0, 0.05, 0.1], [0.3])]
    directions = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])]
    F_t = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    X_t = np.array([[0.9], [0.5]])
    return permanent, directions, F_t, np.zeros(2), X_t


def test_discard_drops_dominated_anchors():
    kept, dirs = ct.transition_anchors(*setup(), rho=0.1, mode="discard")
    assert len(kept) == 1 and np.allclose(kept[0][0], [0, 1, 0])
    assert len(dirs) == 1


def test_replace_keeps_the_corner_and_merges_duplicates():
    kept, dirs = ct.transition_anchors(*setup(), rho=0.1, mode="replace")
    F = np.array([k[0] for k in kept])
    # Anchors 0 and 2 become the same table point (1, 0, 0) and are merged.
    assert len(kept) == 2
    assert np.isclose(F, [1, 0, 0]).all(axis=1).any()
    assert np.isclose(F, [0, 1, 0]).all(axis=1).any()
    # No kept anchor is dominated by a table member.
    F_t = setup()[2]
    for f in F:
        assert not ((F_t <= f).all(axis=1) & (F_t < f).any(axis=1)).any()


def test_replace_with_infeasible_anchor():
    permanent = [(np.array([0.0, 0.0]), 2.0, np.array([0.1]))]
    F_t = np.array([[1.0, 1.0], [0.5, 2.0]])
    CV_t = np.array([0.0, 0.0])
    kept, _ = ct.transition_anchors(permanent, [np.array([1.0, 1.0]) / np.sqrt(2)], F_t, CV_t,
                                    np.array([[0.2], [0.3]]), rho=0.1, mode="replace")
    assert len(kept) == 1 and kept[0][1] <= 0


def test_run_default_is_discard():
    evaluate, n_var = dtlz2(3)
    a = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=4)
    b = mc.run(evaluate, 3, n_var, N=40, n_gen=60, seed=4, transition="discard")
    assert np.array_equal(a.F, b.F)


def test_run_with_replace():
    evaluate, n_var = dtlz2(3)
    X, F, CV, info = mc.run(evaluate, 3, n_var, N=40, n_gen=120, seed=4, transition="replace")
    assert F.shape == (40, 3)
    for p in info["permanent_F"]:
        assert np.isclose(F, p).all(axis=1).any()


def test_invalid_transition():
    evaluate, n_var = dtlz2(3)
    with pytest.raises(ValueError):
        mc.run(evaluate, 3, n_var, N=20, n_gen=5, transition="other")
