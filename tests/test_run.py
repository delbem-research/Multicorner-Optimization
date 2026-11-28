import numpy as np
import pytest

import multicorner as mc
from multicorner import problems


def small_run(**kwargs):
    evaluate, n_var = problems.dtlz2(n_obj=3, k=5)
    settings = dict(N=40, n_gen=30, seed=0)
    settings.update(kwargs)
    return mc.run(evaluate, 3, n_var, **settings)


def test_result_shapes_and_info_keys():
    result = small_run()
    X, F, CV, info = result
    assert isinstance(result, mc.Result)
    assert X.shape == (40, 7)
    assert F.shape == (40, 3)
    assert CV.shape == (40,)
    assert set(info) == {"anchors_X", "anchors_F", "permanent_X", "permanent_F",
                         "phase1_end", "discarded_permanent", "evaluations", "K"}
    assert info["K"] == 6
    assert info["anchors_F"].shape == (6, 3)
    assert info["anchors_X"].shape == (6, 7)


def test_budget_is_respected():
    calls = []
    evaluate, n_var = problems.dtlz2(n_obj=3, k=5)

    def counting(X):
        calls.append(len(X))
        return evaluate(X)

    result = mc.run(counting, 3, n_var, N=40, n_gen=30, seed=0)
    assert sum(calls) == result.info["evaluations"]
    assert sum(calls) <= 40 * 31
    assert result.info["phase1_end"] <= 0.7 * 40 * 31


def test_same_seed_reproduces_and_different_seed_differs():
    a = small_run(seed=3)
    b = small_run(seed=3)
    c = small_run(seed=4)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.F, b.F)
    assert not np.array_equal(a.F, c.F)


def test_bounds_are_mapped():
    lower = np.array([-2.0, 0.0, 10.0])
    upper = np.array([2.0, 5.0, 11.0])
    seen = []

    def evaluate(X):
        seen.append(X.copy())
        u = (X - lower) / (upper - lower)
        F = np.column_stack([u[:, 0], 1 - np.sqrt(u[:, 0]) + u[:, 1:].sum(axis=1)])
        return F, np.zeros(len(X))

    X, F, CV, info = mc.run(evaluate, 2, 3, N=20, n_gen=10, seed=0, xl=lower, xu=upper)
    all_seen = np.vstack(seen)
    assert np.all(all_seen >= lower) and np.all(all_seen <= upper)
    assert np.all(X >= lower) and np.all(X <= upper)
    assert np.all(info["anchors_X"] >= lower) and np.all(info["anchors_X"] <= upper)


def test_callback_is_called_every_generation_with_bounded_points():
    records = []
    zdt1, n_var = problems.zdt1(n_var=5)

    def evaluate(X):
        return zdt1((X + 1.0) / 2.0)

    mc.run(evaluate, 2, n_var, N=20, n_gen=20, seed=0, xl=-1.0, xu=1.0,
           callback=lambda X, F, CV: records.append((X.min(), X.max(), len(F))))
    assert len(records) > 0
    assert all(lo >= -1.0 and hi <= 1.0 for lo, hi, _ in records)


def test_constrained_problem_ends_feasible():
    evaluate, n_var = problems.dtlz8(n_obj=3, vars_per_obj=5)
    X, F, CV, info = mc.run(evaluate, 3, n_var, N=60, n_gen=80, seed=1)
    assert np.mean(CV <= 0) > 0.9


def test_finds_the_three_corners_of_dtlz2():
    evaluate, n_var = problems.dtlz2(n_obj=3)
    X, F, CV, info = mc.run(evaluate, 3, n_var, N=92, n_gen=250, seed=1)
    U = F / np.linalg.norm(F, axis=1, keepdims=True)
    for i in range(3):
        angle_to_axis_i = np.degrees(np.arccos(np.clip(U[:, i], -1, 1)))
        assert angle_to_axis_i.min() < 10.0


@pytest.mark.parametrize("kwargs, message", [
    (dict(N=1), "N must be"),
    (dict(n_gen=-1), "n_gen"),
    (dict(K=0), "K must be"),
    (dict(p_random=1.5), "p_random"),
    (dict(phase1_fraction=-0.1), "phase1_fraction"),
    (dict(axis_interval=0), "axis_interval"),
])
def test_invalid_parameters_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        small_run(**kwargs)


def test_invalid_bounds_raise():
    with pytest.raises(ValueError, match="xu must be"):
        small_run(xl=1.0, xu=0.0)
    with pytest.raises(ValueError, match="xl must be"):
        small_run(xl=[0.0, 0.0])


def test_wrong_evaluate_output_raises():
    with pytest.raises(ValueError, match="F with shape"):
        mc.run(lambda X: (np.zeros((len(X), 2)), np.zeros(len(X))), 3, 4, N=20, n_gen=2)
    with pytest.raises(ValueError, match="pair"):
        mc.run(lambda X: np.zeros((len(X), 3)), 3, 4, N=20, n_gen=2)
    with pytest.raises(ValueError, match="non-finite"):
        mc.run(lambda X: (np.full((len(X), 3), np.nan), np.zeros(len(X))), 3, 4, N=20, n_gen=2)
