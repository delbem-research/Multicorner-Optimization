"""Smoke tests of the research code (research/). They check that every variant runs,
respects its budget and returns non-dominated archives; they do not test quality."""
import os
import random
import sys

import numpy as np
import pytest

RESEARCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research")
sys.path.insert(0, RESEARCH)

from multicorner import constrained_fronts, problems  # noqa: E402

import independent_corners as ic  # noqa: E402


def counting(evaluate):
    calls = []

    def wrapped(X):
        calls.append(len(X))
        return evaluate(X)
    return wrapped, calls


@pytest.mark.parametrize("options", [{}, {"nadir_from": "nd", "sum_weight": 1e-4},
                                     {"corner_rule": "maoeacs"}, {"lex_slots": True, "tie_break": "lexicographic"},
                                     {"elite_k": 5, "elite_fraction": 0.3}])
def test_corners_meamt_runs_within_budget(options):
    evaluate, n_var = problems.dtlz2(3, k=5)
    wrapped, calls = counting(evaluate)
    X, F, CV = ic.run(wrapped, 3, n_var, N=30, n_gen=20, seed=0, **options)
    assert sum(calls) <= 30 * 21
    assert F.shape == (30, 3) and X.shape == (30, n_var)
    assert np.all((X >= 0) & (X <= 1))


def test_corners_meamt_is_reproducible():
    evaluate, n_var = problems.dtlz8(3, vars_per_obj=4)
    a = ic.run(evaluate, 3, n_var, N=30, n_gen=20, seed=2)
    b = ic.run(evaluate, 3, n_var, N=30, n_gen=20, seed=2)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_corners_meamt_rejects_unknown_rule():
    evaluate, n_var = problems.dtlz2(3, k=5)
    with pytest.raises(ValueError):
        ic.run(evaluate, 3, n_var, N=20, n_gen=5, corner_rule="angular")


deap = pytest.importorskip("deap")
import hierarchical_meamt as hm  # noqa: E402

VARIANTS = ["run_staged", "run_staged_pairs", "run_cumulative_from_level1",
            "run_staged_frozen_tournament", "run_staged_frozen_hybrid"]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("n_obj", [3, 4])
def test_hierarchical_meamt_variants(variant, n_obj):
    evaluate_batch, n_var = problems.dtlz2(n_obj, k=3)
    calls = []

    def evaluate(ind):
        calls.append(1)
        return tuple(evaluate_batch(np.asarray([ind]))[0][0])

    random.seed(0)
    hm.reset_deap_classes()
    toolbox = hm.build_toolbox(evaluate, n_var, 40, n_obj)
    population = toolbox.population()
    for ind, fit in zip(population, map(toolbox.evaluate, population)):
        ind.fitness.values = fit
    tables = getattr(hm, variant)(population, n_obj, 40, 20, toolbox, 0.9, 1.0)
    archive = tables[0]
    F = np.array([ind.fitness.values for ind in archive])
    assert 0 < len(F) <= 40
    assert np.all(constrained_fronts(F, np.zeros(len(F))) == 0)
    assert len(calls) <= 40 + 40 * 20
    assert all(0 <= g <= 1 for ind in archive for g in ind)


def test_masks_by_level():
    levels = hm.masks_by_level(4)
    assert [len(levels[k]) for k in range(1, 5)] == [4, 6, 4, 1]
    assert hm.get_active_objs(0b101, 3) == [0, 2]
    assert hm.get_inactive_objs(0b101, 3) == [1]


def test_wrappers_use_the_seed_of_each_repeat():
    mb = pytest.importorskip("moeabench")
    from moeabench_wrappers import CornersMEAMT, HierarchicalMEAMT
    for moea in (HierarchicalMEAMT(population=30, generations=10, seed=3),
                 CornersMEAMT(population=30, generations=10, seed=3)):
        exp = mb.experiment()
        exp.mop = mb.mops.DTLZ2(M=3)
        exp.moea = moea
        exp.run(repeat=2, silent=True)
        first, second = [run.last_pop.objectives for run in exp]
        assert not np.array_equal(first, second)
