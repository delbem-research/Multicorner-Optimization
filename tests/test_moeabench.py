import numpy as np
import pytest

mb = pytest.importorskip("moeabench")

from multicorner.integrations.moeabench import CornerTables  # noqa: E402


def test_runs_in_an_experiment_and_repeats_use_different_seeds():
    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2(M=3)
    exp.moea = CornerTables(population=40, generations=30, seed=5)
    exp.run(repeat=2, silent=True)
    first, second = [run.last_pop.objectives for run in exp]
    assert first.shape[1] == 3
    assert not np.array_equal(first, second)


def test_constrained_problem():
    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ8(M=3)
    exp.moea = CornerTables(population=40, generations=30, seed=1)
    exp.run(repeat=1, silent=True)
    assert exp.moea.info["evaluations"] <= 40 * 31


def test_unknown_setting_raises():
    with pytest.raises(ValueError, match="unknown settings"):
        CornerTables(population=20, generations=5, window=3)
