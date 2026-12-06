"""Corner Tables inside a MoeaBench experiment.

Requires MoeaBench:  pip install "git+https://github.com/monacofj/moeabench"
Run with:            python examples/moeabench_experiment.py
"""
import moeabench as mb

from multicorner.integrations.moeabench import CornerTables

exp = mb.experiment()
exp.mop = mb.mops.DTLZ2(M=3)
exp.moea = CornerTables(population=92, generations=300, seed=1)
exp.run(repeat=3)

for run in exp:
    print(f"run with seed {run.seed}: {len(run.last_pop.objectives)} final points")
