# Research code: corners through subsets of objectives

This folder holds the algorithms of the line of research that preceded Corner Tables, for other researchers to study and test. **It is not part of the `multicorner` package**: it is not installed with it and does not have the same guarantees.

All of these algorithms take the same view of corners: **a corner is a solution that is extreme for a subset of the objectives**. Each non-empty subset $S$ of the $M$ objectives is written as a bit mask (0b101 means objectives 0 and 2), and its *level* is $|S|$. There are $2^M - 1$ masks.

Corner Tables, in the package, uses a different, angular definition: a corner is a non-dominated point whose angle to the central axis of the front is a local maximum. The two definitions agree on symmetric fronts (DTLZ1–4, for instance) but not on asymmetric ones, such as DTLZ8's.

## Contents

| File | What it is |
| --- | --- |
| `hierarchical_meamt.py` | Hierarchical MEAMT: one table per mask, introduced level by level. Five strategies. Needs DEAP. |
| `independent_corners.py` | MEAMT by corners: two archive slots per mask, filled by scalarizations, then angle-based selection. NumPy only. |
| `moeabench_wrappers.py` | Both algorithms as MoeaBench MOEAs (`HierarchicalMEAMT`, `CornersMEAMT`). |
| `examples/` | Runnable examples, including a MoeaBench study that compares the three algorithms. |
| `original/` | The original Portuguese code, kept unchanged for reference (see below). |

## Hierarchical MEAMT (`hierarchical_meamt.py`)

MEAMT (Multi-objective Evolutionary Algorithm with Many Tables) keeps one subpopulation (*table*) per mask. Each table runs NSGA-II on its active objectives only: the inactive objectives are set to zero before the non-dominated sorting, and the crowding distance uses only the active ones. Level-1 tables find the extreme of each objective; the level-$M$ table covers the whole front.

The pieces shared by all strategies:

- **Parents.** A binary tournament between tables, won by the table with the larger score. The individual is then either a random member of the winning table, or (in the "tournament" strategies) the winner of a dominance tournament inside it.
- **Score.** A table earns +1 when one of its offspring survives. In `run_staged` and `run_staged_pairs`, survival in any table counts; in the other three strategies, only survival in the global archive counts.
- **Population allocation.** Every generation, the slots are redistributed in proportion to the growth of each table's score: its current score minus its mean over the last `window` generations, floored at 0.01. Each table keeps at least 3 slots.
- **Archive.** A global archive (table 0) keeps the non-dominated solutions found so far, truncated to the population size by NSGA-II crowding. It is the output of the algorithm.

Since $2^M - 1$ tables are too many to evolve at once, the strategies introduce them level by level:

| Function | Strategy |
| --- | --- |
| `run_staged` | One level per stage, $1 \to 2 \to \dots \to M$; each level is seeded from the previous one (`seed_next_level`: the union of the tables of its subsets). |
| `run_staged_pairs` | Two adjacent levels per stage, $(1,2) \to (2,3) \to \dots$. The best IGD among the strategies tried, and the default of the MoeaBench wrapper. |
| `run_cumulative_from_level1` | Levels are added and never removed: 1, then 1 + 2, then 1 + 2 + 3, and so on. |
| `run_staged_frozen_tournament` | One level evolves per stage; the previous levels are frozen and only supply parents. |
| `run_staged_frozen_hybrid` | The frozen stages, followed by a final stage (40% of the budget by default) in which every table evolves. |

Usage:

```python
import random
import hierarchical_meamt as hm

random.seed(1)
toolbox = hm.build_toolbox(evaluate, n_var, pop_size, n_obj)   # evaluate(individual) -> tuple of objectives
population = toolbox.population()
for ind, fit in zip(population, map(toolbox.evaluate, population)):
    ind.fitness.values = fit
tables = hm.run_staged_pairs(population, n_obj, pop_size, n_gen, toolbox, cxpb=0.9, mutpb=1.0)
archive = tables[0]
```

Variables are in $[0, 1]$. For constrained problems, set `individual.fitness.constraint_violation` inside the evaluation (the MoeaBench wrapper shows how). The DEAP classes are global: call `hm.reset_deap_classes()` before running on a problem with a different number of objectives in the same process. Set `hm.VERBOSE = True` to print the score and size of every table at every generation.

## MEAMT by corners (`independent_corners.py`)

A single population plus an archive of corners.

- **Phase 1** (30% of the budget by default) refines the $2M$ masks of levels 1 and $M-1$ in isolation, each with its own small population, by criterion V2.
- **Phase 2** keeps, for every mask, two archive slots: the best solution by V0 and the best by V2. These are the corners. The nadir is estimated from the corners of level $M-1$, extended by those of level 1. The population is selected by constrained dominance and angle-based selection (ABS), with the corners entering first and capped at $N/2$.

With $S$ the active objectives of the mask and the ideal point at the origin:

```math
V_0(x) = \max_{i \in S} f_i + 0.01 \sum_{i=1}^{M} f_i
\qquad
V_2(x) = \max_{i \in S} f_i + 0.01 \sum_{i \notin S} f_i + 0.003 \sum_{i \in S} f_i
```

Both are strictly increasing in every objective, so their minimizer over any set is never dominated within it.

```python
import independent_corners as ic
X01, F, CV = ic.run(evaluate, n_obj, n_var, N, n_gen, seed=1)   # evaluate(X01) -> (F, CV), X01 in [0, 1]
```

`run` has several experimental options, documented in its docstring: normalization, the MaOEA-CS corner rule for comparison, the nadir from the non-dominated set, lexicographic slots for DTLZ8, elite-directed reproduction and peripheral parent selection.

## MoeaBench

```python
import moeabench as mb
from moeabench_wrappers import HierarchicalMEAMT, CornersMEAMT

exp = mb.experiment()
exp.mop = mb.mops.DTLZ2(M=3)
exp.moea = HierarchicalMEAMT(population=92, generations=300, variant="staged_pairs")   # or CornersMEAMT(...)
exp.run(repeat=5)
```

Run the scripts from the `research/` folder, or add it to `sys.path`, as the examples do.

## Relation to the original code

`original/` holds the code as it was used in the project, in Portuguese:

- `meamt_staged.py` is the full lab notebook of the hierarchical MEAMT, with 82 functions and every variant tried;
- `meamt_hierarquico.py` is the subset of it prepared for the supervisor;
- `meamt_cantos.py` is MEAMT by corners;
- the two `*_wrapper.py` files are the original MoeaBench wrappers.

The translated files keep the logic. For the same seed they give **identical results** to the originals, which was checked as follows:

- the five strategies, on 3 and 4 objectives, with and without constraints: archive and lineage at every generation;
- MEAMT by corners in 27 combinations of problem and options;
- both wrappers inside MoeaBench.

What was left out of the translation:

- the "angular" promotion mode of `meamt_cantos.py`, which became a separate algorithm;
- the other variants of the lab notebook. They remain in `original/meamt_staged.py`.

**Bugs of the original wrappers** (fixed in `moeabench_wrappers.py`):

- **Seeds.** The wrappers ignored the seed of each MoeaBench repeat, so `experiment.run(repeat=k)` produced k identical runs. Any statistics computed from repeats of the original wrappers are therefore based on a single run.
- **Bounds.** The hierarchical wrapper drew the initial population within the problem's bounds, but DEAP's operators clip the variables to $[0, 1]$. On problems whose bounds are not $[0, 1]$ (WFG, for instance) it searched only part of the space. On problems with bounds $[0, 1]$ the results are unchanged.

## Requirements

`numpy` for everything; `deap` for the hierarchical MEAMT; `moeabench` for the wrappers (`pip install "git+https://github.com/monacofj/moeabench"`).
