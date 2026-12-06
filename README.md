# multicorner

[![tests](https://github.com/delbem-research/Multicorner-Optimization/actions/workflows/tests.yml/badge.svg)](https://github.com/delbem-research/Multicorner-Optimization/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`multicorner` is a Python implementation of **Corner Tables**, an evolutionary multi-objective optimization algorithm that **first finds the corners of the Pareto front** with adaptive subpopulations (the *tables*) and **then spreads** the population over the rest of the front.

It is aimed at problems with **irregular, inverted, disconnected or multi-vertex fronts**, where methods based on fixed reference vectors spend evaluations on empty regions and tend to lose the extremes of the front.

- Depends only on NumPy.
- Handles inequality constraints (through the total constraint violation) and arbitrary variable bounds.
- Optional integration with the [MoeaBench](https://github.com/monacofj/moeabench) benchmarking framework.

---

## How it works

A **corner** is a non-dominated point whose angle to the central axis of the front is a local maximum. The search has two phases:

1. **Corner search.** A central axis is estimated in normalized objective space. $K$ peripheral tables, each with its own angular territory, move towards the point farthest from the axis that they can find, ranking points with an augmented Tchebycheff scalarization along their direction. When a table stops progressing for a fixed number of generations, its best point is fixed as a *permanent anchor* and the table is released to search elsewhere. Permanent anchors repel the other tables, which pushes them to new corners.
2. **Distribution.** The permanent anchors that remain non-dominated are protected, and the population is spread over the front by non-dominated sorting followed by an angular k-nearest-neighbour truncation (the SPEA2 truncation with angles in place of distances).

The full description, with all formulas and a step-by-step map to the code, is in [`docs/algorithm.md`](docs/algorithm.md).

---

## Installation

From the repository:

```bash
git clone https://github.com/delbem-research/Multicorner-Optimization.git
cd Multicorner-Optimization
pip install .
```

To run the tests as well:

```bash
pip install ".[test]"
pytest
```

Requirements: Python 3.10 or later and NumPy 1.20 or later. The MoeaBench integration also needs MoeaBench:

```bash
pip install "git+https://github.com/monacofj/moeabench"
```

---

## Quick start

```python
import numpy as np
import multicorner as mc

def evaluate(X):
    # ZDT1: 2 objectives, no constraints
    f1 = X[:, 0]
    g = 1.0 + 9.0 * X[:, 1:].mean(axis=1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2]), np.zeros(len(X))

result = mc.run(evaluate, n_obj=2, n_var=30, N=100, n_gen=200, seed=42)
X, F, CV, info = result
```

The evaluation function receives a batch `X` of shape `(n, n_var)` and returns:

- `F`, of shape `(n, n_obj)`, with all objectives to be **minimized**;
- `CV`, of shape `(n,)`, with the total constraint violation (`CV <= 0` means feasible; return zeros for unconstrained problems).

More examples are in [`examples/`](examples):

| Example | What it shows |
| --- | --- |
| `quickstart.py` | The minimal example above. |
| `corners_dtlz2.py` | Corner search on the three-objective DTLZ2 and the anchors of each table. |
| `constrained_dtlz8.py` | A constrained problem, explicit bounds and a callback. |
| `moeabench_experiment.py` | Corner Tables inside a MoeaBench experiment. |

The module `multicorner.problems` provides vectorized ZDT1, DTLZ2, DTLZ7 and DTLZ8 for quick experiments.

---

## API

### `multicorner.run`

```python
multicorner.run(evaluate, n_obj, n_var, N, n_gen, seed=0, K=None, rho=0.1,
                p_random=0.1, phase1_fraction=0.7, table_offspring_fraction=0.1,
                axis_interval=0.1, xl=0.0, xu=1.0, callback=None)
```

| Parameter | Default | Description |
| --- | --- | --- |
| `evaluate` | required | Function `X -> (F, CV)`, as described above. |
| `n_obj` | required | Number of objectives $M$. |
| `n_var` | required | Number of decision variables. |
| `N` | required | Population size. |
| `n_gen` | required | Number of generations. The budget is $N \cdot (n_{gen}+1)$ evaluations. |
| `seed` | `0` | Seed. Initializes the algorithm's generator and the global `np.random` state used by the genetic operators. |
| `K` | `2 * n_obj` | Number of peripheral tables. Each table has $\mu = \max(2, \lfloor N/(K+1) \rfloor)$ points. |
| `rho` | `0.1` | Weight of the sum term in the augmented Tchebycheff score. |
| `p_random` | `0.1` | Probability that a pair of parents in phase 1 is drawn from all tables. |
| `phase1_fraction` | `0.7` | Fraction of the budget given to phase 1. |
| `table_offspring_fraction` | `0.1` | Fraction of the phase 2 offspring produced by the tables. |
| `axis_interval` | `0.1` | Period, as a fraction of the budget, of the central axis re-estimation. |
| `xl`, `xu` | `0.0`, `1.0` | Lower and upper bounds of the variables, scalars or arrays of length `n_var`. |
| `callback` | `None` | Called after every generation as `callback(X, F, CV)` with the current population. |

It returns a named tuple `Result(X, F, CV, info)` with the final population. `info` contains:

| Key | Description |
| --- | --- |
| `anchors_X`, `anchors_F` | Best point of each peripheral table at the end (one row per table, $K$ rows). |
| `permanent_X`, `permanent_F` | Permanent anchors at the end, after the transition and the phase 2 updates. |
| `discarded_permanent` | Number of permanent anchors discarded at the transition because they were dominated. |
| `phase1_end` | Evaluations spent at the end of phase 1. |
| `evaluations` | Total evaluations spent. |
| `K` | Number of peripheral tables used. |

Internal constants: `multicorner.WINDOW = 40` generations compared in the convergence test, and `multicorner.TOLERANCE = 1e-3`, the minimum relative improvement in angle or score for a table to count as progressing.

Genetic operators: simulated binary crossover (probability 0.9, distribution index 20; only the first child is used) and polynomial mutation (probability $1/n_{var}$ per variable, distribution index 20).

### MoeaBench integration

```python
import moeabench as mb
from multicorner.integrations.moeabench import CornerTables

exp = mb.experiment()
exp.mop = mb.mops.DTLZ2(M=3)
exp.moea = CornerTables(population=92, generations=300, seed=1)
exp.run(repeat=5)
```

Keyword arguments such as `K` or `phase1_fraction` are passed to `multicorner.run`. After a run, `exp.moea.info` holds the `info` dictionary.

MoeaBench is a separate project, distributed under the GPL-3.0-or-later license. `multicorner` does not depend on it or include any of its code: the integration module imports it only when it is used, and the rest of the package works without it.

### Other public functions

- `multicorner.constrained_fronts(F, CV)`: front index of each point, with feasible points ranked by dominance first and infeasible points after them by violation.
- `multicorner.select_by_fronts(F, CV, anchors, n)`: the phase 2 survivor selection, usable on its own.
- `multicorner.angular_knn_truncation(F, n_protected, n, k=3)`: the angular truncation.

---

## Tuning

- **Fronts with many vertices, or disconnected fronts:** increase `K`. Each table gets smaller.
- **Short budgets:** reduce `phase1_fraction`, so that phase 2 has enough evaluations to spread the population.
- **Simple, regular fronts:** a smaller `phase1_fraction` avoids spending evaluations on trivial corners.

## Limitations

- **Many objectives:** the fraction of non-dominated points grows, which makes fronts and truncation more expensive (both quadratic in the population size), and more tables are needed to cover all vertices.
- **Regular fronts (simplex-shaped):** methods with fixed reference vectors, such as MOEA/D and NSGA-III, tend to reach similar coverage with less overhead.
- **Convergence criterion:** a short window may fix anchors before they converge; a long one delays the release of the tables. The transition discards anchors that end up dominated.
- **Convergence to the front:** part of the budget goes to the corners, so the final population may be farther from the front than with methods that only pursue convergence.

---

## Repository layout

```text
src/multicorner/          the package
  corner_tables.py        the algorithm
  problems.py             test problems for examples
  integrations/           optional framework integrations (MoeaBench)
tests/                    test suite (pytest)
examples/                 runnable examples
docs/algorithm.md         full description of the algorithm
benchmarks/               scripts of the comparison with other algorithms (PlatEMO)
paper/                    JOSS paper (paper.md, paper.bib)
research/                 earlier algorithms of the project (hierarchical MEAMT, MEAMT by corners), not part of the package
```

---

## Contributing and support

Bug reports, questions and contributions are welcome through the [issue tracker](https://github.com/delbem-research/Multicorner-Optimization/issues). See [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If you use this software, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

This work was developed at the Institute of Mathematics and Computer Sciences (ICMC), University of São Paulo, by Luis Eduardo Aires Coimbra under the supervision of Alexandre Cláudio Botazzo Delbem, with funding from the São Paulo Research Foundation (FAPESP), grant 2025/13944-4.

## License

MIT. See [`LICENSE`](LICENSE).

## References

- Deb, K.; Agrawal, R. B. (1995). Simulated Binary Crossover for Continuous Search Space. *Complex Systems*, 9(2), 115–148.
- Deb, K.; Goyal, M. (1996). A Combined Genetic Adaptive Search (GeneAS) for Engineering Design. *Computer Science and Informatics*, 26, 30–45.
- Steuer, R. E.; Choo, E. U. (1983). An interactive weighted Tchebycheff procedure for multiple objective programming. *Mathematical Programming*, 26, 326–344.
- Deb, K. (2000). An efficient constraint handling method for genetic algorithms. *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.
- Zitzler, E.; Laumanns, M.; Thiele, L. (2001). SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report 103, ETH Zurich.
