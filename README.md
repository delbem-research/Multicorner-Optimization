# Multicorner-Optimization

An evolutionary algorithm for many-objective optimization that searches for the **corners** of the Pareto front before spreading the population over it.

A corner is defined geometrically: it is a non-dominated point whose angle to the central axis of the front is a local maximum, that is, no neighbor is more peripheral than it. The algorithm does not assume the shape of the front, how many corners it has, or where they are.

Undergraduate research project by Luis Eduardo Aires Coimbra, supervised by Prof. Alexandre Delbem (ICMC/USP).

## Files

| File | Contents |
| --- | --- |
| `tabelas_cantos.py` | The algorithm. Depends only on NumPy. |
| `tabelas_cantos_wrapper.py` | Integration with the moeabench framework (class `TabelasCantos`). |

The identifiers in the code are in Portuguese. The main terms are:

| In the code | Meaning |
| --- | --- |
| `tabela`, `tabelas` | table, tables (sub-populations, each following one direction) |
| `ancora`, `ancoras` | anchor, anchors (the point that defines a table's direction) |
| `permanentes` | permanent anchors (fixed corners) |
| `eixo` | central axis |
| `direcoes` | directions |
| `nota` | score (augmented Tchebycheff) |
| `filhos`, `pais` | offspring, parents |
| `fase 1`, `fase 2` | phase 1, phase 2 |
| `avaliacoes`, `orcamento` | evaluations, budget |

## Requirements

- Python 3.8 or later
- NumPy
- moeabench, only to use the wrapper

## Direct use

The entry point is the function `executa`:

```python
X, F, CV, info = executa(avaliar, n_obj, n_var, N, n_ger, seed=0)
```

`avaliar` is the problem's evaluation function. It receives a matrix `X` with one row per individual and the variables **normalized to [0, 1]**, and returns two arrays:

- `F`: the objectives, one row per individual and one column per objective (all minimized);
- `CV`: the constraint violation of each individual. Use 0 for feasible; for unconstrained problems, return zeros.

If the problem's variables have other bounds, convert them inside `avaliar`: `X_real = xl + X * (xu - xl)`.

Example with the 3-objective DTLZ2:

```python
import numpy as np
from tabelas_cantos import executa


def dtlz2(X, M=3):
    g = ((X[:, M - 1:] - 0.5) ** 2).sum(axis=1)
    angle = X[:, :M - 1] * np.pi / 2
    F = np.ones((len(X), M)) * (1 + g)[:, None]
    for m in range(M):
        F[:, m] *= np.prod(np.cos(angle[:, :M - 1 - m]), axis=1)
        if m > 0:
            F[:, m] *= np.sin(angle[:, M - 1 - m])
    CV = np.zeros(len(X))
    return F, CV


X, F, CV, info = executa(dtlz2, n_obj=3, n_var=12, N=91, n_ger=500, seed=1)

print("points in the final population:", len(F))
print("permanent anchors:", len(info["permanentes_F"]))
print("evaluations used:", info["avaliacoes"], "| end of phase 1:", info["fim_fase1"])
```

## Use with moeabench

The wrapper imports the algorithm from `src/tabelas_cantos.py`, so the expected layout is:

```
project/
├── src/
│   └── tabelas_cantos.py
└── tabelas_cantos_wrapper.py
```

The class `TabelasCantos` is used like any other MOEA in moeabench, taking a problem from the framework, the population size, the number of generations and the seed:

```python
from tabelas_cantos_wrapper import TabelasCantos

alg = TabelasCantos(problem=problem, population=91, generations=500, seed=1)
alg = TabelasCantos(problem=problem, population=91, generations=500, seed=1, K=8)
```

The algorithm's parameters can be passed as extra arguments (second line); the wrapper rejects names that do not exist. It converts the variables to the problem's bounds, handles the problem's constraints (`G`), records the population at each generation and, after the run, stores the `info` dictionary in `alg.info`.

## Parameters

| Parameter | Default | What it controls |
| --- | --- | --- |
| `n_obj`, `n_var` | required | Number of objectives and of variables |
| `N` | required | Population size |
| `n_ger` | required | Number of generations; the budget is `N * (n_ger + 1)` evaluations |
| `seed` | 0 | Random seed; the same seed reproduces the same run |
| `K` | `2 * n_obj` | Number of peripheral tables (directions followed at the same time) |
| `rho` | 0.1 | Weight of the sum term in the augmented Tchebycheff score |
| `p_aleatorio` | 0.1 | Probability that a pair of parents is drawn from the whole population instead of the table itself |
| `frac_fase1` | 0.7 | Fraction of the budget available to phase 1 |
| `frac_tabelas` | 0.1 | Fraction of phase-2 offspring produced by the tables |
| `intervalo_eixo` | 0.1 | The central axis is re-estimated every `intervalo_eixo` of the budget |
| `callback` | `None` | Function called at each generation with the population's `(X, F, CV)` |

Internal constants: the convergence test uses a window of 40 generations (`JANELA`) and a relative tolerance of 0.1% (`TOLERANCIA`); the phase-2 truncation uses 3 neighbors. The operators are SBX (probability 0.9, distribution index 20) and polynomial mutation (probability 1/n per variable, distribution index 20).

## Output

`executa` returns `X`, `F` and `CV` of the final population, with the variables in [0, 1], and the `info` dictionary:

| Key | Contents |
| --- | --- |
| `ancoras_X`, `ancoras_F` | Best point of each peripheral table at the end of the run |
| `permanentes_X`, `permanentes_F` | Permanent anchors that survived until the end |
| `fim_fase1` | Evaluations used up to the end of phase 1 |
| `permanentes_descartadas` | Permanent anchors discarded at the transition because they were dominated |
| `avaliacoes` | Total evaluations used |
| `K` | Number of peripheral tables used |

## How the algorithm works

All objectives are normalized by the ideal point (the smallest value of each objective among feasible points) and by the largest value of each objective in the first front. The peripherality of a point is the angle between its normalized objective vector and the central axis.

**Initialization.** It samples `(K + 1) * mu` points, with `mu = N // (K + 1)`. The central axis is the direction of the centroid of these normalized points. Each of the K peripheral tables gets an anchor, chosen to be peripheral and far from the others, and the central table follows the axis. Each table keeps the `mu` points with the lowest augmented Tchebycheff score in its direction.

**Phase 1 (corner search, up to 70% of the budget).** At each generation:

1. **Parents and offspring.** Each table produces `mu` offspring, with parents chosen by tournament on the score among its members; with probability `p_aleatorio`, a pair of parents is drawn from the whole population.
2. **New directions.** Every `intervalo_eixo` of the budget, the central axis is re-estimated as the direction of the mean of the tables' best points and the permanent anchors. Then each table replaces its direction with that of the most peripheral candidate in its cell (the candidates closest, in angle, to its previous direction), pushed away from the permanent anchors and from the anchors already chosen.
3. **Survivors.** Each table keeps the `mu` candidates with the lowest score in its new direction.
4. **Convergence.** If, over 40 generations, neither the largest angle reached by the table nor the score of its best point improved by more than 0.1%, the best point becomes a **permanent anchor** with a fixed direction, and the table is released to search another region. This is what allows the algorithm to find more corners than there are tables.

**Transition.** Only the permanent anchors that are not dominated by the tables or by other anchors move on to phase 2. It is common for many to be discarded here: an anchor fixed earlier can later be surpassed by a table point in the same region. On the 3-objective DTLZ2, for example, the algorithm fixes 9 to 19 anchors and keeps 0 to 5.

**Phase 2 (distribution, until the end of the budget).** At each generation, 90% of the offspring come from pairs drawn from the main population and 10% from the tables, which keep moving without creating new anchors. Each permanent anchor is replaced only by a point with a lower score in its fixed direction. The N survivors are selected by non-dominated fronts; in the front that does not fit entirely, points are removed one at a time, the one with the closest angular neighbors first (the SPEA2 truncation, measured in angles), and the anchors and the best point of each table are never removed.

**Constraints.** Feasible points always come before infeasible ones, and infeasible points are ordered by their violation.

## Code structure

| Function | What it does |
| --- | --- |
| `executa` | The complete algorithm: initialization, phase 1, transition and phase 2 |
| `referencia`, `ponto_ideal`, `primeira_frente` | Normalization (ideal point and scale) |
| `nota` | Augmented Tchebycheff score in a direction |
| `unitarios`, `angulos` | Unit vectors and the angles between them |
| `_frentes`, `frentes_com_restricao` | Non-dominated sorting, with infeasible points last |
| `monta_tabelas` | Chooses the directions and the members of each table |
| `escolhe_ancoras_com_memoria` | Chooses the new anchor of each table (cells and scores) |
| `gera_filhos` | Tournament, random parents, crossover and mutation for the tables |
| `situacao_das_tabelas`, `nota_do_ponto` | Data for the convergence test |
| `eixo_pelas_extremidades` | Re-estimation of the central axis |
| `selecao_por_frentes` | Selection of the phase-2 survivors |
| `truncamento_knn_angular`, `truncamento_knn_angular_simples` | Truncation by angular nearest neighbors |
| `selecao_por_angulo` | Fallback selection when there are more protected points than slots |
| `uniao` | Union of sets without repeated individuals |
| `sbx_crossover`, `polynomial_mutation` | Genetic operators |

## Computational cost

The cost of each generation grows with the square of the population size N, as in NSGA-II and SPEA2. Two steps dominate it:

- **Finding the first front** for the normalization, which compares all pairs of points: O(N² M) per generation, with M objectives.
- **The angular truncation** of phase 2, which builds the matrix of angles between points and removes them one at a time: O(N² log N) per generation in the worst case.

Phase 1 pays only the first; phase 2 pays both, so a phase-2 generation costs 3 to 5 times as much as a phase-1 generation. Memory is of order N².

Measured on DTLZ2 with 200 generations, on a single core (absolute times depend on the machine):

| Objectives | N | Phase 1 (ms per generation) | Phase 2 (ms per generation) | Total |
| --- | --- | --- | --- | --- |
| 3 | 91 | 3.9 | 10.5 | 1.2 s |
| 5 | 210 | 8.8 | 45.3 | 3.9 s |
| 10 | 275 | 17.0 | 80.8 | 7.3 s |

On expensive real-world problems, the evaluations of the problem dominate instead.
