# The Corner Tables algorithm

This document describes the algorithm implemented in `src/multicorner/corner_tables.py`: the idea, the formulas, and every step of a run with the function or method that implements it.

---

## Contents

1. Intuition
2. Vocabulary
3. Formulas
4. Step by step, and where it is in the code
5. Complexity
6. Code map

---

## 1. Intuition

Most multi-objective evolutionary algorithms try to cover the whole Pareto front at once. On complex geometries this tends to round off or miss the extremes of the front. Corner Tables splits the work into two phases.

**Phase 1: corner search.** A *central axis* is estimated in objective space. There are $K$ peripheral tables, each with its own angular territory, and each one moves towards the point farthest from the axis that it can find. When a table stops progressing for `WINDOW` generations, the algorithm concludes that it has reached a corner. The point is fixed as a *permanent anchor* and the table is *released* to jump to another region. Permanent anchors repel the other tables, which forces the discovery of new corners.

**Phase 2: distribution.** With the corners protected, the algorithm spreads the population of size $N$ over the front, keeping the angular spacing between points as large as possible.

**What a corner is here.** A non-dominated point whose angle to the central axis is a *local maximum*. This is not the same as the $M$ extremes aligned with the coordinate axes. On symmetric benchmarks the two definitions coincide; on asymmetric fronts, such as DTLZ8's, they do not.

---

## 2. Vocabulary

| Term | Meaning |
| --- | --- |
| Central axis | Unit vector $e$ in normalized objective space. Angles are measured with respect to it. It starts at the centroid and is re-estimated during the search. |
| Table | Subpopulation of $\mu$ points, sorted by score along a direction $w$. Table 0 follows the central axis. Tables 1 to $K$ are the *peripheral* tables. |
| Direction | Unit vector $w_k$ followed by table $k$. |
| Anchor | Best point (first member) of a peripheral table. It changes every generation. |
| Permanent anchor | Point fixed when a table converges. It has a fixed direction, repels the other tables and is protected in phase 2. |
| Angular cell | Territory of a held table: the candidates whose closest previous direction is the table's own. |
| Held table | Table that chooses its new anchor only inside its own cell. |
| Free table | Table that has just fixed a permanent anchor and may choose its new anchor anywhere. |
| Repellers | Directions of the permanent anchors, used when choosing the new anchors. |
| Memory | The directions of the peripheral tables in the previous generation. They define the cells, so that each held table stays in its own region. A choice "without memory" ignores them and treats every table as free. |

---

## 3. Formulas

Notation:

- $F$: objectives, all minimized;
- $\tilde{F}$: normalized objectives;
- $M$: number of objectives;
- $\lVert v \rVert$: Euclidean norm of $v$.

### 3.1 Normalization

```math
\tilde{F} = \frac{F - z}{s}
```

```math
z_i = \min_{x \text{ feasible}} F_i(x)
\qquad\qquad
s_i = \max\left( \max_{x \in F_1} F_i(x) - z_i ,\; 10^{-12} \right)
```

- $z$ is the ideal point: the smallest value of each objective among feasible points. Without feasible points, all points are used.
- $F_1$ is the first non-dominated front among the feasible points.
- Measuring the scale on the first front only prevents a dominated, distant point from stretching the axes and distorting the angles.

Code: `ideal_point`, `first_front`, `normalization`.

### 3.2 Angles

Each vector is projected onto the unit sphere, and the angle between two unit vectors is the arc cosine of their dot product:

```math
u = \frac{v}{\max\left(\lVert v \rVert,\; 10^{-12}\right)}
\qquad\qquad
\theta(u, v) = \arccos\left( \mathrm{clip}(u \cdot v,\; -1,\; 1) \right)
```

Angle of a point $j$ to the central axis:

```math
\theta_j = \arccos\left( \frac{\tilde{F}_j}{\lVert \tilde{F}_j \rVert} \cdot e \right)
```

The `clip` avoids numerical errors when rounding pushes the dot product slightly above 1.

**Why angles and not distances?** The angle measures the *direction* of a point seen from the ideal point, independently of how converged it is. A corner is a point with an extreme direction, and two points along the same direction are redundant even if they lie at different distances from the ideal.

Code: `unit_vectors`, `angles`.

### 3.3 Central axis

Initial axis, from the centroid of all normalized points of the initial population ($n$ points):

```math
c = \max\left( \frac{1}{n} \sum_{j=1}^{n} \tilde{F}_j ,\; 10^{-6} \right)
\qquad\qquad
e = \frac{c}{\lVert c \rVert}
```

Axis re-estimated every `axis_interval` of the budget, from the mean of the extremes $E$ (the best point of each peripheral table plus the permanent anchors):

```math
c = \max\left( \frac{1}{|E|} \sum_{j \in E} \tilde{F}_j ,\; 10^{-6} \right)
\qquad\qquad
e = \frac{c}{\lVert c \rVert}
```

The maximum is taken component-wise. The floor of $10^{-6}$ avoids null or negative components, because the axis is also the direction of table 0, and the score divides by it.

Code: `_Run.initialize`, `axis_from_extremes`, `_Run.update_axis`.

### 3.4 Augmented Tchebycheff score

Score of a point along direction $w$. **Lower is better.**

```math
g(\tilde{F}, w) = \max_{i} \frac{\tilde{F}_i}{w_i} + \rho \sum_{i=1}^{M} \tilde{F}_i
```

For an infeasible point, the score is $10^{12} + CV$.

- The maximum term places the minimum of the score where direction $w$ meets the front.
- The $\rho$ term breaks ties between points along the same direction in favour of the more converged one.
- The penalty makes any feasible point beat any infeasible one. Among infeasible points, the one with the smallest violation wins.

Code: `score`, `point_score`.

### 3.5 Directions and cells

Table 0 uses $w_0 = e$. Peripheral table $k$ uses the unit vector of its anchor $a_k$, with a floor of $10^{-6}$ per component:

```math
w_k = \max\left( \frac{\tilde{F}_{a_k}}{\lVert \tilde{F}_{a_k} \rVert} ,\; 10^{-6} \right)
```

The cell of each candidate $j$ is the previous direction closest to it in angle:

```math
\mathrm{cell}(j) = \arg\min_{k} \; \theta\left(u_j,\; w_k^{\mathrm{prev}}\right)
```

Previous directions less than $10^{-6}$ rad apart form a single cell.

### 3.6 Anchor choice (repulsion)

Let $R$ be the set made of the directions of the permanent anchors and the anchors already chosen in the same generation. The score of each candidate $j$ depends on the state of the table. **The largest score wins.**

Held table, which chooses only inside its own cell (**sum** score):

```math
\mathrm{sum}(j) = \theta_j + \sum_{r \in R} \theta(u_j, r)
```

Free table, or held table with an empty cell, which chooses among all candidates (**nearest** score):

```math
\mathrm{nearest}(j) = \theta_j + \min_{r \in R} \theta(u_j, r)
```

The second term of $\mathrm{nearest}$ is 0 while $R$ is empty.

- The **sum** keeps the table in its territory, with a mild repulsion from all anchors.
- The **nearest** score makes a released table jump to the most isolated tip of the front, far from the closest anchor.
- The order of the choices matters: each chosen anchor enters $R$ and pushes the following ones away.

Code: `choose_anchors`.

### 3.7 Convergence criterion

Each peripheral table keeps a window with its last `WINDOW` (record holder, record) pairs:

- **record**: the largest angle to the axis reached so far by the table (running maximum);
- **record holder**: the best point of the table by its score along the current direction.

When there are more than `WINDOW` entries, the current state is compared with the state `WINDOW` generations ago. With $\tau$ = `TOLERANCE`:

```math
\text{the angle rose} \iff \mathrm{record}_{\mathrm{now}} - \mathrm{record}_{\mathrm{old}} > \tau \, \lvert \mathrm{record}_{\mathrm{old}} \rvert
```

```math
\text{the score improved} \iff g_{\mathrm{old}} - g_{\mathrm{now}} > \tau \, \lvert g_{\mathrm{old}} \rvert
```

If **neither the angle rose nor the score improved**, the record holder becomes a permanent anchor and the table is released.

**Why two criteria?** The angle measures how far the table has moved towards the periphery; the score measures how close its best point is to the front along its direction. The angle can stop rising while the table is still converging towards the front, and fixing the anchor at that moment would fix a point that is still far from the front. Requiring both to stall avoids that.

Both scores are recomputed with the *current* normalization and direction, because the scale changes every generation and only this makes the comparison fair.

Code: `_Run.step4_convergence_test`.

### 3.8 Angular k-nearest-neighbour truncation (phase 2)

For each point $j$, let $d_1(j) \le d_2(j) \le d_3(j)$ be the angles to its 3 nearest neighbours. Points are removed one at a time: the **unprotected** point with the smallest vector $(d_1, d_2, d_3)$ in lexicographic order leaves ($d_1$ decides, $d_2$ and $d_3$ break ties).

```math
j^{*} = \arg\min_{j \text{ unprotected}}^{\mathrm{lex}} \; \left( d_1(j),\; d_2(j),\; d_3(j) \right)
```

This is the SPEA2 truncation with angles in place of Euclidean distances. After each removal, only the points that had the removed point among their 3 neighbours have their list recomputed.

Code: `angular_knn_truncation`. When there are at most 3 slots, `angular_knn_truncation_naive` applies the same criterion, recomputing everything after each removal.

---

## 4. Step by step, and where it is in the code

### 4.1 Overview

`run()` creates a `_Run` object, which holds the state of the search, and calls the stages in order:

```python
search = _Run(...)
search.initialize()   # initial population, axis and first tables
search.phase1()       # corner search
search.transition()   # discard dominated permanent anchors
search.phase2()       # distribution over the front
search.result()       # (X, F, CV, info)
```

The same flow, with the functions called in each generation:

```text
initialize
  evaluate the initial population
  axis = direction of the centroid                     (3.3)
  build_tables                                         (3.5, 3.4)

phase1: while the next generation fits in phase1_fraction of the budget
  step 1   make_offspring -> evaluate -> union         (3.4)
  step 2   update_axis                                 (3.3)
           choose_anchors                              (3.6)
  step 3   build_tables                                (3.5, 3.4)
  step 4   step4_convergence_test                      (3.7)

transition
  first_front over permanent anchors + tables

phase2: while N evaluations still fit
  stage 1  phase2_offspring
  stage 2  phase2_update_tables                        (steps 2 and 3)
  stage 3  phase2_update_permanent                     (3.4)
  stage 4  phase2_select_survivors
           select_by_fronts -> angular_knn_truncation  (3.8)
```

**Budget:** $N \cdot (n_{gen} + 1)$ evaluations. Every evaluation goes through `_Run.evaluate_points`, which counts the budget spent.

**Table size:** $\mu = \max(2, \lfloor N / (K+1) \rfloor)$. One phase 1 generation costs $(K+1) \cdot \mu$ evaluations, which may be slightly less than $N$.

**Variable bounds:** internally all variables lie in $[0, 1]$. `run()` maps them to the user's bounds $[x_l, x_u]$ before each evaluation and in every output.

**Parameters and their defaults:**

| Name | Default | Role |
| --- | --- | --- |
| `K` | $2M$ | Number of peripheral tables. |
| `rho` | 0.1 | Weight $\rho$ of the sum term of the score (3.4). |
| `p_random` | 0.1 | Probability that a pair of parents is drawn from all tables (step 1). |
| `phase1_fraction` | 0.7 | Fraction of the budget given to phase 1. |
| `axis_interval` | 0.1 | Fraction of the budget between two re-estimations of the axis (3.3). |
| `table_offspring_fraction` | 0.1 | Fraction of the phase 2 offspring produced by the tables. |
| `WINDOW` | 40 | Generations compared in the convergence test (3.7). |
| `TOLERANCE` | $10^{-3}$ | Minimum relative improvement, in angle or score, for a table to count as progressing (3.7). |

**Example of scale.** With $M = 3$ objectives, $N = 91$ and $n_{gen} = 500$:

- $K = 6$ peripheral tables and $\mu = \lfloor 91/7 \rfloor = 13$ points per table, so one phase 1 generation costs $7 \times 13 = 91$ evaluations;
- the budget is $91 \times 501 = 45\,591$ evaluations, and phase 1 uses 70% of it, about 350 generations;
- the axis is re-estimated every 4 559 evaluations, about every 50 generations;
- a table must stall for 40 generations before it fixes a corner, so in phase 1 each table can fix at most about 8 corners.

### 4.2 Initialization

Method: `_Run.initialize`.

1. **Initial population.** Draw $(K+1) \cdot \mu$ uniform points in $[0,1]^{n_{var}}$ and evaluate them.
2. **Initial axis.** Normalize the objectives (3.1) and take the direction of the centroid (3.3). Schedule the first axis re-estimation at `axis_interval` of the budget.
3. **First tables.** Call `build_tables` without memory: there are no previous directions or permanent anchors yet, so all anchors come from the *nearest* score (3.6). The score is updated after every choice, because each chosen anchor joins $R$ and repels the next ones; this sends each table to a different peripheral region.
4. **History.** Compute the angle and the best point of each peripheral table (`table_status`) and start `history[k]` with that pair.

### 4.3 Phase 1: corner search

Method: `_Run.phase1`. Repeat the four steps below while the next generation fits in `phase1_fraction` of the budget. At the end of each generation, call `callback` with the union of the tables.

**Step 1. Produce offspring.** Methods: `step1_offspring` and `make_offspring`.

1. For each table $k$, compute the Tchebycheff score (3.4) of its members along the table's direction $w_k$. The normalization is the one of the previous generation.
2. Draw $\mu$ pairs of parents by binary tournament inside the table: two members are drawn and the one with the lower score is kept.
3. Each pair is replaced, with probability `p_random`, by two individuals drawn from the union of all tables. This mixes regions and helps escape local fronts.
4. Apply SBX and polynomial mutation. SBX returns two children and only the first is used, so each table produces $\mu$ offspring.
5. Evaluate the $(K+1) \cdot \mu$ offspring. The candidates of the generation are the current members plus the offspring, without repetitions (`union`).

**Step 2. Choose the new anchors.** Methods: `steps2_3_rebuild_tables`, `update_axis` and `choose_anchors`.

1. If the budget scheduled for the next re-estimation has been spent, recompute the axis from the extremes (3.3).
2. Normalize the candidates (3.1). The permanent anchors are normalized too, with negative values clipped at 0, and become the repellers.
3. Anchors are drawn only from feasible points, if there are at least $K$ of them. Otherwise they are drawn from all candidates, and the choice is made without memory: every table is treated as free.
4. **Held tables**, one at a time in index order: assign each candidate to a cell, the cell of the table whose previous direction is the closest to it in angle (3.5), and choose, inside the table's cell, the candidate with the largest *sum* score (3.6). The chosen anchor starts repelling the following ones. A candidate close to the direction of table 3 but even closer to that of table 4 belongs to the cell of table 4, so two held tables never choose their anchors among the same candidates.
5. **Free tables and held tables with an empty cell**, after the held ones: each chooses, among all candidates not yet chosen, the one with the largest *nearest* score (3.6).

**Step 3. Build the tables.** Function: `build_tables`.

1. Set the directions: $w_0 = e$ and $w_k$ equal to the unit vector of anchor $k$ (3.5).
2. Each table receives the $\mu$ candidates with the lowest score (3.4) along its **new** direction $w_k$, set in item 1, in increasing order of score. The first member is the anchor.
3. The same point may be in several tables, because each table compares all candidates.
4. No table remains marked as free.

**Step 4. Convergence test.** Method: `step4_convergence_test`.

For each peripheral table $k$:

1. If the table was released in the previous generation, its history is empty: restart it with the current pair and skip the test.
2. Update the record: the largest of the current angle and the previous record.
3. Update the record holder: between the current best point and the previous holder, keep the one with the lower score along the current direction.
4. Append the pair (record holder, record) to the history.
5. If the history has more than `WINDOW` entries, remove the oldest one and apply the criterion of 3.7.
6. If there was no progress:
   - the record holder joins the list of permanent anchors;
   - its direction is stored as the fixed direction of the permanent anchor;
   - the table's history is emptied;
   - the table is marked as free for the next generation.

### 4.4 Transition

Method: `_Run.transition`.

1. Join the permanent anchors and the members of all tables, and compute the first front (`first_front`).
2. Keep only the permanent anchors on that front. An anchor fixed early may have been surpassed later by a table point in the same region. The number discarded is reported in `info["discarded_permanent"]`.
3. The main population $P$ of phase 2 starts as the union of the tables and the remaining anchors.
4. Compute how many phase 2 offspring come from the tables: `round(table_offspring_fraction * N)`.

### 4.5 Phase 2: distribution

Method: `_Run.phase2`. Repeat the four stages below while $N$ evaluations still fit. At the end of each generation, call `callback` with $P$.

**Stage 1. Produce offspring.** Method: `phase2_offspring`.

1. The tables produce offspring as in step 1 of phase 1 (`make_offspring`), without evaluating them yet.
2. Of these, `round(table_offspring_fraction * N)` are drawn. Only those are evaluated.
3. The remaining offspring, up to $N$, come from pairs drawn from $P$, **without tournament**, with SBX and polynomial mutation.
4. Evaluate the offspring. The set of offspring is called $Q$.

**Stage 2. Move the tables.** Method: `phase2_update_tables`.

1. The candidates are the tables, $P$ and $Q$, without repetitions.
2. Repeat steps 2 and 3 of phase 1, with the memory of the directions and the repulsion of the permanent anchors.
3. There is no convergence test: no table is released and no new anchor is fixed.

**Stage 3. Update the permanent anchors.** Method: `phase2_update_permanent`.

1. Join $P$, $Q$, the tables and the permanent anchors, and normalize this set (3.1).
2. For each permanent anchor, compute the score of every point along the anchor's fixed direction (3.4).
3. The anchor is replaced only if some point has a **strictly lower** score than its own. A point that dominates the anchor always has a lower score, so the anchor never ends up dominated by a known point.

**Stage 4. Select the survivors.** Methods: `phase2_select_survivors` and `select_by_fronts`.

1. The selection set is $P \cup Q$, plus the best point of each peripheral table and the permanent anchors, without repetitions.
2. The protected points are the best point of each peripheral table and the permanent anchors.
3. Sort the set by fronts (`constrained_fronts`): first the feasible points, by dominance; then the infeasible ones, in levels of increasing violation.
4. Whole fronts enter in order while they fit in the $N$ slots.
5. On the first front that does not fit entirely:
   - the points of the previous fronts and the protected points of this front are kept;
   - the other points of the front go through the angular truncation (3.8) until $N$ remain in total;
   - the kept points never leave, but they count as neighbours in the truncation.
6. If the kept points already exceed $N$, no truncation is applied: the first $N$ of the list are kept, first those of the previous fronts and then the anchors, in the order in which they were found (`select_by_angle`).
7. The chosen points form the new $P$.

### 4.6 Output

Method: `_Run.result`, wrapped by `run()`. Returns `Result(X, F, CV, info)` for the final population $P$, with `X` mapped to the user's bounds. The keys of `info` are listed in the README.

---

## 5. Complexity

Per generation:

- Pareto fronts (`_fronts`): $O(n^2 M)$ in time and memory, where $n$ is the size of the phase 2 selection set.
- Phase 1: scores and angles cost $O((K+1) \cdot n_c \cdot M)$, where $n_c$ is the number of candidates.
- Angular truncation: the angle matrix costs $O(n_f^2 M)$, where $n_f$ is the size of the truncated front, plus the neighbour search after each removal.

---

## 6. Code map

| Block | Functions |
| --- | --- |
| Operators | `sbx_crossover`, `polynomial_mutation` |
| Dominance | `_fronts`, `constrained_fronts` |
| Geometry | `unit_vectors`, `angles`, `ideal_point`, `first_front`, `normalization`, `score` |
| Phase 1: tables | `choose_anchors`, `build_tables`, `make_offspring`, `union` |
| Phase 1: convergence | `table_status`, `point_score`, `axis_from_extremes` |
| Phase 2: selection | `select_by_fronts`, `angular_knn_truncation`, `angular_knn_truncation_naive`, `select_by_angle` |
| Orchestration | `_Run`, `run` |

Methods of `_Run`, in the order in which they are called:

| Stage | Methods |
| --- | --- |
| Initialization | `initialize` |
| Phase 1 | `phase1`, `step1_offspring`, `steps2_3_rebuild_tables`, `step4_convergence_test` |
| Transition | `transition` |
| Phase 2 | `phase2`, `phase2_offspring`, `phase2_update_tables`, `phase2_update_permanent`, `phase2_select_survivors` |
| Output | `result` |
| Utilities | `evaluate_points`, `update_axis`, `table_members`, `permanent_objectives`, `permanent_as_set`, `join` |
