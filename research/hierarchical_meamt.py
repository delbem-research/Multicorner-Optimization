"""Hierarchical MEAMT: one table per subset of objectives, explored level by level.

MEAMT (Multi-objective Evolutionary Algorithm with Many Tables) keeps one subpopulation
(a *table*) for each non-empty subset of the objectives. A subset is encoded as a bit
mask: mask 0b101 means objectives 0 and 2 are active. The *level* of a mask is its
number of active objectives. Level-1 tables search the extreme of a single objective,
level-(M-1) tables search the edges of the front, and the level-M table searches the
whole front. In this research line, the corners of the front are the solutions found
by the low-level tables.

Each table selects its members by NSGA-II restricted to its active objectives (the
inactive ones are set to zero before sorting, and the crowding distance uses only the
active ones). Parents are drawn by a binary tournament between tables, won by the table
with the larger score, followed (in the "tournament" variants) by a binary tournament
inside the winning table. A table earns score when an offspring it produced survives,
and the population is redistributed among the tables in proportion to the growth of
their scores over a sliding window (the derivative of the score), with a floor of 3
members per table. A global archive keeps the non-dominated solutions found so far,
truncated to the population size by NSGA-II crowding.

Because there are 2^M - 1 tables, the tables are introduced level by level instead of
all at once. This module contains the level-by-level strategies explored in the
project:

    run_staged                     one level at a time; each level is seeded by the
                                   previous one (1 -> 2 -> ... -> M).
    run_staged_pairs               a window of two adjacent levels: (1, 2) -> (2, 3) -> ...
                                   This variant gave the best IGD among those tried and
                                   is the one used by the MoeaBench wrapper.
    run_cumulative_from_level1     levels are added and never removed: 1, then 1+2,
                                   then 1+2+3, ... Nothing is frozen.
    run_staged_frozen_tournament   one level evolves at a time; the previous levels are
                                   frozen and only serve as sources of parents.
    run_staged_frozen_hybrid       the frozen stages followed by a final stage in which
                                   every table evolves together.

The variants differ in two more ways. run_staged and run_staged_pairs reward a table
when its offspring survive in *some* table (insert_in_tables_by_level) and pick the
individual inside the winning table at random. The other three reward a table only when
its offspring survive in the *global archive* (insert_in_tables_by_level_archive) and
pick the individual by a tournament (select_parents_by_level_tournament).

Usage (see research/examples/run_hierarchical_meamt.py)::

    toolbox = build_toolbox(evaluate, n_var, pop_size, n_obj)
    population = toolbox.population()
    for ind, fit in zip(population, map(toolbox.evaluate, population)):
        ind.fitness.values = fit
    tables = run_staged_pairs(population, n_obj, pop_size, n_gen, toolbox, cxpb=0.9, mutpb=0.2)
    archive = tables[0]   # final approximation of the front

Variables are in [0, 1]. ``evaluate(individual)`` returns the tuple of objectives (all
minimized); for constrained problems, set ``individual.fitness.constraint_violation``
inside it (see the MoeaBench wrapper). Randomness comes from Python's ``random`` module,
so call ``random.seed`` for reproducible runs.

This is research code: it is not part of the ``multicorner`` package and is not
maintained with the same guarantees. It is a translation of the original Portuguese
code (research/original/), and gives identical results for the same seed.
"""
import random
from collections import deque
from itertools import chain

from deap import base, creator, tools

# Print the score and size of every table at every generation.
VERBOSE = False


class ConstraintFitness(base.Fitness):
    """Fitness with constraint domination: a feasible solution dominates an infeasible
    one, and between infeasible solutions the one with the smaller violation dominates.
    The objectives are not penalized."""

    def __init__(self, values=()):
        super().__init__(values)
        self.constraint_violation = 0.0

    def dominates(self, other, obj=slice(None)):
        self_feasible = self.constraint_violation == 0.0
        other_feasible = other.constraint_violation == 0.0

        if self_feasible and not other_feasible:
            return True
        if not self_feasible and other_feasible:
            return False
        if not self_feasible:
            return self.constraint_violation < other.constraint_violation
        return super().dominates(other, obj)

    def __eq__(self, other):
        if not isinstance(other, base.Fitness):
            return NotImplemented
        return (
            self.wvalues == other.wvalues
            and self.constraint_violation
            == getattr(other, "constraint_violation", 0.0)
        )

    def __hash__(self):
        return hash((self.wvalues, self.constraint_violation))


_INACTIVE_OBJS_CACHE = {}
_ACTIVE_OBJS_CACHE = {}


# ======================================================================================
# DEAP setup
# ======================================================================================


def reset_deap_classes():
    """Delete the DEAP classes created by setup_deap_classes. The classes are global and
    created only once, for a fixed number of objectives, so call this before running on
    a problem with a different number of objectives in the same process."""
    for class_name in ("FitnessMin", "Individual", "SubPopulation"):
        if hasattr(creator, class_name):
            delattr(creator, class_name)


def setup_deap_classes(n_obj):
    """Create the DEAP classes FitnessMin, Individual and SubPopulation (once; see
    reset_deap_classes)."""
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", ConstraintFitness, weights=(-1.0,) * n_obj)
        creator.create("Individual", list, fitness=creator.FitnessMin, parent_table=None)
        creator.create("SubPopulation", list, score=0.0)


def fast_clone(ind):
    """Copy an individual: genes, objectives, violation and parent table."""
    new_ind = creator.Individual(ind)              # copies the genes (immutable floats)
    if ind.fitness.valid:
        new_ind.fitness.values = ind.fitness.values
    new_ind.fitness.constraint_violation = getattr(
        ind.fitness, "constraint_violation", 0.0
    )
    new_ind.parent_table = ind.parent_table
    return new_ind


def build_toolbox(evaluate, ind_size, n_pop, n_obj):
    """DEAP toolbox with uniform initialization in [0, 1], bounded SBX and polynomial
    mutation (distribution index 20, mutation probability 1/ind_size per gene)."""
    setup_deap_classes(n_obj)
    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=ind_size)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual, n=n_pop)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=20.0, low=0.0, up=1.0)
    toolbox.register("mutate", tools.mutPolynomialBounded, eta=20.0, low=0.0, up=1.0, indpb=1.0/ind_size)
    toolbox.register("clone", fast_clone)
    return toolbox


# ======================================================================================
# Masks (subsets of objectives)
# ======================================================================================


def popcount(m):
    """Number of active objectives of mask m (its level)."""
    return bin(m).count("1")


def get_active_objs(mask, n_obj):
    """Indices of the active objectives of the mask."""
    key = (mask, n_obj)
    if key not in _ACTIVE_OBJS_CACHE:
        inactive = set(get_inactive_objs(mask, n_obj))
        _ACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if i not in inactive]
    return _ACTIVE_OBJS_CACHE[key]


def get_inactive_objs(mask, n_obj):
    """Indices of the inactive objectives of the mask (those set to zero)."""
    key = (mask, n_obj)
    if key not in _INACTIVE_OBJS_CACHE:
        _INACTIVE_OBJS_CACHE[key] = [i for i in range(n_obj) if not ((mask >> i) & 1)]
    return _INACTIVE_OBJS_CACHE[key]


def masks_by_level(n_obj):
    """{level: [masks with that many active objectives]}, for levels 1 to n_obj."""
    levels = {}
    for m in range(1, 2 ** n_obj):
        k = popcount(m)
        levels.setdefault(k, []).append(m)
    return levels


# ======================================================================================
# Selection inside a table: NSGA-II restricted to the active objectives
# ======================================================================================


def _assign_crowding_dist_active(individuals, active_indices):
    """Like tools.emo.assignCrowdingDist, but the distance uses only the objectives in
    `active_indices`."""
    if len(individuals) == 0:
        return

    distances = [0.0] * len(individuals)
    crowd = [(ind.fitness.values, i) for i, ind in enumerate(individuals)]
    n_active = len(active_indices)

    if n_active == 0:
        for i in range(len(individuals)):
            individuals[i].fitness.crowding_dist = 0.0
        return

    for i in active_indices:
        crowd.sort(key=lambda element: element[0][i])
        distances[crowd[0][1]] = float("inf")
        distances[crowd[-1][1]] = float("inf")
        if crowd[-1][0][i] == crowd[0][0][i]:
            continue
        norm = n_active * float(crowd[-1][0][i] - crowd[0][0][i])
        for prev, cur, nxt in zip(crowd[:-2], crowd[1:-1], crowd[2:]):
            distances[cur[1]] += (nxt[0][i] - prev[0][i]) / norm

    for i, dist in enumerate(distances):
        individuals[i].fitness.crowding_dist = dist


def _sel_nsga2_active(individuals, k, active_indices):
    """Like tools.selNSGA2, but with the crowding distance of the active objectives."""
    fronts = tools.sortNondominated(individuals, k)
    for front in fronts:
        _assign_crowding_dist_active(front, active_indices)

    chosen = list(chain(*fronts[:-1]))
    k = k - len(chosen)
    if k > 0:
        sorted_front = sorted(fronts[-1], key=lambda ind: ind.fitness.crowding_dist, reverse=True)
        chosen.extend(sorted_front[:k])

    return chosen


def sel_nsga2(offspring, mask, max_table_size, nobj):
    """Select at most `max_table_size` individuals for the table of `mask`.

    The inactive objectives are temporarily set to zero, so that dominance is decided
    only by the active ones, and restored afterwards."""
    if len(offspring) < max_table_size:
        return creator.SubPopulation(offspring)

    backups = [ind.fitness.values for ind in offspring]

    inactive_indices = get_inactive_objs(mask, nobj)
    active_indices = get_active_objs(mask, nobj)

    if inactive_indices:
        for ind in offspring:
            vals = list(ind.fitness.values)
            for idx in inactive_indices:
                vals[idx] = 0.0
            ind.fitness.values = tuple(vals)

    survivors = _sel_nsga2_active(offspring, max_table_size, active_indices)

    for ind, backup in zip(offspring, backups):
        ind.fitness.values = backup

    return creator.SubPopulation(survivors)


# ======================================================================================
# Parent selection
# ======================================================================================


def _dominates_active_constrained(fit_a, fit_b, active_indices):
    """Dominance on the active objectives of a table, with feasibility first
    (constraint domination), which matters on constrained problems such as DTLZ9."""
    cv_a = getattr(fit_a, 'constraint_violation', 0.0)
    cv_b = getattr(fit_b, 'constraint_violation', 0.0)
    a_feasible = cv_a == 0.0
    b_feasible = cv_b == 0.0
    if a_feasible and not b_feasible:
        return True
    if not a_feasible and b_feasible:
        return False
    if not a_feasible:
        return cv_a < cv_b

    not_worse = True
    strictly_better = False
    for i in active_indices:
        if fit_a.values[i] > fit_b.values[i]:
            not_worse = False
            break
        elif fit_a.values[i] < fit_b.values[i]:
            strictly_better = True
    return not_worse and strictly_better


def _tournament_pick(table, mask, n_obj):
    """Binary tournament inside a table: draw two members and keep the one that
    dominates the other (feasibility first, then the active objectives); ties are broken
    by crowding distance. Gives selection pressure inside the table, which a random
    choice does not."""
    if len(table) == 1:
        return table[0]
    a, b = random.sample(table, 2)
    active = get_active_objs(mask, n_obj)
    if _dominates_active_constrained(a.fitness, b.fitness, active):
        return a
    if _dominates_active_constrained(b.fitness, a.fitness, active):
        return b
    cd_a = getattr(a.fitness, 'crowding_dist', 0.0)
    cd_b = getattr(b.fitness, 'crowding_dist', 0.0)
    return a if cd_a >= cd_b else b


def select_parents_by_level(tables, active_masks):
    """Two parents. For each one, two active tables are drawn and the one with the
    larger score wins (an empty table always loses); the parent is a random member of
    the winning table. Returns [(individual, mask of its table), ...]."""
    selected = []
    for _ in range(2):
        m1 = random.choice(active_masks)
        m2 = random.choice(active_masks)

        if len(tables[m1]) == 0: winner = m2
        elif len(tables[m2]) == 0: winner = m1
        elif tables[m1].score >= tables[m2].score:
            winner = m1
        else:
            winner = m2

        ind = random.choice(tables[winner])
        selected.append((ind, winner))

    return selected


def select_parents_by_level_tournament(tables, active_masks, n_obj):
    """Like select_parents_by_level, but the parent is chosen inside the winning table
    by _tournament_pick instead of at random."""
    selected = []
    for _ in range(2):
        m1 = random.choice(active_masks)
        m2 = random.choice(active_masks)

        if len(tables[m1]) == 0: winner = m2
        elif len(tables[m2]) == 0: winner = m1
        elif tables[m1].score >= tables[m2].score:
            winner = m1
        else:
            winner = m2

        ind = _tournament_pick(tables[winner], winner, n_obj)
        selected.append((ind, winner))

    return selected


# ======================================================================================
# Seeding and population allocation
# ======================================================================================


def seed_next_level(previous_level_tables, new_level_masks, table_size, n_obj):
    """Seed each table of the new level with the union (without duplicates, by
    identity) of the final populations of its subset tables in the previous level, then
    reduce it to the target size with sel_nsga2."""
    new_tables = {}
    for mask in new_level_masks:
        subset_masks = []
        for bit in range(n_obj):
            if (mask >> bit) & 1:
                sub = mask & ~(1 << bit)
                if sub != 0 and sub in previous_level_tables:
                    subset_masks.append(sub)

        candidates = {}
        for sub in subset_masks:
            for ind in previous_level_tables[sub]:
                candidates[id(ind)] = ind
        candidates_list = list(candidates.values())

        new_tables[mask] = sel_nsga2(candidates_list, mask, table_size, n_obj)
    return new_tables


def allocate_by_derivative(tables, active_masks, max_table_size, n_obj, score_history, window=10, floors=None):
    """Population allocation by the derivative of the score (the last step of
    insert_in_tables_by_level_archive), on its own. `floors` (dict mask -> floor)
    allows a different floor per table instead of a single value."""
    pop_total = sum(max_table_size[m] for m in active_masks)
    num_subtables = len(active_masks)

    if floors is None:
        effective_floors = {m: 3 for m in active_masks}
    else:
        effective_floors = dict(floors)
    floor_total = sum(effective_floors[m] for m in active_masks)
    if pop_total < floor_total:
        factor = pop_total / floor_total if floor_total > 0 else 0
        effective_floors = {m: max(1, int(effective_floors[m] * factor)) for m in active_masks}
        floor_total = sum(effective_floors.values())

    deltas = []
    for mask in active_masks:
        current_score = tables[mask].score
        table_window = score_history.setdefault(mask, deque(maxlen=window))
        if len(table_window) > 0:
            previous_mean = sum(table_window) / len(table_window)
            derivative = current_score - previous_mean
        else:
            derivative = 0.0
        table_window.append(current_score)
        deltas.append(max(0.01, derivative))

    total_delta = sum(deltas)
    remaining_slots = pop_total - floor_total
    if remaining_slots > 0 and total_delta > 0:
        proportions = [d / total_delta for d in deltas]
        exact_extras = [p * remaining_slots for p in proportions]
        extras = [int(e) for e in exact_extras]
        missing = remaining_slots - sum(extras)
        order = sorted(range(num_subtables), key=lambda i: exact_extras[i]-extras[i], reverse=True)
        for i in order[:missing]:
            extras[i] += 1
    else:
        extras = [0]*num_subtables
    for idx, mask in enumerate(active_masks):
        max_table_size[mask] = effective_floors[mask] + extras[idx]


def _allocate_with_minimum(tables, active_masks, max_table_size, score_history, window):
    """Allocation step shared by the two insertion functions below: each table gets at
    least 3 slots, and the remaining slots are split in proportion to the derivative of
    the score (current score minus the mean over the window, floored at 0.01), with the
    largest remainder method for the rounding."""
    pop_total = sum(max_table_size[m] for m in active_masks)
    num_subtables = len(active_masks)
    min_slots = 3

    effective_min_slots = min_slots
    if pop_total < min_slots * num_subtables:
        effective_min_slots = max(1, pop_total // num_subtables)
        print(f"  [WARNING] pop_total={pop_total} is too small to keep "
              f"min_slots={min_slots} in the {num_subtables} tables of this level. "
              f"Using an effective floor of {effective_min_slots}.")

    deltas = []
    for mask in active_masks:
        current_score = tables[mask].score
        table_window = score_history.setdefault(mask, deque(maxlen=window))
        if len(table_window) > 0:
            previous_mean = sum(table_window) / len(table_window)
            derivative = current_score - previous_mean
        else:
            derivative = 0.0
        table_window.append(current_score)
        deltas.append(max(0.01, derivative))

    total_delta = sum(deltas)
    remaining_slots = pop_total - (effective_min_slots * num_subtables)

    if remaining_slots > 0 and total_delta > 0:
        proportions = [d / total_delta for d in deltas]
        exact_extras = [p * remaining_slots for p in proportions]
        extras = [int(e) for e in exact_extras]
        missing = remaining_slots - sum(extras)
        order_by_remainder = sorted(
            range(num_subtables),
            key=lambda idx: exact_extras[idx] - extras[idx],
            reverse=True,
        )
        for idx in order_by_remainder[:missing]:
            extras[idx] += 1
    else:
        extras = [0] * num_subtables

    for idx, mask in enumerate(active_masks):
        max_table_size[mask] = effective_min_slots + extras[idx]


def _log_lineage(tables, active_masks, offspring_ids, lineage_log):
    """Count, among the offspring that survived in each table, how many were produced
    by that same table (self-reproduction) and how many by another one (collaboration
    between tables)."""
    same, other = 0, 0
    for mask in active_masks:
        for ind in tables[mask]:
            if id(ind) in offspring_ids:
                parent_mask = getattr(ind, 'parent_table', None)
                if parent_mask is not None:
                    if parent_mask == mask:
                        same += 1
                    else:
                        other += 1
    lineage_log.append({"same_table": same, "other_table": other})


# ======================================================================================
# Insertion of the offspring into the tables
# ======================================================================================


def insert_in_tables_by_level(tables, active_masks, offspring, max_table_size, n_obj, score_history, window=10, lineage_log=None):
    """Insert the offspring into every active table, truncate each table with
    sel_nsga2, reward the parent table of every offspring that survived in some table
    (+1 per surviving copy), and reallocate the population by the derivative of the
    score.

    If `lineage_log` (a list) is given, a dict {"same_table": X, "other_table": Y} is
    appended every generation (see _log_lineage)."""
    for mask in active_masks:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        _log_lineage(tables, active_masks, offspring_ids, lineage_log)

    for mask in active_masks:
        for ind in tables[mask]:
            if id(ind) in offspring_ids:
                parent_mask = getattr(ind, 'parent_table', None)
                if parent_mask is not None and parent_mask in tables:
                    tables[parent_mask].score += 1.0

    for off in offspring:
        off.parent_table = None

    _allocate_with_minimum(tables, active_masks, max_table_size, score_history, window)


def insert_in_tables_by_level_archive(tables, active_masks, offspring, max_table_size, n_obj, score_history, window=10, lineage_log=None, credited_ids=None):
    """Like insert_in_tables_by_level, but a table is rewarded only when the copy of
    its offspring survived in the GLOBAL ARCHIVE of this generation (`credited_ids`,
    computed by run_level_archive_tournament). This aligns the score with the
    contribution to the final result, instead of local survival, which can be numerical
    noise between nearly identical points."""
    for mask in active_masks:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score

    offspring_ids = {id(off) for off in offspring}

    if lineage_log is not None:
        _log_lineage(tables, active_masks, offspring_ids, lineage_log)

    if credited_ids is None:
        credited_ids = set()
    for off in offspring:
        if id(off) in credited_ids:
            parent_mask = getattr(off, 'parent_table', None)
            if parent_mask is not None and parent_mask in tables:
                tables[parent_mask].score += 1.0

    for off in offspring:
        off.parent_table = None

    _allocate_with_minimum(tables, active_masks, max_table_size, score_history, window)


def insert_in_tables_without_reward(tables, active_masks, offspring, max_table_size, n_obj):
    """Only the insertion and truncation of each table, without any score reward (for
    variants that compute the reward separately)."""
    for mask in active_masks:
        current_score = tables[mask].score
        tables[mask].extend(offspring)
        tables[mask] = sel_nsga2(tables[mask], mask, max_table_size[mask], n_obj)
        tables[mask].score = current_score
    for off in offspring:
        off.parent_table = None


# ======================================================================================
# One stage (a fixed set of active tables for a number of generations)
# ======================================================================================


def _make_offspring(tables, parent_masks, pop_size, toolbox, cxpb, mutpb, select):
    """pop_size offspring (rounded up to an even number), with SBX and polynomial
    mutation; each offspring remembers the table of its parent."""
    clone, mate, mutate = toolbox.clone, toolbox.mate, toolbox.mutate
    offspring = []
    while len(offspring) < pop_size:
        parents = select(tables, parent_masks)
        off1 = clone(parents[0][0]); off2 = clone(parents[1][0])
        off1.parent_table = parents[0][1]; off2.parent_table = parents[1][1]
        if random.random() < cxpb:
            mate(off1, off2)
            del off1.fitness.values, off2.fitness.values
        if random.random() < mutpb:
            mutate(off1); del off1.fitness.values
        if random.random() < mutpb:
            mutate(off2); del off2.fitness.values
        offspring.append(off1); offspring.append(off2)
    return offspring


def _evaluate_within_budget(offspring, toolbox, fes_count, max_fes):
    """Evaluate the offspring that changed, without exceeding the stage budget (the
    excess offspring are dropped). Returns (offspring, new fes_count)."""
    invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
    if invalid_ind:
        if fes_count + len(invalid_ind) > max_fes:
            invalid_ind = invalid_ind[:(max_fes - fes_count)]
            offspring = [ind for ind in offspring if ind.fitness.valid] + invalid_ind
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
        fes_count += len(invalid_ind)
    return offspring, fes_count


def _update_archive(archive_holder, new_individuals, pop_size):
    """Add the new individuals to the global archive, keep its first non-dominated
    front and truncate it to pop_size by NSGA-II crowding."""
    archive = archive_holder[0]
    archive.extend(new_individuals)
    if len(archive) > 0:
        fronts = tools.sortNondominated(archive, len(archive), first_front_only=True)
        non_dominated = fronts[0]
        if len(non_dominated) > pop_size:
            archive = creator.SubPopulation(tools.selNSGA2(non_dominated, pop_size))
        else:
            archive = creator.SubPopulation(non_dominated)
    archive_holder[0] = archive
    return archive


def run_level(tables, archive_holder, active_masks, pop_size, ngen_level, max_table_size,
              toolbox, cxpb, mutpb, n_obj, score_history, window=10, snapshot_callback=None, lineage_log=None):
    """Run one stage for ngen_level generations (pop_size * ngen_level evaluations).

    Parents: select_parents_by_level. Reward: survival in some table
    (insert_in_tables_by_level). `archive_holder` is a one-element list holding the
    global archive, so that it persists between stages."""
    max_fes_level = pop_size * ngen_level
    fes_count = 0
    clone = toolbox.clone

    while fes_count < max_fes_level:
        if VERBOSE:
            for mask in active_masks:
                print(f"  [Level {popcount(mask)}] Table {mask} -> Score: {tables[mask].score:6.2f} | Allocated size: {max_table_size[mask]}")

        offspring = _make_offspring(tables, active_masks, pop_size, toolbox, cxpb, mutpb,
                                    select_parents_by_level)
        offspring, fes_count = _evaluate_within_budget(offspring, toolbox, fes_count, max_fes_level)
        _update_archive(archive_holder, [clone(ind) for ind in offspring], pop_size)

        insert_in_tables_by_level(tables, active_masks, offspring, max_table_size, n_obj, score_history, window, lineage_log)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables


def run_level_archive_tournament(tables, archive_holder, active_masks, pop_size, ngen_level, max_table_size,
                                 toolbox, cxpb, mutpb, n_obj, score_history, window=10, snapshot_callback=None, lineage_log=None):
    """Like run_level, but with the tournament inside the winning table
    (select_parents_by_level_tournament) and the reward given only for survival in the
    global archive (insert_in_tables_by_level_archive)."""
    return run_level_frozen_tournament(tables, archive_holder, active_masks, [], pop_size, ngen_level,
                                       max_table_size, toolbox, cxpb, mutpb, n_obj, score_history, window,
                                       snapshot_callback, lineage_log, _frozen_log=False)


def run_level_frozen_tournament(tables, archive_holder, evolving_masks, frozen_masks, pop_size, ngen_level, max_table_size,
                                toolbox, cxpb, mutpb, n_obj, score_history, window=10, snapshot_callback=None, lineage_log=None,
                                _frozen_log=True):
    """Run a stage in which ONLY `evolving_masks` receive offspring and compete for
    population, while `frozen_masks` (levels optimized in previous stages) remain
    available as PARENTS in the tournament, supplying genetic material without using
    population slots.

      - parent selection: evolving_masks + frozen_masks
      - insertion and allocation: evolving_masks only

    The frozen tables are still credited when their offspring enter the archive, but
    that score is not used to allocate population: they keep the size they had when
    they were frozen."""
    max_fes_level = pop_size * ngen_level
    fes_count = 0
    clone = toolbox.clone

    parent_masks = list(evolving_masks) + list(frozen_masks)

    def select(tables_, masks_):
        return select_parents_by_level_tournament(tables_, masks_, n_obj)

    while fes_count < max_fes_level:
        if VERBOSE:
            for mask in evolving_masks:
                label = "ACTIVE " if _frozen_log else ""
                print(f"  [Level {popcount(mask)} {label}] Table {mask} -> Score: {tables[mask].score:6.2f} | Size: {max_table_size[mask]}")
            for mask in frozen_masks:
                print(f"  [Level {popcount(mask)} frozen] Table {mask} -> n={len(tables[mask])}")

        offspring = _make_offspring(tables, parent_masks, pop_size, toolbox, cxpb, mutpb, select)
        offspring, fes_count = _evaluate_within_budget(offspring, toolbox, fes_count, max_fes_level)

        # Archive update, remembering which copies come from this generation's
        # offspring, to credit the tables whose offspring entered the archive.
        clones_of_this_generation = [clone(ind) for ind in offspring]
        offspring_to_clone_id = {id(off): id(cl) for off, cl in zip(offspring, clones_of_this_generation)}
        clone_ids_of_this_generation = set(offspring_to_clone_id.values())
        archive = _update_archive(archive_holder, clones_of_this_generation, pop_size)

        ids_surviving_in_archive = {id(ind) for ind in archive if id(ind) in clone_ids_of_this_generation}
        credited_ids = {oid for oid, cid in offspring_to_clone_id.items() if cid in ids_surviving_in_archive}

        # Insertion and allocation only in the tables that evolve in this stage.
        insert_in_tables_by_level_archive(tables, evolving_masks, offspring, max_table_size, n_obj,
                                          score_history, window, lineage_log, credited_ids)

        if snapshot_callback is not None:
            tables[0] = archive_holder[0]
            snapshot_callback(tables)

    return tables


# ======================================================================================
# Level-by-level strategies
# ======================================================================================


def run_staged(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, window=10, snapshot_callback=None):
    """One level per stage, 1 -> 2 -> ... -> n_obj, with total_gens // n_obj
    generations each. Level 1 is seeded from the initial population and each following
    level from the previous one (seed_next_level).

    Returns `tables`: table 0 is the global archive, and the other entries are the
    tables of the LAST stage (only the table with all objectives active)."""
    levels = masks_by_level(n_obj)
    gens_per_level = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]
    score_history = {}

    # Level 1: seeded from the random initial population.
    level_masks = levels[1]
    base_size = max(3, pop_size // len(level_masks))
    tables = {}
    max_table_size = {}
    for mask in level_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size

    tables = run_level(tables, archive_holder, level_masks, pop_size, gens_per_level, max_table_size,
                       toolbox, cxpb, mutpb, n_obj, score_history, window, snapshot_callback)

    # Levels 2..n_obj: seeded from the previous level.
    for current_level in range(2, n_obj + 1):
        level_masks = levels[current_level]
        base_size = max(3, pop_size // len(level_masks))
        max_table_size = {mask: base_size for mask in level_masks}
        score_history = {}  # new window for the new set of tables

        new_tables = seed_next_level(tables, level_masks, base_size, n_obj)
        tables = run_level(new_tables, archive_holder, level_masks, pop_size, gens_per_level, max_table_size,
                           toolbox, cxpb, mutpb, n_obj, score_history, window, snapshot_callback)

    tables[0] = archive_holder[0]
    return tables


def run_staged_pairs(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, window=10, snapshot_callback=None, lineage_log=None):
    """A window of TWO ADJACENT LEVELS per stage: (1, 2) -> (2, 3) -> ... ->
    (n_obj - 1, n_obj), with total_gens // (n_obj - 1) generations each.

    At each new stage the oldest level of the previous stage leaves, the middle level
    keeps evolving without reseeding, and the new level enters seeded from the previous
    one. Two levels therefore always compete with each other.

    If `lineage_log` (a list) is given, it receives the self-reproduction versus
    cross-table statistics of every generation (see _log_lineage)."""
    levels = masks_by_level(n_obj)
    num_stages = max(1, n_obj - 1)
    gens_per_stage = max(1, total_gens // num_stages)

    archive_holder = [creator.SubPopulation()]

    # Stage 1: levels 1 and 2 together, both seeded from the initial population.
    active_masks = list(levels.get(1, [])) + list(levels.get(2, []))
    base_size = max(3, pop_size // len(active_masks))
    tables = {}
    max_table_size = {}
    for mask in active_masks:
        tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    score_history = {}

    tables = run_level(tables, archive_holder, active_masks, pop_size, gens_per_stage, max_table_size,
                       toolbox, cxpb, mutpb, n_obj, score_history, window, snapshot_callback, lineage_log)

    # Following stages: (2, 3), (3, 4), ..., (n_obj - 1, n_obj).
    for old_level in range(2, n_obj):
        new_level = old_level + 1
        old_masks = levels[old_level]
        new_masks = levels[new_level]
        active_masks = old_masks + new_masks

        base_size = max(3, pop_size // len(active_masks))

        # The "old" level of this stage (already active in the previous one) keeps
        # evolving without reseeding; only the new level is seeded.
        continued_tables = {m: tables[m] for m in old_masks if m in tables}
        new_tables = seed_next_level(tables, new_masks, base_size, n_obj)

        tables = {**continued_tables, **new_tables}
        max_table_size = {mask: base_size for mask in active_masks}
        score_history = {}

        tables = run_level(tables, archive_holder, active_masks, pop_size, gens_per_stage, max_table_size,
                           toolbox, cxpb, mutpb, n_obj, score_history, window, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables


def run_cumulative_from_level1(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, window=10,
                               snapshot_callback=None, lineage_log=None):
    """Cumulative hierarchy from level 1 (suggested by the supervisor): start with ONLY
    the single-objective tables, then add the two-objective ones (levels 1 and 2
    active), then the three-objective ones (1, 2 and 3), and so on.

    Nothing is frozen: every level already introduced keeps evolving and receiving
    population until the end. There are n_obj stages of total_gens // n_obj
    generations each."""
    levels = masks_by_level(n_obj)
    gens_per_stage = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]

    # Stage 1: only level 1.
    active_masks = list(levels[1])
    base_size = max(3, pop_size // len(active_masks))
    tables = {m: sel_nsga2(pop_ini, m, base_size, n_obj) for m in active_masks}
    max_table_size = {m: base_size for m in active_masks}
    score_history = {}

    tables = run_level_archive_tournament(tables, archive_holder, active_masks, pop_size, gens_per_stage,
                                          max_table_size, toolbox, cxpb, mutpb, n_obj, score_history,
                                          window, snapshot_callback, lineage_log)

    # Following stages: add one level at a time, keeping ALL the previous ones active.
    for new_level in range(2, n_obj + 1):
        previous_masks = list(active_masks)
        new_masks = levels[new_level]
        active_masks = previous_masks + list(new_masks)

        base_size = max(3, pop_size // len(active_masks))
        continued_tables = {m: tables[m] for m in previous_masks if m in tables}
        new_tables = seed_next_level(tables, new_masks, base_size, n_obj)
        tables = {**continued_tables, **new_tables}
        max_table_size = {m: base_size for m in active_masks}
        score_history = {}

        tables = run_level_archive_tournament(tables, archive_holder, active_masks, pop_size, gens_per_stage,
                                              max_table_size, toolbox, cxpb, mutpb, n_obj, score_history,
                                              window, snapshot_callback, lineage_log)

    tables[0] = archive_holder[0]
    return tables


def run_staged_frozen_tournament(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, window=10, snapshot_callback=None, lineage_log=None):
    """Level-by-level stages WITH FREEZING (suggested by the supervisor):

      stage 1: only level 1 evolves, with the whole budget of the stage;
      stage 2: level 1 is frozen (only a source of parents); level 2 evolves;
      stage k: levels 1..k-1 are frozen as parents; level k evolves.

    Each level gets total_gens // n_obj generations. This reproduces inside the
    algorithm the manual experiment that gave the best collaboration: optimize a
    specialist table well first and then use it as a source of genetic material."""
    levels = masks_by_level(n_obj)
    gens_per_stage = max(1, total_gens // n_obj)

    archive_holder = [creator.SubPopulation()]
    tables = {}
    max_table_size = {}
    frozen_masks = []

    for level in range(1, n_obj + 1):
        level_masks = levels[level]

        if level == 1:
            base_size = max(3, pop_size // len(level_masks))
            for mask in level_masks:
                tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
                max_table_size[mask] = base_size
        else:
            base_size = max(3, pop_size // len(level_masks))
            new_tables = seed_next_level(tables, level_masks, base_size, n_obj)
            tables.update(new_tables)
            for mask in level_masks:
                max_table_size[mask] = base_size

        score_history = {}
        tables = run_level_frozen_tournament(
            tables, archive_holder, level_masks, frozen_masks, pop_size, gens_per_stage,
            max_table_size, toolbox, cxpb, mutpb, n_obj, score_history, window,
            snapshot_callback, lineage_log
        )

        # At the end of the stage, this level is frozen for the following ones.
        frozen_masks = frozen_masks + list(level_masks)

    tables[0] = archive_holder[0]
    return tables


def run_staged_frozen_hybrid(pop_ini, n_obj, pop_size, total_gens, toolbox, cxpb, mutpb, window=10,
                             snapshot_callback=None, lineage_log=None, unfrozen_fraction=0.4):
    """HYBRID: frozen level-by-level stages (which build good specialist tables, as in
    run_staged_frozen_tournament) followed by a FINAL STAGE in which EVERY table is
    unfrozen and evolves together, to refine the overall coverage without losing the
    specialists already built.

    `unfrozen_fraction` is the fraction of the total budget reserved for the final
    stage (0.4: 40% of the generations at the end with every table evolving; the other
    60% are split equally among the n_obj frozen stages)."""
    levels = masks_by_level(n_obj)
    final_gens = max(1, int(total_gens * unfrozen_fraction))
    frozen_gens = total_gens - final_gens
    gens_per_stage = max(1, frozen_gens // n_obj)

    archive_holder = [creator.SubPopulation()]
    tables = {}
    max_table_size = {}
    frozen_masks = []

    # Part 1: frozen stages, level by level.
    for level in range(1, n_obj + 1):
        level_masks = levels[level]
        base_size = max(3, pop_size // len(level_masks))
        if level == 1:
            for mask in level_masks:
                tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
                max_table_size[mask] = base_size
        else:
            new_tables = seed_next_level(tables, level_masks, base_size, n_obj)
            tables.update(new_tables)
            for mask in level_masks:
                max_table_size[mask] = base_size

        score_history = {}
        tables = run_level_frozen_tournament(
            tables, archive_holder, level_masks, frozen_masks, pop_size, gens_per_stage,
            max_table_size, toolbox, cxpb, mutpb, n_obj, score_history, window,
            snapshot_callback, lineage_log
        )
        frozen_masks = frozen_masks + list(level_masks)

    # Part 2: final stage, EVERY table unfrozen and evolving together.
    all_masks = list(range(1, 2 ** n_obj))
    base_size = max(3, pop_size // len(all_masks))
    for mask in all_masks:
        if mask not in tables:
            tables[mask] = sel_nsga2(pop_ini, mask, base_size, n_obj)
        max_table_size[mask] = base_size
    score_history = {}

    tables = run_level_archive_tournament(
        tables, archive_holder, all_masks, pop_size, final_gens, max_table_size,
        toolbox, cxpb, mutpb, n_obj, score_history, window, snapshot_callback, lineage_log
    )

    tables[0] = archive_holder[0]
    return tables
