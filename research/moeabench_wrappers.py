"""MoeaBench wrappers for the research algorithms.

Usage::

    import moeabench as mb
    from moeabench_wrappers import HierarchicalMEAMT, CornersMEAMT

    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2(M=3)
    exp.moea = HierarchicalMEAMT(population=92, generations=300, variant="staged_pairs")
    exp.run(repeat=5)

Both wrappers work internally in [0, 1]^n_var and map the variables to the problem's
bounds before every evaluation. They record the per-generation history in the format
MoeaBench expects.

Differences from the original Portuguese wrappers (research/original/):
  - the seed passed by MoeaBench to each run is used, so ``experiment.run(repeat=k)``
    produces k different runs (the originals ignored it and repeated the same run);
  - HierarchicalMEAMT maps the variables to the problem's bounds; the original drew the
    initial population within the bounds but the genetic operators clipped the
    variables to [0, 1], so on problems whose bounds are not [0, 1] (such as WFG) it
    only searched part of the space. On problems with bounds [0, 1] the results are
    identical to the original wrappers.
"""
import random

import numpy as np

import moeabench as mb
from moeabench.progress import get_active_pbar
import hierarchical_meamt as hm
import independent_corners as ic

__all__ = ["HierarchicalMEAMT", "CornersMEAMT"]


# ======================================================================================
# Shared helpers
# ======================================================================================


def _normalize_constraints(constraints, n_individuals):
    G = np.asarray(constraints, dtype=float)

    if G.size == 0 and n_individuals > 0:
        raise ValueError("empty G for a batch with individuals")
    if G.ndim == 0:
        if n_individuals != 1:
            raise ValueError("scalar G is only valid for a single individual")
        G = G.reshape(1, 1)
    elif G.ndim == 1:
        if n_individuals == 1:
            G = G.reshape(1, -1)
        elif G.shape[0] == n_individuals:
            G = G.reshape(n_individuals, 1)
        else:
            raise ValueError(f"incompatible shape of G: {G.shape} for {n_individuals} individuals")
    elif G.ndim == 2:
        if G.shape[0] == n_individuals:
            pass
        elif n_individuals > 1 and G.shape == (1, n_individuals):
            G = G.T
        else:
            raise ValueError(f"incompatible shape of G: {G.shape} for {n_individuals} individuals")
    else:
        raise ValueError(f"G must have at most 2 dimensions; got ndim={G.ndim}")

    if not np.all(np.isfinite(G)):
        raise ValueError("G contains non-finite constraint values")
    return G


def _normalize_objectives(objectives, n_individuals, n_obj):
    F = np.asarray(objectives, dtype=float)
    if F.ndim == 1 and n_individuals == 1:
        F = F.reshape(1, -1)
    if F.ndim != 2 or F.shape != (n_individuals, n_obj):
        raise ValueError(f"incompatible shape of F: {F.shape}; expected {(n_individuals, n_obj)}")
    if not np.all(np.isfinite(F)):
        raise ValueError("F contains non-finite objective values")
    return F


def _number_of_constraints(problem):
    for name in ("get_n_ieq_constr", "n_ieq_constr"):
        value = getattr(problem, name, None)
        if value is not None:
            value = value() if callable(value) else value
            return int(value)
    return 0


def _bounds(value, n_var):
    v = np.asarray(value, dtype=float)
    return np.full(n_var, float(v)) if v.ndim == 0 else v.reshape(n_var)


def _evaluate_batch(moea, X01, xl, xu, n_obj, n_constraints):
    """Map X01 to the bounds, evaluate through MoeaBench and return (F, CV)."""
    X_eval = xl + np.asarray(X01) * (xu - xl)
    n = len(X_eval)
    # The call to evaluation_benchmark is MANDATORY: it handles penalties and
    # constraints and counts the evaluations for the framework.
    result = moea.evaluation_benchmark(X_eval)
    F = _normalize_objectives(result["F"], n, n_obj)
    if "G" in result:
        G = _normalize_constraints(result["G"], n)
        CV = np.maximum(G, 0.0).sum(axis=1)
    elif n_constraints > 0:
        raise ValueError("constrained problem did not return G in evaluation_benchmark")
    else:
        CV = np.zeros(n, dtype=float)
    moea.evaluations_spent += n
    return F, CV


def _reset_history(moea):
    moea.F_gens, moea.X_gens = [], []
    moea.F_nd_gens, moea.X_nd_gens = [], []
    moea.F_dom_gens, moea.X_dom_gens = [], []
    moea.evaluations_spent = 0


def _update_progress(moea):
    pbar = get_active_pbar()
    if pbar:
        pbar.update_to(min(len(moea.F_gens) - 1, moea.generations))


def _result(moea, F_final):
    return (moea.F_gens, moea.X_gens, F_final, moea.F_nd_gens, moea.X_nd_gens,
            moea.F_dom_gens, moea.X_dom_gens)


# ======================================================================================
# Hierarchical MEAMT
# ======================================================================================

VARIANTS = {
    "staged": hm.run_staged,
    "staged_pairs": hm.run_staged_pairs,
    "cumulative": hm.run_cumulative_from_level1,
    "frozen": hm.run_staged_frozen_tournament,
    "frozen_hybrid": hm.run_staged_frozen_hybrid,
}


class HierarchicalMEAMT(mb.moeas.BaseMoea):
    """Hierarchical MEAMT (hierarchical_meamt.py) as a MoeaBench MOEA.

    variant: "staged_pairs" (default, the original wrapper), "staged", "cumulative",
    "frozen" or "frozen_hybrid". window: size of the sliding window of the score
    derivative. cxpb, mutpb: crossover and mutation probabilities per pair (0.9 and
    1.0, as in the original wrapper).

    The final front is the global archive (table 0). In the history, the population of
    each generation is the union of the active tables, the non-dominated set is the
    archive, and the dominated set is the members of the tables that are not in it.
    """

    def __init__(self, problem=None, population=None, generations=None, seed=None,
                 variant="staged_pairs", window=10, cxpb=0.9, mutpb=1.0):
        super().__init__(problem, population, generations, seed)
        if variant not in VARIANTS:
            raise ValueError("unknown variant %r; valid: %s" % (variant, ", ".join(VARIANTS)))
        self.variant, self.window, self.cxpb, self.mutpb = variant, window, cxpb, mutpb
        self.name = "HierarchicalMEAMT-" + variant

    def evaluation(self, seed=None):
        mop = self.get_problem()
        n_obj = mop.M
        n_var = mop.N
        n_constraints = _number_of_constraints(mop)
        xl = _bounds(mop.xl, n_var)
        xu = _bounds(mop.xu, n_var)
        run_seed = self.seed if seed is None else seed

        if run_seed is not None:
            np.random.seed(run_seed)
            random.seed(run_seed)

        # The DEAP classes are global: recreate them for this problem.
        hm.reset_deap_classes()

        _reset_history(self)

        def evaluate_batch(_unused, invalid_individuals):
            X01 = np.array([list(ind) for ind in invalid_individuals])
            F, CV = _evaluate_batch(self, X01, xl, xu, n_obj, n_constraints)
            for ind, cv in zip(invalid_individuals, CV):
                ind.fitness.constraint_violation = float(cv)
            return [tuple(fit) for fit in F]

        toolbox = hm.build_toolbox(lambda x: x, n_var, self.population, n_obj)
        toolbox.register("map", evaluate_batch)

        # Uniform initial population in [0, 1]. The genes drawn by toolbox.population()
        # are replaced by new draws, as in the original wrapper, so that the random
        # sequence (and the results on problems with bounds [0, 1]) are the same.
        initial_population = toolbox.population()
        for ind in initial_population:
            for i in range(n_var):
                ind[i] = random.uniform(0.0, 1.0)

        fitnesses = toolbox.map(toolbox.evaluate, initial_population)
        for ind, fit in zip(initial_population, fitnesses):
            ind.fitness.values = fit

        def snapshot_callback(current_tables):
            archive = current_tables.get(0, [])
            archive_ids = {id(ind) for ind in archive}
            unique = {id(ind): ind for mask, tbl in current_tables.items() if mask != 0 for ind in tbl}
            population = list(unique.values())
            nd = list(archive)
            dominated = [ind for ind in population if id(ind) not in archive_ids]

            def objective_array(individuals):
                if not individuals:
                    return np.zeros((0, n_obj))
                return np.asarray([ind.fitness.values for ind in individuals])

            def decision_array(individuals):
                if not individuals:
                    return np.zeros((0, n_var))
                return xl + np.asarray([list(ind) for ind in individuals]) * (xu - xl)

            self.F_gens.append(objective_array(population))
            self.X_gens.append(decision_array(population))
            self.F_nd_gens.append(objective_array(nd))
            self.X_nd_gens.append(decision_array(nd))
            self.F_dom_gens.append(objective_array(dominated))
            self.X_dom_gens.append(decision_array(dominated))
            _update_progress(self)

        tables = VARIANTS[self.variant](
            initial_population, n_obj, self.population, self.generations, toolbox,
            self.cxpb, self.mutpb, window=self.window, snapshot_callback=snapshot_callback,
        )

        archive = tables[0]
        F_final = np.asarray([ind.fitness.values for ind in archive]) if archive else np.zeros((0, n_obj))
        return _result(self, F_final)


# ======================================================================================
# MEAMT by corners
# ======================================================================================

# Default values of every option (the same as independent_corners.run).
DEFAULTS = dict(
    phase1_fraction=0.3, mu_phase1=None, sum_weight=0.01, parent_selection="random",
    corner_rule="masks", mask_levels=None, stable_anchor=0, nadir_from="corners",
    lex_slots=False, tie_break="sum", tie_tol=0.0,
    elite_k=0, elite_fraction=0.0, persistent_elite=False, elite_slots="all",
)
VALID_VALUES = dict(
    parent_selection={"random", "periphery"}, corner_rule={"masks", "maoeacs"},
    nadir_from={"corners", "nd"}, tie_break={"sum", "lexicographic"}, elite_slots={"all", "lex"},
)
# Ready-made versions: only the options that differ from the defaults.
VERSIONS = {
    "masks": dict(),
    "masks_nd": dict(nadir_from="nd", sum_weight=1e-4),
}
VERSION_DESCRIPTIONS = {
    "masks": "corners from the slots of every mask (original version)",
    "masks_nd": "masks with the nadir from the non-dominated set and rho = 1e-4",
}


def resolve_configuration(version=None, **settings):
    """Final configuration: defaults -> version -> individual settings, validated."""
    if version is not None and version not in VERSIONS:
        raise ValueError("unknown version: %r. Versions: %s" % (version, ", ".join(VERSIONS)))
    cfg = dict(DEFAULTS)
    if version is not None:
        cfg.update(VERSIONS[version])
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError("unknown options: %s" % ", ".join(sorted(unknown)))
    cfg.update(settings)
    for k, valid in VALID_VALUES.items():
        if cfg[k] not in valid:
            raise ValueError("invalid value for %s: %r (valid: %s)" % (k, cfg[k], sorted(valid)))
    return cfg


class CornersMEAMT(mb.moeas.BaseMoea):
    """MEAMT by corners (independent_corners.py) as a MoeaBench MOEA.

    version: name of a ready-made version ("masks" or "masks_nd"); keyword arguments
    override individual options (see independent_corners.run and DEFAULTS). The
    final front is the non-dominated set of the final population. Budget:
    population * (generations + 1) evaluations.
    """

    def __init__(self, problem=None, population=None, generations=None, seed=None, version=None, **settings):
        super().__init__(problem, population, generations, seed)
        self.version = version
        self.settings = settings
        self.configuration()            # validate at creation
        self.name = "CornersMEAMT" + ("-" + version if version else "")

    def configuration(self):
        """Effective configuration of this run."""
        return resolve_configuration(self.version, **self.settings)

    @staticmethod
    def versions():
        for name, description in VERSION_DESCRIPTIONS.items():
            print("%-12s %s" % (name, description))

    def evaluation(self, seed=None):
        mop = self.get_problem()
        n_obj = mop.M
        n_var = mop.N
        n_constraints = _number_of_constraints(mop)
        xl = _bounds(mop.xl, n_var)
        xu = _bounds(mop.xu, n_var)
        run_seed = self.seed if seed is None else seed

        _reset_history(self)

        def evaluate(X01):
            return _evaluate_batch(self, X01, xl, xu, n_obj, n_constraints)

        # rank == 0 is the first constrained front: the non-dominated feasible solutions
        # (or those with the smallest violation, if none is feasible).
        def snapshot_callback(X01, F, CV, rank, n_corners):
            X = xl + X01 * (xu - xl)
            nd = rank == 0
            self.F_gens.append(np.asarray(F).copy())
            self.X_gens.append(X.copy())
            self.F_nd_gens.append(F[nd].copy())
            self.X_nd_gens.append(X[nd].copy())
            self.F_dom_gens.append(F[~nd].copy())
            self.X_dom_gens.append(X[~nd].copy())
            _update_progress(self)

        X01, F, CV = ic.run(evaluate, n_obj=n_obj, n_var=n_var, N=self.population,
                            n_gen=self.generations, seed=run_seed, callback=snapshot_callback,
                            **self.configuration())

        # Final front: the same constraint rule as the algorithm (feasible only, if any).
        feasible = CV <= 0
        if feasible.any():
            Ff = F[feasible]
            le = (Ff[:, None, :] <= Ff[None, :, :]).all(2)
            lt = (Ff[:, None, :] < Ff[None, :, :]).any(2)
            F_final = Ff[~(le & lt).any(0)]
        else:
            F_final = F[CV <= CV.min()]
        return _result(self, F_final)
