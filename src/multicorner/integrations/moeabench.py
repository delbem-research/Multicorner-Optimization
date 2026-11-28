"""Corner Tables as a MOEA of the MoeaBench framework.

Usage::

    import moeabench as mb
    from multicorner.integrations.moeabench import CornerTables

    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2(M=3)
    exp.moea = CornerTables(population=92, generations=300)
    exp.run(repeat=5)

Extra keyword arguments (``K``, ``rho``, ``p_random``, ``phase1_fraction``,
``table_offspring_fraction``, ``axis_interval``) are passed to
:func:`multicorner.run`.

MoeaBench is not a dependency of ``multicorner``; install it separately to use this
module.
"""
import numpy as np

try:
    import moeabench as mb
    from moeabench.progress import get_active_pbar
except ImportError as error:  # pragma: no cover - exercised only without moeabench
    raise ImportError(
        "multicorner.integrations.moeabench requires the 'moeabench' package"
    ) from error

from ..corner_tables import constrained_fronts, run

__all__ = ["CornerTables", "VALID_SETTINGS"]

VALID_SETTINGS = ("K", "rho", "p_random", "phase1_fraction", "table_offspring_fraction", "axis_interval")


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


class CornerTables(mb.moeas.BaseMoea):
    """MoeaBench wrapper around :func:`multicorner.run`.

    The per-generation history (all points, non-dominated and dominated) is recorded
    in the format MoeaBench expects. After a run, ``self.info`` holds the ``info``
    dictionary returned by :func:`multicorner.run`.
    """

    def __init__(self, problem=None, population=None, generations=None, seed=None, **settings):
        super().__init__(problem, population, generations, seed)
        unknown = set(settings) - set(VALID_SETTINGS)
        if unknown:
            raise ValueError("unknown settings: %s. Valid: %s"
                             % (", ".join(sorted(unknown)), ", ".join(VALID_SETTINGS)))
        self.settings = settings
        self.name = "CornerTables"
        self.info = None

    def evaluation(self, seed=None):
        """Run the algorithm once. ``seed`` overrides ``self.seed`` for this run."""
        mop = self.get_problem()
        n_obj = mop.M
        n_var = mop.N
        n_constraints = _number_of_constraints(mop)
        xl = _bounds(mop.xl, n_var)
        xu = _bounds(mop.xu, n_var)
        run_seed = self.seed if seed is None else seed

        self.F_gens, self.X_gens = [], []
        self.F_nd_gens, self.X_nd_gens = [], []
        self.F_dom_gens, self.X_dom_gens = [], []
        self.evaluations_spent = 0

        def evaluate(X):
            n = len(X)
            output = self.evaluation_benchmark(X)
            F = _normalize_objectives(output["F"], n, n_obj)
            if "G" in output:
                G = _normalize_constraints(output["G"], n)
                CV = np.maximum(G, 0.0).sum(axis=1)
            elif n_constraints > 0:
                raise ValueError("constrained problem did not return G in evaluation_benchmark")
            else:
                CV = np.zeros(n, dtype=float)
            self.evaluations_spent += n
            return F, CV

        def record(X, F, CV):
            nd = constrained_fronts(F, CV) == 0
            self.F_gens.append(np.asarray(F).copy()); self.X_gens.append(np.asarray(X).copy())
            self.F_nd_gens.append(F[nd].copy()); self.X_nd_gens.append(X[nd].copy())
            self.F_dom_gens.append(F[~nd].copy()); self.X_dom_gens.append(X[~nd].copy())
            pbar = get_active_pbar()
            if pbar:
                pbar.update_to(min(max(self.evaluations_spent // self.population - 1, 0), self.generations))

        X, F, CV, self.info = run(
            evaluate, n_obj=n_obj, n_var=n_var, N=self.population, n_gen=self.generations,
            seed=run_seed, xl=xl, xu=xu, callback=record, **self.settings,
        )

        pbar = get_active_pbar()
        if pbar:
            pbar.update_to(self.generations)

        F_final = F[constrained_fronts(F, CV) == 0]
        return (
            self.F_gens,
            self.X_gens,
            F_final,
            self.F_nd_gens,
            self.X_nd_gens,
            self.F_dom_gens,
            self.X_dom_gens,
        )
