"""Run Corner Tables (or the reimplemented MaOEA-CS) on every instance, evaluating the
problems through PlatEMO (via MATLAB).

Usage:
    python run_python_algorithms.py --platemo /path/to/PlatEMO                         # Corner Tables, one process
    python run_python_algorithms.py --platemo /path/to/PlatEMO --algorithm MaOEACS     # MaOEA-CS
    python run_python_algorithms.py --platemo /path/to/PlatEMO --part 1 --parts 4
        (open 4 processes, with --part 1, 2, 3 and 4, to split the work)

Run export_fronts.m in MATLAB first (this script reads the variable bounds from its output).
Saves results/<algorithm>/<problem>_M<m>_r<run>.csv (in --test mode, in results_test/), in the
same format as PlatEMO: one row per solution, with the M objectives followed by the total
constraint violation.
"""
import argparse
import os
import time

import numpy as np

import multicorner
import maoeacs
from instances import GENERATIONS, POPULATION, RUNS, instance_list

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def platemo_evaluator(engine, name, M):
    """Evaluation function: receives X within the problem's bounds and evaluates it in
    PlatEMO. Returns (evaluate, lower, upper)."""
    bounds = np.loadtxt(os.path.join("fronts", "bounds_%s_M%d.csv" % (name, M)), delimiter=",", ndmin=2)
    lower, upper = bounds[0], bounds[1]
    import matlab

    def evaluate(X):
        F, CV = engine.evaluate_platemo(name, float(M), matlab.double(np.asarray(X).tolist()), nargout=2)
        return np.asarray(F, dtype=float).reshape(len(X), M), np.asarray(CV, dtype=float).reshape(-1)
    return evaluate, lower, upper


def test_evaluator(name, M):
    """Test mode, without MATLAB: uses pymoo's DTLZ2."""
    from pymoo.problems import get_problem
    p = get_problem("dtlz2", n_var=M + 9, n_obj=M)

    def evaluate(X):
        return p.evaluate(X, return_as_dictionary=True)["F"], np.zeros(len(X))
    return evaluate, np.zeros(M + 9), np.ones(M + 9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platemo", help="PlatEMO folder")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--test", action="store_true", help="a few runs of pymoo's DTLZ2, without MATLAB")
    ap.add_argument("--algorithm", choices=("CornerTables", "MaOEACS"), default="CornerTables")
    args = ap.parse_args()

    tasks = [(name, M, r) for name, M in instance_list() for r in range(1, RUNS + 1)]
    if args.test:
        tasks = [("DTLZ2", 3, 1), ("DTLZ2", 3, 2)]
    tasks = tasks[args.part - 1::args.parts]
    folder = os.path.join("results_test" if args.test else "results", args.algorithm)
    os.makedirs(folder, exist_ok=True)

    engine = None
    if not args.test:
        import matlab.engine
        engine = matlab.engine.start_matlab("-singleCompThread")      # several processes in parallel: one thread each
        engine.addpath(engine.genpath(args.platemo), nargout=0)
        engine.addpath(SCRIPT_DIR, nargout=0)

    skipped = 0
    for name, M, r in tasks:
        path = os.path.join(folder, "%s_M%d_r%02d.csv" % (name, M, r))
        if os.path.exists(path):
            skipped += 1
            continue
        evaluate, lower, upper = test_evaluator(name, M) if args.test else platemo_evaluator(engine, name, M)
        D = len(lower)
        t0 = time.time()
        if args.algorithm == "MaOEACS":
            # MaOEA-CS works in [0, 1]^D; map to the bounds before evaluating.
            def evaluate_unit(X01, evaluate=evaluate, lower=lower, upper=upper):
                return evaluate(lower + X01 * (upper - lower))
            X, F, CV, info = maoeacs.run(evaluate_unit, M, D, POPULATION[M], POPULATION[M] * (GENERATIONS[M] + 1), seed=r)
        else:
            X, F, CV, info = multicorner.run(evaluate, M, D, POPULATION[M], GENERATIONS[M], seed=r, xl=lower, xu=upper)
        temporary = path + ".tmp"                           # write, then rename: an interruption
        np.savetxt(temporary, np.column_stack([F, CV]), delimiter=",")   # never leaves
        os.replace(temporary, path)                         # an incomplete file
        print("%s, M = %d, run %d: %d solutions, %.0f s" % (name, M, r, len(F), time.time() - t0), flush=True)

    print("done: %d runs now, %d skipped because they already existed (in %s)"
          % (len(tasks) - skipped, skipped, folder), flush=True)
    if engine is not None:
        engine.quit()


if __name__ == "__main__":
    main()
