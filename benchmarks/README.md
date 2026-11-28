# Benchmark

Scripts used to compare Corner Tables with six other algorithms. The problems are evaluated by PlatEMO in every case, so that all algorithms see the same problem implementations.

## Protocol

- **Algorithms:** Corner Tables (`multicorner`), NSGA-III, RVEA, MOEA/D, AR-MOEA and A-NSGA-III (from PlatEMO), and MaOEA-CS (our reimplementation from the paper by Cai et al., 2018, in `maoeacs.py`, with every implementation decision documented in its header).
- **Instances (41):** DTLZ1–4, MaF1, MaF2, MaF4, MaF5, MaF7, WFG1, WFG2 and IDTLZ1 with 3, 5 and 10 objectives; DTLZ5 with 3; DTLZ8 and DTLZ9 with 3 and 5.
- **Budget:** population of 91, 210 and 275 and 500, 500 and 750 generations for 3, 5 and 10 objectives; the same maximum number of evaluations, $N \cdot (n_{gen}+1)$, for every algorithm.
- **Runs:** 30 per algorithm and instance, with seeds 1 to 30.
- **Indicators**, computed on objectives normalized by the ideal and nadir points of the reference front:
  - IGD+;
  - hypervolume with reference point 1.1 (exact up to 5 objectives, Monte Carlo with 200 000 fixed samples for 10 objectives);
  - fraction of corners found (angular definition; a corner counts as found if a solution lies within 0.02 of it);
  - number of islands of the MaF7 front covered.
- **Statistics:** two-sided Mann–Whitney U test of the reference algorithm against each other algorithm on each instance, with Holm correction and significance level 0.05; mean Friedman ranks over the instances in which every algorithm has feasible results, with the Friedman test.

The configuration is in `instances.py` and is repeated in the MATLAB scripts.

## Requirements

- MATLAB with the [MATLAB Engine API for Python](https://www.mathworks.com/help/matlab/matlab-engine-for-python.html) and [PlatEMO](https://github.com/BIMK/PlatEMO). The results reported in the paper used PlatEMO <!-- TODO: PlatEMO version --> and MATLAB <!-- TODO: MATLAB version -->.
- Python with `multicorner` (`pip install ..` from this folder), `numpy`, `scipy` and `pymoo` (used for the exact hypervolume and for the test mode).

## Running

All commands are run from this folder.

```bash
# 1. Edit the paths in config.sh.
bash prepare.sh   # checks every piece and exports the reference fronts (once)
bash run.sh       # starts the benchmark in the background
bash status.sh    # shows the progress, whenever you want
bash stop.sh      # stops it; run.sh resumes where it stopped
```

`bash run.sh MaOEACS` runs only MaOEA-CS, and `bash run.sh CornerTables` runs only Corner Tables.

When every run is saved:

```bash
source "$VENV/bin/activate"
python analysis.py                       # tests against Corner Tables
python analysis.py --reference MaOEACS   # tests against another algorithm
```

The tables are written to `analysis/`.

## Files

| File | What it does |
| --- | --- |
| `config.sh` | Paths and number of processes. |
| `prepare.sh`, `run.sh`, `status.sh`, `stop.sh` | The four commands above. |
| `instances.py` | Problems, numbers of objectives, population, generations and runs. |
| `run_python_algorithms.py` | Runs Corner Tables or MaOEA-CS, evaluating the problems through PlatEMO. `--test` runs two short runs on pymoo's DTLZ2 without MATLAB. |
| `maoeacs.py` | Reimplementation of MaOEA-CS. |
| `run_platemo.m` | Runs NSGA-III, RVEA, MOEA/D, AR-MOEA and A-NSGA-III. |
| `export_fronts.m`, `evaluate_platemo.m` | MATLAB helpers: reference fronts and variable bounds, and evaluation of a batch of solutions. |
| `analysis.py` | IGD+, HV, corners found, MaF7 islands and statistical tests. |

Each run is saved as `results/<algorithm>/<problem>_M<m>_r<run>.csv`, with one row per solution: the M objectives followed by the total constraint violation.

## Notes

- These scripts are an English translation of the ones used to produce the reported results, in which Corner Tables was called `TabelasCantos2`. With the default parameters, `multicorner.run` gives results identical to that version for the same seed, and the translated `maoeacs.py` gives results identical to the original. To reuse results produced with the original scripts, rename the folder `resultados/TabelasCantos2` to `results/CornerTables`, and the files `fronteiras/limites_*` and `fronteiras/fronteira_*` to `fronts/bounds_*` and `fronts/front_*`.
- `multicorner.run` stops with an error if a problem returns non-finite objectives, while the original script did not check them.
<!-- TODO: link the raw results (Zenodo) once they are archived. -->
