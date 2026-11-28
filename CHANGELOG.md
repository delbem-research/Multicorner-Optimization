# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - unreleased

### Added

- `multicorner` package (`pip install .`) with the Corner Tables algorithm as `multicorner.run`, returning a `Result(X, F, CV, info)` named tuple.
- Support for arbitrary variable bounds (`xl`, `xu`) and validation of parameters and of the output of the evaluation function.
- `multicorner.problems` with vectorized ZDT1, DTLZ2, DTLZ7 and DTLZ8 for examples and tests.
- Optional MoeaBench integration, `multicorner.integrations.moeabench.CornerTables`.
- Test suite, continuous integration, examples and documentation of the algorithm (`docs/algorithm.md`).

### Changed

- Code, identifiers and documentation translated from Portuguese to English. For a fixed seed, results are identical to the previous Portuguese implementation (`tabelas_cantos.executa`).
- Renamed parameters: `n_ger` -> `n_gen`, `p_aleatorio` -> `p_random`, `frac_fase1` -> `phase1_fraction`, `frac_tabelas` -> `table_offspring_fraction`, `intervalo_eixo` -> `axis_interval`. Renamed `info` keys: `ancoras_*` -> `anchors_*`, `permanentes_*` -> `permanent_*`, `fim_fase1` -> `phase1_end`, `permanentes_descartadas` -> `discarded_permanent`, `avaliacoes` -> `evaluations`.

### Fixed

- The MoeaBench wrapper ignored the per-run seed, so `experiment.run(repeat=k)` produced `k` identical runs. The new integration accepts the seed passed by MoeaBench.
