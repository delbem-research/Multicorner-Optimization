# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- MoeaBench is now installed from its official repository, `monacofj/moeabench`, instead of a fork. The integration and research tests pass with MoeaBench 1.0.0.
- The README states MoeaBench's license and that the integration is optional.

## [0.1.0] - unreleased

### Added

- `multicorner` package (`pip install .`) with the Corner Tables algorithm as `multicorner.run`, returning a `Result(X, F, CV, info)` named tuple.
- Support for arbitrary variable bounds (`xl`, `xu`) and validation of parameters and of the output of the evaluation function.
- `multicorner.problems` with vectorized ZDT1, DTLZ2, DTLZ7 and DTLZ8 for examples and tests.
- Optional MoeaBench integration, `multicorner.integrations.moeabench.CornerTables`.
- Test suite, continuous integration, examples and documentation of the algorithm (`docs/algorithm.md`).
- `research/`: the algorithms of the earlier line of research (hierarchical MEAMT with five level-by-level strategies, and MEAMT by corners), translated to English, with MoeaBench wrappers, examples and smoke tests. For fixed seeds they give the same results as the original Portuguese code, kept in `research/original/`. The wrappers fix two bugs of the originals: repeats ignored the seed (all repeats were identical), and the hierarchical wrapper searched only [0, 1] on problems with other bounds.
- `benchmarks/`: scripts of the comparison with NSGA-III, RVEA, MOEA/D, AR-MOEA, A-NSGA-III (PlatEMO) and a reimplementation of MaOEA-CS, translated to English. For fixed seeds, the translated Corner Tables runner, MaOEA-CS and analysis produce the same results as the original scripts.

### Changed

- Code, identifiers and documentation translated from Portuguese to English. For a fixed seed, results are identical to the previous Portuguese implementation (`tabelas_cantos.executa`).
- Renamed parameters: `n_ger` -> `n_gen`, `p_aleatorio` -> `p_random`, `frac_fase1` -> `phase1_fraction`, `frac_tabelas` -> `table_offspring_fraction`, `intervalo_eixo` -> `axis_interval`. Renamed `info` keys: `ancoras_*` -> `anchors_*`, `permanentes_*` -> `permanent_*`, `fim_fase1` -> `phase1_end`, `permanentes_descartadas` -> `discarded_permanent`, `avaliacoes` -> `evaluations`.

### Fixed

- The MoeaBench wrapper ignored the per-run seed, so `experiment.run(repeat=k)` produced `k` identical runs. The new integration accepts the seed passed by MoeaBench.
