---
title: 'multicorner: corner-first evolutionary multi-objective optimization in Python'
tags:
  - Python
  - multi-objective optimization
  - many-objective optimization
  - evolutionary algorithms
  - Pareto front
authors:
  - name: Luis Eduardo Aires Coimbra
    orcid: 0009-0006-4360-8026
    affiliation: 1
  - name: Alexandre Cláudio Botazzo Delbem
    orcid: 0000-0003-1810-1742
    affiliation: 1
affiliations:
  - name: Institute of Mathematics and Computer Sciences (ICMC), University of São Paulo, São Carlos, Brazil
    index: 1
date: 28 November 2026
bibliography: paper.bib
---

# Summary

Multi-objective optimization problems ask for the set of trade-offs between conflicting objectives, the Pareto front. Evolutionary algorithms approximate this front with a population of solutions. The extremes of the front, its *corners*, are often the hardest part to obtain: they bound the range of every objective, they are needed to normalize the objectives, and they are frequently lost when the front is irregular, that is, inverted, disconnected, degenerate or with several vertices [@hua2021survey].

`multicorner` is a Python package that implements Corner Tables, an evolutionary algorithm that searches for the corners first and only then spreads the population over the rest of the front. A corner is defined geometrically, as a non-dominated point whose angle to a central axis of the front is a local maximum. In a first phase, a set of adaptive subpopulations (the *tables*) moves towards the periphery of the front along directions that are updated every generation; when a table stops progressing, its best point is fixed as a permanent anchor that repels the other tables. In a second phase, the anchors are protected and the population is distributed by non-dominated sorting followed by an angular nearest-neighbour truncation. The package depends only on NumPy [@harris2020numpy], handles constraints and arbitrary variable bounds, and includes an optional integration with the MoeaBench benchmarking framework.

# Statement of need

Most widely used many-objective algorithms, such as MOEA/D [@zhang2007moead], NSGA-III [@deb2014nsga3] and RVEA [@cheng2016rvea], distribute the search along a fixed set of reference vectors spread over a simplex. This works well when the front resembles that simplex, but on irregular fronts many reference vectors point to empty regions and the extremes of the front are covered by few solutions or none [@hua2021survey]. Corner-oriented methods address part of this problem by searching explicitly for extreme solutions. The Pareto corner search algorithm [@singh2011pcsea] and MaOEA-CS [@cai2018maoeacs] define corners with respect to the coordinate axes or to subsets of objectives, as the points that are extreme in one objective or in a group of objectives. That definition coincides with the geometric corners of the front only when the front is symmetric; on fronts such as DTLZ8 [@deb2005dtlz], several geometric corners are not optimal for any subset of objectives.

`multicorner` targets researchers who study or need the extremes of irregular fronts. It offers a corner definition that does not depend on subsets of objectives, a documented implementation in which every step of the algorithm maps to a named function, and access to the intermediate results of the corner search (the anchors of each table and the permanent anchors), so that corner-finding can be studied in its own right and not only through the final population.

# State of the field

General frameworks such as pymoo [@blank2020pymoo], jMetalPy [@benitez2019jmetalpy] and PlatEMO [@tian2017platemo] provide many reference-vector, indicator-based and dominance-based algorithms. To our knowledge, none of them provides an algorithm that searches for angular corners of the front before distributing the population. We chose to write a standalone package instead of contributing the algorithm to one of these frameworks for three reasons. First, the algorithm needs state that standard interfaces do not expose, such as the anchors, the directions of the tables and their convergence history, which users of `multicorner` can inspect after each run. Second, a dependency on NumPy alone keeps the implementation small and easy to audit, and makes it easy to wrap in other frameworks; the MoeaBench integration in the package shows how. Third, the algorithm is still the subject of research, and a separate package allows it to evolve without the constraints of a larger code base.

# Software design

The public interface is a single function, `multicorner.run`, which receives a vectorized evaluation function returning the objectives and the total constraint violation of a batch of solutions, and returns the final population and a dictionary of diagnostics. Internally, a run is a sequence of stages of a private class: initialization, phase 1, transition and phase 2. Each step of a phase 1 generation (offspring production, anchor choice, table construction and convergence test) and each stage of a phase 2 generation (offspring production, table update, anchor update and survivor selection) is a separate method, and the computational kernels they use (non-dominated sorting, normalization, augmented Tchebycheff scalarization [@steuer1983tchebycheff], anchor choice and angular truncation) are module-level functions that can be tested and reused independently.

The main design decisions are the following. Objectives are normalized by the ideal point and by the extent of the first non-dominated front, so that distant dominated points do not distort angles. All geometric comparisons use angles, so that direction and convergence are treated separately. Constraints follow the feasibility-first rule [@deb2000constraints]. The survivor selection adapts the SPEA2 truncation [@zitzler2001spea2] to angles. Variation uses simulated binary crossover [@deb1995sbx] and polynomial mutation [@deb1996mutation]. For a fixed seed, runs are fully reproducible.

The repository contains a test suite run by continuous integration on Linux, Windows and macOS, runnable examples, and a document that describes every formula and step of the algorithm and points to the function that implements it.

# Research impact statement

`multicorner` was developed in an undergraduate research project funded by the São Paulo Research Foundation (FAPESP) and has been used to produce the experimental study of that project. In that study, Corner Tables was compared with NSGA-III, A-NSGA-III [@jain2014ansga3], RVEA, MOEA/D, AR-MOEA [@tian2018armoea] and a reimplementation of MaOEA-CS on 41 benchmark instances from the DTLZ [@deb2005dtlz], WFG [@huband2006wfg], MaF [@cheng2017maf] and inverted DTLZ families, with 3, 5 and 10 objectives, 30 independent runs per algorithm and instance, and the IGD+ [@ishibuchi2015igdplus] and hypervolume indicators, using PlatEMO to evaluate all algorithms under the same budget. Over the 37 instances in which all seven algorithms found feasible solutions, Corner Tables obtained a mean Friedman rank of 4.03 for IGD+ and 4.00 for hypervolume, where AR-MOEA was best with 2.97 and 2.78; on the fraction of angular corners found, over the 28 instances with known corners, its mean rank was 3.46, behind MaOEA-CS (2.84) and AR-MOEA (3.45). Its clearest advantage was on inverted fronts: on IDTLZ1 with 5 and 10 objectives it found all corners in nearly every run, while NSGA-III, RVEA, MOEA/D and A-NSGA-III found at most 20% of them. Its clearest failure was DTLZ9, on which it did not converge. The scripts of the study are in the `benchmarks/` folder of the repository and reproduce it with PlatEMO and MATLAB. <!-- TODO: link the raw results (Zenodo) once they are archived. -->

A companion research article that reports the algorithmic contribution and the full experimental results is in preparation. <!-- TODO: update the status of the companion article. --> This paper describes the software only.

# AI usage disclosure

Generative AI was used in the development of this software. Claude (Anthropic), through the Claude application, with Claude models that include Claude Sonnet 5.5 and Claude Opus 5.5, was used for:

- **Code:** writing and refactoring the implementation of the algorithm from the authors' specification; reimplementing MaOEA-CS from its paper for the comparison; writing the benchmark and analysis scripts, the MoeaBench integration, the test suite and the continuous integration configuration; and translating the code and identifiers from Portuguese to English.
- **Documentation:** drafting and copy-editing the README, the description of the algorithm and the comments in the code.

The algorithm, its design decisions, the corner definition and the experimental protocol are the authors' own. The authors reviewed, edited and validated all AI-assisted output. In particular, they checked that the translated implementation produces results identical to the original one for fixed seeds, and validated the MaOEA-CS reimplementation against the results reported in its paper.

# Acknowledgements

This work was supported by the São Paulo Research Foundation (FAPESP), grant 2025/13944-4. The funder had no role in the design of the software or in the preparation of this paper.

# References
