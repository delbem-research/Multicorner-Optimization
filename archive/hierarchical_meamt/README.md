# Archive: hierarchical MEAMT (earlier prototype)

This folder keeps an earlier research prototype for reference. It is **not part of the
`multicorner` package**, is not tested, and is not maintained.

`meamt_hierarquico.py` implements a hierarchical variant of MEAMT (Multi-objective
Evolutionary Algorithm with Many Tables), in which each table optimizes a subset of the
objectives and tables are introduced level by level (first the single-objective
tables, then the two-objective ones, and so on). The file also contains variants in
which each level is frozen after its stage, and a hybrid variant that unfreezes all
levels at the end. Selection uses masked non-dominated sorting (NSGA-II with the
inactive objectives set to zero), and table sizes are allocated by the derivative of
each table's score over a sliding window.

This prototype motivated the corner-first approach of Corner Tables, but it defines
corners through subsets of objectives, which coincides with the angular definition used
by Corner Tables only on symmetric fronts.

Requirements: `numpy` and `deap`. Comments and identifiers are in Portuguese.
