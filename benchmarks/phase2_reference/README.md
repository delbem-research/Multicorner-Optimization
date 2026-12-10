# Experimental phase 2: reference directions spanned by the corners

`multicorner.run(..., phase2="reference")` replaces the angular k-NN truncation of phase 2 by
NSGA-III niching on reference directions spread over the region spanned by the corners found
(the non-dominated points among the permanent anchors and the best point of each table),
regenerated every `axis_interval` of the budget. The default, `phase2="angular"`, is unchanged.

Quick comparison (3 objectives, N = 91, 500 generations, 15 seeds, medians; IGD+ and HV in
objectives normalized by the reference front; p from the two-sided Mann-Whitney test):

| Problem | IGD+ angular | IGD+ reference | p | HV angular | HV reference | p |
| --- | --- | --- | --- | --- | --- | --- |
| DTLZ2 | 0.0261 | 0.0274 | 0.77 | 0.7357 | 0.7276 | 0.77 |
| IDTLZ1 | 0.0312 | 0.0561 | <0.001 | 0.2901 | 0.2519 | <0.001 |
| MaF2 | 0.0306 | 0.0411 | <0.001 | 0.6866 | 0.6676 | <0.001 |
| DTLZ8 | 0.0360 | 0.0494 | 0.005 | 0.9149 | 0.8855 | <0.001 |

The reference variant is worse on the irregular fronts and ties on DTLZ2. The niching itself
works: with fixed NSGA-III directions (unit simplex), the same phase 2 reaches IGD+ 0.0232 on
DTLZ2 (pymoo's NSGA-III: 0.0223). The weak link is the corner set: when it misses a corner or
contains a non-corner point (on IDTLZ1, seed 1, one permanent anchor sits at (0.85, 0.46, 0.68)
in normalized objectives and the vertex (1, 1, 0) is missing), the directions cover only part
of the front. Two other corner sets were tried and were worse: the permanent anchors only, and
adding the angular corners detected on the current front.

Run with `python compare.py 15 2` (15 seeds, 2 processes) and then `python analyze.py`.
IDTLZ1 and MaF2 are reimplemented in `compare.py` from PlatEMO's definitions; their reference
fronts are the analytical ones (MaF2: the image of the distance variables at 0.5).
