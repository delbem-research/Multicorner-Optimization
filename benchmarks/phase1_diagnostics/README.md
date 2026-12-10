# Diagnostics of phase 1 and of the transition

`diagnose.py` runs Corner Tables (3 objectives, N = 91, 500 generations) and measures the
permanent anchors at the end of phase 1 and after the transition, against the reference
corners (normalized objectives; a corner counts as found within 0.02):

- **recall**: fraction of the reference corners with an anchor within 0.02;
- **precision**: fraction of the anchors within 0.02 of a reference corner;
- **distinct**: anchors left after merging those closer than 0.02.

It also compares the two transitions, `transition="discard"` (the published behaviour) and
`transition="replace"` (a dominated anchor is replaced by the non-dominated point that
dominates it with the lowest score along its direction), on the final population.

Run with `python diagnose.py 15 2` (15 seeds, 2 processes). DTLZ1, IDTLZ1 and MaF2 are
reimplemented in `problems_extra.py` from PlatEMO's definitions.

## Results (medians over 15 seeds)

| Problem | Stage | Anchors | Distinct | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| DTLZ1 | end of phase 1 | 9 | 6 | 0.67 | 0.56 |
| DTLZ1 | after discard | 7 | 5 | 0.67 | 0.50 |
| DTLZ1 | after replace | 8 | 6 | 0.67 | 0.58 |
| DTLZ2 | end of phase 1 | 19 | 4 | 1.00 | 0.92 |
| DTLZ2 | after discard | 5 | 4 | 0.67 | 0.67 |
| DTLZ2 | after replace | 6 | 4 | 1.00 | 0.75 |
| IDTLZ1 | end of phase 1 | 7 | 5 | 0.67 | 0.57 |
| IDTLZ1 | after discard | 4 | 3 | 0.33 | 0.50 |
| IDTLZ1 | after replace | 5 | 4 | 1.00 | 0.71 |
| MaF2 | end of phase 1 | 13 | 5 | 1.00 | 0.92 |
| MaF2 | after discard | 8 | 4 | 1.00 | 0.88 |
| MaF2 | after replace | 8 | 5 | 1.00 | 0.88 |
| DTLZ8 | end of phase 1 | 5 | 4 | 0.00 | 0.00 |
| DTLZ8 | after discard | 5 | 4 | 0.00 | 0.00 |
| DTLZ8 | after replace | 5 | 4 | 0.00 | 0.00 |

Final population, discard vs replace: no significant difference in IGD+, HV or corners found
on any of the five problems (all p > 0.2).

## Reading

- **The transition fix works but does not change the final results.** With "replace", the
  anchors after the transition keep the corners that "discard" loses (recall on IDTLZ1 0.33 ->
  1.00, on DTLZ2 0.67 -> 1.00). On these problems phase 2 keeps those corners in the
  population anyway, so IGD+, HV and corners found do not change.
- **Duplicates.** On DTLZ2, 19 anchors are fixed for 4 distinct points (MaF2: 13 for 5).
  Released tables go back to corners already fixed.
- **Anchors that stop short of the corner.** On IDTLZ1 the recall is 0.67 at 0.02 but 1.00 at
  0.05; on DTLZ8 it is 0 at 0.05 and 0.33 at 0.1 (for example, an anchor at (0.03, 0.03, 0.91)
  for the corner (0, 0, 1)). The convergence test fixes the anchor before the table reaches the
  corner, mostly on the constrained and multimodal problems.
- **A corner never found.** On DTLZ1 one corner is missing even at 0.1: a convergence problem
  of the multimodal distance function.
- **Spurious anchors.** Precision below 1 (DTLZ1 0.56, IDTLZ1 0.57) means anchors fixed away
  from any corner, such as (0.25, 0.38, 0.26) on DTLZ8.
