# Diagnostics of phase 1 and of the transition

`diagnose.py` runs Corner Tables (3 objectives, N = 91, 500 generations) and measures the
permanent anchors at the end of phase 1 and after the transition, against the reference
corners (normalized objectives; a corner counts as found within 0.02):

- **recall**: fraction of the reference corners with an anchor within 0.02;
- **precision**: fraction of the anchors within 0.02 of a reference corner;
- **distinct**: anchors left after merging those closer than 0.02.

Configurations compared (`CONFIGS` in `diagnose.py`):

- **published**: `transition="discard"`, `duplicate_angle=None`;
- **replace**: `transition="replace"` (a dominated anchor is replaced by the non-dominated
  point that dominates it with the lowest score along its direction);
- **no duplicates**: `duplicate_angle=5` (a table that converges within 5 degrees of an
  existing anchor is released without fixing a new one; its point replaces the anchor if it is
  better along the anchor's direction);
- **no dup. + replace**: both;
- **adaptive p=3 / p=6**: both, plus `phase1_patience=3` or `6`: phase 1 ends as soon as 3 (or
  6) tables in a row converge to corners that already have an anchor (at most 70% of the
  budget, as before).

Run with `python diagnose.py 15 2` (15 seeds, 2 processes); a third argument selects
configurations, e.g. `published,replace`. DTLZ1, IDTLZ1 and MaF2 are
reimplemented in `problems_extra.py` from PlatEMO's definitions.

## Results (medians over 15 seeds)

Permanent anchors at the end of phase 1 ("phase 1") and after the transition ("after"):

| Problem | Configuration | Stage | Anchors | Distinct | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| DTLZ1 | published | phase 1 | 9 | 6 | 0.67 | 0.56 |
| DTLZ1 | published | after | 7 | 5 | 0.67 | 0.50 |
| DTLZ1 | replace | after | 8 | 6 | 0.67 | 0.58 |
| DTLZ1 | no duplicates | phase 1 | 4 | 4 | 0.67 | 0.50 |
| DTLZ1 | no duplicates | after | 3 | 3 | 0.33 | 0.50 |
| DTLZ1 | no dup. + replace | after | 4 | 4 | 0.67 | 0.67 |
| DTLZ2 | published | phase 1 | 19 | 4 | 1.00 | 0.92 |
| DTLZ2 | published | after | 5 | 4 | 0.67 | 0.67 |
| DTLZ2 | replace | after | 6 | 4 | 1.00 | 0.75 |
| DTLZ2 | no duplicates | phase 1 | 4 | 4 | 1.00 | 0.75 |
| DTLZ2 | no duplicates | after | 2 | 2 | 0.33 | 0.50 |
| DTLZ2 | no dup. + replace | after | 4 | 4 | 1.00 | 0.75 |
| IDTLZ1 | published | phase 1 | 7 | 5 | 0.67 | 0.57 |
| IDTLZ1 | published | after | 4 | 3 | 0.33 | 0.50 |
| IDTLZ1 | replace | after | 5 | 4 | 1.00 | 0.71 |
| IDTLZ1 | no duplicates | phase 1 | 4 | 4 | 0.67 | 0.50 |
| IDTLZ1 | no duplicates | after | 2 | 2 | 0.33 | 0.33 |
| IDTLZ1 | no dup. + replace | after | 4 | 4 | 1.00 | 0.60 |
| MaF2 | published | phase 1 | 13 | 5 | 1.00 | 0.92 |
| MaF2 | published | after | 8 | 4 | 1.00 | 0.88 |
| MaF2 | replace | after | 8 | 5 | 1.00 | 0.88 |
| MaF2 | no duplicates | phase 1 | 5 | 4 | 1.00 | 0.88 |
| MaF2 | no duplicates | after | 4 | 3 | 0.75 | 0.80 |
| MaF2 | no dup. + replace | after | 5 | 4 | 1.00 | 0.86 |
| DTLZ8 | published | phase 1 | 5 | 4 | 0.00 | 0.00 |
| DTLZ8 | no duplicates | phase 1 | 3 | 3 | 0.00 | 0.00 |
| DTLZ8 | any | after | 3-5 | 3-4 | 0.00 | 0.00 |

Final population: no configuration differs significantly from the published one on IGD+
(all p > 0.05). The closest are DTLZ2 with "no dup. + replace" (IGD+ 0.0256 vs 0.0261,
p = 0.056) and MaF2 with "no dup. + replace" (HV 0.6850 vs 0.6866, p = 0.042, worse; one
test among forty, without correction for multiple comparisons).

## Reading

- **The replacing transition keeps the corners that "discard" loses** (recall after the
  transition: IDTLZ1 0.33 -> 1.00, DTLZ2 0.67 -> 1.00), but the final population does not
  change: phase 2 keeps those corners anyway on these problems.
- **Not fixing duplicates removes most anchors** (DTLZ2 19 -> 4, MaF2 13 -> 5, DTLZ1 9 -> 4)
  without losing corners at the end of phase 1. **But it needs the replacing transition**:
  with "discard", each corner has a single anchor, so when that anchor is dominated the corner
  is lost (recall after the transition on DTLZ2 drops to 0.33). The duplicates were working as
  backups. With "replace", recall after the transition is as good as or better than the
  published configuration everywhere.
- **Neither change alters the final results**, because phase 1 still lasts 70% of the budget:
  the evaluations saved by not fixing duplicates are not given to anything else. An adaptive
  end of phase 1 (for example, when released tables only find corners that already exist)
  would turn this into budget for phase 2.
- **Open problems of phase 1**: anchors that stop short of the corner (DTLZ8 recall 0 at 0.05;
  an anchor at (0.03, 0.03, 0.91) for the corner (0, 0, 1)); one DTLZ1 corner never found;
  spurious anchors far from any corner (precision 0.5-0.6 on DTLZ1 and IDTLZ1).

## Adaptive end of phase 1

Final population (medians over 15 seeds; p against the published configuration; "phase 1" is
the fraction of the budget used by phase 1):

| Problem | Configuration | IGD+ | p | HV | p | Phase 1 |
| --- | --- | --- | --- | --- | --- | --- |
| DTLZ1 | published | 0.0327 | | 1.1092 | | 0.70 |
| DTLZ1 | adaptive p=3 | 0.0347 | 0.125 | 1.1074 | 0.147 | 0.65 |
| DTLZ1 | adaptive p=6 | 0.0328 | 0.967 | 1.1107 | 0.590 | 0.70 |
| DTLZ2 | published | 0.0261 | | 0.7357 | | 0.70 |
| DTLZ2 | adaptive p=3 | 0.0259 | 0.772 | 0.7365 | 0.868 | 0.35 |
| DTLZ2 | adaptive p=6 | 0.0259 | 0.507 | 0.7365 | 0.590 | 0.39 |
| IDTLZ1 | published | 0.0312 | | 0.2901 | | 0.70 |
| IDTLZ1 | adaptive p=3 | 0.0309 | 0.820 | 0.2902 | 0.983 | 0.70 |
| MaF2 | published | 0.0306 | | 0.6866 | | 0.70 |
| MaF2 | adaptive p=3 | 0.0306 | 0.934 | 0.6859 | 0.300 | 0.59 |
| MaF2 | adaptive p=6 | 0.0305 | 0.803 | 0.6857 | 0.081 | 0.70 |
| DTLZ8 | published | 0.0360 | | 0.9149 | | 0.70 |
| DTLZ8 | adaptive p=3 | 0.0360 | 0.663 | 0.9155 | 0.604 | 0.70 |

- **The stopping rule works where the corners are found cleanly**: on DTLZ2, phase 1 ends at
  35-39% of the budget instead of 70%, so phase 2 gets about twice the evaluations.
- **It does not trigger on IDTLZ1 and DTLZ8**: there, converged tables keep fixing anchors away
  from the known ones (the spurious anchors above), which resets the count.
- **Doubling the budget of phase 2 does not improve DTLZ2** (IGD+ 0.0259 vs 0.0261; NSGA-III
  reaches about 0.0225). The loss on regular fronts is therefore not a matter of how much budget
  phase 2 gets, but of how it distributes the population: with fixed NSGA-III reference
  directions, the same phase 2 reaches 0.0232 (see `../phase2_reference`, on its own branch).
