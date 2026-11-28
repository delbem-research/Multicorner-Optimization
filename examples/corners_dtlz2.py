"""Corner search on the three-objective DTLZ2.

The front is the positive octant of the unit sphere, whose corners are the three
unit vectors. The script reports, for each corner, the closest final solution, and
lists the anchors of the peripheral tables.

Run with:  python examples/corners_dtlz2.py
"""
import numpy as np

import multicorner as mc
from multicorner import problems

evaluate, n_var = problems.dtlz2(n_obj=3)
X, F, CV, info = mc.run(evaluate, n_obj=3, n_var=n_var, N=92, n_gen=300, seed=1)

U = F / np.linalg.norm(F, axis=1, keepdims=True)
for i in range(3):
    angle = np.degrees(np.arccos(np.clip(U[:, i], -1, 1)))
    j = int(np.argmin(angle))
    print(f"corner e{i + 1}: closest solution {np.round(F[j], 3)} at {angle[j]:.2f} degrees")

print(f"\nAnchors of the {info['K']} peripheral tables:")
print(np.round(info["anchors_F"], 3))
print(f"Permanent anchors kept: {len(info['permanent_F'])} "
      f"(discarded at the transition: {info['discarded_permanent']})")
