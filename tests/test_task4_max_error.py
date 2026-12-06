"""
Task 4 test: the maximum targeting error maxTRE that still ablates the whole lesion.

Three pairs of diameters worked out on paper (written below), and a lesion larger than the
ablation must raise an error. As a second method for the assignment's case, 20,000 points on the
lesion surface are placed with the lesion center TRE from the needle tip, in 50 random directions.
At TRE = maxTRE every lesion point must be inside the ablation sphere, and 0.1 mm farther some
must be outside it in every direction. Checking the surface is enough, because a sphere that holds
the lesion's surface holds the whole lesion.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from max_targeting_error import max_targeting_error_mm

TOL = 1e-12
N_LESION_POINTS, N_DIRECTIONS = 20_000, 50
STEP_PAST_MAX_mm = 0.1

TEST_CASES = [
    {"name": "Case 1: the assignment, ablation 12.0 mm and lesion 6.0 mm in diameter",
     "on_paper": "radii 6.0 and 3.0 mm, maxTRE = 6.0 - 3.0 = 3.0 mm.",
     "ablation_dia_mm": 12.0, "lesion_dia_mm": 6.0, "max_tre_mm": 3.0},
    {"name": "Case 2: lesion as large as the ablation, both 12.0 mm",
     "on_paper": "maxTRE = 6.0 - 6.0 = 0, so only a perfect hit ablates the whole lesion.",
     "ablation_dia_mm": 12.0, "lesion_dia_mm": 12.0, "max_tre_mm": 0.0},
    {"name": "Case 3: ablation 10.0 mm, lesion 4.0 mm",
     "on_paper": "maxTRE = 5.0 - 2.0 = 3.0 mm, the same margin as Case 1 because both diameters shrank by 2 mm.",
     "ablation_dia_mm": 10.0, "lesion_dia_mm": 4.0, "max_tre_mm": 3.0},
]

checks = CheckList("Task 4 test: maximum targeting error maxTRE")
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    checks.write("  on paper: " + case["on_paper"])
    checks.check("maxTRE", case["max_tre_mm"], max_targeting_error_mm(case["ablation_dia_mm"], case["lesion_dia_mm"]),
                 TOL, "mm")

checks.write()
checks.write("A lesion larger than the ablation, 14.0 mm in a 12.0 mm ablation")
try:
    max_targeting_error_mm(12.0, 14.0)
    raised = False
except ValueError:
    raised = True
checks.check_true("raises ValueError", raised, "it needs several overlapping ablations")

# ---- Second method: place sampled lesions around the needle tip -------------------------------
checks.write()
checks.write(f"Case 1 by sampling: {N_LESION_POINTS:,} lesion surface points, {N_DIRECTIONS} directions (seed {config.RANDOM_SEED})")
checks.write("  on paper: at TRE = 3.0 mm the farthest lesion point is 3.0 + 3.0 = 6.0 mm from the tip, on the ablation")
checks.write(f"            surface. At TRE = {3.0 + STEP_PAST_MAX_mm:.1f} mm it is {6.0 + STEP_PAST_MAX_mm:.1f} mm away, outside the ablation.")
rng = np.random.default_rng(config.RANDOM_SEED)
ablation_radius_mm, lesion_radius_mm = config.ABLATION_DIA_mm / 2, config.LESION_DIA_mm / 2
max_tre_mm = max_targeting_error_mm(config.ABLATION_DIA_mm, config.LESION_DIA_mm)
lesion_shape_mm = rng.normal(size=(N_LESION_POINTS, 3))
lesion_shape_mm *= lesion_radius_mm / np.linalg.norm(lesion_shape_mm, axis=1, keepdims=True)
directions = rng.normal(size=(N_DIRECTIONS, 3))
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
tip_mm = np.zeros(3)


def farthest_lesion_point_mm(tre_mm, direction):
    """Distance from the needle tip to the farthest sampled lesion point, lesion center at tip + tre * direction."""
    lesion_points_mm = tip_mm + tre_mm * direction + lesion_shape_mm
    return np.linalg.norm(lesion_points_mm - tip_mm, axis=1).max()


farthest_at_max_mm = np.array([farthest_lesion_point_mm(max_tre_mm, u) for u in directions])
farthest_past_max_mm = np.array([farthest_lesion_point_mm(max_tre_mm + STEP_PAST_MAX_mm, u) for u in directions])
checks.check_true("TRE = maxTRE: all lesion points inside",
                  np.all(farthest_at_max_mm <= ablation_radius_mm + 1e-9),
                  f"farthest lesion point {farthest_at_max_mm.max():.4f} mm from the tip")
checks.check("TRE = maxTRE: farthest lesion point", ablation_radius_mm, farthest_at_max_mm.max(), 1e-2, "mm",
             "reaches the ablation surface")
checks.check_true(f"TRE = maxTRE + {STEP_PAST_MAX_mm} mm: some points outside",
                  np.all(farthest_past_max_mm > ablation_radius_mm),
                  f"in all {N_DIRECTIONS} directions, farthest point at least {farthest_past_max_mm.min():.4f} mm")

checks.finish("test_task4_max_error")
