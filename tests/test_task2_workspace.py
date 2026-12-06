"""
Task 2 test: the joint ranges needed to reach the whole prostate.

Three setups worked out on paper (written below): the assignment's setup, a smaller prostate,
and a 30 deg needle with the prostate farther along z. The ranges from workspace.py must match the
paper values. As a second method, the joint values of 300,000 points on and inside each sphere
must all fall inside the ranges, with their smallest and largest values reaching the range ends.
For the assignment's setup, the six points where the ranges end are also worked out on paper.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import math
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from workspace import joint_ranges, range_end_points
from kinematics import inverse_kinematics

TOL = 1e-9
SAMPLED_END_TOL = 0.05          # mm or deg: how close the sampled extremes must come to each range end
N_SURFACE, N_INSIDE = 200_000, 100_000
SQRT2, SQRT3 = math.sqrt(2), math.sqrt(3)
ASIN_30_55_deg = math.degrees(math.asin(30 / 55))     # 33.056
ASIN_20_45_deg = math.degrees(math.asin(20 / 45))     # 26.388

TEST_CASES = [
    {"name": "Case 1: the assignment's setup, R = 30 mm, alpha = 45 deg, center (0,-55,55)",
     "on_paper": ["D = Dia/2 + wall + R = 15 + 10 + 30 = 55 mm from the robot axis.",
                  "rotation: +- asin(30/55) = +- 33.056 deg.",
                  "insertion: (55 - 30)/sin45 = 25 sqrt(2) = 35.355 to (55 + 30)/sin45 = 85 sqrt(2) = 120.208 mm.",
                  "translation: t_c = 55 - 55/tan45 = 0, so 0 +- 30/sin45 = +- 42.426 mm (a range of 84.853 mm)."],
     "center_rob_mm": [0, -55, 55], "radius_mm": 30.0, "alpha_deg": 45.0,
     "translation_mm": (-30 * SQRT2, 30 * SQRT2), "rotation_deg": (-ASIN_30_55_deg, ASIN_30_55_deg),
     "insertion_mm": (25 * SQRT2, 85 * SQRT2)},

    {"name": "Case 2: a smaller prostate, R = 20 mm, alpha = 45 deg, center (0,-45,45)",
     "on_paper": ["D = 15 + 10 + 20 = 45 mm.",
                  "rotation: +- asin(20/45) = +- 26.388 deg.",
                  "insertion: 25 sqrt(2) = 35.355 to 65 sqrt(2) = 91.924 mm.",
                  "translation: t_c = 45 - 45 = 0, so +- 20 sqrt(2) = +- 28.284 mm."],
     "center_rob_mm": [0, -45, 45], "radius_mm": 20.0, "alpha_deg": 45.0,
     "translation_mm": (-20 * SQRT2, 20 * SQRT2), "rotation_deg": (-ASIN_20_45_deg, ASIN_20_45_deg),
     "insertion_mm": (25 * SQRT2, 65 * SQRT2)},

    {"name": "Case 3: alpha = 30 deg, R = 30 mm, center (0,-55,80)",
     "on_paper": ["D = 55 mm, sin30 = 1/2, tan30 = 1/sqrt(3).",
                  "rotation: +- asin(30/55) = +- 33.056 deg, the same as Case 1 (it does not depend on alpha).",
                  "insertion: 25/0.5 = 50 to 85/0.5 = 170 mm.",
                  "translation: t_c = 80 - 55 sqrt(3) = -15.263, so -15.263 +- 60 = -75.263 to 44.737 mm."],
     "center_rob_mm": [0, -55, 80], "radius_mm": 30.0, "alpha_deg": 30.0,
     "translation_mm": (80 - 55 * SQRT3 - 60, 80 - 55 * SQRT3 + 60), "rotation_deg": (-ASIN_30_55_deg, ASIN_30_55_deg),
     "insertion_mm": (50.0, 170.0)},
]

checks = CheckList("Task 2 test: joint ranges that reach the whole prostate")
rng = np.random.default_rng(config.RANDOM_SEED)
JOINTS = [("translation", "mm"), ("rotation", "deg"), ("insertion", "mm")]

summary_rows = []
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    for line in case["on_paper"]:
        checks.write("  on paper: " + line)
    center_mm, radius_mm, alpha_deg = np.array(case["center_rob_mm"], dtype=float), case["radius_mm"], case["alpha_deg"]
    ranges = joint_ranges(center_mm, radius_mm, alpha_deg)
    for (joint, unit), computed_range in zip(JOINTS, ranges):
        checks.check(f"{joint} range", case[f"{joint}_{unit}"], computed_range, TOL, unit)

    # Second method: inverse kinematics of many points on and inside the sphere.
    checks.write(f"  second method: inverse kinematics of {N_SURFACE:,} points on the sphere and {N_INSIDE:,} inside it")
    directions = rng.normal(size=(N_SURFACE + N_INSIDE, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii_mm = np.concatenate([np.full(N_SURFACE, radius_mm), radius_mm * rng.random(N_INSIDE) ** (1 / 3)])
    points_rob_mm = center_mm + radii_mm[:, None] * directions
    sampled_joints = inverse_kinematics(points_rob_mm, alpha_deg)
    for (joint, unit), computed_range, values in zip(JOINTS, ranges, sampled_joints):
        inside = values.min() >= computed_range[0] - TOL and values.max() <= computed_range[1] + TOL
        checks.check_true(f"sampled {joint} values all in the range", inside,
                          f"sampled {values.min():.3f} to {values.max():.3f} {unit}")
        checks.check(f"sampled {joint} extremes vs range ends", computed_range, (values.min(), values.max()),
                     SAMPLED_END_TOL, unit)
    summary_rows.append((case["name"].split(":")[0], ranges))

# ---- Where the ranges end, for the assignment's setup ---------------------------------------
checks.write()
checks.write("Case 1: the six points where the ranges end (all on the prostate surface, 30 mm from the center)")
checks.write("  on paper: translation ends where a needle line in the yz plane touches the sphere: (0,-55,55) +- (30/sqrt(2))(0,1,1),")
checks.write("            that is (0,-33.787,76.213) with t = 76.213 - 33.787 = 42.426 and (0,-76.213,33.787) with t = -42.426.")
checks.write("  on paper: rotation ends where the needle plane touches the sphere at z = 55, a distance sqrt(55^2 - 30^2) = 46.098")
checks.write("            from the axis: (+-46.098 * 30/55, -46.098^2/55, 55) = (+-25.144,-38.636,55), theta = +-33.056 deg.")
checks.write("  on paper: insertion ends at the nearest point (0,-25,55) and the farthest point (0,-85,55) from the axis.")
half_side_mm = 30 / SQRT2
tangent_mm = math.sqrt(55 ** 2 - 30 ** 2)
# (label, point on paper, joint index, end index (0 = min, 1 = max), joint value on paper)
END_POINTS = [
    ("translation min", [0, -55 - half_side_mm, 55 - half_side_mm], 0, 0, -30 * SQRT2),
    ("translation max", [0, -55 + half_side_mm, 55 + half_side_mm], 0, 1, 30 * SQRT2),
    ("rotation min", [-tangent_mm * 30 / 55, -tangent_mm ** 2 / 55, 55], 1, 0, -ASIN_30_55_deg),
    ("rotation max", [tangent_mm * 30 / 55, -tangent_mm ** 2 / 55, 55], 1, 1, ASIN_30_55_deg),
    ("insertion min", [0, -25, 55], 2, 0, 25 * SQRT2),
    ("insertion max", [0, -85, 55], 2, 1, 85 * SQRT2),
]
end_points = range_end_points(config.PROSTATE_CENTER_ROB_mm, config.PROSTATE_RADIUS_mm, config.NEEDLE_ANGLE_deg)
for label, point_mm, joint_index, end_index, predicted in END_POINTS:
    point_mm = np.array(point_mm)
    distance_mm = np.linalg.norm(point_mm - config.PROSTATE_CENTER_ROB_mm)
    unit = JOINTS[joint_index][1]
    checks.check(f"{label}: range_end_points", point_mm, end_points[joint_index][end_index], TOL, "mm",
                 f"{distance_mm:.6f} mm from the center")
    checks.check(f"{label}: inverse kinematics there", predicted,
                 inverse_kinematics(point_mm)[joint_index], TOL, unit)

checks.write()
checks.write("Summary: required range of each joint")
checks.write(f"  {'case':<8s} {'translation (mm)':<22s} {'rotation (deg)':<22s} insertion (mm)")
for name, ranges in summary_rows:
    checks.write(f"  {name:<8s} " + "   ".join(f"{low:8.3f} to {high:8.3f}" for low, high in ranges))

checks.finish("test_task2_workspace")
