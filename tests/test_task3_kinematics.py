"""
Task 3 test: forward and inverse kinematics.

Three targets in the prostate worked out on paper (written below): one reached with pure
translation, one with pure rotation and one with both. Inverse kinematics must give the paper
settings, and forward kinematics of those settings must return the target. With fwd and inv for
forward and inverse kinematics, fwd(inv(p)) = p is then checked on 1,000 random targets in the
prostate, and inv(fwd(q)) = q on 1,000 random joint settings inside the Task 2 ranges. The markers'
positions after a move are checked as well.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import math
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList, value_text
import config
from kinematics import forward_kinematics, inverse_kinematics, end_effector_pose
from workspace import joint_ranges
from geometry import apply_transform, angle_between_deg

TOL = 1e-9
N_RANDOM = 1000
SQRT2 = math.sqrt(2)

TEST_CASES = [
    {"name": "Case A: pure translation (rotation 0)",
     "on_paper": ["Target p = (0,-55,75). x = 0 and y < 0, so the needle stays in the yz plane: theta = atan2(0, 55) = 0.",
                  "r = 55, d = r / sin 45 = 55 sqrt(2) = 77.782, t = z - r / tan 45 = 75 - 55 = 20.",
                  "Forward: (d sin45 sin0, -d sin45 cos0, t + d cos45) = (0, -55, 20 + 55) = (0,-55,75)."],
     "target_rob_mm": [0, -55, 75], "translation_mm": 20.0, "rotation_deg": 0.0, "insertion_mm": 55 * SQRT2},

    {"name": "Case B: pure rotation (translation 0)",
     "on_paper": ["Target p = (14,-48,50). r = sqrt(14^2 + 48^2) = 50 (a 7-24-25 triangle), theta = atan2(14, 48) = 16.260 deg.",
                  "d = 50 sqrt(2) = 70.711, t = 50 - 50 = 0.",
                  "Forward: d sin45 = 50, so (50 * 7/25, -50 * 24/25, 0 + 50) = (14,-48,50)."],
     "target_rob_mm": [14, -48, 50], "translation_mm": 0.0, "rotation_deg": math.degrees(math.atan2(7, 24)),
     "insertion_mm": 50 * SQRT2},

    {"name": "Case C: translation and rotation",
     "on_paper": ["Target p = (-14,-48,40). r = 50, theta = atan2(-14, 48) = -16.260 deg (turned toward -x).",
                  "d = 50 sqrt(2) = 70.711, t = 40 - 50 = -10.",
                  "Forward: (50 * (-7/25), -50 * 24/25, -10 + 50) = (-14,-48,40)."],
     "target_rob_mm": [-14, -48, 40], "translation_mm": -10.0, "rotation_deg": -math.degrees(math.atan2(7, 24)),
     "insertion_mm": 50 * SQRT2},
]

checks = CheckList("Task 3 test: forward and inverse kinematics")
translation_range_mm, rotation_range_deg, insertion_range_mm = joint_ranges(
    config.PROSTATE_CENTER_ROB_mm, config.PROSTATE_RADIUS_mm, config.NEEDLE_ANGLE_deg)

summary_rows = []
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    for line in case["on_paper"]:
        checks.write("  on paper: " + line)
    target_rob_mm = np.array(case["target_rob_mm"], dtype=float)

    translation_mm, rotation_deg, insertion_mm = inverse_kinematics(target_rob_mm)
    checks.check("inverse: translation t", case["translation_mm"], translation_mm, TOL, "mm")
    checks.check("inverse: rotation theta", case["rotation_deg"], rotation_deg, TOL, "deg")
    checks.check("inverse: insertion d", case["insertion_mm"], insertion_mm, TOL, "mm")

    tip_paper_mm = forward_kinematics(case["translation_mm"], case["rotation_deg"], case["insertion_mm"])
    checks.check("forward of the paper settings vs target", target_rob_mm, tip_paper_mm, TOL, "mm")
    tip_mm = forward_kinematics(translation_mm, rotation_deg, insertion_mm)
    round_trip_error_mm = np.linalg.norm(tip_mm - target_rob_mm)
    checks.check("|fwd(inv(p)) - p|, p = the target", 0.0, round_trip_error_mm, TOL, "mm")

    needle_start_mm = np.array([0.0, 0.0, translation_mm])        # Ctr after the translation
    checks.check("needle angle to the z axis", config.NEEDLE_ANGLE_deg,
                 angle_between_deg(tip_mm - needle_start_mm, [0, 0, 1]), TOL, "deg")
    inside_prostate = np.linalg.norm(target_rob_mm - config.PROSTATE_CENTER_ROB_mm) <= config.PROSTATE_RADIUS_mm
    inside_ranges = (translation_range_mm[0] <= translation_mm <= translation_range_mm[1]
                     and rotation_range_deg[0] <= rotation_deg <= rotation_range_deg[1]
                     and insertion_range_mm[0] <= insertion_mm <= insertion_range_mm[1])
    checks.check_true("target inside the prostate sphere", inside_prostate,
                      f"{np.linalg.norm(target_rob_mm - config.PROSTATE_CENTER_ROB_mm):.2f} mm from the center")
    checks.check_true("joint settings inside the Task 2 ranges", inside_ranges)
    summary_rows.append((case["name"].split(":")[0], target_rob_mm, translation_mm, rotation_deg, insertion_mm,
                         round_trip_error_mm))

# ---- Markers move with the end effector ---------------------------------------------------
checks.write()
checks.write("Markers after translating by t = 20 mm and rotating by theta = 90 deg")
checks.write("  on paper: Rz(90) turns (x, y, z) into (-y, x, z), then z grows by 20:")
checks.write("            M1 (0,-60,-100) -> (60,0,-80), M2 (0,0,-100) -> (0,0,-80), M3 (0,-10,-20) -> (10,0,0).")
markers_moved_mm = apply_transform(end_effector_pose(20.0, 90.0), config.MARKERS_ROB_mm)
checks.check("M1, M2, M3 after the move", [[60, 0, -80], [0, 0, -80], [10, 0, 0]], markers_moved_mm, TOL, "mm")

# ---- Round trips on random targets and random joint settings ------------------------------
rng = np.random.default_rng(config.RANDOM_SEED)
checks.write()
checks.write(f"Round trips, {N_RANDOM:,} random cases each (seed {config.RANDOM_SEED})")
directions = rng.normal(size=(N_RANDOM, 3))
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
radii_mm = config.PROSTATE_RADIUS_mm * rng.random(N_RANDOM) ** (1 / 3)      # uniform inside the sphere
targets_rob_mm = config.PROSTATE_CENTER_ROB_mm + radii_mm[:, None] * directions
joints = np.column_stack(inverse_kinematics(targets_rob_mm))
tips_mm = np.array([forward_kinematics(*joint_setting) for joint_setting in joints])
checks.check("targets in the prostate: max |fwd(inv(p)) - p|", 0.0,
             np.linalg.norm(tips_mm - targets_rob_mm, axis=1).max(), TOL, "mm")

joints_random = np.column_stack([rng.uniform(*translation_range_mm, N_RANDOM),
                                 rng.uniform(*rotation_range_deg, N_RANDOM),
                                 rng.uniform(*insertion_range_mm, N_RANDOM)])
tips_mm = np.array([forward_kinematics(*joint_setting) for joint_setting in joints_random])
joints_back = np.column_stack(inverse_kinematics(tips_mm))
checks.check("joints in the ranges: max |inv(fwd(q)) - q|", 0.0, np.abs(joints_back - joints_random).max(), TOL,
             "", "largest error over t (mm), theta (deg) and d (mm)")

try:
    inverse_kinematics([0.0, 0.0, 30.0])
    raised = False
except ValueError:
    raised = True
checks.check_true("target on the z axis raises ValueError", raised, "the rotation is not defined there")

checks.write()
checks.write("Summary: inverse kinematics of the three test targets")
checks.write(f"  {'case':<8s} {'target p_rob (mm)':<18s} {'t (mm)':<9s} {'theta (deg)':<12s} {'d (mm)':<9s} |fwd(inv(p)) - p| (mm)")
for name, target, t, theta, d, error in summary_rows:
    checks.write(f"  {name:<8s} {value_text(target):<18s} {value_text(t):<9s} {value_text(theta):<12s} "
                 f"{value_text(d):<9s} {error:.1e}")

checks.finish("test_task3_kinematics")
