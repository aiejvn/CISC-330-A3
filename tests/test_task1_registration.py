"""
Task 1 test: the transformation F_rob<-MRI from the MRI frame to the robot frame.

Each case places the robot in the scanner with a known motion, M_MRI = F_MRI<-rob M_rob, so the
expected answer is F_rob<-MRI = (F_MRI<-rob)^-1. The observed markers and every expected value are
worked out on paper (written below):
  Case 1, pure translation: the translation part alone, the rotation part must stay I.
  Case 2, pure rotation: the rotation part alone, the translation part must stay 0.
  Case 3, 90 deg about x, 90 deg about z, then a translation v: one 120 deg turn about
          (1,1,1)/sqrt(3), so no axis stays in place, and the translation part is -R^T v, not -v.
  Case 4, 30 deg about x (the "Home Rotation X30" pose): sines and cosines other than 0 and 1.
Each case also maps the prostate center (0, -55, 55) from MRI back to the robot.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import math
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList, value_text
import config
from registration import mri_to_robot_transform
from frames import frame_from_three_points
from geometry import translation, rotation_x, rotation_z, invert_rigid, apply_transform, is_rigid

TOL = 1e-9
SQRT3 = math.sqrt(3)
p_rob_mm = [0, -55, 55]     # test target: the prostate center in F_rob

TEST_CASES = [
    {"name": "Case 1: pure translation by v = (10, 20, 30)",
     "on_paper": ["Every point moves by v: M1 = (10,-40,-70), M2 = (10,20,-70), M3 = (10,10,10).",
                  "Marker frame in MRI: i, j, k as in F_rob, O = (0,-23.333,-73.333) + v = (10,-3.333,-43.333).",
                  "F_rob<-MRI = [I | -v], and p_MRI = p_rob + v = (10,-35,85)."],
     "F_mri_from_rob": translation([10, 20, 30]),
     "markers_mri_mm": [[10, -40, -70], [10, 20, -70], [10, 10, 10]],
     "O": [10, -10 / 3, -130 / 3], "i": [0, 1, 0], "j": [0, 0, 1], "k": [1, 0, 0],
     "F_rob_from_mri": [[1, 0, 0, -10], [0, 1, 0, -20], [0, 0, 1, -30], [0, 0, 0, 1]],
     "p_mri_mm": [10, -35, 85]},

    {"name": "Case 2: pure rotation, 90 deg about z: (x, y, z) -> (-y, x, z)",
     "on_paper": ["M1 = (60,0,-100), M2 = (0,0,-100), M3 = (10,0,-20).",
                  "Marker frame in MRI: i = (-1,0,0), j = (0,0,1), k = (0,1,0), O = (23.333,0,-73.333).",
                  "F_rob<-MRI = [Rz(90)^T | 0] = [Rz(-90) | 0], and p_MRI = (55,0,55)."],
     "F_mri_from_rob": rotation_z(90),
     "markers_mri_mm": [[60, 0, -100], [0, 0, -100], [10, 0, -20]],
     "O": [70 / 3, 0, -220 / 3], "i": [-1, 0, 0], "j": [0, 0, 1], "k": [0, 1, 0],
     "F_rob_from_mri": [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
     "p_mri_mm": [55, 0, 55]},

    {"name": "Case 3: 90 deg about x, then 90 deg about z, then translation by v = (10, 20, 30)",
     "on_paper": ["The two turns give (x, y, z) -> (z, x, y), so M1 = (-90,20,-30), M2 = (-90,20,30), M3 = (-10,20,20).",
                  "Marker frame in MRI: i = (0,0,1), j = (1,0,0), k = (0,1,0), O = (-63.333,20,6.667).",
                  "R = [[0,0,1],[1,0,0],[0,1,0]], F_rob<-MRI = [R^T | -R^T v] with -R^T v = (-20,-30,-10).",
                  "p_MRI = (55,0,-55) + v = (65,20,-25)."],
     "F_mri_from_rob": translation([10, 20, 30]) @ rotation_z(90) @ rotation_x(90),
     "markers_mri_mm": [[-90, 20, -30], [-90, 20, 30], [-10, 20, 20]],
     "O": [-190 / 3, 20, 20 / 3], "i": [0, 0, 1], "j": [1, 0, 0], "k": [0, 1, 0],
     "F_rob_from_mri": [[0, 1, 0, -20], [0, 0, 1, -30], [1, 0, 0, -10], [0, 0, 0, 1]],
     "p_mri_mm": [65, 20, -25]},

    {"name": "Case 4: 30 deg about x: (x, y, z) -> (x, y cos30 - z sin30, y sin30 + z cos30)",
     "on_paper": ["cos30 = sqrt(3)/2 = 0.866, sin30 = 1/2.",
                  "M1 = (0, 50 - 30 sqrt(3), -30 - 50 sqrt(3)) = (0,-1.962,-116.603), M2 = (0,50,-50 sqrt(3)) = (0,50,-86.603),",
                  "M3 = (0, 10 - 5 sqrt(3), -5 - 10 sqrt(3)) = (0,1.340,-22.321).",
                  "Marker frame in MRI: i = (0,0.866,0.5), j = (0,-0.5,0.866), k = (1,0,0), O = (0,16.459,-75.175).",
                  "F_rob<-MRI = [Rx(-30) | 0], and p_MRI = (0, -27.5 sqrt(3) - 27.5, 27.5 sqrt(3) - 27.5) = (0,-75.131,20.131)."],
     "F_mri_from_rob": rotation_x(30),
     "markers_mri_mm": [[0, 50 - 30 * SQRT3, -30 - 50 * SQRT3], [0, 50, -50 * SQRT3], [0, 10 - 5 * SQRT3, -5 - 10 * SQRT3]],
     "O": [0, (110 - 35 * SQRT3) / 3, (-35 - 110 * SQRT3) / 3],
     "i": [0, SQRT3 / 2, 0.5], "j": [0, -0.5, SQRT3 / 2], "k": [1, 0, 0],
     "F_rob_from_mri": [[1, 0, 0, 0], [0, SQRT3 / 2, 0.5, 0], [0, -0.5, SQRT3 / 2, 0], [0, 0, 0, 1]],
     "p_mri_mm": [0, -27.5 * SQRT3 - 27.5, 27.5 * SQRT3 - 27.5]},
]

checks = CheckList("Task 1 test: the MRI-to-robot transform F_rob<-MRI")

checks.write()
checks.write("Marker frame in F_rob, from the robot design (the same in every case)")
checks.write("  on paper: i = normalize(M2 - M1) = (0,1,0), i x (M3 - M1) = (0,1,0) x (0,50,80) = (80,0,0),")
checks.write("            so k = (1,0,0), j = k x i = (0,0,1), O = (0,-23.333,-73.333).")
F_rob_from_mar = frame_from_three_points(*config.MARKERS_ROB_mm)
checks.check("marker frame in F_rob: origin O", [0, -70 / 3, -220 / 3], F_rob_from_mar[:3, 3], TOL, "mm")
checks.check("marker frame in F_rob: i, j, k (columns)", [[0, 0, 1], [1, 0, 0], [0, 1, 0]], F_rob_from_mar[:3, :3], TOL)

summary_rows = []
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    for line in case["on_paper"]:
        checks.write("  on paper: " + line)
    M1_mri_mm, M2_mri_mm, M3_mri_mm = case["markers_mri_mm"]

    # The hand-worked markers must agree with the stated motion applied to the robot markers.
    checks.check("markers on paper vs F_MRI<-rob M_rob", case["markers_mri_mm"],
                 apply_transform(case["F_mri_from_rob"], config.MARKERS_ROB_mm), TOL, "mm")

    F_mri_from_mar = frame_from_three_points(M1_mri_mm, M2_mri_mm, M3_mri_mm)
    F_rob_from_mri = mri_to_robot_transform(M1_mri_mm, M2_mri_mm, M3_mri_mm)
    checks.check("marker frame in MRI: origin O", case["O"], F_mri_from_mar[:3, 3], TOL, "mm")
    checks.check("marker frame in MRI: i", case["i"], F_mri_from_mar[:3, 0], TOL)
    checks.check("marker frame in MRI: j", case["j"], F_mri_from_mar[:3, 1], TOL)
    checks.check("marker frame in MRI: k", case["k"], F_mri_from_mar[:3, 2], TOL)
    checks.check("F_rob<-MRI (4x4)", case["F_rob_from_mri"], F_rob_from_mri, TOL)
    checks.check("F_rob<-MRI vs (F_MRI<-rob)^-1", invert_rigid(case["F_mri_from_rob"]), F_rob_from_mri, TOL)
    checks.check_true("F_rob<-MRI is rigid", is_rigid(F_rob_from_mri))
    markers_back_mm = apply_transform(F_rob_from_mri, case["markers_mri_mm"])
    checks.check("M1, M2, M3 mapped back to F_rob (max error)", 0.0,
                 np.linalg.norm(markers_back_mm - config.MARKERS_ROB_mm, axis=1).max(), TOL, "mm")
    p_back_mm = apply_transform(F_rob_from_mri, case["p_mri_mm"])
    checks.check("target p_MRI mapped to p_rob", p_rob_mm, p_back_mm, TOL, "mm")
    summary_rows.append((case["name"].split(":")[0], F_rob_from_mri, case["p_mri_mm"], p_back_mm))

checks.write()
checks.write("Summary: F_rob<-MRI computed from the markers, and the target mapped back (expected p_rob = (0,-55,55))")
checks.write(f"  {'case':<8s} {'rotation part (rows)':<52s} {'translation (mm)':<18s} {'p_MRI (mm)':<26s} p_rob computed (mm)")
for name, F, p_mri_mm, p_back_mm in summary_rows:
    checks.write(f"  {name:<8s} {value_text(F[:3, :3]):<52s} {value_text(F[:3, 3]):<18s} "
                 f"{value_text(p_mri_mm):<26s} {value_text(p_back_mm)}")

checks.finish("test_task1_registration")
