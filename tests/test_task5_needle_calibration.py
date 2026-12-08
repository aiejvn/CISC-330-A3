"""
Task 5 test: needle calibration from simulated M4 observations (noise-free).

Each case simulates the assignment's needle (tests/needle_simulation.py) at depths 4, 8, 12 mm:
p = t m + b, with a lateral bend of 0.001 t^2 that turns 360 deg per 5 mm. It checks that calibrate_needle recovers the central
angle, the deflections, and deflection = 0.001 depth^2. The cases are:
  1. the assignment: robot at home in the scanner (F_rob = F_MRI), 45 deg needle;
  2. a 30 deg needle, to show the method does not assume 45 deg;
  3. the robot tilted +30 deg about the scanner's x axis, to show M1-M3 bring M4 into F_rob.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from geometry import rotation_x
from needle_calibration import calibrate_needle
from needle_simulation import simulate_observations

TOL = 1e-9
DEPTHS_mm = config.CALIBRATION_DEPTHS_mm

TEST_CASES = [
    {"name": "Case 1: the assignment, robot at home, F_rob = F_MRI, 45 deg needle",
     "on_paper": "m = (0, -sin 45, cos 45) = (0, -0.707107, 0.707107); deflections 0.001 t^2 = 0.016, 0.064, 0.144 mm.",
     "needle_angle_deg": 45.0, "F_mri_from_rob": np.eye(4),
     "m": [0.0, -np.sqrt(0.5), np.sqrt(0.5)]},
    {"name": "Case 2: a 30 deg needle, robot at home",
     "on_paper": "m = (0, -sin 30, cos 30) = (0, -0.5, 0.866025); same deflections, since the bend does not depend on the angle.",
     "needle_angle_deg": 30.0, "F_mri_from_rob": np.eye(4),
     "m": [0.0, -0.5, np.sqrt(3) / 2]},
    {"name": "Case 3: 45 deg needle, robot tilted +30 deg about the scanner's x axis",
     "on_paper": "M1-M3 give F_rob<-MRI, so the tips are measured in F_rob and m is the same as in Case 1.",
     "needle_angle_deg": 45.0, "F_mri_from_rob": rotation_x(30.0),
     "m": [0.0, -np.sqrt(0.5), np.sqrt(0.5)]},
]

checks = CheckList("Task 5 test: needle calibration from the tip marker M4")
checks.write(f"Depths {DEPTHS_mm} mm, spin {config.NEEDLE_SPIN_PITCH_mm} mm per turn, "
             f"bend {config.DEFLECTION_COEFF_per_mm} * depth^2, no noise.")
true_deflections_mm = config.DEFLECTION_COEFF_per_mm * DEPTHS_mm ** 2
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    checks.write("  on paper: " + case["on_paper"])
    markers_mri_mm, m4_mri_mm = simulate_observations(DEPTHS_mm, case["F_mri_from_rob"],
                                                      needle_angle_deg=case["needle_angle_deg"])
    m, angle_deg, deflections_mm, k, power = calibrate_needle(DEPTHS_mm, markers_mri_mm, m4_mri_mm)
    checks.check("central direction m", case["m"], m, TOL)
    checks.check("|m| (not imposed)", 1.0, np.linalg.norm(m), TOL)
    checks.check("angle between m and robot z", case["needle_angle_deg"], angle_deg, TOL, "deg")
    checks.check("deflections", true_deflections_mm, deflections_mm, TOL, "mm")
    checks.check("fitted k in k * depth^power", config.DEFLECTION_COEFF_per_mm, k, TOL)
    checks.check("fitted power", 2.0, power, TOL)

checks.finish("test_task5_needle_calibration")
