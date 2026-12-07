"""
config.py - shared constants for Tasks 1 to 4. Lengths in mm, angles in degrees.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import math
import os
import numpy as np

# ---- Robot end effector (the "Robot end-effector design" figure), in F_rob ----------------
MARKER_NAMES = ["M1", "M2", "M3"]
MARKERS_ROB_mm = np.array([[0.0, -60.0, -100.0],    # M1
                           [0.0, 0.0, -100.0],      # M2
                           [0.0, -10.0, -20.0]])    # M3
NEEDLE_ANGLE_deg = 45.0                             # alpha, between the needle and the robot's z axis
PROBE_DIA_mm = 30.0                                 # Dia, the diameter of the probe in the rectum

# ---- Workspace ----------------------------------------------------------------------------
RECTAL_WALL_mm = 10.0                               # rectum wall thickness
PROSTATE_RADIUS_mm = 30.0                           # R, the largest expected prostate
# The probe touches the rectal wall and the prostate sits right below the wall, so its center is
# D = Dia/2 + wall + R = 55 mm below the robot axis. Along z it sits where the home needle line
# passes through it.
PROSTATE_CENTER_DISTANCE_mm = PROBE_DIA_mm / 2 + RECTAL_WALL_mm + PROSTATE_RADIUS_mm
PROSTATE_CENTER_ROB_mm = np.array([0.0, -PROSTATE_CENTER_DISTANCE_mm,
                                   PROSTATE_CENTER_DISTANCE_mm / math.tan(math.radians(NEEDLE_ANGLE_deg))])

# ---- Ablation -------------------------------------------------------------------------------
ABLATION_DIA_mm = 12.0                              # sphere vaporized around the needle tip
LESION_DIA_mm = 6.0                                 # lesion to ablate with one needle placement

# ---- Needle calibration (Task 5) -------------------------------------------------------------
NEEDLE_SPIN_PITCH_mm = 5.0                          # the needle turns 360 deg per 5.0 mm of insertion
DEFLECTION_COEFF_per_mm = 0.001                     # simulated bend: deflection = 0.001 * depth^2 (mm)
CALIBRATION_DEPTHS_mm = np.array([4.0, 8.0, 12.0])  # insertion depths where M4 is observed

RANDOM_SEED = 330                                  # for all random sampling in the tests

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
