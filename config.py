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

# ---- Marker localization test data (Task 6) ---------------------------------------------------
# Each case places the whole robot in the scanner, starting from F_rob = F_MRI, by rotations about
# the scanner's fixed axes in the order listed (x first): p_MRI = R_last ... R_first p_rob.
# NOTE - Cases 3 and 4 are numbered differently in the handout and in the data:
#   handout Case 3 "Home Rotation X30 Z15" = data Case-4-rx30_rz15.csv = config Case 4
#   handout Case 4 "Home Rotation X30 Y30" = data Case-3-rx30_ry30.csv = config Case 3
# The config follows the CSV file names, because the peaks in each file match its file name's rotations.
MARKER_DIAMETER_mm = 5.0                            # Gd caplets; closer than this on an axis, their peaks merge
PEAK_MIN_MAD = 6.0                                  # peak threshold, in MADs above the smoothed background
TRIANGLE_TOL_mm = 3.0                               # rms distance error allowed for a starting triangle
MARKER_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Marker-Localization-Test-Data")
MARKER_TEST_CASES = [
    {"name": "Case 1: ideal home", "file": "Case-1-ideal_home.csv", "rotations_deg": []},
    {"name": "Case 2: Rx30", "file": "Case-2-rx30.csv", "rotations_deg": [("x", 30.0)]},
    {"name": "Case 3: Rx30 then Ry30", "file": "Case-3-rx30_ry30.csv", "rotations_deg": [("x", 30.0), ("y", 30.0)]},
    {"name": "Case 4: Rx30 then Rz15", "file": "Case-4-rx30_rz15.csv", "rotations_deg": [("x", 30.0), ("z", 15.0)]},
]


def _true_markers_mri_mm(rotations_deg):
    """M1, M2, M3 (3, 3) in F_MRI after the case's rotations about the scanner's fixed axes."""
    from geometry import rotation_x, rotation_y, rotation_z, apply_transform
    rotation = {"x": rotation_x, "y": rotation_y, "z": rotation_z}
    F_mri_from_rob = np.eye(4)
    for axis, angle_deg in rotations_deg:
        F_mri_from_rob = rotation[axis](angle_deg) @ F_mri_from_rob     # a fixed-axis rotation acts from the left
    return apply_transform(F_mri_from_rob, MARKERS_ROB_mm)


for _case in MARKER_TEST_CASES:
    _case["true_markers_mri_mm"] = _true_markers_mri_mm(_case["rotations_deg"])

RANDOM_SEED = 330                                 # for all random sampling in the tests

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
