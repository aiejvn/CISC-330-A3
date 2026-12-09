# CISC/CMPE 330 Assignment 3: MRI-guided Robotic Focal Laser Ablation of Prostate Cancer

Code for Task 1 (MRI-to-robot transform), Task 2 (workspace), Task 3 (forward and inverse
kinematics), Task 4 (maximum targeting error), Task 5 (needle calibration), Task 6 (marker localization),
Task 7 (targeting error simulation) and Task 8 (targeting phantom test).

## Running the code

Needs Python 3 with numpy and matplotlib (`python3 -m pip install numpy matplotlib`).
Run everything from inside this folder:

```
bash run_tests.sh                             # all tests and the Task 1 to 6 figures
```

or one script at a time:

```
python3 -B tests/test_utilities.py
python3 -B tests/test_task1_registration.py
python3 -B tests/test_task2_workspace.py
python3 -B tests/test_task3_kinematics.py
python3 -B tests/test_task4_max_error.py
python3 -B tests/test_task5_needle_calibration.py
python3 -B tests/test_task6_marker_localization.py
python3 -B run_task1_transform.py
python3 -B run_task2_workspace.py
python3 -B run_task3_kinematics.py
python3 -B run_task4_max_error.py
python3 -B run_task5_needle_calibration.py
python3 -B run_task6_marker_localization.py
python3 -B -m tests.run_task7_error_sim          # Task 7, about a minute (10,000 trials per noise level)
python3 -B -m tests.run_task8_phantom
```

The Task 7 and 8 scripts are in `tests/` and are run as modules (`-m`, no `.py`) so that they find
the code folder; `run_tests.sh` does not run them.

On Windows, use `python` instead of `python3` and run the scripts one at a time. `-B` stops
Python from creating `__pycache__` folders.

Each test prints its checks and ends with `ALL CHECKS PASSED` or `SOME CHECKS FAILED`. All
printouts and figures are saved in `outputs/`.

## Files

| File | Contents |
|---|---|
| `config.py` | shared constants: markers, needle angle, probe, rectal wall, prostate, ablation and lesion sizes, needle spin and bend, calibration depths, marker localization settings and test cases, random seed |
| `geometry.py` | vectors, rotations and 4x4 transformations |
| `frames.py` | the marker frame F_mar built from M1, M2, M3 |
| `registration.py` | Task 1: `mri_to_robot_transform` |
| `workspace.py` | Task 2: `joint_ranges` and `range_end_points` |
| `kinematics.py` | Task 3: `forward_kinematics`, `inverse_kinematics`, `end_effector_pose` |
| `max_targeting_error.py` | Task 4: `max_targeting_error_mm` |
| `needle_calibration.py` | Task 5: `calibrate_needle` (solves p_k . m = t_k for the central direction m; any lateral bend) |
| `marker_localization.py` | Task 6: `localize_markers` (`detect_peaks`, starting triangles, Gauss-Newton rigid profile fit) and `overlapping_markers` |
| `plot_style.py` | colors and settings shared by all figures |
| `run_task1_transform.py` to `run_task6_marker_localization.py` | make the figures of Tasks 1 to 6 (Task 2 also saves its table of ranges) |
| `tests/checks.py` | the PASS/FAIL helper used by all tests |
| `tests/needle_simulation.py` | the assignment's needle (0.001 depth^2 bend, one turn per 5 mm) for the Task 5 test and figure |
| `tests/test_utilities.py` | tests of `geometry.py` and `frames.py` |
| `tests/test_task1_registration.py` to `tests/test_task6_marker_localization.py` | tests of Tasks 1 to 6, with the cases worked out on paper |
| `tests/run_task7_error_sim.py` | Task 7: Monte Carlo of marker localization error against targeting error at the best and worst prostate points, and maxMLE |
| `tests/run_task8_phantom.py` | Task 8: joint settings and predicted markers for the phantom lesions T1 to T3, and the 3-D figure |
| `run_tests.sh` | runs all tests and figures |

## Conventions

- Lengths are in mm and angles in degrees.
- Marker localization cases follow the CSV file names. The handout numbers Cases 3 and 4 the other way:
  handout Case 3 (X30 Z15) is `Case-4-rx30_rz15.csv`, and handout Case 4 (X30 Y30) is `Case-3-rx30_ry30.csv`.
  Each file's peaks match its file name's rotations.
- Frames: `mri` is the scanner frame F_MRI, `rob` the robot frame F_rob (origin Ctr, z along the
  probe into the patient, y up), `mar` the marker frame, and `ee` the end effector frame, which
  equals F_rob at home and moves with the end effector.
- `F_a_from_b` is the 4x4 transformation from frame b to frame a, so `p_rob = F_rob_from_mri p_mri`.
  Points get the whole transformation, directions only its rotation.
- Markers are always in the order M1, M2, M3, as the rows of a (3, 3) array.
- Joints are in the order translation t, rotation theta, insertion d. t moves along +z, theta
  turns about z by the right-hand rule (+90 deg turns the needle from -y to +x), and d is
  measured along the needle from Ctr. At home all three are zero.

## Using Tasks 1 and 3 in Tasks 5 to 8

```python
import config
from registration import mri_to_robot_transform
from kinematics import forward_kinematics, inverse_kinematics, end_effector_pose
from geometry import apply_transform

F_rob_from_mri = mri_to_robot_transform(M1_mri_mm, M2_mri_mm, M3_mri_mm)
p_rob_mm = apply_transform(F_rob_from_mri, p_mri_mm)                 # target from MRI to the robot
t_mm, theta_deg, d_mm = inverse_kinematics(p_rob_mm)                 # joint settings for the target
tip_rob_mm = forward_kinematics(t_mm, theta_deg, d_mm)                # needle tip for joint settings
markers_rob_mm = apply_transform(end_effector_pose(t_mm, theta_deg), config.MARKERS_ROB_mm)   # moved markers
```

`forward_kinematics` and `inverse_kinematics` take `needle_angle_deg` as an optional last
argument (45 deg by default). `inverse_kinematics` also accepts many targets at once as an (N, 3) array.

## Outputs

`outputs/` holds the test printouts (`test_*.txt`), the Task 2 ranges (`task2_workspace.txt`)
and the figures (`task1_frames.png`, `task2_workspace.png`, `task3_test_needles.png`,
`task4_max_error.png`, `task5_needle_calibration.png`, `task6_marker_localization.png`,
`task7_error_sim.png`, `task8_phantom_3d.png`).

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
