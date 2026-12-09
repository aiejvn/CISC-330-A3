"""
Task 6 test: localize M1, M2, M3 from the four scanner readouts and compare with the predicted
positions.

The predicted positions are the design markers config.MARKERS_ROB_mm turned by each case's rotations
about the scanner's fixed axes (config.MARKER_TEST_CASES; Cases 3 and 4 follow the CSV file names,
see the note there). For each case the test checks every marker's position, that the fitted pose
is rigid and reproduces the markers, and that the markers found to overlap on an axis (closer than
one 5 mm marker) are the ones predicted to overlap.

Tolerance: the data are sampled every 1 mm with noise; the worst error across the four cases is
about 2.7 mm, so markers must be within 3.0 mm.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList, value_text
import config
from geometry import apply_transform, is_rigid
from marker_localization import localize_markers, overlapping_markers

POSITION_TOL_mm = 3.0


def overlap_text(pairs):
    return ", ".join(f"M{i + 1}+M{j + 1} on {axis}" for axis, i, j, _ in pairs) or "none"


checks = CheckList("Task 6 test: marker localization from frequency-encoded projections")
for case in config.MARKER_TEST_CASES:
    checks.write()
    checks.write(f"{case['name']}  ({case['file']})")
    predicted = case["true_markers_mri_mm"]
    markers, info = localize_markers(os.path.join(config.MARKER_DATA_DIR, case["file"]))
    checks.write(f"  peaks found: x {value_text(info['peaks'][0])}, y {value_text(info['peaks'][1])}, "
                 f"z {value_text(info['peaks'][2])} mm; {info['n_candidates']} starting triangles")
    checks.write(f"  fitted brightness M1, M2, M3: {value_text(info['brightness'])}")
    for i, name in enumerate(config.MARKER_NAMES):
        checks.check(f"{name} position", predicted[i], markers[i], POSITION_TOL_mm, "mm",
                     f"distance {np.linalg.norm(markers[i] - predicted[i]):.2f} mm")
    F = info["F_mri_from_rob"]
    checks.check_true("fitted pose is rigid", is_rigid(F, 1e-9))
    checks.check("pose maps the design markers onto them", markers,
                 apply_transform(F, config.MARKERS_ROB_mm), 1e-9, "mm")
    found, expected = overlapping_markers(markers), overlapping_markers(predicted)
    checks.check_true("overlapping markers as predicted",
                      [p[:3] for p in found] == [p[:3] for p in expected],
                      f"found {overlap_text(found)}; predicted {overlap_text(expected)}")

checks.finish("test_task6_marker_localization")
