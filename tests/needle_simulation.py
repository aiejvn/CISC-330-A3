"""
needle_simulation.py - the simulated needle of the Task 5 test and figure.

The assignment's needle: with Ctr as the origin of F_rob, the tip at insertion depth t is
    p = t m + b,
where m is the unit direction of the needle's central trajectory and b is the bend. The bend is
lateral (b . m = 0), 0.001 t^2 long, and turns with the needle's spin (360 deg per 5.0 mm), so
the tip follows a widening helix around the line Ctr + t m. needle_calibration.py does not use
this model; it only assumes the bend is lateral.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import normalize, apply_transform
from kinematics import needle_direction_home


def lateral_axes(direction):
    """Two unit vectors perpendicular to `direction` and to each other, the axes the bend turns in."""
    direction = normalize(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(direction, helper))
    e2 = np.cross(direction, e1)
    return e1, e2


def simulate_tip_rob(depths_mm, needle_angle_deg=config.NEEDLE_ANGLE_deg,
                     deflection_coeff=config.DEFLECTION_COEFF_per_mm, spin_pitch_mm=config.NEEDLE_SPIN_PITCH_mm):
    """
    Simulated needle tips (N, 3) in F_rob at home: p = t m + b. The bend b has length
    deflection_coeff * t^2 and turns about m by 360 deg per spin_pitch_mm, starting along e1.
    """
    depths_mm = np.asarray(depths_mm, dtype=float)
    m = needle_direction_home(needle_angle_deg)
    e1, e2 = lateral_axes(m)
    phase = 2 * np.pi * depths_mm / spin_pitch_mm
    bend_mm = deflection_coeff * depths_mm ** 2
    bends = bend_mm[:, None] * (np.cos(phase)[:, None] * e1 + np.sin(phase)[:, None] * e2)
    return depths_mm[:, None] * m + bends


def simulate_observations(depths_mm, F_mri_from_rob=np.eye(4), **needle):
    """
    What the scanner reports: M1, M2, M3 (3, 3) and M4 at each depth (N, 3), all in F_MRI.
    F_mri_from_rob places the robot in the scanner (identity: F_rob = F_MRI). `needle` takes the
    keyword arguments of simulate_tip_rob.
    """
    markers_mri_mm = apply_transform(F_mri_from_rob, config.MARKERS_ROB_mm)
    m4_mri_mm = apply_transform(F_mri_from_rob, simulate_tip_rob(depths_mm, **needle))
    return markers_mri_mm, m4_mri_mm
