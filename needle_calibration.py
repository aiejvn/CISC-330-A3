"""
needle_calibration.py - Task 5: the needle's central trajectory angle and its lateral deflection
as a function of insertion depth, from the tip marker M4.

Motion sequence: the robot stays at home (t = 0, theta = 0) and the needle is inserted to the
depths config.CALIBRATION_DEPTHS_mm. At each depth the scanner localizes M1, M2, M3 and M4.

Model. With Ctr as the origin of F_rob, the tip at insertion depth t is
    p = t m + b,
where m is the unit direction of the needle's central trajectory and b is the bend. The bend is
lateral (b . m = 0), 0.001 t^2 long, and turns with the needle's spin (360 deg per 5.0 mm), so
the tip follows a widening helix around the line Ctr + t m.

Method. Dotting p = t m + b with m removes the bend, because m . m = 1 and b . m = 0:
    p_k . m = t_k        at every depth t_k.
That is one linear equation per depth in the three unknowns of m, so three depths at different
spin phases give m. Then
    angle  = angle between m and the robot's z axis,
    b_k    = p_k - t_k m,   deflection_k = |b_k|,
and a straight-line fit of log(deflection) against log(t) gives deflection = k t^power.
The M4 positions are moved from F_MRI to F_rob with Task 1's mri_to_robot_transform, so the
robot does not need to be aligned with the scanner.

Limits: the method assumes the bend is purely lateral, and the simulation is noise-free. Because
p . m changes only as cos(tilt) when m tilts, the angle is very sensitive to marker noise. A
needle with no bend makes all p_k parallel; lstsq then returns the shortest m, which is still the
needle direction, but the power-law fit has no deflection to fit.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import normalize, apply_transform, angle_between_deg
from kinematics import needle_direction_home
from registration import mri_to_robot_transform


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


def calibrate_needle(depths_mm, markers_mri_mm, m4_mri_mm):
    """
    Needle calibration from the observed markers.
    Returns (m, angle_deg, deflections_mm, k, power):
      m               the solved central direction (3,) in F_rob (|m| = 1 is a check, not imposed),
      angle_deg       the angle between m and the robot's z axis,
      deflections_mm  |p_k - t_k m| at each depth (N,),
      k, power        the fit deflection = k * depth^power.
    """
    depths_mm = np.asarray(depths_mm, dtype=float)
    F_rob_from_mri = mri_to_robot_transform(*markers_mri_mm)
    tips_rob_mm = apply_transform(F_rob_from_mri, m4_mri_mm)       # p_k, measured from Ctr
    m = np.linalg.lstsq(tips_rob_mm, depths_mm, rcond=None)[0]     # solve p_k . m = t_k
    angle_deg = angle_between_deg(m, [0.0, 0.0, 1.0])
    deflections_mm = np.linalg.norm(tips_rob_mm - depths_mm[:, None] * m, axis=1)
    power, log_k = np.polyfit(np.log(depths_mm), np.log(deflections_mm), 1)
    return m, angle_deg, deflections_mm, np.exp(log_k), power
