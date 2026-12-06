"""
kinematics.py - Task 3: forward and inverse kinematics of the robot.

The three joints are all zero at home:
  t (translation_mm)    moves the end effector along +z,
  theta (rotation_deg)  turns it about z by the right-hand rule, so +90 deg turns the needle from -y to +x,
  d (insertion_mm)      is the distance from Ctr to the needle tip, measured along the needle.
At home the needle leaves Ctr along n_0 = (0, -sin(alpha), cos(alpha)).

Translation and rotation move the end effector frame F_ee, which equals F_rob at home. Both act on
the z axis, so their order does not matter:
    F_rob<-ee = T(0, 0, t) Rz(theta).
Forward kinematics:
    tip = F_rob<-ee (d n_0) = (d sin(alpha) sin(theta), -d sin(alpha) cos(theta), t + d cos(alpha)).
Inverse kinematics, with r = sqrt(x^2 + y^2) the target's distance from the z axis:
    theta = atan2(x, -y),   d = r / sin(alpha),   t = z - d cos(alpha).

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import translation, rotation_z, apply_transform


def needle_direction_home(needle_angle_deg=config.NEEDLE_ANGLE_deg):
    """n_0, the unit direction of the needle at home: (0, -sin(alpha), cos(alpha))."""
    alpha = np.radians(needle_angle_deg)
    return np.array([0.0, -np.sin(alpha), np.cos(alpha)])


def end_effector_pose(translation_mm, rotation_deg):
    """
    F_rob_from_ee (4, 4) after translating by t and rotating by theta. A point fixed on the end
    effector moves from its home position p to F_rob_from_ee p, for example the markers:
    apply_transform(end_effector_pose(t, theta), config.MARKERS_ROB_mm).
    """
    return translation([0.0, 0.0, translation_mm]) @ rotation_z(rotation_deg)


def forward_kinematics(translation_mm, rotation_deg, insertion_mm, needle_angle_deg=config.NEEDLE_ANGLE_deg):
    """Needle tip (3,) in F_rob, mm, for the given joint settings."""
    tip_ee_mm = insertion_mm * needle_direction_home(needle_angle_deg)
    return apply_transform(end_effector_pose(translation_mm, rotation_deg), tip_ee_mm)


def inverse_kinematics(p_rob_mm, needle_angle_deg=config.NEEDLE_ANGLE_deg):
    """
    Joint settings (translation_mm, rotation_deg, insertion_mm) that take the needle tip from home
    to the target p_rob_mm. Works on one target (3,) or many (N, 3), then each setting is an array.
    The rotation is between -180 and 180 deg. A target on the z axis has no unique rotation and
    raises ValueError.
    """
    x, y, z = np.moveaxis(np.asarray(p_rob_mm, dtype=float), -1, 0)
    r_mm = np.hypot(x, y)
    if np.any(r_mm < 1e-9):
        raise ValueError("A target on the robot's z axis has no unique rotation.")
    alpha = np.radians(needle_angle_deg)
    insertion_mm = r_mm / np.sin(alpha)
    rotation_deg = np.degrees(np.arctan2(x, -y))
    translation_mm = z - insertion_mm * np.cos(alpha)
    return translation_mm, rotation_deg, insertion_mm
