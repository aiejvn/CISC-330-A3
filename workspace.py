"""
workspace.py - Task 2: the range each joint must cover so the needle tip can reach every point
of the prostate, a sphere of radius R whose center is D from the robot's z axis.

A point at distance r from the axis is reached with the rotation that turns the needle toward it,
the insertion d = r / sin(alpha) and the translation t = z - r / tan(alpha). Each range is the
spread of one of these values over the sphere:
  rotation:    the needle plane turns until it only touches the sphere, asin(R / D) on each side
               of the direction of the center.
  insertion:   r runs from D - R to D + R.
  translation: t is largest and smallest on the two needle lines that only touch the sphere. They
               lie R on either side of the center, which is R / sin(alpha) along z, so t runs over
               t_c +- R / sin(alpha), where t_c = z_c - D / tan(alpha) aims the needle at the center.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import math
import numpy as np


def joint_ranges(prostate_center_rob_mm, prostate_radius_mm, needle_angle_deg):
    """
    The smallest and largest value of each joint over the prostate sphere.
    Returns ((t_min, t_max) in mm, (theta_min, theta_max) in deg, (d_min, d_max) in mm), in the
    joint order translate, rotate, insert. The sphere must not reach the robot axis (D > R).
    """
    x_c, y_c, z_c = prostate_center_rob_mm
    R = prostate_radius_mm
    D = math.hypot(x_c, y_c)
    if D <= R:
        raise ValueError("The prostate sphere reaches the robot axis, which the needle cannot target.")
    alpha = math.radians(needle_angle_deg)

    t_center_mm = z_c - D / math.tan(alpha)
    t_half_range_mm = R / math.sin(alpha)
    theta_center_deg = math.degrees(math.atan2(x_c, -y_c))
    theta_half_range_deg = math.degrees(math.asin(R / D))

    translation_range_mm = (t_center_mm - t_half_range_mm, t_center_mm + t_half_range_mm)
    rotation_range_deg = (theta_center_deg - theta_half_range_deg, theta_center_deg + theta_half_range_deg)
    insertion_range_mm = ((D - R) / math.sin(alpha), (D + R) / math.sin(alpha))
    return translation_range_mm, rotation_range_deg, insertion_range_mm


def range_end_points(prostate_center_rob_mm, prostate_radius_mm, needle_angle_deg):
    """
    The prostate surface points where each joint range ends, in the order of joint_ranges:
    ((point at t_min, point at t_max), (at theta_min, at theta_max), (at d_min, at d_max)),
    each point (3,) in F_rob, mm.
    """
    center_mm = np.asarray(prostate_center_rob_mm, dtype=float)
    R = prostate_radius_mm
    D = math.hypot(center_mm[0], center_mm[1])
    alpha = math.radians(needle_angle_deg)
    theta_center = math.atan2(center_mm[0], -center_mm[1])
    outward = np.array([math.sin(theta_center), -math.cos(theta_center), 0.0])   # from the axis toward the center
    z_axis = np.array([0.0, 0.0, 1.0])

    # Insertion: the nearest and farthest points from the axis, on the line from the axis through the center.
    insertion_points = (center_mm - R * outward, center_mm + R * outward)
    # Translation: where a needle line, at alpha to z in the plane through the center, touches the sphere.
    center_to_touch_point = -math.cos(alpha) * outward + math.sin(alpha) * z_axis    # unit vector, perpendicular to the needle
    translation_points = (center_mm - R * center_to_touch_point, center_mm + R * center_to_touch_point)
    # Rotation: where the needle plane touches the sphere, at the center's z and sqrt(D^2 - R^2) from the axis.
    half_turn = math.asin(R / D)
    distance_from_axis_mm = math.sqrt(D ** 2 - R ** 2)
    rotation_points = tuple(np.array([distance_from_axis_mm * math.sin(theta), -distance_from_axis_mm * math.cos(theta),
                                      center_mm[2]]) for theta in (theta_center - half_turn, theta_center + half_turn))
    return translation_points, rotation_points, insertion_points
