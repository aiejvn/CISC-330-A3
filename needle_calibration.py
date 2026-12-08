"""
needle_calibration.py - Task 5: the needle's central trajectory angle and its lateral deflection
as a function of insertion depth, from the tip marker M4.

Motion sequence: the robot stays at home (t = 0, theta = 0) and the needle is inserted to the
depths config.CALIBRATION_DEPTHS_mm. At each depth the scanner localizes M1, M2, M3 and M4.

Model. With Ctr as the origin of F_rob, the tip at insertion depth t is
    p = t m + b,
where m is the unit direction of the needle's central trajectory and b is the bend. The
assignment defines the bend as a lateral deflection from the straight trajectory, so b . m = 0;
its length and direction at each depth are unknown. (The assignment's needle, simulated in
tests/needle_simulation.py, is one example.)

Method. At each calibration depth t_k (k = 1..N) M4 gives the tip
    p_k = t_k m + b_k.
Dotting both sides with m removes the bend, because m . m = 1 and b_k . m = 0:
    p_k . m = t_k (m . m) + b_k . m = t_k.
That is one linear equation per depth in the three unknowns of m, so three depths whose tips are
not in one plane through Ctr (the bend points a different way at each) give a solution x.
Since m is defined as a unit vector, m = x / |x|. Then
    angle  = angle between m and the robot's z axis,
    b_k    = p_k - t_k m,   deflection_k = |b_k|.

We then fit the general form
    deflection = k t^power
Taking logs of both sides turns this curve into a line,
    log(deflection) = log(k) + power log(t),
so on a plot of log(deflection) against log(t) the points lie on a straight line whose slope
is the power and whose intercept is log(k). np.polyfit fits that line by least squares, and
k = exp(intercept). The fit needs at least two depths with nonzero deflection, and it only
means something if the deflection really is a power of the depth.

The M4 positions are moved from F_MRI to F_rob with Task 1's mri_to_robot_transform, so the
robot does not need to be aligned with the scanner.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
from geometry import apply_transform, angle_between_deg
from registration import mri_to_robot_transform


def calibrate_needle(depths_mm, markers_mri_mm, m4_mri_mm):
    """
    Needle calibration from the observed markers.
    Returns (m, angle_deg, deflections_mm, k, power):
      m               the unit central direction (3,) in F_rob,
      angle_deg       the angle between m and the robot's z axis,
      deflections_mm  |p_k - t_k m| at each depth (N,),
      k, power        the fit deflection = k * depth^power.
    """
    depths_mm = np.asarray(depths_mm, dtype=float)
    F_rob_from_mri = mri_to_robot_transform(*markers_mri_mm)
    tips_rob_mm = apply_transform(F_rob_from_mri, m4_mri_mm)       # p_k, measured from Ctr
    x = np.linalg.lstsq(tips_rob_mm, depths_mm, rcond=None)[0]     # solve p_k . x = t_k
    m = x / np.linalg.norm(x)                                      # m is a unit vector
    angle_deg = angle_between_deg(m, [0.0, 0.0, 1.0])
    deflections_mm = np.linalg.norm(tips_rob_mm - depths_mm[:, None] * m, axis=1)
    power, log_k = np.polyfit(np.log(depths_mm), np.log(deflections_mm), 1)
    return m, angle_deg, deflections_mm, np.exp(log_k), power
