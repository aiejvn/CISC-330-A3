"""
Tests of the shared utilities in geometry.py and frames.py, on small inputs whose results can
be worked out by hand.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
from geometry import (translation, rotation_x, rotation_y, rotation_z, invert_rigid, apply_transform,
                      transform_direction, is_rigid, angle_between_deg)
from frames import frame_from_three_points

TOL = 1e-12
checks = CheckList("Utilities test: geometry.py and frames.py")

# ---- Rotations follow the right-hand rule ------------------------------------------------
checks.write()
checks.write("Rotations by +90 deg (right-hand rule): x -> y about z, y -> z about x, z -> x about y")
checks.check("rotation_z(90) of (1,0,0)", [0, 1, 0], apply_transform(rotation_z(90), [1, 0, 0]), TOL)
checks.check("rotation_x(90) of (0,1,0)", [0, 0, 1], apply_transform(rotation_x(90), [0, 1, 0]), TOL)
checks.check("rotation_y(90) of (0,0,1)", [1, 0, 0], apply_transform(rotation_y(90), [0, 0, 1]), TOL)
checks.check("translation by (5,6,7) of (1,1,1)", [6, 7, 8], apply_transform(translation([5, 6, 7]), [1, 1, 1]), TOL)

# ---- frame_from_three_points ------------------------------------------------------------
checks.write()
checks.write("frame_from_three_points: i = normalize(B - A), k = normalize(i x (C - A)), j = k x i, O = (A + B + C)/3")
F = frame_from_three_points([0, 0, 0], [1, 0, 0], [0, 1, 0])
checks.check("A(0,0,0), B(1,0,0), C(0,1,0): axes i, j, k", np.eye(3), F[:3, :3], TOL)
checks.check("A(0,0,0), B(1,0,0), C(0,1,0): origin O", [1 / 3, 1 / 3, 0], F[:3, 3], TOL, "mm")
# Points turned 90 deg about z: i = (0,1,0), i x (C - A) = (0,1,0) x (-1,0,0) = (0,0,1) = k,
# j = k x i = (-1,0,0).
F = frame_from_three_points([0, 0, 0], [0, 1, 0], [-1, 0, 0])
checks.check("turned points: i", [0, 1, 0], F[:3, 0], TOL)
checks.check("turned points: j", [-1, 0, 0], F[:3, 1], TOL)
checks.check("turned points: k", [0, 0, 1], F[:3, 2], TOL)
checks.check("turned points: origin O", [-1 / 3, 1 / 3, 0], F[:3, 3], TOL, "mm")

# ---- invert_rigid and is_rigid ------------------------------------------------------------
checks.write()
checks.write("invert_rigid: F^-1 F = I")
F_general = translation([5, -6, 7]) @ rotation_z(30) @ rotation_x(20)
checks.check("invert_rigid(F) @ F, general rotation", np.eye(4), invert_rigid(F_general) @ F_general, TOL)
checks.check_true("is_rigid of a rotation and translation", is_rigid(F_general))
checks.check_true("is_rigid of a mirror (det = -1) is False", not is_rigid(np.diag([1.0, 1.0, -1.0, 1.0])))

# ---- transform_direction and angle_between_deg --------------------------------------------
checks.write()
checks.write("transform_direction: only the rotation acts on a direction")
checks.check("translation by (5,6,7) of (0,-1,0)", [0, -1, 0], transform_direction(translation([5, 6, 7]), [0, -1, 0]), TOL)
checks.check("rotation_z(90) of (1,0,0)", [0, 1, 0], transform_direction(rotation_z(90), [1, 0, 0]), TOL)
checks.check("angle between x and y", 90.0, angle_between_deg([1, 0, 0], [0, 1, 0]), TOL, "deg")
checks.check("angle between (0,-1,1) and z", 45.0, angle_between_deg([0, -1, 1], [0, 0, 1]), TOL, "deg")

checks.finish("test_utilities")
