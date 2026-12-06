"""
frames.py - the marker frame F_mar built from the three markers M1, M2, M3.

Task 1 builds it twice: once from the markers' known coordinates in F_rob and once from the
same markers observed in F_MRI. The markers must always be passed in the order M1, M2, M3,
otherwise a different frame comes out.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import numpy as np
from geometry import normalize, frame_to_home


def frame_from_three_points(A, B, C):
    """
    Marker frame of the points A, B, C (each (3,), mm) given in some home frame:
        i = normalize(B - A),  k = normalize(i x (C - A)),  j = k x i,  O = (A + B + C) / 3
    Returns F_home_from_mar (4, 4): its columns are i, j, k and O in home coordinates.
    """
    A, B, C = (np.asarray(point, dtype=float) for point in (A, B, C))
    i = normalize(B - A)
    k = normalize(np.cross(i, C - A))
    j = np.cross(k, i)
    O = (A + B + C) / 3.0
    return frame_to_home(O, i, j, k)
