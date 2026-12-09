"""
marker_localization.py - Task 6: localize M1, M2, M3 in F_MRI from frequency-encoded projections.

The scanner gives one projection per gradient axis: 250 samples at 1 mm along x, y and z, each the
signal of all three markers summed, read by one receive coil. A marker appears as a 4-5 mm peak at
its coordinate on each axis. Projections lose which peak belongs to which marker, markers that share
a coordinate merge into one peak, and the coil's nonuniform sensitivity makes identical markers
differently bright.

1. Peak detection. Each profile is smoothed over 5 mm (one marker), which flattens the one-sample
   noise spikes. Local maxima at least PEAK_MIN_MAD robust noise levels (MAD) above the median are
   peaks; their centroids are starting coordinates.
2. Starting triangles. Every way of taking an (x, y, z) peak triple for each of M1, M2, M3 is a
   candidate. Only candidates whose three distances match the rigid end effector (60.0, 80.6,
   94.3 mm) within TRIANGLE_TOL_mm rms are kept. Distances alone cannot choose among them: a mirror
   copy of the triangle has the same distances, and merged peaks give several near-equal fits.
3. Rigid profile fit (Gauss-Newton). From each candidate, the robot pose is fitted to the raw
   profiles. The model of each axis is
       background_axis + sum_i a_i * sphere_profile(coordinate of M_i on that axis),
   with one brightness a_i per marker shared by all three axes (the coil sees a marker equally in
   every projection). For a given pose, the brightnesses and backgrounds are linear and come from
   lstsq. The 6 pose parameters are nonlinear and are found by Gauss-Newton (see fit_rigid_pose).
   A rigid pose cannot become a mirror image, and fitting the whole profile pulls merged markers
   apart. The candidate whose fit leaves the smallest residual wins; its pose labels M1, M2, M3.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import itertools
import numpy as np
import config
from geometry import invert_rigid, apply_transform
from registration import mri_to_robot_transform

SMOOTHING_mm = 5                                     # box filter width for peak detection
CENTROID_HALF_WIDTH = 3                              # samples on each side used for a peak's centroid
GN_MAX_ITERATIONS = 50
GN_RELATIVE_TOL = 1e-10                              # stop when the residual improves by less than this


def load_projections(csv_path):
    """position_mm (250,) and the X, Y, Z profiles as columns of (250, 3)."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1:4]


def detect_peaks(position_mm, signal):
    """Centroids (mm) of the peaks in one profile at least PEAK_MIN_MAD above the smoothed background."""
    smooth = np.convolve(signal, np.ones(SMOOTHING_mm) / SMOOTHING_mm, "same")
    background = np.median(smooth)
    score = (smooth - background) / np.median(np.abs(smooth - background))
    maxima = [j for j in range(1, len(smooth) - 1)
              if smooth[j] > smooth[j - 1] and smooth[j] >= smooth[j + 1] and score[j] >= config.PEAK_MIN_MAD]
    kept = []
    for j in sorted(maxima, key=lambda j: -score[j]):            # one maximum per peak: the strongest
        if all(abs(j - k) >= SMOOTHING_mm for k in kept):
            kept.append(j)
    centroids = []
    for j in sorted(kept):
        window = slice(max(0, j - CENTROID_HALF_WIDTH), j + CENTROID_HALF_WIDTH + 1)
        weight = np.clip(signal[window] - np.median(signal), 0, None)
        centroids.append(np.sum(position_mm[window] * weight) / np.sum(weight))
    return centroids


def marker_distances(P):
    """|M1M2|, |M2M3|, |M1M3| for markers P (3, 3)."""
    return np.array([np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[1] - P[2]), np.linalg.norm(P[0] - P[2])])


def triangle_candidates(peaks_xyz):
    """Marker sets (3, 3), rows M1, M2, M3, built from the peaks whose distances fit the end effector."""
    design = marker_distances(config.MARKERS_ROB_mm)
    points = list(itertools.product(*peaks_xyz))                 # every (x, y, z) a marker could have
    candidates = []
    for P in itertools.permutations(points, 3):
        P = np.array(P)
        if np.sqrt(np.mean((marker_distances(P) - design) ** 2)) <= config.TRIANGLE_TOL_mm:
            candidates.append(P)
    return candidates


def sphere_profile(position_mm, center_mm):
    """
    Projection of one spherical marker into 1 mm samples, normalized to a total of 1: the sphere's
    cross-section pi (r^2 - u^2) at offset u, averaged over each sample's 1 mm.
    """
    r = config.MARKER_DIAMETER_mm / 2
    u = (position_mm - center_mm)[:, None] + np.linspace(-0.5, 0.5, 21)[None, :]
    return np.clip(r ** 2 - u ** 2, 0, None).mean(axis=1) / (4 * r ** 3 / 3)


def profile_residuals(markers_mri_mm, position_mm, profiles):
    """
    For markers at fixed positions, the best brightnesses a (3,) and per-axis backgrounds (linear
    least squares), and the residuals model - data stacked over the three axes (3 * 250,).
    """
    n = len(position_mm)
    A = np.zeros((3 * n, 6))
    for axis in range(3):
        rows = slice(axis * n, (axis + 1) * n)
        for i in range(3):
            A[rows, i] = sphere_profile(position_mm, markers_mri_mm[i, axis])
        A[rows, 3 + axis] = 1.0
    data = profiles.T.ravel()
    coefficients = np.linalg.lstsq(A, data, rcond=None)[0]
    return A @ coefficients - data, coefficients[:3]


def rotation_from_vector(w):
    """3x3 rotation by |w| radians about w (Rodrigues' formula)."""
    angle = np.linalg.norm(w)
    if angle < 1e-15:
        return np.eye(3)
    k = w / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def fit_rigid_pose(start_markers_mri_mm, position_mm, profiles):
    """
    Gauss-Newton fit of the end effector's pose to the profiles, from a starting marker set.

    The start gives a rigid pose F_MRI<-rob (Task 1). The pose is then refined by 6 parameters
    q = (w, v): a rotation vector w about the markers' centroid o and a translation v, so the markers
    are M_i(q) = R(w) (M_i0 - o) + o + v. Gauss-Newton minimizes S(q) = |r(q)|^2 for the residual
    vector r (750 values):
      1. linearize: r(q + dq) ~ r(q) + J dq, with J = dr/dq (750 x 6) by finite differences;
      2. the linear model's least-squares step is dq = lstsq(J, -r), i.e. (J^T J) dq = -J^T r;
      3. take the step, halving it until S decreases, so the fit never gets worse;
      4. repeat until the relative improvement (S_old - S_new) / S_old is below GN_RELATIVE_TOL,
         no step lowers S, or GN_MAX_ITERATIONS is reached.
    Returns (markers (3, 3), F_mri_from_rob (4, 4), brightness (3,), S).
    """
    F_start = invert_rigid(mri_to_robot_transform(*start_markers_mri_mm))
    start = apply_transform(F_start, config.MARKERS_ROB_mm)     # a rigid triangle near the candidate
    center = start.mean(axis=0)

    def markers(q):
        return (start - center) @ rotation_from_vector(q[:3]).T + center + q[3:]

    def residuals(q):
        return profile_residuals(markers(q), position_mm, profiles)[0]

    steps = np.array([1e-4] * 3 + [1e-3] * 3)                  # rad for w, mm for v
    q = np.zeros(6)
    r = residuals(q)
    for _ in range(GN_MAX_ITERATIONS):
        J = np.column_stack([(residuals(q + steps[k] * np.eye(6)[k]) - r) / steps[k] for k in range(6)])
        dq = np.linalg.lstsq(J, -r, rcond=None)[0]
        for _ in range(20):                                     # step halving
            r_new = residuals(q + dq)
            if r_new @ r_new < r @ r:
                break
            dq /= 2
        else:
            break                                               # no step improves the fit
        improvement = (r @ r - r_new @ r_new) / (r @ r)
        q, r = q + dq, r_new
        if improvement < GN_RELATIVE_TOL:
            break
    w, v = q[:3], q[3:]
    F_mri_from_rob = np.eye(4)
    F_mri_from_rob[:3, :3] = rotation_from_vector(w) @ F_start[:3, :3]
    F_mri_from_rob[:3, 3] = rotation_from_vector(w) @ (F_start[:3, 3] - center) + center + v
    brightness = profile_residuals(markers(q), position_mm, profiles)[1]
    return markers(q), F_mri_from_rob, brightness, r @ r


def localize_markers(csv_path):
    """
    M1, M2, M3 (3, 3) in F_MRI from a projection file, and a dict with the fitted pose, brightnesses,
    residual, the peaks found, and the number of starting triangles.
    """
    position_mm, profiles = load_projections(csv_path)
    peaks_xyz = [detect_peaks(position_mm, profiles[:, axis]) for axis in range(3)]
    candidates = triangle_candidates(peaks_xyz)
    if not candidates:
        raise ValueError("No peak triple matches the marker triangle.")
    fits = [fit_rigid_pose(P, position_mm, profiles) for P in candidates]
    markers, F_mri_from_rob, brightness, rss = min(fits, key=lambda fit: fit[3])
    return markers, {"F_mri_from_rob": F_mri_from_rob, "brightness": brightness, "rss": rss,
                     "peaks": peaks_xyz, "n_candidates": len(candidates)}


def overlapping_markers(markers_mri_mm):
    """Pairs of markers whose coordinates on an axis are closer than one marker diameter: [(axis, i, j, gap)]."""
    pairs = []
    for axis in range(3):
        for i, j in itertools.combinations(range(3), 2):
            gap = abs(markers_mri_mm[i, axis] - markers_mri_mm[j, axis])
            if gap < config.MARKER_DIAMETER_mm:
                pairs.append(("xyz"[axis], i, j, gap))
    return pairs
