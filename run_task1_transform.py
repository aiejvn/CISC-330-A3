"""
run_task1_transform.py - Task 1 figure: the frames and markers in F_rob, and the robot placed in
the scanner with F_rob<-MRI computed from the observed markers.

The scanner pose is test Case 3 of tests/test_task1_registration.py: 90 deg about x, then 90 deg
about z, then a translation by (10, 20, 30) mm.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import numpy as np
from matplotlib.patches import Rectangle, Arc
import config
import plot_style as style
from plot_style import plt
from geometry import translation, rotation_x, rotation_z, invert_rigid, apply_transform
from frames import frame_from_three_points
from registration import mri_to_robot_transform
from kinematics import needle_direction_home

NEEDLE_DRAWN_mm = 120.0           # length of the drawn needle in (a)
NEEDLE_DRAWN_3D_mm = 40.0         # and in (b), kept short so it stays clear of the frame labels
AXIS_LENGTH_mm = 25.0             # length of the drawn frame axes
Z_LIMITS_mm = (-130.0, 95.0)      # z range of panel (a). The probe runs across it, as its length is not given.

# ---- The robot placed in the scanner, and the transform computed from its markers -------------
F_mri_from_rob_true = translation([10, 20, 30]) @ rotation_z(90) @ rotation_x(90)
markers_mri_mm = apply_transform(F_mri_from_rob_true, config.MARKERS_ROB_mm)
F_rob_from_mri = mri_to_robot_transform(*markers_mri_mm)
F_mri_from_rob = invert_rigid(F_rob_from_mri)
print("Markers observed in MRI (mm):")
for name, marker in zip(config.MARKER_NAMES, markers_mri_mm):
    print(f"  {name} = (" + ", ".join(f"{value:.3f}" for value in marker) + ")")
print("F_rob<-MRI computed from them:")
for row in np.round(F_rob_from_mri, 6) + 0.0:      # + 0.0 turns -0.0 into 0
    print("  [" + " ".join(f"{value:8.3f}" for value in row) + " ]")

fig = plt.figure(figsize=(9.5, 5.2))

# ---- (a) side view of the end effector in F_rob (all markers lie in the plane x = 0) -----------
ax = fig.add_subplot(1, 2, 1)
ax.add_patch(Rectangle((Z_LIMITS_mm[0], -config.PROBE_DIA_mm / 2), Z_LIMITS_mm[1] - Z_LIMITS_mm[0],
                       config.PROBE_DIA_mm, color=style.PROBE_COLOR, alpha=0.35, linewidth=0,
                       label=f"probe, Dia = {config.PROBE_DIA_mm:.0f} mm"))
ax.plot(Z_LIMITS_mm, [0, 0], ":", color=style.GUIDE_COLOR, linewidth=1)
n_0 = needle_direction_home()
needle_end_mm = NEEDLE_DRAWN_mm * n_0
ax.plot([0, needle_end_mm[2]], [0, needle_end_mm[1]], color=style.ROBOT_COLOR, linewidth=2,
        label="needle at home, direction n$_0$ = (0, -sin$\\alpha$, cos$\\alpha$)")
ax.add_patch(Arc((0, 0), 50, 50, theta1=-config.NEEDLE_ANGLE_deg, theta2=0, color=style.ROBOT_COLOR))
ax.text(40, -22, f"$\\alpha$ = {config.NEEDLE_ANGLE_deg:.0f}$\\degree$", color=style.ROBOT_COLOR, va="center")

# F_rob at Ctr: z to the right, y up, so x points into the page.
for arrow_end, label_position, label in [((AXIS_LENGTH_mm, 0), (AXIS_LENGTH_mm + 3, 6), "z$_{rob}$"),
                                        ((0, AXIS_LENGTH_mm), (3, AXIS_LENGTH_mm + 3), "y$_{rob}$")]:
    ax.annotate("", xy=arrow_end, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=style.ROBOT_COLOR, lw=1.8))
    ax.text(*label_position, label, color=style.ROBOT_COLOR, va="bottom")
ax.scatter([0], [0], s=70, facecolor="white", edgecolor=style.ROBOT_COLOR, zorder=4, linewidth=1.5,
           label="Ctr, x$_{rob}$ points into the page")
ax.scatter([0], [0], s=30, marker="x", color=style.ROBOT_COLOR, zorder=5)
ax.text(-4, 4, "Ctr", color=style.ROBOT_COLOR, ha="right", va="bottom")

# The marker frame F_mar: i = y_rob, j = z_rob, k = x_rob (into the page).
F_rob_from_mar = frame_from_three_points(*config.MARKERS_ROB_mm)
O_mm = F_rob_from_mar[:3, 3]
for column, label in [(0, "i"), (1, "j")]:
    tip_mm = O_mm + AXIS_LENGTH_mm * F_rob_from_mar[:3, column]
    ax.annotate("", xy=(tip_mm[2], tip_mm[1]), xytext=(O_mm[2], O_mm[1]),
                arrowprops=dict(arrowstyle="-|>", color=style.MARKER_FRAME_COLOR, lw=1.6))
    label_position = (tip_mm[2] + 3, 3) if column == 0 else (tip_mm[2], tip_mm[1] - 4)
    ax.text(*label_position, label, color=style.MARKER_FRAME_COLOR, fontsize=10, style="italic",
            ha="left" if column == 0 else "center", va="bottom" if column == 0 else "top")
ax.scatter([O_mm[2]], [O_mm[1]], s=26, color=style.MARKER_FRAME_COLOR, marker="s", zorder=4,
           label=f"F$_{{mar}}$ origin O = (0, {O_mm[1]:.2f}, {O_mm[2]:.2f}), k into the page")

label_offsets_mm = [(6, 0, "left", "center"), (0, 6, "center", "bottom"), (-6, 0, "right", "center")]
for marker, (name, position_mm) in enumerate(zip(config.MARKER_NAMES, config.MARKERS_ROB_mm)):
    ax.scatter([position_mm[2]], [position_mm[1]], s=90, color=style.MARKER_COLORS[marker],
               edgecolor="white", linewidth=1.2, zorder=5)
    dz, dy, ha, va = label_offsets_mm[marker]
    ax.text(position_mm[2] + dz, position_mm[1] + dy, name, color=style.TEXT_COLOR, ha=ha, va=va)
ax.set_aspect("equal")
ax.set_xlim(*Z_LIMITS_mm)
ax.set_ylim(needle_end_mm[1] - 5, 45)
ax.set_xlabel("z rob (mm)")
ax.set_ylabel("y rob (mm)")
ax.set_title("(a) End effector in F$_{rob}$, side view of the yz plane")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

# ---- (b) the robot in the scanner ---------------------------------------------------------------
ax = fig.add_subplot(1, 2, 2, projection="3d")
needle_mri_mm = apply_transform(F_mri_from_rob, [[0, 0, 0], NEEDLE_DRAWN_3D_mm * n_0])
# The limits and the view come first, because the frame labels are placed on screen.
style.equal_3d_axes(ax, np.vstack([markers_mri_mm, needle_mri_mm, [[0, 0, -60], [40, 40, 40]]]), "MRI")
ax.view_init(elev=15, azim=-80)
style.draw_frame_3d(ax, np.eye(4), 30.0, style.MRI_FRAME_COLOR, ["x$_{MRI}$", "y$_{MRI}$", "z$_{MRI}$"])
style.draw_frame_3d(ax, F_mri_from_rob, AXIS_LENGTH_mm, style.ROBOT_COLOR, ["x$_{rob}$", "y$_{rob}$", "z$_{rob}$"])
ax.plot(*needle_mri_mm.T, color=style.ROBOT_COLOR, linewidth=2, label="needle at home")
for marker, name in enumerate(config.MARKER_NAMES):
    ax.scatter(*markers_mri_mm[marker], s=70, color=style.MARKER_COLORS[marker], depthshade=False,
               label=f"{name} observed in MRI")
ax.plot([], [], color=style.MRI_FRAME_COLOR, label="F$_{MRI}$ (scanner)")
ax.plot([], [], color=style.ROBOT_COLOR, label="F$_{rob}$, placed with (F$_{rob\\leftarrow MRI}$)$^{-1}$")
ax.set_title("(b) The robot in the scanner (test Case 3)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)

fig.tight_layout()
style.save_figure(fig, "task1_frames")
