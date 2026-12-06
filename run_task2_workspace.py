"""
run_task2_workspace.py - Task 2 result: the range each joint needs to reach the largest expected
prostate, where each range ends, and a figure with one panel per joint.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import os
import numpy as np
from matplotlib.patches import Rectangle, Circle, Wedge, Patch
from matplotlib.lines import Line2D
import config
import plot_style as style
from plot_style import plt
from workspace import joint_ranges, range_end_points
from kinematics import inverse_kinematics, forward_kinematics

center_mm, R_mm, alpha_deg = config.PROSTATE_CENTER_ROB_mm, config.PROSTATE_RADIUS_mm, config.NEEDLE_ANGLE_deg
ranges = joint_ranges(center_mm, R_mm, alpha_deg)
end_points = range_end_points(center_mm, R_mm, alpha_deg)
(t_min_mm, t_max_mm), (theta_min_deg, theta_max_deg), (d_min_mm, d_max_mm) = ranges


def point_text(point_mm):
    """A point as (x, y, z) with up to 3 decimals."""
    return "(" + ", ".join(f"{value:.3f}".rstrip("0").rstrip(".") for value in np.round(point_mm, 3) + 0.0) + ")"


# ---- Results table ------------------------------------------------------------------------------
probe_radius_mm = config.PROBE_DIA_mm / 2
lines = ["Task 2: required range of each joint to reach the largest expected prostate",
         "",
         f"Setup: prostate sphere R = {R_mm:.1f} mm, rectal wall {config.RECTAL_WALL_mm:.1f} mm, probe Dia = "
         f"{config.PROBE_DIA_mm:.1f} mm, needle angle alpha = {alpha_deg:.0f} deg.",
         f"The prostate center is Dia/2 + wall + R = {config.PROSTATE_CENTER_DISTANCE_mm:.1f} mm below the robot axis, "
         f"at {point_text(center_mm)} mm in F_rob.",
         "",
         f"  {'joint':<17s} {'from':>9s} {'to':>9s} {'range':>9s}   reached at the prostate surface points (mm, F_rob)"]
for (joint, unit), (low, high), (point_low, point_high) in zip([("translation", "mm"), ("rotation", "deg"),
                                                                ("insertion", "mm")], ranges, end_points):
    lines.append(f"  {joint + ' (' + unit + ')':<17s} {low:9.3f} {high:9.3f} {high - low:9.3f}   "
                 f"{point_text(point_low)} and {point_text(point_high)}")
lines += ["",
          "The rotation range does not depend on alpha. The translation range is centered on 0 because the home",
          "needle line passes through the prostate center."]
print("\n".join(lines))
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task2_workspace.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")


# ---- Figure -------------------------------------------------------------------------------------
SIDE_VIEW_Z_mm = (-95.0, 110.0)


def draw_side_view_anatomy(ax):
    """Probe, rectal wall and the prostate's cross-section in the yz plane (z to the right, y up)."""
    z_start_mm, z_end_mm = SIDE_VIEW_Z_mm
    ax.add_patch(Rectangle((z_start_mm, -probe_radius_mm), z_end_mm - z_start_mm, 2 * probe_radius_mm,
                           color=style.PROBE_COLOR, alpha=0.35, linewidth=0))
    for wall_bottom_mm in (-probe_radius_mm - config.RECTAL_WALL_mm, probe_radius_mm):
        ax.add_patch(Rectangle((z_start_mm, wall_bottom_mm), z_end_mm - z_start_mm, config.RECTAL_WALL_mm,
                               color=style.RECTAL_WALL_COLOR, alpha=0.5, linewidth=0))
    ax.add_patch(Circle((center_mm[2], center_mm[1]), R_mm, facecolor=style.PROSTATE_FILL,
                        edgecolor=style.PROSTATE_COLOR, linewidth=1.2))
    ax.plot([z_start_mm, z_end_mm], [0, 0], ":", color=style.GUIDE_COLOR, linewidth=1)
    ax.set_aspect("equal")
    ax.set_xlim(*SIDE_VIEW_Z_mm)
    ax.set_ylim(-95, 42)
    ax.set_xlabel("z rob (mm)")
    ax.set_ylabel("y rob (mm)")


def draw_needle_side_view(ax, translation_mm, insertion_mm):
    """Needle (rotation 0) from Ctr moved to z = t, to its tip, with Ctr and the tip marked."""
    tip_mm = forward_kinematics(translation_mm, 0.0, insertion_mm)
    ax.plot([translation_mm, tip_mm[2]], [0, tip_mm[1]], color=style.ROBOT_COLOR, linewidth=2)
    ax.scatter([translation_mm], [0], s=28, color=style.ROBOT_COLOR, zorder=5)
    ax.scatter([tip_mm[2]], [tip_mm[1]], s=30, marker="D", color=style.ROBOT_COLOR, edgecolor="white", zorder=5)


# Panels (a) and (b) on top, (c) and the legend below.
fig = plt.figure(figsize=(8.5, 7.4))
grid = fig.add_gridspec(2, 2)
axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 0])]
legend_ax = fig.add_subplot(grid[1, 1])
legend_ax.axis("off")
angle_arc_color = style.TEST_NEEDLE_COLORS[1]         # medium teal, so the arc stands apart from the needles

# (a) translation: the two needle lines that only touch the prostate.
ax = axes[0]
draw_side_view_anatomy(ax)
arrow_height_mm = probe_radius_mm + config.RECTAL_WALL_mm + 6      # above the upper rectal wall
for translation_mm, point_mm in [(t_min_mm, end_points[0][0]), (t_max_mm, end_points[0][1])]:
    insertion_mm = inverse_kinematics(point_mm)[2]
    draw_needle_side_view(ax, translation_mm, insertion_mm)
    ax.plot([translation_mm, translation_mm], [0, arrow_height_mm], ":", color=style.GUIDE_COLOR, linewidth=1)
    ax.text(translation_mm - 3, -4, f"t = {translation_mm:+.2f} mm", color=style.TEXT_COLOR, fontsize=8,
            ha="right", va="top")
ax.annotate("", xy=(t_max_mm, arrow_height_mm), xytext=(t_min_mm, arrow_height_mm),
            arrowprops=dict(arrowstyle="<|-|>", color=style.ROBOT_COLOR, lw=1.4, shrinkA=0, shrinkB=0))
ax.text(0, arrow_height_mm + 2, f"translation range {t_max_mm - t_min_mm:.2f} mm", color=style.ROBOT_COLOR,
        ha="center", va="bottom")
ax.set_title("(a) Translation: needle lines touching the prostate")

# (b) insertion: the nearest and the farthest prostate points from the robot axis. Each label goes
# next to its Ctr, on the side away from the other needle.
ax = axes[1]
draw_side_view_anatomy(ax)
for point_mm in end_points[2]:
    translation_mm, _, insertion_mm = inverse_kinematics(point_mm)
    draw_needle_side_view(ax, translation_mm, insertion_mm)
    to_the_left = translation_mm < 0
    ax.text(translation_mm + (-3 if to_the_left else 3), 1.5, f"t = {translation_mm:+.0f}, d = {insertion_mm:.2f}",
            color=style.TEXT_COLOR, fontsize=8, ha="right" if to_the_left else "left", va="bottom")
ax.set_title("(b) Insertion: nearest and farthest points (t, d in mm)")

# (c) rotation: end view at the prostate center's z, x to the right and y up (z out of the page).
ax = axes[2]
ax.add_patch(Circle((0, 0), probe_radius_mm + config.RECTAL_WALL_mm, color=style.RECTAL_WALL_COLOR, alpha=0.5,
                    linewidth=0))
ax.add_patch(Circle((0, 0), probe_radius_mm, color="white", linewidth=0))
ax.add_patch(Circle((0, 0), probe_radius_mm, color=style.PROBE_COLOR, alpha=0.35, linewidth=0))
ax.add_patch(Circle((center_mm[0], center_mm[1]), R_mm, facecolor=style.PROSTATE_FILL,
                    edgecolor=style.PROSTATE_COLOR, linewidth=1.2))
ax.add_patch(Wedge((0, 0), 11, 270 + theta_min_deg, 270 + theta_max_deg, width=1.0, color=angle_arc_color))
ax.plot([0, 0], [0, -24], ":", color=style.GUIDE_COLOR, linewidth=1)
for theta_deg, point_mm, alignment in [(theta_min_deg, end_points[1][0], "right"), (theta_max_deg, end_points[1][1], "left")]:
    ray_end_mm = 1.25 * point_mm[:2]
    ax.plot([0, ray_end_mm[0]], [0, ray_end_mm[1]], color=style.ROBOT_COLOR, linewidth=2)
    ax.scatter([point_mm[0]], [point_mm[1]], s=30, marker="D", color=style.ROBOT_COLOR, edgecolor="white", zorder=5)
    ax.text(ray_end_mm[0] + (-2 if alignment == "right" else 2), ray_end_mm[1], f"$\\theta$ = {theta_deg:+.2f}$\\degree$",
            color=style.TEXT_COLOR, fontsize=8, ha=alignment, va="center")
ax.text(0, probe_radius_mm + config.RECTAL_WALL_mm + 4, f"rotation range {theta_max_deg - theta_min_deg:.2f}$\\degree$",
        color=style.ROBOT_COLOR, ha="center", va="bottom")
ax.set_aspect("equal")
ax.set_xlim(-75, 75)
ax.set_ylim(-95, 42)
ax.set_xlabel("x rob (mm)")
ax.set_ylabel("y rob (mm)")
ax.set_title(f"(c) Rotation: end view at z = {center_mm[2]:.0f} mm")

# One legend for the three panels, below them.
legend_handles = [
    Patch(color=style.PROBE_COLOR, alpha=0.35, label=f"probe, Dia = {config.PROBE_DIA_mm:.0f} mm"),
    Patch(color=style.RECTAL_WALL_COLOR, alpha=0.5, label=f"rectal wall, {config.RECTAL_WALL_mm:.0f} mm"),
    Patch(facecolor=style.PROSTATE_FILL, edgecolor=style.PROSTATE_COLOR,
          label=f"prostate, R = {R_mm:.0f} mm"),
    Line2D([], [], color=style.ROBOT_COLOR, linewidth=2, label="needle"),
    Line2D([], [], color=style.ROBOT_COLOR, marker="o", linestyle="none", markersize=5, label="Ctr after the translation"),
    Line2D([], [], color=style.ROBOT_COLOR, marker="D", linestyle="none", markersize=5,
           label="needle tip on the prostate surface"),
    Line2D([], [], color=style.GUIDE_COLOR, linestyle=":", label="robot axis, or the needle plane at $\\theta$ = 0 in (c)"),
]
legend_ax.legend(handles=legend_handles, loc="center")
fig.tight_layout()
style.save_figure(fig, "task2_workspace")
