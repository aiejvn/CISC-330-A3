"""
run_task3_kinematics.py - Task 3 figure: the needles that inverse kinematics finds for the three
test targets of tests/test_task3_kinematics.py, seen from the side and along the robot axis.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Circle, Rectangle, Patch
from matplotlib.lines import Line2D
import config
import plot_style as style
from plot_style import plt
from kinematics import inverse_kinematics, forward_kinematics

TARGETS_ROB_mm = {"A, pure translation": [0, -55, 75],
                  "B, pure rotation": [14, -48, 50],
                  "C, both": [-14, -48, 40]}

needles = []
print(f"{'target':<22s} {'p_rob (mm)':<16s} {'t (mm)':>8s} {'theta (deg)':>12s} {'d (mm)':>8s}")
for name, target_mm in TARGETS_ROB_mm.items():
    translation_mm, rotation_deg, insertion_mm = inverse_kinematics(target_mm)
    start_mm = np.array([0.0, 0.0, translation_mm])                        # Ctr after the translation
    tip_mm = forward_kinematics(translation_mm, rotation_deg, insertion_mm)
    needles.append((name, np.array(target_mm, dtype=float), start_mm, tip_mm, rotation_deg))
    print(f"{name:<22s} {str(target_mm):<16s} {round(translation_mm, 6) + 0.0:8.3f} {round(rotation_deg, 6) + 0.0:12.3f} {insertion_mm:8.3f}")

center_mm, R_mm = config.PROSTATE_CENTER_ROB_mm, config.PROSTATE_RADIUS_mm
probe_radius_mm = config.PROBE_DIA_mm / 2
wall_outer_radius_mm = probe_radius_mm + config.RECTAL_WALL_mm
SIDE_VIEW_Z_mm = (-40.0, 110.0)
# The side view and the end view next to each other, with the legend below them.
fig, (ax_side, ax_end) = plt.subplots(1, 2, figsize=(8.5, 4.6))
# A dark rim keeps the light teal needle C visible on the light anatomy.
NEEDLE_RIM = [patheffects.Stroke(linewidth=3.6, foreground=style.ROBOT_COLOR), patheffects.Normal()]

# ---- (a) side view, needles projected on the yz plane --------------------------------------------
ax = ax_side
ax.add_patch(Rectangle((SIDE_VIEW_Z_mm[0], -probe_radius_mm), np.diff(SIDE_VIEW_Z_mm)[0], config.PROBE_DIA_mm,
                       color=style.PROBE_COLOR, alpha=0.35, linewidth=0))
for wall_bottom_mm in (-wall_outer_radius_mm, probe_radius_mm):
    ax.add_patch(Rectangle((SIDE_VIEW_Z_mm[0], wall_bottom_mm), np.diff(SIDE_VIEW_Z_mm)[0], config.RECTAL_WALL_mm,
                           color=style.RECTAL_WALL_COLOR, alpha=0.5, linewidth=0))
ax.add_patch(Circle((center_mm[2], center_mm[1]), R_mm, facecolor=style.PROSTATE_FILL,
                    edgecolor=style.PROSTATE_COLOR, linewidth=1.2))
ax.plot(SIDE_VIEW_Z_mm, [0, 0], ":", color=style.GUIDE_COLOR, linewidth=1)
for needle_index, ((name, target_mm, start_mm, tip_mm, _), color) in enumerate(zip(needles, style.TEST_NEEDLE_COLORS)):
    ax.plot([start_mm[2], tip_mm[2]], [start_mm[1], tip_mm[1]], color=color, linewidth=2.5, path_effects=NEEDLE_RIM)
    ax.scatter([start_mm[2]], [0], s=30, color=color, zorder=5)
    ax.scatter([target_mm[2]], [target_mm[1]], s=160, marker="*", color=color, edgecolor=style.TEXT_COLOR,
               linewidth=0.5, zorder=6)
    letter_dz, letter_ha = (5, "left") if name[0] == "B" else (-5, "right")      # clear of the other targets
    ax.text(target_mm[2] + letter_dz, target_mm[1] - 5, name[0], fontsize=9, color=style.TEXT_COLOR,
            ha=letter_ha, va="top")
    # The t values go above the upper rectal wall: C to the left of its Ctr, A to the right, B above both.
    label_height_mm, dz, ha = {"A": (27, 1.5, "left"), "B": (36, 0, "center"), "C": (27, -1.5, "right")}[name[0]]
    ax.plot([start_mm[2], start_mm[2]], [0, label_height_mm - 1], ":", color=style.GUIDE_COLOR, linewidth=1)
    ax.text(start_mm[2] + dz, label_height_mm, f"t = {round(start_mm[2])} mm", fontsize=8, color=style.TEXT_COLOR,
            ha=ha, va="bottom")
ax.set_aspect("equal")
ax.set_xlim(*SIDE_VIEW_Z_mm)
ax.set_ylim(-90, 46)
ax.set_xlabel("z rob (mm)")
ax.set_ylabel("y rob (mm)")
ax.set_title("(a) Side view: translation t and insertion")

# ---- (b) end view along the robot axis (x to the right, y up, z out of the page) -----------------
ax = ax_end
ax.add_patch(Circle((0, 0), wall_outer_radius_mm, color=style.RECTAL_WALL_COLOR, alpha=0.5, linewidth=0))
ax.add_patch(Circle((0, 0), probe_radius_mm, color="white", linewidth=0))
ax.add_patch(Circle((0, 0), probe_radius_mm, color=style.PROBE_COLOR, alpha=0.35, linewidth=0))
ax.add_patch(Circle((center_mm[0], center_mm[1]), R_mm, facecolor=style.PROSTATE_FILL,
                    edgecolor=style.PROSTATE_COLOR, linewidth=1.2))
ax.plot([0, 0], [0, -wall_outer_radius_mm], ":", color=style.GUIDE_COLOR, linewidth=1)
# Each rotation is written outside the prostate, with a thin line to its target.
label_positions_mm = [(0, center_mm[1] - R_mm - 4, "center", "top"), (28, -72, "left", "center"),
                      (-28, -72, "right", "center")]
for (name, target_mm, start_mm, tip_mm, rotation_deg), color, (lx, ly, ha, va) in zip(
        needles, style.TEST_NEEDLE_COLORS, label_positions_mm):
    ax.plot([0, tip_mm[0]], [0, tip_mm[1]], color=color, linewidth=2.5, path_effects=NEEDLE_RIM)
    ax.scatter([target_mm[0]], [target_mm[1]], s=160, marker="*", color=color, edgecolor=style.TEXT_COLOR,
               linewidth=0.5, zorder=6)
    ax.annotate(f"{name[0]}: $\\theta$ = {round(rotation_deg, 6) + 0.0:.2f}$\\degree$", xy=target_mm[:2], xytext=(lx, ly),
                fontsize=8.5, color=style.TEXT_COLOR, ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color=style.GUIDE_COLOR, lw=0.8, shrinkA=2, shrinkB=6))
ax.set_aspect("equal")
ax.set_xlim(-62, 62)
ax.set_ylim(-102, 30)
ax.set_xlabel("x rob (mm)")
ax.set_ylabel("y rob (mm)")
ax.set_title("(b) End view (z out of the page): rotation $\\theta$")

legend_handles = [
    Patch(facecolor=style.PROSTATE_FILL, edgecolor=style.PROSTATE_COLOR, label=f"prostate, R = {R_mm:.0f} mm"),
    Patch(color=style.PROBE_COLOR, alpha=0.35, label=f"probe, Dia = {config.PROBE_DIA_mm:.0f} mm"),
    Patch(color=style.RECTAL_WALL_COLOR, alpha=0.5, label=f"rectal wall, {config.RECTAL_WALL_mm:.0f} mm"),
    Line2D([], [], color=style.GUIDE_COLOR, linestyle=":", label="robot axis (z rob)"),
] + [Line2D([], [], color=color, linewidth=2.5, path_effects=NEEDLE_RIM, label=f"needle {name}")
     for (name, *_), color in zip(needles, style.TEST_NEEDLE_COLORS)] + [
    Line2D([], [], color=style.ROBOT_COLOR, marker="o", linestyle="none", markersize=5, label="Ctr after the translation"),
    Line2D([], [], color=style.ROBOT_COLOR, marker="*", markeredgecolor=style.TEXT_COLOR, markeredgewidth=0.5,
           linestyle="none", markersize=11, label="target"),
]
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=3)
fig.legend(handles=legend_handles, loc="lower center", ncol=4)
style.save_figure(fig, "task3_test_needles")
