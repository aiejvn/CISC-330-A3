"""
plot_style.py - colors, matplotlib settings and small drawing helpers shared by all figures,
so each quantity keeps one color everywhere.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
import config

# The robot (F_rob and the needle) is teal. Test needles A, B, C are dark, medium and light teal.
ROBOT_COLOR = "#1f6f6f"
TEST_NEEDLE_COLORS = ["#1f6f6f", "#54a1a1", "#9fc8c8"]
# The markers M1, M2, M3 are dark, medium and light blue, and F_mar, built from them, dark blue.
MARKER_COLORS = ["#2066a8", "#3594cc", "#8cc5e3"]
MARKER_FRAME_COLOR = "#2066a8"
MRI_FRAME_COLOR = "#5e4c5f"                     # F_MRI, the scanner: dull purple
# Anatomy: prostate gold, rectal wall light red, probe light gray.
PROSTATE_COLOR = "#ffbb6f"
PROSTATE_FILL = (*to_rgb(PROSTATE_COLOR), 0.45)   # see-through, so the needles inside stay visible
RECTAL_WALL_COLOR = "#d8a6a6"
PROBE_COLOR = "#b8b8b8"
# Task 4: the ablation sphere orange, the lesion dark red.
ABLATION_COLOR = "#ea801c"
LESION_COLOR = "#a00000"
# Task 5: the tip marker M4 (measured and recovered values) purple.
TIP_MARKER_COLOR = "#7b3294"
GUIDE_COLOR = "#999999"                        # helper lines such as the robot axis
TEXT_COLOR = "black"                            # labels and numbers

# Font sizes for figures about 9 inches wide, which the report scales down to its text width.
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5,
                     "legend.frameon": True, "legend.framealpha": 0.85,
                     "legend.facecolor": "white", "legend.edgecolor": "none",
                     "savefig.dpi": 160, "savefig.bbox": "tight"})


def save_figure(fig, name):
    """Save the figure as outputs/<name>.png and close it."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {os.path.relpath(path, os.path.dirname(config.OUTPUT_DIR))}")


def equal_3d_axes(ax, points_mm, frame_name):
    """Same scale on x, y and z, and axis labels in mm for the named frame."""
    points_mm = np.asarray(points_mm)
    center = (points_mm.max(axis=0) + points_mm.min(axis=0)) / 2
    half = (points_mm.max(axis=0) - points_mm.min(axis=0)).max() / 2 * 1.05
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(5))        # fewer ticks, so the tick labels do not crowd
    ax.set_xlabel(f"x {frame_name} (mm)")
    ax.set_ylabel(f"y {frame_name} (mm)")
    ax.set_zlabel(f"z {frame_name} (mm)")


def draw_frame_3d(ax, F_home_from_frame, axis_length_mm, color, axis_labels):
    """
    Draw a frame's three axes as arrows from its origin, each labeled just past its tip on screen.
    Call it after the axis limits and the view are set, because the labels are placed on screen.
    """
    origin = F_home_from_frame[:3, 3]
    origin_screen = ax.transData.transform(proj3d.proj_transform(*origin, ax.get_proj())[:2])
    for column, label in enumerate(axis_labels):
        axis_end = origin + axis_length_mm * F_home_from_frame[:3, column]
        ax.quiver(*origin, *(axis_end - origin), color=color, linewidth=1.8, arrow_length_ratio=0.15)
        # Put the label a few points beyond the arrow tip, in the direction the arrow points on screen.
        end_2d = proj3d.proj_transform(*axis_end, ax.get_proj())[:2]
        direction = ax.transData.transform(end_2d) - origin_screen
        direction /= np.linalg.norm(direction)
        ax.annotate(label, xy=end_2d, xytext=4 * direction, textcoords="offset points", color=color, fontsize=9,
                    ha="left" if direction[0] > 0.4 else "right" if direction[0] < -0.4 else "center",
                    va="bottom" if direction[1] > 0.4 else "top" if direction[1] < -0.4 else "center")
