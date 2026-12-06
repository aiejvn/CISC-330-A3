"""
run_task4_max_error.py - Task 4 figure: the ablation sphere around the needle tip and the lesion,
cut through the tip and the lesion center, when the targeting error equals maxTRE and when it is
larger.

AI use: written with help from Claude (Anthropic), Nov 2026; reviewed and tested by the group.
"""
import numpy as np
from matplotlib.patches import Circle
import config
import plot_style as style
from plot_style import plt
from max_targeting_error import max_targeting_error_mm

LARGER_ERROR_mm = 4.0                 # an error past maxTRE, to show the part of the lesion that is missed

max_tre_mm = max_targeting_error_mm(config.ABLATION_DIA_mm, config.LESION_DIA_mm)
ablation_radius_mm, lesion_radius_mm = config.ABLATION_DIA_mm / 2, config.LESION_DIA_mm / 2
print(f"maxTRE = {ablation_radius_mm:.1f} - {lesion_radius_mm:.1f} = {max_tre_mm:.1f} mm")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4))
for ax, tre_mm, title in [(axes[0], max_tre_mm, f"(a) TRE = maxTRE = {max_tre_mm:.1f} mm: whole lesion ablated"),
                          (axes[1], LARGER_ERROR_mm, f"(b) TRE = {LARGER_ERROR_mm:.1f} mm: part of the lesion missed")]:
    tip_mm = np.array([0.0, 0.0])
    target_mm = np.array([tre_mm, 0.0])          # the lesion center, TRE away from the tip
    ax.add_patch(Circle(tip_mm, ablation_radius_mm, facecolor=style.ABLATION_COLOR, alpha=0.25, linewidth=0))
    ax.add_patch(Circle(tip_mm, ablation_radius_mm, facecolor="none", edgecolor=style.ABLATION_COLOR, linewidth=2))
    ax.fill([], [], facecolor=style.ABLATION_COLOR, alpha=0.6, edgecolor=style.ABLATION_COLOR,
            label=f"ablation sphere, {config.ABLATION_DIA_mm:.1f} mm diameter")
    ax.add_patch(Circle(target_mm, lesion_radius_mm, facecolor="none", edgecolor=style.LESION_COLOR, linewidth=2,
                        label=f"lesion, {config.LESION_DIA_mm:.1f} mm diameter"))

    # Shade the part of the lesion that lies outside the ablation sphere.
    grid_x, grid_y = np.meshgrid(np.linspace(-8, 9, 700), np.linspace(-8, 8, 700))
    missed = ((grid_x - target_mm[0]) ** 2 + grid_y ** 2 <= lesion_radius_mm ** 2) & \
             (grid_x ** 2 + grid_y ** 2 > ablation_radius_mm ** 2)
    if missed.any():
        ax.contourf(grid_x, grid_y, missed.astype(float), levels=[0.5, 1.5], colors=[style.LESION_COLOR], alpha=0.75)
        ax.fill([], [], color=style.LESION_COLOR, alpha=0.75, label="lesion part not ablated")

    needle_start_mm = tip_mm + 9 * np.array([-np.sqrt(0.5), np.sqrt(0.5)])
    ax.plot([needle_start_mm[0], tip_mm[0]], [needle_start_mm[1], tip_mm[1]], color=style.ROBOT_COLOR, linewidth=2.5,
            label="needle")
    ax.scatter(*tip_mm, s=45, color=style.ROBOT_COLOR, zorder=5)
    ax.scatter(*target_mm, s=170, marker="*", color=style.LESION_COLOR, edgecolor="white", linewidth=0.6, zorder=6,
               label="target (lesion center)")
    ax.annotate("", xy=target_mm, xytext=tip_mm,
                arrowprops=dict(arrowstyle="-|>", color=style.TEXT_COLOR, lw=1.2, shrinkA=3, shrinkB=6))
    ax.text(tre_mm / 2, -0.3, "TRE", fontsize=9, color=style.TEXT_COLOR, ha="center", va="top")
    ax.text(-0.3, -0.4, "tip", fontsize=9, color=style.ROBOT_COLOR, ha="right", va="top")

    # Distance from the tip to the farthest lesion point, drawn below the ablation sphere.
    far_point_x_mm = tre_mm + lesion_radius_mm
    dimension_y_mm = -ablation_radius_mm - 1.2
    for x_mm in (0.0, far_point_x_mm):
        ax.plot([x_mm, x_mm], [dimension_y_mm, -0.3], ":", color=style.GUIDE_COLOR, linewidth=1)
    ax.annotate("", xy=(far_point_x_mm, dimension_y_mm), xytext=(0, dimension_y_mm),
                arrowprops=dict(arrowstyle="<|-|>", color=style.GUIDE_COLOR, lw=1, shrinkA=0, shrinkB=0))
    ax.text(far_point_x_mm / 2, dimension_y_mm - 0.4, f"TRE + lesion radius = {far_point_x_mm:.1f} mm", fontsize=8.5,
            color=style.TEXT_COLOR, ha="center", va="top")
    ax.set_aspect("equal")
    ax.set_xlim(-8, 9)
    ax.set_ylim(-9.5, 8)
    ax.set_xlabel("in the plane through the tip and the target (mm)")
    ax.set_ylabel("mm")
    ax.set_title(title)

# One legend for both panels, below them (panel (b) has every entry).
handles, labels = axes[1].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=2)
fig.legend(handles, labels, loc="lower center", ncol=3)
style.save_figure(fig, "task4_max_error")
