"""
run_task6_marker_localization.py - Task 6 figure: for each case and each gradient axis, the scanner's
projection, the fitted model (three sphere profiles on a background), and where the predicted and
the localized markers fall on that axis.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import config
import plot_style as style
from plot_style import plt
from marker_localization import load_projections, localize_markers, profile_residuals

fig, axes = plt.subplots(len(config.MARKER_TEST_CASES), 3, figsize=(10, 9.5), sharey=True)
for row, case in enumerate(config.MARKER_TEST_CASES):
    path = os.path.join(config.MARKER_DATA_DIR, case["file"])
    position_mm, profiles = load_projections(path)
    markers, info = localize_markers(path)
    model = (profile_residuals(markers, position_mm, profiles)[0] + profiles.T.ravel()).reshape(3, -1)
    errors_mm = np.linalg.norm(markers - case["true_markers_mri_mm"], axis=1)
    print(f"{case['name']}: marker errors {np.round(errors_mm, 2)} mm")
    for axis in range(3):
        ax = axes[row, axis]
        ax.plot(position_mm, profiles[:, axis], color=style.GUIDE_COLOR, linewidth=1, label="scanner projection")
        ax.plot(position_mm, model[axis], color=style.ROBOT_COLOR, linewidth=1.2, label="fitted model")
        for i in range(3):
            ax.axvline(case["true_markers_mri_mm"][i, axis], color=style.MARKER_COLORS[i], linestyle=":", linewidth=1.2)
            ax.scatter(markers[i, axis], 1.08 - 0.07 * i, marker="v", s=30, color=style.MARKER_COLORS[i], zorder=5,
                       label=f"{config.MARKER_NAMES[i]} localized" if axis == 0 else None)
        ax.set_xlim(-125, 125)
        ax.set_ylim(-0.05, 1.15)
        if row == 0:
            ax.set_title(f"{'XYZ'[axis]} gradient")
        if row == len(config.MARKER_TEST_CASES) - 1:
            ax.set_xlabel("position (mm)")
    axes[row, 0].set_ylabel(f"{case['name'].split(':')[0]}\nsignal (0-1)")
    axes[row, 2].text(1.02, 0.5, f"{case['name'].split(': ')[1]}\nmax error {errors_mm.max():.1f} mm",
                      transform=axes[row, 2].transAxes, fontsize=8.5, va="center")

handles, labels = axes[0, 0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color=style.GUIDE_COLOR, linestyle=":"))
labels.append("predicted marker positions (dotted, marker colors)")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(handles, labels, loc="lower center", ncol=3)
style.save_figure(fig, "task6_marker_localization")
