"""
run_task5_needle_calibration.py - Task 5 figure: the needle calibration recovered from simulated M4
observations against the simulation's ground truth. (a) The bend seen looking down the recovered
central line: the true spiral and the recovered bends b_k = p_k - t_k m. (b) Deflection against
insertion depth: 0.001 depth^2, the recovered deflections, and the fitted k depth^power.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
import plot_style as style
from plot_style import plt
from geometry import apply_transform
from registration import mri_to_robot_transform
from needle_calibration import calibrate_needle
from tests.needle_simulation import simulate_observations, simulate_tip_rob, lateral_axes

depths_mm = config.CALIBRATION_DEPTHS_mm
markers_mri_mm, m4_mri_mm = simulate_observations(depths_mm)
m, angle_deg, deflections_mm, k, power = calibrate_needle(depths_mm, markers_mri_mm, m4_mri_mm)
print(f"central angle {angle_deg:.6f} deg, deflection = {k:.6f} * depth^{power:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

# (a) Bends projected on two axes perpendicular to the recovered central line.
e1, e2 = lateral_axes(m)
dense_mm = np.linspace(0, depths_mm.max() + 1, 600)
true_bends = simulate_tip_rob(dense_mm) - dense_mm[:, None] * m
tips_rob_mm = apply_transform(mri_to_robot_transform(*markers_mri_mm), m4_mri_mm)
recovered_bends = tips_rob_mm - depths_mm[:, None] * m
ax = axes[0]
ax.plot(true_bends @ e1, true_bends @ e2, color=style.GUIDE_COLOR, linewidth=1.2, label="true bend (simulation)")
ax.scatter(recovered_bends @ e1, recovered_bends @ e2, s=45, color=style.TIP_MARKER_COLOR, zorder=5,
           label="recovered bend $p_k - t_k m$")
for t_mm, b in zip(depths_mm, recovered_bends):
    ax.annotate(f"{t_mm:.0f} mm", (b @ e1, b @ e2), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
ax.scatter(0, 0, marker="+", s=80, color=style.ROBOT_COLOR, zorder=6, label="central line")
ax.set_aspect("equal")
ax.set_xlabel("lateral axis 1 (mm)")
ax.set_ylabel("lateral axis 2 (mm)")
ax.set_title(f"(a) Looking down the central line, {angle_deg:.4f} deg from robot z")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)   # below, so it does not hide the spiral

# (b) Deflection against depth.
ax = axes[1]
ax.plot(dense_mm, config.DEFLECTION_COEFF_per_mm * dense_mm ** 2, color=style.GUIDE_COLOR, linewidth=2.5,
        label=f"true: {config.DEFLECTION_COEFF_per_mm} depth$^2$")
ax.plot(dense_mm, k * dense_mm ** power, "--", color=style.TIP_MARKER_COLOR, linewidth=1.2,
        label=f"fitted: {k:.6f} depth$^{{{power:.4f}}}$")
ax.scatter(depths_mm, deflections_mm, s=45, color=style.TIP_MARKER_COLOR, zorder=5, label="recovered deflections")
ax.set_xlabel("insertion depth (mm)")
ax.set_ylabel("lateral deflection (mm)")
ax.set_title("(b) Deflection against insertion depth")
ax.legend(loc="upper left")

fig.tight_layout(w_pad=2)
style.save_figure(fig, "task5_needle_calibration")
