import numpy as np
from matplotlib.patches import Circle
import config
import plot_style as style
from plot_style import plt
from max_targeting_error import max_targeting_error_mm
import random
import registration
import geometry

rng = np.random.default_rng(config.RANDOM_SEED)
true_markers_mri = config.MARKERS_ROB_mm
max_tre = max_targeting_error_mm(config.ABLATION_DIA_mm, config.LESION_DIA_mm)

center = config.PROSTATE_CENTER_ROB_mm
R = config.PROSTATE_RADIUS_mm
u = geometry.normalize(center - np.mean(true_markers_mri, axis=0))
best, worst = center - R * u, center + R * u

sigma = np.linspace(0, 3.0, 61)
best_p95, worst_p95 = [], []
best_mean, worst_mean = [], []
n_trials = 10000

for s in sigma:
    TRE_best, TRE_worst = [], []
    for i in range(n_trials):
        noisy_markers = true_markers_mri + rng.normal(0, s, size=(3,3))
        F = registration.mri_to_robot_transform(noisy_markers[0], noisy_markers[1], noisy_markers[2])
        TRE_best.append(np.linalg.norm(geometry.apply_transform(F, best) - best))
        TRE_worst.append(np.linalg.norm(geometry.apply_transform(F, worst) - worst))
    best_p95.append(np.percentile(TRE_best, 95))
    worst_p95.append(np.percentile(TRE_worst, 95))
    best_mean.append(np.mean(TRE_best))
    worst_mean.append(np.mean(TRE_worst))

max_MLE = sigma[np.array(worst_p95) <= max_tre][-1]
print(f"Best target:  {np.round(best, 2)} mm")
print(f"Worst target: {np.round(worst, 2)} mm")
print(f"maxMLE (95th percentile <= {max_tre:.1f} mm): {max_MLE:.2f} mm")

# 4. Plotta och spara med gruppens plot_style
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(sigma, worst_p95, color=style.LESION_COLOR, label="$p_{\\text{worst}}$ (95th %)")
ax.plot(sigma, worst_mean, "--", color=style.LESION_COLOR, label="$p_{\\text{worst}}$ (mean)")
ax.plot(sigma, best_p95, color=style.ROBOT_COLOR, label="$p_{\\text{best}}$ (95th %)")
ax.plot(sigma, best_mean, "--", color=style.ROBOT_COLOR, label="$p_{\\text{best}}$ (mean)")
ax.axhline(max_tre, color=style.ABLATION_COLOR, linestyle=":", linewidth=1.8, label=f"maxTRE ({max_tre:.1f} mm)")
ax.axvline(max_MLE, color=style.GUIDE_COLOR, linestyle="--", label=f"maxMLE = {max_MLE:.2f} mm")

ax.set_xlabel("Marker localization error, MLE, $\\sigma$ (mm)")
ax.set_ylabel("Target Registration Error, TRE (mm)")
ax.set_title("TRE vs. MLE")
ax.legend(loc="upper left")
style.save_figure(fig, "task7_error_sim")