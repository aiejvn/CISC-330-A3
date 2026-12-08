import numpy as np
import config, kinematics, geometry
import plot_style as style
from plot_style import plt

targets = np.array([
    [-10.0, -50.0, 55.0], #T1
    [10.0, -60.0, 55.0], #T2
    [10.0, -55.0, 40.0], #T3
])
names = ["T1", "T2", "T3"]

t_mm, theta_deg, d_mm = kinematics.inverse_kinematics(targets)
tips = np.array([kinematics.forward_kinematics(t, th, d) for t, th, d in zip(t_mm, theta_deg, d_mm)])
print("Max FK error (mm):", np.max(np.linalg.norm(tips - targets, axis=1)))
moved_markers = []
for i, name in enumerate(names):
    F_rod_from_ee = kinematics.end_effector_pose(t_mm[i], theta_deg[i])
    m_new = geometry.apply_transform(F_rod_from_ee, config.MARKERS_ROB_mm)
    moved_markers.append(m_new)
    print(f"{name} {targets[i]} -> t_{t_mm[i]:.2f} mm, theta={theta_deg[i]:.2f} degrees, d={d_mm[i]:.2f} mm")
    print(f"      Predicted M1, M2, M3:\n{np.round(m_new, 2)}\n")

fig = plt.figure(figsize=(10,8))
configs=[("Home", 0.0, 0.0, 0.0, None, config.MARKERS_ROB_mm)] + [
    (names[i], t_mm[i], theta_deg[i], d_mm[i], targets[i], moved_markers[i]) for i in range(3)
]

u_s, v_s = np.mgrid[0:2*np.pi:20j, 0:np.pi:12j]
cx, cy, cz = config.PROSTATE_CENTER_ROB_mm
R = config.PROSTATE_RADIUS_mm
xs = cx + R * np.cos(u_s) * np.sin(v_s)
ys = cy + R * np.sin(u_s) * np.sin(v_s)
zs = cz + R * np.cos(v_s)

for idx, (label, t, th, d, tgt, m_pts) in enumerate(configs):
    ax = fig.add_subplot(2, 2, idx + 1, projection="3d")
    ax.plot_surface(xs, ys, zs, color=style.PROSTATE_COLOR, alpha=0.25, linewidth=0)
    ax.scatter(*targets.T, color=style.LESION_COLOR, s=25, label="Lesions")

    
    ax.plot([0, 0], [0, 0], [-110, 90], "--", color=style.GUIDE_COLOR, linewidth=1.2)
    ctr = np.array([0.0, 0.0, t])
    tip = kinematics.forward_kinematics(t, th, d)
    ax.plot([ctr[0], tip[0]], [ctr[1], tip[1]], [ctr[2], tip[2]], color=style.ROBOT_COLOR, linewidth=2.2, label="Needle")

    
    for m_i in range(3):
        ax.scatter(*m_pts[m_i], color=style.MARKER_COLORS[m_i], s=35)

    style.equal_3d_axes(ax, np.vstack([config.MARKERS_ROB_mm, targets, [[-35, -90, -110], [35, 20, 90]]]), "rob")
    ax.view_init(elev=20, azim=-50)
    ax.set_title(f"{label}: t={t:.1f} mm, $\\theta$={th:.1f}°, d={d:.1f} mm")

plt.tight_layout()
style.save_figure(fig, "task8_phantom_3d")
