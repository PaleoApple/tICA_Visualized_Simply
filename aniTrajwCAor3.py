import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter 
from deeptime.data import ellipsoids
from deeptime.decomposition import TICA
from sklearn.decomposition import PCA

# 1. Data & Rotation Logic
data_gen = ellipsoids(seed=17)
ftraj_raw = data_gen.map_discrete_to_observations(data_gen.discrete_trajectory(n_steps=400))

# Rotate -45 degrees to align noise vs. signal axes
theta = np.radians(-45)
c, s = np.cos(theta), np.sin(theta)
R = np.array(((c, -s), (s, c)))
ftraj = ftraj_raw @ R.T 

# 2. Fit Models
pca = PCA(n_components=1).fit(ftraj)
pca_proj = pca.transform(ftraj).flatten()

tica_obj = TICA(lagtime=1, dim=1).fit(ftraj, dim=1).fetch_model()
tica_proj = tica_obj.transform(ftraj).flatten()

# 3. Setup Figure 
fig = plt.figure(figsize=(10, 7))
gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], height_ratios=[2, 1], hspace=0.3, wspace=0.2)

ax_traj = fig.add_subplot(gs[0, 0])
ax_tica = fig.add_subplot(gs[0, 1]) # Swapped: now top right
ax_pca = fig.add_subplot(gs[1, 0])  # Swapped: now bottom left

# Static Backgrounds
ax_traj.scatter(ftraj[:, 0], ftraj[:, 1], c='gray', alpha=0.05, s=2)
ax_traj.set_title("Low-Dimensional Trajectory")

# Rolling Plot Artists
line_traj, = ax_traj.plot([], [], 'k-', lw=1, alpha=0.6)
point_traj, = ax_traj.plot([], [], 'ro', ms=8)

# PCA Artists (Vertical Scroll)
line_pca, = ax_pca.plot([], [], color='darkorange', lw=1.5)
point_pca, = ax_pca.plot([], [], 'ro', ms=5)
ax_pca.set_title("PCA (Parses Direction of Maximal Variance)")
ax_pca.set_ylabel("Time (Step)")
ax_pca.set_xlabel("PC 1 Value")

# tICA Artists (Horizontal Scroll)
line_tica, = ax_tica.plot([], [], color='teal', lw=1.5)
point_tica, = ax_tica.plot([], [], 'ro', ms=5)
ax_tica.set_xlabel("Time (Step)")
ax_tica.set_ylabel("tIC 1 Value")
ax_tica.set_title("tICA (Parses Direction of Slowest Mode)")

# 4. Animation Parameters
window_size = 200
history_tail = 15 

def update(i):
    # Calculate rolling window bounds
    window_start = max(0, i - window_size)
    window_end = i + 1
    t_window = np.arange(window_start, window_end)
    
    # Update 2D Trajectory
    tail_start = max(0, i - history_tail)
    line_traj.set_data(ftraj[tail_start:i+1, 0], ftraj[tail_start:i+1, 1])
    point_traj.set_data([ftraj[i, 0]], [ftraj[i, 1]])
    
    # Update PCA (Switched Axes: X = Value, Y = Time)
    line_pca.set_data(pca_proj[window_start:window_end], t_window)
    point_pca.set_data([pca_proj[i]], [i])
    ax_pca.set_ylim(window_start, window_start + window_size)
    ax_pca.set_xlim(pca_proj.min(), pca_proj.max())
    # Invert y-axis so the newest data appears at the top
    ax_pca.invert_yaxis()
    
    # Update tICA (Top Right - Horizontal Scroll)
    line_tica.set_data(t_window, tica_proj[window_start:window_end])
    point_tica.set_data([i], [tica_proj[i]])
    ax_tica.set_xlim(window_start, window_start + window_size)
    ax_tica.set_ylim(tica_proj.min(), tica_proj.max())
    
    return line_traj, point_traj, line_pca, point_pca, line_tica, point_tica

ani = FuncAnimation(fig, update, frames=len(ftraj), interval=20, blit=False)

ani.save('animation.gif', writer='pillow', fps=30)
plt.show()
