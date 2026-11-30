import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from matplotlib import cm, colors

# ----------------- user settings -----------------
CSV_PATH = r"C:\Users\Julian\Downloads\sim_1_final\floe_trajectories_all.csv"
TIME_H   = 3600
L        = 20.0
ARROW_LEN = 1.5
CMAP     = "viridis"
DPI      = 200
HOURS_TO_PLOT = [0, 12]
SAVE_PATH = "sim_1_arrangement_h0_h12.png"
AXIS_FONT = 26
TICK_FONT = 22
TITLE_FONT = 26

plt.rcParams.update({
    "legend.frameon":     False,
    "font.family":        "serif",
    "mathtext.fontset":   "cm",           # matches LaTeX Computer Modern
    "axes.linewidth":     0.8,
    "lines.linewidth":    1.1,
    "grid.linewidth":     0.5,
    "grid.alpha":         0.35,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          True,
    "ytick.right":        True,
})

# --- color / arrow scaling controls (tune these) ---
SHARED_COLOR_SCALE = True      # True  -> one colorbar on the right (comparable panels)
                               # False -> each panel gets its own colorbar (max contrast)
NORM_TYPE     = "log"          # "linear" | "power" | "log"
VMAX_PERCENTILE = 99.0         # clip top outliers (use 100 to disable)
VMIN_PERCENTILE = 1.0          # floor; MUST be >0 when NORM_TYPE=="log"
COLOR_POWER   = 0.5            # only used when NORM_TYPE=="power"; <1 expands low end
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

frames = []
for h in HOURS_TO_PLOT:
    t = h * TIME_H
    f = df[np.isclose(df["time_s"], t)].copy()
    if f.empty:
        raise ValueError(f"No rows at time_s={t}")
    frames.append(f)

speeds_per_frame = [np.hypot(f["vx"].values, f["vy"].values) for f in frames]
all_speed = np.concatenate(speeds_per_frame)

def _vmax(s):
    return s.max() if VMAX_PERCENTILE >= 100 else np.percentile(s, VMAX_PERCENTILE)

def _vmin(s, vmax):
    v = np.percentile(s, VMIN_PERCENTILE) if VMIN_PERCENTILE > 0 else 0.0
    if NORM_TYPE == "log":
        v = max(v, vmax * 1e-4)     # LogNorm requires positive vmin
    return v

def make_norm(vmin, vmax):
    vmax = max(vmax, vmin * 1.001 + 1e-12)
    if NORM_TYPE == "log":
        return colors.LogNorm(vmin=max(vmin, 1e-12), vmax=vmax, clip=True)
    if NORM_TYPE == "power":
        return colors.PowerNorm(gamma=COLOR_POWER, vmin=vmin, vmax=vmax, clip=True)
    return colors.Normalize(vmin=vmin, vmax=vmax, clip=True)

cmap = plt.get_cmap(CMAP)

if SHARED_COLOR_SCALE:
    vmax_global = _vmax(all_speed)
    vmin_global = _vmin(all_speed, vmax_global)
    norm_shared = make_norm(vmin_global, vmax_global)
    norms = [norm_shared, norm_shared]
    arrow_scales = [vmax_global / ARROW_LEN, 0.005] * 2
else:
    norms, arrow_scales = [], []
    for s in speeds_per_frame:
        vm = _vmax(s)
        norms.append(make_norm(_vmin(s, vm), vm))
        arrow_scales.append(vm / ARROW_LEN if vm > 0 else 1.0)

Lx = Ly = L
period = 2 * L


def draw_frame(ax, frame, norm, arrow_scale):
    speed = np.hypot(frame["vx"].values, frame["vy"].values)

    patches, facecolors = [], []
    for x, y, r, s in zip(frame["x"], frame["y"], frame["radius"], speed):
        for dx in (-period, 0.0, period):
            for dy in (-period, 0.0, period):
                cx, cy = x + dx, y + dy
                if (cx + r >= -Lx) and (cx - r <= Lx) and (cy + r >= -Ly) and (cy - r <= Ly):
                    patches.append(Circle((cx, cy), r))
                    facecolors.append(cmap(norm(s)))
    ax.add_collection(
        PatchCollection(patches, facecolors=facecolors, edgecolors="k", linewidths=0.4)
    )

    for x, y, vx, vy, r in zip(frame["x"], frame["y"],
                               frame["vx"], frame["vy"], frame["radius"]):
        for dx in (-period, 0.0, period):
            for dy in (-period, 0.0, period):
                cx, cy = x + dx, y + dy
                if (cx + r >= -Lx) and (cx - r <= Lx) and (cy + r >= -Ly) and (cy - r <= Ly):
                    ax.quiver(cx, cy, vx, vy,
                              angles="xy", scale_units="xy", scale=arrow_scale,
                              color="k", width=0.003, pivot="tail")

    ax.set_xlim(-Lx, Lx)
    ax.set_ylim(-Ly, Ly)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=AXIS_FONT)
    ax.set_ylabel("y", fontsize=AXIS_FONT)
    ax.tick_params(axis="both", labelsize=TICK_FONT)


fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.subplots_adjust(left=0.06, right=0.88, bottom=0.08, top=0.92, wspace=0.20)

for ax, f, h, nrm, sc in zip(axes, frames, HOURS_TO_PLOT, norms, arrow_scales):
    draw_frame(ax, f, nrm, sc)
    ax.set_title(f"Floe Arrangement at t = {h} h", fontsize=TITLE_FONT)

if SHARED_COLOR_SCALE:
    cbar_ax = fig.add_axes([0.905, 0.08, 0.018, 0.84])
    sm = cm.ScalarMappable(norm=norms[0], cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("speed", fontsize=AXIS_FONT)
    cbar.ax.tick_params(labelsize=TICK_FONT)
else:
    for ax, nrm in zip(axes, norms):
        sm = cm.ScalarMappable(norm=nrm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("speed", fontsize=AXIS_FONT)
        cbar.ax.tick_params(labelsize=TICK_FONT)

if SAVE_PATH:
    fig.savefig(SAVE_PATH, dpi=DPI, bbox_inches="tight")

plt.show()