import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv_path = # your csv path

data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
with open(csv_path, "r") as f:
    header_line = f.readline().strip()
col_names = header_line.split(",")
col_idx = {name:i for i,name in enumerate(col_names)}

FS = 10

plt.rcParams.update({
    "font.size":          FS,
    "axes.titlesize":     FS,
    "axes.labelsize":     FS,
    "xtick.labelsize":    FS,
    "ytick.labelsize":    FS,
    "legend.fontsize":    0.70 * FS,
    "legend.frameon":     False,
    "font.family":        "serif",
    "mathtext.fontset":   "cm",
    "axes.linewidth":     0.8,
    "lines.linewidth":    1.1,
    "grid.linewidth":     0.5,
    "grid.alpha":         0.35,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          True,
    "ytick.right":        True,
})

TEXTWIDTH_IN = 6.06
HEIGHT_IN    = 3.3

t = data[:, col_idx["t"]]

Vnum = data[:, col_idx["V_num"]]
V_base_o = data[:, col_idx["V_base_o"]]
up41_w   = data[:, col_idx["up41_w"]]
up41_o   = data[:, col_idx["up41_o"]]
best_up41= data[:, col_idx["up41_best"]]
up42_o   = data[:, col_idx["up42_o"]]
up42_w   = data[:, col_idx["up42_w"]]
up42_best= data[:, col_idx["up42_best"]]

lo41_w   = data[:, col_idx["lo41_w"]]
lo41_o   = data[:, col_idx["lo41_o"]]
best_lo41= data[:, col_idx["lo41_best"]]
lo42_o   = data[:, col_idx["lo42_o"]]
lo42_w   = data[:, col_idx["lo42_w"]]
lo42_best= data[:, col_idx["lo42_best"]]

t = t / 3600.0
fig, (axL, axR) = plt.subplots(
    1, 2, figsize=(TEXTWIDTH_IN, HEIGHT_IN),
    gridspec_kw=dict(wspace=0.28),
)
V0 = Vnum[0]

# Plot lines and capture handles on axL
l_num, = axL.plot(t, 100 * Vnum / V0, "k-", lw=1.6, label="Numerical")
l_vth, = axL.plot(t, 100 * V_base_o / V0, ":", color="teal", lw=1.8, label=r"$V_{th}$")

l_up_w, = axL.plot(t, 100 * up41_w / V0, "-", color="slateblue", lw=1.0, label=r"$V^u_1$, $U=w$")
l_up_o, = axL.plot(t, 100 * up41_o / V0, "-", color="seagreen", lw=1.2, label=r"$V^u_1$, $U=u_o$")
l_up_star, = axL.plot(t, 100 * best_up41 / V0, "-", color="darkorange", lw=1.8, label=r"$V^u_1$, $U=U_\ast$")

l_upE_o, = axL.plot(t, 100 * up42_o / V0, "-.", color="firebrick", lw=1.5, label=r"$V_{th}+E_U^{fore}$, $U=u_o$")
l_upE_w, = axL.plot(t, 100 * up42_w / V0, "-.", color="cyan", lw=1.5, label=r"$V_{th}+E_U^{fore}$, $U=w$")
l_upE_star, = axL.plot(t, 100 * up42_best / V0, "-.", color="pink", lw=1.5, label=r"$V_{th}+E_U^{fore}$, $U=U_\ast$")

l_lo_w, = axL.plot(t, 100 * lo41_w / V0, "--", color="slateblue", lw=0.9, label=r"$V^l_1$, $U=w$")
l_lo_o, = axL.plot(t, 100 * lo41_o / V0, "--", color="seagreen", lw=1.0, label=r"$V^l_1$, $U=u_o$")
l_lo_star, = axL.plot(t, 100 * best_lo41 / V0, "--", color="darkorange", lw=1.1, label=r"$V^l_1$, $U=U_\ast$")

l_loE_o, = axL.plot(t, 100 * lo42_o / V0, ":", color="firebrick", lw=1.0, label=r"$V_{th}-E_U^{fore}$, $U=u_o$")
l_loE_w, = axL.plot(t, 100 * lo42_w / V0, ":", color="cyan", lw=1.5, label=r"$V_{th}-E_U^{fore}$, $U=w$")
l_loE_star, = axL.plot(t, 100 * lo42_best / V0, ":", color="pink", lw=1.5, label=r"$V_{th}-E_U^{fore}$, $U=U_\ast$")

# Replicate plotting on axR without capturing handles
def draw_ax(ax):
    ax.plot(t, 100 * Vnum / V0, "k-", lw=1.6)
    ax.plot(t, 100 * V_base_o / V0, ":", color="teal", lw=1.8)
    ax.plot(t, 100 * up41_w / V0, "-", color="slateblue", lw=1.0)
    ax.plot(t, 100 * up41_o / V0, "-", color="seagreen", lw=1.2)
    ax.plot(t, 100 * best_up41 / V0, "-", color="darkorange", lw=1.8)
    ax.plot(t, 100 * up42_o / V0, "-.", color="firebrick", lw=1.5)
    ax.plot(t, 100 * up42_w / V0, "-.", color="cyan", lw=1.5)
    ax.plot(t, 100 * up42_best / V0, "-.", color="pink", lw=1.5)
    ax.plot(t, 100 * lo41_w / V0, "--", color="slateblue", lw=0.9)
    ax.plot(t, 100 * lo41_o / V0, "--", color="seagreen", lw=1.0)
    ax.plot(t, 100 * best_lo41 / V0, "--", color="darkorange", lw=1.1)
    ax.plot(t, 100 * lo42_o / V0, ":", color="firebrick", lw=1.0)
    ax.plot(t, 100 * lo42_w / V0, ":", color="cyan", lw=1.5)
    ax.plot(t, 100 * lo42_best / V0, ":", color="pink", lw=1.5)
    ax.set_xlabel("Time (h)", fontsize=FS)
    ax.set_xlim(0, t[-1])
    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", which="major", labelsize=FS)

draw_ax(axR)

axL.set_ylabel(r"% of $V(0)$", fontsize=FS)
axL.set_ylim(0, 500)
axL.set_title("Volume bounds", fontsize=FS)

axR.set_ylim(-3, 132)
axR.set_ylabel(r"% of $V(0)$", fontsize=FS)
axR.set_title(r"Zoomed in: Sharper volume bounds", fontsize=FS)

# Disable default legends
axL.legend().remove()
axR.legend().remove()

# --------------------------
# 5 INDEPENDENT LEGEND COLUMNS
# --------------------------
col1_handles = [l_num, l_vth]
col1_labels  = ["Numerical", r"$V_{th}$"]

col2_handles = [l_up_w, l_up_o, l_up_star]
col2_labels  = [r"$V^u_1$, $U=w$", r"$V^u_1$, $U=u_o$", r"$V^u_1$, $U=U_\ast$"]

col3_handles = [l_upE_o, l_upE_w, l_upE_star]
col3_labels  = [r"$V^u_2$, $U=u_o$", r"$V^u_2$, $U=w$", r"$V^u_2$, $U=U_\ast$"]

col4_handles = [l_lo_w, l_lo_o, l_lo_star]
col4_labels  = [r"$V^l_1$, $U=w$", r"$V^l_1$, $U=u_o$", r"$V^l_1$, $U=U_\ast$"]

col5_handles = [l_loE_o, l_loE_w, l_loE_star]
col5_labels  = [r"$V^l_2$, $U=u_o$", r"$V^l_2$, $U=w$", r"$V^l_2$, $U=U_\ast$"]

# Use figure coordinates to move the legend block well below the plots
# 5 columns, anchored at bottom-left of figure
legend_y_fig = -0.065   # further below the axes
col_x0_fig   = 0.015
col_w_fig    = 0.197    # width per column

def add_legend_col(fig, handles, labels, x0_fig, y_fig):
    leg = fig.legend(
        handles, labels,
        loc="lower left",
        bbox_to_anchor=(x0_fig, y_fig),
        bbox_transform=fig.transFigure,
        frameon=False,
        handlelength=1.5,
        labelspacing=0.22,
        handletextpad=0.5,
        borderaxespad=0.0,
        fontsize = 0.9 * FS,
    )
    return leg

add_legend_col(fig, col1_handles, col1_labels, col_x0_fig + 0 * col_w_fig, legend_y_fig)
add_legend_col(fig, col2_handles, col2_labels, col_x0_fig + 1 * col_w_fig, legend_y_fig)
add_legend_col(fig, col3_handles, col3_labels, col_x0_fig + 2 * col_w_fig, legend_y_fig)
add_legend_col(fig, col4_handles, col4_labels, col_x0_fig + 3 * col_w_fig, legend_y_fig)
add_legend_col(fig, col5_handles, col5_labels, col_x0_fig + 4 * col_w_fig, legend_y_fig)

fig.suptitle("Ice volume and bounds as percentage of initial volume", fontsize=FS + 1, y=0.995)

# Increase bottom margin significantly so legends are not clipped
fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.26)

fig.savefig("sim_2_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("[ok] sim_2_final.png")
