import numpy as np
import matplotlib.pyplot as plt

# -------------------------- CONFIG --------------------------
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- CONFIG --------------------------
csv_path = r"C:\Users\Julian\Downloads\sim_1_final\timeseries_revised_constant_T_uw_equal_fE0.csv"

# Inserted at 0.85\textwidth.  A4 with 28 mm margins -> textwidth 154 mm
# (~6.06 in)  =>  figure is 0.85 * 6.06 ~= 5.15 in wide.
TEXTWIDTH_IN = 6.06
FIG_WIDTH_IN = 0.85 * TEXTWIDTH_IN       # ~5.15 in
FS  = 10                                 # one size for labels/ticks/legend
dpi = 300                                # print-grade at true scale

plt.rcParams.update({
    "font.size":          FS,
    "axes.titlesize":     FS,
    "axes.labelsize":     FS,
    "xtick.labelsize":    FS,
    "ytick.labelsize":    FS,
    "legend.fontsize":    FS,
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
# ------------------------------------------------------------
# ------------------------------------------------------------

def nonneg(arr):
    """Set all negative entries to zero."""
    return np.clip(arr, 0.0, None)

# Load CSV
data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
with open(csv_path, "r") as f:
    header_line = f.readline().strip()
col_names = header_line.split(",")
col_idx = {name:i for i,name in enumerate(col_names)}

# Extract columns
t = data[:, col_idx["time_s"]] / 3600
total_volume = data[:, col_idx["total_volume"]]
vol_lower_thm41 = data[:, col_idx["volume_lower_NEW"]]
vol_upper_thm41 = data[:, col_idx["volume_upper_thm41"]]
vol_upper_thm43 = data[:, col_idx["volume_upper_thm43_cor43"]]
vol_fore_lower = data[:, col_idx["volume_fore_lower"]]
vol_fore_upper = data[:, col_idx["volume_fore_upper"]]

r_largest = data[:, col_idx["radius_largest"]]
r_smallest = data[:, col_idx["radius_smallest"]]
r_ana_largest = data[:, col_idx["analytical_radius_largest"]]
r_ana_smallest = data[:, col_idx["analytical_radius_smallest"]]

h_largest = data[:, col_idx["height_largest"]]
h_smallest = data[:, col_idx["height_smallest"]]
h_ana = data[:, col_idx["analytical_height"]]

speed_largest = data[:, col_idx["speed_largest"]]
speed_smallest = data[:, col_idx["speed_smallest"]]

conc = data[:, col_idx["concentration"]]
conc_ana = data[:, col_idx["analytical_concentration"]]

'''
# -------------------------- Plot 1: Radius --------------------------
fig_r, ax_r = plt.subplots(figsize=(10, 6))
ax_r.plot(t, nonneg(r_largest),  'b-', linewidth=2, label="Largest floe")
ax_r.plot(t, nonneg(r_smallest), 'g-', linewidth=2, label="Smallest floe")
ax_r.plot(t, nonneg(r_ana_largest),  'b--', linewidth=1.2, alpha=0.6, label="Analytical (largest)")
ax_r.plot(t, nonneg(r_ana_smallest), 'g--', linewidth=1.2, alpha=0.6, label="Analytical (smallest)")
ax_r.set_xlabel("Time (s)"); ax_r.set_ylabel("Radius")
ax_r.set_title("Radius Evolution — Largest vs Smallest Initial Floe")
ax_r.legend(); ax_r.grid()
fig_r.savefig("radius_constant_drag_coeff_ex1_setting.png", dpi=dpi, bbox_inches="tight")
plt.close(fig_r)

# -------------------------- Plot 2: Height --------------------------
fig_h, ax_h = plt.subplots(figsize=(10, 6))
ax_h.plot(t, nonneg(h_largest),  'b-', linewidth=2, label="Largest floe")
ax_h.plot(t, nonneg(h_smallest), 'g-', linewidth=2, label="Smallest floe")
ax_h.plot(t, nonneg(h_ana), 'k--', linewidth=1.2, alpha=0.7, label="Analytical (idealized, $U_\mathrm{eff}=U_\mathrm{min}$)")
ax_h.set_xlabel("Time (s)"); ax_h.set_ylabel("Height")
ax_h.set_title("Height Evolution — Largest vs Smallest Initial Floe (AB2 melting)")
ax_h.legend(); ax_h.grid()
fig_h.savefig("height_constant_drag_coeff_ex1_setting.png", dpi=dpi, bbox_inches="tight")
plt.close(fig_h)
'''
# -------------------------- Plot3: Volume (FIXED MATHTEXT) --------------------------
# ---------------------- Plot3: Volume ----------------------
fig_v, ax_v = plt.subplots(figsize=(FIG_WIDTH_IN, 0.68 * FIG_WIDTH_IN))

ax_v.plot(t, nonneg(total_volume),
          color="black", lw=1.6, label="Numerical")
ax_v.plot(t, nonneg(vol_lower_thm41),
          color="tab:blue", ls="-.", lw=1.0, label=r"$V^l_1$")
ax_v.plot(t, nonneg(vol_upper_thm41),
          color="tab:blue", ls=":",  lw=1.0, label=r"$V^u_1$")
ax_v.plot(t, nonneg(vol_upper_thm43),
          color="purple", lw=1.2, label=r"$V_\mathrm{th}$")
ax_v.plot(t, nonneg(vol_fore_lower),
          color="seagreen", ls="--", lw=1.1,
          label=r"$V^l_2$")
ax_v.plot(t, nonneg(vol_fore_upper),
          color="firebrick", ls="--", lw=1.1,
          label=r"$V^u_2$")

ax_v.set_xlabel("Time (h)")
ax_v.set_ylabel(r"Total volume (m$^3$)")
ax_v.set_title("Total ice volume and bounds")
ax_v.set_xlim(0, t[-1])
ax_v.grid(True)
ax_v.legend(loc="upper right", ncol=1,
            handlelength=1.6, labelspacing=0.3, borderaxespad=0.4)

fig_v.tight_layout()
fig_v.savefig("volume_constant_drag_coeff_ex1_setting.png",
              dpi=dpi, bbox_inches="tight")
plt.close(fig_v)

# -------------------------- Plot4: Concentration --------------------------
fig_c, ax_c = plt.subplots(figsize=(8, 5))
ax_c.plot(t, nonneg(conc), label="Numerical")
ax_c.plot(t, nonneg(conc_ana), "r--", label="Analytical")
ax_c.set_xlabel("Time (h)"); ax_c.set_ylabel("Concentration")
ax_c.set_title("Ice concentration (constant ocean current)")
ax_c.legend(); ax_c.grid()
fig_c.savefig("concentration_constant_drag_coeff_ex1_setting.png", dpi=dpi, bbox_inches="tight")
plt.close(fig_c)
'''
# -------------------------- Plot5: Speed --------------------------
fig_s, ax_s = plt.subplots(figsize=(10, 6))
ax_s.plot(t, nonneg(speed_largest),  label="Largest floe")
ax_s.plot(t, nonneg(speed_smallest), label="Smallest floe")
ax_s.set_xlabel("Time (s)"); ax_s.set_ylabel("Speed")
ax_s.set_title("Speed of largest and smallest floes over time")
ax_s.legend(); ax_s.grid()
fig_s.savefig("speed_constant_drag_coeff_ex1_setting.png", dpi=dpi, bbox_inches="tight")
plt.close(fig_s)
'''
print("✅ All figures re-generated from CSV!")
