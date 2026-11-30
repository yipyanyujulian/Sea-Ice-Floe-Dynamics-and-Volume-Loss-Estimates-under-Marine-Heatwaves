import numpy as np
import matplotlib.pyplot as plt

# -------------------------- CONFIG --------------------------
csv_path = r"C:\Users\Julian\Downloads\sim_1_final\timeseries_revised_constant_T_uw_equal_fE0.csv"

TEXTWIDTH_IN = 6.06
FIG_WIDTH_IN = 0.85 * TEXTWIDTH_IN
FS  = 10
dpi = 300

plt.rcParams.update({
    "font.size":          FS,
    "axes.titlesize":     FS,
    "axes.labelsize":     FS,
    "xtick.labelsize":    FS,
    "ytick.labelsize":    FS,
    "legend.fontsize":    FS,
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
t_s = data[:, col_idx["time_s"]]       # raw time in seconds (for integration!)
t_h = t_s / 3600.0                    # hours for plotting
total_volume = data[:, col_idx["total_volume"]]

vol_lower_thm41 = data[:, col_idx["volume_lower_NEW"]]
vol_upper_thm41 = data[:, col_idx["volume_upper_thm41"]]
vol_upper_thm43 = data[:, col_idx["volume_upper_thm43_cor43"]]
vol_fore_lower  = data[:, col_idx["volume_fore_lower"]]
vol_fore_upper  = data[:, col_idx["volume_fore_upper"]]

# ---------------- L2 ERROR CALCULATION (percentage space) ----------------
V0 = total_volume[0]
if V0 <= 0:
    raise ValueError("Initial total volume V0 <= 0, cannot compute percentage error!")

# Convert all curves to PERCENT of V0
y_num = nonneg(total_volume) / V0

curve_dict = {
    r"$V^l$ (Thm4.1 lower)":        nonneg(vol_lower_thm41),
    r"$V^u$ (Thm4.1 upper)":        nonneg(vol_upper_thm41),
    r"$\overline{V}_\mathrm{th}(t)$ (Thm4.3)": nonneg(vol_upper_thm43),
    r"$\overline{V}_\mathrm{th}-E_U^\mathrm{fore}$": nonneg(vol_fore_lower),
    r"$\overline{V}_\mathrm{th}+E_U^\mathrm{fore}$": nonneg(vol_fore_upper),
}

error_results = []
for label, raw_vals in curve_dict.items():
    y_bound = raw_vals / V0
    err = y_bound - y_num
    # L^2 norm over time (integrate in seconds, unit: percentage * sqrt(s))
    l2_sq = np.trapz(err**2, x = t_s)
    l2 = np.sqrt(l2_sq)
    # Optional: max absolute percentage error
    max_abs_err = np.max(np.abs(err))
    error_results.append([label, l2, max_abs_err])

# Print formatted table
print("="*90)
print(f"V0 = {V0:.4e} m^3")
print("L^2 error: ||y_bound - y_num||_{L^2(0,T)}, y = 100 * V / V0")
print(f"Time integral uses t in seconds; units: (% ) * sqrt(sec)")
print("-"*90)
print(f"{'Curve':<45} {'L2 norm (percent · sqrt(s))':>28} {'max |err| (%)':>14}")
print("-"*90)
for lab, l2, me in error_results:
    print(f"{lab:<45} {l2:>28.6f} {me:>14.4f}")
print("="*90)

print("\n% LaTeX table snippet")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{$L^2$ percentage error of volume bounds relative to numerical solution}")
print(r"\begin{tabular}{lrr}")
print(r"\hline")
print(r"Bound & $L^2$ error (\%$\cdot\sqrt{\mathrm{s}}$) & $\max|e|$ (\%) \\")
print(r"\hline")
for lab, l2, me in error_results:
    lab_tex = lab.replace("_", r"\_")
    print(f"{lab_tex} & {l2:.4f} & {me:.4f} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")

