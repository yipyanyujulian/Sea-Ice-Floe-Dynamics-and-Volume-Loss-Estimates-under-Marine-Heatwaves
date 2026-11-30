import numpy as np
import matplotlib.pyplot as plt

# -------------------------- CONFIG --------------------------
csv_path = # your csv path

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

# Extract columns matching your plotting code
t_s = data[:, col_idx["t"]]       # raw time in seconds for integration
t_h = t_s / 3600.0
Vnum = data[:, col_idx["V_num"]]

V_base_o = data[:, col_idx["V_base_o"]]
up41_w   = data[:, col_idx["up41_w"]]
up41_o   = data[:, col_idx["up41_o"]]
best_up41= data[:, col_idx["up41_best"]]
up42_o   = data[:, col_idx["up42_o"]]
up42_w   = data[:, col_idx["up42_w"]]
up42_best   = data[:, col_idx["up42_best"]]

lo41_w   = data[:, col_idx["lo41_w"]]
lo41_o   = data[:, col_idx["lo41_o"]]
best_lo41= data[:, col_idx["lo41_best"]]
lo42_o   = data[:, col_idx["lo42_o"]]
lo42_w   = data[:, col_idx["lo42_w"]]
lo42_best   = data[:, col_idx["lo42_best"]]


# ---------------- L2 ERROR CALCULATION (fraction of V0, same as your 100*.../V0 plot) ----------------
V0 = Vnum[0]
if V0 <= 0:
    raise ValueError("Initial total volume V0 <= 0, cannot compute percentage error!")

# reference numerical curve (fraction: V/V0, multiply by 100 for %)
y_num = nonneg(Vnum) / V0

# dictionary exactly matching your plot labels
curve_dict = {
    r"$\overline{V}_\mathrm{th}$":          nonneg(V_base_o),
    r"$V^u,\,U=w$":                         nonneg(up41_w),
    r"$V^u,\,U=u_o$":                       nonneg(up41_o),
    r"$V^u,\,U=U_\ast$":                    nonneg(best_up41),
    r"$\overline{V}_\mathrm{th}+E_U^\mathrm{fore},\,U=u_o$": nonneg(up42_o),
    r"$\overline{V}_\mathrm{th}+E_U^\mathrm{fore},\,U=w$": nonneg(up42_w),
    r"$\overline{V}_\mathrm{th}+E_U^\mathrm{fore},\,U=U_\ast$": nonneg(up42_best),
    r"$V^l,\,U=w$":                         nonneg(lo41_w),
    r"$V^l,\,U=u_o$":                       nonneg(lo41_o),
    r"$V^l,\,U=U_\ast$":                    nonneg(best_lo41),
    r"$\overline{V}_\mathrm{th}-E_U^\mathrm{fore},\,U=u_o$": nonneg(lo42_o),
    r"$\overline{V}_\mathrm{th}-E_U^\mathrm{fore}\,U=w$": nonneg(lo42_w),
    r"$\overline{V}_\mathrm{th}-E_U^\mathrm{fore}\,U=\ast$": nonneg(lo42_best),
}

error_results = []
for label, raw_vals in curve_dict.items():
    y_bound = nonneg(raw_vals) / V0
    err = y_bound - y_num
    l2_sq = np.trapz(err**2, x = t_s)
    l2 = np.sqrt(l2_sq)
    max_abs_err = np.max(np.abs(err))
    error_results.append([label, l2, max_abs_err])

# Print console table
print("="*110)
print(f"V0 = {V0:.4e} m^3")
print(r"L^2 error: $\| y_\mathrm{bound} - y_\mathrm{num} \|_{L^2(0,T)}$, $y = V/V_0$ (fraction)")
print(r"Multiply L2 by 100 to get units: $\% \cdot \sqrt{\mathrm{s}}$")
print("-"*110)
print(f"{'Curve':<55} {'L2 (fraction · sqrt(s))':>26} {'max |err| (fraction)':>20}")
print("-"*110)
for lab, l2, me in error_results:
    print(f"{lab:<55} {l2:>26.6f} {me:>20.4f}")
print("="*110)

# ---------------- LaTeX table snippet (ready to paste) ----------------
print("\n% ===== LaTeX Table =====")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{$L^2$ and maximum absolute error for volume bounds, normalized by initial volume $V_0$.}")
print(r"\begin{tabular}{lrr}")
print(r"\hline")
print(r"Bound & $\|e\|_{L^2}$ (fraction$\cdot\sqrt{\mathrm{s}}$) & $\max|e|$ (fraction) \\")
print(r"\hline")
for lab, l2, me in error_results:
    # escape underscores for LaTeX
    lab_tex = lab.replace("_", r"\_")
    print(f"{lab_tex} & {l2:.4f} & {me:.4f} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")
