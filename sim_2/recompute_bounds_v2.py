"""
v2 of the bound figures: smooth radii, the Theorem 4.2 ("fore") envelope, and
every lower bound
================================================================================

Same physics and the same state file as recompute_bounds_from_state.py, three
deliberate changes:

1. Smooth radii.  The recorded radius column is exactly the melt law
   r(t) = max(r0 - rho_rad Int Theta^1.36, 0) while a floe is alive (agreement
   to 6e-8), but the recorder zeroes r and h at the moment a floe crosses the
   1 kg floor, 91 times between 14 h and 47 h.  Feeding those zeroed rows into
   sum ell^2 / sum ell^3 puts a downward step of up to 0.3 % into every
   skeleton term, which is what made the curves look ragged.  Here ell is
   rebuilt from the melt law for all floes, so the bound series are as smooth
   as the simulation behind them; the only quantities taken from the file are
   r0, h0, the initial velocities and the recorded volume.

2. V_fore (Theorem 4.2).  The correction is formed with sum r0^3 instead of
   sum ell^3, i.e. with the frozen (forecast) initial radii.  It is now drawn in
   both panels, together with its own lower bound.

3. All the lower bounds.  For each reference U the pair
       V_low(U) = max(0, V_base(U) - cbrt(R_U) pi rho_h [ sum ell^3 Jw ]^{2/3})
       V_low_fore(U) = max(0, V_base(U) - cbrt(R_U) pi rho_h [ sum r0^3 Jw ]^{2/3})
   is computed for U = w, U = u_o, U = U_best, so the reader can see which
   references give a non-vacuous statement (only U_best does).

Everything is written under new names; fig_volume.png and bound_timeseries.csv
from the first pass are left untouched.
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO_ICE = 917.0
RHO_RAD = 1.6e-6
RHO_H = 5.63e-6
ZETA_RAD = 1.36
ZETA_H = 1.0
UMIN = 0.01
H0 = 2.0
ALPHA_O = 5.5e-3
ALPHA_W = 1.5e-5
ALPHA = ALPHA_O + ALPHA_W

LOW = "V\u0332"        # underlined V, see the note in the parent script

def base(self, sum_ell2, I1):
        return (np.pi * sum_ell2
                * np.maximum(H0 - RHO_H * self.exchange * I1, 0.0))

def compute():
    st = base.load_state(r"your_csv")
    t = st["time"]
    n_t, n_f = st["radius"].shape
    theta = base.theta_at(t)

    # ---- smooth radii from the melt law ---------------------------------
    I136 = base.trapz_cumulative(theta ** base.ZETA_RAD, t)
    r0 = st["radius"][0]
    h0 = st["height"][0]
    ell = np.maximum(r0[None, :] - base.RHO_RAD * I136[:, None], 0.0)

    I1 = base.trapz_cumulative(theta, t)
    I15 = base.trapz_cumulative(theta ** 1.5, t)
    w = 1.0 + 1.5 * base.RHO_ICE * np.pi * base.RHO_H * ell ** 2 * theta[:, None] / base.ALPHA
    Jw = base.trapz_cumulative(theta[:, None] ** 1.5 / np.sqrt(w), t)

    se2 = np.sum(ell ** 2, axis=1)
    se3 = np.sum(ell ** 3, axis=1)
    se3Jw = np.sum(ell ** 3 * Jw, axis=1)
    sr03 = float(np.sum(r0 ** 3))
    sr03Jw = np.sum(r0[None, :] ** 3 * Jw, axis=1)

    m0 = base.RHO_ICE * np.pi * r0 ** 2 * h0
    v0 = np.column_stack([st["vx"][0], st["vy"][0]])
    U_ALL = np.vstack([base.U_OCEAN, base.U_WIND, base.U_STAR])
    bnd = base.Bounds(U_ALL, m0, v0, np.zeros((n_f, 2)), r0)
    idx = {"w": 1, "o": 0, "s": 2}

    V_num = np.pi * np.sum(np.where(st["alive"], st["radius"] ** 2 * st["height"], 0.0), axis=1)
    V0 = float(np.pi * np.sum(r0 ** 2 * h0))

    out = {}
    B = np.empty((n_t, 3))
    for i in range(n_t):
        B[i] = bnd.base(se2[i], I1[i])
    R = 3.0 * bnd.E0 / base.ALPHA + bnd.c_R * t[:, None] * bnd.sum_b32[None, :]
    cbrtR = np.cbrt(np.maximum(R, 0.0))
    fore = np.pi * base.RHO_H * (sr03 * I15) ** (2.0 / 3.0)
    below = np.pi * base.RHO_H * np.maximum(se3Jw, 0) ** (2.0 / 3.0)
    below_f = np.pi * base.RHO_H * np.maximum(sr03Jw, 0) ** (2.0 / 3.0)
    cur = np.pi * base.RHO_H * (se3 * I15) ** (2.0 / 3.0)

    out["t"] = t
    out["Vnum"] = V_num
    for k, j in idx.items():
        out[f"V_base_{k}"] = B[:, j]
        out[f"up41_{k}"] = B[:, j] + cbrtR[:, j] * cur
        out[f"up42_{k}"] = B[:, j] + cbrtR[:, j] * fore
        out[f"lo41_{k}"] = np.maximum(B[:, j] - cbrtR[:, j] * below, 0.0)
        out[f"lo42_{k}"] = np.maximum(B[:, j] - cbrtR[:, j] * below_f, 0.0)
        out[f"R_{k}"] = R[:, j]

    # U_best: grid minimum of the 4.1 envelope, evaluated on the candidate set
    cand = base.candidate_grid()
    K = len(cand)
    best = {"up41": np.empty(n_t), "up42": np.empty(n_t), "lo41": np.empty(n_t),
            "lo42": np.empty(n_t), "base": np.empty(n_t), "U": np.empty((n_t, 2))}
    bndc = base.Bounds(cand, m0, v0, np.zeros((n_f, 2)), r0)
    for i in range(n_t):
        bc = bndc.base(se2[i], I1[i])
        Rc = bndc.budget(t[i])
        cR = np.cbrt(np.maximum(Rc, 0))
        up = bc + cR * cur[i]
        jb = int(np.argmin(up))
        best["up41"][i] = up[jb]
        best["base"][i] = bc[jb]
        best["up42"][i] = bc[jb] + cR[jb] * fore[i]
        best["lo41"][i] = max(bc[jb] - cR[jb] * below[i], 0.0)
        best["lo42"][i] = max(bc[jb] - cR[jb] * below_f[i], 0.0)
        best["U"][i] = cand[jb]
    out["best"] = best

    # ---- audits --------------------------------------------------------
    print(f"V(0) = {V0:.3f} m3, V(48h) = {V_num[-1]:.4f} m3")
    print("max (Vnum - up41_best)/V0 = %.2e ; (Vnum - up42_best)/V0 = %.2e"
          % (np.max(V_num - best["up41"]) / V0, np.max(V_num - best["up42"]) / V0))
    print("max (lo41_best - Vnum)/V0 = %.2e ; (lo42_best - Vnum)/V0 = %.2e"
          % (np.max(best["lo41"] - V_num) / V0, np.max(best["lo42"] - V_num) / V0))
    print("max |Vnum - V_base(Ubest)|/V0 = %.2e"
          % (np.max(np.abs(V_num - best["base"])) / V0))
    for k in ("w", "o"):
        print(f"lo41_{k}: max {np.max(out[f'lo41_{k}'])/V0*100:.2f}% of V(0), "
              f"zero after {t[np.argmax(out[f'lo41_{k}'] <= 0)]/3600:.2f} h; "
              f"lo42_{k}: max {np.max(out[f'lo42_{k}'])/V0*100:.2f}%")
    print("max up42_best/V0 = %.1f%%  (V_fore peak)" % (np.max(best["up42"]) / V0 * 100))
    d2 = np.max(np.abs(np.diff(best["up41"], 2)))
    print(f"max |d2 up41_best| = {d2:.2e} m3  (smoothness check)")
    return out, V0, t


def save_csv(out, V0):
    t = out["t"]
    cols = {"t": t, "V_num": out["Vnum"]}
    for k in ("w", "o", "s"):
        for nm in ("V_base", "up41", "up42", "lo41", "lo42", "R"):
            cols[f"{nm}_{k}"] = out[f"{nm}_{k}"]
    for nm in ("up41", "up42", "lo41", "lo42", "base"):
        cols[f"{nm}_best"] = out["best"][nm]
    cols["Ubest_x"] = out["best"]["U"][:, 0]
    cols["Ubest_y"] = out["best"]["U"][:, 1]
    header = ",".join(cols)
    np.savetxt(r"C:\Users\Julian\Downloads\sim2_final\bounds_recomputed\bound_timeseries_v2.csv",
               np.column_stack(list(cols.values())), delimiter=",", header=header,
               comments="", fmt="%.10g")
    print("[ok] bound_timeseries_v2.csv")


def fig_volume_v2(out, V0):
    t = out["t"] / 3600.0
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.2, 6.4))

    def draw(ax, refs_lower=()):
        ax.plot(t, 100 * out["Vnum"] / V0, "k-", lw=2.4, label="Simulated $V_{num}$")
        ax.plot(t, 100 * out["V_base_o"] / V0, ":", color="teal", lw=2.6,
                label=r"$V_{th}=V_{base}(u_o)$, slip $=U_{min}$")
        ax.plot(t, 100 * out["up41_w"] / V0, "-", color="slateblue", lw=1.6,
                label=r"$\overline{V}_{4.1}$, $U=w$")
        ax.plot(t, 100 * out["up41_o"] / V0, "-", color="seagreen", lw=1.8,
                label=r"$\overline{V}_{4.1}$, $U=u_o$")
        ax.plot(t, 100 * out["best"]["up41"] / V0, "-", color="darkorange", lw=2.6,
                label=r"$\overline{V}_{4.1}$, $U=U_{best}$")
        ax.plot(t, 100 * out["best"]["up42"] / V0, "-.", color="firebrick", lw=2.0,
                label=r"$\overline{V}_{fore}=\overline{V}_{4.2}$, $U=U_{best}$")
        if "w" in refs_lower:
            ax.plot(t, 100 * out["lo41_w"] / V0, "--", color="slateblue", lw=1.2,
                    label="$" + LOW + r"_{4.1}$, $U=w$")
        if "o" in refs_lower:
            ax.plot(t, 100 * out["lo41_o"] / V0, "--", color="seagreen", lw=1.4,
                    label="$" + LOW + r"_{4.1}$, $U=u_o$")
        if "best" in refs_lower:
            ax.plot(t, 100 * out["best"]["lo41"] / V0, "--", color="darkorange", lw=1.5,
                    label="$" + LOW + r"_{4.1}$, $U=U_{best}$")
            ax.plot(t, 100 * out["best"]["lo42"] / V0, ":", color="firebrick", lw=1.4,
                    label="$" + LOW + r"_{fore}$")
        ax.set_xlabel("Time (h)")
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=0.3)

    draw(axL, ("w", "o", "best"))
    draw(axR, ("o", "best"))
    axL.set_ylabel(r"% of $V(0)$")
    axL.set_ylim(0, 500)
    axL.set_title("all references, full range (lower bounds dashed)", fontsize=10)

    axR.set_ylim(-3, 132)
    axR.set_ylabel(r"% of $V(0)$")
    axR.set_title("zoom: envelopes and the non-vacuous lower bounds", fontsize=10)

    handles, labels = axL.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, -0.045))

    j12 = int(np.argmin(np.abs(t - 12)))
    axR.axvline(12.0, color="k", lw=0.8, ls=":")
    axR.annotate(f"12 h:  $V_{{th}}$={out['V_base_o'][j12]:.1f}   "
                 f"$\\overline{{V}}_{{4.1}}$={out['best']['up41'][j12]:.1f}   "
                 f"$\\overline{{V}}_{{fore}}$={out['best']['up42'][j12]:.1f} m³",
                 xy=(0.33, 0.86), xycoords="axes fraction", fontsize=8)

    # the two features that look like kinks but are part of the bound
    tclip = _clip_time(out, V0)
    jc = int(np.argmin(np.abs(t - tclip)))
    axL.annotate(r"$V_{base}(U=w)$ hits 0 here:" "\n" r"only the $t^{2/3}$ term is left",
                 xy=(tclip, 100 * out["up41_w"][jc] / V0), xytext=(0.07, 0.63),
                 textcoords="axes fraction", fontsize=7.5, color="slateblue",
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="slateblue"))

    fig.suptitle("Theorem 4.1 / 4.2 envelopes from the recorded state, smooth radii\n"
                 r"every lower bound computed for the same references", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(r"C:\Users\Julian\Downloads\sim2_final\bounds_recomputed\fig_volume_v2.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[ok] fig_volume_v2.png")


def _clip_time(out, V0):
    """time at which the U=w skeleton vanishes."""
    z = np.where(out["V_base_w"] <= 0)[0]
    return out["t"][z[0]] / 3600.0 if z.size else np.nan


def fig_lower(out, V0):
    t = out["t"] / 3600.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    cols = {"w": ("slateblue", r"$U=w$"), "o": ("seagreen", r"$U=u_o$")}
    for k, (c, lab) in cols.items():
        ax1.plot(t, 100 * out[f"lo41_{k}"] / V0, "-", color=c, lw=2.0,
                 label="lower, " + lab)
        ax1.plot(t, 100 * out[f"up41_{k}"] / V0, ":", color=c, lw=1.2,
                 label="upper, " + lab)
    ax1.plot(t, 100 * out["Vnum"] / V0, "k-", lw=2.2, label="$V_{num}$", zorder=2)
    ax1.plot(t, 100 * out["best"]["lo41"] / V0, "--", color="darkorange", lw=1.9,
             label=r"lower, $U=U_{best}$", zorder=3)
    ax1.plot(t, 100 * out["best"]["lo42"] / V0, "-.", color="firebrick", lw=1.9,
             label="lower, fore ($r_0$ frozen)", zorder=3)
    ax1.set_xlabel("Time (h)")
    ax1.set_ylabel(r"% of $V(0)$")
    ax1.set_ylim(-4, 130)
    ax1.set_title("which references actually certify anything "
                  r"($U_{best}$ bounds sit 0.4–0.9 % below $V_{num}$)", fontsize=10)
    ax1.legend(fontsize=8, ncol=2, loc="upper right")
    ax1.grid(alpha=0.3)

    for k, (c, lab) in cols.items():
        ax2.plot(t, 100 * np.maximum(out[f"lo41_{k}"], 1e-5 * V0) / V0, "-", color=c,
                 lw=2.0, label="lower, " + lab)
    ax2.plot(t, 100 * np.maximum(out["Vnum"], 1e-5 * V0) / V0, "k-", lw=2.2,
             label="$V_{num}$", zorder=2)
    ax2.plot(t, 100 * np.maximum(out["best"]["lo41"], 1e-5 * V0) / V0, "--",
             color="darkorange", lw=1.9, label=r"lower, $U=U_{best}$", zorder=3)
    ax2.plot(t, 100 * np.maximum(out["best"]["lo42"], 1e-5 * V0) / V0, "-.",
             color="firebrick", lw=1.9, label="lower, fore", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(2e-4, 130)
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel(r"% of $V(0)$")
    ax2.set_title("same, logarithmic (values clipped at $10^{-3}$%)", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which="both")

    fig.suptitle("Lower bounds: $U=w$ collapses to 0 after 1 h, $U=u_o$ after 25 h; "
                 "only $U=U_{best}$ (and its $r_0$-frozen variant) stays tight",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(r"C:\Users\Julian\Downloads\sim2_final\bounds_recomputed\fig_lower_bounds.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[ok] fig_lower_bounds.png")


def fig_startup(out, V0):
    t = out["t"] / 3600.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    m = t <= 3.2
    ax1.plot(t[m], 100 * out["best"]["up41"][m] / V0, "-", color="darkorange", lw=2.4,
             label=r"$\overline{V}_{4.1}$, $U=U_{best}$")
    ax1.plot(t[m], 100 * out["up41_o"][m] / V0, "-", color="seagreen", lw=2.0,
             label=r"$\overline{V}_{4.1}$, $U=u_o$")
    ax1.plot(t[m], 100 * out["up41_w"][m] / V0, "-", color="slateblue", lw=2.0,
             label=r"$\overline{V}_{4.1}$, $U=w$")
    ax1.plot(t[m], 100 * out["V_base_w"][m] / V0, "--", color="slateblue", lw=1.2,
             label=r"$V_{base}(U=w)$")
    ax1.plot(t[m], 100 * out["Vnum"][m] / V0, "k-", lw=2.0, label="$V_{num}$")
    ax1.plot(t[m], 100 * out["V_base_o"][m] / V0, ":", color="teal", lw=2.2, label="$V_{th}$")
    ax1.set_xlabel("Time (h)")
    ax1.set_ylabel(r"% of $V(0)$")
    ax1.set_xlim(0, 3.2)
    ax1.set_ylim(-18, 350)
    ax1.set_title("start-up: the $t^{2/3}$ tangent and the $U=w$ clip", fontsize=10)
    ax1.legend(fontsize=8, loc="upper left", framealpha=0.95)
    ax1.grid(alpha=0.3)

    dt = np.diff(out["t"])[0]
    ax2.plot(t[:-1], 100 * np.diff(out["up41_w"]) / dt / V0, lw=1.4, color="slateblue")
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel(r"d$\overline{V}_{4.1}(w)$/dt   [% of $V(0)$ per hour]")
    ax2.set_title("its slope: blows up at $t=0$, breaks at the clip", fontsize=10)
    ax2.set_xlim(0, 8)
    ax2.grid(alpha=0.3)
    tc = _clip_time(out, V0)
    ax2.axvline(tc, color="k", ls=":", lw=0.9)
    ax2.annotate("corner where $V_{base}(w)\\to 0$", xy=(tc / 8.0, 0.55),
                 xycoords="axes fraction", fontsize=8, color="slateblue")
    fig.suptitle("Why the wind-reference curve looks bent: both bends are part of the bound, "
                 "not numerical noise", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(r"C:\Users\Julian\Downloads\sim2_final\bounds_recomputed\fig_startup.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[ok] fig_startup.png")


if __name__ == "__main__":
    out, V0, t = compute()
    save_csv(out, V0)
    fig_volume_v2(out, V0)
    fig_lower(out, V0)
    fig_startup(out, V0)
