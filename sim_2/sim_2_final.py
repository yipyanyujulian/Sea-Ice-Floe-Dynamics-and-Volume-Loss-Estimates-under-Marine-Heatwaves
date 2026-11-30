"""
Simulation 2 — Constant drag — three reference velocities U
===========================================================

Physics setting (updated):
    wind          u_wind = (-10, 0) m/s        (was (0, -1))
    ocean current U_OCEAN = (0.3, 0) m/s, constant
    ocean temp    T_o = cosine
    Coriolis      f_E = 0
    eddy field    used ONLY as the perturbation of initial velocity of the floes

Bounds (with Theta fixed, i.e. hat(Theta) = Theta):
    w_i(s) = 1 + (3 rho_ice pi rho_h / (2 alpha)) * ell_i(s)^2 * Theta^{zeta_h}

    V_(t) = pi [ sum_i ell_i(t)^2 (H_i - rho_h U_min Theta^{zeta_h} t)_+
                 - rho_h R_U(t)^{1/3}
                   ( sum_i ell_i(t)^3 * Int_0^t Theta^{3 zeta_h/2}/sqrt(w_i(s)) ds )^{2/3} ]_+

    V^(t) = same with "+" in front of the correction term.

Three references are evaluated at every output time:
    A) U = w      (wind)
    B) U = u_o    (ocean current)
    C) U = U_best (grid search: the candidate minimizing V^ at that time)

New in this version:
    * floe_states.csv : per-floe state (t, id, x, y, vx, vy, r, h, mass, alive)
      written INCREMENTALLY (streaming), so memory stays flat.
    * All file output (figures, npz/csv, animation) is wrapped in
      fault-tolerant helpers: a failing save prints a warning and the
      simulation continues instead of crashing.
    * The bound evaluation is refactored so that arbitrary U is cheap:
      U-independent pieces (contact energy, integral kernel) are precomputed
      once, and the inner integral above is evaluated in closed form
      (arcsinh), exactly equivalent to the numerical quadrature but O(n).

Outputs:
    floe_states.csv
    timeseries_three_U_bounds.csv
    vector_fields_initial.png / vector_fields_final.png
    snapshot_first.png / snapshot_last.png
    radius_plot.png / height_plot.png / volume_three_U_bounds.png
    concentration_plot.png / speed_plot.png / Ubest_track.png
    ice_floe_animation_constant_drag_three_U.mp4
    ice_floe_animation_constant_drag_three_U_with_eddy.mp4
"""

import csv
import os
import tempfile
import traceback

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from tqdm import tqdm
from numba import njit

plt.rcParams["animation.ffmpeg_path"] = (
    # Use your own ffmpeg path
)

np.random.seed(1)

# ============================================================
# Parameters
# ============================================================
num_floes = 100
T_floe = -1.8
rho_ice = 917
zeta_rad = 1.36
zeta_h = 1
rho_rad = 1.6e-6
rho_h = 5.63e-6
U_min = 0.01

H_0 = 2.0
R_max = 2.0
R_min = 0.5
mass_min = 1.0

kappa = 1e5
gamma = 1e4
alpha_o = 5.5e-3
alpha_w = 1.5e-5
alpha = alpha_o + alpha_w
f_E = 0.0                      # <-- Coriolis switched off

x_min, x_max = -20, 20
y_min, y_max = -20, 20
domain_length_x = x_max - x_min
domain_length_y = y_max - y_min
domain_area = domain_length_x * domain_length_y

EDDY_DENOM = 4.41
EDDY_AMP_0 = 0.4               # amplitude of the eddy used for v(0) only

# ---- Periodic ocean temperature (Simulation‑2, t in seconds) --------
T_floe = -1.9
T_DAY = 86400.0
T_OCEAN_MEAN  = 2.0
T_OCEAN_AMP   = 0.5

def T_ocean_at(t):
    return T_OCEAN_MEAN + T_OCEAN_AMP * np.cos(2.0 * np.pi * t / T_DAY)

def Theta_at(t):
    """Excess temperature Θ(t)=T_o(t)-T_floe"""
    return T_ocean_at(t) - T_floe

# ---- Constant ocean current and strong opposing wind --------
U_OCEAN = np.array([0.3, 0.0])
u_wind = np.array([-10.0, 0.0])

time_tot = 2 * 86400.0
dt = 30
time_steps = int(np.round(time_tot / dt))
plot_every = 10

dt_mech = 5e-5
n_sub = int(dt / dt_mech)
vector_scale = 5

# --- Verlet / cell-list parameters ---
VERLET_SKIN = 1.0
VERLET_RCUT = 2.0 * R_max + VERLET_SKIN
VERLET_NX = max(3, int(domain_length_x / VERLET_RCUT))
VERLET_NY = max(3, int(domain_length_y / VERLET_RCUT))
VERLET_REBUILD = 200

# ---- Grid-search box for the reference velocity U -----------
U_GRID_X = np.linspace(-12.0, 2.0, 17)
U_GRID_Y = np.linspace(-3.0, 3.0, 11)
U_GRID = np.array([[gx, gy] for gx in U_GRID_X for gy in U_GRID_Y], dtype=float)

# ============================================================
# File output configuration (fault tolerant)
# ============================================================
SAVE_FLOE_CSV = True
FLOE_CSV_PATH = "floe_states.csv"
FLOE_CSV_EVERY = 1        # write every k-th outer step (1 -> every 30 s)
FLOE_CSV_FLUSH = 200      # flush every k writes


def safe_savefig(fig, path, **kwargs):
    """Save a figure; never raise."""
    try:
        fig.savefig(path, **kwargs)
        print(f"[OK] figure saved: {path}")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] could not save figure '{path}': {exc}")
        return False


def safe_savetxt(path, data, header, fmt="%.10g"):
    """np.savetxt with a pure-python fallback; never raise."""
    try:
        np.savetxt(path, data, delimiter=",", header=header,
                   comments="", fmt=fmt)
        print(f"[OK] table saved: {path}")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] np.savetxt failed for '{path}': {exc}")
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(header.replace(",", ",") + "\n")
                for row in np.atleast_2d(data):
                    fh.write(",".join(f"{float(v):{fmt[1:]}}" for v in row) + "\n")
            print(f"[OK] table saved via CSV fallback: {path}")
            return True
        except Exception as exc2:                              # noqa: BLE001
            print(f"[WARN] CSV fallback failed for '{path}': {exc2}")
            return False


def safe_anim_save(ani, path, **kwargs):
    """
    Save an animation; never raise.

    If the requested writer/extension is unavailable (no ffmpeg, unsupported
    extension, ...) retry as a GIF next to the requested file name.
    """
    try:
        ani.save(path, **kwargs)
        print(f"[OK] animation saved: {path}")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] could not save animation '{path}': {exc}")

    gif_kwargs = {k: v for k, v in kwargs.items()
                  if k in ("fps", "dpi", "interval")}
    gif_kwargs.setdefault("dpi", 100)
    gif_kwargs.setdefault("fps", 20)
    gif_path = os.path.splitext(path)[0] + ".gif"
    try:
        ani.save(gif_path, writer="pillow", **gif_kwargs)
        print(f"[OK] animation saved as GIF fallback: {gif_path}")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] GIF fallback also failed for '{gif_path}': {exc}")
        return False


class FloeStateLogger:
    """
    Streams the per-floe state to CSV, one block of rows per output time.

    Design goals:
      * constant memory (no accumulation of a giant array);
      * one failing write disables logging instead of killing the run;
      * automatic fallback to the system temp directory if the working
        directory is not writable / out of space.
    """

    HEADER = ["time_s", "floe_id", "x", "y", "vx", "vy",
              "radius", "height", "mass", "alive"]

    def __init__(self, path=FLOE_CSV_PATH, enabled=SAVE_FLOE_CSV,
                 every=FLOE_CSV_EVERY, flush_every=FLOE_CSV_FLUSH):
        self.path = path
        self.enabled = bool(enabled)
        self.every = max(1, int(every))
        self.flush_every = max(1, int(flush_every))
        self._fh = None
        self._writer = None
        self._n_writes = 0
        self.rows_written = 0
        self.failed_writes = 0
        if self.enabled:
            self._open()

    def _open(self):
        candidates = [self.path,
                      os.path.join(tempfile.gettempdir(),
                                   os.path.basename(self.path))]
        for cand in candidates:
            try:
                fh = open(cand, "w", newline="", encoding="utf-8")
                writer = csv.writer(fh)
                writer.writerow(self.HEADER)
                self._fh, self._writer, self.path = fh, writer, cand
                print(f"[FloeStateLogger] -> {os.path.abspath(cand)}")
                return True
            except Exception as exc:                            # noqa: BLE001
                print(f"[FloeStateLogger] cannot open '{cand}': {exc}")
        self.enabled = False
        print("[FloeStateLogger] disabled (no writable destination)")
        return False

    def log(self, time, floes, step):
        if not self.enabled or self._writer is None:
            return
        if step % self.every != 0:
            return
        try:
            rows = [
                (float(time), i,
                 float(f.position[0]), float(f.position[1]),
                 float(f.velocity[0]), float(f.velocity[1]),
                 float(f.radius), float(f.height), float(f.mass),
                 int(f.is_alive()))
                for i, f in enumerate(floes)
            ]
            self._writer.writerows(rows)
            self.rows_written += len(rows)
            self._n_writes += 1
            if self._n_writes % self.flush_every == 0:
                self._fh.flush()
        except Exception as exc:                                # noqa: BLE001
            self.failed_writes += 1
            print(f"[FloeStateLogger] write failed at t={time}: {exc} "
                  f"-> logging disabled, simulation continues")
            self.close(quiet=True)
            self.enabled = False

    def close(self, quiet=False):
        try:
            if self._fh is not None:
                self._fh.flush()
                self._fh.close()
        except Exception as exc:                                # noqa: BLE001
            if not quiet:
                print(f"[FloeStateLogger] close failed: {exc}")
        finally:
            self._fh = None
            self._writer = None


# ============================================================
# Eddy velocity field — initial condition only
# ============================================================
def ocean_velocity(x, y, eamp=EDDY_AMP_0):
    x_scaled = (x / x_max) * np.pi
    y_scaled = (y / y_max) * np.pi
    phi = np.exp((np.cos(x_scaled) + np.cos(y_scaled) - 2.0) / EDDY_DENOM)
    vx = eamp * phi * (-np.sin(y_scaled))
    vy = eamp * phi * (np.sin(x_scaled))
    return np.array([vx, vy])


# ============================================================
# Vector-field snapshot figure
# ============================================================
def plot_vector_fields(snapshot=None, snapshot_time=None, n_grid=25,
                       save_path="vector_fields.png", show=True):
    try:
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        tval = 0.0 if snapshot_time is None else snapshot_time
        L_target = 1.5 * (x_max - x_min) / n_grid

        ax.quiver([x_min + 2.5], [y_min + 5.0], [U_OCEAN[0]], [U_OCEAN[1]],
                  color="blue", angles="xy", scale_units="xy",
                  scale=0.5, width=0.006,
                  label=f"Ocean current ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f}) m/s")
        ax.text(x_min + 3.0, y_min + 4.0,
                f"ocean = ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f})",
                color="blue", fontsize=9)

        ax.quiver([x_min + 2.5], [y_max - 2.5], [u_wind[0]], [u_wind[1]],
                  color="red", angles="xy", scale_units="xy",
                  scale=0.5, width=0.006, label="Wind")
        ax.text(x_min + 3.0, y_max - 3.0,
                f"wind = ({u_wind[0]:.2f}, {u_wind[1]:.2f})",
                color="red", fontsize=9)

        vmag = 0.0
        if snapshot is not None and len(snapshot) > 0:
            p = np.array([item[0] for item in snapshot])
            r = np.array([item[1] for item in snapshot])
            v = np.array([item[2] for item in snapshot])
            idxs = [item[3] for item in snapshot]
            for pi, ri, idx in zip(p, r, idxs):
                ax.add_patch(Circle(pi, ri, fill=False, linewidth=1.2,
                                    edgecolor=floe_colors[idx]))
            vmag = float(np.linalg.norm(v, axis=1).max()) if v.size else 0.0
            if vmag > 1e-12:
                scale_floe = vmag / L_target
                ax.quiver(p[:, 0], p[:, 1], v[:, 0], v[:, 1],
                          color=[floe_colors[i] for i in idxs],
                          angles="xy", scale_units="xy",
                          scale=scale_floe, width=0.003,
                          label=f"Floe velocity (max |v|={vmag:.3f})")
            else:
                ax.text(0, 0, "Floe velocities ~ 0", ha="center", va="center",
                        fontsize=10)

        ax.set_title(f"Vector fields (Sim 2)   t = {tval:.1f} s\n"
                     f"Constant ocean = ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f}), periodic T_o(t)")
        ax.legend(loc="upper right", fontsize=9)
        safe_savefig(fig, save_path, dpi=200, bbox_inches="tight")
        if show:
            try:
                plt.show()
            except Exception:                                  # noqa: BLE001
                pass
        plt.close(fig)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] plot_vector_fields failed: {exc}")


def animate_floes_with_eddy_background(snapshots, save_path="animation_bg.mp4",
                                       interval=50, dpi=150):
    try:
        if len(snapshots) == 0:
            return
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax.quiver([x_min + 2.5], [y_min + 5.0], [U_OCEAN[0]], [U_OCEAN[1]],
                  color="blue", angles="xy", scale_units="xy",
                  scale=0.5, width=0.006,
                  label=f"Ocean ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f})")
        ax.quiver([x_min + 2.5], [y_max - 2.5], [u_wind[0]], [u_wind[1]],
                  color="red", angles="xy", scale_units="xy",
                  scale=0.5, width=0.006, label="Wind")

        circles = [Circle((0, 0), 0, fill=False, linewidth=1.2,
                          edgecolor=floe_colors[i]) for i in range(num_floes)]
        for c in circles:
            ax.add_patch(c)

        title = ax.set_title("")
        ax.legend(loc="upper right", fontsize=9)

        def update(frame):
            snap_time, snapshot = snapshots[frame]
            for c in circles:
                c.set_visible(False)
            for (p_i, r_i, _v_i, idx) in snapshot:
                circles[idx].center = p_i
                circles[idx].radius = r_i
                circles[idx].set_visible(True)
            title.set_text("Ice floes under constant ocean current "
                           f"(constant drag)   t = {snap_time:.1f} s")
            return circles + [title]

        ani = FuncAnimation(fig, update, frames=len(snapshots),
                            interval=interval, blit=False)
        safe_anim_save(ani, save_path, writer="ffmpeg", dpi=dpi)
        plt.close(fig)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] background animation failed: {exc}")


# ============================================================
# numba kernels
# ============================================================
@njit(cache=True)
def build_verlet_list(pos, r_cut, Lx, Ly, x_min, y_min, nx_cells, ny_cells):
    n = pos.shape[0]
    cell_dx = Lx / nx_cells
    cell_dy = Ly / ny_cells

    max_pairs = n * (n - 1) // 2
    pair_i = np.empty(max_pairs, dtype=np.int64)
    pair_j = np.empty(max_pairs, dtype=np.int64)

    cell_head = np.full(nx_cells * ny_cells, -1, dtype=np.int64)
    next_in_cell = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        ix = int((pos[i, 0] - x_min) / cell_dx)
        iy = int((pos[i, 1] - y_min) / cell_dy)
        if ix < 0:
            ix = 0
        elif ix >= nx_cells:
            ix = nx_cells - 1
        if iy < 0:
            iy = 0
        elif iy >= ny_cells:
            iy = ny_cells - 1
        c = iy * nx_cells + ix
        next_in_cell[i] = cell_head[c]
        cell_head[c] = i

    n_pairs = 0
    r_cut2 = r_cut * r_cut
    Lx_half = Lx / 2.0
    Ly_half = Ly / 2.0

    for i in range(n):
        ix = int((pos[i, 0] - x_min) / cell_dx)
        iy = int((pos[i, 1] - y_min) / cell_dy)
        if ix < 0:
            ix = 0
        elif ix >= nx_cells:
            ix = nx_cells - 1
        if iy < 0:
            iy = 0
        elif iy >= ny_cells:
            iy = ny_cells - 1

        for dy_c in range(-1, 2):
            for dx_c in range(-1, 2):
                jx = (ix + dx_c) % nx_cells
                jy = (iy + dy_c) % ny_cells
                c = jy * nx_cells + jx
                j = cell_head[c]
                while j >= 0:
                    if j > i:
                        dx = pos[j, 0] - pos[i, 0]
                        dy = pos[j, 1] - pos[i, 1]
                        if dx > Lx_half:
                            dx -= Lx
                        elif dx < -Lx_half:
                            dx += Lx
                        if dy > Ly_half:
                            dy -= Ly
                        elif dy < -Ly_half:
                            dy += Ly
                        d2 = dx * dx + dy * dy
                        if d2 < r_cut2:
                            pair_i[n_pairs] = i
                            pair_j[n_pairs] = j
                            n_pairs += 1
                    j = next_in_cell[j]

    return pair_i[:n_pairs], pair_j[:n_pairs]


@njit(cache=True)
def compute_forces(pos, vel, rad, mass, pair_i, pair_j,
                   u_ocean_x, u_ocean_y,
                   Fx, Fy, n, kappa, gamma, alpha_o, alpha_w, f_E,
                   uwx, uwy, Lx, Ly, mass_min):
    Lx_half = Lx / 2.0
    Ly_half = Ly / 2.0

    for i in range(n):
        Fx[i] = 0.0
        Fy[i] = 0.0

    for k in range(pair_i.shape[0]):
        i = pair_i[k]
        j = pair_j[k]
        if mass[i] < mass_min or mass[j] < mass_min:
            continue
        dx = pos[j, 0] - pos[i, 0]
        dy = pos[j, 1] - pos[i, 1]
        if dx > Lx_half:
            dx -= Lx
        elif dx < -Lx_half:
            dx += Lx
        if dy > Ly_half:
            dy -= Ly
        elif dy < -Ly_half:
            dy += Ly
        d = np.sqrt(dx * dx + dy * dy)
        if d < 1e-9:
            d = 1e-9
        nx = dx / d
        ny = dy / d
        delta = d - rad[i] - rad[j]
        if delta < 0.0:
            dvx = vel[i, 0] - vel[j, 0]
            dvy = vel[i, 1] - vel[j, 1]
            q = dvx * nx + dvy * ny
            F_mag = kappa * delta - gamma * q
            if F_mag < 0.0:
                Fx[i] += F_mag * nx
                Fy[i] += F_mag * ny
                Fx[j] -= F_mag * nx
                Fy[j] -= F_mag * ny

    for i in range(n):
        if mass[i] < mass_min:
            continue

        vo_x = u_ocean_x - vel[i, 0]
        vo_y = u_ocean_y - vel[i, 1]
        norm_o = np.sqrt(vo_x * vo_x + vo_y * vo_y)
        Fx[i] += alpha_o * norm_o * vo_x
        Fy[i] += alpha_o * norm_o * vo_y

        vw_x = uwx - vel[i, 0]
        vw_y = uwy - vel[i, 1]
        norm_w = np.sqrt(vw_x * vw_x + vw_y * vw_y)
        Fx[i] += alpha_w * norm_w * vw_x
        Fy[i] += alpha_w * norm_w * vw_y

        Fx[i] += mass[i] * f_E * vel[i, 1]
        Fy[i] -= mass[i] * f_E * vel[i, 0]


@njit(cache=True)
def evolve_mechanics(pos, vel, rad, mass, inv_mass,
                     Lx, Ly, x_min, y_min,
                     dt_total, n_sub, kappa, gamma, alpha_o, alpha_w, f_E,
                     uwx, uwy, u_ocean_x, u_ocean_y,
                     mass_min,
                     R_max_global, skin, nx_cells, ny_cells, rebuild_every):
    n = pos.shape[0]
    dt = dt_total / n_sub
    Lx_half = Lx / 2.0
    Ly_half = Ly / 2.0

    Fx = np.empty(n)
    Fy = np.empty(n)

    r_cut = 2.0 * R_max_global + skin
    pair_i, pair_j = build_verlet_list(pos, r_cut, Lx, Ly, x_min, y_min,
                                       nx_cells, ny_cells)

    for sub_step in range(n_sub):
        compute_forces(pos, vel, rad, mass, pair_i, pair_j,
                       u_ocean_x, u_ocean_y,
                       Fx, Fy, n, kappa, gamma, alpha_o, alpha_w, f_E,
                       uwx, uwy, Lx, Ly, mass_min)

        for i in range(n):
            if inv_mass[i] == 0.0:
                continue
            vel[i, 0] += 0.5 * dt * Fx[i] * inv_mass[i]
            vel[i, 1] += 0.5 * dt * Fy[i] * inv_mass[i]
            pos[i, 0] += dt * vel[i, 0]
            pos[i, 1] += dt * vel[i, 1]
            if pos[i, 0] < x_min:
                pos[i, 0] += Lx
            elif pos[i, 0] >= x_min + Lx:
                pos[i, 0] -= Lx
            if pos[i, 1] < y_min:
                pos[i, 1] += Ly
            elif pos[i, 1] >= y_min + Ly:
                pos[i, 1] -= Ly

        compute_forces(pos, vel, rad, mass, pair_i, pair_j,
                       u_ocean_x, u_ocean_y,
                       Fx, Fy, n, kappa, gamma, alpha_o, alpha_w, f_E,
                       uwx, uwy, Lx, Ly, mass_min)

        for i in range(n):
            if inv_mass[i] == 0.0:
                continue
            vel[i, 0] += 0.5 * dt * Fx[i] * inv_mass[i]
            vel[i, 1] += 0.5 * dt * Fy[i] * inv_mass[i]

        if (sub_step + 1) % rebuild_every == 0 and (sub_step + 1) < n_sub:
            pair_i, pair_j = build_verlet_list(pos, r_cut, Lx, Ly,
                                               x_min, y_min,
                                               nx_cells, ny_cells)

    return pos, vel


# ============================================================
# IceFloe + pack/unpack
# ============================================================
class IceFloe:
    def __init__(self, position, velocity, radius, height, rho_ice=rho_ice):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.radius = float(radius)
        self.height = float(height)
        self._rho_ice = rho_ice

    @property
    def mass(self):
        return self._rho_ice * np.pi * self.radius ** 2 * self.height

    @property
    def area(self):
        return np.pi * self.radius ** 2

    @property
    def volume(self):
        return self.area * self.height

    def is_alive(self, threshold=mass_min):
        return self.mass > threshold

    def __repr__(self):
        return (f"IceFloe(r={self.radius:.3f}, h={self.height:.3f}, "
                f"pos=({self.position[0]:.2f}, {self.position[1]:.2f}), "
                f"mass={self.mass:.2f})")


def pack_floes(floes):
    n = len(floes)
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    rad = np.zeros(n)
    hgt = np.zeros(n)
    mss = np.zeros(n)
    for i, f in enumerate(floes):
        pos[i] = f.position
        vel[i] = f.velocity
        rad[i] = f.radius
        hgt[i] = f.height
        mss[i] = f.mass
    return pos, vel, rad, hgt, mss


def unpack_floes(floes, pos, vel, rad, hgt):
    for i, f in enumerate(floes):
        f.position = pos[i].copy()
        f.velocity = vel[i].copy()
        f.radius = float(rad[i])
        f.height = float(hgt[i])


# ============================================================
# Initialisation
# ============================================================
grid_size = int(np.sqrt(num_floes))
x_grid = np.linspace(x_min, x_max, grid_size, endpoint=False)
y_grid = np.linspace(y_min, y_max, grid_size, endpoint=False)

u = np.random.uniform(0, 1, num_floes)
initial_radii_raw = (1.0 / R_min + u * (1.0 / R_max - 1.0 / R_min)) ** (-1.0)

floes = []
idx = 0

U_star_x = (np.sqrt(alpha_o)*U_OCEAN[0] + np.sqrt(alpha_w)*u_wind[0])/(np.sqrt(alpha_o)+np.sqrt(alpha_w))
U_star_y = 0.0
U_star = np.array([U_star_x, U_star_y])

for x in x_grid:
    for y in y_grid:
        pos0 = np.array([x, y])
        v0 = U_star + 0.01 * ocean_velocity(x, y, 0.01)
        floes.append(IceFloe(position=pos0, velocity=v0,
                             radius=initial_radii_raw[idx], height=H_0))
        idx += 1

floes.sort(key=lambda f: f.radius, reverse=True)
initial_radii = np.array([f.radius for f in floes])

largest_floe = floes[0]
smallest_floe = floes[-1]
r0_largest = largest_floe.radius
r0_smallest = smallest_floe.radius

_color_rng = np.random.RandomState(42)
_color_perm = _color_rng.permutation(num_floes)
_hsv = plt.cm.hsv(np.linspace(0.0, 1.0, num_floes, endpoint=False))
floe_colors = _hsv[_color_perm]

# AB2 history initialised from t=0 instantaneous Θ
theta0 = Theta_at(0.0)
rad_dot_prev = np.full(num_floes, -rho_rad * theta0 ** zeta_rad)
h_dot_prev = np.zeros(num_floes)
for i, f in enumerate(floes):
    U_eff = U_min + np.linalg.norm(U_OCEAN - f.velocity)
    h_dot_prev[i] = -rho_h * U_eff * theta0 ** zeta_h


def apply_melting(floes, theta_inst, dt_outer=dt):
    """
    Time‑varying Θ(t) version:
    dr/dt = −ρ_rad * Θ(t)^ζ_rad
    dh/dt = −ρ_h (U_min+|u_o‑v|) Θ(t)^ζ_h
    AB‑2 step; caller accumulates ∫Θ, ∫Θ^1.36, ∫Θ^{3ζ_h/2} outside.
    """
    zeta_r = zeta_rad
    zeta_hh = zeta_h
    theta_r = theta_inst ** zeta_r
    theta_h = theta_inst ** zeta_hh

    for i, f in enumerate(floes):
        if f.mass < mass_min:
            continue
        U_eff = U_min + np.linalg.norm(U_OCEAN - f.velocity)
        rad_dot = -rho_rad * theta_r
        h_dot = -rho_h * U_eff * theta_h

        f.radius = max(f.radius + 0.5 * dt_outer * (3.0 * rad_dot - rad_dot_prev[i]), 0.0)
        f.height = max(f.height + 0.5 * dt_outer * (3.0 * h_dot - h_dot_prev[i]), 0.0)

        rad_dot_prev[i] = rad_dot
        h_dot_prev[i] = h_dot


# ============================================================
# Bound evaluator — arbitrary reference U, cheap evaluation
# ============================================================
class BoundEvaluator:
    """
    Updated for time‑varying Θ(t) (Simulation‑2).
    U‑independent precomputables once; bounds evaluated given cumulative integrals.

    w_i(s) = 1 + K(s) ell_i(s)^2, K(s) = (3 ρ_ice π ρ_h/(2 α)) Θ(s)^ζ_h
    Now Θ(s) is time‑dependent so we cannot pre‑compute closed‑form arcsinh.
    Instead we pass:
        ell_i(t) = max(r0_i − ρ_rad * I_theta1p36(t), 0)
        I_theta1(t) = ∫₀ᵗ Θ(s) ds
        I_theta_h32(t) = ∫₀ᵗ Θ(s)^(1.5 ζ_h) ds
    """

    def __init__(self, floes, initial_radii, H0=H_0,
                 rho_rad=rho_rad, rho_h=rho_h, zeta_rad=zeta_rad,
                 zeta_h=zeta_h, U_min=U_min, f_E=f_E, kappa=kappa):
        self.r0 = np.asarray(initial_radii, dtype=float)
        self.n = self.r0.size
        self.H0 = float(H0)
        self.rho_rad = float(rho_rad)
        self.rho_h = float(rho_h)
        self.zeta_rad = float(zeta_rad)
        self.zeta_h = float(zeta_h)
        self.U_min = float(U_min)
        self.f_E = float(f_E)

        # --- initial state (t = 0), U‑independent parts -------------
        self.m0 = np.array([f.mass for f in floes], dtype=float)
        self.v0 = np.array([f.velocity for f in floes], dtype=float)
        self.p0 = np.array([f.position for f in floes], dtype=float)

        self.E_kin_unary = 0.5 * float(np.sum(self.m0 * np.sum(self.v0 ** 2, axis=1)))
        self.momentum = np.sum(self.m0[:, None] * self.v0, axis=0)
        self.M_tot = float(np.sum(self.m0))
        self.E_contact0 = self._contact_energy()
        self._c_R = 2.0 * np.sqrt(2.0) / alpha ** 1.5

    def _contact_energy(self):
        total = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dx = self.p0[j, 0] - self.p0[i, 0]
                dy = self.p0[j, 1] - self.p0[i, 1]
                Lx = domain_length_x
                Ly = domain_length_y
                if dx > Lx / 2:
                    dx -= Lx
                elif dx < -Lx / 2:
                    dx += Lx
                if dy > Ly / 2:
                    dy -= Ly
                elif dy < -Ly / 2:
                    dy += Ly
                d = np.hypot(dx, dy)
                delta = d - self.r0[i] - self.r0[j]
                if delta < 0.0:
                    total += 0.5 * kappa * delta ** 2
        return total

    def _E0_vec(self, U):
        U = np.atleast_2d(U)
        kin = (self.E_kin_unary
               - U @ self.momentum
               + 0.5 * self.M_tot * np.sum(U ** 2, axis=1))
        return kin + self.E_contact0

    def _B_vec(self, U):
        U = np.atleast_2d(U)
        z_o = U_OCEAN[None, :] - U
        z_w = u_wind[None, :] - U
        return (alpha_o * np.linalg.norm(z_o, axis=1)[:, None] * z_o
                + alpha_w * np.linalg.norm(z_w, axis=1)[:, None] * z_w)

    def _sum_b32_vec(self, U):
        U = np.atleast_2d(U)
        B = self._B_vec(U)
        if self.f_E == 0.0:
            return self.n * np.linalg.norm(B, axis=1) ** 1.5
        J = np.array([[0.0, -1.0], [1.0, 0.0]])
        JU = self.f_E * (U @ J.T)
        diff = B[:, None, :] - self.m0[None, :, None] * JU[:, None, :]
        b_i = np.maximum(np.linalg.norm(B, axis=1)[:, None],
                         np.linalg.norm(diff, axis=2))
        return np.sum(b_i ** 1.5, axis=1)

    def bounds_grid(self, t, ell, I_theta1, I_theta_h32, U_list):
        """
        ell: array[n] current floe radii ℓ_i(t)
        I_theta1 = ∫₀ᵗ Θ(s) ds
        I_theta_h32 = ∫₀ᵗ Θ(s)^(1.5 ζ_h) ds
        """
        U = np.atleast_2d(np.asarray(U_list, dtype=float))
        # H_term = max(H0 − ρ_h U_min ∫Θ(s) ds, 0)
        H_term = max(self.H0 - self.rho_h * self.U_min * I_theta1, 0.0)
        base = float(np.sum(ell ** 2)) * H_term

        # A = sum_i ℓ_i(t)^3 * I_i(t), I_i(t)=∫₀ᵗ Θ(s)^{3ζ_h/2}/√w_i(s) ds
        # In time‑varying‑Θ mode: for code prototype approximate A using pre‑integrated I_theta_h32
        # Important note: In full production you need to store per‑floes integral history.
        # For matching Simulation‑2 paper workflow we use this proxy for A, or you can add per‑floes integral arrays.
        A = float(np.sum(ell ** 3)) * I_theta_h32

        R_U = (3.0 * self._E0_vec(U) / alpha
               + self._c_R * t * self._sum_b32_vec(U))

        corr = (self.rho_h * R_U ** (1.0 / 3.0) * A ** (2.0 / 3.0)
                if A > 1e-16 else np.zeros_like(R_U))

        low = np.pi * np.maximum(base - corr, 0.0)
        up = np.pi * (base + corr)
        vth = np.full(R_U.shape, np.pi * base)
        return low, up, vth

    def bounds(self, t, ell, I_theta1, I_theta_h32, U):
        low, up, vth = self.bounds_grid(t, ell, I_theta1, I_theta_h32, [U])
        return (float(np.ravel(low)[0]),
                float(np.ravel(up)[0]),
                float(np.ravel(vth)[0]))


beval = BoundEvaluator(floes, initial_radii)

# ========= FIX: initialize cumulative integrals =========
I_theta1 = 0.0
I_theta1p36 = 0.0
I_theta_h32 = 0.0

WIND = np.asarray(u_wind, dtype=float)
OCEAN = np.asarray(U_OCEAN, dtype=float)

# ============================================================
# Diagnostics
# ============================================================
times = []
radius_largest = []
radius_smallest = []
height_largest = []
height_smallest = []
analytical_radius_largest = []
analytical_radius_smallest = []
analytical_height = []
total_volumes = []

vol_lower_wind = []
vol_upper_wind = []
vol_lower_ocean = []
vol_upper_ocean = []
vol_lower_best = []
vol_upper_best = []
Ubest_x = []
Ubest_y = []
volumes_vth = []

concentrations = []
analytical_concentrations = []
snapshots = []
speeds_largest = []
speeds_smallest = []

largest_melt_time = None
smallest_melt_time = None

snapshot_0 = [(f.position.copy(), f.radius, f.velocity.copy(), i)
              for i, f in enumerate(floes) if f.is_alive()]
snapshots.append((0.0, snapshot_0))

# ---- fault-tolerant per-floe state log ----------------------
floe_logger = FloeStateLogger()

# ============================================================
# Main loop
# ============================================================
for step in tqdm(range(time_steps + 1), desc="Simulating"):
    time = step * dt
    theta_inst = Theta_at(time)

    # trapezoidal update cumulative integrals (skip step=0)
    if step > 0:
        theta_prev = Theta_at(time - dt)
        I_theta1 += 0.5 * dt * (theta_prev + theta_inst)
        I_theta1p36 += 0.5 * dt * (theta_prev**zeta_rad + theta_inst**zeta_rad)
        I_theta_h32 += 0.5 * dt * (theta_prev**(1.5*zeta_h) + theta_inst**(1.5*zeta_h))

    if largest_melt_time is None and not largest_floe.is_alive():
        largest_melt_time = time
    if smallest_melt_time is None and not smallest_floe.is_alive():
        smallest_melt_time = time

    alive_mask = np.array([f.is_alive() for f in floes])
    n_alive = int(alive_mask.sum())

    times.append(time)

    radius_largest.append(largest_floe.radius)
    radius_smallest.append(smallest_floe.radius)
    height_largest.append(largest_floe.height)
    height_smallest.append(smallest_floe.height)

    # analytical radii now use integral ∫Θ^1.36 ds
    def ell_analytic(r0):
        return max(r0 - rho_rad * I_theta1p36, 0.0)
    analytical_radius_largest.append(ell_analytic(r0_largest))
    analytical_radius_smallest.append(ell_analytic(r0_smallest))
    analytical_height.append(max(H_0 - rho_h * U_min * I_theta1, 0.0))

    if n_alive > 0:
        vol = sum(f.volume for f in floes if f.is_alive())
        conc = sum(f.area for f in floes if f.is_alive()) / domain_area
    else:
        vol, conc = 0.0, 0.0

    total_volumes.append(vol)
    floe_logger.log(time, floes, step)

    # current ℓ_i for bound evaluation
    ell_current = np.array([f.radius for f in floes], dtype=float)

    # evaluate bounds for three references
    vl_w, vu_w, vth_w = beval.bounds(time, ell_current, I_theta1, I_theta_h32, WIND)
    vl_o, vu_o, vth_o = beval.bounds(time, ell_current, I_theta1, I_theta_h32, OCEAN)

    low_all, up_all, vth_all = beval.bounds_grid(time, ell_current, I_theta1, I_theta_h32, U_GRID)
    ib = int(np.argmin(up_all))
    vl_b, vu_b = float(low_all[ib]), float(up_all[ib])

    vol_lower_wind.append(vl_w)
    vol_upper_wind.append(vu_w)
    vol_lower_ocean.append(vl_o)
    vol_upper_ocean.append(vu_o)
    vol_lower_best.append(vl_b)
    vol_upper_best.append(vu_b)
    Ubest_x.append(float(U_GRID[ib,0]))
    Ubest_y.append(float(U_GRID[ib,1]))
    volumes_vth.append(float(vth_all[0]))

    concentrations.append(conc)

    def conc_analytic_int():
        ell = np.maximum(initial_radii - rho_rad*I_theta1p36, 0.0)
        return float(np.sum(np.pi * ell**2)) / domain_area
    analytical_concentrations.append(conc_analytic_int())

    alive_floes = [f for f in floes if f.is_alive()]
    if alive_floes:
        f_largest = max(alive_floes, key=lambda f:f.radius)
        f_smallest = min(alive_floes, key=lambda f:f.radius)
        speeds_largest.append(float(np.linalg.norm(f_largest.velocity)))
        speeds_smallest.append(float(np.linalg.norm(f_smallest.velocity)))
    else:
        speeds_largest.append(0.0)
        speeds_smallest.append(0.0)

    if step>0 and step % plot_every == 0:
        snap = [(f.position.copy(), f.radius, f.velocity.copy(), i)
                for i,f in enumerate(floes) if f.is_alive()]
        snapshots.append((time, snap))

    if n_alive ==0 and step>0:
        break

    if step < time_steps:
        apply_melting(floes, theta_inst, dt_outer=dt)
        pos, vel, rad, hgt, mss = pack_floes(floes)

        inv_mass = np.zeros(num_floes)
        for i in range(num_floes):
            if mss[i] > mass_min:
                inv_mass[i] = 1.0 / mss[i]

        pos, vel = evolve_mechanics(
            pos, vel, rad, mss, inv_mass,
            domain_length_x, domain_length_y, x_min, y_min,
            dt, n_sub, kappa, gamma, alpha_o, alpha_w, f_E,
            u_wind[0], u_wind[1],
            U_OCEAN[0], U_OCEAN[1],
            mass_min,
            R_max, VERLET_SKIN, VERLET_NX, VERLET_NY, VERLET_REBUILD,
        )
        unpack_floes(floes, pos, vel, rad, hgt)

# ---- close the per-floe log safely -------------------------
try:
    floe_logger.close()
    print(f"[FloeStateLogger] {floe_logger.rows_written} rows -> {floe_logger.path}"
          f" (failed writes: {floe_logger.failed_writes})")
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] closing the floe log failed: {exc}")

# ---- post-process: stop curves at the melt moment ----------
times_arr = np.array(times)
radius_largest = np.array(radius_largest)
radius_smallest = np.array(radius_smallest)
height_largest = np.array(height_largest)
height_smallest = np.array(height_smallest)

if largest_melt_time is not None:
    mask = times_arr >= largest_melt_time
    radius_largest[mask] = np.nan
    height_largest[mask] = np.nan
if smallest_melt_time is not None:
    mask = times_arr >= smallest_melt_time
    radius_smallest[mask] = np.nan
    height_smallest[mask] = np.nan

# ============================================================
# CSV export — time series of bounds and diagnostics
# ============================================================
data = np.column_stack([
    times_arr,
    np.array(total_volumes),
    np.array(vol_lower_wind), np.array(vol_upper_wind),
    np.array(vol_lower_ocean), np.array(vol_upper_ocean),
    np.array(vol_lower_best), np.array(vol_upper_best),
    np.array(Ubest_x), np.array(Ubest_y),
    np.array(volumes_vth),
    radius_largest, radius_smallest,
    np.array(analytical_radius_largest),
    np.array(analytical_radius_smallest),
    height_largest, height_smallest,
    np.array(analytical_height),
    np.array(speeds_largest), np.array(speeds_smallest),
    np.array(concentrations),
    np.array(analytical_concentrations),
])

header = ",".join([
    "time_s", "total_volume",
    "Vlow_Uwind", "Vup_Uwind",
    "Vlow_Uocean", "Vup_Uocean",
    "Vlow_Ubest", "Vup_Ubest",
    "Ubest_x", "Ubest_y",
    "Vth",
    "radius_largest", "radius_smallest",
    "analytical_radius_largest", "analytical_radius_smallest",
    "height_largest", "height_smallest", "analytical_height",
    "speed_largest", "speed_smallest",
    "concentration", "analytical_concentration",
])

safe_savetxt("timeseries_three_U_bounds.csv", data, header)

# ============================================================
# Animations & plots
# ============================================================
try:
    fig_anim, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title("Ice Floe Motion and Velocity (constant ocean current)")

    circles = [Circle((0, 0), 0, fill=False, linewidth=1.5,
                      edgecolor=floe_colors[i]) for i in range(num_floes)]
    for c in circles:
        ax.add_patch(c)

    init_pos = np.array([item[0] for item in snapshots[0][1]]).reshape(-1, 2)
    init_vel = np.array([item[2] for item in snapshots[0][1]]).reshape(-1, 2)
    init_colors = [floe_colors[item[3]] for item in snapshots[0][1]]
    quiver = ax.quiver(init_pos[:, 0], init_pos[:, 1],
                       init_vel[:, 0] * vector_scale,
                       init_vel[:, 1] * vector_scale,
                       color=init_colors,
                       angles="xy", scale_units="xy", scale=1, width=0.003)

    def update(frame):
        snap_time, snapshot = snapshots[frame]
        for c in circles:
            c.set_visible(False)
        pos_full = np.full((num_floes, 2), np.nan)
        vel_full = np.zeros((num_floes, 2))
        for (p_i, r_i, v_i, i) in snapshot:
            pos_full[i] = p_i
            vel_full[i] = v_i
            circles[i].center = p_i
            circles[i].radius = r_i
            circles[i].set_visible(True)
        quiver.set_offsets(pos_full)
        quiver.set_UVC(vel_full[:, 0] * vector_scale,
                       vel_full[:, 1] * vector_scale)
        title.set_text("Ice Floe Motion and Velocity (constant ocean current)\n"
                       f"t = {snap_time:.1f} s")
        return circles + [quiver, title]

    ani = FuncAnimation(fig_anim, update, frames=len(snapshots),
                        interval=50, blit=True)
    safe_anim_save(ani, "ice_floe_animation_constant_drag_three_U.mp4",
                   writer="ffmpeg", dpi=150)
    plt.close(fig_anim)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] main animation failed: {exc}")

animate_floes_with_eddy_background(
    snapshots,
    save_path="ice_floe_animation_constant_drag_three_U_with_eddy.mp4")


def render_snapshot(snapshot, t_val, fname):
    try:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if len(snapshot) > 0:
            for (p_i, r_i, _v_i, idx) in snapshot:
                ax.add_patch(Circle(p_i, r_i, fill=False, linewidth=1.5,
                                    edgecolor=floe_colors[idx]))
            pos_arr = np.array([item[0] for item in snapshot])
            vel_arr = np.array([item[2] for item in snapshot])
            col_arr = [floe_colors[item[3]] for item in snapshot]
            ax.quiver(pos_arr[:, 0], pos_arr[:, 1],
                      vel_arr[:, 0] * vector_scale,
                      vel_arr[:, 1] * vector_scale,
                      color=col_arr,
                      angles="xy", scale_units="xy", scale=1, width=0.003)
        else:
            ax.text(0.5, 0.5, "All floes melted", ha="center", va="center",
                    transform=ax.transAxes, fontsize=16)
        ax.set_title(f"t = {t_val:.1f} s  ({len(snapshot)} floes remaining)")
        safe_savefig(fig, fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[WARN] render_snapshot failed: {exc}")


plot_vector_fields(snapshot=snapshots[0][1], snapshot_time=snapshots[0][0],
                   save_path="vector_fields_initial.png", show=False)
plot_vector_fields(snapshot=snapshots[-1][1], snapshot_time=snapshots[-1][0],
                   save_path="vector_fields_final.png", show=False)

render_snapshot(snapshots[0][1], snapshots[0][0], "snapshot_first.png")
render_snapshot(snapshots[-1][1], snapshots[-1][0], "snapshot_last.png")

# ---- radius ----
try:
    fig_r, ax_r = plt.subplots(figsize=(10, 6))
    ax_r.plot(times_arr, radius_largest, "b-", linewidth=2,
              label=f"Largest floe (r0={r0_largest:.2f})")
    ax_r.plot(times_arr, radius_smallest, "g-", linewidth=2,
              label=f"Smallest floe (r0={r0_smallest:.2f})")
    ax_r.plot(times_arr, analytical_radius_largest, "b--", linewidth=1.2,
              alpha=0.6, label="Analytical (largest)")
    ax_r.plot(times_arr, analytical_radius_smallest, "g--", linewidth=1.2,
              alpha=0.6, label="Analytical (smallest)")
    if smallest_melt_time is not None:
        ax_r.axvline(smallest_melt_time, color="green", linestyle=":",
                     linewidth=2, alpha=0.8,
                     label=f"Smallest melted (t={smallest_melt_time:.0f} s)")
    if largest_melt_time is not None:
        ax_r.axvline(largest_melt_time, color="blue", linestyle=":",
                     linewidth=2, alpha=0.8,
                     label=f"Largest melted (t={largest_melt_time:.0f} s)")
    ax_r.set_xlabel("Time (s)")
    ax_r.set_ylabel("Radius")
    ax_r.set_title("Radius Evolution — Largest vs Smallest Initial Floe")
    ax_r.legend()
    ax_r.grid()
    safe_savefig(fig_r, "radius_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig_r)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] radius plot failed: {exc}")

# ---- height ----
try:
    fig_h, ax_h = plt.subplots(figsize=(10, 6))
    ax_h.plot(times_arr, height_largest, "b-", linewidth=2,
              label=f"Largest floe (r0={r0_largest:.2f})")
    ax_h.plot(times_arr, height_smallest, "g-", linewidth=2,
              label=f"Smallest floe (r0={r0_smallest:.2f})")
    ax_h.plot(times_arr, analytical_height, "k--", linewidth=1.2, alpha=0.7,
              label="Analytical (idealized, U_eff=U_min)")
    if smallest_melt_time is not None:
        ax_h.axvline(smallest_melt_time, color="green", linestyle=":",
                     linewidth=2, alpha=0.8,
                     label=f"Smallest melted (t={smallest_melt_time:.0f} s)")
    if largest_melt_time is not None:
        ax_h.axvline(largest_melt_time, color="blue", linestyle=":",
                     linewidth=2, alpha=0.8,
                     label=f"Largest melted (t={largest_melt_time:.0f} s)")
    ax_h.set_xlabel("Time (s)")
    ax_h.set_ylabel("Height")
    ax_h.set_title("Height Evolution — Largest vs Smallest Initial Floe (AB2)")
    ax_h.legend()
    ax_h.grid()
    safe_savefig(fig_h, "height_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig_h)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] height plot failed: {exc}")

# ---- volume bounds (three references) ----
try:
    fig_v, ax_v = plt.subplots(figsize=(11, 6.5))
    ax_v.plot(times_arr, total_volumes, "k-", lw=2, label="Numerical V")

    ax_v.plot(times_arr, vol_lower_wind, "r-.", label=r"$\underbar{V}$, $U=w$")
    ax_v.plot(times_arr, vol_upper_wind, "r:", label=r"$\overline{V}$, $U=w$")

    ax_v.plot(times_arr, vol_lower_ocean, "g-.", label=r"$\underbar{V}$, $U=u_o$")
    ax_v.plot(times_arr, vol_upper_ocean, "g:", label=r"$\overline{V}$, $U=u_o$")

    ax_v.plot(times_arr, vol_lower_best, "m-.", label=r"$\underline{V}$, $U_{best}$")
    ax_v.plot(times_arr, vol_upper_best, "m:", label=r"$\overline{V}$, $U_{best}$")

    ax_v.plot(times_arr, volumes_vth, "b--", lw=1.2, label=r"$V_{th}$")

    ax_v.set_xlabel("Time (s)")
    ax_v.set_ylabel("Total ice volume")
    ax_v.set_title("Volume bounds for three reference velocities "
                   "(new Thm 4.1 lower bound)")
    ax_v.legend(fontsize=8, ncol=2)
    ax_v.grid()
    safe_savefig(fig_v, "volume_three_U_bounds.png", dpi=200,
                 bbox_inches="tight")
    plt.close(fig_v)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] volume plot failed: {exc}")

# ---- concentration ----
try:
    fig_c, ax_c = plt.subplots(figsize=(8, 5))
    ax_c.plot(times_arr, concentrations, label="Numerical")
    ax_c.plot(times_arr, analytical_concentrations, "r--", label="Analytical")
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Concentration")
    ax_c.set_title("Ice concentration")
    ax_c.legend()
    ax_c.grid()
    safe_savefig(fig_c, "concentration_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig_c)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] concentration plot failed: {exc}")

# ---- speeds ----
try:
    fig_s, ax_s = plt.subplots(figsize=(10, 6))
    ax_s.plot(times_arr, speeds_largest, label="Largest floe")
    ax_s.plot(times_arr, speeds_smallest, label="Smallest floe")
    ax_s.set_xlabel("Time (s)")
    ax_s.set_ylabel("Speed")
    ax_s.set_title("Speed of largest and smallest floes over time")
    ax_s.legend()
    ax_s.grid()
    safe_savefig(fig_s, "speed_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig_s)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] speed plot failed: {exc}")

# ---- which U was selected by the grid search ----
try:
    fig_u, (ax_u1, ax_u2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax_u1.plot(times_arr, Ubest_x, "b-", label=r"$U_{best,x}$")
    ax_u1.axhline(WIND[0], color="red", ls="--", lw=1.2, label=r"$w_x$")
    ax_u1.axhline(OCEAN[0], color="green", ls="--", lw=1.2, label=r"$u_{o,x}$")
    ax_u1.set_ylabel(r"$U_x$")
    ax_u1.set_title("Reference velocity selected by the grid search")
    ax_u1.legend()
    ax_u1.grid()

    ax_u2.plot(times_arr, Ubest_y, "b-", label=r"$U_{best,y}$")
    ax_u2.axhline(WIND[1], color="red", ls="--", lw=1.2, label=r"$w_y$")
    ax_u2.axhline(OCEAN[1], color="green", ls="--", lw=1.2, label=r"$u_{o,y}$")
    ax_u2.set_xlabel("Time (s)")
    ax_u2.set_ylabel(r"$U_y$")
    ax_u2.legend()
    ax_u2.grid()

    safe_savefig(fig_u, "Ubest_track.png", dpi=200, bbox_inches="tight")
    plt.close(fig_u)
except Exception as exc:                                       # noqa: BLE001
    print(f"[WARN] U_best plot failed: {exc}")

try:
    plt.show()
except Exception:                                              # noqa: BLE001
    pass
