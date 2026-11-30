r'''
Baseline model — OPTIMIZED
    Constant ocean current (0.3, 0) m/s (was time-varying eddy)
    Eddy field used ONLY as initial velocity of floes
    Per-floe unique colors for visual tracking

Setting:
    Radius follows power law (N(R) ~ R^-2)
    Uniform thickness
    Non-uniform ocean EDDY used as initial velocity field
    Constant horizontal ocean current (0.3, 0) m/s thereafter
    Considers mechanical interaction between floes
    Parameters are not time homogeneous (temperature, melting)

Optimizations:
    - Verlet neighbour list with cell decomposition (O(n·k) instead of O(n²))
    - Symmetric pair forces (i<j only)
    - Melting moved to outer timestep (AB2 with dt=30)
    - Precomputed reciprocal mass
    - NO eddy recomputation in mechanics loop (ocean is constant → huge speedup)
    - Reduced animation snapshots
    - Per-floe colors for spatial tracking

Changes:
    - Uses newest bounds (updated 17-11-2026)
    - Add corollary 4.3 bounds
    - NEW sharpened lower bound (replaces Thm 4.1's \underline{V}):
          \underline{V}(t) = π [ Σ_i ℓ_i(t)^2 (H_i - ϱ_h U_min Θ^{ς_h} t)_+
                               - ϱ_h R_U(t)^{1/3}
                                 ( Σ_i ℓ_i(t)^3 ∫_0^t Θ^{3ς_h/2}/√(w_i(s)) ds )^{2/3} ]_+
          w_i(s) = 1 + (3 ρ_ice π ϱ_h / (2 α)) ℓ_i(s)^2 Θ^{ς_h},   α = α_o + α_w
    - NEW: dumps per-floe state (position, velocity, radius, height, mass)
           at EVERY timestep to floe_trajectories_all.csv, so bounds can be
           re-evaluated offline without re-running the simulation.
'''
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from tqdm import tqdm
from numba import njit
import os

plt.rcParams["animation.ffmpeg_path"] = (
    r"C:\Users\Julian\Downloads\ffmpeg-2026-10-22-git-bf0e831606-essentials_build"
    r"\ffmpeg-2026-10-22-git-bf0e831606-essentials_build\bin\ffmpeg.exe"
)

np.random.seed(1)

# ============================================================
# Parameters (MATCH REVISED MANUSCRIPT: f_E=0, T_o CONSTANT, u=w=(0.3,0))
# ============================================================
num_floes = 100
T_floe = -1.9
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
f_E = 0.0          # <==== MANUSCRIPT: Coriolis turned OFF

x_min, x_max = -20, 20
y_min, y_max = -20, 20
domain_length_x = x_max - x_min
domain_length_y = y_max - y_min
domain_area = domain_length_x * domain_length_y

# --- Eddy field geometry (used ONLY for initial velocities) ---
EDDY_DENOM = 4.41

# --- CONSTANT ocean temperature (NO diurnal oscillation now) ---
T_OCEAN = 2.0
theta_const = T_OCEAN - T_floe
theta_const = max(theta_const, 0.0)

# ---- Constant ocean current AND wind: u = w = (0.3,0) ----
U_OCEAN = np.array([0.3, 0.0])
u_wind = U_OCEAN.copy()

# Eddy amplitude at t=0 — used ONLY for initial velocities
EDDY_AMP_MEAN = 0.2
EDDY_AMP_AMP  = 0.2
EDDY_AMP_0 = EDDY_AMP_MEAN + EDDY_AMP_AMP

time_tot = 2 * 86400.0
dt = 30
time_steps = int(np.round(time_tot / dt))
# Snapshot windows: first 3 minutes at T = 0, 6, 12, 18 hours
snapshot_interval = 6 * 3600
snapshot_window_steps = 6  # 6 x 30 seconds = 3 minutes

snapshot_anchor_steps = [
    int(t / dt) for t in (0, 6 * 3600, 12 * 3600, 18 * 3600)
]

dt_mech = 5e-5
n_sub = int(dt / dt_mech)
vector_scale = 5

# --- Verlet / cell-list parameters ---
VERLET_SKIN   = 1.0
VERLET_RCUT   = 2.0 * R_max + VERLET_SKIN
VERLET_NX     = max(3, int(domain_length_x / VERLET_RCUT))
VERLET_NY     = max(3, int(domain_length_y / VERLET_RCUT))
VERLET_REBUILD = 200


# ============================================================
# Eddy velocity field (Host function) — used ONLY for initialization
# ============================================================
def ocean_velocity(x, y, eamp=EDDY_AMP_0):
    """Eddy pattern (t=0). Used to initialize floe velocities only."""
    x_scaled = (x / x_max) * np.pi
    y_scaled = (y / y_max) * np.pi
    phi = np.exp((np.cos(x_scaled) + np.cos(y_scaled) - 2.0) / EDDY_DENOM)
    vx = eamp * phi * (-np.sin(y_scaled))
    vy = eamp * phi * ( np.sin(x_scaled))
    return np.array([vx, vy])


# ============================================================
# Vector-field plotting helper — shows constant ocean current
# ============================================================
def plot_vector_fields(snapshot=None, snapshot_time=None,
                       n_grid=25, save_path="vector_fields_constant_drag_coeff_ex1_setting.png",
                       show=True):
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    tval = 0.0 if snapshot_time is None else snapshot_time

    L_target = 1.5 * (x_max - x_min) / n_grid

    # --- Constant ocean current (single reference arrow) ---
    ax.quiver([x_min + 2.5], [y_min + 5.0],
              [U_OCEAN[0]], [U_OCEAN[1]],
              color="blue", angles="xy", scale_units="xy",
              scale=0.5, width=0.006,
              label=f"Ocean current ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f}) m/s")
    ax.text(x_min + 3.0, y_min + 4.0,
            f"ocean = ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f})",
            color="blue", fontsize=9)

    # --- Wind (now identical to ocean per manuscript) ---
    ax.quiver([x_min + 2.5], [y_max - 2.5],
              [u_wind[0]], [u_wind[1]],
              color="red", angles="xy", scale_units="xy",
              scale=0.5, width=0.006, label="Wind")
    ax.text(x_min + 3.0, y_max - 3.0,
            f"wind = ({u_wind[0]:.2f}, {u_wind[1]:.2f})",
            color="red", fontsize=9)

    # --- Floe snapshot (colored by floe index) ---
    vmag = 0.0
    if snapshot is not None and len(snapshot) > 0:
        p    = np.array([item[0] for item in snapshot])
        r    = np.array([item[1] for item in snapshot])
        v    = np.array([item[2] for item in snapshot])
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
            ax.text(0, 0, "Floe velocities ≈ 0",
                    ha="center", va="center", color="black", fontsize=10)

    ax.set_title(f"Vector fields (Revised setting: u=w, constant T_o, f_E=0)   t = {tval:.1f} s\n"
                 f"Ocean/wind = ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f}),  "
                 f"T_ocean = {T_OCEAN:.2f}°C")
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ============================================================
# Animation: floes moving under the (constant) ocean current
# ============================================================
def animate_floes_with_eddy_background(snapshots, n_grid=20,
                                      save_path="ice_floe_animation_constant_drag_coeff_ex1_setting_with_eddy.mp4",
                                      interval=50, dpi=150):
    if len(snapshots) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    # Background arrow fields are constant — single reference arrows
    ax.quiver([x_min + 2.5], [y_min + 5.0],
              [U_OCEAN[0]], [U_OCEAN[1]],
              color="blue", angles="xy", scale_units="xy",
              scale=0.5, width=0.006,
              label=f"Ocean ({U_OCEAN[0]:.2f}, {U_OCEAN[1]:.2f})")
    ax.quiver([x_min + 2.5], [y_max - 2.5],
              [u_wind[0]], [u_wind[1]],
              color="red", angles="xy", scale_units="xy",
              scale=0.5, width=0.006, label="Wind")

    # Per-floe colored circles
    circles = [Circle((0, 0), 0, fill=False, linewidth=1.2,
                      edgecolor=floe_colors[i])
               for i in range(num_floes)]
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

        title.set_text(
            f"Ice floes, revised setting (u=w, constant T_o, f_E=0)   "
            f"t = {snap_time:.1f} s"
        )
        return circles + [title]

    ani = FuncAnimation(fig, update, frames=len(snapshots),
                        interval=interval, blit=False)
    ani.save(save_path, writer="ffmpeg", dpi=dpi)
    plt.close(fig)


# ============================================================
# OPTIMIZED numba kernels (f_E now passed as zero)
# ============================================================

@njit(cache=True)
def build_verlet_list(pos, r_cut, Lx, Ly, x_min, y_min, nx_cells, ny_cells):
    n = pos.shape[0]
    cell_dx = Lx / nx_cells
    cell_dy = Ly / ny_cells

    max_pairs = n * (n - 1) // 2
    pair_i = np.empty(max_pairs, dtype=np.int64)
    pair_j = np.empty(max_pairs, dtype=np.int64)

    cell_head    = np.full(nx_cells * ny_cells, -1, dtype=np.int64)
    next_in_cell = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        ix = int((pos[i, 0] - x_min) / cell_dx)
        iy = int((pos[i, 1] - y_min) / cell_dy)
        if ix < 0: ix = 0
        elif ix >= nx_cells: ix = nx_cells - 1
        if iy < 0: iy = 0
        elif iy >= ny_cells: iy = ny_cells - 1
        c = iy * nx_cells + ix
        next_in_cell[i] = cell_head[c]
        cell_head[c] = i

    n_pairs  = 0
    r_cut2   = r_cut * r_cut
    Lx_half  = Lx / 2.0
    Ly_half  = Ly / 2.0

    for i in range(n):
        ix = int((pos[i, 0] - x_min) / cell_dx)
        iy = int((pos[i, 1] - y_min) / cell_dy)
        if ix < 0: ix = 0
        elif ix >= nx_cells: ix = nx_cells - 1
        if iy < 0: iy = 0
        elif iy >= ny_cells: iy = ny_cells - 1

        for dy_c in range(-1, 2):
            for dx_c in range(-1, 2):
                jx = (ix + dx_c) % nx_cells
                jy = (iy + dy_c) % ny_cells
                c  = jy * nx_cells + jx
                j  = cell_head[c]
                while j >= 0:
                    if j > i:
                        dx = pos[j, 0] - pos[i, 0]
                        dy = pos[j, 1] - pos[i, 1]
                        if dx >  Lx_half: dx -= Lx
                        elif dx < -Lx_half: dx += Lx
                        if dy >  Ly_half: dy -= Ly
                        elif dy < -Ly_half: dy += Ly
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
    """
    Symmetric pair forces + per-floe ocean/wind/Coriolis forces.
    Ocean velocity is CONSTANT (u_ocean_x, u_ocean_y).
    """
    Lx_half = Lx / 2.0
    Ly_half = Ly / 2.0

    for i in range(n):
        Fx[i] = 0.0
        Fy[i] = 0.0

    # --- contact forces, each unordered pair once ---
    for k in range(pair_i.shape[0]):
        i = pair_i[k]
        j = pair_j[k]
        if mass[i] < mass_min or mass[j] < mass_min:
            continue
        dx = pos[j, 0] - pos[i, 0]
        dy = pos[j, 1] - pos[i, 1]
        if dx >  Lx_half: dx -= Lx
        elif dx < -Lx_half: dx += Lx
        if dy >  Ly_half: dy -= Ly
        elif dy < -Ly_half: dy += Ly
        d = np.sqrt(dx * dx + dy * dy)
        if d < 1e-9: d = 1e-9
        nx = dx / d
        ny = dy / d
        delta = d - rad[i] - rad[j]
        if delta < 0.0:
            dvx = vel[i, 0] - vel[j, 0]
            dvy = vel[i, 1] - vel[j, 1]
            q   = dvx * nx + dvy * ny
            F_mag = kappa * delta - gamma * q
            if F_mag < 0.0:
                Fx[i] += F_mag * nx;  Fy[i] += F_mag * ny
                Fx[j] -= F_mag * nx;  Fy[j] -= F_mag * ny

    # --- ocean / wind / Coriolis (f_E=0 in this case) ---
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
    """
    Velocity-Verlet mechanics with CONSTANT ocean current.
    """
    n  = pos.shape[0]
    dt = dt_total / n_sub
    Lx_half = Lx / 2.0
    Ly_half = Ly / 2.0

    Fx = np.empty(n)
    Fy = np.empty(n)

    r_cut = 2.0 * R_max_global + skin
    pair_i, pair_j = build_verlet_list(pos, r_cut, Lx, Ly, x_min, y_min,
                                       nx_cells, ny_cells)

    for sub_step in range(n_sub):
        # --- 1st force evaluation ---
        compute_forces(pos, vel, rad, mass, pair_i, pair_j,
                       u_ocean_x, u_ocean_y,
                       Fx, Fy, n, kappa, gamma, alpha_o, alpha_w, f_E,
                       uwx, uwy, Lx, Ly, mass_min)

        # --- first half-kick & drift ---
        for i in range(n):
            if inv_mass[i] == 0.0:
                continue
            vel[i, 0] += 0.5 * dt * Fx[i] * inv_mass[i]
            vel[i, 1] += 0.5 * dt * Fy[i] * inv_mass[i]
            pos[i, 0] += dt * vel[i, 0]
            pos[i, 1] += dt * vel[i, 1]
            if pos[i, 0] <  x_min:           pos[i, 0] += Lx
            elif pos[i, 0] >= x_min + Lx:    pos[i, 0] -= Lx
            if pos[i, 1] <  y_min:           pos[i, 1] += Ly
            elif pos[i, 1] >= y_min + Ly:    pos[i, 1] -= Ly

        # --- 2nd force evaluation ---
        compute_forces(pos, vel, rad, mass, pair_i, pair_j,
                       u_ocean_x, u_ocean_y,
                       Fx, Fy, n, kappa, gamma, alpha_o, alpha_w, f_E,
                       uwx, uwy, Lx, Ly, mass_min)

        # --- second half-kick ---
        for i in range(n):
            if inv_mass[i] == 0.0:
                continue
            vel[i, 0] += 0.5 * dt * Fx[i] * inv_mass[i]
            vel[i, 1] += 0.5 * dt * Fy[i] * inv_mass[i]

        # --- periodic Verlet-list rebuild ---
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
    def mass(self):   return self._rho_ice * np.pi * self.radius**2 * self.height

    @property
    def area(self):   return np.pi * self.radius**2

    @property
    def volume(self): return self.area * self.height

    def is_alive(self, threshold=mass_min): return self.mass > threshold

    def __repr__(self):
        return (f"IceFloe(r={self.radius:.3f}, h={self.height:.3f}, "
                f"pos=({self.position[0]:.2f}, {self.position[1]:.2f}), "
                f"mass={self.mass:.2f})")


def pack_floes(floes):
    n = len(floes)
    pos = np.zeros((n, 2)); vel = np.zeros((n, 2))
    rad = np.zeros(n); hgt = np.zeros(n); mss = np.zeros(n)
    for i, f in enumerate(floes):
        pos[i] = f.position; vel[i] = f.velocity
        rad[i] = f.radius;   hgt[i] = f.height; mss[i] = f.mass
    return pos, vel, rad, hgt, mss


def unpack_floes(floes, pos, vel, rad, hgt):
    for i, f in enumerate(floes):
        f.position = pos[i].copy()
        f.velocity = vel[i].copy()
        f.radius = float(rad[i])
        f.height = float(hgt[i])


# ============================================================
# Initialization — initial velocity = eddy pattern at t=0
# ============================================================
grid_size = int(np.sqrt(num_floes))
x_grid = np.linspace(x_min, x_max, grid_size, endpoint=False)
y_grid = np.linspace(y_min, y_max, grid_size, endpoint=False)

u = np.random.uniform(0, 1, num_floes)
initial_radii_raw = (1.0 / R_min + u * (1.0 / R_max - 1.0 / R_min)) ** (-1.0)

floes = []
idx = 0
for x in x_grid:
    for y in y_grid:
        pos0 = np.array([x, y])
        v0   = ocean_velocity(x, y, eamp=EDDY_AMP_0)
        floes.append(IceFloe(position=pos0, velocity=v0,
                             radius=initial_radii_raw[idx], height=H_0))
        idx += 1

floes.sort(key=lambda f: f.radius, reverse=True)
initial_radii = np.array([f.radius for f in floes])

largest_floe  = floes[0]
smallest_floe = floes[-1]
r0_largest  = largest_floe.radius
r0_smallest = smallest_floe.radius

# ============================================================
# PER-FLOE COLORS for visual tracking
# ============================================================
_color_rng  = np.random.RandomState(42)
_color_perm = _color_rng.permutation(num_floes)
_hsv        = plt.cm.hsv(np.linspace(0.0, 1.0, num_floes, endpoint=False))
floe_colors = _hsv[_color_perm]

# --- AB2 history, initialised from constant rates ---
rad_dot_const = -rho_rad * (theta_const ** zeta_rad)
h_dot_const_base = -rho_h * U_min * (theta_const ** zeta_h)
rad_dot_prev = np.full(num_floes, rad_dot_const)
h_dot_prev   = np.full(num_floes, h_dot_const_base)


# ============================================================
# Melting — AB2 step, theta CONSTANT
# ============================================================
def apply_melting(floes, time, rad_dot_prev, h_dot_prev, dt_outer=dt):
    """AB2 melting step, theta is constant per revised setting."""
    theta = theta_const
    for i, f in enumerate(floes):
        if f.mass < mass_min:
            continue
        U_eff = U_min + np.linalg.norm(U_OCEAN - f.velocity)
        rad_dot = -rho_rad * theta**zeta_rad
        h_dot   = -rho_h * U_eff * theta**zeta_h
        f.radius = max(f.radius + 0.5 * dt_outer * (3.0 * rad_dot - rad_dot_prev[i]), 0.0)
        f.height = max(f.height + 0.5 * dt_outer * (3.0 * h_dot   - h_dot_prev[i]  ), 0.0)
        rad_dot_prev[i] = rad_dot
        h_dot_prev[i]   = h_dot


# ============================================================
# Analytical Solutions & Bounds — EXACTLY MATCH YOUR LATEX
# ============================================================
U_OCEAN_MAG = float(np.linalg.norm(U_OCEAN))
c_eff = U_min


# Constant theta integrals: ∫_0^t θ^p ds = θ^p * t
def I_R(t):
    return (theta_const ** zeta_rad) * t


def I_H(t):
    return c_eff * (theta_const ** zeta_h) * t


def I_HK(t):
    return (theta_const ** (1.5 * zeta_h)) * t


def I_H_ub(t):
    return U_min * (theta_const ** zeta_h) * t


def _radii_exact(t):
    return np.maximum(initial_radii - rho_rad * I_R(t), 0.0)


def analytical_radius_largest_at(t):
    return max(r0_largest  - rho_rad * I_R(t), 0.0)


def analytical_radius_smallest_at(t):
    return max(r0_smallest - rho_rad * I_R(t), 0.0)


def analytical_height_at(t):
    return max(H_0 - rho_h * I_H(t), 0.0)


def analytical_concentration(t):
    return np.sum(np.pi * _radii_exact(t) ** 2) / domain_area


def analytical_volume_upper_bound_th(t):
    r_t = _radii_exact(t)
    H_t = max(H_0 - rho_h * I_H_ub(t), 0.0)
    return np.sum(np.pi * r_t**2 * H_t)


# --- Forecast correction E_U^fore (uses INITIAL radii R_i) --------
def E_U_fore(t):
    integral = I_HK(t)
    if integral <= 0.0:
        return 0.0
    sum_R3 = float(np.sum(initial_radii ** 3))
    return (np.pi * rho_h * R_U(t) ** (1.0 / 3.0)
            * (sum_R3 * integral) ** (2.0 / 3.0))


# --- Combined bounds (Cor 4.3 with forecast term) -----------------
def fore_lower_bound(t):
    return max(analytical_volume_upper_bound_th(t) - E_U_fore(t), 0.0)


def fore_upper_bound(t):
    vth = analytical_volume_upper_bound_th(t)
    return vth + E_U_fore(t)


# --- Energy bound R_U(t) (eq.3.3)
# B_U = alpha_w Φ(w - u). Since w = u, w-u = 0 ⇒ Φ=0 ⇒ B_U = 0 everywhere!
# This is a huge simplification for this setting: B_U = 0, so b_i = 0 for all i
# ⇒ sum b_i^{3/2}=0, so R_U(t) = 3 E_0 / alpha_total (constant!)
_J_mat       = np.array([[0.0, -1.0], [1.0, 0.0]])
_u_wind_rel  = np.asarray(u_wind, dtype=float) - U_OCEAN   # (0,0) now
_J_U_OCEAN   = _J_mat @ U_OCEAN


def _B_U_vec(m):
    Phi = np.linalg.norm(_u_wind_rel) * _u_wind_rel
    return alpha_w * Phi - m * f_E * _J_U_OCEAN


def _b_i(floe):
    m0 = floe.mass
    return max(np.linalg.norm(_B_U_vec(0.0)),
               np.linalg.norm(_B_U_vec(m0)))


_b_i_arr    = np.array([_b_i(f) for f in floes])
_sum_b_i_32 = float(np.sum(_b_i_arr ** 1.5))

# --- Initial energy E_U(0)
_m0_arr = np.array([f.mass   for f in floes])
_v0_arr = np.array([f.velocity for f in floes])
_p0_arr = np.array([f.position for f in floes])
_r0_arr = initial_radii

_E_kin_0 = 0.5 * np.sum(_m0_arr * np.sum((_v0_arr - U_OCEAN) ** 2, axis=1))

_E_contact_0 = 0.0
for _i in range(num_floes):
    for _j in range(_i + 1, num_floes):
        _dx = _p0_arr[_j, 0] - _p0_arr[_i, 0]
        _dy = _p0_arr[_j, 1] - _p0_arr[_i, 1]
        if   _dx >  domain_length_x / 2: _dx -= domain_length_x
        elif _dx < -domain_length_x / 2: _dx += domain_length_x
        if   _dy >  domain_length_y / 2: _dy -= domain_length_y
        elif _dy < -domain_length_y / 2: _dy += domain_length_y
        _d     = np.hypot(_dx, _dy)
        _delta = _d - _r0_arr[_i] - _r0_arr[_j]
        if _delta < 0.0:
            _E_contact_0 += 0.5 * kappa * _delta ** 2

E_0         = _E_kin_0 + _E_contact_0
_alpha_total = alpha_o + alpha_w


def R_U(t):
    # b_i = 0 here, so second term vanishes
    return (3.0 * E_0 / _alpha_total
            + (2.0 * np.sqrt(2.0) / _alpha_total ** 1.5)
              * t * _sum_b_i_32)


# ============================================================
# Volume bounds (Theorem 4.1)
# ============================================================
def _volume_base(t):
    r_t = _radii_exact(t)
    H_t = max(H_0 - rho_h * I_H(t), 0.0)
    return float(np.sum(r_t ** 2)) * H_t, float(np.sum(r_t ** 3))


# ------------------------------------------------------------------
# NEW SHARPENED LOWER BOUND
#   \underline{V}(t) = π [ Σ_i ℓ_i^2 (H_i - ϱ_h U_min Θ^{ς_h} t)_+
#                          - ϱ_h R_U^{1/3} ( Σ_i ℓ_i^3 ∫_0^t Θ^{3ς_h/2}/√(w_i(s)) ds )^{2/3} ]_+
#   w_i(s) = 1 + (3 ρ_ice π ϱ_h / (2α)) ℓ_i(s)^2 Θ^{ς_h},  α = α_o + α_w
#
# Since Θ and ṙ = ρ_rad Θ^{ς_rad} are constant, ℓ_i(s) = (r_i^0 - ṙ s)_+ and the
# time-integral has a closed form via ∫ du/√(1 + c u²) = asinh(√c u)/√c :
#   ∫_0^t ds/√(1 + c ℓ_i(s)²) = [G(r_i^0) - G(ℓ_i(t))] + (t - r_i^0/ṙ)_+
#   with G(u) = asinh(√c u)/(√c ṙ).
# ------------------------------------------------------------------
_H0_arr = np.array([f.height for f in floes])          # initial heights H_i
_rad_dot_analytic = rho_rad * theta_const ** zeta_rad  # ṙ  (dℓ/dt < 0)
_c_w = (3.0 * rho_ice * np.pi * rho_h
        / (2.0 * _alpha_total) * theta_const ** zeta_h)


def _J_inv_sqrt_w(t):
    """J_i(t) = ∫_0^t Θ^{3ς_h/2} / √(w_i(s)) ds , vector over floes."""
    pref = theta_const ** (1.5 * zeta_h)
    if t <= 0.0:
        return np.zeros(num_floes)
    if _rad_dot_analytic <= 0.0:            # no radial melting ⇒ w_i frozen
        return pref * t / np.sqrt(1.0 + _c_w * _r0_arr ** 2)

    sc = np.sqrt(_c_w)
    k  = 1.0 / (sc * _rad_dot_analytic)
    G0 = k * np.arcsinh(sc * _r0_arr)
    l_t = _radii_exact(t)
    extra = np.maximum(t - _r0_arr / _rad_dot_analytic, 0.0)
    return pref * (G0 - k * np.arcsinh(sc * l_t) + extra)


def _new_lower_terms(t):
    """Returns (base, correction) of the new lower bound (both without the π)."""
    l_t   = _radii_exact(t)
    H_rem = np.maximum(_H0_arr - rho_h * U_min * theta_const ** zeta_h * t, 0.0)
    base  = float(np.sum(l_t ** 2 * H_rem))
    J     = _J_inv_sqrt_w(t)
    s3    = float(np.sum(l_t ** 3 * J))
    if s3 <= 0.0:
        return base, 0.0
    corr = rho_h * R_U(t) ** (1.0 / 3.0) * s3 ** (2.0 / 3.0)
    return base, corr


def analytical_volume_lower_bound(t):
    """NEW lower bound (replaces the old Thm-4.1 estimate)."""
    base, corr = _new_lower_terms(t)
    return np.pi * max(base - corr, 0.0)


def analytical_volume_upper_bound(t):
    base, sum_r3 = _volume_base(t)
    corr = rho_h * R_U(t) ** (1.0 / 3.0) * (sum_r3 * I_HK(t)) ** (2.0 / 3.0)
    return np.pi * (base + corr)


# ============================================================
# Diagnostics & Main Loop
# ============================================================
times = []
radius_largest   = []
radius_smallest  = []
height_largest   = []
height_smallest  = []
analytical_radius_largest   = []
analytical_radius_smallest  = []
analytical_height           = []
total_volumes = []
volumes_lower = []
volumes_upper = []
volumes_upper_th = []
volumes_fore_lower = []
volumes_fore_upper = []
concentrations = []
analytical_concentrations = []
snapshots = []
speeds_largest = []
speeds_smallest = []

largest_melt_time  = None
smallest_melt_time = None

snapshot_0 = [(f.position.copy(), f.radius, f.velocity.copy(), i)
              for i, f in enumerate(floes) if f.is_alive()]
snapshots.append((0.0, snapshot_0))

# ---- per-floe dump: ALL floes at EVERY timestep (for offline bound re-evaluation) ----
# SAFETY: this CSV is optional and fully fault-tolerant. If the disk/permission
# check fails, the open fails, or a write fails mid-run, the simulation and the
# main time-series CSV still complete; the per-floe dump is simply disabled after
# the first error. It also flushes to disk periodically so a crash never loses
# everything.
import shutil

SAVE_PERFLOE_CSV    = True
PERFLOE_FLUSH_EVERY = 60        # flush to disk every 60 outer steps
EST_BYTES_PER_ROW   = 80        # rough upper bound, for the free-space check
perfloe_path = "floe_trajectories_all.csv"
perfloe_handle  = None
_perfloe_active = False

if SAVE_PERFLOE_CSV:
    _est_total = EST_BYTES_PER_ROW * (time_steps + 1) * num_floes
    try:
        _free = shutil.disk_usage(os.path.dirname(os.path.abspath(perfloe_path))).free
        if _free < 2.0 * _est_total:
            print(f"WARNING: free disk {_free/1e6:.1f} MB < ~{2*_est_total/1e6:.1f} MB "
                  f"expected; per-floe CSV disabled to protect the run.")
        else:
            perfloe_handle = open(perfloe_path, "w")
            perfloe_handle.write("time_s,floe_index,x,y,vx,vy,radius,height,mass,alive\n")
            perfloe_handle.flush()
            _perfloe_active = True
    except OSError as e:
        print(f"WARNING: could not open {perfloe_path} ({e}); per-floe CSV disabled.")
        perfloe_handle  = None
        _perfloe_active = False

for step in tqdm(range(time_steps + 1), desc="Simulating"):
    time = step * dt

    if largest_melt_time  is None and not largest_floe.is_alive():
        largest_melt_time  = time
    if smallest_melt_time is None and not smallest_floe.is_alive():
        smallest_melt_time = time

    alive_mask = np.array([f.is_alive() for f in floes])
    n_alive = int(alive_mask.sum())

    times.append(time)

    radius_largest.append(largest_floe.radius)
    radius_smallest.append(smallest_floe.radius)
    height_largest.append(largest_floe.height)
    height_smallest.append(smallest_floe.height)

    analytical_radius_largest.append(analytical_radius_largest_at(time))
    analytical_radius_smallest.append(analytical_radius_smallest_at(time))
    analytical_height.append(analytical_height_at(time))

    if n_alive > 0:
        vol  = sum(f.volume for f in floes if f.is_alive())
        conc = sum(f.area   for f in floes if f.is_alive()) / domain_area
    else:
        vol, conc = 0.0, 0.0

    total_volumes.append(vol)
    volumes_lower.append(analytical_volume_lower_bound(time))
    volumes_upper.append(analytical_volume_upper_bound(time))
    volumes_upper_th.append(analytical_volume_upper_bound_th(time))
    volumes_fore_lower.append(fore_lower_bound(time))
    volumes_fore_upper.append(fore_upper_bound(time))
    concentrations.append(conc)
    analytical_concentrations.append(analytical_concentration(time))

    # ---- NEW: write full per-floe state at this time (fault-tolerant) ----
    if _perfloe_active and perfloe_handle is not None:
        try:
            perfloe_handle.write("".join(
                f"{time:.1f},{i},{f.position[0]:.6f},{f.position[1]:.6f},"
                f"{f.velocity[0]:.6f},{f.velocity[1]:.6f},"
                f"{f.radius:.6f},{f.height:.6f},{f.mass:.6f},"
                f"{1 if f.is_alive() else 0}\n"
                for i, f in enumerate(floes)
            ))
            if step % PERFLOE_FLUSH_EVERY == 0:
                perfloe_handle.flush()
        except OSError as e:
            print(f"WARNING: per-floe CSV write failed at t={time:.0f}s ({e}); disabling dump.")
            _perfloe_active = False

    alive_floes = [f for f in floes if f.is_alive()]
    if alive_floes:
        f_largest  = max(alive_floes, key=lambda f: f.radius)
        f_smallest = min(alive_floes, key=lambda f: f.radius)
        speeds_largest.append(np.linalg.norm(f_largest.velocity))
        speeds_smallest.append(np.linalg.norm(f_smallest.velocity))
    else:
        speeds_largest.append(0.0)
        speeds_smallest.append(0.0)

    # Save snapshots only within the selected 3-minute windows.
    # Include T=0, but for subsequent windows start at T + 30 seconds.
    save_snapshot = any(
        anchor < step <= anchor + snapshot_window_steps
        for anchor in snapshot_anchor_steps
    )

    if save_snapshot:
        snap = [
            (f.position.copy(), f.radius, f.velocity.copy(), i)
            for i, f in enumerate(floes) if f.is_alive()
        ]
        snapshots.append((time, snap))

    if n_alive == 0 and step > 0:
        break

    if step < time_steps:
        # 1) Melting AB2
        apply_melting(floes, time, rad_dot_prev, h_dot_prev, dt_outer=dt)

        # 2) Pack
        pos, vel, rad, hgt, mss = pack_floes(floes)

        inv_mass = np.zeros(num_floes)
        for i in range(num_floes):
            if mss[i] > mass_min:
                inv_mass[i] = 1.0 / mss[i]

        # 3) Mechanics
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

if perfloe_handle is not None:
    try:
        perfloe_handle.close()
        print(f"Saved per-floe trajectories to {perfloe_path}")
    except OSError as e:
        print(f"WARNING: could not close {perfloe_path} cleanly ({e}).")
else:
    print("Per-floe CSV was not saved (disabled earlier).")

# --- post-process: stop curves at melt moment ---
times_arr = np.array(times)
radius_largest  = np.array(radius_largest)
radius_smallest = np.array(radius_smallest)
height_largest  = np.array(height_largest)
height_smallest = np.array(height_smallest)

if largest_melt_time is not None:
    mask = times_arr >= largest_melt_time
    radius_largest[mask]  = np.nan
    height_largest[mask]  = np.nan
if smallest_melt_time is not None:
    mask = times_arr >= smallest_melt_time
    radius_smallest[mask] = np.nan
    height_smallest[mask] = np.nan

# ============================================================
# CSV export
# ============================================================
csv_path = "timeseries_revised_constant_T_uw_equal_fE0.csv"

data = np.column_stack([
    times_arr,
    total_volumes,
    volumes_lower,
    volumes_upper,
    volumes_upper_th,
    volumes_fore_lower,
    volumes_fore_upper,
    radius_largest,
    radius_smallest,
    analytical_radius_largest,
    analytical_radius_smallest,
    height_largest,
    height_smallest,
    analytical_height,
    speeds_largest,
    speeds_smallest,
    concentrations,
    analytical_concentrations,
])

header = ",".join([
    "time_s",
    "total_volume",
    "volume_lower_NEW",
    "volume_upper_thm41",
    "volume_upper_thm43_cor43",
    "volume_fore_lower",
    "volume_fore_upper",
    "radius_largest",
    "radius_smallest",
    "analytical_radius_largest",
    "analytical_radius_smallest",
    "height_largest",
    "height_smallest",
    "analytical_height",
    "speed_largest",
    "speed_smallest",
    "concentration",
    "analytical_concentration",
])

try:
    np.savetxt(csv_path, data, delimiter=",", header=header,
               comments="", fmt="%.10g")
    print(f"Saved time series to {csv_path}")
except OSError as e:
    print(f"WARNING: main time-series CSV save to {csv_path} failed: {e}")

# ============================================================
# Animations & plots
# ============================================================
fig_anim, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
ax.set_aspect("equal")
ax.set_xlabel("x"); ax.set_ylabel("y")
title = ax.set_title("Ice Floe Motion (Revised setting: u=w, constant T_o, f_E=0)")

circles = [Circle((0, 0), 0, fill=False, linewidth=1.5,
                  edgecolor=floe_colors[i])
           for i in range(num_floes)]
for c in circles: ax.add_patch(c)

init_pos = np.array([item[0] for item in snapshots[0][1]]).reshape(-1, 2)
init_vel = np.array([item[2] for item in snapshots[0][1]]).reshape(-1, 2)
init_colors = [floe_colors[item[3]] for item in snapshots[0][1]]
quiver = ax.quiver(init_pos[:, 0], init_pos[:, 1],
                   init_vel[:, 0] * vector_scale, init_vel[:, 1] * vector_scale,
                   color=init_colors,
                   angles="xy", scale_units="xy", scale=1, width=0.003)


def update(frame):
    snap_time, snapshot = snapshots[frame]
    for c in circles: c.set_visible(False)
    pos_full = np.full((num_floes, 2), np.nan)
    vel_full = np.zeros((num_floes, 2))
    for (p_i, r_i, v_i, i) in snapshot:
        pos_full[i] = p_i; vel_full[i] = v_i
        circles[i].center = p_i; circles[i].radius = r_i
        circles[i].set_visible(True)
    quiver.set_offsets(pos_full)
    quiver.set_UVC(vel_full[:, 0] * vector_scale, vel_full[:, 1] * vector_scale)
    title.set_text(f"Ice Floe Motion (Revised setting)\n"
                   f"t = {snap_time:.1f} s")
    return circles + [quiver, title]


ani = FuncAnimation(fig_anim, update, frames=len(snapshots), interval=50, blit=True)
ani.save("ice_floe_animation_revised_constant_T_uw_equal_fE0.mp4", writer="ffmpeg", dpi=150)
plt.close(fig_anim)
animate_floes_with_eddy_background(snapshots, save_path="ice_floe_animation_revised_with_eddy_bg.mp4")


def render_snapshot(snapshot, t_val, fname):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    if len(snapshot) > 0:
        for (p_i, r_i, _v_i, idx) in snapshot:
            ax.add_patch(Circle(p_i, r_i, fill=False, linewidth=1.5,
                                edgecolor=floe_colors[idx]))
        pos_arr = np.array([item[0] for item in snapshot])
        vel_arr = np.array([item[2] for item in snapshot])
        col_arr = [floe_colors[item[3]] for item in snapshot]
        ax.quiver(pos_arr[:, 0], pos_arr[:, 1],
                  vel_arr[:, 0] * vector_scale, vel_arr[:, 1] * vector_scale,
                  color=col_arr,
                  angles="xy", scale_units="xy", scale=1, width=0.003)
    else:
        ax.text(0.5, 0.5, "All floes melted", ha="center", va="center",
                transform=ax.transAxes, fontsize=16)
    ax.set_title(f"t = {t_val:.1f} s  ({len(snapshot)} floes remaining)")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


plot_vector_fields(
    snapshot=snapshots[0][1], snapshot_time=snapshots[0][0],
    n_grid=25, save_path="vector_fields_revised_initial.png", show=False
)
plot_vector_fields(
    snapshot=snapshots[-1][1], snapshot_time=snapshots[-1][0],
    n_grid=25, save_path="vector_fields_revised_final.png", show=False
)

snapshot_dir = "snapshots_revised"
os.makedirs(snapshot_dir, exist_ok=True)

for i, (t_val, snapshot) in enumerate(snapshots):
    filename = os.path.join(
        snapshot_dir,
        f"snapshot_{i:02d}_t_{t_val:.0f}s.png"
    )

    render_snapshot(snapshot, t_val, filename)

    print(f"Saved snapshot {i + 1}/{len(snapshots)}: {filename}")

print(f"\nTotal snapshots saved: {len(snapshots)}")

# --- diagnostic plots ---
fig_r, ax_r = plt.subplots(figsize=(10, 6))
ax_r.plot(times_arr, radius_largest,  'b-', linewidth=2,
          label=f"Largest floe (r0={r0_largest:.2f})")
ax_r.plot(times_arr, radius_smallest, 'g-', linewidth=2,
          label=f"Smallest floe (r0={r0_smallest:.2f})")
ax_r.plot(times_arr, analytical_radius_largest,  'b--', linewidth=1.2, alpha=0.6,
          label="Analytical (largest)")
ax_r.plot(times_arr, analytical_radius_smallest, 'g--', linewidth=1.2, alpha=0.6,
          label="Analytical (smallest)")
if smallest_melt_time is not None:
    ax_r.axvline(smallest_melt_time, color='green', linestyle=':', linewidth=2, alpha=0.8,
                 label=f"Smallest melted (t={smallest_melt_time:.0f} s)")
if largest_melt_time is not None:
    ax_r.axvline(largest_melt_time, color='blue', linestyle=':', linewidth=2, alpha=0.8,
                 label=f"Largest melted (t={largest_melt_time:.0f} s)")
ax_r.set_xlabel("Time (s)"); ax_r.set_ylabel("Radius")
ax_r.set_title("Radius Evolution — Revised setting, constant $\\Theta$")
ax_r.legend(); ax_r.grid()
fig_r.savefig("radius_revised.png", dpi=200, bbox_inches="tight")
plt.close(fig_r)

fig_h, ax_h = plt.subplots(figsize=(10, 6))
ax_h.plot(times_arr, height_largest,  'b-', linewidth=2,
          label=f"Largest floe (r0={r0_largest:.2f})")
ax_h.plot(times_arr, height_smallest, 'g-', linewidth=2,
          label=f"Smallest floe (r0={r0_smallest:.2f})")
ax_h.plot(times_arr, analytical_height, 'k--', linewidth=1.2, alpha=0.7,
          label="Analytical (idealized, U_eff=U_min)")
if smallest_melt_time is not None:
    ax_h.axvline(smallest_melt_time, color='green', linestyle=':', linewidth=2, alpha=0.8,
                 label=f"Smallest melted (t={smallest_melt_time:.0f} s)")
if largest_melt_time is not None:
    ax_h.axvline(largest_melt_time, color='blue', linestyle=':', linewidth=2, alpha=0.8,
                 label=f"Largest melted (t={largest_melt_time:.0f} s)")
ax_h.set_xlabel("Time (s)"); ax_h.set_ylabel("Height")
ax_h.set_title("Height Evolution — Revised setting, constant $\\Theta$")
ax_h.legend(); ax_h.grid()
fig_h.savefig("height_revised.png", dpi=200, bbox_inches="tight")
plt.close(fig_h)

fig_v, ax_v = plt.subplots(figsize=(8, 5))
ax_v.plot(times_arr, total_volumes,  label="Numerical")
ax_v.plot(times_arr, volumes_lower,  "-.",  label=r"$\underbar{V}$ (Thm 4.1))")
ax_v.plot(times_arr, volumes_upper,  ":",   label=r"$\overline{V}$ (Thm 4.1)")
ax_v.plot(times_arr, volumes_fore_lower, "g--", linewidth=1.4,
          label=r"$\overline{V}_\mathrm{th}-E_U^\mathrm{fore}$ (Thm 4.2)")
ax_v.plot(times_arr, volumes_fore_upper, "m--", linewidth=1.4,
          label=r"$\overline{V}_\mathrm{th}+E_U^\mathrm{fore} (Thm 4.2)$")
ax_v.plot(times_arr, volumes_upper_th,
          color="purple", linewidth=1.4,
          label=r"$\overline{V}_\mathrm{th}(t)$ (Cor 4.3)")
ax_v.set_xlabel("Time (s)"); ax_v.set_ylabel("Total volume")
ax_v.set_title("Total ice volume and bounds (Revised: $u=w$, constant $T_o$, $f_E=0$)")
ax_v.legend(); ax_v.grid()
fig_v.savefig("volume_revised.png", dpi=200, bbox_inches="tight")
plt.close(fig_v)

fig_c, ax_c = plt.subplots(figsize=(8, 5))
ax_c.plot(times_arr, concentrations,           label="Numerical")
ax_c.plot(times_arr, analytical_concentrations,  "r--", label="Analytical")
ax_c.set_xlabel("Time (s)"); ax_c.set_ylabel("Concentration")
ax_c.set_title("Ice concentration (Revised setting)")
ax_c.legend(); ax_c.grid()
fig_c.savefig("concentration_revised.png", dpi=200, bbox_inches="tight")
plt.close(fig_c)

fig_s, ax_s = plt.subplots(figsize=(10, 6))
ax_s.plot(times, speeds_largest,  label="Largest floe")
ax_s.plot(times, speeds_smallest, label="Smallest floe")
ax_s.set_xlabel("Time"); ax_s.set_ylabel("Speed")
ax_s.set_title("Speed of largest and smallest floes over time (Revised)")
ax_s.legend(); ax_s.grid()
fig_s.savefig("speed_revised.png", dpi=200, bbox_inches="tight")
plt.close()
