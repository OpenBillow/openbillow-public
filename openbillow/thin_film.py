# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin-film puddle solver (CODE-LIQ-032): solver logic, no GPU calls.

A spilled liquid on a flat floor as a height field h(x, y) (lubrication approximation); the
model and the implicit step are described in backend/warp_thin_film.py. This module holds the
physical settings, builds the per-cell contact angle, and runs the adaptive time stepping.
All quantities are SI (m, s, kg, Pa).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .solver import MeshObject

G = 9.81


@dataclass
class FilmSource(MeshObject):
    """Liquid put on the floor by a mesh, projected straight down: each floor cell gets the depth
    of the mesh above it (the part above the floor).
    GEOMETRY: that depth is the liquid at the start (a box 1 cm tall is a 1 cm slab that then
    spreads). INFLOW: `rate` m^3/s spread over the footprint in proportion to the depth, so a
    sphere pours most at its middle; a flat or open mesh (no depth) pours evenly over the cells
    under it."""
    behavior: str = "GEOMETRY"   # GEOMETRY or INFLOW
    rate: float = 0.0            # INFLOW volume per second (m^3/s)
    emit_start: int = 0          # INFLOW frames, as LiquidFlow; emit_end 0: always
    emit_end: int = 0


def column_depth(verts: np.ndarray, tris: np.ndarray, origin, dx: float, shape) -> tuple:
    """(depth, covered) on the floor grid for a world-space triangle mesh. The vertical line
    through a cell centre crosses a closed outward-wound mesh alternately leaving (n_z > 0) and
    entering (n_z < 0), so the length inside is sum(sign(n_z) z_hit) over the triangles it
    crosses, with no sorting; z below the floor counts as the floor. covered is True where the
    line hits any triangle (the footprint of an open or flat mesh). Cell centres are nudged by
    an irrational fraction of a cell so a centre never sits exactly on an edge shared by two
    triangles. A Python loop over triangles, each on its bounding box of cells: fine for
    emitter meshes of up to some 10^4 triangles."""
    nx, ny = shape
    x0, y0, z0 = (float(v) for v in origin)
    depth = np.zeros(shape)
    covered = np.zeros(shape, bool)
    v = np.asarray(verts, np.float64)
    jx, jy = 0.5 + 1.234567e-4, 0.5 + 2.718281e-4
    for t in np.asarray(tris, np.int64):
        a, b, c = v[t[0]], v[t[1]], v[t[2]]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])  # 2 x projected, = n_z
        if abs(area) < 1e-18:
            continue
        xs, ys = (a[0], b[0], c[0]), (a[1], b[1], c[1])
        i0 = max(int(np.floor((min(xs) - x0) / dx - jx)) + 1, 0)
        i1 = min(int(np.floor((max(xs) - x0) / dx - jx)), nx - 1)
        j0 = max(int(np.floor((min(ys) - y0) / dx - jy)) + 1, 0)
        j1 = min(int(np.floor((max(ys) - y0) / dx - jy)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        px = x0 + (np.arange(i0, i1 + 1) + jx) * dx
        py = y0 + (np.arange(j0, j1 + 1) + jy) * dx
        X, Y = np.meshgrid(px, py, indexing="ij")
        w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / area
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / area
        w0 = 1.0 - w1 - w2
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = np.maximum(w0 * a[2] + w1 * b[2] + w2 * c[2], z0)
        depth[i0:i1 + 1, j0:j1 + 1] += np.where(inside, np.sign(area) * (z - z0), 0.0)
        covered[i0:i1 + 1, j0:j1 + 1] |= inside
    return np.maximum(depth, 0.0), covered


def world_verts(o: MeshObject, frame: float) -> np.ndarray:
    m = o.matrix_at(frame)
    v = np.asarray(o.verts, np.float64)
    return v @ m[:3, :3].T + m[:3, 3]


@dataclass
class FilmSettings:
    shape: tuple[int, int] = (128, 128)
    dx: float = 2e-3                 # floor cell size (m)
    origin: tuple = (0.0, 0.0, 0.0)  # world position of the floor corner of cell (0, 0) (m)
    fps: float = 24.0
    frame_start: int = 1
    sources: list[FilmSource] = field(default_factory=list)
    density: float = 1000.0          # kg/m^3
    viscosity: float = 1e-3          # dynamic, Pa s
    surface_tension: float = 0.072   # N/m
    contact_angle: float = 30.0      # equilibrium contact angle theta_e (degrees)
    precursor: float = 0.0           # precursor film h* (m); 0 = automatic, see precursor()
    gravity: float = G               # m/s^2 (0 for a capillary-only test)
    # floor roughness: a smooth random contact-angle texture pins the contact line unevenly
    roughness: float = 0.0           # less wettable patches: theta up to ~2-3x this above (deg)
    roughness_scale: float = 5e-3    # correlation length of the texture (m), at least one cell
    seed: int = 0
    evaporation: float = 0.0         # mass loss per wet area, kg/(m^2 s) (ethanol pool fire ~0.015)
    # output
    out_height: float = 0.0          # liquid depth the phi grid can hold (m); 0 = automatic, out_layers()
    band: float = 3.0                # level-set band of the phi grid (voxels)
    # numerics
    tol: float = 1e-3                # solver residual (rms height error) as a fraction of h*
    max_iter: int = 30               # V-cycles per step
    max_change: float = 0.2          # target max |dh| / (h + h_ref) per step
    dt_min: float = 1e-7
    dt_max: float = 0.05

    def validate(self) -> None:
        """Raise ValueError naming the first bad field, or a floor cell too coarse to hold a puddle
        (cell_size_check)."""
        bad = next((n for n, ok in (
            ("shape", len(self.shape) == 2 and min(self.shape) >= 8), ("dx", self.dx > 0.0),
            ("fps", self.fps > 0.0), ("density", self.density > 0.0), ("viscosity", self.viscosity > 0.0),
            ("surface_tension", self.surface_tension > 0.0),
            ("contact_angle", 0.0 < self.contact_angle < 180.0), ("precursor", self.precursor >= 0.0),
            ("gravity", self.gravity >= 0.0), ("roughness", self.roughness >= 0.0),
            ("roughness_scale", self.roughness_scale > 0.0), ("evaporation", self.evaporation >= 0.0),
            ("out_height", self.out_height >= 0.0), ("band", self.band >= 1.0)) if not ok), None)
        if bad:
            raise ValueError(f"thin film: bad {bad} ({getattr(self, bad)!r})")
        for o in self.sources:
            if o.behavior not in ("GEOMETRY", "INFLOW"):
                raise ValueError(f"thin film: source behavior {o.behavior!r} (GEOMETRY or INFLOW)")
            if o.rate < 0.0:
                raise ValueError("thin film: negative source rate")
        level, msg = cell_size_check(self)
        if level == "error":
            raise ValueError(msg)


def capillary_length(s: FilmSettings) -> float:
    return float(np.sqrt(s.surface_tension / (s.density * G)))


PIN_K = 0.6  # precursor(): h* = PIN_K tan(theta/2) dx, about twice the measured pinning threshold


def precursor(s: FilmSettings) -> float:
    """h* (m). At mm cells the contact line is unresolved: the cell at the edge of the puddle must
    climb the disjoining-pressure barrier max(-Pi) = 0.3 gamma (1 - cos theta) / h* while the
    capillary pressure pushing it is about gamma theta / dx (one cell of edge slope). Below
    h* ~ 0.3 tan(theta/2) dx the edge pins to the grid and the puddle stops too thick (measured
    2026-12-07: theta 10 deg pins at 1e-5 and spreads at 3e-5 with 1 mm cells; theta 20 deg pins
    at 2.5e-5 with 0.5 mm cells). The automatic h* is PIN_K tan(theta/2) dx, never below 1 % of
    the puddle height."""
    if s.precursor > 0.0:
        return s.precursor
    half = np.radians(max(s.contact_angle, 1.0)) / 2.0
    return float(max(PIN_K * np.tan(half) * s.dx, 0.02 * capillary_length(s) * np.sin(half)))


# Cell-size guard (measured 2026-12-07, ethanol theta 20 strip): the puddle height comes out -9 %
# at l_c/3.4, -19 % at l_c/1.7, and at l_c/0.85 the precursor cannot hold the puddle's pressure
# and the puddle runs across the whole floor. The ratio h*/H that decides this is close to
# 0.3 dx/l_c for any contact angle with the automatic h*.
CELL_WARN = 3.5   # cells coarser than l_c / CELL_WARN: puddle height off by more than ~10 %
CELL_ERROR = 2.0  # coarser than l_c / CELL_ERROR: h* near 15 % of H, the puddle may never stop
HSTAR_WARN, HSTAR_ERROR = 0.08, 0.13  # the same limits on h*/H, for a hand-set precursor


def max_cell_size(s: FilmSettings) -> float:
    """Largest floor cell (m) that keeps the puddle height within about 10 %: l_c / 3.5."""
    return capillary_length(s) / CELL_WARN


def cell_size_check(s: FilmSettings) -> tuple[str, str]:
    """("ok" | "warn" | "error", message). Only gravity puddles have a height to protect."""
    if s.gravity <= 0.0:
        return "ok", ""
    lc = capillary_length(s)
    ratio = precursor(s) / puddle_height(s)
    mm = f"{max_cell_size(s) * 1e3:.2g} mm"
    if s.precursor > 0.0:
        if ratio > HSTAR_ERROR:
            return "error", (f"precursor {s.precursor * 1e3:.3g} mm is {ratio:.0%} of the puddle height; "
                             f"above {HSTAR_ERROR:.0%} the puddle never stops spreading. Lower it")
        if ratio > HSTAR_WARN:
            return "warn", f"precursor is {ratio:.0%} of the puddle height: the puddle comes out too thin"
        return "ok", ""
    if s.dx > lc / CELL_ERROR:
        return "error", (f"floor cells of {s.dx * 1e3:.2g} mm are too coarse for this liquid: the puddle "
                         f"would never stop spreading. Use {mm} or finer")
    if s.dx > lc / CELL_WARN:
        return "warn", (f"floor cells of {s.dx * 1e3:.2g} mm: the puddle comes out up to 20 % too thin; "
                        f"{mm} or finer keeps it within 10 %")
    return "ok", ""


def film_shape(size_xy, dx: float) -> tuple[int, int]:
    """Floor grid for a domain footprint (m): whole cells, at least 8 a side."""
    return tuple(max(8, int(round(float(a) / dx))) for a in size_xy[:2])


def puddle_height(s: FilmSettings) -> float:
    """Height of a large flat puddle at equilibrium: h* + 2 l_c sin(theta_e / 2)."""
    return precursor(s) + 2.0 * capillary_length(s) * np.sin(np.radians(s.contact_angle) / 2.0)


def disjoining_coefficient(s: FilmSettings, theta_deg) -> np.ndarray:
    """B per cell (Pa) for the Schwartz-Eley Pi with (n, m) = (3, 2). The textbook B = 2 gamma
    (1 - cos theta) / h* makes the disjoining energy from h* to infinity equal the spreading
    coefficient gamma (1 - cos theta); a puddle only reaches H, and the integral from h* to H is
    B h* (1 - h*/H)^2 / 2. Dividing by (1 - h*/H)^2 puts the model's equilibrium at the target
    H = h* + 2 l_c sin(theta/2) even when h* is several % of H (as it is at mm cells)."""
    th = np.radians(np.asarray(theta_deg, np.float64))
    hs = precursor(s)
    ratio = 0.0  # no gravity or theta 0: no flat puddle height, the textbook B
    if s.gravity > 0.0:
        hl = 2.0 * capillary_length(s) * np.sin(th / 2.0)
        ratio = np.where(hl > 0.0, hs / (hs + hl), 0.0)
    return 2.0 * s.surface_tension * (1.0 - np.cos(th)) / (hs * (1.0 - ratio) ** 2)


def contact_angle_map(s: FilmSettings) -> np.ndarray:
    """Per-cell theta_e (degrees): contact_angle + roughness * max(n, 0), n a Gaussian noise
    smoothed over roughness_scale (FFT, periodic) and rescaled to unit variance. Chemical or
    topographic patches of a real floor give the contact line a spread of local angles; an
    advancing edge stops on the less wettable patches and runs between them (contact-angle
    hysteresis from heterogeneity, de Gennes, Rev. Mod. Phys. 57, 827, 1985), which gives the
    irregular outline of a real spill.
    One-sided on purpose: contact_angle is the most wettable part of the floor. At mm cells h* is
    about 10 % of the puddle height, so the precursor of a cell can only hold off a pressure of
    about 0.15 B (the maximum of -Pi). Where theta drops below theta_e, B drops below the
    puddle's rho g H, and that patch draws liquid out of the precursor and grows droplets far from
    the puddle (seen 2026-12-07 with two-sided noise of 10 deg around 30 deg)."""
    nx, ny = s.shape
    if s.roughness <= 0.0:
        return np.full(s.shape, float(s.contact_angle))
    rng = np.random.default_rng(s.seed)
    w = rng.standard_normal(s.shape)
    sig = max(s.roughness_scale, s.dx) / s.dx  # in cells
    kx = np.fft.fftfreq(nx)[:, None]
    ky = np.fft.rfftfreq(ny)[None, :]
    g = np.exp(-2.0 * (np.pi * sig) ** 2 * (kx * kx + ky * ky))
    n = np.fft.irfft2(np.fft.rfft2(w) * g, s=s.shape)
    n = (n - n.mean()) / max(n.std(), 1e-30)
    return np.minimum(s.contact_angle + s.roughness * np.maximum(n, 0.0), 179.0)


def out_layers(s: FilmSettings) -> int:
    """Voxel layers of the output phi grid (voxel = dx): one below the floor, enough above it for
    out_height (automatic: the deepest GEOMETRY source or 3 x the puddle height, whichever is
    more) plus the level-set band. Fixed for the whole bake: liquid_source blends frames and
    needs one grid."""
    top = s.out_height
    if top <= 0.0:
        top = 3.0 * puddle_height(s) if s.gravity > 0.0 else 10.0 * precursor(s)
        for o in s.sources:
            if o.behavior == "GEOMETRY":
                d, _ = column_depth(world_verts(o, s.frame_start), o.tris, s.origin, s.dx, s.shape)
                top = max(top, float(d.max()))
    return 1 + int(np.ceil(top / s.dx)) + int(np.ceil(s.band)) + 1


class ThinFilm:
    def __init__(self, backend, settings: FilmSettings, theta_map: np.ndarray | None = None):
        self.s = s = settings
        self.b = backend
        self.solver = backend.thin_film(s.shape, s.dx)
        theta = contact_angle_map(s) if theta_map is None else theta_map
        self.solver.set_disjoining(disjoining_coefficient(s, theta).astype(np.float32))
        # Tiny implicit regulariser so K stays definite without gravity (p changes by eps dh).
        eps = 1e-6 * s.surface_tension / (s.dx * s.dx)
        self.hstar = hs = precursor(s)
        self.solver.set_params(s.surface_tension, s.density * s.gravity, s.viscosity, hs,
                               eps, s.tol * hs, 10.0 * hs, s.max_iter)
        self.t = 0.0
        self.dt = None
        self.steps = self.rejected = self.iters = 0
        self.mass0 = None
        self.evaporated = 0.0  # sum of h removed by evaporation, same units as mass()
        self.added = 0.0       # sum of h added by INFLOW sources
        self.frame_start = s.frame_start
        self.frame = s.frame_start  # the frame whose start is self.t (step_frame)
        self._inflow_sum = 0.0
        self._inflow_key = None
        self._footprint = {}   # static INFLOW source -> (depth, covered) on the floor
        geo = [o for o in s.sources if o.behavior == "GEOMETRY"]
        if geo:
            # on top of the precursor, so the liquid volume sum(h - h*) is the meshes' volume
            self.set_height(self.hstar + sum(self._project(o, s.frame_start)[0] for o in geo))

    def set_height(self, h: np.ndarray) -> None:
        self.solver.set_height(np.maximum(h, self.hstar))
        self.mass0 = self.solver.mass()

    def height(self) -> np.ndarray:
        return self.solver.height()

    def _project(self, o: FilmSource, frame: float):
        if not o.animated and id(o) in self._footprint:
            return self._footprint[id(o)]
        r = column_depth(world_verts(o, frame), o.tris, self.s.origin, self.s.dx, self.s.shape)
        if not o.animated:
            self._footprint[id(o)] = r
        return r

    def _update_inflow(self, frame: int) -> None:
        """Rate map (dh/dt per cell) of the INFLOW sources emitting in this frame; uploaded only
        when the set of active sources changes or one of them moves."""
        s = self.s
        act = [o for o in s.sources if o.behavior == "INFLOW" and o.rate > 0.0
               and frame >= o.emit_start and (o.emit_end == 0 or frame <= o.emit_end)]
        key = (tuple(id(o) for o in act), frame if any(o.animated or o.anim for o in act) else None)
        if key == self._inflow_key:
            return
        self._inflow_key = key
        if not act:
            self._inflow_sum = self.solver.set_inflow(None)
            return
        rate = np.zeros(s.shape)
        for o in act:
            depth, covered = self._project(o, frame)
            w = depth if depth.sum() > 0.0 else covered.astype(np.float64)
            if w.sum() > 0.0:
                rate += o.value("rate", frame) / (s.dx * s.dx) * w / w.sum()
        self._inflow_sum = self.solver.set_inflow(rate)

    def step_frame(self) -> None:
        """Advance one frame (1 / fps seconds), with the sources of that frame."""
        if self.mass0 is None:
            self.set_height(np.zeros(self.s.shape))
        self._update_inflow(self.frame)
        self.advance(self.t + 1.0 / self.s.fps)
        self.frame += 1

    def advance(self, t_end: float) -> None:
        """Step until t == t_end, adapting dt to keep the relative change near max_change."""
        s = self.s
        if self.dt is None:
            self.dt = s.dt_min * 10.0
        while self.t < t_end - 1e-12:
            dt = min(self.dt, t_end - self.t)
            st = self.solver.step(dt)
            self.iters += st["iters"]
            ch = st["rel_change"]
            bad = (not st["converged"]) or ch > 2.0 * s.max_change or st["min_h"] <= 0.0
            if bad and dt > s.dt_min:
                self.solver.restore()
                self.rejected += 1
                self.dt = max(dt * 0.5, s.dt_min)
                continue
            self.t += dt
            self.steps += 1
            if self._inflow_sum > 0.0:
                self.solver.add_inflow(dt)
                self.added += self._inflow_sum * dt
            if s.evaporation > 0.0:
                self.evaporated += self.solver.evaporate(s.evaporation / s.density * dt)
            grow = s.max_change / max(ch, 1e-12)
            new = float(np.clip(dt * min(max(grow, 0.5), 1.5), s.dt_min, s.dt_max))
            if dt < self.dt and grow >= 1.0:
                new = max(new, self.dt)  # a step cut short by t_end says nothing about dt
            self.dt = new

    def thickness(self) -> np.ndarray:
        """Liquid depth (m) per floor cell: h - h* where the cell is wet (h > 2 h*, beyond the
        precursor branch), else 0."""
        h = self.height()
        return np.where(h > 2.0 * self.hstar, h - self.hstar, 0.0)

    def phi(self, nz: int) -> tuple[np.ndarray, tuple]:
        """The film as a 3D level set for the mesher and liquid_source: phi = z - d(x, y) (m,
        negative inside) on voxels of size dx, nz layers from one voxel below the floor, and the
        grid's min corner. d is the liquid depth on wet cells and -dx on dry ones. phi is exactly
        linear in z, so the zero crossing between the voxel below the floor and the one above
        it puts a puddle thinner than a voxel at its true height; a dry column is positive all
        the way down."""
        s = self.s
        h = self.height()
        d = np.where(h > 2.0 * self.hstar, h - self.hstar, -s.dx)
        z = (np.arange(nz) - 0.5) * s.dx  # voxel centres above the floor
        phi = (z[None, None, :] - d[:, :, None]).astype(np.float32)
        x0, y0, z0 = s.origin
        return phi, (x0, y0, z0 - s.dx)

    def mass(self) -> float:
        """Sum of h (m); mass0 + added - evaporated - mass() is the round-off error."""
        return self.solver.mass()

    def save_state(self) -> dict:
        """Checkpoint arrays (the CLI stores them with the settings hash, keyed by "frame")."""
        return {"frame": np.array(self.frame), "h": self.height(),
                "scalars": np.array([self.t, self.dt or 0.0, self.mass0, self.added, self.evaporated,
                                     self.steps, self.rejected, self.iters], np.float64)}

    def load_state(self, z) -> None:
        self.solver.set_height(np.asarray(z["h"], np.float64))
        t, dt, m0, added, evap, steps, rej, iters = (float(v) for v in z["scalars"])
        self.t, self.dt, self.mass0, self.added, self.evaporated = t, (dt or None), m0, added, evap
        self.steps, self.rejected, self.iters = int(steps), int(rej), int(iters)
        self.frame = int(z["frame"])
        self._inflow_key = None  # re-upload the sources of the next frame

    def liquid_volume(self) -> float:
        """Liquid on the floor (m^3), the precursor left out."""
        return (self.mass() - self.hstar * self.s.shape[0] * self.s.shape[1]) * self.s.dx ** 2


def write_frame(tf: ThinFilm, nz: int, folder: str, frame: int) -> str:
    """Write the film's current state as `folder`/openbillow_####.vdb (atomic rename) -> path."""
    import os
    from .vdb_io import write_film_vdb
    phi, corner = tf.phi(nz)
    path = os.path.join(folder, f"openbillow_{frame:04d}.vdb")
    tmp = os.path.join(folder, f".openbillow_{frame:04d}.vdb.tmp")
    try:
        write_film_vdb(tmp, phi, corner, tf.s.dx, tf.s.band)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def bake(backend, s: FilmSettings, folder: str, frame_end: int, log=print) -> ThinFilm:
    """Run frames frame_start..frame_end and write `folder`/vdb/openbillow_####.vdb (the frame's
    end state, as the liquid solver; frame_start is the initial state), the layout liquid_source
    and the add-on read."""
    import os
    import time
    out = os.path.join(folder, "vdb")
    os.makedirs(out, exist_ok=True)
    tf = ThinFilm(backend, s)
    if tf.mass0 is None:
        tf.set_height(np.zeros(s.shape))
    nz = out_layers(s)
    write_frame(tf, nz, out, s.frame_start)
    for frame in range(s.frame_start + 1, frame_end + 1):
        t0 = time.time()
        tf.step_frame()
        write_frame(tf, nz, out, frame)
        if log:
            log(f"frame {frame}: {tf.steps} steps, {time.time() - t0:.2f}s, "
                f"liquid {tf.liquid_volume() * 1e6:.2f} cm^3")
    return tf
