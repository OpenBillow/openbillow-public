# SPDX-License-Identifier: GPL-3.0-or-later
"""The smoke solver: Blender's Mantaflow gas step order on top of a `Backend`.

Settings are in Blender units (metres, seconds, frames). This module does the
scaling to Mantaflow's cell / solver-time units (reference/NOTES.md) and calls
only the backend interface, never a GPU library.

Frame loop: Blender `manta_step` (fluid.cc) + `FluidSolver::adaptTimestep`.
Substep: `smoke_adaptive_step` + `smoke_step` (smoke_script.h).
Noise (upres): `NoisePass`, Blender's `smoke_step_noise` after each frame.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import estimate as _estimate
from . import noise as _noise
from .backend import Backend
from .backend.base import Flags, Vec3
from .forcefields import EffectorWeights, ForceField, interp_matrix
from .meshes import mesh_area
from .guiding import make_guiding
from .liquid_source import LiquidSurface
from .liquid_source import bytes_on_device as liquid_source_bytes
from .meshes import cube, uv_sphere

DT_DEFAULT = 0.1      # fluid.cc: frame length is 0.1 solver units at 25 fps
FLT_EPSILON = 1.1920929e-07
VECTOR_EPSILON = 1e-6
SQRT3 = 1.732         # fluid.cc sample_mesh: nearest-surface search distance, cells



def _box_blur(a: np.ndarray, h: int, axis: int) -> np.ndarray:
    """Mean over 2h + 1 cells along one axis (zero outside), by a running sum: total preserved inside."""
    a = np.moveaxis(a, axis, 0)
    c = np.cumsum(np.pad(a, [(h + 1, h)] + [(0, 0)] * (a.ndim - 1)), axis=0, dtype=np.float64)
    out = (c[2 * h + 1:] - c[:-2 * h - 1]) / (2 * h + 1)
    return np.moveaxis(out.astype(a.dtype), 0, axis)

class SimulationDiverged(RuntimeError):
    """The state went to NaN or infinity in `frame` (the frame being computed)."""

    def __init__(self, frame: int):
        super().__init__(f"the simulation became unstable in frame {frame}")
        self.frame = frame


@dataclass
class MeshObject:
    """A triangle mesh in object space plus its world matrix: one (4, 4)
    matrix, or (n, 4, 4) samples at scene times `frames` (frames, may be
    subframes), interpolated linearly and held outside the range."""
    verts: np.ndarray               # (n, 3) object space, metres
    tris: np.ndarray                # (m, 3) vertex indices, outward winding
    matrix: np.ndarray              # (4, 4) or (k, 4, 4) object → world
    frames: np.ndarray | None = None
    # Keyframed flow strength (CODE-ADD-036): {name: (k,) samples} at scene times `anim_times`, names from
    # ANIM_FIELDS; any other attribute stays plain. A vector (velocity_coord) is keyed as name_0..2.
    anim_times: np.ndarray | None = None
    anim: dict | None = None

    def value(self, name: str, t: float) -> float:
        a = self.anim.get(name) if self.anim else None
        if a is None:
            return getattr(self, name)
        return float(interp_matrix(a, self.anim_times, t))

    def vec(self, name: str, t: float) -> tuple:
        base = getattr(self, name)
        if not self.anim:
            return tuple(base)
        return tuple(float(interp_matrix(self.anim[f"{name}_{i}"], self.anim_times, t))
                     if f"{name}_{i}" in self.anim else base[i] for i in range(3))

    @property
    def animated(self) -> bool:
        return np.ndim(self.matrix) == 3 and len(self.matrix) > 1

    def matrix_at(self, frame: float) -> np.ndarray:
        return interp_matrix(self.matrix, self.frames, frame)


@dataclass
class MeshFlow(MeshObject):
    """A smoke/fire source (Blender flow object, behaviour Inflow, absolute
    density, source Mesh)."""
    flow_type: str = "SMOKE"        # Blender flow type: SMOKE, FIRE or BOTH (fire + smoke)
    density: float = 1.0
    temperature: float = 1.0
    surface_distance: float = 1.0   # cells, as Blender's flow setting
    volume_density: float = 0.0     # emission inside the mesh (Blender "Volume Emission")
    plane_init: bool = False        # Blender "Is Planar"
    fuel_amount: float = 1.0        # Blender "Flame Rate"
    fuel_noise: bool = False        # fuel texture (CODE-GAS-051): Flame Rate times a noise in [min, max]
    fuel_noise_size: float = 0.25   # m, size of the noise features
    fuel_noise_detail: int = 2      # extra octaves (0: one)
    fuel_noise_min: float = 0.0     # multiplier of Flame Rate where the noise is lowest
    fuel_noise_max: float = 2.0     # and where it is highest (mean about (min + max) / 2)
    fuel_noise_speed: float = 0.5   # how fast the pattern changes, per second (0: frozen)
    ignite_core: float = 0.0        # CODE-ADD-043: only a core (this fraction of the bbox half size) is heated
    ink_colour: int = 0             # CODE-GAS-056: ink colour id 0..7 (own grid `ink_<id>` in the VDB)
    # CODE-SOL-026 liquid-surface fuel: a liquid bake folder; the flow then emits in a band liquid_band (m)
    # above that bake's surface where liquid lies below, from ignite_frame on (0: from the start), inside a
    # radius ignite_radius + ignite_speed x seconds around the object's origin (both 0: the whole pool).
    # The flow's mesh is not used then.
    liquid_source: str = ""
    liquid_band: float = 0.05
    ignite_frame: int = 0
    ignite_radius: float = 0.0
    ignite_speed: float = 0.0
    # Warm-up: a newly lit part of the pool burns weakly (WARM_MIN of the fuel) and reaches full
    # strength ignite_warmup seconds after the front passed it, as a real pool heats up (0: at once).
    ignite_warmup: float = 0.0
    emit_start: int = 0             # emits while emit_start <= frame <= emit_end (emit_end 0: always);
    emit_end: int = 0               # a short range = burst/explosion
    use_initial_velocity: bool = False  # Blender "Initial Velocity": the emission shell pushes the gas
    velocity_factor: float = 1.0        # Blender "Source" (times the object's velocity)
    velocity_normal: float = 0.0        # along the surface normal, cells per solver time as Blender
    velocity_coord: Vec3 = (0.0, 0.0, 0.0)  # Blender "Initial X/Y/Z", m/s
ANIM_GAS = ("density", "temperature", "fuel_amount", "velocity_factor", "velocity_normal")
ANIM_LIQUID = ("velocity_factor", "velocity_normal")
_COORD = tuple(f"velocity_coord_{i}" for i in range(3))
ANIM_FIELDS = ANIM_GAS + _COORD + ("rate",)  # everything a flow can key, in storage order (rate: thin film)


@dataclass
class MeshObstacle(MeshObject):
    """A collision object (Blender effector, type Collision). With matrix
    samples it moves and pushes the smoke (obstacle velocity)."""
    surface_thickness: float = 0.0  # cells
    plane_init: bool = False


@dataclass
class MeshGuide(MeshObstacle):
    """A guide object (Blender effector, type Guide): not an obstacle; its
    velocity inside the mesh becomes the guiding target.
    `surface_thickness` is the effector's Surface Thickness."""
    guide_mode: str = "OVERRIDE"    # OVERRIDE | AVERAGED | MAX | MIN
    vel_multi: float = 1.0


def _trs(center: Vec3, scale: Vec3) -> np.ndarray:
    m = np.diag([*scale, 1.0])
    m[:3, 3] = center
    return m


def keyed(center: Vec3, scale: Vec3, center_end: Vec3 | None, frame_start: float,
           frame_end: float, interpolation: str, samples_per_frame: int):
    """(matrix, frames): one matrix, or the location keyframed from center
    (frame_start) to center_end (frame_end) and sampled `samples_per_frame`
    times per frame. BEZIER is Blender's keyframe default (auto-clamped
    handles: flat ends, 1/3 handle length), so x(u) = 3u² - 2u³ with the
    frame linear in u."""
    if center_end is None:
        return _trs(center, scale), None
    frames = np.linspace(frame_start, frame_end,
                         int(round((frame_end - frame_start) * samples_per_frame)) + 1)
    u = (frames - frame_start) / (frame_end - frame_start)
    if interpolation == "BEZIER":
        u = u * u * (3.0 - 2.0 * u)
    c0, c1 = np.asarray(center, float), np.asarray(center_end, float)
    return np.array([_trs(c0 + (c1 - c0) * ui, scale) for ui in u]), frames


def SphereFlow(center: Vec3, radius: float, center_end: Vec3 | None = None,
               frame_start: float = 1.0, frame_end: float = 60.0,
               interpolation: str = "BEZIER", samples_per_frame: int = 4,
               **flow) -> MeshFlow:
    """Blender's default UV sphere (32 segments, 16 rings) as a flow,
    optionally keyframed (see `keyed`)."""
    verts, tris = uv_sphere()
    m, frames = keyed(center, (radius,) * 3, center_end, frame_start, frame_end,
                       interpolation, samples_per_frame)
    return MeshFlow(verts, tris, m, frames, **flow)


def BoxObstacle(center: Vec3, size: Vec3, center_end: Vec3 | None = None,
                frame_start: float = 1.0, frame_end: float = 60.0,
                interpolation: str = "BEZIER", samples_per_frame: int = 4,
                **obstacle) -> MeshObstacle:
    """Blender's default cube scaled to full edge lengths `size` (metres),
    optionally keyframed (see `keyed`)."""
    verts, tris = cube()
    m, frames = keyed(center, tuple(0.5 * a for a in size), center_end, frame_start,
                       frame_end, interpolation, samples_per_frame)
    return MeshObstacle(verts, tris, m, frames, **obstacle)


def rasterize_moving_obstacles(sv, phi, phi_init: float, t: float, dt: float) -> None:
    """Shared by the gas and liquid solvers: reset `phi`, `obvel_c` and `num_obs`, then
    rasterize every moving obstacle at scene time t into them. Vertex velocities are the
    position change since the previous substep over dt (0 on the first)."""
    b = sv.b
    b.fill(phi, phi_init)
    b.fill(sv.obvel_c, (0.0, 0.0, 0.0))
    b.fill(sv.num_obs, 0.0)
    for o, m in sv._moving:
        b.set_mesh_transform(m, sv.world_to_cell @ o.matrix_at(t), dt)
        b.rasterize_mesh_obstacle(m, phi, o.surface_thickness, o.plane_init,
                                  sv.obvel_c, sv.num_obs)


@dataclass
class GuideSettings:
    """Guiding fields shared by gas and liquid domains (Blender "Guides"; tau, sigma,
    theta fixed as in Blender)."""
    use_guide: bool = False
    guide_alpha: float = 2.0        # weight (higher = more lag)
    guide_beta: int = 5             # blur radius, cells
    guide_vel_factor: float = 2.0
    guide_source: str = "EFFECTOR"  # EFFECTOR (guide objects) | DOMAIN (a parent bake)
    # DOMAIN source: the parent's bake folder (relative = to this bake folder;
    # the CLI resolves it). write_guide: this bake is a parent and writes its
    # full MAC velocity to guide/####.npy each frame.
    guide_parent: str = ""
    write_guide: bool = False


@dataclass
class DomainSettings(GuideSettings):
    """Blender gas domain settings (DNA defaults unless noted)."""
    min_corner: Vec3 = (-1.0, -1.0, 0.0)  # world, metres
    size: Vec3 = (2.0, 2.0, 4.0)
    resolution_max: int = 64
    fps: float = 24.0
    render_fps: int = 0               # scene.render.fps (integer, vel_to_sec); 0 = round(fps)
    domain_mat3: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # domain object 3x3 (row-major), forces go through its inverse
    time_scale: float = 1.0
    cfl: float = 2.0
    timesteps_min: int = 1
    timesteps_max: int = 4
    gravity: Vec3 = (0.0, 0.0, -9.81)     # scene gravity, m/s^2
    alpha: float = 1.0                    # density buoyancy
    beta: float = 1.0                     # heat buoyancy
    # CODE-SOL-024: alpha/beta are multiples of gravity per unit density/heat, whatever the
    # domain size. Off (Blender): divided by the domain size in metres, so one setting rises
    # relatively slower in a bigger domain. Equal on a 1 m domain.
    real_units: bool = False
    vorticity: float = 0.0
    # Turbulence (not Mantaflow): curl-noise push where there is smoke, for large eddies.
    turbulence: float = 0.0               # m/s^2, 0 = off
    turbulence_size: float = 0.4          # m, eddy size of the first octave
    turbulence_speed: float = 1.0         # how fast the pattern evolves (noise time per second)
    turbulence_octaves: int = 2
    turbulence_edge: float = 0.0          # 0 = push grows with smoke, 1 = strongest at thin edges
    dissolve: bool = False
    dissolve_speed: int = 5
    dissolve_log: bool = True
    # Fire (used when a flow is FIRE or BOTH). Unscaled, as Blender passes them.
    burning_rate: float = 0.75
    flame_smoke: float = 1.0
    flame_vorticity: float = 0.5
    flame_ignition: float = 1.5
    flame_max_temp: float = 3.0
    # Fire model: MANTAFLOW (Blender's, matches it) or COMBUSTION (ours, not
    # Mantaflow): fuel burns only above flame_ignition and releases heat, heat
    # cools, and burning gas expands (a divergence source in the pressure
    # solve). COMBUSTION ignores dissolve for heat (cooling replaces it).
    fire_model: str = "MANTAFLOW"
    heat_release: float = 12.0         # heat per unit of fuel burned (capped at flame_max_temp)
    cooling: float = 12.0              # 1/s, linear part
    cooling_radiative: float = 20.0    # 1/s at flame_max_temp, grows as (T/Tmax)^3
    flame_spread: float = 0.0          # m/s, flame front speed into unlit fuel (0 = off)
    flame_smoke_density: float = 0.0   # COMBUSTION: smoke density burnt gas tends to (0 = off)
    # Fire: write a `reaction` grid for the chemiluminescent (blue) flame channel: |grad fuel| in fuel per
    # cell, by central difference over +-reaction_shell cells (the sheet is ~2 x reaction_shell cells thick),
    # only where heat reaches flame_ignition. This is the thin sheet where fuel meets hot air and burns. 0: off.
    reaction_shell: int = 0
    expansion: float = 0.1             # gas volume added per unit of fuel burned (>1 balloons)
    flame_kelvin: float = 1800.0       # VDB temperature (K) at flame_max_temp
    ambient_kelvin: float = 293.0      # VDB temperature (K) at heat 0
    disturbance: float = 60.0          # m/s^2, random push in hot gas (full at ignition)
    disturbance_size: float = 0.1      # m, size of the random blocks
    disturbance_rate: float = 4.0      # 1/s, how often the pattern changes
    shredding: float = 0.0             # 1/s, tears the flame edge along the heat gradient
    # FLAME_FRONT (ours, not Mantaflow; research A6 variant C, Nguyen, Fedkiw and Jensen
    # 2002): COMBUSTION's cooling, disturbance and output, but the fuel is a level-set core
    # that burns inward at flame_speed; heat and smoke come from the front, the gas
    # expands across it, and buoyancy and the pressure solve use the ideal-gas density.
    # 3D only; no noise or guiding.
    flame_speed: float = 0.5           # m/s, burn speed of the front (Nguyen 2002)
    fuel_kelvin: float = 600.0         # K, fuel gas; density jump flame_kelvin / fuel_kelvin
    flame_inject: float = 0.05         # m/s, fuel gas inflow through the emitter outline
    flame_glow_cells: float = 6.0      # cells of fuel-side glow inside the front
    flame_source_gap: int = 3          # cells round emitters without expansion
    flame_smoke_yield: float = 0.0022  # smoke per unit of fuel burned (times flame_smoke)
    # FLAME_FRONT viscosity (CODE-GAS-029): implicit diffusion of velocity once per step with the
    # kinematic viscosity of air at the local temperature (Sutherland's law, ideal gas). Keeps
    # small flames (candles) laminar; negligible at campfire scale.
    use_viscosity: bool = True
    # DIFFUSION (CODE-GAS-037; mixture fraction with eddy-dissipation fast chemistry, FDS Technical
    # Reference Guide 6.11.1 sec. 5.1-5.2.4, NIST): fuel gas enters at the emitters, burns where it
    # mixes with air at the subgrid mixing rate, and the heat it releases (less the radiated part)
    # sets the temperature; the fuel and react grids hold the fuel and product mass fractions.
    # Buoyancy and the pressure solve use the ideal-gas density as FLAME_FRONT; COMBUSTION's
    # disturbance, shredding and flame vorticity do not apply. use_viscosity applies as for
    # FLAME_FRONT. 3D only; no noise or guiding. Defaults: the FDS pool3d propane pool (1950 kW
    # on 1 m^2; reaction constants from FDS 6.11.1 pool3d.out, soot yield from its input).
    diffusion_hrrpua: float = 1950.0              # kW/m^2 of the flow meshes' surface area
    diffusion_heat_of_combustion: float = 46.007  # MJ/kg
    diffusion_air_fuel_ratio: float = 15.592      # kg air per kg fuel (stoichiometric)
    diffusion_radiative_fraction: float = 0.29    # share of the heat lost to radiation
    diffusion_soot_yield: float = 0.01            # kg soot (smoke) per kg fuel burned
    # Sides without border collision ("xXyYzZ", lower case = low side).
    # Blender's gas domain default is all sides open.
    outflow: str = "xXyYzZ"
    cg_accuracy: float = 1e-3
    # CLASSIC = Blender/Mantaflow's step; HIGH = advection-reflection (Zehnder et al. 2018):
    # keeps more swirl and detail for a second pressure solve and one more velocity grid.
    # CODE-GAS-060: the faces of a moving obstacle carry its full speed. Off (Blender): half of it.
    obstacle_full_speed: bool = True
    quality: str = "CLASSIC"
    # CODE-GAS-059 (High Quality only; off: as Blender). Vorticity acts on swirls of a few cells
    # instead of on the cell noise, and the MacCormack correction is taken back a little where that noise
    # builds up: with Vorticity, and at a CFL below 4 (many small steps lose less, so grain piled up).
    # Vorticity 0 at CFL 4 and up is unchanged.
    grain_fix: bool = True
    # 3, or 2 = world X-Z plane: a 3-cell slab in Y at the domain's Y centre
    # (Y size ignored, y sides always walls).
    dimensions: int = 3
    # Noise / upres (Blender wavelet turbulence): a high-res density built
    # after each frame from the low-res state, which it does not change.
    use_noise: bool = False
    noise_upres: int = 2            # Blender `noise_scale`
    noise_strength: float = 1.0
    noise_pos_scale: float = 2.0
    noise_time_anim: float = 0.1
    # Ink (CODE-GAS-055, ours, not Mantaflow; Warp only, 3D, smoke flows only, no noise): the
    # density is carried by marker particles seeded where the flows emit, moved through the
    # velocity and splatted back each substep, so ink keeps thin threads that grid advection blurs.
    # Dissolve does not apply. Negative alpha makes the ink sink.
    use_ink: bool = False
    ink_sampling: int = 6               # particles per axis per cell at density 1 (6: 216 a cell)
    ink_upres: int = 2                  # VDB density grid, times finer than the simulation
    ink_viscosity: float = 1e-6         # m^2/s kinematic viscosity of the liquid (water); 0 = off
    ink_irregularity: float = 0.0       # m/s, still-water stir at the start; breaks the ring into fingers
    ink_irregularity_size: float = 0.0012  # m, size of the stir's eddies
    ink_outflow: bool = True            # CODE-GAS-057: ink leaves through open sides (False: piles up there, as before schema 48)
    flows: list[MeshFlow] = field(default_factory=list)
    obstacles: list[MeshObstacle] = field(default_factory=list)
    guides: list[MeshGuide] = field(default_factory=list)
    # Force field objects (world space) and the domain's Effector Weights.
    force_fields: list[ForceField] = field(default_factory=list)
    effector_weights: EffectorWeights = field(default_factory=EffectorWeights)

    def validate(self) -> None:
        """Raise ValueError naming the first bad field."""
        from .validate import gas
        gas(self)

    def estimate_kwargs(self) -> dict:
        """Keyword extras for estimate.* (obstacles, fire, noise upres, ...)."""
        return {"has_obstacles": bool(self.obstacles),
                "moving_obstacles": any(o.animated for o in self.obstacles),
                "fire": any(f.flow_type != "SMOKE" for f in self.flows),
                "noise_upres": int(self.noise_upres) if self.use_noise else 0,
                "dimensions": self.dimensions, "force_fields": bool(self.force_fields),
                "guiding": self.use_guide,
                "combustion": self.fire_model in ("COMBUSTION", "FLAME_FRONT", "DIFFUSION"),
                "flame_front": self.fire_model == "FLAME_FRONT",
                "mixture_fraction": self.fire_model == "DIFFUSION",
                "gas_viscosity": self.fire_model in ("FLAME_FRONT", "DIFFUSION") and self.use_viscosity,
                "high_quality": self.quality == "HIGH",
                "initial_velocity": any(f.use_initial_velocity for f in self.flows),
                "ink": (int(self.ink_sampling), int(self.ink_upres), 1 + max([int(f.ink_colour) for f in self.flows] + [0]))
                if self.use_ink else None,
                "liquid_source_bytes": sum(liquid_source_bytes(f.liquid_source)
                                           for f in self.flows if f.liquid_source)}


@dataclass
class FrameStats:
    frame: int
    substeps: int
    dts: list[float]
    pressure_iters: list[int]      # CG iterations per substep (summed over PD iterations when guiding)
    seconds: float
    guide_iters: list[int] = field(default_factory=list)  # PD iterations per substep


@dataclass(frozen=True)
class Units:
    """Solver units of a domain (fluid_script.h / MANTA_main.cpp)."""
    domain_size: float
    dx: float
    shape: tuple
    frame_length: float
    res_per_m: float
    vel_scale: float   # m/s -> cells per solver time
    scale_acc: float   # m/s^2 -> solver units
    gravity: tuple
    dt_min: float
    dt_max: float

    @classmethod
    def from_settings(cls, s, round_frame_length: bool = False) -> "Units":
        """round_frame_length: Blender hands the liquid frame length to Mantaflow as std::to_string
        (6 decimals, 0.104167 at 24 fps); the gas value is not rounded."""
        domain_size = max(s.size)
        frame_length = DT_DEFAULT * (25.0 / s.fps) * s.time_scale
        if round_frame_length:
            frame_length = float(f"{frame_length:f}")
        res_per_m = s.resolution_max / domain_size
        scale_acc = res_per_m * (1.0 / (DT_DEFAULT * 25.0)) ** 2
        return cls(domain_size, domain_size / s.resolution_max, _estimate.grid_shape(s.size, s.resolution_max),
                   frame_length, res_per_m, res_per_m / (25.0 * DT_DEFAULT), scale_acc,
                   tuple(g * scale_acc for g in s.gravity),
                   frame_length / max(1, s.timesteps_max), frame_length / max(1, s.timesteps_min))


class _FrameStepper:
    """The frame loop and time stepping both solvers share (Blender `manta_step`, FluidSolver::step).
    Subclasses provide `_substep(dt)` and `_after_frame`, and may hook the other two."""

    def _before_frame(self) -> None:
        pass

    def _before_substep(self) -> None:
        pass

    def _after_substep(self) -> None:
        pass

    def step_frame(self):
        """Advance one Blender frame."""
        t0 = time.perf_counter()
        dts, iters, pd_iters = [], [], []
        t = 0.0
        self._before_frame()
        if self.guiding:
            self.guiding.update_frame(self.frame + 1)
        while t + FLT_EPSILON < self.frame_length:
            self._adapt_timestep(self.b.max_velocity(self.vel))
            self._before_substep()
            it, pd = self._substep(self.dt)
            iters.append(it)
            if pd is not None:
                pd_iters.append(pd)
            dts.append(self.dt)
            t += self.dt
            self._after_substep()
            # FluidSolver::step
            self.time_per_frame += self.dt
            if self.time_per_frame + VECTOR_EPSILON > self.frame_length:
                self.time_per_frame = 0.0
                self.lock_dt = False
        return self._after_frame(t0, dts, iters, pd_iters)

    def _adapt_timestep(self, max_vel: float) -> None:
        """Mantaflow `FluidSolver::adaptTimestep`."""
        if not math.isfinite(max_vel):
            raise SimulationDiverged(self.frame + 1)
        if self.lock_dt:
            return
        mvt = max_vel * self.dt
        dt = max(min(self.dt * (self.s.cfl / (mvt + 1e-05)), self.dt_max), self.dt_min)
        rest = self.frame_length - self.time_per_frame
        if self.time_per_frame + dt * 1.05 > self.frame_length:
            dt = rest + 1e-04
        elif (self.time_per_frame + dt + self.dt_min > self.frame_length
              or self.time_per_frame + dt * 1.25 > self.frame_length):
            dt = (rest + 1e-04) * 0.5
            self.lock_dt = True
        self.dt = dt

    def _check_finite(self, field, extra: float = 0.0) -> None:
        """Raise SimulationDiverged if `field`, the pressure or `extra` holds NaN or infinity.
        Sums, because a single reduction per grid propagates both."""
        probe = self.b.sum(field) + self.b.sum(self.pressure) + extra
        if not (math.isfinite(probe) and math.isfinite(self.dt)):
            raise SimulationDiverged(self.frame + 1)

    def _flow_time(self, dt: float) -> float:
        """Scene time (frames) at which Blender evaluates flows for a substep
        (fluid.cc `update_flowsfluids`, flow subframes = 0): the substep's end
        time, i.e. the frame being baked on its last substep and on the first
        frame."""
        frame = self.frame + 1
        if frame > self.frame_start and self.time_per_frame + dt + FLT_EPSILON < self.frame_length:
            return frame - 1 + min((self.time_per_frame + dt) / self.frame_length, 1.0)
        return float(frame)


class SmokeSolver(_FrameStepper):
    def __init__(self, backend: Backend, settings: DomainSettings, frame_start: int = 1):
        self.b = backend
        self.dim2 = settings.dimensions == 2
        if self.dim2:
            if settings.use_noise:
                raise ValueError("2D domains do not support noise / high resolution")
            mc, size = _estimate.slab(settings.min_corner, settings.size, settings.resolution_max)
            settings = replace(settings, min_corner=mc, size=size,
                               outflow=settings.outflow.replace("y", "").replace("Y", ""))
        elif settings.dimensions != 3:
            raise ValueError(f"dimensions must be 2 or 3, not {settings.dimensions}")
        self.s = s = settings

        # Units (fluid_script.h / MANTA_main.cpp).
        u = Units.from_settings(s)
        self.domain_size, self.dx, self.shape, self.frame_length = u.domain_size, u.dx, u.shape, u.frame_length
        self.frame_length_unscaled = self.frame_length / s.time_scale
        self.vel_scale, self.scale_acc, self.gravity = u.vel_scale, u.scale_acc, u.gravity
        buoy_len = 1.0 if s.real_units else self.domain_size
        self.buoy_dens = s.alpha / buoy_len
        self.buoy_heat = s.beta / buoy_len
        self.domain_closed = s.outflow == ""
        self.dt_min, self.dt_max = u.dt_min, u.dt_max

        # Grids.
        b, sh = self.b, self.shape
        self.flags = b.flag_grid(sh)
        self.vel = b.mac_grid(sh)
        self.vel_pre = b.mac_grid(sh) if s.quality == "HIGH" else None  # unprojected half step
        self.density = b.scalar_grid(sh)
        self.heat = b.scalar_grid(sh)
        self.pressure = b.scalar_grid(sh)
        self.phi_in = b.scalar_grid(sh)
        self.density_in = b.scalar_grid(sh)
        self.heat_in = b.scalar_grid(sh)
        self.emission_in = b.scalar_grid(sh)
        # Blender invelC: cell-centred initial velocity, only when a flow sets one.
        self.invel = b.vector_grid(sh) if any(f.use_initial_velocity for f in s.flows) else None
        # Fire grids (smoke_script.h `using_fire`). Blender also turns fire on
        # for SMOKE flows with a fuel amount; that changes nothing without fuel,
        # so we only allocate them for FIRE/BOTH flows. `flame` doubles as the
        # flame-vorticity strength during a substep (as in Blender).
        self.fire = any(f.flow_type != "SMOKE" for f in s.flows)
        self.fuel = self.react = self.flame = self.fuel_in = self.react_in = None
        if self.fire:
            self.fuel = b.scalar_grid(sh)
            self.react = b.scalar_grid(sh)
            self.flame = b.scalar_grid(sh)
            self.fuel_in = b.scalar_grid(sh)
            self.react_in = b.scalar_grid(sh)
        if s.fire_model not in ("MANTAFLOW", "COMBUSTION", "FLAME_FRONT", "DIFFUSION"):
            raise ValueError("fire_model must be MANTAFLOW, COMBUSTION, FLAME_FRONT or DIFFUSION, "
                             f"not {s.fire_model!r}")
        # FLAME_FRONT shares COMBUSTION's cooling, disturbance, flame update and output; DIFFUSION
        # shares its expansion grid, flame update and Kelvin output, and FLAME_FRONT's ideal-gas
        # buoyancy, 1/rho projection and viscosity (`ideal_gas`).
        self.flame_front = self.fire and s.fire_model == "FLAME_FRONT"
        self.diffusion = self.fire and s.fire_model == "DIFFUSION"
        self.ideal_gas = self.flame_front or self.diffusion
        self.combustion = self.fire and s.fire_model in ("COMBUSTION", "FLAME_FRONT", "DIFFUSION")
        self.expansion_div = b.scalar_grid(sh) if self.combustion else None
        self.spread_tmp = (b.scalar_grid(sh) if self.combustion and s.fire_model == "COMBUSTION"
                           and s.flame_spread > 0.0 else None)
        self.phi_flame = self.mixfrac = self.soot = None
        if self.ideal_gas:
            if self.dim2:
                raise ValueError(f"fire_model {s.fire_model} is 3D only")
            self.lift = b.scalar_grid(sh)
            self.face_weights = b.mac_grid(sh)
            self.kelvin = b.scalar_grid(sh) if s.use_viscosity else None
        if self.diffusion:
            self.mixfrac = b.mixfrac_init(
                sh, dx=self.dx, vel_scale=self.vel_scale, ambient_kelvin=s.ambient_kelvin,
                kelvin_per_heat=(s.flame_kelvin - s.ambient_kelvin) / s.flame_max_temp,
                heat_of_combustion=s.diffusion_heat_of_combustion * 1e6,
                air_fuel_ratio=s.diffusion_air_fuel_ratio, radiative_fraction=s.diffusion_radiative_fraction,
                soot_yield=s.diffusion_soot_yield)
            self.soot = b.scalar_grid(sh)  # luminous soot (VDB `soot`, the candle material's glow)
        if self.flame_front:
            self.phi_flame = b.scalar_grid(sh, 6.0)  # fuel core < 0, cells; +-6 band
            self.flame_speed_c = s.flame_speed * self.vel_scale
            self.flame_inject_c = s.flame_inject * self.vel_scale
            self.fuel_heat = ((s.fuel_kelvin - s.ambient_kelvin) / (s.flame_kelvin - s.ambient_kelvin)
                              * s.flame_max_temp)
            self.flame_jump = s.flame_kelvin / s.fuel_kelvin - 1.0  # rho_fuel / rho_hot - 1
        # Meshes. world → cell = Blender manta_pos_to_cell (cell centres at
        # index + 0.5). Static objects get their transform once.
        self.world_to_cell = np.diag([1.0 / self.dx] * 3 + [1.0])
        self.world_to_cell[:3, 3] = -np.asarray(s.min_corner, float) / self.dx
        self._flow_meshes = [b.create_mesh(f.verts, f.tris) for f in s.flows]
        # DIFFUSION releases diffusion_hrrpua per m^2 of these (static flows: fixed).
        self._flow_areas = [None if f.animated else mesh_area(f.verts, f.tris, f.matrix_at(1.0)) for f in s.flows]
        # CODE-SOL-026: flows burning on a liquid bake's surface (None: the mesh emits)
        self._liquid_surfaces = [LiquidSurface(b, f.liquid_source) if f.liquid_source else None for f in s.flows]
        self._emit_area = 0.0
        self.flow_emitted = {}  # flow number -> has it given off anything yet (CODE-GAS-058)
        for f, m in zip(s.flows, self._flow_meshes):
            if not f.animated:
                b.set_mesh_transform(m, self.world_to_cell @ f.matrix_at(1.0))
        # Obstacles (fluid.cc update_obstacles). Static ones are rasterised
        # once (Blender's phiObsSIn); moving ones every substep into
        # phi_obs_moving (phiObsIn) with their velocities, and phi_obs is
        # the join of both.
        self.phi_obs = self.phi_obs_static = self.phi_obs_moving = None
        self.obvel = None
        static = [o for o in s.obstacles if not o.animated]
        self._moving = [(o, b.create_mesh(o.verts, o.tris)) for o in s.obstacles if o.animated]
        if static:
            self.phi_obs_static = b.scalar_grid(sh, 9999.0)  # PHI_MAX
            for o in static:
                m = b.create_mesh(o.verts, o.tris)
                b.set_mesh_transform(m, self.world_to_cell @ o.matrix_at(1.0))
                b.rasterize_mesh_obstacle(m, self.phi_obs_static, o.surface_thickness, o.plane_init)
            self.phi_obs = self.phi_obs_static
        if self._moving:
            self.phi_obs_moving = b.scalar_grid(sh, 9999.0)
            self.phi_obs = b.scalar_grid(sh, 9999.0) if static else self.phi_obs_moving
            self.obvel_c = b.vector_grid(sh)
            self.num_obs = b.scalar_grid(sh)
            self.obvel = b.mac_grid(sh)

        # Time state (Mantaflow FluidSolver). `frame` = scene frame of the last
        # finished frame.
        self.frame_start = frame_start
        self.frame = frame_start - 1
        self.dt = self.frame_length  # fluid.cc: fds->dt = frame_length
        self.time_per_frame = 0.0
        self.lock_dt = False
        # Blender's fds->time_total (float32 sum of the substeps, clamped per
        # frame) and its value at the start of the last substep (noise time).
        self.time_total = np.float32(0.0)
        self.time_last_substep = np.float32(0.0)

        self.noise = NoisePass(self) if s.use_noise else None
        self.ink = None
        if s.use_ink:
            if self.dim2 or s.use_noise or self.fire or not hasattr(b, "device"):
                raise ValueError("ink needs a 3D domain, the Warp backend, smoke flows only and no noise")
            from .backend.warp_ink import InkParticles
            self.ink = InkParticles(b.device, sh, s.ink_sampling, s.ink_upres,
                                    1 + max([int(f.ink_colour) for f in s.flows] + [0]),
                                    s.outflow if s.ink_outflow else "")
            self._ink_before = b.scalar_grid(sh) if self.ink.colours > 1 else None
            if s.ink_irregularity > 0.0:
                self._stir(s.ink_irregularity, s.ink_irregularity_size)
        self.guiding = None
        if s.use_guide:
            self.guiding = make_guiding(b, sh, s, self.world_to_cell, self.frame_length,
                                        frame_start, self.dim2)

    def _stir(self, speed: float, size: float) -> None:
        """Ink: smooth random velocity (standard deviation `speed` m/s, eddies about `size` m) in
        the still water before the first frame. A perfectly round drop stays one smooth ring; this
        lets it break into lobes and fingers. Fixed seed, so every bake starts the same."""
        r = size / self.dx  # three box passes of half-width h: variance h (h + 1) cells^2
        h = max(1, int(round((-1.0 + (1.0 + 4.0 * r * r) ** 0.5) / 2.0)))
        rng = np.random.default_rng(55)
        v = self.b.to_numpy(self.vel)
        for k in range(3):
            nz = rng.standard_normal(self.shape).astype(np.float32)
            for _ in range(3):
                for ax in range(3):
                    nz = _box_blur(nz, h, ax)
            v[..., k] += speed * self.vel_scale * nz / max(float(nz.std()), 1e-12)
        self.b.from_numpy(self.vel, v)

    # ---- time stepping -----------------------------------------------------

    def _before_frame(self) -> None:
        self._time_total_old = self.time_total

    def _before_substep(self) -> None:
        self.time_last_substep = self.time_total

    def _after_substep(self) -> None:
        self.time_total = np.float32(self.time_total + np.float32(self.dt))

    def _after_frame(self, t0, dts, iters, pd_iters) -> FrameStats:
        self.time_total = min(self.time_total,
                              np.float32(self._time_total_old + np.float32(self.frame_length)))
        self._check_finite(self.density)
        self.frame += 1
        if self.noise:
            self.noise.step()
        self.b.synchronize()
        return FrameStats(self.frame, len(dts), dts, iters, time.perf_counter() - t0, pd_iters)

    # ---- output ------------------------------------------------------------

    def output(self, grid) -> np.ndarray:
        """Host copy of a grid for the VDB: in 2D only the middle slice."""
        a = self.b.to_numpy(grid)
        return a[:, 1:2] if self.dim2 else a

    def output_temperature(self) -> np.ndarray:
        """VDB `temperature`: the heat grid, or with COMBUSTION Kelvin (ambient at
        heat 0, flame_kelvin at flame_max_temp) where heat > 0 and 0 elsewhere."""
        h = self.output(self.heat)
        if not self.combustion:
            return h
        s = self.s
        cold = ~(h > 1e-6)
        h *= (s.flame_kelvin - s.ambient_kelvin) / s.flame_max_temp  # h is our own download
        h += s.ambient_kelvin
        h[cold] = 0.0
        return h

    def output_reaction(self) -> np.ndarray:
        """VDB `reaction` (reaction_shell > 0): the burning sheet at the edge of the fuel. |grad fuel| as the
        change of fuel per cell (central differences), weighted 0..1 by heat from 0.75 to 1 x flame_ignition
        (cold fuel gives no light); then, for reaction_shell n > 1, box-blurred over 2n - 1 cells per axis,
        which widens the sheet and keeps its total (the light it gives)."""
        n = int(self.s.reaction_shell)
        f = self.output(self.fuel)
        g2 = np.zeros_like(f)
        for ax in range(3):
            if f.shape[ax] > 1:
                g2 += np.gradient(f, axis=ax) ** 2
        ign = self.s.flame_ignition
        r = np.sqrt(g2) * np.clip((self.output(self.heat) - 0.75 * ign) / (0.25 * ign), 0.0, 1.0)
        for ax in range(3):
            if n > 1 and r.shape[ax] > 1:
                r = _box_blur(r, n - 1, ax)
        return r.astype(np.float32, copy=False)

    def guide_velocity(self, clip: float = 1e-6) -> np.ndarray:
        """MAC velocity for child domains (guide source DOMAIN): what Blender's
        data cache holds, i.e. clipped to cells with density > clip (its
        `clipGrid=density`; elsewhere 0), half float. 2D: the whole slab."""
        mask = self.b.to_numpy(self.density) > clip
        return np.where(mask[..., None], self.b.to_numpy(self.vel), 0.0).astype(np.float16)

    @property
    def output_min_corner(self) -> Vec3:
        mc = self.s.min_corner
        return (mc[0], mc[1] + self.dx, mc[2]) if self.dim2 else mc

    # ---- checkpoints -------------------------------------------------------

    def save_state(self) -> dict:
        """Everything a resume needs, as host arrays. Flags, inflow grids and
        phi_obs are rebuilt each substep / in __init__; pressure starts from 0.
        With fire also fuel and react (flame is rebuilt from react)."""
        b = self.b
        st = {"vel": b.to_numpy(self.vel), "density": b.to_numpy(self.density),
              "heat": b.to_numpy(self.heat), "frame": self.frame, "dt": self.dt,
              "time_per_frame": self.time_per_frame, "lock_dt": self.lock_dt,
              "time_total": float(self.time_total)}
        if self.fire:
            st["fuel"] = b.to_numpy(self.fuel)
            st["react"] = b.to_numpy(self.react)
        if self.flame_front:
            st["phi_flame"] = b.to_numpy(self.phi_flame)
        if self.diffusion:  # fuel and react hold Y_F and Y_P; sig is the transported density
            st["mixfrac_sig"] = b.to_numpy(self.mixfrac.sig)
            st["soot"] = b.to_numpy(self.soot)
        if self.noise:
            st.update(self.noise.save_state())
        if self.ink:
            st.update(self.ink.save_state())
        return st

    def load_state(self, st) -> None:
        b = self.b
        for k in (("vel", "density", "heat") + (("fuel", "react") if self.fire else ())
                  + (("phi_flame",) if self.flame_front else ())
                  + (("mixfrac_sig", "soot") if self.diffusion else ())):
            if k not in st:
                raise ValueError(f"checkpoint has no {k} (baked with another fire model?)")
            if tuple(st[k].shape[:3]) != self.shape:
                raise ValueError(f"checkpoint {k} shape {st[k].shape} != grid {self.shape}")
            grid = self.mixfrac.sig if k == "mixfrac_sig" else getattr(self, k)
            b.from_numpy(grid, np.asarray(st[k], np.float32))
        self.frame = int(st["frame"])
        self.dt = float(st["dt"])
        self.time_per_frame = float(st["time_per_frame"])
        self.lock_dt = bool(st["lock_dt"])
        self.time_total = np.float32(st["time_total"] if "time_total" in st else
                                     (self.frame - self.frame_start + 1) * self.frame_length)
        if self.combustion:  # fix by Jackson Hayes (github.com/jacksonhvisuals), from their OpenBillow fork
            b.update_flame_temperature(self.heat, self.flame, self.s.flame_ignition, self.s.flame_max_temp)
        elif self.fire:
            b.update_flame(self.react, self.flame)
        if self.noise:
            self.noise.load_state(st)
        if self.ink:
            if "ink_pos" not in st:
                raise ValueError("checkpoint has no ink particles (baked without ink?)")
            self.ink.load_state(st)
        # Re-prime the moving obstacles' previous positions at the last
        # substep's evaluation time (the end of the saved frame), so the first
        # substep after a resume gets the same velocity as an unbroken bake.
        # (Blender loses them when the file is reopened: velocity 0 there.)
        if self.frame >= self.frame_start:
            for o, m in self._moving:
                self.b.set_mesh_transform(m, self.world_to_cell @ o.matrix_at(float(self.frame)))
            if self.guiding:
                self.guiding.prime(self.frame)

    # ---- one substep -------------------------------------------------------

    def _rasterize_flows(self, t: float, dt: float = 0.0) -> None:
        """Blender `update_flowsfluids` at scene time t: phi_in, emission_in, density_in,
        heat_in (and fuel_in, react_in with fire). The *_in grids start as copies
        of the simulation grids and each flow raises them in its emission shell
        (see rasterize_mesh_flow).
        Blender re-samples gas flows every substep, static or not."""
        b = self.b
        b.fill(self.phi_in, 9999.0)    # PHI_MAX
        b.fill(self.emission_in, 0.0)
        b.copy(self.density_in, self.density)
        b.copy(self.heat_in, self.heat)
        if self.fire:
            b.copy(self.fuel_in, self.fuel)
            b.copy(self.react_in, self.react)
        self._emit_area = 0.0
        if self.ink and self.ink.colours > 1:
            self.ink.start_colours()
        if self.invel is not None:
            b.fill(self.invel, (0.0, 0.0, 0.0))
        for n, (f, m, a) in enumerate(zip(self.s.flows, self._flow_meshes, self._flow_areas)):
            if f.emit_end and not (f.emit_start - 1 < t <= f.emit_end):
                continue
            if self._liquid_surfaces[n] is not None:
                self._rasterize_liquid_flow(n, f, t)
                continue
            if f.animated:  # dt: mesh velocity for the Source factor of an initial velocity
                b.set_mesh_transform(m, self.world_to_cell @ f.matrix_at(t), dt)
                if self.diffusion:
                    a = mesh_area(f.verts, f.tris, f.matrix_at(t))
            self._emit_area += a or 0.0
            if self.ink and self.ink.colours > 1 and f.ink_colour:
                b.copy(self._ink_before, self.density_in)
            hit = b.rasterize_mesh_flow(m, self.phi_in, self.emission_in, self.density_in,
                                        self.heat_in, self.density, self.heat,
                                        0.0 if f.flow_type == "FIRE" else f.value("density", t),
                                        f.value("temperature", t), f.surface_distance, f.volume_density,
                                        f.plane_init, self.fuel_in, self.react_in, self.fuel,
                                        self.react, f.value("fuel_amount", t), f.flow_type != "SMOKE",
                                        self._fuel_texture(f, n, t), f.ignite_core,
                                        check=not self.flow_emitted.get(n, False))
            self.flow_emitted[n] = self.flow_emitted.get(n, False) or bool(hit)
            if self.ink and self.ink.colours > 1 and f.ink_colour:
                self.ink.mark(self._ink_before, self.density_in, f.ink_colour)
            if f.use_initial_velocity:
                # sample_mesh: velocity only where the surface emission is nonzero (Blender's gas rule)
                b.rasterize_flow_velocity(m, self.invel, min(SQRT3, f.surface_distance),
                                          f.value("velocity_normal", t), f.value("velocity_factor", t),
                                          tuple(v * self.vel_scale for v in f.vec("velocity_coord", t)))

    def _rasterize_liquid_flow(self, n: int, f: MeshFlow, t: float) -> None:
        """CODE-SOL-026: flow n burns on its liquid bake's surface. Nothing before ignite_frame;
        then, with an ignite radius or speed, only inside the growing circle around the object's
        origin. The band is at least one gas cell, so a thin puddle still reaches a cell centre."""
        if f.ignite_frame and t <= f.ignite_frame - 1:
            return
        front_r = -1.0
        lit_s = max(0.0, t - max(f.ignite_frame - 1, 0)) / self.s.fps  # seconds since ignition
        if f.ignite_radius > 0.0 or f.ignite_speed > 0.0:
            front_r = f.ignite_radius + f.ignite_speed * lit_s
        self.b.rasterize_liquid_flow(
            self._liquid_surfaces[n], t, self.s.min_corner, self.dx, max(f.liquid_band, self.dx),
            f.matrix_at(t)[:3, 3], front_r, self.phi_in, self.emission_in, self.density_in, self.heat_in,
            self.density, self.heat, 0.0 if f.flow_type == "FIRE" else f.value("density", t),
            f.value("temperature", t), self.fuel_in, self.react_in, self.fuel, self.react,
            f.value("fuel_amount", t), f.flow_type != "SMOKE", self._fuel_texture(f, n, t),
            warmup=(f.ignite_warmup, f.ignite_speed, lit_s) if f.ignite_warmup > 0.0 else None)

    def _fuel_texture(self, f: MeshFlow, n: int, t: float):
        """Backend fuel_texture for flow number n at scene time t (frames), None when off.
        Noise space is world space / fuel_noise_size, so the pattern stays put when the domain is
        resized and each flow gets its own pattern (seed n)."""
        if not (self.fire and f.fuel_noise and f.flow_type != "SMOKE"):
            return None
        size = float(f.fuel_noise_size)
        return dict(octaves=int(f.fuel_noise_detail) + 1, seed=n, scale=self.dx / size,
                    offset=tuple(float(c) / size for c in self.s.min_corner),
                    w=t / self.s.fps * f.fuel_noise_speed, low=f.fuel_noise_min, high=f.fuel_noise_max)

    def _rasterize_moving_obstacles(self, t: float, dt: float) -> None:
        """Blender `update_obstacles` + the obstacle part of `smoke_step` for
        the moving obstacles at scene time t (same time as the flows): phi_obs
        and the MAC obstacle velocity `obvel`."""
        b = self.b
        rasterize_moving_obstacles(self, self.phi_obs_moving, 9999.0, t, dt)
        # Extrapolated with the moving levelset before the static join, as Blender.
        b.obstacle_velocity(self.phi_obs_moving, self.obvel_c, self.num_obs, self.obvel,
                            full_speed=self.s.obstacle_full_speed)
        if self.phi_obs_static is not None:
            b.copy(self.phi_obs, self.phi_obs_static)
            b.join(self.phi_obs, self.phi_obs_moving)

    def _substep(self, dt: float) -> tuple[int, int | None]:
        """-> (CG iterations, PD iterations or None without guiding)."""
        self._dt_seconds = dt / self.frame_length_unscaled / self.s.fps
        r = self._substep_grid(dt)
        if self.ink:  # the particles ride the new velocity; their splat replaces the grid density
            self.ink.advect(self.vel, dt)
            self.ink.splat(self.density)
        return r

    def _substep_grid(self, dt: float) -> tuple[int, int | None]:
        b, s, flags, vel = self.b, self.s, self.flags, self.vel
        scale = dt / self.frame_length_unscaled

        t = self._flow_time(dt)
        self._rasterize_flows(t, dt)
        if self.noise:
            self.noise.substep_start()
        if self._moving:
            self._rasterize_moving_obstacles(t, dt)
        forces = update_forces(self, t, self.density, self.fuel)
        b.init_domain(flags, boundary_width=0, outflow=s.outflow)
        b.set_inflow_flags(flags, self.phi_in)
        if self.phi_obs is not None:
            b.set_obstacle_flags(flags, self.phi_obs)
        if self.ink:  # new ink where the flows raise the density above the particles' own
            self.ink.seed(self.density_in, self.density)
        b.apply_emission(flags, self.density, self.density_in, self.emission_in)
        b.apply_emission(flags, self.heat, self.heat_in, self.emission_in)
        if self.diffusion:  # fuel and react are Y_F and Y_P: the source enters as mass, not by emission
            b.mixfrac_source(self.mixfrac, flags, self.phi_in, s.diffusion_hrrpua, self._emit_area)
            b.mixfrac_burn(self.mixfrac, flags, vel, self.fuel, self.react, self.heat, self.density,
                           self.expansion_div, scale / s.fps)
        elif self.fire:
            b.apply_emission(flags, self.fuel, self.fuel_in, self.emission_in)
            b.apply_emission(flags, self.react, self.react_in, self.emission_in)
            if self.flame_front:
                self._flame_front_step(dt, scale / s.fps)
            elif self.combustion:
                b.combust(self.fuel, self.density, self.heat, self.expansion_div, s.burning_rate,
                          s.flame_ignition, s.flame_max_temp, s.heat_release, s.flame_smoke,
                          s.cooling, s.cooling_radiative, s.expansion, dt,
                          scale / s.fps, s.flame_smoke_density)
                if self.spread_tmp is not None:
                    b.flame_spread(self.fuel, self.heat, self.spread_tmp, s.flame_ignition,
                                   s.flame_max_temp, s.flame_spread / self.dx, scale / s.fps)
            else:
                b.process_burn(self.fuel, self.density, self.react, self.heat, s.burning_rate,
                               s.flame_smoke, s.flame_ignition, s.flame_max_temp, dt)

        if s.dissolve:
            b.dissolve(flags, self.density, s.dissolve_speed, s.dissolve_log, scale)
            if not self.combustion:
                b.dissolve(flags, self.heat, s.dissolve_speed, s.dissolve_log, scale)

        if self.dim2:
            for g in (self.density, self.heat, self.fuel, self.react, vel):
                if g is not None:
                    b.mirror_slab(g)
        if self.vel_pre is None:
            self._advect_scalars(dt)
            b.advect_velocity(flags, vel, dt, strength=self._advect_strength()[1])
            self._after_advect()
            self._add_forces(t, dt, scale, forces)
            return self._project(True)
        # Advection-reflection: half step and forces, project, scalars through the
        # projected midpoint velocity, reflect, second half step, project again.
        b.advect_velocity(flags, vel, 0.5 * dt, strength=self._advect_strength()[1])
        if not self.domain_closed:  # outflow flags as the final solve sees them, else the MG levels rebuild
            b.reset_outflow(flags, self.density)
        if self.dim2:
            b.mirror_slab(vel)
        self._add_forces(t, dt, scale, forces)
        b.set_wall_bcs(flags, vel, self.obvel)
        b.copy(self.vel_pre, vel)
        it1, _ = self._project(False)
        self._advect_scalars(dt)
        b.reflect(vel, self.vel_pre)
        b.advect_velocity(flags, vel, 0.5 * dt, strength=self._advect_strength()[1], field=self.vel_pre)
        b.copy(vel, self.vel_pre)
        self._after_advect()
        it, pd = self._project(True)
        return it1 + it, pd

    VORTICITY_SMOOTH = 4   # 1-2-1 blurs of the curl

    def _advect_strength(self) -> tuple[float, float]:
        """MacCormack strength for (scalars, velocity); 1 = Mantaflow's. Tuned on a fast smoke burst
        at 128 against the same burst at 256 (CODE-GAS-059)."""
        s = self.s
        if not s.grain_fix or s.quality != "HIGH":
            return 1.0, 1.0
        steps = 0.1 * min(max((4.0 - s.cfl) / 3.0, 0.0), 1.0)
        vort = min(s.vorticity / 0.2, 1.0)
        return 1.0 - max(steps, 0.1 * vort), 1.0 - max(steps, 0.2 * vort)

    def _vorticity(self, scale: float) -> None:
        b, s, flags, vel = self.b, self.s, self.flags, self.vel
        smooth = self.VORTICITY_SMOOTH if s.grain_fix and s.quality == "HIGH" and s.vorticity else 0
        flames = self.fire and not self.diffusion
        if s.vorticity and (smooth or not flames):
            b.vorticity_confinement(flags, vel, s.vorticity * scale, smooth=smooth)
        if flames:
            # Flame vorticity: per-cell strength fuel * flame_vorticity * scale,
            # applied even when the domain vorticity is 0.
            b.vorticity_confinement(flags, vel, 0.0 if smooth else s.vorticity * scale, self.fuel,
                                    s.flame_vorticity * scale)

    def _advect_scalars(self, dt: float) -> None:
        b, flags, vel = self.b, self.flags, self.vel
        k = self._advect_strength()[0]
        if self.diffusion:  # species and density conservatively (heat follows Y_P); smoke as usual
            dt_s = dt / self.frame_length_unscaled / self.s.fps
            b.mixfrac_transport(self.mixfrac, flags, vel, self.fuel, self.react, self.heat, dt_s)
            b.advect(flags, vel, self.density, dt, strength=k)
            b.advect(flags, vel, self.soot, dt, strength=k)
            b.mixfrac_soot(self.mixfrac, flags, self.fuel, self.react, self.soot, dt_s)
            return
        if not self.ink:  # ink: the particles carry the density
            b.advect(flags, vel, self.density, dt, strength=k)
        b.advect(flags, vel, self.heat, dt, strength=k)
        if self.fire:
            b.advect(flags, vel, self.fuel, dt, strength=k)
            b.advect(flags, vel, self.react, dt, strength=k)
        if self.flame_front:
            b.advect(flags, vel, self.phi_flame, dt, strength=k)

    def _flame_front_step(self, dt: float, dt_seconds: float) -> None:
        """FLAME_FRONT in place of `combust`: burn the level-set fuel core, heat, smoke and
        fuel from the front, and the expansion source (research A6 variant C)."""
        s = self.s
        self.b.flame_front_step(
            self.flags, self.phi_in, self.phi_flame, self.heat, self.density, self.fuel, self.fuel_in,
            self.expansion_div, burn_cells=self.flame_speed_c * dt,
            expansion_rate=self.flame_jump * self.flame_speed_c, fuel_heat=self.fuel_heat,
            flame_max_temp=s.flame_max_temp, cooling=s.cooling, cooling_radiative=s.cooling_radiative,
            dt_seconds=dt_seconds, smoke_yield=s.flame_smoke_yield * s.flame_smoke,
            glow_cells=s.flame_glow_cells, source_gap=int(s.flame_source_gap))

    def _after_advect(self) -> None:
        b = self.b
        if not self.domain_closed:
            b.reset_outflow(self.flags, self.density)
        if self.dim2:
            b.mirror_slab(self.vel)
            if self.fire:
                b.mirror_slab(self.fuel)

    def _add_forces(self, t: float, dt: float, scale: float, forces: bool) -> None:
        b, s, flags, vel = self.b, self.s, self.flags, self.vel
        self._vorticity(scale)
        if s.turbulence:
            b.turbulence(flags, vel, self.density, s.turbulence * self.scale_acc * dt,
                         s.turbulence_size / self.dx, t / s.fps * s.turbulence_speed,
                         s.turbulence_octaves, s.turbulence_edge)
        if self.combustion and not self.diffusion:
            b.fire_forces(flags, vel, self.heat, s.disturbance * self.scale_acc * dt,
                          s.disturbance_size / self.dx, t / s.fps * s.disturbance_rate,
                          s.flame_ignition, s.shredding * scale / s.fps, s.flame_max_temp)
        g = self.gravity
        if self.ideal_gas:  # ideal-gas buoyancy g (rho_amb / rho - 1) in place of beta * heat
            b.density_lift(self.heat, self.lift, s.ambient_kelvin, s.flame_kelvin, s.flame_max_temp)
            b.add_buoyancy(flags, vel, self.lift, tuple(-gi * dt for gi in g))
        else:
            b.add_buoyancy(flags, vel, self.heat,
                           tuple(-gi * dt * self.buoy_heat for gi in g))
        b.add_buoyancy(flags, vel, self.density,
                       tuple(-gi * dt * self.buoy_dens for gi in g))
        if forces:
            b.add_force_field(flags, vel, self.forces, force_scale(self))
        if self.flame_front and self.flame_inject_c:
            # Fuel gas enters as a mass source (a velocity set in the emitter is undone by the projection).
            b.fuel_mass_source(flags, self.phi_in, self.expansion_div, self.flame_inject_c)
        if self.invel is not None:  # Mantaflow setInitialVelocity, after the forces, before the walls
            b.set_initial_velocity(flags, vel, self.invel)

    def _project(self, final: bool) -> tuple[int, int | None]:
        """Wall BCs and the pressure solve (guided only when `final`); the flame update
        after the final one. -> (CG iterations, PD iterations or None)."""
        b, s, flags, vel = self.b, self.s, self.flags, self.vel
        if final and self.ideal_gas and self.kelvin is not None:
            # Viscosity (CODE-GAS-029): rho u' - dt_s div(mu grad u') = rho u in grid units,
            # alpha = dt_s / dx^2 = vel_scale dt / dx (dt_s = vel_scale dt dx), dx in metres.
            b.gas_kelvin(self.heat, self.kelvin, s.ambient_kelvin, s.flame_kelvin, s.flame_max_temp)
            b.solve_diffusion(flags, vel, self.vel_scale * self.dt / self.dx, kelvin=self.kelvin)
        if final and self.ink and s.ink_viscosity > 0.0:  # the liquid's viscosity, alpha = nu dt / dx^2
            b.solve_diffusion(flags, vel, s.ink_viscosity * self._dt_seconds / self.dx ** 2)
        b.set_wall_bcs(flags, vel, self.obvel)
        if self.dim2:
            b.mirror_slab(vel)  # drops y face velocities the obstacle BCs may set
        pd = None
        if self.guiding and final:
            gst = self.guiding.solve(flags, vel, self.pressure, accuracy=s.cg_accuracy,
                                     zero_pressure_fixing=self.domain_closed,
                                     parallel_coarsening=s.quality == "HIGH")
            it, pd = gst.pressure_iterations, gst.iterations
        else:
            weights = None
            if self.ideal_gas:  # variable-density projection, w = 1 / rho_face
                b.density_face_weights(self.heat, self.face_weights, s.ambient_kelvin, s.flame_kelvin,
                                       s.flame_max_temp)
                weights = self.face_weights
            it = b.solve_pressure(flags, vel, self.pressure, accuracy=s.cg_accuracy,
                                  zero_pressure_fixing=self.domain_closed,
                                  divergence_grid=self.expansion_div,
                                  parallel_coarsening=s.quality == "HIGH",
                                  face_weights=weights).iterations
        if self.dim2:
            b.mirror_slab(vel)
        if final and self.combustion:
            b.update_flame_temperature(self.heat, self.flame, s.flame_ignition, s.flame_max_temp)
        elif final and self.fire:
            b.update_flame(self.react, self.flame)
        return it, pd


def update_forces(sol, t, density=None, fuel=None) -> bool:
    """Blender's update_effectors into `sol.forces` (allocated on first use); False when
    no field acts. t is the scene time of the substep. Called at the substep start, before the flags are rebuilt."""
    s = sol.s
    if not s.force_fields:
        return False
    if getattr(sol, "forces", None) is None:
        sol.forces = sol.b.vector_grid(sol.shape)
    # Liquid with walls_outside: the grid is larger than the box (box_shape cells) and starts at sol.min_corner.
    cell = tuple(n / m for n, m in zip(s.size, getattr(sol, "box_shape", sol.shape)))
    return sol.b.compute_forces(sol.flags, sol.vel, sol.forces, [f.at(t) for f in s.force_fields],
                                s.effector_weights, getattr(sol, "min_corner", s.min_corner), cell, s.render_fps or round(s.fps), mat3=np.reshape(s.domain_mat3, (3, 3)), density=density, fuel=fuel,
                                phi_obs=sol.phi_obs)


def force_scale(sol) -> float:
    """scaleSpeedFrames: forces are in blength/frame, the grid in cells/frameLength."""
    return sol.s.resolution_max / sol.domain_size / (sol.frame_length / sol.s.time_scale)


def _blender_str(x: float) -> float:
    """A float passed to Mantaflow's Python through `std::to_string` (6 decimals)."""
    return float(f"{float(np.float32(x)):.6f}")


class NoisePass:
    """Blender's wavelet turbulence (`smoke_step_noise`, smoke_script.h): a
    one-way pass after each solver frame that advects a high-res density
    (noise_upres x per axis) through the interpolated low-res velocity plus
    curl noise. The low-res simulation is not changed. Step order and quirks:
    reference/NOTES.md (v3)."""

    def __init__(self, sol: SmokeSolver):
        self.sol = sol
        b, s = sol.b, sol.s
        self.upres = up = int(s.noise_upres)
        if up < 1:
            raise ValueError(f"noise_upres must be >= 1, got {up}")
        self.octaves = int(np.log(up) / np.log(2.0) + 0.5) if up > 1 else 1
        lo = sol.shape
        self.shape = hi = tuple(n * up for n in lo)
        # Solver values as Mantaflow sees them: frameLength comes through
        # to_string, the noise solver's dx is 1 / max high-res size.
        self.frame_length = np.float32(_blender_str(sol.frame_length))
        self.frame_length_unscaled = float(self.frame_length) / s.time_scale
        self.gs_inv = float(np.float32(1.0 / max(hi)))
        self.pos_scale = tuple(float(np.float32(n) * np.float32(1.0 / s.noise_pos_scale))
                               for n in lo)
        self.seed_offset = _noise.seed_offset()
        self.tile = b.noise_tile(_noise.get_tile())

        # Low-res extras: velocity at the start of the last substep, emission
        # max-joined over the frame's substeps, UV grids and energy.
        self.vel_tmp = b.mac_grid(lo)
        self.emission = b.scalar_grid(lo)
        self.uv = (b.vector_grid(lo), b.vector_grid(lo))
        for uv in self.uv:
            b.reset_uv_grid(uv)
        self.energy = b.scalar_grid(lo)
        self.tmp_flags = b.flag_grid(lo)
        # High-res state (density, fuel, react) and per-frame grids.
        self.flags = b.flag_grid(hi)
        self.vel = b.mac_grid(hi)
        self.phi = b.scalar_grid(hi)
        self.tmp_in = b.scalar_grid(hi)
        self.emission_in = b.scalar_grid(hi)
        self.density = b.scalar_grid(hi)
        self.fuel = self.react = self.flame = None
        if sol.fire:
            self.fuel = b.scalar_grid(hi)
            self.react = b.scalar_grid(hi)
            self.flame = b.scalar_grid(hi)

    def substep_start(self) -> None:
        """Bookkeeping in each low-res substep, after the flows are rasterised
        (smoke_adaptive_step / smoke_step)."""
        sol, b = self.sol, self.sol.b
        if not sol.time_per_frame:
            b.fill(self.emission, 0.0)
        b.join(self.emission, sol.emission_in, keep_max=True)
        b.copy(self.vel_tmp, sol.vel)

    def step(self) -> None:
        """One noise frame, after the low-res frame finished (sol.frame is
        the frame just baked)."""
        sol, b, s = self.sol, self.sol.b, self.sol.s
        flags, up = self.flags, self.upres
        dt_low = float(np.float32(sol.dt))          # s.timestep: last substep
        dt = float(self.frame_length)               # sn.timestep
        # s.timeTotal after FluidSolver::step = (frame + 1) * frameLength.
        t_uv = float(np.float32((sol.frame + 1) * np.float64(self.frame_length)))
        # sn.timeTotal = timeTotal_s = Blender time at the last substep's start.
        t_noise = np.float32(_blender_str(sol.time_last_substep))
        noise_time = float(np.float32(np.float32(t_noise * np.float32(self.gs_inv))
                                      * np.float32(s.noise_time_anim)))

        # High-res flags and velocity.
        b.init_domain(flags, boundary_width=0, outflow=s.outflow)
        b.interpolate_grid(self.phi, sol.phi_in)
        b.set_inflow_flags(flags, self.phi)
        if sol.phi_obs is not None:
            b.interpolate_grid(self.phi, sol.phi_obs)
            b.set_obstacle_flags(flags, self.phi)
        b.interpolate_mac(self.vel, self.vel_tmp)

        # Emission (density scaled by upres, fuel/react not).
        b.interpolate_grid(self.emission_in, self.emission)
        b.interpolate_grid(self.tmp_in, sol.density_in)
        b.mult_const(self.tmp_in, float(up))
        b.apply_emission(flags, self.density, self.tmp_in, self.emission_in)
        if sol.fire:
            b.interpolate_grid(self.tmp_in, sol.fuel_in)
            b.apply_emission(flags, self.fuel, self.tmp_in, self.emission_in)
            b.interpolate_grid(self.tmp_in, sol.react_in)
            b.apply_emission(flags, self.react, self.tmp_in, self.emission_in)
            b.process_burn(self.fuel, self.density, self.react, None, s.burning_rate,
                           s.flame_smoke, s.flame_ignition, s.flame_max_temp, dt)

        # step_noise
        if s.dissolve:
            b.dissolve(flags, self.density, s.dissolve_speed, s.dissolve_log,
                       dt_low / self.frame_length_unscaled)
        weights = []
        for i, uv in enumerate(self.uv):
            b.advect(sol.flags, sol.vel, uv, dt_low)
            weights.append(b.update_uv_weight(uv, t_uv, dt_low, dt * 10.0, i, len(self.uv)))
        if not sol.domain_closed:
            b.reset_outflow(flags, self.density)
        b.compute_energy(sol.flags, sol.vel, self.energy)
        b.copy(self.tmp_flags, sol.flags)
        b.extrapolate_simple_flags(sol.flags, self.tmp_flags, 2, Flags.OBSTACLE, Flags.FLUID)
        b.extrapolate_simple_flags(self.tmp_flags, self.energy, 6, Flags.FLUID, Flags.OBSTACLE)
        b.compute_wavelet_coeffs(self.energy)
        strength, spos = 1.0 * s.noise_strength, 2.0
        for _ in range(self.octaves):
            for uv, w in zip(self.uv, weights):
                b.apply_noise_vec3(flags, self.vel, self.tile, self.energy, uv, strength * w,
                                   spos, self.gs_inv, self.seed_offset, noise_time,
                                   self.pos_scale)
            strength *= 0.06  # Kolmogorov factor
            spos *= 2.0
        for _ in range(up):
            if sol.fire:
                b.advect(flags, self.vel, self.fuel, dt)
                b.advect(flags, self.vel, self.react, dt)
            b.advect(flags, self.vel, self.density, dt)
        if sol.fire:
            b.update_flame(self.react, self.flame)

    def save_state(self) -> dict:
        b = self.sol.b
        st = {"uv0_noise": b.to_numpy(self.uv[0]), "uv1_noise": b.to_numpy(self.uv[1]),
              "density_noise": b.to_numpy(self.density)}
        if self.fuel is not None:
            st["fuel_noise"] = b.to_numpy(self.fuel)
            st["react_noise"] = b.to_numpy(self.react)
        return st

    def load_state(self, st) -> None:
        b = self.sol.b
        grids = {"uv0_noise": self.uv[0], "uv1_noise": self.uv[1], "density_noise": self.density}
        if self.fuel is not None:
            grids.update(fuel_noise=self.fuel, react_noise=self.react)
        for k, g in grids.items():
            if k not in st:
                raise ValueError(f"checkpoint has no {k} (baked without noise?)")
            want = self.sol.shape if k.startswith("uv") else self.shape
            if tuple(st[k].shape[:3]) != want:
                raise ValueError(f"checkpoint {k} shape {st[k].shape} != grid {want}")
            b.from_numpy(g, np.asarray(st[k], np.float32))
        if self.flame is not None:
            b.update_flame(self.react, self.flame)
