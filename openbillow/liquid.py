# SPDX-License-Identifier: GPL-3.0-or-later
"""The liquid solver: Blender's Mantaflow FLIP/APIC step order on top of a `Backend`.

Units, the frame loop and mesh handling are the smoke solver's (solver.py).
Substep: Blender's `update_flowsfluids` / `update_obstacles` (fluid.cc), then
`liquid_adaptive_step` + `liquid_step` (reference/blender/liquid_script.h).

Flows are meshes with behaviour GEOMETRY (initial liquid, sampled on every
substep of the first frame), INFLOW (every substep, optionally with an
initial velocity) or OUTFLOW (deletes liquid). Obstacles are static or move
by transform, as for smoke. Open domain sides delete liquid that reaches them.
Guiding: see guiding.py. Surface tension is not
ported because Blender's script passes no phi to solvePressure, so it has no
effect there either.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .backend import Backend, ParticleFlags
from .backend.base import Vec3
from . import estimate as _estimate
from .forcefields import EffectorWeights, ForceField
from .meshes import cube, uv_sphere
from .guiding import make_guiding
from .solver import (DT_DEFAULT, FrameStats, Units, _FrameStepper, GuideSettings, MeshGuide, MeshObstacle,
                     force_scale, rasterize_moving_obstacles, keyed, MeshObject, SimulationDiverged,
                     update_forces)

PHI_MAX = 9999.0


@dataclass
class LiquidFlow(MeshObject):
    """A liquid flow object (Blender flow type Liquid, source Mesh)."""
    behavior: str = "GEOMETRY"          # GEOMETRY (initial liquid), INFLOW or OUTFLOW
    surface_distance: float = 0.0       # cells (Blender's liquid default is 0)
    plane_init: bool = False            # Blender "Is Planar"
    use_initial_velocity: bool = False
    velocity_factor: float = 1.0        # Blender "Source" (times the object's velocity)
    velocity_normal: float = 0.0        # along the surface normal, cells per solver time as Blender
    velocity_coord: Vec3 = (0.0, 0.0, 0.0)  # Blender "Initial X/Y/Z", m/s
    emit_start: int = 0                 # INFLOW only, as MeshFlow (not in Blender: there
    emit_end: int = 0                   # one keyframes "Use Flow"); emit_end 0: always
    colour: Vec3 = (1.0, 1.0, 1.0)      # CODE-LIQ-030: linear RGB of its liquid (LiquidSettings.use_colour)


def BoxLiquid(center: Vec3, size: Vec3, center_end: Vec3 | None = None,
              frame_start: float = 1.0, frame_end: float = 60.0,
              interpolation: str = "BEZIER", samples_per_frame: int = 4, **flow) -> LiquidFlow:
    """Blender's default cube scaled to edge lengths `size` (metres) as a
    liquid flow, optionally keyframed (see solver.keyed)."""
    verts, tris = cube()
    m, frames = keyed(center, tuple(0.5 * a for a in size), center_end, frame_start,
                       frame_end, interpolation, samples_per_frame)
    return LiquidFlow(verts, tris, m, frames, **flow)


def SphereLiquid(center: Vec3, radius: float, center_end: Vec3 | None = None,
                 frame_start: float = 1.0, frame_end: float = 60.0,
                 interpolation: str = "BEZIER", samples_per_frame: int = 4, **flow) -> LiquidFlow:
    """Blender's default UV sphere as a liquid flow."""
    verts, tris = uv_sphere()
    m, frames = keyed(center, (radius,) * 3, center_end, frame_start, frame_end,
                       interpolation, samples_per_frame)
    return LiquidFlow(verts, tris, m, frames, **flow)


# Mesh generators that honour mesh_wall_contact (Andre: 2026-11-11 Final and High Quality, 2026-12-05 Union).
WALL_CONTACT_GENERATORS = ("IMPROVED", "ANISOTROPIC", "UNION")


@dataclass
class LiquidSettings(GuideSettings):
    """Blender liquid domain settings (DNA defaults unless noted)."""
    min_corner: Vec3 = (-1.0, -1.0, 0.0)  # world, metres
    size: Vec3 = (2.0, 2.0, 2.0)
    resolution_max: int = 64
    fps: float = 24.0
    render_fps: int = 0               # scene.render.fps (integer, vel_to_sec); 0 = round(fps)
    domain_mat3: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # domain object 3x3 (row-major), forces go through its inverse
    time_scale: float = 1.0
    cfl: float = 2.0
    timesteps_min: int = 1
    timesteps_max: int = 4
    gravity: Vec3 = (0.0, 0.0, -9.81)
    # Sides without border collision ("xXyYzZ", lower case = low side). Blender's
    # liquid domain default is a closed box.
    outflow: str = ""
    cg_accuracy: float = 1e-3
    # CLASSIC = Blender (p = 0 in EMPTY cells); HIGH = ghost-fluid free surface (sub-cell
    # surface position in the pressure solve, as Blender's guided liquid).
    quality: str = "CLASSIC"
    use_apic: bool = False            # Blender simulation method FLIP / APIC
    flip_ratio: float = 0.97
    # ST-FLIP prototype (Braun et al. 2026, plan/solver.md): particles jittered in time for
    # large steps (cfl 8-16). Off = Classic, unchanged. Not in the add-on yet.
    st_flip: bool = False
    st_jitter: float = 1.0            # gamma, jitter strength
    st_seed: int = 0
    st_narrow_band: bool = False      # False: particles fill the liquid (paper); True: our band
    st_cfl_local: float = 1.0         # cells per advection sub-step
    st_gravity_cfl: float = 1.0       # dt <= sqrt(this * dx / g): the ghost-fluid surface goes unstable past ~1
    st_birth_jitter: bool = True      # inflow particles born at a random time in the step (no slugs)
    particle_number: int = 2          # per axis and cell when sampling
    particle_min: int = 8
    particle_max: int = 16
    particle_radius: float = 1.0
    particle_band_width: float = 3.0
    particle_randomness: float = 0.1
    # CODE-LIQ-025: particle position correction, iterations per substep (0 = off,
    # Classic). Pushes particles apart from neighbours closer than relax_radius cells.
    particle_relax: int = 1
    particle_relax_radius: float = 0.5
    particle_relax_strength: float = 0.5
    delete_in_obstacle: bool = False
    # Fractions (Advanced panel): second-order obstacle boundaries. Face fractions from phiObs
    # weight the pressure solve, walls are 2 cells thick, and particles are kept
    # `fractions_distance` cells off the obstacles (not the walls).
    use_fractions: bool = False
    fractions_threshold: float = 0.05
    fractions_distance: float = 0.5
    # CODE-LIQ-039: cut cells next to liquid count as liquid, and walls move at their own speed. Off
    # (Blender): they are air, so a glass of water drains into its own walls.
    fractions_fix: bool = True
    # Improvement (on by default; off = Blender): give velOld the same outer-layer copy as vel
    # before the FLIP update, so floor particles stop gaining speed (NOTES, FLIP quirk).
    flip_wall_fix: bool = True
    # CODE-LIQ-038: the faces of a moving obstacle carry its full speed. Off (Blender): half of it,
    # so a wall moving into the liquid swallows half of what it should push (a lifted box of
    # water lost a quarter of it).
    obstacle_full_speed: bool = True
    # CODE-LIQ-038: regions with fewer particles than liquid needs (spray that landed) contract to full
    # density, and only regions of the right density get new particles. Off (Blender): they are filled
    # up where they are, which makes liquid from nothing (a 182 l pour ended at 565 l).
    settle_spray: bool = True
    # CODE-LIQ-023: viscosity (and diffusion) before gravity and force fields. Blender adds
    # gravity first; the no-slip viscous step then holds the wall layer back from -g dt, and
    # the pressure solve leaves that shear as a flow up the walls (honey at rest climbs).
    viscosity_first: bool = False
    # Improvement (on by default; off = Blender's pushOutofObs): exact swept collisions of the
    # particles with the obstacle meshes and the domain walls, `collision_margin`
    # cells off the surface, with the velocity into the obstacle removed.
    robust_collisions: bool = True
    collision_margin: float = 0.1
    # Improvement (off by default): keep the level-set volume at the initial liquid plus net
    # inflow, by a uniform target divergence in the pressure solve. `volume_correction_rate`
    # = fraction of the volume error removed per frame.
    volume_correction: bool = True
    volume_correction_rate: float = 0.5
    # CODE-LIQ-026: hold the volume of the meshed surface, not of phi = 0. phi is the union of
    # particle spheres (0.87 cells), which reaches past the surface the mesher builds by a
    # margin times the surface area; held at the target, it squeezed the water in a splash by
    # a third. True: the gap between the two, measured at each frame end, is subtracted.
    volume_correction_mesh: bool = True
    # CODE-LIQ-027: the wall cells sit outside the domain box, so the liquid fills the box. Off
    # (Blender): the one-cell wall layer (two with fractions) is inside the box, and liquid
    # placed against a closed side loses that layer (6 % of a dam column at 64^3). Closed sides
    # only; the grid is one wall layer larger there, same cell size.
    walls_outside: bool = True
    # CODE-LIQ-026: a flow's initial velocity also goes into the grid (setInitialVelocity), not
    # only into its new particles. Off (Blender): cells deeper than the combine band keep the
    # grid velocity, zero at the start, so a thrown block's core lags its shell by about a third.
    initial_velocity_grid: bool = True
    # CODE-LIQ-028: faces between an obstacle and an inflow with initial velocity carry that
    # velocity (a feed pipe). Off (Blender): a nozzle standing on an obstacle is a dead end to
    # the pressure solve, and a 4 m/s fountain jet left it at under 2 m/s.
    inflow_feed: bool = True
    # Viscosity panel: implicit solve before the pressure, `viscosity_value` (Strength) used as is.
    use_viscosity: bool = False
    viscosity_value: float = 0.05
    # CODE-SOL-024: `viscosity_value` is a kinematic viscosity in m^2/s, so a scene keeps its
    # look at any size. Off (Blender): Strength in domain units, and a bigger scene of the same
    # Strength is relatively thicker.
    real_units: bool = False
    # Quality HIGH only (Classic always uses Blender's solve): COUPLED converges, MANTAFLOW is
    # Blender's solve, whose result is set by its iteration cap (CODE-LIQ-014). Not in the add-on.
    viscosity_solver: str = "COUPLED"
    # Diffusion panel: implicit velocity diffusion before the viscosity. Blender's kinematic
    # viscosity is `viscosity_base * 10^-viscosity_exponent` m^2/s (divided by the domain
    # size squared for the grid).
    use_diffusion: bool = False
    viscosity_base: float = 1.0
    viscosity_exponent: int = 6
    # Surface tension in N/m with water's density (water 0.072), quality HIGH only: a
    # pressure jump at the ghost-fluid surface. Not Blender's slider, which does nothing
    # (its pressure solve gets no phi). Caps the substep at the capillary time step.
    surface_tension: float = 0.0
    output_particles: bool = False    # also write particles_####.ply per frame (2.7-6x the VDB; nothing loads them)
    # CODE-LIQ-030: liquid colour. Each particle carries its flow's colour (LiquidFlow.colour), so
    # flows of different colour swirl together; the VDB gets a `color` grid. Below the particles'
    # narrow band a grid (col_grid) carries it, advected like the velocity. colour_diffusion
    # (per second): how fast neighbouring colours blend; 0 keeps the swirls sharp.
    use_colour: bool = False
    colour_diffusion: float = 0.0
    # Surface written as the VDB `phi` (Blender's liquid mesh step, DNA defaults): "IMPROVED"
    # (Final: averaged particle level set, concavity fix, smoothing) or "UNION" (Fast), on a
    # grid `mesh_scale` times finer than the simulation. "ANISOTROPIC" (not in Blender):
    # ellipsoid particle kernels (Yu & Turk), flatter surfaces and thinner sheets; it runs
    # ANISO_EXTRA_SMOOTHING positive passes on top of mesh_smoothen_pos (keeps sheets whole).
    mesh_generator: str = "IMPROVED"
    mesh_scale: int = 2
    mesh_particle_radius: float = 2.0
    mesh_smoothen_pos: int = 1
    mesh_smoothen_neg: int = 1
    mesh_concave_upper: float = 3.5
    mesh_concave_lower: float = 0.4
    # Wall contact (CODE-LIQ-015, not in Blender; IMPROVED and ANISOTROPIC only): mirror
    # particles across obstacles and domain walls for the surface only, then clip it half a
    # mesh cell inside the wall, so the surface meets the glass instead of stopping short.
    # Off by default: bakes and presets from before it keep their look.
    mesh_wall_contact: bool = False
    # Final smoothing (CODE-LIQ-022, not in Blender): mean passes on the finished surface (the
    # particle level set joined with the simulation's phi), which the passes above cannot
    # reach: the join puts the simulation's grid-scale bumps back. Removes the ripples real
    # liquids lose to surface tension; the surface rises about one mesh cell at 30 passes.
    # 0 = off (older bakes and presets keep their look).
    mesh_smoothen_final: int = 0
    # Small-island removal (CODE-LIQ-036, not in Blender): once per frame, liquid pieces (6-connected
    # cells with phi < 0) smaller than this many simulation cells are deleted, particles and all, so a
    # satellite drop that pinches off a pour does not fall and land as a lone blob. 0 = off.
    min_island_cells: int = 0
    # Enclosed air fill (CODE-LIQ-035, not in Blender): air pockets in the mesh level set that are
    # closed in by liquid (and obstacles), no larger than this many simulation cells and reaching at
    # least 1.5 cells from every obstacle become liquid in the meshed surface, so a gap between
    # particles at a pour's impact does not show as a bubble for a frame or two. The simulation
    # keeps its phi; volume_correction_mesh measures the filled surface. 0 = off.
    max_air_void_cells: int = 0
    # Secondary particles (Blender's liquid_step_particles, once per frame). Mantaflow simulates
    # all three types when any is on; the use_* flags only choose what is written.
    use_spray_particles: bool = False
    use_foam_particles: bool = False
    use_bubble_particles: bool = False
    particle_scale: int = 1           # secondary-particle grid, times finer than the simulation
    sndparticle_tau_min_wc: float = 2.0
    sndparticle_tau_max_wc: float = 8.0
    sndparticle_tau_min_ta: float = 5.0
    sndparticle_tau_max_ta: float = 20.0
    sndparticle_tau_min_k: float = 1.0
    sndparticle_tau_max_k: float = 5.0
    sndparticle_k_wc: int = 200
    sndparticle_k_ta: int = 40
    sndparticle_k_b: float = 0.5
    sndparticle_k_d: float = 0.6
    sndparticle_max: int = 10_000_000  # alive spray+foam+bubble cap (24 B each per frame on disk); 0 = none
    sndparticle_l_min: float = 10.0
    sndparticle_l_max: float = 25.0
    sndparticle_potential_radius: int = 2
    sndparticle_update_radius: int = 2  # only used by Mantaflow's 'cubic' update, which Blender skips
    sndparticle_width: float = 0.01       # point width written to the USD (m), constant
    sndparticle_boundary: str = "DELETE"  # or "PUSHOUT"
    sndparticle_antitunneling: str = "OFF"  # OFF (Blender) | AUTO | FIXED (Mantaflow, steps below)
    sndparticle_antitunnel_steps: int = 4
    sndparticle_sampling: str = "SINGLE"  # SINGLE (Blender) | MULTIPLE (8 points per cell)
    # Stochastic rounding of the emitted count per cell (expected count independent of dt and
    # time_scale). False = Blender's truncation, which loses almost all particles at small dt.
    sndparticle_stochastic: bool = True
    # Guiding (Blender "Guides", as DomainSettings).
    flows: list[LiquidFlow] = field(default_factory=list)
    obstacles: list[MeshObstacle] = field(default_factory=list)
    guides: list[MeshGuide] = field(default_factory=list)
    # Force field objects (world space) and the domain's Effector Weights.
    force_fields: list[ForceField] = field(default_factory=list)
    effector_weights: EffectorWeights = field(default_factory=EffectorWeights)

    def validate(self) -> None:
        """Raise ValueError naming the first bad field."""
        from .validate import liquid
        liquid(self)

    def estimate_kwargs(self) -> dict:
        """Keyword extras for estimate.*; the fill comes from the initial GEOMETRY flows."""
        from . import estimate
        vol = sum(estimate.mesh_volume(f.verts, f.tris, f.matrix_at(1.0))
                  for f in self.flows if f.behavior == "GEOMETRY")
        fill = vol / (self.size[0] * self.size[1] * self.size[2])
        return {"has_obstacles": bool(self.obstacles),
                "moving_obstacles": any(o.animated for o in self.obstacles),
                "liquid": True, "apic": self.use_apic,
                "particles_per_cell": estimate.liquid_particles_per_cell(
                    fill, self.particle_number), "mesh_scale": self.mesh_scale,
                "secondary": bool(self.use_spray_particles or self.use_foam_particles
                                  or self.use_bubble_particles),
                "particle_scale": self.particle_scale, "viscosity": self.use_viscosity,
                "viscosity_coupled": (self.use_viscosity and self.quality == "HIGH"
                                      and self.viscosity_solver == "COUPLED"),
                "diffusion": self.use_diffusion, "fractions": self.use_fractions,
                "guiding": self.use_guide, "snd_multiple": self.sndparticle_sampling == "MULTIPLE",
                "aniso_mesh": self.mesh_generator == "ANISOTROPIC",
                "wall_contact": self.mesh_wall_contact and self.mesh_generator in WALL_CONTACT_GENERATORS,
                "air_voids": self.max_air_void_cells > 0,
                "initial_velocity": any(f.use_initial_velocity and f.behavior != "OUTFLOW" for f in self.flows),
                "flow_levelsets": self._flow_levelsets(), "colour": self.use_colour,
                "wall_pad": tuple(lo + hi for lo, hi in self.wall_pad())}

    def wall_pad(self) -> list:
        """(low, high) extra cells per axis: the wall layer outside the box on closed sides (walls_outside)."""
        wl = 2 if self.use_fractions else 1
        return [(wl * (self.walls_outside and c not in self.outflow),
                 wl * (self.walls_outside and c.upper() not in self.outflow)) for c in "xyz"]

    def _flow_levelsets(self) -> int:
        """Extra level-set grids _init_flows allocates: static inflow, static outflow, moving outflow."""
        ins = any(f.behavior == "INFLOW" and not (f.animated or f.use_initial_velocity or f.emit_end) for f in self.flows)
        outs = [f for f in self.flows if f.behavior not in ("GEOMETRY", "INFLOW")]
        return int(ins) + int(any(not f.animated for f in outs)) + int(any(f.animated for f in outs))


@dataclass
class LiquidFrameStats(FrameStats):
    particles: int = 0
    secondary: int = 0
    viscosity_iters: list[int] = field(default_factory=list)  # most CG iterations of the 3 components, per substep
    viscosity_residual: float = 0.0  # largest final sum of squared residuals in the frame
    viscosity_capped: bool = False   # a solve stopped at the iteration cap without converging


class LiquidSolver(_FrameStepper):
    NARROW_BAND = 3              # liquid_script.h narrowBandWidth
    # settle_spray (CODE-LIQ-038), tuned on still, tilting, dam break and pour scenes at 64-128:
    SETTLE_RATE = 1.0            # share of the missing liquid closed per frame
    SETTLE_START = 0.9           # contract below this particle density
    SETTLE_DEEP = 0.5            # cells this close to the bottom of the particle band count as full
    SEED_DENSITY = (0.85, 1.0)   # top up to particle_min only between these densities;
    SEED_CROWDED = 3             # above them only to this many
    WALL_GHOST_CELLS = 2.0       # mesh_wall_contact: mirror particles this close to a wall
    ANISO_EXTRA_SMOOTHING = 2    # user A/B 2026-11-03: 1 pass breaks the splash crown into flakes
    ANISO_MIN_HALF = 1.6         # CODE-LIQ-016: shortest half-axis of a sheet-like ellipsoid, mesh cells
    COMBINE_BAND = NARROW_BAND - 1

    def __init__(self, backend: Backend, settings: LiquidSettings, frame_start: int = 1):
        self.b = b = backend
        self.s = s = settings
        if s.mesh_generator not in ("IMPROVED", "UNION", "ANISOTROPIC"):
            raise ValueError(f"liquid: unknown mesh_generator {s.mesh_generator!r}")
        for f in s.flows:
            if f.behavior not in ("GEOMETRY", "INFLOW", "OUTFLOW"):
                raise ValueError(f"liquid: unknown flow behavior {f.behavior!r}")

        # Units (as SmokeSolver).
        # The secondary-particle counts int(... * dt) depend on the rounded frame length.
        u = Units.from_settings(s, round_frame_length=True)
        self.domain_size, self.dx, self.shape, self.frame_length = u.domain_size, u.dx, u.shape, u.frame_length
        # Wall layers outside the box on closed sides (walls_outside): pad (low, high) cells per axis.
        pad = s.wall_pad()
        self.box_shape = self.shape
        self.shape = tuple(n + lo + hi for n, (lo, hi) in zip(self.shape, pad))
        self.min_corner = tuple(m - lo * self.dx for m, (lo, _) in zip(s.min_corner, pad))
        sh = self.shape
        self.gravity, self.vel_scale = u.gravity, u.vel_scale
        self.dt_min, self.dt_max = u.dt_min, u.dt_max
        # sigma / rho (m^3/s^2) in cells^3 per solver time^2; the solve takes it times dt.
        self.surface_tension = 0.0
        if s.quality == "HIGH" and s.surface_tension > 0.0:
            self.surface_tension, cap = _estimate.capillary_limit(s.surface_tension, u.res_per_m, u.scale_acc)
            self.dt_max, self.dt_min = min(self.dt_max, cap), min(self.dt_min, cap)

        # Grids (liquid_alloc). phi starts as initFromFlags on a domain with
        # an empty interior: 0.5 everywhere.
        self.flags = b.flag_grid(sh)
        self.vel = b.mac_grid(sh)
        self.vel_old = b.mac_grid(sh)
        self.pressure = b.scalar_grid(sh)
        self.phi = b.scalar_grid(sh, 0.5)
        self.phi_parts = b.scalar_grid(sh)
        self.phi_in = b.scalar_grid(sh, PHI_MAX)
        self.phi_obs = b.scalar_grid(sh, PHI_MAX)
        self.vel_parts = b.mac_grid(sh)     # particle velocities, combined into the narrow band
        self.map_weights = b.vector_grid(sh)
        self.parts = b.particles(1 << 16, apic=s.use_apic, toff=s.st_flip, col=s.use_colour)
        # Colour of the flow nearest each cell (phi_in's owner), and a per-flow level set to find it.
        self.col_in = b.vector_grid(sh) if s.use_colour else None
        self.phi_flow = b.scalar_grid(sh, PHI_MAX) if s.use_colour else None
        self.col_s_in = None
        # Colour below the particle band: colour times weight, and the weight (1 where known), both
        # advected, so cells of unknown colour (0) weigh nothing instead of darkening their neighbours.
        self.col_grid = b.vector_grid(sh) if s.use_colour else None
        self.col_weight = b.scalar_grid(sh) if s.use_colour else None
        self._st_step = 0
        self.mesh_scale = max(1, int(s.mesh_scale))
        self.phi_mesh = self.phi_mesh_parts = None   # allocated by surface()

        self.world_to_cell = np.diag([1.0 / self.dx] * 3 + [1.0])
        self.world_to_cell[:3, 3] = -np.asarray(self.min_corner, float) / self.dx
        # Fractions: walls one cell thicker; the fractions follow phi_obs, so they are
        # recomputed only when it changes (moving obstacles) and after a resume.
        self.boundary_width = 1 if s.use_fractions else 0
        self.fractions = b.mac_grid(sh) if s.use_fractions else None
        self._fractions_stale = True
        self._init_flows()
        self._init_obstacles()
        self.domain_closed = s.outflow == ""
        self.using_outflow = self.phi_out is not None

        self.frame_start = frame_start
        self.frame = frame_start - 1
        self.dt = self.frame_length
        self.time_per_frame = 0.0
        self.lock_dt = False
        self.dens = self.settle_div = self.phi_adv = None
        self.volume_target = 0.0  # cells; initial liquid + inflow - outflow so far
        self.volume_bias = 0.0    # cells; phi volume - meshed volume at the last frame end
        self.islands_removed = (0, 0)  # (cells, components) at the last frame end (CODE-LIQ-036)
        self.voids_filled = (0, 0)  # (mesh voxels, components) in the last surface (CODE-LIQ-035)
        self._surface_frame = None  # _surface_key() phi_mesh was built for
        self.guiding = None
        if s.use_guide:
            self.guiding = make_guiding(b, sh, s, self.world_to_cell, self.frame_length, frame_start)
        self.snd = None
        if s.use_spray_particles or s.use_foam_particles or s.use_bubble_particles:
            self._init_secondary()

    def _init_secondary(self) -> None:
        """liquid_alloc_particles. phiTmp / velTmp hold phi and vel from the start of the
        frame (liquid_step). Without upres the sp grids are those grids themselves (Blender
        copies them; nothing in the step writes them)."""
        b, s, sh = self.b, self.s, self.shape
        if s.sndparticle_boundary not in ("DELETE", "PUSHOUT"):
            raise ValueError(f"liquid: unknown sndparticle_boundary {s.sndparticle_boundary!r}")
        if s.sndparticle_antitunneling not in ("OFF", "AUTO", "FIXED"):
            raise ValueError(f"liquid: unknown sndparticle_antitunneling {s.sndparticle_antitunneling!r}")
        if s.sndparticle_sampling not in ("SINGLE", "MULTIPLE"):
            raise ValueError(f"liquid: unknown sndparticle_sampling {s.sndparticle_sampling!r}")
        self.snd_scale = sc = max(1, int(s.particle_scale))
        self.phi_tmp, self.vel_tmp = b.scalar_grid(sh), b.mac_grid(sh)
        hi = tuple(n * sc for n in sh)
        if sc == 1:
            self.vel_sp, self.phi_sp, self.phi_obs_sp, self.phi_out_sp = (
                self.vel_tmp, self.phi_tmp, self.phi_obs, self.phi_out)
        else:
            self.vel_sp, self.phi_sp, self.phi_obs_sp = (b.mac_grid(hi), b.scalar_grid(hi, PHI_MAX),
                                                         b.scalar_grid(hi, PHI_MAX))
            self.phi_out_sp = b.scalar_grid(hi, PHI_MAX) if self.phi_out is not None else None
        self.flags_sp = b.flag_grid(hi)
        self.pot_ta, self.pot_wc, self.pot_ke, self.neighbor_ratio = (b.scalar_grid(hi)
                                                                      for _ in range(4))
        self.snd = b.particles(1 << 16, life=True)

    def _step_secondary(self) -> None:
        """Blender liquid_step_particles (bake_particles_process: timestep = frameLength)."""
        b, s, dt = self.b, self.s, self.frame_length
        if self.snd_scale > 1:
            b.interpolate_mac(self.vel_sp, self.vel_tmp)
            b.interpolate_grid(self.phi_obs_sp, self.phi_obs)
            b.interpolate_grid(self.phi_sp, self.phi_tmp)
            if self.phi_out is not None:
                b.interpolate_grid(self.phi_out_sp, self.phi_out)
        flags, vel, nr = self.flags_sp, self.vel_sp, self.neighbor_ratio
        b.update_flags_obs(flags, self.phi_obs_sp, None, self.phi_out_sp, boundary_width=0)
        b.update_flags_from_levelset(flags, self.phi_sp)
        b.secondary_potentials(flags, vel, self.phi_sp, self.pot_ta, self.pot_wc, self.pot_ke, nr,
                               s.sndparticle_potential_radius,
                               (s.sndparticle_tau_min_ta, s.sndparticle_tau_max_ta),
                               (s.sndparticle_tau_min_wc, s.sndparticle_tau_max_wc),
                               (s.sndparticle_tau_min_k, s.sndparticle_tau_max_k), self.dx)
        b.sample_secondary_particles(self.snd, flags, vel, self.pot_ta, self.pot_wc, self.pot_ke, nr,
                                     s.sndparticle_k_ta, s.sndparticle_k_wc, s.sndparticle_l_min,
                                     s.sndparticle_l_max, dt, sampling=s.sndparticle_sampling,
                                     stochastic=s.sndparticle_stochastic, seed=self.frame * 104729 + 17)
        b.update_secondary_particles(self.snd, flags, vel, nr, self.gravity, s.sndparticle_k_b,
                                     s.sndparticle_k_d, dt, antitunneling=s.sndparticle_antitunneling,
                                     antitunnel_steps=s.sndparticle_antitunnel_steps,
                                     foam_realistic=(s.quality == "HIGH"), seed=self.frame * 7919 + 1)
        if s.sndparticle_boundary == "PUSHOUT":
            b.push_out_of_obstacles(self.snd, self.phi_obs_sp, shift=1.0)
        b.delete_particles_in_obstacle(self.snd, flags)
        if s.sndparticle_max > 0:  # disk budget: drop those nearest the end of their life
            b.cap_particles(self.snd, s.sndparticle_max)

    @property
    def _st_full(self) -> bool:
        """ST-FLIP with particles through the whole liquid (no narrow band)."""
        return self.s.st_flip and not self.s.st_narrow_band

    @property
    def _vel_extrap(self) -> int:
        """Layers of velocity outside the liquid. Mantaflow's 4 covers its CFL <= 4; an
        ST-FLIP particle moves up to 2 * cfl cells per step (dt_act <= 2 dt)."""
        return max(4, math.ceil(2.0 * self.s.cfl) + 2) if self.s.st_flip else 4

    @property
    def _combine_band(self) -> float:
        return 1e9 if self._st_full else float(self.COMBINE_BAND)

    @property
    def _particle_band(self) -> float:
        return -1.0 if self._st_full else self.s.particle_band_width

    def _seeding_geometry(self) -> bool:
        """GEOMETRY flows are sampled in the first frame (Blender). With initial_velocity_grid
        only in its first substep: once the first frame has several substeps, re-sampling the
        start shape in each one refilled a thrown block behind itself (+43 % at -4 m/s)."""
        if self.frame >= self.frame_start:
            return False
        return self.time_per_frame == 0.0 or not self.s.initial_velocity_grid

    def _seed_speed(self) -> float:
        """CODE-LIQ-026 (initial_velocity_grid): the fastest initial velocity (grid units) of the
        flows seeded this substep, so the step that brings a thrown block in obeys the CFL too.
        Without it the first frame ran as one step (the grid was still at rest) that moved the
        block 6.7 cells at -4 m/s, past the 4-cell velocity extrapolation, and the backtrace left
        the block's top at zero velocity."""
        if self.invel is None or not self.s.initial_velocity_grid:
            return 0.0
        t = self.frame + self.time_per_frame / self.frame_length  # about the scene time
        first = self._seeding_geometry()
        v = 0.0
        for f, _ in (self._geometry if first else []) + self._inflows:
            if not f.use_initial_velocity:
                continue
            if f.behavior == "INFLOW" and f.emit_end and not (f.emit_start - 1 < t <= f.emit_end + 1):
                continue
            c = f.vec("velocity_coord", t)
            # velocity_normal is in grid units already (Blender), velocity_coord in m/s
            v = max(v, math.sqrt(sum(x * x for x in c)) * self.vel_scale + abs(f.value("velocity_normal", t)))
        return v

    def _adapt_timestep(self, max_vel: float) -> None:
        """ST-FLIP: the rest of the frame in equal steps at the target CFL (paper Algorithm 1,
        lines 6-7), so dt changes gradually. Classic: Mantaflow's rule."""
        max_vel = max(max_vel, self._seed_speed())
        if not self.s.st_flip:
            return super()._adapt_timestep(max_vel)
        if not math.isfinite(max_vel):
            raise SimulationDiverged(self.frame + 1)
        rest = self.frame_length - self.time_per_frame
        dt = self.s.cfl / (max_vel + 1e-05)
        g = math.sqrt(sum(c * c for c in self.gravity))
        if g > 0.0 and self.s.st_gravity_cfl > 0.0:  # a surface error kicks back ~ g dt^2 / dx
            dt = min(dt, math.sqrt(self.s.st_gravity_cfl / g))
        dt = max(min(dt, self.dt_max), self.dt_min)
        self.dt = rest / max(1, math.ceil(rest / dt - 1e-6))

    def _mesh(self, o: MeshObject):
        m = self.b.create_mesh(o.verts, o.tris)
        if not o.animated:
            self.b.set_mesh_transform(m, self.world_to_cell @ o.matrix_at(1.0))
        return m

    def _init_flows(self) -> None:
        """Blender keeps static INFLOW (without initial velocity) and static
        OUTFLOW objects in phiSIn / phiOutSIn from the first frame on; here they
        are rasterised once. Everything else is re-rasterised per substep."""
        b, sh = self.b, self.shape
        self._geometry, self._inflows, self._outflows = [], [], []
        self.phi_s_in = self.phi_out = self.phi_out_static = self.invel = None
        static_in = []
        for f in self.s.flows:
            m = self._mesh(f)
            if f.behavior == "GEOMETRY":
                self._geometry.append((f, m))
            elif f.behavior == "INFLOW" and (f.animated or f.use_initial_velocity or f.emit_end):
                self._inflows.append((f, m))
            elif f.behavior == "INFLOW":
                static_in.append((f, m))
            elif f.animated:
                self._outflows.append((f, m))
            else:
                if self.phi_out_static is None:
                    self.phi_out_static = b.scalar_grid(sh, PHI_MAX)
                b.rasterize_mesh_liquid_flow(m, self.phi_out_static, f.surface_distance,
                                             f.plane_init)
        if static_in:
            self.phi_s_in = b.scalar_grid(sh, PHI_MAX)
            if self.s.use_colour:
                self.col_s_in = b.vector_grid(sh)
            for f, m in static_in:
                self._rasterize_into(self.phi_s_in, self.col_s_in, f, m)
        if self._outflows:
            self.phi_out = b.scalar_grid(sh, PHI_MAX)
        elif self.phi_out_static is not None:
            self.phi_out = self.phi_out_static
        if any(f.use_initial_velocity and f.behavior != "OUTFLOW" for f in self.s.flows):
            self.invel = b.vector_grid(sh)

    def _init_obstacles(self) -> None:
        """Blender's phiObsSIn (static) / phiObsIn (moving) and the obstacle
        part of liquid_adaptive_step. Without moving obstacles the result
        (phi_obs with the walls, phi_obs_in) is the same every substep, so it
        is built once here and init_domain later leaves phi_obs alone."""
        b, sh = self.b, self.shape
        static = [o for o in self.s.obstacles if not o.animated]
        self._moving = [(o, b.create_mesh(o.verts, o.tris)) for o in self.s.obstacles if o.animated]
        static_meshes = [self._mesh(o) for o in static]
        self._collision_meshes = static_meshes + [m for _, m in self._moving]
        for o, m in list(zip(static, static_meshes)) + self._moving:
            m.two_sided = m.two_sided or o.plane_init   # "Is Planar": a surface, no inside
        self.phi_obs_in = self.phi_obs_static = self.obvel = None
        if static:
            self.phi_obs_static = b.scalar_grid(sh, PHI_MAX)
            for o, m in zip(static, static_meshes):
                b.rasterize_mesh_obstacle(m, self.phi_obs_static, o.surface_thickness, o.plane_init)
            if self.s.robust_collisions:
                b.thin_obstacles(static_meshes, self.phi_obs_static)
        if self._moving:
            self.phi_obs_in = b.scalar_grid(sh, PHI_MAX)
            self.obvel_c = b.vector_grid(sh)
            self.num_obs = b.scalar_grid(sh)
            self.obvel = b.mac_grid(sh)
            return
        b.init_domain(self.flags, boundary_width=self.boundary_width, outflow=self.s.outflow,
                      phi_walls=self.phi_obs)
        if static:
            self.phi_obs_in = self.phi_obs_static
            self._obstacle_levelsets()
            b.release_scratch("flood", "thin_src")  # not needed again: no moving obstacles

    def _obstacle_levelsets(self) -> None:
        """liquid_adaptive_step, after the static join: close and extend
        phiObsIn, join it into phiObs (walls), close and extend that."""
        b = self.b
        for g in (self.phi_obs_in, self.phi_obs):
            if g is self.phi_obs:
                b.join(self.phi_obs, self.phi_obs_in)
            b.flood_fill(g, boundary_width=2 if g is self.phi_obs and self.s.use_fractions else 1)
            b.extrapolate_ls_simple(g, distance=6, inside=True)
            b.extrapolate_ls_simple(g, distance=3)

    @property
    def mesh_wall_layers(self) -> int:
        """Outer layers of the mesh level set set to 0.5 (Blender's phi_sm.setBound)."""
        return 2 * self.mesh_scale - 1 if self.s.use_fractions else self.mesh_scale

    def _add_forces(self, flags, vel, dt, forces) -> None:
        self.b.add_gravity(flags, vel, tuple(g * dt for g in self.gravity))
        if forces:
            self.b.add_force_field(flags, vel, self.forces, force_scale(self))

    def _wall_bcs(self) -> None:
        if self.fractions is not None:  # Blender passes no obvel with fractions
            self.b.set_wall_bcs(self.flags, self.vel, self.obvel if self.s.fractions_fix else None, self.fractions, self.phi_obs)
        else:
            self.b.set_wall_bcs(self.flags, self.vel, self.obvel)
        if self.invel is not None and self.s.inflow_feed:
            self.b.set_inflow_feed(self.flags, self.vel, self.invel)

    @property
    def num_particles(self) -> int:
        return self.b.particle_count(self.parts)

    def guide_velocity(self) -> np.ndarray:
        """MAC velocity for child domains (guide source DOMAIN), half float.
        Blender's liquid data cache does not clip it, so the whole grid."""
        return self.b.to_numpy(self.vel).astype(np.float16)

    def particles_world(self) -> tuple[np.ndarray, np.ndarray]:
        """Live particles as (pos in world metres, vel in m/s), float32 (n, 3)."""
        parts = self.parts
        if self.s.st_flip:
            parts = self.b.unjitter_particles(parts, self.flags, self.vel)
        pos, vel, flag = self.b.get_particles(parts)
        live = (flag & ParticleFlags.DELETE) == 0
        p = pos[live] * np.float32(self.dx) + np.asarray(self.min_corner, np.float32)
        return p.astype(np.float32), (vel[live] / np.float32(self.vel_scale)).astype(np.float32)

    def particle_colours(self) -> np.ndarray | None:
        """Colours (n, 3) of the live particles, in the order of particles_world, or None."""
        if not self.s.use_colour:
            return None
        _, _, flag = self.b.get_particles(self.parts)
        return self.b.get_particle_colour(self.parts)[(flag & ParticleFlags.DELETE) == 0]

    COLOUR_DILATE = 3  # cells the output colour reaches past the liquid: the mesh surface lies within
    COLOUR_DILATE_STEP = 2  # per substep, so the grid's advection near the surface draws on colour

    def colour_grid(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(colour (nx, ny, nz, 3) linear RGB, known mask (nx, ny, nz) bool) on the simulation
        grid, or None without colour (CODE-LIQ-030)."""
        if not self.s.use_colour:
            return None
        col, mask, _ = self.b.particle_colour_grid(self.parts, self.shape, self.COLOUR_DILATE,
                                                   (self.col_grid, self.col_weight), self.phi)
        return self.b.to_numpy(col), self.b.to_numpy(mask) > 0.0

    def secondary_world(self) -> dict:
        """Live secondary particles by type name ('spray', 'foam', 'bubble') as (pos in world
        metres, vel in m/s) float32 (n, 3); only the types switched on in the settings."""
        pos, vel, flag = self.b.get_particles(self.snd)
        live = (flag & ParticleFlags.DELETE) == 0
        # positions are in cells of the particle grid, `snd_scale` times finer than the simulation
        sc = np.float32(self.dx / self.snd_scale)
        lo = np.asarray(self.min_corner, np.float32)
        out = {}
        for name, bit, on in (("spray", ParticleFlags.SPRAY, self.s.use_spray_particles),
                              ("foam", ParticleFlags.FOAM, self.s.use_foam_particles),
                              ("bubble", ParticleFlags.BUBBLE, self.s.use_bubble_particles)):
            if on:
                m = live & ((flag & bit) != 0)
                out[name] = ((pos[m] * sc + lo).astype(np.float32),
                             (vel[m] / np.float32(self.vel_scale)).astype(np.float32))
        return out

    def surface(self) -> np.ndarray:
        """The level set to mesh as a NumPy array (see _surface_grid), built once per frame."""
        if self._surface_frame != self._surface_key():
            self._surface_grid()
        return self.b.to_numpy(self.phi_mesh)

    def _surface_key(self) -> tuple:
        s = self.s
        return (self.frame, s.mesh_generator, s.mesh_scale, s.mesh_particle_radius, s.mesh_smoothen_pos,
                s.mesh_smoothen_neg, s.mesh_concave_lower, s.mesh_concave_upper, s.mesh_wall_contact,
                s.mesh_smoothen_final, s.max_air_void_cells)

    def _surface_grid(self):
        """The level set to mesh (cells of the mesh grid, `mesh_scale` times finer): Blender's
        liquid_step_mesh. phi resampled (values stay in simulation cells, as Blender), + 1,
        joined with the particle level set, extrapolated, outer layer Neumann; the writer sets
        the 0.5 wall layers."""
        b, s, sc = self.b, self.s, self.mesh_scale
        if self.phi_mesh is None:
            hi = tuple(n * sc for n in self.shape)
            self.phi_mesh, self.phi_mesh_parts = b.scalar_grid(hi), b.scalar_grid(hi)
        phi, pp = self.phi_mesh, self.phi_mesh_parts
        if sc == 1:
            b.copy(phi, self.phi)
        else:
            b.interpolate_grid(phi, self.phi)
        wall = s.mesh_wall_contact and s.mesh_generator in WALL_CONTACT_GENERATORS
        parts = self.parts
        if s.st_flip:  # output only: every particle moved to the frame time
            parts = b.unjitter_particles(parts, self.flags, self.vel)
        if wall:  # kernel reach in simulation cells, as the level-set radius
            reach = 0.5 * math.sqrt(3.0) * (s.mesh_particle_radius + 0.01) / sc
            parts = b.mirror_particles(self.parts, self.phi_obs, self.WALL_GHOST_CELLS, reach)
        if s.mesh_generator == "ANISOTROPIC":
            b.anisotropic_particle_levelset(parts, pp, self.shape, s.mesh_particle_radius,
                                            s.mesh_smoothen_pos + self.ANISO_EXTRA_SMOOTHING,
                                            s.mesh_smoothen_neg,
                                            scale=float(sc), min_half=self.ANISO_MIN_HALF)
        elif s.mesh_generator == "IMPROVED":
            index = b.grid_particle_index(parts, phi.shape, scale=float(sc))
            b.improved_particle_levelset(parts, index, pp, s.mesh_particle_radius,
                                         s.mesh_smoothen_pos, s.mesh_smoothen_neg,
                                         s.mesh_concave_lower, s.mesh_concave_upper,
                                         scale=float(sc))
        else:
            parts = parts if (s.st_flip or wall) else self.parts  # wall: the mirrored set
            index = b.grid_particle_index(parts, phi.shape, scale=float(sc))
            b.union_particle_levelset(parts, index, pp, s.mesh_particle_radius,
                                      scale=float(sc))
        b.add_const(phi, 1.0)
        b.join(phi, pp)
        if s.mesh_smoothen_final > 0:
            b.smooth_levelset(phi, s.mesh_smoothen_final, s.mesh_smoothen_final)
        b.extrapolate_ls_simple(phi, distance=self.NARROW_BAND + 2, inside=True)
        b.extrapolate_ls_simple(phi, distance=3)
        if wall:
            b.clip_to_obstacle(phi, self.phi_obs, 0.5 / sc)
        if s.max_air_void_cells > 0:  # CODE-LIQ-035, after the wall clip
            self.voids_filled = b.fill_enclosed_air(phi, self.phi_obs, self.mesh_wall_layers,
                                                    (1 + self.boundary_width) * sc,
                                                    s.max_air_void_cells * sc ** 3, pp)
        b.set_bound_neumann(phi, 0)
        self._surface_frame = self._surface_key()
        return phi

    # ---- time stepping (as SmokeSolver) ------------------------------------


    def _volume(self, phi, scale=1) -> float:
        """Liquid in phi, in cells; with fractions_fix the cut cells count for their open part."""
        return self.b.levelset_volume(phi, self.flags, 1 + self.boundary_width, scale,
                                      phi_obs=self.phi_obs if self.fractions is not None and self.s.fractions_fix
                                      else None)

    def _before_frame(self) -> None:
        self._visc_stats = []

    def _after_frame(self, t0, dts, iters, pd_iters) -> LiquidFrameStats:
        # With the particles: NaN velocities delete them, leaving a finite but empty phi.
        self._check_finite(self.phi, self.b.particle_sum(self.parts))
        if self.s.min_island_cells > 0:  # CODE-LIQ-036: before the output and the secondary particles
            self.islands_removed = self.b.remove_small_islands(self.phi, self.flags, self.parts,
                                                               self.s.min_island_cells)
        self.frame += 1
        if self.snd is not None:
            self._step_secondary()
        if self.s.volume_correction and self.s.volume_correction_mesh:
            self.volume_bias = (self._volume(self.phi)
                                - self._volume(self._surface_grid(), self.mesh_scale))
        self.b.synchronize()
        return LiquidFrameStats(self.frame, len(dts), dts, iters, time.perf_counter() - t0,
                                guide_iters=pd_iters, particles=self.b.particle_count(self.parts),
                                secondary=self.b.particle_count(self.snd) if self.snd is not None else 0,
                                viscosity_iters=[v.iterations for v in self._visc_stats],
                                viscosity_residual=max((v.residual for v in self._visc_stats), default=0.0),
                                viscosity_capped=any(v.capped for v in self._visc_stats))

    # ---- checkpoints -------------------------------------------------------

    def save_state(self) -> dict:
        """Grids, particles and time state. A bake resumed from this state
        is bit-identical to an unbroken one on the same device."""
        b = self.b
        pos, vel, flag = b.get_particles(self.parts)
        st = {"vel": b.to_numpy(self.vel), "phi": b.to_numpy(self.phi), "ppos": pos,
              "pvel": vel, "pflag": flag, "frame": self.frame, "dt": self.dt,
              "time_per_frame": self.time_per_frame, "lock_dt": self.lock_dt,
              "volume_target": self.volume_target, "volume_bias": self.volume_bias}
        aff = b.get_particle_affine(self.parts)
        if aff is not None:
            st["paffine"] = aff
        if self.s.st_flip:
            st["ptoff"], st["st_step"] = b.get_particle_toff(self.parts), self._st_step
        if self.s.use_colour:
            st["pcol"], st["col_grid"] = b.get_particle_colour(self.parts), b.to_numpy(self.col_grid)
            st["col_weight"] = b.to_numpy(self.col_weight)
        if self.snd is not None:
            st["snd_pos"], st["snd_vel"], st["snd_flag"] = b.get_particles(self.snd)
            st["snd_life"] = b.get_particle_life(self.snd)
        return st

    def load_state(self, st) -> None:
        b = self.b
        for k in ("vel", "phi"):
            if tuple(st[k].shape[:3]) != self.shape:
                raise ValueError(f"checkpoint {k} shape {st[k].shape} != grid {self.shape}")
            b.from_numpy(getattr(self, k), np.asarray(st[k], np.float32))
        n = len(st["ppos"])
        if n > b.particle_capacity(self.parts):
            self.parts = b.particles(int(n * 1.5), apic=self.s.use_apic, toff=self.s.st_flip,
                                     col=self.s.use_colour)
        b.set_particles(self.parts, st["ppos"], st["pvel"], st["pflag"], st.get("paffine"),
                        toff=st.get("ptoff"), col=st.get("pcol"))
        self._st_step = int(st.get("st_step", 0))
        if self.col_grid is not None and "col_grid" in st:
            b.from_numpy(self.col_grid, np.asarray(st["col_grid"], np.float32))
            b.from_numpy(self.col_weight, np.asarray(st["col_weight"], np.float32))
        if self.snd is not None and "snd_pos" in st:
            n = len(st["snd_pos"])
            if n > b.particle_capacity(self.snd):
                self.snd = b.particles(int(n * 1.5), life=True)
            b.set_particles(self.snd, st["snd_pos"], st["snd_vel"], st["snd_flag"],
                            life=st["snd_life"])
        self.frame = int(st["frame"])
        self.dt = float(st["dt"])
        self.time_per_frame = float(st["time_per_frame"])
        self.lock_dt = bool(st["lock_dt"])
        self.volume_target = float(st.get("volume_target", 0.0))
        self.volume_bias = float(st.get("volume_bias", 0.0))
        self._surface_frame = None
        # Previous positions of moving meshes at the end of the saved frame,
        # so their velocities continue as in an unbroken bake (see SmokeSolver).
        if self.frame >= self.frame_start:
            for o, m in self._moving + self._inflows + self._outflows:
                if o.animated:
                    b.set_mesh_transform(m, self.world_to_cell @ o.matrix_at(float(self.frame)))
            if self.guiding:
                self.guiding.prime(self.frame)

    # ---- one substep -------------------------------------------------------

    def _rasterize_flows(self, t: float, dt: float) -> None:
        """Blender `update_flowsfluids` for liquid flows at scene time t:
        phi_in (reset every substep), invel, and the moving outflows' phiOut."""
        b = self.b
        b.fill(self.phi_in, PHI_MAX)
        if self.invel is not None:
            b.fill(self.invel, (0.0, 0.0, 0.0))
        first = self._seeding_geometry()
        for f, m in (self._geometry if first else []) + self._inflows:
            if f.behavior == "INFLOW" and f.emit_end and not (f.emit_start - 1 < t <= f.emit_end):
                continue
            if f.animated:
                b.set_mesh_transform(m, self.world_to_cell @ f.matrix_at(t), dt)
            iv = self.invel if f.use_initial_velocity else None
            self._rasterize_into(self.phi_in, self.col_in, f, m, iv, f.value("velocity_normal", t),
                                 f.value("velocity_factor", t),
                                 tuple(v * self.vel_scale for v in f.vec("velocity_coord", t)))
        if self._outflows:
            if self.phi_out_static is not None:
                b.copy(self.phi_out, self.phi_out_static)
            else:
                b.fill(self.phi_out, PHI_MAX)
            for f, m in self._outflows:
                b.set_mesh_transform(m, self.world_to_cell @ f.matrix_at(t), dt)
                b.rasterize_mesh_liquid_flow(m, self.phi_out, f.surface_distance, f.plane_init)

    def _rasterize_into(self, phi, col, f, m, *vel) -> None:
        """Rasterise flow f (mesh m) into phi; with colour, through phi_flow so the cells it
        is nearest to take its colour in col (CODE-LIQ-030)."""
        b = self.b
        if col is None:
            b.rasterize_mesh_liquid_flow(m, phi, f.surface_distance, f.plane_init, *vel)
            return
        b.fill(self.phi_flow, PHI_MAX)
        b.rasterize_mesh_liquid_flow(m, self.phi_flow, f.surface_distance, f.plane_init, *vel)
        b.take_flow_colour(self.phi_flow, phi, col, f.colour)
        b.join(phi, self.phi_flow)

    def _rasterize_moving_obstacles(self, t: float, dt: float) -> None:
        """Blender `update_obstacles` + the obstacle block of liquid_adaptive_step:
        phiObsIn and obvel from the moving obstacles, then the static join and
        the level-set clean-up."""
        b = self.b
        rasterize_moving_obstacles(self, self.phi_obs_in, PHI_MAX, t, dt)
        if self.s.robust_collisions:
            b.thin_obstacles([m for _, m in self._moving], self.phi_obs_in,
                             self.obvel_c, self.num_obs)
        b.obstacle_velocity(self.phi_obs_in, self.obvel_c, self.num_obs, self.obvel,
                            full_speed=self.s.obstacle_full_speed)
        if self.phi_obs_static is not None:
            b.join(self.phi_obs_in, self.phi_obs_static)
        self._obstacle_levelsets()

    def _collide(self, pos_old) -> None:
        self.b.collide_particles(self.parts, pos_old, self._collision_meshes, self.shape,
                                 self.s.collision_margin,
                                 closed="".join(c for c in "xXyYzZ" if c not in self.s.outflow),
                                 wall=1.0 + self.boundary_width)

    def _substep(self, dt: float) -> tuple[int, int | None]:
        """-> (CG iterations, PD iterations or None without guiding)."""
        b, s, flags, vel, parts, phi = self.b, self.s, self.flags, self.vel, self.parts, self.phi

        t = self._flow_time(dt)
        forces = update_forces(self, t)  # moving obstacles: last substep's phi_obs
        self._rasterize_flows(t, dt)

        # liquid_adaptive_step. initDomain also resets phiObs to the walls
        # (only needed when obstacles move; see _init_obstacles).
        b.init_domain(flags, boundary_width=self.boundary_width, outflow=s.outflow,
                      phi_walls=self.phi_obs if self._moving else None)
        if self._moving:
            self._rasterize_moving_obstacles(t, dt)
        if self.phi_s_in is not None:
            if self.col_in is not None:
                b.take_flow_colour(self.phi_s_in, self.phi_in, self.col_in, self.col_s_in)
            b.join(self.phi_in, self.phi_s_in)
        b.extrapolate_ls_simple(self.phi_in, distance=6, inside=True)
        b.extrapolate_ls_simple(self.phi_in, distance=3)
        # Volume correction target: the first frame's fill (measured across the join), then
        # the flux leaving the inflows (below), minus what the outflow removes.
        vc = s.volume_correction
        first = vc and self.frame < self.frame_start
        inflow = vc and bool(self._inflows or self.phi_s_in is not None)
        if first:
            self.volume_target -= self._volume(phi)
        b.join(phi, self.phi_in)
        if first:
            self.volume_target += self._volume(phi)
        fr = self.fractions
        if fr is not None and (self._moving or self._fractions_stale):
            b.update_fractions(flags, self.phi_obs, fr, boundary_width=1,
                               threshold=s.fractions_threshold)
            self._fractions_stale = False
        b.update_flags_obs(flags, self.phi_obs, self.phi_in, self.phi_out, fractions=fr)
        if self.phi_obs_in is not None:
            b.subtract_levelset(phi, self.phi_obs_in)
        if self.invel is not None:
            b.extrapolate_vec3_simple(self.invel, self.phi_in, distance=6, inside=True)
        b.sample_levelset_with_particles(self.phi_in, flags, parts, s.particle_number,
                                         s.particle_randomness, vel_source=self.invel,
                                         colour_source=self.col_in)
        b.update_flags_from_levelset(flags, phi)
        if fr is not None and s.fractions_fix:
            b.fill_cut_cells(flags, fr, self.phi_obs)
        if self.invel is not None and s.initial_velocity_grid:
            b.set_initial_velocity(flags, vel, self.invel)
        if inflow:
            self.volume_target += b.source_outflux(flags, self.phi_in, vel, self.invel) * dt

        # liquid_step
        if s.robust_collisions:
            old = b.copy_particle_positions(parts)
        if s.st_flip:
            self._st_step += 1
            b.advect_particles_st(parts, flags, vel, dt, seed=s.st_seed * 1000003 + self._st_step,
                                  jitter=s.st_jitter, cfl_local=s.st_cfl_local,
                                  delete_in_obstacle=s.delete_in_obstacle,
                                  skip_new=2 if s.st_birth_jitter else 1)
        else:
            b.advect_particles(parts, flags, vel, dt, delete_in_obstacle=s.delete_in_obstacle)
        if s.use_colour:  # the interior colour moves with the same velocity as the particles
            # semi-Lagrangian: one set of interpolation weights for both, so colour / weight is
            # a convex mix of known colours
            b.advect(flags, vel, self.col_grid, dt, order=1)
            b.advect(flags, vel, self.col_weight, dt, order=1)
        if fr is not None and self.phi_obs_in is not None and s.fractions_distance > 0:
            b.push_out_of_obstacles(parts, self.phi_obs_in, thresh=s.fractions_distance)
        if s.robust_collisions:
            self._collide(old)
        else:
            b.push_out_of_obstacles(parts, self.phi_obs)
        if self.snd is not None and not self.time_per_frame:  # start of the frame
            b.copy(self.phi_tmp, phi)
            b.copy(self.vel_tmp, vel)
        b.advect(flags, vel, phi, dt, order=1)
        if s.settle_spray:
            if self.dens is None:
                self.dens, self.settle_div, self.phi_adv = (b.scalar_grid(self.shape) for _ in range(3))
            b.copy(self.phi_adv, phi)
        b.advect_velocity(flags, vel, dt, order=2)

        for _ in range(s.particle_relax):
            b.relax_particles(parts, b.grid_particle_index(parts, self.shape), flags, phi,
                              radius=s.particle_relax_radius, strength=s.particle_relax_strength)
        index = b.grid_particle_index(parts, self.shape)
        b.union_particle_levelset(parts, index, self.phi_parts, s.particle_radius)
        b.add_const(phi, 1.0)
        b.join(phi, self.phi_parts)
        b.extrapolate_ls_simple(phi, distance=self.NARROW_BAND + 2, inside=True)
        b.extrapolate_ls_simple(phi, distance=3)
        b.set_bound_neumann(phi, 0)
        sinks = vc and (not self.domain_closed or self.using_outflow)
        if sinks:
            self.volume_target -= self._volume(phi)
        if not self.domain_closed or self.using_outflow:
            b.reset_outflow_particles(flags, phi, parts)
        b.update_flags_from_levelset(flags, phi)
        if fr is not None and s.fractions_fix:
            b.fill_cut_cells(flags, fr, self.phi_obs)
        dens, missing = None, 0.0
        if s.settle_spray:
            dens = self.dens
            # what adjust_number keeps: the sampled number, at most the minimum it tops up to
            full = max(min(s.particle_number ** 3, s.particle_min), 1)
            missing = b.particle_density(index, flags, phi, self.phi_obs, self.phi_adv, self.phi_in, dens, self.settle_div,
                                         self._particle_band, full, self.SETTLE_RATE / self.frame_length,
                                         self.SETTLE_START, deep=self.SETTLE_DEEP,
                                         near_source=self.s.cfl + 0.5)
        div = 0.0
        if vc:
            raw = self._volume(phi)
            if sinks:
                self.volume_target += raw
            # the meshed volume (CODE-LIQ-026), without the loose spray that settles by itself
            vol = raw - self.volume_bias - missing
            if self.volume_target > 1.0:
                # Uniform divergence c in FLUID cells changes the volume by c*dt per unit
                # volume; remove `rate` of the relative error per frame, at most 20%.
                err = min(max((vol - self.volume_target) / self.volume_target, -1.0), 1.0)
                corr = min(max(s.volume_correction_rate * err, -0.2), 0.2)
                div = -corr / self.frame_length

        # Particles live only in the narrow band; deeper cells keep the advected grid
        # velocity. CODE-LIQ-021: Blender's APIC splats straight into vel (its
        # extrapolateMACFromWeight / combineGridVel run on grids APIC never fills), which
        # wipes the velocity below the band every step (a swirl lost ~2/3 of its speed).
        # APIC now goes through the same combine as FLIP.
        st_dt = dt if s.st_flip else 0.0  # ST-FLIP: temporal weight over this step's slab
        if s.use_apic:
            b.apic_map_parts_to_mac(flags, self.vel_parts, parts, self.map_weights, st_dt=st_dt)
        else:
            b.map_parts_to_mac(flags, self.vel_parts, self.vel_old, parts, self.map_weights, st_dt=st_dt)
        b.extrapolate_mac_from_weight(self.vel_parts, self.map_weights, distance=2)
        b.combine_grid_vel(self.vel_parts, self.map_weights, vel, phi,
                           narrow_band=self._combine_band, thresh=0.0)
        b.copy(self.vel_old, vel)

        into_obs = fr is not None
        if not s.viscosity_first:
            self._add_forces(flags, vel, dt, forces)
        b.extrapolate_mac_simple(flags, vel, distance=2, into_obs=into_obs)
        self._wall_bcs()
        if s.use_diffusion:  # alpha = kinematic viscosity * dt * res^2, domain size in metres
            kin = s.viscosity_base * 10.0 ** -s.viscosity_exponent / self.domain_size ** 2
            if s.real_units:  # Blender treats solver time as seconds (2.5x); real: per solver time
                kin /= DT_DEFAULT * 25.0
            self._wall_bcs()
            b.solve_diffusion(flags, vel, kin * dt * float(max(self.shape)) ** 2)
            self._wall_bcs()
        if s.use_viscosity:  # Mantaflow units: dx = 1 / maxres
            visc = s.viscosity_value
            if s.real_units:  # m^2/s -> domain lengths^2 per solver time (DT_DEFAULT*25 per second)
                visc = visc / (DT_DEFAULT * 25.0 * self.domain_size ** 2)
            if s.viscosity_solver == "COUPLED" and s.quality == "HIGH":  # CODE-LIQ-014
                self._visc_stats.append(b.apply_viscosity_coupled(flags, phi, vel, visc, dt,
                                                                  1.0 / max(self.shape)))
            else:
                self._visc_stats.append(b.apply_viscosity(flags, phi, vel, visc, dt,
                                                          1.0 / max(self.shape)))
            self._wall_bcs()
        if s.viscosity_first:
            self._add_forces(flags, vel, dt, forces)
            b.extrapolate_mac_simple(flags, vel, distance=2, into_obs=into_obs)
            self._wall_bcs()
        pd = None
        if self.guiding:  # PD_fluid_guiding: phi (ghost fluid), no obvel
            gst = self.guiding.solve(flags, vel, self.pressure, accuracy=s.cg_accuracy,
                                     zero_pressure_fixing=self.domain_closed, divergence=div,
                                     fractions=fr, phi=phi, parallel_coarsening=True)
            it, pd = gst.pressure_iterations, gst.iterations
        else:
            it = b.solve_pressure(flags, vel, self.pressure, accuracy=s.cg_accuracy,
                                  zero_pressure_fixing=self.domain_closed, divergence=div,
                                  fractions=fr, obvel=self.obvel if fr is not None else None,
                                  phi=phi if s.quality == "HIGH" else None,
                                  surface_tension=self.surface_tension * dt,
                                  divergence_grid=self.settle_div if dens is not None else None,
                                  parallel_coarsening=True).iterations  # every substep rebuilds (CODE-LIQ-024)
        b.extrapolate_mac_simple(flags, vel, distance=self._vel_extrap, into_obs=into_obs)
        self._wall_bcs()
        if fr is None:
            b.extrapolate_mac_simple(flags, vel)

        cgrid = None
        if s.use_colour:  # particles where they are, the advected grid below the band
            cgrid = b.particle_colour_grid(parts, self.shape, self.COLOUR_DILATE_STEP,
                                           (self.col_grid, self.col_weight), phi)
            b.copy(self.col_weight, cgrid[1])  # 1 known, 0 not; col_grid is then premultiplied
            if s.colour_diffusion > 0.0:  # per second of scene time
                a = 1.0 - math.exp(-s.colour_diffusion * dt / self.frame_length / s.fps)
                b.blur_colour_grid(cgrid, self.col_grid, a)
                b.diffuse_particle_colour(parts, (self.col_grid, cgrid[1]), a)
            else:
                b.copy(self.col_grid, cgrid[0])
        b.adjust_number(parts, vel, flags, s.particle_min, s.particle_max, phi,
                        radius_factor=s.particle_radius, narrow_band=self._particle_band,
                        exclude=self.phi_obs, surface_max=2 * s.particle_max,  # CODE-LIQ-029
                        colour_grid=cgrid, density=dens, density_min=self.SEED_DENSITY[0],
                        density_max=self.SEED_DENSITY[1], min_crowded=min(self.SEED_CROWDED, s.particle_min))
        if s.robust_collisions:  # particles just seeded inside solids
            self._collide(None)
        if s.use_apic:
            b.apic_map_mac_to_parts(parts, vel, flags)
        else:
            if s.flip_wall_fix:
                b.extrapolate_mac_simple(flags, self.vel_old, distance=0)
            b.flip_velocity_update(flags, vel, self.vel_old, parts, s.flip_ratio)
        return it, pd
