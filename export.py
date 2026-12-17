# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene exporter: builds a bake folder (bake.json + objects.npz) from a Blender
scene. See the bake-folder layout in openbillow/cli.py. No UI here; the operators (4.5) collect the
objects and their settings and call `export_bake`.

The `*_kw` helpers read settings with Blender's FluidDomain/Flow/Effector
attribute names, so they work on the Fluid modifier's settings and on our own
PropertyGroups (which copy those names).
"""
from __future__ import annotations

import bpy
import numpy as np

from .openbillow.bakefile import STATIC_TOL, write_bake
from .openbillow.forcefields import TYPES as FIELD_TYPES, EffectorWeights, ForceField
from .openbillow.liquid import LiquidFlow, LiquidSettings
from .openbillow.thin_film import FilmSettings, FilmSource, film_shape
from .openbillow.meshes import wick_hrrpua, wick_meshes
from .openbillow.solver import ANIM_GAS, ANIM_LIQUID, _COORD, DomainSettings, MeshFlow, MeshGuide, MeshObstacle

# MANTA_main.cpp: a side without border collision is open (outflow).
_BORDERS = (("use_collision_border_left", "x"), ("use_collision_border_right", "X"),
            ("use_collision_border_front", "y"), ("use_collision_border_back", "Y"),
            ("use_collision_border_bottom", "z"), ("use_collision_border_top", "Z"))

class ExportError(Exception):
    """A scene that v1 can't bake; the message is for the user."""


def _fuel_look(ds):
    """The domain's Fuel look (props.fuel_look) or None: only for fire models with Kelvin temperature."""
    if ds.fuel_look == "NONE" or ds.fire_model not in ("COMBUSTION", "FLAME_FRONT", "DIFFUSION"):
        return None
    return ds.fuel_look

def domain_kw(scene, ds) -> dict:
    """DomainSettings fields from Blender-named domain settings `ds`
    (min_corner/size come from the domain mesh, see `export_bake`)."""
    if scene.use_gravity:  # fluid.cc update_final_gravity
        g = scene.gravity
    else:
        g = ds.gravity
    g = tuple(float(x) * ds.effector_weights.gravity for x in g)
    if ds.use_2d and ds.use_noise:
        raise ExportError("2D domains do not support High Resolution (noise)")
    if ds.use_ink and (ds.use_2d or ds.use_noise):
        raise ExportError("Ink needs a 3D domain without High Resolution")
    return dict(resolution_max=ds.resolution_max, dimensions=2 if ds.use_2d else 3,
                fps=scene.render.fps / scene.render.fps_base, render_fps=int(scene.render.fps),
                time_scale=ds.time_scale, cfl=ds.cfl_condition,
                timesteps_min=ds.timesteps_min, timesteps_max=ds.timesteps_max,
                gravity=g, alpha=ds.alpha, beta=ds.beta, real_units=ds.real_units, vorticity=ds.vorticity,
                grain_fix=ds.smooth_curls,
                turbulence=ds.turbulence, turbulence_size=ds.turbulence_size,
                turbulence_speed=ds.turbulence_speed, turbulence_octaves=ds.turbulence_octaves,
                turbulence_edge=ds.turbulence_edge,
                use_ink=ds.use_ink, ink_sampling=ds.ink_sampling, ink_upres=ds.ink_upres,
                ink_viscosity=ds.ink_viscosity, ink_irregularity=ds.ink_irregularity,
                ink_irregularity_size=ds.ink_irregularity_size,
                dissolve=ds.use_dissolve_smoke, dissolve_speed=ds.dissolve_speed,
                dissolve_log=ds.use_dissolve_smoke_log,
                burning_rate=ds.burning_rate, flame_smoke=ds.flame_smoke,
                flame_vorticity=ds.flame_vorticity, flame_ignition=ds.flame_ignition,
                flame_max_temp=ds.flame_max_temp, fire_model=ds.fire_model, quality=ds.quality,
                heat_release=ds.heat_release, cooling=ds.cooling,
                cooling_radiative=ds.cooling_radiative, expansion=ds.expansion,
                flame_spread=ds.flame_spread, flame_smoke_density=ds.flame_smoke_density,
                reaction_shell=ds.reaction_shell if _fuel_look(ds) else 0,
                flame_kelvin=ds.flame_kelvin, ambient_kelvin=ds.ambient_kelvin,
                flame_speed=ds.flame_speed, fuel_kelvin=ds.fuel_kelvin, flame_inject=ds.flame_inject,
                use_viscosity=ds.use_air_viscosity,
                diffusion_hrrpua=ds.diffusion_hrrpua,
                diffusion_heat_of_combustion=ds.diffusion_heat_of_combustion,
                diffusion_air_fuel_ratio=ds.diffusion_air_fuel_ratio,
                diffusion_radiative_fraction=ds.diffusion_radiative_fraction,
                diffusion_soot_yield=ds.diffusion_soot_yield,
                disturbance=ds.disturbance, disturbance_size=ds.disturbance_size,
                disturbance_rate=ds.disturbance_rate, shredding=ds.shredding,
                use_noise=ds.use_noise, noise_upres=ds.noise_upres,
                noise_strength=ds.noise_strength, noise_pos_scale=ds.noise_pos_scale,
                noise_time_anim=ds.noise_time_anim,
                outflow="".join(c for a, c in _BORDERS if not getattr(ds, a)), **guide_domain_kw(ds))


def guide_domain_kw(ds) -> dict:
    """Guiding fields shared by gas and liquid domains (guide_parent / write_guide
    are set by the operator, which knows the bake folders)."""
    return dict(use_guide=ds.use_guide, guide_alpha=ds.guide_alpha, guide_beta=ds.guide_beta,
                guide_vel_factor=ds.guide_vel_factor, guide_source=ds.guide_source)

# LiquidSettings field -> Blender's property name (without the sndparticle_ prefix)
_SND = {"sndparticle_tau_min_wc": "potential_min_wavecrest", "sndparticle_tau_max_wc": "potential_max_wavecrest",
        "sndparticle_tau_min_ta": "potential_min_trappedair", "sndparticle_tau_max_ta": "potential_max_trappedair",
        "sndparticle_tau_min_k": "potential_min_energy", "sndparticle_tau_max_k": "potential_max_energy",
        "sndparticle_k_wc": "sampling_wavecrest", "sndparticle_k_ta": "sampling_trappedair",
        "sndparticle_k_b": "bubble_buoyancy", "sndparticle_k_d": "bubble_drag",
        "sndparticle_l_min": "life_min", "sndparticle_l_max": "life_max"}


# Multiple sampling throws about 3x the particles at equal rates (A/B 2026-11-03: 200/40 -> 65/13
# gave the same count), so the user's Blender-style rates are divided to keep the amount comparable.
_MULTIPLE_RATE_SCALE = 0.325


def _multiple_rates(ds):
    if ds.quality == "CLASSIC" or ds.sndparticle_sampling != "MULTIPLE":
        return {}
    return {"sndparticle_k_wc": round(ds.sndparticle_sampling_wavecrest * _MULTIPLE_RATE_SCALE),
            "sndparticle_k_ta": round(ds.sndparticle_sampling_trappedair * _MULTIPLE_RATE_SCALE)}


_FIELD_SHAPES = ("POINT", "PLANE", "LINE")


def field_supported(ob) -> bool:
    """A force field object the solver handles (type and shape, see forcefields.py)."""
    f = ob.field
    return f is not None and f.type in FIELD_TYPES and f.shape in _FIELD_SHAPES


def field_warnings(scene) -> list:
    """Messages for force fields the solver skips or only partly follows."""
    out = []
    for ob in scene.objects:
        f = ob.field
        if f is None or f.type == "NONE":
            continue
        if not field_supported(ob):
            out.append(f"{ob.name}: {f.type.title()} / {f.shape.title()} not supported, skipped")
        elif f.noise > 0.0:
            out.append(f"{ob.name}: Noise is ignored (random per call in Blender)")
    return out


def field_kw(fl) -> dict:
    """ForceField fields (without the matrix) from Blender's PartDeflect `ob.field`.
    DNA f_damp is RNA `harmonic_damping` (= `quadratic_drag`), f_strength is `strength`
    (= `linear_drag`), f_size is `size` (= `rest_length`)."""
    return dict(type=fl.type, shape=fl.shape, strength=fl.strength, flow=fl.flow,
                damp=fl.harmonic_damping, size=fl.size, use_gravity_falloff=fl.use_gravity_falloff,
                apply_to_location=fl.apply_to_location, z_direction=fl.z_direction,
                falloff=fl.falloff_type, power=fl.falloff_power,
                use_min_distance=fl.use_min_distance, distance_min=fl.distance_min,
                use_max_distance=fl.use_max_distance, distance_max=fl.distance_max,
                radial_power=fl.radial_falloff, use_radial_min=fl.use_radial_min,
                radial_min=fl.radial_min, use_radial_max=fl.use_radial_max,
                radial_max=fl.radial_max, use_global_coords=fl.use_global_coords)


def weights_kw(w) -> EffectorWeights:
    """EffectorWeights from the domain's weights (All plus one weight per field type)."""
    names = {"FORCE": "force", "WIND": "wind", "VORTEX": "vortex", "MAGNET": "magnetic",
             "HARMONIC": "harmonic", "CHARGE": "charge", "DRAG": "drag",
             "TURBULENCE": "turbulence"}
    return EffectorWeights(float(w.all), {t: float(getattr(w, n)) for t, n in names.items()})


def liquid_domain_kw(scene, ds) -> dict:
    """LiquidSettings fields from the domain settings (same gravity/outflow rules as `domain_kw`)."""
    if ds.use_2d:
        raise ExportError("2D domains are gas only for now")
    kw = domain_kw(scene, ds)
    keep = ("resolution_max", "fps", "time_scale", "cfl", "timesteps_min", "timesteps_max",
            "gravity", "outflow", "quality", "real_units", *guide_domain_kw(ds))
    return {**{k: kw[k] for k in keep}, "use_apic": ds.use_apic == "APIC", "flip_ratio": ds.flip_ratio,
            "particle_number": ds.particle_number, "particle_min": ds.particle_minimum,
            "particle_max": ds.particle_maximum, "particle_radius": ds.particle_radius,
            "particle_band_width": ds.particle_band_width,
            "particle_randomness": ds.particle_randomness, "particle_relax": ds.particle_relax,
            "delete_in_obstacle": ds.use_delete_in_obstacle, "output_particles": ds.output_particles,
            "use_colour": ds.use_liquid_colour, "colour_diffusion": ds.liquid_colour_diffusion,
            "flip_wall_fix": ds.flip_wall_fix, "robust_collisions": ds.robust_collisions,
            "collision_margin": ds.collision_margin, "volume_correction": ds.volume_correction,
            "volume_correction_rate": ds.volume_correction_rate,
            "use_viscosity": ds.use_viscosity,
            "viscosity_value": ds.viscosity_kinematic if ds.real_units else ds.viscosity_value,
            "use_diffusion": ds.use_diffusion, "viscosity_base": ds.viscosity_base,
            "viscosity_first": ds.viscosity_first,
            "viscosity_exponent": ds.viscosity_exponent, "surface_tension": ds.surface_tension,
            "use_fractions": ds.use_fractions,
            "fractions_threshold": ds.fractions_threshold, "fractions_distance": ds.fractions_distance,
            **{k: getattr(ds, k) for k in ("use_spray_particles", "use_foam_particles",
                                           "use_bubble_particles", "particle_scale",
                                           "sndparticle_boundary", "sndparticle_potential_radius",
                                           "sndparticle_width", "sndparticle_max")},
            "sndparticle_antitunneling": ("OFF" if ds.quality == "CLASSIC"
                                          else ds.sndparticle_antitunneling),
            "sndparticle_antitunnel_steps": ds.sndparticle_antitunnel_steps,
            "sndparticle_sampling": ("SINGLE" if ds.quality == "CLASSIC" else ds.sndparticle_sampling),
            **{k: getattr(ds, "sndparticle_" + v) for k, v in _SND.items()},
            **_multiple_rates(ds),
            **{k: getattr(ds, k) for k in ("mesh_generator", "mesh_scale", "mesh_particle_radius",
                                           "mesh_smoothen_pos", "mesh_smoothen_neg", "mesh_smoothen_final",
                                           "mesh_concave_upper", "mesh_concave_lower", "mesh_wall_contact",
                                           "min_island_cells", "max_air_void_cells")},
            # ST-FLIP (plan/solver.md): our narrow band, and its own CFL in place of the domain's
            **({"st_flip": True, "st_narrow_band": True, "cfl": ds.st_cfl} if ds.use_st_flip else {})}

def film_domain_kw(scene, ds) -> dict:
    """FilmSettings fields from the domain (CODE-LIQ-032); shape and origin come from the domain
    box in `export_bake`. Gravity is the downward part of the scene's (or domain's) gravity."""
    g = domain_kw(scene, ds)["gravity"]
    return dict(dx=ds.film_cell_size, fps=scene.render.fps / scene.render.fps_base / ds.time_scale,
                density=ds.film_density, viscosity=ds.film_viscosity,
                surface_tension=ds.film_surface_tension, contact_angle=ds.film_contact_angle,
                gravity=max(0.0, -float(g[2])), roughness=ds.film_roughness,
                roughness_scale=ds.film_roughness_scale, seed=ds.film_seed, evaporation=ds.film_evaporation)


def film_flow_kw(fs) -> dict:
    if fs.behavior not in ("GEOMETRY", "INFLOW"):
        raise ExportError("Thin Film takes Liquid and Inflow flows only (no Outflow)")
    return dict(behavior=fs.behavior, rate=fs.film_rate * 1e-3,
                emit_start=fs.emit_start if fs.use_emit_range else 0,
                emit_end=fs.emit_end if fs.use_emit_range else 0)


def liquid_flow_kw(fs) -> dict:
    return dict(behavior=fs.behavior, surface_distance=fs.liquid_surface_distance,
                plane_init=fs.use_plane_init, use_initial_velocity=fs.use_initial_velocity,
                velocity_factor=fs.velocity_factor, velocity_normal=fs.velocity_normal,
                velocity_coord=tuple(float(x) for x in fs.velocity_coord),
                emit_start=fs.emit_start if fs.use_emit_range else 0,
                emit_end=fs.emit_end if fs.use_emit_range else 0,
                colour=tuple(float(c) for c in fs.liquid_colour))

def flow_kw(fs) -> dict:
    return dict(density=fs.density, temperature=fs.temperature,
                surface_distance=fs.surface_distance, volume_density=fs.volume_density,
                plane_init=fs.use_plane_init, flow_type=fs.flow_type, fuel_amount=fs.fuel_amount,
                use_initial_velocity=fs.use_initial_velocity, velocity_factor=fs.velocity_factor,
                velocity_normal=fs.velocity_normal,
                velocity_coord=tuple(float(x) for x in fs.velocity_coord),
                emit_start=fs.emit_start if fs.use_emit_range else 0,
                emit_end=fs.emit_end if fs.use_emit_range else 0,
                fuel_noise=fs.fuel_noise and fs.flow_type != "SMOKE", fuel_noise_size=fs.fuel_noise_size,
                fuel_noise_detail=fs.fuel_noise_detail, fuel_noise_min=fs.fuel_noise_min,
                fuel_noise_max=max(fs.fuel_noise_max, fs.fuel_noise_min), fuel_noise_speed=fs.fuel_noise_speed,
                ignite_core=fs.ignite_core if fs.flow_type != "SMOKE" else 0.0,
                ink_colour=fs.ink_colour_id,
                **liquid_source_kw(fs), **wick_kw(fs))

def liquid_source_kw(fs) -> dict:
    """CODE-SOL-026: the liquid bake folder a fire flow burns on, or {} (the mesh emits)."""
    ob = fs.liquid_source
    if ob is None or fs.flow_type == "SMOKE":
        return {}
    from . import ops  # lazy: ops imports this module
    return dict(liquid_source=ops.bake_folder(ob), liquid_band=fs.liquid_band, ignite_frame=fs.ignite_frame,
                ignite_radius=fs.ignite_radius, ignite_speed=fs.ignite_speed,
                ignite_warmup=fs.ignite_warmup)

def wick_kw(fs) -> dict:
    """{"wick": ...} for a Candle Wick flow (CODE-ADD-034), else {}. `export_bake` pops it."""
    if not getattr(fs, "use_wick", False) or fs.flow_type == "SMOKE":
        return {}
    r = lambda x: round(float(x), 7)  # noqa: E731  float32 -> the metre value typed (0.0012, not 0.00120000006)
    return {"wick": dict(d=r(fs.wick_diameter), length=r(fs.wick_length), burning=r(fs.wick_burning) or None,
                         curl=r(fs.wick_curl), square=bool(fs.wick_square), rate=bool(fs.use_wick_rate))}


def _wick_rate(flows, fire_model):
    """Diffusion heat release per m^2 from the Candle Wick flows that ask for it, or None."""
    rates = {round(float(wick_hrrpua(w["d"], w["length"], w["burning"], w["square"])[0]), 6)
             for w in (kw.get("wick") for _, kw in flows) if w and w["rate"]}
    if fire_model != "DIFFUSION" or not rates:
        return None
    if len(rates) > 1:
        raise ExportError("Candle wicks of different sizes need one Heat Release Rate: untick "
                          "'Heat Release from Wick' and set it on the domain")
    return rates.pop()

def obstacle_kw(es) -> dict:
    return dict(surface_thickness=es.surface_distance, plane_init=es.use_plane_init)

_GUIDE_MODES = {"MAXIMUM": "MAX", "MINIMUM": "MIN"}  # Blender's guide_mode -> MeshGuide

def guide_kw(gs) -> dict:
    return dict(obstacle_kw(gs), guide_mode=_GUIDE_MODES.get(gs.guide_mode, gs.guide_mode),
                vel_multi=gs.velocity_factor)

def _mesh_arrays(ob, depsgraph):
    """Evaluated mesh (modifiers applied) in object space + loop triangles."""
    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        t = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
    finally:
        ev.to_mesh_clear()
    return v.reshape(-1, 3), t.reshape(-1, 3)

def _domain_box(ob, depsgraph, flat_y=False):
    """World-space AABB of the domain's evaluated mesh; refuses rotation/shear.
    flat_y: a 2D domain may be a plane in Y."""
    m = np.array(ob.matrix_world, np.float64)
    lin = m[:3, :3]
    if np.abs(lin - np.diag(np.diag(lin))).max() > 1e-6 or (np.diag(lin) <= 0).any():
        raise ExportError(f"Domain '{ob.name}' is rotated, sheared or mirrored; "
                          "v1 needs an unrotated domain (apply rotation)")
    v, _ = _mesh_arrays(ob, depsgraph)
    if len(v) == 0:
        raise ExportError(f"Domain '{ob.name}' has no vertices")
    w = v.astype(np.float64) @ lin.T + m[:3, 3]
    lo, hi = w.min(0), w.max(0)
    if (hi - lo <= 0)[[0, 2] if flat_y else [0, 1, 2]].any():
        raise ExportError(f"Domain '{ob.name}' is flat")
    return tuple(lo.tolist()), tuple((hi - lo).tolist())

def _is_animated(ob) -> bool:
    """True if the object has an action, drivers or NLA tracks that could change a flow property."""
    ad = ob.animation_data
    return bool(ad and (ad.action or ad.drivers or ad.nla_tracks))


def may_move(ob) -> bool:
    """False only if the object's world matrix certainly cannot change over time.
    Conservative: anything unusual (animation, drivers, NLA, constraints, rigid body,
    bone/vertex parents, armature parents) counts as moving."""
    seen = set()
    while ob is not None and ob.name_full not in seen:
        seen.add(ob.name_full)
        ad = ob.animation_data
        if (ad and (ad.action or ad.drivers or ad.nla_tracks)) or ob.constraints or ob.rigid_body \
                or ob.parent_type in {"BONE", "VERTEX", "VERTEX_3"} \
                or (ob.parent and ob.parent.type == "ARMATURE"):
            return True
        ob = ob.parent
    return False


def export_bake(folder: str, scene, domain, flows, obstacles, domain_settings: dict,
                frame_start: int | None = None, frame_end: int | None = None,
                samples_per_frame: int = 4, liquid: bool = False,
                fields=(), weights: EffectorWeights | None = None,
                guides=(), film: bool = False) -> DomainSettings | LiquidSettings | FilmSettings:
    """Write `folder`/bake.json + objects.npz.

    flows / obstacles / guides: lists of (object, settings dict) with MeshFlow /
    MeshObstacle / MeshGuide field names (`flow_kw` / `obstacle_kw` / `guide_kw`). domain_settings:
    DomainSettings fields (LiquidSettings and `liquid_flow_kw` if `liquid`) except min_corner/size/flows/obstacles (`domain_kw`).
    film: a thin film (`film_domain_kw`, `film_flow_kw`); the floor is the domain box's bottom
    face, obstacles, guides and fields must be empty.
    fields: force field objects (`field_kw(ob.field)`), their matrices sampled like the others;
    weights: `weights_kw`.
    Meshes and the domain box are taken at frame_start; world matrices are
    sampled at f + s/N for f = frame_start-1 .. frame_end. The scene's frame is
    restored afterwards.
    """
    fs = scene.frame_start if frame_start is None else int(frame_start)
    fe = scene.frame_end if frame_end is None else int(frame_end)
    if fe < fs:
        raise ExportError(f"Frame end {fe} is before frame start {fs}")
    meshed = list(flows) + list(obstacles) + list(guides)
    for ob, _ in meshed:
        if ob.type != "MESH":
            raise ExportError(f"'{ob.name}' is not a mesh object")
    objs = [ob for ob, _ in meshed] + list(fields)
    n = max(1, int(samples_per_frame))
    times = np.array([f + s / n for f in range(fs - 1, fe + 1) for s in range(n)], np.float64)

    old_frame, old_sub = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(fs)
        dg = bpy.context.evaluated_depsgraph_get()
        min_corner, size = _domain_box(domain, dg, domain_settings.get("dimensions") == 2)
        meshes = [_mesh_arrays(ob, dg) for ob, _ in meshed]
        mats = np.empty((len(objs), len(times), 4, 4), np.float64)
        moving = [i for i, ob in enumerate(objs) if may_move(ob)]
        # keyframed gas flow strength (CODE-ADD-036): sampled with the matrices
        names = ("film_rate",) if film else (ANIM_LIQUID if liquid else ANIM_GAS) + _COORD
        keyed = [i for i in range(len(flows)) if _is_animated(objs[i])]
        anim = {i: np.empty((len(times), len(names))) for i in keyed}
        for i, ob in enumerate(objs):
            if i not in moving:
                mats[i] = np.array(ob.matrix_world, np.float64)
        if moving or keyed:
            wm = bpy.context.window_manager
            wm.progress_begin(0, len(times))
            try:
                for j, t in enumerate(times):
                    f = int(np.floor(t))
                    scene.frame_set(f, subframe=float(t - f))
                    for i in moving:
                        mats[i, j] = np.array(objs[i].matrix_world, np.float64)
                    for i in keyed:
                        fl = objs[i].openbillow.flow
                        anim[i][j] = [fl.velocity_coord[int(n[-1])] if n.startswith("velocity_coord_")
                                      else getattr(fl, n) for n in names]
                    if j % 10 == 0:
                        wm.progress_update(j)
            finally:
                wm.progress_end()
    finally:
        scene.frame_set(old_frame, subframe=old_sub)

    made, wick_bases = [], []
    nf, no = len(flows), len(flows) + len(obstacles)
    for i, (ob, kw) in enumerate(meshed):
        cls = ((FilmSource if film else LiquidFlow if liquid else MeshFlow) if i < nf
               else MeshObstacle if i < no else MeshGuide)
        (v, t), m = meshes[i], mats[i]
        kw = dict(kw)
        wick = kw.pop("wick", None)
        if wick:  # CODE-ADD-034: the wick replaces the mesh; the object's scale is ignored
            base, (v, t) = wick_meshes(wick["d"], wick["length"], wick["burning"], wick["curl"], wick["square"])
            m = m.copy()
            m[:, :3, :3] /= np.linalg.norm(m[:, :3, :3], axis=1, keepdims=True)
        if len(t) == 0:
            raise ExportError(f"'{ob.name}' has no faces")
        static = np.ptp(m, axis=0).max() < STATIC_TOL
        if i in anim:  # only the properties that actually change
            a = anim[i]
            vary = {n: a[:, j].copy() for j, n in enumerate(names) if np.ptp(a[:, j]) > 1e-9}
            if "film_rate" in vary:  # litres per second -> FilmSource.rate m^3/s
                vary = {"rate": vary.pop("film_rate") * 1e-3}
            if vary:
                kw.update(anim=vary, anim_times=times.copy())
        made.append(cls(v, t, m[0], None, **kw) if static else cls(v, t, m, times.copy(), **kw))
        if wick and base is not None:  # the quenched lower wick is a solid
            wick_bases.append((f"{ob.name} (wick base)", MeshObstacle(*base, m[0], None) if static
                               else MeshObstacle(*base, m, times.copy())))
    nfo = len(meshed)
    made_fields = []
    for j, ob in enumerate(fields):
        m = mats[nfo + j]
        kw = field_kw(ob.field)
        if np.ptp(m, axis=0).max() < STATIC_TOL:
            made_fields.append(ForceField(**kw, matrix=m[0]))
        else:
            made_fields.append(ForceField(**kw, matrix=m, frames=times.copy()))
    if film:
        settings = FilmSettings(**domain_settings, shape=film_shape(size, domain_settings["dx"]),
                                origin=min_corner, frame_start=fs, sources=made[:nf])
        write_bake(folder, settings, fs, fe, [ob.name for ob, _ in flows])
        return settings
    rate = None if liquid else _wick_rate(flows, domain_settings.get("fire_model"))
    if rate is not None:
        domain_settings = dict(domain_settings, diffusion_hrrpua=rate)
    settings = (LiquidSettings if liquid else DomainSettings)(
        **domain_settings, min_corner=min_corner, size=size,
        domain_mat3=tuple(np.array(domain.matrix_world, np.float64)[:3, :3].ravel().tolist()), flows=made[:nf],
        obstacles=made[nf:no] + [o for _, o in wick_bases], guides=made[no:],
        force_fields=made_fields, effector_weights=weights or EffectorWeights())
    write_bake(folder, settings, fs, fe, [ob.name for ob, _ in flows],
               [ob.name for ob, _ in obstacles] + [n for n, _ in wick_bases], [ob.name for ob, _ in guides])
    return settings
