# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences and the Object.openbillow property groups. Field names and defaults
copy Blender's FluidDomain/Flow/Effector settings, so export.py's `*_kw` helpers
read them unchanged."""
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import AddonPreferences, PropertyGroup


class OpenBillowWeights(PropertyGroup):
    gravity: FloatProperty(name="Gravity", default=1.0, min=0.0, soft_max=10.0,
                           description="How strong gravity is for this fluid. 1 is normal, 0 is weightless.")
    all: FloatProperty(name="All", default=1.0, soft_min=0.0, soft_max=1.0,
                       description="One slider that makes every force field in the scene stronger or weaker.")
    force: FloatProperty(name="Force", default=1.0, soft_min=0.0, soft_max=1.0,
                         description="Strength of ordinary Force fields (push or pull). 0 switches them off for this fluid.")
    wind: FloatProperty(name="Wind", default=1.0, soft_min=0.0, soft_max=1.0,
                        description="Strength of Wind fields. 0 switches them off for this fluid.")
    vortex: FloatProperty(name="Vortex", default=1.0, soft_min=0.0, soft_max=1.0,
                          description="Strength of Vortex fields (swirling). 0 switches them off for this fluid.")
    magnetic: FloatProperty(name="Magnetic", default=1.0, soft_min=0.0, soft_max=1.0,
                            description="Strength of Magnetic fields. 0 switches them off for this fluid.")
    harmonic: FloatProperty(name="Harmonic", default=1.0, soft_min=0.0, soft_max=1.0,
                            description="Strength of Harmonic fields (spring-like pull towards a point). 0 switches them off for this fluid.")
    charge: FloatProperty(name="Charge", default=1.0, soft_min=0.0, soft_max=1.0,
                          description="Strength of Charge fields (attract or repel). 0 switches them off for this fluid.")
    drag: FloatProperty(name="Drag", default=1.0, soft_min=0.0, soft_max=1.0,
                        description="Strength of Drag fields (slow the fluid down). 0 switches them off for this fluid.")
    turbulence: FloatProperty(name="Turbulence", default=1.0, soft_min=0.0, soft_max=1.0,
                              description="Strength of Turbulence fields (random swirling). 0 switches them off for this fluid.")


# Particle Radius default per generator. 1.1447 is a radius of exactly 1 surface-grid cell, the
# look picked for High Quality in the A/B of CODE-LIQ-004 (2026-11-09); 2.0 is Blender's default.
RADIUS_HIGH_QUALITY = 1.1447
RADIUS_OTHER = 2.0


def _generator_updated(self, context):
    """Move the Particle Radius default along with the generator; a value the user chose stays."""
    aniso = self.mesh_generator == "ANISOTROPIC"
    old, new = (RADIUS_OTHER, RADIUS_HIGH_QUALITY) if aniso else (RADIUS_HIGH_QUALITY, RADIUS_OTHER)
    if abs(self.mesh_particle_radius - old) < 1e-4:
        self.mesh_particle_radius = new


def _quality_updated(self, context):
    """Tie the liquid surface builder to Quality; the user can still change it afterwards."""
    self.mesh_generator = "ANISOTROPIC" if self.quality == "HIGH" else "IMPROVED"


BORDER_SIDES = ("front", "back", "right", "left", "top", "bottom")


def _fuel_look_updated(self, context):
    """Swap the volume's generated material for the new Fuel look (a user's own material stays)."""
    from . import ops
    ob = self.id_data
    if isinstance(ob, bpy.types.Object) and ops.volume_object(ob) is not None:
        ops.reset_look(ob)


def _domain_type_updated(self, context):
    """Blender's BKE_fluid_domain_type_set: a liquid domain is a closed box, a gas domain is
    open. Only on a real change, so re-setting the same type (presets) keeps the user's sides."""
    if self.domain_type == self.domain_type_borders:
        return
    self.domain_type_borders = self.domain_type
    for side in BORDER_SIDES:
        setattr(self, "use_collision_border_" + side, self.domain_type == "LIQUID")


FILM_LIQUIDS = {  # density, viscosity, surface tension, contact angle (20 C)
    "WATER": (998.0, 0.001, 0.0728, 30.0),
    "ETHANOL": (789.0, 0.0012, 0.0223, 20.0),
    "OIL": (910.0, 0.08, 0.032, 20.0),
}
_film_setting = []  # set while _film_liquid_updated writes the values, so they stay a named liquid


def _film_liquid_updated(self, context):
    vals = FILM_LIQUIDS.get(self.film_liquid)
    if vals is None:
        return
    _film_setting.append(True)
    try:
        self.film_density, self.film_viscosity, self.film_surface_tension, self.film_contact_angle = vals
    finally:
        _film_setting.pop()


def _film_custom(self, context):
    """A property changed by hand no longer matches the named liquid."""
    if not _film_setting and self.film_liquid != "CUSTOM":
        vals = FILM_LIQUIDS[self.film_liquid]
        now = (self.film_density, self.film_viscosity, self.film_surface_tension, self.film_contact_angle)
        if any(abs(a - b) > 1e-6 * max(abs(b), 1.0) for a, b in zip(now, vals)):
            self.film_liquid = "CUSTOM"


class OpenBillowDomain(PropertyGroup):
    domain_type: EnumProperty(name="Domain Type", default="GAS", items=[
        ("GAS", "Gas", "Smoke, fire and explosions."), ("LIQUID", "Liquid", "Water, honey and other liquids.")], description="Smoke and fire, or liquid like water and honey.",
        update=_domain_type_updated)
    # The type the border sides were last set for (internal, see _domain_type_updated).
    domain_type_borders: StringProperty(default="GAS", options={"HIDDEN"})
    # Thin film (CODE-LIQ-032): a spill as a height field on the domain's bottom face
    liquid_model: EnumProperty(name="Model", default="FLIP", items=[
        ("FLIP", "3D Liquid", "Splashing, pouring, filling: the full 3D particle liquid."),
        ("THIN_FILM", "Thin Film (puddle)", "A spill on a flat floor as a millimetre-thin puddle that spreads, "
                                           "stops at the liquid's own height and wets the floor unevenly. The floor is the "
                                           "domain's bottom face; obstacles and force fields are ignored.")],
        description="3D liquid, or a thin puddle spreading on the domain's floor")
    film_liquid: EnumProperty(name="Liquid", default="WATER", update=_film_liquid_updated, items=[
        ("WATER", "Water", "998 kg/m³, 0.001 Pa·s, 0.073 N/m, contact angle 30°."),
        ("ETHANOL", "Ethanol", "789 kg/m³, 0.0012 Pa·s, 0.022 N/m, contact angle 20°. Spreads much thinner than water."),
        ("OIL", "Olive Oil", "910 kg/m³, 0.08 Pa·s, 0.032 N/m, contact angle 20°. Slow to spread."),
        ("CUSTOM", "Custom", "Set the values below yourself.")],
        description="Fills in the liquid's properties below")
    film_cell_size: FloatProperty(name="Floor Cell Size", default=0.0005, min=0.00005, soft_max=0.005, max=0.05,
                                  subtype="DISTANCE", unit="LENGTH", precision=5,
                                  description="Size of one floor cell. A puddle is only a few millimetres thick, so cells "
                                              "must be well under its capillary length: about 0.75 mm for water, "
                                              "0.5 mm for ethanol. 1.5 m² at 0.5 mm is about 6 million cells, still quick")
    film_density: FloatProperty(name="Density", default=998.0, min=1.0, max=20000.0, precision=0,
                                description="Mass per volume, kg/m³. Water 998, ethanol 789", update=_film_custom)
    film_viscosity: FloatProperty(name="Viscosity", default=0.001, min=1e-5, max=1000.0, precision=5, step=0.01,
                                  description="Dynamic viscosity, Pa·s. Water 0.001, olive oil 0.08, honey about 10. "
                                              "Thicker liquids spread more slowly", update=_film_custom)
    film_surface_tension: FloatProperty(name="Surface Tension", default=0.0728, min=0.001, max=1.0, precision=4,
                                        description="N/m. Water 0.073, ethanol 0.022. Sets how thick the puddle stays",
                                        update=_film_custom)
    film_contact_angle: FloatProperty(name="Contact Angle", default=30.0, min=1.0, max=150.0, precision=1,
                                      description="How much the liquid avoids the floor, in degrees. Small: spreads thin "
                                                  "and far. On rough floors use the angle the edge stops at", update=_film_custom)
    film_roughness: FloatProperty(name="Floor Roughness", default=0.0, min=0.0, max=45.0, precision=1,
                                  description="Spots where the floor is less wettable, in degrees of extra contact angle. "
                                              "The edge catches on them and the puddle gets an irregular outline. "
                                              "About 10 looks like real concrete; 20 tears the spill apart")
    film_roughness_scale: FloatProperty(name="Roughness Size", default=0.005, min=0.0001, max=1.0,
                                        subtype="DISTANCE", unit="LENGTH", precision=4,
                                        description="Size of the rough spots")
    film_seed: IntProperty(name="Seed", default=0, min=0, description="Another pattern of rough spots")
    film_evaporation: FloatProperty(name="Evaporation", default=0.0, min=0.0, max=1.0, precision=4, step=0.1,
                                    description="Liquid lost per wet area, kg/(m²·s). 0 keeps all of it. "
                                                "A burning ethanol pool loses about 0.015")
    use_apic: EnumProperty(name="Method", default="FLIP", items=[
        ("FLIP", "FLIP", "Lively and splashy, but can look a little noisy."), ("APIC", "APIC", "Smoother, and keeps swirling motion better. Slightly less splashy.")], description="How the liquid is moved around. FLIP is livelier and splashier; APIC is smoother and keeps swirls better.")
    use_st_flip: BoolProperty(name="Fast (ST-FLIP)", default=False,
                              description="Take far fewer, larger steps per frame (about 4x faster at 128). Thin splashes and crown rims can come out much smaller (about half the height in a 25 mm crown-splash test at low resolution) and the liquid settles a little sooner.")
    st_cfl: FloatProperty(name="Step Size", default=16.0, min=1.0, soft_max=20.0, max=32.0,
                          description="How far (in cells) the fastest liquid may move in one step with Fast on. Lower is closer to the normal solver but slower; 4 keeps more of the splash.")
    flip_ratio: FloatProperty(name="FLIP Ratio", default=0.97, min=0.0, max=1.0,
                              description="Calm and smooth (0) versus lively and splashy (1). Around 0.97 suits most liquids.")
    particle_number: IntProperty(name="Particles/Cell", default=2, min=1, max=5,
                                 description="How many particles fill each grid cell along each direction (2 gives 8 per cell). More is smoother but slower.")
    particle_minimum: IntProperty(name="Minimum", default=8, min=0, max=1000,
                                  description="If a cell has fewer particles than this, new ones are added so there are no holes.")
    particle_maximum: IntProperty(name="Maximum", default=16, min=0, max=1000,
                                  description="If a cell has more particles than this, the extras are removed to save memory.")
    particle_radius: FloatProperty(name="Radius", default=1.0, min=0.0, max=10.0,
                                   description="Size of each particle, in grid cells. Bigger particles give a thicker, smoother liquid skin.")
    particle_band_width: FloatProperty(name="Narrow Band", default=3.0, min=0.0, max=1000.0,
                                       description="How many cells deep from the surface the liquid is tracked in fine detail. Raise it if the surface looks ragged.")
    particle_randomness: FloatProperty(name="Randomness", default=0.1, min=0.0, max=10.0,
                                       description="Shakes the particles slightly off their starting grid so the liquid does not show a regular pattern.")
    particle_relax: IntProperty(name="Relax", default=1, min=0, max=4,
                                description="Spreads crowded particles evenly each step, which removes radial lines and "
                                            "speckle on slow, thick liquid surfaces. 0 matches Blender; 1 is enough.")
    use_delete_in_obstacle: BoolProperty(name="Delete In Obstacle", default=False,
                                         description="Remove any liquid that ends up inside an obstacle, so it cannot get stuck there.")
    flip_wall_fix: BoolProperty(name="Floor Fix", default=True,
                                description="Calms liquid that is too lively right next to the floor and walls.")
    robust_collisions: BoolProperty(name="Robust Collisions", default=True,
                                    description="Stops liquid leaking through thin walls and obstacles. Slightly different from Blender's own result.")
    collision_margin: FloatProperty(name="Collision Margin", default=0.1, min=0.0, max=1.0,
                                    description="How far, in grid cells, liquid is kept away from obstacles.")
    volume_correction: BoolProperty(name="Volume Correction", default=True,
                                    description="Stops the liquid slowly shrinking or growing, so the amount stays what you put in.")
    volume_correction_rate: FloatProperty(name="Correction Rate", default=0.5, min=0.0, max=2.0,
                                          description="How quickly a gain or loss of liquid is corrected each frame. 0.5 corrects half of it.")
    use_fractions: BoolProperty(name="Fractions", default=False,
                                description="Lets liquid slide smoothly along curved obstacles instead of catching on the grid cells. The domain walls get one cell thicker.")
    fractions_threshold: FloatProperty(name="Obstacle Threshold", default=0.05, min=0.001, max=1.0,
                                       precision=3, description="A grid cell side that is blocked by less than this much counts as open.")
    fractions_distance: FloatProperty(name="Obstacle Distance", default=0.5, min=-5.0, max=5.0,
                                      description="How far, in grid cells, liquid is kept away from obstacles when Fractions is on.")
    diffusion_hrrpua: FloatProperty(name="Heat Release Rate", default=1950.0, min=0.0, soft_max=3000.0,
                                    description="Heat released per square metre of the emitter mesh's surface, in kW/m2; "
                                                "total heat = this x the flow meshes' surface area. For a pool fire use a plane "
                                                "(a box also burns on its sides and bottom). The default is the 1 m propane pool "
                                                "fire of the FDS pool3d case")
    diffusion_heat_of_combustion: FloatProperty(name="Heat of Combustion", default=46.007, min=0.1, soft_max=100.0,
                                                description="Energy released per kg of fuel burned, in MJ/kg. Propane is 46")
    diffusion_air_fuel_ratio: FloatProperty(name="Air/Fuel Ratio", default=15.592, min=0.1, soft_max=40.0,
                                            description="Kilograms of air needed to burn 1 kg of fuel completely (stoichiometric). Propane is 15.6")
    diffusion_radiative_fraction: FloatProperty(name="Radiative Fraction", default=0.29, min=0.0, max=0.99,
                                                description="Share of the released heat that leaves as radiation, so it does not warm the gas. "
                                                            "A local loss in the burning cells, not a radiation transport solve: "
                                                "nothing is lit or heated by it")
    diffusion_soot_yield: FloatProperty(name="Soot Yield", default=0.01, min=0.0, soft_max=0.2,
                                        description="Kilograms of smoke made per kg of fuel burned. Propane is about 0.01, "
                                                    "sooty fuels such as heptane 0.037")
    use_viscosity: BoolProperty(name="Viscosity", default=False,
                                description="Makes the liquid thick and slow, like honey or lava. Takes longer to bake.")
    viscosity_value: FloatProperty(name="Strength", default=0.05, min=0.0, max=10.0, precision=4,
                                   description="How thick the liquid is. Higher is thicker, like honey instead of water.")
    viscosity_kinematic: FloatProperty(name="Viscosity", default=0.01, min=0.0, soft_max=1.0, max=100.0, precision=6,
                                       step=0.01,
                                       description="How thick the liquid is, as a kinematic viscosity in m\u00b2/s "
                                                   "(Real-World Units). Water 0.000001, olive oil 0.0001, honey about 0.005. "
                                                   "Values below about 0.001 look like water at normal resolutions")
    viscosity_first: BoolProperty(name="Calm Walls", default=False,
                                  description="Thickens the liquid before gravity pulls on it, so thick liquid resting in a "
                                              "container no longer creeps up the walls. Off matches Blender.")
    use_diffusion: BoolProperty(name="Diffusion", default=False,
                                description="Adds real-world thickness (Base x 10^-Exponent m²/s) as an extra diffusion step. "
                                            "Viscosity Strength still applies on top; lower it to let Base and Exponent dominate. "
                                            "Exact m²/s with Real-World Units on; off matches Blender, which applies 2.5 times the value.")
    viscosity_base: FloatProperty(name="Base", default=1.0, min=0.0, max=10.0,
                                  description="The first number of the thickness: Base x 10 to the power of minus Exponent.")
    viscosity_exponent: IntProperty(name="Exponent", default=6, min=0, max=10,
                                    description="The power of ten of the thickness. A smaller number is thicker (water is about 1 x 10^-6).")
    surface_tension: FloatProperty(name="Surface Tension", default=0.0, min=0.0, max=10.0, soft_max=1.0,
                                   precision=3, unit="NONE",
                                   description="Pulls the liquid surface together, so small drops and thin streams round off. "
                                               "In N/m: water is 0.072. Only visible at small scales (a few cm) or with higher "
                                               "values. High Quality only. Bakes take much longer (smaller time steps).")
    use_liquid_colour: BoolProperty(name="Liquid Color", default=False,
                                    description="Give each Liquid and Inflow object its own color, so liquids of different "
                                                "color swirl together (milk into coffee, paint). The liquid mesh gets a Col "
                                                "attribute and a material that shows it. Uses more particles: they fill the "
                                                "whole liquid instead of a band near the surface.")
    liquid_colour_diffusion: FloatProperty(name="Color Blending", default=0.0, min=0.0, soft_max=50.0,
                                           description="How fast neighbouring colors blend into each other, per second. "
                                                       "0 keeps the swirls sharp; higher values mix them into an even color.")
    output_particles: BoolProperty(name="Write Particles", default=False,
                                   description="Also save the liquid particles for every frame (particles_####.ply), e.g. for a point cloud in Geometry Nodes. Not needed for the liquid surface or to resume; takes 3-6x the disk space of the surface.")
    use_spray_particles: BoolProperty(name="Spray", default=False,
                                      description="Add droplets that fly off the liquid when it splashes.")
    use_foam_particles: BoolProperty(name="Foam", default=False,
                                     description="Add foam that floats on top of the liquid.")
    use_bubble_particles: BoolProperty(name="Bubbles", default=False,
                                       description="Add bubbles that form under the water and rise up.")
    particle_scale: IntProperty(name="Upres", default=1, min=1, max=4,
                                description="How much finer the spray, foam and bubble particles are placed than the simulation. Higher uses more memory.")
    sndparticle_boundary: EnumProperty(name="Boundary", default="DELETE",
                                       items=[("DELETE", "Delete", "Remove them."),
                                              ("PUSHOUT", "Push Out", "Push them back out of the obstacle.")], description="What happens to spray, foam and bubbles that touch an obstacle.")
    sndparticle_antitunneling: EnumProperty(
        name="Thin Walls", default="AUTO",
        items=[("OFF", "Off", "Fast particles can jump through thin obstacles, as in Blender."),
               ("AUTO", "Auto", "Check the path of each particle in steps of half a cell, so none passes through a thin obstacle. Only fast particles cost extra time."),
               ("FIXED", "Fixed Steps", "Check a fixed number of points along each particle's path, as Mantaflow does.")],
        description="Stop spray, foam and bubbles passing through thin obstacles. Only used in High Quality; Classic always behaves like Blender.")
    sndparticle_antitunnel_steps: IntProperty(
        name="Steps", default=4, min=2, max=16,
        description="How many points along each particle's path are checked for an obstacle when Thin Walls is Fixed Steps.")
    sndparticle_sampling: EnumProperty(
        name="Sampling", default="MULTIPLE",
        items=[("SINGLE", "Single", "One spot per cell, as in Blender. Fewer particles, in blocks the size of a cell."),
               ("MULTIPLE", "Multiple", "Eight spots per cell, so particles follow the splash more smoothly. The sampling rates are scaled down automatically, so you get about the same number of particles as Single, but smoother.")],
        description="How many places in each cell can throw off particles. Only used in High Quality; Classic always behaves like Blender.")
    sndparticle_potential_radius: IntProperty(name="Potential Radius", default=2, min=1, max=4,
                                              description="How far around each spot, in cells, the liquid is checked when deciding whether to make particles.")
    sndparticle_potential_min_wavecrest: FloatProperty(name="Wave Crest Min", default=2.0, min=0.0, max=1000.0,
                                                       description="A wave must be at least this sharp to throw off any spray or foam.")
    sndparticle_potential_max_wavecrest: FloatProperty(name="Wave Crest Max", default=8.0, min=0.0, max=1000.0,
                                                       description="A wave this sharp or sharper throws off the most particles.")
    sndparticle_potential_min_trappedair: FloatProperty(name="Trapped Air Min", default=5.0, min=0.0, max=1000.0,
                                                        description="At least this much air must get trapped under the surface before bubbles appear.")
    sndparticle_potential_max_trappedair: FloatProperty(name="Trapped Air Max", default=20.0, min=0.0, max=1000.0,
                                                        description="This much trapped air or more makes the most bubbles.")
    sndparticle_potential_min_energy: FloatProperty(name="Energy Min", default=1.0, min=0.0, max=1000.0,
                                                    description="The liquid must move at least this fast before it makes particles.")
    sndparticle_potential_max_energy: FloatProperty(name="Energy Max", default=5.0, min=0.0, max=1000.0,
                                                    description="Liquid moving this fast or faster makes the most particles.")
    sndparticle_sampling_wavecrest: IntProperty(name="Wave Crest Sampling", default=200, min=0, max=10000,
                                                description="How many particles each wave crest makes. About half of Blender's amount comes out when Volume Correction is on; raise this to match.")
    sndparticle_sampling_trappedair: IntProperty(name="Trapped Air Sampling", default=40, min=0, max=10000,
                                                 description="How many bubbles trapped air makes.")
    sndparticle_bubble_buoyancy: FloatProperty(name="Bubble Buoyancy", default=0.5, min=0.0, max=100.0,
                                               description="How quickly bubbles rise up through the liquid.")
    sndparticle_bubble_drag: FloatProperty(name="Bubble Drag", default=0.6, min=0.0, max=100.0,
                                           description="How strongly the moving liquid carries the bubbles along.")
    sndparticle_life_min: FloatProperty(name="Life Min", default=10.0, min=0.0, max=10000.0,
                                        description="The shortest time a particle lives before it disappears, in Blender's liquid time units: 1 unit is about 10 frames at 24 fps (10 lasts about 96 frames).")
    sndparticle_life_max: FloatProperty(name="Life Max", default=25.0, min=0.0, max=10000.0,
                                        description="The longest time a particle lives before it disappears, in Blender's liquid time units: 1 unit is about 10 frames at 24 fps (25 lasts about 240 frames).")
    sndparticle_max: IntProperty(name="Max Particles", default=10_000_000, min=0,
                                 description="Most spray, foam and bubble particles alive at once (0 = no limit). Past it, the ones closest to the end of their life are removed. Each particle costs 24 bytes per frame on disk, so 10 million is about 240 MB per frame.")
    sndparticle_width: FloatProperty(name="Point Width", default=0.01, min=0.0001, max=1.0, subtype="DISTANCE",
                                     description="Size of each particle point in the exported USD file, in metres.")
    mesh_generator: EnumProperty(name="Mesh Generator", default="ANISOTROPIC", update=_generator_updated,
                                 items=[("ANISOTROPIC", "High Quality", "Flatter, smoother surfaces, thin splash sheets and fewer blobby drops. Not in Blender."),
                                        ("IMPROVED", "Final", "Smooth surface. Slower, nicer (Blender's Final)."),
                                        ("UNION", "Fast", "Lumpy surface made of overlapping balls. Faster (Blender's Fast).")], description="How the liquid surface is built from the particles.")
    mesh_scale: IntProperty(name="Mesh Upres", default=2, min=1, max=4,
                            description="How much finer the liquid surface is than the simulation. Higher gives smoother detail but uses more memory.")
    mesh_particle_radius: FloatProperty(name="Particle Radius", default=RADIUS_HIGH_QUALITY, min=0.0, max=10.0,
                                        description="Size of the particles when building the surface: a value of 1 is a radius of about 0.87 cells of the surface grid (see Mesh Upres). Bigger thickens the surface and smooths out small bumps.")
    mesh_smoothen_pos: IntProperty(name="Smoothing Positive", default=1, min=0, max=100,
                                   description="How many times to smooth bumps that stick out of the surface.")
    mesh_smoothen_neg: IntProperty(name="Smoothing Negative", default=1, min=0, max=100,
                                   description="How many times to smooth dents that go into the surface.")
    mesh_smoothen_final: IntProperty(name="Final Smoothing", default=0, min=0, max=100,
                                     description="How many times to smooth the finished surface. Removes the small ripples "
                                                 "and pits that real liquids lose to surface tension; the surface rises slightly "
                                                 "(about one mesh cell at 30). 0 is off. Not in Blender.")
    min_island_cells: IntProperty(name="Remove Small Islands", default=0, min=0, max=100000,
                                  description="Deletes loose pieces of liquid smaller than this many simulation cells, "
                                              "once per frame, so a stray drop that breaks off a pour does not fall and "
                                              "land as a lone blob. 0 is off. Not in Blender.")
    max_air_void_cells: IntProperty(name="Fill Air Pockets", default=0, min=0, max=1000000,
                                    description="Fills air pockets closed in by liquid, up to this many simulation "
                                                "cells, in the mesh only, so gaps between particles where a pour lands "
                                                "do not show as bubbles that pop up for a frame or two. 0 is off. "
                                                "Not in Blender.")
    mesh_concave_upper: FloatProperty(name="Concavity Upper", default=3.5, min=0.0, max=10.0,
                                      description="How strongly sharp inward corners in the surface are rounded off (upper limit).")
    mesh_concave_lower: FloatProperty(name="Concavity Lower", default=0.4, min=0.0, max=10.0,
                                      description="How strongly sharp inward corners in the surface are rounded off (lower limit).")
    mesh_wall_contact: BoolProperty(name="Wall Contact", default=False,
                                    description="Let the liquid surface meet walls and obstacles instead of stopping just short "
                                                "of them, which shows as a seam along glass. Not in Blender.")
    liquid_threshold: FloatProperty(name="Mesh Threshold", default=0.0, soft_min=-0.1, soft_max=0.1,
                                    description="Moves the liquid surface slightly in or out. 0 is the exact surface.")
    liquid_adaptivity: FloatProperty(name="Mesh Adaptivity", default=0.0, min=0.0, max=1.0,
                                     description="Uses fewer polygons on flat parts of the liquid surface. Higher is lighter but less detailed.")
    resolution_max: IntProperty(name="Resolution Divisions", default=32, min=6, soft_max=512,
                                description="How finely the domain is divided along its longest side. Higher gives more detail but needs much more memory and time.")
    preview_resolution: IntProperty(name="Preview Resolution", default=64, min=16, max=256,
                                    description="Resolution Divisions used by Live Preview, never above the bake's own. Higher shows more detail but answers edits more slowly.")
    use_2d: BoolProperty(name="2D", default=False,
                         description="Simulate a flat slice instead of a 3D volume: faster, good for testing. Gas only, and the domain's Y size is ignored.")
    time_scale: FloatProperty(name="Speed", default=1.0, min=0.0001, soft_max=10.0,
                              description="Speed of the simulation. Below 1 gives slow motion, above 1 speeds it up.")
    cfl_condition: FloatProperty(name="CFL Number", default=4.0, min=0.0, soft_max=10.0,
                                 description="How far the fluid may move in one step, in cells. Lower is more stable but slower; higher is faster but can go wrong.")
    timesteps_min: IntProperty(name="Min Substeps", default=1, min=1, soft_max=10,
                               description="The fewest calculation steps used per frame.")
    timesteps_max: IntProperty(name="Max Substeps", default=4, min=1, soft_max=10,
                               description="The most calculation steps used per frame. Raise it for fast action; it makes the bake slower.")
    gravity: FloatVectorProperty(name="Gravity", default=(0.0, 0.0, -9.81), subtype="ACCELERATION",
                                 description="Gravity used for this fluid when the scene's own gravity is turned off.")
    effector_weights: PointerProperty(type=OpenBillowWeights)
    # CODE-ADD-050: several domains in one scene, each with its own sources
    flow_collection: PointerProperty(name="Flow", type=bpy.types.Collection,
                                     description="Only Flow objects in this collection feed this domain. Use it when a "
                                                 "scene has more than one domain. Empty uses every Flow object in the scene.")
    obstacle_collection: PointerProperty(name="Obstacle", type=bpy.types.Collection,
                                         description="Only Obstacle and Guide objects in this collection affect this domain. "
                                                     "Empty uses every Obstacle and Guide object in the scene.")
    real_units: BoolProperty(name="Real-World Units", default=False,
                             description="Keep the look when the domain is resized: buoyancy becomes a multiple of gravity "
                                         "and liquid thickness a kinematic viscosity in m\u00b2/s, both independent of the "
                                         "domain size. Off matches Blender, where a bigger domain rises slower (smoke) or "
                                         "flows thicker (liquid) at the same values")
    alpha: FloatProperty(name="Density Buoyancy", default=1.0, soft_min=-5.0, soft_max=5.0,
                         description="How strongly dense smoke rises. Higher makes it climb faster; negative values make it "
                                     "sink (heavy gas, dry ice, ink). With Real-World Units: "
                                     "multiples of gravity per unit of density, the same at any domain size")
    beta: FloatProperty(name="Heat Buoyancy", default=1.0, soft_min=-5.0, soft_max=5.0,
                        description="How strongly hot smoke rises. Higher makes it climb faster. With Real-World Units: "
                                    "multiples of gravity per unit of heat, the same at any domain size")
    vorticity: FloatProperty(name="Vorticity", default=0.0, min=0.0, soft_max=2.0,
                             description="Adds swirling to the smoke. Higher gives more curls; with Quality on Classic, high values turn fast smoke grainy.")
    smooth_curls: BoolProperty(name="Smooth Curls", default=True,
                               description="High Quality only: smooths the swirling from Vorticity so fast smoke does not turn grainy. "
                                           "Turn it off for smoke that should break into round, billowing puffs (as before 0.8.0)")
    turbulence: FloatProperty(name="Turbulence", default=0.0, min=0.0, soft_max=10.0,
                              description="Random swirling pushes inside the smoke that break a plume into large rolling lobes. 0 turns it off.")
    turbulence_size: FloatProperty(name="Size", default=0.4, min=0.001, soft_max=5.0, subtype="DISTANCE", unit="LENGTH",
                                   description="Size of the largest swirls. Larger gives fewer, bigger lobes.")
    turbulence_speed: FloatProperty(name="Speed", default=1.0, min=0.0, soft_max=10.0,
                                    description="How fast the swirl pattern changes over time.")
    turbulence_octaves: IntProperty(name="Detail", default=2, min=1, max=4,
                                    description="Layers of smaller swirls added on top of the largest ones.")
    turbulence_edge: FloatProperty(name="Edge", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                   description="Where the swirls push hardest. 0: in dense smoke. 1: at thin, wispy edges, "
                                               "which spreads the plume wider and frays its outline.")
    # Ink (CODE-GAS-055)
    use_ink: BoolProperty(name="Ink", default=False,
                          description="Carry the smoke on particles so it keeps thin, sharp threads, like ink "
                                      "dropped in water. Use a negative Density Buoyancy so it sinks. Smoke "
                                      "flows only; not with High Resolution or 2D")
    ink_sampling: IntProperty(name="Particles", default=6, min=1, max=16, soft_max=8,
                              description="Particles per cell along each axis. More gives finer threads and "
                                          "uses more memory (6: 216 per full cell)")
    ink_upres: IntProperty(name="Output Detail", default=2, min=1, max=4,
                           description="The baked density is this many times finer than the simulation grid")
    ink_viscosity: FloatProperty(name="Liquid Viscosity", default=1e-6, min=0.0, soft_max=1e-4, precision=7,
                                 description="Kinematic viscosity of the liquid around the ink, m²/s (water "
                                             "0.000001). Keeps the flow smooth at glass scale; 0 turns it off")
    ink_irregularity: FloatProperty(name="Irregularity", default=0.0, min=0.0, soft_max=0.05, precision=4,
                                    unit="VELOCITY",
                                    description="Slight random motion in the water at the start. A perfectly "
                                                "still glass gives one smooth ring; this breaks it into lobes "
                                                "and falling fingers")
    ink_irregularity_size: FloatProperty(name="Swirl Size", default=0.0012, min=0.0001, soft_max=0.01,
                                         subtype="DISTANCE", unit="LENGTH", precision=4,
                                         description="Size of the random swirls in the water")
    use_dissolve_smoke: BoolProperty(name="Dissolve Smoke", default=False,
                                     description="Let the smoke fade away over time.")
    burning_rate: FloatProperty(name="Reaction Speed", default=0.75, min=0.01, max=4.0,
                                description="How fast the fuel burns. Higher gives shorter, quicker flames.")
    flame_smoke: FloatProperty(name="Smoke", default=1.0, min=0.0, max=8.0,
                               description="How much smoke the flames make.")
    flame_vorticity: FloatProperty(name="Vorticity", default=0.5, min=0.0, max=2.0,
                                   description="Adds swirling to the flames. Higher gives more flickering.")
    flame_ignition: FloatProperty(name="Minimum", default=1.5, min=0.5, max=5.0,
                                  description="The temperature at which the fuel starts to burn.")
    flame_max_temp: FloatProperty(name="Maximum", default=3.0, min=0.5, max=10.0,
                                  description="The hottest the flame can get.")
    quality: EnumProperty(name="Quality", default="HIGH", update=_quality_updated, items=[
        ("CLASSIC", "Classic", "Matches Blender. Smoke: fastest, swirls and fine detail fade out quickly. "
                               "Liquid: the surface snaps to whole cells in the pressure solve."),
        ("HIGH", "High Quality", "Smoke: keeps much more swirl and fine detail at the same resolution; each "
                                 "step takes about 1.7x as long and needs a little more memory. Liquid: "
                                 "the pressure solve sees the exact surface position (smoother waves), and thick "
                                 "liquids can fold and coil but bake slower")])
    fuel_look: EnumProperty(name="Fuel", default="NONE", items=[
        ("NONE", "Default", "The usual fire look: glow by temperature"),
        ("METHANOL", "Methanol", "Faint blue flame, no soot, no smoke"),
        ("ETHANOL", "Ethanol", "Spirits and burning alcohol: blue flame, no soot, no smoke"),
        ("ISOPROPYL", "Isopropyl / Acetone", "Blue base with some yellow soot glow at the tips"),
        ("KEROSENE", "Kerosene / Gasoline", "Bright yellow-orange soot flame over a small blue base, dark smoke. "
                                            "Needs Smoke above 0")],
        description="Flame light by fuel: a blue glow from the thin sheet where fuel burns (bands of CH and C2, "
                    "not a temperature colour) plus a yellow-orange glow from hot soot. The bake writes a "
                    "`reaction` grid for the blue part",
        update=_fuel_look_updated)
    reaction_shell: IntProperty(name="Blue Sheet Thickness", default=1, min=1, max=4,
                                description="Thickness of the blue burning sheet in cells either side of the fuel's "
                                            "edge. Higher is softer. Needs a re-bake")
    diffusion_look: EnumProperty(name="Flame Look", default="FIRE", items=[
        ("FIRE", "Fire", "Glow by temperature: for pool fires and torches"),
        ("CANDLE", "Candle", "Light only from soot, a blue base and a dark gap at the wick. The wick tip "
                             "height comes from a Candle Wick flow (else set it in Render Look). Needs a bake "
                             "made with this version")])
    fire_model: EnumProperty(name="Fire Model", default="MANTAFLOW", items=[
        ("MANTAFLOW", "Blender", "Matches Blender's own fire. Soft, blobby flames."),
        ("COMBUSTION", "Combustion", "Fuel burns only when hot enough, gives off heat, cools down and expands. Gives tongues and sharper flame tips."),
        ("FLAME_FRONT", "Flame Front (experimental)", "A sheet of fuel burns inward at a fixed speed. 3D only, "
                        "and does not work with Noise (upres) or Guiding."),
        ("DIFFUSION", "Diffusion Flame (experimental)", "Fuel gas leaves the emitter and burns where it mixes with "
                      "air (mixture fraction, as in FDS). Sized by heat output per area. Sit the emitter on "
                      "a solid object (pan, log, ground); air drawn in under the fuel makes it flicker too "
                      "fast. A 1 m pool puffs at 1.4-1.5 Hz, as real ones do. 3D only, "
                      "and does not work with Noise (upres) or Guiding.")])
    flame_speed: FloatProperty(name="Burn Speed", default=0.5, min=0.1, soft_max=2.0,
                               description="How fast the flame front eats into the fuel, in m/s. A teepee about 1 m "
                                           "tall or a 1 m pool fire both look right around 1.0.")
    use_air_viscosity: BoolProperty(name="Air Viscosity", default=True,
                                    description="Air viscosity, stronger in hot gas. Keeps small flames such as candles "
                                                "smooth and steady; has no visible effect on large fires.")
    fuel_kelvin: FloatProperty(name="Fuel Temperature", default=600.0, min=400.0, soft_max=900.0, subtype="TEMPERATURE", unit="TEMPERATURE",
                               description="Temperature in Kelvin of the unburned fuel gas, between Air Temperature and Flame Temperature.")
    flame_inject: FloatProperty(name="Fuel Inflow", default=0.05, min=0.0, soft_max=0.5,
                                description="Fuel gas inflow through the emitter outline, in m/s, feeding the burn as the front eats into it.")
    heat_release: FloatProperty(name="Heat Release", default=12.0, min=0.0, soft_max=40.0,
                                description="How much heat each bit of burning fuel gives off. Higher gives hotter, brighter flames.")
    cooling: FloatProperty(name="Cooling", default=12.0, min=0.0, soft_max=60.0,
                           description="How fast the hot gas cools down. Higher gives shorter flames with more distinct tips.")
    cooling_radiative: FloatProperty(name="Radiative Cooling", default=20.0, min=0.0, soft_max=100.0,
                                     description="Extra cooling that grows quickly with temperature, so the hottest gas loses heat fastest. Keeps flame cores from running away.")
    flame_spread: FloatProperty(name="Spread", default=0.0, min=0.0, soft_max=10.0,
                                description="How fast the flame moves on its own into unburned fuel next to it, in m/s. Lets a fireball grow from a small lit core. 0 turns it off: only fuel that is already hot burns.")
    flame_smoke_density: FloatProperty(name="Burnt Smoke", default=0.0, min=0.0, soft_max=3.0,
                                       description="Smoke density the burnt gas carries. Each burning cell darkens towards it as its fuel burns, so a growing fireball leaves a smoke plume as large as its burnt gas. 0 turns it off: only the Smoke amount per unit of fuel burned is added.")
    expansion: FloatProperty(name="Expansion", default=0.1, min=0.0, soft_max=1.0,
                             description="How much the gas swells as it burns. A little makes flames lively; above 1 they balloon sideways.")
    flame_kelvin: FloatProperty(name="Flame Temperature", default=1800.0, min=300.0, max=4000.0, subtype="TEMPERATURE", unit="TEMPERATURE",
                                description="Temperature in Kelvin written to the temperature grid at the hottest flame. Drives the Blackbody colour.")
    ambient_kelvin: FloatProperty(name="Air Temperature", default=293.0, min=0.0, max=1000.0, subtype="TEMPERATURE", unit="TEMPERATURE",
                                  description="Temperature in Kelvin of the unheated air.")
    disturbance: FloatProperty(name="Disturbance", default=60.0, min=0.0, soft_max=300.0,
                               description="Random pushes in the hot gas that break the flame into separate tongues. 0 turns it off.")
    disturbance_size: FloatProperty(name="Size", default=0.1, min=0.001, soft_max=1.0, subtype="DISTANCE", unit="LENGTH",
                                    description="Size of the random pushes. Small is fuzzy, large gives fewer, bigger tongues.")
    disturbance_rate: FloatProperty(name="Rate", default=4.0, min=0.0, soft_max=30.0,
                                    description="How many times per second the random pattern changes.")
    shredding: FloatProperty(name="Shredding", default=0.0, min=0.0, soft_max=40.0,
                             description="Tears the flame edge apart. Subtle in a rising flame; 0 is off.")
    use_noise: BoolProperty(name="High Resolution", default=False,
                            description="Adds fine swirling detail on a finer grid. Looks better, but is slower and needs more memory.")
    noise_upres: IntProperty(name="Upres", default=2, min=1, max=4,
                             description="How much finer the detail grid is than the simulation, in each direction.")
    noise_strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=10.0,
                                  description="How strong the added fine detail is.")
    noise_pos_scale: FloatProperty(name="Scale", default=2.0, min=0.0001, max=100.0,
                                   description="Size of the fine detail. Higher gives smaller, finer detail.")
    noise_time_anim: FloatProperty(name="Time", default=0.1, min=0.0001, max=10.0,
                                   description="How quickly the fine detail changes over time.")
    dissolve_speed: IntProperty(name="Time", default=5, min=1, soft_max=10000,
                                description="How many frames the smoke takes to dissolve. Lower is faster.")
    use_dissolve_smoke_log: BoolProperty(name="Slow", default=True,
                                         description="Smoke fades quickly at first and lingers at the end, instead of fading evenly.")
    use_collision_border_front: BoolProperty(name="Front", default=False,
                                             description="Make the front side of the domain a solid wall instead of letting the fluid leave.")
    use_collision_border_back: BoolProperty(name="Back", default=False,
                                            description="Make the back side of the domain a solid wall instead of letting the fluid leave.")
    use_collision_border_right: BoolProperty(name="Right", default=False,
                                             description="Make the right side of the domain a solid wall instead of letting the fluid leave.")
    use_collision_border_left: BoolProperty(name="Left", default=False,
                                            description="Make the left side of the domain a solid wall instead of letting the fluid leave.")
    use_collision_border_top: BoolProperty(name="Top", default=False,
                                           description="Make the top of the domain a solid ceiling instead of letting the fluid leave.")
    use_collision_border_bottom: BoolProperty(name="Bottom", default=False,
                                              description="Make the bottom of the domain a solid floor instead of letting the fluid leave.")
    samples_per_frame: IntProperty(name="Motion Samples", default=4, min=1, max=16,
                                   description="How many times per frame the movement of animated objects is checked. More copes better with fast-moving objects.")
    use_guide: BoolProperty(name="Guides", default=False,
                            description="Steer the fluid so it follows a guide movement, from Guide objects or from another domain's bake.")
    guide_alpha: FloatProperty(name="Weight", default=2.0, min=1.0, max=100.0,
                               description="How strongly the fluid is pulled along. Higher makes the fluid lag further behind the guide.")
    guide_beta: IntProperty(name="Size", default=5, min=1, max=50,
                            description="Size of the swirls the guide makes, in cells. Higher gives larger swirls.")
    guide_vel_factor: FloatProperty(name="Velocity Factor", default=2.0, min=0.0, max=100.0,
                                    description="Makes the guide movement stronger or weaker.")
    guide_source: EnumProperty(name="Velocity Source", default="EFFECTOR", items=[
        ("EFFECTOR", "Effector", "Guide objects in the scene."),
        ("DOMAIN", "Domain", "The finished bake of another OpenBillow domain (the Guide Parent).")], description="Where the guide movement comes from.")
    guide_parent: PointerProperty(name="Guide Parent", type=bpy.types.Object,
                                  poll=lambda self, ob: ob.openbillow.role == "DOMAIN" and ob != self.id_data,
                                  description="The domain whose finished bake guides this one. Bake that one first.")
    use_scene_range: BoolProperty(name="Scene Frame Range", default=True,
                                  description="Bake the scene's start-to-end frames. Turn off to pick your own range.")
    frame_start: IntProperty(name="Start", default=1, description="First frame to bake.")
    frame_end: IntProperty(name="End", default=250, description="Last frame to bake.")
    material: PointerProperty(name="Material", type=bpy.types.Material,
                              description="Material for the smoke or liquid. Presets set it. Empty uses the OpenBillow default.")
    cache_dir: StringProperty(name="Cache", subtype="DIR_PATH", default="", options={"PATH_SUPPORTS_BLEND_RELATIVE"},
                              description="Folder where the baked frames are saved. Empty uses a folder per domain next to the .blend file.")
    refresh_vdb: BoolProperty(name="Refresh VDB on Bake", default=True,
                              description="When a bake finishes, make Blender reload the baked files. Needed after baking again over old frames.")


class OpenBillowFlow(PropertyGroup):
    behavior: EnumProperty(name="Flow Behavior", default="GEOMETRY", items=[
        ("GEOMETRY", "Liquid", "Starts out as liquid: fills this shape on the first frame."),
        ("INFLOW", "Inflow", "Keeps pouring new liquid in."), ("OUTFLOW", "Outflow", "Drains away any liquid that touches it.")], description="What this object does to the liquid.")
    liquid_colour: FloatVectorProperty(name="Color", subtype="COLOR", size=3, default=(1.0, 1.0, 1.0),
                                       min=0.0, max=1.0,
                                       description="Color of this object's liquid. Used when the domain has Liquid Color on.")
    liquid_surface_distance: FloatProperty(name="Surface Emission", default=0.0, min=0.0, max=10.0,
                                           description="How far from the surface, in cells, liquid is made. 0 is right at the surface.")
    use_initial_velocity: BoolProperty(name="Initial Velocity", default=False,
                                       description="Give the new liquid, smoke or fire a starting speed and direction.")
    velocity_factor: FloatProperty(name="Source", default=1.0, min=0.0, max=100.0,
                                   description="How much of the object's own movement the new liquid or smoke picks up. 1 is all of it.")
    velocity_normal: FloatProperty(name="Normal", default=0.0, min=-100.0, max=100.0,
                                   description="Speed at which the liquid or smoke is pushed straight out of the object's surface.")
    velocity_coord: FloatVectorProperty(name="Initial", default=(0.0, 0.0, 0.0), subtype="VELOCITY",
                                        description="Starting speed and direction of the new liquid or smoke, in metres per second.")
    flow_type: EnumProperty(name="Flow Type", default="SMOKE", items=[
        ("SMOKE", "Smoke", "Smoke only."), ("FIRE", "Fire", "Fire only."), ("BOTH", "Fire + Smoke", "Fire and smoke.")], description="What this object produces.")
    fuel_amount: FloatProperty(name="Flame Rate", default=1.0, min=0.0, max=5.0,
                               description="How much fuel the source makes. More fuel gives bigger, longer-burning flames.")
    fuel_noise: BoolProperty(name="Fuel Texture", default=False,
                             description="Make the fuel patchy with a noise pattern, so the base of a flame breaks up and an explosion burns unevenly.")
    fuel_noise_size: FloatProperty(name="Size", default=0.25, min=0.001, soft_max=5.0, subtype="DISTANCE",
                                   description="Size of the patches of more and less fuel.")
    fuel_noise_detail: IntProperty(name="Detail", default=2, min=0, max=8,
                                   description="Adds smaller patches inside the big ones. 0 gives smooth blobs.")
    fuel_noise_min: FloatProperty(name="Min", default=0.0, min=0.0, soft_max=5.0,
                                  description="Flame Rate is multiplied by this where the pattern is lowest. 0 leaves gaps with no fuel.")
    fuel_noise_max: FloatProperty(name="Max", default=2.0, min=0.0, soft_max=5.0,
                                  description="Flame Rate is multiplied by this where the pattern is highest. The average is about halfway between Min and Max.")
    fuel_noise_speed: FloatProperty(name="Speed", default=0.5, min=0.0, soft_max=5.0,
                                    description="How fast the pattern changes over time. 0 keeps it still.")
    ink_colour_id: IntProperty(name="Ink Colour", default=0, min=0, max=7,
                               description="Which colour of ink this drop is (0 to 7). The bake writes one grid per colour, "
                                           "ink_1 to ink_7 (colour 0 is whatever is left of the density), so the "
                                           "material can colour each one. Ink domains only; inks of every colour "
                                           "share one flow and push each other")
    ignite_core: FloatProperty(name="Ignite Core", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                               description="Heat only a core of this flow (this fraction of its size, from the centre). The core emits through its whole volume. The rest starts cold and the domain's Spread lights it, so a fireball grows from the middle. 0 heats the whole flow.")
    # CODE-SOL-026: burn on a liquid bake's surface (pool fire)
    liquid_source: PointerProperty(name="Liquid Source", type=bpy.types.Object,
                                   poll=lambda self, ob: ob.openbillow.role == "DOMAIN"
                                   and ob.openbillow.domain.domain_type == "LIQUID",
                                   description="Burn on top of this liquid domain's bake, like spilled alcohol. Bake the liquid first. Fuel comes from a thin layer over the liquid and follows it as it spreads; this object's own shape is not used, only its position as the ignition point.")
    liquid_band: FloatProperty(name="Layer", default=0.05, min=0.001, soft_max=0.5, unit="LENGTH",
                               description="Height of the fuel layer over the liquid. At least one domain cell is used.")
    ignite_frame: IntProperty(name="Ignite Frame", default=1, min=0,
                              description="Frame the liquid catches fire. Nothing burns before it.")
    ignite_radius: FloatProperty(name="Ignite Radius", default=0.0, min=0.0, soft_max=5.0, unit="LENGTH",
                                 description="Size of the burning circle around this object at the ignite frame. With Radius and Speed both 0 the whole liquid catches fire at once.")
    ignite_speed: FloatProperty(name="Front Speed", default=0.0, min=0.0, soft_max=5.0, unit="VELOCITY",
                                description="How fast the burning circle grows, in metres per second. Real alcohol pool fires spread at roughly 0.5 to 2 m/s.")
    ignite_warmup: FloatProperty(name="Warm-up", default=0.0, min=0.0, soft_max=10.0, unit="TIME_ABSOLUTE",
                                 description="Seconds a freshly lit part of the pool takes to burn at full strength. It starts at 15 percent, a low thin flame, and grows as the liquid heats up. 0 burns at full strength at once.")
    film_rate: FloatProperty(name="Rate", default=0.05, min=0.0, soft_max=1.0, max=100.0, precision=3,
                             description="Thin film: litres per second poured onto the floor under this object "
                                         "(most where the object is deepest)")
    use_emit_range: BoolProperty(name="Limit Emission", default=False,
                                 description="Only make smoke or fire between two frames. A short burst makes an explosion.")
    emit_start: IntProperty(name="Start", default=1, description="First frame it emits.")
    emit_end: IntProperty(name="End", default=1, min=1, description="Last frame it emits.")
    density: FloatProperty(name="Density", default=1.0, min=0.0, max=1.0,
                           description="How thick the smoke it makes is.")
    temperature: FloatProperty(name="Temperature", default=1.0, min=-5.0, max=5.0,
                               description="How hot the smoke or fire it makes is. Hotter rises faster.")
    surface_distance: FloatProperty(name="Surface Emission", default=1.5, min=0.0, max=10.0,
                                    description="How far from the surface, in cells, smoke is made. Higher gives a thicker source.")
    volume_density: FloatProperty(name="Volume Emission", default=0.0, min=0.0, max=1.0,
                                  description="How much smoke is made inside the object, not only on its surface.")
    use_plane_init: BoolProperty(name="Is Planar", default=False,
                                 description="Tick for a flat object such as a plane, which has no inside, so it is treated as a surface only.")
    # CODE-ADD-034: a candle wick built at bake time in place of this object's mesh
    use_wick: BoolProperty(name="Candle Wick", default=False,
                           description="Replace this object's shape with a candle wick standing up from its origin "
                                       "(the top of the wax). The lower part is a cold solid, the rest gives off fuel. "
                                       "For the Diffusion fire model.")
    wick_diameter: FloatProperty(name="Wick Diameter", default=0.0012, min=0.0001, soft_max=0.01,
                                 subtype="DISTANCE", unit="LENGTH", precision=4,
                                 description="Thickness of the wick.")
    wick_length: FloatProperty(name="Wick Length", default=0.003, min=0.0005, soft_max=0.03,
                               subtype="DISTANCE", unit="LENGTH", precision=4,
                               description="How far the wick stands above the wax. A longer wick gives a taller "
                                           "flame; long wicks flicker.")
    wick_burning: FloatProperty(name="Burning Length", default=0.0, min=0.0, soft_max=0.03,
                                subtype="DISTANCE", unit="LENGTH", precision=4,
                                description="How much of the top of the wick gives off fuel. 0 works it out from "
                                            "the wick's size (Sunderland 2011).")
    wick_curl: FloatProperty(name="Wick Curl", default=0.0, soft_min=-0.01, soft_max=0.01,
                             subtype="DISTANCE", unit="LENGTH", precision=4,
                             description="How far the tip bends off to the side, along the object's X axis.")
    wick_square: BoolProperty(name="Square Wick", default=False,
                              description="A square section instead of a round one.")
    use_wick_rate: BoolProperty(name="Heat Release from Wick", default=True,
                                description="Set the domain's Heat Release Rate from the wick's size, as a real "
                                            "paraffin candle burns (Sunderland 2011). Untick to use the domain's value.")


def _wet_update(self, context):
    """Rebuild the wet-surface films when a setting changes (the simulation cache needs a re-bake)."""
    try:
        from . import wet_surface
        wet_surface.sync_scene(context.scene)
    except Exception as e:  # never break the property edit
        print("OpenBillow: wet surface update failed:", e)


class OpenBillowObstacle(PropertyGroup):
    surface_distance: FloatProperty(name="Thickness", default=0.0, min=0.0, max=10.0,
                                    description="Makes the obstacle thicker by this many cells. 0 is its exact shape.")
    use_plane_init: BoolProperty(name="Is Planar", default=False,
                                 description="Tick for a flat object such as a plane, which has no inside, so it is treated as a surface only.")
    # Wet surface (CODE-ADD-035, render only, addon/wet_surface.py)
    use_wet_surface: BoolProperty(name="Wet Surface", default=False, update=lambda s, c: _wet_update(s, c),
                                  description="Leaves a thin film of liquid on this obstacle where the liquid has been, "
                                              "which drains away over the Drain Time (the coating on a swirled wine glass). "
                                              "Render only: the film is far thinner than a simulation cell. Not in Blender.")
    wet_colour: FloatVectorProperty(name="Film Colour", subtype="COLOR", size=3, default=(0.8, 0.12, 0.25), min=0.0, max=1.0,
                                    update=lambda s, c: _wet_update(s, c),
                                    description="Colour the film tints what is seen through it.")
    wet_opacity: FloatProperty(name="Film Strength", default=0.55, min=0.0, max=1.0, update=lambda s, c: _wet_update(s, c),
                               description="How strongly the film tints. 0 shows nothing.")
    wet_thickness: FloatProperty(name="Film Offset", default=0.00025, min=0.0, max=0.01, subtype="DISTANCE", unit="LENGTH",
                                 update=lambda s, c: _wet_update(s, c),
                                 description="How far the film sits off the obstacle's surface, on the liquid side.")
    wet_drain_time: FloatProperty(name="Drain Time", default=4.0, min=0.0, max=600.0, subtype="TIME_ABSOLUTE",
                                  update=lambda s, c: _wet_update(s, c),
                                  description="Seconds for the film to fade to about a third after the liquid leaves.")


class OpenBillowGuide(PropertyGroup):
    guide_mode: EnumProperty(name="Guide Mode", default="OVERRIDE", items=[
        ("OVERRIDE", "Override", "Use this object's movement as it is."),
        ("AVERAGED", "Averaged", "Use half of this object's movement."),
        ("MAXIMUM", "Maximize", "Use the strongest part of the movement."),
        ("MINIMUM", "Minimize", "Use none of it: no guidance.")], description="How this object's movement is used to steer the fluid.")
    velocity_factor: FloatProperty(name="Velocity Factor", default=1.0, min=-100.0, max=100.0,
                                   description="Makes this object's movement a stronger or weaker guide.")
    surface_distance: FloatProperty(name="Surface Thickness", default=0.0, min=0.0, max=10.0,
                                    description="Makes the guide thicker by this many cells. 0 is its exact shape.")
    use_plane_init: BoolProperty(name="Is Planar", default=False,
                                 description="Tick for a flat object such as a plane, which has no inside, so it is treated as a surface only.")


class OpenBillowObject(PropertyGroup):
    role: EnumProperty(name="Type", default="NONE", items=[
        ("NONE", "None", "Not part of the simulation."), ("DOMAIN", "Domain", "The box the fluid is simulated in."),
        ("FLOW", "Flow", "Makes smoke, fire or liquid."), ("OBSTACLE", "Obstacle", "Blocks the fluid."),
        ("GUIDE", "Guide", "Its movement steers the fluid. It does not block it.")], description="What this object is in the fluid simulation.")
    domain: PointerProperty(type=OpenBillowDomain)
    flow: PointerProperty(type=OpenBillowFlow)
    obstacle: PointerProperty(type=OpenBillowObstacle)
    guide: PointerProperty(type=OpenBillowGuide)


class OpenBillowPreferences(AddonPreferences):
    bl_idname = __package__

    cache_root: StringProperty(name="Cache Root", subtype="DIR_PATH", default="", options={"PATH_SUPPORTS_BLEND_RELATIVE"},
                               description="Folder where baked frames are saved, one subfolder per domain. Empty puts them next to the .blend file.")
    device_mode: EnumProperty(name="Device", default="AUTO", description="Where bakes run. Auto picks the fastest option that fits in memory.", items=[
        ("AUTO", "Auto", "Bake on the graphics card; when it does not fit, page through system RAM (about 2x slower), else use the CPU"),
        ("GPU", "GPU", "Always bake on the graphics card; refuse bakes that do not fit"),
        ("CPU", "CPU", "Always bake on the CPU. Much slower, but uses system RAM, so larger bakes fit")])
    device: StringProperty(name="GPU", default="",
                           description="Which graphics card to use, for example cuda:0. Empty uses the default one.")
    vram_limit_mb: IntProperty(name="VRAM Limit (MB)", default=0, min=0,
                               description="Refuse to start a bake that is estimated to need more graphics memory than this. 0 uses what the card has, minus 1 GB.")
    auto_update_check: BoolProperty(name="Check for updates at start-up", default=True,
                                    description="Look for a newer OpenBillow a few seconds after Blender starts, when online access is on. Sends the OpenBillow version, the Blender version and the system type.")
    device_total_mb: IntProperty(default=0, options={"HIDDEN"})
    device_name: StringProperty(default="", options={"HIDDEN"})

    support_key: StringProperty(name="Licence Key", subtype="PASSWORD", default="",
                                description="Your licence key from your purchase.")
    accept_terms: BoolProperty(name="I accept the Licence and Terms of Service", default=False,
                               description="Required to activate your licence key. Read the Licence and the Terms of Service on the OpenBillow website first (buttons above).")
    activated_for: StringProperty(default="", options={"HIDDEN"})  # activation.token() of the activated key + email + computer
    support_email: StringProperty(name="Email", default="",
                                  description="Where support replies. Your key is tied to the first email address you use with it.")
    support_description: StringProperty(name="Problem", default="", options={"SKIP_SAVE"},
                                        description="What went wrong, in a sentence or two.")
    support_attach_log: BoolProperty(name="Attach last bake log", default=True,
                                     description="Include the end of the bake log in your request. Your home folder name is hidden.")

    support_attach_errors: BoolProperty(name="Attach recent errors", default=True,
                                        description="Include the last 20 warnings and errors OpenBillow saw. Your home folder name is hidden.")

    support_issue_counts: StringProperty(default="{}", options={"HIDDEN"},
                                         description="How often each known problem was found since the last support request")

    def draw(self, context):
        from .flavor import STORE
        col = self.layout.column()
        col.prop(self, "cache_root")
        col.prop(self, "device_mode")
        sub = col.column()
        sub.enabled = self.device_mode != "CPU"
        sub.prop(self, "device")
        sub.prop(self, "vram_limit_mb")
        row = col.row()
        from . import ops
        if ops.warp_available():
            row.operator("openbillow.detect_gpu", icon="FILE_REFRESH")
            row.label(text=f"{self.device_name} ({self.device_total_mb} MB)" if self.device_total_mb
                      else "GPU not detected yet")
        else:
            if not STORE:
                sub = row.row()
                sub.enabled = bpy.app.online_access
                sub.operator("openbillow.install_warp", icon="IMPORT")
            row.label(text="GPU engine (Warp) not installed", icon="ERROR")
            if not STORE and not bpy.app.online_access:
                col.label(text="Online access is off (Preferences > System > Network).", icon="ERROR")
        from . import diagnostics
        box = self.layout.box()
        box.label(text="Bug reports", icon="ERROR")
        diagnostics.draw_report(box)
        box.prop(self, "support_attach_errors", text="Include recent OpenBillow warnings")
        if not STORE:
            from . import presets_online, support, updates
            support.draw_box(self.layout)
            presets_online.draw_box(self.layout)
            updates.draw_box(self.layout)

    def device_arg(self):
        """--device value for the CLI."""
        if self.device_mode == "CPU":
            return "cpu"
        if self.device_mode == "GPU":
            return self.device.strip() or "cuda"
        return "auto:" + self.device.strip() if self.device.strip() else "auto"

    def limit_mb(self):
        from .openbillow import estimate
        if self.vram_limit_mb:
            return float(self.vram_limit_mb)
        if self.device_total_mb:
            return estimate.default_limit_mb(self.device_total_mb * 2**20)
        return None


def prefs():
    return bpy.context.preferences.addons[__package__].preferences


_classes = (OpenBillowWeights, OpenBillowDomain, OpenBillowFlow, OpenBillowObstacle, OpenBillowGuide, OpenBillowObject,
            OpenBillowPreferences)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Object.openbillow = PointerProperty(type=OpenBillowObject)


def unregister():
    del bpy.types.Object.openbillow
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
