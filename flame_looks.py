# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuel flame looks: two light sources that real flames keep apart.

1. Chemiluminescence (blue). Excited radicals made in the thin sheet where fuel meets hot air emit in narrow
   bands: CH* at 431 nm (violet-blue) and C2* Swan bands at 470-516 nm (blue-green), the C2* share higher
   where the mixture is fuel-rich. This light is not thermal, so it is not a Blackbody colour. It comes from
   the bake's `reaction` grid (|grad fuel| where the gas is hot enough to burn; solver `reaction_shell`).
   It is pure emission: no density, so a clean alcohol flame stays clear and casts no shadow.
2. Incandescent soot (yellow-orange). Hot soot particles glow as grey bodies: Planck colour of the gas
   temperature, radiance ~ T^4. It comes from `temperature` (Kelvin) weighted by soot = `density` x the fuel's
   soot yield. The same soot absorbs light: as yield rises the plume turns visibly yellow, and where it cools
   below ~1000 K it no longer glows and reads as dark smoke.

Colours are linear Rec.709 emission values. Bright cores pass 1.0 on purpose: AgX (and ACES) roll the
blue toward cyan-white, as a camera does, instead of clipping to a flat neon blue.
"""
import bpy

# soot_yield: share of the sim's smoke that is optical soot (0 clean alcohols, ~0.25 isopropyl/acetone,
# ~0.85 kerosene/gasoline/wood; after Tewarson's soot yields, ethanol 0.008, isopropanol 0.015,
# kerosene 0.042 g/g, scaled so heavy hydrocarbons reach ~1). blue: chemiluminescence brightness
# (methanol burns dimmest: few C-C bonds, little C2*). rich: how far the colour moves toward C2* cyan.
FUELS = {
    "METHANOL": dict(soot_yield=0.0, blue=0.6, rich=0.15),
    "ETHANOL": dict(soot_yield=0.0, blue=1.0, rich=0.35),
    "ISOPROPYL": dict(soot_yield=0.25, blue=1.0, rich=0.5),
    "KEROSENE": dict(soot_yield=0.85, blue=0.7, rich=0.6),
}
CH_STAR = (0.015, 0.09, 1.0, 1.0)   # 431 nm CH* band, linear RGB
C2_STAR = (0.04, 0.42, 1.0, 1.0)    # 470-516 nm C2* Swan bands, linear RGB
BLUE_GAIN = 12.0                    # reaction (fuel per cell, ~0.01-0.3) to emission strength
SOOT_GAIN = 12000.0                 # soot glow at 2000 K; COMBUSTION smoke density is ~0.01-0.05
SOOT_MASK = 400.0                   # soot density x yield at which the blue bands are swamped (1/x)
SMOKE_GAIN = 300.0                  # absorption per unit soot density (same density scale)


def material_name(fuel):
    return "OpenBillow %s Flame" % fuel.title()


def build(fuel, scale=1.0, force=False):
    """The flame material for one of FUELS. Its Value nodes (named as in ui.LOOK_NODES) stay editable in the
    Render Look panel without a re-bake."""
    p = FUELS[fuel]
    name = material_name(fuel) + (" x%g" % scale if scale != 1.0 else "")
    m = bpy.data.materials.get(name)
    if m and not force:
        return m
    m = m or bpy.data.materials.new(name)
    m["openbillow_generated"] = True
    m.use_nodes = True
    m.cycles.volume_interpolation = "CUBIC"  # smooth between voxels: no blocky edges on a thin sheet
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    def at(n):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = n
        return a.outputs["Fac"]

    def value(nm, v):
        n = nt.nodes.new("ShaderNodeValue")
        n.name = n.label = nm
        n.outputs[0].default_value = v
        return n.outputs[0]

    def op(o, a, b):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = o
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    def ramp(v, lo, hi):
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo, hi
        nt.links.new(v, n.inputs["Value"])
        return n.outputs["Result"]

    sc = value("Emission scale", scale)
    R, T, D, F = at("reaction"), at("temperature"), at("density"), at("flame")

    # -- 1. chemiluminescence: light ~ reaction rate in the sheet (CH*, C2* band colours, never Blackbody)
    # Fuel-rich pockets: Blender's `flame` is high where much fuel burns at once; there more C2* forms
    # relative to CH*, so the colour slides from 431 nm violet-blue toward 470-516 nm blue-green.
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value, mix.inputs["B"].default_value = CH_STAR, C2_STAR
    nt.links.new(op("MULTIPLY", ramp(F, 0.2, 0.9), value("Rich colour", p["rich"])), mix.inputs["Factor"])
    eb = nt.nodes.new("ShaderNodeEmission")
    eb.name = "Blue shader"
    nt.links.new(mix.outputs["Result"], eb.inputs["Color"])

    # -- 2. incandescent soot: Planck colour of T, radiance ~ (T / 2000 K)^4, no glow below ~1000 K
    soot = op("MULTIPLY", D, value("Soot yield", p["soot_yield"]))
    # Where soot has formed, its continuum outshines the narrow CH*/C2* bands (and absorbs them), so the blue
    # is seen only at the base of a sooty flame, before soot forms: blue x (1 - min(1, soot x SOOT_MASK)).
    clean = op("SUBTRACT", 1.0, op("MINIMUM", op("MULTIPLY", soot, SOOT_MASK), 1.0))
    blue = op("MULTIPLY", op("MULTIPLY", op("MULTIPLY", R, value("Chemiluminescence", p["blue"] * BLUE_GAIN)), sc), clean)
    nt.links.new(blue, eb.inputs["Strength"])
    tc = nt.nodes.new("ShaderNodeMapRange")  # Blackbody colour over the soot range 1000-2200 K
    tc.clamp = True
    tc.inputs["From Min"].default_value = tc.inputs["To Min"].default_value = 1000.0
    tc.inputs["From Max"].default_value = tc.inputs["To Max"].default_value = 2200.0
    nt.links.new(T, tc.inputs["Value"])
    bb = nt.nodes.new("ShaderNodeBlackbody")
    nt.links.new(tc.outputs["Result"], bb.inputs["Temperature"])
    t4 = op("POWER", op("DIVIDE", T, 2000.0), 4.0)
    glow = op("MULTIPLY", op("MULTIPLY", soot, t4), ramp(T, 900.0, 1100.0))
    es = nt.nodes.new("ShaderNodeEmission")
    es.name = "Soot shader"
    nt.links.new(bb.outputs["Color"], es.inputs["Color"])
    nt.links.new(op("MULTIPLY", op("MULTIPLY", glow, value("Soot glow", SOOT_GAIN)), sc), es.inputs["Strength"])

    # -- 3. soot absorbs (black), so a sooty plume shades itself and cooled soot reads as smoke; with
    # soot yield 0 the density is 0 and the volume is purely additive light.
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
    pv.inputs["Absorption Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    pv.inputs["Blackbody Intensity"].default_value = 0.0  # soot glow is channel 2
    pv.inputs["Density Attribute"].default_value = ""
    nt.links.new(op("MULTIPLY", soot, value("Smoke darkness", SMOKE_GAIN)), pv.inputs["Density"])

    a1 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(eb.outputs[0], a1.inputs[0])
    nt.links.new(es.outputs[0], a1.inputs[1])
    a2 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(a1.outputs[0], a2.inputs[0])
    nt.links.new(pv.outputs[0], a2.inputs[1])
    nt.links.new(a2.outputs[0], out.inputs["Volume"])
    return m
