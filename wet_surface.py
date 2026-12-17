# SPDX-License-Identifier: GPL-3.0-or-later
"""Wet surface (CODE-ADD-035): the thin film a liquid leaves on an obstacle after it moves away (the
coating and "legs" of swirled wine). Real films are 0.05-0.2 mm thick, far below a simulation cell, so
this is render-side only, generalised from the Red Wine scene of the Liquid pack:

- `<obstacle>_Wet`: an object that shares the obstacle's mesh, is parented to it (so it follows its
  animation) and is pushed `wet_thickness` out along the normals by a Geometry Nodes modifier;
- the modifier's simulation zone keeps `wet = max(wet * exp(-dt / drain), touching)`, where touching
  means within `reach` of the baked liquid mesh, and stores `now = touching`;
- its material tints (Transparent BSDF in the film colour plus a little sheen, broken into vertical
  streaks) where the surface is wet and no liquid is there now.

The simulation steps frame by frame. Rendering a whole animation in one session works without a bake;
a render that starts mid-shot (a farm chunk, a single frame) needs `bake()` first, which packs the
cache into the .blend."""
import bpy

GROUP = "OpenBillow Wet Surface"
SUFFIX = "_Wet"


def film_of(ob):
    o = bpy.data.objects.get(ob.name + SUFFIX)
    return o if o is not None and o.get("openbillow_wet_of") == ob.name else None


def _math(nt, op, a=None, b=None, clamp=False, kind="ShaderNodeMath"):
    nd = nt.nodes.new(kind)
    nd.operation = op
    if hasattr(nd, "use_clamp"):
        nd.use_clamp = clamp
    for k, v in ((0, a), (1, b)):
        if isinstance(v, (int, float)):
            nd.inputs[k].default_value = v
        elif v is not None:
            nt.links.new(v, nd.inputs[k])
    return nd.outputs[0]


def node_group():
    """The shared Geometry Nodes group: inputs Liquid (object), Thickness, Reach, Drain Time."""
    ng = bpy.data.node_groups.get(GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    it.new_socket("Liquid", in_out="INPUT", socket_type="NodeSocketObject")
    for name, val in (("Thickness", 0.00025), ("Reach", 0.0012), ("Drain Time", 4.0)):
        s = it.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value, s.min_value = val, 0.0
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, G = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    sp, nrm = N("GeometryNodeSetPosition"), N("GeometryNodeInputNormal")  # off the obstacle, into the liquid side
    sc = N("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    G(nrm.outputs[0], sc.inputs[0])
    G(gi.outputs["Thickness"], sc.inputs["Scale"])
    G(gi.outputs["Geometry"], sp.inputs["Geometry"])
    G(sc.outputs[0], sp.inputs["Offset"])
    oi = N("GeometryNodeObjectInfo")
    oi.transform_space = "RELATIVE"
    G(gi.outputs["Liquid"], oi.inputs["Object"])

    def touching():
        px, c = N("GeometryNodeProximity"), N("FunctionNodeCompare")
        px.target_element = "FACES"
        G(oi.outputs["Geometry"], px.inputs[0])
        c.data_type, c.operation = "FLOAT", "LESS_THAN"
        G(px.outputs["Distance"], c.inputs[0])
        G(gi.outputs["Reach"], c.inputs[1])
        return c.outputs[0]

    si, so = N("GeometryNodeSimulationInput"), N("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    G(sp.outputs[0], si.inputs[0])
    wa = N("GeometryNodeInputNamedAttribute")
    wa.data_type = "FLOAT"
    wa.inputs["Name"].default_value = "wet"
    rate = _math(ng, "DIVIDE", si.outputs["Delta Time"], _math(ng, "MAXIMUM", gi.outputs["Drain Time"], 1e-4))
    decay = _math(ng, "EXPONENT", _math(ng, "MULTIPLY", rate, -1.0))
    st = N("GeometryNodeStoreNamedAttribute")
    st.data_type = "FLOAT"
    st.inputs["Name"].default_value = "wet"
    G(si.outputs[1], st.inputs["Geometry"])
    G(_math(ng, "MAXIMUM", _math(ng, "MULTIPLY", wa.outputs["Attribute"], decay), touching()), st.inputs["Value"])
    G(st.outputs[0], so.inputs[1])
    st2 = N("GeometryNodeStoreNamedAttribute")
    st2.data_type = "FLOAT"
    st2.inputs["Name"].default_value = "now"
    G(so.outputs[0], st2.inputs["Geometry"])
    G(touching(), st2.inputs["Value"])
    G(st2.outputs[0], go.inputs[0])
    return ng


def material(name, colour, opacity):
    """Film material: transparent tint in `colour` (strength `opacity`) plus a little sheen where wet and
    no liquid is there now, broken into vertical streaks (object space, metres)."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    aw, an = N("ShaderNodeAttribute"), N("ShaderNodeAttribute")
    aw.attribute_name, an.attribute_name = "wet", "now"
    show = _math(nt, "MULTIPLY", aw.outputs["Fac"], _math(nt, "SUBTRACT", 1.0, an.outputs["Fac"]), clamp=True)
    tc, vm = N("ShaderNodeTexCoord"), N("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY"
    vm.inputs[1].default_value = (300.0, 300.0, 25.0)  # streaks a few mm apart, running down
    L(tc.outputs["Object"], vm.inputs[0])
    nz = N("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 1.0, 3.0
    L(vm.outputs[0], nz.inputs["Vector"])
    mr = N("ShaderNodeMapRange")
    for k, v in zip((1, 2, 3, 4), (0.35, 0.65, 0.35, 1.0)):
        mr.inputs[k].default_value = v
    L(nz.outputs["Fac"], mr.inputs[0])
    t = _math(nt, "MULTIPLY", show, mr.outputs[0])
    tn = N("ShaderNodeMix")
    tn.data_type = "RGBA"
    tn.inputs["A"].default_value, tn.inputs["B"].default_value = (1, 1, 1, 1), (*colour, 1)
    L(_math(nt, "MULTIPLY", t, opacity), tn.inputs["Factor"])
    tr, gl = N("ShaderNodeBsdfTransparent"), N("ShaderNodeBsdfGlossy")
    mx, out = N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    L(tn.outputs["Result"], tr.inputs["Color"])
    gl.inputs["Roughness"].default_value = 0.08
    L(_math(nt, "MULTIPLY", t, 0.06), mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1])
    L(gl.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])
    return m


def default_reach(domain_ob):
    """1.5 surface cells of the liquid domain: the liquid mesh stands off the walls by about one."""
    d = domain_ob.openbillow.domain
    size = max(domain_ob.dimensions) or 1.0
    return 1.5 * size / max(1, d.resolution_max) / max(1, d.mesh_scale)


def ensure(ob, liquid, reach):
    """Create or update the film object of obstacle `ob` against liquid mesh object `liquid`; -> the film."""
    e = ob.openbillow.obstacle
    fo = film_of(ob)
    if fo is None:
        fo = bpy.data.objects.new(ob.name + SUFFIX, ob.data)
        fo["openbillow_wet_of"] = ob.name
        for c in ob.users_collection:
            c.objects.link(fo)
    if fo.data is not ob.data:
        fo.data = ob.data
    fo.parent = ob
    fo.matrix_parent_inverse.identity()
    fo.location, fo.rotation_euler, fo.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
    fo.hide_render = fo.hide_viewport = False
    fo.visible_shadow = False
    fo.display_type = "WIRE"
    m = material("OpenBillow Wet " + ob.name, tuple(e.wet_colour), e.wet_opacity)
    if not fo.data.materials:  # a slot to link the film material to (the obstacle has none)
        fo.data.materials.append(None)
    for slot in fo.material_slots:  # the obstacle's own materials stay on the shared mesh
        slot.link = "OBJECT"
        slot.material = m
    md = fo.modifiers.get("OpenBillow Wet") or fo.modifiers.new("OpenBillow Wet", "NODES")
    md.node_group = node_group()
    md.bake_target = "PACKED"
    ids = {s.name: s.identifier for s in md.node_group.interface.items_tree
           if getattr(s, "in_out", "") == "INPUT"}
    for k, v in (("Liquid", liquid), ("Thickness", float(e.wet_thickness)),
                 ("Reach", float(reach + e.wet_thickness)), ("Drain Time", float(e.wet_drain_time))):
        _set_input(md, ids[k], v)
    fo.update_tag()
    return fo


def _set_input(md, ident, value):
    """A Geometry Nodes modifier input: Blender 5.2 has `properties.inputs.<id>.value`, older
    versions an ID property on the modifier."""
    inputs = getattr(getattr(md, "properties", None), "inputs", None)
    if inputs is not None and hasattr(inputs, ident):
        getattr(inputs, ident).value = value
    else:
        md[ident] = value


def remove(ob):
    fo = film_of(ob)
    if fo is not None:
        bpy.data.objects.remove(fo)


def sync_scene(scene, liquid=None, domain=None):
    """Bring every obstacle's film in line with its settings (create, update or remove). `liquid`/`domain`:
    the liquid mesh object and its domain; found in the scene when not given. -> films kept."""
    from . import ops
    doms = [domain] if domain is not None else [
        o for o in ops.scene_objects(scene, "DOMAIN") if o.openbillow.domain.domain_type == "LIQUID"]
    meshes = {d: liquid or bpy.data.objects.get(d.name + "_Liquid") for d in doms}
    uses = {d: set(ops.domain_objects(scene, d, "OBSTACLE")) for d in doms}
    films = []
    for ob in ops.scene_objects(scene, "OBSTACLE"):
        wet = ob.openbillow.obstacle.use_wet_surface
        dom = next((d for d in doms if ob in uses[d]), None)
        if wet and domain is not None and dom is None:
            continue  # another domain's obstacle (CODE-ADD-050)
        if wet and dom is not None and meshes[dom] is not None:
            films.append(ensure(ob, meshes[dom], default_reach(dom)))
        else:
            remove(ob)
    return films


def bake(context, films):
    """Bake (pack) the films' simulation caches over the scene range, so any frame renders on its own."""
    if not films:
        return 0
    with context.temp_override(selected_objects=films, active_object=films[0], object=films[0]):
        bpy.ops.object.simulation_nodes_cache_bake(selected=True)
    return len(films)
