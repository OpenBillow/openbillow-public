# SPDX-License-Identifier: GPL-3.0-or-later
"""Presets. A small free base pack ships inside the add-on (`presets_base/`, listed as "(base)").
The Scene Packs (gas, fire, liquid) are not shipped: Download/Update in the
Preferences fetches the packs the licence key owns from the Pipelineflow server, verifies
each file's sha256 and keeps each pack in its own subfolder `<pack>/` (with its own index.json)
of the user extension folder. The server decides who is entitled (CODE-API-024); the add-on
enforces nothing.

Preset file (`<name>.json`), format 1 (format 2 when the domain uses the COMBUSTION fire model,
format 3 when it uses FLAME_FRONT, format 4 when it uses DIFFUSION):
    {"format": 1, "name": "Campfire", "description": "...",
     "domain": {<OpenBillowDomain property>: value, "effector_weights": {...}},
     "flow": {<OpenBillowFlow property>: value},   # applied to every Flow object in the scene
                                                   # (ignite_core resets to 0 when not listed)
     "material": "OB Campfire",                     # optional, appended from materials.blend
     "recommended_resolution": 320}                 # optional: Resolution Divisions the look was tuned at
Unknown keys are ignored, so older add-ons can read newer presets."""
import json
import os

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import ops

FORMAT = 6  # 2: COMBUSTION fire model; 3: FLAME_FRONT; 4: DIFFUSION; 5: flame lit by the `soot` grid, Spread, Burnt Smoke, Ink; 6: Ink with an open side (older add-ons refuse a newer format)
MATERIALS = "materials.blend"
INDEX = "index.json"
SKIP = {"cache_dir", "refresh_vdb", "use_scene_range", "frame_start", "frame_end", "guide_parent", "material",
        "domain_type_borders", "preview_resolution"}
ROOT_OVERRIDE = None  # tests
_items = {"key": None, "items": []}  # enum items must stay referenced from Python


def folder(create=False):
    if ROOT_OVERRIDE:
        if create:
            os.makedirs(ROOT_OVERRIDE, exist_ok=True)
        return ROOT_OVERRIDE
    try:
        return bpy.utils.extension_path_user(__package__, path="presets", create=create)
    except (ValueError, KeyError):  # legacy add-on install, not an extension
        p = bpy.utils.user_resource("CONFIG", path="openbillow_presets", create=create)
        return p


_cache = {}  # key -> (time, value); 2 s, so redraws do not hit the disk


def clear_cache():
    _cache.clear()


def _cached(key, fn):
    import time
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < 2.0:
        return hit[1]
    val = fn()
    _cache[key] = (now, val)
    return val


def pack_id_ok(pack):
    """A pack id usable as a folder name and dropdown prefix ("gas", "fire", "liquid", or a later one)."""
    return (isinstance(pack, str) and 0 < len(pack) <= 32 and pack.isascii() and pack.isalnum()
            and pack.islower() and pack + "/" != BASE)


def installed():
    """-> {pack: local index dict} of the downloaded packs, or None when nothing is downloaded."""
    def read():
        root, out = folder(), {}
        try:
            names = sorted(os.listdir(root)) if root else []
        except OSError:
            names = []
        for pack in names:
            if not pack_id_ok(pack):
                continue
            try:
                with open(os.path.join(root, pack, INDEX), encoding="utf-8") as fh:
                    idx = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(idx, dict) and isinstance(idx.get("files"), list):
                out[pack] = idx
        return out or None
    return _cached("installed", read)


BASE_DIR = os.path.join(os.path.dirname(__file__), "presets_base")  # free base pack, ships in the add-on
BASE = "base/"  # dropdown id prefix of base presets


def base_names():
    def read():
        try:
            return sorted(f for f in os.listdir(BASE_DIR) if f.endswith(".json"))
        except OSError:
            return []
    return _cached("base", read)


def load(name):
    path = os.path.join(BASE_DIR, name[len(BASE):]) if name.startswith(BASE) else os.path.join(folder(), name)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---- applying and capturing ------------------------------------------------
def _settable(group):
    return {p.identifier: p for p in group.bl_rna.properties
            if p.identifier != "rna_type" and p.identifier not in SKIP}


FIRST = ("domain_type", "quality")
# not reset by Apply Preset: the user's own choice (Quality) or deliberately not part of a preset
KEEP = {"quality", "resolution_max"}


def _migrate(listed):
    """Gas presets saved before the air viscosity got its own property (CODE-ADD-029) list it
    as use_viscosity, which is the liquid checkbox; a gas domain has no liquid viscosity."""
    if listed.get("domain_type", "GAS") != "LIQUID" and "use_viscosity" in listed and "use_air_viscosity" not in listed:
        listed = {**listed, "use_air_viscosity": listed["use_viscosity"]}
        del listed["use_viscosity"]
    return listed


def _reset_unlisted(group, listed):
    """Property defaults for every settable property the preset does not list, so the
    result does not depend on what the domain was set to before."""
    for k, p in _settable(group).items():
        if k not in listed and k not in KEEP and p.type != "POINTER":
            group.property_unset(k)
    if "domain_type_borders" in group.bl_rna.properties:  # follows domain_type (props._domain_type_updated)
        group.property_unset("domain_type_borders")


def _assign(group, values):
    """Set the known properties; -> number of keys skipped (unknown or out of range)."""
    props, skipped = _settable(group), 0
    # keys with update callbacks go first, so a later key cannot be undone by them
    for k, v in sorted(values.items(), key=lambda kv: kv[0] not in FIRST):
        if k in SKIP:
            continue
        p = props.get(k)
        try:
            if p is None or p.is_readonly and p.type != "POINTER":
                raise TypeError
            if p.type == "POINTER":
                skipped += _assign(getattr(group, k), v)
            else:
                setattr(group, k, set(v) if p.type == "ENUM" and p.is_enum_flag else v)
        except (TypeError, ValueError, AttributeError):
            skipped += 1
    return skipped


def _capture(group):
    out = {}
    for k, p in _settable(group).items():
        v = getattr(group, k)
        if p.type == "POINTER":
            if p.fixed_type.identifier.startswith("OpenBillow"):
                out[k] = _capture(v)
        elif p.type in {"INT", "FLOAT", "BOOLEAN", "ENUM"}:
            if p.type == "ENUM" and p.is_enum_flag:
                v = sorted(v)
            elif p.type != "ENUM" and p.array_length:
                v = [round(x, 6) if isinstance(x, float) else x for x in v]
            elif isinstance(v, float):
                v = round(v, 6)
            out[k] = v
    return out


def _needs_format_6(d):
    """Ink particles leave through open sides only from the version after 0.7.0 (CODE-GAS-057); before, rising
    smoke on particles piles up under the open top."""
    return d.use_ink and not all(getattr(d, "use_collision_border_" + s)
                                 for s in ("front", "back", "left", "right", "top", "bottom"))


def _needs_format_5(d):
    """The look needs what add-ons before 0.7.0 do not have: the bake's `soot` grid (no flame would show), or
    Spread / Burnt Smoke (a core-lit fireball would not burn), or Ink."""
    if d.use_ink:
        return True
    if d.fire_model == "COMBUSTION":
        return d.flame_spread > 0 or d.flame_smoke_density > 0
    if d.fire_model != "DIFFUSION":
        return False
    nodes = d.material.node_tree.nodes if d.material and d.material.node_tree else ()
    return (d.diffusion_look == "CANDLE" and d.material is None) or any(
        n.type == "ATTRIBUTE" and n.attribute_name == "soot" for n in nodes)


def capture(context, name, description=""):
    """Preset dict from the active domain and the first Flow object (for authoring the pack)."""
    ob = ops.domain_of(context)
    d = ob.openbillow.domain
    fmt = 6 if _needs_format_6(d) else 5 if _needs_format_5(d) else 4 if d.fire_model == "DIFFUSION" else 3 if d.fire_model == "FLAME_FRONT" else 2 if d.fire_model == "COMBUSTION" else 1
    preset = {"format": fmt, "name": name, "description": description,
              "domain": _capture(d)}
    flows = ops.scene_objects(context.scene, "FLOW")
    if flows:
        preset["flow"] = _capture(flows[0].openbillow.flow)
    if ob.openbillow.domain.material:
        preset["material"] = ob.openbillow.domain.material.name
    return preset


def _material(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    for root in [os.path.join(folder(), p) for p in (installed() or {})] + [BASE_DIR]:
        path = os.path.join(root, MATERIALS)
        if not os.path.isfile(path):
            continue
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            if name in src.materials:
                dst.materials = [name]
        if dst.materials:
            return dst.materials[0]
    return None


def apply(context, preset):
    """-> (number of objects changed, message)."""
    if preset.get("format", 0) > FORMAT:
        return 0, "This preset needs a newer OpenBillow"
    ob = ops.domain_of(context)
    if ob is None:
        return 0, "Select a domain"
    listed = _migrate(preset.get("domain", {}))
    _reset_unlisted(ob.openbillow.domain, listed)
    skipped = _assign(ob.openbillow.domain, listed)
    n = 1
    if "flow" in preset:
        flow = dict(preset["flow"])
        flow.setdefault("ignite_core", 0.0)  # CODE-ADD-043: a core-lit preset must not stick to the next one
        for fo in ops.scene_objects(context.scene, "FLOW"):
            skipped += _assign(fo.openbillow.flow, flow)
            n += 1
    msg = f"Applied '{preset.get('name', '?')}' to {n} object{'s' * (n > 1)}"
    if preset.get("material"):
        m = _material(preset["material"])
        if m is None:
            msg += f"; material '{preset['material']}' not found (update presets)"
        else:
            ob.openbillow.domain.material = m
            res = bpy.data.objects.get(ob.name + ("_Liquid" if ob.openbillow.domain.domain_type == "LIQUID"
                                                  else "_OpenBillow"))
            if res is not None and res.data is not None:
                res.data.materials.clear()
                res.data.materials.append(m)
    rec = preset.get("recommended_resolution")
    if isinstance(rec, int) and rec > 0:
        cur = ob.openbillow.domain.resolution_max
        msg += (f". Recommended resolution: {rec}" + (f" (now {cur}, set it in Resolution Divisions)" if cur != rec
                                                   else " (already set)"))
    if skipped:
        msg += f" ({skipped} setting{'s' * (skipped > 1)} not supported by this version)"
    return n, msg


# ---- operators -------------------------------------------------------------
# The only presets that work without a licence: the free base pack that ships in the add-on. Everything else
# (pack folders, or a file dropped into presets_base/) counts as paid. A new free preset is added here and in
# presets_base/ (tests/test_presets.py checks that the two agree).
FREE_PRESETS = frozenset(("foam.json", "heavy_smoke.json", "oil_fire.json", "splash.json"))
UNLICENSED_MSG = ("'{name}' is not one of the free base presets, so it needs a licence key. It still applies, but "
                  "please activate your key in Preferences > Add-ons > OpenBillow, or buy the Scene Pack at "
                  "openbillow.com.")


def unlicensed(name):
    """True when preset `name` is not a free base preset and this computer has no active licence. Only tells
    the user (the add-on enforces nothing and sends nothing); the store build has no activation, so it never
    says so."""
    if name.startswith(BASE) and name[len(BASE):] in FREE_PRESETS:
        return False
    try:
        from . import activation
    except ImportError:
        return False
    try:
        return not activation.is_activated()
    except Exception:  # preferences not ready: stay quiet rather than nag wrongly
        return False


def _preset_items(self, context):
    idx = installed()
    key = json.dumps([idx, base_names(), unlicensed("x/y")], sort_keys=True)
    if key != _items["key"]:
        items = []
        names = [BASE + n for n in base_names()] + [pack + "/" + f["name"] for pack, pi in (idx or {}).items()
                                                     for f in pi["files"] if f["name"].endswith(".json")]
        for n in names:
            try:
                p = load(n)
            except (OSError, ValueError):
                continue
            label = p.get("name") or os.path.basename(n)[:-5]
            items.append((n, label + (" (base)" if n.startswith(BASE) else " (unlicensed)" if unlicensed(n)
                                      else ""), p.get("description", "")))
        items.sort(key=lambda it: it[1])
        _items.update(key=key, items=items or [("NONE", "No presets", "Scene Packs: download in the Preferences")])
    return _items["items"]


class OPENBILLOW_OT_preset_apply(Operator):
    bl_idname = "openbillow.preset_apply"
    bl_label = "Apply Preset"
    bl_description = "Apply a ready-made look to the domain and its Flow objects, such as campfire or honey."
    bl_options = {"REGISTER", "UNDO"}
    preset: EnumProperty(name="Preset", items=_preset_items)

    def execute(self, context):
        if self.preset == "NONE":
            return {"CANCELLED"}
        try:
            n, msg = apply(context, load(self.preset))
        except (OSError, ValueError) as e:
            self.report({"ERROR"}, f"Cannot read preset: {e}")
            return {"CANCELLED"}
        self.report({"INFO"} if n else {"ERROR"}, msg)
        if n and unlicensed(self.preset):
            self.report({"WARNING"}, UNLICENSED_MSG.format(name=os.path.basename(self.preset)[:-5]))
        return {"FINISHED"} if n else {"CANCELLED"}


def draw_dropdown(layout, domain):
    row = layout.row(align=True)
    if installed() or base_names():
        row.operator_menu_enum("openbillow.preset_apply", "preset", text="Presets", icon="PRESET")
    else:
        op = row.operator("preferences.addon_show", text="Presets: download in Preferences", icon="PRESET")
        op.module = __package__
    layout.prop(domain, "material")


_classes = (OPENBILLOW_OT_preset_apply,)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)


# Stable names for the authoring scripts in OpenBillow-Presets (CODE-ADD-023)
assign = _assign
settable = _settable
