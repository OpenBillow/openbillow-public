# SPDX-License-Identifier: GPL-3.0-or-later
"""Live preview in the viewport (CODE-ADD-037).

Starts the solver's `preview` server once (openbillow/preview.py), exports the scene to a
temporary folder at the domain's Preview Resolution and draws the density it sends back as points.
Changing a domain value sends it live (the server re-simulates from the start frame in
well under a second at 64), and so does a flow value (density, temperature, fuel...).
Moving or reshaping a flow, obstacle, guide, force field or the domain box, adding or
removing one, or any edit of an obstacle, a keyframed flow or a candle wick exports the
scene again once the edit has settled (REEXPORT_DELAY, never during a drag); Reload does
it by hand. Moving to another frame asks for that frame. The preview never touches the
bake folder or the cache.
"""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import export, ops

MAX_POINTS = 400_000
# The preview keeps its own resolution, no noise and no secondary liquid particles.
SKIP = {"resolution_max", "use_noise", "use_spray_particles", "use_foam_particles",
        "use_bubble_particles"}
REEXPORT_DELAY = 0.3  # s without further edits before an automatic re-export

_st = {"proc": None, "folder": None, "dom": None, "sent": None, "frame": None, "msg": "",
       "new": None, "batch": None, "draw": None, "exporting": False,
       "flows": None, "static": None, "dirty": None, "lock": threading.Lock()}


def active():
    p = _st["proc"]
    return p is not None and p.poll() is None


def status():
    return _st["msg"]


def _send(**cmd):
    p = _st["proc"]
    if p is None or p.poll() is not None:
        return
    try:
        p.stdin.write((json.dumps(cmd) + "\n").encode())
        p.stdin.flush()
    except OSError:
        stop()


def _reader(p):
    """Reader thread: keep only the newest frame; the timer builds the batch."""
    try:
        while True:
            line = p.stdout.readline()
            if not line:
                break
            msg = json.loads(line)
            data = p.stdout.read(msg["bytes"]) if msg.get("type") == "frame" else None
            with _st["lock"]:
                if msg["type"] == "frame":
                    _st["new"] = (msg, data)
                    _st["msg"] = f"Frame {msg['frame']} ({msg['ms']:.0f} ms)"
                elif msg["type"] == "error":
                    _st["msg"] = "Error: " + msg["message"]
                elif msg["type"] == "ready":
                    _st["msg"] = f"Simulating at {'x'.join(map(str, msg['shape']))}"
    except (OSError, ValueError, KeyError):
        pass
    with _st["lock"]:
        _st["msg"] = "Preview stopped"


def _points(msg, data):
    if msg["channels"] == ["points"]:  # liquid: particle positions in world metres
        pos = np.frombuffer(data, np.float32, msg["count"] * 3).reshape(-1, 3).copy()
        col = np.empty((len(pos), 4), np.float32)
        col[:] = (0.25, 0.55, 1.0, 0.7)
        return pos, col
    sh = tuple(msg["shape"])
    n = sh[0] * sh[1] * sh[2]
    dens = np.frombuffer(data, np.uint8, n).reshape(sh)
    flame = (np.frombuffer(data, np.uint8, n, n).reshape(sh)
             if "flame" in msg["channels"] else None)
    keep = dens > 8 if flame is None else (dens > 8) | (flame > 8)
    idx = np.argwhere(keep)
    if len(idx) > MAX_POINTS:
        idx = idx[np.random.default_rng(0).choice(len(idx), MAX_POINTS, replace=False)]
    pos = (np.asarray(msg["min_corner"], np.float32)
           + (idx.astype(np.float32) + 0.5) * np.float32(msg["dx"]))
    d = dens[tuple(idx.T)].astype(np.float32) / 255.0
    col = np.empty((len(idx), 4), np.float32)
    col[:, :3] = 0.8
    col[:, 3] = d * 0.6
    if flame is not None:
        f = flame[tuple(idx.T)].astype(np.float32) / 255.0
        col[:, 0] = 0.8 + 0.2 * f
        col[:, 1] = 0.8 - 0.35 * f
        col[:, 2] = 0.8 - 0.7 * f
        col[:, 3] = np.maximum(col[:, 3], f)
    return pos, col


def _shader():
    return gpu.shader.from_builtin("POINT_FLAT_COLOR")


def _timer():
    if _st["proc"] is None:
        return None
    with _st["lock"]:
        new, _st["new"] = _st["new"], None
    if new is not None:
        pos, col = _points(*new)
        _st["batch"] = batch_for_shader(_shader(), "POINTS", {"pos": pos, "color": col})
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type in ("VIEW_3D", "PROPERTIES"):
                    a.tag_redraw()
    if not active():
        stop()
        return None
    d = _st["dirty"]
    if d is not None and time.monotonic() - d > REEXPORT_DELAY and not _modal_running():
        _st["dirty"] = None
        dom = bpy.data.objects.get(_st["dom"] or "")
        if dom is not None:
            try:
                _export(bpy.context, dom)
            except Exception as e:  # noqa: BLE001 - shown in the panel, the preview keeps running
                _st["msg"] = f"Re-export failed: {e}"
    return 0.04


def _modal_running():
    """True while a modal operator (grab, rotate, scale...) runs in any window."""
    try:
        return any(len(w.modal_operators) for w in bpy.context.window_manager.windows)
    except AttributeError:
        return False


def _draw():
    b = _st["batch"]
    if b is None:
        return
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    gpu.state.point_size_set(3.0)
    b.draw(_shader())
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _liquid(dom):
    return dom.openbillow.domain.domain_type == "LIQUID"


def _flow_kw(liquid, ob):
    return (export.liquid_flow_kw if liquid else export.flow_kw)(ob.openbillow.flow)


def _domain_values(scene, dom):
    ds = dom.openbillow.domain
    kw = (export.liquid_domain_kw if _liquid(dom) else export.domain_kw)(scene, ds)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items() if k not in SKIP}


def _mesh_key(ob):
    """Cheap fingerprint of the mesh data: vertex count and coordinate sum."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    return n, round(float(co.astype(np.float64).sum()), 6)


def _ob_key(ob):
    return (ob.name, tuple(round(x, 6) for row in ob.matrix_world for x in row),
            _mesh_key(ob) if ob.type == "MESH" else None)


def _flow_live(ob, liquid=False):
    """Flow values sent live, or None if any edit of this flow needs a re-export
    (keyframed values are sampled at export time; a wick replaces the mesh)."""
    if export._is_animated(ob):
        return None
    kw = _flow_kw(liquid, ob)
    if "wick" in kw:
        return None
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}


def _resolution(ds):
    return min(ds.preview_resolution, ds.resolution_max)


def _scene_state(scene, dom):
    """-> (live flow values per flow, signature of everything else the export reads)."""
    flows = ops.domain_objects(scene, dom, "FLOW")
    liquid = _liquid(dom)
    live = [_flow_live(o, liquid) for o in flows]
    ds = dom.openbillow.domain
    guides = (ops.domain_objects(scene, dom, "GUIDE")
              if ds.use_guide and ds.guide_source == "EFFECTOR" else [])
    static = (
        _ob_key(dom),
        tuple((_ob_key(o), repr(_flow_kw(liquid, o)) if lv is None else None)
              for o, lv in zip(flows, live)),
        tuple((_ob_key(o), repr(export.obstacle_kw(o.openbillow.obstacle)))
              for o in ops.domain_objects(scene, dom, "OBSTACLE")),
        tuple((_ob_key(o), repr(export.guide_kw(o.openbillow.guide))) for o in guides),
        tuple(_ob_key(o) for o in ops.scene_fields(scene)),
        repr(export.weights_kw(ds.effector_weights)),
        ops.frame_range(scene, ds), ds.samples_per_frame, _resolution(ds),
    )
    return live, static


def _export(context, dom):
    """Write the scene to the preview folder (same export as a bake) and load it."""
    sc, ds = context.scene, dom.openbillow.domain
    flows, obstacles = ops.domain_objects(sc, dom, "FLOW"), ops.domain_objects(sc, dom, "OBSTACLE")
    if not flows:
        raise export.ExportError(ops.no_flows_error(dom))
    f0, f1 = ops.frame_range(sc, ds)
    liquid = _liquid(dom)
    dkw = (export.liquid_domain_kw if liquid else export.domain_kw)(sc, ds)
    dkw.update(ops.guide_kw(sc, dom, f0, f1))
    guides = (ops.domain_objects(sc, dom, "GUIDE")
              if ds.use_guide and ds.guide_source == "EFFECTOR" else [])
    _st["exporting"] = True  # the export steps through sub-frames: keep the handlers out
    try:
        with ops._results_unevaluated(dom):
            export.export_bake(
                _st["folder"], sc, dom,
                [(o, _flow_kw(liquid, o)) for o in flows],
                [(o, export.obstacle_kw(o.openbillow.obstacle)) for o in obstacles],
                dkw, f0, f1, ds.samples_per_frame, liquid, ops.scene_fields(sc),
                export.weights_kw(ds.effector_weights),
                [(o, export.guide_kw(o.openbillow.guide)) for o in guides])
    finally:
        _st["exporting"] = False
    _st["sent"] = _domain_values(sc, dom)
    _st["flows"], _st["static"] = _scene_state(sc, dom)
    _st["dirty"] = None
    _send(cmd="load", folder=_st["folder"], resolution=_resolution(ds))
    _st["frame"] = sc.frame_current
    _send(cmd="frame", frame=sc.frame_current)


def start(context, dom):
    stop()
    _st["folder"] = tempfile.mkdtemp(prefix="openbillow_preview_")
    cmd, env = ops._cli("preview", "--device", ops.prefs().device_arg())
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=env)
    _st.update(proc=p, dom=dom.name, msg="Starting", batch=None, new=None)
    threading.Thread(target=_reader, args=(p,), daemon=True).start()
    try:
        _export(context, dom)
    except Exception:
        stop()
        raise
    if _st["draw"] is None:
        _st["draw"] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    if _on_frame not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame)
    if not bpy.app.timers.is_registered(_timer):
        bpy.app.timers.register(_timer, first_interval=0.04)


def stop():
    p = _st["proc"]
    _st["proc"] = None
    if p is not None:
        try:
            if p.poll() is None:
                p.stdin.write(b'{"cmd": "quit"}\n')
                p.stdin.flush()
                p.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
    if _st["draw"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_st["draw"], "WINDOW")
        _st["draw"] = None
    for h, f in ((bpy.app.handlers.depsgraph_update_post, _on_depsgraph),
                 (bpy.app.handlers.frame_change_post, _on_frame)):
        if f in h:
            h.remove(f)
    if _st["folder"]:
        shutil.rmtree(_st["folder"], ignore_errors=True)
    _st.update(folder=None, batch=None, new=None, sent=None, msg="", flows=None, static=None,
               dirty=None)


def _on_depsgraph(scene, depsgraph):
    dom = bpy.data.objects.get(_st["dom"] or "")
    if dom is None or not active() or _st["exporting"]:
        return
    try:
        cur = _domain_values(scene, dom)
    except export.ExportError:
        return
    old = _st["sent"] or {}
    changed = {k: v for k, v in cur.items() if old.get(k) != v}
    if changed:
        _st["sent"] = cur
        _send(cmd="set", values=changed)
    live, static = _scene_state(scene, dom)
    if static != _st["static"] or len(live) != len(_st["flows"] or ()):
        _st["static"], _st["flows"] = static, live
        _st["dirty"] = time.monotonic()  # re-export once the edit settles (_timer)
        return
    for i, (new, old) in enumerate(zip(live, _st["flows"])):
        diff = {k: v for k, v in new.items() if old.get(k) != v}
        if diff:
            _send(cmd="set_flow", index=i, values=diff)
    _st["flows"] = live


def _on_frame(scene, depsgraph=None):
    if active() and not _st["exporting"] and scene.frame_current != _st["frame"]:
        _st["frame"] = scene.frame_current
        _send(cmd="frame", frame=scene.frame_current)


@bpy.app.handlers.persistent
def _on_load_pre(*_):
    stop()


class OPENBILLOW_OT_live_preview(ops._DomainOp):
    """Simulate a low-resolution preview in the viewport as you scrub and change domain values (no bake, no cache)"""
    bl_idname = "openbillow.live_preview"
    bl_label = "Live Preview"

    def execute(self, context):
        if active():
            stop()
            return {"FINISHED"}
        try:
            start(context, ops.domain_of(context))
        except export.ExportError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        except OSError as e:
            self.report({"ERROR"}, f"Cannot start the preview: {e}")
            return {"CANCELLED"}
        return {"FINISHED"}


class OPENBILLOW_OT_live_preview_reload(ops._DomainOp):
    """Export the scene again (after moving or editing flows, obstacles or the domain box)"""
    bl_idname = "openbillow.live_preview_reload"
    bl_label = "Reload"

    @classmethod
    def poll(cls, context):
        return active() and ops.domain_of(context) is not None

    def execute(self, context):
        try:
            _export(context, ops.domain_of(context))
        except export.ExportError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


_classes = (OPENBILLOW_OT_live_preview, OPENBILLOW_OT_live_preview_reload)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister():
    stop()
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
