# SPDX-License-Identifier: GPL-3.0-or-later
"""Live preview server (CODE-ADD-037): `openbillow_bake.py preview`.

A persistent solver process for look development. The add-on starts it once and
sends JSON commands, one per line, on stdin:

  {"cmd": "load", "folder": F, "resolution": 64}   read F/bake.json (as written for a bake)
  {"cmd": "set", "values": {"vorticity": 0.4}}     change domain values (scalars and vectors)
  {"cmd": "set_flow", "index": 0, "values": {"density": 2.0}}   change values of flow `index`
                                                   (order of the bake's flows)
  {"cmd": "frame", "frame": N}                     simulate up to scene frame N and send it
  {"cmd": "quit"}

Every reply on stdout is one JSON line; a "frame" reply is followed by `bytes` raw bytes.
Smoke and fire: one uint8 grid per entry of `channels` (C order, `shape`), density scaled
0..1 -> 0..255. Liquid: `channels` is ["points"], the payload `count` float32 (x, y, z)
particle positions in world metres (at most MAX_LIQUID_POINTS, a fixed random subset).

  {"type": "ready", ...}  {"type": "frame", ...}  {"type": "error", "message": ...}

Any change restarts the simulation from frame_start. Rebuilding the solver in this
process takes milliseconds because the Warp kernels stay compiled, so no field needs
special live handling. The preview never writes the bake folder or the cache. Noise
(upres) and liquid secondary particles (spray, foam, bubbles) are off.
"""
import dataclasses
import json
import queue
import sys
import threading
import time

import numpy as np


MAX_LIQUID_POINTS = 400_000
# Off in the preview: the user previews the motion, not the detail passes.
_LIQUID_OFF = {"use_spray_particles": False, "use_foam_particles": False,
               "use_bubble_particles": False}


class PreviewError(Exception):
    pass


def _coerce(cur, v):
    """`v` in the type of the current value `cur`; lists, meshes and objects are refused."""
    if isinstance(cur, bool):
        return bool(v)
    if isinstance(cur, int):
        return int(v)
    if isinstance(cur, float):
        return float(v)
    if isinstance(cur, str):
        return str(v)
    if isinstance(cur, tuple) and all(isinstance(c, (int, float)) for c in cur):
        if len(v) != len(cur):
            raise PreviewError(f"expected {len(cur)} values")
        return tuple(float(x) for x in v)
    raise PreviewError("not a value that can be set live")


def apply_values(settings, values: dict, what="domain setting"):
    """-> settings (any dataclass with `validate`) with `values` replaced, validated.
    Unknown names are an error."""
    names = {f.name for f in dataclasses.fields(settings)}
    kw = {}
    for k, v in values.items():
        if k not in names:
            raise PreviewError(f"unknown {what} {k!r}")
        try:
            kw[k] = _coerce(getattr(settings, k), v)
        except (TypeError, ValueError, PreviewError) as e:
            raise PreviewError(f"{k}: {e}") from None
    new = dataclasses.replace(settings, **kw)
    if hasattr(new, "validate"):
        new.validate()
    return new


def to_u8(a: np.ndarray) -> bytes:
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).tobytes()


class Preview:
    def __init__(self, backend, out=None):
        self.b = backend
        self.out = out or sys.stdout.buffer
        self.settings = None
        self.frame_start = 1
        self.sol = None
        self.liquid = False
        self.cache = {}  # scene frame -> (header dict, payload)

    def send(self, msg: dict, payload: bytes = b"") -> None:
        self.out.write((json.dumps(msg) + "\n").encode())
        if payload:
            self.out.write(payload)
        self.out.flush()

    def load(self, folder: str, resolution: int | None) -> None:
        from .bakefile import read_bake
        from .liquid import LiquidSettings
        try:
            settings, f0, _ = read_bake(folder)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
            raise PreviewError(f"cannot read bake settings: {e}") from None
        self.liquid = isinstance(settings, LiquidSettings)
        kw = dict(_LIQUID_OFF) if self.liquid else {"use_noise": False}
        if resolution:
            kw["resolution_max"] = int(resolution)
        self.settings = dataclasses.replace(settings, **kw)
        self.frame_start = f0
        self.restart()

    def set(self, values: dict) -> None:
        if self.settings is None:
            raise PreviewError("load a domain first")
        self.settings = apply_values(self.settings, values)
        if self.liquid:
            self.settings = dataclasses.replace(self.settings, **_LIQUID_OFF)
        self.restart()

    def set_flow(self, index: int, values: dict) -> None:
        if self.settings is None:
            raise PreviewError("load a domain first")
        flows = list(self.settings.flows)
        if not 0 <= index < len(flows):
            raise PreviewError(f"no flow {index}")
        flows[index] = apply_values(flows[index], values, "flow setting")
        new = dataclasses.replace(self.settings, flows=flows)
        new.validate()
        self.settings = new
        self.restart()

    def restart(self) -> None:
        from .liquid import LiquidSolver
        from .solver import SmokeSolver
        self.sol = None  # free the old grids before allocating new ones
        self.cache.clear()
        self.sol = (LiquidSolver if self.liquid else SmokeSolver)(
            self.b, self.settings, frame_start=self.frame_start)
        self.send({"type": "ready", "frame_start": self.frame_start, "shape": list(self.shape),
                   "dx": self.sol.dx, "liquid": self.liquid,
                   "fire": bool(getattr(self.sol, "fire", False))})

    @property
    def shape(self):
        sh = self.sol.shape
        return (sh[0], 1, sh[2]) if getattr(self.sol, "dim2", False) else tuple(sh)

    def step(self) -> None:
        """Simulate one frame and cache it."""
        s = self.sol
        t0 = time.perf_counter()
        s.step_frame()
        hdr = {"type": "frame", "frame": s.frame, "shape": list(self.shape), "dx": s.dx}
        if self.liquid:
            pos = s.particles_world()[0]
            if len(pos) > MAX_LIQUID_POINTS:  # same seed every frame: no flicker in a still pool
                pos = pos[np.random.default_rng(0).choice(len(pos), MAX_LIQUID_POINTS, replace=False)]
            payload = np.ascontiguousarray(pos, np.float32).tobytes()
            hdr.update(channels=["points"], count=len(pos), total=s.num_particles)
        else:
            chans = [("density", s.output(s.density))]
            if s.fire:
                chans.append(("flame", s.output(s.flame)))
            payload = b"".join(to_u8(a) for _, a in chans)
            hdr.update(channels=[n for n, _ in chans], min_corner=list(s.output_min_corner))
        hdr.update(bytes=len(payload), ms=round(1000 * (time.perf_counter() - t0), 2))
        self.cache[s.frame] = (hdr, payload)

    def want(self, frame: int) -> bool:
        """Work towards `frame`. True once it was sent; False if more steps are needed."""
        if self.sol is None:
            raise PreviewError("load a domain first")
        frame = max(int(frame), self.frame_start)
        if frame in self.cache:
            self.send(*self.cache[frame])
            return True
        if frame <= self.sol.frame:  # earlier than the solver, not cached: start again
            self.restart()
        self.step()
        if self.sol.frame >= frame:
            self.send(*self.cache[frame])
            return True
        return False


def _reader(q: queue.Queue, inp) -> None:
    for line in inp:
        line = line.strip()
        if line:
            q.put(line)
    q.put('{"cmd": "quit"}')  # stdin closed: the add-on is gone


def serve(backend, inp=None, out=None) -> int:
    """Command loop. Commands are read on a thread so a new request (an edit, another
    frame) takes over between two simulated frames."""
    p = Preview(backend, out)
    q = queue.Queue()
    threading.Thread(target=_reader, args=(q, inp or sys.stdin), daemon=True).start()
    target = None  # frame still being simulated towards
    last = None    # last frame asked for: shown again after a change
    while True:
        try:
            line = q.get(block=target is None)
        except queue.Empty:
            line = None
        try:
            if line is not None:
                msg = json.loads(line)
                cmd = msg.get("cmd")
                if cmd == "quit":
                    return 0
                if cmd == "load":
                    p.load(msg["folder"], msg.get("resolution"))
                    target = last
                elif cmd == "set":
                    p.set(msg.get("values", {}))
                    target = last
                elif cmd == "set_flow":
                    p.set_flow(int(msg["index"]), msg.get("values", {}))
                    target = last
                elif cmd == "frame":
                    target = last = int(msg["frame"])
                else:
                    raise PreviewError(f"unknown command {cmd!r}")
                if not q.empty():
                    continue  # newer commands first
            if target is not None and p.sol is not None and p.want(target):
                target = None
        except (PreviewError, KeyError, ValueError, TypeError) as e:
            target = None
            p.send({"type": "error", "message": str(e)})
        except Exception as e:  # noqa: BLE001 - keep serving; the add-on shows the message
            target = None
            p.send({"type": "error", "message": f"{type(e).__name__}: {e}"})
