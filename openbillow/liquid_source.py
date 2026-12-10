# SPDX-License-Identifier: GPL-3.0-or-later
"""Liquid-surface fuel source (CODE-SOL-026): a gas flow that burns on top of a liquid bake.

A gas flow with `liquid_source` set reads the liquid bake's per-frame surface, the VDB level
set `phi` (world units, negative inside; `vdb_io.write_liquid_vdb`), and emits in a thin band
just above it, only where liquid lies underneath. The two frames around the gas step's scene
time are kept on the device and blended; the kernel samples them in world space, so the liquid
and gas domains may differ in box and resolution (both axis-aligned, as written).
"""
import os

import numpy as np

from .bakefiles import frames_in

PATTERN = "openbillow_*.vdb"


def vdb_folder(folder: str) -> str:
    """The folder holding the liquid frames: `<bake>/vdb`, or `folder` itself."""
    sub = os.path.join(folder, "vdb")
    return sub if os.path.isdir(sub) else folder


def surface_frames(folder: str) -> dict:
    """{frame: path} of the liquid bake's VDB frames (empty if none)."""
    return frames_in(vdb_folder(folder), PATTERN)


def read_phi(path: str):
    """-> (phi float32 (nx, ny, nz) metres, world centre of voxel 0 (3,), voxel size, background)."""
    from .vdb_io import vdb
    g = vdb.read(path, "phi")
    shape = tuple(int(n) for n in g["file_base_resolution"])
    bg = float(g.background)
    arr = np.full(shape, bg, np.float32)
    g.copyToArray(arr, ijk=(0, 0, 0))
    vox = float(g.transform.voxelSize()[0])
    origin = np.asarray(g.transform.indexToWorld((0, 0, 0)), np.float64)
    return arr, origin, vox, bg


def phi_shape(folder: str):
    """Shape of the surface grid of a liquid bake (first frame's metadata), None if unreadable."""
    fr = surface_frames(folder)
    if not fr:
        return None
    try:
        from .vdb_io import vdb
        meta = next(m for m in vdb.readAllGridMetadata(fr[min(fr)]) if m.name == "phi")
        return tuple(int(n) for n in meta["file_base_resolution"])
    except Exception:  # noqa: BLE001  the estimate stays without it
        return None


def bytes_on_device(folder: str) -> int:
    """VRAM for one liquid source: two float32 surface frames."""
    sh = phi_shape(folder)
    return 0 if sh is None else 2 * 4 * int(np.prod(sh))


class LiquidSurface:
    """Two device frames of a liquid bake's `phi` around a scene time, reloaded as time moves on.
    Before the first frame and after the last one the nearest frame holds."""

    def __init__(self, backend, folder: str):
        self.b = backend
        self.folder = folder
        self.frames = surface_frames(folder)
        if not self.frames:
            raise FileNotFoundError(f"liquid_source {folder!r}: no {PATTERN} frames found")
        self.keys = sorted(self.frames)
        _, self.origin, self.voxel, self.background = read_phi(self.frames[self.keys[0]])
        self._slots = {}   # frame -> device grid (at most two)

    def _grid(self, frame: int):
        if frame not in self._slots:
            arr, origin, vox, _ = read_phi(self.frames[frame])
            if not (np.allclose(origin, self.origin) and abs(vox - self.voxel) < 1e-9 * max(1.0, vox)):
                raise ValueError(f"liquid_source {self.folder!r}: frame {frame} has a different grid")
            for k in [k for k in self._slots if k not in self._keep]:
                del self._slots[k]
            g = self.b.scalar_grid(arr.shape)
            self.b.from_numpy(g, arr)
            self._slots[frame] = g
        return self._slots[frame]

    def at(self, t: float):
        """-> (grid a, grid b, weight of b) for scene time t (frames)."""
        ks = self.keys
        if t <= ks[0] or len(ks) == 1:
            f0 = f1 = ks[0] if t <= ks[0] else ks[-1]
        elif t >= ks[-1]:
            f0 = f1 = ks[-1]
        else:
            i = int(np.searchsorted(ks, t, side="right")) - 1
            f0, f1 = ks[i], ks[i + 1]
        w = 0.0 if f1 == f0 else (t - f0) / (f1 - f0)
        self._keep = {f0, f1}
        return self._grid(f0), self._grid(f1), float(w)
