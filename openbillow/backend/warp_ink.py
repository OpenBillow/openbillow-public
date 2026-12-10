"""Ink marker particles for the smoke solver (CODE-GAS-055, Warp only).

Grid advection blurs a dye (numerical diffusion), so thin ink threads vanish within a second or two.
With `DomainSettings.use_ink` the smoke density is carried by passive marker particles instead: each
substep they are seeded where the flows raise the density, moved through the MAC velocity (RK2, clamped
inside the wall layer on closed sides, removed where they leave through an open side), and splatted back onto the density grid, so buoyancy
follows the sharp ink. For the VDB they are splatted onto a finer grid (`upres`).

Deterministic, so a resume reproduces an unbroken bake: new particles are placed by an exclusive scan
over per-cell counts (fixed order), with jitter from a hash of (cell, index, substep), and the density
splat sums fixed-point int64 values (integer atomics do not depend on order).
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .warp_common import f4, mac_interp

FIXED_ONE = 16777216.0  # 2^24: density 1 per cell, 1 / FIXED_ONE resolution


@wp.func
def _hash(a: wp.uint32) -> wp.uint32:
    a = (a ^ wp.uint32(61)) ^ (a >> wp.uint32(16))
    a = a * wp.uint32(9)
    a = a ^ (a >> wp.uint32(4))
    a = a * wp.uint32(668265261)
    a = a ^ (a >> wp.uint32(15))
    return a


@wp.func
def _rand(seed: wp.uint32, k: int) -> float:
    return float(_hash(seed ^ (wp.uint32(k) * wp.uint32(2654435761)))) / 4294967296.0


@wp.kernel
def _count_kernel(target: wp.array3d(dtype=wp.float32), current: wp.array3d(dtype=wp.float32),
                  counts: wp.array(dtype=wp.int32), w: float, max_n: int):
    i, j, k = wp.tid()
    d = target[i, j, k] - current[i, j, k]
    n = 0
    if d > 0.0:
        n = wp.min(int(d / w + 0.5), max_n)
    counts[(i * target.shape[1] + j) * target.shape[2] + k] = n


@wp.kernel
def _mark_kernel(before: wp.array3d(dtype=wp.float32), after: wp.array3d(dtype=wp.float32),
                 colgrid: wp.array3d(dtype=wp.int32), cid: int):
    """CODE-GAS-056: cells where a flow raised the density take that flow's colour id."""
    i, j, k = wp.tid()
    if after[i, j, k] > before[i, j, k]:
        colgrid[i, j, k] = cid


@wp.kernel
def _spawn_kernel(counts: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), base: int,
                  ny: int, nz: int, seed: int, pos: wp.array(dtype=wp.vec3),
                  colgrid: wp.array3d(dtype=wp.int32), col: wp.array(dtype=wp.int32)):
    c = wp.tid()
    n = counts[c]
    if n == 0:
        return
    i = c // (ny * nz)
    j = (c // nz) % ny
    k = c % nz
    o = base + offsets[c]
    for m in range(n):
        h = _hash(wp.uint32(c) * wp.uint32(747796405) + wp.uint32(m) * wp.uint32(2891336453)
                  + wp.uint32(seed))
        pos[o + m] = wp.vec3(float(i) + _rand(h, 1), float(j) + _rand(h, 2), float(k) + _rand(h, 3))
        col[o + m] = colgrid[i, j, k]


@wp.kernel
def _advect_kernel(pos: wp.array(dtype=wp.vec3), vel: wp.array4d(dtype=wp.float32), dt: float,
                   hi: wp.vec3, open_lo: wp.vec3i, open_hi: wp.vec3i, keep: wp.array(dtype=wp.int32)):
    t = wp.tid()
    p = pos[t]
    mid = p + 0.5 * dt * mac_interp(vel, p)
    p = p + dt * mac_interp(vel, mid)
    k = 1
    for a in range(3):
        if (open_lo[a] != 0 and p[a] < 1.01) or (open_hi[a] != 0 and p[a] > hi[a]):
            k = 0
    keep[t] = k
    pos[t] = wp.vec3(wp.clamp(p[0], 1.01, hi[0]), wp.clamp(p[1], 1.01, hi[1]), wp.clamp(p[2], 1.01, hi[2]))


@wp.kernel
def _compact_kernel(keep: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.vec3),
                    col: wp.array(dtype=wp.int32), pos_out: wp.array(dtype=wp.vec3), col_out: wp.array(dtype=wp.int32)):
    t = wp.tid()
    if keep[t] != 0:
        pos_out[offsets[t]] = pos[t]
        col_out[offsets[t]] = col[t]


@wp.kernel
def _splat_fixed_kernel(pos: wp.array(dtype=wp.vec3), acc: wp.array3d(dtype=wp.int64), w: float):
    t = wp.tid()
    p = pos[t] - wp.vec3(0.5, 0.5, 0.5)
    i0 = int(wp.floor(p[0]))
    j0 = int(wp.floor(p[1]))
    k0 = int(wp.floor(p[2]))
    fx = p[0] - float(i0)
    fy = p[1] - float(j0)
    fz = p[2] - float(k0)
    for a in range(2):
        i = wp.clamp(i0 + a, 0, acc.shape[0] - 1)
        wx = wp.where(a == 0, 1.0 - fx, fx)
        for b in range(2):
            j = wp.clamp(j0 + b, 0, acc.shape[1] - 1)
            wy = wp.where(b == 0, 1.0 - fy, fy)
            for c in range(2):
                k = wp.clamp(k0 + c, 0, acc.shape[2] - 1)
                wz = wp.where(c == 0, 1.0 - fz, fz)
                wp.atomic_add(acc, i, j, k, wp.int64(wp.float64(w * wx * wy * wz) * wp.float64(FIXED_ONE)))


@wp.kernel
def _from_fixed_kernel(acc: wp.array3d(dtype=wp.int64), out: wp.array3d(dtype=wp.float32)):
    i, j, k = wp.tid()
    out[i, j, k] = float(wp.float64(acc[i, j, k]) / wp.float64(FIXED_ONE))


@wp.kernel
def _splat_float_kernel(pos: wp.array(dtype=wp.vec3), col: wp.array(dtype=wp.int32),
                        grid: wp.array3d(dtype=wp.float32), scale: float, w: float, want: int):
    t = wp.tid()
    if want >= 0 and col[t] != want:
        return
    p = pos[t] * scale - wp.vec3(0.5, 0.5, 0.5)
    i0 = int(wp.floor(p[0]))
    j0 = int(wp.floor(p[1]))
    k0 = int(wp.floor(p[2]))
    fx = p[0] - float(i0)
    fy = p[1] - float(j0)
    fz = p[2] - float(k0)
    for a in range(2):
        i = wp.clamp(i0 + a, 0, grid.shape[0] - 1)
        wx = wp.where(a == 0, 1.0 - fx, fx)
        for b in range(2):
            j = wp.clamp(j0 + b, 0, grid.shape[1] - 1)
            wy = wp.where(b == 0, 1.0 - fy, fy)
            for c in range(2):
                k = wp.clamp(k0 + c, 0, grid.shape[2] - 1)
                wz = wp.where(c == 0, 1.0 - fz, fz)
                wp.atomic_add(grid, i, j, k, w * wx * wy * wz)


class InkParticles:
    """Marker particles in cell units (cell centres at index + 0.5). `sampling` particles per
    axis per cell at density 1; each carries 1 / sampling^3 of density."""

    def __init__(self, device, shape: tuple, sampling: int = 6, upres: int = 2, colours: int = 1,
                 outflow: str = ""):
        self.device, self.shape = device, tuple(int(n) for n in shape)
        self.sampling, self.upres = int(sampling), int(upres)
        self.colours = int(colours)  # CODE-GAS-056: colour ids 0..colours-1; 1 = single colour
        self.w = 1.0 / float(self.sampling) ** 3
        self.count = 0
        self.substeps = 0  # hash seed for the jitter; saved with the state
        self.pos = wp.zeros(1024, dtype=wp.vec3, device=device)
        self.col = wp.zeros(1024, dtype=wp.int32, device=device)
        self.colgrid = wp.zeros(self.shape, dtype=wp.int32, device=device)  # id of the flow that seeds a cell
        n = int(np.prod(self.shape))
        self._counts = wp.zeros(n, dtype=wp.int32, device=device)
        self._offsets = wp.zeros(n, dtype=wp.int32, device=device)
        self._acc = wp.zeros(self.shape, dtype=wp.int64, device=device)
        self._fine = None
        self._hi = wp.vec3(*(float(s) - 1.01 for s in self.shape))
        self._open_lo = wp.vec3i(*(int(a in outflow) for a in "xyz"))  # sides the ink may leave through
        self._open_hi = wp.vec3i(*(int(a in outflow) for a in "XYZ"))
        self._keep = wp.zeros(1024, dtype=wp.int32, device=device)
        self._kept = wp.zeros(1024, dtype=wp.int32, device=device)

    def _reserve(self, n: int) -> None:
        if n <= self.pos.shape[0]:
            return
        size = max(n, int(self.pos.shape[0] * 1.5))
        new = wp.zeros(size, dtype=wp.vec3, device=self.device)
        newc = wp.zeros(size, dtype=wp.int32, device=self.device)
        if self.count:
            wp.copy(new, self.pos, count=self.count)
            wp.copy(newc, self.col, count=self.count)
        self.pos, self.col = new, newc

    def seed(self, target, current) -> int:
        """Add particles where `target` (the flows' density) exceeds `current` (the ink's own
        density): round(deficit / weight) per cell, at most sampling^3. -> particles added."""
        nx, ny, nz = self.shape
        wp.launch(_count_kernel, dim=self.shape, inputs=[target, current, self._counts, self.w,
                                                          self.sampling ** 3], device=self.device)
        wp.utils.array_scan(self._counts, self._offsets, inclusive=False)
        last = int(self._counts[-1:].numpy()[0]) + int(self._offsets[-1:].numpy()[0])
        self.substeps += 1
        if last:
            self._reserve(self.count + last)
            wp.launch(_spawn_kernel, dim=self._counts.shape[0],
                      inputs=[self._counts, self._offsets, self.count, ny, nz, self.substeps, self.pos,
                              self.colgrid, self.col],
                      device=self.device)
            self.count += last
        return last

    def start_colours(self) -> None:
        self.colgrid.zero_()

    def mark(self, before, after, cid: int) -> None:
        """Cells where `after` exceeds `before` (a flow just raised them) will seed colour `cid`."""
        wp.launch(_mark_kernel, dim=self.shape, inputs=[before, after, self.colgrid, int(cid)],
                  device=self.device)

    def advect(self, vel, dt: float) -> None:
        if not self.count:
            return
        n = self.count
        if self._keep.shape[0] < n:
            self._keep = wp.zeros(self.pos.shape[0], dtype=wp.int32, device=self.device)
            self._kept = wp.zeros(self.pos.shape[0], dtype=wp.int32, device=self.device)
        wp.launch(_advect_kernel, dim=n, inputs=[self.pos, f4(vel), float(dt), self._hi, self._open_lo,
                                                 self._open_hi, self._keep], device=self.device)
        if any(self._open_lo) or any(self._open_hi):
            self._drop_left(n)

    def _drop_left(self, n: int) -> None:
        """Remove the particles that left through an open side; the order of the others stays."""
        wp.utils.array_scan(self._keep[:n], self._kept[:n], inclusive=False)
        left = int(self._kept[n - 1:n].numpy()[0]) + int(self._keep[n - 1:n].numpy()[0])
        if left == n:
            return
        pos = wp.zeros(self.pos.shape[0], dtype=wp.vec3, device=self.device)
        col = wp.zeros(self.pos.shape[0], dtype=wp.int32, device=self.device)
        wp.launch(_compact_kernel, dim=n, inputs=[self._keep, self._kept, self.pos, self.col, pos, col],
                  device=self.device)
        self.pos, self.col, self.count = pos, col, left

    def splat(self, density) -> None:
        """density = the ink's density (deterministic: fixed-point sums)."""
        self._acc.zero_()
        if self.count:
            wp.launch(_splat_fixed_kernel, dim=self.count, inputs=[self.pos, self._acc, self.w],
                      device=self.device)
        wp.launch(_from_fixed_kernel, dim=self.shape, inputs=[self._acc, density], device=self.device)

    def fine_density(self, colour: int = -1) -> np.ndarray:
        """Density on a grid `upres` times finer, for the VDB; only colour id `colour` unless -1 (all)."""
        sh = tuple(n * self.upres for n in self.shape)
        if self._fine is None:
            self._fine = wp.zeros(sh, dtype=wp.float32, device=self.device)
        self._fine.zero_()
        if self.count:
            wp.launch(_splat_float_kernel, dim=self.count,
                      inputs=[self.pos, self.col, self._fine, float(self.upres), self.w * self.upres ** 3,
                              int(colour)],
                      device=self.device)
        return self._fine.numpy()

    def positions(self) -> np.ndarray:
        return self.pos.numpy()[:self.count].copy()

    def save_state(self) -> dict:
        st = {"ink_pos": self.positions(), "ink_substeps": self.substeps}
        if self.colours > 1:
            st["ink_col"] = self.col.numpy()[:self.count].copy()
        return st

    def load_state(self, st) -> None:
        p = np.asarray(st["ink_pos"], np.float32).reshape(-1, 3)
        self.count = len(p)
        self.substeps = int(st["ink_substeps"])
        self.pos = wp.zeros(max(1024, self.count), dtype=wp.vec3, device=self.device)
        self.col = wp.zeros(self.pos.shape[0], dtype=wp.int32, device=self.device)
        if self.count and "ink_col" in st:
            self.col.assign(np.concatenate([np.asarray(st["ink_col"], np.int32),
                                            np.zeros(self.pos.shape[0] - self.count, np.int32)]))
        if self.count:
            self.pos.assign(np.concatenate([p, np.zeros((self.pos.shape[0] - self.count, 3), np.float32)]))
