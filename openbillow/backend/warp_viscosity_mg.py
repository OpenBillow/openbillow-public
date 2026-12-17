# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometric multigrid V-cycle for the High Quality viscosity solve (CODE-LIQ-034).

Used as the preconditioner of the coupled CG in warp_viscosity_coupled.py, after
Aanjaneya, Han, Goldade and Batty, "An Efficient Geometric Multigrid Solver for Viscous
Liquids" (Proc. ACM Comput. Graph. Interact. Tech. 2(1), 2019): the coarse levels
re-discretise the same variational (Batty and Bridson) operator, and one V-cycle
preconditions a CG on the fine level.

- Coarsening: fine cell i belongs to coarse cell (i + 1) // 2, so the one-cell border of
  every level stays a border. Cell, face and edge liquid volumes are averaged from the
  fine children; a coarse cell is an obstacle when at least OBSTACLE_SHARE of its
  children are; c2 and ce (dt * visc / dx^2) drop by 4 a level.
- Transfers on the MAC faces: trilinear prolongation on the staggered grid, and its
  transpose / 8 to restrict (1/2, 1, 1/2 along the face normal, 1/4, 3/4, 3/4, 1/4
  across). Constant interpolation across the face was tried first: its jumps give the
  coarse levels too little energy (0.7 of Galerkin) and the V-cycle diverged. Both are masked to the non-zero rows of their level, so
  the prolongation stays exactly 8 x the transpose of the restriction.
- Smoother: damped Jacobi, the same number of sweeps before and after, from zero; the
  coarsest level gets COARSE_SWEEPS. With the transpose pair that makes the V-cycle
  symmetric, as the CG needs.
- Every level works over a list of its active cells (non-zero rows), as the fine CG does.
"""
from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from .base import Flags
from .warp_common import BLOCK, unravel
from .warp_viscosity import _apply_row

OBSTACLE = wp.constant(int(Flags.OBSTACLE))
OMEGA = 0.5            # Jacobi damping
SWEEPS = 1             # pre- and post-smoothing sweeps per level
COARSE_SWEEPS = 24     # on the coarsest level
OBSTACLE_SHARE = 0.5   # share of obstacle children that makes a coarse obstacle cell
MIN_INTERIOR = 8       # coarsen while every interior dimension is at least this


def coarse_shape(shape):
    """(n - 1) // 2 + 2: interior fine cells 1..n-2 map onto interior coarse cells."""
    return tuple((n - 1) // 2 + 2 for n in shape)


@wp.kernel
def _coarse_flags_kernel(ff: wp.array3d(dtype=wp.int32), fc: wp.array3d(dtype=wp.int32), share: float):
    I, J, K = wp.tid()
    n = int(0)
    obs = int(0)
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                i = 2 * I - 1 + di
                j = 2 * J - 1 + dj
                k = 2 * K - 1 + dk
                if i >= 0 and j >= 0 and k >= 0 and i < ff.shape[0] and j < ff.shape[1] and k < ff.shape[2]:
                    n += 1
                    if (ff[i, j, k] & OBSTACLE) != 0:
                        obs += 1
    fc[I, J, K] = wp.where(n > 0 and float(obs) >= share * float(n), OBSTACLE, 0)


@wp.func
def _w(kind: int, o: int):
    # full-weighting along one axis, fine offsets 2I-2+o: cell centres (kind 0) take
    # 1/4, 3/4, 3/4, 1/4; faces and edge corners (kind 1) take 1/2, 1, 1/2, 0
    if kind == 0:
        return wp.where(o == 0 or o == 3, 0.25, 0.75)
    return wp.where(o == 1, 1.0, wp.where(o == 3, 0.0, 0.5))


@wp.func
def _vavg(v: wp.array4d(dtype=wp.float32), c: int, I: int, J: int, K: int, kx: int, ky: int, kz: int):
    """Weighted mean of v[c] around the coarse location, ignoring indices outside the grid
    (the same weights as the restriction, so a thin liquid feature between two coarse
    planes still counts)."""
    s = float(0.0)
    n = float(0.0)
    for oi in range(4):
        for oj in range(4):
            for ok in range(4):
                w = _w(kx, oi) * _w(ky, oj) * _w(kz, ok)
                i = 2 * I - 2 + oi
                j = 2 * J - 2 + oj
                k = 2 * K - 2 + ok
                if w > 0.0 and i >= 0 and j >= 0 and k >= 0 and i < v.shape[1] and j < v.shape[2] and k < v.shape[3]:
                    s += w * v[c, i, j, k]
                    n += w
    return wp.where(n > 0.0, s / wp.max(n, 1e-6), 0.0)


@wp.kernel
def _coarse_vol_kernel(vf: wp.array4d(dtype=wp.float32), vc: wp.array4d(dtype=wp.float32)):
    """vol: 0 cell, 1..3 faces u v w (low face of the cell), 4..6 edges along x y z (at the
    low corner across the edge). A coarse face or edge sits on fine index 2I - 1."""
    I, J, K = wp.tid()
    vc[0, I, J, K] = _vavg(vf, 0, I, J, K, 0, 0, 0)
    vc[1, I, J, K] = _vavg(vf, 1, I, J, K, 1, 0, 0)
    vc[2, I, J, K] = _vavg(vf, 2, I, J, K, 0, 1, 0)
    vc[3, I, J, K] = _vavg(vf, 3, I, J, K, 0, 0, 1)
    vc[4, I, J, K] = _vavg(vf, 4, I, J, K, 0, 1, 1)
    vc[5, I, J, K] = _vavg(vf, 5, I, J, K, 1, 0, 1)
    vc[6, I, J, K] = _vavg(vf, 6, I, J, K, 1, 1, 0)


@wp.func
def _ax(flags: wp.array3d(dtype=wp.int32), vol: wp.array4d(dtype=wp.float32), x: wp.array3d(dtype=wp.vec3),
        iv: wp.vec3, p: wp.vec3i, c2: float, ce: float):
    d = wp.vec3(0.0)
    for a in range(3):
        if iv[a] > 0.0:
            d[a] = _apply_row(flags, vol, x, a, p, c2, ce)
    return d


@wp.kernel
def _smooth0_kernel(inv: wp.array3d(dtype=wp.vec3), bb: wp.array3d(dtype=wp.vec3), xo: wp.array3d(dtype=wp.vec3),
                    omega: float, idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """First sweep from x = 0: x = omega inv b."""
    t = wp.tid()
    if t < cnt[0]:
        p = unravel(idx[t], xo.shape[1], xo.shape[2])
        xo[p[0], p[1], p[2]] = wp.cw_mul(bb[p[0], p[1], p[2]], inv[p[0], p[1], p[2]]) * omega


@wp.kernel
def _smooth_kernel(flags: wp.array3d(dtype=wp.int32), vol: wp.array4d(dtype=wp.float32),
                   inv: wp.array3d(dtype=wp.vec3), xi: wp.array3d(dtype=wp.vec3), xo: wp.array3d(dtype=wp.vec3),
                   bb: wp.array3d(dtype=wp.vec3), cst: wp.array(dtype=wp.float32), omega: float,
                   idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """xo = xi + omega inv (b - A xi)."""
    t = wp.tid()
    if t < cnt[0]:
        p = unravel(idx[t], xi.shape[1], xi.shape[2])
        iv = inv[p[0], p[1], p[2]]
        r = bb[p[0], p[1], p[2]] - _ax(flags, vol, xi, iv, p, cst[0], cst[1])
        xo[p[0], p[1], p[2]] = xi[p[0], p[1], p[2]] + wp.cw_mul(r, iv) * omega


@wp.kernel
def _residual_kernel(flags: wp.array3d(dtype=wp.int32), vol: wp.array4d(dtype=wp.float32),
                     inv: wp.array3d(dtype=wp.vec3), x: wp.array3d(dtype=wp.vec3), bb: wp.array3d(dtype=wp.vec3),
                     res: wp.array3d(dtype=wp.vec3), cst: wp.array(dtype=wp.float32),
                     idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """res = b - A x on the non-zero rows, 0 on the others."""
    t = wp.tid()
    if t < cnt[0]:
        p = unravel(idx[t], x.shape[1], x.shape[2])
        iv = inv[p[0], p[1], p[2]]
        r = bb[p[0], p[1], p[2]] - _ax(flags, vol, x, iv, p, cst[0], cst[1])
        res[p[0], p[1], p[2]] = wp.vec3(wp.where(iv[0] > 0.0, r[0], 0.0), wp.where(iv[1] > 0.0, r[1], 0.0),
                                        wp.where(iv[2] > 0.0, r[2], 0.0))


@wp.func
def _inside(a: wp.array3d(dtype=wp.vec3), i: int, j: int, k: int):
    return i >= 0 and j >= 0 and k >= 0 and i < a.shape[0] and j < a.shape[1] and k < a.shape[2]


@wp.func
def _across(u: int):
    # restriction weights across the face normal: fine cells 2J-2 .. 2J+1
    return wp.where(u == 0 or u == 3, 0.25, 0.75)


@wp.kernel
def _restrict_kernel(rf: wp.array3d(dtype=wp.vec3), invc: wp.array3d(dtype=wp.vec3), bc: wp.array3d(dtype=wp.vec3),
                     idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """Coarse face = sum over the fine faces 2I-2, 2I-1, 2I (1/2, 1, 1/2) along the normal
    and the fine cells 2J-2 .. 2J+1 (1/4, 3/4, 3/4, 1/4) across, / 8: the transpose of
    the trilinear prolongation, / 8."""
    t = wp.tid()
    if t < cnt[0]:
        P = unravel(idx[t], bc.shape[1], bc.shape[2])
        iv = invc[P[0], P[1], P[2]]
        out = wp.vec3(0.0)
        for a in range(3):
            if iv[a] > 0.0:
                b1 = wp.where(a == 0, 1, 0)
                b2 = wp.where(a == 2, 1, 2)
                s = float(0.0)
                for o in range(3):
                    for u in range(4):
                        for v in range(4):
                            q = wp.vec3i(0, 0, 0)
                            q[a] = 2 * P[a] - 2 + o
                            q[b1] = 2 * P[b1] - 2 + u
                            q[b2] = 2 * P[b2] - 2 + v
                            if _inside(rf, q[0], q[1], q[2]):
                                s += wp.where(o == 1, 1.0, 0.5) * _across(u) * _across(v) * rf[q[0], q[1], q[2]][a]
                out[a] = s * 0.125
        bc[P[0], P[1], P[2]] = out


@wp.kernel
def _prolong_kernel(xc: wp.array3d(dtype=wp.vec3), invf: wp.array3d(dtype=wp.vec3), xf: wp.array3d(dtype=wp.vec3),
                    idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """xf += P xc, trilinear on the staggered grid: along the normal fine face 2I-1 takes
    coarse I, fine face 2I the mean of I and I+1; across, fine cell 2J-1 takes 3/4 of J
    and 1/4 of J-1, fine cell 2J 3/4 of J and 1/4 of J+1."""
    t = wp.tid()
    if t < cnt[0]:
        p = unravel(idx[t], xf.shape[1], xf.shape[2])
        iv = invf[p[0], p[1], p[2]]
        add = wp.vec3(0.0)
        for a in range(3):
            if iv[a] > 0.0:
                b1 = wp.where(a == 0, 1, 0)
                b2 = wp.where(a == 2, 1, 2)
                f = p[a]
                odd = f % 2 == 1
                s = float(0.0)
                for n in range(2):
                    wn = wp.where(odd, wp.where(n == 0, 1.0, 0.0), 0.5)
                    cn = wp.where(odd, (f + 1) // 2, f // 2 + n)
                    for u in range(2):
                        j1 = (p[b1] + 1) // 2
                        c1 = wp.where(u == 0, j1, wp.where(p[b1] % 2 == 1, j1 - 1, j1 + 1))
                        for v in range(2):
                            j2 = (p[b2] + 1) // 2
                            c2 = wp.where(v == 0, j2, wp.where(p[b2] % 2 == 1, j2 - 1, j2 + 1))
                            w = wn * wp.where(u == 0, 0.75, 0.25) * wp.where(v == 0, 0.75, 0.25)
                            q = wp.vec3i(0, 0, 0)
                            q[a] = cn
                            q[b1] = c1
                            q[b2] = c2
                            if w > 0.0 and _inside(xc, q[0], q[1], q[2]):
                                s += w * xc[q[0], q[1], q[2]][a]
                add[a] = s
        xf[p[0], p[1], p[2]] = xf[p[0], p[1], p[2]] + add


class _Level:
    def __init__(self, shape, device):
        self.shape = shape
        self.n = int(np.prod(shape))
        d = device
        self.flags = wp.zeros(shape, dtype=wp.int32, device=d)
        self.vol = wp.zeros((7,) + shape, dtype=wp.float32, device=d)
        self.inv, self.x, self.x2, self.b, self.tmp = (wp.zeros(shape, dtype=wp.vec3, device=d) for _ in range(5))
        self.mask, self.scan, self.idx = (wp.zeros(self.n, dtype=wp.int32, device=d) for _ in range(3))
        self.cnt = wp.zeros(1, dtype=wp.int32, device=d)
        self.cst = wp.zeros(2, dtype=wp.float32, device=d)
        self.bucket = max(BLOCK, (self.n // 64 + BLOCK - 1) // BLOCK * BLOCK)
        self.dim = self.bucket

    def nbytes(self):
        return sum(a.capacity for a in (self.flags, self.vol, self.inv, self.x, self.x2, self.b, self.tmp,
                                        self.mask, self.scan, self.idx))


class ViscosityMultigrid:
    """The coarse levels and the V-cycle. The fine level is the caller's: its flags,
    volumes, inverse diagonal, active list, rhs (the CG residual) and two output buffers."""

    def __init__(self, shape, device):
        self.device = device
        self.levels: list[_Level] = []
        sh = tuple(int(s) for s in shape)
        while min(sh) - 2 >= 2 * MIN_INTERIOR:
            sh = coarse_shape(sh)
            self.levels.append(_Level(sh, device))

    def nbytes(self) -> int:
        return sum(lv.nbytes() for lv in self.levels)

    def setup(self, flags, vol, c2: float, ce: float):
        """Coarse flags, volumes, constants, inverse diagonals and active lists; returns
        the launch sizes (part of a CUDA graph's key)."""
        from .warp_viscosity_coupled import _compact_kernel, _inv_diag_kernel, _mask_kernel
        d = self.device
        f, v = flags, vol
        for l, lv in enumerate(self.levels, 1):
            wp.launch(_coarse_flags_kernel, dim=lv.shape, inputs=[f, lv.flags, OBSTACLE_SHARE], device=d)
            wp.launch(_coarse_vol_kernel, dim=lv.shape, inputs=[v, lv.vol], device=d)
            s = 0.25 ** l
            c2l, cel = float(np.float32(c2 * s)), float(np.float32(ce * s))
            lv.cst.assign(np.array([c2l, cel], np.float32))
            wp.launch(_inv_diag_kernel, dim=lv.shape, inputs=[lv.flags, lv.vol, lv.inv, c2l, cel], device=d)
            wp.launch(_mask_kernel, dim=lv.shape, inputs=[lv.inv, lv.mask], device=d)
            wp.utils.array_scan(lv.mask, lv.scan, inclusive=False)
            wp.launch(_compact_kernel, dim=lv.n, inputs=[lv.mask, lv.scan, lv.idx, lv.cnt], device=d)
            for a in (lv.x, lv.x2, lv.b, lv.tmp):
                a.zero_()
            f, v = lv.flags, lv.vol
        counts = [int(lv.cnt.numpy()[0]) for lv in self.levels]
        for lv, n in zip(self.levels, counts):
            lv.dim = max(1, (n + lv.bucket - 1) // lv.bucket) * lv.bucket
        return tuple(lv.dim for lv in self.levels)

    def _smooth(self, flags, vol, inv, bb, cst, idx, cnt, dim, bufs, sweeps, start_zero):
        """Damped Jacobi; bufs = [current, other]; returns the buffer holding x."""
        d = self.device
        cur, oth = bufs
        for k in range(sweeps):
            if k == 0 and start_zero:
                wp.launch(_smooth0_kernel, dim=dim, inputs=[inv, bb, cur, OMEGA, idx, cnt], device=d)
            else:
                wp.launch(_smooth_kernel, dim=dim, inputs=[flags, vol, inv, cur, oth, bb, cst, OMEGA, idx, cnt],
                          device=d)
                cur, oth = oth, cur
        return cur, oth

    def vcycle(self, fine, rhs, out, other, tmp):
        """out (or other) = V-cycle applied to rhs on the fine level; returns the array that
        holds the result. fine = (flags, vol, inv, cst, idx, cnt, dim)."""
        d = self.device
        levels = [fine] + [(lv.flags, lv.vol, lv.inv, lv.cst, lv.idx, lv.cnt, lv.dim) for lv in self.levels]
        bs = [rhs] + [lv.b for lv in self.levels]
        xs = [(out, other)] + [(lv.x, lv.x2) for lv in self.levels]
        ts = [tmp] + [lv.tmp for lv in self.levels]
        last = len(levels) - 1
        held = [None] * len(levels)
        for l in range(last):  # down
            fl, vo, iv, cs, ix, cn, dm = levels[l]
            held[l] = self._smooth(fl, vo, iv, bs[l], cs, ix, cn, dm, xs[l], SWEEPS, True)
            wp.launch(_residual_kernel, dim=dm, inputs=[fl, vo, iv, held[l][0], bs[l], ts[l], cs, ix, cn], device=d)
            c = levels[l + 1]
            wp.launch(_restrict_kernel, dim=c[6], inputs=[ts[l], c[2], bs[l + 1], c[4], c[5]], device=d)
        fl, vo, iv, cs, ix, cn, dm = levels[last]
        held[last] = self._smooth(fl, vo, iv, bs[last], cs, ix, cn, dm, xs[last], COARSE_SWEEPS, True)
        for l in range(last - 1, -1, -1):  # up
            fl, vo, iv, cs, ix, cn, dm = levels[l]
            wp.launch(_prolong_kernel, dim=dm, inputs=[held[l + 1][0], iv, held[l][0], ix, cn], device=d)
            held[l] = self._smooth(fl, vo, iv, bs[l], cs, ix, cn, dm, held[l], SWEEPS, False)
        return held[0][0]
