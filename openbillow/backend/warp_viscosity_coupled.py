# SPDX-License-Identifier: GPL-3.0-or-later
"""High Quality viscosity (CODE-LIQ-014): a solve that converges.

Classic stays in warp_viscosity.py, a Mantaflow-identical copy of three independent
CGs run in lockstep on one coupled system. That iteration does not converge on real
liquid states: the iteration cap decides the result.

This solves the same discrete system, with the same volumes, rhs and matrix apply
as warp_viscosity.py, but with one CG over all three components (the operator is
symmetric and positive semi-definite). Preconditioner (PRECOND): a geometric multigrid
V-cycle (warp_viscosity_mg.py, CODE-LIQ-034: about 12 iterations at 256 where Jacobi
needs about 320), with the Jacobi one as the fallback when it breaks down.

Stops when sqrt(r.z / r0.z0) < COUPLED_TOL, or at COUPLED_MAX_ITER as a safety
limit. Neither is a user setting. The default for quality HIGH; Classic never uses it.

On rows whose face holds no liquid (air faces next to the surface: viscous weights,
no mass) the operator is singular, and the two preconditioners leave different
zero-energy values there; after the velocity extrapolation that follows, the results
agree to the tolerance.
"""
from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from .base import PressureStats
from .warp_common import BLOCK, unravel
from .warp_viscosity import (CHECK_EVERY, ViscositySolver, _apply_row, _apply_velocities_kernel, _diag_row,
                             _row, _zero_kernel)

COUPLED_TOL = 1e-4        # on sqrt(r.z / r0.z0)
COUPLED_MAX_ITER = 4000   # safety only; a healthy solve stops on the tolerance
PRECOND = "MG"            # multigrid V-cycle (CODE-LIQ-034); "JACOBI" is the 2026-11 solve


@wp.kernel
def _inv_diag_kernel(flags: wp.array3d(dtype=wp.int32), vol: wp.array4d(dtype=wp.float32),
                     inv: wp.array3d(dtype=wp.vec3), c2: float, ce: float):
    """inv = 1 / diagonal on rows, 0 elsewhere (a zero row stays at x = 0)."""
    i, j, k = wp.tid()
    p = wp.vec3i(i, j, k)
    v = wp.vec3(0.0)
    for a in range(3):
        if _row(flags, a, p):
            d = _diag_row(vol, a, p, c2, ce)
            if d > 0.0:
                v[a] = 1.0 / d
    inv[i, j, k] = v


@wp.kernel
def _mask_kernel(inv: wp.array3d(dtype=wp.vec3), mask: wp.array(dtype=wp.int32)):
    """mask = 1 where any of the cell's three rows is non-zero (diagonal > 0)."""
    i, j, k = wp.tid()
    v = inv[i, j, k]
    mask[(i * inv.shape[1] + j) * inv.shape[2] + k] = wp.where(v[0] > 0.0 or v[1] > 0.0 or v[2] > 0.0, 1, 0)


@wp.kernel
def _compact_kernel(mask: wp.array(dtype=wp.int32), scan: wp.array(dtype=wp.int32),
                    idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """idx = the linear indices of the active cells, in order; cnt[0] = how many."""
    t = wp.tid()
    if mask[t] != 0:
        idx[scan[t]] = t
    if t == mask.shape[0] - 1:
        cnt[0] = scan[t] + mask[t]


@wp.kernel
def _apply_list_kernel(flags: wp.array3d(dtype=wp.int32), vol: wp.array4d(dtype=wp.float32),
                       inv: wp.array3d(dtype=wp.vec3), s: wp.array3d(dtype=wp.vec3),
                       tmp: wp.array3d(dtype=wp.vec3), cst: wp.array(dtype=wp.float32),
                       idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32),
                       sc: wp.array(dtype=wp.float64)):
    """tmp = A s on the active cells, sc[0] = s.As. A zero row (inv 0) has zero
    weights, so its column is zero too: the inactive faces neither change nor matter."""
    t = wp.tid()
    d = wp.vec3(0.0)
    sv = wp.vec3(0.0)
    if t < cnt[0]:
        p = unravel(idx[t], flags.shape[1], flags.shape[2])
        iv = inv[p[0], p[1], p[2]]
        for a in range(3):
            if iv[a] > 0.0:
                d[a] = _apply_row(flags, vol, s, a, p, cst[0], cst[1])
        tmp[p[0], p[1], p[2]] = d
        sv = s[p[0], p[1], p[2]]
    sd = wp.float64(d[0] * sv[0]) + wp.float64(d[1] * sv[1]) + wp.float64(d[2] * sv[2])
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(sd)), offset=0)


@wp.kernel
def _advance_precond_kernel(x: wp.array3d(dtype=wp.vec3), r: wp.array3d(dtype=wp.vec3),
                            s: wp.array3d(dtype=wp.vec3), tmp: wp.array3d(dtype=wp.vec3),
                            inv: wp.array3d(dtype=wp.vec3), z: wp.array3d(dtype=wp.vec3),
                            alpha: wp.array(dtype=wp.float32), idx: wp.array(dtype=wp.int32),
                            cnt: wp.array(dtype=wp.int32), sc: wp.array(dtype=wp.float64)):
    """x += alpha s, r -= alpha As, z = inv r, sc[3] = r.z (float64 sum)."""
    t = wp.tid()
    rz = wp.float64(0.0)
    if t < cnt[0]:
        p = unravel(idx[t], r.shape[1], r.shape[2])
        al = alpha[0]
        x[p[0], p[1], p[2]] = x[p[0], p[1], p[2]] + s[p[0], p[1], p[2]] * al
        rv = r[p[0], p[1], p[2]] - tmp[p[0], p[1], p[2]] * al
        r[p[0], p[1], p[2]] = rv
        zv = wp.cw_mul(rv, inv[p[0], p[1], p[2]])
        z[p[0], p[1], p[2]] = zv
        rz = wp.float64(rv[0]) * wp.float64(zv[0]) + wp.float64(rv[1]) * wp.float64(zv[1]) + wp.float64(rv[2]) * wp.float64(zv[2])
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(rz)), offset=3)


@wp.kernel
def _advance_kernel(x: wp.array3d(dtype=wp.vec3), r: wp.array3d(dtype=wp.vec3), s: wp.array3d(dtype=wp.vec3),
                    tmp: wp.array3d(dtype=wp.vec3), alpha: wp.array(dtype=wp.float32),
                    idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """x += alpha s, r -= alpha As (the multigrid preconditioner runs after)."""
    t = wp.tid()
    if t < cnt[0]:
        p = unravel(idx[t], r.shape[1], r.shape[2])
        al = alpha[0]
        x[p[0], p[1], p[2]] = x[p[0], p[1], p[2]] + s[p[0], p[1], p[2]] * al
        r[p[0], p[1], p[2]] = r[p[0], p[1], p[2]] - tmp[p[0], p[1], p[2]] * al


@wp.kernel
def _dot_kernel(r: wp.array3d(dtype=wp.vec3), z: wp.array3d(dtype=wp.vec3), idx: wp.array(dtype=wp.int32),
                cnt: wp.array(dtype=wp.int32), sc: wp.array(dtype=wp.float64)):
    """sc[3] = r.z over the active cells (float64 sum)."""
    t = wp.tid()
    rz = wp.float64(0.0)
    if t < cnt[0]:
        p = unravel(idx[t], r.shape[1], r.shape[2])
        rv = r[p[0], p[1], p[2]]
        zv = z[p[0], p[1], p[2]]
        rz = wp.float64(rv[0]) * wp.float64(zv[0]) + wp.float64(rv[1]) * wp.float64(zv[1]) + wp.float64(rv[2]) * wp.float64(zv[2])
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(rz)), offset=3)


@wp.kernel
def _precond_kernel(r: wp.array3d(dtype=wp.vec3), inv: wp.array3d(dtype=wp.vec3),
                    z: wp.array3d(dtype=wp.vec3), sc: wp.array(dtype=wp.float64)):
    """z = inv * r, sc[3] = r.z (float64 sum), whole grid (the start)."""
    t = wp.tid()
    nx, ny, nz = r.shape[0], r.shape[1], r.shape[2]
    rz = wp.float64(0.0)
    if t < nx * ny * nz:
        p = unravel(t, ny, nz)
        rv = r[p[0], p[1], p[2]]
        iv = inv[p[0], p[1], p[2]]
        zv = wp.cw_mul(rv, iv)
        z[p[0], p[1], p[2]] = zv
        rz = wp.float64(rv[0]) * wp.float64(zv[0]) + wp.float64(rv[1]) * wp.float64(zv[1]) + wp.float64(rv[2]) * wp.float64(zv[2])
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(rz)), offset=3)


@wp.kernel
def _copy_kernel(a: wp.array3d(dtype=wp.vec3), b: wp.array3d(dtype=wp.vec3)):
    i, j, k = wp.tid()
    b[i, j, k] = a[i, j, k]


@wp.kernel
def _init_kernel(sc: wp.array(dtype=wp.float64), rz: wp.array(dtype=wp.float64),
                 st: wp.array(dtype=wp.int32)):
    """rz[0] = r.z, rz[1] = r0.z0; st[0] = iterating, st[1] = iterations, st[2] = broke down."""
    rz[0] = sc[3]
    rz[1] = sc[3]
    st[0] = wp.where(sc[3] > wp.float64(0.0), 1, 0)
    st[1] = 0
    st[2] = 0


@wp.kernel
def _alpha_kernel(sc: wp.array(dtype=wp.float64), rz: wp.array(dtype=wp.float64),
                  alpha: wp.array(dtype=wp.float32), st: wp.array(dtype=wp.int32)):
    """alpha = r.z / s.As, the whole vector; s.As <= 0 ends the solve."""
    pap = sc[0]
    alpha[0] = 0.0
    if st[0] != 0:
        if pap > wp.float64(0.0):
            alpha[0] = wp.float32(rz[0] / pap)
        else:
            st[0] = 0
            st[2] = 1


@wp.kernel
def _beta_kernel(sc: wp.array(dtype=wp.float64), rz: wp.array(dtype=wp.float64),
                 beta: wp.array(dtype=wp.float32), st: wp.array(dtype=wp.int32),
                 tol2: wp.float64, max_iter: int):
    """beta = new r.z / old r.z; stop on the tolerance or the safety limit."""
    beta[0] = 0.0
    if st[0] != 0:
        st[1] = st[1] + 1
        new = sc[3]
        beta[0] = wp.float32(new / rz[0])
        rz[0] = new
        if new <= tol2 * rz[1] or st[1] >= max_iter:
            st[0] = 0


@wp.kernel
def _direction_kernel(z: wp.array3d(dtype=wp.vec3), s: wp.array3d(dtype=wp.vec3),
                      beta: wp.array(dtype=wp.float32), st: wp.array(dtype=wp.int32),
                      idx: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    """s = z + beta s on the active cells, unless the solve has just ended."""
    t = wp.tid()
    if st[0] != 0 and t < cnt[0]:
        p = unravel(idx[t], z.shape[1], z.shape[2])
        s[p[0], p[1], p[2]] = z[p[0], p[1], p[2]] + s[p[0], p[1], p[2]] * beta[0]


class CoupledViscositySolver:
    """One Jacobi-preconditioned CG over (u, v, w). Reuses a ViscositySolver for the
    volumes, the rhs and the matrix apply; adds 2 vec3 grids and 3 int grids (36 B/cell).

    The iterations run over a list of the active cells only (CODE-LIQ-033): a face with
    no liquid around it has a zero row and column, and in a typical liquid scene over 90 %
    of the faces are such air faces. Same result as running over the whole grid."""

    def __init__(self, base: ViscositySolver):
        self.base = base
        d, sh = base.device, base.shape
        self.device, self.shape = d, sh
        self.inv, self.z = (wp.zeros(sh, dtype=wp.vec3, device=d) for _ in range(2))
        self.mask, self.scan, self.idx = (wp.zeros(base.n, dtype=wp.int32, device=d) for _ in range(3))
        self.cnt = wp.zeros(1, dtype=wp.int32, device=d)
        self.rz = wp.zeros(2, dtype=wp.float64, device=d)
        self.alpha, self.beta = (wp.zeros(1, dtype=wp.float32, device=d) for _ in range(2))
        self.st = wp.zeros(3, dtype=wp.int32, device=d)
        self.st_host = wp.zeros(3, dtype=wp.int32, device="cpu", pinned=d.is_cuda)
        # launch size: the active count rounded up to a bucket, so a captured graph is reused
        self.bucket = max(BLOCK, (base.n // 64 + BLOCK - 1) // BLOCK * BLOCK)
        self.dim = self.bucket
        self._graph = None  # (key, CUDA graph of CHECK_EVERY iterations)
        from .warp_viscosity_mg import ViscosityMultigrid
        self.mg = ViscosityMultigrid(sh, d)  # CODE-LIQ-034; made here so nbytes() counts it
        self.z2 = wp.zeros(sh, dtype=wp.vec3, device=d)
        self.zout = self.z  # the array the preconditioner leaves z in

    def nbytes(self) -> int:
        return sum(a.capacity for a in (self.inv, self.z, self.mask, self.scan, self.idx)) + self.mg_nbytes()

    def mg_nbytes(self) -> int:
        return self.mg.nbytes() + self.z2.capacity

    def _compact(self, flags) -> int:
        """List the active cells; returns how many."""
        d = self.device
        wp.launch(_mask_kernel, dim=self.shape, inputs=[self.inv, self.mask], device=d)
        wp.utils.array_scan(self.mask, self.scan, inclusive=False)
        wp.launch(_compact_kernel, dim=self.base.n, inputs=[self.mask, self.scan, self.idx, self.cnt], device=d)
        n = int(self.cnt.numpy()[0])
        self.dim = max(1, (n + self.bucket - 1) // self.bucket) * self.bucket
        return n

    def _fine(self, flags):
        b = self.base
        return (flags, b.vol, self.inv, b.cst, self.idx, self.cnt, self.dim)

    def _mg_precond(self, flags):
        """zout = V-cycle(r), sc[3] = r.zout."""
        b, d = self.base, self.device
        self.zout = self.mg.vcycle(self._fine(flags), b.r, self.z, self.z2, b.tmp)
        wp.launch(_zero_kernel, dim=1, inputs=[b.sc], device=d)
        wp.launch(_dot_kernel, dim=self.dim, block_dim=BLOCK, inputs=[b.r, self.zout, self.idx, self.cnt, b.sc],
                  device=d)

    def _one(self, flags, tol2, max_iter, mg):
        b, d, n = self.base, self.device, self.dim
        lst = [self.idx, self.cnt]
        wp.launch(_zero_kernel, dim=1, inputs=[b.sc], device=d)
        wp.launch(_apply_list_kernel, dim=n, block_dim=BLOCK,
                  inputs=[flags, b.vol, self.inv, b.s, b.tmp, b.cst, *lst, b.sc], device=d)
        wp.launch(_alpha_kernel, dim=1, inputs=[b.sc, self.rz, self.alpha, self.st], device=d)
        if mg:
            wp.launch(_advance_kernel, dim=n, inputs=[b.x, b.r, b.s, b.tmp, self.alpha, *lst], device=d)
            self._mg_precond(flags)
        else:
            wp.launch(_advance_precond_kernel, dim=n, block_dim=BLOCK,
                      inputs=[b.x, b.r, b.s, b.tmp, self.inv, self.z, self.alpha, *lst, b.sc], device=d)
        wp.launch(_beta_kernel, dim=1, inputs=[b.sc, self.rz, self.beta, self.st, tol2, max_iter], device=d)
        wp.launch(_direction_kernel, dim=n, inputs=[self.zout if mg else self.z, b.s, self.beta, self.st, *lst],
                  device=d)

    def _batch(self, flags, tol2, max_iter, mg):
        for _ in range(CHECK_EVERY):
            self._one(flags, tol2, max_iter, mg)
        wp.copy(self.st_host, self.st)

    def solve(self, flags, phi, vel, viscosity: float, dt: float, dx: float,
              tol: float = COUPLED_TOL, max_iter: int = COUPLED_MAX_ITER,
              history: list | None = None, precond: str | None = None) -> PressureStats:
        """Solve and write the velocities; `history` (measurement only) collects
        sqrt(r.z / r0.z0) per iteration and turns the CUDA graph off. precond: "MG"
        (default, PRECOND) or "JACOBI"; a multigrid solve that breaks down or reaches
        max_iter is repeated with Jacobi. Stats: iterations (both solves when it falls
        back), final sqrt(r.z / r0.z0), and whether it stopped without reaching `tol`."""
        b, d = self.base, self.device
        mg = (precond or PRECOND) == "MG"
        b.prepare(flags, phi, vel, viscosity, dt, dx)
        c2, ce = b.constants(viscosity, dt, dx)
        wp.launch(_inv_diag_kernel, dim=self.shape, inputs=[flags, b.vol, self.inv, c2, ce], device=d)
        wp.launch(_zero_kernel, dim=1, inputs=[b.sc], device=d)
        wp.launch(_precond_kernel, dim=b.padded, block_dim=BLOCK, inputs=[b.r, self.inv, self.z, b.sc], device=d)
        self._compact(flags)
        key = (flags.ptr, tol, max_iter, self.dim, mg)
        if mg:
            key += self.mg.setup(flags, b.vol, c2, ce)
            for a in (b.tmp, self.z2):  # read off the active cells by the transfers and smoother
                a.zero_()
            self._mg_precond(flags)
        z0 = self.zout if mg else self.z
        wp.launch(_init_kernel, dim=1, inputs=[b.sc, self.rz, self.st], device=d)
        wp.launch(_copy_kernel, dim=self.shape, inputs=[z0, b.s], device=d)
        tol2 = wp.float64(tol * tol)
        done = 0
        while done < max_iter:
            if history is not None:
                self._one(flags, tol2, max_iter, mg)
                wp.copy(self.st_host, self.st)
                wp.synchronize_device(d)
                rz = self.rz.numpy()
                history.append(float(np.sqrt(max(rz[0], 0.0) / rz[1])) if rz[1] > 0 else 0.0)
                done += 1
            else:
                if not b.use_graph:
                    self._batch(flags, tol2, max_iter, mg)
                else:
                    if self._graph is None or self._graph[0] != key:
                        with wp.ScopedCapture(device=d) as cap:
                            self._batch(flags, tol2, max_iter, mg)
                        self._graph = (key, cap.graph)
                    wp.capture_launch(self._graph[1])
                done += CHECK_EVERY
                wp.synchronize_device(d)
            if not self.st_host.numpy()[0]:
                break
        st, rz = self.st.numpy(), self.rz.numpy()
        rel = float(np.sqrt(max(rz[0], 0.0) / rz[1])) if rz[1] > 0 else 0.0
        failed = bool(rel > tol) or bool(st[2]) or not np.isfinite(rel)
        if mg and failed:  # safety net: the Jacobi solve always converges
            again = self.solve(flags, phi, vel, viscosity, dt, dx, tol, max_iter, history, "JACOBI")
            return PressureStats(int(st[1]) + again.iterations, again.residual, again.capped)
        wp.launch(_apply_velocities_kernel, dim=self.shape, inputs=[flags, b.x, vel], device=d)
        return PressureStats(int(st[1]), rel, failed)
