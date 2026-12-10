# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin-film (lubrication) puddle step for the Warp backend (CODE-LIQ-032).

Height h(x, y) of a liquid film on the floor, cell-centred on an nx x ny grid of square cells dx.
    h_t = -div q,   q = -M(h) grad p,   M = h^3 / (3 mu)            (no-slip lubrication flux)
    p = rho g h - gamma lap h - Pi(h)
    Pi(h) = B [(h*/h)^3 - (h*/h)^2],  B = 2 gamma (1 - cos theta_e) / h*   (per cell)
Pi is the Schwartz-Eley disjoining pressure (J. Colloid Interface Sci. 202, 173, 1998; (n, m) =
(3, 2)): it holds a precursor film h* outside the puddle and sets the equilibrium contact angle
theta_e. Model review: Oron, Davis and Bankoff, Rev. Mod. Phys. 69, 931 (1997).

Step (semi-implicit, mobility frozen at h^n): with K = diag(rho g + eps + c) + gamma L (L = -lap,
Neumann walls), -Pi(h) is linearised as -Pi(h^n) + c (h - h^n), c = |Pi'(h^n)| (at least
max Pi' near the contact line: a stabilised linear scheme). The unknowns are the increment
d = h - h^n and the new p:
    d + dt L_M p = 0,    p - K d = p0,          L_M u = -div(M grad u),
with p0 = rho g h^n - gamma lap h^n - Pi(h^n) the explicit pressure. (Solving for h itself puts
-c h^n into the right side and (rho g + c) h into K h; in float32 these cancel to round-off of
c h^n, which with a per-cell c is a fixed pressure noise that pumps the precursor film.)
It is solved with geometric multigrid V-cycles (collective red-black Gauss-Seidel on the 2x2
(h, p) block of each cell, rediscretised coarse levels with averaged face mobility, bilinear
prolongation), the standard method for thin films (Lee, Thompson and Gaskell, Comput. Fluids
36, 838, 2007). The last step applies h = h^n - dt L_M p as face fluxes, so mass is conserved to
round-off whatever the solver tolerance. Walls (domain edges) carry no flux.
"""
from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})

from .warp_common import BLOCK

NU = 2            # pre- and post-smoothing sweeps (each a red and a black pass)
COARSE_SWEEPS = 40
STALL_OK = 10.0   # a residual stalled at the float32 floor is accepted below STALL_OK x tolerance
SBAND = 10.0     # stabilise cells below SBAND h* with the largest concave Pi curvature
COARSEST = 6      # stop coarsening at this many cells on the short side

# cst per level (float32): 0 dt, 1 g = gamma/dx^2, 2 rg = rho g + eps, 3 inv_dx2
# fine-level par (float32): 0 hstar, 1 mob = 1/(3 mu), 2 h_ref (relative-change floor)
# sc (float64): 0 |R1|^2, 1 |R2|^2, 3 mass after, 4 mass before


@wp.func
def _nbs(i: int, j: int, nx: int, ny: int):
    n = int(0)
    if i > 0:
        n += 1
    if j > 0:
        n += 1
    if i < nx - 1:
        n += 1
    if j < ny - 1:
        n += 1
    return n


@wp.func
def _Kv(a: wp.array2d(dtype=wp.float32), c: wp.array2d(dtype=wp.float32), i: int, j: int,
        g: float, rg: float):
    """(K a)_ij = (rho g + eps + c) a - gamma lap a, Neumann walls."""
    return _K0v(a, i, j, g, rg) + c[i, j] * a[i, j]


@wp.func
def _K0v(a: wp.array2d(dtype=wp.float32), i: int, j: int, g: float, rg: float):
    """(rho g + eps) a - gamma lap a."""
    nx, ny = a.shape[0], a.shape[1]
    v = a[i, j]
    s = float(0.0)
    if i > 0:
        s += v - a[i - 1, j]
    if i < nx - 1:
        s += v - a[i + 1, j]
    if j > 0:
        s += v - a[i, j - 1]
    if j < ny - 1:
        s += v - a[i, j + 1]
    return rg * v + g * s


@wp.func
def _Lv(a: wp.array2d(dtype=wp.float32), mx: wp.array2d(dtype=wp.float32),
        my: wp.array2d(dtype=wp.float32), i: int, j: int, inv_dx2: float):
    """(L_M a)_ij = -div(M grad a): face mobility times the jump, no flux through walls. The
    two cells of a face compute exactly opposite fluxes, so the sum over cells telescopes."""
    nx, ny = a.shape[0], a.shape[1]
    v = a[i, j]
    s = float(0.0)
    if i > 0:
        s += mx[i - 1, j] * (v - a[i - 1, j])
    if i < nx - 1:
        s += mx[i, j] * (v - a[i + 1, j])
    if j > 0:
        s += my[i, j - 1] * (v - a[i, j - 1])
    if j < ny - 1:
        s += my[i, j] * (v - a[i, j + 1])
    return s * inv_dx2


@wp.kernel
def _prep_kernel(h: wp.array2d(dtype=wp.float64), bco: wp.array2d(dtype=wp.float32),
                 par: wp.array(dtype=wp.float32), hn: wp.array2d(dtype=wp.float32),
                 hf: wp.array2d(dtype=wp.float32), hn64: wp.array2d(dtype=wp.float64),
                 c: wp.array2d(dtype=wp.float32), f: wp.array2d(dtype=wp.float32),
                 mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    nx, ny = h.shape[0], h.shape[1]
    hs = par[0]
    mob = par[1]
    hn64[i, j] = h[i, j]
    v = wp.float32(h[i, j])
    hn[i, j] = v
    hf[i, j] = 0.0  # the increment d
    he = wp.max(v, 0.05 * hs)  # Pi is singular at h = 0; the precursor keeps h near h*
    a = hs / he
    b = bco[i, j]
    pi = b * (a * a * a - a * a)
    dpi = b * a * a / (he * he) * (2.0 * he - 3.0 * hs)  # Pi'(h)
    # Implicit coefficient: |Pi'| (the convex part makes the step stiff-stable, the concave part
    # is a stabilisation term S (h - h^n) that leaves steady states unchanged). Near the contact
    # line, where h can cross the concave range within one step, S is at least the largest
    # concave curvature, max Pi' = B / (16 h*) at h = 2 h*.
    ci = wp.abs(dpi)
    if v < SBAND * hs:
        ci = wp.max(ci, b / (16.0 * hs))
    c[i, j] = ci
    f[i, j] = -pi  # _init_p_kernel adds (rho g + eps) h^n - gamma lap h^n
    v3 = wp.max(v, 0.0)
    v3 = v3 * v3 * v3
    mxv = float(0.0)
    if i < nx - 1:
        w = wp.max(wp.float32(h[i + 1, j]), 0.0)
        mxv = 0.5 * (v3 + w * w * w) * mob
    myv = float(0.0)
    if j < ny - 1:
        w = wp.max(wp.float32(h[i, j + 1]), 0.0)
        myv = 0.5 * (v3 + w * w * w) * mob
    mx[i, j] = mxv
    my[i, j] = myv


@wp.kernel
def _init_p_kernel(hn: wp.array2d(dtype=wp.float32), f: wp.array2d(dtype=wp.float32),
                   cst: wp.array(dtype=wp.float32), p: wp.array2d(dtype=wp.float32)):
    """f = p0 = the explicit pressure, and the first guess p = p0 (d = 0)."""
    i, j = wp.tid()
    v = _K0v(hn, i, j, cst[1], cst[2]) + f[i, j]
    f[i, j] = v
    p[i, j] = v


@wp.kernel
def _coef_kernel(mxf: wp.array2d(dtype=wp.float32), myf: wp.array2d(dtype=wp.float32),
                 cf: wp.array2d(dtype=wp.float32), mxc: wp.array2d(dtype=wp.float32),
                 myc: wp.array2d(dtype=wp.float32), cc: wp.array2d(dtype=wp.float32)):
    """Coarse coefficients: c averaged over the children, a coarse face mobility = the mean of
    the fine faces it covers."""
    I, J = wp.tid()
    nfx, nfy = cf.shape[0], cf.shape[1]
    ncx, ncy = cc.shape[0], cc.shape[1]
    s = float(1e30)
    for a in range(2):
        for b in range(2):
            i = 2 * I + a
            j = 2 * J + b
            if i < nfx and j < nfy:
                s = wp.min(s, cf[i, j])
    cc[I, J] = s
    m = float(0.0)
    if I < ncx - 1:
        i = 2 * I + 1
        m = mxf[i, 2 * J]
        if 2 * J + 1 < nfy:
            m = 0.5 * (m + mxf[i, 2 * J + 1])
    mxc[I, J] = m
    m = float(0.0)
    if J < ncy - 1:
        j = 2 * J + 1
        m = myf[2 * I, j]
        if 2 * I + 1 < nfx:
            m = 0.5 * (m + myf[2 * I + 1, j])
    myc[I, J] = m


@wp.kernel
def _smooth_kernel(color: int, h: wp.array2d(dtype=wp.float32), p: wp.array2d(dtype=wp.float32),
                   F1: wp.array2d(dtype=wp.float32), F2: wp.array2d(dtype=wp.float32),
                   mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32),
                   c: wp.array2d(dtype=wp.float32), cst: wp.array(dtype=wp.float32)):
    """Collective Gauss-Seidel: solve the 2x2 block of cell (i, j) with the neighbours fixed.
    h + a p = R1,  -k h + p = R2  (a = dt sum M / dx^2, k = rho g + eps + c + n gamma / dx^2)."""
    i, j = wp.tid()
    if ((i + j) & 1) != color:
        return
    nx, ny = h.shape[0], h.shape[1]
    dt, g, rg, idx2 = cst[0], cst[1], cst[2], cst[3]
    ms = float(0.0)
    mp = float(0.0)
    hs = float(0.0)
    n = float(0.0)
    if i > 0:
        m = mx[i - 1, j]
        ms += m
        mp += m * p[i - 1, j]
        hs += h[i - 1, j]
        n += 1.0
    if i < nx - 1:
        m = mx[i, j]
        ms += m
        mp += m * p[i + 1, j]
        hs += h[i + 1, j]
        n += 1.0
    if j > 0:
        m = my[i, j - 1]
        ms += m
        mp += m * p[i, j - 1]
        hs += h[i, j - 1]
        n += 1.0
    if j < ny - 1:
        m = my[i, j]
        ms += m
        mp += m * p[i, j + 1]
        hs += h[i, j + 1]
        n += 1.0
    a = dt * idx2 * ms
    k = rg + c[i, j] + g * n
    r1 = F1[i, j] + dt * idx2 * mp
    r2 = F2[i, j] - g * hs
    det = 1.0 + a * k
    h[i, j] = (r1 - a * r2) / det
    p[i, j] = (r2 + k * r1) / det


@wp.kernel
def _resid_kernel(h: wp.array2d(dtype=wp.float32), p: wp.array2d(dtype=wp.float32),
                  F1: wp.array2d(dtype=wp.float32), F2: wp.array2d(dtype=wp.float32),
                  mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32),
                  c: wp.array2d(dtype=wp.float32), cst: wp.array(dtype=wp.float32),
                  R1: wp.array2d(dtype=wp.float32), R2: wp.array2d(dtype=wp.float32),
                  sc: wp.array(dtype=wp.float64)):
    t = wp.tid()
    nx, ny = h.shape[0], h.shape[1]
    a = float(0.0)
    b = float(0.0)
    if t < nx * ny:
        i = t // ny
        j = t - i * ny
        a = F1[i, j] - h[i, j] - cst[0] * _Lv(p, mx, my, i, j, cst[3])
        b = F2[i, j] - p[i, j] + _Kv(h, c, i, j, cst[1], cst[2])
        R1[i, j] = a
        R2[i, j] = b
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(wp.float64(a * a))), offset=0)
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(wp.float64(b * b))), offset=1)


@wp.kernel
def _restrict_kernel(R1: wp.array2d(dtype=wp.float32), R2: wp.array2d(dtype=wp.float32),
                     F1: wp.array2d(dtype=wp.float32), F2: wp.array2d(dtype=wp.float32),
                     h: wp.array2d(dtype=wp.float32), p: wp.array2d(dtype=wp.float32)):
    """Coarse rhs = mean of the children's residuals; coarse unknowns start at zero."""
    I, J = wp.tid()
    nfx, nfy = R1.shape[0], R1.shape[1]
    s1 = float(0.0)
    s2 = float(0.0)
    n = float(0.0)
    for a in range(2):
        for b in range(2):
            i = 2 * I + a
            j = 2 * J + b
            if i < nfx and j < nfy:
                s1 += R1[i, j]
                s2 += R2[i, j]
                n += 1.0
    F1[I, J] = s1 / n
    F2[I, J] = s2 / n
    h[I, J] = 0.0
    p[I, J] = 0.0


@wp.func
def _bil(a: wp.array2d(dtype=wp.float32), I: int, J: int, I2: int, J2: int):
    return 0.5625 * a[I, J] + 0.1875 * (a[I2, J] + a[I, J2]) + 0.0625 * a[I2, J2]


@wp.kernel
def _prolong_kernel(hc: wp.array2d(dtype=wp.float32), pc: wp.array2d(dtype=wp.float32),
                    h: wp.array2d(dtype=wp.float32), p: wp.array2d(dtype=wp.float32)):
    """Bilinear (cell-centred 9/16, 3/16, 3/16, 1/16) correction, clamped at the walls."""
    i, j = wp.tid()
    ncx, ncy = hc.shape[0], hc.shape[1]
    I = i // 2
    J = j // 2
    I2 = I - 1
    if (i & 1) == 1:
        I2 = I + 1
    J2 = J - 1
    if (j & 1) == 1:
        J2 = J + 1
    I2 = wp.clamp(I2, 0, ncx - 1)
    J2 = wp.clamp(J2, 0, ncy - 1)
    h[i, j] = h[i, j] + _bil(hc, I, J, I2, J2)
    p[i, j] = p[i, j] + _bil(pc, I, J, I2, J2)


@wp.func
def _div64(p: wp.array2d(dtype=wp.float32), mx: wp.array2d(dtype=wp.float32),
           my: wp.array2d(dtype=wp.float32), i: int, j: int):
    """Sum of the four face fluxes M (p_i - p_j) of cell (i, j), each computed in float32 exactly
    as its neighbour computes the opposite one, summed in float64."""
    nx, ny = p.shape[0], p.shape[1]
    v = p[i, j]
    s = wp.float64(0.0)
    if i > 0:
        s += wp.float64(mx[i - 1, j] * (v - p[i - 1, j]))
    if i < nx - 1:
        s += wp.float64(mx[i, j] * (v - p[i + 1, j]))
    if j > 0:
        s += wp.float64(my[i, j - 1] * (v - p[i, j - 1]))
    if j < ny - 1:
        s += wp.float64(my[i, j] * (v - p[i, j + 1]))
    return s


@wp.kernel
def _commit_kernel(hn: wp.array2d(dtype=wp.float64), p: wp.array2d(dtype=wp.float32),
                   mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32),
                   cst: wp.array(dtype=wp.float32), par: wp.array(dtype=wp.float32),
                   h: wp.array2d(dtype=wp.float64), sc: wp.array(dtype=wp.float64),
                   res: wp.array(dtype=wp.float32)):
    """h = h^n - dt L_M p: the conservative flux update, in float64 so that the mass holds over
    100 000s of steps. sc[3] = mass after, sc[4] = mass before (sums of h); res[0] = max |dh| /
    (h^n + h_ref), res[1] = -min h."""
    t = wp.tid()
    nx, ny = hn.shape[0], hn.shape[1]
    m1 = wp.float64(0.0)
    m0 = wp.float64(0.0)
    rel = float(0.0)
    neg = float(-1e30)
    if t < nx * ny:
        i = t // ny
        j = t - i * ny
        a = hn[i, j]
        v = a - wp.float64(cst[0]) * wp.float64(cst[3]) * _div64(p, mx, my, i, j)
        h[i, j] = v
        m0 = a
        m1 = v
        rel = wp.float32(wp.abs(v - a)) / (wp.max(wp.float32(a), 0.0) + par[2])
        neg = -wp.float32(v)
        if not wp.isfinite(v):
            rel = 1e30
            neg = 1e30
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(m1)), offset=3)
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(m0)), offset=4)
    tm = wp.tile_max(wp.tile(rel))
    wp.atomic_max(res, 0, tm[0])
    tn = wp.tile_max(wp.tile(neg))
    wp.atomic_max(res, 1, tn[0])


@wp.kernel
def _evaporate_kernel(h: wp.array2d(dtype=wp.float64), depth: float, hs: float,
                      sc: wp.array(dtype=wp.float64)):
    """Remove up to depth (m) of liquid from each cell, ramped from 0 at 1.5 h* to full at 2.5 h*.
    The precursor is not liquid: next to a puddle it sits up to 1.5 h* (the top of its branch of
    p(h), where -Pi peaks), and evaporating it there drains the puddle through the whole floor.
    sc[0] += the depth removed (sum over cells)."""
    t = wp.tid()
    nx, ny = h.shape[0], h.shape[1]
    d = wp.float64(0.0)
    if t < nx * ny:
        i = t // ny
        j = t - i * ny
        v = h[i, j]
        ex = v - wp.float64(1.5 * hs)
        if ex > wp.float64(0.0):
            w = wp.min(ex / wp.float64(hs), wp.float64(1.0))
            d = wp.min(wp.float64(depth) * w, ex)
            h[i, j] = v - d
    wp.tile_atomic_add(sc, wp.tile_sum(wp.tile(d)), offset=0)


@wp.kernel
def _inflow_kernel(h: wp.array2d(dtype=wp.float64), rate: wp.array2d(dtype=wp.float32), dt: float):
    i, j = wp.tid()
    h[i, j] = h[i, j] + wp.float64(rate[i, j]) * wp.float64(dt)


@wp.kernel
def _copy64_kernel(src: wp.array2d(dtype=wp.float64), dst: wp.array2d(dtype=wp.float64)):
    i, j = wp.tid()
    dst[i, j] = src[i, j]


class _Level:
    def __init__(self, shape, dx, d):
        self.shape = shape
        self.dx = dx
        self.n = shape[0] * shape[1]
        self.padded = (self.n + BLOCK - 1) // BLOCK * BLOCK
        z = lambda: wp.zeros(shape, dtype=wp.float32, device=d)  # noqa: E731
        self.h, self.p, self.F1, self.F2, self.R1, self.R2, self.mx, self.my, self.c = (z() for _ in range(9))
        self.cst = wp.zeros(4, dtype=wp.float32, device=d)
        self.sc = wp.zeros(5, dtype=wp.float64, device=d)


class ThinFilmSolver:
    """One film on an nx x ny grid. The solver logic (time step control, sources, output) is in
    openbillow/thin_film.py; this class only holds the arrays and runs one implicit step."""

    def __init__(self, shape, dx: float, device):
        self.device = d = wp.get_device(device)
        self.shape = (int(shape[0]), int(shape[1]))
        self.dx = float(dx)
        self.levels = [_Level(self.shape, self.dx, d)]
        while min(self.levels[-1].shape) > COARSEST:
            sh = self.levels[-1].shape
            self.levels.append(_Level(((sh[0] + 1) // 2, (sh[1] + 1) // 2), self.levels[-1].dx * 2.0, d))
        L0 = self.levels[0]
        z = lambda: wp.zeros(self.shape, dtype=wp.float32, device=d)  # noqa: E731
        self.hn, self.bco = z(), z()
        self.h = wp.zeros(self.shape, dtype=wp.float64, device=d)  # the film height (master copy)
        self.hn64 = wp.zeros(self.shape, dtype=wp.float64, device=d)
        self.par = wp.zeros(3, dtype=wp.float32, device=d)
        self.res = wp.zeros(2, dtype=wp.float32, device=d)
        pinned = d.is_cuda
        self.sc_host = wp.zeros(5, dtype=wp.float64, device="cpu", pinned=pinned)
        self.res_host = wp.zeros(2, dtype=wp.float32, device="cpu", pinned=pinned)
        self.inflow = None  # source rate dh/dt per cell (m/s), float32
        self.use_graph = d.is_cuda
        self._graph = None
        self._phys = None

    def nbytes(self) -> int:
        return sum(L.n * 9 * 4 for L in self.levels) + 3 * self.levels[0].n * 4 + 2 * self.levels[0].n * 8

    # -- data ------------------------------------------------------------------------------
    def set_height(self, h: np.ndarray) -> None:
        self.h.assign(np.ascontiguousarray(h, np.float64))

    def height(self) -> np.ndarray:
        return self.h.numpy()

    def set_disjoining(self, b: np.ndarray) -> None:
        """B per cell (Pa): 2 gamma (1 - cos theta_e) / h*."""
        self.bco.assign(np.ascontiguousarray(b, np.float32))

    def set_params(self, gamma: float, rho_g: float, mu: float, hstar: float, eps: float,
                   tol: float, h_ref: float, max_cycles: int) -> None:
        self._phys = (gamma, rho_g + eps)
        self.hstar = float(hstar)
        self.tol = float(tol)
        self.max_cycles = int(max_cycles)
        self.par.assign(np.array([hstar, 1.0 / (3.0 * mu), h_ref], np.float32))

    def mass(self) -> float:
        """Sum of h (m) in float64."""
        return float(np.sum(self.h.numpy()))

    # -- multigrid ---------------------------------------------------------------------------
    def _smooth(self, L, sweeps):
        for _ in range(sweeps):
            for color in (0, 1):
                wp.launch(_smooth_kernel, dim=L.shape,
                          inputs=[color, L.h, L.p, L.F1, L.F2, L.mx, L.my, L.c, L.cst], device=self.device)

    def _resid(self, L):
        wp.launch(_resid_kernel, dim=L.padded, block_dim=BLOCK,
                  inputs=[L.h, L.p, L.F1, L.F2, L.mx, L.my, L.c, L.cst, L.R1, L.R2, L.sc], device=self.device)

    def _vcycle(self):
        d = self.device
        n = len(self.levels)
        for k in range(n - 1):
            L, C = self.levels[k], self.levels[k + 1]
            self._smooth(L, NU)
            self._resid(L)
            wp.launch(_restrict_kernel, dim=C.shape, inputs=[L.R1, L.R2, C.F1, C.F2, C.h, C.p], device=d)
        self._smooth(self.levels[-1], COARSE_SWEEPS)
        for k in range(n - 2, -1, -1):
            L, C = self.levels[k], self.levels[k + 1]
            wp.launch(_prolong_kernel, dim=L.shape, inputs=[C.h, C.p, L.h, L.p], device=d)
            self._smooth(L, NU)
        L0 = self.levels[0]
        L0.sc.zero_()
        self._resid(L0)

    def step(self, dt: float) -> dict:
        """One implicit step of dt seconds from the current h. Returns V-cycles, the residual
        reduction, max relative change, min h and the mass before and after (sums of h,
        float64). The caller rejects the step with restore()."""
        d = self.device
        gamma, rg = self._phys
        for L in self.levels:
            idx2 = 1.0 / (L.dx * L.dx)
            L.cst.assign(np.array([dt, gamma * idx2, rg, idx2], np.float32))
        L0 = self.levels[0]
        wp.launch(_prep_kernel, dim=L0.shape, inputs=[self.h, self.bco, self.par, self.hn, L0.h, self.hn64,
                                                      L0.c, L0.F2,
                                                      L0.mx, L0.my], device=d)
        L0.F1.zero_()
        wp.launch(_init_p_kernel, dim=L0.shape, inputs=[self.hn, L0.F2, L0.cst, L0.p], device=d)
        for k in range(len(self.levels) - 1):
            F, C = self.levels[k], self.levels[k + 1]
            wp.launch(_coef_kernel, dim=C.shape, inputs=[F.mx, F.my, F.c, C.mx, C.my, C.c], device=d)
        L0.sc.zero_()
        self._resid(L0)
        wp.copy(self.sc_host, L0.sc)
        wp.synchronize_device(d)
        r0 = float(np.sqrt(self.sc_host.numpy()[0]))
        r = r0
        cycles = 0
        stalled = False
        atol = self.tol * np.sqrt(L0.n)  # tol is the rms of R1 (m): the commit differs from the solve by R1
        while r > atol and cycles < self.max_cycles and not stalled:
            if self.use_graph:
                if self._graph is None:
                    with wp.ScopedCapture(device=d) as cap:
                        self._vcycle()
                    self._graph = cap.graph
                wp.capture_launch(self._graph)
            else:
                self._vcycle()
            wp.copy(self.sc_host, L0.sc)
            wp.synchronize_device(d)
            sc = self.sc_host.numpy()
            r_prev, r = r, float(np.sqrt(sc[0]))
            cycles += 1
            if not np.isfinite(r):
                break
            stalled = r > 0.8 * r_prev  # float32 floor: more cycles change nothing
        L0.sc.zero_()
        self.res.assign(np.array([0.0, -1e30], np.float32))
        wp.launch(_commit_kernel, dim=L0.padded, block_dim=BLOCK,
                  inputs=[self.hn64, L0.p, L0.mx, L0.my, L0.cst, self.par, self.h, L0.sc, self.res], device=d)
        wp.copy(self.sc_host, L0.sc)
        wp.copy(self.res_host, self.res)
        wp.synchronize_device(d)
        sc, res = self.sc_host.numpy(), self.res_host.numpy()
        return {"iters": cycles, "resid": r / r0 if r0 > 0 else 0.0,
                "converged": bool(np.isfinite(r) and (r <= atol or (stalled and r <= STALL_OK * atol))),
                "rel_change": float(res[0]), "min_h": float(-res[1]),
                "mass_after": float(sc[3]), "mass_before": float(sc[4])}

    def evaporate(self, depth: float) -> float:
        """Take depth (m) off every wet cell (evaporation or burning over one step); returns the
        sum of h removed (float64), for the mass bookkeeping."""
        L0 = self.levels[0]
        L0.sc.zero_()
        wp.launch(_evaporate_kernel, dim=L0.padded, block_dim=BLOCK,
                  inputs=[self.h, float(depth), self.hstar, L0.sc], device=self.device)
        wp.copy(self.sc_host, L0.sc)
        wp.synchronize_device(self.device)
        return float(self.sc_host.numpy()[0])

    def set_inflow(self, rate: np.ndarray | None) -> float:
        """Source rate dh/dt per cell (m/s), None for none. Returns its sum (m/s, float64, of the
        float32 values the GPU adds), for the mass bookkeeping."""
        if rate is None:
            self.inflow = None
            return 0.0
        r = np.ascontiguousarray(rate, np.float32)
        if self.inflow is None:
            self.inflow = wp.zeros(self.shape, dtype=wp.float32, device=self.device)
        self.inflow.assign(r)
        return float(np.sum(r, dtype=np.float64))

    def add_inflow(self, dt: float) -> None:
        """h += dt * inflow rate (after a committed step)."""
        if self.inflow is not None:
            wp.launch(_inflow_kernel, dim=self.shape, inputs=[self.h, self.inflow, float(dt)],
                      device=self.device)

    def restore(self) -> None:
        wp.launch(_copy64_kernel, dim=self.shape, inputs=[self.hn64, self.h], device=self.device)
