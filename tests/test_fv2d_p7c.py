"""Gates G7c.1-G7c.10 of card TASK-20261012-03 P7c (the cylinder r <= R,
0 <= z <= H by azimuthal orders m in ``msrnoise.fv2d``, geometry 'rz';
design 7D.7 of the P7 addendum of 2026-11-03), with the owner's
post-results rulings of 2026-11-13 (originals kept in the card and in the
final verdict records):

* G7c.3: M = 128 azimuthal orders (original: M = 64, 2/40 fail);
* G7c.8: C at 100 rad/s on 16 x 1024/2048/4096 cells; the 2-G m = 0 flux
  at 100 rad/s on (120, 256)/(240, 512) for phi1 and, for phi0, on
  (240, 512)/(480, 1024) for the channel and mixed inlets with the open
  inlet reported (original: the card's three meshes for every field,
  20/105 fail);
* G7c.9: order on (120, 256)/(240, 512), the six items at 0.1 rad/s
  accepted on the diagnosis (original: (30, 64)/(60, 128)/(120, 256),
  22/64 fail).

References, derived here from the card and not read from the code under
test or the implementer's drivers:

* own r-z metric: volumes per radian (r_(i+1)^2 - r_i^2)/2, face areas the
  edges r_f (the axis 0), column cross-sections pi (r_(i+1)^2 - r_i^2);
* an own radial operator (``my_radial``: conductance D r_f/(c_(i+1) - c_i)
  between midpoints, the wall half-cell current D R/(dr_b/2), the order
  term D m^2/c_i^2) and an own order-m block (``my_block``: per column
  ``flowing.coupled_block_arrays`` with that column's speed, the mixed
  rank-1 coupling on order 0 only, this file's unknown order);
* own source projections (``my_section_integrals``: the arc half-angle by
  the law of cosines through atan2, Gauss-Legendre in the angle psi of the
  section circle, 48 and 96 nodes per piece), own detector rows and azimuth
  factors (patch arc integrals by sin/cos differences, the standoff moments
  of the pre-existing ``modal.disk_standoff_moments``), own forcings (the
  external source and the relative absorption by the card's term rules);
* G7c.2: an own sum over the V-orthonormal eigenvectors of the order-m
  radial operator of 1-D axial FV solves with sigma_a,g + D_g mu_p;
  kappa_1 from the dense inverse of the order-m block (AGENTS near-pole
  rule, C = 10);
* G7c.7: an own Moebius fit K(h) = (a + b h)/(1 + c h) from three gains;
* G7c.8: an own manufactured solution, the continuous order-m operator
  applied analytically, the cell means (weight r) by Gauss-Legendre;
* the closed-form annular means of J_0(j_01 r/R) for G7c.1's flux.

Default suite (CI-friendly): construction identities and kill tests on
small meshes (graded radial edges, n_r != n_z, D != 1, two groups,
non-uniform speeds), G7c.2 on (16, 32) at 1 and 100 rad/s, G7c.4 (a),
G7c.6 and G7c.7 on (16, 32), and proxies that are not the card's gates
(G7c.1 on (15, 32)/(30, 64), G7c.8 on (8, 16)/(16, 32)/(32, 64)).
``MSRNOISE_ST_P7C_FULL=1`` adds G7c.2 over Omega_5 and G7c.6 on (30, 64)
and recomputes the record entries at (30, 64) that the default suite
samples, over every stored configuration. When the runs of record
(00runs/spacetime/2026-11-13/p7c-r1, p7c-r2, p7c-r3, p7c-r3-diag;
untracked; MSRNOISE_ST_P7C_RECORDS names the 2026-11-13 directory) are
present, the default suite re-judges G7c.1-G7c.9 from their stored arrays
on both kernels, checks that each ruled item of the final verdicts states
its original, and recomputes sampled (30, 64) entries here; they skip
otherwise.

Kernel: no test pins a kernel-dependent double; the roundoff-level checks
record their values as junit properties.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import special

from path_probe import readable_dir, readable_file
from msrnoise import config, flowing, fv2d, modal, noise_field, noise_sim
from msrnoise.mesh import Mesh1D, slab_1d

REPO = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_ST_P7C_FULL') == '1'

R = 75.0
H = 100.0
TAU = 8.0
BAND = (0.1, 1.0e3)
MEDIA = ('msr_1g_flowing', 'msr_2g_flowing')
EPS = np.finfo(float).eps
OMEGA_5 = (0.1, 1.0, 10.0, 100.0, 1000.0)
ZK = tuple(100.0*(2*k-1)/12 for k in range(1, 7))
Z0 = 50.1
RINGS = (0.0, 30.0, 50.0, 65.0, 75.0)
U4 = (24.0, 22.0, 19.0, 16.0)
J01 = float(special.jn_zeros(0, 1)[0])
IMPL_SHA = 'bad5d50'
FV2D_REBOUND_BLOB = 'c0c1601a1137eb57aaa9c9a7e08903308148776045f174a310abfec54f37bdd8'


# ---------------------------------------------------------------------------
# media (own reading of the shipped YAML)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(REPO/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


def material(name, variant='shipped'):
    med, pre = _material(name)
    med = dict(med)
    pre = [dict(p) for p in pre]
    if variant == 'd13':                  # 1-G with D != 1
        assert name == 'msr_1g_flowing'
        med['D'] = 1.3
    elif variant == 'chi':                # 2-G with a split prompt spectrum
        assert name == 'msr_2g_flowing'
        med['chi_prompt'] = [0.8, 0.2]
    else:
        assert variant == 'shipped', variant
    return med, pre


def groups(med):
    D = np.atleast_1d(np.asarray(med['D'], dtype=float))
    G = D.size
    a = lambda k: np.atleast_1d(np.asarray(med[k], dtype=float))  # noqa: E731
    sc = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    chi = np.atleast_1d(np.asarray(med.get('chi_prompt', [1.0]), dtype=float))
    return dict(G=G, D=D, v=a('v'), sigma_a=a('sigma_a'), nu_sigma_f=a('nu_sigma_f'),
                scatter=sc, chi=chi)


def family_arrays(pre, G):
    C = len(pre)
    beta = np.zeros((C, G))
    chi = np.zeros((C, G))
    lam = np.zeros(C)
    for i, p in enumerate(pre):
        beta[i] = np.broadcast_to(np.asarray(p['beta'], dtype=float), (G,))
        chi[i] = np.asarray(p.get('chi', [1.0]*G), dtype=float) if G > 1 else 1.0
        lam[i] = float(p['lambda'])
    return beta, chi, lam


# ---------------------------------------------------------------------------
# own r-z geometry
# ---------------------------------------------------------------------------

def uniform_edges(n, L=R):
    return L*np.arange(n+1)/n


def graded_edges(n):
    """Graded radial edges (cells finer at the wall)."""
    t = np.linspace(0.0, 1.0, n+1)
    return R*(1.0-(1.0-t)**1.35)


def my_volumes(e):
    """Per radian: (r_(i+1)^2 - r_i^2)/2."""
    return 0.5*(e[1:]**2-e[:-1]**2)


def my_centres(e):
    return 0.5*(e[:-1]+e[1:])


def my_cell(e, r):
    """The radial cell holding r (left <= r < right; r = R the last)."""
    n = e.size-1
    return min(int(np.searchsorted(e, r, side='right'))-1, n-1)


def my_ring_speeds(e):
    """U4: the ring holding each midpoint (half-open rings [e_q, e_(q+1)))."""
    c = my_centres(e)
    out = np.empty(c.size)
    for i, x in enumerate(c):
        for q in range(len(U4)):
            if RINGS[q] <= x < RINGS[q+1]:
                out[i] = U4[q]
    return out


def my_u1r(e):
    """U1r(r) = 20 (1 + 0.3 cos(pi r/R)), the r-weighted cell mean."""
    k = math.pi/R
    F = lambda r: r*np.sin(k*r)/k+np.cos(k*r)/k**2      # noqa: E731
    return 20.0*(1.0+0.3*(F(e[1:])-F(e[:-1]))/my_volumes(e))


@dataclass(frozen=True)
class RCase:
    name: str
    inlet: str
    profile: str = 'U0'          # 'U0' 20 cm/s, 'U1r', 'U4' or 'ramp' (14..26 cm/s)
    nr: int = 16
    nz: int = 32
    rmesh: str = 'uniform'       # 'uniform' or 'graded'
    r: float = 1.0
    variant: str = 'shipped'
    tau: str = 'scalar'          # 'scalar' (8 s) or 'percol' (6..10 s, channel)
    nu_factor: float | None = None

    def edges(self):
        return uniform_edges(self.nr) if self.rmesh == 'uniform' else graded_edges(self.nr)

    def zedges(self):
        return uniform_edges(self.nz, H)

    def speeds(self):
        e = self.edges()
        if self.profile == 'U0':
            return np.full(self.nr, 20.0)
        if self.profile == 'U1r':
            return my_u1r(e)
        if self.profile == 'U4':
            return my_ring_speeds(e)
        assert self.profile == 'ramp'
        return 14.0+12.0*my_centres(e)/R

    def loop(self):
        if self.inlet == 'open':
            return None
        if self.tau == 'percol':
            return 6.0+4.0*np.arange(self.nr)/max(self.nr-1, 1)
        return TAU

    def taus(self):
        lp = self.loop()
        return None if lp is None else np.broadcast_to(np.asarray(lp, dtype=float), (self.nr,))

    def grid(self):
        if self.rmesh == 'uniform':
            return fv2d.grid_rz(R, H, self.nr, self.nz)
        return fv2d.grid_rz(R, H, r_edges=self.edges(), nz=self.nz)

    def medium(self):
        return material(self.name, self.variant)


@functools.lru_cache(maxsize=None)
def build(case: RCase):
    med, pre = case.medium()
    prof = 20.0 if case.profile == 'U0' else case.speeds()
    kw = dict(loop_time_s=case.loop(), return_fraction=case.r, verified_band_rad_s=BAND,
              name=f'{case.name}-{case.inlet}-{case.profile}')
    if case.nu_factor is None:
        return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre, **kw)
    crit = build(RCase(**{**case.__dict__, 'nu_factor': None}))
    return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre,
                          nu_scale=case.nu_factor*crit.nu_scale, **kw)


def supplied(case: RCase, s: float):
    """The case at a supplied scale s (no eigen-solve)."""
    med, pre = case.medium()
    prof = 20.0 if case.profile == 'U0' else case.speeds()
    return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre, loop_time_s=case.loop(),
                          return_fraction=case.r, verified_band_rad_s=BAND, nu_scale=s)


# ---------------------------------------------------------------------------
# own radial operator and order-m block
# ---------------------------------------------------------------------------

def my_radial(e, D, m=0, wall='zero_flux'):
    """(n, n) dense (1/r) d/dr (r D d/dr) - D m^2/r^2 per unit volume:
    between midpoints the conductance D r_f/(c_(i+1) - c_i), the axis face
    area 0, the wall half-cell current D R/(dr_b/2), the order term at the
    midpoint."""
    V = my_volumes(e)
    c = my_centres(e)
    n = V.size
    T = np.zeros((n, n))
    for i in range(n-1):
        k = D*e[i+1]/(c[i+1]-c[i])
        T[i, i] -= k/V[i]
        T[i, i+1] += k/V[i]
        T[i+1, i+1] -= k/V[i+1]
        T[i+1, i] += k/V[i+1]
    if wall == 'zero_flux':
        T[-1, -1] -= D*e[-1]/(0.5*(e[-1]-e[-2]))/V[-1]
    T[np.arange(n), np.arange(n)] -= D*m*m/c**2
    return T


def _rep(a, n):
    return np.repeat(np.asarray(a, dtype=float)[:, None], n, axis=1)


def column_block(med, pre, zm, u, loop, r, sigma_a, nsf, omega):
    g = groups(med)
    n = zm.n_cells
    return sp.csr_matrix(flowing.coupled_block_arrays(
        zm, _rep(g['D'], n), _rep(g['v'], n), _rep(sigma_a, n), _rep(nsf, n), float(u), pre,
        float(omega), loop, r, g['scatter'], 'zero_flux', 'zero_flux', groups=g['G'],
        chi_prompt=_rep(g['chi'], n)))


def my_mixed_weights(case: RCase):
    e = case.edges()
    q = case.speeds()*math.pi*(e[1:]**2-e[:-1]**2)
    return q/q.sum()


def my_gains(case: RCase, omega, gain=None):
    _, pre = case.medium()
    if gain is not None:
        return np.broadcast_to(np.asarray(gain, dtype=complex), (len(pre),)).copy()
    return np.array([case.r*np.exp(-(p['lambda']+1j*omega)*TAU) for p in pre])


def my_block(case: RCase, s: float, omega: float, m: int = 0, gain=None):
    """Own order-m r-z block A_m(omega) at the scale s (csc, complex)."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    F = G+C
    nz = case.nz
    zm = slab_1d(H, nz)
    e = case.edges()
    u = case.speeds()
    taus = case.taus()
    cols = [column_block(med, pre, zm, u[i],
                         float(taus[i]) if case.inlet == 'channel' else None,
                         case.r, g['sigma_a'], s*g['nu_sigma_f'], omega)
            for i in range(case.nr)]
    A = sp.block_diag(cols, format='csr').astype(complex)
    Iz = sp.identity(nz, format='csr')
    for gg in range(G):
        T = sp.csr_matrix(my_radial(e, float(g['D'][gg]), m))
        E = sp.csr_matrix(([1.0], ([gg], [gg])), shape=(F, F))
        A = A-sp.kron(sp.kron(T, E), Iz)
    if case.inlet == 'mixed' and m == 0:
        w = my_mixed_weights(case)
        h = my_gains(case, omega, gain)
        dz0 = H/nz
        rows, colz, vals = [], [], []
        for c in range(C):
            for i in range(case.nr):
                for j in range(case.nr):
                    rows.append((i*F+G+c)*nz)
                    colz.append((j*F+G+c)*nz+nz-1)
                    vals.append(-(u[i]/dz0)*h[c]*w[j])
        N = case.nr*F*nz
        A = A+sp.csr_matrix((np.asarray(vals, dtype=complex), (rows, colz)), shape=(N, N))
    return sp.csc_matrix(A)


def my_pack(phi, c):
    X = np.concatenate([np.asarray(phi), np.asarray(c)], axis=0)
    return np.ascontiguousarray(X.transpose(1, 0, 2)).ravel()


def my_unpack(case: RCase, x):
    med, pre = case.medium()
    G = groups(med)['G']
    X = np.asarray(x).reshape(case.nr, G+len(pre), case.nz).transpose(1, 0, 2)
    return X[:G], X[G:]


def relmax(x, ref):
    return float(np.abs(np.asarray(x)-np.asarray(ref)).max()/np.abs(np.asarray(ref)).max())


def sparse_close(A, B, rtol):
    """max |A - B| <= rtol max |B| entrywise (sparse)."""
    d = abs(sp.csc_matrix(A)-sp.csc_matrix(B))
    big = abs(sp.csc_matrix(B)).max()
    return float(d.max()/big) if d.nnz else 0.0


# ---------------------------------------------------------------------------
# own section integrals, order projections, rows, forcings
# ---------------------------------------------------------------------------

def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5*(b-a)*x+0.5*(b+a), 0.5*(b-a)*w


def _arc(m, beta):
    """int_(-beta)^beta cos(m t) dt."""
    m = np.asarray(m)[:, None]
    return np.where(m == 0, 2.0*beta[None, :], 2.0*np.sin(m*beta[None, :])/np.where(m == 0, 1, m))


def my_section_integrals(e, kind, r0, a, m_max, nodes=48):
    """I (m_max + 1, n): int over annulus i of f cos(m (theta - theta0)) dA.
    point: 1 in its cell (0 for m >= 1 on the axis); channel (r0 > a or 0 <
    r0 < a): full circles r < a - r0 (2 pi at m = 0), then int r A_m(beta)
    dr with cos(beta) = (r^2 + r0^2 - a^2)/(2 r r0) by atan2 of Heron's
    sine, in the angle psi of the section circle per cell piece."""
    n = e.size-1
    ms = np.arange(m_max+1)
    I = np.zeros((m_max+1, n))
    if kind == 'point':
        b = my_cell(e, r0)
        I[0, b] = 1.0
        if r0 > 0.0:
            I[1:, b] = 1.0
        return I
    if r0 == 0.0:
        for i in range(n):
            lo, hi = e[i], min(e[i+1], a)
            if hi > lo:
                I[0, i] = math.pi*(hi*hi-lo*lo)
        return I
    if r0 < a:
        for i in range(n):
            lo, hi = e[i], min(e[i+1], a-r0)
            if hi > lo:
                I[0, i] += math.pi*(hi*hi-lo*lo)
        rlo, rhi = a-r0, a+r0

        def r_of(p):
            return a-r0*np.cos(p), r0*np.sin(p)

        def beta(p):
            r = a-r0*np.cos(p)
            s2, c2 = np.sin(0.5*p), np.cos(0.5*p)
            sb = 4.0*r0*s2*c2*np.sqrt((a+r0*s2*s2)*(a-r0*c2*c2))
            return np.arctan2(sb, r*r+r0*r0-a*a)

        def psi(rv):
            return math.acos(min(1.0, max(-1.0, (a-rv)/r0)))
    else:
        rlo, rhi = r0-a, r0+a

        def r_of(p):
            return r0-a*np.cos(p), a*np.sin(p)

        def beta(p):
            r = r0-a*np.cos(p)
            sb = a*np.sin(p)*np.sqrt((r+r0)**2-a*a)
            return np.arctan2(sb, r*r+r0*r0-a*a)

        def psi(rv):
            return math.acos(min(1.0, max(-1.0, (r0-rv)/a)))
    for i in range(n):
        lo, hi = max(e[i], rlo), min(e[i+1], rhi)
        if hi <= lo:
            continue
        x, w = _gl(psi(lo), psi(hi), nodes)
        r, jac = r_of(x)
        I[:, i] += _arc(ms, beta(x))@(w*r*jac)
    return I


def my_projections(e, shape, m_max, nodes=48):
    """(cos (M+1, n), sin (M+1, n)): f_0 = I_0/(2 pi V), f_m = {cos, sin}(m
    theta0) I_m/(pi V) (m >= 1)."""
    I = my_section_integrals(e, shape.kind, float(shape.r_cm), float(shape.radius_cm or 0.0),
                             m_max, nodes)
    V = my_volumes(e)
    ms = np.arange(m_max+1)
    t = np.radians(np.mod(ms*float(shape.theta_deg), 360.0))
    den = np.where(ms == 0, 2.0, 1.0)[:, None]*math.pi*V[None, :]
    fc = np.cos(t)[:, None]*I/den
    fs = np.where((ms == 0)[:, None], 0.0, np.sin(t)[:, None]*I/den)
    return fc, fs


def my_overlap(edges, lo, hi):
    return np.clip(np.minimum(edges[1:], hi)-np.maximum(edges[:-1], lo), 0.0, None)


def my_group_weights(spec, G):
    if spec is None:
        assert G == 1
        return np.ones(1)
    if isinstance(spec, int):
        w = np.zeros(G)
        w[spec] = 1.0
        return w
    return np.asarray(spec, dtype=float)


@functools.lru_cache(maxsize=None)
def disk_sys(name, loop, nz):
    """modal.disk_system (R = 75 cm) on slab_1d(H, nz) with the shipped
    medium and loop time (None: open)."""
    med, pre = material(name)
    return modal.disk_system(R, slab_1d(H, nz), med, pre, loop, 1.0, verified_band_rad_s=BAND)


@functools.lru_cache(maxsize=None)
def moments_system(nz):
    """A DiskSystem on the axial mesh slab_1d(H, nz) (R = 75 cm), for the
    pre-existing disk_standoff_moments only (it reads R and the mesh)."""
    med, pre = material('msr_1g_flowing')
    return modal.disk_system(R, slab_1d(H, nz), med, pre, TAU, 1.0, verified_band_rad_s=BAND)


def my_azimuth(d, m_max):
    """(c (M+1,), s (M+1,)) azimuth factors of a disk detector."""
    ms = np.arange(m_max+1)
    if isinstance(d, modal.DiskPatchDetector):
        t1 = math.radians(d.theta_deg-0.5*d.width_deg)
        t2 = math.radians(d.theta_deg+0.5*d.width_deg)
        mm = np.where(ms == 0, 1, ms)
        c = np.where(ms == 0, t2-t1, (np.sin(ms*t2)-np.sin(ms*t1))/mm)
        s = np.where(ms == 0, 0.0, (np.cos(ms*t1)-np.cos(ms*t2))/mm)
        return R*c, R*s
    t = math.radians(d.theta_deg)
    return np.cos(ms*t), np.where(ms == 0, 0.0, np.sin(ms*t))


def my_rows(case: RCase, detectors, m):
    """(D, N) own order-m rows (no azimuth factor)."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    e, ze = case.edges(), case.zedges()
    out = []
    for d in detectors:
        Rw = np.zeros((case.nr, G+C, case.nz))
        w = my_group_weights(d.groups, G)
        if isinstance(d, modal.DiskInCoreDetector):
            b = my_cell(e, d.r_cm)
            ov = my_overlap(ze, d.z_lo_cm, d.z_hi_cm)/(d.z_hi_cm-d.z_lo_cm)
            for gg in range(G):
                Rw[b, gg] = w[gg]*ov
        else:
            b = case.nr-1
            dr = e[-1]-e[-2]
            if isinstance(d, modal.DiskStandoffDetector):
                ax = R*modal.disk_standoff_moments(moments_system(case.nz), d, [m])[0]
            else:
                ax = my_overlap(ze, d.z_lo_cm, d.z_hi_cm)
            for gg in range(G):
                Rw[b, gg] = w[gg]*2.0*g['D'][gg]/dr*ax
        out.append(Rw.ravel())
    return np.array(out)


def my_static(case: RCase, sys2, detectors):
    """Own static readings: order-0 rows times the order-0 azimuth factor on
    fv2d's phi0."""
    x0 = my_pack(sys2.phi0, sys2.c0)
    return np.array([my_azimuth(d, 0)[0][0] for d in detectors])*(my_rows(case, detectors, 0)@x0)


def my_axial_box(nz, z0):
    e = uniform_edges(nz, H)
    k = my_cell(e, z0)
    v = np.zeros(nz)
    v[k] = nz/H
    return v


def my_column_forcing(case: RCase, sys2, src):
    """(nr, F, nz) the column forcing of a DiskSource's terms before the
    radial projection: external source c w_g (box or the axial shape);
    relative absorption -c w_g sigma_a,g shape phi0_g (physical sigma_a)."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    X = np.zeros((case.nr, G+C, case.nz), dtype=complex)
    ze = case.zedges()
    for t in src.terms:
        w = my_group_weights(t.groups, G)
        if src.z0_cm is not None:
            shape = my_axial_box(case.nz, src.z0_cm)
        elif t.shape.kind == 'uniform':
            shape = np.ones(case.nz)
        else:
            assert t.shape.kind == 'window'
            shape = my_overlap(ze, t.shape.x_lo_cm, t.shape.x_hi_cm)/np.diff(ze)
        for gg in range(G):
            if t.kind == 'source':
                X[:, gg, :] += t.coefficient*w[gg]*shape[None, :]
            else:
                assert t.kind == 'absorption' and t.unit == 'relative'
                X[:, gg, :] -= (t.coefficient*w[gg]*g['sigma_a'][gg]*shape[None, :]
                                * sys2.phi0[gg])
    return X


def my_forcings(case: RCase, sys2, src, m, m_max):
    """(b_cos, b_sin) (N,) of order m."""
    fc, fs = my_projections(case.edges(), src.shape, m_max)
    X = my_column_forcing(case, sys2, src)
    return ((fc[m][:, None, None]*X).ravel(), (fs[m][:, None, None]*X).ravel())


def my_order_kernel(case: RCase, sys2, sources, detectors, omega, m, m_max, solver):
    """K_m (D, S) absolute: c_d r^T A^-1 b_c + s_d r^T A^-1 b_s; solver(b)
    returns A_m^-1 b."""
    rows = my_rows(case, detectors, m)
    az = [my_azimuth(d, m_max) for d in detectors]
    c = np.array([a[0][m] for a in az])
    s = np.array([a[1][m] for a in az])
    K = np.zeros((len(detectors), len(sources)), dtype=complex)
    for j, src in enumerate(sources):
        bc, bs = my_forcings(case, sys2, src, m, m_max)
        K[:, j] = c*(rows@solver(bc))+s*(rows@solver(bs))
    return K


def direct_solver(A):
    lu = spla.splu(sp.csc_matrix(A))
    return lambda b: lu.solve(np.asarray(b, dtype=complex))


def eigen_sum_solver(case: RCase, s: float, omega: float, m: int):
    """A_m^-1 b by the radial eigenvectors (U0 only: one column block):
    -T_m e_p = mu_p e_p, V-orthonormal; per p the 1-D axial block with
    sigma_a,g + D_g mu_p at s nu_sigma_f."""
    assert case.profile == 'U0'
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    F = G+C
    e = case.edges()
    V = my_volumes(e)
    T1 = my_radial(e, 1.0, m)
    Vh = np.sqrt(V)
    S = -(Vh[:, None]*T1/Vh[None, :])           # V^(1/2) (-T) V^(-1/2), symmetric
    S = 0.5*(S+S.T)
    mu, Q = np.linalg.eigh(S)
    E = Q/Vh[:, None]                           # V-orthonormal eigenvectors (columns)
    zm = slab_1d(H, case.nz)
    loop = TAU if case.inlet == 'channel' else None
    lus = []
    for p in range(case.nr):
        A1 = column_block(med, pre, zm, 20.0, loop, case.r, g['sigma_a']+g['D']*mu[p],
                          s*g['nu_sigma_f'], omega)
        lus.append(spla.splu(sp.csc_matrix(A1, dtype=complex)))

    def solve(b):
        B = np.asarray(b, dtype=complex).reshape(case.nr, F*case.nz)
        P = E.T@(V[:, None]*B)                  # (p, F nz) projections
        Y = np.array([lus[p].solve(P[p]) for p in range(case.nr)])
        return (E@Y).ravel()
    return solve


# ---------------------------------------------------------------------------
# detectors and sources used below
# ---------------------------------------------------------------------------

def det_set(G, nz_ok=True):
    """Patches at three azimuths (one wide, one across theta = 0), standoff
    points at three azimuths, in-core points off every face of the meshes
    used; 'absolute'."""
    gw = None if G == 1 else [1.0, 0.5]
    dets = [modal.DiskPatchDetector('pa', 0.0, 15.0, ZK[1]-2.5, ZK[1]+2.5, groups=gw),
            modal.DiskPatchDetector('pb', 135.0, 40.0, ZK[3]-2.5, ZK[3]+2.5, groups=gw),
            modal.DiskPatchDetector('pc', 250.0, 15.0, ZK[4]-2.5, ZK[4]+2.5, groups=gw),
            modal.DiskStandoffDetector('sa', 45.0, ZK[2], 30.0, groups=gw),
            modal.DiskStandoffDetector('sb', 200.0, ZK[4], 5.0, groups=gw),
            modal.DiskStandoffDetector('sc', 300.0, ZK[0], 30.0, groups=gw),
            modal.DiskInCoreDetector('ia', 20.0, 45.0, ZK[2]-2.5, ZK[2]+2.5, groups=gw),
            modal.DiskInCoreDetector('ib', 37.3, 135.0, ZK[3]-2.5, ZK[3]+2.5, groups=gw),
            modal.DiskInCoreDetector('ic', 61.0, 270.0, ZK[1]-2.5, ZK[1]+2.5, groups=gw)]
    return dets


def src_set():
    """External point-in-z sources (group 0) on two channels and a point,
    and a relative absorption on a channel over [45, 55] cm."""
    return [modal.disk_external_source('x1', modal.disk_channel(37.5, 30.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.disk_external_source('x2', modal.disk_channel(60.0, 135.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.disk_external_source('x3', modal.disk_point(21.0, 100.0), groups=0,
                                       z0_cm=Z0),
            modal.DiskSource('ab', modal.disk_channel(67.5, 300.0, 1.0),
                             (noise_sim.Term('absorption', noise_sim.window(45.0, 55.0), 0,
                                             'relative', 1.0),))]


# ===========================================================================
# 1. metric, operator, block (construction identities)
# ===========================================================================

@pytest.mark.parametrize('rmesh', ['uniform', 'graded'])
def test_rz_metric(rmesh):
    """Volumes per radian (r_(i+1)^2 - r_i^2)/2, face areas r_f (axis 0),
    column cross-sections pi (r_(i+1)^2 - r_i^2), cell volumes 2 pi V dz,
    mixed weights u_j A_j/sum u_k A_k; the axis is the low face."""
    case = RCase('msr_1g_flowing', 'mixed', 'ramp', nr=12, nz=20, rmesh=rmesh)
    grid = case.grid()
    e = case.edges()
    assert grid.geometry == 'rz' and grid.radius_cm == R and grid.nx == 12 and grid.nz == 20
    np.testing.assert_allclose(grid.transverse_volumes(), my_volumes(e), rtol=1e-14, atol=0)
    A = grid.transverse_face_areas()
    assert A[0] == 0.0 and A[-1] == R
    np.testing.assert_allclose(A, e, rtol=1e-14, atol=0)
    np.testing.assert_allclose(grid.column_areas(), math.pi*(e[1:]**2-e[:-1]**2),
                               rtol=1e-14, atol=0)
    np.testing.assert_allclose(grid.volumes(), np.outer(2*math.pi*my_volumes(e),
                                                        np.full(20, H/20)),
                               rtol=1e-14, atol=0)
    assert np.isclose(grid.volumes().sum(), math.pi*R*R*H, rtol=1e-13)
    np.testing.assert_allclose(fv2d.mixed_weights(grid, case.speeds()),
                               my_mixed_weights(case), rtol=1e-14, atol=0)


@pytest.mark.parametrize('rmesh', ['uniform', 'graded'])
@pytest.mark.parametrize('m', [0, 1, 2, 5])
def test_rz_transverse_operator_own(rmesh, m):
    """transverse_operator(rz, D = 1.3, order m) equals the own radial
    operator to 1e-14 of its largest entry (both walls; 'left' has no
    effect on the axis); the V-weighted operator is symmetric."""
    e = graded_edges(11) if rmesh == 'graded' else uniform_edges(11)
    grid = fv2d.grid_rz(R, H, r_edges=e, nz=4)
    for wall in ('zero_flux', 'reflecting'):
        mine = my_radial(e, 1.3, m, wall)
        for left in ('zero_flux', 'reflecting'):
            T = fv2d.transverse_operator(grid, 1.3, left, wall, order=m).toarray()
            assert np.abs(T-mine).max() <= 1e-14*np.abs(mine).max(), (wall, left)
        VT = my_volumes(e)[:, None]*T
        assert np.abs(VT-VT.T).max() <= 1e-14*np.abs(VT).max()


def test_rz_operator_exactness_and_conservation():
    """Uniform mesh: the order-0 operator maps c_i^2 to 4 D in every cell but
    the wall cell (the discrete (1/r)(r phi')' of r^2, exact, the axis cell
    included); the order-m operator maps c_i^2 to 4 D - D m^2 there;
    sum_i V_i (T phi)_i = -2 D R phi_b/dr_b for any phi (telescoping)."""
    n, D = 10, 1.3
    e = uniform_edges(n)
    grid = fv2d.grid_rz(R, H, n, 3)
    c = my_centres(e)
    for m in (0, 3):
        T = fv2d.transverse_operator(grid, D, order=m).toarray()
        y = T@(c*c)
        np.testing.assert_allclose(y[:-1], 4.0*D-D*m*m, rtol=1e-12, atol=1e-12)
    T0 = fv2d.transverse_operator(grid, D).toarray()
    rng = np.random.default_rng(7)
    phi = rng.uniform(0.5, 2.0, n)
    lhs = my_volumes(e)@(T0@phi)
    rhs = -2.0*D*R*phi[-1]/(e[-1]-e[-2])
    assert abs(lhs-rhs) <= 1e-12*abs(rhs)
    Tr = fv2d.transverse_operator(grid, D, right='reflecting').toarray()
    assert abs(my_volumes(e)@(Tr@phi)) <= 1e-12*np.abs(my_volumes(e)*phi).sum()


BLOCK_CASES = (
    RCase('msr_2g_flowing', 'open', 'ramp', nr=9, nz=14, rmesh='graded', variant='chi'),
    RCase('msr_2g_flowing', 'channel', 'U1r', nr=9, nz=14, rmesh='graded', tau='percol'),
    RCase('msr_2g_flowing', 'mixed', 'ramp', nr=9, nz=14, rmesh='graded', r=0.9),
    RCase('msr_1g_flowing', 'mixed', 'U4', nr=15, nz=12, variant='d13'),
    RCase('msr_1g_flowing', 'channel', 'U4', nr=15, nz=12, variant='d13'),
)


@pytest.mark.parametrize('case', BLOCK_CASES, ids=lambda c: f'{c.name}-{c.inlet}-{c.profile}')
@pytest.mark.parametrize('m', [0, 1, 3])
@pytest.mark.parametrize('omega', [0.0, 1.0])
def test_rz_block_own(case, m, omega):
    """System2D.block(omega, order=m) equals the own order-m block (per
    column coupled_block_arrays, own radial operator per group with its
    own D, the order term D_g m^2/c_i^2, the mixed coupling on order 0
    only) to 1e-14 of the largest entry; graded radial mesh, non-uniform
    speeds, per-column loop times, D != 1 and two groups."""
    s = 1.17
    sys2 = supplied(case, s)
    A = sys2.block(omega, order=m)
    mine = my_block(case, s, omega, m)
    assert A.shape == mine.shape
    assert sparse_close(A, mine, 1e-14) <= 1e-14
    if omega == 0.0 and m == 0:
        St = sys2.steady_block()
        assert sparse_close(St, mine, 1e-14) <= 1e-14


@pytest.mark.parametrize('m', [1, 2, 4])
def test_rz_mixed_orders_are_the_open_inlet(m):
    """G7c.7 (a), construction: every order m >= 1 of a mixed system is the
    open inlet's block (np.array_equal) and differs from a channel loop's;
    order 0 differs from open."""
    base = RCase('msr_2g_flowing', 'mixed', 'ramp', nr=9, nz=14, rmesh='graded')
    mixed = supplied(base, 1.2)
    opn = supplied(RCase(**{**base.__dict__, 'inlet': 'open'}), 1.2)
    ch = supplied(RCase(**{**base.__dict__, 'inlet': 'channel'}), 1.2)
    for w in (0.0, 3.0):
        Am, Ao, Ac = mixed.block(w, order=m), opn.block(w, order=m), ch.block(w, order=m)
        assert (Am != Ao).nnz == 0
        assert (Ac != Ao).nnz > 0
        assert (mixed.block(w, order=0) != opn.block(w, order=0)).nnz > 0


def test_rz_one_column_mixed_equals_channel():
    """n_r = 1: the mixed and channel systems agree (one column: w = 1)
    to <= 1e-14 relative in s and phi0, and their order-0 noise blocks to
    1e-15 of the largest entry."""
    for name in MEDIA:
        ch = build(RCase(name, 'channel', nr=1, nz=40))
        mx = build(RCase(name, 'mixed', nr=1, nz=40))
        assert abs(mx.nu_scale/ch.nu_scale-1.0) <= 1e-14
        assert relmax(mx.phi0, ch.phi0) <= 1e-14
        assert sparse_close(mx.block(2.0), ch.block(2.0), 1e-15) <= 1e-15


# ===========================================================================
# 2. static state (G7c.1 checks)
# ===========================================================================

STATIC_CASES = tuple(RCase(name, inlet, prof, nr=15, nz=24)
                     for name in MEDIA for inlet in ('open', 'channel', 'mixed')
                     for prof in ('U0', 'U1r', 'U4'))


@pytest.mark.parametrize('case', STATIC_CASES,
                         ids=lambda c: f'{c.name}-{c.inlet}-{c.profile}')
def test_rz_static_fundamental(case, record_property):
    """G7a.3/G7a.4 checks in r-z (G7c.1): the eigen residual <= 1e-12;
    |Im k1| <= 1e-12 k1; every flux cell > 0; the M-matrix bracket (A(s(1 -
    1e-8)) y = 1 positive, A(s(1 + 1e-8)) y = 1 with a negative entry),
    independent of ARPACK; |k2|/k1 < 0.99; phi0 at unit total production
    sum 2 pi V_i dz s nu_sigma_f phi0 with the own volumes."""
    sys2 = build(case)
    g = groups(case.medium()[0])
    res = fv2d.eigen_residual(sys2)
    record_property('residual', res)
    assert res <= 1e-12
    assert abs(sys2.k1.imag) <= 1e-12*sys2.k1.real
    assert np.all(sys2.phi0 > 0)
    assert sys2.k_ratio < 0.99
    e = case.edges()
    vol = np.outer(2*math.pi*my_volumes(e), np.diff(case.zedges()))
    P = sum(sys2.nu_scale*g['nu_sigma_f'][gg]*np.sum(sys2.phi0[gg]*vol) for gg in range(g['G']))
    assert abs(P-1.0) <= 1e-12
    s = sys2.nu_scale
    A0 = my_block(case, 0.0, 0.0).real
    Fm = my_block(case, 0.0, 0.0).real-my_block(case, 1.0, 0.0).real
    one = np.ones(A0.shape[0])
    lo = spla.spsolve(sp.csc_matrix(A0-s*(1-1e-8)*Fm), one)
    hi = spla.spsolve(sp.csc_matrix(A0-s*(1+1e-8)*Fm), one)
    assert np.all(lo > 0) and np.any(hi < 0)


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['open', 'channel'])
def test_rz_static_against_disk_system_proxy(name, inlet, record_property):
    """G7c.1 proxy (not the card's gate): U0 on (15, 32) and (30, 64):
    e_s = |s/s_disk - 1| against modal.disk_system's exact-in-z scale and
    the flux against the closed-form annular means of J_0(j_01 r/R) times
    the disk fundamental's phi0_z (both at unit production) decrease, with
    e_s(30, 64) <= 1e-3 and e_flux(30, 64) <= 3e-3."""
    es, ef = [], []
    for nr, nz in ((15, 32), (30, 64)):
        case = RCase(name, inlet, nr=nr, nz=nz)
        sys2 = build(case)
        med, pre = case.medium()
        ds = disk_sys(name, case.loop(), nz)
        es.append(abs(sys2.nu_scale/ds.nu_scale-1.0))
        e = case.edges()
        x = J01*e/R
        jr = (R/J01)*(e[1:]*special.j1(x[1:])-e[:-1]*special.j1(x[:-1]))/my_volumes(e)
        phiz = np.asarray(ds.fundamental.phi0).reshape(-1, nz)
        g = groups(med)
        ref = np.array([np.outer(jr, phiz[gg]) for gg in range(g['G'])])
        vol = np.outer(2*math.pi*my_volumes(e), np.full(nz, H/nz))
        nsf = ds.nu_scale*g['nu_sigma_f']
        ref = ref/sum(nsf[gg]*np.sum(ref[gg]*vol) for gg in range(g['G']))
        ef.append(max(relmax(sys2.phi0[gg], ref[gg]) for gg in range(g['G'])))
    record_property('e_s', es)
    record_property('e_flux', ef)
    assert es[1] < es[0] and es[1] <= 1e-3
    assert ef[1] < ef[0] and ef[1] <= 3e-3


# ===========================================================================
# 3. source projections and detector readings
# ===========================================================================

SHAPES = (modal.disk_channel(37.5, 30.0, 1.0),       # inside a cell pair
          modal.disk_channel(60.0, 135.0, 4.3),      # spans several cells
          modal.disk_channel(73.0, 200.0, 2.0),      # touches the wall
          modal.disk_channel(0.7, 80.0, 2.5),        # over the axis (r0 < a)
          modal.disk_channel(0.0, 0.0, 3.1),         # centred on the axis
          modal.disk_point(21.0, 100.0),
          modal.disk_point(0.0, 0.0))                # on the axis


@pytest.mark.parametrize('rmesh', ['uniform', 'graded'])
def test_rz_source_weights_own(rmesh, record_property):
    """rz_source_weights against the own projections (law-of-cosines arc,
    psi substitution, own split at the annulus edges and at a - r0): <=
    1e-11 of each order's largest |f_m|; the own reference self-converged
    (48 vs 96 nodes) to 1e-13; int f_0 dA = the section area pi a^2; a
    point on the axis has no order m >= 1."""
    case = RCase('msr_1g_flowing', 'open', nr=12, nz=8, rmesh=rmesh)
    sys2 = supplied(case, 1.0)
    e = case.edges()
    worst = 0.0
    for sh in SHAPES:
        # a section over the axis: the even orders m >= 4 vanish, so they
        # cannot be judged against their own largest |f_m| (M = 3 here; the
        # higher orders against max |f_0| in tests/test_fv2d_p8api.py)
        M = 3 if 0.0 < sh.r_cm < (sh.radius_cm or 0.0) else 12
        w = fv2d.rz_source_weights(sys2, sh, M)
        fc, fs = my_projections(e, sh, M)
        fc2, fs2 = my_projections(e, sh, M, nodes=96)
        sc = np.maximum(np.abs(fc).max(axis=1), np.abs(fs).max(axis=1))
        sc = np.where(sc > 0, sc, 1.0)[:, None]
        assert np.all(np.abs(fc-fc2) <= 1e-13*sc) and np.all(np.abs(fs-fs2) <= 1e-13*sc)
        ec = np.abs(w['cos']-fc)/sc
        es = np.abs(w['sin']-fs)/sc
        worst = max(worst, float(ec.max()), float(es.max()))
        assert ec.max() <= 1e-11 and es.max() <= 1e-11, sh
        if sh.kind == 'channel':
            area = 2*math.pi*np.sum(w['cos'][0]*my_volumes(e))
            assert abs(area/(math.pi*sh.radius_cm**2)-1.0) <= 1e-12, sh
        if sh.r_cm == 0.0:
            assert np.all(w['cos'][1:] == 0.0) and np.all(w['sin'] == 0.0)
    record_property('e_max', worst)


def test_rz_source_weights_over_axis_high_orders():
    """A channel section over the axis (r0 = 0.7 cm < a = 2.5 cm) projected
    to m_max = 4: the own projections give f_4 = 0 to roundoff (the even
    orders m >= 4 of a section over the axis vanish). Under bad5d50 fv2d
    raised RuntimeError here (strict xfail, test author finding P7c,
    REV-bad5d50-01); since P8-api (owner ruling alt-c: the per-order
    doubling first, then every order against max_i I_0,i) it returns f_4 =
    0 to roundoff (N1; the full check is tests/test_fv2d_p8api.py)."""
    case = RCase('msr_1g_flowing', 'open', nr=12, nz=8)
    sys2 = supplied(case, 1.0)
    sh = modal.disk_channel(0.7, 80.0, 2.5)
    fc, _ = my_projections(case.edges(), sh, 4)
    assert np.abs(fc[4]).max() <= 1e-14*np.abs(fc[0]).max()
    assert np.abs(fc[3]).max() >= 1e-3*np.abs(fc[0]).max()
    w = fv2d.rz_source_weights(sys2, sh, 4)
    assert np.abs(w['cos'][4]).max() <= 1e-14*np.abs(w['cos'][0]).max()


def test_rz_static_readings_own():
    """rz_static_readings (and static_readings on an r-z system) against the
    own order-0 readings of phi0: patch R w sum_k ov_k w_g 2 D_g phi0_b/dr_b,
    standoff R sum_k C_0,k w_g 2 D_g phi0_b/dr_b, in-core the window mean in
    the radial cell holding r_d; <= 1e-13 relative."""
    for name in MEDIA:
        case = RCase(name, 'channel', 'U1r', nr=14, nz=24, rmesh='graded')
        sys2 = build(case)
        dets = det_set(sys2.G)
        y = fv2d.rz_static_readings(sys2, dets)
        mine = my_static(case, sys2, dets)
        np.testing.assert_allclose(y, mine, rtol=1e-13, atol=0)
        np.testing.assert_array_equal(fv2d.static_readings(sys2, dets), y)
        assert np.all(y > 0)


# ===========================================================================
# 4. kernels: own references (G7c.2 and the kill tests)
# ===========================================================================

def _kernel_vs_own(case, sys2, sources, dets, omegas, M, solver_of, record_property,
                   bound_of=None):
    res = fv2d.rz_kernel(sys2, sources, dets, list(omegas), m_max=M, keep_orders=True,
                         checkpoints=[0, M//2, M])
    worst = 0.0
    for k, w in enumerate(omegas):
        tot = np.zeros((len(dets), len(sources)), dtype=complex)
        for m in range(M+1):
            solver, A = solver_of(w, m)
            mine = my_order_kernel(case, sys2, sources, dets, w, m, M, solver)
            tot += mine
            got = res['K_orders'][k, m]
            bound = 1e-12 if bound_of is None else bound_of(A)
            for j in range(len(sources)):
                e = relmax(got[:, j], mine[:, j])
                worst = max(worst, e/bound)
                assert e <= bound, (w, m, sources[j].name, e, bound)
        assert relmax(res['K'][k], tot) <= 1e-12
    record_property('worst_over_bound', worst)
    return res


def _kappa_bound(A):
    Ad = np.asarray(sp.csc_matrix(A).toarray())
    kap = np.abs(Ad).sum(axis=0).max()*np.abs(np.linalg.inv(Ad)).sum(axis=0).max()
    return max(1e-12, 10.0*kap*EPS)


G2_OMEGA = OMEGA_5 if FULL else (1.0, 100.0)


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['open', 'channel'])
def test_g7c2_separation_per_order(name, inlet, record_property):
    """G7c.2 (gate; default at 1 and 100 rad/s, Omega_5 opt-in): U0,
    (n_r, n_z) = (16, 32), m in {0, 1, 2, 5}: fv2d's order-m kernels
    (rz_kernel, keep_orders) against the own sum over the V-orthonormal
    eigenvectors of the order-m radial operator of 1-D axial FV solves
    (sigma_a,g + D_g mu_p), with own projections, rows and azimuth factors:
    e <= max(1e-12, 10 kappa_1 eps) per (configuration, m, source, omega)."""
    case = RCase(name, inlet, nr=16, nz=32)
    sys2 = build(case)
    dets = det_set(sys2.G)
    srcs = src_set()
    orders = (0, 1, 2, 5)
    res = fv2d.rz_kernel(sys2, srcs, dets, list(G2_OMEGA), m_max=5, keep_orders=True)
    worst = 0.0
    for k, w in enumerate(G2_OMEGA):
        for m in orders:
            solver = eigen_sum_solver(case, sys2.nu_scale, w, m)
            mine = my_order_kernel(case, sys2, srcs, dets, w, m, 5, solver)
            bound = _kappa_bound(my_block(case, sys2.nu_scale, w, m))
            for j, src in enumerate(srcs):
                e = relmax(res['K_orders'][k, m][:, j], mine[:, j])
                worst = max(worst, e/bound)
                assert e <= bound, (w, m, src.name, e, bound)
    record_property('worst_over_bound', worst)


KERNEL_CASES = (
    RCase('msr_2g_flowing', 'mixed', 'ramp', nr=10, nz=16, rmesh='graded', r=0.9),
    RCase('msr_2g_flowing', 'channel', 'U1r', nr=10, nz=16, rmesh='graded', tau='percol'),
    RCase('msr_1g_flowing', 'open', 'U4', nr=15, nz=16, variant='d13'),
)


@pytest.mark.parametrize('case', KERNEL_CASES, ids=lambda c: f'{c.name}-{c.inlet}-{c.profile}')
def test_rz_kernel_against_own_direct(case, record_property):
    """rz_kernel per order and in sum against own forcings, rows and azimuth
    factors solved on the own order-m block (graded mesh, non-uniform
    speeds, per-column loops, the mixed inlet), m_max = 6, omega 0.7 and
    40 rad/s: <= 1e-11 relative per (order, source); K = sum of K_orders."""
    sys2 = build(case)

    def solver_of(w, m):
        A = my_block(case, sys2.nu_scale, w, m)
        return direct_solver(A), A
    _kernel_vs_own(case, sys2, src_set(), det_set(sys2.G), (0.7, 40.0), 6, solver_of,
                   record_property, bound_of=lambda A: 1e-11)


def test_rz_kernel_checkpoints_forward_own():
    """Partial sums: K_checkpoints[M'] = sum_(m <= M') K_orders and K the
    full sum (<= 1e-14 relative); method 'forward' equals 'adjoint' to
    1e-10; 'own' normalization divides by the own static reading; detector
    electronics multiply each order alike."""
    case = KERNEL_CASES[0]
    sys2 = build(case)
    dets = det_set(sys2.G)
    srcs = src_set()
    M = 7
    cps = [0, 2, 5, 7]
    a = fv2d.rz_kernel(sys2, srcs, dets, [0.5, 30.0], m_max=M, keep_orders=True,
                       checkpoints=cps)
    f = fv2d.rz_kernel(sys2, srcs, dets, [0.5, 30.0], m_max=M, method='forward')
    for i, c in enumerate(cps):
        part = a['K_orders'][:, :c+1].sum(axis=1)
        assert relmax(a['K_checkpoints'][i], part) <= 1e-14
    assert relmax(a['K'], a['K_orders'].sum(axis=1)) <= 1e-14
    assert relmax(f['K'], a['K']) <= 1e-10
    own = [modal.DiskPatchDetector(d.name, d.theta_deg, d.width_deg, d.z_lo_cm, d.z_hi_cm,
                                   groups=d.groups, normalization='own')
           if isinstance(d, modal.DiskPatchDetector) else
           modal.DiskStandoffDetector(d.name, d.theta_deg, d.z_cm, d.standoff_cm,
                                      groups=d.groups, normalization='own')
           if isinstance(d, modal.DiskStandoffDetector) else
           modal.DiskInCoreDetector(d.name, d.r_cm, d.theta_deg, d.z_lo_cm, d.z_hi_cm,
                                    groups=d.groups, normalization='own') for d in dets]
    o = fv2d.rz_kernel(sys2, srcs, own, [0.5, 30.0], m_max=M, keep_orders=True)
    y0 = my_static(case, sys2, dets)
    assert relmax(o['K'], a['K']/y0[None, :, None]) <= 1e-13
    assert relmax(o['K_orders'], a['K_orders']/y0[None, None, :, None]) <= 1e-13
    np.testing.assert_allclose(o['y0'], y0, rtol=1e-13, atol=0)


# ===========================================================================
# 5. G7c.4 (a): the standoff contraction
# ===========================================================================

@pytest.mark.parametrize('name', MEDIA)
def test_g7c4a_standoff_contraction(name, record_property):
    """G7c.4 (a) (gate, at (16, 32)): fv2d's SA(8, 6, 30) kernel equals the
    contraction of the order-m wall currents of fv2d's own solves
    (fv2d.solve with the own forcings) with R C_m,k of
    modal.disk_standoff_moments: <= 1e-13 of the term scale sum_m |K_m|
    (P6a's metric); y0 the same contraction of phi0 at m = 0."""
    case = RCase(name, 'channel', nr=16, nz=32)
    sys2 = build(case)
    G = sys2.G
    gw = None if G == 1 else [1, 0]
    sa = modal.standoff_array(H, 8, 6, 30.0, groups=gw)
    srcs = [src_set()[0], src_set()[3]]
    M = 10
    w = 10.0
    res = fv2d.rz_kernel(sys2, srcs, sa, [w], m_max=M)
    g = groups(case.medium()[0])
    dr = R/16
    ds = moments_system(32)
    Cm = [modal.disk_standoff_moments(ds, d, np.arange(M+1)) for d in sa]
    wg = my_group_weights(gw, G)
    tot = np.zeros((len(sa), len(srcs)), dtype=complex)
    scale = np.zeros_like(tot, dtype=float)
    for m in range(M+1):
        for j, src in enumerate(srcs):
            bc, bs = my_forcings(case, sys2, src, m, M)
            Jc, Js = [], []
            for b, J in ((bc, Jc), (bs, Js)):
                bn, bcc = my_unpack(case, b)
                phi = fv2d.solve(sys2, w, source_n=bn, source_c=bcc, order=m)['phi']
                J.append(sum(wg[gg]*2.0*g['D'][gg]*phi[gg, -1]/dr for gg in range(G)))
            Jc, Js = Jc[0], Js[0]
            for i, d in enumerate(sa):
                t = math.radians(d.theta_deg)
                km = R*(math.cos(m*t)*(Cm[i][m]@Jc)+(math.sin(m*t) if m else 0.0)*(Cm[i][m]@Js))
                tot[i, j] += km
                scale[i, j] += abs(km)
    e = np.abs(res['K'][0]-tot)/scale
    record_property('e_term_scale', float(e.max()))
    assert e.max() <= 1e-13
    y0 = fv2d.rz_static_readings(sys2, sa)
    phib = sys2.phi0[:, -1, :]
    mine = np.array([R*sum(wg[gg]*2*g['D'][gg]*(Cm[i][0]@phib[gg])/dr for gg in range(G))
                     for i in range(len(sa))])
    np.testing.assert_allclose(y0, mine, rtol=1e-13, atol=0)


# ===========================================================================
# 6. G7c.6: symmetry and harmonics; G7c.7 (b): Moebius in the gain
# ===========================================================================

G6_MESH = (30, 64) if FULL else (16, 32)


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['channel', 'open'])
def test_g7c6_symmetry_and_harmonics(name, inlet, record_property):
    """G7c.6 (gate; (16, 32) default, (30, 64) opt-in; M = 16): a relative
    absorption on the section (67.5, 0) cm/deg (1 cm, [45, 55] cm) read by
    SA(8, 6, 30): mirror pairs a, 8 - a equal to <= 1e-12 (max-normalized);
    the source rotated by 45 deg permutes K cyclically (<= 1e-12); per order
    m the harmonic l of ring_harmonics is <= 1e-13 of max|K_m| unless m =
    -+l (mod 8)."""
    case = RCase(name, inlet, nr=G6_MESH[0], nz=G6_MESH[1])
    sys2 = build(case)
    gw = None if sys2.G == 1 else [1, 0]
    sa = modal.standoff_array(H, 8, 6, 30.0, groups=gw)
    term = noise_sim.Term('absorption', noise_sim.window(45.0, 55.0), 0, 'relative', 1.0)
    s0 = modal.DiskSource('t0', modal.disk_channel(67.5, 0.0, 1.0), (term,))
    s1 = modal.DiskSource('t1', modal.disk_channel(67.5, 45.0, 1.0), (term,))
    M = 16
    res = fv2d.rz_kernel(sys2, [s0, s1], sa, [1.0, 100.0], m_max=M, keep_orders=True)
    K = res['K'].reshape(2, 8, 6, 2)
    mx = np.abs(K[..., 0]).max(axis=(1, 2))[:, None, None]
    mirror = np.abs(np.take(K[..., 0], [(8-a) % 8 for a in range(8)], axis=1)-K[..., 0])/mx
    rot = np.abs(K[:, :, :, 1]-np.roll(K[:, :, :, 0], 1, axis=1))/mx
    record_property('mirror', float(mirror.max()))
    record_property('rotation', float(rot.max()))
    assert mirror.max() <= 1e-12 and rot.max() <= 1e-12
    worst = 0.0
    for m in range(M+1):
        Km = res['K_orders'][:, m, :, 0]                       # (F, 48)
        Hm = modal.ring_harmonics(Km, 8, 6, axis=1).reshape(2, 8, 6)
        ref = np.abs(Km).max()
        for l in range(8):
            if (m-l) % 8 == 0 or (m+l) % 8 == 0:
                continue
            v = float(np.abs(Hm[:, l]).max()/ref)
            worst = max(worst, v)
            assert v <= 1e-13, (m, l, v)
    record_property('harmonics', worst)


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('profile', ['U0', 'U1r'])
def test_g7c7_mixed_kernels(name, profile, record_property):
    """G7c.7 (gate, at (16, 32)): (a) every order m >= 1 of the mixed
    inlet's kernel is np.array_equal to the open inlet's (same scale); (b)
    the order-0 kernel is Moebius in the gain: three solves at h in {0,
    0.5, 0.9 e^(i pi/3)} give a, b, c of K(h) = (a + b h)/(1 + c h) per
    (detector, source), which predict K at h(omega), -0.7 and 0.3i (the
    full sum over m <= 3, the orders m >= 1 being independent of h): <=
    1e-10 relative."""
    case = RCase(name, 'mixed', profile, nr=16, nz=32)
    sys2 = build(case)
    opn = supplied(RCase(**{**case.__dict__, 'inlet': 'open'}), sys2.nu_scale)
    mixs = supplied(case, sys2.nu_scale)
    srcs = [src_set()[0], src_set()[2]]
    dets = det_set(sys2.G)
    om = [1.0, 100.0]
    km = fv2d.rz_kernel(mixs, srcs, dets, om, m_max=3, keep_orders=True)
    ko = fv2d.rz_kernel(opn, srcs, dets, om, m_max=3, keep_orders=True)
    assert np.array_equal(km['K_orders'][:, 1:], ko['K_orders'][:, 1:])
    assert relmax(km['K_orders'][:, 0], ko['K_orders'][:, 0]) > 1e-6
    absd = dets[:3]+dets[6:]
    srcs2 = [src_set()[0], src_set()[3]]
    worst = 0.0
    for w in OMEGA_5:
        hs = [0.0, 0.5, 0.9*np.exp(1j*math.pi/3)]
        Ks = [fv2d.rz_kernel(sys2, srcs2, absd, [w], m_max=3, inlet_gain=h)['K'][0]
              for h in hs]
        K0, K1, K2 = Ks
        a = K0
        # (a + b h) = K (1 + c h) -> b h - c h K = K - a, two gains
        h1, h2 = hs[1], hs[2]
        c = ((K2-a)*h1-(K1-a)*h2)/(h1*h2*(K1-K2))
        b = ((K1-a)+c*h1*K1)/h1
        hw = my_gains(case, w)[0]
        for h, Kt in ((hw, fv2d.rz_kernel(sys2, srcs2, absd, [w], m_max=3)['K'][0]),
                      (-0.7, None), (0.3j, None)):
            if Kt is None:
                Kt = fv2d.rz_kernel(sys2, srcs2, absd, [w], m_max=3, inlet_gain=h)['K'][0]
            pred = (a+b*h)/(1+c*h)
            e = relmax(pred, Kt)
            worst = max(worst, e)
            assert e <= 1e-10, (w, h, e)
    record_property('moebius_e', worst)


# ===========================================================================
# 7. propagating factors (G7c.9's kernels), ring profile
# ===========================================================================

def my_rank1_factor(nz, omega, u_p, lo=0.0, hi=H):
    """w_k = (1/dz_k) int over the cell's part of [lo, hi] of exp(-i omega
    z/u_p) dz (z from the inlet face)."""
    e = uniform_edges(nz, H)
    a = np.clip(e[:-1], lo, hi)
    b = np.clip(e[1:], lo, hi)
    dz = np.diff(e)
    if math.isinf(u_p):
        return (b-a)/dz+0j
    k = omega/u_p
    return np.where(b > a, (np.exp(-1j*k*a)-np.exp(-1j*k*b))/(1j*k)/dz, 0.0)


def test_rz_propagating_kernel_own(record_property):
    """rz_propagating_kernel on two tracer sections with their own carrier
    speeds (and one at u_p = inf) equals rz_kernel of the same terms with
    the axial shape replaced by the own rank-1 factor w_k (exact cell
    average of exp(-i omega z/u_p)): <= 1e-11 relative per shape (the two
    routes round the factor differently; 5.6e-13 seen on owl)."""
    case = RCase('msr_2g_flowing', 'mixed', 'U4', nr=15, nz=20)
    sys2 = build(case)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    shapes = (modal.disk_channel(15.0, 0.0, 1.0), modal.disk_channel(57.5, 135.0, 1.0),
              modal.disk_channel(40.0, 250.0, 1.0))
    ups = (24.0, 19.0, math.inf)
    dets = det_set(2)
    om = [0.1, 10.0]
    res = fv2d.rz_propagating_kernel(sys2, dets, terms, shapes, om, m_max=6, u_p=ups)
    worst = 0.0
    for k, w in enumerate(om):
        for j, (sh, up) in enumerate(zip(shapes, ups)):
            wk = my_rank1_factor(20, w, up)
            tt = tuple(noise_sim.Term(t.kind, noise_sim.explicit(wk), t.groups, t.unit,
                                      t.coefficient) for t in terms)
            ref = fv2d.rz_kernel(sys2, [modal.DiskSource('x', sh, tt)], dets, [w],
                                 m_max=6)['K'][0, :, 0]
            e = relmax(res['K'][k, :, j], ref)
            worst = max(worst, e)
            assert e <= 1e-11, (w, up, e)
    record_property('e_max', worst)


@pytest.mark.parametrize('nr', [15, 30, 60, 120])
def test_rz_ring_profile_u4(nr):
    """ring_profile assigns U4 by the ring holding each midpoint: the cell
    just inside 50 cm takes 22, the cell just outside 19 (likewise at 30
    and 65 cm); an edge off the cell faces raises ValueError."""
    grid = fv2d.grid_rz(R, H, nr, 8)
    u = fv2d.ring_profile(grid, RINGS, U4)
    np.testing.assert_array_equal(u, my_ring_speeds(uniform_edges(nr)))
    e = uniform_edges(nr)
    for edge, lo, hi in ((30.0, 24.0, 22.0), (50.0, 22.0, 19.0), (65.0, 19.0, 16.0)):
        k = int(round(edge/(R/nr)))
        assert u[k-1] == lo and u[k] == hi, (edge, nr)
        assert e[k] == pytest.approx(edge)
    with pytest.raises(ValueError):
        fv2d.ring_profile(fv2d.grid_rz(R, H, 16, 8), RINGS, U4)
    with pytest.raises(ValueError):
        fv2d.ring_profile(grid, RINGS, U4[:3])
    with pytest.raises(ValueError):
        fv2d.ring_profile(fv2d.grid_xz(R, H, 15, 8), RINGS, U4)


# ===========================================================================
# 8. G7c.8 proxy: manufactured solution on small meshes
# ===========================================================================

def _rmeans(fn, e, n=8):
    """Cell means with weight r: int f r dr/((b^2 - a^2)/2)."""
    out = np.empty(e.size-1)
    for i in range(e.size-1):
        x, w = _gl(e[i], e[i+1], n)
        out[i] = np.sum(w*x*fn(x))/(0.5*(e[i+1]**2-e[i]**2))
    return out


def _zmeans(fn, e, n=8):
    out = np.empty(e.size-1)
    for i in range(e.size-1):
        x, w = _gl(e[i], e[i+1], n)
        out[i] = np.sum(w*fn(x))/(e[i+1]-e[i])
    return out


def mms_rz(case: RCase, sys2, omega, m):
    """Own manufactured solution of order m (card G7c.8): phi_g* = (g + 1)
    f(r) sin(pi z/H), f = r^m (1 - (r/R)^2)(1 + 0.5 r/R); C* = c(r)(1 +
    z/H), c = r^m (1 - 0.5 (r/R)^2). The continuous order-m operator
    applied analytically: (1/r)(r f')' - m^2 f/r^2 = sum_k a_k (k^2 - m^2)
    r^(k-2) over f = sum_k a_k r^k."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    beta, chid, lam = family_arrays(pre, G)
    e, ze = case.edges(), case.zedges()
    coef = {m: 1.0, m+1: 0.5/R, m+2: -1.0/R**2, m+3: -0.5/R**3}
    f = lambda r: sum(a*r**k for k, a in coef.items())                          # noqa: E731
    Lf = lambda r: sum(a*(k*k-m*m)*r**(k-2.0) for k, a in coef.items() if k != m)  # noqa: E731
    cr = lambda r: r**m*(1.0-0.5*(r/R)**2)                                       # noqa: E731
    F, LF, CR = _rmeans(f, e), _rmeans(Lf, e), _rmeans(cr, e)
    S = _zmeans(lambda z: np.sin(math.pi*z/H), ze)
    Z = _zmeans(lambda z: 1.0+z/H, ze)
    u = case.speeds()
    nsf = sys2.nu_scale*g['nu_sigma_f']
    phi = np.array([(gg+1)*np.outer(F, S) for gg in range(G)])
    lap = np.outer(LF, S)-(math.pi/H)**2*np.outer(F, S)
    Cs = np.array([np.outer(CR, Z) for _ in range(C)])
    sc_ = g['scatter']
    out = sc_.sum(axis=0)-np.diag(sc_)
    bh = beta.sum(axis=0)
    sn = np.zeros((G, case.nr, case.nz), dtype=complex)
    for gg in range(G):
        sn[gg] = (1j*omega/g['v'][gg]+g['sigma_a'][gg]+out[gg])*phi[gg]-g['D'][gg]*(gg+1)*lap
        for hh in range(G):
            if hh != gg:
                sn[gg] -= sc_[gg, hh]*phi[hh]
            sn[gg] -= g['chi'][gg]*(1.0-bh[hh])*nsf[hh]*phi[hh]
        for c in range(C):
            sn[gg] -= chid[c, gg]*lam[c]*Cs[c]
    sc = np.zeros((C, case.nr, case.nz), dtype=complex)
    for c in range(C):
        sc[c] = (1j*omega+lam[c])*Cs[c]+u[:, None]*np.outer(CR, np.full(case.nz, 1.0/H))
        for hh in range(G):
            sc[c] -= beta[c, hh]*nsf[hh]*phi[hh]
    q = np.zeros((C, case.nr), dtype=complex)
    for c in range(C):
        if case.inlet == 'open' or (case.inlet == 'mixed' and m > 0):
            q[c] = CR
        else:
            hh = case.r*np.exp(-(lam[c]+1j*omega)*case.taus())
            if case.inlet == 'channel':
                q[c] = CR-hh*2.0*CR
            else:
                q[c] = CR-hh[0]*np.sum(my_mixed_weights(case)*2.0*CR)
    return sn, sc, q, phi, Cs


MMS_CONFIGS = (('msr_1g_flowing', 'open', 1), ('msr_1g_flowing', 'channel', 3),
               ('msr_2g_flowing', 'mixed', 0), ('msr_2g_flowing', 'channel', 1))


@pytest.mark.parametrize('name,inlet,m', MMS_CONFIGS)
def test_g7c8_manufactured_proxy(name, inlet, m, record_property):
    """G7c.8 proxy (not the card's gate): U1r, nu at 0.9 x the own scale,
    omega = 1 rad/s, (8, 16)/(16, 32)/(32, 64): the flux errors (abs-max per
    group) decrease monotonically with p >= 0.8 on the last pair, C's
    error decreases."""
    es = []
    for nr, nz in ((8, 16), (16, 32), (32, 64)):
        case = RCase(name, inlet, 'U1r', nr=nr, nz=nz, nu_factor=0.9,
                     r=(0.9 if inlet == 'mixed' else 1.0))
        sys2 = build(case)
        sn, sc, q, phi, Cs = mms_rz(case, sys2, 1.0, m)
        out = fv2d.solve(sys2, 1.0, source_n=sn, source_c=sc, source_inlet=q, order=m)
        e = {f'phi{gg}': relmax(out['phi'][gg], phi[gg]) for gg in range(sys2.G)}
        e['C0'] = relmax(out['c'][0], Cs[0])
        es.append(e)
    record_property('errors', es)
    for key in es[0]:
        a, b, c = (x[key] for x in es)
        assert a > b > c, (key, a, b, c)
        if key.startswith('phi'):
            assert math.log2(b/c) >= 0.8, (key, a, b, c)


# ===========================================================================
# 9. refusals, the x-z guard, the modal helper (G7c.10)
# ===========================================================================

def test_rz_refusals():
    """x-z functions refuse an r-z system and vice versa; m >= 1 needs r-z;
    inlet_gain only on a mixed inlet; the axis is not a readable face;
    section in-core detectors, bad m_max and checkpoints are refused."""
    rz = build(RCase('msr_1g_flowing', 'channel', nr=8, nz=8))
    xz = fv2d.system_2d(fv2d.grid_xz(100.0, H, 6, 8), 20.0, 'open', *material('msr_1g_flowing'),
                        verified_band_rad_s=BAND, nu_scale=1.0)
    det = [modal.DiskPatchDetector('p', 0.0, 15.0, 40.0, 45.0)]
    src = [src_set()[0]]
    for fn in (lambda: fv2d.kernel(rz, [], [], [1.0]),
               lambda: fv2d.forcing(rz, [], 1.0),
               lambda: fv2d.detector_rows(rz, []),
               lambda: fv2d.importance(rz, [], 1.0),
               lambda: fv2d.transverse_weights(rz, None),
               lambda: fv2d.face_current(rz, 'left'),
               lambda: fv2d.rz_kernel(xz, src, det, [1.0], m_max=2),
               lambda: fv2d.rz_static_readings(xz, det),
               lambda: fv2d.rz_source_weights(xz, modal.disk_point(1.0), 2),
               lambda: xz.block(1.0, order=1),
               lambda: fv2d.solve(xz, 1.0, order=2),
               lambda: fv2d.transverse_operator(xz.grid, 1.0, order=1),
               lambda: rz.block(1.0, inlet_gain=0.5),
               lambda: fv2d.rz_kernel(rz, src, det, [1.0], m_max=2, inlet_gain=0.5),
               lambda: fv2d.rz_kernel(rz, src, det, [1.0], m_max=-1),
               lambda: fv2d.rz_kernel(rz, src, det, [1.0], m_max=True),
               lambda: fv2d.rz_kernel(rz, src, det, [1.0], m_max=2, checkpoints=[3]),
               lambda: fv2d.rz_kernel(rz, src, [modal.DiskInCoreDetector(
                   'i', 10.0, 0.0, 40.0, 45.0, section_radius_cm=1.0)], [1.0], m_max=1),
               lambda: fv2d.system_2d(rz.grid, 20.0, 'open', *material('msr_1g_flowing'),
                                      faces_x=('reflecting', 'zero_flux'),
                                      verified_band_rad_s=BAND, nu_scale=1.0),
               lambda: rz.block(1.0, order=-1),
               lambda: rz.block(1.0, order=1.0)):
        with pytest.raises(ValueError):
            fn()
    refl = fv2d.system_2d(rz.grid, 20.0, 'open', *material('msr_1g_flowing'),
                          faces_x=('zero_flux', 'reflecting'), verified_band_rad_s=BAND,
                          nu_scale=1.0)
    with pytest.raises(ValueError):
        fv2d.rz_kernel(refl, src, det, [1.0], m_max=1)


@pytest.mark.parametrize('h', [1e-4, 5.0, 30.0])
def test_standoff_moments_helper_bitwise(h):
    """G7c.10: modal.standoff_moments(R, mesh, h, z, m) equals
    disk_standoff_moments(dsys, detector, m) bit for bit (m in any order),
    and disk_standoff_moments equals the pre-P7c arithmetic (twice the half
    rule's cos-moments of the Lambertian weights, recomputed here from the
    unchanged private pieces) bit for bit; refusals."""
    for nz in (32, 120):
        ds = moments_system(nz)
        mesh = slab_1d(H, nz)
        for z in ZK+(0.0, H, 50.4167):
            det = modal.DiskStandoffDetector('s', 30.0, z, h)
            full = modal.disk_standoff_moments(ds, det, np.arange(41))
            assert np.array_equal(modal.standoff_moments(R, mesh, h, z, np.arange(41)), full)
            assert np.array_equal(modal.standoff_moments(R, mesh, h, z, [7, 0, 40, 7]),
                                  full[[7, 0, 40, 7]])
            delta = 2.0*math.asin(math.sqrt(h/(2.0*(R+h))))
            x, w = modal._standoff_half_rule(R, h, delta, None)
            lo, hi = modal._standoff_faces(mesh, z)
            Wk = modal._standoff_w(R, h, x, lo, hi)
            old = 2.0*(np.cos(np.arange(41)[:, None]*x[None, :])*w[None, :])@Wk
            assert np.array_equal(full, old)
    mesh = slab_1d(H, 32)
    for bad in (dict(m=[-1]), dict(m=[1.5]), dict(m=[]), dict(z=H+1.0), dict(z=-1.0),
                dict(h=0.0), dict(radius=0.0), dict(mesh='x')):
        kw = dict(radius=R, mesh=mesh, h=h, z=50.0, m=[0])
        kw.update(bad)
        with pytest.raises(ValueError):
            modal.standoff_moments(kw['radius'], kw['mesh'], kw['h'], kw['z'], kw['m'])


# ===========================================================================
# 10. the runs of record (00runs/spacetime/2026-11-13/p7c-*; untracked)
# ===========================================================================

REC_DATE_REL = Path('00runs')/'spacetime'/'2026-11-13'
REC_RUNS = {'p7c-r1': '948e11e424a45cbe18fcf9ce8abc91dfb5d05092255f6e3511fd4778b0ba6a22',
            'p7c-r2': 'f30517f36efb6c450526553f4298979624f994a70fdef3c8605148cc2cd1876d',
            'p7c-r3': '5113cd0ecec6d2204c63a93a6c3cd9cd2e654a502851ec49772baede2b09236a',
            'p7c-r3-diag': '615192ac74eafd89f8b5e02b2c04fafecbacd34172ab90ad6af00789b3804bee'}
LEGS = ('native', 'haswell')
R1_DIR = {'native': 'p7c-r1/native', 'haswell': 'p7c-r1/haswell/gathered-overlap/merged'}
R2_DIR = {'native': 'p7c-r2/native', 'haswell': 'p7c-r2/haswell/gathered-overlap/merged'}
R3_DIR = {'native': 'p7c-r3/native', 'haswell': 'p7c-r3/haswell/merged'}
DIAG_DIR = 'p7c-r3-diag/gathered/merged'
MEDIA_TAG = {'msr_1g_flowing': '1g', 'msr_2g_flowing': '2g'}
TRACERS = ((15.0, 45.0), (37.5, 270.0), (60.0, 135.0), (67.5, 0.0))
TRACER_U = (24.0, 22.0, 19.0, 16.0)
TABLE_INLET = {0: 'open', 1: 'channel', 2: 'mixed'}


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _roots():
    roots = [REPO]
    if shutil.which('git'):
        try:
            r = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_git_env())
            if r.returncode == 0 and r.stdout.strip():
                common = Path(r.stdout.strip())
                common = common if common.is_absolute() else REPO/common
                roots.append(common.resolve().parent)
        except (OSError, subprocess.SubprocessError):
            pass
    return roots


@functools.lru_cache(maxsize=None)
def _p7c_records():
    """MSRNOISE_ST_P7C_RECORDS (the 2026-11-13 directory), else <this
    checkout or its main checkout>/00runs/spacetime/2026-11-13 (a linked
    worktree sees the main checkout's records, a standalone clone does
    not); None unless the four manifests and the final verdicts are
    readable."""
    env = os.environ.get('MSRNOISE_ST_P7C_RECORDS')
    cands = [Path(env)] if env else []
    cands += [r_/REC_DATE_REL for r_ in _roots()]
    for c in cands:
        need = [c/run/'manifest.json' for run in REC_RUNS]
        need += [c/'p7c-r3'/f'final-verdict-{leg}.json' for leg in LEGS]
        if readable_dir(c) and all(readable_file(p) for p in need):
            return c
    return None


@pytest.fixture
def rec():
    """The 2026-11-13 records directory, probed at run time; skips when
    absent."""
    d = _p7c_records()
    if d is None:
        pytest.skip('P7c records of record absent (00runs/spacetime/2026-11-13/p7c-*; '
                    'untracked)')
    return d


def _npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _cp(d, M):
    return d['Kcp'][list(d['cps']).index(M)]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _order(ec, em, ef, floor):
    """(judged, p, monotone) of the 7E order reading."""
    return em >= floor, math.log2(em/ef), ec > em > ef


# P8-api re-binding of the P7c records (card P8 addendum 2, 2H.2; owner
# OQ-71 (b), 2026-11-14): fv2d.py changed (c0c1601a...), modal.py did not;
# the 60 units re-ran unchanged on the new tree on both kernels.
REBIND_DATE_REL = Path('00runs')/'spacetime'/'2026-11-14'
REBIND = 'p8api-rebind-2'           # of record
REBIND_FIRST = 'p8api-rebind'       # holds the bad5d50 owl-Haswell leg (fallback)
REBIND_RUNS = {REBIND: '63df6b6505ddea2e648365900f9bfc6e239d3787ea4cca732fb88463915e2210',
               REBIND_FIRST: '10756159f5be72bbb92deec2653bbd48903e1a7984d2d4f6a8050bdc878274b4'}
REBIND_UNITS = tuple(
    [f'g1-{g}-{i}-30x64' for g in ('1g', '2g') for i in ('channel', 'open')]
    + [f'g1c-{g}-U4-mixed-30x64' for g in ('1g', '2g')]
    + [f'{t}-{g}-{i}' for t in ('g2', 'g4a', 'g6') for g in ('1g', '2g')
       for i in ('channel', 'open')]
    + [f'g3-{g}-{i}-30x64-w{w}' for g in ('1g', '2g') for i in ('channel', 'open')
       for w in range(5)]
    + [f'g7-{g}-{p}' for g in ('1g', '2g') for p in ('U0', 'U1r')]
    + [f'g8-{g}-30x64' for g in ('1g', '2g')]
    + [f'g9-{g}-{i}-30x64-w{w}' for g in ('1g', '2g') for i in ('mixed', 'channel')
       for w in range(4)])


def _rebind_records(rec):
    """MSRNOISE_ST_P8API_RECORDS (the 2026-11-14 directory), else the
    sibling of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-11-14; None unless both re-binding
    manifests are readable."""
    env = os.environ.get('MSRNOISE_ST_P8API_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-11-14']+[r_/REBIND_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and all(readable_file(c/run/'manifest.json') for run in REBIND_RUNS):
            return c
    return None


# TASK-20261123-02 P1 re-binding of the P7c records (owner ruling 'Re-binding
# record', 2026-11-23; precedent P8-api, 2H.2 criterion A1): fv2d.py
# (c0c1601a... -> 359cd583...) and modal.py (cb14dd44... -> f269f3dd...)
# changed; the 60 units re-ran on the new tree on both kernels.
OCR1_DATE_REL = Path('00runs')/'spacetime'/'2026-11-24'
OCR1 = 'ocr1-p1-rebind'
OCR1_MANIFEST = '523b9408cd15d9c28af940334347d1f4d1fdff6bf0f3bec12d23e6fec468bc70'
FV2D_OCR1_BLOB = '359cd5837a0297bf1f21dd21656f434bbb682a11f4e8c0bdfbe4d1adc34e6f11'
MODAL_OCR1_BLOB = 'f269f3dd44d1e804bfc8bf421bb0c0aa540bde3eae6bba8d25b7d02c69b7bec4'


def _ocr1_records(rec):
    """MSRNOISE_ST_OCR1_RECORDS (the 2026-11-24 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-11-24; None unless the re-binding
    manifest is readable."""
    env = os.environ.get('MSRNOISE_ST_OCR1_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-11-24']+[r_/OCR1_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/OCR1/'manifest.json'):
            return c
    return None


# TASK-20261201-01 R4b1 re-binding of the P7c records (card R4b1 B1-0; precedent
# P8-api and TASK-20261123-02 P1, docs/SPACE_TIME_NOISE.md 66's fallback):
# fv2d.py changed (359cd583... -> f20adcd7...), modal.py did not; the 60 units
# re-ran on the new tree: owl native, owl Haswell, and a c01 worker (head and
# base b811cc77 in the same job).
R4B1_DATE_REL = Path('00runs')/'spacetime'/'2026-12-08'
R4B1 = 'r4b1-rebind'
R4B1_MANIFEST = '60188e3e7c227930b1ecce10549a2883a7419e53ad253c66cf97aa98882c5add'
FV2D_R4B1_BLOB = 'f20adcd7cd04f580089227cc3404322d8351da24cc7a4c81e3db0b2cca050080'


def _r4b1_records(rec):
    """MSRNOISE_ST_R4B1_RECORDS (the 2026-12-08 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-08; None unless the re-binding
    manifest is readable."""
    env = os.environ.get('MSRNOISE_ST_R4B1_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-08']+[r_/R4B1_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/R4B1/'manifest.json'):
            return c
    return None


# TASK-20261201-01 R4b1 fix round 2 (REV-4657d69-01): fix 4657d694 moved one
# line of fv2d.rz_propagating_kernel (f20adcd7... -> c6e5c77b...), modal.py did
# not change; the 60 units re-ran at c68b0750: owl native, owl Haswell, and a
# c01 worker (head c68b0750 and base dd147ba3 in the same job).
R4B1B = 'r4b1-rebind-2'
R4B1B_MANIFEST = '1257d5f64d349c1017bb24a1cf01e7595d4c6539581c62173f002fa41b277cd0'
FV2D_R4B1B_BLOB = 'c6e5c77b84b68862b7416c2ca7609a06a67eab4af6bff8415ab6c40bbb03eb5c'


def _r4b1b_records(rec):
    """MSRNOISE_ST_R4B1_RECORDS (the 2026-12-08 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-08; None unless both the r4b1-rebind
    and the r4b1-rebind-2 manifests are readable there."""
    env = os.environ.get('MSRNOISE_ST_R4B1_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-08']+[r_/R4B1_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and all(readable_file(c/run/'manifest.json')
                                   for run in (R4B1, R4B1B)):
            return c
    return None


# TASK-20261201-01 R4b2-0 re-binding of the P7c records (card B2-0-0 (i); the same
# precedent, docs/SPACE_TIME_NOISE.md 66): the opt-in anisotropic D (cells D_z)
# changed fv2d.py (c6e5c77b... -> 6dc30f5c...), modal.py did not; the 60 units
# re-ran at the R4b2-0 head: owl native, owl Haswell, and a c01 worker (head and
# base df21c0f1 in the same job).
R4B20_DATE_REL = Path('00runs')/'spacetime'/'2026-12-09'
R4B20 = 'r4b2-0-rebind'
R4B20_MANIFEST = 'b79564382d8d58843d0ee6cb2b987f5761ba29c4081a257b272041badc134247'
FV2D_R4B20_BLOB = '6dc30f5cb626abaf6b6b48dc317c7c1eaa8d64084d7ffdcbaeb5cff96c817459'


def _r4b20_records(rec):
    """MSRNOISE_ST_R4B20_RECORDS (the 2026-12-09 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-09; None unless the r4b2-0-rebind
    manifest is readable there."""
    env = os.environ.get('MSRNOISE_ST_R4B20_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-09']+[r_/R4B20_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/R4B20/'manifest.json'):
            return c
    return None


# TASK-20261201-01 R4b2-1 re-binding of the P7c records (card B2-1-0 (ii); the same
# precedent, docs/SPACE_TIME_NOISE.md 66): the face conductance where both the widths and
# D differ changed fv2d.py (6dc30f5c... -> c0965e09...) and flowing.py (df0c1d61... ->
# f7c5c79c...), modal.py did not; the 60 units re-ran at the R4b2-1 head: owl native, owl
# Haswell, and a c01 worker (head and base cef97dcf in the same job).
R4B21 = 'r4b2-1-rebind'
R4B21_MANIFEST = '13b81158a7650f4b95b9c54ee77e5603a7457963187041d64d8a49decae6a354'
FV2D_R4B21_BLOB = 'c0965e098ae7f2269a617f7038dab91f7c818e048f40035f80f0284f12fdb47b'
FLOWING_R4B20_BLOB = 'df0c1d61c8045761d47034da43677a753625624f4e54d58461e53e1fef9de7d4'
FLOWING_R4B21_BLOB = 'f7c5c79c12d2c7d02f516e0e48cf7d6f9baf51b6e2942ea79cc9cad2ce4477a7'


def _r4b21_records(rec):
    """MSRNOISE_ST_R4B20_RECORDS (the 2026-12-09 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-09; None unless both the r4b2-0-rebind
    and the r4b2-1-rebind manifests are readable there."""
    env = os.environ.get('MSRNOISE_ST_R4B20_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-09']+[r_/R4B20_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and all(readable_file(c/run/'manifest.json') for run in (R4B20, R4B21)):
            return c
    return None


# TASK-20261202-07 F1-0 re-binding of the P7c records (the same precedent,
# docs/SPACE_TIME_NOISE.md 66): the opt-in steady= changed modal.py (f269f3dd... ->
# 6352e31e...) and noise_sim.py (79cd08f2... -> 71518cb4...); the base c3747252 also
# carries fv2d.py 1f5b598a... (TASK-20261201-01 FB-D axial-K clause, 6bc617c6), which
# no earlier record binds. The 60 units re-ran at the F1-0 head (cc30e52c): owl native,
# owl Haswell, and a c01 worker (head and base c3747252 in the same job), the base leg
# binding the master changes since r4b2-1-rebind's head (fv2d.py among them).
F10_DATE_REL = Path('00runs')/'spacetime'/'2026-12-11'
F10 = 'f1-0-rebind'
F10_MANIFEST = '33fcdbc31468a049af660570fdfa6f18f3ce8f5244aab9b7649803dabf4eb604'
FV2D_F10_BLOB = '1f5b598a140d6259418a9f6761fb457f2af696dfbba585a81388a7a551d15d80'
MODAL_F10_BLOB = '6352e31e2355a9a740ed7203632c019177b10d2b7bd85385096475430d557027'
NOISE_SIM_F10_OLD_BLOB = '79cd08f2677b464aa187add791a8a54a68f6eeb328e8a814b684c7deb9f298ac'
NOISE_SIM_F10_BLOB = '71518cb495964c5f060b8ba257eedf4999e37dd057fc88a03bec78baef596ae1'
# the files in which the F1-0 base inputs (c3747252) differ from r4b2-1-rebind's head
# inputs: master landings between the two records
F10_BASE_VS_R4B21 = ('src/msrnoise/fv2d.py', 'src/msrnoise/surrogate.py',
                     'src/msrnoise/tfm/__init__.py', 'src/msrnoise/tfm/energy.py',
                     'src/msrnoise/tfm/validate.py')
F10_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')


def _f10_records(rec):
    """MSRNOISE_ST_F10_RECORDS (the 2026-12-11 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-11; None unless the f1-0-rebind
    manifest is readable there."""
    env = os.environ.get('MSRNOISE_ST_F10_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-11']+[r_/F10_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/F10/'manifest.json'):
            return c
    return None


# TASK-20261202-07 F2 re-binding of the P7c records (the eighth link, the
# F1-0 precedent; docs/SPACE_TIME_NOISE.md 66): the stagnant columns, ring
# media and ring_cells changed fv2d.py only (1f5b598a... -> 69df1ab2...,
# additive; modal.py, noise_sim.py and flowing.py at f1-0-rebind's blobs). The
# 60 units re-ran at the F2 head (cf481c36's fv2d.py on base 45a1beba): owl
# native, owl Haswell, and a c01 worker (head and base 45a1beba in the same
# job), the base leg binding the master changes since f1-0-rebind's head.
F2_DATE_REL = Path('00runs')/'spacetime'/'2026-12-15'
F2R = 'f2-rebind'
F2_MANIFEST = 'a8da511344d96e99d872c9823beb2cda67e6c20fe17129c29d742a8025633baf'
FV2D_F2_BLOB = '69df1ab2e72f6fbd5eb571ea29a9807d7ccac9042df89d31cdfefb157ed110a4'
# the files in which the F2 base inputs (45a1beba) differ from f1-0-rebind's
# head inputs (master landings between the two records), and the files the
# base adds (new modules since)
F2_BASE_VS_F10 = ('src/msrnoise/at_power.py', 'src/msrnoise/config.py',
                  'src/msrnoise/feedback.py', 'src/msrnoise/schemas/noise_sim.schema.json',
                  'src/msrnoise/tfm/__init__.py', 'src/msrnoise/tfm/readers.py',
                  'src/msrnoise/time_domain.py', 'src/msrnoise/workflows/run_noise.py')
F2_BASE_NEW = ('src/msrnoise/branching.py', 'src/msrnoise/counting.py',
               'src/msrnoise/counting_fv.py', 'src/msrnoise/density_void.py',
               'src/msrnoise/tfm/excore.py')
F2_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')


def _f2_records(rec):
    """MSRNOISE_ST_F2_RECORDS (the 2026-12-15 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-15; None unless the f2-rebind
    manifest is readable there."""
    env = os.environ.get('MSRNOISE_ST_F2_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-15']+[r_/F2_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/F2R/'manifest.json'):
            return c
    return None


# TASK-20261202-07 C2a re-binding of the P7c records (the ninth link, the F2
# precedent; docs/SPACE_TIME_NOISE.md 66): the plenum inlet,
# rz_column_element_kernels and column_field_csd changed fv2d.py only
# (69df1ab2... -> f3984ab4..., additive; modal.py, noise_sim.py and flowing.py
# at f2-rebind's blobs). The link is c2a-rebind2, made at the blob of the fix
# 05f8f039 (REV-41d7aad-01: column_field_csd refuses a columns list that is
# not strictly increasing); it supersedes the binding of c2a-rebind (fv2d.py
# dde1e86e, the implementation commit 41d7aadf), which is kept as history.
# The 60 units re-ran at the fixed head (base 193a9079): owl native, owl
# Haswell, and a c01 worker (head and base in the same job), the base leg
# binding the master changes since f2-rebind's head (the new module
# feedback_rz.py, TASK-20261201-01 R4b4a). The record is pinned by its
# SHA256SUMS, which lists every file of the record (manifest.json included);
# everything else is re-derived from the listed files.
C2A_DATE_REL = Path('00runs')/'spacetime'/'2026-12-16'
C2AR = 'c2a-rebind2'
# sha256 of 00runs/spacetime/2026-12-16/c2a-rebind2/SHA256SUMS, written by the
# record's finish step (verdicts PASS PASS PASS); not manifest.json's sha256.
C2A_SHA256SUMS = '4c097ca03d06d71841e4e36ff10081975e128ffbe9cff26999bdf0590699f12f'
FV2D_C2A_BLOB = 'f3984ab44b639ef83865b5df6a323e7a4d8701db2281847a64f135d15a74a36f'
# the blob of the superseded link-9 record c2a-rebind (41d7aadf, before
# REV-41d7aad-01); no longer bound
FV2D_C2A_SUPERSEDED_BLOB = 'dde1e86eb5b04a028b39b627585fce3d69182f55735a1532da80fe9fcc47b6db'
# the files in which the C2a base inputs differ from f2-rebind's head inputs
# (master landings between the two records), and the files the base adds
C2A_BASE_VS_F2 = ()
C2A_BASE_NEW = ('src/msrnoise/feedback_rz.py',)
C2A_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')
# comparison records of the c2a-rebind2 finish step that the check re-derives
# when the record lists them: name -> True (all arrays equal) or 'drift'
# (equal but for the c01-vs-owl-Haswell drift set)
C2A_A1 = {'a1-native.json': True, 'a1-haswell.json': True,
          'a1-haswell-c01-head-vs-base.json': True,
          'a1-haswell-c01-vs-f2-rebind-c01.json': True,
          'a1-haswell-c01-base-vs-f2-rebind-c01.json': True,
          'a1-haswell-c01-vs-owl-haswell.json': 'drift',
          'a1-haswell-c01-vs-f2-owl-haswell.json': 'drift'}
# c2a-rebind2's extra comparisons against the superseded c2a-rebind record's
# legs (same leg, same kernel): every array equal
C2A_CMP = ('cmp-native-vs-c2a-rebind.json', 'cmp-haswell-vs-c2a-rebind.json',
           'cmp-haswell-c01-head-vs-c2a-rebind.json')


def _c2a_records(rec):
    """MSRNOISE_ST_C2A_RECORDS (the 2026-12-16 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-16; None unless the c2a-rebind2
    SHA256SUMS is readable there."""
    env = os.environ.get('MSRNOISE_ST_C2A_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-16']+[r_/C2A_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/C2AR/'SHA256SUMS'):
            return c
    return None


# TASK-20261202-07 F3a re-binding of the P7c records (the tenth link, the C2a
# precedent; docs/SPACE_TIME_NOISE.md 66, card F3a.0(a)): increment_blocks,
# removal_block(order=) and the ring_profile bool refusal changed fv2d.py
# (f3984ab4... -> 8e340d3e..., additive), ModalSystem.axial_system forwards
# steady= (OQ-30) changed modal.py (6352e31e... -> 3978b86a...), column_csd's
# repeated-omega refusal (OQ-29) changed composition.py, and fv3d.py is new;
# noise_sim.py and flowing.py stay at c2a-rebind2's blobs. The 60 units re-ran
# at the F3a head (base d92fb643): owl native, owl Haswell, and a c01 worker
# (head and base in the same job), the base leg binding the master changes
# since c2a-rebind2's head. Pinned by its SHA256SUMS, which lists every file.
F3A_DATE_REL = Path('00runs')/'spacetime'/'2026-12-17'
F3AR = 'f3a-rebind'
# sha256 of 00runs/spacetime/2026-12-17/f3a-rebind/SHA256SUMS
F3A_SHA256SUMS = '1705615253d3c311643ef70e416efbdd582a350b5decfebcc06a1d94f9b4df7b'
FV2D_F3A_BLOB = '8e340d3ec7e912b2622edd98ff2b116bc41c2f36e198243a3a843fde755dc888'
MODAL_F3A_BLOB = '3978b86a1085ac82e0e05d7d9a1fdc6f7ce667f794bc61a627a7c7909f197450'
COMPOSITION_F3A_BLOB = 'd3fddf7042e2fde0de93b02e141af2c821f0408a907e1873ba8846558dafe33f'
FV3D_F3A_BLOB = '6e49dda85ab468ebe1b444e65d0fa5fedd4131f3d0d9f8b394a4272fa44e876d'
# the head and base inputs differ in these files and the head adds fv3d.py
F3A_HEAD_VS_BASE = ('src/msrnoise/composition.py', 'src/msrnoise/fv2d.py',
                    'src/msrnoise/modal.py')
F3A_HEAD_NEW = ('src/msrnoise/fv3d.py',)
# the files in which the F3a base inputs (d92fb643) differ from c2a-rebind2's
# head inputs (master landings between the two records), and the files the
# base adds
F3A_BASE_VS_C2A = ('src/msrnoise/composition.py', 'src/msrnoise/counting.py',
                   'src/msrnoise/counting_fv.py', 'src/msrnoise/feedback.py',
                   'src/msrnoise/feedback_rz.py', 'src/msrnoise/noise_field.py',
                   'src/msrnoise/tfm/excore.py', 'src/msrnoise/tfm/readers.py',
                   'src/msrnoise/workflows/run_noise.py')
F3A_BASE_NEW = ('src/msrnoise/branching_fv.py',)
F3A_LEGS = C2A_LEGS
# the stored comparisons of f3a-rebind: name -> True (all arrays equal) or
# 'drift' (equal but for the c01-vs-owl-Haswell drift set)
F3A_A1 = {'a1-native-vs-c2a-rebind2.json': True, 'a1-haswell-vs-c2a-rebind2.json': True,
          'a1-haswell-c01-head-vs-base.json': True,
          'a1-haswell-c01-head-vs-c2a-rebind2-c01.json': True,
          'a1-haswell-c01-base-vs-c2a-rebind2-c01.json': True,
          'a1-haswell-c01-vs-c2a-rebind2-owl-haswell.json': 'drift'}


def _f3a_records(rec):
    """MSRNOISE_ST_F3A_RECORDS (the 2026-12-17 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-17; None unless the f3a-rebind
    SHA256SUMS is readable there."""
    env = os.environ.get('MSRNOISE_ST_F3A_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-17']+[r_/F3A_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/F3AR/'SHA256SUMS'):
            return c
    return None


# TASK-20261202-07 F3b1 re-binding of the P7c records (the eleventh link, the
# F3a precedent; docs/SPACE_TIME_NOISE.md 66, card F3b1.0(a)): the opt-in
# recirculation= and precursor_diffusion= of system_2d changed fv2d.py
# (8e340d3e... -> afa87671..., b4fd71f0), and feedback_rz.py refuses such a
# system (05c68021... -> fc4118c9...); modal.py stays at F3a's blob, noise_sim.py
# and flowing.py at c2a-rebind2's. The 60 units re-ran at the F3b1 head (base
# 7cbb1479): owl native, owl Haswell, and a c01 worker (head and base in the
# same job), the base leg binding the master changes since f3a-rebind's head
# (fv3d.py's later rounds among them). Pinned by its SHA256SUMS.
F3B1_DATE_REL = Path('00runs')/'spacetime'/'2026-12-22'
F3B1R = 'f3b1-rebind'
# sha256 of 00runs/spacetime/2026-12-22/f3b1-rebind/SHA256SUMS
F3B1_SHA256SUMS = '11afe25b0e6a72c3b1453391b0ca4371834a322b2699bc947c057e93793351c8'
FV2D_F3B1_BLOB = 'afa87671bb2ead0d106d1f9100864bb70885b04da823b3501cf9b45fdf6bf2b8'
FEEDBACK_RZ_F3B1_BLOB = 'fc4118c9257c7c24d6e51460b8f6cc4c71e214aec9d8790904fd44a25bb43bae'
FEEDBACK_RZ_F3B1_OLD_BLOB = '05c6802175b7b71f18f900b57281b17a74705333f4428dc5b2100da9ef0b122a'
FV3D_F3B1_BLOB = '112295608aa2962e773aa66bf3e4e8b7a64c75ccd4e47fe6f3795671843d72fd'
# the head and base inputs hold the same files and differ in these
F3B1_HEAD_VS_BASE = ('src/msrnoise/feedback_rz.py', 'src/msrnoise/fv2d.py')
# the files in which the F3b1 base inputs (7cbb1479) differ from f3a-rebind's
# head inputs (master landings between the two records), and the files the
# base adds
F3B1_BASE_VS_F3A = ('src/msrnoise/branching_fv.py', 'src/msrnoise/counting_fv.py',
                    'src/msrnoise/feedback.py', 'src/msrnoise/fv3d.py',
                    'src/msrnoise/void_noise.py')
F3B1_BASE_NEW = ('src/msrnoise/branching_ext.py', 'src/msrnoise/critical.py',
                 'src/msrnoise/dead_time.py', 'src/msrnoise/excore_counting.py')
F3B1_LEGS = F3A_LEGS
F3B1_A1 = {'a1-native-vs-f3a-rebind.json': True, 'a1-haswell-vs-f3a-rebind.json': True,
           'a1-haswell-c01-head-vs-base.json': True,
           'a1-haswell-c01-head-vs-f3a-rebind-c01.json': True,
           'a1-haswell-c01-base-vs-f3a-rebind-c01.json': True,
           'a1-haswell-c01-vs-f3a-rebind-owl-haswell.json': 'drift'}


def _f3b1_records(rec):
    """MSRNOISE_ST_F3B1_RECORDS (the 2026-12-22 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-22; None unless the f3b1-rebind
    SHA256SUMS is readable there."""
    env = os.environ.get('MSRNOISE_ST_F3B1_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-22']+[r_/F3B1_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/F3B1R/'SHA256SUMS'):
            return c
    return None


# TASK-20261222-01 P1 re-binding of the P7c records (the twelfth link, the
# F3b1 precedent; docs/SPACE_TIME_NOISE.md 66, 85.6): F4 made fv2d.py refuse
# bools in lists and object arrays (afa87671... -> f8187835..., ac79b0d3), F9
# changed fv3d.py, and F1-F4 counting_fv.py, critical.py and spectra.py;
# modal.py stays at F3a's blob, feedback_rz.py at F3b1's, noise_sim.py and
# flowing.py at c2a-rebind2's. The 60 units re-ran at ac79b0d3: owl native,
# owl Haswell, and a c01 worker (head and base in the same job). The base is
# master e2997ca6, whose input files are f3b1-rebind's head inputs, all of
# them. Pinned by its SHA256SUMS.
RF1222_DATE_REL = Path('00runs')/'spacetime'/'2026-12-23'
RF1222R = 'rf1222-rebind'
# sha256 of 00runs/spacetime/2026-12-23/rf1222-rebind/SHA256SUMS
RF1222_SHA256SUMS = 'ca78e0859ed826d108a8fb7cb8be4774d6d4ad2bcebd2747fa02bc8c3d98c2f9'
FV2D_RF1222_BLOB = 'f8187835463862632709de50ef69cb8121b731e8b53a7fe77ad9263187c027ee'
FV3D_RF1222_BLOB = '0fca924ab6ccfc8bdc47ecfea7a036cc5a9c0874642dcbfeb00d79414692bd85'
# the head and base inputs hold the same files and differ in these; the base
# inputs are f3b1-rebind's head inputs file for file
RF1222_HEAD_VS_BASE = ('src/msrnoise/counting_fv.py', 'src/msrnoise/critical.py',
                       'src/msrnoise/fv2d.py', 'src/msrnoise/fv3d.py',
                       'src/msrnoise/spectra.py')
RF1222_LEGS = F3B1_LEGS
RF1222_A1 = {'a1-native-vs-f3b1-rebind.json': True, 'a1-haswell-vs-f3b1-rebind.json': True,
             'a1-haswell-c01-head-vs-base.json': True,
             'a1-haswell-c01-head-vs-f3b1-rebind-c01.json': True,
             'a1-haswell-c01-base-vs-f3b1-rebind-c01.json': True,
             'a1-haswell-c01-vs-f3b1-rebind-owl-haswell.json': 'drift'}


def _rf1222_records(rec):
    """MSRNOISE_ST_RF1222_RECORDS (the 2026-12-23 directory), else the sibling
    of the 2026-11-13 records, else <this checkout or its main
    checkout>/00runs/spacetime/2026-12-23; None unless the rf1222-rebind
    SHA256SUMS is readable there."""
    env = os.environ.get('MSRNOISE_ST_RF1222_RECORDS')
    cands = [Path(env)] if env else []
    cands += [rec.parent/'2026-12-23']+[r_/RF1222_DATE_REL for r_ in _roots()]
    for c in cands:
        if readable_dir(c) and readable_file(c/RF1222R/'SHA256SUMS'):
            return c
    return None


def _diff_keys(a, b):
    """The keys of two unit records that are not equal bit for bit
    (NaN-aware), every key when the key sets differ."""
    if set(a) != set(b):
        return sorted(set(a) | set(b))
    out = []
    for k in a:
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape or \
                not np.array_equal(x, y, equal_nan=x.dtype.kind in 'fc'):
            out.append(k)
    return out


def _same_npz(a, b):
    """Every array of two unit records equal bit for bit (NaN-aware for
    float and complex), with the same keys."""
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            return False
        nan = x.dtype.kind in 'fc'
        if not np.array_equal(x, y, equal_nan=nan):
            return False
    return True


def test_records_integrity_and_binding(rec, record_property):
    """The four manifests have their pinned sha256; every file a manifest
    lists has its recorded sha256; the source hashes of every run are
    those of fv2d.py and modal.py at the implementation commit bad5d50
    (checked against git when the commit is reachable).

    P8-api (edit authorized by the owner's OQ-71 answer, card 2H.2): the
    tree's modal.py is still the bad5d50 blob, and the tree's fv2d.py is
    either the bad5d50 blob or the new blob named by the re-binding record
    00runs/spacetime/2026-11-14/p8api-rebind-2 (manifest pinned; every
    listed file at its sha256; old blob, modal blob and the 60 units as
    here), with both legs re-derived bit for bit from the stored arrays:
    native, every unit equal to p7c-r1/native; Haswell, every unit equal to
    p7c-r1's worker leg or, where the owl Haswell run drifts from the
    workers, to bad5d50 rerun on owl Haswell in the same environment
    (p8api-rebind/haswell-bad5d50, the card's fallback), with no
    new-versus-old difference. Skips only when the tree has the new blob (constant
    FV2D_REBOUND_BLOB) and the re-binding record is absent; any other fv2d.py
    fails once the P7c records are present and bad5d50 is reachable (the test
    skips when the P7c records are absent or bad5d50 is unreachable) (a later edit
    must be re-bound the same way).

    TASK-20261123-02 P1 (owner ruling 'Re-binding record', 2026-11-23): the
    tree's fv2d.py and modal.py may also be the pair FV2D_OCR1_BLOB,
    MODAL_OCR1_BLOB named by 00runs/spacetime/2026-11-24/ocr1-p1-rebind
    (manifest pinned; every listed file at its sha256; old blobs the P8-api
    pair, the 60 units as here), with both legs' verdicts read from the
    record and re-derived bit for bit from the stored arrays: native, every
    unit equal to p7c-r1/native (398 of 398 arrays); Haswell, every unit
    equal to p7c-r1's worker leg or, for the units where the owl Haswell run
    drifts from the workers, to e55a487a rerun on owl Haswell in the same
    environment (haswell-e55a487a), with no new-versus-old difference, and
    every unit equal to p8api-rebind-2/haswell. Skips when the tree has that
    pair and the record (or the P8-api record it chains onto) is absent.

    TASK-20261201-01 R4b1 (card B1-0; the same precedent): the tree's fv2d.py
    may also be FV2D_R4B1_BLOB with modal.py MODAL_OCR1_BLOB, named by
    00runs/spacetime/2026-12-08/r4b1-rebind (manifest pinned; every listed
    file at its sha256; old blob FV2D_OCR1_BLOB; its four source inputs at
    their blobs), the chain P8-api -> OCR1 checked as above, and every leg
    re-derived bit for bit from the stored arrays: owl native equal to
    ocr1-p1-rebind/native and p7c-r1/native (398 of 398); owl Haswell equal
    to ocr1-p1-rebind/haswell; the c01 worker leg equal to p7c-r1's worker
    leg in every unit, head equal to base b811cc77 in every unit, and its
    differences from ocr1-p1-rebind's owl Haswell leg exactly the (unit,
    keys) set by which that leg differs from p7c-r1's workers (the owl
    against workers drift of 66); the record's counts and verdicts equal the
    recomputed ones. Skips when the tree has that blob and the record (or
    the records it chains onto) is absent.

    TASK-20261201-01 R4b1 fix round 2 (REV-4657d69-01): the tree's fv2d.py may
    also be FV2D_R4B1B_BLOB with modal.py MODAL_OCR1_BLOB, named by
    00runs/spacetime/2026-12-08/r4b1-rebind-2 (manifest pinned; every listed
    file at its sha256; old blob FV2D_R4B1_BLOB; its source inputs at their
    blobs, its old inputs those of r4b1-rebind, the two input trees equal
    but for fv2d.py), the chain P8-api -> OCR1 -> r4b1-rebind checked as
    above, and every leg re-derived bit for bit: owl native equal to
    r4b1-rebind/native and p7c-r1/native; owl Haswell equal to
    r4b1-rebind/haswell; the c01 head equal to its base, to r4b1-rebind's c01
    head and to p7c-r1's workers, and its differences from r4b1-rebind's owl
    Haswell leg exactly the (unit, keys) set by which that leg differs from
    p7c-r1's workers; the record's counts and verdicts equal the recomputed
    ones. Skips when the tree has that blob and a record of the chain is
    absent.

    TASK-20261201-01 R4b2-0 (card B2-0-0 (i)): the tree's fv2d.py may also be
    FV2D_R4B20_BLOB with modal.py MODAL_OCR1_BLOB, named by
    00runs/spacetime/2026-12-09/r4b2-0-rebind (manifest pinned; every listed
    file at its sha256; old blob FV2D_R4B1B_BLOB; driver, unit list and
    comparator those of r4b1-rebind-2; head and base inputs differing only in
    fv2d.py, at the two blobs), the chain P8-api -> OCR1 -> r4b1-rebind ->
    r4b1-rebind-2 checked as above, and every leg re-derived bit for bit:
    owl native equal to r4b1-rebind-2/native and p7c-r1/native; owl Haswell
    equal to r4b1-rebind-2/haswell; the c01 head equal to its base, to
    r4b1-rebind-2's c01 head and to p7c-r1's workers, and its differences
    from the record's owl Haswell leg exactly the (unit, keys) set by which
    that leg differs from p7c-r1's workers, which is r4b1-rebind-2's drift set;
    the record's counts and verdicts equal the recomputed ones. Skips when
    the tree has that blob and a record of the chain is absent.

    R4b2-1 (TASK-20261201-01, card B2-1-0 (ii)): fv2d.py may also be
    FV2D_R4B21_BLOB with modal.py MODAL_OCR1_BLOB, named by
    00runs/spacetime/2026-12-09/r4b2-1-rebind (manifest pinned; every listed
    file at its sha256; old blobs FV2D_R4B20_BLOB and FLOWING_R4B20_BLOB, new
    FLOWING_R4B21_BLOB; driver, unit list and comparator those of
    r4b2-0-rebind; head and base inputs differing only in fv2d.py and
    flowing.py, the base inputs r4b2-0-rebind's head inputs), the chain up
    to r4b2-0-rebind checked as above, and every leg re-derived bit for bit
    as r4b2-0-rebind's, the drift set unit by unit r4b2-0-rebind's. Any
    other pair fails with a message that names the unbound file.

    TASK-20261202-07 F1-0 (the same precedent): fv2d.py may also be
    FV2D_F10_BLOB with modal.py MODAL_F10_BLOB, named by
    00runs/spacetime/2026-12-11/f1-0-rebind (manifest pinned; every listed
    file at its sha256; old blobs FV2D_R4B21_BLOB, MODAL_OCR1_BLOB and
    NOISE_SIM_F10_OLD_BLOB; head and base inputs differing only in modal.py
    and noise_sim.py; the base inputs differing from r4b2-1-rebind's head
    inputs only in F10_BASE_VS_R4B21; driver, unit list and comparator
    r4b2-1-rebind's), the chain up to r4b2-1-rebind checked as above, and
    every leg re-derived bit for bit as r4b2-1-rebind's (the c01 base leg
    too), the drift set unit by unit r4b2-1-rebind's.

    TASK-20261202-07 F2 (the eighth link, the same precedent): fv2d.py may
    also be FV2D_F2_BLOB with modal.py MODAL_F10_BLOB, named by
    00runs/spacetime/2026-12-15/f2-rebind (manifest pinned; every listed
    file at its sha256; old blob FV2D_F10_BLOB; modal.py, noise_sim.py and
    flowing.py f1-0-rebind's head blobs on both sides; head and base inputs
    differing only in fv2d.py; the base inputs differing from f1-0-rebind's
    head inputs only in F2_BASE_VS_F10 and adding F2_BASE_NEW; driver, unit
    list and comparator f1-0-rebind's), the chain up to f1-0-rebind checked
    as above, and every leg re-derived bit for bit as f1-0-rebind's (the
    c01 base leg too), the drift set unit by unit f1-0-rebind's. The F1-0
    pair stays bound by f1-0-rebind (history).

    TASK-20261202-07 C2a (the ninth link, the same precedent): fv2d.py may
    also be FV2D_C2A_BLOB with modal.py MODAL_F10_BLOB, named by
    00runs/spacetime/2026-12-16/c2a-rebind2 (SHA256SUMS pinned, C2A_SHA256SUMS,
    every line recomputed and every file of the record listed; head and base
    inputs differing only in fv2d.py, FV2D_F2_BLOB -> FV2D_C2A_BLOB; the base
    inputs differing from f2-rebind's head inputs only by adding
    C2A_BASE_NEW; driver, unit list and comparator f2-rebind's), the chain
    up to f2-rebind checked as above, and every leg re-derived bit for bit
    as f2-rebind's (the c01 base leg too), the drift set unit by unit
    f2-rebind's. The F2 pair stays bound by f2-rebind (history).

    TASK-20261202-07 F3a (the tenth link, the same precedent): fv2d.py may
    also be FV2D_F3A_BLOB with modal.py MODAL_F3A_BLOB, named by
    00runs/spacetime/2026-12-17/f3a-rebind (SHA256SUMS pinned, F3A_SHA256SUMS,
    every line recomputed and every file listed; head and base inputs
    differing only in F3A_HEAD_VS_BASE, the head adding fv3d.py; noise_sim.py
    and flowing.py c2a-rebind2's on both sides; the base inputs differing
    from c2a-rebind2's head inputs only in F3A_BASE_VS_C2A and adding
    F3A_BASE_NEW; driver, unit list and comparator c2a-rebind2's), the chain
    up to c2a-rebind2 checked as above, and every leg re-derived bit for bit
    as c2a-rebind2's (the c01 base leg too), the drift set unit by unit
    c2a-rebind2's. The C2a pair stays bound by c2a-rebind2 (history).

    TASK-20261202-07 F3b1 (the eleventh link, the same precedent): fv2d.py may
    also be FV2D_F3B1_BLOB with modal.py MODAL_F3A_BLOB, named by
    00runs/spacetime/2026-12-22/f3b1-rebind (SHA256SUMS pinned,
    F3B1_SHA256SUMS, every line recomputed and every file listed; head and
    base inputs differing only in F3B1_HEAD_VS_BASE, fv2d.py and
    feedback_rz.py; the base inputs differing from f3a-rebind's head inputs
    only in F3B1_BASE_VS_F3A and adding F3B1_BASE_NEW; driver, unit list and
    comparator f3a-rebind's), the chain up to f3a-rebind checked as above,
    and every leg re-derived bit for bit as f3a-rebind's (the c01 base leg
    too), the drift set unit by unit f3a-rebind's. The F3a pair stays bound
    by f3a-rebind (history).

    TASK-20261222-01 (the twelfth link, the same precedent): fv2d.py may
    also be FV2D_RF1222_BLOB with modal.py MODAL_F3A_BLOB, named by
    00runs/spacetime/2026-12-23/rf1222-rebind (SHA256SUMS pinned,
    RF1222_SHA256SUMS, every line recomputed and every file listed; head and
    base inputs differing only in RF1222_HEAD_VS_BASE; the base inputs
    f3b1-rebind's head inputs, every file; driver, unit list and comparator
    f3b1-rebind's), the chain up to f3b1-rebind checked as above, and every
    leg re-derived bit for bit as f3b1-rebind's (the c01 base leg too), the
    drift set array by array f3b1-rebind's. The F3b1 pair stays bound by
    f3b1-rebind (history)."""
    srcs = set()
    for run, sha in REC_RUNS.items():
        assert _sha256(rec/run/'manifest.json') == sha, run
        m = json.loads((rec/run/'manifest.json').read_text())
        assert m['task'] == 'TASK-20261012-03' and m['phase'] == 'P7c'
        for rel, info in m['files'].items():
            p = rec/run/rel
            assert readable_file(p), (run, rel)
            assert _sha256(p) == info['sha256'], (run, rel)
        srcs.add((m['fv2d_sha256'], m['modal_sha256']))
    assert len(srcs) == 1
    fv, mo = srcs.pop()
    if shutil.which('git'):
        blobs = []
        for path in ('src/msrnoise/fv2d.py', 'src/msrnoise/modal.py'):
            r = subprocess.run(['git', '-C', str(REPO), 'show', f'{IMPL_SHA}:{path}'],
                               capture_output=True, timeout=60, env=_git_env())
            if r.returncode != 0:
                pytest.skip(f'commit {IMPL_SHA} not reachable from this checkout')
            blobs.append(hashlib.sha256(r.stdout).hexdigest())
        assert blobs == [fv, mo]
    # --- P8-api: the tree against the records (2H.2) ---
    tree_fv = _sha256(REPO/'src'/'msrnoise'/'fv2d.py')
    tree_mo = _sha256(REPO/'src'/'msrnoise'/'modal.py')
    _bind_tree(rec, fv, mo, tree_fv, tree_mo, record_property)


def _bind_tree(rec, fv, mo, tree_fv, tree_mo, record_property):
    """Bind the tree's (fv2d.py, modal.py) blobs to the P7c records (fv, mo
    the blobs of the records' runs) through the re-binding chain; skips when a
    record the tree's pair needs is absent; raises AssertionError naming the
    unbound file otherwise."""
    if (tree_fv, tree_mo) == (FV2D_RF1222_BLOB, MODAL_F3A_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        wb = _f2_records(rec)
        vb = _c2a_records(rec)
        ub = _f3a_records(rec)
        tb = _f3b1_records(rec)
        sb = _rf1222_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None or wb is None or vb is None or ub is None
                or tb is None or sb is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261222-01 pair and its '
                        're-binding record (00runs/spacetime/2026-12-23/rf1222-rebind) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind, f1-0-rebind, f2-rebind, '
                        'c2a-rebind2, f3a-rebind, f3b1-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        _check_f2_rebind(rec, xb, wb, fv, record_property)
        _check_c2a_rebind(rec, wb, vb, fv, record_property)
        _check_f3a_rebind(rec, vb, ub, fv, record_property)
        _check_f3b1_rebind(rec, ub, tb, fv, record_property)
        _check_rf1222_rebind(rec, tb, sb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_F3B1_BLOB, MODAL_F3A_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        wb = _f2_records(rec)
        vb = _c2a_records(rec)
        ub = _f3a_records(rec)
        tb = _f3b1_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None or wb is None or vb is None or ub is None
                or tb is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261202-07 F3b1 pair and its '
                        're-binding record (00runs/spacetime/2026-12-22/f3b1-rebind) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind, f1-0-rebind, f2-rebind, '
                        'c2a-rebind2, f3a-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        _check_f2_rebind(rec, xb, wb, fv, record_property)
        _check_c2a_rebind(rec, wb, vb, fv, record_property)
        _check_f3a_rebind(rec, vb, ub, fv, record_property)
        _check_f3b1_rebind(rec, ub, tb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_F3A_BLOB, MODAL_F3A_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        wb = _f2_records(rec)
        vb = _c2a_records(rec)
        ub = _f3a_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None or wb is None or vb is None or ub is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261202-07 F3a pair and its '
                        're-binding record (00runs/spacetime/2026-12-17/f3a-rebind) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind, f1-0-rebind, f2-rebind, '
                        'c2a-rebind2) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        _check_f2_rebind(rec, xb, wb, fv, record_property)
        _check_c2a_rebind(rec, wb, vb, fv, record_property)
        _check_f3a_rebind(rec, vb, ub, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_C2A_BLOB, MODAL_F10_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        wb = _f2_records(rec)
        vb = _c2a_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None or wb is None or vb is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261202-07 C2a pair and its '
                        're-binding record (00runs/spacetime/2026-12-16/c2a-rebind2) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind, f1-0-rebind, f2-rebind) is '
                        'absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        _check_f2_rebind(rec, xb, wb, fv, record_property)
        _check_c2a_rebind(rec, wb, vb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_F2_BLOB, MODAL_F10_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        wb = _f2_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None or wb is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261202-07 F2 pair and its '
                        're-binding record (00runs/spacetime/2026-12-15/f2-rebind) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind, f1-0-rebind) is absent '
                        '(untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        _check_f2_rebind(rec, xb, wb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_F10_BLOB, MODAL_F10_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        xb = _f10_records(rec)
        if (rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None
                or xb is None):
            pytest.skip('fv2d.py and modal.py are the TASK-20261202-07 F1-0 pair and its '
                        're-binding record (00runs/spacetime/2026-12-11/f1-0-rebind) or a '
                        'record it chains onto (P8-api, ocr1-p1-rebind, the two R4b1 '
                        'records, r4b2-0-rebind, r4b2-1-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        _check_f10_rebind(rec, yb, xb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_R4B21_BLOB, MODAL_OCR1_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        yb = _r4b21_records(rec)
        if rb is None or ob is None or qb is None or qb2 is None or zb is None or yb is None:
            pytest.skip('fv2d.py is the TASK-20261201-01 R4b2-1 blob and its re-binding '
                        'record (00runs/spacetime/2026-12-09/r4b2-1-rebind) or a record it '
                        'chains onto (P8-api, ocr1-p1-rebind, the two R4b1 records, '
                        'r4b2-0-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        _check_r4b21_rebind(rec, zb, yb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_R4B20_BLOB, MODAL_OCR1_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        zb = _r4b20_records(rec)
        if rb is None or ob is None or qb is None or qb2 is None or zb is None:
            pytest.skip('fv2d.py is the TASK-20261201-01 R4b2-0 blob and its re-binding '
                        'record (00runs/spacetime/2026-12-09/r4b2-0-rebind) or a record it '
                        'chains onto (P8-api, ocr1-p1-rebind, the two R4b1 records) is '
                        'absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        _check_r4b20_rebind(rec, qb2, zb, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_R4B1B_BLOB, MODAL_OCR1_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        qb2 = _r4b1b_records(rec)
        if rb is None or ob is None or qb is None or qb2 is None:
            pytest.skip('fv2d.py is the TASK-20261201-01 R4b1 fix-round blob and its '
                        're-binding record (00runs/spacetime/2026-12-08/r4b1-rebind-2) '
                        'or a record it chains onto (P8-api, ocr1-p1-rebind, '
                        'r4b1-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        _check_r4b1b_rebind(rec, qb, qb2, fv, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_R4B1_BLOB, MODAL_OCR1_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        qb = _r4b1_records(rec)
        if rb is None or ob is None or qb is None:
            pytest.skip('fv2d.py is the TASK-20261201-01 R4b1 blob and its re-binding '
                        'record (00runs/spacetime/2026-12-08/r4b1-rebind) or a record it '
                        'chains onto (P8-api, ocr1-p1-rebind) is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        _check_r4b1_rebind(rec, ob, qb, record_property)
        return
    if (tree_fv, tree_mo) == (FV2D_OCR1_BLOB, MODAL_OCR1_BLOB):
        rb = _rebind_records(rec)
        ob = _ocr1_records(rec)
        if rb is None or ob is None:
            pytest.skip('fv2d.py and modal.py are the TASK-20261123-02 P1 pair and its '
                        're-binding record (00runs/spacetime/2026-11-24/ocr1-p1-rebind) or '
                        'the P8-api record it chains onto is absent (untracked)')
        _check_p8api_rebind(rec, rb, fv, mo, FV2D_REBOUND_BLOB, record_property)
        _check_ocr1_rebind(rec, rb, ob, record_property)
        return
    # REV-4657d69-01: name the file that is unbound. With modal.py at a bound
    # blob (bad5d50's, the OCR1 one, the F1-0 one or the F3a one) it is fv2d.py.
    if tree_mo in (MODAL_OCR1_BLOB, MODAL_F10_BLOB, MODAL_F3A_BLOB):
        raise AssertionError(f'fv2d.py (blob {tree_fv[:8]}) is not bound with modal.py '
                             f'{tree_mo[:8]}: re-bind the records')
    if tree_mo != mo:
        raise AssertionError(f'modal.py (blob {tree_mo[:8]}) is neither blob: '
                             're-bind the records')
    if tree_fv == fv:
        return
    if tree_fv != FV2D_REBOUND_BLOB:
        raise AssertionError(f'fv2d.py (blob {tree_fv[:8]}) is neither blob: '
                             're-bind the records')
    rb = _rebind_records(rec)
    if rb is None:
        pytest.skip('fv2d.py is not the bad5d50 blob and the P8-api re-binding record '
                    '(00runs/spacetime/2026-11-14/p8api-rebind-2; untracked) is absent')
    _check_p8api_rebind(rec, rb, fv, mo, tree_fv, record_property)


def _check_p8api_rebind(rec, rb, fv, mo, tree_fv, record_property):
    """The P8-api re-binding record against the P7c records (2H.2), for the
    tree fv2d.py blob tree_fv (the P8-api new blob)."""
    mans = {}
    for run, sha in REBIND_RUNS.items():
        assert _sha256(rb/run/'manifest.json') == sha, run
        m = json.loads((rb/run/'manifest.json').read_text())
        assert m['task'] == 'TASK-20261012-03' and m['phase'] == 'P8-api'
        assert m['fv2d_old_blob_sha256'] == fv and m['modal_sha256'] == mo
        for rel, info in m['files'].items():
            p = rb/run/rel
            assert readable_file(p), (run, rel)
            assert _sha256(p) == info['sha256'], (run, rel)
        mans[run] = m
    m = mans[REBIND]
    assert tree_fv == m['fv2d_new_blob_sha256'], 'fv2d.py is neither blob: re-bind the records'
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in ('native', 'haswell'):
        names = sorted(p.stem for p in (rb/REBIND/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS)
    n_nat = n_hw = n_fb = 0
    for u in REBIND_UNITS:
        assert _same_npz(_npz(rb/REBIND/'native'/f'{u}.npz'),
                         _npz(rec/R1_DIR['native']/f'{u}.npz')), ('native', u)
        n_nat += 1
        new = _npz(rb/REBIND/'haswell'/f'{u}.npz')
        if _same_npz(new, _npz(rec/R1_DIR['haswell']/f'{u}.npz')):
            n_hw += 1
            continue
        old = rb/REBIND_FIRST/'haswell-bad5d50'/f'{u}.npz'
        assert f'haswell-bad5d50/{u}.npz' in mans[REBIND_FIRST]['files'], ('no fallback', u)
        assert _same_npz(new, _npz(old)), ('haswell new != bad5d50', u)
        n_fb += 1
    assert n_nat == 60 and n_hw+n_fb == 60
    record_property('rebind_haswell_units_vs_workers', n_hw)
    record_property('rebind_haswell_units_vs_bad5d50_owl', n_fb)
    for p in (rb/REBIND_FIRST/'haswell-bad5d50').glob('*.npz'):
        assert _same_npz(_npz(p), _npz(rb/REBIND/'haswell'/p.name)), p.name


def _check_ocr1_inputs(d, m):
    """REV-cd99416-01: the record's four source files hash to the blob pair its
    manifest names: inputs-ocr1p1's fv2d.py and modal.py to the new blobs
    (FV2D_OCR1_BLOB, MODAL_OCR1_BLOB), inputs-e55a487a's to the old ones
    (fv2d_old_blob_sha256, modal_old_blob_sha256)."""
    want = {'inputs-ocr1p1/src/msrnoise/fv2d.py': FV2D_OCR1_BLOB,
            'inputs-ocr1p1/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-e55a487a/src/msrnoise/fv2d.py': m['fv2d_old_blob_sha256'],
            'inputs-e55a487a/src/msrnoise/modal.py': m['modal_old_blob_sha256']}
    for rel, sha in want.items():
        assert rel in m['files'], rel
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel


def _check_ocr1_rebind(rec, rb, ob, record_property):
    """The TASK-20261123-02 P1 re-binding record (A1 of the P8-api
    precedent) against the P7c records and the P8-api record."""
    d = ob/OCR1
    assert _sha256(d/'manifest.json') == OCR1_MANIFEST
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261123-02' and m['phase'] == 'P1' and m['record'] == OCR1
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    pm = json.loads((rb/REBIND/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == pm['fv2d_new_blob_sha256'] == FV2D_REBOUND_BLOB
    assert m['modal_old_blob_sha256'] == pm['modal_sha256']
    assert m['fv2d_new_blob_sha256'] == FV2D_OCR1_BLOB
    assert m['modal_new_blob_sha256'] == MODAL_OCR1_BLOB
    _check_ocr1_inputs(d, m)
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in ('native', 'haswell'):
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS)
    a1 = m['A1']
    # native: every array of every unit equal to p7c-r1/native
    n_arr = n_eq = 0
    for u in REBIND_UNITS:
        new = _npz(d/'native'/f'{u}.npz')
        bad = _diff_keys(new, _npz(rec/R1_DIR['native']/f'{u}.npz'))
        assert bad == [], ('native', u, bad)
        n_arr += len(new)
        n_eq += len(new)
    v = json.loads((d/'a1-native.json').read_text())
    assert v['bitwise'] is True and (v['n_units'], v['n_arrays'], v['n_equal']) == (60, n_arr, n_eq)
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_eq == 398
    # Haswell: the workers' leg, else e55a487a on owl Haswell; and P8-api's leg
    fb_units = sorted(p.stem for p in (d/'haswell-e55a487a').glob('*.npz'))
    n_arr = n_eq = n_fb_arr = 0
    drift = []
    for u in REBIND_UNITS:
        new = _npz(d/'haswell'/f'{u}.npz')
        bad = _diff_keys(new, _npz(rec/R1_DIR['haswell']/f'{u}.npz'))
        n_arr += len(new)
        n_eq += len(new)-len(bad)
        assert _same_npz(new, _npz(rb/REBIND/'haswell'/f'{u}.npz')), ('vs p8api', u)
        if bad:
            drift.append(u)
            assert f'haswell-e55a487a/{u}.npz' in m['files'], ('no fallback', u)
            assert _same_npz(new, _npz(d/'haswell-e55a487a'/f'{u}.npz')), \
                ('haswell new != e55a487a', u)
            n_fb_arr += len(new)
    assert sorted(drift) == fb_units, 'the fallback run must cover exactly the drifting units'
    v = json.loads((d/'a1-haswell.json').read_text())
    assert v['bitwise'] is (n_eq == n_arr)
    assert (v['n_units'], v['n_arrays'], v['n_equal']) == (60, n_arr, n_eq)
    v = json.loads((d/'a1-haswell-vs-e55a487a.json').read_text())
    assert v['bitwise'] is True and (v['n_units'], v['n_arrays'], v['n_equal']) == \
        (len(drift), n_fb_arr, n_fb_arr)
    v = json.loads((d/'a1-haswell-vs-p8api-rebind-2.json').read_text())
    assert v['bitwise'] is True and (v['n_units'], v['n_arrays'], v['n_equal']) == \
        (60, n_arr, n_arr)
    h = a1['haswell']
    assert h['bitwise_equal_vs_stored_workers'] == n_eq
    assert h['units_equal_vs_stored_workers'] == 60-len(drift)
    assert (h['fallback']['units'], h['fallback']['bitwise_equal']) == (len(drift), n_fb_arr)
    assert h['vs_p8api_rebind_2']['bitwise_equal'] == n_arr == 398
    assert h['verdict'].startswith('PASS')
    record_property('ocr1_rebind_haswell_units_vs_workers', 60-len(drift))
    record_property('ocr1_rebind_haswell_units_vs_e55a487a_owl', len(drift))


def _a1_json(d, name, n_units, n_arr, n_eq):
    """A stored comparison record: its counts equal the recomputed ones."""
    v = json.loads((d/name).read_text())
    assert (v['n_units'], v['n_arrays'], v['n_equal']) == (n_units, n_arr, n_eq), name
    assert v['bitwise'] is (n_eq == n_arr), name
    return v


def _check_r4b1_rebind(rec, ob, qb, record_property):
    """The TASK-20261201-01 R4b1 re-binding record (B1-0) against the P7c
    records and the ocr1-p1-rebind record."""
    d = qb/R4B1
    o = ob/OCR1
    assert _sha256(d/'manifest.json') == R4B1_MANIFEST
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261201-01' and m['phase'] == 'R4b1' and m['record'] == R4B1
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    om = json.loads((o/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == om['fv2d_new_blob_sha256'] == FV2D_OCR1_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_R4B1_BLOB
    want = {'inputs-r4b1/src/msrnoise/fv2d.py': FV2D_R4B1_BLOB,
            'inputs-r4b1/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-b811cc77/src/msrnoise/fv2d.py': FV2D_OCR1_BLOB,
            'inputs-b811cc77/src/msrnoise/modal.py': MODAL_OCR1_BLOB}
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    legs = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')
    for leg in legs:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(o/'native'/f'{u}.npz')) == [], ('native vs ocr1', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        assert _diff_keys(_npz(d/'haswell'/f'{u}.npz'), _npz(o/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs ocr1', u)
        head = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head, _npz(d/'haswell-c01'/'base'/f'{u}.npz')) == [], ('head', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head, workers) == [], ('c01 vs p7c-r1 workers', u)
        owl_hw = _npz(o/'haswell'/f'{u}.npz')
        bad = _diff_keys(head, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    fb = sorted(p.stem for p in (o/'haswell-e55a487a').glob('*.npz'))
    assert sorted(drift) == fb, 'the c01 drift units are the ocr1 fallback units'
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-p7c-r1-workers.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    for name in ('a1-haswell-c01-vs-ocr1-owl.json', 'a1-haswell-c01-base-vs-ocr1-owl.json'):
        v = _a1_json(d, name, 60, n_arr, n_arr-drift_arr)
        got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
        assert got == {u: sorted(k) for u, k in drift.items()}, name
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    assert h['vs_p7c_r1_workers']['bitwise_equal'] == n_arr
    assert h['fallback_head_vs_base']['bitwise_equal'] == n_arr
    assert h['vs_ocr1_p1_rebind_haswell_owl']['bitwise_equal'] == n_arr-drift_arr
    assert h['base_vs_ocr1_owl']['bitwise_equal'] == n_arr-drift_arr
    s = a1['haswell_owl_supplementary']
    assert s['verdict'] == 'PASS' and s['bitwise_equal'] == n_arr
    record_property('r4b1_rebind_c01_drift_units_vs_ocr1_owl', len(drift))
    record_property('r4b1_rebind_c01_drift_arrays_vs_ocr1_owl', drift_arr)


R4B1B_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')


def _check_r4b1b_rebind(rec, qb, qb2, fv, record_property):
    """The TASK-20261201-01 R4b1 fix-round re-binding record (REV-4657d69-01)
    against the P7c records and the r4b1-rebind record; fv is the P7c
    records' fv2d.py blob."""
    d = qb2/R4B1B
    q = qb/R4B1
    assert _sha256(d/'manifest.json') == R4B1B_MANIFEST, 'r4b1-rebind-2 manifest sha256'
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261201-01' and m['phase'] == 'R4b1' and m['record'] == R4B1B
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    qm = json.loads((q/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == qm['fv2d_new_blob_sha256'] == FV2D_R4B1_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_R4B1B_BLOB
    assert m['modal_blob_sha256'] == MODAL_OCR1_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-c68b0750/src/msrnoise/fv2d.py': FV2D_R4B1B_BLOB,
            'inputs-c68b0750/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-r4b1/src/msrnoise/fv2d.py': FV2D_R4B1_BLOB,
            'inputs-r4b1/src/msrnoise/modal.py': MODAL_OCR1_BLOB}
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    # the old inputs are r4b1-rebind's, and the new ones differ only in fv2d.py
    old = {k[len('inputs-r4b1/'):]: v['sha256'] for k, v in m['files'].items()
           if k.startswith('inputs-r4b1/')}
    assert old == {k[len('inputs-r4b1/'):]: v['sha256'] for k, v in qm['files'].items()
                   if k.startswith('inputs-r4b1/')}
    new = {k[len('inputs-c68b0750/'):]: v['sha256'] for k, v in m['files'].items()
           if k.startswith('inputs-c68b0750/')}
    assert set(new) == set(old)
    assert sorted(k for k in new if new[k] != old[k]) == ['src/msrnoise/fv2d.py']
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in R4B1B_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs r4b1', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(q/'haswell'/f'{u}.npz')
        assert _diff_keys(_npz(d/'haswell'/f'{u}.npz'), owl_hw) == [], \
            ('owl haswell vs r4b1', u)
        head = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head, _npz(d/'haswell-c01'/'base'/f'{u}.npz')) == [], ('head', u)
        assert _diff_keys(head, _npz(q/'haswell-c01'/'head'/f'{u}.npz')) == [], \
            ('c01 vs r4b1 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-p7c-r1-workers.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-r4b1-rebind-c01.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-base-vs-r4b1-rebind-c01.json', 60, n_arr, n_arr)
    v = _a1_json(d, 'a1-haswell-c01-vs-r4b1-rebind-owl.json', 60, n_arr, n_arr-drift_arr)
    got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
    assert got == {u: sorted(k) for u, k in drift.items()}
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    assert a1['haswell_owl']['verdict'] == 'PASS' and a1['haswell_owl']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    for key in ('vs_r4b1_rebind_c01_head', 'fallback_head_vs_base',
                'base_vs_r4b1_rebind_c01_head', 'vs_p7c_r1_workers'):
        assert h[key]['bitwise_equal'] == h[key]['arrays'] == n_arr, key
    assert h['vs_r4b1_rebind_haswell_owl']['bitwise_equal'] == n_arr-drift_arr
    record_property('r4b1_rebind2_c01_drift_units_vs_r4b1_owl', len(drift))
    record_property('r4b1_rebind2_c01_drift_arrays_vs_r4b1_owl', drift_arr)


R4B20_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')


def _check_r4b20_rebind(rec, qb2, zb, fv, record_property):
    """The TASK-20261201-01 R4b2-0 re-binding record (B2-0-0 (i)) against the
    P7c records and the r4b1-rebind-2 record; fv is the P7c records' fv2d.py
    blob."""
    d = zb/R4B20
    q = qb2/R4B1B
    assert _sha256(d/'manifest.json') == R4B20_MANIFEST, 'r4b2-0-rebind manifest sha256'
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261201-01' and m['phase'] == 'R4b2-0' and m['record'] == R4B20
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    qm = json.loads((q/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == qm['fv2d_new_blob_sha256'] == FV2D_R4B1B_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_R4B20_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_R4B20_BLOB,
            'inputs-head/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_R4B1B_BLOB,
            'inputs-base/src/msrnoise/modal.py': MODAL_OCR1_BLOB}
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    # the driver, the unit list and the comparator are r4b1-rebind-2's; the
    # head and base inputs differ only in fv2d.py; the materials are unchanged
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert m['files'][rel]['sha256'] == qm['files'][rel]['sha256'], rel
    assert m['driver'] == qm['driver']
    head = {k[len('inputs-head/'):]: v['sha256'] for k, v in m['files'].items()
            if k.startswith('inputs-head/')}
    base = {k[len('inputs-base/'):]: v['sha256'] for k, v in m['files'].items()
            if k.startswith('inputs-base/')}
    assert set(head) == set(base)
    assert sorted(k for k in head if head[k] != base[k]) == ['src/msrnoise/fv2d.py']
    for g in ('1g', '2g'):
        rel = f'materials/msr_{g}_flowing.yaml'
        assert head[rel] == qm['files'][f'inputs-c68b0750/{rel}']['sha256'], rel
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in R4B20_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs r4b1-2', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs r4b1-2', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, _npz(d/'haswell-c01'/'base'/f'{u}.npz')) == [], ('head', u)
        assert _diff_keys(head_u, _npz(q/'haswell-c01'/'head'/f'{u}.npz')) == [], \
            ('c01 vs r4b1-2 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-r4b1-rebind-2-c01.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-base-vs-r4b1-rebind-2-c01.json', 60, n_arr, n_arr)
    v = _a1_json(d, 'a1-haswell-c01-vs-owl-haswell.json', 60, n_arr, n_arr-drift_arr)
    got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
    assert got == {u: sorted(k) for u, k in drift.items()}
    # the drift class is r4b1-rebind-2's (section 66), unit by unit
    old = json.loads((q/'a1-haswell-c01-vs-r4b1-rebind-owl.json').read_text())
    assert got == {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    assert a1['haswell_owl']['verdict'] == 'PASS' and a1['haswell_owl']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    for key in ('vs_r4b1_rebind_2_c01_head', 'head_vs_base', 'base_vs_r4b1_rebind_2_c01_head'):
        assert h[key]['bitwise_equal'] == h[key]['arrays'] == n_arr, key
    assert h['vs_owl_haswell']['bitwise_equal'] == n_arr-drift_arr
    assert h['vs_owl_haswell']['differing_set_equals_r4b1_rebind_2'] is True
    record_property('r4b2_0_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('r4b2_0_rebind_c01_drift_arrays_vs_owl', drift_arr)



R4B21_LEGS = ('native', 'haswell', 'haswell-c01/head', 'haswell-c01/base')


def _check_r4b21_rebind(rec, zb, yb, fv, record_property):
    """The TASK-20261201-01 R4b2-1 re-binding record (B2-1-0 (ii)) against
    the P7c records and the r4b2-0-rebind record; fv is the P7c records'
    fv2d.py blob. The head and base inputs differ in fv2d.py and flowing.py
    only, at the four blobs; the base inputs are r4b2-0-rebind's head
    inputs; every leg bit for bit as r4b2-0-rebind's (owl native also
    p7c-r1's), the c01 head equal to its base and to p7c-r1's workers, its
    differences from the owl Haswell leg r4b2-0-rebind's drift set."""
    d = yb/R4B21
    q = zb/R4B20
    assert _sha256(d/'manifest.json') == R4B21_MANIFEST, 'r4b2-1-rebind manifest sha256'
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261201-01' and m['phase'] == 'R4b2-1' and m['record'] == R4B21
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    qm = json.loads((q/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == qm['fv2d_new_blob_sha256'] == FV2D_R4B20_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_R4B21_BLOB
    assert m['flowing_old_blob_sha256'] == FLOWING_R4B20_BLOB
    assert m['flowing_new_blob_sha256'] == FLOWING_R4B21_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_R4B21_BLOB,
            'inputs-head/src/msrnoise/flowing.py': FLOWING_R4B21_BLOB,
            'inputs-head/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_R4B20_BLOB,
            'inputs-base/src/msrnoise/flowing.py': FLOWING_R4B20_BLOB,
            'inputs-base/src/msrnoise/modal.py': MODAL_OCR1_BLOB}
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert m['files'][rel]['sha256'] == qm['files'][rel]['sha256'], rel
    assert m['driver'] == qm['driver']
    head = {k[len('inputs-head/'):]: v['sha256'] for k, v in m['files'].items()
            if k.startswith('inputs-head/')}
    base = {k[len('inputs-base/'):]: v['sha256'] for k, v in m['files'].items()
            if k.startswith('inputs-base/')}
    assert set(head) == set(base)
    assert sorted(k for k in head if head[k] != base[k]) == ['src/msrnoise/flowing.py',
                                                             'src/msrnoise/fv2d.py']
    # the base inputs are r4b2-0-rebind's head inputs (both trees at the R4b2-0 code)
    old_head = {k[len('inputs-head/'):]: v['sha256'] for k, v in qm['files'].items()
                if k.startswith('inputs-head/')}
    assert base == old_head
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in R4B21_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs r4b2-0', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs r4b2-0', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, _npz(d/'haswell-c01'/'base'/f'{u}.npz')) == [], ('head', u)
        assert _diff_keys(head_u, _npz(q/'haswell-c01'/'head'/f'{u}.npz')) == [], \
            ('c01 vs r4b2-0 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-r4b2-0-rebind-c01.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-base-vs-r4b2-0-rebind-c01.json', 60, n_arr, n_arr)
    v = _a1_json(d, 'a1-haswell-c01-vs-owl-haswell.json', 60, n_arr, n_arr-drift_arr)
    got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
    assert got == {u: sorted(k) for u, k in drift.items()}
    # the drift class is r4b2-0-rebind's (section 66), unit by unit
    old = json.loads((q/'a1-haswell-c01-vs-owl-haswell.json').read_text())
    assert got == {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    assert a1['haswell_owl']['verdict'] == 'PASS' and a1['haswell_owl']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    for key in ('vs_r4b2_0_rebind_c01_head', 'head_vs_base', 'base_vs_r4b2_0_rebind_c01_head'):
        assert h[key]['bitwise_equal'] == h[key]['arrays'] == n_arr, key
    assert h['vs_owl_haswell']['bitwise_equal'] == n_arr-drift_arr
    assert h['vs_owl_haswell']['differing_set_equals_r4b2_0_rebind'] is True
    assert m['census_base_leg']['firing_faces'] == 0
    record_property('r4b2_1_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('r4b2_1_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _check_f10_rebind(rec, yb, xb, fv, record_property):
    """The TASK-20261202-07 F1-0 re-binding record against the P7c records
    and the r4b2-1-rebind record; fv is the P7c records' fv2d.py blob. The
    head and base inputs differ in modal.py and noise_sim.py only; the base
    inputs differ from r4b2-1-rebind's head inputs in F10_BASE_VS_R4B21
    only (fv2d.py c0965e09 -> 1f5b598a among them); every leg bit for bit as
    r4b2-1-rebind's (owl native also p7c-r1's), the c01 head equal to its
    base, to r4b2-1-rebind's c01 head and to p7c-r1's workers, the c01 base
    equal to r4b2-1-rebind's c01 head, its differences from the owl Haswell
    leg r4b2-1-rebind's drift set."""
    d = xb/F10
    q = yb/R4B21
    assert _sha256(d/'manifest.json') == F10_MANIFEST, 'f1-0-rebind manifest sha256'
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261202-07' and m['phase'] == 'F1-0' and m['record'] == F10
    assert m['of_record'] is True
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    qm = json.loads((q/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == qm['fv2d_new_blob_sha256'] == FV2D_R4B21_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_F10_BLOB
    assert m['modal_old_blob_sha256'] == MODAL_OCR1_BLOB
    assert m['modal_new_blob_sha256'] == MODAL_F10_BLOB
    assert m['noise_sim_old_blob_sha256'] == NOISE_SIM_F10_OLD_BLOB
    assert m['noise_sim_new_blob_sha256'] == NOISE_SIM_F10_BLOB
    assert m['flowing_blob_sha256'] == qm['flowing_new_blob_sha256'] == FLOWING_R4B21_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_F10_BLOB,
            'inputs-head/src/msrnoise/modal.py': MODAL_F10_BLOB,
            'inputs-head/src/msrnoise/noise_sim.py': NOISE_SIM_F10_BLOB,
            'inputs-head/src/msrnoise/flowing.py': FLOWING_R4B21_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_F10_BLOB,
            'inputs-base/src/msrnoise/modal.py': MODAL_OCR1_BLOB,
            'inputs-base/src/msrnoise/noise_sim.py': NOISE_SIM_F10_OLD_BLOB,
            'inputs-base/src/msrnoise/flowing.py': FLOWING_R4B21_BLOB}
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert m['files'][rel]['sha256'] == qm['files'][rel]['sha256'], rel
    assert m['driver'] == qm['driver']

    def inputs(man, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v['sha256'] for k, v in man['files'].items()
                if k.startswith(pre)}
    head, base, old_head = inputs(m, 'head'), inputs(m, 'base'), inputs(qm, 'head')
    assert set(head) == set(base) == set(old_head)
    assert sorted(k for k in head if head[k] != base[k]) == ['src/msrnoise/modal.py',
                                                             'src/msrnoise/noise_sim.py']
    assert tuple(sorted(k for k in base if base[k] != old_head[k])) == F10_BASE_VS_R4B21
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in F10_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs r4b2-1', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs r4b2-1', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs r4b2-1 c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs r4b2-1 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-r4b2-1-rebind-c01.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-base-vs-r4b2-1-rebind-c01.json', 60, n_arr, n_arr)
    v = _a1_json(d, 'a1-haswell-c01-vs-owl-haswell.json', 60, n_arr, n_arr-drift_arr)
    got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
    assert got == {u: sorted(k) for u, k in drift.items()}
    # the drift class is r4b2-1-rebind's (section 66), unit by unit
    old = json.loads((q/'a1-haswell-c01-vs-owl-haswell.json').read_text())
    assert got == {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    assert a1['haswell_owl']['verdict'] == 'PASS' and a1['haswell_owl']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    for key in ('vs_r4b2_1_rebind_c01_head', 'head_vs_base', 'base_vs_r4b2_1_rebind_c01_head'):
        assert h[key]['bitwise_equal'] == h[key]['arrays'] == n_arr, key
    assert h['vs_owl_haswell']['bitwise_equal'] == n_arr-drift_arr
    assert h['vs_owl_haswell']['differing_set_equals_r4b2_1_rebind'] is True
    record_property('f1_0_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('f1_0_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _check_f2_rebind(rec, xb, wb, fv, record_property):
    """The TASK-20261202-07 F2 re-binding record (the eighth link) against
    the P7c records and the f1-0-rebind record; fv is the P7c records'
    fv2d.py blob. The head and base inputs differ in fv2d.py only
    (FV2D_F10_BLOB -> FV2D_F2_BLOB; modal.py, noise_sim.py and flowing.py
    f1-0-rebind's head blobs on both sides); the base inputs differ from
    f1-0-rebind's head inputs in F2_BASE_VS_F10 and add F2_BASE_NEW only;
    every leg bit for bit as f1-0-rebind's (owl native also p7c-r1's), the
    c01 head equal to its base, to f1-0-rebind's c01 head and to p7c-r1's
    workers, the c01 base equal to f1-0-rebind's c01 head, its differences
    from the owl Haswell leg f1-0-rebind's drift set."""
    d = wb/F2R
    q = xb/F10
    assert _sha256(d/'manifest.json') == F2_MANIFEST, 'f2-rebind manifest sha256'
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261202-07' and m['phase'] == 'F2' and m['record'] == F2R
    assert m['of_record'] is True
    for rel, info in m['files'].items():
        p = d/rel
        assert readable_file(p), rel
        assert _sha256(p) == info['sha256'], rel
    qm = json.loads((q/'manifest.json').read_text())
    assert m['fv2d_old_blob_sha256'] == qm['fv2d_new_blob_sha256'] == FV2D_F10_BLOB
    assert m['fv2d_new_blob_sha256'] == FV2D_F2_BLOB
    assert m['modal_blob_sha256'] == qm['modal_new_blob_sha256'] == MODAL_F10_BLOB
    assert m['noise_sim_blob_sha256'] == qm['noise_sim_new_blob_sha256'] == NOISE_SIM_F10_BLOB
    assert m['flowing_blob_sha256'] == qm['flowing_blob_sha256'] == FLOWING_R4B21_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_F2_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_F10_BLOB}
    for side in ('head', 'base'):
        want[f'inputs-{side}/src/msrnoise/modal.py'] = MODAL_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/noise_sim.py'] = NOISE_SIM_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/flowing.py'] = FLOWING_R4B21_BLOB
    for rel, sha in want.items():
        assert m['files'][rel]['sha256'] == sha, rel
        assert _sha256(d/rel) == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert m['files'][rel]['sha256'] == qm['files'][rel]['sha256'], rel
    assert m['driver'] == qm['driver']

    def inputs(man, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v['sha256'] for k, v in man['files'].items()
                if k.startswith(pre)}
    head, base, old_head = inputs(m, 'head'), inputs(m, 'base'), inputs(qm, 'head')
    assert set(head) == set(base)
    assert sorted(k for k in head if head[k] != base[k]) == ['src/msrnoise/fv2d.py']
    assert tuple(sorted(set(base)-set(old_head))) == F2_BASE_NEW
    assert set(old_head) <= set(base)
    assert tuple(sorted(k for k in old_head if base[k] != old_head[k])) == F2_BASE_VS_F10
    assert m['unit_count'] == len(REBIND_UNITS) == 60
    for leg in F2_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in m['files'] for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs f1-0', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs f1-0', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs f1-0 c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs f1-0 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    _a1_json(d, 'a1-native.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-head-vs-base.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-vs-f1-0-rebind-c01.json', 60, n_arr, n_arr)
    _a1_json(d, 'a1-haswell-c01-base-vs-f1-0-rebind-c01.json', 60, n_arr, n_arr)
    v = _a1_json(d, 'a1-haswell-c01-vs-owl-haswell.json', 60, n_arr, n_arr-drift_arr)
    got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
    assert got == {u: sorted(k) for u, k in drift.items()}
    # the drift class is f1-0-rebind's (section 66), unit by unit
    old = json.loads((q/'a1-haswell-c01-vs-owl-haswell.json').read_text())
    assert got == {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = m['A1']
    assert a1['native']['verdict'] == 'PASS' and a1['native']['bitwise_equal'] == n_arr
    assert a1['haswell_owl']['verdict'] == 'PASS' and a1['haswell_owl']['bitwise_equal'] == n_arr
    h = a1['haswell_c01']
    assert h['verdict'].startswith('PASS')
    for key in ('vs_f1_0_rebind_c01_head', 'head_vs_base', 'base_vs_f1_0_rebind_c01_head'):
        assert h[key]['bitwise_equal'] == h[key]['arrays'] == n_arr, key
    assert h['vs_owl_haswell']['bitwise_equal'] == n_arr-drift_arr
    assert h['vs_owl_haswell']['differing_set_equals_f1_0_rebind'] is True
    record_property('f2_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('f2_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _check_c2a_rebind(rec, wb, vb, fv, record_property):
    """The TASK-20261202-07 C2a re-binding record (the ninth link) against
    the P7c records and the f2-rebind record; fv is the P7c records'
    fv2d.py blob. SHA256SUMS pinned (C2A_SHA256SUMS), every line of it
    recomputed, and it lists every file of the record; manifest.json names
    the task, phase and record. Re-derived from the listed files: the head
    and base inputs differ in fv2d.py only (FV2D_F2_BLOB -> FV2D_C2A_BLOB;
    modal.py, noise_sim.py and flowing.py f2-rebind's head blobs on both
    sides); the base inputs differ from f2-rebind's head inputs in
    C2A_BASE_VS_F2 and add C2A_BASE_NEW only; driver, unit list and
    comparator f2-rebind's; every leg bit for bit as f2-rebind's (owl native
    also p7c-r1's), the c01 head equal to its base, to f2-rebind's c01 head
    and to p7c-r1's workers, the c01 base equal to f2-rebind's c01 head, the
    c01 head's differences from the owl Haswell leg f2-rebind's drift set,
    unit by unit; the stored comparison records that the record lists agree
    with these counts."""
    d = vb/C2AR
    q = wb/F2R
    assert _sha256(d/'SHA256SUMS') == C2A_SHA256SUMS, 'c2a-rebind2 SHA256SUMS sha256'
    listed = {}
    for line in (d/'SHA256SUMS').read_text().splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        rel = rel.strip()
        rel = rel[2:] if rel.startswith('./') else rel
        assert rel not in listed, rel
        listed[rel] = sha
    on_disk = sorted(str(p.relative_to(d)) for p in d.rglob('*')
                     if p.is_file() and p.name != 'SHA256SUMS')
    assert sorted(listed) == on_disk, 'SHA256SUMS lists every file of the record'
    for rel, sha in listed.items():
        assert readable_file(d/rel), rel
        assert _sha256(d/rel) == sha, rel
    assert 'manifest.json' in listed
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261202-07' and m['phase'] == 'C2a' and m['record'] == C2AR
    assert m['of_record'] is True
    qm = json.loads((q/'manifest.json').read_text())
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_C2A_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_F2_BLOB}
    for side in ('head', 'base'):
        want[f'inputs-{side}/src/msrnoise/modal.py'] = MODAL_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/noise_sim.py'] = NOISE_SIM_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/flowing.py'] = FLOWING_R4B21_BLOB
    for rel, sha in want.items():
        assert listed[rel] == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert listed[rel] == qm['files'][rel]['sha256'], rel

    def inputs(files, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v for k, v in files.items() if k.startswith(pre)}
    head, base = inputs(listed, 'head'), inputs(listed, 'base')
    old_head = inputs({k: v['sha256'] for k, v in qm['files'].items()}, 'head')
    assert set(head) == set(base)
    assert sorted(k for k in head if head[k] != base[k]) == ['src/msrnoise/fv2d.py']
    assert tuple(sorted(set(base)-set(old_head))) == C2A_BASE_NEW
    assert set(old_head) <= set(base)
    assert tuple(sorted(k for k in old_head if base[k] != old_head[k])) == C2A_BASE_VS_F2
    for leg in C2A_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in listed for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs f2', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs f2', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs f2 c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs f2 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    # the drift class is f2-rebind's (section 66), unit by unit
    old = json.loads((q/'a1-haswell-c01-vs-owl-haswell.json').read_text())
    assert {u: sorted(k) for u, k in drift.items()} == \
        {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    assert {'a1-native.json', 'a1-haswell.json', 'a1-haswell-c01-head-vs-base.json',
            'a1-haswell-c01-vs-f2-rebind-c01.json',
            'a1-haswell-c01-base-vs-f2-rebind-c01.json'} <= set(listed)
    a1 = [n for n in listed if n.startswith('a1-')]
    assert set(a1) <= set(C2A_A1), sorted(set(a1)-set(C2A_A1))
    assert any(C2A_A1[n] == 'drift' for n in a1), 'no c01-vs-owl-Haswell comparison'
    for name in a1:
        if C2A_A1[name] is True:
            _a1_json(d, name, 60, n_arr, n_arr)
        else:
            v = _a1_json(d, name, 60, n_arr, n_arr-drift_arr)
            got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
            assert got == {u: sorted(k) for u, k in drift.items()}, name
    cmp = sorted(n for n in listed if n.startswith('cmp-'))
    assert cmp == sorted(C2A_CMP), cmp
    for name in cmp:
        v = _a1_json(d, name, 60, n_arr, n_arr)
        assert 'c2a-rebind' in Path(v['stored']).parts, name
        assert C2AR in Path(v['new']).parts, name
    record_property('c2a_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('c2a_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _check_f3a_rebind(rec, vb, ub, fv, record_property):
    """The TASK-20261202-07 F3a re-binding record (the tenth link) against
    the P7c records and the c2a-rebind2 record; fv is the P7c records'
    fv2d.py blob. SHA256SUMS pinned (F3A_SHA256SUMS), every line of it
    recomputed, and it lists every file of the record; manifest.json names
    the task, phase, record and blobs. Re-derived from the listed files: the
    head and base inputs differ in F3A_HEAD_VS_BASE only (fv2d.py
    FV2D_C2A_BLOB -> FV2D_F3A_BLOB, modal.py MODAL_F10_BLOB -> MODAL_F3A_BLOB,
    composition.py), the head adds fv3d.py; noise_sim.py and flowing.py
    c2a-rebind2's head blobs on both sides; the base inputs differ from
    c2a-rebind2's head inputs in F3A_BASE_VS_C2A and add F3A_BASE_NEW only;
    driver, unit list and comparator c2a-rebind2's; every leg bit for bit as
    c2a-rebind2's (owl native also p7c-r1's), the c01 head equal to its
    base, to c2a-rebind2's c01 head and to p7c-r1's workers, the c01 base
    equal to c2a-rebind2's c01 head, the c01 head's differences from the owl
    Haswell leg c2a-rebind2's drift set, unit by unit; the stored comparison
    records agree with these counts."""
    d = ub/F3AR
    q = vb/C2AR
    assert _sha256(d/'SHA256SUMS') == F3A_SHA256SUMS, 'f3a-rebind SHA256SUMS sha256'
    listed = {}
    for line in (d/'SHA256SUMS').read_text().splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        rel = rel.strip()
        rel = rel[2:] if rel.startswith('./') else rel
        assert rel not in listed, rel
        listed[rel] = sha
    on_disk = sorted(str(p.relative_to(d)) for p in d.rglob('*')
                     if p.is_file() and p.name != 'SHA256SUMS')
    assert sorted(listed) == on_disk, 'SHA256SUMS lists every file of the record'
    for rel, sha in listed.items():
        assert readable_file(d/rel), rel
        assert _sha256(d/rel) == sha, rel
    assert 'manifest.json' in listed
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261202-07' and m['phase'] == 'F3a' and m['record'] == F3AR
    assert m['of_record'] is True
    assert (m['fv2d_old_blob_sha256'], m['fv2d_new_blob_sha256']) == (FV2D_C2A_BLOB,
                                                                       FV2D_F3A_BLOB)
    assert (m['modal_old_blob_sha256'], m['modal_new_blob_sha256']) == (MODAL_F10_BLOB,
                                                                         MODAL_F3A_BLOB)
    assert m['composition_new_blob_sha256'] == COMPOSITION_F3A_BLOB
    assert m['fv3d_blob_sha256'] == FV3D_F3A_BLOB
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    c2a_listed = {}
    for line in (q/'SHA256SUMS').read_text().splitlines():
        if line.strip():
            sha, rel = line.split(None, 1)
            rel = rel.strip()
            c2a_listed[rel[2:] if rel.startswith('./') else rel] = sha
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_F3A_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_C2A_BLOB,
            'inputs-head/src/msrnoise/modal.py': MODAL_F3A_BLOB,
            'inputs-base/src/msrnoise/modal.py': MODAL_F10_BLOB,
            'inputs-head/src/msrnoise/composition.py': COMPOSITION_F3A_BLOB,
            'inputs-head/src/msrnoise/fv3d.py': FV3D_F3A_BLOB}
    for side in ('head', 'base'):
        want[f'inputs-{side}/src/msrnoise/noise_sim.py'] = NOISE_SIM_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/flowing.py'] = FLOWING_R4B21_BLOB
    for rel, sha in want.items():
        assert listed[rel] == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert listed[rel] == c2a_listed[rel], rel
    assert m['driver']['sha256'] == listed['drivers/p7c_gates.py']

    def inputs(files, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v for k, v in files.items() if k.startswith(pre)}
    head, base, old_head = inputs(listed, 'head'), inputs(listed, 'base'), \
        inputs(c2a_listed, 'head')
    assert tuple(sorted(set(head)-set(base))) == F3A_HEAD_NEW
    assert set(base) <= set(head)
    assert tuple(sorted(k for k in base if head[k] != base[k])) == F3A_HEAD_VS_BASE
    assert tuple(sorted(set(base)-set(old_head))) == F3A_BASE_NEW
    assert set(old_head) <= set(base)
    assert tuple(sorted(k for k in old_head if base[k] != old_head[k])) == F3A_BASE_VS_C2A
    for leg in F3A_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in listed for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs c2a', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs c2a', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs c2a c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs c2a c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    # the drift class is c2a-rebind2's (section 66), unit by unit: its stored
    # c01-vs-owl-Haswell comparison (against f2-rebind's owl Haswell leg, which
    # c2a-rebind2's own owl Haswell leg equals bit for bit)
    old = json.loads((q/'a1-haswell-c01-vs-f2-owl-haswell.json').read_text())
    assert {u: sorted(k) for u, k in drift.items()} == \
        {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = sorted(n for n in listed if n.startswith('a1-'))
    assert a1 == sorted(F3A_A1), a1
    for name in a1:
        if F3A_A1[name] is True:
            v = _a1_json(d, name, 60, n_arr, n_arr)
        else:
            v = _a1_json(d, name, 60, n_arr, n_arr-drift_arr)
            got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
            assert got == {u: sorted(k) for u, k in drift.items()}, name
        new, stored = Path(v['new']).parts, Path(v['stored']).parts
        assert F3AR in new, name
        assert (C2AR in stored) is ('c2a-rebind2' in name), name
    h = m['A1']['haswell_c01']
    assert h['verdict'] == 'PASS' and m['A1']['native']['verdict'] == 'PASS'
    assert m['A1']['haswell_owl']['verdict'] == 'PASS'
    assert h['vs_owl_haswell']['bitwise_equal'] == n_arr-drift_arr
    assert h['vs_owl_haswell']['drift_set_equal_to_c2a_rebind2'] is True
    record_property('f3a_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('f3a_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _check_f3b1_rebind(rec, ub, tb, fv, record_property):
    """The TASK-20261202-07 F3b1 re-binding record (the eleventh link)
    against the P7c records and the f3a-rebind record; fv is the P7c
    records' fv2d.py blob. SHA256SUMS pinned (F3B1_SHA256SUMS), every line of
    it recomputed, and it lists every file of the record; manifest.json
    names the task, phase, record and fv2d.py blobs. Re-derived from the
    listed files: the head and base inputs hold the same files and differ in
    F3B1_HEAD_VS_BASE only (fv2d.py FV2D_F3A_BLOB -> FV2D_F3B1_BLOB,
    feedback_rz.py to FEEDBACK_RZ_F3B1_BLOB); modal.py, composition.py,
    noise_sim.py and flowing.py f3a-rebind's head blobs, fv3d.py
    FV3D_F3B1_BLOB on both sides; the base inputs differ from f3a-rebind's
    head inputs in F3B1_BASE_VS_F3A and add F3B1_BASE_NEW only; driver, unit
    list and comparator f3a-rebind's; every leg bit for bit as f3a-rebind's
    (owl native also p7c-r1's), the c01 head equal to its base, to
    f3a-rebind's c01 head and to p7c-r1's workers, the c01 base equal to
    f3a-rebind's c01 head, the c01 head's differences from the owl Haswell
    leg f3a-rebind's drift set, unit by unit; the stored comparison records
    agree with these counts."""
    d = tb/F3B1R
    q = ub/F3AR
    assert F3B1_SHA256SUMS is not None, 'f3b1-rebind exists: fill in F3B1_SHA256SUMS'
    assert _sha256(d/'SHA256SUMS') == F3B1_SHA256SUMS, 'f3b1-rebind SHA256SUMS sha256'

    def sums(path):
        out = {}
        for line in (path/'SHA256SUMS').read_text().splitlines():
            if line.strip():
                sha, rel = line.split(None, 1)
                rel = rel.strip()
                rel = rel[2:] if rel.startswith('./') else rel
                assert rel not in out, rel
                out[rel] = sha
        return out
    listed, f3a_listed = sums(d), sums(q)
    on_disk = sorted(str(p.relative_to(d)) for p in d.rglob('*')
                     if p.is_file() and p.name != 'SHA256SUMS')
    assert sorted(listed) == on_disk, 'SHA256SUMS lists every file of the record'
    for rel, sha in listed.items():
        assert readable_file(d/rel), rel
        assert _sha256(d/rel) == sha, rel
    assert 'manifest.json' in listed
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261202-07' and m['phase'] == 'F3b1' and m['record'] == F3B1R
    assert m['of_record'] is True
    assert (m['fv2d_old_blob_sha256'], m['fv2d_new_blob_sha256']) == (FV2D_F3A_BLOB,
                                                                       FV2D_F3B1_BLOB)
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_F3B1_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_F3A_BLOB,
            'inputs-head/src/msrnoise/feedback_rz.py': FEEDBACK_RZ_F3B1_BLOB,
            'inputs-base/src/msrnoise/feedback_rz.py': FEEDBACK_RZ_F3B1_OLD_BLOB}
    for side in ('head', 'base'):
        want[f'inputs-{side}/src/msrnoise/modal.py'] = MODAL_F3A_BLOB
        want[f'inputs-{side}/src/msrnoise/composition.py'] = COMPOSITION_F3A_BLOB
        want[f'inputs-{side}/src/msrnoise/fv3d.py'] = FV3D_F3B1_BLOB
        want[f'inputs-{side}/src/msrnoise/noise_sim.py'] = NOISE_SIM_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/flowing.py'] = FLOWING_R4B21_BLOB
    for rel, sha in want.items():
        assert listed[rel] == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert listed[rel] == f3a_listed[rel], rel

    def inputs(files, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v for k, v in files.items() if k.startswith(pre)}
    head, base, old_head = inputs(listed, 'head'), inputs(listed, 'base'), \
        inputs(f3a_listed, 'head')
    assert set(head) == set(base)
    assert tuple(sorted(k for k in base if head[k] != base[k])) == F3B1_HEAD_VS_BASE
    assert tuple(sorted(set(base)-set(old_head))) == F3B1_BASE_NEW
    assert set(old_head) <= set(base)
    assert tuple(sorted(k for k in old_head if base[k] != old_head[k])) == F3B1_BASE_VS_F3A
    for leg in F3B1_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in listed for u in REBIND_UNITS), leg
    n_arr = 0
    drift_arr = 0
    drift = {}
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs f3a', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs f3a', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs f3a c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs f3a c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        if bad:
            drift[u] = bad
        n_arr += len(nat)
        drift_arr += len(bad)
    assert n_arr == 398
    old = json.loads((q/'a1-haswell-c01-vs-c2a-rebind2-owl-haswell.json').read_text())
    assert {u: sorted(k) for u, k in drift.items()} == \
        {e['unit']: sorted(e['differing']) for e in old['units'] if e['differing']}
    a1 = sorted(n for n in listed if n.startswith('a1-'))
    assert a1 == sorted(F3B1_A1), a1
    for name in a1:
        if F3B1_A1[name] is True:
            v = _a1_json(d, name, 60, n_arr, n_arr)
        else:
            v = _a1_json(d, name, 60, n_arr, n_arr-drift_arr)
            got = {e['unit']: sorted(e['differing']) for e in v['units'] if e['differing']}
            assert got == {u: sorted(k) for u, k in drift.items()}, name
        new, stored = Path(v['new']).parts, Path(v['stored']).parts
        assert F3B1R in new, name
        assert (F3AR in stored) is ('f3a-rebind' in name), name
    record_property('f3b1_rebind_c01_drift_units_vs_owl', len(drift))
    record_property('f3b1_rebind_c01_drift_arrays_vs_owl', drift_arr)


def _sums_listed(path):
    """{file: sha256} of a record's SHA256SUMS, each file listed once."""
    out = {}
    for line in (path/'SHA256SUMS').read_text().splitlines():
        if line.strip():
            sha, rel = line.split(None, 1)
            rel = rel.strip()
            rel = rel[2:] if rel.startswith('./') else rel
            assert rel not in out, rel
            out[rel] = sha
    return out


def _check_rf1222_rebind(rec, tb, sb, fv, record_property):
    """The TASK-20261222-01 re-binding record (the twelfth link) against the
    P7c records and the f3b1-rebind record; fv is the P7c records' fv2d.py
    blob. SHA256SUMS pinned (RF1222_SHA256SUMS), every line of it recomputed,
    and it lists every file of the record; the record it chains onto is
    f3b1-rebind at its own pin (F3B1_SHA256SUMS); manifest.json names the
    task, phase, record, link and blobs. Re-derived from the listed files:
    the head and base inputs hold the same files and differ in
    RF1222_HEAD_VS_BASE only (fv2d.py FV2D_F3B1_BLOB -> FV2D_RF1222_BLOB,
    fv3d.py FV3D_F3B1_BLOB -> FV3D_RF1222_BLOB); modal.py, composition.py,
    feedback_rz.py, noise_sim.py and flowing.py f3b1-rebind's head blobs on
    both sides; the base inputs are f3b1-rebind's head inputs, every file
    (the materials too); driver, unit list and comparator f3b1-rebind's;
    every leg bit for bit as f3b1-rebind's (owl native also p7c-r1's), the
    c01 head equal to its base, to f3b1-rebind's c01 head and to p7c-r1's
    workers, the c01 base equal to f3b1-rebind's c01 head; the c01 head's
    differences from the owl Haswell leg are f3b1-rebind's drift set, the
    same (unit, array) pairs, as many as drift-set.json and the manifest
    state; the stored comparison records agree with these counts."""
    d = sb/RF1222R
    q = tb/F3B1R
    assert _sha256(d/'SHA256SUMS') == RF1222_SHA256SUMS, 'rf1222-rebind SHA256SUMS sha256'
    assert readable_file(q/'SHA256SUMS'), 'f3b1-rebind (link 11) is absent'
    assert _sha256(q/'SHA256SUMS') == F3B1_SHA256SUMS, 'f3b1-rebind (link 11) SHA256SUMS sha256'
    listed, old_listed = _sums_listed(d), _sums_listed(q)
    on_disk = sorted(str(p.relative_to(d)) for p in d.rglob('*')
                     if p.is_file() and p.name != 'SHA256SUMS')
    assert sorted(listed) == on_disk, 'SHA256SUMS lists every file of the record'
    for rel, sha in listed.items():
        assert readable_file(d/rel), rel
        assert _sha256(d/rel) == sha, rel
    assert 'manifest.json' in listed
    m = json.loads((d/'manifest.json').read_text())
    assert m['task'] == 'TASK-20261222-01' and m['phase'] == 'P1' and m['record'] == RF1222R
    assert m['of_record'] is True
    assert m['chained_on'].startswith(f'{F3B1_DATE_REL.as_posix()}/{F3B1R} (link 11)')
    assert (m['fv2d_old_blob_sha256'], m['fv2d_new_blob_sha256']) == (FV2D_F3B1_BLOB,
                                                                       FV2D_RF1222_BLOB)
    assert (m['fv3d_old_blob_sha256'], m['fv3d_new_blob_sha256']) == (FV3D_F3B1_BLOB,
                                                                       FV3D_RF1222_BLOB)
    assert m['p7c_records_fv2d_blob_sha256'] == fv
    want = {'inputs-head/src/msrnoise/fv2d.py': FV2D_RF1222_BLOB,
            'inputs-base/src/msrnoise/fv2d.py': FV2D_F3B1_BLOB,
            'inputs-head/src/msrnoise/fv3d.py': FV3D_RF1222_BLOB,
            'inputs-base/src/msrnoise/fv3d.py': FV3D_F3B1_BLOB}
    for side in ('head', 'base'):
        want[f'inputs-{side}/src/msrnoise/modal.py'] = MODAL_F3A_BLOB
        want[f'inputs-{side}/src/msrnoise/composition.py'] = COMPOSITION_F3A_BLOB
        want[f'inputs-{side}/src/msrnoise/feedback_rz.py'] = FEEDBACK_RZ_F3B1_BLOB
        want[f'inputs-{side}/src/msrnoise/noise_sim.py'] = NOISE_SIM_F10_BLOB
        want[f'inputs-{side}/src/msrnoise/flowing.py'] = FLOWING_R4B21_BLOB
    for rel, sha in want.items():
        assert listed[rel] == sha, rel
    for rel in ('drivers/p7c_gates.py', 'drivers/units.txt', 'drivers/compare_a1.py'):
        assert listed[rel] == old_listed[rel], rel

    def inputs(files, side):
        pre = f'inputs-{side}/'
        return {k[len(pre):]: v for k, v in files.items() if k.startswith(pre)}
    head, base, old_head = inputs(listed, 'head'), inputs(listed, 'base'), \
        inputs(old_listed, 'head')
    assert set(head) == set(base)
    assert tuple(sorted(k for k in base if head[k] != base[k])) == RF1222_HEAD_VS_BASE
    assert base == old_head, 'the base inputs are the head inputs of f3b1-rebind'
    for leg in RF1222_LEGS:
        names = sorted(p.stem for p in (d/leg).glob('*.npz'))
        assert names == sorted(REBIND_UNITS), leg
        assert all(f'{leg}/{u}.npz' in listed for u in REBIND_UNITS), leg
    n_arr = 0
    drift = set()
    for u in REBIND_UNITS:
        nat = _npz(d/'native'/f'{u}.npz')
        assert _diff_keys(nat, _npz(q/'native'/f'{u}.npz')) == [], ('native vs f3b1', u)
        assert _diff_keys(nat, _npz(rec/R1_DIR['native']/f'{u}.npz')) == [], ('native', u)
        owl_hw = _npz(d/'haswell'/f'{u}.npz')
        assert _diff_keys(owl_hw, _npz(q/'haswell'/f'{u}.npz')) == [], \
            ('owl haswell vs f3b1', u)
        head_u = _npz(d/'haswell-c01'/'head'/f'{u}.npz')
        base_u = _npz(d/'haswell-c01'/'base'/f'{u}.npz')
        old_c01 = _npz(q/'haswell-c01'/'head'/f'{u}.npz')
        assert _diff_keys(head_u, base_u) == [], ('head vs base', u)
        assert _diff_keys(head_u, old_c01) == [], ('c01 vs f3b1 c01', u)
        assert _diff_keys(base_u, old_c01) == [], ('c01 base vs f3b1 c01', u)
        workers = _npz(rec/R1_DIR['haswell']/f'{u}.npz')
        assert _diff_keys(head_u, workers) == [], ('c01 vs p7c-r1 workers', u)
        bad = _diff_keys(head_u, owl_hw)
        assert bad == _diff_keys(owl_hw, workers), ('drift set', u)
        drift |= {(u, k) for k in bad}
        n_arr += len(nat)
    assert n_arr == 398
    old = json.loads((q/'a1-haswell-c01-vs-f3a-rebind-owl-haswell.json').read_text())
    assert drift == {(e['unit'], k) for e in old['units'] for k in e['differing']}, 'drift pairs'
    assert len(drift) == 41
    assert json.loads((d/'drift-set.json').read_text()) == {
        'pairs': len(drift), 'pairs_f3b1_rebind': len(drift), 'same_set': True}
    a1 = sorted(n for n in listed if n.startswith('a1-'))
    assert a1 == sorted(RF1222_A1), a1
    stated = {c['comparison']: (c['arrays'], c['bitwise_equal'])
              for c in (m['A1']['native'], m['A1']['haswell_owl'],
                        *(c for c in m['A1']['haswell_c01'].values()
                          if isinstance(c, dict) and 'comparison' in c))}
    assert sorted(stated) == a1
    for name in a1:
        n_eq = n_arr if RF1222_A1[name] is True else n_arr-len(drift)
        v = _a1_json(d, name, 60, n_arr, n_eq)
        assert {(e['unit'], k) for e in v['units'] for k in e['differing']} == \
            (set() if RF1222_A1[name] is True else drift), name
        assert stated[name] == (n_arr, n_eq), name
        new, stored = Path(v['new']).parts, Path(v['stored']).parts
        assert RF1222R in new, name
        assert (F3B1R in stored) is ('f3b1-rebind' in name), name
    record_property('rf1222_rebind_c01_drift_units_vs_owl', len({u for u, _ in drift}))
    record_property('rf1222_rebind_c01_drift_arrays_vs_owl', len(drift))


# --- REV-4657d69-01: the binding's dispatch and messages (no records needed) ---

_FAKE_FV, _FAKE_MO = 'a'*64, 'b'*64


def _stub_chain(monkeypatch, found=True):
    """Replace the record locators (each returns a sentinel, or None when
    not found) and the record checks (each logs its call)."""
    calls = []
    for name in ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
                 '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records',
                 '_c2a_records', '_f3a_records', '_f3b1_records', '_rf1222_records'):
        monkeypatch.setitem(globals(), name,
                            (lambda n: (lambda rec: (n if found else None)))(name))
    for name in ('_check_p8api_rebind', '_check_ocr1_rebind', '_check_r4b1_rebind',
                 '_check_r4b1b_rebind', '_check_r4b20_rebind', '_check_r4b21_rebind',
                 '_check_f10_rebind', '_check_f2_rebind', '_check_c2a_rebind',
                 '_check_f3a_rebind', '_check_f3b1_rebind', '_check_rf1222_rebind'):
        monkeypatch.setitem(globals(), name,
                            (lambda n: (lambda *a: calls.append((n, a))))(name))
    return calls


@pytest.mark.parametrize('tree_mo', ['OCR1', 'bad5d50'])
def test_binding_message_names_fv2d_when_modal_bound(tree_mo):
    """REV-4657d69-01: an unbound fv2d.py beside a bound modal.py (the OCR1
    blob or the records' own) fails with a message naming fv2d.py."""
    mo = MODAL_OCR1_BLOB if tree_mo == 'OCR1' else _FAKE_MO
    with pytest.raises(AssertionError) as e:
        _bind_tree(None, _FAKE_FV, _FAKE_MO, 'c'*64, mo, lambda *a: None)
    msg = str(e.value)
    assert msg.startswith('fv2d.py (blob cccccccc)') and 're-bind the records' in msg
    assert 'modal.py is' not in msg and 'modal.py (blob' not in msg


def test_binding_message_names_modal_when_modal_unbound():
    """An unbound modal.py fails with a message naming modal.py."""
    with pytest.raises(AssertionError) as e:
        _bind_tree(None, _FAKE_FV, _FAKE_MO, FV2D_R4B1B_BLOB, 'd'*64, lambda *a: None)
    assert str(e.value).startswith('modal.py (blob dddddddd) is neither blob')


@pytest.mark.parametrize('blob', ['RF1222', 'F3B1', 'F3A', 'C2A', 'F2', 'F10', 'R4B21',
                                  'R4B20', 'R4B1B', 'R4B1'])
def test_binding_new_blob_skips_without_its_record(monkeypatch, blob):
    """The R4b1, R4b2-0 and R4b2-1 blobs are never accepted without their
    records: with every locator finding nothing the binding skips naming the
    blob's own record, and no check runs."""
    calls = _stub_chain(monkeypatch, found=False)
    tree_fv = {'RF1222': FV2D_RF1222_BLOB, 'F3B1': FV2D_F3B1_BLOB,
               'F3A': FV2D_F3A_BLOB, 'C2A': FV2D_C2A_BLOB,
               'F2': FV2D_F2_BLOB,
               'F10': FV2D_F10_BLOB,
               'R4B21': FV2D_R4B21_BLOB,
               'R4B20': FV2D_R4B20_BLOB, 'R4B1B': FV2D_R4B1B_BLOB,
               'R4B1': FV2D_R4B1_BLOB}[blob]
    tree_mo = (MODAL_F3A_BLOB if blob in ('F3A', 'F3B1', 'RF1222') else
               MODAL_F10_BLOB if blob in ('F10', 'F2', 'C2A') else MODAL_OCR1_BLOB)
    with pytest.raises(pytest.skip.Exception) as e:
        _bind_tree(None, _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, lambda *a: None)
    assert calls == []
    msg = str(e.value)
    assert ('2026-12-23/rf1222-rebind)' in msg) is (blob == 'RF1222')
    assert ('2026-12-22/f3b1-rebind)' in msg) is (blob == 'F3B1')
    assert ('2026-12-17/f3a-rebind)' in msg) is (blob == 'F3A')
    assert ('2026-12-16/c2a-rebind2)' in msg) is (blob == 'C2A')
    assert ('2026-12-15/f2-rebind)' in msg) is (blob == 'F2')
    assert ('2026-12-11/f1-0-rebind' in msg) is (blob == 'F10')
    assert ('2026-12-09/r4b2-1-rebind' in msg) is (blob == 'R4B21')
    assert ('2026-12-09/r4b2-0-rebind' in msg) is (blob == 'R4B20')
    assert ('2026-12-08/r4b1-rebind-2' in msg) is (blob == 'R4B1B')
    assert ('2026-12-08/r4b1-rebind)' in msg) is (blob == 'R4B1')


def test_binding_new_blob_runs_the_whole_chain(monkeypatch):
    """The c6e5c77b blob runs the four checks in chain order on the located
    records; the f20adcd7 blob runs the first three only."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B1B_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B1_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert [c[0] for c in calls] == ['_check_p8api_rebind', '_check_ocr1_rebind',
                                     '_check_r4b1_rebind']


def test_binding_r4b20_blob_runs_the_whole_chain(monkeypatch):
    """The R4b2-0 blob 6dc30f5c runs the five checks in chain order on the
    located records, the last one on the r4b1-rebind-2 and r4b2-0-rebind
    directories."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B20_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B1B_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert '_check_r4b20_rebind' not in [c[0] for c in calls]



def test_binding_r4b21_blob_runs_the_whole_chain(monkeypatch):
    """The R4b2-1 blob c0965e09 runs the six checks in chain order on the
    located records, the last one on the r4b2-0-rebind and r4b2-1-rebind
    directories; the R4b2-0 blob does not run the sixth."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B21_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP')),
        ('_check_r4b21_rebind', ('REC', '_r4b20_records', '_r4b21_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B20_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert '_check_r4b21_rebind' not in [c[0] for c in calls]


def test_binding_f10_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261202-07 F1-0: the pair (fv2d 1f5b598a, modal 6352e31e)
    runs the seven checks in chain order on the located records, the last
    one on the r4b2-1-rebind and f1-0-rebind directories; the R4b2-1 pair
    does not run the seventh."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F10_BLOB, MODAL_F10_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP')),
        ('_check_r4b21_rebind', ('REC', '_r4b20_records', '_r4b21_records', _FAKE_FV, 'RP')),
        ('_check_f10_rebind', ('REC', '_r4b21_records', '_f10_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_R4B21_BLOB, MODAL_OCR1_BLOB, 'RP')
    assert '_check_f10_rebind' not in [c[0] for c in calls]


@pytest.mark.parametrize('tree_fv, tree_mo', [
    pytest.param(FV2D_F10_BLOB, MODAL_OCR1_BLOB, id='f10-fv2d-old-modal'),
    pytest.param(FV2D_R4B21_BLOB, MODAL_F10_BLOB, id='r4b21-fv2d-f10-modal'),
    pytest.param('c'*64, MODAL_F10_BLOB, id='unknown-fv2d-f10-modal'),
])
def test_binding_f10_half_pairs_name_fv2d(monkeypatch, tree_fv, tree_mo):
    """Only the F1-0 pair is bound by f1-0-rebind: fv2d 1f5b598a beside the
    old modal.py (master before F1-0), or another fv2d.py beside the F1-0
    modal.py, fails naming fv2d.py and the tree's modal blob; no check runs."""
    calls = _stub_chain(monkeypatch)
    with pytest.raises(AssertionError) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    assert calls == []
    msg = str(e.value)
    assert msg.startswith(f'fv2d.py (blob {tree_fv[:8]}) is not bound with modal.py '
                          f'{tree_mo[:8]}')


def test_binding_f2_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261202-07 F2: the pair (fv2d 69df1ab2, modal 6352e31e) runs
    the eight checks in chain order on the located records, the last one on
    the f1-0-rebind and f2-rebind directories; the F1-0 pair does not run
    the eighth."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F2_BLOB, MODAL_F10_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP')),
        ('_check_r4b21_rebind', ('REC', '_r4b20_records', '_r4b21_records', _FAKE_FV, 'RP')),
        ('_check_f10_rebind', ('REC', '_r4b21_records', '_f10_records', _FAKE_FV, 'RP')),
        ('_check_f2_rebind', ('REC', '_f10_records', '_f2_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F10_BLOB, MODAL_F10_BLOB, 'RP')
    assert '_check_f2_rebind' not in [c[0] for c in calls]
    assert [c[0] for c in calls][-1] == '_check_f10_rebind'


@pytest.mark.parametrize('tree_fv, tree_mo', [
    pytest.param(FV2D_F2_BLOB, MODAL_OCR1_BLOB, id='f2-fv2d-old-modal'),
    pytest.param(FV2D_F2_BLOB, 'e'*64, id='f2-fv2d-unknown-modal'),
])
def test_binding_f2_half_pairs(monkeypatch, tree_fv, tree_mo):
    """Only the F2 pair is bound by f2-rebind: fv2d 69df1ab2 beside the
    OCR1 modal.py fails naming fv2d.py and that modal blob; beside an
    unknown modal.py it fails naming modal.py; no check runs."""
    calls = _stub_chain(monkeypatch)
    with pytest.raises(AssertionError) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    assert calls == []
    msg = str(e.value)
    if tree_mo == MODAL_OCR1_BLOB:
        assert msg.startswith(f'fv2d.py (blob {tree_fv[:8]}) is not bound with modal.py '
                              f'{tree_mo[:8]}')
    else:
        assert msg.startswith('modal.py (blob eeeeeeee) is neither blob')



def test_binding_c2a_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261202-07 C2a: the pair (fv2d f3984ab4, modal 6352e31e) runs
    the nine checks in chain order on the located records, the last one on
    the f2-rebind and c2a-rebind2 directories; the F2 pair does not run the
    ninth."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_C2A_BLOB, MODAL_F10_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP')),
        ('_check_r4b21_rebind', ('REC', '_r4b20_records', '_r4b21_records', _FAKE_FV, 'RP')),
        ('_check_f10_rebind', ('REC', '_r4b21_records', '_f10_records', _FAKE_FV, 'RP')),
        ('_check_f2_rebind', ('REC', '_f10_records', '_f2_records', _FAKE_FV, 'RP')),
        ('_check_c2a_rebind', ('REC', '_f2_records', '_c2a_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F2_BLOB, MODAL_F10_BLOB, 'RP')
    assert '_check_c2a_rebind' not in [c[0] for c in calls]
    assert [c[0] for c in calls][-1] == '_check_f2_rebind'


@pytest.mark.parametrize('tree_fv, tree_mo', [
    pytest.param(FV2D_C2A_BLOB, MODAL_OCR1_BLOB, id='c2a-fv2d-old-modal'),
    pytest.param(FV2D_C2A_BLOB, 'e'*64, id='c2a-fv2d-unknown-modal'),
])
def test_binding_c2a_half_pairs(monkeypatch, tree_fv, tree_mo):
    """Only the C2a pair is bound by c2a-rebind2: fv2d f3984ab4 beside the
    OCR1 modal.py fails naming fv2d.py and that modal blob; beside an
    unknown modal.py it fails naming modal.py; no check runs."""
    calls = _stub_chain(monkeypatch)
    with pytest.raises(AssertionError) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    assert calls == []
    msg = str(e.value)
    if tree_mo == MODAL_OCR1_BLOB:
        assert msg.startswith(f'fv2d.py (blob {tree_fv[:8]}) is not bound with modal.py '
                              f'{tree_mo[:8]}')
    else:
        assert msg.startswith('modal.py (blob eeeeeeee) is neither blob')


def test_binding_f3a_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261202-07 F3a: the pair (fv2d 8e340d3e, modal 3978b86a) runs
    the ten checks in chain order on the located records, the last one on
    the c2a-rebind2 and f3a-rebind directories; the C2a pair does not run
    the tenth."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F3A_BLOB, MODAL_F3A_BLOB, 'RP')
    assert calls == [
        ('_check_p8api_rebind', ('REC', '_rebind_records', _FAKE_FV, _FAKE_MO,
                                 FV2D_REBOUND_BLOB, 'RP')),
        ('_check_ocr1_rebind', ('REC', '_rebind_records', '_ocr1_records', 'RP')),
        ('_check_r4b1_rebind', ('REC', '_ocr1_records', '_r4b1_records', 'RP')),
        ('_check_r4b1b_rebind', ('REC', '_r4b1_records', '_r4b1b_records', _FAKE_FV, 'RP')),
        ('_check_r4b20_rebind', ('REC', '_r4b1b_records', '_r4b20_records', _FAKE_FV, 'RP')),
        ('_check_r4b21_rebind', ('REC', '_r4b20_records', '_r4b21_records', _FAKE_FV, 'RP')),
        ('_check_f10_rebind', ('REC', '_r4b21_records', '_f10_records', _FAKE_FV, 'RP')),
        ('_check_f2_rebind', ('REC', '_f10_records', '_f2_records', _FAKE_FV, 'RP')),
        ('_check_c2a_rebind', ('REC', '_f2_records', '_c2a_records', _FAKE_FV, 'RP')),
        ('_check_f3a_rebind', ('REC', '_c2a_records', '_f3a_records', _FAKE_FV, 'RP'))]
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_C2A_BLOB, MODAL_F10_BLOB, 'RP')
    assert '_check_f3a_rebind' not in [c[0] for c in calls]
    assert [c[0] for c in calls][-1] == '_check_c2a_rebind'


def test_binding_f3b1_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261202-07 F3b1: the pair (fv2d afa87671, modal 3978b86a) runs
    the ten checks of the F3a pair in the same order, then the eleventh on
    the f3a-rebind and f3b1-rebind directories; the F3a pair does not run
    the eleventh."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F3A_BLOB, MODAL_F3A_BLOB, 'RP')
    ten = list(calls)
    assert len(ten) == 10 and ten[-1][0] == '_check_f3a_rebind'
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F3B1_BLOB, MODAL_F3A_BLOB, 'RP')
    assert calls == ten+[('_check_f3b1_rebind',
                          ('REC', '_f3a_records', '_f3b1_records', _FAKE_FV, 'RP'))]


def test_binding_rf1222_pair_runs_the_whole_chain(monkeypatch):
    """TASK-20261222-01: the pair (fv2d f8187835, modal 3978b86a) runs the
    eleven checks of the F3b1 pair in the same order, then the twelfth on
    the f3b1-rebind and rf1222-rebind directories; the F3b1 pair does not
    run the twelfth."""
    calls = _stub_chain(monkeypatch)
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_F3B1_BLOB, MODAL_F3A_BLOB, 'RP')
    eleven = list(calls)
    assert len(eleven) == 11 and eleven[-1][0] == '_check_f3b1_rebind'
    calls.clear()
    _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_RF1222_BLOB, MODAL_F3A_BLOB, 'RP')
    assert calls == eleven+[('_check_rf1222_rebind',
                             ('REC', '_f3b1_records', '_rf1222_records', _FAKE_FV, 'RP'))]


@pytest.mark.parametrize('tree_fv, tree_mo, names', [
    pytest.param(FV2D_RF1222_BLOB, MODAL_F10_BLOB, 'fv2d', id='rf1222-fv2d-c2a-modal'),
    pytest.param(FV2D_RF1222_BLOB, 'e'*64, 'modal', id='rf1222-fv2d-unknown-modal'),
    pytest.param(FV2D_F3B1_BLOB, MODAL_F10_BLOB, 'fv2d', id='f3b1-fv2d-c2a-modal'),
    pytest.param(FV2D_F3B1_BLOB, 'e'*64, 'modal', id='f3b1-fv2d-unknown-modal'),
    pytest.param(FV2D_F3A_BLOB, MODAL_F10_BLOB, 'fv2d', id='f3a-fv2d-c2a-modal'),
    pytest.param(FV2D_C2A_BLOB, MODAL_F3A_BLOB, 'fv2d', id='c2a-fv2d-f3a-modal'),
    pytest.param(FV2D_F3A_BLOB, MODAL_OCR1_BLOB, 'fv2d', id='f3a-fv2d-old-modal'),
    pytest.param('c'*64, MODAL_F3A_BLOB, 'fv2d', id='unknown-fv2d-f3a-modal'),
    pytest.param(FV2D_F3A_BLOB, 'e'*64, 'modal', id='f3a-fv2d-unknown-modal'),
])
def test_binding_f3a_half_pairs(monkeypatch, tree_fv, tree_mo, names):
    """Only the F3a pair is bound by f3a-rebind: fv2d 8e340d3e beside the
    C2a (or OCR1) modal.py, the C2a fv2d.py or an unknown one beside the
    F3a modal.py, fail naming fv2d.py and the tree's modal blob; beside an
    unknown modal.py it fails naming modal.py; no check runs."""
    calls = _stub_chain(monkeypatch)
    with pytest.raises(AssertionError) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    assert calls == []
    msg = str(e.value)
    if names == 'fv2d':
        assert msg.startswith(f'fv2d.py (blob {tree_fv[:8]}) is not bound with modal.py '
                              f'{tree_mo[:8]}')
    else:
        assert msg.startswith('modal.py (blob eeeeeeee) is neither blob')


def test_f3a_rebind_constants():
    """The tenth link's constants: the F3a blobs are distinct from every
    earlier blob (fv2d.py, modal.py); the head adds only fv3d.py and differs
    from the base in fv2d.py, modal.py and composition.py; the base adds
    only branching_fv.py; the legs are c2a-rebind2's; every stored
    comparison is mapped."""
    earlier = {FV2D_C2A_BLOB, FV2D_C2A_SUPERSEDED_BLOB, FV2D_F2_BLOB, FV2D_F10_BLOB,
               FV2D_R4B21_BLOB, FV2D_R4B20_BLOB, FV2D_R4B1B_BLOB, FV2D_R4B1_BLOB,
               FV2D_OCR1_BLOB, FV2D_REBOUND_BLOB}
    assert FV2D_F3A_BLOB not in earlier and len(FV2D_F3A_BLOB) == 64
    assert MODAL_F3A_BLOB not in (MODAL_F10_BLOB, MODAL_OCR1_BLOB)
    assert F3A_HEAD_NEW == ('src/msrnoise/fv3d.py',)
    assert set(F3A_HEAD_VS_BASE) == {'src/msrnoise/fv2d.py', 'src/msrnoise/modal.py',
                                     'src/msrnoise/composition.py'}
    assert F3A_BASE_NEW == ('src/msrnoise/branching_fv.py',)
    assert 'src/msrnoise/fv2d.py' not in F3A_BASE_VS_C2A
    assert 'src/msrnoise/modal.py' not in F3A_BASE_VS_C2A
    assert F3A_LEGS == C2A_LEGS and len(F3A_SHA256SUMS) == 64 and F3AR == 'f3a-rebind'
    assert sum(v == 'drift' for v in F3A_A1.values()) == 1


def test_f3b1_rebind_constants():
    """The eleventh link's constants: the F3b1 blobs are distinct from every
    earlier one; the head differs from the base in fv2d.py and
    feedback_rz.py only; the legs are f3a-rebind's; every stored comparison
    is mapped; the record's SHA256SUMS is pinned."""
    earlier = {FV2D_F3A_BLOB, FV2D_C2A_BLOB, FV2D_C2A_SUPERSEDED_BLOB, FV2D_F2_BLOB,
               FV2D_F10_BLOB, FV2D_R4B21_BLOB, FV2D_R4B20_BLOB, FV2D_R4B1B_BLOB,
               FV2D_R4B1_BLOB, FV2D_OCR1_BLOB, FV2D_REBOUND_BLOB}
    assert FV2D_F3B1_BLOB not in earlier and len(FV2D_F3B1_BLOB) == 64
    assert len({FEEDBACK_RZ_F3B1_BLOB, FEEDBACK_RZ_F3B1_OLD_BLOB}) == 2
    assert FV3D_F3B1_BLOB != FV3D_F3A_BLOB
    assert set(F3B1_HEAD_VS_BASE) == {'src/msrnoise/fv2d.py', 'src/msrnoise/feedback_rz.py'}
    assert not set(F3B1_HEAD_VS_BASE) & set(F3B1_BASE_VS_F3A)
    assert F3B1_LEGS == F3A_LEGS and F3B1R == 'f3b1-rebind'
    assert sum(v == 'drift' for v in F3B1_A1.values()) == 1
    assert F3B1_SHA256SUMS is not None and len(F3B1_SHA256SUMS) == 64


def test_rf1222_rebind_constants():
    """The twelfth link's constants: the fv2d.py blob is distinct from every
    earlier one and fv3d.py's from the two before it; the head differs from
    the base in the five files TASK-20261222-01 changed; the legs are
    f3b1-rebind's; every stored comparison is mapped; the SHA256SUMS pin is
    not an earlier record's."""
    earlier = {FV2D_F3B1_BLOB, FV2D_F3A_BLOB, FV2D_C2A_BLOB, FV2D_C2A_SUPERSEDED_BLOB,
               FV2D_F2_BLOB, FV2D_F10_BLOB, FV2D_R4B21_BLOB, FV2D_R4B20_BLOB, FV2D_R4B1B_BLOB,
               FV2D_R4B1_BLOB, FV2D_OCR1_BLOB, FV2D_REBOUND_BLOB}
    assert FV2D_RF1222_BLOB not in earlier and len(FV2D_RF1222_BLOB) == 64
    assert len({FV3D_RF1222_BLOB, FV3D_F3B1_BLOB, FV3D_F3A_BLOB}) == 3
    assert RF1222_HEAD_VS_BASE == tuple(
        f'src/msrnoise/{n}.py' for n in ('counting_fv', 'critical', 'fv2d', 'fv3d', 'spectra'))
    assert RF1222_LEGS == F3B1_LEGS and RF1222R == 'rf1222-rebind'
    assert len(RF1222_A1) == 6 and sum(v == 'drift' for v in RF1222_A1.values()) == 1
    assert len(RF1222_SHA256SUMS) == 64
    assert RF1222_SHA256SUMS not in (F3B1_SHA256SUMS, F3A_SHA256SUMS, C2A_SHA256SUMS)


def test_c2a_rebind_constants():
    """The ninth link's constants: the C2a blob is the tree's fv2d.py at the
    fix commit 05f8f039 (checked by the binding test against the
    tree), distinct from every earlier blob; the base adds only
    feedback_rz.py; every listed comparison record is mapped."""
    earlier = {FV2D_F2_BLOB, FV2D_F10_BLOB, FV2D_R4B21_BLOB, FV2D_R4B20_BLOB,
               FV2D_R4B1B_BLOB, FV2D_R4B1_BLOB, FV2D_OCR1_BLOB, FV2D_REBOUND_BLOB}
    assert FV2D_C2A_BLOB not in earlier and len(FV2D_C2A_BLOB) == 64
    assert C2A_BASE_NEW == ('src/msrnoise/feedback_rz.py',) and C2A_BASE_VS_F2 == ()
    assert C2A_LEGS == F2_LEGS
    assert len(C2A_SHA256SUMS) == 64
    assert C2AR == 'c2a-rebind2' and FV2D_C2A_SUPERSEDED_BLOB != FV2D_C2A_BLOB
    assert FV2D_C2A_SUPERSEDED_BLOB not in earlier


def test_binding_superseded_c2a_blob_unbound(monkeypatch):
    """REV-41d7aad-01 re-binding: the fv2d.py blob of the superseded link-9
    record c2a-rebind (dde1e86e) is no longer bound beside the C2a modal.py;
    it fails naming fv2d.py, and no check runs."""
    calls = _stub_chain(monkeypatch)
    with pytest.raises(AssertionError) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, FV2D_C2A_SUPERSEDED_BLOB, MODAL_F10_BLOB, 'RP')
    assert calls == []
    assert str(e.value).startswith('fv2d.py (blob dde1e86e) is not bound with modal.py '
                                   f'{MODAL_F10_BLOB[:8]}')


def test_binding_r4b21_blob_unbound_with_another_modal():
    """The R4b2-1 fv2d.py blob beside an unbound modal.py fails naming
    modal.py."""
    with pytest.raises(AssertionError) as e:
        _bind_tree(None, _FAKE_FV, _FAKE_MO, FV2D_R4B21_BLOB, 'd'*64, lambda *a: None)
    assert str(e.value).startswith('modal.py (blob dddddddd) is neither blob')

def test_binding_r4b20_blob_unbound_with_another_modal():
    """The R4b2-0 fv2d.py blob beside an unbound modal.py fails naming
    modal.py (no record is accepted for another pair)."""
    with pytest.raises(AssertionError) as e:
        _bind_tree(None, _FAKE_FV, _FAKE_MO, FV2D_R4B20_BLOB, 'd'*64, lambda *a: None)
    assert str(e.value).startswith('modal.py (blob dddddddd) is neither blob')


# --- REV-4657d69-01: the r4b1-rebind-2 check refuses tampered copies (records) ---

def _r4b1b_mirror(tmp_path):
    """A copy of the 2026-12-08 directory made of symlinks: r4b1-rebind links
    to the record, r4b1-rebind-2 is a directory of per-file links."""
    real = None
    if (p := _p7c_records()) is not None:
        real = _r4b1b_records(p)
    if real is None:
        pytest.skip('P7c records or the R4b1 re-binding records absent (untracked)')
    mir = tmp_path/'2026-12-08'
    mir.mkdir()
    (mir/R4B1).symlink_to(real/R4B1, target_is_directory=True)
    m = json.loads((real/R4B1B/'manifest.json').read_text())
    for rel in list(m['files'])+['manifest.json']:
        dst = mir/R4B1B/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/R4B1B/rel)
    return real, mir, m


def _rewrite_manifest(monkeypatch, mir, m):
    """Write the manifest m into the mirror and pin its sha256."""
    path = mir/R4B1B/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'R4B1B_MANIFEST', _sha256(path))


def test_r4b1b_check_passes_on_the_mirror(tmp_path):
    """Control: the untampered mirror passes."""
    real, mir, _ = _r4b1b_mirror(tmp_path)
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)


def test_r4b1b_check_refuses_another_manifest(tmp_path):
    """A manifest with the same content but other bytes is refused (pin)."""
    real, mir, _ = _r4b1b_mirror(tmp_path)
    path = mir/R4B1B/'manifest.json'
    raw = path.read_bytes()
    path.unlink()
    path.write_bytes(raw+b'\n')
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    with pytest.raises(AssertionError, match='manifest sha256'):
        _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg', R4B1B_LEGS)
def test_r4b1b_check_refuses_one_differing_array(tmp_path, monkeypatch, leg):
    """One element of one array of one unit moved by one ulp in one leg, with
    the manifest re-hashed and re-pinned: the bitwise check refuses it."""
    real, mir, m = _r4b1b_mirror(tmp_path)
    u = 'g2-2g-open'
    rel = f'{leg}/{u}.npz'
    arrs = _npz(real/R4B1B/rel)
    key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    (mir/R4B1B/rel).unlink()
    with open(mir/R4B1B/rel, 'wb') as f:
        np.savez(f, **arrs)
    m['files'][rel]['sha256'] = _sha256(mir/R4B1B/rel)
    _rewrite_manifest(monkeypatch, mir, m)
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    with pytest.raises(AssertionError) as e:
        _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)
    assert u in str(e.value)


@pytest.mark.parametrize('pid, tree_fv, n', [
    pytest.param('F2', FV2D_F2_BLOB, 8, id='F2'),
    pytest.param('F10', FV2D_F10_BLOB, 7, id='F10'),
    pytest.param('R4B21', FV2D_R4B21_BLOB, 6, id='R4B21'),
    pytest.param('R4B20', FV2D_R4B20_BLOB, 5, id='R4B20'),
    pytest.param('R4B1B', FV2D_R4B1B_BLOB, 4, id='R4B1B'),
    pytest.param('R4B1', FV2D_R4B1_BLOB, 3, id='R4B1'),
    pytest.param('OCR1', FV2D_OCR1_BLOB, 2, id='OCR1'),
])
def test_h4_t1_found_records_never_skip(monkeypatch, pid, tree_fv, n):
    """Every re-bound pair whose records are found runs its chain: a skip
    with every record found is a failure naming the pair, and the first
    eight, seven, six, five, four, three, two checks run in chain order."""
    chain = ('_check_p8api_rebind', '_check_ocr1_rebind',
             '_check_r4b1_rebind', '_check_r4b1b_rebind',
             '_check_r4b20_rebind', '_check_r4b21_rebind', '_check_f10_rebind',
             '_check_f2_rebind')
    calls = _stub_chain(monkeypatch)
    tree_mo = MODAL_F10_BLOB if pid in ('F10', 'F2') else MODAL_OCR1_BLOB
    try:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    except pytest.skip.Exception as e:
        pytest.fail(f'the {pid} pair skipped with every record found: {e}')
    assert [c[0] for c in calls] == list(chain[:n])


_H4_T2 = [
    ('R4B1B', FV2D_R4B1B_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records')),
    ('R4B20', FV2D_R4B20_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records')),
    ('R4B21', FV2D_R4B21_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records')),
    ('F10', FV2D_F10_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records')),
    ('F2', FV2D_F2_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records')),
    ('C2A', FV2D_C2A_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records', '_c2a_records')),
    ('F3A', FV2D_F3A_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records', '_c2a_records',
      '_f3a_records')),
    ('F3B1', FV2D_F3B1_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records', '_c2a_records',
      '_f3a_records', '_f3b1_records')),
    ('RF1222', FV2D_RF1222_BLOB,
     ('_rebind_records', '_ocr1_records', '_r4b1_records', '_r4b1b_records',
      '_r4b20_records', '_r4b21_records', '_f10_records', '_f2_records', '_c2a_records',
      '_f3a_records', '_f3b1_records', '_rf1222_records')),
]


@pytest.mark.parametrize('pair, tree_fv, missing', [
    pytest.param(pair, fv, loc, id=f'{pair}-{loc}')
    for pair, fv, locs in _H4_T2 for loc in locs])
def test_h4_t2_one_record_missing_skips(monkeypatch, pair, tree_fv, missing):
    """One locator of a pair returns None while the others find their
    record: the binding skips naming that pair's record and no check runs."""
    msg = {'R4B1B': '2026-12-08/r4b1-rebind-2',
           'R4B20': '2026-12-09/r4b2-0-rebind',
           'R4B21': '2026-12-09/r4b2-1-rebind',
           'F10': '2026-12-11/f1-0-rebind',
           'F2': '2026-12-15/f2-rebind',
           'C2A': '2026-12-16/c2a-rebind2',
           'F3A': '2026-12-17/f3a-rebind',
           'F3B1': '2026-12-22/f3b1-rebind',
           'RF1222': '2026-12-23/rf1222-rebind'}[pair]
    calls = []
    for name in ('_rebind_records', '_ocr1_records', '_r4b1_records',
                 '_r4b1b_records', '_r4b20_records', '_r4b21_records', '_f10_records',
                 '_f2_records', '_c2a_records', '_f3a_records', '_f3b1_records',
                 '_rf1222_records'):
        monkeypatch.setitem(
            globals(), name,
            (lambda n: (lambda rec: None if n == missing else 'REC'))(name))
    for name in ('_check_p8api_rebind', '_check_ocr1_rebind',
                 '_check_r4b1_rebind', '_check_r4b1b_rebind',
                 '_check_r4b20_rebind', '_check_r4b21_rebind', '_check_f10_rebind',
                 '_check_f2_rebind', '_check_c2a_rebind', '_check_f3a_rebind',
                 '_check_f3b1_rebind', '_check_rf1222_rebind'):
        monkeypatch.setitem(
            globals(), name,
            (lambda n: (lambda *a: calls.append((n, a))))(name))
    tree_mo = (MODAL_F3A_BLOB if pair in ('F3A', 'F3B1', 'RF1222') else
               MODAL_F10_BLOB if pair in ('F10', 'F2', 'C2A') else MODAL_OCR1_BLOB)
    with pytest.raises(pytest.skip.Exception) as e:
        _bind_tree('REC', _FAKE_FV, _FAKE_MO, tree_fv, tree_mo, 'RP')
    assert calls == []
    assert msg in str(e.value)


def test_h4_t3_present_records_bind_without_skip(rec, record_property):
    """With every record of the chain readable (twelve since TASK-20261222-01), the
    tree's pair binds through _bind_tree without a skip; a skip is a failure
    naming its record."""
    locs = (_rebind_records, _ocr1_records, _r4b1_records, _r4b1b_records,
            _r4b20_records, _r4b21_records, _f10_records, _f2_records, _c2a_records,
            _f3a_records, _f3b1_records, _rf1222_records)
    if any(f(rec) is None for f in locs):
        pytest.skip('records absent')
    m = json.loads((rec/'p7c-r1'/'manifest.json').read_text())
    tree_fv = _sha256(REPO/'src'/'msrnoise'/'fv2d.py')
    tree_mo = _sha256(REPO/'src'/'msrnoise'/'modal.py')
    try:
        _bind_tree(rec, m['fv2d_sha256'], m['modal_sha256'], tree_fv, tree_mo,
                   record_property)
    except pytest.skip.Exception as e:
        pytest.fail(f'the records are present but the binding skipped: {e}')


def test_h4_t4_refuses_a_second_differing_input(tmp_path, monkeypatch):
    """A second input file of r4b1-rebind-2's list, its real bytes plus
    appended text and its manifest entry re-hashed and re-pinned, fails the
    "inputs differ only in fv2d.py" assertion naming the file.

    The tampered file is the first sorted inputs-c68b0750/ file other than
    fv2d.py and modal.py, as F5 chooses it.
    """
    real, mir, m = _r4b1b_mirror(tmp_path)
    rel = sorted(k for k in m['files']
                 if k.startswith('inputs-c68b0750/')
                 and k not in ('inputs-c68b0750/src/msrnoise/fv2d.py',
                               'inputs-c68b0750/src/msrnoise/modal.py'))[0]
    p = mir/R4B1B/rel
    p.unlink()
    p.write_bytes((real/R4B1B/rel).read_bytes()+b'\n# tamper\n')
    m['files'][rel]['sha256'] = _sha256(p)
    _rewrite_manifest(monkeypatch, mir, m)
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    with pytest.raises(AssertionError) as e:
        _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)
    stripped = rel[len('inputs-c68b0750/'):]
    if stripped not in str(e.value):
        stmt = e.traceback[-1].statement
        assert stmt is not None and 'new[k] != old[k]' in stmt
    print(f'T-4 message carries the tampered path: {stripped in str(e.value)}')


def _h4_deep_mirror(tmp_path):
    """A file-by-file symlink copy of the whole 2026-12-08 re-binding
    directory (r4b1-rebind and r4b1-rebind-2), skipping when the records are
    absent; returns the real directory, the mirror and the r4b1-rebind-2
    manifest."""
    real = None
    if (p := _p7c_records()) is not None:
        real = _r4b1b_records(p)
    if real is None:
        pytest.skip('P7c records or the R4b1 re-binding records absent '
                    '(untracked)')
    mir = tmp_path/'2026-12-08'
    for run in (R4B1, R4B1B):
        for dirpath, _dirs, files in os.walk(real/run):
            for name in files:
                src = Path(dirpath)/name
                dst = mir/run/src.relative_to(real/run)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
    m = json.loads((real/R4B1B/'manifest.json').read_text())
    return real, mir, m


def test_h4_t5_deep_mirror_control_passes(tmp_path):
    """Control: the untampered whole-directory mirror passes
    _check_r4b1b_rebind."""
    real, mir, _ = _h4_deep_mirror(tmp_path)
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)


def test_h4_t6_refuses_a_reordered_drift_set(tmp_path, monkeypatch):
    """A drift-free unit written in reverse key order in both r4b1-rebind
    and r4b1-rebind-2, with two keys each moved one ulp, fails the drift-set
    assertion of _check_r4b1b_rebind.

    F6: once head equals the workers, the assertion compares two lists that
    always hold the same keys, so only key order can fail it; this test
    reaches it with two differing keys stored in another order.
    """
    real, mir, m = _h4_deep_mirror(tmp_path)
    a1 = json.loads(
        (real/R4B1B/'a1-haswell-c01-vs-r4b1-rebind-owl.json').read_text())
    diff = {e['unit']: e['differing'] for e in a1['units']}
    u = next(name for name in sorted(diff) if not diff[name])
    arrs = _npz(real/R4B1/'haswell'/f'{u}.npz')
    keys = [k for k in sorted(arrs)
            if arrs[k].dtype.kind == 'f' and arrs[k].size][:2]
    assert len(keys) == 2
    for k in keys:
        x = arrs[k].copy()
        x.flat[0] = np.nextafter(x.flat[0], np.inf)
        arrs[k] = x
    for run in (R4B1, R4B1B):
        f = mir/run/'haswell'/f'{u}.npz'
        f.unlink()
        with open(f, 'wb') as fh:
            np.savez(fh, **dict(reversed(list(arrs.items()))))
    rel = f'haswell/{u}.npz'
    m['files'][rel]['sha256'] = _sha256(mir/R4B1B/rel)
    _rewrite_manifest(monkeypatch, mir, m)
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    with pytest.raises(AssertionError) as e:
        _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)
    assert 'drift set' in str(e.value) and u in str(e.value)


def test_h5_t1_r4b1b_refuses_a_listed_file_with_other_bytes(tmp_path):
    """A listed file of r4b1-rebind-2 with other bytes is refused.

    REV-7551079-01: the per-file sha256 loop of _check_r4b1b_rebind;
    mutant O6 deletes its assertion.
    """
    real, mir, m = _r4b1b_mirror(tmp_path)
    rel = sorted(m['files'])[0]
    assert rel == 'NOTES.md'
    p = mir/R4B1B/rel
    raw = (real/R4B1B/rel).read_bytes()
    p.unlink()
    p.write_bytes(raw + b'\n<!-- tamper -->\n')
    rec = _p7c_records()
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    with pytest.raises(AssertionError) as e:
        _check_r4b1b_rebind(rec, mir, mir, fv, lambda *a: None)
    assert rel in str(e.value)


def test_h5_t2_r4b20_refuses_a_listed_file_with_other_bytes(tmp_path):
    """A listed file of r4b2-0-rebind with other bytes is refused.

    REV-7551079-01: the per-file sha256 loop of _check_r4b20_rebind;
    mutant O6b deletes its assertion.
    """
    rec, qb2, real, mir, m, fv = _r4b20_mirror(tmp_path)
    rel = sorted(m['files'])[0]
    assert rel == 'NOTES.md'
    p = mir/R4B20/rel
    raw = (real/R4B20/rel).read_bytes()
    p.unlink()
    p.write_bytes(raw + b'\n<!-- tamper -->\n')
    with pytest.raises(AssertionError) as e:
        _check_r4b20_rebind(rec, qb2, mir, fv, lambda *a: None)
    assert rel in str(e.value)


def test_h5_t3_r4b21_refuses_a_listed_file_with_other_bytes(tmp_path):
    """A listed file of r4b2-1-rebind with other bytes is refused.

    REV-7551079-01: the per-file sha256 loop of _check_r4b21_rebind;
    mutant O6c deletes its assertion.
    """
    rec, real, mir, m, fv = _r4b21_mirror(tmp_path)
    rel = sorted(m['files'])[0]
    assert rel == 'NOTES.md'
    p = mir/R4B21/rel
    raw = (real/R4B21/rel).read_bytes()
    p.unlink()
    p.write_bytes(raw + b'\n<!-- tamper -->\n')
    with pytest.raises(AssertionError) as e:
        _check_r4b21_rebind(rec, mir, mir, fv, lambda *a: None)
    assert rel in str(e.value)


# --- R4b2-0: the r4b2-0-rebind check refuses tampered copies (records) ---

def _r4b20_mirror(tmp_path):
    """A copy of the 2026-12-09 directory made of per-file symlinks
    (r4b2-0-rebind), with the real 2026-12-08 directory for r4b1-rebind-2."""
    rec = _p7c_records()
    qb2 = _r4b1b_records(rec) if rec is not None else None
    real = _r4b20_records(rec) if rec is not None else None
    if real is None or qb2 is None:
        pytest.skip('P7c records or the R4b1/R4b2-0 re-binding records absent (untracked)')
    mir = tmp_path/'2026-12-09'
    mir.mkdir()
    m = json.loads((real/R4B20/'manifest.json').read_text())
    for rel in list(m['files'])+['manifest.json']:
        dst = mir/R4B20/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/R4B20/rel)
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    return rec, qb2, real, mir, m, fv


def test_r4b20_check_passes_on_the_mirror(tmp_path, record_property):
    """Control: the untampered mirror passes."""
    rec, qb2, _, mir, _, fv = _r4b20_mirror(tmp_path)
    _check_r4b20_rebind(rec, qb2, mir, fv, record_property)


def test_r4b20_check_refuses_another_manifest(tmp_path):
    """A manifest with the same content but other bytes is refused (pin)."""
    rec, qb2, _, mir, _, fv = _r4b20_mirror(tmp_path)
    path = mir/R4B20/'manifest.json'
    raw = path.read_bytes()
    path.unlink()
    path.write_bytes(raw+b'\n')
    with pytest.raises(AssertionError, match='manifest sha256'):
        _check_r4b20_rebind(rec, qb2, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg', R4B20_LEGS)
def test_r4b20_check_refuses_one_differing_array(tmp_path, monkeypatch, leg):
    """One element of one array of one unit moved by one ulp in one leg, with
    the manifest re-hashed and re-pinned: the bitwise check refuses it."""
    rec, qb2, real, mir, m, fv = _r4b20_mirror(tmp_path)
    u = 'g2-2g-open'
    rel = f'{leg}/{u}.npz'
    arrs = _npz(real/R4B20/rel)
    key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    (mir/R4B20/rel).unlink()
    with open(mir/R4B20/rel, 'wb') as f:
        np.savez(f, **arrs)
    m['files'][rel]['sha256'] = _sha256(mir/R4B20/rel)
    path = mir/R4B20/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'R4B20_MANIFEST', _sha256(path))
    with pytest.raises(AssertionError) as e:
        _check_r4b20_rebind(rec, qb2, mir, fv, lambda *a: None)
    assert u in str(e.value)


def test_r4b20_check_refuses_another_input_tree(tmp_path, monkeypatch):
    """A head input tree that differs from the base outside fv2d.py (one
    more source file listed), manifest re-pinned: refused."""
    rec, qb2, real, mir, m, fv = _r4b20_mirror(tmp_path)
    rel = 'inputs-head/src/msrnoise/extra.py'
    (mir/R4B20/rel).write_text('x = 1\n')
    m['files'][rel] = dict(sha256=_sha256(mir/R4B20/rel))
    path = mir/R4B20/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'R4B20_MANIFEST', _sha256(path))
    with pytest.raises(AssertionError):
        _check_r4b20_rebind(rec, qb2, mir, fv, lambda *a: None)



# --- R4b2-1: the r4b2-1-rebind check refuses tampered copies (records) ---

def _r4b21_mirror(tmp_path):
    """A copy of the 2026-12-09 directory: r4b2-0-rebind a link to the
    record, r4b2-1-rebind a directory of per-file symlinks."""
    rec = _p7c_records()
    real = _r4b21_records(rec) if rec is not None else None
    if real is None:
        pytest.skip('P7c records or the R4b2-0/R4b2-1 re-binding records absent (untracked)')
    mir = tmp_path/'2026-12-09'
    mir.mkdir()
    (mir/R4B20).symlink_to(real/R4B20, target_is_directory=True)
    m = json.loads((real/R4B21/'manifest.json').read_text())
    for rel in list(m['files'])+['manifest.json']:
        dst = mir/R4B21/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/R4B21/rel)
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    return rec, real, mir, m, fv


def _repin_r4b21(monkeypatch, mir, m):
    path = mir/R4B21/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'R4B21_MANIFEST', _sha256(path))


def test_r4b21_check_passes_on_the_mirror(tmp_path, record_property):
    """Control: the untampered mirror passes."""
    rec, _, mir, _, fv = _r4b21_mirror(tmp_path)
    _check_r4b21_rebind(rec, mir, mir, fv, record_property)


def test_r4b21_check_refuses_another_manifest(tmp_path):
    """A manifest with the same content but other bytes is refused (pin)."""
    rec, _, mir, _, fv = _r4b21_mirror(tmp_path)
    path = mir/R4B21/'manifest.json'
    raw = path.read_bytes()
    path.unlink()
    path.write_bytes(raw+b'\n')
    with pytest.raises(AssertionError, match='manifest sha256'):
        _check_r4b21_rebind(rec, mir, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg', R4B21_LEGS)
def test_r4b21_check_refuses_one_differing_array(tmp_path, monkeypatch, leg):
    """One element of one array of one unit moved by one ulp in one leg, the
    manifest re-hashed and re-pinned: the bitwise check refuses it."""
    rec, real, mir, m, fv = _r4b21_mirror(tmp_path)
    u = 'g2-2g-open'
    rel = f'{leg}/{u}.npz'
    arrs = _npz(real/R4B21/rel)
    key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    (mir/R4B21/rel).unlink()
    with open(mir/R4B21/rel, 'wb') as f:
        np.savez(f, **arrs)
    m['files'][rel]['sha256'] = _sha256(mir/R4B21/rel)
    _repin_r4b21(monkeypatch, mir, m)
    with pytest.raises(AssertionError) as e:
        _check_r4b21_rebind(rec, mir, mir, fv, lambda *a: None)
    assert u in str(e.value)


@pytest.mark.parametrize('what', ['extra-source', 'flowing-only', 'base-not-r4b2-0'])
def test_r4b21_check_refuses_another_input_tree(tmp_path, monkeypatch, what):
    """Head inputs that differ from the base outside fv2d.py and flowing.py,
    a head flowing.py at the base blob, or a base tree that is not
    r4b2-0-rebind's head inputs (one more file in both), manifest re-pinned:
    refused."""
    rec, real, mir, m, fv = _r4b21_mirror(tmp_path)
    if what == 'flowing-only':
        rel = 'inputs-head/src/msrnoise/flowing.py'
        (mir/R4B21/rel).unlink()
        (mir/R4B21/rel).symlink_to(real/R4B21/'inputs-base/src/msrnoise/flowing.py')
        m['files'][rel] = dict(sha256=FLOWING_R4B20_BLOB)
    else:
        rels = (['inputs-head/src/msrnoise/extra.py'] if what == 'extra-source' else
                ['inputs-head/src/msrnoise/extra.py', 'inputs-base/src/msrnoise/extra.py'])
        for rel in rels:
            (mir/R4B21/rel).write_text('x = 1\n')
            m['files'][rel] = dict(sha256=_sha256(mir/R4B21/rel))
    _repin_r4b21(monkeypatch, mir, m)
    with pytest.raises(AssertionError):
        _check_r4b21_rebind(rec, mir, mir, fv, lambda *a: None)


# --- TASK-20261202-07 F1-0: the f1-0-rebind check refuses tampered copies (records) ---

def _f10_mirror(tmp_path):
    """A copy of the 2026-12-11 directory: f1-0-rebind a directory of
    per-file symlinks; returns (rec, the 2026-12-09 directory, the real
    2026-12-11 directory, the mirror, the manifest, the P7c fv2d blob)."""
    rec = _p7c_records()
    yb = _r4b21_records(rec) if rec is not None else None
    real = _f10_records(rec) if rec is not None else None
    if yb is None or real is None:
        pytest.skip('P7c records or the r4b2-1-rebind / f1-0-rebind records absent '
                    '(untracked)')
    mir = tmp_path/'2026-12-11'
    mir.mkdir()
    m = json.loads((real/F10/'manifest.json').read_text())
    for rel in list(m['files'])+['manifest.json']:
        dst = mir/F10/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/F10/rel)
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    return rec, yb, real, mir, m, fv


def _repin_f10(monkeypatch, mir, m):
    path = mir/F10/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'F10_MANIFEST', _sha256(path))


def test_f10_check_passes_on_the_mirror(tmp_path, record_property):
    """Control: the untampered mirror passes."""
    rec, yb, _, mir, _, fv = _f10_mirror(tmp_path)
    _check_f10_rebind(rec, yb, mir, fv, record_property)


def test_f10_check_refuses_another_manifest(tmp_path):
    """A manifest with the same content but other bytes is refused (pin)."""
    rec, yb, _, mir, _, fv = _f10_mirror(tmp_path)
    path = mir/F10/'manifest.json'
    raw = path.read_bytes()
    path.unlink()
    path.write_bytes(raw+b'\n')
    with pytest.raises(AssertionError, match='manifest sha256'):
        _check_f10_rebind(rec, yb, mir, fv, lambda *a: None)


def test_f10_check_refuses_a_record_not_of_record(tmp_path, monkeypatch):
    """of_record false (manifest re-pinned): refused."""
    rec, yb, _, mir, m, fv = _f10_mirror(tmp_path)
    m['of_record'] = False
    _repin_f10(monkeypatch, mir, m)
    with pytest.raises(AssertionError):
        _check_f10_rebind(rec, yb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg', F10_LEGS)
def test_f10_check_refuses_one_differing_array(tmp_path, monkeypatch, leg):
    """One element of one array of one unit moved by one ulp in one leg (the
    c01 base leg included), the manifest re-hashed and re-pinned: the
    bitwise check refuses it."""
    rec, yb, real, mir, m, fv = _f10_mirror(tmp_path)
    u = 'g2-2g-open'
    rel = f'{leg}/{u}.npz'
    arrs = _npz(real/F10/rel)
    key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    (mir/F10/rel).unlink()
    with open(mir/F10/rel, 'wb') as f:
        np.savez(f, **arrs)
    m['files'][rel]['sha256'] = _sha256(mir/F10/rel)
    _repin_f10(monkeypatch, mir, m)
    with pytest.raises(AssertionError) as e:
        _check_f10_rebind(rec, yb, mir, fv, lambda *a: None)
    assert u in str(e.value)


@pytest.mark.parametrize('what', ['extra-source', 'modal-only', 'base-not-r4b2-1'])
def test_f10_check_refuses_another_input_tree(tmp_path, monkeypatch, what):
    """Head inputs that differ from the base outside modal.py and
    noise_sim.py, a head noise_sim.py at the base blob, or a base tree that
    differs from r4b2-1-rebind's head inputs outside F10_BASE_VS_R4B21 (one
    more file in both), manifest re-pinned: refused."""
    rec, yb, real, mir, m, fv = _f10_mirror(tmp_path)
    if what == 'modal-only':
        rel = 'inputs-head/src/msrnoise/noise_sim.py'
        (mir/F10/rel).unlink()
        (mir/F10/rel).symlink_to(real/F10/'inputs-base/src/msrnoise/noise_sim.py')
        m['files'][rel] = dict(sha256=NOISE_SIM_F10_OLD_BLOB)
    else:
        rels = (['inputs-head/src/msrnoise/extra.py'] if what == 'extra-source' else
                ['inputs-head/src/msrnoise/extra.py', 'inputs-base/src/msrnoise/extra.py'])
        for rel in rels:
            (mir/F10/rel).write_text('x = 1\n')
            m['files'][rel] = dict(sha256=_sha256(mir/F10/rel))
    _repin_f10(monkeypatch, mir, m)
    with pytest.raises(AssertionError):
        _check_f10_rebind(rec, yb, mir, fv, lambda *a: None)


# --- TASK-20261202-07 F2: the f2-rebind check refuses tampered copies (records) ---

def _f2_mirror(tmp_path):
    """A copy of the 2026-12-15 directory: f2-rebind a directory of
    per-file symlinks; returns (rec, the 2026-12-11 directory, the real
    2026-12-15 directory, the mirror, the manifest, the P7c fv2d blob)."""
    rec = _p7c_records()
    xb = _f10_records(rec) if rec is not None else None
    real = _f2_records(rec) if rec is not None else None
    if xb is None or real is None:
        pytest.skip('P7c records or the f1-0-rebind / f2-rebind records absent (untracked)')
    mir = tmp_path/'2026-12-15'
    mir.mkdir()
    m = json.loads((real/F2R/'manifest.json').read_text())
    for rel in list(m['files'])+['manifest.json']:
        dst = mir/F2R/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/F2R/rel)
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    return rec, xb, real, mir, m, fv


def _repin_f2(monkeypatch, mir, m):
    path = mir/F2R/'manifest.json'
    path.unlink()
    path.write_text(json.dumps(m, indent=1))
    monkeypatch.setitem(globals(), 'F2_MANIFEST', _sha256(path))


def test_f2_check_passes_on_the_mirror(tmp_path, record_property):
    """Control: the untampered mirror passes."""
    rec, xb, _, mir, _, fv = _f2_mirror(tmp_path)
    _check_f2_rebind(rec, xb, mir, fv, record_property)


def test_f2_check_refuses_another_manifest(tmp_path):
    """A manifest with the same content but other bytes is refused (pin)."""
    rec, xb, _, mir, _, fv = _f2_mirror(tmp_path)
    path = mir/F2R/'manifest.json'
    raw = path.read_bytes()
    path.unlink()
    path.write_bytes(raw+b'\n')
    with pytest.raises(AssertionError, match='manifest sha256'):
        _check_f2_rebind(rec, xb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('field, value', [('of_record', False), ('phase', 'F1-0'),
                                          ('fv2d_new_blob_sha256', 'f'*64)])
def test_f2_check_refuses_a_changed_field(tmp_path, monkeypatch, field, value):
    """of_record false, another phase, or another new fv2d blob (manifest
    re-pinned): refused."""
    rec, xb, _, mir, m, fv = _f2_mirror(tmp_path)
    m[field] = value
    _repin_f2(monkeypatch, mir, m)
    with pytest.raises(AssertionError):
        _check_f2_rebind(rec, xb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg', F2_LEGS)
def test_f2_check_refuses_one_differing_array(tmp_path, monkeypatch, leg):
    """One element of one array of one unit moved by one ulp in one leg (the
    c01 base leg included), the manifest re-hashed and re-pinned: the
    bitwise check refuses it."""
    rec, xb, real, mir, m, fv = _f2_mirror(tmp_path)
    u = 'g2-2g-open'
    rel = f'{leg}/{u}.npz'
    arrs = _npz(real/F2R/rel)
    key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    (mir/F2R/rel).unlink()
    with open(mir/F2R/rel, 'wb') as f:
        np.savez(f, **arrs)
    m['files'][rel]['sha256'] = _sha256(mir/F2R/rel)
    _repin_f2(monkeypatch, mir, m)
    with pytest.raises(AssertionError) as e:
        _check_f2_rebind(rec, xb, mir, fv, lambda *a: None)
    assert u in str(e.value)


@pytest.mark.parametrize('what', ['extra-source', 'fv2d-unchanged', 'base-not-f10'])
def test_f2_check_refuses_another_input_tree(tmp_path, monkeypatch, what):
    """Head inputs that differ from the base outside fv2d.py, a head
    fv2d.py at the base blob, or a base tree that differs from
    f1-0-rebind's head inputs outside F2_BASE_VS_F10 and F2_BASE_NEW (one
    more file in both), manifest re-pinned: refused."""
    rec, xb, real, mir, m, fv = _f2_mirror(tmp_path)
    if what == 'fv2d-unchanged':
        rel = 'inputs-head/src/msrnoise/fv2d.py'
        (mir/F2R/rel).unlink()
        (mir/F2R/rel).symlink_to(real/F2R/'inputs-base/src/msrnoise/fv2d.py')
        m['files'][rel] = dict(sha256=FV2D_F10_BLOB)
    else:
        rels = (['inputs-head/src/msrnoise/extra.py'] if what == 'extra-source' else
                ['inputs-head/src/msrnoise/extra.py', 'inputs-base/src/msrnoise/extra.py'])
        for rel in rels:
            (mir/F2R/rel).write_text('x = 1\n')
            m['files'][rel] = dict(sha256=_sha256(mir/F2R/rel))
    _repin_f2(monkeypatch, mir, m)
    with pytest.raises(AssertionError):
        _check_f2_rebind(rec, xb, mir, fv, lambda *a: None)


# --- TASK-20261222-01: the rf1222-rebind check refuses tampered copies (records) ---

def _rf1222_mirror(tmp_path):
    """A copy of the 2026-12-23 directory: rf1222-rebind a directory of
    per-file symlinks; returns (rec, the 2026-12-22 directory, the real
    2026-12-23 directory, the mirror, the P7c fv2d blob)."""
    rec = _p7c_records()
    tb = _f3b1_records(rec) if rec is not None else None
    real = _rf1222_records(rec) if rec is not None else None
    if tb is None or real is None:
        pytest.skip('P7c records or the f3b1-rebind / rf1222-rebind records absent (untracked)')
    mir = tmp_path/'2026-12-23'
    for rel in [*_sums_listed(real/RF1222R), 'SHA256SUMS']:
        dst = mir/RF1222R/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(real/RF1222R/rel)
    fv = json.loads((rec/'p7c-r1'/'manifest.json').read_text())['fv2d_sha256']
    return rec, tb, real, mir, fv


def _rf1222_write(mir, rel, data):
    """Replace one file of the mirror by data (bytes); the record stays."""
    p = mir/RF1222R/rel
    if p.is_symlink():
        p.unlink()
    p.write_bytes(data)


def _repin_rf1222(monkeypatch, mir):
    """SHA256SUMS rewritten for the mirror's files, and its pin moved."""
    d = mir/RF1222R
    files = sorted(str(p.relative_to(d)) for p in d.rglob('*')
                   if p.is_file() and p.name != 'SHA256SUMS')
    _rf1222_write(mir, 'SHA256SUMS',
                  ''.join(f'{_sha256(d/f)}  ./{f}\n' for f in files).encode())
    monkeypatch.setitem(globals(), 'RF1222_SHA256SUMS', _sha256(d/'SHA256SUMS'))


def _npz_moved(path, key=None):
    """The bytes of a unit record with one element of one float array (key,
    or the first by name) moved by one ulp."""
    arrs = _npz(path)
    if key is None:
        key = next(k for k in sorted(arrs) if arrs[k].dtype.kind == 'f' and arrs[k].size)
    x = arrs[key].copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    arrs[key] = x
    buf = io.BytesIO()
    np.savez(buf, **arrs)
    return buf.getvalue()


def test_rf1222_check_passes_on_the_mirror(tmp_path, monkeypatch, record_property):
    """Control: the untampered mirror passes, also after the re-pin that the
    tampered copies below take."""
    rec, tb, _, mir, fv = _rf1222_mirror(tmp_path)
    _check_rf1222_rebind(rec, tb, mir, fv, record_property)
    _repin_rf1222(monkeypatch, mir)
    _check_rf1222_rebind(rec, tb, mir, fv, record_property)


def test_rf1222_check_refuses_another_sums_file(tmp_path):
    """A SHA256SUMS with the same lines but other bytes is refused (pin)."""
    rec, tb, real, mir, fv = _rf1222_mirror(tmp_path)
    _rf1222_write(mir, 'SHA256SUMS', (real/RF1222R/'SHA256SUMS').read_bytes()+b'\n')
    with pytest.raises(AssertionError, match='rf1222-rebind SHA256SUMS sha256'):
        _check_rf1222_rebind(rec, tb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('what', ['changed', 'missing', 'unlisted'])
def test_rf1222_check_refuses_another_file_set(tmp_path, what):
    """Under the true SHA256SUMS: a listed file with other bytes, a listed
    file that is missing, and a file that no line lists are refused."""
    rec, tb, real, mir, fv = _rf1222_mirror(tmp_path)
    rel = 'haswell-c01/base/g8-1g-30x64.npz'
    if what == 'changed':
        _rf1222_write(mir, rel, _npz_moved(real/RF1222R/rel))
    elif what == 'missing':
        (mir/RF1222R/rel).unlink()
    else:
        _rf1222_write(mir, 'extra.txt', b'x')
    with pytest.raises(AssertionError, match=rel if what == 'changed' else 'lists every file'):
        _check_rf1222_rebind(rec, tb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('leg, first', [('native', 'native vs f3b1'),
                                        ('haswell', 'owl haswell vs f3b1'),
                                        ('haswell-c01/head', 'head vs base'),
                                        ('haswell-c01/base', 'head vs base')])
def test_rf1222_check_refuses_one_differing_array(tmp_path, monkeypatch, leg, first):
    """One element of one array of one unit moved by one ulp in one leg, the
    record re-hashed and re-pinned: the bitwise check of that leg refuses
    it."""
    rec, tb, real, mir, fv = _rf1222_mirror(tmp_path)
    u = 'g2-2g-open'
    _rf1222_write(mir, f'{leg}/{u}.npz', _npz_moved(real/RF1222R/leg/f'{u}.npz'))
    _repin_rf1222(monkeypatch, mir)
    with pytest.raises(AssertionError) as e:
        _check_rf1222_rebind(rec, tb, mir, fv, lambda *a: None)
    assert str((first, u)) in str(e.value)


@pytest.mark.parametrize('what', ['extra-source', 'base-not-f3b1', 'materials', 'fv3d-unchanged'])
def test_rf1222_check_refuses_another_input_tree(tmp_path, monkeypatch, what):
    """A head file the base lacks, one more file on both sides (the base is
    then not f3b1-rebind's head), a changed file outside src/ on both sides,
    or a head fv3d.py at the base blob, the record re-pinned: refused."""
    rec, tb, real, mir, fv = _rf1222_mirror(tmp_path)
    if what == 'fv3d-unchanged':
        _rf1222_write(mir, 'inputs-head/src/msrnoise/fv3d.py',
                      (real/RF1222R/'inputs-base/src/msrnoise/fv3d.py').read_bytes())
    elif what == 'materials':
        rel = 'inputs-base/materials/msr_1g_flowing.yaml'
        for side in ('head', 'base'):
            _rf1222_write(mir, rel.replace('inputs-base/', f'inputs-{side}/'),
                          (real/RF1222R/rel).read_bytes()+b'\n')
    else:
        for side in ('head',) if what == 'extra-source' else ('head', 'base'):
            _rf1222_write(mir, f'inputs-{side}/src/msrnoise/extra.py', b'x = 1\n')
    _repin_rf1222(monkeypatch, mir)
    with pytest.raises(AssertionError):
        _check_rf1222_rebind(rec, tb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('what', ['drift-count', 'a1-pair', 'manifest-count', 'chained-on'])
def test_rf1222_check_refuses_other_stated_counts(tmp_path, monkeypatch, what):
    """A drift-set.json with 40 pairs, a stored comparison that names another
    array of a drifting unit (the count unchanged), a manifest that states
    358 equal arrays for the c01 leg against owl, or one that names another
    predecessor, the record re-pinned: refused."""
    rec, tb, real, mir, fv = _rf1222_mirror(tmp_path)
    name = 'a1-haswell-c01-vs-f3b1-rebind-owl-haswell.json'
    rel = {'drift-count': 'drift-set.json', 'a1-pair': name}.get(what, 'manifest.json')
    v = json.loads((real/RF1222R/rel).read_text())
    if what == 'drift-count':
        v['pairs'] = 40
    elif what == 'a1-pair':
        next(e for e in v['units'] if e['differing'])['differing'][0] = 'other'
    elif what == 'manifest-count':
        v['A1']['haswell_c01']['vs_owl_haswell']['bitwise_equal'] = 358
    else:
        v['chained_on'] = v['chained_on'].replace('f3b1-rebind', 'f3a-rebind')
    _rf1222_write(mir, rel, json.dumps(v).encode())
    _repin_rf1222(monkeypatch, mir)
    with pytest.raises(AssertionError):
        _check_rf1222_rebind(rec, tb, mir, fv, lambda *a: None)


@pytest.mark.parametrize('what', ['absent', 'other-bytes'])
def test_rf1222_check_refuses_a_broken_link_11(tmp_path, what):
    """The twelfth link is checked against link 11 at link 11's own pin: a
    2026-12-22 directory without f3b1-rebind, or with a SHA256SUMS of other
    bytes, is refused naming link 11."""
    rec, tb, real, _, fv = _rf1222_mirror(tmp_path)
    other = tmp_path/'2026-12-22'
    (other/F3B1R).mkdir(parents=True)
    if what == 'other-bytes':
        (other/F3B1R/'SHA256SUMS').write_bytes((tb/F3B1R/'SHA256SUMS').read_bytes()+b'\n')
    with pytest.raises(AssertionError, match='link 11'):
        _check_rf1222_rebind(rec, other, real, fv, lambda *a: None)


def test_rf1222_drift_is_the_same_set_not_the_same_count(tmp_path, monkeypatch):
    """Link 11's drift list with one array name replaced (still 41 pairs;
    that file's own hash is the eleventh link's check, not run here): refused
    by the comparison of the two sets."""
    rec, tb, real, _, fv = _rf1222_mirror(tmp_path)
    other = tmp_path/'2026-12-22'/F3B1R
    other.mkdir(parents=True)
    name = 'a1-haswell-c01-vs-f3a-rebind-owl-haswell.json'
    for p in (tb/F3B1R).iterdir():
        if p.name != name:
            (other/p.name).symlink_to(p, target_is_directory=p.is_dir())
    v = json.loads((tb/F3B1R/name).read_text())
    next(e for e in v['units'] if e['differing'])['differing'][0] = 'other'
    (other/name).write_text(json.dumps(v))
    with pytest.raises(AssertionError, match='drift pairs'):
        _check_rf1222_rebind(rec, other.parent, real, fv, lambda *a: None)

RULED ={'G7c.3', 'G7c.8', 'G7c.9'}
GATES = tuple(f'G7c.{i}' for i in range(1, 11))


def test_final_verdicts_state_rulings_and_originals(rec):
    """Both legs' final verdicts: every gate passes, G7c.3, G7c.8 and G7c.9
    as 'PASS (ruled)' each naming the owner's ruling and its original
    result, the others plain 'PASS' with no ruling; the two legs agree."""
    summ = {}
    for leg in LEGS:
        v = json.loads((rec/'p7c-r3'/f'final-verdict-{leg}.json').read_text())
        assert v['leg'] == leg
        assert set(v['summary']) == set(GATES) == set(v['items'])
        for gate in GATES:
            it = v['items'][gate]
            assert v['summary'][gate] == it['verdict']
            if gate in RULED:
                assert it['verdict'] == 'PASS (ruled)', gate
                assert isinstance(it.get('ruling'), str) and 'owner 2026-11-13' in it['ruling']
                assert isinstance(it.get('original'), str) and 'FAIL' in it['original'], gate
            else:
                assert it['verdict'] == 'PASS' and it.get('ruling') is None, gate
        assert 'M = 64' in v['items']['G7c.3']['original']
        assert '20/105' in v['items']['G7c.8']['original']
        assert '22/64' in v['items']['G7c.9']['original']
        assert v['items']['G7c.5']['M_req_SA'] == 64
        summ[leg] = v['summary']
    assert summ['native'] == summ['haswell']


@pytest.mark.parametrize('leg', LEGS)
def test_g7c1_from_records(rec, leg, record_property):
    """G7c.1 re-judged: e_s = |s/s_modal - 1| and the flux error per
    configuration (U0, C4', the three meshes): e(120, 256) <= 3e-5 (scale)
    and 5e-5 (flux), p >= 0.9, monotone; the G7a.3/G7a.4 checks on (30, 64)
    and (60, 128) for every inlet, media and U0, U1r, U4; n_r = 1 mixed =
    channel bitwise."""
    d = rec/R1_DIR[leg]
    for med in ('1g', '2g'):
        for inlet in ('channel', 'open'):
            rows = [_npz(d/f'g1-{med}-{inlet}-{m}.npz') for m in ('30x64', '60x128', '120x256')]
            es = [abs(r['s'][0]/r['s_modal'][0]-1.0) for r in rows]
            ef = [float(r['e_flux'][0]) for r in rows]
            for e, bound in ((es, 3e-5), (ef, 5e-5)):
                assert e[2] <= bound and e[0] > e[1] > e[2] and math.log2(e[1]/e[2]) >= 0.9, \
                    (med, inlet, e)
            record_property(f'{med}-{inlet}', [es, ef])
        for inlet in ('open', 'channel', 'mixed'):
            for prof in ('U0', 'U1r', 'U4'):
                for m in ('30x64', '60x128'):
                    r = _npz(d/f'g1c-{med}-{prof}-{inlet}-{m}.npz')
                    assert r['residual'][0] <= 1e-12 and r['k1_im_rel'][0] <= 1e-12
                    assert r['min_flux'][0] > 0 and r['bracket_lo_min'][0] > 0
                    assert r['bracket_hi_n_negative'][0] > 0 and r['k_ratio'][0] < 0.99
        n = _npz(d/f'g1n-{med}.npz')
        assert all(bool(n[k][0]) for k in n if k.startswith('bitwise'))


@pytest.mark.parametrize('leg', LEGS)
def test_g7c2_g7c4_g7c6_g7c7_from_records(rec, leg, record_property):
    """G7c.2: e <= max(1e-12, 10 kappa_1 eps) (bound recomputed from the
    stored kappa_1) on m {0, 1, 2, 5} x Omega_5 x three sources; G7c.4 (a)
    <= 1e-13, (b) <= 2e-2 against disk_kernel rescaled to unit production
    (1/P_modal), y0 <= 1e-4; G7c.6 mirror and rotation <= 1e-12, harmonics
    <= 1e-13; G7c.7 (a) equal, (b) <= 1e-10."""
    d = rec/R1_DIR[leg]
    for med in ('1g', '2g'):
        for inlet in ('channel', 'open'):
            g2 = _npz(d/f'g2-{med}-{inlet}.npz')
            assert g2['e'].size == 60 and set(g2['m']) == {0.0, 1.0, 2.0, 5.0}
            assert set(g2['omega']) == set(OMEGA_5)
            bound = np.maximum(1e-12, 10.0*g2['kappa1']*EPS)
            assert np.all(g2['e'] <= bound)
            g4a = _npz(d/f'g4a-{med}-{inlet}.npz')
            assert g4a['e'].max() <= 1e-13
            for w in range(3):
                g4b = _npz(d/f'g4b-{med}-{inlet}-w{w}.npz')
                ref = g4b['Kref_raw'][0]/g4b['P_modal'][0]
                assert (np.abs(g4b['K'][0]-ref)/np.abs(ref)).max() <= 2e-2
            g4y = _npz(d/f'g4y-{med}-{inlet}.npz')
            assert (np.abs(g4y['y0']-g4y['y0_ref'])/np.abs(g4y['y0_ref'])).max() <= 1e-4
            g6 = _npz(d/f'g6-{med}-{inlet}.npz')
            assert g6['mirror'].max() <= 1e-12 and g6['rotation'].max() <= 1e-12
            assert g6['harmonics'].max() <= 1e-13
        for prof in ('U0', 'U1r'):
            g7 = _npz(d/f'g7-{med}-{prof}.npz')
            assert bool(g7['a_kernels_equal'][0]) and bool(g7['a_blocks_equal'][0])
            assert g7['b_e'].max() <= 1e-10


@pytest.mark.parametrize('leg', LEGS)
def test_g7c3_from_records(rec, leg, record_property):
    """G7c.3 as ruled (M = 128, r2) and its original (M = 64, r1), re-judged
    from the stored K and Kref: e per detector, the class maximum (patch,
    in-core) over both sources per (configuration, omega); e(120, 256) <=
    2e-2 and, where e(60, 128) >= 1e-4, monotone with p >= 0.9. Ruled: 40/40
    pass; original: exactly the two 1-G in-core items at 1000 rad/s fail.
    The r2 M = 64 checkpoint equals r1's K bit for bit."""
    fails = {64: [], 128: []}
    pmin = 9.0
    for med in ('1g', '2g'):
        for inlet in ('channel', 'open'):
            for w in range(5):
                es = {M: {0: [], 1: []} for M in (64, 128)}
                for mesh in ('30x64', '60x128', '120x256'):
                    a = _npz(rec/R1_DIR[leg]/f'g3-{med}-{inlet}-{mesh}-w{w}.npz')
                    b = _npz(rec/R2_DIR[leg]/f'g3m-{med}-{inlet}-{mesh}-w{w}.npz')
                    assert np.array_equal(_cp(b, 64), a['K'])
                    for M in (64, 128):
                        e = np.abs(_cp(b, M)[0]-a['Kref'][0])/np.abs(a['Kref'][0])
                        for c in (0, 1):
                            es[M][c].append(float(e[a['cls'] == c].max()))
                om = float(a['omega'][0])
                for M in (64, 128):
                    for c in (0, 1):
                        judged, p, mono = _order(*es[M][c], 1e-4)
                        ok = es[M][c][2] <= 2e-2 and (not judged or (mono and p >= 0.9))
                        if M == 128 and judged:
                            pmin = min(pmin, p)
                        if not ok:
                            fails[M].append((med, inlet, om, ('patch', 'incore')[c]))
    record_property('min_p_M128', pmin)
    assert fails[128] == []
    assert sorted(fails[64]) == [('1g', 'channel', 1000.0, 'incore'),
                                 ('1g', 'open', 1000.0, 'incore')]


@pytest.mark.parametrize('leg', LEGS)
def test_g7c5_from_records(rec, leg):
    """G7c.5: e_M = max_d |K(M) - K(2M)|/max_d |K(2M)| per (configuration,
    omega, tracer) at (60, 128); M_req (the smallest M with e_M' <= 1e-6
    for all M' >= M) is 64 for SA(8, 6, 30) (gate <= 128) and 128 for
    memo_array(100) (recorded)."""
    req = {'SA': 0, 'memo': 0}
    for med in ('1g', '2g'):
        for inlet in ('channel', 'open'):
            for w in range(5):
                d = _npz(rec/R1_DIR[leg]/f'g5-{med}-{inlet}-w{w}.npz')
                cps = [int(c) for c in d['cps']]
                assert cps == [16, 32, 64, 128, 256]
                for name, sl in (('SA', slice(0, 48)), ('memo', slice(48, 96))):
                    K = d['Kcp'][:, 0, sl, :]
                    for j in range(K.shape[-1]):
                        e = [np.abs(K[i, :, j]-K[i+1, :, j]).max()/np.abs(K[i+1, :, j]).max()
                             for i in range(4)]
                        ok = [all(x <= 1e-6 for x in e[i:]) for i in range(4)]
                        req[name] = max(req[name], cps[ok.index(True)] if any(ok) else 10**9)
    assert req == {'SA': 64, 'memo': 128}


def _g8_table(path, G):
    t = _npz(path)['table']
    fields = ['phi0', 'C0'] if G == 1 else ['phi0', 'phi1', 'C0']
    out = {}
    for row in t:
        key = (TABLE_INLET[int(row[0])], int(row[1]), float(row[2]))
        for i, f in enumerate(fields):
            out[key+(f,)] = float(row[3+i])
    return out


@pytest.mark.parametrize('leg', LEGS)
def test_g7c8_from_records(rec, leg, record_property):
    """G7c.8 as ruled, re-judged from the stored error tables: the 85 items
    other than C at 100 rad/s and the 2-G m = 0 flux at 100 rad/s pass on
    the card's meshes; C at 100 (14 items) on 16 x 1024/2048/4096; 2-G m =
    0 phi1 at 100 on (60, 128)/(120, 256)/(240, 512); phi0 for the channel
    and mixed inlets on (120, 256)/(240, 512)/(480, 1024); the open phi0 is
    reported with p < 0.9 (0.79). Original: exactly 20/105 fail (the 14 C
    items and the six 2-G m = 0 flux items at 100 rad/s)."""
    d1, d2, d3 = rec/R1_DIR[leg], rec/R2_DIR[leg], rec/R3_DIR[leg]
    fails, ruled_out, n = [], 0, 0
    for G, med in ((1, '1g'), (2, '2g')):
        T = [_g8_table(d1/f'g8-{med}-{m}.npz', G) for m in ('30x64', '60x128', '120x256')]
        for key in T[0]:
            n += 1
            judged, p, mono = _order(*(t[key] for t in T), 1e-6)
            bad = judged and not (mono and p >= 0.9)
            special = key[2] == 100.0 and (key[3] == 'C0' or (G == 2 and key[1] == 0))
            if bad:
                fails.append((med,)+key)
            if special:
                ruled_out += 1
            else:
                assert not bad, (med, key)
        Cc = [_g8_table(d2/f'g8c-{med}-{nz}.npz', G) for nz in (1024, 2048, 4096)]
        keys = [k for k in Cc[0] if k[3] == 'C0']
        assert len(keys) == 7 and all(k[2] == 100.0 for k in keys)
        for k in keys:
            judged, p, mono = _order(*(c[k] for c in Cc), 1e-6)
            assert judged and mono and p >= 0.9, (med, k, p)
    assert n == 105 and ruled_out == 20
    assert len(fails) == 20
    T2 = [_g8_table(d1/f'g8-2g-{m}.npz', 2) for m in ('60x128', '120x256')]
    for inlet in ('open', 'channel', 'mixed'):
        f = _g8_table(d2/f'g8f-2g-{inlet}-240x512.npz', 2)
        k1, k0 = (inlet, 0, 100.0, 'phi1'), (inlet, 0, 100.0, 'phi0')
        judged, p, mono = _order(T2[0][k1], T2[1][k1], f[k1], 1e-6)
        assert judged and mono and p >= 0.9, (inlet, 'phi1', p)
        if inlet == 'open':
            judged, p, mono = _order(T2[0][k0], T2[1][k0], f[k0], 1e-6)
            record_property('open_phi0_p', p)
            assert judged and mono and 0.7 < p < 0.9
            continue
        g = _g8_table(d3/f'g8g-2g-{inlet}-480x1024.npz', 2)
        judged, p, mono = _order(T2[1][k0], f[k0], g[k0], 1e-6)
        record_property(f'{inlet}_phi0_p', p)
        assert judged and mono and p >= 0.9, (inlet, 'phi0', p)


def _g9(rec, leg, med, inlet, mesh, w):
    if mesh == '240x512':
        d = _npz(rec/R2_DIR[leg]/f'g9f-{med}-{inlet}-{mesh}-w{w}.npz')
    else:
        d = _npz(rec/R1_DIR[leg]/f'g9-{med}-{inlet}-{mesh}-w{w}.npz')
    return d


SIX = {('1g', 'mixed', 4), ('1g', 'channel', 3), ('1g', 'channel', 4),
       ('2g', 'mixed', 4), ('2g', 'channel', 3), ('2g', 'channel', 4)}


@pytest.mark.parametrize('leg', LEGS)
def test_g7c9_from_records(rec, leg, record_property):
    """G7c.9 as ruled: d_n = max_d |K_n - K_2n|/|K_2n| (SA(8, 6, 30) 'own',
    M = 64, per tracer); on (120, 256)/(240, 512) every item with d_60 >=
    1e-4 has p = log2(d_60/d_120) >= 0.9 except the six at 0.1 rad/s
    accepted on the diagnosis (T3 channel, T4 both inlets, both media; p
    0.67-0.78, d_120 <= 8e-4); original (30, 64)/(60, 128)/(120, 256): 22/64
    fail. U4 is the stored profile."""
    orig, ruled, pmin = 0, set(), 9.0
    for med in ('1g', '2g'):
        for inlet in ('mixed', 'channel'):
            for w in range(4):
                ds = [_g9(rec, leg, med, inlet, m, w)
                      for m in ('30x64', '60x128', '120x256', '240x512')]
                om = float(ds[0]['omega'][0])
                assert om == (0.1, 1.0, 10.0, 30.0)[w]
                for dd, nr in zip(ds, (30, 60, 120, 240)):
                    np.testing.assert_array_equal(dd['profile'],
                                                  my_ring_speeds(uniform_edges(nr)))
                Ks = [_cp(dd, 64)[0] for dd in ds]
                for j in range(4):
                    dn = [float(np.max(np.abs(Ks[i][:, j]-Ks[i+1][:, j])/np.abs(Ks[i+1][:, j])))
                          for i in range(3)]
                    if dn[0] >= 1e-4 and not math.log2(dn[0]/dn[1]) >= 0.9:
                        orig += 1
                    if dn[1] >= 1e-4:
                        p = math.log2(dn[1]/dn[2])
                        if p >= 0.9:
                            pmin = min(pmin, p)
                        else:
                            assert om == 0.1 and 0.6 < p < 0.8 and dn[2] <= 8e-4
                            ruled.add((med, inlet, j+1))
    record_property('min_p_others', pmin)
    assert orig == 22
    assert ruled == SIX


def test_g7c9_diagnosis_from_records(rec, record_property):
    """The diagnosis the G7c.9 ruling rests on (r3-diag, Haswell, not of
    record): for the six items at 0.1 rad/s the truncation M = 64 against
    128 is <= 1e-6; the axial differences (n_r 120; n_z 128..1024) are first
    order (p in [0.95, 1.15] on both pairs); the radial differences (n_z
    256; n_r 60..480) collapse on the last pair (<= 0.1 x the previous)."""
    d = rec/DIAG_DIR
    worst_tr = 0.0
    for med, inlet, t in sorted(SIX):
        j = t-1
        K = lambda m, M=64: _cp(_npz(d/f'g9d-{med}-{inlet}-{m}.npz'), M)[0][:, j]  # noqa: E731
        tr = float(np.max(np.abs(K('120x256')-K('120x256', 128))/np.abs(K('120x256', 128))))
        worst_tr = max(worst_tr, tr)
        assert tr <= 1e-6
        ax = [K(f'120x{nz}') for nz in (128, 256, 512, 1024)]
        da = [np.max(np.abs(ax[i]-ax[i+1])/np.abs(ax[i+1])) for i in range(3)]
        for i in range(2):
            assert 0.95 <= math.log2(da[i]/da[i+1]) <= 1.15, (med, inlet, t, da)
        ra = [K(f'{nr}x256') for nr in (60, 120, 240, 480)]
        dr = [np.max(np.abs(ra[i]-ra[i+1])/np.abs(ra[i+1])) for i in range(3)]
        assert dr[2] <= 0.1*dr[1], (med, inlet, t, dr)
    record_property('truncation', worst_tr)


# ---------------------------------------------------------------------------
# recomputation of sampled record entries (the records bound to the code)
# ---------------------------------------------------------------------------

def _g3_set(G):
    gw = None if G == 1 else [1, 0]
    srcs = [modal.disk_external_source('c1', modal.disk_channel(37.5, 0.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.disk_external_source('c2', modal.disk_channel(60.0, 135.0, 1.0), groups=0,
                                       z0_cm=Z0)]
    dets = list(modal.memo_array(H, groups=gw))
    dets += [modal.DiskInCoreDetector(f'i{r:g}-{k}', r, th, z-2.5, z+2.5, groups=gw)
             for r, th in ((20.0, 45.0), (37.5, 135.0), (60.0, 270.0))
             for k, z in enumerate(ZK)]
    return srcs, dets


def _g9_kernel(sys2, M):
    gw = None if sys2.G == 1 else [1, 0]
    sa = modal.standoff_array(H, 8, 6, 30.0, groups=gw, normalization='own')
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    shapes = [modal.disk_channel(r, th, 1.0) for r, th in TRACERS]
    return lambda om: fv2d.rz_propagating_kernel(sys2, sa, terms, shapes, om, m_max=M,
                                                 u_p=list(TRACER_U))


def test_records_recomputed_g7c1_scale(rec):
    """The stored s and s_modal of G7c.1 at (30, 64) recomputed here (both
    legs; <= 1e-12 relative), also bit-identical profiles of U4."""
    for name in MEDIA:
        for inlet in ('channel', 'open'):
            case = RCase(name, inlet, nr=30, nz=64)
            sys2 = build(case)
            ds = disk_sys(name, case.loop(), 64)
            for leg in LEGS:
                r = _npz(rec/R1_DIR[leg]/f'g1-{MEDIA_TAG[name]}-{inlet}-30x64.npz')
                assert abs(sys2.nu_scale/r['s'][0]-1.0) <= 1e-12
                assert abs(ds.nu_scale/r['s_modal'][0]-1.0) <= 1e-12


def test_records_recomputed_g7c9_sample(rec):
    """One G7c.9 entry recomputed here: 1-G mixed U4 at (30, 64), 0.1 rad/s,
    the M = 16 checkpoint of the four tracers' rank-1 factors on SA(8, 6,
    30) 'own': <= 1e-8 relative to both legs' records (the legs differ by
    about 5e-12)."""
    case = RCase('msr_1g_flowing', 'mixed', 'U4', nr=30, nz=64)
    sys2 = build(case)
    K = _g9_kernel(sys2, 16)([0.1])['K'][0]
    for leg in LEGS:
        d = _npz(rec/R1_DIR[leg]/'g9-1g-mixed-30x64-w0.npz')
        assert abs(sys2.nu_scale/d['s'][0]-1.0) <= 1e-12
        assert relmax(K, _cp(d, 16)[0]) <= 1e-8


@pytest.mark.skipif(not FULL, reason='record recomputation at (30, 64): MSRNOISE_ST_P7C_FULL=1')
@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['channel', 'open'])
def test_records_recomputed_g7c3_full(rec, name, inlet):
    """G7c.3's stored K at (30, 64) (M = 64, Omega_5) recomputed here: <=
    1e-8 relative to both legs (opt-in)."""
    case = RCase(name, inlet, nr=30, nz=64)
    sys2 = build(case)
    srcs, dets = _g3_set(sys2.G)
    K = fv2d.rz_kernel(sys2, srcs, dets, list(OMEGA_5), m_max=64)['K']
    for w in range(5):
        for leg in LEGS:
            a = _npz(rec/R1_DIR[leg]/f'g3-{MEDIA_TAG[name]}-{inlet}-30x64-w{w}.npz')
            assert relmax(K[w], a['K'][0]) <= 1e-8


@pytest.mark.skipif(not FULL, reason='record recomputation at (30, 64): MSRNOISE_ST_P7C_FULL=1')
@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['mixed', 'channel'])
def test_records_recomputed_g7c9_full(rec, name, inlet):
    """G7c.9's stored factors at (30, 64) (M = 64, four omegas) recomputed
    here: <= 1e-8 relative to both legs (opt-in)."""
    case = RCase(name, inlet, 'U4', nr=30, nz=64)
    sys2 = build(case)
    om = [0.1, 1.0, 10.0, 30.0]
    K = _g9_kernel(sys2, 64)(om)['K']
    for w in range(4):
        for leg in LEGS:
            d = _npz(rec/R1_DIR[leg]/f'g9-{MEDIA_TAG[name]}-{inlet}-30x64-w{w}.npz')
            assert relmax(K[w], _cp(d, 64)[0]) <= 1e-8
