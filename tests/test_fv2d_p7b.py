"""Gates G7b.0-G7b.6 of card TASK-20261012-03 P7b (frequency-domain noise on
the 2-D x-z finite-volume system of ``msrnoise.fv2d``; design 7D.6 of the P7
addendum of 2026-11-03), with the owner's post-results rulings of
2026-11-11 (originals kept in the card):

* G7b.1: ``modal.exact_kernel`` is read at the centre of the column fv2d
  reads (original: at the point x itself); and (2026-11-12, "Add a 512^2
  mesh") the order of the four channel-inlet items at omega = 10^-0.5
  rad/s (1-G and 2-G, patch and in-core) is judged on 128^2/256^2/512^2
  (bound 2e-2 on e(256^2)), the other 132 items on 64^2/128^2/256^2
  (original: every item on 64^2/128^2/256^2);
* G7b.4: C at omega = 100 rad/s is judged on 16 columns x 1024/2048/4096
  axial cells (original: the three square meshes for every field);
* G7b.5: order log2(d_128/d_256) >= 0.9 at the class maximum, the in-core
  detectors read at a fixed point (interpolated between column centres),
  512^2 solves (original: log2(d_64/d_128) >= 0.9 where d_64 >= 1e-4, the
  in-core reading in the column the point falls in);
* G7b.6 (a): the reference is ``modal.field_csd`` with n_modes 512 and
  Kummer at both omega (original: n_modes 128).

References, derived here from the card and not read from the code under
test or the implementer's drivers:

* an own 2-D block at omega (``my_block``): per column
  ``flowing.coupled_block_arrays`` with that column's speed at s nu_sigma_f
  (7D.3), an own transverse operator (D/(c_(i+1) - c_i) between cells, the
  half-cell current D/(dx_b/2) at a zero-flux face), the mixed inlet's
  rank-1 coupling -(u_i/dz_0) h_c w_j written here with h_c = r
  exp(-(lambda_c + i omega) tau) or the test gain, this file's own unknown
  order;
* own detector rows (in-core: the column holding x by the left <= x < right
  rule, a face going to its right cell; window: overlap length over the
  total; patch: 2 D_g/dx_b times the axial overlap on the face column),
  own forcings (the transverse overlap fraction, the boxes 1/dx and 1/dz, the
  term rules of the card: relative absorption -c w_g sigma_a,g phi0_g
  (physical sigma_a), relative fission delta_h = c w_h s nu_sigma_f,h born
  chi_p,g (1 - beta_h) and beta_ih, removal -delta phi0_h / +delta phi0_h,
  the advected shape exp(-i omega z_c/u_i) per column), own electronics
  E = gain exp(-i omega delay)/(1 + i omega tau), and an own direct solve;
* G7b.0: an own sum over the n_x discrete transverse modes
  sin(p pi (i + 1/2)/n_x) of 1-D FV solves with sigma_a,g + D_g mu_p,
  mu_p = (4/dx^2) sin^2(p pi/(2 n_x)), at the 2-D scale, with the own 1-D
  eigenvector as phi0_z and discrete sine projections; kappa_1 from the
  dense inverse of the own 2-D block;
* G7b.3: an own Moebius fit K(h) = (a + b h)/(1 + c h) from three gains;
* G7b.4: own manufactured solution, its continuous operator applied
  analytically and averaged per cell by 8 x 8 Gauss-Legendre, the inlet
  additions from the exact face values;
* G7b.6: own element kernels and own covariance matrices (local white
  diag(sigma^2 f_i/V), the rank-1 factor f_i (1/dz_k) int exp(-i omega
  z/u_p,i) dz over the cell's part of the window); (a) the unit-production
  rescaling of modal's phi0 computed here from the modal fundamental.

Default suite (CI-friendly, about a minute on six threads): the card's
gates G7b.0, G7b.2 and G7b.3 at 16^2 (the card's 32^2, 128^2 and 64^2
opt-in), G7b.6 (b) in full, and proxies that are not the card's gates:
G7b.4 on 16^2/32^2/64^2 with p >= 0.8 (C at omega = 100 excluded), G7b.1 on
32^2/64^2 (omega 1 and 100 rad/s, the detectors at z_2 and z_5; e(64^2) <=
6e-2 and decreasing), G7b.6 (a) at 64^2 and 10 rad/s (abs-max e <= 5e-2);
and the construction tests that kill the mutants on small graded meshes
(n_x != n_z, D != 1, U1, two families, a uniform 12-column mesh whose face
x = 50 cm is computed 1 ulp high). ``MSRNOISE_ST_P7B_FULL=1`` adds the
card's gates G7b.0 at 32^2, G7b.1 on 64^2/128^2/256^2 with the four ruled
items on 128^2/256^2/512^2 (a 2-G 512^2 solve takes about 16 min and 21 GB:
run this opt-in on a cluster worker), G7b.2 at 128^2, G7b.3 at 64^2, G7b.4
on 64^2/128^2/256^2 with C at omega = 100 on 16 x 1024/2048/4096, and G7b.6
(a) at 256^2. The detector heights are the card's z_k = 100(2k - 1)/12 cm
(G4a.4). When the runs of record (00runs/spacetime/2026-11-12/p7b-r2,
untracked; MSRNOISE_ST_P7B_RECORDS overrides) are present, the default suite
re-judges G7b.1 as ruled from their stored kernels on both kernels and
recomputes the 1-G channel 128^2 entries at 10^-0.5 rad/s here; they skip
otherwise.
``MSRNOISE_ST_P7B_G5=1`` adds G7b.5 as ruled (128^2/256^2/512^2 solves;
the 512^2 2-G LU needs several GB and minutes per omega, farmed in the
card; not run by the test author).

Kernel: no test pins a kernel-dependent double; the roundoff-level checks
record their values as junit properties.
"""
from __future__ import annotations

import functools
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from path_probe import readable_file
from msrnoise import config, flowing, fv2d, modal, noise_field, noise_sim, spectra
from msrnoise.mesh import Mesh1D, slab_1d

REPO = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_ST_P7B_FULL') == '1'
G5 = os.environ.get('MSRNOISE_ST_P7B_G5') == '1'

W = H = 100.0
TAU = 8.0
BAND = (0.1, 1.0e3)
ZF = ('zero_flux', 'zero_flux')
MEDIA = ('msr_1g_flowing', 'msr_2g_flowing')
EPS = np.finfo(float).eps
OMEGA_5 = (0.1, 1.0, 10.0, 100.0, 1000.0)
OMEGA_A3 = tuple(10.0**(-1+k/4) for k in range(17))
ZK = tuple(100.0*(2*k-1)/12 for k in range(1, 7))
Z0 = 50.1
ELEC = dict(gain=2.0, time_constant_s=0.05, delay_s=0.01)

TWO_FAMILIES = (dict(beta=[2.1e-3, 2.1e-3], chi=[1.0, 0.0], **{'lambda': 0.0124}),
                dict(beta=[4.3e-3, 4.3e-3], chi=[1.0, 0.0], **{'lambda': 0.305}))
GDEP_FAMILIES = (dict(beta=[2.1e-3, 0.6e-3], chi=[0.9, 0.1], **{'lambda': 0.0124}),
                 dict(beta=[4.3e-3, 1.4e-3], chi=[1.0, 0.0], **{'lambda': 0.305}))
GDEP_CHI = [0.75, 0.25]


# ---------------------------------------------------------------------------
# media and geometry (own)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(REPO/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


def material(name, families='shipped'):
    med, pre = _material(name)
    med = dict(med)
    pre = [dict(p) for p in pre]
    if families == 'two':
        pre = [dict(p) for p in TWO_FAMILIES]
        if name == 'msr_1g_flowing':
            pre = [dict(beta=p['beta'][0], **{'lambda': p['lambda']}) for p in TWO_FAMILIES]
    elif families == 'gdep':
        assert name == 'msr_2g_flowing'
        pre = [dict(p) for p in GDEP_FAMILIES]
        med['chi_prompt'] = list(GDEP_CHI)
    elif families == 'd13':          # 1-G with D != 1 (boundary rows at D != 1)
        assert name == 'msr_1g_flowing'
        med['D'] = 1.3
    else:
        assert families == 'shipped', families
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
    """(beta (C, G), chi (C, G), lambda (C,)) as the card reads a family."""
    C = len(pre)
    beta = np.zeros((C, G))
    chi = np.zeros((C, G))
    lam = np.zeros(C)
    for i, p in enumerate(pre):
        beta[i] = np.broadcast_to(np.asarray(p['beta'], dtype=float), (G,))
        chi[i] = np.asarray(p.get('chi', [1.0]*G), dtype=float) if G > 1 else 1.0
        lam[i] = float(p['lambda'])
    return beta, chi, lam


def uniform_edges(n, L=W):
    return L*np.arange(n+1)/n


def graded_edges(n):
    return W*np.linspace(0.0, 1.0, n+1)**1.4


def u1_means(edges):
    """Cell means of U1(x) = 20 (1 + 0.3 cos(pi x/W)) per column."""
    a, b = edges[:-1], edges[1:]
    return 20.0*(1.0+0.3*(W/(math.pi*(b-a)))*(np.sin(math.pi*b/W)-np.sin(math.pi*a/W)))


def psi1_means(edges):
    a, b = edges[:-1], edges[1:]
    return (W/(math.pi*(b-a)))*(np.cos(math.pi*a/W)-np.cos(math.pi*b/W))


@dataclass(frozen=True)
class Case:
    name: str
    inlet: str
    profile: str = 'U0'          # 'U0' (uniform 20 cm/s) or 'U1'
    nx: int = 32
    nz: int = 32
    xmesh: str = 'uniform'       # 'uniform' or 'graded'
    r: float = 1.0
    families: str = 'shipped'
    tau: str = 'scalar'          # 'scalar' (8 s) or 'percol' (6..10 s, channel)
    nu_factor: float | None = None   # None: critical; else nu_scale = factor x own s
    zmesh: str = 'uniform'       # 'uniform' or 'graded' (first cell 1.25 dz, last 0.75 dz)

    def edges(self):
        return uniform_edges(self.nx) if self.xmesh == 'uniform' else graded_edges(self.nx)

    def zedges(self):
        if self.zmesh == 'uniform':
            return uniform_edges(self.nz, H)
        t = np.linspace(0.0, 1.0, self.nz+1)
        return H*(t+0.25*t*(1.0-t))

    def z_mesh(self):
        if self.zmesh == 'uniform':
            return slab_1d(H, self.nz)
        e = self.zedges()
        return Mesh1D(0.5*(e[:-1]+e[1:]), np.diff(e), H)

    def speeds(self):
        return np.full(self.nx, 20.0) if self.profile == 'U0' else u1_means(self.edges())

    def loop(self):
        if self.inlet == 'open':
            return None
        if self.tau == 'percol':
            return 6.0+4.0*np.arange(self.nx)/max(self.nx-1, 1)
        return TAU

    def taus(self):
        lp = self.loop()
        return None if lp is None else np.broadcast_to(np.asarray(lp, dtype=float), (self.nx,))

    def grid(self):
        if self.zmesh != 'uniform':
            kw = dict(nx=self.nx) if self.xmesh == 'uniform' else dict(x_edges=self.edges())
            return fv2d.grid_xz(W, H, z_mesh=self.z_mesh(), **kw)
        if self.xmesh == 'uniform':
            return fv2d.grid_xz(W, H, self.nx, self.nz)
        return fv2d.grid_xz(W, H, x_edges=self.edges(), nz=self.nz)

    def medium(self):
        return material(self.name, self.families)


@functools.lru_cache(maxsize=None)
def build(case: Case):
    med, pre = case.medium()
    prof = 20.0 if case.profile == 'U0' else case.speeds()
    kw = dict(loop_time_s=case.loop(), return_fraction=case.r, verified_band_rad_s=BAND,
              name=f'{case.name}-{case.inlet}-{case.profile}')
    if case.nu_factor is None:
        return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre, **kw)
    crit = build(Case(**{**case.__dict__, 'nu_factor': None}))
    return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre,
                          nu_scale=case.nu_factor*crit.nu_scale, **kw)


# ---------------------------------------------------------------------------
# own 2-D block at omega
# ---------------------------------------------------------------------------

def my_transverse(edges, D):
    """(n, n) dense div(D grad) per unit width, zero flux both faces."""
    dx = np.diff(edges)
    c = 0.5*(edges[:-1]+edges[1:])
    n = dx.size
    T = np.zeros((n, n))
    for i in range(n-1):
        k = D/(c[i+1]-c[i])
        T[i, i] -= k/dx[i]
        T[i, i+1] += k/dx[i]
        T[i+1, i+1] -= k/dx[i+1]
        T[i+1, i] += k/dx[i+1]
    T[0, 0] -= D/(0.5*dx[0])/dx[0]
    T[-1, -1] -= D/(0.5*dx[-1])/dx[-1]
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


def my_mixed_weights(case: Case):
    dx = np.diff(case.edges())
    u = case.speeds()
    return u*dx/np.sum(u*dx)


def my_gains(case: Case, omega, gain=None):
    """(C,) complex inlet gains h_c of the loop (or the test gain)."""
    _, pre = case.medium()
    if gain is not None:
        return np.broadcast_to(np.asarray(gain, dtype=complex), (len(pre),)).copy()
    return np.array([case.r*np.exp(-(p['lambda']+1j*omega)*TAU) for p in pre])


def my_block(case: Case, s: float, omega: float, gain=None):
    """Own 2-D block A(omega) at the scale s (csc, complex)."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    F = G+C
    nz = case.nz
    zm = case.z_mesh()
    edges = case.edges()
    u = case.speeds()
    taus = case.taus()
    cols = [column_block(med, pre, zm, u[i],
                         float(taus[i]) if case.inlet == 'channel' else None,
                         case.r, g['sigma_a'], s*g['nu_sigma_f'], omega)
            for i in range(case.nx)]
    A = sp.block_diag(cols, format='csr').astype(complex)
    Iz = sp.identity(nz, format='csr')
    for gg in range(G):
        T = sp.csr_matrix(my_transverse(edges, float(g['D'][gg])))
        E = sp.csr_matrix(([1.0], ([gg], [gg])), shape=(F, F))
        A = A-sp.kron(sp.kron(T, E), Iz)
    if case.inlet == 'mixed':
        w = my_mixed_weights(case)
        h = my_gains(case, omega, gain)
        dz0 = float(zm.cell_widths[0])
        rows, colz, vals = [], [], []
        for c in range(C):
            for i in range(case.nx):
                for j in range(case.nx):
                    rows.append((i*F+G+c)*nz)
                    colz.append((j*F+G+c)*nz+nz-1)
                    vals.append(-(u[i]/dz0)*h[c]*w[j])
        N = case.nx*F*nz
        A = A+sp.csr_matrix((np.asarray(vals, dtype=complex), (rows, colz)), shape=(N, N))
    return sp.csc_matrix(A)


def my_pack(phi, c):
    X = np.concatenate([np.asarray(phi), np.asarray(c)], axis=0)     # (G + C, nx, nz)
    return np.ascontiguousarray(X.transpose(1, 0, 2)).ravel()


def my_unpack(case: Case, x):
    med, pre = case.medium()
    G = groups(med)['G']
    X = np.asarray(x).reshape(case.nx, G+len(pre), case.nz).transpose(1, 0, 2)
    return X[:G], X[G:]


# ---------------------------------------------------------------------------
# own detector rows, forcings, electronics, kernel
# ---------------------------------------------------------------------------

def my_overlap(edges, lo, hi):
    return np.clip(np.minimum(edges[1:], hi)-np.maximum(edges[:-1], lo), 0.0, None)


def my_detector_column(edges, x):
    """The column holding x (left <= x < right; a face goes right; x = W the
    last column)."""
    n = edges.size-1
    return min(int(np.searchsorted(edges[1:-1], x, side='right')), n-1)


def my_source_column(edges, x):
    return min(int(np.searchsorted(edges, x, side='right'))-1, edges.size-2)


def my_axial_weights(zedges, kind, lo=None, hi=None, z=None):
    if kind == 'uniform':
        dz = np.diff(zedges)
        return dz/dz.sum()
    if kind == 'window':
        ov = my_overlap(zedges, lo, hi)
        return ov/ov.sum()
    e = np.zeros(zedges.size-1)
    e[my_detector_column(zedges, z)] = 1.0
    return e


def my_group_weights(spec, G):
    if spec is None:
        assert G == 1
        return np.ones(1)
    if isinstance(spec, int):
        w = np.zeros(G)
        w[spec] = 1.0
        return w
    return np.asarray(spec, dtype=float)


def my_row(case: Case, spec):
    """Own row (N,) of a detector spec (see det_* below)."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    e, ze = case.edges(), case.zedges()
    R = np.zeros((case.nx, G+C, case.nz))
    w = my_group_weights(spec['groups'], G)
    if spec['type'] == 'patch':
        b = 0 if spec['face'] == 'left' else case.nx-1
        dx = e[b+1]-e[b]
        ov = my_overlap(ze, spec['lo'], spec['hi'])
        for gg in range(G):
            R[b, gg] = w[gg]*2.0*g['D'][gg]/dx*ov
        return R.ravel()
    t = np.zeros(case.nx)
    if spec['tkind'] == 'point':
        t[my_detector_column(e, spec['x'])] = 1.0
    elif spec['tkind'] == 'window':
        ov = my_overlap(e, spec['xlo'], spec['xhi'])
        t = ov/ov.sum()
    else:
        t = np.diff(e)/W
    a = my_axial_weights(ze, spec['akind'], spec.get('lo'), spec.get('hi'), spec.get('z'))
    for gg in range(G):
        R[:, gg, :] = w[gg]*np.outer(t, a)
    return R.ravel()


def det_patch(name, face, lo, hi, groups=None, normalization='absolute', electronics=None):
    d = modal.PatchDetector(name, face, lo, hi, groups=groups, normalization=normalization,
                            electronics=electronics)
    return d, dict(type='patch', face=face, lo=lo, hi=hi, groups=groups,
                   normalization=normalization, electronics=electronics)


def det_incore(name, tkind, *, x=None, xlo=None, xhi=None, akind='window', lo=None, hi=None,
               z=None, groups=None, normalization='absolute', electronics=None):
    tr = {'point': lambda: modal.transverse_point(x),
          'window': lambda: modal.transverse_window(xlo, xhi),
          'uniform': modal.transverse_uniform}[tkind]()
    kw = dict(window=dict(z_lo_cm=lo, z_hi_cm=hi), point=dict(z_cm=z), uniform={})[akind]
    d = modal.InCoreDetector(name, tr, akind, groups=groups, normalization=normalization,
                             electronics=electronics, **kw)
    return d, dict(type='incore', tkind=tkind, x=x, xlo=xlo, xhi=xhi, akind=akind, lo=lo,
                   hi=hi, z=z, groups=groups, normalization=normalization,
                   electronics=electronics)


def my_electronics(spec, omega):
    p = spec['electronics']
    if p is None:
        return 1.0+0j
    return p['gain']*np.exp(-1j*omega*p['delay_s'])/(1.0+1j*omega*p['time_constant_s'])


def my_transverse_f(case: Case, spec):
    e = case.edges()
    if spec['tkind'] == 'uniform':
        return np.ones(case.nx)
    if spec['tkind'] == 'window':
        return my_overlap(e, spec['xlo'], spec['xhi'])/np.diff(e)
    f = np.zeros(case.nx)
    b = my_source_column(e, spec['x'])
    f[b] = 1.0/(e[b+1]-e[b])
    return f


def my_axial_shape(case: Case, term, omega, u):
    ze = case.zedges()
    zc = 0.5*(ze[:-1]+ze[1:])
    k = term.get('shape', 'uniform')
    if k == 'uniform':
        return np.ones(case.nz, dtype=complex)
    if k == 'window':
        return (my_overlap(ze, term['lo'], term['hi'])/np.diff(ze)).astype(complex)
    assert k == 'advected'
    return np.exp(-1j*omega*zc/u)


def my_term_vector(case: Case, sys2, term, f, z0, omega):
    """Own forcing (nx, G + C, nz) of a term spec with the column weights f."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    beta, _, _ = family_arrays(pre, G)
    ze = case.zedges()
    u = case.speeds()
    X = np.zeros((case.nx, G+C, case.nz), dtype=complex)
    for i in np.flatnonzero(f):
        if z0 is None:
            sh = my_axial_shape(case, term, omega, u[i])
        else:
            sh = np.zeros(case.nz, dtype=complex)
            k = my_source_column(ze, z0)
            sh[k] = 1.0/(ze[k+1]-ze[k])
        kind = term['kind']
        if kind == 'removal':
            to, fr = term['to'], term['from']
            d = term['coef']*g['scatter'][to, fr]
            ph = sys2.phi0[fr, i]
            X[i, fr] += -d*ph*sh
            X[i, to] += d*ph*sh
        else:
            w = my_group_weights(term['groups'], G)
            if kind == 'source':
                for gg in range(G):
                    X[i, gg] += term['coef']*w[gg]*sh
            elif kind == 'absorption':
                for gg in range(G):
                    X[i, gg] += -term['coef']*w[gg]*g['sigma_a'][gg]*sh*sys2.phi0[gg, i]
            else:
                delta = term['coef']*w*sys2.nu_scale*g['nu_sigma_f']
                pert = delta[:, None]*sh[None, :]*sys2.phi0[:, i]       # (G, nz)
                prompt = ((1.0-beta.sum(axis=0))[:, None]*pert).sum(axis=0)
                for gg in range(G):
                    X[i, gg] += g['chi'][gg]*prompt
                X[i, G:] += beta@pert
        X[i] *= f[i]
    return X


def term_obj(term):
    if term['kind'] == 'removal':
        return noise_field.RemovalTerm(term['to'], term['from'], noise_sim.RELATIVE,
                                       term['coef'])
    shape = dict(uniform=noise_sim.uniform,
                 window=lambda: noise_sim.window(term['lo'], term['hi']),
                 advected=noise_sim.advected)[term['shape']]()
    unit = noise_sim.SOURCE_UNIT if term['kind'] == 'source' else noise_sim.RELATIVE
    return noise_sim.Term(term['kind'], shape, term['groups'], unit, term['coef'])


def src_obj(name, spec):
    tr = {'point': lambda: modal.transverse_point(spec['x']),
          'window': lambda: modal.transverse_window(spec['xlo'], spec['xhi']),
          'uniform': modal.transverse_uniform}[spec['tkind']]()
    return modal.Source(name, tr, tuple(term_obj(t) for t in spec['terms']),
                        spec.get('z0'))


def my_forcing(case: Case, sys2, spec, omega):
    f = my_transverse_f(case, spec)
    X = sum(my_term_vector(case, sys2, t, f, spec.get('z0'), omega) for t in spec['terms'])
    return X.ravel()


def my_kernel(case: Case, sys2, src_specs, det_specs, omegas, gain=None):
    """Own K (F, D, S) by the forward direct solve of the own block."""
    rows = np.array([my_row(case, d) for d in det_specs])
    x0 = my_pack(sys2.phi0, sys2.c0)
    y0 = rows@x0
    K = np.empty((len(omegas), len(det_specs), len(src_specs)), dtype=complex)
    for k, w in enumerate(omegas):
        A = my_block(case, sys2.nu_scale, w, gain)
        B = np.array([my_forcing(case, sys2, s, w) for s in src_specs]).T
        X = spla.splu(A).solve(B)
        Kw = rows@X
        for j, d in enumerate(det_specs):
            if d['normalization'] == 'own':
                Kw[j] = Kw[j]/y0[j]
            Kw[j] = Kw[j]*my_electronics(d, w)
        K[k] = Kw
    return K


def rel(a, ref):
    """Elementwise |a - ref|/|ref|."""
    return np.abs(np.asarray(a)-ref)/np.abs(ref)


def relmax(a, ref):
    return float(np.abs(np.asarray(a)-ref).max()/np.abs(ref).max())


# ---------------------------------------------------------------------------
# shared source and detector sets
# ---------------------------------------------------------------------------

def ext_spec(G):
    g = 0 if G == 1 else (1.0, 0.0)
    return dict(tkind='window', xlo=79.0, xhi=81.0, z0=Z0,
                terms=[dict(kind='source', shape='uniform', groups=g, coef=1.0)])


def abs_spec(G):
    g = 0 if G == 1 else (1.0, 1.0)
    return dict(tkind='window', xlo=60.0, xhi=70.0,
                terms=[dict(kind='absorption', shape='window', lo=45.0, hi=55.0, groups=g,
                            coef=1.0)])


def g0_detectors(G):
    """G7b.0's set: in-core 5 cm windows at the six z_k at x in {20, 50} cm
    and 5 cm patches at z_k on both faces; 2-G weights (1, 0) and (1, 1)."""
    weights = [None] if G == 1 else [(1.0, 0.0), (1.0, 1.0)]
    out = []
    for wi, gw in enumerate(weights):
        for k, z in enumerate(ZK):
            for x in (20.0, 50.0):
                out.append(det_incore(f'ic{x:g}_z{k}_w{wi}', 'point', x=x, lo=z-2.5,
                                      hi=z+2.5, groups=gw))
            for face in ('left', 'right'):
                out.append(det_patch(f'{face}_z{k}_w{wi}', face, z-2.5, z+2.5, groups=gw))
    return out


def construction_detectors(G):
    """A broad set: every detector kind, 'own', electronics, D != 1 rows."""
    gw = None if G == 1 else (0.7, 1.3)
    g1 = None if G == 1 else 1
    return [
        det_incore('ic_pt', 'point', x=20.0, lo=37.0, hi=44.0, groups=gw),
        det_incore('ic_face', 'point', x=50.0, akind='point', z=62.5, groups=gw),
        det_incore('ic_win', 'window', xlo=31.0, xhi=56.3, akind='point', z=71.2, groups=g1),
        det_incore('ic_uni', 'uniform', akind='uniform', groups=gw, normalization='own'),
        det_incore('ic_own', 'point', x=77.7, lo=10.0, hi=30.0, groups=gw,
                   normalization='own', electronics=ELEC),
        det_patch('pL', 'left', 20.0, 45.0, groups=gw),
        det_patch('pR', 'right', 55.0, 80.0, groups=g1),
        det_patch('pR_own', 'right', 5.0, 95.0, groups=gw, normalization='own'),
        det_patch('pR_el', 'right', 40.0, 60.0, groups=gw, electronics=ELEC),
    ]


def construction_sources(G):
    g = 0 if G == 1 else (1.0, 0.5)
    out = [
        ('ext_win', ext_spec(G)),
        ('ext_pt', dict(tkind='point', x=37.3,
                        terms=[dict(kind='source', shape='window', lo=20.0, hi=33.0,
                                    groups=g, coef=1.7)])),
        ('ext_pt_z', dict(tkind='point', x=62.9, z0=23.4,
                          terms=[dict(kind='source', shape='uniform', groups=g, coef=1.0)])),
        ('abs', abs_spec(G)),
        ('fis', dict(tkind='window', xlo=12.0, xhi=47.0,
                     terms=[dict(kind='fission', shape='window', lo=30.0, hi=72.0,
                                 groups=(0 if G == 1 else (0.0, 1.0)), coef=-0.8)])),
        ('fis_abs', dict(tkind='uniform', z0=Z0,
                         terms=[dict(kind='fission', shape='uniform', groups=g, coef=1.0),
                                dict(kind='absorption', shape='uniform', groups=g,
                                     coef=-1.0)])),
        ('adv', dict(tkind='uniform',
                     terms=[dict(kind='absorption', shape='advected', groups=g, coef=1.0)])),
    ]
    if G == 2:
        out.append(('rem', dict(tkind='window', xlo=40.0, xhi=90.0,
                                terms=[dict(kind='removal', to=1, **{'from': 0},
                                            coef=-1.0)])))
        out.append(('rem_z', dict(tkind='window', xlo=5.0, xhi=25.0, z0=Z0,
                                  terms=[dict(kind='removal', to=1, **{'from': 0},
                                              coef=0.6)])))
    return out


def split_by_unit(srcs):
    by = {}
    for name, spec in srcs:
        by.setdefault(spec['terms'][0]['kind'] == 'source', []).append((name, spec))
    return list(by.values())


CONSTRUCTION = (
    Case('msr_1g_flowing', 'channel', 'U1', nx=12, nz=16, xmesh='graded', families='d13'),
    Case('msr_2g_flowing', 'mixed', 'U1', nx=12, nz=16, xmesh='graded', r=0.9),
    Case('msr_2g_flowing', 'open', 'U1', nx=16, nz=12, families='gdep'),
    # uniform 12 columns: the face x = 50 cm is the computed cumulated edge
    # 50 + 1 ulp, so flowing.cell_index puts it left, the detector rule right
    Case('msr_1g_flowing', 'mixed', 'U1', nx=12, nz=14, families='two', r=0.8),
    Case('msr_2g_flowing', 'mixed', 'U1', nx=9, nz=11, xmesh='graded', zmesh='graded'),
)


# ---------------------------------------------------------------------------
# construction tests (kill the mutants on small meshes)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('case', CONSTRUCTION, ids=lambda c: f'{c.name}-{c.inlet}-{c.families}')
def test_detector_rows_and_static_readings(case):
    """detector_rows equal this file's rows (patch 2 D_g/dx_b on its own
    face, in-core column rule, window means); y0 = r^T x0."""
    sys2 = build(case)
    G = sys2.G
    dets = construction_detectors(G)+g0_detectors(G)[:6]
    R = fv2d.detector_rows(sys2, [d for d, _ in dets])
    mine = np.array([my_row(case, s) for _, s in dets])
    assert R.shape == mine.shape
    assert np.abs(R-mine).max() <= 1e-14*np.abs(mine).max()
    y0 = fv2d.static_readings(sys2, [d for d, _ in dets])
    assert np.abs(y0-mine@my_pack(sys2.phi0, sys2.c0)).max() <= 1e-13*np.abs(y0).max()


@pytest.mark.parametrize('case', CONSTRUCTION, ids=lambda c: f'{c.name}-{c.inlet}-{c.families}')
def test_forcing_matches_own(case):
    """forcing: the overlap fraction of a window, the boxes 1/dx and 1/dz,
    the column's phi0 and speed, relative absorption on the physical
    sigma_a, relative fission on s nu_sigma_f, removal, advected."""
    sys2 = build(case)
    srcs = construction_sources(sys2.G)
    for w in (0.0+1e-3, 3.7):
        B = fv2d.forcing(sys2, [src_obj(n, s) for n, s in srcs], w)
        for j, (n, s) in enumerate(srcs):
            mine = my_forcing(case, sys2, s, w)
            assert np.abs(B[:, j]-mine).max() <= 1e-14*np.abs(mine).max(), (n, w)


@pytest.mark.parametrize('method', ['adjoint', 'forward'])
@pytest.mark.parametrize('case', CONSTRUCTION, ids=lambda c: f'{c.name}-{c.inlet}-{c.families}')
def test_kernel_matches_own_direct_solve(case, method, record_property):
    """K against this file's block, rows, forcings, normalization and
    electronics (forward direct solve), every detector kind, 'own' and
    electronics, at three omega."""
    sys2 = build(case)
    G = sys2.G
    dets = construction_detectors(G)
    om = (0.3, 4.0, 60.0)
    worst = 0.0
    for group in split_by_unit(construction_sources(G)):
        res = fv2d.kernel(sys2, [src_obj(n, s) for n, s in group], [d for d, _ in dets], om,
                          method=method)
        mine = my_kernel(case, sys2, [s for _, s in group], [s for _, s in dets], om)
        e = rel(res['K'], mine)
        worst = max(worst, float(e.max()))
        assert res['K'].shape == mine.shape
        be = res['backward_error']
        assert be.shape == ((len(om), len(dets)) if method == 'adjoint'
                            else (len(om), len(group)))
        assert be.max() <= 1e-13, be.max()
    record_property('e_max', worst)
    assert worst <= 1e-9


def test_kernel_y0_axes_and_flags():
    case = CONSTRUCTION[1]
    sys2 = build(case)
    dets = construction_detectors(2)
    srcs = construction_sources(2)
    res = fv2d.kernel(sys2, [src_obj('adv', dict(srcs)['adv'])], [d for d, _ in dets],
                      (0.2, 2.0, 50.0))
    rows = np.array([my_row(case, s) for _, s in dets])
    assert np.abs(res['y0']-rows@my_pack(sys2.phi0, sys2.c0)).max() <= \
        1e-13*np.abs(res['y0']).max()
    # N5 bound of the slowest column: min_i sqrt(2 lambda u_i eps/dz_max)
    lam = min(p['lambda'] for p in case.medium()[1])
    dz = float(np.diff(case.zedges()).max())
    bound = math.sqrt(2.0*lam*case.speeds().min()*noise_sim.ADVECTED_EPS/dz)
    got = res['advected_omega_res']['omega_res_rad_s']
    assert abs(got-bound) <= 1e-14*bound
    assert bound < 2.0  # so the three omega straddle it
    assert res['advected_above_omega_res'][:, 0].tolist() == [w > bound
                                                              for w in (0.2, 2.0, 50.0)]
    assert np.allclose(res['f_hz'], np.array([0.2, 2.0, 50.0])/(2*math.pi), rtol=1e-15)


@pytest.mark.parametrize('case', CONSTRUCTION[:2], ids=lambda c: f'{c.name}-{c.inlet}')
def test_importance_is_the_transposed_solve(case):
    """importance: y_d = A^{-T} r_d (transpose, not A^H), at omega > 0."""
    sys2 = build(case)
    dets = construction_detectors(sys2.G)
    w = 2.5
    imp = fv2d.importance(sys2, [d for d, _ in dets], w)
    A = my_block(case, sys2.nu_scale, w)
    R = np.array([my_row(case, s) for _, s in dets]).T.astype(complex)
    Y = spla.splu(sp.csc_matrix(A.T)).solve(R)
    assert np.abs(imp['importance']-Y.T).max() <= 1e-10*np.abs(Y).max()
    phi, c = my_unpack(case, Y[:, 3])
    assert np.abs(imp['neutron'][3]-phi).max() <= 1e-10*np.abs(Y).max()
    assert np.abs(imp['precursor'][3]-c).max() <= 1e-10*np.abs(Y).max()
    assert imp['backward_error'].max() <= 1e-13
    # A^H gives conj(y) for real rows: far from y at this omega
    YH = spla.splu(sp.csc_matrix(A.conj().T)).solve(R)
    assert np.abs(YH-Y).max() >= 1e-3*np.abs(Y).max()


def test_mixed_inlet_gain_per_family_and_conjugation():
    """inlet_gain replaces h_c per family (two families, complex gains);
    the default gain is r exp(-(lambda + i omega) tau)."""
    case = CONSTRUCTION[3]
    sys2 = build(case)
    dets = construction_detectors(1)[:4]
    srcs = construction_sources(1)[:1]
    om = (0.7, 9.0)
    gain = np.array([0.4+0.3j, -0.2+0.6j])
    for gg in (None, gain, 0.5-0.4j):
        res = fv2d.kernel(sys2, [src_obj(n, s) for n, s in srcs], [d for d, _ in dets], om,
                          inlet_gain=gg)
        mine = my_kernel(case, sys2, [s for _, s in srcs], [s for _, s in dets], om, gain=gg)
        assert rel(res['K'], mine).max() <= 1e-9, gg
    A = sys2.block(om[0], inlet_gain=gain)
    assert abs(A-my_block(case, sys2.nu_scale, om[0], gain)).max() <= \
        1e-14*abs(A).max()
    with pytest.raises(ValueError):
        fv2d.kernel(build(CONSTRUCTION[0]), [src_obj(n, s) for n, s in
                                             construction_sources(1)[:1]],
                    [d for d, _ in dets], om, inlet_gain=0.5)


def test_block_at_omega_matches_own():
    for case in CONSTRUCTION:
        sys2 = build(case)
        for w in (0.0, 0.4, 30.0):
            A = sys2.block(w)
            M = my_block(case, sys2.nu_scale, w)
            assert abs(A-M).max() <= 1e-14*abs(M).max(), (case, w)


# ---------------------------------------------------------------------------
# manufactured-solution hooks
# ---------------------------------------------------------------------------

def _hook_inputs(case, sys2, seed):
    rng = np.random.default_rng(seed)
    G, C = sys2.G, sys2.C
    sn = rng.standard_normal((G, case.nx, case.nz))+1j*rng.standard_normal((G, case.nx,
                                                                           case.nz))
    sc = rng.standard_normal((C, case.nx, case.nz))
    qi = rng.standard_normal((C, case.nx))+0.5j*rng.standard_normal((C, case.nx))
    return sn, sc, qi


@pytest.mark.parametrize('case', [Case('msr_2g_flowing', 'mixed', 'U1', nx=12, nz=16,
                                       xmesh='graded', r=0.9, nu_factor=0.9),
                                  Case('msr_1g_flowing', 'mixed', 'U1', nx=10, nz=14,
                                       families='two', r=0.8, nu_factor=0.9),
                                  Case('msr_2g_flowing', 'channel', 'U1', nx=12, nz=12,
                                       tau='percol', nu_factor=0.9),
                                  Case('msr_1g_flowing', 'open', 'U1', nx=8, nz=12,
                                       zmesh='graded', nu_factor=0.9)],
                         ids=lambda c: f'{c.name}-{c.inlet}-{c.nx}x{c.nz}')
def test_solve_hooks_match_own(case):
    """solve: source_n (G, n_x, n_z), source_c (C, n_x, n_z) on the
    precursor rows, source_inlet (C, n_x) as (u_i/dz_0) q_in on row k = 0."""
    sys2 = build(case)
    sn, sc, qi = _hook_inputs(case, sys2, 7)
    G, C = sys2.G, sys2.C
    for w in (0.0, 2.0):
        out = fv2d.solve(sys2, w, source_n=sn, source_c=sc, source_inlet=qi)
        b = np.zeros((case.nx, G+C, case.nz), dtype=complex)
        b[:, :G] = sn.transpose(1, 0, 2)
        b[:, G:] = sc.transpose(1, 0, 2)
        u = case.speeds()
        b[:, G:, 0] += (u/np.diff(case.zedges())[0])[:, None]*qi.T
        x = spla.splu(my_block(case, sys2.nu_scale, w)).solve(b.ravel())
        assert relmax(out['x'], x) <= 1e-11
        phi, c = my_unpack(case, x)
        assert relmax(out['phi'], phi) <= 1e-11 and relmax(out['c'], c) <= 1e-11
        assert out['backward_error'] <= 1e-13
    # the inlet addition alone: sign, row and rate
    out = fv2d.solve(sys2, 1.0, source_inlet=qi)
    b = np.zeros((case.nx, G+C, case.nz), dtype=complex)
    b[:, G:, 0] = (case.speeds()/np.diff(case.zedges())[0])[:, None]*qi.T
    x = spla.splu(my_block(case, sys2.nu_scale, 1.0)).solve(b.ravel())
    assert relmax(out['x'], x) <= 1e-11
    with pytest.raises(ValueError):
        fv2d.solve(sys2, 1.0, source_n=sn.transpose(0, 2, 1)[:, :, :case.nz-1])


# ---------------------------------------------------------------------------
# element kernels, the void, space-resolved CSDs
# ---------------------------------------------------------------------------

def void_specs(sys2, c_a, c_f, c_r):
    """The void element of the card's rule on the physical medium."""
    g = sys2._p
    out = []
    if c_a:
        out.append(dict(kind='absorption', shape='uniform', coef=-c_a,
                        groups=tuple(1.0 if v > 0 else 0.0 for v in g['sigma_a'])))
    if c_f:
        out.append(dict(kind='fission', shape='uniform', coef=-c_f,
                        groups=tuple(1.0 if v > 0 else 0.0 for v in g['nu_sigma_f'])))
    if c_r:
        for a in range(sys2.G):
            for b in range(sys2.G):
                if a != b and g['scatter'][a, b] > 0:
                    out.append(dict(kind='removal', to=a, coef=-c_r, **{'from': b}))
    return out


def test_void_terms_rule_and_group_mask():
    sys2 = build(CONSTRUCTION[1])
    t = fv2d.void_terms(sys2, c_a=1.3, c_f=0.4, c_r=0.7)
    assert len(t) == 3
    assert t[0].kind == 'absorption' and t[0].groups == (1.0, 1.0) and t[0].coefficient == -1.3
    assert t[1].kind == 'fission' and t[1].groups == (1.0, 1.0) and t[1].coefficient == -0.4
    assert (t[2].to_group, t[2].from_group, t[2].coefficient) == (1, 0, -0.7)
    assert all(x.unit == noise_sim.RELATIVE for x in t)
    # a group with sigma_a = 0 and one with nu_sigma_f = 0 carry no relative term
    med, pre = material('msr_2g_flowing')
    med = dict(med, sigma_a=[0.0, 1.73e-2], nu_sigma_f=[0.0, 2.02e-2])
    s0 = fv2d.system_2d(fv2d.grid_xz(W, H, 4, 4), 20.0, 'open', med, pre, nu_scale=1.0,
                        verified_band_rad_s=BAND)
    t = fv2d.void_terms(s0, c_a=1.0, c_f=1.0, c_r=0.0)
    assert t[0].groups == (0.0, 1.0) and t[1].groups == (0.0, 1.0)


def my_element(case, sys2, det_specs, terms, w):
    """Own element kernels (D, n_x, n_z) of a term set: sum over the
    terms and fields of y_d * b_term (each cell's forcing alone)."""
    A = my_block(case, sys2.nu_scale, w)
    rows = np.array([my_row(case, s) for s in det_specs])
    Y = spla.splu(sp.csc_matrix(A.T)).solve(rows.T.astype(complex))
    x0 = my_pack(sys2.phi0, sys2.c0)
    y0 = rows@x0
    b = sum(my_term_vector(case, sys2, t, np.ones(case.nx), None, w) for t in terms)
    E = (Y.T.reshape(len(det_specs), case.nx, -1, case.nz)*b[None]).sum(axis=2)
    for j, d in enumerate(det_specs):
        if d['normalization'] == 'own':
            E[j] = E[j]/y0[j]
        E[j] = E[j]*my_electronics(d, w)
    return E


@pytest.mark.parametrize('case', CONSTRUCTION[:3], ids=lambda c: f'{c.name}-{c.inlet}')
def test_element_kernels_match_own(case):
    sys2 = build(case)
    dets = construction_detectors(sys2.G)
    specs = void_specs(sys2, 1.0, 0.6, 0.8)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.6, c_r=0.8)
    for w in (0.5, 12.0):
        Ek = fv2d.element_kernels(sys2, [d for d, _ in dets], terms, w)
        assert Ek.shape == (len(terms), len(dets), case.nx, case.nz)
        for t_i, s in enumerate(specs):
            mine = my_element(case, sys2, [s_ for _, s_ in dets], [s], w)
            assert relmax(Ek[t_i], mine) <= 1e-10, (s['kind'], w)
        tot = fv2d.element_kernel(sys2, [d for d, _ in dets], terms, w)
        assert relmax(tot, my_element(case, sys2, [s_ for _, s_ in dets], specs, w)) <= 1e-10
    # element kernels summed over a uniform field equal the kernel of the
    # uniform source of the same terms
    src = modal.Source('void', modal.transverse_uniform(), terms)
    K = fv2d.kernel(sys2, [src], [d for d, _ in dets], (3.0,))['K'][0, :, 0]
    E = fv2d.element_kernel(sys2, [d for d, _ in dets], terms, 3.0)
    assert relmax(E.sum(axis=(1, 2)), K) <= 1e-11


def my_prop_factor(case, cols, f, u, w, window=(0.0, H)):
    ze = case.zedges()
    lo, hi = window
    a = np.clip(ze[:-1], lo, hi)
    b = np.clip(ze[1:], lo, hi)
    dz = np.diff(ze)
    out = []
    for fi, ui in zip(f, u[cols]):
        k = w/ui
        seg = np.where(b > a, (np.exp(-1j*k*b)-np.exp(-1j*k*a))/(-1j*k), 0.0)
        out.append(fi*seg/dz)
    return np.concatenate(out)


FIELD_CASE = Case('msr_2g_flowing', 'channel', 'U1', nx=12, nz=10, xmesh='graded')


def _field_setup():
    case = FIELD_CASE
    sys2 = build(case)
    dets = [det_patch(f'R{k}', 'right', z-2.5, z+2.5, groups=(1.0, 0.0)) for k, z in
            enumerate(ZK[:4])]+[det_incore('ic', 'point', x=50.0, lo=40.0, hi=60.0,
                                           groups=(1.0, 1.0), normalization='own')]
    tr = modal.transverse_window(27.0, 63.0)
    e = case.edges()
    f = my_overlap(e, 27.0, 63.0)/np.diff(e)
    cols = np.flatnonzero(f > 0)
    assert 0 < f[cols].min() < 1 and f[cols].max() == 1.0
    return case, sys2, dets, tr, cols, f[cols]


def test_field_cells_and_local_white():
    """local white: Sigma_P = diag(sigma^2 f_i/V_ik); S_y = K Sigma K^H,
    exactly Hermitian; check_cell_covariance's rule on Sigma_P."""
    case, sys2, dets, tr, cols, f = _field_setup()
    c2, f2 = fv2d.field_cells(sys2, tr)
    assert np.array_equal(c2, cols) and np.abs(f2-f).max() <= 1e-15
    sig2 = 2.5
    lw = fv2d.local_white(sys2, tr, sig2)
    V = np.outer(np.diff(case.edges()), np.diff(case.zedges()))
    diag = (sig2*f[:, None]/V[cols]).ravel()
    assert np.abs(lw.diagonal-diag).max() <= 1e-15*diag.max()
    noise_field.check_cell_covariance(lw.matrix(1.0)[None])
    specs = void_specs(sys2, 1.0, 0.0, 0.0)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    om = (0.8, 15.0)
    res = fv2d.field_csd(sys2, [d for d, _ in dets], terms, tr, lw, om)
    S = res['S_y']
    for k, w in enumerate(om):
        E = my_element(case, sys2, [s for _, s in dets], specs, w)[:, cols, :].reshape(
            len(dets), -1)
        ref = (E*diag[None, :])@E.conj().T
        assert relmax(S[k], ref) <= 1e-10
    assert np.array_equal(S, S.conj().transpose(0, 2, 1))
    spectra.check_csd(S)
    # an explicit covariance equal to local white's matrix gives its CSD
    ex = noise_field.explicit_covariance(np.diag(diag).astype(complex))
    res2 = fv2d.field_csd(sys2, [d for d, _ in dets], terms, tr, ex, om)
    assert np.abs(res2['S_y']-S).max() <= 1e-13*np.abs(S).max()
    assert np.array_equal(res2['S_y'], res2['S_y'].conj().transpose(0, 2, 1))


def test_explicit_covariance_cell_order():
    """An explicit non-diagonal covariance over the set's cells, ordered
    column by column (each column's axial cells ascending)."""
    case, sys2, dets, tr, cols, f = _field_setup()
    n = cols.size*case.nz
    rng = np.random.default_rng(11)
    Z = rng.standard_normal((n, n))+1j*rng.standard_normal((n, n))
    M = Z@Z.conj().T/n
    M = 0.5*(M+M.conj().T)
    ex = noise_field.explicit_covariance(M)
    specs = void_specs(sys2, 1.0, 0.5, 1.0)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.5, c_r=1.0)
    w = 4.0
    res = fv2d.field_csd(sys2, [d for d, _ in dets], terms, tr, ex, (w,))
    E = my_element(case, sys2, [s for _, s in dets], specs, w)[:, cols, :].reshape(
        len(dets), n)
    ref = E@ex.matrix(w)@E.conj().T
    assert relmax(res['S_y'][0], ref) <= 1e-10
    assert np.array_equal(res['S_y'], res['S_y'].conj().transpose(0, 2, 1))


@pytest.mark.parametrize('window', [None, (30.0, 70.0)])
def test_propagating_rank_one(window):
    """Rank 1 at ell = inf: w_(i,k) = f_i (1/dz_k) int exp(-i omega z/u_i)
    over the cell's part of the window, each column at its own speed (U1);
    S_y = S_in m m^H bit for bit, m = K_T w."""
    case, sys2, dets, tr, cols, f = _field_setup()
    S_in = 2.5
    pc = fv2d.propagating(sys2, tr, S_in, window=window)
    win = (0.0, H) if window is None else window
    u = case.speeds()
    assert len(set(u[cols].tolist())) == cols.size
    for w in (0.6, 20.0):
        mine = my_prop_factor(case, cols, f, u, w, win)
        got = pc.factor(w)
        assert np.abs(got-mine).max() <= 1e-14*np.abs(mine).max()
    specs = void_specs(sys2, 1.0, 0.0, 0.0)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    om = (0.6, 20.0)
    res = fv2d.field_csd(sys2, [d for d, _ in dets], terms, tr, pc, om)
    S, m = res['S_y'], res['rank1_factor']
    assert res['rank1_level'] == S_in
    for k, w in enumerate(om):
        E = my_element(case, sys2, [s for _, s in dets], specs, w)[:, cols, :].reshape(
            len(dets), -1)
        mm = E@my_prop_factor(case, cols, f, u, w, win)
        assert relmax(m[k], mm) <= 1e-10
        assert relmax(S[k], S_in*np.outer(mm, mm.conj())) <= 1e-10
        assert np.array_equal(S[k], S_in*np.outer(m[k], m[k].conj()))
    assert np.abs(S-S.conj().transpose(0, 2, 1)).max() <= 1e-15*np.abs(S).max()
    spectra.check_csd(S)
    # a scalar carrier speed (the mean) differs at this omega
    pm = fv2d.propagating(sys2, tr, S_in, u_p=float(u.mean()), window=window)
    assert np.abs(pm.factor(20.0)-pc.factor(20.0)).max() >= 1e-3*np.abs(pc.factor(20.0)).max()


def my_sigma1d(zedges, k, ell, window, n_gl=24):
    """Own cell averages (n_z, n_z) of exp(-i k (z1 - z2)) exp(-|z1 - z2|/ell)
    over the parts of cells k, m inside the window, divided by the full
    widths dz_k dz_m, by Gauss-Legendre: an off-diagonal pair as the
    product of two 1-D integrals (z1 < z2: exp(a z1) exp(-a z2), a = 1/ell
    - i k; z1 > z2: b = 1/ell + i k), the diagonal through t = z1 - z2 as
    int_0^L (L - t)(exp(-b t) + exp(-a t)) dt."""
    x, wq = np.polynomial.legendre.leggauss(n_gl)
    lo, hi = window
    a_ = np.clip(zedges[:-1], lo, hi)
    b_ = np.clip(zedges[1:], lo, hi)
    dz = np.diff(zedges)
    n = dz.size

    def gl(fn, p, q):
        t = 0.5*(q-p)*x+0.5*(q+p)
        return 0.5*(q-p)*np.sum(wq*fn(t))

    al = 1.0/ell-1j*k
    be = 1.0/ell+1j*k
    S = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            if b_[i] <= a_[i] or b_[j] <= a_[j]:
                continue
            c = a_[i]
            if i < j:
                v = gl(lambda z: np.exp(al*(z-c)), a_[i], b_[i]) * \
                    gl(lambda z: np.exp(-al*(z-c)), a_[j], b_[j])
            elif i > j:
                v = gl(lambda z: np.exp(-be*(z-c)), a_[i], b_[i]) * \
                    gl(lambda z: np.exp(be*(z-c)), a_[j], b_[j])
            else:
                L = b_[i]-a_[i]
                v = gl(lambda t: (L-t)*(np.exp(-be*t)+np.exp(-al*t)), 0.0, L)
            S[i, j] = v/(dz[i]*dz[j])
    return S


@pytest.mark.parametrize('window', [None, (33.0, 71.5)])
def test_propagating_finite_ell(window):
    """Finite ell (one carrier speed over the set): Sigma_P[(a, k), (b, m)] =
    S_in f_a f_b Sigma_1d[k, m] (cells column by column), the 1-D cell
    averages own; S_y = K Sigma_P K^H against the own element kernels;
    per-column speeds at finite ell refused (U1)."""
    case, sys2, dets, tr, cols, f = _field_setup()
    assert np.ptp(f) > 0.1
    S_in, ell, up = 2.5, 25.0, 17.0
    win = (0.0, H) if window is None else window
    pc = fv2d.propagating(sys2, tr, S_in, u_p=up, ell=ell, window=window)
    assert not pc.rank_one and pc.n_cells == cols.size*case.nz
    om = (0.6, 6.0)
    sig = {}
    for w in om:
        S1 = S_in*my_sigma1d(case.zedges(), w/up, ell, win)
        sig[w] = np.kron(np.outer(f, f), S1)
        assert relmax(pc.matrix(w), sig[w]) <= 1e-12, w
    specs = void_specs(sys2, 1.0, 0.0, 0.0)
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    res = fv2d.field_csd(sys2, [d for d, _ in dets], terms, tr, pc, om)
    S = res['S_y']
    assert res['rank1_factor'] is None and res['rank1_level'] is None
    for k, w in enumerate(om):
        E = my_element(case, sys2, [s for _, s in dets], specs, w)[:, cols, :].reshape(
            len(dets), -1)
        assert relmax(S[k], E@sig[w]@E.conj().T) <= 1e-10, w
    assert np.array_equal(S, S.conj().transpose(0, 2, 1))
    spectra.check_csd(S)
    with pytest.raises(ValueError):
        fv2d.propagating(sys2, tr, S_in, ell=ell, window=window)


@pytest.mark.parametrize('per,sides,factor', [('rad/s', 'one', 2.0*math.pi),
                                              ('Hz', 'two', 2.0),
                                              ('rad/s', 'two', 4.0*math.pi)])
def test_input_density_conventions(per, sides, factor):
    """A density given per rad/s (x 2 pi) or two-sided (x 2) is stored
    one-sided per Hz: local white's diagonal and S_y, and the propagating
    level and S_y, scale by the factor."""
    case, sys2, dets, tr, cols, f = _field_setup()
    sig2 = 2.5
    V = np.outer(np.diff(case.edges()), np.diff(case.zedges()))
    diag = (factor*sig2*f[:, None]/V[cols]).ravel()
    lw = fv2d.local_white(sys2, tr, sig2, per=per, sides=sides)
    assert np.abs(lw.diagonal-diag).max() <= 4e-15*diag.max()
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    D = [d for d, _ in dets]
    om = (2.0,)
    S0 = fv2d.field_csd(sys2, D, terms, tr, fv2d.local_white(sys2, tr, sig2), om)['S_y']
    S = fv2d.field_csd(sys2, D, terms, tr, lw, om)['S_y']
    assert relmax(S, factor*S0) <= 1e-13
    pc = fv2d.propagating(sys2, tr, sig2, per=per, sides=sides)
    assert abs(pc.level-factor*sig2) <= 4e-15*factor*sig2
    P0 = fv2d.field_csd(sys2, D, terms, tr, fv2d.propagating(sys2, tr, sig2), om)['S_y']
    P = fv2d.field_csd(sys2, D, terms, tr, pc, om)['S_y']
    assert relmax(P, factor*P0) <= 1e-13


def test_propagating_flag_reads_the_slowest_column():
    """propagating_unverified with a fission term: omega above the N5 bound
    sqrt(2 lambda u eps/dz) of the SLOWEST column of the set (eps = 2e-2,
    lambda the smallest decay constant). U1, 1024 axial cells (no mesh
    flag), omega between the slowest and the fastest column's bounds:
    flagged; without the fission term: not flagged."""
    case = Case('msr_1g_flowing', 'channel', 'U1', nx=4, nz=1024)
    sys2 = build(case)
    u = case.speeds()
    med, pre = case.medium()
    lam = min(float(p['lambda']) for p in pre)
    dz = H/case.nz
    res_slow = math.sqrt(2.0*lam*u.min()*2e-2/dz)
    res_fast = math.sqrt(2.0*lam*u.max()*2e-2/dz)
    assert res_fast > 1.2*res_slow
    om = (0.5*res_slow, math.sqrt(res_slow*res_fast), 2.0*res_fast)
    tr = modal.transverse_window(0.0, W)
    pc = fv2d.propagating(sys2, tr, 1.0)
    D = [modal.PatchDetector('R', 'right', 45.0, 55.0)]
    r = fv2d.field_csd(sys2, D, fv2d.void_terms(sys2, c_a=1.0, c_f=1.0, c_r=0.0), tr, pc, om)
    assert r['propagating_unverified'].tolist() == [False, True, True]
    rec = r['propagating_verification']['advected_omega_res']
    assert abs(rec['u_cm_s']-u.min()) <= 1e-14*u.min()
    assert abs(rec['omega_res_rad_s']-res_slow) <= 1e-13*res_slow
    r0 = fv2d.field_csd(sys2, D, fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0), tr, pc, om)
    assert r0['propagating_unverified'].tolist() == [False, False, False]


def test_field_csd_refuses_another_set():
    case, sys2, dets, tr, cols, f = _field_setup()
    lw = fv2d.local_white(sys2, modal.transverse_window(10.0, 30.0), 1.0)
    with pytest.raises(ValueError):
        fv2d.field_csd(sys2, [d for d, _ in dets], fv2d.void_terms(sys2), tr, lw, (1.0,))
    with pytest.raises(ValueError):
        fv2d.field_cells(sys2, modal.transverse_point(30.0))


# ---------------------------------------------------------------------------
# G7b.0: discrete separation (own mode sum)
# ---------------------------------------------------------------------------

class _State:
    """A phi0/c0/nu_scale holder for the own forcings of the mode sum."""

    def __init__(self, phi0, c0, s):
        self.phi0, self.c0, self.nu_scale = phi0, c0, s


@functools.lru_cache(maxsize=None)
def own_phi0(case: Case):
    """The own critical state of the 2-D system at uniform u: sin(pi (i +
    1/2)/n_x) times the own 1-D eigenvector of the axial block with
    sigma_a + D mu_1 (dense eig, then 200 power steps), unit production
    at the own 1-D scale."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    nx, nz = case.nx, case.nz
    dx = W/nx
    mu1 = 4.0/dx**2*math.sin(math.pi/(2*nx))**2
    zm = slab_1d(H, nz)
    loop = TAU if case.inlet == 'channel' else None
    sa = g['sigma_a']+g['D']*mu1
    A0 = column_block(med, pre, zm, 20.0, loop, case.r, sa, 0.0*g['nu_sigma_f'], 0.0)
    A1 = column_block(med, pre, zm, 20.0, loop, case.r, sa, g['nu_sigma_f'], 0.0)
    A0d = A0.toarray().real
    Fd = (A0-A1).toarray().real
    w, V = sla.eig(sla.solve(A0d, Fd))
    j = int(np.argmax(w.real))
    x = V[:, j].real
    x = x/x[np.argmax(np.abs(x))]
    lu = sla.lu_factor(A0d)
    k = float(w[j].real)
    for _ in range(200):
        y = sla.lu_solve(lu, Fd@x)
        m = int(np.argmax(np.abs(y)))
        k = float(y[m]/x[m])
        x = y/y[m]
    X = x.reshape(G+C, nz)
    sx = np.sin(math.pi*(np.arange(nx)+0.5)/nx)
    phi = sx[None, :, None]*X[:G][:, None, :]
    c = sx[None, :, None]*X[G:][:, None, :]
    s = 1.0/k
    P = sum(s*g['nu_sigma_f'][gg]*np.sum(phi[gg])*dx*(H/nz) for gg in range(G))
    return phi/P, c/P, s


def mode_sum_kernel(case: Case, s, state, src_specs, det_specs, omega):
    """K (D, S) at omega: sum over the n_x discrete sine modes of 1-D FV
    solves with sigma_a + D mu_p at the scale s."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    F = G+C
    nx, nz = case.nx, case.nz
    dx = W/nx
    zm = slab_1d(H, nz)
    loop = TAU if case.inlet == 'channel' else None
    i = np.arange(nx)+0.5
    R = np.array([my_row(case, d) for d in det_specs]).reshape(len(det_specs), nx, F, nz)
    B = np.array([my_forcing(case, state, sp_, omega) for sp_ in src_specs]).reshape(
        len(src_specs), nx, F, nz)
    K = np.zeros((len(det_specs), len(src_specs)), dtype=complex)
    for p in range(1, nx+1):
        v = np.sin(p*math.pi*i/nx)
        n2 = float(v@v)
        mu = 4.0/dx**2*math.sin(p*math.pi/(2*nx))**2
        Ap = column_block(med, pre, zm, 20.0, loop, case.r, g['sigma_a']+g['D']*mu,
                          s*g['nu_sigma_f'], omega)
        bp = np.einsum('i,sifk->sfk', v, B).reshape(len(src_specs), F*nz).T/n2
        yp = spla.splu(sp.csc_matrix(Ap)).solve(np.ascontiguousarray(bp))
        Rp = np.einsum('i,difk->dfk', v, R).reshape(len(det_specs), F*nz)
        K += Rp@yp
    return K


def _g0_cases(n):
    return tuple(Case(m, inlet, 'U0', nx=n, nz=n) for m in MEDIA for inlet in ('open',
                                                                            'channel'))


@pytest.mark.parametrize('case', _g0_cases(16), ids=lambda c: f'{c.name}-{c.inlet}')
def test_g7b0_discrete_separation_16(case, record_property):
    """G7b.0 at 16^2 (default; the card's mesh is 32^2, opt-in)."""
    _g0(case, record_property)


@pytest.mark.skipif(not FULL, reason='G7b.0 at 32^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('case', _g0_cases(32), ids=lambda c: f'{c.name}-{c.inlet}')
def test_g7b0_discrete_separation_32(case, record_property):
    """G7b.0 (gate): fv2d (adjoint) against the own sum over the n_x
    discrete modes, U0, open and channel, media, 32^2, Omega_5: e <=
    max(1e-12, 10 kappa_1 eps) per (detector, source, omega), kappa_1 the
    1-norm condition number of the 2-D block from its dense inverse."""
    _g0(case, record_property)


def _g0(case, record_property):
    sys2 = build(case)
    G = sys2.G
    phi, c, s1 = own_phi0(case)
    assert abs(s1/sys2.nu_scale-1.0) <= 1e-12
    state = _State(phi, c, sys2.nu_scale)
    dets = g0_detectors(G)
    srcs = [('ext', ext_spec(G)), ('abs', abs_spec(G))]
    worst, ratio = 0.0, 0.0
    for w in OMEGA_5:
        A = my_block(case, sys2.nu_scale, w).toarray()
        kappa = float(np.abs(A).sum(axis=0).max()*np.abs(sla.inv(A)).sum(axis=0).max())
        bound = max(1e-12, 10.0*kappa*EPS)
        ref = mode_sum_kernel(case, sys2.nu_scale, state, [s_ for _, s_ in srcs],
                              [d for _, d in dets], w)
        got = fv2d.kernel(sys2, [src_obj(n, s_) for n, s_ in srcs], [d for d, _ in dets],
                          (w,))['K'][0]
        e = float(rel(got, ref).max())
        record_property(f'e_omega_{w:g}', e)
        record_property(f'bound_omega_{w:g}', bound)
        worst = max(worst, e)
        ratio = max(ratio, e/bound)
        assert e <= bound, (w, e, bound)
    record_property('e_max', worst)
    record_property('e_over_bound_max', ratio)


# ---------------------------------------------------------------------------
# G7b.2: adjoint = forward
# ---------------------------------------------------------------------------

def g1_detectors(G, xs=(20.0, 50.0), centre=None):
    """G7b.1's set: six right patches (5 cm at z_k) and in-core 5 cm windows
    at z_k at x in {20, 50}; 2-G weights (1, 0) and (1, 1). centre: a map
    x -> the transverse point actually used (G7b.1's ruling)."""
    weights = [None] if G == 1 else [(1.0, 0.0), (1.0, 1.0)]
    out = []
    for wi, gw in enumerate(weights):
        for k, z in enumerate(ZK):
            out.append(('patch',) + det_patch(f'R_z{k}_w{wi}', 'right', z-2.5, z+2.5,
                                              groups=gw))
            for x in xs:
                xp = x if centre is None else centre[x]
                out.append(('incore',) + det_incore(f'ic{x:g}_z{k}_w{wi}', 'point', x=xp,
                                                     lo=z-2.5, hi=z+2.5, groups=gw))
    return out


G2_DEFAULT = tuple(Case(m, inlet, 'U1', nx=16, nz=16) for m in MEDIA
                   for inlet in ('open', 'channel', 'mixed'))
G2_FULL = tuple(Case(m, inlet, 'U1', nx=128, nz=128) for m in MEDIA
                for inlet in ('open', 'channel', 'mixed'))


def _g2(case, record_property):
    sys2 = build(case)
    dets = g1_detectors(sys2.G)
    src = [src_obj('ext', ext_spec(sys2.G))]
    a = fv2d.kernel(sys2, src, [d for _, d, _ in dets], OMEGA_A3, method='adjoint')
    f = fv2d.kernel(sys2, src, [d for _, d, _ in dets], OMEGA_A3, method='forward')
    e = float(rel(a['K'], f['K']).max())
    record_property('e_max', e)
    assert e <= 1e-10


@pytest.mark.parametrize('case', G2_DEFAULT, ids=lambda c: f'{c.name}-{c.inlet}')
def test_g7b2_adjoint_equals_forward_16(case, record_property):
    """G7b.2 at 16^2 (default; the card's mesh is 128^2, opt-in)."""
    _g2(case, record_property)


@pytest.mark.skipif(not FULL, reason='G7b.2 at 128^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('case', G2_FULL, ids=lambda c: f'{c.name}-{c.inlet}')
def test_g7b2_adjoint_equals_forward_128(case, record_property):
    """G7b.2 (gate): U1, every inlet, media, 128^2, Omega_A3: e <= 1e-10."""
    _g2(case, record_property)


# ---------------------------------------------------------------------------
# G7b.3: the mixed loop is Moebius in its gain
# ---------------------------------------------------------------------------

def _g3(case, record_property):
    sys2 = build(case)
    G = sys2.G
    dets = [d for d, _ in g0_detectors(G)]
    srcs = [src_obj('ext', ext_spec(G)), src_obj('abs', abs_spec(G))]
    lam = case.medium()[1][0]['lambda']
    assert case.speeds().std() > 0 or case.profile == 'U0'
    fit = (0.0, 0.5, 0.9*np.exp(1j*math.pi/3))
    worst = 0.0
    for w in OMEGA_5:
        def K(h, w=w):
            return fv2d.kernel(sys2, srcs, dets, (w,), inlet_gain=h)['K'][0]
        K0, K1, K2 = (K(h) for h in fit)
        h1, h2 = fit[1], fit[2]
        c = ((K1-K0)/h1-(K2-K0)/h2)/(K2-K1)
        b = (K1-K0)/h1+c*K1
        hw = case.r*np.exp(-(lam+1j*w)*TAU)
        for h in (hw, -0.7, 0.3j):
            pred = (K0+b*h)/(1.0+c*h)
            e = float(rel(pred, K(h)).max())
            worst = max(worst, e)
            assert e <= 1e-10, (w, h, e)
        # the default gain is h(omega)
        assert rel(fv2d.kernel(sys2, srcs, dets, (w,))['K'][0], K(hw)).max() <= 1e-12
    record_property('e_max', worst)


G3_DEFAULT = tuple(Case(m, 'mixed', prof, nx=16, nz=16) for m in MEDIA for prof in ('U0', 'U1'))
G3_FULL = tuple(Case(m, 'mixed', prof, nx=64, nz=64) for m in MEDIA for prof in ('U0', 'U1'))


@pytest.mark.parametrize('case', G3_DEFAULT, ids=lambda c: f'{c.name}-{c.profile}')
def test_g7b3_mixed_loop_moebius_16(case, record_property):
    """G7b.3 at 16^2 (default; the card's mesh is 64^2, opt-in)."""
    _g3(case, record_property)


@pytest.mark.skipif(not FULL, reason='G7b.3 at 64^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('case', G3_FULL, ids=lambda c: f'{c.name}-{c.profile}')
def test_g7b3_mixed_loop_moebius_64(case, record_property):
    """G7b.3 (gate): mixed inlet, U0 and U1, media, 64^2, Omega_5: the
    Moebius fit from h in {0, 0.5, 0.9 e^(i pi/3)} predicts K at h(omega),
    -0.7 and 0.3i within 1e-10."""
    _g3(case, record_property)


# ---------------------------------------------------------------------------
# G7b.4: manufactured solution, non-uniform u
# ---------------------------------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def gl_means(fn, edges):
    """Cell means of fn over each cell by 8-point Gauss-Legendre."""
    a, b = edges[:-1], edges[1:]
    m, h = 0.5*(a+b), 0.5*(b-a)
    x = m[:, None]+h[:, None]*_GL_X[None, :]
    return 0.5*np.sum(_GL_W[None, :]*fn(x), axis=1)


K_X = math.pi/W
K_Z = math.pi/H


def _A(x):
    return np.sin(K_X*x)*(1.0+0.5*x/W)


def _A2(x):
    return -K_X**2*np.sin(K_X*x)*(1.0+0.5*x/W)+2.0*K_X*(0.5/W)*np.cos(K_X*x)


def _B(z):
    return np.sin(K_Z*z)


def _B2(z):
    return -K_Z**2*np.sin(K_Z*z)


def _c1(x):
    return np.sin(K_X*x)


def _c2(z):
    return 1.0+z/H


def _one(z):
    return np.ones_like(z)


def mms_problem(case: Case, sys2, omega):
    """(source_n, source_c, source_inlet, phi*, C*): the own manufactured
    solution phi_g* = (g + 1) sin(pi x/W) sin(pi z/H)(1 + 0.5 x/W), C_c* =
    sin(pi x/W)(1 + z/H) (every family), the cell means of the continuous
    operator by 8 x 8 Gauss-Legendre (separable: a product of 1-D means),
    the inlet additions from the exact face values."""
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    beta, chid, lam = family_arrays(pre, G)
    xe, ze = case.edges(), case.zedges()
    A, A2, c1 = gl_means(_A, xe), gl_means(_A2, xe), gl_means(_c1, xe)
    B, B2, c2 = gl_means(_B, ze), gl_means(_B2, ze), gl_means(_c2, ze)
    dz_c2 = gl_means(_one, ze)/H
    u = case.speeds()
    nsf = sys2.nu_scale*g['nu_sigma_f']
    AB = np.outer(A, B)
    lapAB = np.outer(A2, B)+np.outer(A, B2)
    C1C2 = np.outer(c1, c2)
    phi = np.array([(gg+1)*AB for gg in range(G)])
    Cs = np.array([C1C2 for _ in range(C)])
    S = g['scatter']
    out = S.sum(axis=0)-np.diag(S)
    bh = beta.sum(axis=0)
    sn = np.zeros((G, case.nx, case.nz), dtype=complex)
    for gg in range(G):
        sn[gg] = ((1j*omega/g['v'][gg]+g['sigma_a'][gg]+out[gg])*phi[gg]
                  - g['D'][gg]*(gg+1)*lapAB)
        for h in range(G):
            if h != gg:
                sn[gg] -= S[gg, h]*phi[h]
            sn[gg] -= g['chi'][gg]*(1.0-bh[h])*nsf[h]*phi[h]
        for c in range(C):
            sn[gg] -= chid[c, gg]*lam[c]*Cs[c]
    sc = np.zeros((C, case.nx, case.nz), dtype=complex)
    for c in range(C):
        sc[c] = (1j*omega+lam[c])*Cs[c]+u[:, None]*np.outer(c1, dz_c2)
        for h in range(G):
            sc[c] -= beta[c, h]*nsf[h]*phi[h]
    q = np.zeros((C, case.nx), dtype=complex)
    for c in range(C):
        if case.inlet == 'open':
            q[c] = c1*_c2(0.0)
        else:
            taus = case.taus()
            hh = case.r*np.exp(-(lam[c]+1j*omega)*taus)
            if case.inlet == 'channel':
                q[c] = c1*_c2(0.0)-hh*c1*_c2(H)
            else:
                w = my_mixed_weights(case)
                q[c] = c1*_c2(0.0)-hh[0]*np.sum(w*c1*_c2(H))
    return sn, sc, q, phi, Cs


def mms_errors(case: Case, omega):
    sys2 = build(case)
    sn, sc, q, phi, Cs = mms_problem(case, sys2, omega)
    out = fv2d.solve(sys2, omega, source_n=sn, source_c=sc, source_inlet=q)
    e = {f'phi{gg}': relmax(out['phi'][gg], phi[gg]) for gg in range(sys2.G)}
    e.update({f'C{c}': relmax(out['c'][c], Cs[c]) for c in range(sys2.C)})
    return e


def order_items(e_c, e_m, e_f, floor):
    """The 7E order reading: (judged, p, monotone)."""
    p = math.log2(e_m/e_f)
    return e_m >= floor, p, (e_c > e_m > e_f)


MMS_CONFIGS = tuple((m, inlet) for m in MEDIA for inlet in ('open', 'channel', 'mixed'))


def _mms_case(m, inlet, nx, nz):
    return Case(m, inlet, 'U1', nx=nx, nz=nz, r=(0.9 if inlet == 'mixed' else 1.0),
                nu_factor=0.9)


def _g4(m, inlet, meshes, omegas, record_property, fields=None, p_min=0.9):
    judged = 0
    for w in omegas:
        es = [mms_errors(_mms_case(m, inlet, nx, nz), w) for nx, nz in meshes]
        for key in es[0]:
            if fields is not None and key not in fields:
                continue
            ok, p, mono = order_items(es[0][key], es[1][key], es[2][key], 1e-6)
            record_property(f'{key}_omega_{w:g}', [es[0][key], es[1][key], es[2][key], p])
            if ok:
                judged += 1
                assert mono and p >= p_min, (key, w, [x[key] for x in es], p)
    return judged


@pytest.mark.parametrize('m,inlet', MMS_CONFIGS)
def test_g7b4_manufactured_16_32_64(m, inlet, record_property):
    """G7b.4 proxy at 16^2/32^2/64^2 (default; not the card's gate, which is
    opt-in at 64^2, 128^2, 256^2): monotone errors and p >= 0.8 per (field,
    configuration, omega) judged where e(mid) >= 1e-6, omega in {0, 1, 100}
    rad/s, C at omega = 100 excluded (judged on its own axial meshes, owner
    ruling; opt-in). The manufactured C* is about 1e3 times the natural
    precursor level, so the first-order upwind error of C enters phi
    through lambda C* (p 0.87-0.91 on this ladder at omega = 1)."""
    meshes = ((16, 16), (32, 32), (64, 64))
    n = _g4(m, inlet, meshes, (0.0, 1.0), record_property, p_min=0.8)
    n += _g4(m, inlet, meshes, (100.0,), record_property,
             fields=[f'phi{g}' for g in range(2)], p_min=0.8)
    assert n >= 1


@pytest.mark.skipif(not FULL, reason='G7b.4 at 64^2/128^2/256^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('m,inlet', MMS_CONFIGS)
def test_g7b4_manufactured_full(m, inlet, record_property):
    """G7b.4 (gate, as ruled): U1, the three inlets, media, nu at 0.9 x the
    own critical scale; omega in {0, 1, 100}; p >= 0.9 per (field,
    configuration, omega) on 64^2/128^2/256^2, except C at omega = 100 on
    16 columns x 1024/2048/4096 axial cells; e(256^2) recorded."""
    meshes = ((64, 64), (128, 128), (256, 256))
    _g4(m, inlet, meshes, (0.0, 1.0), record_property)
    _g4(m, inlet, meshes, (100.0,), record_property, fields=[f'phi{g}' for g in range(2)])
    assert _g4(m, inlet, ((16, 1024), (16, 2048), (16, 4096)), (100.0,), record_property,
               fields=['C0']) == 1


# ---------------------------------------------------------------------------
# G7b.1: uniform u against modal's exact route (read at the column centre)
# ---------------------------------------------------------------------------

C4P = tuple((m, inlet) for m in MEDIA for inlet in ('channel', 'open'))


def column_centres(n, xs=(20.0, 50.0)):
    e = uniform_edges(n)
    out = {}
    for x in xs:
        c = my_detector_column(e, x)
        out[x] = 0.5*(e[c]+e[c+1])
    return out


@functools.lru_cache(maxsize=None)
def modal_sys(m, inlet, n):
    med, pre = material(m)
    return modal.modal_system(W, slab_1d(H, n), med, pre, TAU if inlet == 'channel' else None,
                              1.0, verified_band_rad_s=BAND, name=f'{m}-{inlet}')


def g1_errors(m, inlet, n, omegas, zsel=None):
    """{class: (F,) class-maximum e} of fv2d against modal.exact_kernel
    (n_modes 128, the same axial mesh), in-core detectors of the reference
    at the centre of the column fv2d reads; zsel: a subset of the z_k
    indices (all by default)."""
    sys2 = build(Case(m, inlet, 'U0', nx=n, nz=n))
    G = sys2.G
    keep = (lambda d: True) if zsel is None else \
        (lambda d: any(f'_z{k}_' in d[1].name for k in zsel))
    dets = [d for d in g1_detectors(G) if keep(d)]
    dref = [d for d in g1_detectors(G, centre=column_centres(n)) if keep(d)]
    assert [d.name for _, d, _ in dets] == [d.name for _, d, _ in dref]
    src = [src_obj('ext', ext_spec(G))]
    K = fv2d.kernel(sys2, src, [d for _, d, _ in dets], omegas)['K'][:, :, 0]
    R = modal.exact_kernel(modal_sys(m, inlet, n), src, [d for _, d, _ in dref], omegas,
                           n_modes=128)['K'][:, :, 0]
    e = rel(K, R)
    cls = np.array([c for c, _, _ in dets])
    return {c: e[:, cls == c].max(axis=1) for c in ('patch', 'incore')}


@pytest.mark.parametrize('m,inlet', [C4P[0], C4P[3]])
def test_g7b1_proxy_32_64(m, inlet, record_property):
    """G7b.1 proxy (default; not the card's gate): U0 at 32^2 and 64^2,
    omega in {1, 100} rad/s, the detectors at z_2 and z_5, class maxima:
    e(64^2) <= 6e-2 and e(32^2) > e(64^2) (the full set opt-in)."""
    om = (1.0, 100.0)
    e32 = g1_errors(m, inlet, 32, om, zsel=(1, 4))
    e64 = g1_errors(m, inlet, 64, om, zsel=(1, 4))
    for c in e32:
        record_property(f'{c}_e32', e32[c].tolist())
        record_property(f'{c}_e64', e64[c].tolist())
        assert np.all(e64[c] <= 6e-2), (c, e64[c])
        assert np.all(e32[c] > e64[c]), (c, e32[c], e64[c])


# The owner's ruling of 2026-11-12 ("Add a 512^2 mesh"): the order of the
# four channel-inlet items at omega = 10^-0.5 rad/s (1-G and 2-G, patch and
# in-core) is judged on 128^2/256^2/512^2 (bound 2e-2 on e(256^2), p >= 0.9);
# the other 132 items on 64^2/128^2/256^2 (original: every item on
# 64^2/128^2/256^2; first reading on the card's z_k: p 0.832-0.857 on those
# four).
RULED_512_OMEGA = 2                     # OMEGA_A3[2] = 10^-0.5 rad/s
RULED_512_INLET = 'channel'


def g1_judge(e_c, e_m, e_f):
    """(ok, p) of one G7b.1 item on the meshes (coarse, middle, fine):
    e_f <= 2e-2 and, where e_m >= 1e-4, e_c > e_m > e_f and p =
    log2(e_m/e_f) >= 0.9."""
    p = float(np.log2(e_m/e_f))
    ok = e_f <= 2e-2 and (e_m < 1e-4 or (e_c > e_m > e_f and p >= 0.9))
    return bool(ok), p


@pytest.mark.skipif(not FULL, reason='G7b.1 at 64^2/128^2/256^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('m,inlet', C4P)
def test_g7b1_against_modal_exact(m, inlet, record_property):
    """G7b.1 (gate, as ruled): U0, C4', 64^2/128^2/256^2, Omega_A3;
    modal.exact_kernel (n_modes 128) read at the centre of the column fv2d
    reads; per (configuration, detector class, omega) at the class
    maximum: e(256^2) <= 2e-2 and, where e(128^2) >= 1e-4, e monotone and
    p = log2(e(128)/e(256)) >= 0.9. The channel items at omega = 10^-0.5
    are judged here on the bound only, their order on 128^2/256^2/512^2
    by test_g7b1_ruled_512 (their 64/128/256 order is recorded). Every
    item of both classes is recorded before any assertion."""
    es = [g1_errors(m, inlet, n, OMEGA_A3) for n in (64, 128, 256)]
    bad = []
    for c in ('patch', 'incore'):
        e64, e128, e256 = (x[c] for x in es)
        record_property(f'{c}_e64', e64.tolist())
        record_property(f'{c}_e128', e128.tolist())
        record_property(f'{c}_e256', e256.tolist())
        record_property(f'{c}_p', np.log2(e128/e256).tolist())
        for i, w in enumerate(OMEGA_A3):
            ok, p = g1_judge(e64[i], e128[i], e256[i])
            if inlet == RULED_512_INLET and i == RULED_512_OMEGA:
                ok = bool(e256[i] <= 2e-2)
            if not ok:
                bad.append((c, w, float(e256[i]), p))
    assert not bad, bad


@pytest.mark.skipif(not FULL, reason='G7b.1 ruled items on 128^2/256^2/512^2: '
                                     'MSRNOISE_ST_P7B_FULL=1 (2-G 512^2 ~21 GB)')
@pytest.mark.parametrize('m', MEDIA)
def test_g7b1_ruled_512(m, record_property):
    """G7b.1, the owner's 512^2 ruling: channel inlet, omega = 10^-0.5
    rad/s, patch and in-core classes: e(256^2) <= 2e-2, e(128) > e(256) >
    e(512) and p = log2(e(256)/e(512)) >= 0.9 at the class maximum."""
    om = (OMEGA_A3[RULED_512_OMEGA],)
    es = {n: g1_errors(m, RULED_512_INLET, n, om) for n in (128, 256, 512)}
    bad = []
    for c in ('patch', 'incore'):
        e = [float(es[n][c][0]) for n in (128, 256, 512)]
        ok, p = g1_judge(*e)
        record_property(f'{c}_e128_256_512', e)
        record_property(f'{c}_p', p)
        if not (ok and e[1] >= 1e-4):
            bad.append((c, e, p))
    assert not bad, bad


# ---------------------------------------------------------------------------
# G7b.1 records of record (00runs/spacetime/2026-11-12/p7b-r2; untracked)
# ---------------------------------------------------------------------------

P7B_RECORDS_REL = Path('00runs')/'spacetime'/'2026-11-12'/'p7b-r2'


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@functools.lru_cache(maxsize=None)
def _p7b_records():
    """MSRNOISE_ST_P7B_RECORDS (the p7b-r2 directory), else <this checkout or
    its main checkout>/00runs/spacetime/2026-11-12/p7b-r2 (a linked
    worktree sees the main checkout's records, a standalone clone does
    not); None when a file the tests read is absent."""
    env = os.environ.get('MSRNOISE_ST_P7B_RECORDS')
    cands = [Path(env)] if env else []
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
    cands += [r_/P7B_RECORDS_REL for r_ in roots]
    for c in cands:
        need = [c/k/'g1'/f'{m}-{i}-{n}.npz' for k in ('native', 'haswell') for m in MEDIA
                for i in ('channel', 'open') for n in (64, 128, 256)]
        need += [c/'g1x'/s/f'unit-{m}-channel.npz' for m in MEDIA
                 for s in ('native', Path('haswell')/'gathered-overlap'/'merged')]
        if all(readable_file(p) for p in need):
            return c
    return None


@pytest.fixture
def p7b_records_dir():
    """The p7b-r2 directory, probed at run time; skips when absent."""
    rec = _p7b_records()
    if rec is None:
        pytest.skip('P7b records of record absent '
                    '(00runs/spacetime/2026-11-12/p7b-r2; untracked)')
    return rec


p7b_records = pytest.mark.usefixtures('p7b_records_dir')
G1X_DIRS = {'native': Path('g1x')/'native',
            'haswell': Path('g1x')/'haswell'/'gathered-overlap'/'merged'}


def _rec_g1(kernel, m, inlet, n):
    with np.load(_p7b_records()/kernel/'g1'/f'{m}-{inlet}-{n}.npz', allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _rec_g1x(kernel, m):
    with np.load(_p7b_records()/G1X_DIRS[kernel]/f'unit-{m}-channel.npz',
                 allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _rec_key(name):
    """'pr-z8-w10' -> ('patch', None, k, wi); 'ic20-z25-w1' -> ('incore', 20, k, wi)."""
    kind, z, w = name.split('-')
    k = [int(v) for v in ZK].index(int(z[1:]))
    wi = {'w1': 0, 'w10': 0, 'w11': 1}[w]
    return ('patch', None, k, wi) if kind == 'pr' else ('incore', float(kind[2:]), k, wi)


def _class_max(e, classes):
    return {c: e[..., classes == c].max(axis=-1) for c in ('patch', 'incore')}


@p7b_records
@pytest.mark.parametrize('kernel', ['native', 'haswell'])
def test_g7b1_verdict_from_records(kernel, record_property):
    """G7b.1 as ruled, re-judged from the stored kernels (K, Kref) of the
    runs of record: the card's z_k, the in-core reference at the column
    centre of fv2d's column; 132 items on 64^2/128^2/256^2 pass; the four
    channel items at omega = 10^-0.5 fail the order there (the reason for
    the ruling) and pass on 128^2/256^2/512^2 (g1x), whose 128^2/256^2
    entries equal the 64-256 records of the same kernel."""
    bad, first, ruled = [], [], []
    for m in MEDIA:
        for inlet in ('channel', 'open'):
            recs = {n: _rec_g1(kernel, m, inlet, n) for n in (64, 128, 256)}
            for n, r in recs.items():
                assert np.array_equal(r['omega'], np.array(OMEGA_A3)) or \
                    np.abs(r['omega']/np.array(OMEGA_A3)-1).max() <= 1e-15
                assert {int(z[1:]) for z in (x.split('-')[1] for x in r['names'])} == \
                    {int(v) for v in ZK}
                cen = column_centres(n)
                for name, cl, x in zip(r['names'], r['classes'], r['ref_x']):
                    key = _rec_key(str(name))
                    assert key[0] == cl
                    if cl == 'incore':
                        assert x == cen[key[1]], (n, name, x)
            e = {n: _class_max(np.abs(r['K'][:, :, 0]-r['Kref'][:, :, 0]) /
                               np.abs(r['Kref'][:, :, 0]), r['classes'])
                 for n, r in recs.items()}
            for c in ('patch', 'incore'):
                for i in range(len(OMEGA_A3)):
                    ok, p = g1_judge(e[64][c][i], e[128][c][i], e[256][c][i])
                    if inlet == RULED_512_INLET and i == RULED_512_OMEGA:
                        first.append((m, c, p))
                        assert e[256][c][i] <= 2e-2 and not ok and p < 0.9, (m, c, p)
                    elif not ok:
                        bad.append((m, inlet, c, i, p))
        x = _rec_g1x(kernel, m)
        g = {n: _rec_g1(kernel, m, 'channel', n) for n in (128, 256)}
        assert np.allclose(x['omega'], [OMEGA_A3[RULED_512_OMEGA]], rtol=1e-15, atol=0)
        cls = np.where(x['cls'] == 0, 'patch', 'incore')
        assert np.array_equal(cls, g[128]['classes'])
        for n in (128, 256):
            for a, b in (('K', 'K'), ('R', 'Kref')):
                ref = g[n][b][RULED_512_OMEGA, :, 0]
                assert np.abs(x[f'{a}{n}']-ref).max() <= 1e-12*np.abs(ref).max(), (m, a, n)
        cen = column_centres(512)
        for name, xr in zip(g[128]['names'], x['refx512']):
            key = _rec_key(str(name))
            assert (xr == -1.0) if key[0] == 'patch' else (xr == cen[key[1]]), (name, xr)
        e = {n: _class_max(np.abs(x[f'K{n}']-x[f'R{n}'])/np.abs(x[f'R{n}']), cls)
             for n in (128, 256, 512)}
        for c in ('patch', 'incore'):
            ok, p = g1_judge(e[128][c], e[256][c], e[512][c])
            ruled.append((m, c, p, float(e[512][c])))
            if not (ok and e[256][c] >= 1e-4):
                bad.append((m, 'channel-512', c, p))
    record_property('first_reading_p', first)
    record_property('ruled_512', ruled)
    assert len(first) == 4 and len(ruled) == 4
    assert not bad, bad


@p7b_records
def test_g7b1_record_equals_own_recompute(record_property):
    """The stored 1-G channel kernels at 128^2 and omega = 10^-0.5 (fv2d and
    modal.exact_kernel at the column centre) equal this file's own G7b.1
    construction on the card's z_k, detector by detector."""
    m, n, i = 'msr_1g_flowing', 128, RULED_512_OMEGA
    sys2 = build(Case(m, 'channel', 'U0', nx=n, nz=n))
    dets = g1_detectors(1)
    dref = g1_detectors(1, centre=column_centres(n))
    src = [src_obj('ext', ext_spec(1))]
    om = (OMEGA_A3[i],)
    K = fv2d.kernel(sys2, src, [d for _, d, _ in dets], om)['K'][0, :, 0]
    R = modal.exact_kernel(modal_sys(m, 'channel', n), src, [d for _, d, _ in dref], om,
                           n_modes=128)['K'][0, :, 0]
    mine = {}
    for j, (cl, d, _) in enumerate(dets):
        kind, z, w = d.name.split('_')
        x = None if kind == 'R' else float(kind[2:])
        mine[(cl, x, int(z[1:]), int(w[1:]))] = (K[j], R[j])
    r = _rec_g1('native', m, 'channel', n)
    x1 = _rec_g1x('native', m)
    worst = 0.0
    for j, name in enumerate(r['names']):
        k, rr = mine[_rec_key(str(name))]
        for got, ref in ((r['K'][i, j, 0], k), (r['Kref'][i, j, 0], rr),
                         (x1['K128'][j], k), (x1['R128'][j], rr)):
            worst = max(worst, abs(got-ref)/abs(ref))
    record_property('worst_rel', worst)
    assert worst <= 1e-9, worst


# ---------------------------------------------------------------------------
# G7b.6 (a): space-resolved CSD against modal (512 modes, Kummer)
# ---------------------------------------------------------------------------

def g6a_errors(m, inlet, n, omegas, n_modes=512):
    """Elementwise e of fv2d.field_csd against modal.field_csd (FV route,
    Kummer), the modal CSD rescaled to unit total production (its phi0
    psi_1 phi0_z has production int psi_1 dx x sum_g s nu_sigma_f,g sum_k
    phi0_z dz, computed here)."""
    sys2 = build(Case(m, inlet, 'U0', nx=n, nz=n))
    msys = modal_sys(m, inlet, n)
    G = sys2.G
    weights = [None] if G == 1 else [(1.0, 0.0), (1.0, 1.0)]
    dets = [modal.PatchDetector(f'R_z{k}_w{wi}', 'right', z-2.5, z+2.5, groups=gw)
            for wi, gw in enumerate(weights) for k, z in enumerate(ZK)]
    tr = modal.transverse_window(79.0, 81.0)
    S_in = 1.0
    fv = fv2d.field_csd(sys2, dets, fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0), tr,
                        fv2d.propagating(sys2, tr, S_in), omegas)['S_y']
    ref = modal.field_csd(msys, dets, modal.void_terms(msys, c_a=1.0, c_f=0.0, c_r=0.0), tr,
                          noise_field.propagating(msys.fundamental, S_in), omegas,
                          n_modes=n_modes, kummer=True)['S_y']
    nsf = msys.physical('nu_sigma_f')
    phz = msys.fundamental.phi0
    dz = msys.mesh.cell_widths
    P = (math.sqrt(2.0/W)*2.0*W/math.pi)*sum(nsf[g]*np.sum(phz[g]*dz) for g in range(G))
    ref = ref/P**2
    return np.array([float(rel(fv[k], ref[k]).max()) for k in range(len(omegas))]), \
        np.array([relmax(fv[k], ref[k]) for k in range(len(omegas))])


@pytest.mark.parametrize('m,inlet', C4P)
def test_g7b6a_proxy_64(m, inlet, record_property):
    """G7b.6 (a) proxy (default; not the card's gate): 64^2, omega = 10
    rad/s, e = max|S - S_ref|/max|S_ref| <= 5e-2 (elementwise recorded)."""
    e, emax = g6a_errors(m, inlet, 64, (10.0,))
    record_property('e_elementwise', e.tolist())
    record_property('e_absmax', emax.tolist())
    assert np.all(emax <= 5e-2), emax


@pytest.mark.skipif(not FULL, reason='G7b.6 (a) at 256^2: MSRNOISE_ST_P7B_FULL=1')
@pytest.mark.parametrize('m,inlet', C4P)
def test_g7b6a_against_modal_field_csd(m, inlet, record_property):
    """G7b.6 (a) (gate, as ruled): U0, 256^2, a propagating covariance (ell
    = inf, carrier speed u) on the columns of [79, 81] cm with
    void_terms(c_a = 1, c_f = c_r = 0), the right patches 'absolute', omega
    in {10, 30} rad/s, against modal.field_csd with n_modes 512 and Kummer:
    e <= 2e-2 elementwise over the matrix."""
    e, emax = g6a_errors(m, inlet, 256, (10.0, 30.0))
    record_property('e_elementwise', e.tolist())
    record_property('e_absmax', emax.tolist())
    assert np.all(e <= 2e-2), e


# ---------------------------------------------------------------------------
# G7b.5: self-convergence at non-uniform u (128/256/512, opt-in)
# ---------------------------------------------------------------------------

def g5_kernels(m, inlet, n, omegas):
    """{class: (F, D) K} at mesh n^2: patches as defined; in-core read at
    the fixed points x in {20, 50} by linear interpolation between the
    two bracketing column centres."""
    case = Case(m, inlet, 'U1', nx=n, nz=n, r=(0.9 if inlet == 'mixed' else 1.0))
    sys2 = build(case)
    G = sys2.G
    e = case.edges()
    c = 0.5*(e[:-1]+e[1:])
    xs, wts = [], {}
    for x in (20.0, 50.0):
        j = int(np.searchsorted(c, x, side='right'))-1
        t = (x-c[j])/(c[j+1]-c[j])
        xs += [c[j], c[j+1]]
        wts[x] = (c[j], c[j+1], t)
    dets = g1_detectors(G, xs=tuple(sorted(set(xs))))
    src = [src_obj('ext', ext_spec(G))]
    K = fv2d.kernel(sys2, src, [d for _, d, _ in dets], omegas)['K'][:, :, 0]
    names = [d.name for _, d, _ in dets]
    out = {'patch': K[:, [i for i, (cl, _, _) in enumerate(dets) if cl == 'patch']]}
    cols = []
    weights = [None] if G == 1 else [(1.0, 0.0), (1.0, 1.0)]
    for wi in range(len(weights)):
        for k in range(len(ZK)):
            for x in (20.0, 50.0):
                a, b, t = wts[x]
                ia = names.index(f'ic{a:g}_z{k}_w{wi}')
                ib = names.index(f'ic{b:g}_z{k}_w{wi}')
                cols.append((1.0-t)*K[:, ia]+t*K[:, ib])
    out['incore'] = np.array(cols).T
    return out


@pytest.mark.skipif(not G5, reason='G7b.5 at 128^2/256^2/512^2: MSRNOISE_ST_P7B_G5=1 '
                                   '(512^2 solves, farmed in the card)')
@pytest.mark.parametrize('m,inlet', MMS_CONFIGS)
def test_g7b5_self_convergence(m, inlet, record_property):
    """G7b.5 (gate, as ruled): U1, critical at its own scale, the three
    inlets, media, G7b.1's source and detectors (in-core at a fixed point),
    Omega_5: d_n = |K_n - K_2n|/|K_2n|, log2(d_128/d_256) >= 0.9 at the
    class maximum; d_256 recorded."""
    K = {n: g5_kernels(m, inlet, n, OMEGA_5) for n in (128, 256, 512)}
    for c in ('patch', 'incore'):
        d128 = rel(K[128][c], K[256][c]).max(axis=1)
        d256 = rel(K[256][c], K[512][c]).max(axis=1)
        p = np.log2(d128/d256)
        record_property(f'{c}_d256', d256.tolist())
        record_property(f'{c}_p', p.tolist())
        assert np.all(p >= 0.9), (c, p)
