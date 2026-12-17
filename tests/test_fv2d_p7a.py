"""Gates G7a.1-G7a.5 of card TASK-20261012-03 P7a (static 2-D x-z finite
volume with a non-uniform salt speed, ``msrnoise.fv2d``; design 7D of the
P7 addendum of 2026-11-03, which supersedes M8 where they differ).

References, derived here from the card and not read from the code under
test or the implementer's drivers:

* an independent 2-D block (``my_blocks``): per column
  ``flowing.coupled_block_arrays`` with that column's speed (7D.3), a
  transverse operator written here from the half-cell current J = D phi/
  (dx_b/2) at a zero-flux face and D/(c_(i+1) - c_i) between cells (uniform
  D), the mixed inlet's rank-1 coupling -(u_i/dz_0) r exp(-lambda_c tau)
  w_j with w_j = u_j dx_j/sum_k u_k dx_k written here, the fission block
  F = A0 - A(1) taken from the linearity of the column blocks in
  nu_sigma_f, and this file's own unknown order;
* G7a.1: the exact critical scale of the rectangle,
  ``flowing.critical_nu_sigma_f`` of the 1-D problem with sigma_a,g +
  D_g (pi/W)^2 (the modal rule, 7A.3), and ``modal.modal_system``'s
  ``nu_scale`` checked equal to it;
* G7a.2: the closed-form cell means of psi_1 = sin(pi x/W),
  (W/(pi dx_i)) (cos(pi x_i/W) - cos(pi x_(i+1)/W)), times the expm exact
  axial cell averages (``flowing.static_reference_cell_averages`` at that
  scale); each field normalized to unit production at its own critical
  nu_sigma_f (s_fv for fv2d, s_exact for the reference);
* G7a.4: the M-matrix bracket on this file's own blocks, by ``splu``;
* G7a.5 and the separation checks: this file's own 1-D eigen-solve (dense
  ``scipy.linalg.eig`` of A0^-1 F of the axial block with sigma_a,g +
  D_g lambda_1, then 200 power steps) and the discrete transverse
  eigenvectors sin(pi (i + 1/2)/n_x) (zero flux both), cos(pi (i + 1/2)/
  (2 n_x)) (reflecting at x = 0, zero flux at x = W) and its mirror,
  constant (reflecting both), with eigenvalues (4/dx^2) sin^2(theta/2);
* k_ratio: the union of the dense 1-D spectra of the transverse modes
  p = 1..4 (the 2-D block at uniform u is a Kronecker sum).
* the fission block per cell, written here from the prompt-birth rule
  chi_p,g (1 - beta_h) nu_sigma_f,h (beta_h of the fissioning group h) and
  beta_ig nu_sigma_f,g; the 'gdep' family set has beta per group [6.4e-3,
  2.0e-3] and chi_prompt [0.75, 0.25], so beta_h and beta_g differ
  (REV-29bcba8-01).

The card's 7D.3 half-cell sentence "2 D_b A_b/((x_b - c_b) V_b)" read
literally gives 4 D/dx^2 (x_b - c_b = dx/2); its anchors ("exactly
``flowing.leakage``", G7a.5's lambda_1 = (4/dx^2) sin^2(pi/(2 n_x)) and
7B.7) are the half-cell current 2 D/dx^2 per unit volume, which this file
uses (recorded as a card wording slip, not a code finding).

Default suite: G7a.1/G7a.2 at 64^2 and 128^2 (the order on 64 -> 128 and a
proxy bound e(128^2) <= 1e-4, which is not the card's gate), G7a.3 and
G7a.4 on the card's 24 cases, G7a.5 on its 12 cases, and the construction
tests that kill the mutants. ``MSRNOISE_ST_P7A_FULL=1`` adds the card's
G7a.1/G7a.2 gate at 256^2 (e(256^2) <= 3e-5, p on 128 -> 256 >= 0.9).

Kernel: no test pins a kernel-dependent double; the roundoff-level checks
(G7a.3 <= 1e-12, G7a.5 <= 1e-12 and <= 1e-10, n_x = 1 <= 1e-14) record their
values as junit properties and are run on the native and the
OPENBLAS_CORETYPE=Haswell kernels.
"""
from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from msrnoise import config, flowing, fv2d, modal
from msrnoise.mesh import Mesh1D, slab_1d

REPO = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_ST_P7A_FULL') == '1'

W = H = 100.0
TAU = 8.0
BAND = (0.1, 1.0e3)
ZF = ('zero_flux', 'zero_flux')
MEDIA = ('msr_1g_flowing', 'msr_2g_flowing')
C4 = tuple((m, inlet) for m in MEDIA for inlet in ('channel', 'open'))

TWO_FAMILIES = (dict(beta=[2.1e-3, 2.1e-3], chi=[1.0, 0.0], **{'lambda': 0.0124}),
                dict(beta=[4.3e-3, 4.3e-3], chi=[1.0, 0.0], **{'lambda': 0.305}))

# REV-29bcba8-01: beta differs across groups (beta_0 = 6.4e-3, beta_1 = 2.0e-3
# summed over families), so the prompt births chi_p,g (1 - beta_h) nu_sigma_f,h
# use beta of the FISSIONING group h, not of the receiving group g; with
# chi_prompt [0.75, 0.25] (exact binary sum 1) both rows g carry births.
GDEP_FAMILIES = (dict(beta=[2.1e-3, 0.6e-3], chi=[1.0, 0.0], **{'lambda': 0.0124}),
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
    if families == 'shipped':
        pre = [dict(p) for p in pre]
    elif families == 'two':
        pre = [dict(p) for p in TWO_FAMILIES]
    elif families == 'gdep':
        assert name == 'msr_2g_flowing'
        pre = [dict(p) for p in GDEP_FAMILIES]
        med['chi_prompt'] = list(GDEP_CHI)
    else:
        raise AssertionError(families)
    return med, pre


def groups(med):
    D = np.atleast_1d(np.asarray(med['D'], dtype=float))
    G = D.size
    a = lambda k: np.atleast_1d(np.asarray(med[k], dtype=float))  # noqa: E731
    sc = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    chi = np.atleast_1d(np.asarray(med.get('chi_prompt', [1.0]), dtype=float))
    return dict(G=G, D=D, v=a('v'), sigma_a=a('sigma_a'), nu_sigma_f=a('nu_sigma_f'),
                scatter=sc, chi=chi)


def uniform_edges(n):
    return W*np.arange(n+1)/n


def graded_edges(n):
    return W*np.linspace(0.0, 1.0, n+1)**1.4


def z_edges(nz, kind):
    t = np.linspace(0.0, 1.0, nz+1)
    return H*t if kind == 'uniform' else H*(t+0.25*t*(1.0-t))


def z_mesh(nz, kind):
    if kind == 'uniform':
        return slab_1d(H, nz)
    e = z_edges(nz, kind)
    return Mesh1D(0.5*(e[:-1]+e[1:]), np.diff(e), H)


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
    nx: int = 64
    nz: int = 64
    xmesh: str = 'uniform'       # 'uniform' or 'graded'
    r: float = 1.0
    tau: str = 'scalar'          # 'scalar' (8 s) or 'percol' (6..10 s, channel)
    faces_x: tuple = ZF
    faces_z: tuple = ZF
    families: str = 'shipped'
    zmesh: str = 'uniform'       # 'uniform' or 'graded' (first cell 1.25 dz, last 0.75 dz)

    def edges(self):
        return uniform_edges(self.nx) if self.xmesh == 'uniform' else graded_edges(self.nx)

    def speeds(self):
        e = self.edges()
        return np.full(self.nx, 20.0) if self.profile == 'U0' else u1_means(e)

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
            return fv2d.grid_xz(W, H, z_mesh=z_mesh(self.nz, self.zmesh), **kw)
        if self.xmesh == 'uniform':
            return fv2d.grid_xz(W, H, self.nx, self.nz)
        return fv2d.grid_xz(W, H, x_edges=self.edges(), nz=self.nz)

    def medium(self):
        return material(self.name, self.families)


@functools.lru_cache(maxsize=None)
def build(case: Case):
    med, pre = case.medium()
    prof = 20.0 if case.profile == 'U0' else case.speeds()
    return fv2d.system_2d(case.grid(), prof, case.inlet, med, pre, loop_time_s=case.loop(),
                          return_fraction=case.r, faces_x=case.faces_x,
                          faces_z=case.faces_z, verified_band_rad_s=BAND,
                          name=f'{case.name}-{case.inlet}')


# ---------------------------------------------------------------------------
# independent 2-D block
# ---------------------------------------------------------------------------

def my_transverse(edges, D, faces):
    """(n, n) dense div(D grad) per unit width (negative diagonal), uniform
    D: D/(c_(i+1) - c_i) between cells; zero-flux face J = D phi_b/(dx_b/2)."""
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
    if faces[0] == 'zero_flux':
        T[0, 0] -= D/(0.5*dx[0])/dx[0]
    if faces[1] == 'zero_flux':
        T[-1, -1] -= D/(0.5*dx[-1])/dx[-1]
    return T


def _rep(a, n):
    return np.repeat(np.asarray(a, dtype=float)[:, None], n, axis=1)


def column_block(med, pre, zm, u, loop, r, sigma_a, nsf, faces_z):
    g = groups(med)
    n = zm.n_cells
    A = flowing.coupled_block_arrays(zm, _rep(g['D'], n), _rep(g['v'], n),
                                     _rep(sigma_a, n), _rep(nsf, n), float(u), pre, 0.0,
                                     loop, r, g['scatter'], faces_z[0], faces_z[1],
                                     groups=g['G'], chi_prompt=_rep(g['chi'], n))
    A = sp.csr_matrix(A)
    assert np.all(A.data.imag == 0)
    return sp.csr_matrix(A.real)


def _assemble(case: Case, nsf):
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    F = G+C
    nz = case.nz
    zm = z_mesh(nz, case.zmesh)
    edges = case.edges()
    u = case.speeds()
    taus = case.taus()
    cols = [column_block(med, pre, zm, u[i],
                         float(taus[i]) if case.inlet == 'channel' else None,
                         case.r, g['sigma_a'], nsf, case.faces_z) for i in range(case.nx)]
    A = sp.block_diag(cols, format='csr')
    Iz = sp.identity(nz, format='csr')
    for gg in range(G):
        T = sp.csr_matrix(my_transverse(edges, float(g['D'][gg]), case.faces_x))
        E = sp.csr_matrix(([1.0], ([gg], [gg])), shape=(F, F))
        A = A-sp.kron(sp.kron(T, E), Iz)
    if case.inlet == 'mixed':
        dx = np.diff(edges)
        w = u*dx/np.sum(u*dx)
        dz0 = float(zm.cell_widths[0])
        rows, colz, vals = [], [], []
        for c, p in enumerate(pre):
            h = case.r*math.exp(-p['lambda']*TAU)
            for i in range(case.nx):
                for j in range(case.nx):
                    rows.append((i*F+G+c)*nz)
                    colz.append((j*F+G+c)*nz+nz-1)
                    vals.append(-(u[i]/dz0)*h*w[j])
        N = case.nx*F*nz
        A = A+sp.csr_matrix((vals, (rows, colz)), shape=(N, N))
    return sp.csr_matrix(A)


@functools.lru_cache(maxsize=None)
def my_blocks(case: Case):
    """(A0, F) of this file: A0 at nu_sigma_f = 0, F = A0 - A(physical)."""
    med, _ = case.medium()
    nsf = groups(med)['nu_sigma_f']
    A0 = _assemble(case, 0.0*nsf)
    F = sp.csr_matrix(A0-_assemble(case, nsf))
    F.eliminate_zeros()
    return A0, F


def my_pack(phi, c):
    X = np.concatenate([np.asarray(phi), np.asarray(c)], axis=0)     # (G + C, nx, nz)
    return np.ascontiguousarray(X.transpose(1, 0, 2)).ravel()


def my_residual(case: Case, sys2):
    A0, F = my_blocks(case)
    x = my_pack(sys2.phi0, sys2.c0)
    res = A0@x-sys2.nu_scale*(F@x)
    return float(np.abs(res).max()/(spla.norm(A0, np.inf)*np.abs(x).max()))


def my_production(case: Case, sys2, phi, s):
    med, _ = case.medium()
    nsf = groups(med)['nu_sigma_f']
    V = np.outer(np.diff(case.edges()), np.diff(z_edges(case.nz, case.zmesh)))
    return float(sum(s*nsf[g]*np.sum(phi[g]*V) for g in range(len(nsf))))


def rel_group(a, ref):
    """Per group max|a - ref|/max|ref|."""
    return [float(np.abs(a[g]-ref[g]).max()/np.abs(ref[g]).max()) for g in range(ref.shape[0])]


# ---------------------------------------------------------------------------
# own 1-D eigen-solve
# ---------------------------------------------------------------------------

def axial_pair(name, nz, u, loop, r, lam, faces_z=ZF, families='shipped'):
    med, pre = material(name, families)
    g = groups(med)
    zm = slab_1d(H, nz)
    sa = g['sigma_a']+g['D']*lam
    A0 = column_block(med, pre, zm, u, loop, r, sa, 0.0*g['nu_sigma_f'], faces_z)
    A1 = column_block(med, pre, zm, u, loop, r, sa, g['nu_sigma_f'], faces_z)
    return A0.toarray(), (A0-A1).toarray(), g['G'], len(pre)


@functools.lru_cache(maxsize=None)
def axial_critical(name, nz, u, loop, r, lam, faces_z=ZF, families='shipped'):
    """(s, phi (G, nz), c (C, nz)): own critical scale of the 1-D axial
    block with sigma_a + D lam; dense eig, then 200 power steps."""
    A0, F, G, C = axial_pair(name, nz, u, loop, r, lam, faces_z, families)
    w, V = sla.eig(sla.solve(A0, F))
    i = int(np.argmax(w.real))
    x = V[:, i].real
    x = x/x[np.argmax(np.abs(x))]
    lu = sla.lu_factor(A0)
    k = float(w[i].real)
    for _ in range(200):
        y = sla.lu_solve(lu, F@x)
        j = int(np.argmax(np.abs(y)))
        k = float(y[j]/x[j])
        x = y/y[j]
    X = x.reshape(G+C, nz)
    assert np.all(X[:G] > 0)
    return 1.0/k, X[:G].copy(), X[G:].copy()


def axial_spectrum(name, nz, u, loop, r, lam):
    A0, F, _, _ = axial_pair(name, nz, u, loop, r, lam)
    return sla.eigvals(sla.solve(A0, F))


def transverse_mode(n, faces):
    """(lambda_1 dx^2, vector) of the discrete transverse fundamental."""
    i = np.arange(n)+0.5
    if faces == ('zero_flux', 'zero_flux'):
        th = math.pi/n
        vec = np.sin(th*i)
    elif faces == ('reflecting', 'zero_flux'):
        th = math.pi/(2*n)
        vec = np.cos(th*i)
    elif faces == ('zero_flux', 'reflecting'):
        th = math.pi/(2*n)
        vec = np.cos(th*(n-i))
    else:
        th = 0.0
        vec = np.ones(n)
    return 4.0*math.sin(th/2)**2, vec


# ---------------------------------------------------------------------------
# exact references (G7a.1, G7a.2)
# ---------------------------------------------------------------------------

def _mode1_medium(name):
    med, pre = material(name)
    g = groups(med)
    sa = g['sigma_a']+g['D']*(math.pi/W)**2
    m1 = dict(med, sigma_a=(float(sa[0]) if g['G'] == 1 else sa.tolist()))
    return m1, pre, g, sa


@functools.lru_cache(maxsize=None)
def exact_scale(name, inlet):
    m1, pre, g, _ = _mode1_medium(name)
    loop = TAU if inlet == 'channel' else None
    crit = flowing.critical_nu_sigma_f(m1, pre, H, loop, 1.0, left='zero_flux',
                                       right='zero_flux')
    if g['G'] == 1:
        return float(crit)/float(g['nu_sigma_f'][0])
    return float(crit[0])


@functools.lru_cache(maxsize=None)
def exact_field(name, inlet, n):
    """(G, n, n): psi_1 cell means times the expm axial cell averages,
    unit production at s_exact."""
    m1, pre, g, sa = _mode1_medium(name)
    s = exact_scale(name, inlet)
    nsf = s*g['nu_sigma_f']
    m1 = dict(m1, nu_sigma_f=(float(nsf[0]) if g['G'] == 1 else nsf.tolist()))
    loop = TAU if inlet == 'channel' else None
    zm = slab_1d(H, n)
    st = flowing.static_reference_cell_averages(
        m1, pre, H, loop, 1.0, zm, sigma_a=(float(sa[0]) if g['G'] == 1 else sa),
        left='zero_flux', right='zero_flux')
    phz = np.atleast_2d(np.asarray(st['phi0']))
    assert np.abs(np.imag(phz)).max() <= 1e-14*np.abs(phz).max()
    phz = np.ascontiguousarray(np.real(phz), dtype=float)
    edges = uniform_edges(n)
    ref = psi1_means(edges)[None, :, None]*phz[:, None, :]
    V = np.outer(np.diff(edges), zm.cell_widths)
    P = sum(nsf[gg]*np.sum(ref[gg]*V) for gg in range(g['G']))
    return ref/P


def order_items(e_c, e_m, e_f, floor):
    """The 7E order reading: (judged, p, monotone)."""
    p = math.log2(e_m/e_f)
    return e_m >= floor, p, (e_c > e_m > e_f)


MESHES_DEFAULT = (64, 128)
MESHES_FULL = (64, 128, 256)


# ---------------------------------------------------------------------------
# construction (transverse operator, grid, weights, inputs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('faces', [ZF, ('reflecting', 'zero_flux'),
                                   ('zero_flux', 'reflecting'), ('reflecting', 'reflecting')])
@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
def test_transverse_operator(faces, mesh):
    """7D.3: x-z transverse operator = flowing.leakage on the x mesh bit
    for bit, and this file's half-cell form, at D = 1.45."""
    n = 24
    case = Case('msr_2g_flowing', 'open', nx=n, xmesh=mesh)
    grid = case.grid()
    T = fv2d.transverse_operator(grid, 1.45, *faces)
    L = flowing.leakage(grid.x_mesh, np.full(n, 1.45), *faces)
    assert (T != L).nnz == 0
    mine = my_transverse(case.edges(), 1.45, faces)
    assert np.abs(T.toarray()-mine).max() <= 1e-13*np.abs(mine).max()


def test_grid_and_mixed_weights():
    case = Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=16, xmesh='graded', r=0.9)
    sys2 = build(case)
    e = case.edges()
    assert np.allclose(sys2.grid.x_edges, e, rtol=0, atol=1e-12)
    assert np.allclose(sys2.grid.volumes(), np.outer(np.diff(e), np.full(16, H/16)),
                       rtol=1e-14, atol=0)
    u = case.speeds()
    w = u*np.diff(e)/np.sum(u*np.diff(e))
    got = sys2.mixed_weights()
    assert np.abs(got-w).max() <= 1e-15
    assert abs(got.sum()-1.0) <= 1e-15
    assert np.array_equal(sys2.profile, u)


@pytest.mark.parametrize('kw', [
    dict(inlet='open', loop_time_s=8.0),
    dict(inlet='channel'),
    dict(inlet='mixed', loop_time_s=np.full(8, 8.0)),
    dict(inlet='bogus', loop_time_s=8.0),
    dict(inlet='open', profile=-1.0),
    dict(inlet='open', profile=np.full(7, 20.0)),
    dict(inlet='open', faces_x=('vacuum', 'zero_flux')),
    dict(inlet='channel', loop_time_s=8.0, return_fraction=1.5),
])
def test_input_refusals(kw):
    med, pre = material('msr_1g_flowing')
    kw = dict(kw)
    prof = kw.pop('profile', 20.0)
    inlet = kw.pop('inlet')
    with pytest.raises(ValueError):
        fv2d.system_2d(fv2d.grid_xz(W, H, 8, 8), prof, inlet, med, pre,
                       verified_band_rad_s=BAND, **kw)


# ---------------------------------------------------------------------------
# G7a.1, G7a.2
# ---------------------------------------------------------------------------

def test_modal_scale_is_the_exact_scale():
    """The G7a.1 reference: modal_system's nu_scale is the exact scale used here."""
    for name, inlet in C4:
        med, pre = material(name)
        ms = modal.modal_system(W, slab_1d(H, 64), med, pre, TAU if inlet == 'channel' else None,
                                1.0, verified_band_rad_s=BAND)
        assert ms.nu_scale == exact_scale(name, inlet)


@pytest.mark.parametrize('name,inlet', C4)
def test_g7a1_scale_against_modal(name, inlet, record_property):
    meshes = MESHES_FULL if FULL else MESHES_DEFAULT
    se = exact_scale(name, inlet)
    e = {}
    for n in meshes:
        s = build(Case(name, inlet, nx=n, nz=n)).nu_scale
        e[n] = abs(s/se-1.0)
        record_property(f'e_s_{n}', e[n])
    p = math.log2(e[64]/e[128])
    record_property('p_64_128', p)
    assert e[64] > e[128]
    assert p >= 0.9
    assert e[128] <= 1e-4          # default proxy (not the card's gate)
    if FULL:
        judged, p, mono = order_items(e[64], e[128], e[256], 1e-6)
        record_property('p_128_256', p)
        assert e[256] <= 3e-5      # G7a.1 gate
        assert judged and mono and p >= 0.9


@pytest.mark.parametrize('name,inlet', C4)
def test_g7a2_static_flux_against_modal(name, inlet, record_property):
    meshes = MESHES_FULL if FULL else MESHES_DEFAULT
    e = {}
    for n in meshes:
        sys2 = build(Case(name, inlet, nx=n, nz=n))
        e[n] = rel_group(sys2.phi0, exact_field(name, inlet, n))
        record_property(f'e_phi_{n}', e[n])
    G = len(e[64])
    for g in range(G):
        assert e[64][g] > e[128][g]
        assert math.log2(e[64][g]/e[128][g]) >= 0.9
        assert e[128][g] <= 1e-4   # default proxy (not the card's gate)
        if FULL:
            judged, p, mono = order_items(e[64][g], e[128][g], e[256][g], 1e-6)
            record_property(f'p_128_256_g{g}', p)
            assert e[256][g] <= 3e-5   # G7a.2 gate
            assert judged and mono and p >= 0.9


# ---------------------------------------------------------------------------
# G7a.3, G7a.4 (card cases)
# ---------------------------------------------------------------------------

CARD_34 = tuple(Case(m, inlet, profile=prof, nx=n, nz=n)
                for m in MEDIA for inlet in ('open', 'channel', 'mixed')
                for prof in ('U0', 'U1') for n in (64, 128))


def _id(c: Case):
    return f'{c.name[4:6]}-{c.inlet}-{c.profile}-{c.nx}x{c.nz}'


@pytest.mark.parametrize('case', CARD_34, ids=_id)
def test_g7a3_eigen_residual(case, record_property):
    sys2 = build(case)
    r_sys = fv2d.eigen_residual(sys2)
    # the card's residual on the system's own blocks, computed here
    x = sys2.pack(sys2.phi0, sys2.c0)
    A0s, Fs = sys2.removal_block(), sys2.fission_block()
    r_own = float(np.abs(A0s@x-sys2.nu_scale*(Fs@x)).max()
                  / (spla.norm(A0s, np.inf)*np.abs(x).max()))
    r_ind = my_residual(case, sys2)
    record_property('residual_system', r_sys)
    record_property('residual_independent_blocks', r_ind)
    assert r_sys == pytest.approx(r_own, rel=1e-6, abs=1e-18)
    assert r_sys <= 1e-12
    assert r_ind <= 1e-12
    # unit production at s nu_sigma_f with the cell volumes
    assert abs(my_production(case, sys2, sys2.phi0, sys2.nu_scale)-1.0) <= 1e-13


@pytest.mark.parametrize('case', CARD_34, ids=_id)
def test_g7a4_fundamental(case, record_property):
    sys2 = build(case)
    k1 = complex(sys2.k1)
    assert k1.real > 0 and abs(k1.imag) <= 1e-12*k1.real
    assert sys2.nu_scale == 1.0/k1.real
    assert complex(sys2.eigenvalues[0]) == k1
    assert np.all(np.diff(np.abs(sys2.eigenvalues)) <= 0)
    mn = float(sys2.phi0.min()/sys2.phi0.max())
    record_property('min_flux_over_max', mn)
    assert mn > 0
    record_property('k_ratio', sys2.k_ratio)
    assert sys2.k_ratio < 0.99
    # the M-matrix bracket on this file's blocks, independent of ARPACK
    A0, F = my_blocks(case)
    s = sys2.nu_scale
    one = np.ones(A0.shape[0])
    lo = spla.splu(sp.csc_matrix(A0-s*(1-1e-8)*F)).solve(one)
    hi = spla.splu(sp.csc_matrix(A0-s*(1+1e-8)*F)).solve(one)
    record_property('bracket_lo_min', float(lo.min()))
    assert np.all(lo > 0)
    assert np.any(hi < 0)
    # reported: axial centroid of the right-face current (groups summed)
    J = fv2d.face_current(sys2, 'right').sum(axis=0)
    zc = (np.arange(case.nz)+0.5)*H/case.nz
    record_property('right_face_centroid_cm', float(np.sum(zc*J)/np.sum(J)))


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('nz', (64, 128))
@pytest.mark.parametrize('r', (1.0, 0.9))
def test_g7a3_one_column_mixed_is_channel(name, nz, r, record_property):
    m = build(Case(name, 'mixed', nx=1, nz=nz, r=r))
    c = build(Case(name, 'channel', nx=1, nz=nz, r=r))
    ds = abs(m.nu_scale/c.nu_scale-1.0)
    dp = max(rel_group(m.phi0, c.phi0))
    record_property('ds', ds)
    record_property('dphi', dp)
    assert ds <= 1e-14
    assert dp <= 1e-14


# ---------------------------------------------------------------------------
# G7a.5 (discrete separation) and the face kinds
# ---------------------------------------------------------------------------

def _separation(case: Case, record_property, s_tol, phi_tol):
    sys2 = build(case)
    lam_dx2, vec = transverse_mode(case.nx, case.faces_x)
    lam = lam_dx2/(W/case.nx)**2
    s1, ph, cz = axial_critical(case.name, case.nz, 20.0, case.loop(), case.r, lam,
                                case.faces_z, case.families)
    ds = abs(sys2.nu_scale/s1-1.0)
    ref = vec[None, :, None]*ph[:, None, :]
    cref = vec[None, :, None]*cz[:, None, :]
    P = my_production(case, sys2, ref, s1)
    ref, cref = ref/P, cref/P
    dp = rel_group(sys2.phi0, ref)
    dc = rel_group(sys2.c0, cref)
    record_property('ds', ds)
    record_property('dphi', dp)
    record_property('dc', dc)
    assert ds <= s_tol
    assert max(dp) <= phi_tol
    assert max(dc) <= phi_tol


CARD_5 = tuple(Case(m, inlet, nx=n, nz=n) for m in MEDIA for inlet in ('open', 'channel')
               for n in (32, 64, 128))


@pytest.mark.parametrize('case', CARD_5, ids=_id)
def test_g7a5_discrete_separation(case, record_property):
    _separation(case, record_property, 1e-12, 1e-10)


EXTRA_5 = (
    Case('msr_2g_flowing', 'channel', nx=24, nz=40),
    Case('msr_2g_flowing', 'channel', nx=24, nz=40, faces_x=('reflecting', 'zero_flux')),
    Case('msr_2g_flowing', 'open', nx=24, nz=40, faces_x=('zero_flux', 'reflecting')),
    Case('msr_2g_flowing', 'channel', nx=8, nz=40, faces_x=('reflecting', 'reflecting')),
    Case('msr_1g_flowing', 'channel', nx=20, nz=36, faces_x=('reflecting', 'zero_flux'),
         faces_z=('reflecting', 'zero_flux')),
    Case('msr_2g_flowing', 'channel', nx=16, nz=40, r=0.9, families='two'),
    Case('msr_2g_flowing', 'channel', nx=16, nz=40, r=0.9, families='gdep'),
    Case('msr_2g_flowing', 'open', nx=16, nz=40, faces_x=('reflecting', 'zero_flux'),
         families='gdep'),
)


def _xid(c: Case):
    return (f'{c.name[4:6]}-{c.inlet}-{c.nx}x{c.nz}-x{c.faces_x[0][0]}{c.faces_x[1][0]}'
            f'-z{c.faces_z[0][0]}{c.faces_z[1][0]}-{c.families}')


@pytest.mark.parametrize('case', EXTRA_5, ids=_xid)
def test_separation_faces_and_aspect(case, record_property):
    """Not a card case: n_x != n_z (axis order), every transverse face
    pair, a reflecting z face, two families and r = 0.9."""
    _separation(case, record_property, 1e-12, 1e-10)


# ---------------------------------------------------------------------------
# non-card residual cases (graded x, profile, inlets, per-column tau, r,
# two families, reflecting faces)
# ---------------------------------------------------------------------------

EXTRA_RES = (
    Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded', r=0.9),
    Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded', r=0.9,
         families='two'),
    Case('msr_1g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded'),
    Case('msr_2g_flowing', 'channel', profile='U1', nx=24, nz=32, xmesh='graded',
         tau='percol', r=0.9),
    Case('msr_1g_flowing', 'channel', profile='U1', nx=24, nz=32, tau='percol'),
    Case('msr_2g_flowing', 'open', profile='U1', nx=24, nz=32, xmesh='graded',
         faces_x=('reflecting', 'zero_flux'), faces_z=('zero_flux', 'reflecting')),
    Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded',
         faces_x=('zero_flux', 'reflecting'), faces_z=('reflecting', 'zero_flux'),
         families='two'),
    Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded', r=0.9,
         zmesh='graded', families='two'),
    Case('msr_1g_flowing', 'channel', profile='U1', nx=24, nz=32, tau='percol',
         zmesh='graded'),
    Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded', r=0.9,
         families='gdep'),
    Case('msr_2g_flowing', 'channel', profile='U1', nx=24, nz=32, xmesh='graded',
         tau='percol', families='gdep'),
)


def _rid(c: Case):
    return (f'{c.name[4:6]}-{c.inlet}-{c.profile}-{c.xmesh}-z{c.zmesh}-r{c.r}-{c.tau}-'
            f'x{c.faces_x[0][0]}{c.faces_x[1][0]}-z{c.faces_z[0][0]}{c.faces_z[1][0]}'
            f'-{c.families}')


@pytest.mark.parametrize('case', EXTRA_RES, ids=_rid)
def test_independent_residual_extra(case, record_property):
    sys2 = build(case)
    r_ind = my_residual(case, sys2)
    record_property('residual_independent_blocks', r_ind)
    assert r_ind <= 1e-12
    assert abs(my_production(case, sys2, sys2.phi0, sys2.nu_scale)-1.0) <= 1e-13
    A0, F = my_blocks(case)
    s = sys2.nu_scale
    one = np.ones(A0.shape[0])
    assert np.all(spla.splu(sp.csc_matrix(A0-s*(1-1e-8)*F)).solve(one) > 0)
    assert np.any(spla.splu(sp.csc_matrix(A0-s*(1+1e-8)*F)).solve(one) < 0)


def test_mixed_differs_from_channel_under_u1():
    """A non-uniform profile separates the mixed from the channel inlet."""
    a = build(Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded'))
    b = build(Case('msr_2g_flowing', 'channel', profile='U1', nx=24, nz=32, xmesh='graded'))
    assert abs(a.nu_scale/b.nu_scale-1.0) > 1e-6


# ---------------------------------------------------------------------------
# k_ratio and the spectrum
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', MEDIA)
def test_k_ratio_against_kronecker_spectrum(name, record_property):
    n = 32
    case = Case(name, 'channel', nx=n, nz=n)
    sys2 = build(case)
    ks = []
    for p in range(1, 5):
        lam = 4.0*math.sin(p*math.pi/(2*n))**2/(W/n)**2
        ks.append(axial_spectrum(name, n, 20.0, TAU, 1.0, lam))
    allk = np.concatenate(ks)
    allk = allk[np.argsort(-np.abs(allk), kind='stable')]
    top = np.sort(np.abs(allk[:4]))[::-1]
    got = np.sort(np.abs(np.asarray(sys2.eigenvalues)))[::-1]
    record_property('top4', top.tolist())
    assert np.abs(got/top-1).max() <= 1e-9
    assert sys2.k_ratio == pytest.approx(top[1]/top[0], rel=1e-9)


# ---------------------------------------------------------------------------
# static readings
# ---------------------------------------------------------------------------

def _overlap(edges, lo, hi):
    a, b = edges[:-1], edges[1:]
    return np.clip(np.minimum(b, hi)-np.maximum(a, lo), 0.0, None)


def test_k_ratio_by_modulus(monkeypatch):
    """k_ratio is |k2|/|k1| by modulus: a complex k2 (fed through eigs)
    is read by its modulus, not its real part."""
    state = {}

    def edit(vals, vecs):
        order = np.argsort(-np.abs(vals), kind='stable')
        j = int(order[1])
        vals[j] = abs(vals[j])*np.exp(0.4j)
        state['ratio'] = abs(vals[j])/abs(vals[order[0]])
        return vals, vecs
    _faked(monkeypatch, edit)
    s = fv2d.system_2d(**_small())
    assert s.k_ratio == pytest.approx(state['ratio'], rel=1e-15)
    assert abs(complex(s.eigenvalues[1]).imag) > 0.3*abs(s.eigenvalues[1])


def test_static_readings_by_hand():
    case = Case('msr_2g_flowing', 'channel', profile='U1', nx=24, nz=32, xmesh='graded')
    sys2 = build(case)
    phi = sys2.phi0
    D = groups(case.medium()[0])['D']
    xe = case.edges()
    ze = H*np.arange(case.nz+1)/case.nz
    dx = np.diff(xe)
    dets, want = [], []
    for face in ('left', 'right'):
        b = 0 if face == 'left' else case.nx-1
        J = np.array([2.0*D[g]*phi[g, b, :]/dx[b] for g in range(2)])
        ov = _overlap(ze, 20.3, 47.9)
        for wts in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)):
            dets.append(modal.PatchDetector(f'p-{face}-{wts}', face, 20.3, 47.9, groups=wts))
            want.append(sum(wts[g]*np.sum(ov*J[g]) for g in range(2)))
    # in-core point: column holding x = 37.7, axial cell holding z = 50.1
    ix = int(np.searchsorted(xe, 37.7, side='right')-1)
    iz = int(np.searchsorted(ze, 50.1, side='right')-1)
    dets.append(modal.InCoreDetector('pt', modal.transverse_point(37.7), 'point', z_cm=50.1,
                                     groups=(1.0, 1.0)))
    want.append(phi[0, ix, iz]+phi[1, ix, iz])
    # in-core window x [12.3, 61.9] x z [30.2, 55.5], thermal group
    tx = _overlap(xe, 12.3, 61.9)
    tz = _overlap(ze, 30.2, 55.5)
    dets.append(modal.InCoreDetector('win', modal.transverse_window(12.3, 61.9), 'window',
                                     z_lo_cm=30.2, z_hi_cm=55.5, groups=(0.0, 1.0)))
    want.append(float((tx/tx.sum())@phi[1]@(tz/tz.sum())))
    # uniform x uniform: the volume average
    V = np.outer(dx, np.diff(ze))
    dets.append(modal.InCoreDetector('uni', modal.transverse_uniform(), 'uniform',
                                     groups=(1.0, 0.0)))
    want.append(float(np.sum(phi[0]*V)/np.sum(V)))
    got = fv2d.static_readings(sys2, dets)
    want = np.asarray(want)
    assert np.abs(got/want-1).max() <= 1e-13
    # left and right differ (U1 is not symmetric), so a swapped face is visible
    assert abs(got[0]/got[3]-1) > 1e-3


def test_patch_on_reflecting_face_refused():
    sys2 = build(Case('msr_2g_flowing', 'open', profile='U1', nx=24, nz=32, xmesh='graded',
                      faces_x=('reflecting', 'zero_flux'), faces_z=('zero_flux', 'reflecting')))
    with pytest.raises(ValueError):
        fv2d.static_readings(sys2, [modal.PatchDetector('p', 'left', 10.0, 20.0,
                                                        groups=(1.0, 0.0))])
    fv2d.static_readings(sys2, [modal.PatchDetector('p', 'right', 10.0, 20.0,
                                                    groups=(1.0, 0.0))])


# ---------------------------------------------------------------------------
# eigen-solve settings, refusals, supplied scale
# ---------------------------------------------------------------------------

def _small(name='msr_2g_flowing', **kw):
    med, pre = material(name)
    return dict(grid=fv2d.grid_xz(W, H, 12, 16), profile=20.0, inlet='channel', medium=med,
                precursors=pre, loop_time_s=TAU, verified_band_rad_s=BAND, **kw)


def test_eigs_settings_and_determinism(monkeypatch):
    calls = {}
    real_eigs, real_splu = spla.eigs, spla.splu

    def eigs(op, **kw):
        calls['eigs'] = kw
        return real_eigs(op, **kw)

    def splu(A, **kw):
        calls.setdefault('splu', []).append(kw)
        return real_splu(A, **kw)

    monkeypatch.setattr(fv2d.spla, 'eigs', eigs)
    monkeypatch.setattr(fv2d.spla, 'splu', splu)
    a = fv2d.system_2d(**_small())
    kw = calls['eigs']
    assert kw['k'] == 4 and kw['which'] == 'LM' and kw['tol'] == 1e-14
    assert kw['maxiter'] == 5000
    assert np.array_equal(kw['v0'], np.ones(a.n_unknowns))
    assert all(c.get('permc_spec') == 'COLAMD' for c in calls['splu'])
    monkeypatch.undo()
    b = fv2d.system_2d(**_small())
    assert a.nu_scale == b.nu_scale
    assert np.array_equal(a.phi0, b.phi0) and np.array_equal(a.c0, b.c0)


def _faked(monkeypatch, edit):
    real = spla.eigs

    def eigs(op, **kw):
        vals, vecs = real(op, **kw)
        return edit(np.array(vals), np.array(vecs))

    monkeypatch.setattr(fv2d.spla, 'eigs', eigs)


def _dominant(vals):
    return int(np.argmax(np.abs(vals)))


@pytest.mark.parametrize('frac,refused', [(2e-12, True), (0.5e-12, False)])
def test_imaginary_part_refusal(monkeypatch, frac, refused):
    def edit(vals, vecs):
        i = _dominant(vals)
        vals[i] = vals[i].real*(1+frac*1j)
        return vals, vecs
    _faked(monkeypatch, edit)
    if refused:
        with pytest.raises(ValueError, match='Im'):
            fv2d.system_2d(**_small())
    else:
        s = fv2d.system_2d(**_small())
        assert abs(complex(s.k1).imag) > 0


def test_sign_refusal_flux_not_precursors(monkeypatch):
    nz, G, C = 16, 2, 1

    def flux_flip(vals, vecs):
        i = _dominant(vals)
        k = (5*(G+C)+1)*nz+7            # column 5, thermal flux, axial cell 7
        vecs[k, i] = -vecs[k, i]
        return vals, vecs
    _faked(monkeypatch, flux_flip)
    with pytest.raises(ValueError, match='positive'):
        fv2d.system_2d(**_small())
    monkeypatch.undo()

    def precursor_flip(vals, vecs):
        i = _dominant(vals)
        k = (5*(G+C)+G)*nz+7            # column 5, family 0, axial cell 7
        vecs[k, i] = -vecs[k, i]
        return vals, vecs
    _faked(monkeypatch, precursor_flip)
    s = fv2d.system_2d(**_small())
    assert s.c0[0, 5, 7] < 0 and np.all(s.phi0 > 0)


def test_arpack_no_convergence_refused(monkeypatch):
    def eigs(op, **kw):
        raise spla.ArpackNoConvergence('no', np.zeros(0), np.zeros((0, 0)))
    monkeypatch.setattr(fv2d.spla, 'eigs', eigs)
    with pytest.raises(ValueError, match='ARPACK'):
        fv2d.system_2d(**_small())


def test_supplied_nu_scale(monkeypatch):
    def eigs(op, **kw):
        raise AssertionError('eigs called with a supplied nu_scale')
    monkeypatch.setattr(fv2d.spla, 'eigs', eigs)
    case = Case('msr_2g_flowing', 'mixed', profile='U1', nx=24, nz=32, xmesh='graded', r=0.9)
    med, pre = case.medium()
    s0 = 1.2345
    sys2 = fv2d.system_2d(case.grid(), case.speeds(), 'mixed', med, pre, loop_time_s=TAU,
                          return_fraction=0.9, nu_scale=s0, verified_band_rad_s=BAND)
    assert sys2.nu_scale == s0 and sys2.phi0 is None and sys2.k1 is None
    A0, F = my_blocks(case)
    mine = A0-s0*F
    nrm = spla.norm(mine, np.inf)
    assert spla.norm(sys2.steady_block()-mine, np.inf) <= 1e-14*nrm
    B = sys2.block(0.0)
    assert spla.norm(B-mine, np.inf) <= 1e-14*nrm
    with pytest.raises(ValueError):
        fv2d.eigen_residual(sys2)
    with pytest.raises(ValueError):
        fv2d.static_readings(sys2, [modal.PatchDetector('p', 'right', 1.0, 2.0,
                                                        groups=(1.0, 0.0))])


@pytest.mark.parametrize('families', ['shipped', 'two', 'gdep'])
def test_fission_block_closed_form(families):
    """F per cell written here from the rule (AGENTS, NRH 2): (g, h) =
    chi_p,g (1 - beta_h) nu_sigma_f,h with beta_h = sum_i beta_ih of the
    fissioning group h; (precursor i, g) = beta_ig nu_sigma_f,g. Also equal
    to this file's F from flowing's linearity. 'gdep' has beta_0 != beta_1
    (REV-29bcba8-01)."""
    case = Case('msr_2g_flowing', 'channel', profile='U1', nx=6, nz=8, xmesh='graded',
                families=families)
    med, pre = case.medium()
    g = groups(med)
    G, C = g['G'], len(pre)
    beta = np.array([p['beta'] for p in pre], dtype=float)        # (C, G)
    bh = beta.sum(axis=0)
    if families == 'gdep':
        assert bh[0] != bh[1] and abs(bh[0]-bh[1]) > 1e-3
    loc = np.zeros((G+C, G+C))
    for gg in range(G):
        for h in range(G):
            loc[gg, h] = g['chi'][gg]*(1.0-bh[h])*g['nu_sigma_f'][h]
    for i in range(C):
        for gg in range(G):
            loc[G+i, gg] = beta[i, gg]*g['nu_sigma_f'][gg]
    want = sp.kron(sp.identity(case.nx), sp.kron(sp.csr_matrix(loc), sp.identity(case.nz)))
    sys2 = fv2d.system_2d(case.grid(), case.speeds(), 'channel', med, pre, loop_time_s=TAU,
                          nu_scale=1.0, verified_band_rad_s=BAND)
    Fs = sys2.fission_block()
    nrm = spla.norm(want, np.inf)
    assert spla.norm(Fs-want, np.inf) <= 1e-15*nrm
    _, F = my_blocks(case)
    assert spla.norm(F-want, np.inf) <= 1e-14*nrm
