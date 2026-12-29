"""The plenum inlet with consistent precursor
mixing (``system_2d(..., inlet='plenum', plenum=dict(f_b=, tau_b=,
tau_m=))``) and column fields with partial coherence
(``rz_column_element_kernels``, ``column_field_csd``), checks PL.1-PL.4
and PL.6. PL.0 (the default path bit for bit) is the unchanged result of
every other fv2d module. PL.5 (the modal second route at (120, 256)) is not repeated
here.

References are derived in the tests from the specification and the documented
FV definitions, never from the code under test or its records:

* PL.3: the dense 2-D block with an open inlet
  (``tests/test_fv2d_cells.my_dense``, written from the FV equations) plus
  the plenum coupling written from the specified formula: per family c, a_c =
  lambda_c + i omega, h_c = r exp(-a_c tau), the entry -(u_i/dz_0) h_c
  [f_b exp(-a_c tau_b) delta_ij + (1 - f_b) w_j/(1 + a_c tau_m)] at (inlet
  row of column i, outlet of column j), the mixed part on order 0 only,
  w_j = u_j A_j/sum_k u_k A_k (0 on stagnant columns, whose rows get
  nothing); removal_block (omega 0, the tank included), fission_block,
  block(omega) at orders 0 and 3, and s against the dense eigenvalue of the
  own static problem.
* PL.1: (a) f_b = 0, tau_m = 0 is the 'mixed' inlet (blocks equal bit for
  bit, s equal, kernels at roundoff, rz_kernel with an off-centre source so
  orders >= 1 enter); (b) f_b = 1, tau_b = 0 is the 'channel' loop at the
  same tau (blocks, s, x-z kernel, rz_kernel and rz_element_kernels on an
  off-centre channel section at m_max 3, so the bypass at orders >= 1 is
  seen in both r-z order loops).
* PL.2: one column, f_b = 0: s against 'channel' with return fraction
  r/(1 + lambda tau_m); the kernel against the one-column 'mixed' system
  at that static return fraction with inlet_gain r exp(-a tau)/(1 + a
  tau_m) (the static state must be the plenum's for the kernel identity
  to be posed; inlet_gain replaces the noise gain only).
* PL.4: x-z factors against the existing element_kernel on whole columns
  times the own exact cell average of exp(-i k z) (k = omega/u_a per
  column) and against field_csd(propagating(S_in = 1)); r-z per-column
  element kernels against differences of rz_element_kernels on centered
  disks whose radii are column edges (exact projection), the sum against
  one disk at m_max 4, the factor against rz_propagating_kernel; detectors
  include a patch (azimuth factor R w) and an 'own' detector with
  electronics; superposition; S_col = F F^H and the squared column
  coherence; per-cell broadcast against the uniform path.
* PL.6: the propagating flag on the slowest listed (x-z) or flowing (r-z)
  column at omegas between the columns' own bounds sqrt(2 lambda u eps/dz)
  (computed here), the r-z flag of an axial mesh that does not resolve the
  carried pattern (omega dz/u > 0.5), and the refusals of the API list.

Default suite only (each test under a few seconds on the reference machine; no stored run
records). Roundoff values are junit properties with their margins; no
kernel-dependent double is pinned.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from msrnoise import config, fv2d, modal, noise_field, spectra
from msrnoise import noise_sim as ns
from msrnoise.mesh import Mesh1D
from test_fv2d_cells import my_dense, my_metric

REPO = Path(__file__).resolve().parents[1]
PLENUM_DOC = 'docs/METHODS.md, "Two dimensions"'
BAND = (1.0e-2, 1.0e+3)
ZF = ('zero_flux', 'zero_flux')
RF = ('reflecting', 'reflecting')
H = 100.0
W_XZ = 30.0
R_RZ = 75.0
TAU = 8.0
PSTAR = dict(f_b=0.3, tau_b=0.5, tau_m=2.0)
PL2 = dict(f_b=0.7, tau_b=0.0, tau_m=0.5)
U4_EDGES = (0.0, 30.0, 50.0, 65.0, 75.0)
U4_SPEEDS = (24.0, 22.0, 19.0, 16.0)
XZ_U4 = (16.0, 19.0, 22.0, 24.0, 24.0, 22.0, 19.0, 16.0)   # U4 mirrored about the centre
GDEP_FAMILIES = (dict(beta=[2.1e-3, 0.6e-3], chi=[1.0, 0.0], **{'lambda': 0.0124}),
                 dict(beta=[4.3e-3, 1.4e-3], chi=[1.0, 0.0], **{'lambda': 0.305}))
MEDIA = ('msr_1g_flowing', 'msr_2g_flowing')


def relmax(a, ref) -> float:
    a = np.asarray(a)
    ref = np.asarray(ref)
    den = np.abs(ref).max()
    assert den > 0
    return float(np.abs(a-ref).max()/den)


def dense(A) -> np.ndarray:
    return np.asarray(A.toarray() if sp.issparse(A) else A)


def margin(bound, value) -> float:
    return bound/value if value else math.inf


@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(REPO/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


def material(name):
    """msr_1g_flowing and msr_2g_flowing as shipped (one family); 'gdep2'
    is msr_2g_flowing with two families of group-dependent beta (two
    lambdas, so a per-family error is visible)."""
    if name == 'gdep2':
        med, _ = _material('msr_2g_flowing')
        return dict(med), [dict(p) for p in GDEP_FAMILIES]
    med, pre = _material(name)
    return dict(med), [dict(p) for p in pre]


def garr(med, key, G):
    return np.broadcast_to(np.atleast_1d(np.asarray(med[key], dtype=float)), (G,)).copy()


def groups_of(med) -> int:
    return int(np.atleast_1d(np.asarray(med['D'])).size)


def blanket(med):
    """F2's blanket medium: nu_sigma_f x 0.3, sigma_a x 1.5 (D, v, chi,
    scatter as the medium)."""
    G = groups_of(med)
    out = dict(med)
    out['nu_sigma_f'] = (0.3*garr(med, 'nu_sigma_f', G)).tolist()
    out['sigma_a'] = (1.5*garr(med, 'sigma_a', G)).tolist()
    if G == 1:
        out['nu_sigma_f'] = out['nu_sigma_f'][0]
        out['sigma_a'] = out['sigma_a'][0]
    return out


def own_cells(med, nx, nz, ring_of=None, media=None):
    """(G, nx, nz) arrays of the medium per column (media[ring_of[i]] when
    given), built here."""
    G = groups_of(med)
    cl = {k: np.zeros((G, nx, nz)) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cl['scatter'] = np.zeros((G, G, nx, nz))
    for i in range(nx):
        m = med if ring_of is None else media[ring_of[i]]
        for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            cl[k][:, i, :] = garr(m, k, G)[:, None]
        cl['chi_prompt'][:, i, :] = (garr(m, 'chi_prompt', G) if G > 1 else np.ones(1))[:, None]
        S = np.asarray(m.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
        cl['scatter'][:, :, i, :] = S[:, :, None]
    return cl


# ===========================================================================
# configurations
# ===========================================================================

def conf(name, mname, inlet, plenum=None, *, nx=None, nz=8, tau=TAU, r=1.0, nu_scale=None,
         loop_time_s=None):
    """(spec, system). name: 'xz-u0', 'xz-u4' (8 columns, W 30, U4 mirrored),
    'rz-u0', 'rz-u4' (R 75, 15 columns of 5 cm, U4's rings on faces),
    'rz-u0s', 'rz-u4s' (per cells, the outer ring [65, 75] stagnant with
    F2's blanket medium); spec holds what my_dense needs (open inlet)."""
    med, pre = material(mname)
    G = groups_of(med)
    geom = name[:2]
    if geom == 'xz':
        nx = nx or 8
        grid = fv2d.grid_xz(W_XZ, H, nx, nz)
        prof = np.full(nx, 20.0) if name == 'xz-u0' else np.array(XZ_U4[:nx])
        ring_of, media = None, None
    else:
        nx = nx or 15
        grid = fv2d.grid_rz(R_RZ, H, nx, nz)
        speeds = {'rz-u0': (20.0,)*4, 'rz-u4': U4_SPEEDS, 'rz-u0s': (20.0, 20.0, 20.0, 0.0),
                  'rz-u4s': U4_SPEEDS[:3]+(0.0,)}[name]
        prof = fv2d.ring_profile(grid, U4_EDGES, speeds)
        mid = 0.5*(grid.x_edges[1:]+grid.x_edges[:-1])
        ring_of = np.searchsorted(np.asarray(U4_EDGES), mid)-1
        media = [med, med, med, blanket(med) if name.endswith('s') else med]
    per_cell = name.endswith('s')
    cl = own_cells(med, nx, nz, ring_of, media)
    kw = dict(loop_time_s=(None if inlet == 'open' else (tau if loop_time_s is None
                                                          else loop_time_s)),
              return_fraction=r, verified_band_rad_s=BAND, nu_scale=nu_scale)
    if plenum is not None:
        kw['plenum'] = dict(plenum)
    if per_cell:
        cells = fv2d.ring_cells(grid, U4_EDGES, media)
        for k in cl:
            assert np.array_equal(cells[k], cl[k]), k
        s2 = fv2d.system_2d(grid, prof, inlet, None, pre, cells=cells, **kw)
    else:
        s2 = fv2d.system_2d(grid, prof, inlet, med, pre, **kw)
    spec = dict(grid=grid, geom=geom, x_edges=np.asarray(grid.x_edges, dtype=float),
                z_widths=np.asarray(grid.z_mesh.cell_widths, dtype=float), cells=cl,
                precursors=pre, profile=np.asarray(prof, dtype=float), inlet='open',
                loop_time_s=None, return_fraction=r, faces_x=ZF, faces_z=ZF, G=G,
                tau=tau, plenum=plenum)
    return spec, s2


_CACHE: dict = {}


def built(*args, **kw):
    key = repr(args)+repr(sorted(kw.items()))
    if key not in _CACHE:
        _CACHE[key] = conf(*args, **kw)
    return _CACHE[key]


def plenum_coupling(spec, omega, order=0, plenum=None, mixed_inlet=False):
    """(N, N) dense: the specified plenum inlet entries (or, mixed_inlet, the
    'mixed' inlet's -(u_i/dz_0) h_c w_j), written from the formula."""
    pl = spec['plenum'] if plenum is None else plenum
    G, pre = spec['G'], spec['precursors']
    C = len(pre)
    F = G+C
    u = spec['profile']
    nx = u.size
    nz = spec['z_widths'].size
    N = nx*F*nz
    _, _, _, _, Acol = my_metric(spec['x_edges'], spec['geom'])
    w = u*Acol/np.sum(u*Acol)
    r, tau = spec['return_fraction'], spec['tau']
    A = np.zeros((N, N), dtype=complex)
    for c, p in enumerate(pre):
        a = float(p['lambda'])+1j*omega
        h = r*np.exp(-a*tau)
        if mixed_inlet:
            gb, gm = 0.0, h
        else:
            gb = h*pl['f_b']*np.exp(-a*pl['tau_b'])
            gm = h*(1.0-pl['f_b'])/(1.0+a*pl['tau_m'])
        for i in range(nx):
            row = (i*F+G+c)*nz
            rate = u[i]/spec['z_widths'][0]
            A[row, (i*F+G+c)*nz+nz-1] -= rate*gb
            if order == 0:
                for j in range(nx):
                    A[row, (j*F+G+c)*nz+nz-1] -= rate*gm*w[j]
    return A


def my_plenum_dense(spec, omega, s, order=0):
    """(A0 + s B, A0, B) of the plenum system: the open-inlet dense block
    plus the plenum coupling."""
    full, a0, b = my_dense(spec, omega, s, order)
    P = plenum_coupling(spec, omega, order)
    return full+P, a0+plenum_coupling(spec, 0.0, order), b


def dense_s(a0, b) -> float:
    """1/k, k the largest real eigenvalue of -A0^-1 B (own dense static
    problem)."""
    vals = np.linalg.eigvals(-np.linalg.solve(a0, b))
    return 1.0/float(vals[np.argmax(vals.real)].real)


# ===========================================================================
# PL.3: the block definition against the own dense block
# ===========================================================================

C23_CASES = [(n, m, p) for n in ('rz-u4s', 'xz-u4', 'rz-u4') for m in MEDIA+('gdep2',)
             for p in ('pstar', 'p2')]


@pytest.mark.parametrize('name,mname,pkey', C23_CASES)
def test_c23_dense_blocks(name, mname, pkey, record_property):
    """PL.3: removal_block (omega 0, so the tank's decay enters s),
    fission_block and block(omega) at omega 0, 0.1, 1 and 10 rad/s (r-z
    also order 3) against the open-inlet dense block plus the plenum
    coupling from the specified formula, within 1e-14 relative abs-max; s
    against the own dense eigenvalue within 1e-12 relative."""
    pl = PSTAR if pkey == 'pstar' else PL2
    spec, s2 = built(name, mname, 'plenum', pl)
    assert s2.inlet == 'plenum' and s2.plenum == {k: float(v) for k, v in pl.items()}
    s = s2.nu_scale
    _, a0, b = my_plenum_dense(spec, 0.0, s)
    assert np.all(a0.imag == 0)
    e = {'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real)}
    for w in (0.0, 0.1, 1.0, 10.0):
        e[f'block({w})'] = relmax(dense(s2.block(w)), my_plenum_dense(spec, w, s)[0])
        if spec['geom'] == 'rz':
            e[f'block({w}, m=3)'] = relmax(dense(s2.block(w, order=3)),
                                           my_plenum_dense(spec, w, s, order=3)[0])
    es = abs(s-dense_s(a0.real, b.real))/s
    worst = max(e.values())
    tag = f'c23_{name}_{mname}_{pkey}'
    record_property(f'{tag}_worst', worst)
    record_property(f'{tag}_margin', margin(1e-14, worst))
    record_property(f'{tag}_s_err', es)
    record_property(f'{tag}_s_margin', margin(1e-12, es))
    for k, v in e.items():
        assert v <= 1e-14, (k, v)
    assert es <= 1e-12, es


def test_c23_entries_written_out():
    """The plenum entries of one inlet row read off the block (r-z U4s,
    two families, P*, omega 1, order 0 and 3): the coupling block(plenum) -
    block(open, same cells and s) has entries only in the inlet rows of
    flowing columns, at the outlet cells of flowing columns, equal to the
    formula entry by entry (rel 1e-14); the stagnant column's rows and
    columns hold none; at order 3 only the diagonal (bypass) entries
    remain."""
    spec, s2 = built('rz-u4s', 'gdep2', 'plenum', PSTAR)
    _, s0 = built('rz-u4s', 'gdep2', 'open', nu_scale=s2.nu_scale)
    G, C, nz, nx = s2.G, s2.C, s2.nz, s2.nx
    stag = s2.stagnant_columns
    assert stag == (13, 14)
    for order in (0, 3):
        P = dense(s2.block(1.0, order=order)-s0.block(1.0, order=order))
        ref = plenum_coupling(spec, 1.0, order)
        nzr, nzc = np.nonzero(P)
        rows = {s2.index(G+c, i, 0) for c in range(C) for i in range(nx) if i not in stag}
        cols = {s2.index(G+c, j, nz-1) for c in range(C) for j in range(nx) if j not in stag}
        assert set(nzr.tolist()) <= rows and set(nzc.tolist()) <= cols
        if order == 0:
            assert len(nzr) == C*13*13
        else:
            assert len(nzr) == C*13
            for rr, cc in zip(nzr, nzc):
                assert (cc-rr) == nz-1
        assert relmax(P, ref) <= 1e-14


# ===========================================================================
# PL.1: reductions to 'mixed' and to 'channel'
# ===========================================================================

def rz_sources(G):
    gw = 0 if G == 1 else (0.0, 1.0)
    term_w = (ns.Term('absorption', ns.window(45.0, 55.0), gw, 'relative', 1.0),)
    term_u = (ns.Term('absorption', ns.uniform(), gw, 'relative', 1.0),)
    return [modal.DiskSource('off', modal.disk_channel(37.5, 270.0, 6.0), term_w),
            modal.DiskSource('near', modal.disk_channel(20.0, 45.0, 4.0), term_w),
            modal.DiskSource('ctr', modal.disk_channel(0.0, 0.0, 30.0), term_u)]


def rz_dets(G, patch=True):
    gw = None if G == 1 else [0.0, 1.0]
    out = list(modal.standoff_array(H, 8, 6, 30.0, groups=gw)[:3])
    out += [modal.DiskInCoreDetector('ic1', 20.0, 45.0, 11.17, 16.17, groups=gw),
            modal.DiskInCoreDetector('ic2', 37.5, 135.0, 86.17, 91.17, groups=gw,
                                     normalization='own',
                                     electronics=dict(gain=1.7, time_constant_s=0.03,
                                                      delay_s=0.01))]
    if patch:
        out += [modal.DiskPatchDetector('pa', 30.0, 40.0, 40.0, 60.0, groups=gw),
                modal.DiskPatchDetector('pb', 200.0, 25.0, 20.0, 80.0, groups=gw,
                                        normalization='own')]
    return out


def xz_sources(G):
    gw = 0 if G == 1 else (1.0, 0.5)
    return [modal.Source('ab', modal.transverse_window(7.5, 15.0),
                         (ns.Term('absorption', ns.window(45.0, 55.0), gw, 'relative', 1.0),)),
            modal.Source('fi', modal.transverse_window(7.5, 15.0),
                         (ns.Term('fission', ns.window(45.0, 55.0), gw, 'relative', 1.0),))]


def xz_dets(G):
    gw = None if G == 1 else [0.0, 1.0]
    out = []
    for x in (5.0, 15.0, 25.0):
        for lo, hi in ((20.0, 30.0), (70.0, 80.0)):
            out.append(modal.InCoreDetector(f'i{x:g}_{lo:g}', modal.transverse_point(x),
                                            'window', z_lo_cm=lo, z_hi_cm=hi, groups=gw))
    out += [modal.PatchDetector('pl', 'left', 40.0, 60.0, groups=gw),
            modal.PatchDetector('pr', 'right', 40.0, 60.0, groups=gw, normalization='own',
                                electronics=dict(gain=2.0, delay_s=0.01))]
    return out


def kernels_of(spec, s2, omega=(0.1, 1.0, 10.0), m_max=3):
    if spec['geom'] == 'xz':
        return fv2d.kernel(s2, xz_sources(s2.G), xz_dets(s2.G), np.asarray(omega))['K']
    return fv2d.rz_kernel(s2, rz_sources(s2.G), rz_dets(s2.G), np.asarray(omega),
                          m_max=m_max)['K']


def sparse_equal(A, B) -> bool:
    A = sp.csc_matrix(A)
    B = sp.csc_matrix(B)
    for M in (A, B):
        M.sum_duplicates()
        M.eliminate_zeros()
        M.sort_indices()
    return (A.shape == B.shape and np.array_equal(A.indptr, B.indptr)
            and np.array_equal(A.indices, B.indices) and np.array_equal(A.data, B.data))


C21_NAMES = ('xz-u0', 'xz-u4', 'rz-u0', 'rz-u4', 'rz-u0s', 'rz-u4s')


@pytest.mark.parametrize('name', C21_NAMES)
@pytest.mark.parametrize('mname', MEDIA)
def test_c21a_plenum_to_mixed(name, mname, record_property):
    """PL.1 (a): 'plenum' with f_b = 0 and tau_m = 0 (tau_b 0.5 s, which
    must not matter) against 'mixed' at the same tau and r = 0.9:
    removal_block, fission_block and block(omega) at omega 0, 0.1, 10
    rad/s (r-z also order 3) equal bit for bit, s equal bit for bit; the
    kernels (x-z kernel; r-z rz_kernel, m_max 3, an off-centre source) at
    roundoff, 1e-13 relative abs-max."""
    pl = dict(f_b=0.0, tau_b=0.5, tau_m=0.0)
    spec, sp_ = built(name, mname, 'plenum', pl, r=0.9)
    _, sm = built(name, mname, 'mixed', r=0.9)
    assert sp_.nu_scale == sm.nu_scale
    assert sparse_equal(sp_.removal_block(), sm.removal_block())
    assert sparse_equal(sp_.fission_block(), sm.fission_block())
    orders = (0, 3) if spec['geom'] == 'rz' else (0,)
    for w in (0.0, 0.1, 10.0):
        for m in orders:
            assert sparse_equal(sp_.block(w, order=m), sm.block(w, order=m)), (w, m)
    e = relmax(kernels_of(spec, sp_, m_max=2), kernels_of(spec, sm, m_max=2))
    record_property(f'c21a_{name}_{mname}_kernel', e)
    record_property(f'c21a_{name}_{mname}_kernel_margin', margin(1e-13, e))
    assert e <= 1e-13, e


@pytest.mark.parametrize('name', C21_NAMES)
@pytest.mark.parametrize('mname', MEDIA)
def test_c21b_plenum_to_channel(name, mname, record_property):
    """PL.1 (b): 'plenum' with f_b = 1 and tau_b = 0 (tau_m 2 s, which
    must not matter) against 'channel' at the same tau and r = 0.9: blocks
    within 1e-15 relative abs-max (r-z orders 0 and 3), s within 1e-13
    relative, kernels within 1e-12 relative (x-z kernel; r-z rz_kernel and
    rz_element_kernels at m_max 3 on an off-centre channel section, whose
    orders >= 1 carry the bypass)."""
    pl = dict(f_b=1.0, tau_b=0.0, tau_m=2.0)
    spec, sp_ = built(name, mname, 'plenum', pl, r=0.9)
    _, sc = built(name, mname, 'channel', r=0.9)
    es = abs(sp_.nu_scale-sc.nu_scale)/sc.nu_scale
    e = {'A0': relmax(dense(sp_.removal_block()), dense(sc.removal_block())),
         'F': relmax(dense(sp_.fission_block()), dense(sc.fission_block()))}
    orders = (0, 3) if spec['geom'] == 'rz' else (0,)
    for w in (0.0, 0.1, 10.0):
        for m in orders:
            e[f'block({w}, {m})'] = relmax(dense(sp_.block(w, order=m)),
                                           dense(sc.block(w, order=m)))
    ek = relmax(kernels_of(spec, sp_), kernels_of(spec, sc))
    if spec['geom'] == 'rz':
        G = sp_.G
        gw = 0 if G == 1 else (0.0, 1.0)
        terms = (ns.Term('absorption', ns.uniform(), gw, 'relative', 1.0),)
        shapes = [modal.disk_channel(37.5, 270.0, 6.0)]
        a = fv2d.rz_element_kernels(sp_, rz_dets(G), terms, shapes, [0.1, 1.0, 10.0],
                                    m_max=3)['E']
        b = fv2d.rz_element_kernels(sc, rz_dets(G), terms, shapes, [0.1, 1.0, 10.0],
                                    m_max=3)['E']
        ek = max(ek, relmax(a, b))
    worst = max(e.values())
    tag = f'c21b_{name}_{mname}'
    record_property(f'{tag}_blocks', worst)
    record_property(f'{tag}_blocks_margin', margin(1e-15, worst))
    record_property(f'{tag}_s', es)
    record_property(f'{tag}_kernel', ek)
    record_property(f'{tag}_kernel_margin', margin(1e-12, ek))
    for k, v in e.items():
        assert v <= 1e-15, (k, v)
    assert es <= 1e-13, es
    assert ek <= 1e-12, ek


def test_c21b_orders_carry_the_bypass():
    """The off-centre kernel needs orders >= 1, and they see the bypass: the
    order-1 block of P* differs from the open system's by the bypass
    entries alone (so a builder left on the open base at m >= 1 is a different
    matrix), and the rz_kernel at m_max 3 differs from that at m_max 0 by more
    than 1e-3 relative."""
    spec, s2 = built('rz-u4', 'msr_1g_flowing', 'plenum', PSTAR)
    _, s0 = built('rz-u4', 'msr_1g_flowing', 'open', nu_scale=s2.nu_scale)
    d = dense(s2.block(1.0, order=1)-s0.block(1.0, order=1))
    assert relmax(d, plenum_coupling(spec, 1.0, order=1)) <= 1e-14
    assert np.count_nonzero(d) == s2.C*s2.nx
    k3 = kernels_of(spec, s2, m_max=3)
    k0 = kernels_of(spec, s2, m_max=0)
    assert relmax(k0[:, :, 0], k3[:, :, 0]) > 1e-3


# ===========================================================================
# PL.2: the tank identity on one column
# ===========================================================================

def one_column(inlet, *, plenum=None, r=1.0, nu_scale=None):
    med, pre = material('msr_1g_flowing')
    grid = fv2d.grid_xz(W_XZ, H, 1, 64)
    return fv2d.system_2d(grid, [20.0], inlet, med, pre, loop_time_s=TAU, return_fraction=r,
                          faces_x=RF, plenum=plenum, nu_scale=nu_scale,
                          verified_band_rad_s=BAND)


def tank_sources():
    return [modal.Source('ab', modal.transverse_uniform(),
                         (ns.Term('absorption', ns.window(45.0, 55.0), 0, 'relative', 1.0),)),
            modal.Source('fi', modal.transverse_uniform(),
                         (ns.Term('fission', ns.uniform(), 0, 'relative', 1.0),))]


def tank_dets():
    return [modal.InCoreDetector(f'w{lo:g}', modal.transverse_uniform(), 'window',
                                 z_lo_cm=lo, z_hi_cm=lo+10.0,
                                 normalization=('own' if lo == 45.0 else 'absolute'))
            for lo in (20.0, 45.0, 70.0)]


@pytest.mark.parametrize('tau_m', [0.5, 2.0])
def test_c22_tank_identity(tau_m, record_property):
    """PL.2: one column, reflecting x faces, 'plenum' f_b = 0 (tau_b 0.5 s,
    irrelevant): s against 'channel' with return fraction 1/(1 + lambda
    tau_m) within 1e-13 relative; the kernel at 0.1, 1, 10 rad/s against the
    'mixed' system at that static return fraction with inlet_gain exp(-a
    tau)/(1 + a tau_m), a = lambda + i omega, within 1e-12 relative abs-max."""
    lam = float(material('msr_1g_flowing')[1][0]['lambda'])
    sp_ = one_column('plenum', plenum=dict(f_b=0.0, tau_b=0.5, tau_m=tau_m))
    rs = 1.0/(1.0+lam*tau_m)
    sc = one_column('channel', r=rs)
    sm = one_column('mixed', r=rs)
    es = abs(sp_.nu_scale-sc.nu_scale)/sc.nu_scale
    assert sm.nu_scale == pytest.approx(sc.nu_scale, rel=1e-13, abs=0.0)
    om = np.array([0.1, 1.0, 10.0])
    Kp = fv2d.kernel(sp_, tank_sources(), tank_dets(), om)['K']
    ek = 0.0
    for k, w in enumerate(om):
        a = lam+1j*w
        g = [np.exp(-a*TAU)/(1.0+a*tau_m)]
        Km = fv2d.kernel(sm, tank_sources(), tank_dets(), [w], inlet_gain=g)['K'][0]
        ek = max(ek, relmax(Kp[k], Km))
    # the tank is visible: the r = 1 channel and plain mixed systems differ
    s1 = one_column('channel', r=1.0)
    assert abs(s1.nu_scale-sp_.nu_scale)/sp_.nu_scale > 1e-5
    record_property(f'c22_{tau_m}_s', es)
    record_property(f'c22_{tau_m}_s_margin', margin(1e-13, es))
    record_property(f'c22_{tau_m}_kernel', ek)
    record_property(f'c22_{tau_m}_kernel_margin', margin(1e-12, ek))
    assert es <= 1e-13, es
    assert ek <= 1e-12, ek


# ===========================================================================
# PL.4: column fields
# ===========================================================================

def w1(z_edges, u, omega):
    """The exact cell average of exp(-i k z), k = omega/u, over each axial
    cell (own formula)."""
    z = np.asarray(z_edges, dtype=float)
    dz = np.diff(z)
    zm = 0.5*(z[1:]+z[:-1])
    k = omega/u
    x = 0.5*k*dz
    sinc = np.where(x == 0.0, 1.0, np.sin(x)/np.where(x == 0.0, 1.0, x))
    return np.exp(-1j*k*zm)*sinc


def void_set(s2):
    """Relative absorption -1 (groups with sigma_a > 0), relative fission
    -1 (groups with nu_sigma_f > 0) and the relative removal -1 of each
    scatter > 0, written out (fv2d.void_terms refuses per-cell systems)."""
    med = material('msr_2g_flowing' if s2.G == 2 else 'msr_1g_flowing')[0]
    G = s2.G
    sa, nsf = garr(med, 'sigma_a', G), garr(med, 'nu_sigma_f', G)
    out = [ns.Term('absorption', ns.uniform(), tuple(float(v > 0) for v in sa), 'relative',
                   -1.0),
           ns.Term('fission', ns.uniform(), tuple(float(v > 0) for v in nsf), 'relative',
                   -1.0)]
    if G == 2:
        out.append(noise_field.RemovalTerm(1, 0, 'relative', -1.0))
    return tuple(out)


def z_edges(s2):
    return np.concatenate([[0.0], np.cumsum(s2.grid.z_mesh.cell_widths)])


def my_factors(E, s2, cols, Fw, omega):
    """m[:, q] = sum_(a, k) E[d, a, k] F[a, q] w1_k(u_a)."""
    W1 = np.array([w1(z_edges(s2), float(s2.profile[c]), omega) for c in cols])
    return np.einsum('dak,aq,ak->dq', E, Fw, W1)


XZ_FIELD = [(n, m, i) for n in ('xz-u0', 'xz-u4') for m in MEDIA for i in ('mixed', 'pstar')]


def _inlet(i):
    return ('plenum', PSTAR) if i == 'pstar' else (i, None)


@pytest.mark.parametrize('name,mname,ik', XZ_FIELD)
def test_c24a_xz_against_field_csd_and_element_kernel(name, mname, ik, record_property):
    """PL.4 (a), x-z, uniform medium, every column, F = ones((8, 1)): S_y
    against field_csd(propagating(S_in = 1), transverse_uniform) within
    1e-13 relative abs-max; the factor m against the existing element_kernel
    on whole columns times the own exact cell average of exp(-i k z) at
    each column's own speed within 1e-13 of the term scale sum |E| |w1|
    (|w1| <= 1; the sum over cells cancels at 10 rad/s)."""
    inlet, pl = _inlet(ik)
    spec, s2 = built(name, mname, inlet, pl, nz=16)
    dets, terms = xz_dets(s2.G), void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    out = fv2d.column_field_csd(s2, dets, terms, None, np.ones((8, 1)), om)
    ref = fv2d.field_csd(s2, dets, terms, modal.transverse_uniform(),
                         fv2d.propagating(s2, modal.transverse_uniform(), 1.0), om)
    e_s = relmax(out['S_y'], ref['S_y'])
    e_m = 0.0
    for k, w in enumerate(om):
        E = fv2d.element_kernel(s2, dets, terms, float(w))
        m = my_factors(E, s2, np.arange(8), np.ones((8, 1)), float(w))
        sc = my_factors(np.abs(E), s2, np.arange(8), np.ones((8, 1)), 0.0).real
        e_m = max(e_m, float((np.abs(out['factors'][k]-m)/sc).max()))
    assert out['field_columns'] == list(range(8))
    assert out['column_speeds_cm_s'] == list(s2.profile)
    tag = f'c24a_{name}_{mname}_{ik}'
    record_property(f'{tag}_S', e_s)
    record_property(f'{tag}_S_margin', margin(1e-13, e_s))
    record_property(f'{tag}_m', e_m)
    assert e_s <= 1e-13, e_s
    assert e_m <= 1e-13, e_m


RZ_COLS = [(n, m, i) for n in ('rz-u4', 'rz-u4s', 'rz-u0s') for m in MEDIA
           for i in ('mixed', 'pstar')]


@pytest.mark.parametrize('name,mname,ik', RZ_COLS)
def test_c24b_rz_columns_against_disk_differences(name, mname, ik, record_property):
    """PL.4 (b), r-z: rz_column_element_kernels on the 13 columns inside r
    = 65 cm against differences of rz_element_kernels on centered disks of
    radius e_1, ..., e_13 (each a column edge, an exact projection; m_max
    1, whose order 1 is exactly 0), per (omega, detector, column, axial
    cell) within 1e-12 of the term scale |E_out| + |E_in|; and the sum over
    the columns inside r 30 and 50 cm against rz_element_kernels on that
    disk at m_max 4 within 1e-12 of sum_a |E_a| (part (b)). Detectors:
    three standoff points, in-core points (one 'own' with electronics) and
    two patches (azimuth factor R w)."""
    inlet, pl = _inlet(ik)
    spec, s2 = built(name, mname, inlet, pl)
    G = s2.G
    dets, terms = rz_dets(G), void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    cols = list(range(13))
    res = fv2d.rz_column_element_kernels(s2, dets, terms, om, columns=cols)
    E = res['E']
    assert E.shape == (3, len(dets), 13, s2.nz) and res['columns'] == cols
    e = s2.grid.x_edges
    shapes = [modal.disk_channel(0.0, 0.0, float(e[a+1])) for a in range(13)]
    Ed = fv2d.rz_element_kernels(s2, dets, terms, shapes, om, m_max=1)['E']
    ref = Ed.copy()
    ref[:, :, 1:] = Ed[:, :, 1:]-Ed[:, :, :-1]
    scale = np.abs(Ed).copy()
    scale[:, :, 1:] += np.abs(Ed[:, :, :-1])
    err = float((np.abs(E-ref)/scale).max())
    err_sum = 0.0
    for r_e, n in ((30.0, 6), (50.0, 10)):
        Ek = fv2d.rz_element_kernels(s2, dets, terms, [modal.disk_channel(0.0, 0.0, r_e)],
                                     om, m_max=4)['E'][:, :, 0]
        tot = E[:, :, :n].sum(axis=2)
        sc = np.abs(E[:, :, :n]).sum(axis=2)
        err_sum = max(err_sum, float((np.abs(tot-Ek)/sc).max()))
    tag = f'c24b_{name}_{mname}_{ik}'
    record_property(f'{tag}_col', err)
    record_property(f'{tag}_col_margin', margin(1e-12, err))
    record_property(f'{tag}_sum', err_sum)
    record_property(f'{tag}_sum_margin', margin(1e-12, err_sum))
    assert err <= 1e-12, err
    assert err_sum <= 1e-12, err_sum


@pytest.mark.parametrize('mname', MEDIA)
@pytest.mark.parametrize('ik', ['mixed', 'pstar'])
def test_c24bc_rz_factor_against_element_kernels_and_propagating(mname, ik, record_property):
    """PL.4 (b), (c), r-z: column_field_csd's factor with a partially
    coherent F (q = 2) against the own sum over rz_column_element_kernels
    and the cell factor (1e-13 of the term scale sum |E| |F|); with F = ones on the columns inside a
    centered disk of radius 30 or 50 cm (U0, uniform medium) the factor
    against rz_propagating_kernel on that disk at u_p 20 cm/s, m_max 4,
    within 1e-12 of the term scale sum_(a,k) |E w1|."""
    inlet, pl = _inlet(ik)
    _, s2 = built('rz-u0', mname, inlet, pl)
    G = s2.G
    dets, terms = rz_dets(G), void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    err_c = 0.0
    for r_e, n in ((30.0, 6), (50.0, 10)):
        cols = list(range(n))
        out = fv2d.column_field_csd(s2, dets, terms, cols, np.ones((n, 1)), om)
        ref = fv2d.rz_propagating_kernel(s2, dets, terms, [modal.disk_channel(0.0, 0.0, r_e)],
                                         om, m_max=4, u_p=20.0)['K'][:, :, 0]
        E = fv2d.rz_column_element_kernels(s2, dets, terms, om, columns=cols)['E']
        for k, w in enumerate(om):
            W1 = w1(z_edges(s2), 20.0, float(w))
            scale = np.abs(E[k]*W1[None, None, :]).sum(axis=(1, 2))
            err_c = max(err_c, float((np.abs(out['factors'][k][:, 0]-ref[k])/scale).max()))
    _, s4 = built('rz-u4s', mname, inlet, pl)
    cols = list(range(13))
    F = np.stack([np.ones(13), 0.3*np.linspace(-1.0, 1.0, 13)*np.exp(0.4j*np.arange(13))], 1)
    out = fv2d.column_field_csd(s4, dets, terms, cols, F, om)
    E = fv2d.rz_column_element_kernels(s4, dets, terms, om, columns=cols)['E']
    err_m = max(float((np.abs(out['factors'][k]-my_factors(E[k], s4, cols, F, float(w)))
                       / my_factors(np.abs(E[k]), s4, cols, np.abs(F), 0.0).real).max())
                for k, w in enumerate(om))
    tag = f'c24bc_{mname}_{ik}'
    record_property(f'{tag}_prop', err_c)
    record_property(f'{tag}_prop_margin', margin(1e-12, err_c))
    record_property(f'{tag}_m', err_m)
    assert err_c <= 1e-12, err_c
    assert err_m <= 1e-13, err_m


@pytest.mark.parametrize('name', ['xz-u4', 'rz-u4s'])
@pytest.mark.parametrize('mname', MEDIA)
def test_c24d_superposition_and_column_csd(name, mname, record_property):
    """PL.4 (d), (f): F = diag(sigma) on every flowing column gives S_y =
    sum_a sigma_a^2 m_a m_a^H, m_a the factor of F = e_a, within 1e-13 of
    the term scale; the returned factors are sigma_a m_a; S_col = F F^H (n_c,
    n_c) and the column coherence |S_col,ij|^2/(S_col,ii S_col,jj) for a
    partially coherent F, NaN on a zero row; every S_y passes check_csd,
    detector and column coherence <= 1 + 1e-12."""
    _, s2 = built(name, mname, 'plenum', PSTAR)
    dets = xz_dets(s2.G) if name.startswith('xz') else rz_dets(s2.G)
    terms = void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    cols = [int(c) for c in np.flatnonzero(s2.profile > 0)]
    n = len(cols)
    sig = np.linspace(0.5, 1.5, n)
    out = fv2d.column_field_csd(s2, dets, terms, None, np.diag(sig), om)
    assert out['field_columns'] == cols
    ma = np.empty((om.size, len(dets), n), dtype=complex)
    for a in range(n):
        e_a = np.zeros((n, 1))
        e_a[a, 0] = 1.0
        ma[:, :, a] = fv2d.column_field_csd(s2, dets, terms, cols, e_a, om)['factors'][:, :, 0]
    err_s = 0.0
    for k in range(om.size):
        ref = sum(sig[a]**2*np.outer(ma[k, :, a], ma[k, :, a].conj()) for a in range(n))
        sc = sum(sig[a]**2*np.outer(np.abs(ma[k, :, a]), np.abs(ma[k, :, a]))
                 for a in range(n))
        err_s = max(err_s, float((np.abs(out['S_y'][k]-ref)/sc).max()))
    err_f = relmax(out['factors'], ma*sig[None, None, :])
    # partially coherent F, one zero row
    F = np.stack([np.ones(n), 0.5*np.cos(np.arange(n))+0.2j*np.arange(n)], 1)
    F[2] = 0.0
    o2 = fv2d.column_field_csd(s2, dets, terms, cols, F, om)
    Sc = F@F.conj().T
    assert o2['S_col'].shape == (om.size, n, n)
    assert relmax(o2['S_col'][1], Sc) <= 1e-15
    d = np.real(np.diag(Sc))
    with np.errstate(invalid='ignore', divide='ignore'):
        coh = np.abs(Sc)**2/np.outer(d, d)
    ok = np.outer(d, d) > 0
    cc = o2['column_coherence'][1]
    assert np.all(np.isnan(cc[~ok])) and not np.any(np.isnan(cc[ok]))
    assert relmax(cc[ok], coh[ok]) <= 1e-14
    assert np.any((coh[ok] < 0.95) & (coh[ok] > 0.05))       # partial coherence is exercised
    for o in (out, o2):
        spectra.check_csd(o['S_y'], 'S_y')
        assert np.nanmax(o['coherence']) <= 1.0+1e-12
        assert np.nanmax(o['column_coherence']) <= 1.0+1e-12
        assert relmax(o['S_y'], np.einsum('fdq,feq->fde', o['factors'],
                                          o['factors'].conj())) <= 1e-14
    tag = f'c24d_{name}_{mname}'
    record_property(f'{tag}_S', err_s)
    record_property(f'{tag}_S_margin', margin(1e-13, err_s))
    assert err_s <= 1e-13, err_s
    assert err_f <= 1e-14, err_f


@pytest.mark.parametrize('name', ['xz-u4', 'rz-u4'])
@pytest.mark.parametrize('mname', MEDIA)
def test_c24e_per_cell_broadcast(name, mname, record_property):
    """PL.4 (e): the uniform medium broadcast to cells against medium=,
    plenum P*, a callable F(omega) (n_c, 2): S_y and m within 1e-14
    relative abs-max (the specified bound); rz_column_element_kernels' E (all
    elements, small ones included) within 1e-13 (r-z; own addition)."""
    spec, s2 = built(name, mname, 'plenum', PSTAR, nz=8)
    med, pre = material(mname)
    G = s2.G
    cells = own_cells(med, s2.nx, s2.nz)
    kw = dict(loop_time_s=TAU, plenum=dict(PSTAR), verified_band_rad_s=BAND)
    sc = fv2d.system_2d(s2.grid, s2.profile, 'plenum', None, pre, cells=cells, **kw)
    assert sc.per_cell and not s2.per_cell
    n = s2.nx

    def F(w):
        a = np.arange(n)
        return np.stack([np.ones(n), 0.3*(a-(n-1)/2)/n*np.exp(0.1j*w*a)], 1)
    dets = xz_dets(G) if name.startswith('xz') else rz_dets(G)
    terms = void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    a = fv2d.column_field_csd(s2, dets, terms, None, F, om)
    b = fv2d.column_field_csd(sc, dets, terms, None, F, om)
    e = max(relmax(b['S_y'], a['S_y']), relmax(b['factors'], a['factors']))
    ee = 0.0
    if name.startswith('rz'):
        ee = relmax(fv2d.rz_column_element_kernels(sc, dets, terms, om)['E'],
                    fv2d.rz_column_element_kernels(s2, dets, terms, om)['E'])
    assert a['factor_kind'] == 'callable'
    record_property(f'c24e_{name}_{mname}', e)
    record_property(f'c24e_{name}_{mname}_margin', margin(1e-14, e))
    record_property(f'c24e_{name}_{mname}_E', ee)
    record_property(f'c24e_{name}_{mname}_E_margin', margin(1e-13, ee))
    assert e <= 1e-14, e
    assert ee <= 1e-13, ee


def test_c24_columns_none_and_order():
    """columns=None lists every flowing column (the stagnant ring left out);
    given columns are sorted, and F's rows follow the sorted order."""
    _, s2 = built('rz-u4s', 'msr_1g_flowing', 'plenum', PSTAR)
    dets, terms = rz_dets(1, patch=False), void_set(s2)
    r = fv2d.rz_column_element_kernels(s2, dets, terms, [1.0])
    assert r['columns'] == list(range(13))
    a = fv2d.rz_column_element_kernels(s2, dets, terms, [1.0], columns=[4, 1])
    assert a['columns'] == [1, 4]
    assert np.array_equal(a['E'][0], r['E'][0][:, [1, 4]])


# ===========================================================================
# PL.6: flags and refusals
# ===========================================================================

def omega_res(u, lam, dz, eps=2e-2):
    return math.sqrt(2.0*lam*u*eps/dz)


def test_c26_xz_flag_on_the_slowest_listed_column():
    """x-z: field_csd's rule on the slowest listed column (1024 cells of
    100/1024 cm, so only the fission part can fire below 30 rad/s): two
    columns at 10 and 20 cm/s, bounds 0.567 and 0.801 rad/s (own formula);
    a fission term flags 0.7 rad/s with both columns listed and not with
    the fast column alone; an absorption-only set flags nothing."""
    med, pre = material('msr_1g_flowing')
    grid = fv2d.grid_xz(W_XZ, H, 2, 1024)
    s2 = fv2d.system_2d(grid, [10.0, 20.0], 'plenum', med, pre, loop_time_s=TAU,
                        plenum=dict(PSTAR), verified_band_rad_s=BAND)
    lam = float(pre[0]['lambda'])
    b10, b20 = omega_res(10.0, lam, H/1024), omega_res(20.0, lam, H/1024)
    om = np.array([0.3, 0.7])
    assert b10 < 0.7/1.2 and 0.7*1.1 < b20
    det = [modal.InCoreDetector('iu', modal.transverse_uniform(), 'uniform')]
    fis = (ns.Term('fission', ns.uniform(), 0, 'relative', -1.0),)
    ab = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    both = fv2d.column_field_csd(s2, det, fis, None, np.ones((2, 1)), om)
    assert both['propagating_unverified'].tolist() == [False, True]
    assert both['propagating_verification']['slowest_column'] == 0
    fast = fv2d.column_field_csd(s2, det, fis, [1], np.ones((1, 1)), om)
    assert fast['propagating_unverified'].tolist() == [False, False]
    assert fast['propagating_verification']['slowest_column'] == 1
    absn = fv2d.column_field_csd(s2, det, ab, None, np.ones((2, 1)), om)
    assert absn['propagating_unverified'].tolist() == [False, False]


def test_c26_rz_flag_on_the_slowest_flowing_column():
    """r-z: _rz_propagating_flags, the slowest flowing column: U4 (16 cm/s
    slowest, bound 0.0634 rad/s at dz 12.5 cm) flags 0.066 rad/s; with the
    outer ring stagnant (U4s, slowest flowing 19 cm/s, bound 0.0691 rad/s)
    it does not, and 0.07 is flagged by both. An absorption-only set is
    flagged only where the axial mesh does not resolve the carried pattern,
    omega dz/u > 0.5. By hand, with dz 12.5 cm and 16 cm/s: 0.039, 0.052,
    0.055, and 0.78 at 0.05, 0.066, 0.07, and 1 rad/s, so only the last."""
    lam = float(material('msr_1g_flowing')[1][0]['lambda'])
    dz = H/8
    assert omega_res(16.0, lam, dz) < 0.066/1.03
    assert 0.066*1.03 < omega_res(19.0, lam, dz) < 0.07/1.01
    om = np.array([0.05, 0.066, 0.07, 1.0])
    fis = (ns.Term('fission', ns.uniform(), 0, 'relative', -1.0),)
    ab = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    dets = rz_dets(1, patch=False)
    _, u4 = built('rz-u4', 'msr_1g_flowing', 'plenum', PSTAR)
    _, u4s = built('rz-u4s', 'msr_1g_flowing', 'plenum', PSTAR)
    a = fv2d.column_field_csd(u4, dets, fis, [0, 1], np.ones((2, 1)), om)
    b = fv2d.column_field_csd(u4s, dets, fis, [0, 1], np.ones((2, 1)), om)
    assert a['propagating_unverified'].tolist() == [False, True, True, True]
    assert b['propagating_unverified'].tolist() == [False, False, True, True]
    c = fv2d.column_field_csd(u4, dets, ab, None, np.ones((15, 1)), om)
    assert [round(w*dz/16.0, 3) for w in om] == [0.039, 0.052, 0.055, 0.781]
    assert c['propagating_unverified'].tolist() == [False, False, False, True]


GRADED_Z = (0.0, 4.0, 20.0, 52.0, 84.0, 100.0)          # cells of 4, 16, 32, 32, and 16 cm


def graded_rings(precursors=None):
    """Rings of 64, 32, and 16 cm/s and a stagnant one, one column each, on
    the axial cells of GRADED_Z. k dz = omega 32/16 = 0.5 at 0.25 rad/s for
    the slowest flowing ring, without rounding."""
    med, pre = material('msr_1g_flowing')
    pre = pre if precursors is None else precursors
    z = np.array(GRADED_Z)
    grid = fv2d.grid_rz(40.0, r_edges=[0.0, 10.0, 20.0, 30.0, 40.0],
                        z_mesh=Mesh1D(0.5*(z[1:]+z[:-1]), np.diff(z), H))
    media = [med, med, med, blanket(med)]
    cells = fv2d.ring_cells(grid, grid.x_edges, media)
    return fv2d.system_2d(grid, [64.0, 32.0, 16.0, 0.0], 'channel', None, pre, cells=cells,
                          loop_time_s=TAU, verified_band_rad_s=BAND)


def carried_flags(s2, terms, om, columns=None):
    det = [modal.DiskInCoreDetector('i', 5.0, 0.0, 40.0, 60.0)]
    n = 3 if columns is None else len(columns)
    r = fv2d.column_field_csd(s2, det, terms, columns, np.ones((n, 1)), om)
    return r['propagating_unverified'].tolist(), r['propagating_verification']


@pytest.mark.filterwarnings('error')
def test_rz_flag_where_the_axial_mesh_does_not_resolve_the_pattern():
    """The flag is raised where omega max(dz)/min(u) > 0.5, over the widest
    axial cell and the slowest listed column: not at 0.5 itself, but at the
    next float. Neither the stagnant ring nor a column that is not listed
    enters. Terms without fission are judged alike."""
    s2 = graded_rings()
    absorption = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    for columns, limit in ((None, 0.25), ([0, 1, 2], 0.25), ([2], 0.25), ([0, 1], 0.5),
                           ([0], 1.0)):
        om = [0.01, 0.9*limit, limit, np.nextafter(limit, 1e9), 1.1*limit, 40.0]
        flag, record = carried_flags(s2, absorption, om, columns)
        assert flag == [False, False, False, True, True, True], columns
        assert record['k_dz_bound'] == 0.5
        assert record['k_dz_max'] == pytest.approx(0.5*40.0/limit, rel=1e-15)
        assert record['fission_term'] is False and 'k dz' in record['rule']


@pytest.mark.filterwarnings('error')
def test_rz_flag_joins_the_rule_of_a_fission_term():
    """A fission term keeps its own limit, sqrt(2 lambda u eps/dz) of the
    slowest ring, far below that of the mesh. Without precursors that limit
    is not defined: every omega is flagged with fission, and absorption
    only above the limit of the mesh."""
    s2 = graded_rings()
    fission = (ns.Term('fission', ns.uniform(), 0, 'relative', -1.0),)
    absorption = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    lam = min(float(p['lambda']) for p in material('msr_1g_flowing')[1])
    limit = omega_res(16.0, lam, 32.0)
    assert limit < 0.2
    om = [0.9*limit, 1.1*limit, 0.25, 0.3]
    assert carried_flags(s2, fission, om)[0] == [False, True, True, True]
    assert carried_flags(s2, fission+absorption, om)[0] == [False, True, True, True]
    assert carried_flags(s2, absorption, om)[0] == [False, False, False, True]
    bare = graded_rings(precursors=[])
    assert carried_flags(bare, fission, om)[0] == [True]*4
    assert carried_flags(bare, absorption, om)[0] == [False, False, False, True]


def rz_flag_records():
    """The record of an r-z flag from both functions that write one, on the
    uniform cylinder, a void at 10 cm/s in the second function."""
    med, pre = material('msr_1g_flowing')
    s2 = fv2d.system_2d(fv2d.grid_rz(40.0, 100.0, 4, 4), np.full(4, 20.0), 'channel', med, pre,
                        loop_time_s=TAU, verified_band_rad_s=BAND)
    det = [modal.DiskInCoreDetector('i', 5.0, 0.0, 40.0, 60.0)]
    ab = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    a = fv2d.column_field_csd(s2, det, ab, None, np.ones((4, 1)), [0.1, 1.0])
    b = fv2d.rz_propagating_kernel(s2, det, ab, [modal.disk_channel(20.0, 0.0, 5.0)],
                                   [0.1, 1.0], m_max=1, u_p=10.0)
    return {'column_field_csd': (a, 20.0), 'rz_propagating_kernel': (b, 10.0)}


def test_the_record_of_an_rz_flag_says_what_it_judged():
    """The record names both rules with their quantities, the limit itself,
    which cell and which speed enter, and why the limit is 0.5: the error
    it quotes is (k dz)^2/24 at that limit. Only these words are fixed."""
    assert fv2d.K_DZ_MAX == 0.5 and 0.5**2/24 == pytest.approx(1e-2, rel=0.05)
    for name, (r, speed) in rz_flag_records().items():
        record = r['propagating_verification']
        assert r['propagating_unverified'].tolist() == [False, 25.0/speed > 0.5], name
        assert record['k_dz_max'] == pytest.approx(25.0/speed, rel=1e-15), name
        rule, basis = record['rule'], record['basis']
        for text in ('fission term', 'advected_omega_res', 'k dz = omega dz/u_p > 0.5',
                     'widest axial cell', 'slowest carrier speed'):
            assert text in rule, (name, text)
        for text in ('noise_field._propagating_flags', 'k dz rule', '(k dz)^2/24', 'midpoint',
                     '1e-2 at k dz = 0.5'):
            assert text in basis, (name, text)


def test_the_limit_of_the_mesh_is_one_percent_of_the_cell_average():
    """Why 0.5: the average of exp(-i k z) over a cell falls short of the
    wave at its midpoint by (k dz)^2/24, 1.04 % there. The averages are
    integrals by quadrature; the factor of the kernel has the same ones."""
    s2 = graded_rings()
    z, u = np.array(GRADED_Z), 16.0
    x, q = np.polynomial.legendre.leggauss(30)

    def loss(omega):
        nodes = 0.5*(z[1:]+z[:-1])[:, None]+0.5*np.diff(z)[:, None]*x
        mean = np.exp(-1j*omega/u*nodes)@q/2
        mid = np.exp(-1j*omega/u*0.5*(z[1:]+z[:-1]))
        cov = noise_field.PropagatingCovariance(fv2d._views(s2)[2], 1.0, u)
        assert np.abs(cov.factor(omega)-mean).max() < 1e-13
        return np.abs(mean/mid-1.0)
    at = loss(0.25)
    assert at.argmax() == 2 and at.max() == pytest.approx(0.0104, abs=1e-4)
    assert loss(0.5).max() == pytest.approx(4*0.0104, rel=0.05)
    assert loss(0.125).max() < 0.003


def test_xz_flags_keep_their_own_rule():
    """The limit k dz = 0.5 belongs to r-z. On an x-z mesh of 1024 cells an
    absorption at 20 rad/s in a column of 2 cm/s has k dz = 0.98 and is not
    flagged; above 30 rad/s it is, as by noise_field.field_csd."""
    med, pre = material('msr_1g_flowing')
    s2 = fv2d.system_2d(fv2d.grid_xz(W_XZ, H, 2, 1024), [2.0, 20.0], 'channel', med, pre,
                        loop_time_s=TAU, verified_band_rad_s=BAND)
    det = [modal.InCoreDetector('iu', modal.transverse_uniform(), 'uniform')]
    ab = (ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),)
    om = np.array([0.5, 20.0, 30.0, 30.5])
    assert 20.0*(H/1024)/2.0 > 0.97
    r = fv2d.column_field_csd(s2, det, ab, None, np.ones((2, 1)), om)
    assert r['propagating_unverified'].tolist() == [False, False, False, True]
    assert 'k_dz_max' not in r['propagating_verification']
    view = fv2d._views(s2)[0]
    want, _ = noise_field._propagating_flags(
        view, ab, noise_field.PropagatingCovariance(view, 1.0, 2.0), om)
    assert np.array_equal(r['propagating_unverified'], want)


def test_c26_plenum_parameter_refusals():
    """plenum= required for 'plenum' and refused for every other inlet;
    f_b in [0, 1], tau_b >= 0, tau_m >= 0, finite real, exactly the three
    keys; one loop_time_s. The boundary values f_b 0 and 1, tau 0 are
    accepted."""
    med, pre = material('msr_1g_flowing')
    grid = fv2d.grid_xz(W_XZ, H, 2, 6)

    def mk(inlet='plenum', plenum=dict(PSTAR), loop=TAU):
        return fv2d.system_2d(grid, [20.0, 24.0], inlet, med, pre, loop_time_s=loop,
                              plenum=plenum, nu_scale=1.0, verified_band_rad_s=BAND)
    with pytest.raises(ValueError, match=r"a 'plenum' inlet needs plenum=dict"):
        mk(plenum=None)
    for inlet in ('open', 'channel', 'mixed'):
        with pytest.raises(ValueError, match=r"plenum= is the parameter set of a 'plenum' inlet"):
            mk(inlet=inlet, loop=None if inlet == 'open' else TAU)
    bad = [dict(PSTAR, f_b=-1e-12), dict(PSTAR, f_b=1.0+1e-12), dict(PSTAR, tau_b=-1e-9),
           dict(PSTAR, tau_m=-1e-9), dict(PSTAR, tau_m=math.inf), dict(PSTAR, f_b=math.nan),
           dict(PSTAR, f_b=True), dict(PSTAR, tau_b=1j), dict(PSTAR, tau_m=None),
           dict(f_b=0.3, tau_b=0.5), dict(PSTAR, extra=1.0), [0.3, 0.5, 2.0]]
    for b in bad:
        with pytest.raises(ValueError, match=r'^plenum .*must be'):
            mk(plenum=b)
    with pytest.raises(ValueError, match="'plenum' inlet takes one loop_time_s"):
        mk(loop=[8.0, 9.0])
    for ok in (dict(f_b=0.0, tau_b=0.0, tau_m=0.0), dict(f_b=1.0, tau_b=0.0, tau_m=0.0)):
        s = mk(plenum=ok)
        assert s.plenum == ok
        d = s.describe()
        assert d['plenum']['f_b'] == ok['f_b'] and d['plenum']['card'] == PLENUM_DOC
        assert d['mixed_weights'] is not None
    assert 'plenum' not in mk(inlet='mixed', plenum=None).describe()


def test_c26_api_refusals():
    """inlet_gain (block, kernel) and block_velocity_derivative refused with
    'plenum'; a stagnant column in columns refused by both column functions,
    and rz_column_element_kernels on x-z; F of the wrong shape, or changing q
    with omega, refused."""
    _, s2 = built('rz-u4s', 'msr_1g_flowing', 'plenum', PSTAR)
    _, sx = built('xz-u4', 'msr_1g_flowing', 'plenum', PSTAR)
    with pytest.raises(ValueError, match=r"inlet_gain is refused with a 'plenum' inlet"):
        s2.block(1.0, inlet_gain=[0.5])
    with pytest.raises(ValueError, match=r"inlet_gain is refused with a 'plenum' inlet"):
        fv2d.kernel(sx, xz_sources(1), xz_dets(1), [1.0], inlet_gain=[0.5])
    with pytest.raises(ValueError, match=r"block_velocity_derivative is refused with a 'plenum' inlet"):
        fv2d.block_velocity_derivative(sx, 1.0, [0])
    with pytest.raises(ValueError, match=r"block_velocity_derivative is refused with a 'plenum' inlet"):
        fv2d.block_velocity_derivative(s2, 1.0, [0])
    dets, terms = rz_dets(1, patch=False), void_set(s2)
    for cols in ([0, 13], [14]):
        with pytest.raises(ValueError, match='stagnant'):
            fv2d.rz_column_element_kernels(s2, dets, terms, [1.0], columns=cols)
        with pytest.raises(ValueError, match='stagnant'):
            fv2d.column_field_csd(s2, dets, terms, cols, np.ones((len(cols), 1)), [1.0])
    with pytest.raises(ValueError, match='r-z'):
        fv2d.rz_column_element_kernels(sx, xz_dets(1), terms, [1.0])
    with pytest.raises(ValueError):
        fv2d.column_field_csd(s2, dets, terms, [0, 1], np.ones((3, 1)), [1.0])
    with pytest.raises(ValueError):
        fv2d.column_field_csd(s2, dets, terms, [0, 1], np.ones(2), [1.0])
    with pytest.raises(ValueError, match='must not change'):
        fv2d.column_field_csd(s2, dets, terms, [0, 1],
                              lambda w: np.ones((2, 1 if w < 0.5 else 2)), [0.1, 1.0])


# ===========================================================================
# column_field_csd: the detector-noise term S_e and the
# column order
# ===========================================================================

def _detector_noise(S, seed):
    """A Hermitian positive definite (F, D, D) S_e of the size of S per
    frequency: c_f (B_f B_f^H + 0.1 I)/D, B_f complex normal (fixed seed),
    c_f = max|S_f|."""
    rng = np.random.default_rng(seed)
    nf, D = S.shape[0], S.shape[1]
    out = np.empty_like(S)
    for f in range(nf):
        B = rng.standard_normal((D, D))+1j*rng.standard_normal((D, D))
        out[f] = float(np.abs(S[f]).max())*(B@B.conj().T+0.1*np.eye(D))/D
    return out


@pytest.mark.parametrize('name', ['xz-u4', 'rz-u4s'])
def test_column_field_detector_noise(name, record_property):
    """noise_csd = S_e is added, S_y = sum_q m_q m_q^H + S_e,
    against the same call without S_e plus the own S_e (of the size of the
    signal, so a dropped S_e is off by O(1)) within 1e-14 of max|S_y|; S_e is
    returned as given (a copy) and detector_noise is True; apsd, coherence and
    phase are those of the sum; the factors and S_col are the signal's; without
    noise_csd, S_e is zeros and detector_noise False; an S_e of the wrong
    shape, non-Hermitian, or not positive semidefinite is refused
    (ValueError)."""
    _, s2 = built(name, 'msr_1g_flowing', 'plenum', PSTAR)
    dets = xz_dets(1) if name.startswith('xz') else rz_dets(1, patch=False)
    terms = void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    cols = [int(c) for c in np.flatnonzero(s2.profile > 0)]
    n = len(cols)
    F = np.stack([np.ones(n), 0.4*np.cos(np.arange(n))+0.3j*np.arange(n)/n], 1)
    sig = fv2d.column_field_csd(s2, dets, terms, None, F, om)
    assert sig['detector_noise'] is False
    assert sig['S_e'].shape == sig['S_y'].shape and not np.any(sig['S_e'])
    Se = _detector_noise(sig['S_y'], 20261216)
    Se_in = Se.copy()
    out = fv2d.column_field_csd(s2, dets, terms, None, F, om, noise_csd=Se_in)
    ref = sig['S_y']+Se
    err = relmax(out['S_y'], ref)
    # the S_e is not small against the signal: dropping it is an O(1) error
    assert relmax(sig['S_y'], ref) > 0.1
    assert out['detector_noise'] is True
    assert np.array_equal(out['S_e'], Se) and out['S_e'] is not Se_in
    assert np.array_equal(Se_in, Se)
    assert relmax(out['apsd'], spectra.apsd(ref)) <= 1e-14
    assert relmax(out['coherence'], spectra.coherence(ref)) <= 1e-13
    assert np.array_equal(out['factors'], sig['factors'])
    assert np.array_equal(out['S_col'], sig['S_col'])
    record_property(f'se_{name}', err)
    record_property(f'se_{name}_margin', margin(1e-14, err))
    assert err <= 1e-14, err
    bad = [Se[:, :-1, :-1], Se[0], np.concatenate([Se, Se[:1]], 0)]
    nh = Se.copy()
    nh[:, 0, 1] += 0.5*np.abs(Se).max()
    neg = -Se
    for b in bad+[nh, neg]:
        with pytest.raises(ValueError):
            fv2d.column_field_csd(s2, dets, terms, None, F, om, noise_csd=b)


def test_column_field_csd_refuses_unsorted_columns():
    """Columns not strictly increasing ([4, 1], [1, 4, 2]) or
    repeated ([2, 2], [1, 3, 3]) are refused with ValueError, every one a
    valid flowing column of the system; x-z and r-z (rz_column_element_kernels
    still sorts, test_c24_columns_none_and_order)."""
    _, sx = built('xz-u4', 'msr_1g_flowing', 'plenum', PSTAR)
    _, sr = built('rz-u4s', 'msr_1g_flowing', 'plenum', PSTAR)
    for s2, dets in ((sx, xz_dets(1)), (sr, rz_dets(1, patch=False))):
        terms = void_set(s2)
        assert all(s2.profile[c] > 0 for c in (1, 2, 3, 4))
        for cols in ([4, 1], [1, 4, 2], [2, 2], [1, 3, 3]):
            with pytest.raises(ValueError):
                fv2d.column_field_csd(s2, dets, terms, cols, np.ones((len(cols), 1)), [1.0])
        with pytest.raises(ValueError, match='strictly increasing'):
            fv2d.column_field_csd(s2, dets, terms, [4, 1], np.ones((2, 1)), [1.0])


@pytest.mark.parametrize('name', ['xz-u4', 'rz-u4s'])
def test_column_field_csd_row_a_acts_on_columns_a(name, record_property):
    """Behavior of an accepted (sorted) list: row a of F acts
    on columns[a]. With columns [1, 4, 6] a factor nonzero only in row a
    gives the S_y and factor of the single-column call on columns[a] with
    that row; the same row on columns=None (every flowing column) at the
    position of columns[a] gives it too; within 1e-14 of max|S_y| (a
    misordered row lands on another column at another speed, O(1))."""
    _, s2 = built(name, 'msr_1g_flowing', 'plenum', PSTAR)
    dets = xz_dets(1) if name.startswith('xz') else rz_dets(1, patch=False)
    terms = void_set(s2)
    om = np.array([0.1, 1.0, 10.0])
    cols = [1, 4, 6]
    allc = [int(c) for c in np.flatnonzero(s2.profile > 0)]
    assert set(cols) <= set(allc)
    row = np.array([[0.7-0.2j, 0.3j]])                     # (1, q = 2)
    err = 0.0
    singles = {}
    for a, c in enumerate(cols):
        one = fv2d.column_field_csd(s2, dets, terms, [c], row, om)
        singles[c] = one
        F = np.zeros((3, 2), dtype=complex)
        F[a] = row[0]
        three = fv2d.column_field_csd(s2, dets, terms, cols, F, om)
        Fa = np.zeros((len(allc), 2), dtype=complex)
        Fa[allc.index(c)] = row[0]
        every = fv2d.column_field_csd(s2, dets, terms, None, Fa, om)
        assert three['field_columns'] == cols and one['field_columns'] == [c]
        for o in (three, every):
            err = max(err, relmax(o['S_y'], one['S_y']), relmax(o['factors'], one['factors']))
    # the single-column results differ between the listed columns (the test
    # can see a row paired with another column)
    for c, d in ((1, 4), (4, 6), (1, 6)):
        assert relmax(singles[c]['S_y'], singles[d]['S_y']) > 1e-3, (c, d)
    record_property(f'order_{name}', err)
    record_property(f'order_{name}_margin', margin(1e-14, err))
    assert err <= 1e-14, err
