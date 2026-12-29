"""Stagnant columns and ring media in
``msrnoise.fv2d`` (``system_2d(..., cells=...)`` with a profile entry
exactly 0.0, ``ring_profile`` with a stagnant ring, ``ring_cells``), checks
F2.1-F2.6. F2.0 (the default path bit for bit) is the unchanged result of
every other fv2d module.

References are derived in the tests from the specification and the documented
FV definitions, never from the code under test or its records:

* F2.1: the dense 2-D block of ``tests/test_fv2d_cells.my_dense`` (per
  column ``tests/fv_percell_ref.blocks``, written from the FV equations; at
  u = 0 its precursor rows are (lambda + i omega) C - sum_h beta_h f
  nu_sigma_f,h phi_h, no advection and, since the rate u/dz is 0, no loop
  entry; the mixed coupling -(u_i/dz_0) h_c w_j with w_j = u_j A_j/sum_k
  u_k A_k, so a stagnant column's rows and weight are 0), A0, F and the
  block at omega 0, 0.3, 30 rad/s (r-z also order 3) within 1e-14 relative
  abs-max on the specified six-column x-z and ten-column r-z configurations,
  both media, open, channel and mixed inlets.
* F2.2: every column stagnant on an x-z strip with reflecting x faces
  against the 1-D u = 0 block ``uzero.coupled_block`` (the column blocks
  of the 2-D matrix, the transverse coupling taken back by the test's own
  operator, within 1e-15), s against the dense eigenvalue of the 1-D
  stagnant problem (``fv_percell_ref.blocks`` at u = 0, 1e-12), and the
  kernel of a relative absorption read by window detectors against the
  1-D adjoint solve y = A^-T r on ``uzero.coupled_block`` (1e-10; factor
  1/W for absolute, 1 for own-normalized detectors).
* F2.3: the limit u -> 0 of a ring speed: e(1e-3)/e(1e-4) in [9, 11] for s
  and the in-core kernel (first order in delta).
* F2.4: a core flowing with a channel inlet of loop time 0 and return 1
  (precursors uniform in z, so advection cancels) beside stagnant blanket
  and reflector rings is the all-stagnant system: s 1e-12, phi0 1e-10, the
  F2.5 kernels 1e-10.
* F2.5: an independent mpmath (30 digits) solution of the infinite
  three-region cylinder (core [0, 60], blanket [60, 80], reflector [80,
  100] cm, zero flux at R): per region the modes kappa_j^2 of det(D kappa^2
  + A_r(omega)) = 0 (eigenvalues of -D^-1 A_r), J0 (I0 for kappa^2 < 0) in
  the core, J0/Y0 (I0/K0) in the shells, flux and current D phi'
  continuity at 60 and 80 cm; the static scale s the smallest root of the
  determinant (flux positive in every group, checked), the production
  normalization of fv2d (sum s nu_sigma_f phi dV = 1 over the cylinder);
  the response to a relative core absorption (forcing -sigma_a,g w_g
  phi0_g on the core) as the particular solution (D kappa0_m^2 +
  A_r(omega))^-1 b_m per static core mode plus the homogeneous modes, the
  delayed fission folded as lambda/(lambda + i omega); cell means by the
  antiderivatives r J1/kappa, r Y1/kappa, r I1/q, -r K1/q. Meshes n_r 40,
  80, 160, 320 (the kernels' holding cell is ``flowing.cell_index``'s, as
  rz_kernel's documented rule).
* F2.6: the refusals of the specified API list (messages matched, so a
  refusal further down with another message does not pass), the
  ``ring_cells`` rules, the ``advected_omega_res`` bound over the flowing
  columns, the mixed weights, ``describe()``.

Default suite only (under 40 s on the reference machine; no stored run records). The roundoff-level
values (F2.1 <= 1e-14, F2.2 <= 1e-15 and 1e-12, F2.4) are junit
properties with their margins, run on the native and the Haswell kernel.
No kernel-dependent double is pinned.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
import scipy.sparse as sp

import fv_percell_ref as R
from msrnoise import config, flowing, fv2d, modal, uzero
from msrnoise import noise_sim as ns
from test_fv2d_cells import my_dense, my_metric, my_transverse

REPO = Path(__file__).resolve().parents[1]
F2 = 'docs/METHODS.md, "Two dimensions"'
F2_RE = r'docs/METHODS\.md, "Two dimensions"'
BAND = (0.1, 1.0e3)
ZF = ('zero_flux', 'zero_flux')
RF = ('reflecting', 'reflecting')
GDEP_FAMILIES = (dict(beta=[2.1e-3, 0.6e-3], chi=[1.0, 0.0], **{'lambda': 0.0124}),
                 dict(beta=[4.3e-3, 1.4e-3], chi=[1.0, 0.0], **{'lambda': 0.305}))
GDEP_CHI = [0.75, 0.25]
MEDIA = ('msr_1g_flowing', 'msr_2g_flowing')


def relmax(a, ref) -> float:
    a = np.asarray(a)
    ref = np.asarray(ref)
    den = np.abs(ref).max()
    assert den > 0
    return float(np.abs(a-ref).max()/den)


def dense(A) -> np.ndarray:
    return np.asarray(A.toarray() if sp.issparse(A) else A)


@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(REPO/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


def material(name):
    """The specified media: msr_1g_flowing as shipped; msr_2g_flowing with the
    'gdep' families (beta per group) and chi_prompt [0.75, 0.25]."""
    med, pre = _material(name)
    med = dict(med)
    if name == 'msr_2g_flowing':
        med['chi_prompt'] = list(GDEP_CHI)
        return med, [dict(p) for p in GDEP_FAMILIES]
    return med, [dict(p) for p in pre]


def garr(med, key, G):
    return np.broadcast_to(np.atleast_1d(np.asarray(med[key], dtype=float)), (G,)).copy()


def groups_of(med) -> int:
    return int(np.atleast_1d(np.asarray(med['D'])).size)


# ===========================================================================
# the F2 configurations (x-z six columns, r-z ten columns)
# ===========================================================================

XZ_PROFILE = (0.0, 20.0, 24.0, 24.0, 20.0, 0.0)
RZ_RINGS = (0.0, 45.0, 60.0, 75.0)
RZ_SPEEDS = (20.0, 16.0, 0.0)


def f2_spec(geom, mname, inlet, nz=16, stag_speed=0.0, tau=8.0):
    """x-z W = 30, H = 100, 6 columns, (0, 20, 24, 24, 20, 0) cm/s, column 0
    a reflector (nu_sigma_f 0, sigma_a x 0.1) and column 5 a blanket
    (nu_sigma_f x 0.3, sigma_a x 1.5); r-z R = 75, H = 100, 10 columns, rings
    [0, 45] 20, [45, 60] 16, [60, 75] stagnant (blanket); flowing columns D x
    (1 + 0.05 i); inlets open, channel (tau, r = 1), mixed (tau, r = 1).
    stag_speed: the speed given to the stagnant columns (F2.3)."""
    med, pre = material(mname)
    G = groups_of(med)
    if geom == 'xz':
        grid = fv2d.grid_xz(30.0, 100.0, 6, nz)
        prof = np.array(XZ_PROFILE)
    else:
        grid = fv2d.grid_rz(75.0, 100.0, 10, nz)
        e = grid.x_edges
        mid = 0.5*(e[1:]+e[:-1])
        prof = np.where(mid < 45.0, 20.0, np.where(mid < 60.0, 16.0, 0.0))
    nx = grid.nx
    stag = prof == 0.0
    cl = {k: np.zeros((G, nx, nz)) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    for i in range(nx):
        D, v = garr(med, 'D', G), garr(med, 'v', G)
        sa, nsf = garr(med, 'sigma_a', G), garr(med, 'nu_sigma_f', G)
        if stag[i] and geom == 'xz' and i == 0:
            sa, nsf = 0.1*sa, 0.0*nsf
        elif stag[i]:
            sa, nsf = 1.5*sa, 0.3*nsf
        else:
            D = D*(1.0+0.05*i)
        for k, a in (('D', D), ('v', v), ('sigma_a', sa), ('nu_sigma_f', nsf)):
            cl[k][:, i, :] = a[:, None]
    chi = garr(med, 'chi_prompt', G) if G > 1 else np.ones(1)
    cl['chi_prompt'] = np.broadcast_to(chi[:, None, None], (G, nx, nz)).copy()
    S = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    cl['scatter'] = np.broadcast_to(S[:, :, None, None], (G, G, nx, nz)).copy()
    prof = np.where(stag, stag_speed, prof)
    return dict(grid=grid, geom=geom, x_edges=np.asarray(grid.x_edges, dtype=float),
                z_widths=np.asarray(grid.z_mesh.cell_widths, dtype=float), cells=cl,
                precursors=pre, profile=prof, inlet=inlet,
                loop_time_s=(None if inlet == 'open' else tau), return_fraction=1.0,
                faces_x=ZF, faces_z=ZF, stagnant=tuple(int(i) for i in np.flatnonzero(stag)))


def spec_system(spec, **kw):
    return fv2d.system_2d(spec['grid'], spec['profile'], spec['inlet'], None,
                          spec['precursors'], cells=spec['cells'],
                          loop_time_s=spec['loop_time_s'],
                          return_fraction=spec['return_fraction'], faces_x=spec['faces_x'],
                          faces_z=spec['faces_z'], verified_band_rad_s=BAND, **kw)


_CACHE: dict = {}


def built(geom, mname, inlet):
    key = (geom, mname, inlet)
    if key not in _CACHE:
        spec = f2_spec(geom, mname, inlet)
        _CACHE[key] = (spec, spec_system(spec))
    return _CACHE[key]


F21_CASES = [(g, m, i) for g in ('xz', 'rz') for m in MEDIA for i in ('open', 'channel', 'mixed')]


# ===========================================================================
# F2.1: the blocks against the own dense block
# ===========================================================================

@pytest.mark.parametrize('geom,mname,inlet', F21_CASES)
def test_f21_dense_blocks(geom, mname, inlet, record_property):
    """F2.1: removal_block, fission_block, block(omega) at omega 0, 0.3 and
    30 rad/s (r-z also order 3 at 0.3 and 30) against my_dense within
    1e-14 relative abs-max; the stagnant columns are the specified ones; s far from
    1 so the scale on a stagnant column's nu_sigma_f is visible."""
    spec, s2 = built(geom, mname, inlet)
    assert s2.stagnant_columns == spec['stagnant'] and spec['stagnant']
    s = s2.nu_scale
    assert abs(s-1.0) > 0.2
    _, a0, b = my_dense(spec, 0.0, s)
    e = {'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real)}
    for w in (0.0, 0.3, 30.0):
        e[f'block({w})'] = relmax(dense(s2.block(w)), my_dense(spec, w, s)[0])
        if geom == 'rz':
            e[f'block({w}, m=3)'] = relmax(dense(s2.block(w, order=3)),
                                           my_dense(spec, w, s, order=3)[0])
    worst = max(e.values())
    record_property(f'f21_{geom}_{mname}_{inlet}_worst', worst)
    record_property(f'f21_{geom}_{mname}_{inlet}_margin', 1e-14/worst if worst else math.inf)
    for k, v in e.items():
        assert v <= 1e-14, (k, v)


def test_f21_stagnant_rows_explicit():
    """The stagnant column's rows written out (x-z, 2-G, mixed, column 5,
    a blanket): precursor diagonal exactly lambda_c + i omega, flux-to-
    precursor entries -beta_cg s nu_sigma_f,g, emission -chi_cg lambda_c on
    the flux rows, no entry in a precursor row outside the column, no
    advection subdiagonal; the inlet row of a flowing column has no entry
    in a stagnant column."""
    spec, s2 = built('xz', 'msr_2g_flowing', 'mixed')
    G, C, nz = s2.G, s2.C, s2.nz
    w = 0.3
    A = dense(s2.block(w))
    pre = spec['precursors']
    nsf = s2.nu_scale*spec['cells']['nu_sigma_f']
    i = 5
    for c, p in enumerate(pre):
        for k in range(nz):
            row = s2.index(G+c, i, k)
            nzc = set(np.flatnonzero(A[row]).tolist())
            want = {s2.index(G+c, i, k)} | {s2.index(g, i, k) for g in range(G)}
            assert nzc == want, (c, k, sorted(nzc - want))
            assert A[row, row] == complex(p['lambda'], w)
            for g in range(G):
                assert A[row, s2.index(g, i, k)] == pytest.approx(
                    -p['beta'][g]*nsf[g, i, k], rel=1e-15, abs=0.0)
            for g in range(G):
                assert A[s2.index(g, i, k), row] == pytest.approx(
                    -p['chi'][g]*p['lambda'], rel=1e-15, abs=0.0)
    # the inlet rows of the flowing columns reach no stagnant column
    for j in range(s2.nx):
        for c in range(C):
            row = s2.index(G+c, j, 0)
            for st in s2.stagnant_columns:
                for f in range(G+C):
                    assert np.all(A[row, s2.index(f, st, 0):s2.index(f, st, nz-1)+1] == 0) \
                        or j == st


def test_f21_stagnant_loop_time_ignored(record_property):
    """A 'channel' loop time given for a stagnant column is ignored: the
    block with per-column loop times (3, 8, 8, 8, 8, 13) s equals the one
    with 8 s everywhere bit for bit, and describe() records the stagnant
    columns and the note."""
    spec, s2 = built('xz', 'msr_2g_flowing', 'channel')
    sp2 = dict(spec, loop_time_s=np.array([3.0, 8.0, 8.0, 8.0, 8.0, 13.0]))
    t2 = spec_system(sp2, nu_scale=s2.nu_scale)
    for w in (0.0, 0.3):
        a, b = s2.block(w), t2.block(w)
        assert (abs(a-b)).max() == 0
    d = s2.describe()
    assert d['stagnant_columns'] == [0, 5]
    assert 'stagnant' in d['profile_note'] and F2 in d['profile_note']
    assert 'ignored' in d['profile_note']


ASYM_CASES = [('xz', 'msr_1g_flowing', 'channel', ('zero_flux', 'reflecting')),
              ('xz', 'msr_2g_flowing', 'mixed', ('reflecting', 'zero_flux')),
              ('rz', 'msr_2g_flowing', 'open', ('zero_flux', 'reflecting'))]


@pytest.mark.parametrize('geom,mname,inlet,faces_z', ASYM_CASES)
def test_f21_asymmetric_z_faces(geom, mname, inlet, faces_z, record_property):
    """F2.1 with asymmetric z faces, zero_flux at one end and reflecting
    at the other (fv2d's two face kinds; every other stagnant-column test
    has ZF or RF): removal_block, fission_block and block(omega) at 0, 0.3 and
    30 rad/s against my_dense, whose per-column blocks take left =
    faces_z[0] at z = 0 and right = faces_z[1] at z = H for flowing and
    stagnant columns alike, within 1e-14; and nu_scale against the
    dominant eigenvalue of the own dense static problem, s = 1/k with k the
    largest real eigenvalue of -A0^-1 B, within 1e-12 relative. A stagnant
    column assembled with its z faces swapped moves A0 by 1.3e-2 to 2.1e-2
    relative abs-max and s by 5.0e-3 to 9.1e-3 relative on these three
    cases."""
    spec = dict(f2_spec(geom, mname, inlet), faces_z=faces_z)
    s2 = spec_system(spec)
    assert s2.stagnant_columns == spec['stagnant'] and spec['stagnant']
    s = s2.nu_scale
    _, a0, b = my_dense(spec, 0.0, s)
    vals = np.linalg.eigvals(-np.linalg.solve(a0.real, b.real))
    k = float(vals[np.argmax(vals.real)].real)
    e = {'s': abs(s-1.0/k)*k,
         'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real)}
    for w in (0.0, 0.3, 30.0):
        e[f'block({w})'] = relmax(dense(s2.block(w)), my_dense(spec, w, s)[0])
    tag = f'asym_{geom}_{mname}_{inlet}'
    record_property(f'{tag}_s_err', e['s'])
    record_property(f'{tag}_s_margin', 1e-12/e['s'] if e['s'] else math.inf)
    worst = max(v for key, v in e.items() if key != 's')
    record_property(f'{tag}_worst', worst)
    record_property(f'{tag}_margin', 1e-14/worst if worst else math.inf)
    assert e['s'] <= 1e-12, e
    for key, v in e.items():
        if key != 's':
            assert v <= 1e-14, (key, v)


# ===========================================================================
# F2.6 (part): mixed weights, advected_omega_res, describe
# ===========================================================================

@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_mixed_weights_flow_weighted(geom):
    """'mixed' weights u_j A_j/sum_k u_k A_k (x-z A = dx, r-z pi (r_(j+1)^2
    - r_j^2)): 0 on stagnant columns, positive on flowing ones."""
    spec, s2 = built(geom, 'msr_1g_flowing', 'mixed')
    _, _, _, _, Acol = my_metric(spec['x_edges'], geom)
    u = spec['profile']
    ref = u*Acol/np.sum(u*Acol)
    w = s2.mixed_weights()
    assert relmax(w, ref) <= 1e-15
    assert np.all(w[list(s2.stagnant_columns)] == 0.0)
    assert np.all(w[u > 0] > 0)
    assert s2.describe()['mixed_weights'] == pytest.approx(ref.tolist(), rel=1e-15, abs=0.0)


@pytest.mark.parametrize('geom,mname', [(g, m) for g in ('xz', 'rz') for m in MEDIA])
def test_advected_omega_res_over_flowing_columns(geom, mname):
    """advected_omega_res: the minimum over the flowing columns of
    sqrt(2 lambda_min u_i eps/dz_max) (noise_sim's N5 bound), None per
    stagnant column, u_min the slowest flowing speed, the stagnant columns
    listed; never 0."""
    spec, s2 = built(geom, mname, 'channel')
    lam = min(float(p['lambda']) for p in spec['precursors'])
    dz = float(np.max(spec['z_widths']))
    u = spec['profile']
    res = fv2d.advected_omega_res(s2)
    want = [None if ui == 0 else math.sqrt(2.0*lam*ui*ns.ADVECTED_EPS/dz) for ui in u]
    assert res['per_column_rad_s'][0 if geom == 'xz' else 8] is None
    for got, ref in zip(res['per_column_rad_s'], want):
        if ref is None:
            assert got is None
        else:
            assert got == pytest.approx(ref, rel=1e-14, abs=0.0)
    bound = min(x for x in want if x is not None)
    assert res['omega_res_rad_s'] == pytest.approx(bound, rel=1e-14, abs=0.0)
    assert res['omega_res_rad_s'] > 0
    assert res['u_min_cm_s'] == float(u[u > 0].min())
    assert res['stagnant_columns'] == list(spec['stagnant'])
    # the flag of an advected source reads it: above the bound, not at every omega
    k = fv2d.kernel if geom == 'xz' else None
    if k is not None:
        e = spec['x_edges']
        src = modal.Source('adv', modal.transverse_window(e[1], e[5]),
                           (ns.Term('absorption', ns.advected(), 0, 'relative', 1.0),))
        det = modal.InCoreDetector('d', modal.transverse_window(e[2], e[3]), 'window',
                                   z_lo_cm=25.0, z_hi_cm=75.0, groups=None if mname.startswith(
                                       'msr_1g') else (1.0, 1.0))
        out = k(s2, [src], [det], (0.5*bound, 2.0*bound))
        assert out['advected_above_omega_res'][:, 0].tolist() == [False, True]


def test_describe_keys_only_with_stagnant_columns():
    """describe(): the key stagnant_columns and the stagnant profile note
    only with stagnant columns; a flowing per-cell system and a medium
    system keep the record unchanged (no key, the original note), and
    stagnant_columns is () there."""
    spec = f2_spec('xz', 'msr_1g_flowing', 'channel', stag_speed=5.0)
    s2 = spec_system(spec)
    assert s2.stagnant_columns == ()
    d = s2.describe()
    assert 'stagnant_columns' not in d
    assert d['profile_note'] == "one salt speed per column; the medium's u is not used"
    med, pre = material('msr_1g_flowing')
    m2 = fv2d.system_2d(spec['grid'], 20.0, 'open', med, pre, verified_band_rad_s=BAND)
    assert m2.stagnant_columns == () and 'stagnant_columns' not in m2.describe()
    res = fv2d.advected_omega_res(s2)
    assert 'stagnant_columns' not in res


# ===========================================================================
# kernel with stagnant columns against the own dense solve
# ===========================================================================

@pytest.mark.parametrize('inlet', ['mixed', 'channel'])
def test_kernel_with_stagnant_columns_dense(inlet, record_property):
    """x-z kernel (adjoint and forward) on the 2-G configuration = rows^T
    A^-1 b with A = my_dense (fv2d.forcing and detector_rows for b and the
    rows), within 1e-11 relative, at 0.5 and 5 rad/s; a relative fission
    on the whole width (the blanket's s nu_sigma_f in its forcing) and a
    relative absorption on the reflector column."""
    spec, s2 = built('xz', 'msr_2g_flowing', inlet)
    e = spec['x_edges']
    srcs = [modal.Source('f', modal.transverse_uniform(),
                         (ns.Term('fission', ns.window(25.0, 75.0), (1.0, 1.0), 'relative', 1.0),)),
            modal.Source('a', modal.transverse_window(e[0], e[1]),
                         (ns.Term('absorption', ns.uniform(), (1.0, 0.5), 'relative', 1.0),))]
    dets = [modal.InCoreDetector('w0', modal.transverse_window(e[0], e[1]), 'window',
                                 z_lo_cm=25.0, z_hi_cm=75.0, groups=(0.0, 1.0)),
            modal.InCoreDetector('w3', modal.transverse_window(e[3], e[4]), 'window',
                                 z_lo_cm=50.0, z_hi_cm=75.0, groups=(1.0, 1.0)),
            modal.PatchDetector('pr', 'right', 25.0, 75.0, groups=(0.0, 1.0))]
    rows = fv2d.detector_rows(s2, dets)
    worst = 0.0
    for w in (0.5, 5.0):
        A = my_dense(spec, w, s2.nu_scale)[0]
        Kref = rows@np.linalg.solve(A, fv2d.forcing(s2, srcs, w))
        for method in ('adjoint', 'forward'):
            K = fv2d.kernel(s2, srcs, dets, (w,), method=method)['K'][0]
            err = relmax(K, Kref)
            worst = max(worst, err)
            assert err <= 1e-11, (w, method, err)
    record_property(f'kernel_dense_{inlet}_worst', worst)


# ===========================================================================
# F2.2: every column stagnant against the 1-D u = 0 block
# ===========================================================================

W22, NX22, NZ22, H22 = 30.0, 3, 40, 100.0
OM22 = (0.1, 1.0, 10.0, 100.0)


@functools.lru_cache(maxsize=None)
def f22(mname):
    med, pre = material(mname)
    G = groups_of(med)
    grid = fv2d.grid_xz(W22, H22, NX22, NZ22)
    cl = {k: np.broadcast_to(garr(med, k, G)[:, None, None], (G, NX22, NZ22)).copy()
          for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    chi = garr(med, 'chi_prompt', G) if G > 1 else np.ones(1)
    cl['chi_prompt'] = np.broadcast_to(chi[:, None, None], (G, NX22, NZ22)).copy()
    S = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    cl['scatter'] = np.broadcast_to(S[:, :, None, None], (G, G, NX22, NZ22)).copy()
    s2 = fv2d.system_2d(grid, 0.0, 'open', None, pre, cells=cl, faces_x=RF, faces_z=ZF,
                        verified_band_rad_s=BAND)
    return med, pre, G, grid, cl, s2


def _uzero_medium(med, G, scale):
    m = {k: garr(med, k, G).tolist() for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    m['nu_sigma_f'] = (scale*garr(med, 'nu_sigma_f', G)).tolist()
    if G > 1:
        m['chi_prompt'] = garr(med, 'chi_prompt', G).tolist()
        m['scatter'] = np.asarray(med['scatter'], dtype=float).tolist()
    m['u'] = 0.0
    return m


def _f22_1d(mname):
    """The own 1-D stagnant problem: (A0, B) of fv_percell_ref.blocks at
    u = 0, the dominant eigenvalue k of -A0^-1 B and its flux at unit
    production sum s nu_sigma_f phi dz = 1 (s = 1/k)."""
    med, pre, G, grid, cl, _ = f22(mname)
    zw = np.asarray(grid.z_mesh.cell_widths, dtype=float)
    a0, b = R.blocks(zw, cl['D'][:, 0, :], cl['v'][:, 0, :], cl['sigma_a'][:, 0, :],
                     cl['nu_sigma_f'][:, 0, :], cl['chi_prompt'][:, 0, :],
                     cl['scatter'][:, :, 0, :], pre, u=0.0, omega=0.0,
                     left='zero_flux', right='zero_flux')
    vals, vecs = np.linalg.eig(-np.linalg.solve(a0.real, b.real))
    j = int(np.argmax(vals.real))
    k = float(vals[j].real)
    x = vecs[:, j].real
    n = NZ22
    phi = x[:G*n].reshape(G, n)
    phi = phi/np.sign(phi.sum())
    s = 1.0/k
    nsf = garr(med, 'nu_sigma_f', G)
    P = sum(s*nsf[g]*np.sum(phi[g]*zw) for g in range(G))
    return k, phi/P


@pytest.mark.parametrize('mname', MEDIA)
def test_f22_blocks_against_uzero(mname, record_property):
    """F2.2: each column's diagonal block of the 2-D block at s
    nu_sigma_f, with the transverse coupling (reflecting x faces, the
    test's own operator) taken back, against uzero.coupled_block (u = 0)
    within 1e-15 relative abs-max at omega 0, 0.1, 10 rad/s; the column
    blocks off the diagonal are minus the transverse coupling on the flux
    rows only (bitwise counts are properties)."""
    med, pre, G, grid, cl, s2 = f22(mname)
    C, nz = s2.C, NZ22
    F = G+C
    e = np.asarray(grid.x_edges, dtype=float)
    T = [my_transverse(e, cl['D'][g, :, 0], RF, 'xz') for g in range(G)]
    um = _uzero_medium(med, G, s2.nu_scale)
    worst, bitwise, total = 0.0, 0, 0
    for w in (0.0, 0.1, 10.0):
        A = dense(s2.block(w))
        ref = dense(uzero.coupled_block(grid.z_mesh, um, pre, w, left='zero_flux',
                                        right='zero_flux'))
        for i in range(NX22):
            for j in range(NX22):
                blk = A[i*F*nz:(i+1)*F*nz, j*F*nz:(j+1)*F*nz].copy()
                tr = np.zeros_like(blk)
                for g in range(G):
                    tr[g*nz:(g+1)*nz, g*nz:(g+1)*nz] = -T[g][i, j]*np.eye(nz)
                if i == j:
                    got = blk-tr
                    err = relmax(got, ref)
                    worst = max(worst, err)
                    bitwise += int(np.count_nonzero(got == ref))
                    total += got.size
                    assert err <= 1e-15, (w, i, err)
                else:
                    assert np.array_equal(blk != 0, tr != 0), (w, i, j)
                    if np.any(tr):
                        assert relmax(blk, tr) <= 1e-15, (w, i, j)
    record_property(f'f22_{mname}_block_worst', worst)
    record_property(f'f22_{mname}_block_margin', 1e-15/worst if worst else math.inf)
    record_property(f'f22_{mname}_block_bitwise', f'{bitwise}/{total}')


@pytest.mark.parametrize('mname', MEDIA)
def test_f22_scale_and_kernel(mname, record_property):
    """F2.2: s within 1e-12 relative of 1/k of the own dense 1-D stagnant
    problem; W phi0 of every column within 1e-10 of the 1-D flux; the
    kernel of a relative absorption window term read by window detectors
    (absolute: factor 1/W; own-normalized: 1) within 1e-10 relative of
    the 1-D adjoint solve y = A^-T r on uzero.coupled_block at omega 0.1,
    1, 10, 100 rad/s (adjoint and forward routes)."""
    med, pre, G, grid, cl, s2 = f22(mname)
    k, phi1 = _f22_1d(mname)
    es = abs(s2.nu_scale*k-1.0)
    record_property(f'f22_{mname}_s', es)
    assert es <= 1e-12
    for i in range(NX22):
        assert relmax(W22*s2.phi0[:, i, :], phi1) <= 1e-10
    gt = 0 if G == 1 else (1.0, 0.5)
    gw = None if G == 1 else (1.0, 1.0)
    go = None if G == 1 else (0.0, 1.0)
    term = ns.Term('absorption', ns.window(30.0, 60.0), gt, 'relative', 1.0)
    e = np.asarray(grid.x_edges, dtype=float)
    dets = []
    for i in range(NX22):
        tr = modal.transverse_window(e[i], e[i+1])
        dets += [modal.InCoreDetector(f'w{i}', tr, 'window', z_lo_cm=40.0, z_hi_cm=70.0,
                                      groups=gw),
                 modal.InCoreDetector(f'o{i}', tr, 'window', z_lo_cm=10.0, z_hi_cm=25.0,
                                      groups=go, normalization='own')]
    srcs = [modal.Source('a', modal.transverse_uniform(), (term,))]
    # own 1-D forcing and rows
    zw = np.asarray(grid.z_mesh.cell_widths, dtype=float)
    zc = np.cumsum(zw)-0.5*zw
    C = len(pre)
    n = NZ22
    tw = np.atleast_1d(np.asarray(gt, dtype=float)) if G > 1 else np.ones(1)
    sa = garr(med, 'sigma_a', G)
    b = np.zeros((G+C)*n, dtype=complex)
    win = ((zc > 30.0) & (zc < 60.0)).astype(float)
    for g in range(G):
        b[g*n:(g+1)*n] = -tw[g]*sa[g]*phi1[g]*win

    def row(lo, hi, wts):
        ov = ((zc > lo) & (zc < hi)).astype(float)*zw
        r = np.zeros((G+C)*n)
        ww = np.ones(1) if wts is None else np.asarray(wts, dtype=float)
        for g in range(G):
            r[g*n:(g+1)*n] = ww[g]*ov/ov.sum()
        return r

    r_abs, r_own = row(40.0, 70.0, gw), row(10.0, 25.0, go)
    x0 = np.concatenate([phi1.ravel(), np.zeros(C*n)])
    y0_own = r_own@x0
    um = _uzero_medium(med, G, s2.nu_scale)
    worst = 0.0
    out = {m: fv2d.kernel(s2, srcs, dets, OM22, method=m)['K'] for m in ('adjoint', 'forward')}
    for f, w in enumerate(OM22):
        A1 = dense(uzero.coupled_block(grid.z_mesh, um, pre, w, left='zero_flux',
                                       right='zero_flux'))
        K_abs = np.linalg.solve(A1.T, r_abs)@b
        K_own = (np.linalg.solve(A1.T, r_own)@b)/y0_own
        for m, K2 in out.items():
            for i in range(NX22):
                for j, ref in ((2*i, K_abs/W22), (2*i+1, K_own)):
                    err = abs(K2[f, j, 0]-ref)/abs(ref)
                    worst = max(worst, err)
                    assert err <= 1e-10, (m, w, dets[j].name, err)
    record_property(f'f22_{mname}_kernel_worst', worst)
    record_property(f'f22_{mname}_kernel_margin', 1e-10/worst if worst else math.inf)


# ===========================================================================
# F2.5 reference: the infinite three-region cylinder by mpmath
# ===========================================================================

F25_R, F25_H = 100.0, 100.0
F25_EDGES = (0.0, 60.0, 80.0, 100.0)
F25_NR = (40, 80, 160, 320)
F25_OMEGA = (0.1, 1.0, 10.0)
F25_DET_R = (0.0, 30.0, 70.0, 90.0)
F25_DPS = 30

MEDIA_1G = (dict(D=1.0, v=2.2e5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2),
            dict(D=1.2, v=2.2e5, sigma_a=1.5e-2, nu_sigma_f=3.0e-3),
            dict(D=0.9, v=2.2e5, sigma_a=2.0e-3, nu_sigma_f=0.0))
PRE_1G = (dict(beta=0.0064, **{'lambda': 0.0784}),)
MEDIA_2G = (dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[2.0e-3, 1.73e-2],
                 nu_sigma_f=[1.0e-3, 2.02e-2], scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
                 chi_prompt=[1.0, 0.0]),
            dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[3.0e-3, 2.5e-2],
                 nu_sigma_f=[3.0e-4, 4.0e-3], scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
                 chi_prompt=[1.0, 0.0]),
            dict(D=[1.3, 0.9], v=[1.8e7, 4.0e5], sigma_a=[1.0e-4, 3.0e-3],
                 nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 0.0], [1.0e-2, 0.0]],
                 chi_prompt=[1.0, 0.0]))
PRE_2G = (dict(beta=[6.4e-3, 6.4e-3], chi=[1.0, 0.0], **{'lambda': 0.0784}),)


def f25_media(G):
    return (MEDIA_1G, PRE_1G) if G == 1 else (MEDIA_2G, PRE_2G)


class _Reg:
    """One region's group data in mpmath."""

    def __init__(self, med: dict, G: int):
        a = lambda k: [mp.mpf(float(x)) for x in np.broadcast_to(  # noqa: E731
            np.atleast_1d(np.asarray(med[k], dtype=float)), (G,))]
        self.D, self.v, self.sa, self.nsf = a('D'), a('v'), a('sigma_a'), a('nu_sigma_f')
        S = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
        self.S = [[mp.mpf(float(S[g, h])) for h in range(G)] for g in range(G)]
        chi = np.atleast_1d(np.asarray(med.get('chi_prompt', [1.0]), dtype=float))
        self.chi = [mp.mpf(float(c)) for c in chi]


def _amat(reg, pre, s, w, G):
    """A_r(omega): sigma_a + out-scatter + i omega/v on the diagonal, minus
    the scatter in, minus the prompt births s chi_p,g (1 - B_h) nsf_h and
    the delayed births s chi_d,cg beta_ch nsf_h lambda_c/(lambda_c + i
    omega) (stagnant precursors)."""
    iw = mp.mpc(0, w)
    A = mp.matrix(G, G)
    for g in range(G):
        out = sum((reg.S[h][g] for h in range(G) if h != g), mp.mpf(0))
        A[g, g] += reg.sa[g]+out+iw/reg.v[g]
        for h in range(G):
            if h != g:
                A[g, h] -= reg.S[g][h]
            Bh = sum((mp.mpf(float(np.atleast_1d(p['beta'])[min(h, np.size(p['beta'])-1)]))
                      for p in pre), mp.mpf(0))
            A[g, h] -= s*reg.chi[g]*(1-Bh)*reg.nsf[h]
            for p in pre:
                lam = mp.mpf(float(p['lambda']))
                bch = mp.mpf(float(np.atleast_1d(p['beta'])[min(h, np.size(p['beta'])-1)]))
                chd = mp.mpf(float(np.atleast_1d(p.get('chi', [1.0]))[g]))
                A[g, h] -= s*chd*bch*reg.nsf[h]*lam/(lam+iw)
    return A


def _modes(reg, A, G, static):
    """[(kind, k, e)]: the eigenpairs kappa^2, e of -D^-1 A. static (A
    real): kind 'J' (J0, Y0 of k = sqrt(kappa^2)) for kappa^2 > 0, 'I'
    (I0, K0 of q = sqrt(-kappa^2)) for kappa^2 < 0, sorted by kappa^2
    descending, e real with e[0] = 1 (e[1] = 1 when e[0] = 0); otherwise
    kind 'J' with complex k (principal root)."""
    M = mp.matrix(G, G)
    for g in range(G):
        for h in range(G):
            M[g, h] = -A[g, h]/reg.D[g]
    if G == 1:
        pairs = [(M[0, 0], [mp.mpf(1)])]
    else:
        a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        disc = mp.sqrt((a-d)**2/4+b*c)
        pairs = []
        for lam in ((a+d)/2+disc, (a+d)/2-disc):
            if abs(b) > 0:
                e = [b, lam-a]
            elif abs(c) > 0:
                e = [lam-d, c]
            else:
                e = [mp.mpf(1), mp.mpf(0)] if lam == a else [mp.mpf(0), mp.mpf(1)]
            e = [x/e[0] for x in e] if abs(e[0]) > mp.mpf(10)**-25*abs(e[1]) \
                else [x/e[1] for x in e]
            pairs.append((lam, e))
    out = []
    for k2, e in pairs:
        if static:
            assert abs(mp.im(k2)) <= mp.mpf(10)**-25*abs(k2)
            k2 = mp.re(k2)
            e = [mp.re(x) for x in e]
            out.append(('J', mp.sqrt(k2), e, k2) if k2 > 0 else ('I', mp.sqrt(-k2), e, k2))
        else:
            out.append(('J', mp.sqrt(k2), e, k2))
    if static:
        out.sort(key=lambda t: -t[3])
    return out


_BES: dict = {}


def _bes(fam, n, x):
    """mpmath Bessel function fam in 'J', 'Y', 'I', 'K' of order n at x,
    memoized (the slow Y and K are evaluated once per argument; every
    evaluation at F25_DPS digits)."""
    key = (fam, n, x)
    if key not in _BES:
        fn = {'J': mp.besselj, 'Y': mp.bessely, 'I': mp.besseli, 'K': mp.besselk}[fam]
        _BES[key] = fn(n, x)
    return _BES[key]


def _f(kind, k, r, which):
    """The pair (f1, f2) of the basis at r: which 0 the values (J0(kr),
    Y0(kr)) or (I0(kr), K0(kr)); 1 the derivatives (-k J1, -k Y1) or (k I1,
    -k K1); 2 the antiderivatives of f r, (r J1/k, r Y1/k) or (r I1/k, -r
    K1/k). At r = 0 only f1 (the regular solution) is defined."""
    r = mp.mpf(r)
    if r == 0:
        return (mp.mpf(1), None) if which == 0 else (mp.mpf(0), None)
    x = k*r
    if kind == 'J':
        if which == 0:
            return (_bes('J', 0, x), _bes('Y', 0, x))
        j1, y1 = _bes('J', 1, x), _bes('Y', 1, x)
        return (-k*j1, -k*y1) if which == 1 else (r*j1/k, r*y1/k)
    if which == 0:
        return (_bes('I', 0, x), _bes('K', 0, x))
    i1, k1 = _bes('I', 1, x), _bes('K', 1, x)
    return (k*i1, -k*k1) if which == 1 else (r*i1/k, -r*k1/k)


class Cylinder:
    """The three-region infinite cylinder of F2.5 at G groups (mpmath)."""

    def __init__(self, G: int):
        self.G = G
        meds, pre = f25_media(G)
        self.pre = pre
        with mp.workdps(F25_DPS):
            self.regs = [_Reg(m, G) for m in meds]
            self.a1, self.a2, self.Rr = (mp.mpf(F25_EDGES[1]), mp.mpf(F25_EDGES[2]),
                                         mp.mpf(F25_EDGES[3]))
            self._static()

    # --- the homogeneous matrix -------------------------------------------
    def _matrix(self, modes):
        G = self.G
        n = 5*G
        M = mp.matrix(n, n)
        core, bl, rf = modes
        Dc, Db, Dr = self.regs[0].D, self.regs[1].D, self.regs[2].D
        for j, (kind, k, e, _) in enumerate(core):
            f1, d1 = _f(kind, k, self.a1, 0)[0], _f(kind, k, self.a1, 1)[0]
            for g in range(G):
                M[g, j] += e[g]*f1
                M[G+g, j] += Dc[g]*e[g]*d1
        for j, (kind, k, e, _) in enumerate(bl):
            (f1, f2), (d1, d2) = _f(kind, k, self.a1, 0), _f(kind, k, self.a1, 1)
            (h1, h2), (q1, q2) = _f(kind, k, self.a2, 0), _f(kind, k, self.a2, 1)
            for g in range(G):
                M[g, G+2*j] -= e[g]*f1
                M[g, G+2*j+1] -= e[g]*f2
                M[G+g, G+2*j] -= Db[g]*e[g]*d1
                M[G+g, G+2*j+1] -= Db[g]*e[g]*d2
                M[2*G+g, G+2*j] += e[g]*h1
                M[2*G+g, G+2*j+1] += e[g]*h2
                M[3*G+g, G+2*j] += Db[g]*e[g]*q1
                M[3*G+g, G+2*j+1] += Db[g]*e[g]*q2
        for j, (kind, k, e, _) in enumerate(rf):
            (h1, h2), (q1, q2) = _f(kind, k, self.a2, 0), _f(kind, k, self.a2, 1)
            z1, z2 = _f(kind, k, self.Rr, 0)
            for g in range(G):
                M[2*G+g, 3*G+2*j] -= e[g]*h1
                M[2*G+g, 3*G+2*j+1] -= e[g]*h2
                M[3*G+g, 3*G+2*j] -= Dr[g]*e[g]*q1
                M[3*G+g, 3*G+2*j+1] -= Dr[g]*e[g]*q2
                M[4*G+g, 3*G+2*j] += e[g]*z1
                M[4*G+g, 3*G+2*j+1] += e[g]*z2
        return M

    def _static_modes(self, s):
        return [_modes(r, _amat(r, self.pre, s, 0, self.G), self.G, True) for r in self.regs]

    def _det(self, s):
        M = self._matrix(self._static_modes(mp.mpf(s)))
        return mp.re(mp.det(M))

    # --- the static state ---------------------------------------------------
    def _static(self):
        grid = [mp.mpf(x) for x in np.linspace(0.6, 2.6, 41)]
        vals = [self._det(x) for x in grid]
        br = next(i for i in range(len(grid)-1) if vals[i]*vals[i+1] < 0)
        s = mp.findroot(self._det, (grid[br], grid[br+1]), solver='anderson')
        assert grid[br] < s < grid[br+1]
        self.s = s
        self.smodes = self._static_modes(s)
        M = self._matrix(self.smodes)
        n = 5*self.G
        # the null vector: unknown 0 fixed to 1, the last equation dropped
        Ar = mp.matrix(n-1, n-1)
        br_ = mp.matrix(n-1, 1)
        for i in range(n-1):
            br_[i] = -M[i, 0]
            for j in range(1, n):
                Ar[i, j-1] = M[i, j]
        x = mp.lu_solve(Ar, br_)
        coef = [mp.mpf(1)]+[x[i] for i in range(n-1)]
        res = sum(M[n-1, j]*coef[j] for j in range(n))
        scale = max(abs(M[n-1, j]*coef[j]) for j in range(n))
        assert abs(res) <= mp.mpf(10)**(-F25_DPS+8)*scale
        self.scoef = coef
        P = self._production()
        self.scoef = [c/P for c in coef]
        for r in np.linspace(0.0, F25_R, 101)[:-1]:
            ph = self.static_value(r)
            assert all(p > 0 for p in ph), (r, ph)

    def _region(self, r):
        r = mp.mpf(r)
        return 0 if r < self.a1 else (1 if r < self.a2 else 2)

    def _unk(self, reg, j):
        G = self.G
        return [(j,), (G+2*j, G+2*j+1), (3*G+2*j, 3*G+2*j+1)][reg]

    def _combo(self, modes, coef, reg, r, which):
        """sum over the region's modes of coef e_j f_j (which: 0 value, 1
        derivative, 2 antiderivative of f r)."""
        G = self.G
        out = [mp.mpc(0)]*G
        for j, (kind, k, e, _) in enumerate(modes[reg]):
            fs = _f(kind, k, r, which)
            for c_i, fv in zip(self._unk(reg, j), fs):
                if fv is None:
                    continue
                for g in range(G):
                    out[g] += coef[c_i]*e[g]*fv
        return out

    def static_value(self, r):
        with mp.workdps(F25_DPS):
            return [mp.re(x) for x in self._combo(self.smodes, self.scoef, self._region(r), r, 0)]

    def _production(self):
        tot = mp.mpf(0)
        ed = [mp.mpf(x) for x in F25_EDGES]
        for reg in range(3):
            hi = self._combo(self.smodes, self.scoef, reg, ed[reg+1], 2)
            lo = self._combo(self.smodes, self.scoef, reg, ed[reg], 2)
            for g in range(self.G):
                tot += self.s*self.regs[reg].nsf[g]*mp.re(hi[g]-lo[g])
        return 2*mp.pi*mp.mpf(F25_H)*tot

    def static_means(self, edges):
        """(G, n) the exact means of phi0 over the annuli of edges (weight r)."""
        with mp.workdps(F25_DPS):
            out = np.empty((self.G, len(edges)-1))
            for i in range(len(edges)-1):
                lo, hi = mp.mpf(float(edges[i])), mp.mpf(float(edges[i+1]))
                reg = self._region((lo+hi)/2)
                a = self._combo(self.smodes, self.scoef, reg, hi, 2)
                b = self._combo(self.smodes, self.scoef, reg, lo, 2)
                den = (hi*hi-lo*lo)/2
                for g in range(self.G):
                    out[g, i] = float(mp.re(a[g]-b[g])/den)
            return out

    # --- the response to the relative core absorption -----------------------
    def response(self, w, tw):
        """The coefficient vector of the response at omega w to the forcing
        -tw_g sigma_a,g phi0_g on the core, and the particular part
        [(kind, k, X)] (X the group vector of each static core mode)."""
        with mp.workdps(F25_DPS):
            G = self.G
            regs = self.regs
            dyn = [_modes(r, _amat(r, self.pre, self.s, mp.mpf(w), G), G, False)
                   for r in regs]
            A = _amat(regs[0], self.pre, self.s, mp.mpf(w), G)
            part = []
            for j, (kind, k, e, k2) in enumerate(self.smodes[0]):
                q = mp.matrix(G, 1)
                for g in range(G):
                    q[g] = -mp.mpf(float(tw[g]))*regs[0].sa[g]*e[g]*self.scoef[j]
                Mj = mp.matrix(G, G)
                for g in range(G):
                    for h in range(G):
                        Mj[g, h] = A[g, h]+(regs[0].D[g]*k2 if g == h else 0)
                X = mp.lu_solve(Mj, q)
                part.append((kind, k, [X[g] for g in range(G)]))
            M = self._matrix(dyn)
            rhs = mp.matrix(5*G, 1)
            for kind, k, X in part:
                f1, d1 = _f(kind, k, self.a1, 0)[0], _f(kind, k, self.a1, 1)[0]
                for g in range(G):
                    rhs[g] -= X[g]*f1
                    rhs[G+g] -= regs[0].D[g]*X[g]*d1
            x = mp.lu_solve(M, rhs)
            return dyn, [x[i] for i in range(5*G)], part

    def response_mean(self, sol, lo, hi):
        """(G,) the exact mean of the response over the annulus [lo, hi]."""
        dyn, coef, part = sol
        with mp.workdps(F25_DPS):
            lo, hi = mp.mpf(float(lo)), mp.mpf(float(hi))
            reg = self._region((lo+hi)/2)
            a = self._combo(dyn, coef, reg, hi, 2)
            b = self._combo(dyn, coef, reg, lo, 2)
            val = [a[g]-b[g] for g in range(self.G)]
            if reg == 0:
                for kind, k, X in part:
                    ah = _f(kind, k, hi, 2)[0]
                    al = _f(kind, k, lo, 2)[0]
                    for g in range(self.G):
                        val[g] += X[g]*(ah-al)
            den = (hi*hi-lo*lo)/2
            return np.array([complex(v/den) for v in val])


@functools.lru_cache(maxsize=None)
def cylinder(G):
    return Cylinder(G)


@functools.lru_cache(maxsize=None)
def f25_fv(G, nr, inlet='open'):
    """The F2.5 FV system (every column stagnant, open inlet) or, with
    inlet 'channel', F2.4's (the core at 20 cm/s, loop time 0, return 1;
    blanket and reflector stagnant), built with ring_cells."""
    meds, pre = f25_media(G)
    grid = fv2d.grid_rz(F25_R, F25_H, nr, 2)
    cells = fv2d.ring_cells(grid, F25_EDGES, meds)
    speeds = (0.0, 0.0, 0.0) if inlet == 'open' else (20.0, 0.0, 0.0)
    prof = fv2d.ring_profile(grid, F25_EDGES, speeds)
    return fv2d.system_2d(grid, prof, inlet, None, [dict(p) for p in pre], cells=cells,
                          loop_time_s=(None if inlet == 'open' else 0.0), return_fraction=1.0,
                          faces_x=ZF, faces_z=RF, verified_band_rad_s=BAND)


def f25_source(G):
    gt = 0 if G == 1 else (1.0, 1.0)
    return modal.DiskSource('core', modal.disk_channel(0.0, 0.0, 60.0),
                            (ns.Term('absorption', ns.uniform(), gt, 'relative', 1.0),))


def f25_dets(G):
    gw = None if G == 1 else (0.0, 1.0)
    return [modal.DiskInCoreDetector(f'r{int(r)}', r, 0.0, 0.0, F25_H, groups=gw)
            for r in F25_DET_R]


@functools.lru_cache(maxsize=None)
def f25_kernel(G, nr, inlet='open'):
    s2 = f25_fv(G, nr, inlet)
    return fv2d.rz_kernel(s2, [f25_source(G)], f25_dets(G), F25_OMEGA, m_max=0)['K'][:, :, 0]


def _order(e):
    return math.log2(e[160]/e[320])


@pytest.mark.parametrize('G', [1, 2])
def test_f25_scale(G, record_property):
    """F2.5 (a): e(n_r) = |s_FV/s_exact - 1|; e(320) <= 5e-5 (1-G), 1e-4
    (2-G); observed order from e(160), e(320) in [1.8, 2.2]."""
    cyl = cylinder(G)
    s_ex = float(cyl.s)
    e = {nr: abs(f25_fv(G, nr).nu_scale/s_ex-1.0) for nr in F25_NR}
    p = _order(e)
    bound = 5e-5 if G == 1 else 1e-4
    record_property(f'f25_{G}g_s_exact', s_ex)
    record_property(f'f25_{G}g_s_err', [e[n] for n in F25_NR])
    record_property(f'f25_{G}g_s_order', p)
    record_property(f'f25_{G}g_s_margin', bound/e[320])
    assert e[320] <= bound
    assert 1.8 <= p <= 2.2


@pytest.mark.parametrize('G', [1, 2])
def test_f25_flux(G, record_property):
    """F2.5 (b): phi0 per group against the exact means over each radial
    cell (unit production on both sides), relative abs-max: e(320) <= 1e-3,
    order >= 1.8 unless e(320) <= 1e-6; phi0 uniform in z."""
    cyl = cylinder(G)
    e = {g: {} for g in range(G)}
    for nr in F25_NR:
        s2 = f25_fv(G, nr)
        assert relmax(s2.phi0[:, :, 1], s2.phi0[:, :, 0]) <= 1e-12
        ref = cyl.static_means(s2.grid.x_edges)
        for g in range(G):
            e[g][nr] = relmax(s2.phi0[g, :, 0], ref[g])
    for g in range(G):
        p = _order(e[g])
        record_property(f'f25_{G}g_phi{g}_err', [e[g][n] for n in F25_NR])
        record_property(f'f25_{G}g_phi{g}_order', p)
        record_property(f'f25_{G}g_phi{g}_margin', 1e-3/e[g][320])
        assert e[g][320] <= 1e-3
        assert e[g][320] <= 1e-6 or p >= 1.8, (g, p)


@pytest.mark.parametrize('G', [1, 2])
def test_f25_kernels(G, record_property):
    """F2.5 (c): the kernel of a relative absorption on the core
    (disk_channel(0, 0, 60), uniform axial shape) read by
    DiskInCoreDetector at r = 0, 30, 70, 90 cm over the whole height (group
    weights (0, 1) at 2-G) against the exact mean of the reference response
    over the detector's holding radial cell (flowing.cell_index), at 0.1,
    1, 10 rad/s: e(320) <= 5e-4, order >= 1.8 unless e(320) <= 1e-6, per
    (detector, omega)."""
    cyl = cylinder(G)
    tw = (1.0,) if G == 1 else (1.0, 1.0)
    dw = np.ones(1) if G == 1 else np.array([0.0, 1.0])
    sols = {w: cyl.response(w, tw) for w in F25_OMEGA}
    worst = (0.0, None)
    for d, r in enumerate(F25_DET_R):
        for f, w in enumerate(F25_OMEGA):
            e = {}
            for nr in F25_NR:
                s2 = f25_fv(G, nr)
                b = flowing.cell_index(s2.grid.x_mesh, r)
                ed = s2.grid.x_edges
                ref = complex(dw@cyl.response_mean(sols[w], ed[b], ed[b+1]))
                e[nr] = abs(f25_kernel(G, nr)[f, d]-ref)/abs(ref)
            p = _order(e)
            tag = f'f25_{G}g_r{int(r)}_w{w:g}'
            record_property(f'{tag}_err', [e[n] for n in F25_NR])
            record_property(f'{tag}_order', p)
            record_property(f'{tag}_margin', 5e-4/e[320])
            if e[320] > worst[0]:
                worst = (e[320], tag)
            assert e[320] <= 5e-4, (tag, e)
            assert e[320] <= 1e-6 or p >= 1.8, (tag, p, e)
    record_property(f'f25_{G}g_kernel_worst', list(worst))


def test_f25_reference_sees_the_blanket_scale():
    """The reference is not insensitive to the blanket's s scaling: the exact s
    with the blanket's nu_sigma_f unscaled (s on the core only) differs from s
    by more than 2e-4 relative (4.1e-4), 4 times the F2.5 (a) bound."""
    cyl = cylinder(1)
    with mp.workdps(F25_DPS):
        meds, pre = f25_media(1)

        def det_unscaled(s):
            modes = []
            for i, reg in enumerate(cyl.regs):
                si = s if i == 0 else mp.mpf(1)
                modes.append(_modes(reg, _amat(reg, pre, si, 0, 1), 1, True))
            return mp.re(mp.det(cyl._matrix(modes)))

        s0 = mp.findroot(det_unscaled, cyl.s)
    assert abs(s0/cyl.s-1) > 2e-4


# ===========================================================================
# F2.4: flow-stagnant identity
# ===========================================================================

@pytest.mark.parametrize('G', [1, 2])
def test_f24_flow_stagnant_identity(G, record_property):
    """F2.4: the core flowing at 20 cm/s (channel, loop time 0, return 1),
    blanket and reflector stagnant, against every column stagnant (open
    inlet), n_r 40: s within 1e-12 relative; phi0 within 1e-10 relative
    abs-max; the F2.5 kernels within 1e-10 relative at 0.1, 1, 10 rad/s."""
    a, b = f25_fv(G, 40, 'channel'), f25_fv(G, 40, 'open')
    assert a.stagnant_columns == tuple(range(24, 40)) and b.stagnant_columns == tuple(range(40))
    es = abs(a.nu_scale/b.nu_scale-1.0)
    ep = relmax(a.phi0, b.phi0)
    Ka, Kb = f25_kernel(G, 40, 'channel'), f25_kernel(G, 40, 'open')
    ek = float(np.max(np.abs(Ka-Kb)/np.abs(Kb)))
    record_property(f'f24_{G}g', dict(s=es, phi0=ep, kernel=ek))
    record_property(f'f24_{G}g_margins', dict(s=1e-12/max(es, 1e-300),
                                              phi0=1e-10/max(ep, 1e-300),
                                              kernel=1e-10/max(ek, 1e-300)))
    assert es <= 1e-12
    assert ep <= 1e-10
    assert ek <= 1e-10


# ===========================================================================
# F2.3: the limit u -> 0
# ===========================================================================

@pytest.mark.parametrize('mname', MEDIA)
def test_f23_limit_first_order(mname, record_property):
    """F2.3: the r-z configuration (channel inlet, 8 s, r = 1) with the
    stagnant ring given the speed delta against delta = 0: e(delta) for s
    and for the in-core kernel at r = 30 cm, 1 rad/s (a relative
    absorption on the inner ring disk_channel(0, 0, 45)); e(1e-3)/e(1e-4)
    in [9, 11] for both."""
    G = 1 if mname == 'msr_1g_flowing' else 2
    gt = 0 if G == 1 else (1.0, 1.0)
    gw = None if G == 1 else (0.0, 1.0)
    src = modal.DiskSource('in', modal.disk_channel(0.0, 0.0, 45.0),
                           (ns.Term('absorption', ns.uniform(), gt, 'relative', 1.0),))
    det = modal.DiskInCoreDetector('r30', 30.0, 0.0, 0.0, 100.0, groups=gw)
    out = {}
    for delta in (0.0, 1e-3, 1e-4):
        s2 = spec_system(f2_spec('rz', mname, 'channel', stag_speed=delta))
        assert bool(s2.stagnant_columns) is (delta == 0.0)
        K = fv2d.rz_kernel(s2, [src], [det], (1.0,), m_max=0)['K'][0, 0, 0]
        out[delta] = (s2.nu_scale, K)
    s0, K0 = out[0.0]
    es = {d: abs(out[d][0]-s0)/s0 for d in (1e-3, 1e-4)}
    ek = {d: abs(out[d][1]-K0)/abs(K0) for d in (1e-3, 1e-4)}
    rs, rk = es[1e-3]/es[1e-4], ek[1e-3]/ek[1e-4]
    record_property(f'f23_{mname}', dict(es=es, ek=ek, ratio_s=rs, ratio_k=rk))
    assert es[1e-4] > 1e-11 and ek[1e-4] > 1e-11
    assert 9.0 <= rs <= 11.0
    assert 9.0 <= rk <= 11.0


# ===========================================================================
# ring_profile and ring_cells
# ===========================================================================

def _own_ring(edges_r, ring_edges):
    mid = 0.5*(np.asarray(edges_r[1:])+np.asarray(edges_r[:-1]))
    e = np.asarray(ring_edges, dtype=float)
    return np.array([int(np.flatnonzero((e[:-1] <= m) & (m < e[1:]))[0]) for m in mid])


@pytest.mark.parametrize('kind', ['uniform', 'graded'])
def test_ring_profile_and_cells_by_midpoint(kind):
    """ring_profile and ring_cells assign each column the ring holding its
    midpoint (columns whose left edge is a ring edge included); a stagnant ring
    takes 0.0; the media broadcast along z, new writable arrays, u ignored,
    default scatter zero."""
    if kind == 'uniform':
        grid = fv2d.grid_rz(75.0, 100.0, 10, 3)
    else:
        e = np.array([0.0, 10.0, 25.0, 45.0, 50.0, 60.0, 61.0, 70.0, 75.0])
        grid = fv2d.grid_rz(75.0, 100.0, r_edges=e, nz=3)
    rings = RZ_RINGS
    k = _own_ring(grid.x_edges, rings)
    assert k.tolist().count(0) >= 1 and k.tolist().count(2) >= 1
    prof = fv2d.ring_profile(grid, rings, RZ_SPEEDS)
    assert np.array_equal(prof, np.asarray(RZ_SPEEDS)[k])
    meds = [dict(D=[1.0+0.1*j, 0.5+0.1*j], v=[1.0e7, 2.0e5+j], sigma_a=[1e-3*(j+1), 1e-2],
                 nu_sigma_f=[2e-3*j, 3e-2*j], chi_prompt=[0.9, 0.1],
                 scatter=[[0.0, 1e-4*j], [8e-3+1e-3*j, 0.0]], u=7.0) for j in range(3)]
    meds[1].pop('scatter')
    cells = fv2d.ring_cells(grid, rings, meds)
    nr, nz = grid.nx, grid.nz
    assert set(cells) == {'D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt', 'scatter'}
    for key in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        a = cells[key]
        assert a.shape == (2, nr, nz) and a.flags.writeable
        for i in range(nr):
            for z in range(nz):
                assert np.array_equal(a[:, i, z], np.asarray(meds[k[i]][key], dtype=float))
    S = cells['scatter']
    assert S.shape == (2, 2, nr, nz)
    for i in range(nr):
        ref = np.zeros((2, 2)) if k[i] == 1 else np.asarray(meds[k[i]]['scatter'])
        assert np.array_equal(S[:, :, i, 1], ref)
    no_u = [{kk: vv for kk, vv in m.items() if kk != 'u'} for m in meds]
    c2 = fv2d.ring_cells(grid, rings, no_u)
    assert all(np.array_equal(cells[kk], c2[kk]) for kk in cells)
    cells['D'][0, 0, 0] = 9.0          # a new array, not a view of the input
    assert fv2d.ring_cells(grid, rings, meds)['D'][0, 0, 0] == 1.0


def test_ring_cells_one_group_defaults():
    """One group: scalars accepted, chi_prompt defaults to 1, scatter zero;
    the result builds a system."""
    grid = fv2d.grid_rz(100.0, 100.0, 20, 2)
    cells = fv2d.ring_cells(grid, F25_EDGES, MEDIA_1G)
    assert cells['D'].shape == (1, 20, 2)
    assert np.all(cells['chi_prompt'] == 1.0) and np.all(cells['scatter'] == 0.0)
    assert cells['nu_sigma_f'][0, 19, 0] == 0.0 and cells['D'][0, 13, 1] == 1.2


def test_ring_cells_refusals():
    """ring_cells: an x-z grid, edges not increasing from 0 to R, an
    interior edge off the cell faces, media count, a dict for media, a
    non-dict entry, unknown and missing keys, group counts that differ,
    missing or ill-shaped chi_prompt at G = 2, scatter of the wrong shape,
    complex and boolean values, a negative D (system_2d's per-cell rule)."""
    grid = fv2d.grid_rz(75.0, 100.0, 10, 2)
    two = [dict(D=[1.0, 0.5], v=[1e7, 2e5], sigma_a=[1e-3, 1e-2], nu_sigma_f=[1e-3, 1e-2],
                chi_prompt=[1.0, 0.0]) for _ in range(3)]

    def bad(edges, media, msg, g=grid):
        with pytest.raises(ValueError, match=msg):
            fv2d.ring_cells(g, edges, media)

    bad(RZ_RINGS, two, 'r-z grid', g=fv2d.grid_xz(75.0, 100.0, 10, 2))
    bad((0.0, 60.0, 45.0, 75.0), two, 'increase from 0 to R')
    bad((1.0, 45.0, 60.0, 75.0), two, 'increase from 0 to R')
    bad((0.0, 45.0, 60.0, 74.0), two, 'increase from 0 to R')
    bad((0.0, 44.0, 60.0, 75.0), two, 'not a cell face')
    bad(RZ_RINGS, two[:2], r'one medium dict per ring \(3\)')
    bad(RZ_RINGS, two[0], 'sequence of medium dicts')
    bad(RZ_RINGS, two[:2]+[[1.0]], 'one medium dict per ring')
    bad(RZ_RINGS, two[:2]+[dict(two[2], D_z=[1.0, 1.0])], r"unknown key\(s\) \['D_z'\]")
    bad(RZ_RINGS, two[:2]+[{k: v for k, v in two[2].items() if k != 'v'}],
        r"missing key\(s\) \['v'\]")
    bad(RZ_RINGS, two[:2]+[dict(D=1.0, v=1e7, sigma_a=1e-3, nu_sigma_f=1e-3)],
        'ring 2 has 1 groups, ring 0 has 2')
    bad(RZ_RINGS, two[:2]+[{k: v for k, v in two[2].items() if k != 'chi_prompt'}],
        'chi_prompt is required')
    bad(RZ_RINGS, two[:2]+[dict(two[2], chi_prompt=[1.0])], 'chi_prompt must have length')
    bad(RZ_RINGS, two[:2]+[dict(two[2], scatter=[0.0, 1.0])], r'scatter must have shape \(G, G\)')
    bad(RZ_RINGS, two[:2]+[dict(two[2], sigma_a=[1e-3, 1e-2+1j])], 'must be real')
    bad(RZ_RINGS, two[:2]+[dict(two[2], D=True)], 'must be real')
    bad(RZ_RINGS, two[:2]+[dict(two[2], sigma_a=[1e-3])], 'one value per group')
    bad(RZ_RINGS, two[:2]+[dict(two[2], D=[1.0, -0.5])], 'cells D must be finite and positive')


def test_ring_profile_rules():
    """ring_profile: 0.0 accepted for a ring (stagnant); a negative or
    non-finite speed refused with the message naming the stagnant ring."""
    grid = fv2d.grid_rz(75.0, 100.0, 10, 2)
    p = fv2d.ring_profile(grid, RZ_RINGS, (0.0, 0.0, 0.0))
    assert np.array_equal(p, np.zeros(10))
    for sp_ in ((20.0, -1.0, 0.0), (20.0, np.nan, 0.0), (20.0, np.inf, 0.0), (1.0, 2.0)):
        with pytest.raises(ValueError, match=r'one finite positive speed \(or exactly 0\.0'):
            fv2d.ring_profile(grid, RZ_RINGS, sp_)


@pytest.mark.parametrize('speeds', [
    pytest.param(False, id='bool'), pytest.param(np.bool_(True), id='np-bool'),
    pytest.param(np.array([True, False, True]), id='bool-array'),
    pytest.param(np.array(False), id='bool-0d'),
    pytest.param([20.0, False, 0.0], id='list-bool'),
    pytest.param((20.0, 18.0, np.bool_(False)), id='tuple-np-bool'),
    pytest.param([True, True, True], id='list-all-bool'),
])
def test_ring_profile_refuses_bool_speeds(speeds):
    """N10: a bool or np.bool_
    scalar, a bool-dtype array and a list or tuple holding any bool are
    refused naming speeds_cm_s (before, False read as a stagnant ring and
    True as 1 cm/s). Object arrays and the edges: the bool tests at the end
    of this module."""
    grid = fv2d.grid_rz(75.0, 100.0, 10, 2)
    with pytest.raises(ValueError, match=r'speeds_cm_s must hold real speeds.*not bool'):
        fv2d.ring_profile(grid, RZ_RINGS, speeds)


@pytest.mark.parametrize('speeds, want', [
    ((20.0, 0.0, 0.0), None), ([20, 0, 1], None), (np.array([20, 0, 1]), None),
    ((np.float64(20.0), np.int64(0), 1.0), None), (np.array([20.0, 0.0, 1.0]), None),
    (12.5, None),
])
def test_ring_profile_non_bool_inputs_bit_for_bit(speeds, want):
    """N10: every non-bool input gives the profile of its float cast bit for
    bit (ints 0 and 1, numpy integers, a scalar), the tracked callers' form
    included."""
    grid = fv2d.grid_rz(75.0, 100.0, 10, 2)
    e = np.asarray(RZ_RINGS, dtype=float)
    u = np.broadcast_to(np.asarray(speeds, dtype=float), (e.size-1,))
    mid = 0.5*(np.asarray(grid.x_edges)[1:]+np.asarray(grid.x_edges)[:-1])
    ref = u[np.searchsorted(e, mid, side='right')-1].astype(float)
    if np.ndim(speeds) == 0:
        with pytest.raises(ValueError):
            fv2d.ring_profile(grid, RZ_RINGS, speeds)
        return
    got = fv2d.ring_profile(grid, RZ_RINGS, speeds)
    assert got.dtype == np.float64 and np.array_equal(got, ref)


# ===========================================================================
# F2.6: refusals of the API list
# ===========================================================================

def test_zero_speed_with_medium_refused_with_the_present_message():
    """With medium= a zero speed stays refused with the present message
    (profile must be one finite positive speed ...), not further down
    ('requires positive velocity'), and the message does not offer the stagnant
    form."""
    grid = fv2d.grid_xz(30.0, 100.0, 6, 4)
    med, pre = material('msr_1g_flowing')
    for prof in (np.array(XZ_PROFILE), 0.0):
        with pytest.raises(ValueError, match=r'^profile must be one finite positive speed '
                                             r'\(cm/s\) or one per column \(6\)') as e:
            fv2d.system_2d(grid, prof, 'open', med, pre, verified_band_rad_s=BAND)
        assert 'stagnant' not in str(e.value) and 'exactly 0.0' not in str(e.value)


def test_negative_and_nonfinite_speeds_refused():
    """Negative and non-finite speeds are refused with cells= (the message
    naming the stagnant form and the documentation) and with medium=."""
    spec = f2_spec('xz', 'msr_1g_flowing', 'open', nz=4)
    med, pre = material('msr_1g_flowing')
    for bad in ((-1.0, 20, 24, 24, 20, 0), (0.0, 20, np.nan, 24, 20, 0),
                (0.0, 20, np.inf, 24, 20, 0), -0.5):
        with pytest.raises(ValueError, match=r'each positive or exactly 0\.0 \(a stagnant '
                                             r'column, docs/METHODS\.md, "Two dimensions"\)'):
            spec_system(dict(spec, profile=np.asarray(bad, dtype=float)))
        with pytest.raises(ValueError, match=r'one finite positive speed'):
            fv2d.system_2d(spec['grid'], np.asarray(bad, dtype=float), 'open', med, pre,
                           verified_band_rad_s=BAND)


@pytest.mark.parametrize('inlet', ['channel', 'mixed'])
def test_all_stagnant_needs_open_inlet(inlet):
    """Every column stagnant: a 'channel' or 'mixed' inlet is refused
    naming the documentation; 'open' builds."""
    spec = f2_spec('xz', 'msr_1g_flowing', inlet, nz=4)
    with pytest.raises(ValueError, match=rf'every column is stagnant .*{F2_RE}.*'
                                         rf"must be 'open', a '{inlet}' inlet"):
        spec_system(dict(spec, profile=np.zeros(6)))
    spec_system(dict(spec, profile=np.zeros(6), inlet='open', loop_time_s=None))


def test_cell_system_as_medium_still_refused():
    """A noise_sim.CellSystem as medium (or cells) is refused with a zero
    profile too."""
    spec, s2 = built('xz', 'msr_1g_flowing', 'open')
    cs = fv2d.column_view(s2, 2)
    med, pre = material('msr_1g_flowing')
    for kw in (dict(medium=cs), dict(cells=cs)):
        with pytest.raises(ValueError, match='not a noise_sim.CellSystem'):
            fv2d.system_2d(spec['grid'], spec['profile'], 'open', precursors=pre,
                           verified_band_rad_s=BAND, **kw)


@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_column_view_of_a_stagnant_column_refused(geom):
    """column_view of a stagnant column: ValueError naming the stagnant column (its own
    message; a refusal further down says 'u > 0'); flowing columns still give their
    CellSystem."""
    spec, s2 = built(geom, 'msr_2g_flowing', 'open')
    for i in s2.stagnant_columns:
        with pytest.raises(ValueError, match=rf'^column_view: column {i} is stagnant '
                                             rf'\({F2_RE}\)'):
            fv2d.column_view(s2, i)
    i = next(j for j in range(s2.nx) if j not in s2.stagnant_columns)
    v = fv2d.column_view(s2, i)
    assert isinstance(v, ns.CellSystem) and v.u == spec['profile'][i]


@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_block_velocity_derivative_refuses_stagnant_set(geom):
    """block_velocity_derivative with a stagnant column in its set refused
    naming the stagnant column; a flowing set is accepted."""
    spec, s2 = built(geom, 'msr_1g_flowing', 'mixed')
    st = s2.stagnant_columns[0]
    with pytest.raises(ValueError, match=rf'stagnant column\(s\) \[{st}\] \({F2_RE}\)'):
        fv2d.block_velocity_derivative(s2, 0.3, [st, 2])
    fl = [j for j in range(s2.nx) if j not in s2.stagnant_columns]
    d = fv2d.block_velocity_derivative(s2, 0.3, fl[:2])
    assert d.shape == (s2.n_unknowns,)*2 and abs(d).max() > 0


def test_solve_source_inlet_on_stagnant_column():
    """solve(source_inlet=...): a nonzero entry on a stagnant column is
    refused naming the stagnant column; zeros there with nonzero entries on flowing columns
    are accepted, and the stagnant column's inlet row then has no
    addition."""
    spec, s2 = built('xz', 'msr_1g_flowing', 'channel')
    q = np.zeros((s2.C, s2.nx))
    q[0, 0] = 1.0
    with pytest.raises(ValueError, match=rf'stagnant column\(s\) \[0\] \({F2_RE}\)'):
        fv2d.solve(s2, 0.5, source_inlet=q)
    q = np.zeros((s2.C, s2.nx))
    q[0, 2] = 1.0
    out = fv2d.solve(s2, 0.5, source_inlet=q)
    b = np.zeros(s2.n_unknowns, dtype=complex)
    b[s2.index(s2.G, 2, 0)] = spec['profile'][2]/spec['z_widths'][0]
    x = np.linalg.solve(my_dense(spec, 0.5, s2.nu_scale)[0], b)
    assert relmax(out['x'], x) <= 1e-11


def test_advected_term_on_a_stagnant_column_refused():
    """x-z: a term with the advected axial shape on a transverse shape that
    reaches a stagnant column is refused naming the stagnant column; on the flowing columns
    only it is accepted. r-z: refused when the disk shape reaches the
    stagnant ring, accepted on the inner ring."""
    spec, s2 = built('xz', 'msr_1g_flowing', 'channel')
    e = spec['x_edges']
    adv = ns.Term('absorption', ns.advected(), 0, 'relative', 1.0)
    det = [modal.InCoreDetector('d', modal.transverse_window(e[2], e[3]), 'window',
                                z_lo_cm=25.0, z_hi_cm=75.0)]
    for tr in (modal.transverse_uniform(), modal.transverse_window(e[0], e[2])):
        with pytest.raises(ValueError, match=rf'advected axial shape forces the stagnant '
                                             rf'column\(s\) \[0.*\({F2_RE}\)'):
            fv2d.kernel(s2, [modal.Source('a', tr, (adv,))], det, (0.5,))
    K = fv2d.kernel(s2, [modal.Source('a', modal.transverse_window(e[1], e[5]), (adv,))],
                    det, (0.5,))['K']
    assert np.all(np.isfinite(K)) and abs(K).max() > 0
    _, r2 = built('rz', 'msr_1g_flowing', 'channel')
    dr = [modal.DiskInCoreDetector('r', 30.0, 0.0, 0.0, 100.0)]
    with pytest.raises(ValueError, match=rf'stagnant column\(s\) \[8, 9\] \({F2_RE}\)'):
        fv2d.rz_kernel(r2, [modal.DiskSource('a', modal.disk_channel(0.0, 0.0, 75.0), (adv,))],
                       dr, (0.5,), m_max=2)
    K = fv2d.rz_kernel(r2, [modal.DiskSource('a', modal.disk_channel(0.0, 0.0, 45.0), (adv,))],
                       dr, (0.5,), m_max=2)['K']
    assert np.all(np.isfinite(K)) and abs(K).max() > 0


# ===========================================================================
# F4: bools inside lists and object arrays
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _f4_sys(which):
    """Small critical systems, 1 group: 'xz' (4 x 4, channel), 'mixed' and
    'rz' (4 x 4, uniform medium), all at 20 cm/s."""
    med, pre = material('msr_1g_flowing')
    grid = fv2d.grid_rz(40.0, 30.0, 4, 4) if which == 'rz' else fv2d.grid_xz(40.0, 30.0, 4, 4)
    return fv2d.system_2d(grid, np.full(4, 20.0), 'mixed' if which == 'mixed' else 'channel', med,
                          pre, loop_time_s=8.0, verified_band_rad_s=BAND)


def _f4_build(geom='rz', profile=None, inlet='channel', cells=None, **kw):
    med, pre = material('msr_1g_flowing')
    grid = fv2d.grid_rz(40.0, 30.0, 4, 4) if geom == 'rz' else fv2d.grid_xz(40.0, 30.0, 4, 4)
    kw.setdefault('loop_time_s', 8.0)
    if cells is not None:
        med, kw['cells'] = None, cells
    s = fv2d.system_2d(grid, np.full(4, 20.0) if profile is None else profile, inlet, med, pre,
                       verified_band_rad_s=BAND, **kw)
    return s.block(1.0).toarray()


def _f4_cells(**over):
    med, _ = material('msr_1g_flowing')
    c = {k: np.broadcast_to(np.asarray(med[k], dtype=float), (1, 4, 4)).copy()
         for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    c.update(over)
    return c


def _f4_rz_grid():
    return fv2d.grid_rz(40.0, 30.0, 4, 3)


def _f4_ring_medium(**over):
    return dict(dict(D=1.0, v=1.0e5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2), **over)


def _f4_prop_kernel(u_p):
    det = [modal.DiskInCoreDetector('p', 15.0, 0.0, 10.0, 20.0, normalization='absolute')]
    return fv2d.rz_propagating_kernel(
        _f4_sys('rz'), det, [ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0)],
        [modal.disk_channel(20.0, 0.0, 5.0), modal.disk_channel(20.0, 90.0, 5.0)], [1.0], m_max=1,
        u_p=u_p)['K']


def _f4_column_csd(factor):
    det = [modal.DiskInCoreDetector('p', 15.0, 0.0, 10.0, 20.0, normalization='absolute')]
    return fv2d.column_field_csd(_f4_sys('rz'), det,
                                 [ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0)], [0, 1],
                                 factor, [1.0])['S_y']


def _f4_window():
    return modal.transverse_window(10.0, 30.0)


# name: (call(value) -> array, a good value, (index, bool) of the element that a cast to float
# would have read as a valid number)
F4_VECTORS = {
    'ring_profile speeds': (lambda v: fv2d.ring_profile(_f4_rz_grid(), (0.0, 20.0, 40.0), v),
                            [20.0, 1.0], (1, True)),
    'ring_profile stagnant': (lambda v: fv2d.ring_profile(_f4_rz_grid(), (0.0, 20.0, 40.0), v),
                              [20.0, 0.0], (1, False)),
    'ring_profile edges': (lambda v: fv2d.ring_profile(_f4_rz_grid(), v, (20.0, 1.0)),
                           [0.0, 20.0, 40.0], (0, False)),
    'ring_cells edges': (lambda v: fv2d.ring_cells(_f4_rz_grid(), v, [_f4_ring_medium()]*2)['D'],
                         [0.0, 20.0, 40.0], (0, False)),
    'ring_cells D': (lambda v: fv2d.ring_cells(
        _f4_rz_grid(), (0.0, 20.0, 40.0), [_f4_ring_medium(), _f4_ring_medium(D=v)])['D'],
        [1.0], (0, True)),
    'grid_rz r_edges': (lambda v: fv2d.grid_rz(40.0, 30.0, nz=3, r_edges=v).x_edges,
                        [0.0, 20.0, 40.0], (0, False)),
    'grid_xz x_edges': (lambda v: fv2d.grid_xz(40.0, 30.0, nz=3, x_edges=v).x_edges,
                        [0.0, 1.0, 40.0], (1, True)),
    'transverse_operator D': (lambda v: dense(fv2d.transverse_operator(_f4_rz_grid(), v,
                                                                       'reflecting')),
                              [1.2, 1.0, 1.2, 1.2], (1, True)),
    'system profile': (lambda v: _f4_build(profile=v), [20.0, 20.0, 20.0, 1.0], (3, True)),
    'system loop_time_s': (lambda v: _f4_build(loop_time_s=v), [8.0, 8.0, 8.0, 1.0], (3, True)),
    'cells sigma_a': (lambda v: _f4_build(cells=_f4_cells(sigma_a=v)),
                      np.full((1, 4, 4), 1.0).tolist(), ((0, 0, 0), True)),
    'recirculation': (lambda v: _f4_build(recirculation=v), np.zeros((5, 5)).tolist(),
                      ((0, 0), False)),
    'precursor_diffusion': (lambda v: _f4_build(precursor_diffusion=v),
                            np.full((4, 4), 1.0).tolist(), ((2, 1), True)),
    'increment': (lambda v: dense(fv2d.increment_blocks(_f4_sys('rz'), {'sigma_a': v})[0]),
                  np.full((1, 4, 4), 1.0).tolist(), ((0, 3, 1), True)),
    'inlet_gain': (lambda v: dense(_f4_sys('mixed').block(1.0, inlet_gain=v)), [1.0], (0, True)),
    'local_white sigma2': (lambda v: fv2d.local_white(_f4_sys('xz'), _f4_window(), v).diagonal,
                           np.full((4, 4), 1.0).tolist(), ((1, 2), True)),
    'propagating u_p': (lambda v: fv2d.propagating(_f4_sys('xz'), _f4_window(), 1.0, u_p=v).u_p,
                        [2.0, 1.0, 2.0, 2.0], (1, True)),
    'rz_propagating_kernel u_p': (_f4_prop_kernel, [2.0, 1.0], (1, True)),
    'columns': (lambda v: dense(fv2d.block_velocity_derivative(_f4_sys('rz'), 1.0, v)), [0, 1],
                (1, True)),
    'column_field_csd factor': (_f4_column_csd, [[0.5], [1.0]], ((1, 0), True)),
}


def _f4_forms(good, at, flag):
    """The good value with the element ``at`` replaced by a bool, in every
    container a caller can hold it in, and an all-bool array."""
    a = np.asarray(good)
    obj, npobj = a.astype(object), a.astype(object)
    obj[at], npobj[at] = flag, np.bool_(flag)
    return {'object array': obj, 'object array, np.bool_': npobj, 'list': obj.tolist(),
            'list, np.bool_': npobj.tolist(), 'tuple of rows': tuple(obj.tolist()),
            'bool array': np.full(a.shape, flag), 'object array, all bool':
            np.full(a.shape, flag).astype(object)}


@pytest.mark.parametrize('name', sorted(F4_VECTORS))
def test_f4_bool_elements_refused(name):
    """F4: one bool anywhere in a list, a tuple, an object
    array or a bool array is refused by each input check of fv2d. Every
    element replaced is one whose float (0.0 or 1.0) is a valid value, so
    only the bool test can refuse it; the good value itself is accepted, as
    an array and as a list, with the same bits."""
    call, good, (at, flag) = F4_VECTORS[name]
    want = np.asarray(call(good))
    a = np.array(good)
    assert np.asarray(good, dtype=float)[at] == float(flag)
    for v in (a, tuple(good)):
        got = np.asarray(call(v))
        assert got.dtype == want.dtype and np.array_equal(got, want)
    for form, v in _f4_forms(good, at, flag).items():
        try:
            call(v)
        except ValueError:
            continue
        pytest.fail(f'{form} accepted')


F4_SCALARS = {
    'return_fraction': lambda v: _f4_build(return_fraction=v),
    'loop_time_s': lambda v: _f4_build(loop_time_s=v),
    'plenum f_b': lambda v: _f4_build(inlet='plenum', plenum=dict(f_b=v, tau_b=0.5, tau_m=2.0)),
    'plenum tau_b': lambda v: _f4_build(inlet='plenum', plenum=dict(f_b=0.3, tau_b=v, tau_m=2.0)),
    'plenum tau_m': lambda v: _f4_build(inlet='plenum', plenum=dict(f_b=0.3, tau_b=0.5, tau_m=v)),
    'transverse_operator D': lambda v: dense(fv2d.transverse_operator(_f4_rz_grid(), v,
                                                                      'reflecting')),
    'precursor_diffusion': lambda v: _f4_build(precursor_diffusion=v),
    'inlet_gain': lambda v: dense(_f4_sys('mixed').block(1.0, inlet_gain=v)),
    'local_white sigma2': lambda v: fv2d.local_white(_f4_sys('xz'), _f4_window(), v).diagonal,
    'propagating u_p': lambda v: fv2d.propagating(_f4_sys('xz'), _f4_window(), 1.0, u_p=v).u_p,
    'rz_propagating_kernel u_p': _f4_prop_kernel,
}


@pytest.mark.parametrize('name', sorted(F4_SCALARS))
def test_f4_bool_scalars_refused(name):
    """F4: a bool scalar, a np.bool_, and a 0-d array holding one (dtype bool
    or object) are refused where 1.0 is accepted; 1 and 1.0 agree bit for
    bit."""
    call = F4_SCALARS[name]
    one = np.asarray(call(1.0))
    assert np.array_equal(np.asarray(call(1)), one)
    for v in (True, np.bool_(True), np.array(True), np.array(True, dtype=object)):
        with pytest.raises(ValueError):
            call(v)


def test_f4_ring_profile_object_array():
    """An object array [True] on one ring gave 1 cm/s in every column, [False] a
    stagnant ring; an object array of numbers keeps giving the float array's
    profile bit for bit."""
    grid = fv2d.grid_rz(40.0, 30.0, 4, 3)
    for flag in (True, False):
        with pytest.raises(ValueError, match=r'speeds_cm_s must hold real speeds.*not bool'):
            fv2d.ring_profile(grid, (0.0, 40.0), np.array([flag], dtype=object))
    got = fv2d.ring_profile(grid, (0.0, 40.0), np.array([20.1], dtype=object))
    assert got.dtype == np.float64 and got.tolist() == [20.1]*4


@pytest.mark.parametrize('edges, empty', [
    ((0.0, 50.0, 50.0+1e-10, 100.0), 1), ((0.0, 1e-10, 50.0, 100.0), 0),
    ((0.0, 50.0, 100.0-1e-10, 100.0), 2),
    ((0.0, 20.0, 20.0+1e-10, 50.0, 50.0+1e-10, 100.0), 1)])
def test_a_ring_without_a_column_is_refused(edges, empty):
    """Two ring edges at one cell face (they may lie 1e-9 R from it) leave no
    column midpoint between them, so the speed and the medium of that ring
    would be dropped, a NaN included. The refusal names the ring, the first
    one of several; without the extra edge the same rings are accepted."""
    grid = fv2d.grid_rz(100.0, 100.0, 10, 2)
    q = len(edges)-1
    media = [_f4_ring_medium(D=float('nan') if j == empty else 1.0+j) for j in range(q)]
    speeds = [10.0+j for j in range(q)]
    name = rf'ring {empty} \({edges[empty]!r} to {edges[empty+1]!r} cm\) holds no column'
    with pytest.raises(ValueError, match=name):
        fv2d.ring_cells(grid, edges, media)
    with pytest.raises(ValueError, match=name):
        fv2d.ring_profile(grid, edges, speeds)
    mid = 0.5*(grid.x_edges[1:]+grid.x_edges[:-1])
    keep = [j for j in range(q) if np.any((mid > edges[j]) & (mid < edges[j+1]))]
    assert empty not in keep and len(keep) == (q+1)//2
    e2 = [0.0]+[edges[j+1] for j in keep]
    e2[-1] = 100.0
    want = [next(speeds[j] for j in keep if edges[j] < m < edges[j+1]) for m in mid]
    assert fv2d.ring_profile(grid, e2, [speeds[j] for j in keep]).tolist() == want
    D = fv2d.ring_cells(grid, e2, [media[j] for j in keep])['D']
    assert D[0, :, 1].tolist() == [u-9.0 for u in want]


def test_a_ring_of_one_column_is_kept():
    """One column per ring, on a graded mesh with a cell of 2e-6 cm: every
    ring holds its midpoint."""
    edges = np.array([0.0, 2e-6, 1.0, 40.0])
    grid = fv2d.grid_rz(40.0, 30.0, r_edges=edges, nz=2)
    assert fv2d.ring_profile(grid, edges, [3.0, 2.0, 1.0]).tolist() == [3.0, 2.0, 1.0]


# name of the entry: a good value of zeros and ones, and the element that becomes a bool
BOOL_MEDIUM = {'D': ([1.0, 2.0], 0), 'v': ([1.0e7, 1.0], 1), 'sigma_a': ([0.01, 1.0], 1),
               'nu_sigma_f': ([0.0, 0.02], 0), 'u': (1.0, ()), 'chi_prompt': ([1.0, 0.0], 0),
               'scatter': ([[0.0, 0.0], [0.02, 0.0]], (0, 1))}
BOOL_FAMILY = {'beta': ([0.0, 0.006], 0), 'lambda': (1.0, ()), 'chi': ([1.0, 0.0], 1)}


def _two_groups(where=None, key=None, value=None):
    """Block at 1 rad/s of a two-group r-z system with two families, one
    entry replaced (where: 'medium' or the number of the family)."""
    med = dict(D=[1.4, 0.5], v=[1.0e7, 3.0e5], sigma_a=[0.01, 0.1], nu_sigma_f=[0.005, 0.15],
               u=20.0, chi_prompt=[1.0, 0.0], scatter=[[0.0, 0.0], [0.02, 0.0]])
    pre = [dict(beta=[0.002, 0.003], chi=[1.0, 0.0], **{'lambda': 0.08}),
           dict(beta=[0.001, 0.001], chi=[0.5, 0.5], **{'lambda': 0.8})]
    if where is not None:
        (med if where == 'medium' else pre[where])[key] = value
    s = fv2d.system_2d(_f4_rz_grid(), 20.0, 'channel', med, pre, loop_time_s=8.0, nu_scale=1.0,
                       verified_band_rad_s=BAND)
    return s.block(1.0).toarray()


@pytest.mark.parametrize('where, key', [('medium', k) for k in BOOL_MEDIUM]
                         + [(i, k) for i in (0, 1) for k in BOOL_FAMILY])
def test_bool_in_a_uniform_medium_or_a_family_is_refused(where, key):
    """A bool in any entry of the uniform medium and of each precursor
    family, alone or inside a list, a tuple, or an array, is refused with the
    name of the entry. Its float is a valid value there, so nothing else
    would refuse it; the numbers themselves are accepted."""
    good, at = (BOOL_MEDIUM if where == 'medium' else BOOL_FAMILY)[key]
    flag = bool(np.asarray(good)[at])
    assert float(np.asarray(good)[at]) in (0.0, 1.0)
    want = _two_groups(where, key, good)
    assert np.array_equal(_two_groups(where, key, np.array(good)), want)
    what = 'medium' if where == 'medium' else f'precursor family {where}'
    forms = (_f4_forms(good, at, flag) if np.ndim(good) else
             {'bool': flag, 'np.bool_': np.bool_(flag), 'array': np.array(flag), 'list': [flag],
              'object array': np.array(flag, dtype=object)})
    for form, v in forms.items():
        try:
            _two_groups(where, key, v)
        except ValueError as err:
            assert f'{what} {key} must hold real numbers, not bool' in str(err), form
            continue
        pytest.fail(f'{form} accepted')


@pytest.mark.parametrize('family', [0, 1])
@pytest.mark.parametrize('key, number', [('beta', 0.0), ('lambda', 1.0), ('chi', 1.0)])
def test_bool_in_a_family_beside_per_cell_media_is_refused(family, key, number):
    """The precursor families are read alike when the media are given per
    cell: the number 0.0 or 1.0 is accepted, its bool is refused by name."""
    _, pre = material('msr_1g_flowing')

    def build_(value):
        two = [dict(pre[0]), dict(pre[0], **{'lambda': 0.8})]
        two[family][key] = value
        return fv2d.system_2d(_f4_rz_grid(), 20.0, 'open', None, two, nu_scale=1.0,
                              cells=fv2d.ring_cells(_f4_rz_grid(), (0.0, 20.0, 40.0),
                                                    [_f4_ring_medium()]*2),
                              verified_band_rad_s=BAND)
    assert build_(number).per_cell
    flag = bool(number)
    for v in (flag, np.bool_(flag), [flag], np.array([flag]), np.array([flag], dtype=object)):
        with pytest.raises(ValueError, match=rf'precursor family {family} {key} must hold real '
                                             'numbers, not bool'):
            build_(v)


@pytest.mark.parametrize('key', ['D', 'v', 'sigma_a', 'nu_sigma_f', 'u', 'chi_prompt', 'beta',
                                 'lambda'])
def test_bool_scalar_of_one_group_is_refused(key):
    """The scalars of a one-group medium and family: 1.0 or 0.0 is accepted
    where the bool is refused, in both geometries."""
    med, pre = material('msr_1g_flowing')
    med, pre = dict(med), [dict(p) for p in pre]
    entry, flag = (pre[-1] if key in ('beta', 'lambda') else med), key != 'beta'
    for grid in (_f4_rz_grid(), fv2d.grid_xz(40.0, 30.0, 4, 3)):
        def build_():
            return fv2d.system_2d(grid, 20.0, 'open', med, pre, nu_scale=1.0,
                                  verified_band_rad_s=BAND)
        entry[key] = float(flag)
        build_()
        for v in (flag, np.bool_(flag), np.array(flag), [flag], np.array(flag, dtype=object)):
            entry[key] = v
            with pytest.raises(ValueError, match=rf'{key} must hold real numbers, not bool'):
                build_()


def test_block_refuses_a_bool_omega():
    """System2D.block took True as 1 rad/s and False as the steady block."""
    for s in (_f4_sys('rz'), _f4_sys('xz')):
        one = dense(s.block(1.0))
        assert np.array_equal(dense(s.block(1)), one)
        assert np.array_equal(dense(s.block(np.float64(1.0))), one)
        assert not np.array_equal(dense(s.block()), one)
        for flag in (True, False):
            for v in (flag, np.bool_(flag), np.array(flag), np.array([flag]),
                      np.array(flag, dtype=object)):
                with pytest.raises(ValueError, match='omega must be a real number'):
                    s.block(v)
                with pytest.raises(ValueError, match='omega must be a real number'):
                    s.block(omega=v, order=0)


@pytest.mark.parametrize('geom', ['rz', 'xz'])
def test_steady_block_refuses_a_bool_scale(geom):
    """System2D.steady_block took True as the factor 1 of the fission block
    and False as 0. A number in any form gives A0 - f F, None the system's
    own factor."""
    s = _f4_sys(geom)
    a0, fis = dense(s.removal_block()), dense(s.fission_block())
    assert np.abs(fis).max() > 0
    for f, forms in ((1.0, (1, 1.0, np.float64(1.0), np.float32(1.0), np.int64(1), np.array(1),
                            np.array(1.0))),
                     (0.0, (0, 0.0, np.int32(0), np.array(0.0))),
                     (0.25, (0.25, np.float64(0.25), np.array(0.25), np.array(0.25, dtype=object)))):
        for v in forms:
            assert np.array_equal(dense(s.steady_block(v)), a0-f*fis), (f, repr(v))
    own = dense(s.steady_block())
    assert np.array_equal(own, a0-s.nu_scale*fis)
    assert np.array_equal(own, dense(s.steady_block(None)))
    for flag in (True, False):
        for v in (flag, np.bool_(flag), np.array(flag), np.array(flag, dtype=object), [flag],
                  np.array([flag])):
            with pytest.raises(ValueError, match='scale must be a real number, not a bool'):
                s.steady_block(v)
            with pytest.raises(ValueError, match='scale must be a real number, not a bool'):
                s.steady_block(scale=v)
