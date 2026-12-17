"""Checks A2-A4, N1 and N2 of card TASK-20261012-03 P8-api (P8 addendum 2,
2H, 2026-11-14): the public r-z building blocks of ``msrnoise.fv2d``
(``rz_detector_rows``, ``rz_shape_forcing``, ``rz_element_kernels``,
``block_velocity_derivative``, ``column_view``), the section-integral rule
of the owner's ruling 'alt-c: old rule first, fallback' (REV-bad5d50-01;
original: the verifier's verbatim fix, judge every order against max_i
I_0,i), and the two Grok findings folded into the phase: an in-core point
on the axis (REV-bad5d50-03) and ``propagating_unverified`` of
``rz_propagating_kernel`` (REV-bad5d50-04).

A2 is judged under the owner's ruling 'Term-scale bound, NRH 40 style'
(original: |E w - m| <= 1e-12 max|m| at every frequency; new: against
max_d sum_k |E_k w_k| at 1e-12 at every frequency, the abs-max figure
reported as a junit property).

References, derived here and not read from the implementer's drivers:

* N2: ``rz_source_weights`` of the ``bad5d50`` blob of ``fv2d.py`` (``git
  show`` into ``tmp_path``, imported as a separate module) on six radial
  meshes at m_max 256; the alt-c rule against the same blob over a sweep of
  sections (over, touching and off the axis): old accepted -> bit for bit,
  old refused -> the new result against this file's own projections at
  1e-12 of max |f_0|;
* A3: the private helpers (bitwise) and the own rows, azimuth factors and
  forcings of ``test_fv2d_p7c`` (tolerance), the forward assembly from the
  public pieces (``splu`` of ``System2D.block``, own normalization, own
  electronics response);
* A2: ``E[f, :, s] @ w_s`` against ``rz_propagating_kernel`` with w_s the
  ``PropagatingCovariance`` factor, cross-checked against the own exact cell
  average of exp(-i omega z/u_p); ``E`` summed over the axial cells and
  restricted to one cell against ``rz_kernel`` of uniform and indicator
  axial shapes;
* A4: central differences of ``System2D.block`` built at u -+ h on the
  listed columns (open, channel, and the mixed orders m >= 1: A affine in
  u, h = 1e-3 u, <= 1e-12 of max |dA/du|); the mixed order 0 by Richardson
  at h = 1e-3 u and 5e-4 u (<= 1e-9); rings of U4 (r-z), column sets of an
  own cosine profile (x-z), a graded axial mesh, a supplied inlet gain;
* REV-bad5d50-03: two axis detectors at 0 and 90 degrees read the same
  (bitwise), only order 0 contributes, against the own order-0 kernel;
* REV-bad5d50-04: the own advected bound sqrt(2 lambda_min u_i eps/dz_max)
  of the slowest and fastest column.

Default suite (CI-friendly): A2 on (30, 64), both media, mixed and channel
inlets, m_max 16, omega 0.1 and 30 rad/s; ``MSRNOISE_ST_P8API_FULL=1``
adds (60, 128), m_max 64 and omega 1 and 10 rad/s (the card's A2 set).
The binding of the P7c records to the tree (A1, re-bound by
``00runs/spacetime/2026-11-14/p8api-rebind-2``) is checked in
``tests/test_fv2d_p7c.py::test_records_integrity_and_binding``.

Kernel: no test pins a kernel-dependent double; the roundoff-level checks
record their values as junit properties.

The card's A5 lives in tests/test_fv2d_p8api_private.py, which is not released.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from msrnoise import fv2d, modal, noise_field, noise_sim
from msrnoise.detector import electronics_response
from msrnoise.mesh import Mesh1D
from test_fv2d_p7c import (BAND, H, MEDIA, R, REPO, RINGS, TAU, TRACER_U, TRACERS, U4, Z0,
                           ZK, RCase, build, det_set, material, my_block, my_centres,
                           my_forcings, my_order_kernel, my_projections, my_rank1_factor,
                           my_ring_speeds, my_rows, my_static, my_volumes, relmax,
                           direct_solver, supplied)

FULL = os.environ.get('MSRNOISE_ST_P8API_FULL') == '1'
EPS = np.finfo(float).eps
OLD_SHA = 'bad5d50'
OLD_FV2D_BLOB = '633f94e03e8c50a6d01e7b8c3937914c543a6cffacedbd081866a51cc6d6aa5b'
ELEC = dict(gain=2.0, time_constant_s=0.05, delay_s=0.01)


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _gw(G):
    return None if G == 1 else [1.0, 0.0]


def _with(d, **kw):
    """A copy of a disk detector with some fields replaced."""
    if isinstance(d, modal.DiskPatchDetector):
        a = dict(name=d.name, theta_deg=d.theta_deg, width_deg=d.width_deg, z_lo_cm=d.z_lo_cm,
                 z_hi_cm=d.z_hi_cm, groups=d.groups, normalization=d.normalization,
                 electronics=d.electronics)
        a.update(kw)
        return modal.DiskPatchDetector(**a)
    if isinstance(d, modal.DiskStandoffDetector):
        a = dict(name=d.name, theta_deg=d.theta_deg, z_cm=d.z_cm, standoff_cm=d.standoff_cm,
                 groups=d.groups, normalization=d.normalization, electronics=d.electronics)
        a.update(kw)
        return modal.DiskStandoffDetector(**a)
    a = dict(name=d.name, r_cm=d.r_cm, theta_deg=d.theta_deg, z_lo_cm=d.z_lo_cm,
             z_hi_cm=d.z_hi_cm, groups=d.groups, normalization=d.normalization,
             electronics=d.electronics)
    a.update(kw)
    return modal.DiskInCoreDetector(**a)


def axis_dets(G, normalization='absolute'):
    gw = None if G == 1 else [1.0, 0.5]
    return [modal.DiskInCoreDetector('ax0', 0.0, 0.0, ZK[2]-2.5, ZK[2]+2.5, groups=gw,
                                     normalization=normalization),
            modal.DiskInCoreDetector('ax90', 0.0, 90.0, ZK[2]-2.5, ZK[2]+2.5, groups=gw,
                                     normalization=normalization)]


def tracer_shapes(n=4):
    return [modal.disk_channel(r, th, 1.0) for r, th in TRACERS[:n]]


def pcov_factor(sys2, w, u_p):
    """w_s (n_z,): the PropagatingCovariance factor (ell = inf, S_in = 1)
    at u_p over [0, H] on a column view (the contract's factor)."""
    v = fv2d.column_view(sys2, 0)
    return np.asarray(noise_field.PropagatingCovariance(v, 1.0, float(u_p), None, None)
                      .factor(float(w)))


def term_scale_err(E, w, m):
    """(e_term, e_absmax): max_d |sum_k E w - m| over max_d sum_k |E_k w_k|
    and over max_d |m|."""
    d = np.abs(E@w-m).max()
    return float(d/np.abs(E*w[None, :]).sum(axis=1).max()), float(d/np.abs(m).max())


# ===========================================================================
# 1. N1, N2 and the alt-c section rule (REV-bad5d50-01)
# ===========================================================================

@pytest.fixture(scope='module')
def old_fv2d(tmp_path_factory):
    """fv2d.py of the P7c implementation commit bad5d50 (git show), loaded
    as a separate module (msrnoise._fv2d_bad5d50); skips when git or the
    commit is not reachable."""
    if not shutil.which('git'):
        pytest.skip('git not available')
    r = subprocess.run(['git', '-C', str(REPO), 'show', f'{OLD_SHA}:src/msrnoise/fv2d.py'],
                       capture_output=True, timeout=60, env=_git_env())
    if r.returncode != 0:
        pytest.skip(f'commit {OLD_SHA} not reachable from this checkout')
    assert hashlib.sha256(r.stdout).hexdigest() == OLD_FV2D_BLOB
    d = tmp_path_factory.mktemp('fv2d_bad5d50')
    p = d/'fv2d_bad5d50.py'
    p.write_bytes(r.stdout)
    name = 'msrnoise._fv2d_bad5d50'
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(name, None)


def _pair(mod_new, mod_old, nr, nz=4, edges=None):
    med, pre = material('msr_1g_flowing')
    out = []
    for mod in (mod_new, mod_old):
        g = (mod.grid_rz(R, H, nr, nz) if edges is None else
             mod.grid_rz(R, H, r_edges=edges, nz=nz))
        out.append(mod.system_2d(g, 20.0, 'open', med, pre, verified_band_rad_s=BAND,
                                 nu_scale=1.0))
    return out


# T1-T4, the G7c.3 sources (37.5, 0, 1), (60, 135, 1) (= T3) and the G7c.6
# source (67.5, 0, 1) (= T4): five distinct sections
N2_SHAPES = tuple(tracer_shapes())+(modal.disk_channel(37.5, 0.0, 1.0),)
N2_NR = (16, 30, 60, 120, 240, 480)


def test_n2_weights_bitwise_vs_bad5d50(old_fv2d, record_property):
    """N2: rz_source_weights of T1-T4 and the G7c.3/G7c.6 sources on n_r in
    {16, 30, 60, 120, 240, 480} at m_max 256: cos, sin and the node count
    np.array_equal to bad5d50's (90 arrays: 5 sections x 6 meshes x 3)."""
    n = 0
    for nr in N2_NR:
        new, old = _pair(fv2d, old_fv2d, nr)
        for sh in N2_SHAPES:
            a = fv2d.rz_source_weights(new, sh, 256)
            b = old_fv2d.rz_source_weights(old, sh, 256)
            assert np.array_equal(a['cos'], b['cos']), (nr, sh)
            assert np.array_equal(a['sin'], b['sin']), (nr, sh)
            assert a['nodes'] == b['nodes'], (nr, sh)
            assert a['rel_change'] == b['rel_change'] and a['method'] == b['method']
            n += 3
    assert n == 90
    record_property('n2_arrays_equal', n)


SWEEP_SHAPES = (modal.disk_channel(0.7, 80.0, 2.5),     # over the axis
                modal.disk_channel(2.0, 200.0, 2.0),    # touching the axis
                modal.disk_channel(3.0, 30.0, 5.0),     # over the axis, two cells
                modal.disk_channel(0.0, 0.0, 3.1),      # centred on the axis
                modal.disk_channel(37.5, 30.0, 1.0),
                modal.disk_channel(60.0, 135.0, 4.3),
                modal.disk_channel(73.0, 200.0, 2.0),
                modal.disk_point(21.0, 100.0),
                modal.disk_point(0.0, 0.0))


def _graded(n):
    t = np.linspace(0.0, 1.0, n+1)
    return R*(1.0-(1.0-t)**1.35)


@pytest.mark.parametrize('mesh', ['u12', 'g12', 'u16', 'u30'])
def test_alt_c_rule_against_bad5d50(old_fv2d, mesh, record_property):
    """Owner ruling alt-c: where bad5d50's per-order doubling converges, the
    new weights (cos, sin, nodes, rel_change, method) are bad5d50's bit for
    bit; where it raised RuntimeError, the new result exists, stops at <=
    RZ_SECTION_NODES_MAX nodes with rel_change <= RZ_SECTION_RTOL, states
    another method, and agrees with the own projections (48 nodes, self-
    converged against 96 to 1e-13) to 1e-12 of max |f_0|; m_max in {3, 4,
    12, 64}. The sweep holds both kinds (at least 6 fallbacks on n_r 12, 16)."""
    nr = int(mesh[1:])
    edges = _graded(nr) if mesh[0] == 'g' else None
    new, old = _pair(fv2d, old_fv2d, nr, edges=edges)
    e = edges if edges is not None else R*np.arange(nr+1)/nr
    n_old = n_fb = 0
    worst = 0.0
    for sh in SWEEP_SHAPES:
        for M in (3, 4, 12, 64):
            a = fv2d.rz_source_weights(new, sh, M)
            try:
                b = old_fv2d.rz_source_weights(old, sh, M)
            except RuntimeError:
                b = None
            if b is not None:
                n_old += 1
                for k in ('cos', 'sin'):
                    assert np.array_equal(a[k], b[k]), (sh, M, k)
                assert (a['nodes'], a['rel_change'], a['method']) == \
                    (b['nodes'], b['rel_change'], b['method'])
                continue
            n_fb += 1
            assert a['nodes'] <= fv2d.RZ_SECTION_NODES_MAX
            assert 0.0 <= a['rel_change'] <= fv2d.RZ_SECTION_RTOL
            assert isinstance(a['method'], str) and a['method']
            if M <= 12:
                fc, fs = my_projections(e, sh, M)
                fc2, fs2 = my_projections(e, sh, M, nodes=96)
                s0 = np.abs(fc[0]).max()
                assert np.abs(fc-fc2).max() <= 1e-13*s0 and np.abs(fs-fs2).max() <= 1e-13*s0
                err = max(np.abs(a['cos']-fc).max(), np.abs(a['sin']-fs).max())/s0
                worst = max(worst, float(err))
                assert err <= 1e-12, (sh, M, err)
    assert n_old >= 20
    if mesh in ('u12', 'g12', 'u16'):
        assert n_fb >= 6
    record_property('fallback_count', n_fb)
    record_property('fallback_e_over_f0', worst)


def test_methods_name_the_rule():
    """rel_change and method describe the rule that converged: a section the
    first rule accepts and an over-axis section that needs the fallback
    report different methods on the same mesh."""
    sys2 = supplied(RCase('msr_1g_flowing', 'open', nr=12, nz=8), 1.0)
    a = fv2d.rz_source_weights(sys2, modal.disk_channel(37.5, 30.0, 1.0), 4)
    b = fv2d.rz_source_weights(sys2, modal.disk_channel(0.7, 80.0, 2.5), 4)
    assert a['method'] != b['method']


@pytest.mark.parametrize('rmesh', ['uniform', 'graded'])
def test_over_axis_high_orders_own(rmesh, record_property):
    """N1 extended: sections over and touching the axis at m_max 4 and 12
    (bad5d50 raised on both meshes): the weights equal the own projections
    to 1e-12 of max |f_0|, the even orders m >= 4 vanish to 1e-14 of max
    |f_0| (own: <= 1e-16), the odd orders do not, int f_0 dA = pi a^2;
    the doubling stops within RZ_SECTION_NODES_MAX at rel_change <=
    RZ_SECTION_RTOL (no git needed)."""
    case = RCase('msr_1g_flowing', 'open', nr=12, nz=8, rmesh=rmesh)
    sys2 = supplied(case, 1.0)
    e = case.edges()
    worst = 0.0
    for sh in (modal.disk_channel(0.7, 80.0, 2.5), modal.disk_channel(2.0, 200.0, 2.0)):
        for M in (4, 12):
            w = fv2d.rz_source_weights(sys2, sh, M)
            assert 0 < w['nodes'] <= fv2d.RZ_SECTION_NODES_MAX
            assert 0.0 <= w['rel_change'] <= fv2d.RZ_SECTION_RTOL
            fc, fs = my_projections(e, sh, M)
            s0 = np.abs(fc[0]).max()
            err = max(np.abs(w['cos']-fc).max(), np.abs(w['sin']-fs).max())/s0
            worst = max(worst, float(err))
            assert err <= 1e-12, (sh, M, err)
            for m in range(4, M+1, 2):
                assert np.abs(fc[m]).max() <= 1e-16*s0
                assert np.abs(w['cos'][m]).max() <= 1e-14*s0
                assert np.abs(w['sin'][m]).max() <= 1e-14*s0
            assert np.abs(w['cos'][3]).max() >= 1e-3*s0
            area = 2*math.pi*np.sum(w['cos'][0]*my_volumes(e))
            assert abs(area/(math.pi*sh.radius_cm**2)-1.0) <= 1e-12
    record_property('e_over_f0', worst)


# ===========================================================================
# 2. A3: rz_detector_rows and rz_shape_forcing
# ===========================================================================

A3_CASES = (
    RCase('msr_1g_flowing', 'open', 'U4', nr=15, nz=16, variant='d13'),
    RCase('msr_1g_flowing', 'channel', 'U1r', nr=12, nz=14, rmesh='graded', variant='d13',
          tau='percol'),
    RCase('msr_1g_flowing', 'mixed', 'ramp', nr=12, nz=14, r=0.9, variant='d13'),
    RCase('msr_2g_flowing', 'open', 'ramp', nr=10, nz=16, rmesh='graded'),
    RCase('msr_2g_flowing', 'channel', 'U4', nr=15, nz=14),
    RCase('msr_2g_flowing', 'mixed', 'U4', nr=15, nz=12, r=0.9),
)
_ids = [f'{c.name[4:6]}-{c.inlet}' for c in A3_CASES]


def a3_dets(G):
    """det_set with 'own' on a patch and an in-core point, electronics on a
    standoff and on the 'own' patch, and the two axis points."""
    d = det_set(G)
    d[0] = _with(d[0], normalization='own', electronics=ELEC)
    d[3] = _with(d[3], electronics=ELEC)
    d[7] = _with(d[7], normalization='own')
    return d+axis_dets(G)


@pytest.mark.parametrize('case', A3_CASES, ids=_ids)
def test_a3_detector_rows(case):
    """A3: rz_detector_rows equals the private helpers bit for bit (rows
    _rz_rows of _rz_tables at m_max, cos and sin its azimuth rows); against
    the own rows (<= 1e-13 of max |row|) and azimuth factors (patch arcs,
    cos/sin(m theta_d), 1 and 0 on the axis); y0 the own static readings,
    own the 'own' flags; orders 0, 1, 5 at m_max 6."""
    sys2 = build(case)
    dets = a3_dets(sys2.G)
    M = 6
    tab = fv2d._rz_tables(sys2, dets, M)
    y0 = my_static(case, sys2, dets)
    for m in (0, 1, 5):
        r = fv2d.rz_detector_rows(sys2, dets, m, m_max=M)
        assert r['order'] == m and r['m_max'] == M
        assert np.array_equal(r['rows'], fv2d._rz_rows(tab, m))
        assert np.array_equal(r['cos'], tab['c'][m]) and np.array_equal(r['sin'], tab['s'][m])
        mine = my_rows(case, dets, m)
        assert np.abs(r['rows']-mine).max() <= 1e-13*np.abs(mine).max()
        for j, d in enumerate(dets):
            if isinstance(d, modal.DiskInCoreDetector) and d.r_cm == 0.0:
                c, s = (1.0 if m == 0 else 0.0), 0.0
            elif isinstance(d, modal.DiskPatchDetector):
                t1 = math.radians(d.theta_deg-0.5*d.width_deg)
                t2 = math.radians(d.theta_deg+0.5*d.width_deg)
                c = R*((t2-t1) if m == 0 else (math.sin(m*t2)-math.sin(m*t1))/m)
                s = 0.0 if m == 0 else R*(math.cos(m*t1)-math.cos(m*t2))/m
            else:
                t = math.radians(d.theta_deg)
                c, s = math.cos(m*t), (0.0 if m == 0 else math.sin(m*t))
            assert abs(r['cos'][j]-c) <= 1e-14*max(1.0, abs(c)), (d.name, m)
            assert abs(r['sin'][j]-s) <= 1e-14*max(1.0, abs(s)), (d.name, m)
        np.testing.assert_allclose(r['y0'], y0, rtol=1e-13, atol=0)
        assert np.array_equal(r['own'], [d.normalization == 'own' for d in dets])
        assert r['detectors'] == [d.name for d in dets]


@pytest.mark.parametrize('case', A3_CASES, ids=_ids)
def test_a3_shape_forcing(case):
    """A3: rz_shape_forcing equals _rz_forcing_fn of the same item bit for
    bit (with and without an axial factor); the own forcings of a relative
    absorption on two sections (<= 1e-11 of max |b|); with the factor a_k
    the forcing is the plain one times a_k on every axial cell of every
    column (<= 8 eps of the sum over the terms of |b_t a_k| per entry)."""
    sys2 = build(case)
    M = 6
    terms = fv2d.void_terms(sys2, c_a=1.0, c_f=0.0, c_r=0.0)
    allt = fv2d.void_terms(sys2)
    fac = my_rank1_factor(case.nz, 3.0, 19.0)*(1.0+0.1*np.arange(case.nz))
    for sh in (modal.disk_channel(37.5, 270.0, 1.0), modal.disk_channel(60.0, 135.0, 4.3)):
        src = modal.DiskSource('ab', sh, terms)
        for w in (0.7, 30.0):
            for m in (0, 1, 5):
                f = fv2d.rz_shape_forcing(sys2, terms, sh, w, m, m_max=M)
                bc, bs = my_forcings(case, sys2, src, m, M)
                sc = max(np.abs(bc).max(), np.abs(bs).max())
                assert np.abs(f['cos']-bc).max() <= 1e-11*sc
                assert np.abs(f['sin']-bs).max() <= 1e-11*sc
                for tt in (terms, allt):
                    g0 = fv2d.rz_shape_forcing(sys2, tt, sh, w, m, m_max=M)
                    g1 = fv2d.rz_shape_forcing(sys2, tt, sh, w, m, m_max=M, axial_factor=fac)
                    p0 = fv2d._rz_forcing_fn(sys2, [(tt, None, sh, None)], M)[0](w, m)
                    p1 = fv2d._rz_forcing_fn(sys2, [(tt, None, sh, lambda _w: fac)], M)[0](w, m)
                    assert np.array_equal(g0['cos'], p0[0][:, 0])
                    assert np.array_equal(g0['sin'], p0[1][:, 0])
                    assert np.array_equal(g1['cos'], p1[0][:, 0])
                    assert np.array_equal(g1['sin'], p1[1][:, 0])
                    exp = np.tile(fac, sys2.nx*(sys2.G+sys2.C))
                    per = [fv2d.rz_shape_forcing(sys2, (t,), sh, w, m, m_max=M) for t in tt]
                    for k in ('cos', 'sin'):
                        ref = g0[k]*exp
                        scale = sum(np.abs(q[k]*exp) for q in per)
                        assert np.all(np.abs(g1[k]-ref) <= 8*EPS*scale), (k, m)
                        assert np.any(g1[k] != g0[k]) or not np.any(g0[k])
                assert f['order'] == m and f['omega'] == w and f['m_max'] == M


@pytest.mark.parametrize('case', A3_CASES, ids=_ids)
def test_a3_forward_assembly(case, record_property):
    """A3: the forward assembly from the public pieces (per order splu
    (COLAMD) of System2D.block(omega, order=m) solving the cos and sin
    forcings of rz_shape_forcing, the rows and azimuth factors of
    rz_detector_rows, 1/y0 for 'own', the own electronics response
    gain exp(-i omega delay)/(1 + i omega tau)) equals rz_kernel(method=
    'forward') of the same DiskSources to <= 1e-14 relative."""
    sys2 = build(case)
    dets = a3_dets(sys2.G)
    M = 5
    terms = fv2d.void_terms(sys2)
    shapes = (modal.disk_channel(37.5, 270.0, 1.0), modal.disk_channel(15.0, 45.0, 1.0))
    om = (0.7, 30.0)
    ref = fv2d.rz_kernel(sys2, [modal.DiskSource(f's{j}', sh, terms)
                                for j, sh in enumerate(shapes)], dets, list(om), m_max=M,
                         method='forward')['K']
    worst = 0.0
    for k, w in enumerate(om):
        K = np.zeros((len(dets), len(shapes)), dtype=complex)
        y0 = None
        for m in range(M+1):
            r = fv2d.rz_detector_rows(sys2, dets, m, m_max=M)
            y0 = r['y0']
            lu = spla.splu(sp.csc_matrix(sys2.block(w, order=m)), permc_spec='COLAMD')
            for j, sh in enumerate(shapes):
                f = fv2d.rz_shape_forcing(sys2, terms, sh, w, m, m_max=M)
                K[:, j] += r['cos']*(r['rows']@lu.solve(f['cos']))
                K[:, j] += r['sin']*(r['rows']@lu.solve(f['sin']))
        for j, d in enumerate(dets):
            if d.normalization == 'own':
                K[j] /= y0[j]
            if d.electronics is not None:
                K[j] *= electronics_response(np.array([w]), **ELEC)[0]
        e = relmax(K, ref[k])
        worst = max(worst, e)
        assert e <= 1e-14, (w, e)
    record_property('e_max', worst)


# ===========================================================================
# 3. A2: rz_element_kernels against rz_propagating_kernel
# ===========================================================================

A2_MESH = ((30, 64), (60, 128)) if FULL else ((30, 64),)
A2_M = (16, 64) if FULL else (16,)
A2_OMEGA = (0.1, 1.0, 10.0, 30.0) if FULL else (0.1, 30.0)
A2_CONFIGS = tuple((name, inlet, mesh, M) for mesh in A2_MESH for name in MEDIA
                   for inlet in ('mixed', 'channel') for M in A2_M)


@pytest.mark.parametrize('name,inlet,mesh,M', A2_CONFIGS,
                         ids=[f'{n[4:6]}-{i}-{a}x{b}-M{M}' for n, i, (a, b), M in A2_CONFIGS])
def test_a2_element_kernels_contract(name, inlet, mesh, M, record_property):
    """A2 (ruled): U4, the default void terms (absorption, fission,
    removal), tracers T1-T4 at u_p = (24, 22, 19, 16) cm/s, SA(8, 6, 30)
    'own' and memo_array(100): E[f, :, s] @ w_s (w_s the
    PropagatingCovariance factor, which the own exact cell average of
    exp(-i omega z/u_p) matches to 1e-13) equals rz_propagating_kernel's m
    to <= 1e-12 of max_d sum_k |E_k w_k| per shape and frequency (owner
    ruling 'Term-scale bound, NRH 40 style'; the abs-max figure is reported,
    not judged); so do the checkpoints [0, 1, M/2]; backward_error and
    lu_fill equal rz_propagating_kernel's bit for bit (same factorizations);
    shape (F, D, S, n_z)."""
    nr, nz = mesh
    case = RCase(name, inlet, 'U4', nr=nr, nz=nz)
    sys2 = build(case)
    gw = _gw(sys2.G)
    dets = (list(modal.standoff_array(H, 8, 6, 30.0, groups=gw, normalization='own'))
            + list(modal.memo_array(H, groups=gw)))
    terms = fv2d.void_terms(sys2)
    shapes = tracer_shapes()
    cps = [0, 1, M//2]
    E = fv2d.rz_element_kernels(sys2, dets, terms, shapes, list(A2_OMEGA), m_max=M,
                                checkpoints=cps)
    P = fv2d.rz_propagating_kernel(sys2, dets, terms, shapes, list(A2_OMEGA), m_max=M,
                                   u_p=list(TRACER_U), checkpoints=cps)
    assert E['E'].shape == (len(A2_OMEGA), len(dets), len(shapes), nz)
    assert E['E_checkpoints'].shape == (len(cps),)+E['E'].shape
    assert np.array_equal(E['backward_error'], P['backward_error'])
    assert np.array_equal(E['lu_fill'], P['lu_fill'])
    np.testing.assert_array_equal(E['y0'], P['y0'])
    worst_t = worst_a = 0.0
    for k, w in enumerate(A2_OMEGA):
        for j, up in enumerate(TRACER_U):
            wf = pcov_factor(sys2, w, up)
            assert np.abs(wf-my_rank1_factor(nz, w, up)).max() <= 1e-13*np.abs(wf).max()
            et, ea = term_scale_err(E['E'][k, :, j], wf, P['K'][k, :, j])
            worst_t, worst_a = max(worst_t, et), max(worst_a, ea)
            assert et <= 1e-12, (w, j, et, ea)
            for c in range(len(cps)):
                et, _ = term_scale_err(E['E_checkpoints'][c, k, :, j], wf,
                                       P['K_checkpoints'][c, k, :, j])
                assert et <= 1e-12, (w, j, cps[c], et)
    record_property('e_term_max', worst_t)
    record_property('e_absmax_m_reported', worst_a)


def _small_case():
    return RCase('msr_2g_flowing', 'channel', 'U1r', nr=10, nz=16, rmesh='graded',
                 tau='percol')


def test_element_kernels_normalization_electronics_checkpoints(record_property):
    """rz_element_kernels on a small graded channel case with 'own' patches,
    electronics on a standoff and an in-core point, two axis points: E @ w
    equals rz_propagating_kernel's m (term scale 1e-12), also at the
    checkpoints [0, 2, 6]; the last checkpoint (= m_max) is E bit for bit; E
    of a detector with electronics is E of the same detector without them
    times the own electronics response (<= 1e-14), E of an 'own' detector is
    the absolute E over the own static reading (<= 1e-13); E summed over the
    axial cells is rz_kernel of the uniform term set and E in cell k is
    rz_kernel of the indicator of cell k (<= 1e-12 relative)."""
    case = _small_case()
    sys2 = build(case)
    G = sys2.G
    base = det_set(G)
    dets = [_with(base[0], normalization='own'), _with(base[4], electronics=ELEC),
            _with(base[6], electronics=ELEC, normalization='own'), base[7]]+axis_dets(G)
    plain = [_with(d, electronics=None, normalization='absolute') for d in dets]
    terms = fv2d.void_terms(sys2)
    shapes = tracer_shapes(3)
    ups = TRACER_U[:3]
    om = [0.7, 25.0]
    M = 6
    cps = [0, 2, 6]
    E = fv2d.rz_element_kernels(sys2, dets, terms, shapes, om, m_max=M, checkpoints=cps)
    Ep = fv2d.rz_element_kernels(sys2, plain, terms, shapes, om, m_max=M)['E']
    P = fv2d.rz_propagating_kernel(sys2, dets, terms, shapes, om, m_max=M, u_p=list(ups),
                                   checkpoints=cps)
    assert np.array_equal(E['E_checkpoints'][-1], E['E'])
    y0 = my_static(case, sys2, plain)
    worst = 0.0
    for k, w in enumerate(om):
        el = electronics_response(np.array([w]), **ELEC)[0]
        for j, d in enumerate(dets):
            ref = Ep[k, j]
            if d.normalization == 'own':
                ref = ref/y0[j]
            if d.electronics is not None:
                ref = ref*el
            assert relmax(E['E'][k, j], ref) <= 1e-13, d.name
        for j, up in enumerate(ups):
            wf = pcov_factor(sys2, w, up)
            et, _ = term_scale_err(E['E'][k, :, j], wf, P['K'][k, :, j])
            worst = max(worst, et)
            assert et <= 1e-12
            for c in range(len(cps)):
                et, _ = term_scale_err(E['E_checkpoints'][c, k, :, j], wf,
                                       P['K_checkpoints'][c, k, :, j])
                assert et <= 1e-12, (cps[c], et)
    record_property('e_term_max', worst)
    # E summed over k and restricted to one cell, against rz_kernel
    srcs = [modal.DiskSource(f's{j}', sh, terms) for j, sh in enumerate(shapes)]
    K = fv2d.rz_kernel(sys2, srcs, dets, om, m_max=M)['K']
    assert relmax(E['E'].sum(axis=3), K) <= 1e-12
    tt = fv2d.void_terms(sys2, c_r=0.0)
    Et = fv2d.rz_element_kernels(sys2, dets, tt, shapes, om, m_max=M)['E']
    for kc in (0, 7, case.nz-1):
        ind = np.zeros(case.nz)
        ind[kc] = 1.0
        ts = tuple(noise_sim.Term(t.kind, noise_sim.explicit(ind), t.groups, t.unit,
                                  t.coefficient) for t in tt)
        Kk = fv2d.rz_kernel(sys2, [modal.DiskSource(f's{j}', sh, ts)
                                   for j, sh in enumerate(shapes)], dets, om, m_max=M)['K']
        assert relmax(Et[..., kc], Kk) <= 1e-12, kc


# ===========================================================================
# 4. REV-bad5d50-03: in-core points on the axis
# ===========================================================================

@pytest.mark.parametrize('name', MEDIA)
def test_axis_detectors_read_alike(name, record_property):
    """Two DiskInCoreDetectors at r = 0, theta 0 and 90 degrees, the same
    window, read an off-axis channel source (and a relative absorption)
    identically (bitwise) at m_max 6; their orders m >= 1 are exactly 0 and
    K is order 0, which equals the own order-0 kernel (own rows, forcings,
    block; azimuth factor 1) to 1e-11; their static reading is the own window
    mean of phi0 in the axis cell (> 0), so 'own' works and divides by it;
    rz_element_kernels gives the two the same E bit for bit."""
    case = RCase(name, 'channel', 'U1r', nr=12, nz=16, rmesh='graded')
    sys2 = build(case)
    G = sys2.G
    dets = axis_dets(G)+[det_set(G)[6]]
    srcs = [modal.disk_external_source('x', modal.disk_channel(37.5, 30.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.DiskSource('ab', modal.disk_channel(15.0, 300.0, 3.0),
                             fv2d.void_terms(sys2, c_f=0.0, c_r=0.0))]
    om = [0.5, 20.0]
    M = 6
    res = fv2d.rz_kernel(sys2, srcs, dets, om, m_max=M, keep_orders=True)
    K, Ko = res['K'], res['K_orders']
    assert np.array_equal(K[:, 0], K[:, 1])
    assert np.all(Ko[:, 1:, :2] == 0.0)
    assert np.array_equal(K[:, :2], Ko[:, 0, :2])
    assert np.abs(Ko[:, 1:, 2]).max() > 1e-6*np.abs(Ko[:, 0, 2]).max()
    worst = 0.0
    for k, w in enumerate(om):
        A = my_block(case, sys2.nu_scale, w, 0)
        mine = my_order_kernel(case, sys2, srcs, dets[:2], w, 0, M, direct_solver(A))
        e = relmax(K[k, :2], mine)
        worst = max(worst, e)
        assert e <= 1e-11, (w, e)
    record_property('e_own', worst)
    y = fv2d.rz_static_readings(sys2, dets[:2])
    np.testing.assert_allclose(y, my_static(case, sys2, dets[:2]), rtol=1e-13, atol=0)
    assert y[0] == y[1] and y[0] > 0
    own = fv2d.rz_kernel(sys2, srcs, axis_dets(G, 'own'), om, m_max=M)['K']
    assert relmax(own, K[:, :2]/y[0]) <= 1e-14
    E = fv2d.rz_element_kernels(sys2, dets, fv2d.void_terms(sys2), tracer_shapes(2), om,
                                m_max=M)['E']
    assert np.array_equal(E[:, 0], E[:, 1])
    for m in (0, 1, 4):
        r = fv2d.rz_detector_rows(sys2, dets[:2], m, m_max=M)
        assert np.array_equal(r['cos'], np.full(2, 1.0 if m == 0 else 0.0))
        assert np.array_equal(r['sin'], np.zeros(2))


# ===========================================================================
# 5. REV-bad5d50-04: propagating_unverified of rz_propagating_kernel
# ===========================================================================

def my_bounds(case):
    """(slowest, fastest) column bound sqrt(2 lambda_min u_i eps/dz_max),
    eps = 2e-2 (NRH 34)."""
    _, pre = case.medium()
    lam = min(float(p['lambda']) for p in pre)
    dz = H/case.nz
    u = case.speeds()
    return (math.sqrt(2*lam*u.min()*2e-2/dz), math.sqrt(2*lam*u.max()*2e-2/dz))


def test_propagating_unverified_fission_and_absorption():
    """A fission term (void_terms default, and fission only) is flagged
    above the bound of the slowest column, not below: omega = 0.5 slowest
    (False), sqrt(slowest fastest) (True; the fastest column's bound would
    say False), 2 fastest (True); an absorption-only term set is never
    flagged (an all-False array). The record names the bound."""
    case = RCase('msr_1g_flowing', 'mixed', 'U4', nr=15, nz=20)
    sys2 = build(case)
    lo, hi = my_bounds(case)
    assert hi > 1.15*lo
    om = [0.5*lo, math.sqrt(lo*hi), 2.0*hi]
    dets = det_set(1)[3:5]
    sh = tracer_shapes(1)
    ores = fv2d.advected_omega_res(sys2)['omega_res_rad_s']
    assert abs(ores/lo-1.0) <= 1e-14
    for tt in (fv2d.void_terms(sys2), fv2d.void_terms(sys2, c_a=0.0, c_r=0.0)):
        P = fv2d.rz_propagating_kernel(sys2, dets, tt, sh, om, m_max=2, u_p=20.0)
        assert P['propagating_unverified'].dtype == bool
        assert P['propagating_unverified'].tolist() == [False, True, True]
        assert P['propagating_verification']['fission_term'] is True
    P = fv2d.rz_propagating_kernel(sys2, dets, fv2d.void_terms(sys2, c_f=0.0), sh, om,
                                   m_max=2, u_p=20.0)
    flag = P.get('propagating_unverified', np.zeros(3, dtype=bool))
    assert not np.any(flag)
    assert P['propagating_verification']['fission_term'] is False


def test_propagating_unverified_no_family():
    """With no precursor family the bound is undefined: a fission term is
    flagged at every omega (also far below any bound), an absorption-only
    set at none."""
    med, pre = material('msr_1g_flowing')
    sys2 = fv2d.system_2d(fv2d.grid_rz(R, H, 8, 12), 20.0, 'open', med, [],
                          verified_band_rad_s=BAND)
    assert fv2d.advected_omega_res(sys2)['omega_res_rad_s'] is None
    dets = det_set(1)[3:5]
    sh = tracer_shapes(1)
    om = [1e-3, 0.1, 30.0]
    P = fv2d.rz_propagating_kernel(sys2, dets, fv2d.void_terms(sys2), sh, om, m_max=1,
                                   u_p=20.0)
    assert P['propagating_unverified'].tolist() == [True, True, True]
    P = fv2d.rz_propagating_kernel(sys2, dets, fv2d.void_terms(sys2, c_f=0.0), sh, om,
                                   m_max=1, u_p=20.0)
    assert not np.any(P.get('propagating_unverified', np.zeros(3, dtype=bool)))


# ===========================================================================
# 6. A4: block_velocity_derivative
# ===========================================================================

def _sys(grid, u, inlet, med, pre, loop, r, s=0.97):
    return fv2d.system_2d(grid, u, inlet, med, pre, loop_time_s=loop, return_fraction=r,
                          verified_band_rad_s=BAND, nu_scale=s)


def _fd(make, u, cols, h, w, m, gain):
    up = u.copy()
    dn = u.copy()
    up[cols] += h
    dn[cols] -= h
    return (make(up).block(w, order=m, inlet_gain=gain)
            - make(dn).block(w, order=m, inlet_gain=gain))/(2.0*h)


def _judge(make, u, cols, w, m, gain, mixed, rel=1e-3):
    """(error over max |dA/du|, bound): affine (central difference at h =
    rel u_min of the set) or Richardson at h and h/2."""
    s0 = make(u)
    Dx = fv2d.block_velocity_derivative(s0, w, cols, order=m, inlet_gain=gain)
    assert sp.issparse(Dx) and Dx.format == 'csc' and Dx.dtype == complex
    assert Dx.shape == (s0.n_unknowns,)*2
    h = rel*float(u[cols].min())
    if mixed and m == 0:
        ref, bound = (4.0*_fd(make, u, cols, h/2, w, m, gain)-_fd(make, u, cols, h, w, m, gain))/3.0, 1e-9
    else:
        ref, bound = _fd(make, u, cols, h, w, m, gain), 1e-12
    d = abs(sp.csc_matrix(Dx)-sp.csc_matrix(ref))
    big = abs(Dx).max()
    assert big > 0
    return (float(d.max()/big) if d.nnz else 0.0), bound


def _rings(e):
    c = my_centres(e)
    return [np.flatnonzero((c >= RINGS[q]) & (c < RINGS[q+1])) for q in range(len(U4))]


A4_RZ = (RCase('msr_1g_flowing', 'open', 'U4', nr=15, nz=12, variant='d13'),
         RCase('msr_1g_flowing', 'channel', 'U4', nr=15, nz=12, variant='d13', tau='percol'),
         RCase('msr_1g_flowing', 'mixed', 'U4', nr=15, nz=12, variant='d13', r=0.9),
         RCase('msr_2g_flowing', 'mixed', 'U4', nr=15, nz=10))


@pytest.mark.parametrize('case', A4_RZ, ids=[f'{c.name[4:6]}-{c.inlet}' for c in A4_RZ])
def test_a4_rz_rings(case, record_property):
    """A4 (r-z, U4): per ring (and all rings), omega {0, 1, 30} rad/s,
    orders {0, 1, 5}: block_velocity_derivative against central differences
    of System2D.block at u -+ h on the ring's columns (loop times held):
    open, channel and the mixed orders m >= 1 <= 1e-12 of max |dA/du|
    (affine), the mixed order 0 by Richardson (<= 1e-9)."""
    med, pre = case.medium()
    u = my_ring_speeds(case.edges())
    make = lambda v: _sys(case.grid(), v, case.inlet, med, pre, case.loop(), case.r)  # noqa: E731
    sets = _rings(case.edges())+[np.arange(case.nr)]
    assert [len(s) for s in sets[:4]] == [6, 4, 3, 2]
    worst = {}
    for cols in sets:
        for w in (0.0, 1.0, 30.0):
            for m in (0, 1, 5):
                e, b = _judge(make, u, cols, w, m, None, case.inlet == 'mixed')
                worst[b] = max(worst.get(b, 0.0), e)
                assert e <= b, (list(cols), w, m, e)
    for b, e in worst.items():
        record_property(f'e_max_bound_{b:g}', e)


def test_a4_mixed_inlet_gain_and_graded_z(record_property):
    """A4: a supplied inlet gain (one for all families, and one per family)
    on the mixed order 0 (Richardson), and a graded axial mesh (open,
    channel, mixed; 1/dz_k per cell) for a ring and two non-adjacent columns
    at omega 2 rad/s."""
    case = RCase('msr_1g_flowing', 'mixed', 'U4', nr=15, nz=12, r=0.9)
    med, pre = case.medium()
    u = my_ring_speeds(case.edges())
    make = lambda v: _sys(case.grid(), v, 'mixed', med, pre, TAU, 0.9)  # noqa: E731
    C = len(pre)
    worst = 0.0
    for gain in (0.37-0.21j, np.linspace(0.2, 0.8, C)*np.exp(-0.3j*np.arange(C))):
        for cols in (_rings(case.edges())[1], np.array([0, 9])):
            e, b = _judge(make, u, cols, 1.0, 0, gain, True)
            worst = max(worst, e)
            assert e <= b, (gain, e)
    t = np.linspace(0.0, 1.0, 13)
    ze = H*t**1.4
    w = np.diff(ze)
    zm = Mesh1D(ze[:-1]+0.5*w, w, H)
    grid = fv2d.grid_rz(R, H, 15, z_mesh=zm)
    for inlet, loop in (('open', None), ('channel', TAU), ('mixed', TAU)):
        mk = lambda v, inlet=inlet, loop=loop: _sys(grid, v, inlet, med, pre, loop, 0.9)  # noqa: E731
        for cols in (_rings(case.edges())[2], np.array([1, 12]), np.arange(15)):
            e, b = _judge(mk, u, cols, 2.0, 0, None, inlet == 'mixed')
            worst = max(worst, e)
            assert e <= b, (inlet, list(cols), e)
    record_property('e_max', worst)


@pytest.mark.parametrize('name', MEDIA)
@pytest.mark.parametrize('inlet', ['open', 'channel', 'mixed'])
def test_a4_xz_column_sets(name, inlet, record_property):
    """A4 (x-z): a cosine profile u_i = 20 (1 + 0.3 cos(pi x_i/W)) on 9
    columns, column sets {0}, {3, 4, 5}, {0, 8}, all; omega {0, 1, 30}
    rad/s; per-column loop times for the channel inlet."""
    med, pre = material(name)
    W, nx, nz = 150.0, 9, 14
    grid = fv2d.grid_xz(W, H, nx, nz)
    xc = (np.arange(nx)+0.5)*W/nx
    u = 20.0*(1.0+0.3*np.cos(math.pi*xc/W))
    loop = {'open': None, 'channel': 6.0+0.5*np.arange(nx), 'mixed': TAU}[inlet]
    make = lambda v: _sys(grid, v, inlet, med, pre, loop, 0.9)  # noqa: E731
    worst = 0.0
    for cols in ([0], [3, 4, 5], [0, 8], list(range(nx))):
        cols = np.array(cols)
        for w in (0.0, 1.0, 30.0):
            e, b = _judge(make, u, cols, w, 0, None, inlet == 'mixed')
            worst = max(worst, e)
            assert e <= b, (list(cols), w, e)
    record_property('e_max', worst)


def test_a4_omega0_is_steady_derivative():
    """At omega = 0 the derivative is also that of removal_block and
    steady_block (fission does not depend on u): central differences of
    both, affine inlets (<= 1e-12), x-z and r-z."""
    for name, grid, u, inlet, loop in (
            ('msr_2g_flowing', fv2d.grid_xz(150.0, H, 7, 10), np.linspace(15.0, 25.0, 7),
             'channel', TAU),
            ('msr_1g_flowing', fv2d.grid_rz(R, H, 15, 10), my_ring_speeds(R*np.arange(16)/15),
             'open', None)):
        med, pre = material(name)
        make = lambda v: _sys(grid, v, inlet, med, pre, loop, 1.0)  # noqa: E731
        cols = np.array([1, 2, 5])
        Dx = fv2d.block_velocity_derivative(make(u), 0.0, cols)
        h = 1e-3*u[cols].min()
        up, dn = u.copy(), u.copy()
        up[cols] += h
        dn[cols] -= h
        for meth in ('removal_block', 'steady_block'):
            ref = (getattr(make(up), meth)()-getattr(make(dn), meth)())/(2*h)
            d = abs(sp.csc_matrix(Dx)-sp.csc_matrix(ref, dtype=complex))
            assert (d.max() if d.nnz else 0.0) <= 1e-12*abs(Dx).max(), meth


# ===========================================================================
# 7. A5: column_view
# ===========================================================================


# ===========================================================================
# 8. refusals of the public API
# ===========================================================================

def test_public_api_refusals():
    """Orders outside [0, m_max] or not integers, an x-z system for the r-z
    functions, a wrong axial factor, bad column sets and omega, a bad column
    index or a non-System2D: ValueError."""
    case = RCase('msr_1g_flowing', 'mixed', 'U4', nr=8, nz=6)
    sys2 = build(case)
    xz = _sys(fv2d.grid_xz(100.0, H, 4, 6), 20.0, 'open', *material('msr_1g_flowing'),
              None, 1.0)
    dets = det_set(1)[:2]
    terms = fv2d.void_terms(sys2)
    sh = tracer_shapes(1)[0]
    bad = [lambda: fv2d.rz_detector_rows(sys2, dets, 3, m_max=2),
           lambda: fv2d.rz_detector_rows(sys2, dets, -1, m_max=2),
           lambda: fv2d.rz_detector_rows(sys2, dets, True, m_max=2),
           lambda: fv2d.rz_detector_rows(sys2, dets, 1.0, m_max=2),
           lambda: fv2d.rz_detector_rows(xz, dets, 0, m_max=2),
           lambda: fv2d.rz_shape_forcing(sys2, terms, sh, 1.0, 3, m_max=2),
           lambda: fv2d.rz_shape_forcing(sys2, terms, sh, 1.0, 0, m_max=2,
                                         axial_factor=np.ones(5)),
           lambda: fv2d.rz_shape_forcing(sys2, terms, sh, 1.0, 0, m_max=2,
                                         axial_factor=np.full(6, np.nan)),
           lambda: fv2d.rz_shape_forcing(sys2, (), sh, 1.0, 0, m_max=2),
           lambda: fv2d.rz_shape_forcing(xz, terms, sh, 1.0, 0, m_max=2),
           lambda: fv2d.rz_element_kernels(sys2, dets, terms, [], [1.0], m_max=2),
           lambda: fv2d.rz_element_kernels(xz, dets, terms, [sh], [1.0], m_max=2),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, []),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, [1, 1]),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, [8]),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, [-1]),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, True),
           lambda: fv2d.block_velocity_derivative(sys2, 1.0, [0.5]),
           lambda: fv2d.block_velocity_derivative(sys2, -1.0, [0]),
           lambda: fv2d.block_velocity_derivative(sys2, math.nan, [0]),
           lambda: fv2d.block_velocity_derivative(xz, 1.0, [0], order=1),
           lambda: fv2d.block_velocity_derivative(object(), 1.0, [0]),
           lambda: fv2d.column_view(sys2, 8),
           lambda: fv2d.column_view(sys2, -1),
           lambda: fv2d.column_view(sys2, True),
           lambda: fv2d.column_view(object(), 0)]
    for f in bad:
        with pytest.raises(ValueError):
            f()
    assert fv2d.block_velocity_derivative(xz, 1.0, [0, 3]).shape == (xz.n_unknowns,)*2


# ===========================================================================
# 7. Fallback and near-axis pins (REV-9cdac80-01 b)
# ===========================================================================

def test_near_axis_in_core_point_keeps_azimuth_factors():
    """Only r_d = 0 takes the axis factors: in-core points at 0.3 cm (cell 0)
    at theta 0 and 90 degrees keep cos, sin(m theta_d), so they read an
    off-axis source differently and their orders m >= 1 are not 0."""
    case = RCase('msr_1g_flowing', 'channel', 'U1r', nr=12, nz=16, rmesh='graded')
    sys2 = build(case)
    dets = [modal.DiskInCoreDetector(f'n{th}', 0.3, float(th), ZK[2]-2.5, ZK[2]+2.5)
            for th in (0, 90)]
    srcs = [modal.disk_external_source('x', modal.disk_channel(37.5, 30.0, 1.0), groups=0,
                                       z0_cm=Z0)]
    res = fv2d.rz_kernel(sys2, srcs, dets, [0.5], m_max=6, keep_orders=True)
    K, Ko = res['K'], res['K_orders']
    assert np.abs(K[:, 0]-K[:, 1]).max() > 1e-5*np.abs(K).max()   # seen 1e-3
    assert np.abs(Ko[:, 1:, 0]).max() > 1e-3*np.abs(Ko[:, 0, 0]).max()
    assert np.abs(Ko[:, 1:, 1]).max() > 1e-3*np.abs(Ko[:, 0, 1]).max()


def test_fallback_node_count_and_every_order_converged():
    """The over-axis section (0.7, 80, 2.5) on 12 uniform annuli needs the
    max_i I_0,i fallback: its doubling is restarted at RZ_SECTION_NODES and
    stops at 32 nodes at m_max 4 (a restart at 32 would end at 64); every
    order m = 0..12 (m_max 12, 64 nodes), the m >= 2 included, agrees with the own integrals (96 nodes)
    to 1e-12 of max_i I_0,i."""
    sys2 = supplied(RCase('msr_1g_flowing', 'open', nr=12, nz=8), 1.0)
    sh = modal.disk_channel(0.7, 80.0, 2.5)
    r = fv2d._section_integrals(sys2.grid, sh, 4)
    assert r['nodes'] == 32 and 'max_i I_0,i' in r['method']
    e = R*np.arange(13)/12
    r12 = fv2d._section_integrals(sys2.grid, sh, 12)
    assert r12['nodes'] == 64 and 'max_i I_0,i' in r12['method']
    fc, _ = my_projections(e, sh, 12, nodes=96)
    # f_c,m,i = cos(m th0) I_m,i/(pi V_i): compare through the weights
    w = fv2d.rz_source_weights(sys2, sh, 12)
    s0 = np.abs(fc[0]).max()
    for mo in range(13):
        assert np.abs(w['cos'][mo]-fc[mo]).max() <= 1e-12*s0, mo
