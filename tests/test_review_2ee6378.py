"""TASK-20261020-01 G1: the three findings of the audit of master 2ee6378.

REV-2ee6378-01 (``noise_field.exact_propagating_csd`` and
``exact_local_white_csd`` ignored the supplied system's phi0
normalization), REV-2ee6378-02 (``tfm.compare._welch_t2`` evaluated the
unpaired Welch and pooled T2 through explicit 2 x 2 determinants) and
REV-2ee6378-03 (``spectra.coherence`` and ``run_noise.evaluate_gates``
formed ``S_ii S_jj`` and ``|S_ij|^2`` before dividing), criteria A-01.*,
A-02.* and A-03.* of the card, with the card's bounds.

References are the test author's own:

* REV-01: the expected factor per detector of ``system.scaled(c)``
  (cross-section terms: c on an absolute detector, 1 on an ``own`` one; a
  source term: 1 and 1/c), applied elementwise as ``a a^T`` to the
  unscaled CSD of the same route; the exact critical state of a system
  from ``flowing.static_reference_cell_averages`` called here with the
  system's data, and the production integral, the scale and the per-group
  shape discrepancy of a supplied phi0 in ``fractions.Fraction`` from the
  doubles; ``e_pair`` of ``EXACT_ROUTE_BASIS['metrics']`` written here.
* REV-02: the Welch and pooled two-sample T2 of the given doubles in
  ``fractions.Fraction`` (means, ddof-1 covariances, the exact 2 x 2
  solve); the closed forms 5/7 and ``(1 + 2 x/7)^(-7/2)`` at ``x = 5/16``
  of the audit's family (derived in the docstring of
  ``test_a021_audit_family_under_rotations``); the base arithmetic (the
  explicit 2 x 2 form on ``uncertainty.sample_cov2``) written here for
  the well-conditioned comparison.
* REV-03: gamma^2 in ``fractions.Fraction`` from the doubles; the base
  formula ``|S_ij|^2/(S_ii S_jj)`` written here for the bitwise
  comparison inside its range; ``evaluate_gates`` inputs built here from
  this module's own run of ``configs/noise/flowing_slab_1g_windows.yaml``
  (the three ``configs/noise/`` cases are run once into ``tmp_path``).

One test compares with the base commit 2ee6378 (``git archive`` of its
``src/`` into ``tmp_path``, each tree in its own interpreter): every key
the base's exact routes return on systems A and B, bit for bit, with
only ``phi0_scale`` (1.0) and ``phi0_shape_discrepancy`` (0.0) added, and
the constants the card freezes (text equal). It skips where 2ee6378 is not
in the history (a depth-1 checkout). Nothing here needs ``00runs/``.
"""
from __future__ import annotations

import dataclasses
import functools
import ast
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from msrnoise import config, flowing, noise_field as nf, noise_sim as ns, spectra
from msrnoise.mesh import slab_1d
from msrnoise.tfm import compare as C
from msrnoise.tfm.uncertainty import sample_cov2
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
MAT_DIR = ROOT/'configs'/'materials'
NOISE_DIR = ROOT/'configs'/'noise'
BASE_COMMIT = '2ee6378df9630c50cdfee1791e2bf90510912753'
L = 100.0
OMEGA = (0.3, 1.0)
SCALES = (2.0, 0.5, 1.0e+3)
EXTREME_SCALES = (2.0, 0.5, 1.0e+3, 3.7e-7, 1.0e+12)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The base comparison runs git: no inherited GIT_* variable may reach
    it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


# ===========================================================================
# REV-2ee6378-01: systems, detectors, terms and routes of A-01.1
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(MAT_DIR/f'{name}.yaml')
    return d['medium'], d['precursors']


@functools.lru_cache(maxsize=None)
def system(key: str) -> ns.NoiseSystem:
    """A: msr_1g_flowing, 100 cm, 32 cells, reflecting, 8 s loop, return
    fraction 1; B: msr_2g_flowing, 100 cm, 64 cells, zero_flux on both
    faces, open inlet; both critical by the default scan (flowing_system)."""
    if key == 'A':
        med, pre = _material('msr_1g_flowing')
        return ns.flowing_system(slab_1d(L, 32), med, pre, 8.0, 1.0,
                                 verified_band_rad_s=(0.1, 1e3), name='A')
    med, pre = _material('msr_2g_flowing')
    return ns.flowing_system(slab_1d(L, 64), med, pre, None, 1.0,
                             verified_band_rad_s=(0.1, 1e3), left='zero_flux',
                             right='zero_flux', name='B')


def detectors(key: str) -> list:
    if key == 'A':
        return [ns.Detector('u', 'uniform'),
                ns.Detector('uo', 'uniform', normalization='own'),
                ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    return [ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 1.0)),
            ns.Detector('w60o', 'window', x_lo_cm=59.0, x_hi_cm=61.0, groups=(1.0, 0.0),
                        normalization='own'),
            nf.FaceCurrent('Lf', 'left', groups=(1.0, 0.0)),
            nf.FaceCurrent('Ro', 'right', groups=(0.0, 1.0), normalization='own')]


def terms(s: ns.NoiseSystem, tset: str) -> tuple:
    if tset == 'abs':
        return nf.void_terms(s, c_f=0, c_r=0)
    if tset == 'void0':
        return nf.void_terms(s, c_r=0)
    if tset == 'void':
        return nf.void_terms(s)
    assert tset == 'src'
    return (ns.Term('source', ns.uniform(), 0),)


def call_route(s: ns.NoiseSystem, dets, T, route: str, omega=OMEGA) -> dict:
    if route == 'ex_r1':
        return nf.exact_propagating_csd(s, dets, T, omega, S_in=1.0)
    if route == 'ex_l20':
        return nf.exact_propagating_csd(s, dets, T, omega, S_in=1.0, ell=20.0, n_theta=8)
    if route == 'ex_lw':
        return nf.exact_local_white_csd(s, dets, T, nf.local_white(s, 1.0), omega, nodes=2,
                                        piece_cm=25.0, x_nodes=3)
    if route == 'fv_prop':
        return nf.field_csd(s, dets, T, nf.propagating(s, 1.0), omega)
    assert route == 'fv_lw'
    return nf.field_csd(s, dets, T, nf.local_white(s, 1.0), omega)


EXACT_ROUTES = ('ex_r1', 'ex_l20', 'ex_lw')
ROUTE_TERMS = {'ex_r1': ('abs', 'void0'), 'ex_l20': ('abs', 'void0'),
               'ex_lw': ('abs', 'void0', 'void', 'src'),
               'fv_prop': ('abs', 'void0'), 'fv_lw': ('abs', 'void0', 'void', 'src')}
COMBOS = [(key, route, tset) for key in ('A', 'B') for route in ROUTE_TERMS
          for tset in ROUTE_TERMS[route] if not (key == 'A' and tset == 'void')]

_RUNS: dict = {}


def run(key: str, route: str, tset: str, c: float) -> dict:
    """The route on system(key).scaled(c) (c = 1: the system itself),
    cached for the module."""
    k = (key, route, tset, c)
    if k not in _RUNS:
        s = system(key) if c == 1.0 else system(key).scaled(c)
        _RUNS[k] = call_route(s, detectors(key), terms(s, tset), route)
    return _RUNS[k]


def factors(dets, tset: str, c: float) -> np.ndarray:
    """The expected amplitude factor per detector of scaled(c):
    cross-section terms c (absolute), 1 (own); a source term 1, 1/c."""
    own = np.array([d.normalization == 'own' for d in dets])
    if tset == 'src':
        return np.where(own, 1.0/c, 1.0)
    return np.where(own, 1.0, c)


def scaling_error(S1, Sc, a) -> float:
    """e = max_{f,i,j} |S_ij(c) - a_i a_j S_ij(1)| / sqrt(a_i^2 S_ii(1)
    a_j^2 S_jj(1))."""
    S1, Sc = np.asarray(S1), np.asarray(Sc)
    d = np.real(np.diagonal(S1, axis1=1, axis2=2))*a[None, :]**2
    num = np.abs(Sc-(a[:, None]*a[None, :])[None]*S1)
    return float((num/np.sqrt(d[:, :, None]*d[:, None, :])).max())


def e_pair(S, R) -> float:
    """EXACT_ROUTE_BASIS['metrics']: max_ij |S_ij - R_ij|/sqrt(R_ii R_jj)
    at one omega."""
    S, R = np.asarray(S), np.asarray(R)
    d = np.real(np.diag(R))
    return float((np.abs(S-R)/np.sqrt(d[:, None]*d[None, :])).max())


def exact_state(s: ns.NoiseSystem, root_bracket=None) -> np.ndarray:
    """The exact critical state's cell averages (G, n), unit production:
    flowing.static_reference_cell_averages with the system's data and its
    critical sigma_a."""
    sa = s.group_values('sigma_a')
    st = flowing.static_reference_cell_averages(
        s.medium, s.precursors, float(s.mesh.length), s.loop_time_s, s.return_fraction,
        s.mesh, sigma_a=(float(sa[0]) if s.G == 1 else sa), root_bracket=root_bracket,
        left=s.faces[0], right=s.faces[1])
    return np.atleast_2d(np.real(np.asarray(st['phi0']))).astype(float)


def _production_fraction(s: ns.NoiseSystem, phi) -> Fraction:
    nsf = [Fraction(float(v)) for v in s.group_values('nu_sigma_f')]
    dx = [Fraction(float(v)) for v in s.mesh.cell_widths]
    return sum(nsf[g]*sum(Fraction(float(phi[g, i]))*dx[i] for i in range(s.n))
               for g in range(s.G))


def my_shape(s: ns.NoiseSystem, phi) -> dict:
    """In Fraction from the doubles: c = P(phi)/P(exact), per-group
    discrepancy max_i |phi_g,i - c e_g,i| / max_i |c e_g,i| (worst group)
    and the same over one global maximum of all groups."""
    rec = exact_state(s)
    phi = np.asarray(phi, dtype=float)
    c = _production_fraction(s, phi)/_production_fraction(s, rec)
    num, den = [], []
    for g in range(s.G):
        num.append(max(abs(Fraction(float(phi[g, i]))-c*Fraction(float(rec[g, i])))
                       for i in range(s.n)))
        den.append(max(abs(c*Fraction(float(rec[g, i]))) for i in range(s.n)))
    per_group = max(n/d for n, d in zip(num, den))
    return dict(c=c, per_group=float(per_group), global_=float(max(num)/max(den)))


def bent(s: ns.NoiseSystem, eps: float) -> ns.NoiseSystem:
    """phi0 * (1 + eps x_c/L), x_c the cell centres; every other field of
    the system kept."""
    x = np.asarray(s.mesh.cell_centers, dtype=float)
    return dataclasses.replace(s, phi0=s.phi0*(1.0+eps*x/float(s.mesh.length))[None, :])


# ===========================================================================
# A-01.1 the audit's reproduction and the scaling grid
# ===========================================================================

def test_a011_audit_reproduction_apsd_ratios():
    """The audit's case (card F5): system A, a uniform absolute and a
    uniform own detector, a relative uniform absorption Term('absorption',
    uniform(), 0), omega 1 rad/s, local white with nodes=2, piece_cm=50,
    x_nodes=2, S_in = 1: the APSD ratios scaled(c)/system are [c^2, 1] for
    both exact routes and for field_csd (base: [1, 1/c^2] propagating,
    [1, 1] local white); a source term (F5's new row) gives [1, 1/c^2] on
    the local-white routes (base exact route: [1, 1]). c = 2 and 0.5,
    within 1e-12 relative."""
    s = system('A')
    dets = [ns.Detector('u', 'uniform'), ns.Detector('uo', 'uniform', normalization='own')]
    xs = (ns.Term('absorption', ns.uniform(), 0),)
    src = (ns.Term('source', ns.uniform(), 0),)

    def routes(sys_, T, with_prop):
        out = {'ex_lw': nf.exact_local_white_csd(sys_, dets, T, nf.local_white(sys_, 1.0),
                                                 (1.0,), nodes=2, piece_cm=50.0, x_nodes=2),
               'fv_lw': nf.field_csd(sys_, dets, T, nf.local_white(sys_, 1.0), (1.0,))}
        if with_prop:
            out['ex_r1'] = nf.exact_propagating_csd(sys_, dets, T, (1.0,), S_in=1.0)
            out['fv_prop'] = nf.field_csd(sys_, dets, T, nf.propagating(sys_, 1.0), (1.0,))
        return {k: spectra.apsd(v['S_y'])[0] for k, v in out.items()}
    ref_x, ref_s = routes(s, xs, True), routes(s, src, False)
    for c in (2.0, 0.5):
        got_x, got_s = routes(s.scaled(c), xs, True), routes(s.scaled(c), src, False)
        for name, want, got, ref in (('xs', [c*c, 1.0], got_x, ref_x),
                                     ('src', [1.0, 1.0/(c*c)], got_s, ref_s)):
            for route in got:
                ratio = got[route]/ref[route]
                assert np.all(np.abs(ratio-want) <= 1e-12*np.array(want)), \
                    (c, name, route, ratio)


@pytest.mark.parametrize('key,route,tset', COMBOS,
                         ids=[f'{k}-{r}-{t}' for k, r, t in COMBOS])
def test_a011_scaled_system_scales_every_route(key, route, tset, record_property):
    """A-01.1: S_y(scaled(c)) = (a a^T) * S_y(system) elementwise, a the
    expected factor per detector (cross-section terms c absolute, 1 own;
    a source term 1 absolute, 1/c own), e <= 1e-12 for c in {2, 0.5, 1e3},
    omega (0.3, 1.0) rad/s. Exact routes: propagating rank 1 and l = 20 cm
    (n_theta = 8) on abs and void0, local white (nodes 2, piece 25 cm,
    x_nodes 3) on abs, void0, void (B) and a source; field_csd (the
    unchanged FV side) with the same terms. A-01.2 at c = 1: phi0_scale
    == 1.0 and phi0_shape_discrepancy == 0.0 exactly; for each c,
    |phi0_scale/c - 1| <= 1e-15 and the discrepancy <= 1e-15."""
    dets = detectors(key)
    r1 = run(key, route, tset, 1.0)
    if route in EXACT_ROUTES:
        assert type(r1['phi0_scale']) is float and r1['phi0_scale'] == 1.0
        assert type(r1['phi0_shape_discrepancy']) is float
        assert r1['phi0_shape_discrepancy'] == 0.0
    worst = 0.0
    for c in SCALES:
        rc = run(key, route, tset, c)
        e = scaling_error(r1['S_y'], rc['S_y'], factors(dets, tset, c))
        assert e <= 1e-12, (c, e)
        worst = max(worst, e)
        if route in EXACT_ROUTES:
            assert abs(rc['phi0_scale']/c-1.0) <= 1e-15, (c, rc['phi0_scale'])
            assert 0.0 <= rc['phi0_shape_discrepancy'] <= 1e-15, rc['phi0_shape_discrepancy']
    record_property('e_max', worst)


@pytest.mark.parametrize('key', ['A', 'B'])
def test_a012_phi0_scale_over_a_wide_range(key, record_property):
    """A-01.2: for scaled(c), c in {2, 0.5, 1e3, 3.7e-7, 1e12}, both exact
    routes (rank 1 and local white, abs, 0.3 rad/s) return |phi0_scale/c -
    1| <= 1e-15 and phi0_shape_discrepancy <= 1e-15; at c = 1 exactly 1.0
    and 0.0. The production integral of B's exact state is not the double
    1.0 (it is checked here), so a scale taken as P(phi0) alone is wrong in
    its last bit at c = 1 there."""
    s0 = system(key)
    dets = detectors(key)
    worst = [0.0, 0.0]
    for c in (1.0,)+EXTREME_SCALES:
        s = s0 if c == 1.0 else s0.scaled(c)
        for route in ('ex_r1', 'ex_lw'):
            r = call_route(s, dets, terms(s, 'abs'), route, omega=(0.3,))
            if c == 1.0:
                assert r['phi0_scale'] == 1.0 and r['phi0_shape_discrepancy'] == 0.0
            q = abs(r['phi0_scale']/c-1.0)
            assert q <= 1e-15 and r['phi0_shape_discrepancy'] <= 1e-15, (c, route, r)
            worst = [max(worst[0], q), max(worst[1], r['phi0_shape_discrepancy'])]
    record_property('scale_err_max', worst[0])
    record_property('disc_max', worst[1])
    if key == 'B':
        p = float(np.sum(s0.group_values('nu_sigma_f')[:, None]*exact_state(s0)
                         * np.asarray(s0.mesh.cell_widths)[None, :]))
        assert p != 1.0 and abs(p-1.0) < 1e-15, p


@pytest.mark.parametrize('key', ['A', 'B'])
def test_a014_comparison_is_normalization_free(key, record_property):
    """A-01.4: e_pair(field_csd(scaled(c)), exact(scaled(c))) at 0.3 rad/s
    for the rank-1 propagating pair and the local-white pair (abs terms)
    equals its value at c = 1 within 1e-12 absolute, c in {2, 0.5, 1e3}."""
    worst = 0.0
    for fv, ex in (('fv_prop', 'ex_r1'), ('fv_lw', 'ex_lw')):
        e1 = e_pair(run(key, fv, 'abs', 1.0)['S_y'][0], run(key, ex, 'abs', 1.0)['S_y'][0])
        assert e1 > 1e-8
        for c in SCALES:
            ec = e_pair(run(key, fv, 'abs', c)['S_y'][0], run(key, ex, 'abs', c)['S_y'][0])
            assert abs(ec-e1) <= 1e-12, (fv, c, ec, e1)
            worst = max(worst, abs(ec-e1))
    record_property('e_pair_shift_max', worst)


# ===========================================================================
# A-01.3 the shape rule
# ===========================================================================

def _both_exact(s, dets, T, **kw):
    yield 'exact_propagating_csd', lambda: nf.exact_propagating_csd(
        s, dets, T, (0.3,), S_in=1.0, **kw)
    yield 'exact_local_white_csd', lambda: nf.exact_local_white_csd(
        s, dets, T, nf.local_white(s, 1.0), (0.3,), nodes=2, piece_cm=25.0, x_nodes=3, **kw)


def _refusal_discrepancy(msg: str) -> float:
    m = re.search(r'discrepancy ([0-9.]+e[-+]?\d+)', msg)
    assert m, msg
    return float(m.group(1))


@pytest.mark.parametrize('key', ['A', 'B'])
def test_a013_bent_phi0_refused_or_accepted(key, record_property):
    """A-01.3: phi0 * (1 + eps x_c/L): eps = 1e-6 and 1e-10 refused by both
    routes (ValueError naming phi0 and the discrepancy, which equals this
    test's own Fraction value to the 4 printed digits); eps = 1e-13
    accepted, its phi0_shape_discrepancy within 1e-15 absolute of this
    test's own value, its phi0_scale within 1e-15 relative of this test's
    own c; phi0 = ones refused."""
    s0 = system(key)
    dets = detectors(key)
    T = terms(s0, 'abs')
    seen = {}
    for eps in (1e-6, 1e-10):
        sb = bent(s0, eps)
        mine = my_shape(sb, sb.phi0)['per_group']
        assert mine > 10*nf.PHI0_SHAPE_RTOL
        seen[eps] = mine
        for name, f in _both_exact(sb, dets, T):
            with pytest.raises(ValueError, match='phi0') as exc:
                f()
            msg = str(exc.value)
            assert abs(_refusal_discrepancy(msg)/mine-1.0) <= 1e-3, (eps, msg, mine)
    sb = bent(s0, 1e-13)
    mine = my_shape(sb, sb.phi0)
    assert 1e-14 < mine['per_group'] < 0.2*nf.PHI0_SHAPE_RTOL
    for name, f in _both_exact(sb, dets, T):
        r = f()
        assert abs(r['phi0_shape_discrepancy']-mine['per_group']) <= 1e-15, \
            (name, r['phi0_shape_discrepancy'], mine)
        assert abs(r['phi0_scale']/float(mine['c'])-1.0) <= 1e-15, (name, r['phi0_scale'])
    seen[1e-13] = mine['per_group']
    so = dataclasses.replace(s0, phi0=np.ones_like(s0.phi0))
    ones = my_shape(so, so.phi0)['per_group']
    for name, f in _both_exact(so, dets, T):
        with pytest.raises(ValueError, match='phi0') as exc:
            f()
        assert abs(_refusal_discrepancy(str(exc.value))/ones-1.0) <= 1e-3
    seen['ones'] = ones
    record_property('discrepancies', repr(seen))


def test_a013_shape_rule_is_per_group():
    """A-01.3, per group: on B a bend of the group with the smaller maximum
    only, by (1 + eps (x/L - m)), m the flux-weighted mean of x/L (so the
    production and hence c stay 1 to roundoff), with eps set so that this
    test's per-group discrepancy is 1.4e-12 (about 1.4 x PHI0_SHAPE_RTOL)
    while the discrepancy over one global maximum of both groups stays
    below 0.85e-12: refused by both routes (a global normalization would
    accept it)."""
    s0 = system('B')
    mx = np.abs(s0.phi0).max(axis=1)
    g = int(np.argmin(mx))
    assert mx[g]/mx.max() < 0.6
    x = np.asarray(s0.mesh.cell_centers)/L
    dx = np.asarray(s0.mesh.cell_widths)
    m = float(np.sum(s0.phi0[g]*x*dx)/np.sum(s0.phi0[g]*dx))
    w = x-m
    unit = float(np.abs(s0.phi0[g]*w).max()/mx[g])
    phi = s0.phi0.copy()
    phi[g] = phi[g]*(1.0+(1.4e-12/unit)*w)
    sb = dataclasses.replace(s0, phi0=phi)
    mine = my_shape(sb, sb.phi0)
    assert 1.25e-12 <= mine['per_group'] <= 1.55e-12, mine
    assert mine['global_'] <= 0.85e-12, mine
    assert abs(float(mine['c'])-1.0) < 1e-14
    for name, f in _both_exact(sb, detectors('B'), terms(sb, 'abs')):
        with pytest.raises(ValueError, match='phi0'):
            f()


@pytest.mark.parametrize('key', ['A', 'B'])
def test_a013_nonpositive_scale_refused(key):
    """A-01.3: c not finite and positive is refused: phi0 -> -phi0 (c = -1,
    shape exact) and phi0 -> 0 (c = 0), absolute detectors only (no 'own'
    steady value to refuse first)."""
    s0 = system(key)
    dets = [d for d in detectors(key) if d.normalization == 'absolute']
    for phi in (-s0.phi0, np.zeros_like(s0.phi0)):
        s = dataclasses.replace(s0, phi0=phi)
        for name, f in _both_exact(s, dets, terms(s, 'abs')):
            with pytest.raises(ValueError, match='phi0'):
                f()


def test_a013_shape_check_order(monkeypatch):
    """A-01.3, order: on a refused phi0 (eps = 1e-6) every existing input
    refusal of G2b.8 and of the propagating route still fires with its own
    message; the shape refusal comes before any noise-response solve
    (flowing.propagating_reference_cell_averages and
    flowing.point_source_response replaced by a sentinel that would raise
    RuntimeError; on the unbent system the sentinel is reached)."""
    s0 = system('A')
    sb = bent(s0, 1e-6)
    dets = detectors('A')
    T = terms(sb, 'abs')
    cov = nf.local_white(sb, 1.0)

    def lw(sys_=sb, d=dets, t=T, cv=cov, **kw):
        return nf.exact_local_white_csd(sys_, d, t, cv, (0.3,), **kw)

    def pr(sys_=sb, d=dets, t=T, **kw):
        return nf.exact_propagating_csd(sys_, d, t, (0.3,), **{'S_in': 1.0, **kw})
    for f, match in ((lambda: lw(cv=nf.propagating(sb, 1.0)), 'local_white'),
                     (lambda: lw(d=[ns.Detector('p', 'point', x_cm=30.0)]), 'point'),
                     (lambda: lw(d=[ns.Detector('w', 'window', x_lo_cm=90.0, x_hi_cm=101.0)]),
                      'window'),
                     (lambda: lw(nodes=0), 'nodes'), (lambda: lw(x_nodes=0), 'x_nodes'),
                     (lambda: lw(piece_cm=0.0), 'piece_cm'),
                     (lambda: pr(n_theta=0), 'n_theta'), (lambda: pr(panels=3), 'panels'),
                     (lambda: pr(ell=-1.0), 'ell'), (lambda: pr(u_p=-1.0), 'u_p'),
                     (lambda: pr(t=terms(sb, 'src')), 'absorption and fission')):
        with pytest.raises(ValueError, match=match) as exc:
            f()
        assert 'phi0' not in str(exc.value), str(exc.value)

    def sentinel(*args, **kw):
        raise RuntimeError('noise-response solve reached')
    monkeypatch.setattr(flowing, 'propagating_reference_cell_averages', sentinel)
    monkeypatch.setattr(flowing, 'point_source_response', sentinel)
    for f in (lw, pr):
        with pytest.raises(ValueError, match='phi0'):
            f()
        with pytest.raises(RuntimeError, match='reached'):
            f(sys_=s0, cv=nf.local_white(s0, 1.0)) if f is lw else f(sys_=s0)


def test_a013_root_bracket_reaches_the_reconstruction(monkeypatch):
    """The helper passes root_bracket to the static reconstruction: on A
    with the scan's own bracket both routes accept with phi0_scale 1.0 and
    discrepancy 0.0 exactly; with a bracket holding no sign change, (1 +
    5e-6, 1 + 1e-5), both refuse with the static reference's message, the
    local-white route (whose noise solves take no bracket) included, and
    before any noise-response solve."""
    s = system('A')
    dets = detectors('A')
    T = terms(s, 'abs')
    sa = float(s.group_values('sigma_a')[0])
    med, pre = _material('msr_1g_flowing')
    st = flowing.static_reference_cell_averages(med, pre, L, 8.0, 1.0, s.mesh)
    assert float(st['sigma_a']) == sa and st['root_bracket'] is not None
    for name, f in _both_exact(s, dets, T, root_bracket=st['root_bracket']):
        r = f()
        assert r['phi0_scale'] == 1.0 and r['phi0_shape_discrepancy'] == 0.0, name
        assert r['root_bracket'] == list(st['root_bracket'])

    def sentinel(*args, **kw):
        raise RuntimeError('noise-response solve reached')
    monkeypatch.setattr(flowing, 'propagating_reference_cell_averages', sentinel)
    monkeypatch.setattr(flowing, 'point_source_response', sentinel)
    for name, f in _both_exact(s, dets, T, root_bracket=(1.0+5e-6, 1.0+1e-5)):
        with pytest.raises(ValueError, match='root_bracket does not bracket'):
            f()


# ===========================================================================
# A-01.2 / A-01.5 against the base commit (git archive; skips without it)
# ===========================================================================

def _base_src(dest: Path):
    """BASE_COMMIT's src/ exported into dest, or None when git or the commit
    is unavailable."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e',
                            f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=_clean_env())
        if p.returncode != 0:
            return None
        tar = dest/'base.tar'
        with open(tar, 'wb') as fh:
            p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE_COMMIT, 'src'],
                               stdout=fh, timeout=120, env=_clean_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'/'src'


_BASE_SCRIPT = r'''
import json, sys
import numpy as np
from msrnoise import config, noise_field as nf, noise_sim as ns, spectra
from msrnoise.mesh import slab_1d
from msrnoise.tfm import compare as C
from msrnoise.workflows import run_noise
root, out = sys.argv[1], sys.argv[2]

def mat(name):
    d = config.load_yaml(f'{root}/configs/materials/{name}.yaml')
    return d['medium'], d['precursors']
m1, p1 = mat('msr_1g_flowing')
m2, p2 = mat('msr_2g_flowing')
systems = {
    'A': ns.flowing_system(slab_1d(100.0, 32), m1, p1, 8.0, 1.0,
                           verified_band_rad_s=(0.1, 1e3), name='A'),
    'B': ns.flowing_system(slab_1d(100.0, 64), m2, p2, None, 1.0,
                           verified_band_rad_s=(0.1, 1e3), left='zero_flux',
                           right='zero_flux', name='B')}
dets = {
    'A': [ns.Detector('u', 'uniform'), ns.Detector('uo', 'uniform', normalization='own'),
          ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0)],
    'B': [ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 1.0)),
          ns.Detector('w60o', 'window', x_lo_cm=59.0, x_hi_cm=61.0, groups=(1.0, 0.0),
                      normalization='own'),
          nf.FaceCurrent('Lf', 'left', groups=(1.0, 0.0)),
          nf.FaceCurrent('Ro', 'right', groups=(0.0, 1.0), normalization='own')]}

def terms(s, t):
    if t == 'abs':
        return nf.void_terms(s, c_f=0, c_r=0)
    if t == 'void0':
        return nf.void_terms(s, c_r=0)
    if t == 'void':
        return nf.void_terms(s)
    return (ns.Term('source', ns.uniform(), 0),)
calls = []
for key in ('A', 'B'):
    for t in ('abs', 'void0'):
        calls.append((key, 'ex_r1', t))
        calls.append((key, 'ex_l20', t))
    for t in ('abs', 'void0', 'void', 'src'):
        if not (key == 'A' and t == 'void'):
            calls.append((key, 'ex_lw', t))
arrays, plain = {}, {}

def conv(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))
for key, route, t in calls:
    s = systems[key]
    T = terms(s, t)
    if route == 'ex_r1':
        r = nf.exact_propagating_csd(s, dets[key], T, (0.3, 1.0), S_in=1.0)
    elif route == 'ex_l20':
        r = nf.exact_propagating_csd(s, dets[key], T, (0.3, 1.0), S_in=1.0, ell=20.0,
                                     n_theta=8)
    else:
        r = nf.exact_local_white_csd(s, dets[key], T, nf.local_white(s, 1.0), (0.3, 1.0),
                                     nodes=2, piece_cm=25.0, x_nodes=3)
    cid = f'{key}|{route}|{t}'
    plain[cid] = {}
    for k, v in r.items():
        if isinstance(v, np.ndarray):
            arrays[f'{cid}|{k}'] = v
        else:
            plain[cid][k] = json.dumps(v, default=conv, sort_keys=True)
consts = {n: repr(getattr(nf, n)) for n in dir(nf)
          if n.startswith(('EXACT_ROUTE_', 'C8_', 'PROPAGATING_'))}
consts['TERM_CLASSES'] = repr(nf.TERM_CLASSES)
consts['DEGENERATE_RTOL'] = repr(C.DEGENERATE_RTOL)
consts['CSD_RTOL'] = repr(spectra.CSD_RTOL)
consts['COHERENCE_ATOL'] = repr(run_noise.COHERENCE_ATOL)
consts['conventions.coherence'] = spectra.conventions()['coherence']
x = np.arange(5.0)[:, None] + 1j*np.array([0., 1., 3., 2., 5.])[:, None] + 2.0
y = np.arange(5.0)[::-1, None]*(1 + 0.5j) + 1j*np.array([1., 0., 2., 4., 1.])[:, None] + 2.0
cm = C.compare_mc_fields(x, y, [1.0])
consts['unpaired.definition'] = cm['unpaired']['definition']
consts['paired.definition'] = cm['paired']['definition']
s = systems['A']
d2 = dets['A'][:2]
audit = {}
for name, T in (('xs', (ns.Term('absorption', ns.uniform(), 0),)),
                ('src', (ns.Term('source', ns.uniform(), 0),))):
    for route in (('ex_r1', 'ex_lw') if name == 'xs' else ('ex_lw',)):
        ap = []
        for sys_ in (s, s.scaled(2.0)):
            if route == 'ex_r1':
                r = nf.exact_propagating_csd(sys_, d2, T, (1.0,), S_in=1.0)
            else:
                r = nf.exact_local_white_csd(sys_, d2, T, nf.local_white(sys_, 1.0), (1.0,),
                                             nodes=2, piece_cm=50.0, x_nodes=2)
            ap.append(spectra.apsd(r['S_y'])[0])
        audit[f'{name}|{route}'] = (ap[1]/ap[0]).tolist()
np.savez(out + '.npz', **arrays)
with open(out + '.json', 'w') as fh:
    json.dump({'plain': plain, 'consts': consts, 'audit': audit}, fh, sort_keys=True)
'''


R9_ROW = dict(row='R9', backed_by='C1.4 (TASK-20261202-07)', systems='C8', n_cells=(1024,),
              covariance=('rank1(u)',), terms=('fissile0.6',), omega_rad_s=(0.1, 0.8),
              fission_void_systems=None, gated_omega_rad_s=None, failed_points=())
R9_C14_SHA = 'f67c8951d5d20acb954c38d08f7fbd3b8788853a73cbbcecf2ce6e295d1f4267'
R9_CHANGED = ('EXACT_ROUTE_DOMAINS', 'EXACT_ROUTE_RULE', 'EXACT_ROUTE_BASIS', 'TERM_CLASSES')
R9_RULE_SENTENCE = (
    'Card TASK-20261202-07 C2b (owner 2026-12-15, OQ-20): R9 adds the term class fissile0.6, '
    'a nonzero real multiple, within 1e-12 relative, of the absolute amplitudes of a '
    'relative absorption of weight 0.6 on every group with sigma_a > 0 plus a relative '
    'fission of weight 1 on every group with nu_sigma_f > 0 (C1.4\'s composition set, '
    'composition.fissile_terms(system, 0.6)), at rank1(u) on the C8 configurations at '
    '1024 cells, 0.1 to 0.8 rad/s (the closed interval from C1.4\'s three points, as '
    'R1).')


def _check_consts(b: dict, t: dict) -> None:
    """A-01.5 after card TASK-20261202-07 C2b (OQ-20): every constant
    text equal to the base's except EXACT_ROUTE_DOMAINS (the base rows plus
    R9 as the card writes it), EXACT_ROUTE_RULE (the base text, one space and
    exactly R9_RULE_SENTENCE), EXACT_ROUTE_BASIS (the base entries plus 'R9', citing the
    C1.4 record by sha256) and TERM_CLASSES (the base classes plus
    'fissile0.6')."""
    assert set(b) == set(t)
    for k in b:
        if k not in R9_CHANGED:
            assert b[k] == t[k], k
    bd, td = ast.literal_eval(b['EXACT_ROUTE_DOMAINS']), ast.literal_eval(t['EXACT_ROUTE_DOMAINS'])
    assert [r['row'] for r in bd] == [f'R{i}' for i in range(1, 9)]
    assert td == bd+(R9_ROW,)
    br, tr = ast.literal_eval(b['EXACT_ROUTE_RULE']), ast.literal_eval(t['EXACT_ROUTE_RULE'])
    assert tr == br+' '+R9_RULE_SENTENCE     # REV-54348a6-02: the R9 sentence exactly
    bb, tb = ast.literal_eval(b['EXACT_ROUTE_BASIS']), ast.literal_eval(t['EXACT_ROUTE_BASIS'])
    assert 'R9' not in bb and set(tb) == set(bb) | {'R9'}
    assert {k: v for k, v in tb.items() if k != 'R9'} == bb
    assert 'C1.4' in tb['R9'] and R9_C14_SHA in tb['R9']
    bt, tt = ast.literal_eval(b['TERM_CLASSES']), ast.literal_eval(t['TERM_CLASSES'])
    assert bt == ('abs', 'void0', 'void') and tt == bt+('fissile0.6',)


def test_a012_a015_exact_routes_bitwise_against_the_base(tmp_path):
    """A-01.2 (S6 (a) on systems A and B): every exact-route call of
    A-01.1 at c = 1 in the base 2ee6378 and in this tree (separate
    interpreters, same environment): every base key present and equal (an
    array in dtype, shape and bytes; any other value as its JSON text),
    the only new keys phi0_scale == 1.0 and phi0_shape_discrepancy == 0.0.
    The audit's table (card F5) on the base code itself: APSD ratios
    scaled(2)/system [absolute, own] of the audit's case, base [1, 1/4]
    (propagating) and [1, 1] (local white, absorption and source), this
    tree [4, 1], [4, 1] and [1, 1/4], within 1e-12 relative.
    A-01.5 / Constraints: EXACT_ROUTE_*, C8_*, PROPAGATING_*, TERM_CLASSES,
    DEGENERATE_RTOL, CSD_RTOL, COHERENCE_ATOL, the conventions() coherence
    text and the compare_mc_fields definition strings are text equal,
    except the R9 additions of card TASK-20261202-07 C2b (OQ-20; retargeted
    from plain equality, ``_check_consts``)."""
    base = _base_src(tmp_path)
    if base is None:
        pytest.skip(f'{BASE_COMMIT[:7]} unavailable (git missing or a shallow checkout)')
    import msrnoise
    here = Path(msrnoise.__file__).resolve().parents[1]
    res = {}
    for name, src in (('base', base), ('tree', here)):
        out = tmp_path/name
        env = dict(_clean_env(), PYTHONPATH=str(src))
        p = subprocess.run([sys.executable, '-c', _BASE_SCRIPT, str(ROOT), str(out)],
                           env=env, cwd=str(tmp_path), capture_output=True, text=True,
                           timeout=900)
        assert p.returncode == 0, p.stderr[-3000:]
        with np.load(f'{out}.npz') as z:
            arrays = {k: z[k] for k in z.files}
        res[name] = dict(arrays=arrays, **json.loads(Path(f'{out}.json').read_text()))
    b, t = res['base'], res['tree']
    # the audit's table (F5) on the base code itself, c = 2: [absolute, own]
    for k, want_base, want_tree in (('xs|ex_r1', [1.0, 0.25], [4.0, 1.0]),
                                    ('xs|ex_lw', [1.0, 1.0], [4.0, 1.0]),
                                    ('src|ex_lw', [1.0, 1.0], [1.0, 0.25])):
        for got, want in ((b['audit'][k], want_base), (t['audit'][k], want_tree)):
            assert np.all(np.abs(np.array(got)-want) <= 1e-12*np.array(want)), (k, got, want)
    _check_consts(b['consts'], t['consts'])
    assert set(b['arrays']) == set(t['arrays'])
    for k, v in b['arrays'].items():
        w = t['arrays'][k]
        assert v.dtype == w.dtype and v.shape == w.shape and v.tobytes() == w.tobytes(), k
    assert set(b['plain']) == set(t['plain']) and len(b['plain']) == 15
    for cid, vals in b['plain'].items():
        tv = t['plain'][cid]
        extra = set(tv)-set(vals)
        assert extra == {'phi0_scale', 'phi0_shape_discrepancy'}, (cid, extra)
        assert json.loads(tv['phi0_scale']) == 1.0
        assert json.loads(tv['phi0_shape_discrepancy']) == 0.0
        for k, v in vals.items():
            assert tv[k] == v, (cid, k)


# ===========================================================================
# REV-2ee6378-02: the unpaired T2
# ===========================================================================

ROTATIONS = (0.0, -math.pi/4, math.pi/4, math.pi/3, math.pi/2, 2.0, math.pi, 0.123)
ROTATIONS_UNEQUAL = (0.0, math.pi/4, math.pi/2, 2.0, math.pi)
T5 = np.arange(-2.0, 3.0)
Q5 = np.array([1.0, -2.0, 2.0, -2.0, 1.0])
T7 = np.arange(-3.0, 4.0)
Q7 = np.array([1.0, -1.0, -1.0, 2.0, -1.0, -1.0, 1.0])
P_FIVE_SEVENTHS = 0.7413165091467657          # (1 + 2 x/7)^(-7/2), x = 5/16


def family(eps: float, theta: float) -> tuple:
    """The audit's samples: b = t (1 + 1j) + eps q (1 - 1j), a = b + eps (1
    - 1j), both rotated by e^{i theta}, shape (5, 1)."""
    b = (T5*(1+1j)+eps*Q5*(1-1j))[:, None]
    a = b+eps*(1-1j)
    r = complex(math.cos(theta), math.sin(theta))
    return a*r, b*r


def unequal(eps: float, theta: float) -> tuple:
    """Unequal counts: a the 5 replicas t (1 + 1j) + eps q (1 - 1j) + 3 eps
    (1 - 1j), b the 7 replicas t7 (1 + 1j) + eps q7 (1 - 1j), rotated."""
    a = (T5*(1+1j)+eps*Q5*(1-1j)+3*eps*(1-1j))[:, None]
    b = (T7*(1+1j)+eps*Q7*(1-1j))[:, None]
    r = complex(math.cos(theta), math.sin(theta))
    return a*r, b*r


def exact_t2(a, b) -> tuple:
    """(T2_welch, T2_two_sample) of the doubles at one field point, in
    Fraction: means, ddof-1 covariances, the exact 2 x 2 solve."""
    def moments(x):
        rows = [(Fraction(float(z.real)), Fraction(float(z.imag))) for z in x]
        R = len(rows)
        m = (sum(r[0] for r in rows)/R, sum(r[1] for r in rows)/R)
        c = [[sum((r[i]-m[i])*(r[j]-m[j]) for r in rows)/(R-1) for j in (0, 1)]
             for i in (0, 1)]
        return R, m, c
    ra, ma, sa = moments(np.ravel(a))
    rb, mb, sb = moments(np.ravel(b))
    d = (ma[0]-mb[0], ma[1]-mb[1])

    def quad(s):
        det = s[0][0]*s[1][1]-s[0][1]*s[1][0]
        return (s[1][1]*d[0]**2-2*s[0][1]*d[0]*d[1]+s[0][0]*d[1]**2)/det
    su = [[sa[i][j]/ra+sb[i][j]/rb for j in (0, 1)] for i in (0, 1)]
    sp = [[((ra-1)*sa[i][j]+(rb-1)*sb[i][j])/(ra+rb-2) for j in (0, 1)] for i in (0, 1)]
    return quad(su), Fraction(ra*rb, ra+rb)*quad(sp)


def _rel(got: float, ref: Fraction) -> float:
    return float(abs(Fraction(float(got))-ref)/abs(ref))


def test_a021_audit_family_under_rotations(record_property):
    """A-02.1: t = -2..2, q = (1, -2, 2, -2, 1), eps = 1e-8, b = t (1 + 1j)
    + eps q (1 - 1j), a = b + eps (1 - 1j), rotations theta in {0, -pi/4,
    pi/4, pi/3, pi/2, 2, pi, 0.123}. The centred rows are t u + eps q v (u
    = (1, 1), v = (1, -1); sum t q = 0), so S = var(t) u u^T + eps^2 var(q)
    v v^T with var(q) = 7/2, and d = eps v: d^T S^-1 d = 2/7; Welch (S_a =
    S_b = S) 5/2 x 2/7 = 5/7, pooled 25/10 x 2/7 = 5/7, F = (5/7) 7/(2 x 8)
    = 5/16 on F(2, 7), p = (1 + 2 x/7)^(-7/2). Both T2 finite, both flags
    False, within 1e-6 relative of 5/7; p within 1e-6 of 0.7413165091467657
    (equal to scipy.stats.f.sf(5/16, 2, 7)); relative spread over the
    rotations at most 1e-6. The base arithmetic (written here) is off 5/7
    by more than 1 % at some rotation (the audit: inf at 0)."""
    assert abs(stats.f.sf(5/16, 2, 7)/P_FIVE_SEVENTHS-1) < 1e-14
    assert abs((1+2*(5/16)/7)**(-3.5)/P_FIVE_SEVENTHS-1) < 1e-14
    vals = {'T2_welch': [], 'T2_two_sample': []}
    for th in ROTATIONS:
        a, b = family(1e-8, th)
        u = C.compare_mc_fields(a, b, [1.0])['unpaired']
        assert u['degenerate_welch'].shape == (1,) and u['degenerate_welch'].dtype == bool
        assert u['degenerate_two_sample'].shape == (1,)
        assert not u['degenerate_welch'][0] and not u['degenerate_two_sample'][0], th
        for key in vals:
            v = float(u[key][0])
            assert math.isfinite(v) and abs(v/(5/7)-1) <= 1e-6, (th, key, v)
            vals[key].append(v)
        p = float(u['p_value_two_sample'][0])
        assert abs(p/P_FIVE_SEVENTHS-1) <= 1e-6, (th, p)
    for key, v in vals.items():
        spread = (max(v)-min(v))/min(v)
        assert spread <= 1e-6, (key, spread)
        record_property(f'{key}_spread', spread)
    # the audit's finding on the base arithmetic: its 2 x 2 determinant sits
    # at the roundoff of its terms (about 2.5 ulp of 6.25), so the base
    # statistic is off 5/7 by more than 1 % (or infinite) at some rotation
    off = 0.0
    for th in ROTATIONS:
        for v in _base_welch_t2(*family(1e-8, th)):
            v = float(v[0])
            off = max(off, math.inf if not math.isfinite(v) else abs(v/(5/7)-1))
    assert off > 1e-2, off


def test_a022_accuracy_against_the_exact_statistic(record_property):
    """A-02.2: relative error against the exact (Fraction) Welch and pooled
    T2 of the given doubles <= 2e-15/eps on (i) the A-02.1 family, eps in
    {1e-8, 1e-7, 1e-6, 1e-4, 1e-2}, eight rotations, and (ii) unequal
    counts (5 vs 7 replicas), eps in {1e-8, 1e-6, 1e-4}, rotations {0,
    pi/4, pi/2, 2, pi}. Also against 5/7 within 1e-6 on (i) at eps = 1e-8."""
    worst = 0.0
    cases = [(family, eps, th) for eps in (1e-8, 1e-7, 1e-6, 1e-4, 1e-2) for th in ROTATIONS]
    cases += [(unequal, eps, th) for eps in (1e-8, 1e-6, 1e-4) for th in ROTATIONS_UNEQUAL]
    for make, eps, th in cases:
        a, b = make(eps, th)
        u = C.compare_mc_fields(a, b, [1.0])['unpaired']
        assert not u['degenerate_welch'][0] and not u['degenerate_two_sample'][0]
        ref = exact_t2(a, b)
        for key, r in zip(('T2_welch', 'T2_two_sample'), ref):
            e = _rel(u[key][0], r)
            assert e <= 2e-15/eps, (make.__name__, eps, th, key, e)
            worst = max(worst, e*eps)
    record_property('rel_err_times_eps_max', worst)


def _base_welch_t2(a, b) -> tuple:
    """The base arithmetic (2ee6378 compare._welch_t2): explicit 2 x 2
    determinants of S_u = S_a/R_a + S_b/R_b and the pooled S_p."""
    ra, rb = a.shape[0], b.shape[0]
    sa, sb = sample_cov2(a), sample_cov2(b)
    dd = a.mean(axis=0)-b.mean(axis=0)
    d = np.stack([dd.real, dd.imag], axis=-1)
    su = sa/ra+sb/rb
    sp = ((ra-1)*sa+(rb-1)*sb)/(ra+rb-2)

    def quad(s):
        det = s[..., 0, 0]*s[..., 1, 1]-s[..., 0, 1]**2
        num = (s[..., 1, 1]*d[..., 0]**2-2*s[..., 0, 1]*d[..., 0]*d[..., 1]
               + s[..., 0, 0]*d[..., 1]**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(det > 0, num/np.where(det > 0, det, 1.0), np.inf)
    return quad(su), ra*rb/(ra+rb)*quad(sp)


def test_a023_well_conditioned_data_unchanged(record_property):
    """A-02.3: on the data of test_compare_mc_fields_unpaired_and_paired_
    always_reported (default_rng(19), 10 vs 8 replicas, field (5, 1, 2)):
    both T2 within 2e-15 relative of the base arithmetic; the flags are all
    False with the field shape; the p-value is F(2, 15) of the pooled T2.
    The departure from the exact statistic of the doubles is recorded, not
    bounded: both arithmetics share d = mean_a - mean_b, whose cancellation
    dominates it (2.1e-14 measured)."""
    rng = np.random.default_rng(19)
    a = 1.0+0.1*(rng.normal(size=(10, 5, 1, 2))+1j*rng.normal(size=(10, 5, 1, 2)))
    b = 1.02+0.1*(rng.normal(size=(8, 5, 1, 2))+1j*rng.normal(size=(8, 5, 1, 2)))
    u = C.compare_mc_fields(a, b, np.logspace(-1, 1, 5))['unpaired']
    for key in ('degenerate_welch', 'degenerate_two_sample'):
        assert u[key].shape == (5, 1, 2) and u[key].dtype == bool and not u[key].any()
    base = _base_welch_t2(a, b)
    worst = [0.0, 0.0]
    for key, bv in zip(('T2_welch', 'T2_two_sample'), base):
        e = float(np.max(np.abs(u[key]-bv)/np.abs(bv)))
        assert e <= 2e-15, (key, e)
        worst[0] = max(worst[0], e)
        for idx in np.ndindex(5, 1, 2):
            r = exact_t2(a[(slice(None),)+idx], b[(slice(None),)+idx])
            worst[1] = max(worst[1], _rel(u[key][idx], r[0 if key == 'T2_welch' else 1]))
    p = stats.f.sf(u['T2_two_sample']*15/(2*16), 2, 15)
    assert np.all(np.abs(u['p_value_two_sample']/p-1) <= 1e-12)
    record_property('rel_vs_base_max', worst[0])
    record_property('rel_vs_exact_max', worst[1])


def test_a024_degenerate_samples():
    """A-02.4: inf for both T2, p-value 0 and both flags True on a zero
    covariance (five copies of 1 + 1j against six of 2 + 1j), an exactly
    rank-1 sample (t + 0.5j against t7 + 0.25 + 0.5j), the A-02.1 family at
    eps = 1e-14 (eight rotations) and a = b five copies of one value
    (d = 0: inf whatever d, the hotelling_t2 rule)."""
    cases = [(np.full((5, 1), 1+1j), np.full((6, 1), 2+1j)),
             ((T5+0.5j)[:, None], (T7+0.25+0.5j)[:, None]),
             (np.full((5, 1), 0.3-0.7j), np.full((5, 1), 0.3-0.7j))]
    cases += [family(1e-14, th) for th in ROTATIONS]
    for a, b in cases:
        u = C.compare_mc_fields(a, b, [1.0])['unpaired']
        assert np.isinf(u['T2_welch'][0]) and np.isinf(u['T2_two_sample'][0]), (a, b)
        assert u['p_value_two_sample'][0] == 0.0
        assert u['degenerate_welch'][0] and u['degenerate_two_sample'][0]


def test_a024_nondegenerate_p_value_is_the_f_reference():
    """A-02.4: a finite nondegenerate example (the unequal counts at eps =
    1e-2, theta 0.123; Welch and pooled T2 differ there) keeps the p-value
    equal to scipy.stats.f.sf(T2_two_sample (R_a + R_b - 3)/(2 (R_a + R_b -
    2)), 2, R_a + R_b - 3) within 1e-12 relative, and T2_two_sample is the
    exact pooled statistic (not the Welch one)."""
    a, b = unequal(1e-2, 0.123)
    u = C.compare_mc_fields(a, b, [1.0])['unpaired']
    t2u, t2p = float(u['T2_welch'][0]), float(u['T2_two_sample'][0])
    ref_u, ref_p = exact_t2(a, b)
    assert abs(float(ref_u)/float(ref_p)-1) > 1e-3
    assert _rel(t2p, ref_p) <= 1e-12 and _rel(t2u, ref_u) <= 1e-12
    p = stats.f.sf(t2p*9/(2*10), 2, 9)
    assert 1e-6 < p < 1 and abs(float(u['p_value_two_sample'][0])/p-1) <= 1e-12


# ===========================================================================
# REV-2ee6378-03: coherence
# ===========================================================================

LEVELS = (1.0, 1e-200, 1e160, 1e-300, 1e300)
C_SCALES = (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e160, 1e300)
POW2 = (-1000, -600, -301, 301, 600, 900)


def _coherence(csd):
    """spectra.coherence with every RuntimeWarning an error (the base
    formula warned only where it under- or overflowed; the scale-safe one
    must not warn at all)."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        return spectra.coherence(csd)


def base_coherence(csd) -> np.ndarray:
    """The base formula (2ee6378): |S_ij|^2/(S_ii S_jj), NaN where the
    product is not > 0."""
    s = np.asarray(csd, dtype=complex)
    p = np.real(np.diagonal(s, axis1=1, axis2=2))
    with np.errstate(all='ignore'):
        den = p[:, :, None]*p[:, None, :]
        num = np.abs(s)**2
        out = np.full(num.shape, np.nan)
        np.divide(num, den, out=out, where=den > 0)
    return out


def base_domain(csd) -> np.ndarray:
    """A-03.3's domain: p_i, p_j > 0 with p_i p_j a normal double and
    |S_ij|^2 zero or normal (and gamma^2 zero or not subnormal)."""
    s = np.asarray(csd, dtype=complex)
    p = np.real(np.diagonal(s, axis1=1, axis2=2))
    tiny, big = np.finfo(float).tiny, np.finfo(float).max
    with np.errstate(all='ignore'):
        den = p[:, :, None]*p[:, None, :]
        num = np.abs(s)**2
        g = num/den

    def normal_or_zero(v):
        return (v == 0) | ((v >= tiny) & (v <= big))
    return ((p[:, :, None] > 0) & (p[:, None, :] > 0) & (den >= tiny) & (den <= big)
            & normal_or_zero(num) & normal_or_zero(g))


def exact_gamma2(csd) -> np.ndarray:
    """gamma^2 of the doubles in Fraction (as float), NaN where Re S_ii <= 0
    or Re S_jj <= 0."""
    s = np.asarray(csd, dtype=complex)
    F, N, _ = s.shape
    out = np.full((F, N, N), np.nan)
    for f in range(F):
        p = [Fraction(float(s[f, i, i].real)) for i in range(N)]
        for i in range(N):
            for j in range(N):
                if p[i] > 0 and p[j] > 0:
                    z = s[f, i, j]
                    num = Fraction(float(z.real))**2+Fraction(float(z.imag))**2
                    out[f, i, j] = float(num/(p[i]*p[j]))
    return out


def correlated_csd() -> np.ndarray:
    """(2, 3, 3): S = A A^H (A complex normal, default_rng(7), Hermitian
    part taken) and diag(1, 2, 3)."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((3, 3))+1j*rng.standard_normal((3, 3))
    S = A@A.conj().T
    S = 0.5*(S+S.conj().T)
    return np.stack([S, np.diag([1.0, 2.0, 3.0]).astype(complex)])


def test_a031_audit_example_at_every_level():
    """A-03.1: detector_spectra(eye(2)[None], [1.], level ones((1, 2, 2))),
    level in {1, 1e-200, 1e160, 1e-300, 1e300}: every coherence entry
    finite, the diagonal exactly 1.0, the off-diagonal within 8.9e-16 (4
    ulp) of 1; the identity CSD at the same levels: diagonal 1.0,
    off-diagonal 0.0 exactly. The base formula (written here) gives NaN at
    every entry of the ones CSD at 1e-200, 1e160, 1e-300 and 1e300."""
    for lv in LEVELS:
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            one = spectra.detector_spectra(np.eye(2)[None], [1.0], lv*np.ones((1, 2, 2)))
            eye = spectra.detector_spectra(np.eye(2)[None], [1.0], lv*np.eye(2)[None])
        g = one['coherence'][0]
        assert np.all(np.isfinite(g)), lv
        assert g[0, 0] == 1.0 and g[1, 1] == 1.0
        assert abs(g[0, 1]-1.0) <= 8.9e-16 and abs(g[1, 0]-1.0) <= 8.9e-16, (lv, g)
        h = eye['coherence'][0]
        assert h[0, 0] == 1.0 and h[1, 1] == 1.0 and h[0, 1] == 0.0 and h[1, 0] == 0.0, lv
        if lv != 1.0:     # the audit's finding on the base formula: all NaN
            assert np.all(np.isnan(base_coherence(one['S_y']))), lv


def test_a032_scale_invariance(record_property):
    """A-03.2: S = A A^H (default_rng(7)) and diag(1, 2, 3), times c in
    {1e-300, ..., 1e300}: every entry finite; correlated off-diagonals
    within 1.8e-15 (8 eps) relative of the exact gamma^2 of the doubles of
    c S; the independent off-diagonals exactly 0.0, every diagonal exactly
    1.0. A 2^k scaling of both parts, k in {-1000, -600, -301, 301, 600,
    900}, gives the k = 0 result bit for bit."""
    S = correlated_csd()
    off = ~np.eye(3, dtype=bool)
    worst = 0.0
    for c in C_SCALES:
        cs = c*S
        g = _coherence(cs)
        assert np.all(np.isfinite(g)), c
        assert np.all(np.diagonal(g, axis1=1, axis2=2) == 1.0), c
        assert np.all(g[1][off] == 0.0), c
        ref = exact_gamma2(cs[:1])[0]
        e = float(np.max(np.abs(g[0][off]-ref[off])/ref[off]))
        assert e <= 1.8e-15, (c, e)
        worst = max(worst, e)
    g0 = _coherence(S)
    for k in POW2:
        sk = np.ldexp(S.real, k)+1j*np.ldexp(S.imag, k)
        gk = _coherence(sk)
        assert gk.tobytes() == g0.tobytes(), k
    record_property('rel_err_max', worst)


def test_a033_ordinary_range_bitwise_on_random_csds():
    """A-03.3: wherever the base formula neither under- nor overflows (the
    domain written here), the coherence equals it bit for bit: 300 random
    Hermitian PSD 4 x 4 CSDs (default_rng(2026), rank 1 to 4, scales
    10^k, k uniform in [-140, 140]); the domain holds every entry of these."""
    rng = np.random.default_rng(2026)
    mats = []
    for _ in range(300):
        rk = int(rng.integers(1, 5))
        A = rng.standard_normal((4, rk))+1j*rng.standard_normal((4, rk))
        A = A*np.exp(rng.uniform(-3.0, 3.0, size=(4, 1)))
        S = A@A.conj().T
        mats.append(0.5*(S+S.conj().T)*10.0**rng.uniform(-140, 140))
    s = np.array(mats)
    dom = base_domain(s)
    assert dom.all()
    g, b = _coherence(s), base_coherence(s)
    assert g.tobytes() == b.tobytes()


def test_a034_validity_rule():
    """A-03.4: NaN exactly where Re S_ii <= 0 or Re S_jj <= 0. diag(0, 1):
    NaN at (0, 0), (0, 1), (1, 0), 1.0 at (1, 1);
    [[1, 0, 0], [0, -1e-14, 0], [0, 0, -1e-14]] (it passes check_csd): NaN
    everywhere but (0, 0), so also at (1, 2) and (2, 1) where the base gave
    0.0 (OQ-4). A genuinely zero auto spectrum is undefined however large
    the cross term of a raw (non-PSD) input: [[0, 1e-3], [1e-3, 1]] gives
    NaN off the (1, 1) entry, never inf; and a tiny positive one is
    defined: diag(1e-300, 1e-300) gives 1.0 on the diagonal."""
    g = _coherence(np.diag([0.0, 1.0]).astype(complex)[None])[0]
    assert np.isnan(g[0, 0]) and np.isnan(g[0, 1]) and np.isnan(g[1, 0]) and g[1, 1] == 1.0
    m = np.diag([1.0, -1e-14, -1e-14]).astype(complex)[None]
    spectra.check_csd(m)
    g = _coherence(m)[0]
    want = np.full((3, 3), True)
    want[0, 0] = False
    assert np.array_equal(np.isnan(g), want) and g[0, 0] == 1.0
    assert base_coherence(m)[0, 1, 2] == 0.0 and base_coherence(m)[0, 2, 1] == 0.0
    raw = np.array([[[0.0, 1e-3], [1e-3, 1.0]]], dtype=complex)
    g = _coherence(raw)[0]
    assert np.isnan(g[0, 0]) and np.isnan(g[0, 1]) and np.isnan(g[1, 0]) and g[1, 1] == 1.0
    g = _coherence(np.diag([1e-300, 1e-300]).astype(complex)[None])[0]
    assert g[0, 0] == 1.0 and g[1, 1] == 1.0 and g[0, 1] == 0.0 and g[1, 0] == 0.0


# ------------------------------------------------------------------ run_noise

NOISE_CASES = ('flowing_slab_1g_windows', 'flowing_slab_2g_groups', 'n1_stagnant_seed_1g')
GATE_KEYS = ('omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase', 'y0',
             'backward_error', 'band_variance')
FINITE_RULE = ('every stored array finite; coherence NaN exactly where S_ii <= 0 or '
               'S_jj <= 0 (undefined)')
COHERENCE_UNIT = 'dimensionless (NaN where S_ii <= 0 or S_jj <= 0)'
# unchanged since the base (2ee6378), A-03.6
CONVENTIONS_COHERENCE = 'gamma^2_ij = |S_ij|^2 / (S_ii S_jj)'
COHERENCE_GATE_RULE = 'every defined gamma^2 = |S_ij|^2/(S_ii S_jj) <= 1 + 1e-12 (card N3)'


@pytest.fixture(scope='module')
def noise_runs(tmp_path_factory):
    """The three configs/noise/ cases run once in-process into fresh
    directories: exit code, arrays and manifest."""
    out = {}
    for name in NOISE_CASES:
        d = tmp_path_factory.mktemp(name)/'out'
        rc = run_noise.main([str(NOISE_DIR/f'{name}.yaml'), '--output-dir', str(d)])
        with np.load(d/'spectra.npz') as z:
            arrays = {k: z[k] for k in z.files}
        out[name] = dict(rc=rc, z=arrays, man=json.loads((d/'manifest.json').read_text()))
    return out


def test_a033_a036_shipped_noise_runs(noise_runs):
    """A-03.3 and A-03.6 on the three configs/noise/ runs: exit 0 with
    every gate passing; no APSD <= 0; the stored coherence is the base
    formula on the stored S_y bit for bit (every entry in the domain) and
    spectra.coherence of it; /verification/gates/finite/rule and
    /arrays/coherence/unit are the new texts exactly; /conventions/coherence
    and /verification/gates/coherence/rule are the base's."""
    for name, r in noise_runs.items():
        z, man = r['z'], r['man']
        assert r['rc'] == 0 and man['verification_passed'] is True, name
        gates = man['verification']['gates']
        assert all(g['pass'] for g in gates.values()), name
        assert (z['apsd'] > 0).all(), name
        assert base_domain(z['S_y']).all(), name
        assert z['coherence'].tobytes() == base_coherence(z['S_y']).tobytes(), name
        assert z['coherence'].tobytes() == _coherence(z['S_y']).tobytes(), name
        assert gates['finite']['rule'] == FINITE_RULE, name
        assert man['arrays']['coherence']['unit'] == COHERENCE_UNIT, name
        assert man['conventions']['coherence'] == CONVENTIONS_COHERENCE, name
        assert gates['coherence']['rule'] == COHERENCE_GATE_RULE, name
    assert spectra.conventions()['coherence'] == CONVENTIONS_COHERENCE


def _arrays(noise_runs) -> tuple:
    r = noise_runs['flowing_slab_1g_windows']
    thr = float(r['man']['verification']['gates']['backward_error']['threshold'])
    return {k: np.array(r['z'][k]) for k in GATE_KEYS}, thr


def _scaled_arrays(a: dict, c: float) -> dict:
    """S_q, S_e, S_y (and the band variances) times c; apsd, coherence and
    phase recomputed from the scaled S_y by this tree."""
    b = {k: v.copy() for k, v in a.items()}
    for k in ('S_q', 'S_e', 'S_y', 'band_variance'):
        b[k] = a[k]*c
    b['apsd'] = spectra.apsd(b['S_y'])
    b['coherence'] = _coherence(b['S_y'])
    b['phase'] = spectra.phase(b['S_y'])
    return b


def _failing(g) -> set:
    return {k for k, v in g.items() if not v['pass']}


def test_a035_run_noise_validity_rule(noise_runs, record_property):
    """A-03.5 on this module's run of flowing_slab_1g_windows (2 detectors,
    51 frequencies): (i) S_q, S_e, S_y scaled by 1e-200 and 1e-170 (the
    APSD products underflow to 0), apsd and coherence recomputed: every
    gate passes, n_coherence_undefined == 0, the coherence within 4e-15 of
    the unscaled run's; (ii) the same with coherence all NaN (the base's
    result): the finite gate fails with coherence_finite_where_defined
    False; (iii) scaled by 1e160 and 1e170 (the products overflow): every
    gate passes; (iv) an APSD column 0.0 with its coherence row and column
    NaN: passes with n_coherence_undefined == 3*51; (v) the same with
    -1e-30; (vi) zero against underflow in one input: scaled by 1e-200 and
    an APSD column then set to 0.0 (row and column NaN): passes with
    exactly 3*51 undefined, the (0, 0) entry, whose product underflows,
    stays defined."""
    a, thr = _arrays(noise_runs)
    assert a['apsd'].shape == (51, 2)
    assert _failing(run_noise.evaluate_gates(a, thr)) == set()
    worst = 0.0
    for c in (1e-200, 1e-170, 1e160, 1e170):
        b = _scaled_arrays(a, c)
        p = b['apsd']
        with np.errstate(under='ignore', over='ignore'):
            prod = p[:, :, None]*p[:, None, :]
        assert np.all(prod == 0) if c < 1 else np.all(np.isinf(prod))
        g = run_noise.evaluate_gates(b, thr)
        assert _failing(g) == set(), (c, _failing(g))
        assert g['finite']['n_coherence_undefined'] == 0
        assert g['coherence']['n_defined'] == 4*51
        e = float(np.max(np.abs(b['coherence']-a['coherence'])))
        assert e <= 4e-15, (c, e)
        worst = max(worst, e)
        if c < 1:
            b['coherence'] = np.full_like(b['coherence'], np.nan)
            g = run_noise.evaluate_gates(b, thr)
            assert 'finite' in _failing(g)
            assert g['finite']['coherence_finite_where_defined'] is False
    for value in (0.0, -1e-30):
        b = {k: v.copy() for k, v in a.items()}
        b['apsd'][:, 1] = value
        b['coherence'][:, 1, :] = np.nan
        b['coherence'][:, :, 1] = np.nan
        g = run_noise.evaluate_gates(b, thr)
        assert _failing(g) == set(), value
        assert g['finite']['n_coherence_undefined'] == 3*51 and g['coherence']['n_defined'] == 51
    b = _scaled_arrays(a, 1e-200)
    b['apsd'][:, 1] = 0.0
    b['coherence'][:, 1, :] = np.nan
    b['coherence'][:, :, 1] = np.nan
    assert np.all(b['apsd'][:, 0]**2 == 0) and np.all(np.isfinite(b['coherence'][:, 0, 0]))
    g = run_noise.evaluate_gates(b, thr)
    assert _failing(g) == set()
    assert g['finite']['n_coherence_undefined'] == 3*51 and g['coherence']['n_defined'] == 51
    record_property('coherence_shift_max', worst)
