"""TASK-20261003-01 P4c-U: the exact infinite-fuel-speed path msrnoise.uinf
(feat a46fb84; card addendum "P4c addendum - the u = infinity method after
P4b", U.4, gates U2-U8, mutants UM1-UM17 and the implementer's IM1-IM20).

References, all independent of the module under test:
* U2: the lecture's B2 closed forms in msrnoise.literature
  (b2_critical_nu_sigma_f, b2_static_state, b2_green,
  no_recirculation_uinf_nu_sigma_f, no_recirculation_uinf_state), live;
* U3, U5 and the mutant cases: the test author's decimal truths
  tests/exact_uinf.py (mpmath, 160 digits; the closed-form transfer of the
  neutron equation with a uniform delayed source, the exact particular
  solution of the propagating forcing; no augmented state, no multiple
  shooting), read from tests/fixtures/uinf_references.json (generator
  tests/fixtures/make_uinf_references.py, system python3 with mpmath);
  cross-checked there against the P4b test author's u = infinity closed
  form (ms_2g_references.json, uinf/F: 3e-41 to 6e-41) and the P1 40-digit
  B2 root, and by ODE residuals, quadrature and a 200-digit rerun;
* U4: the finite-u multiple-shooting path of msrnoise.flowing (P4b), the
  card's preregistered bands (msrnoise-internal);
* U7: the same path on the prompt-only medium nu_sigma_f'_h =
  (1 - beta_h) nu_sigma_f_h, written with (1 - beta_h) rounded first, as
  the card states, and precursors = [].

The media (S021 = Jonsson & Pazsit, ANE 38:1238 (2011), Table 1; the P4b
transcription in tests/exact_ms_2g.py): S021 base nu_sigma_f (0, 0.01),
(0, 0.1), (0, 1.0) for thorium, BWR, fast, so the critical factor s is
0.44, 0.90, 0.58 (never 1: a factor applied twice or not at all shows);
R2, a two-group slab with fission in both groups, upscatter, a prompt
spectrum (0.75, 0.25) unlike either family's chi, two families of
different beta per group and lambda, D != 1, faces zero_flux | reflecting
(UM5, IM6, IM9 and the face rows); E2, a reflecting slab whose flat energy
mode at the factor 12 has a fast flux of one sign and a thermal flux of
the other (UM10).

Metrics are per component, max|got - truth| / max|truth| (abs-max
denominators, AGENTS.md); the measured values quoted in the docstrings are
the worse of owl's native SkylakeX and OPENBLAS_CORETYPE=Haswell kernels
at a46fb84 (6 OpenBLAS threads). The default suite runs every gate at CI
size (about 20 s on owl, loaded); MSRNOISE_P4CU_FULL=1 adds U4's critical
nu_sigma_f outer root on the three S021 systems, U4's propagation on all
systems and frequencies (17-21 s per system), and the regeneration of the
fixture (about 2 min; when a python with mpmath is found). MSRNOISE_UINF_COST=1
opt-in enables the U8 wall-clock bounds, which flake under host load (B151).
Nothing here needs 00runs/ data. Mutants and the tests that kill them: the P4c-U test
author's report; the estimate refusals monkeypatch msrnoise.uinf's own
_shape_discrepancy / _component_discrepancy.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from msrnoise import flowing, literature, uinf
from msrnoise.mesh import slab_1d

import exact_ms_2g as ms2g

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
pytestmark = pytest.mark.kernel_sensitive

# P3a.2 margin record (TASK-20261024-02 P3a; additive only): at every
# assertion comparing a computed float with a tolerance, threshold or pinned
# value, the test records record_property('margin:<test>:<k>', value) and
# record_property('limit:<test>:<k>', limit). k numbers the in-scope
# assertion sites of the test function in source order from 1; value is the
# compared quantity as a Python float (worst over the test's own loop);
# limit is the constant compared with (a literal, module constant or pinned
# table entry); where the assertion compares against a computed bound
# err <= tol*scale, value = err/scale and limit = tol. No assertion,
# constant, parametrize, skip/skipif or fixture-scope line changes. The two
# wall-clock assertions of test_u8_cost are excluded (handoff section 3,
# item 8).

FIXTURE = Path(__file__).parent/'fixtures'/'uinf_references.json'
TRUTH = json.loads(FIXTURE.read_text())
FULL = os.environ.get('MSRNOISE_P4CU_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_P4CU_FULL=1')
UINF_COST = os.environ.get('MSRNOISE_UINF_COST') == '1'
uinf_cost_only = pytest.mark.skipif(not UINF_COST,
    reason='U8 wall-clock bounds: opt-in (MSRNOISE_UINF_COST=1); wall time flakes under host load (B151)')

ZF = dict(left='zero_flux', right='zero_flux')
SYSTEMS = ms2g.SYSTEMS
BASE = TRUTH['meta']['base']
LOOP = 400.0
PS_OMEGAS = tuple(TRUTH['meta']['ps_omegas'])
PROP_OMEGAS = tuple(TRUTH['meta']['prop_omegas'])
UP = {'thorium': 150.0, 'bwr': 182.88, 'fast': 150.0}     # u_p = H/2 per second

# the lecture's large system (B2; U2)
LEC = dict(H=300.0, L=400.0, D=0.33, sigma_a=0.01, beta=0.0065, lam=0.1)
LEC_PRE = [{'beta': 0.0065, 'lambda': 0.1}]
X31_LEC = np.array([k*300.0/30 for k in range(31)])

# R2 and E2 (restated from the generator; the test pins the same doubles)
R2 = dict(D=[1.4, 0.6], v=[1.5e7, 3.0e5], sigma_a=[0.004, 0.02], nu_sigma_f=[0.003, 0.03],
          u=1.0, scatter=[[0.0, 0.0015], [0.012, 0.0]], chi_prompt=[0.75, 0.25])
R2_PRE = [{'beta': [0.002, 0.003], 'chi': [0.5, 0.5], 'lambda': 0.08},
          {'beta': [0.004, 0.001], 'chi': [0.25, 0.75], 'lambda': 1.5}]
R2_L, R2_LOOP, R2_X0 = 120.0, 80.0, 37.5
R2_FACES = dict(left='zero_flux', right='reflecting')
R2_X = np.array([k*R2_L/24 for k in range(25)])
E2 = dict(D=[1.5, 0.5], v=[1e7, 2e5], sigma_a=[0.01, 0.05], nu_sigma_f=[0.02, 0.05],
          u=1.0, scatter=[[0.0, 0.0], [0.02, 0.0]], chi_prompt=[1.0, 0.0])
E2_PRE = [{'beta': [0.0, 0.3], 'chi': [0.0, 1.0], 'lambda': 0.1}]
E2_REFL = dict(left='reflecting', right='reflecting')


# ==========================================================================
# helpers
# ==========================================================================

def _rel(a, t) -> float:
    """max|a - t| / max|t| (abs-max denominator)."""
    a, t = np.asarray(a), np.asarray(t)
    return float(np.abs(a-t).max()/np.abs(t).max())


def _cplx(pairs) -> np.ndarray:
    return np.array([complex(re, im) for re, im in pairs])


def _H(name: str) -> float:
    return ms2g.doubles(name)['H']


def _pts(name: str) -> np.ndarray:
    return np.array(TRUTH['s021'][name]['static']['x'])


def _med(name: str, nsf: float) -> dict:
    return ms2g.s021_medium(name, 1.0, nsf)


def _pre(name: str) -> list[dict]:
    return ms2g.s021_precursors(name)


@functools.lru_cache(maxsize=None)
def _crit(name: str, loop=LOOP) -> tuple[float, float]:
    """msrnoise's own critical factor and thermal nu_sigma_f (cached)."""
    s, nsf = uinf.critical_nu_sigma_f(_med(name, BASE[name]), _pre(name), _H(name), loop, **ZF)
    return float(s), float(nsf[1])


@functools.lru_cache(maxsize=None)
def _static(name: str):
    return uinf.static_reference_cell_averages(
        _med(name, BASE[name]), _pre(name), _H(name), LOOP, slab_1d(_H(name), 60),
        x=_pts(name), **ZF)


def _lec(nsf: float, v: float = 1.0) -> dict:
    return dict(D=LEC['D'], v=v, sigma_a=LEC['sigma_a'], nu_sigma_f=nsf, u=1.0)


def _lec_v(nsf: float) -> float:
    return literature.lecture_beta_over_Lambda_v(LEC['beta'], nsf)


def _b2(**kw) -> dict:
    return dict(H=LEC['H'], L=LEC['L'], D=LEC['D'], sigma_a=LEC['sigma_a'],
                beta=LEC['beta'], lam=LEC['lam'], **kw)


@functools.lru_cache(maxsize=None)
def _r2_crit(loop=R2_LOOP):
    return uinf.critical_nu_sigma_f(R2, R2_PRE, R2_L, loop, **R2_FACES)


def _r2_med(nsf) -> dict:
    return dict(R2, nu_sigma_f=list(nsf))


# ==========================================================================
# the truths themselves (no msrnoise): their own cross-checks
# ==========================================================================

def test_truths_cross_checks(record_property):
    """The decimal truths agree with the P4b test author's u = infinity
    closed form (ms_2g_references.json, uinf/F; 3e-41..6e-41), the P1
    40-digit B2 root (1.1e-17, that value being a double), the open-inlet
    closed form (5e-54); the ODE and current residuals (numerical
    differentiation, ~1e-150), the jump [J_group] = -1, the closure by
    quadrature (~1e-58 at 60 digits), and the 200-digit rerun (<= 1e-47)."""
    _p3a_worst_1 = 0.0
    for name in SYSTEMS:
        assert TRUTH['s021'][name]['p4b_uinf_F_rel'] < 1e-35
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(TRUTH['s021'][name]['p4b_uinf_F_rel']))
    record_property('margin:test_truths_cross_checks:1', float(_p3a_worst_1))
    record_property('limit:test_truths_cross_checks:1', float(1e-35))
    lec = TRUTH['lecture']
    assert lec['p1_rel'] < 1e-16 and lec['open_closed_form_rel'] < 1e-40
    record_property('margin:test_truths_cross_checks:2', float(lec['p1_rel']))
    record_property('limit:test_truths_cross_checks:2', float(1e-16))
    record_property('margin:test_truths_cross_checks:3',
                    float(lec['open_closed_form_rel']))
    record_property('limit:test_truths_cross_checks:3', float(1e-40))
    _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0
    for chk in (TRUTH['s021']['thorium']['checks'], TRUTH['r2']['checks']):
        for key in ('steady_ode', 'steady_current', 'point_ode', 'point_current',
                    'prop_ode', 'prop_current'):
            assert chk[key] < 1e-100, key
            _p3a_worst_4 = max(_p3a_worst_4, float(chk[key]))
        assert chk['point_closure_quad'] < 1e-40
        _p3a_worst_5 = max(_p3a_worst_5, float(chk['point_closure_quad']))
    record_property('margin:test_truths_cross_checks:4', float(_p3a_worst_4))
    record_property('limit:test_truths_cross_checks:4', float(1e-100))
    record_property('margin:test_truths_cross_checks:5', float(_p3a_worst_5))
    record_property('limit:test_truths_cross_checks:5', float(1e-40))
    jth = TRUTH['s021']['thorium']['checks']['point_jump']   # source group 0
    assert abs(complex(*jth[0])+1) < 1e-30 and abs(complex(*jth[1])) < 1e-30
    record_property('margin:test_truths_cross_checks:6',
                    float(max(abs(complex(*jth[0])+1), abs(complex(*jth[1])))))
    record_property('limit:test_truths_cross_checks:6', float(1e-30))
    jr2 = TRUTH['r2']['checks']['point_jump']                # source group 1
    assert abs(complex(*jr2[1])+1) < 1e-30 and abs(complex(*jr2[0])) < 1e-30
    record_property('margin:test_truths_cross_checks:7',
                    float(max(abs(complex(*jr2[1])+1), abs(complex(*jr2[0])))))
    record_property('limit:test_truths_cross_checks:7', float(1e-30))
    assert max(TRUTH['s021']['thorium']['dps200'].values()) < 1e-40
    record_property('margin:test_truths_cross_checks:8',
                    float(max(TRUTH['s021']['thorium']['dps200'].values())))
    record_property('limit:test_truths_cross_checks:8', float(1e-40))
    # the S021 fundamentals are positive, the next roots have negative lobes
    _p3a_worst_9 = 0.0
    for name in SYSTEMS:
        r = TRUTH['s021'][name]['roots']
        assert r[0]['positive'] and not r[1]['positive']
        assert min(lo for lo, _ in r[1]['lobes']) < -0.5
        _p3a_worst_9 = min(_p3a_worst_9, float(min(lo for lo, _ in r[1]['lobes'])))
        assert float(r[1]['factor']) > float(r[0]['factor'])
    record_property('margin:test_truths_cross_checks:9', float(_p3a_worst_9))
    record_property('limit:test_truths_cross_checks:9', float(-0.5))


# ==========================================================================
# U2: one group against the lecture's B2 closed forms
# ==========================================================================

def test_u2_critical_nu_sigma_f_matches_b2(record_property):
    """Critical nu_sigma_f within 1e-12 of b2_critical_nu_sigma_f and of
    the decimal truth (closed loop 400 cm, zero flux; measured 2.0e-14).
    Base nu_sigma_f 0.01 (factor 1.0079)."""
    got = uinf.critical_nu_sigma_f(_lec(0.01), LEC_PRE, LEC['H'], LEC['L'], **ZF)
    assert isinstance(got, float)
    ref = literature.b2_critical_nu_sigma_f(**_b2())
    assert abs(got/ref-1) <= 1e-12
    record_property('margin:test_u2_critical_nu_sigma_f_matches_b2:1',
                    float(abs(got/ref-1)))
    record_property('limit:test_u2_critical_nu_sigma_f_matches_b2:1',
                    float(1e-12))
    assert abs(got/float(TRUTH['lecture']['F'])-1) <= 1e-12
    record_property('margin:test_u2_critical_nu_sigma_f_matches_b2:2',
                    float(abs(got/float(TRUTH['lecture']['F'])-1)))
    record_property('limit:test_u2_critical_nu_sigma_f_matches_b2:2',
                    float(1e-12))


def test_u2_static_state_matches_b2(record_property):
    """phi0 and C0 within 1e-10 at 31 points in b2_static_state's
    normalization (int phi0 = 1: msrnoise's unit production times
    nu_sigma_f; measured 2.1e-13 and 1.7e-12); C_x is C0 at every point;
    the cell averages carry unit production."""
    m = slab_1d(LEC['H'], 60)
    st = uinf.static_reference_cell_averages(_lec(0.01), LEC_PRE, LEC['H'], LEC['L'], m,
                                             x=X31_LEC, **ZF)
    nsf = st['nu_sigma_f']
    assert isinstance(nsf, float) and st['nu_sigma_f_factor'] == pytest.approx(nsf/0.01,
                                                                                 rel=1e-15)
    record_property('margin:test_u2_static_state_matches_b2:1',
                    float(abs(st['nu_sigma_f_factor']/(nsf/0.01)-1)))
    record_property('limit:test_u2_static_state_matches_b2:1', float(1e-15))
    phi_ref, c0_ref = literature.b2_static_state(X31_LEC-LEC['H']/2, nu_sigma_f=nsf,
                                                 **_b2())
    assert st['phi_x'].shape == (31,) and st['phi0'].shape == (60,)
    assert _rel(st['phi_x']*nsf, phi_ref) <= 1e-10
    record_property('margin:test_u2_static_state_matches_b2:2',
                    float(_rel(st['phi_x']*nsf, phi_ref)))
    record_property('limit:test_u2_static_state_matches_b2:2', float(1e-10))
    assert abs(st['C0'][0]*nsf/c0_ref-1) <= 1e-10
    record_property('margin:test_u2_static_state_matches_b2:3',
                    float(abs(st['C0'][0]*nsf/c0_ref-1)))
    record_property('limit:test_u2_static_state_matches_b2:3', float(1e-10))
    assert _rel(st['C_x'][0], np.full(31, st['C0'][0])) <= 1e-10     # uniform (roundoff 1e-12)
    record_property('margin:test_u2_static_state_matches_b2:4',
                    float(_rel(st['C_x'][0], np.full(31, st['C0'][0]))))
    record_property('limit:test_u2_static_state_matches_b2:4', float(1e-10))
    assert abs(float(np.sum(st['phi0']*m.cell_widths))*nsf-1) <= 1e-12
    record_property('margin:test_u2_static_state_matches_b2:5',
                    float(abs(float(np.sum(st['phi0']*m.cell_widths))*nsf-1)))
    record_property('limit:test_u2_static_state_matches_b2:5', float(1e-12))
    assert 0 < st['error_estimate'] <= 1e-6
    record_property('margin:test_u2_static_state_matches_b2:6',
                    float(st['error_estimate']))
    record_property('limit:test_u2_static_state_matches_b2:6', float(1e-6))


@pytest.mark.parametrize('x0', (150.0, 120.0))
def test_u2_green_matches_b2(x0, record_property):
    """G (D form; msrnoise's response = -G_D) within 1e-10, abs-max over 31
    points, at omega in {1e-2, 1, 1e2, 1e3}; the grad2 form (G_D times
    D = 0.33) too (measured 1.9e-14)."""
    nsf = uinf.critical_nu_sigma_f(_lec(0.01), LEC_PRE, LEC['H'], LEC['L'], **ZF)
    v = _lec_v(nsf)
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for w in (1e-2, 1.0, 1e2, 1e3):
        for form in ('D', 'grad2'):
            g = uinf.green_function(_lec(nsf, v), LEC_PRE, LEC['H'], LEC['L'], X31_LEC, x0, w,
                                    form=form, group=0, **ZF)
            ref = literature.b2_green(X31_LEC-LEC['H']/2, x0-LEC['H']/2, w, nu_sigma_f=nsf,
                                      v=v, form=form, **_b2())
            assert _rel(g['phi'], ref) <= 1e-10, (w, form)
            assert 0 < g['error_estimate'] <= 1e-6
            _p3a_worst_1 = max(_p3a_worst_1, float(_rel(g['phi'], ref)))
            _p3a_worst_2 = max(_p3a_worst_2, float(g['error_estimate']))
    record_property('margin:test_u2_green_matches_b2:1', float(_p3a_worst_1))
    record_property('limit:test_u2_green_matches_b2:1', float(1e-10))
    record_property('margin:test_u2_green_matches_b2:2', float(_p3a_worst_2))
    record_property('limit:test_u2_green_matches_b2:2', float(1e-6))


def test_u2_open_inlet_is_prompt_critical(record_property):
    """loop_length None: the critical value equals
    no_recirculation_uinf_nu_sigma_f within 1e-12 and the state equals
    no_recirculation_uinf_state within 1e-10 (measured 1.2e-14, 3.3e-15);
    C0 and C_x are exactly 0."""
    got = uinf.critical_nu_sigma_f(_lec(0.01), LEC_PRE, LEC['H'], None, **ZF)
    ref = literature.no_recirculation_uinf_nu_sigma_f(H=LEC['H'], D=LEC['D'],
                                                      sigma_a=LEC['sigma_a'], beta=LEC['beta'])
    assert abs(got/ref-1) <= 1e-12
    record_property('margin:test_u2_open_inlet_is_prompt_critical:1',
                    float(abs(got/ref-1)))
    record_property('limit:test_u2_open_inlet_is_prompt_critical:1', float(1e-12))
    assert abs(got/float(TRUTH['lecture']['open_F'])-1) <= 1e-12
    record_property('margin:test_u2_open_inlet_is_prompt_critical:2',
                    float(abs(got/float(TRUTH['lecture']['open_F'])-1)))
    record_property('limit:test_u2_open_inlet_is_prompt_critical:2', float(1e-12))
    st = uinf.static_reference_cell_averages(_lec(0.01), LEC_PRE, LEC['H'], None,
                                             slab_1d(LEC['H'], 60), x=X31_LEC, **ZF)
    phi_ref, c0_ref = literature.no_recirculation_uinf_state(X31_LEC-LEC['H']/2, H=LEC['H'])
    assert _rel(st['phi_x']*st['nu_sigma_f'], phi_ref) <= 1e-10
    record_property('margin:test_u2_open_inlet_is_prompt_critical:3',
                    float(_rel(st['phi_x']*st['nu_sigma_f'], phi_ref)))
    record_property('limit:test_u2_open_inlet_is_prompt_critical:3', float(1e-10))
    assert c0_ref == 0.0
    assert np.array_equal(st['C0'], [0.0]) and np.array_equal(st['C_x'], np.zeros((1, 31)))


# ==========================================================================
# U3: S021 against the decimal truths
# ==========================================================================

@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_critical_nu_sigma_f(name, record_property):
    """(s, nu_sigma_f) of the fundamental within 1e-12 of the truth
    (measured <= 2.2e-14); the fast nu_sigma_f stays 0."""
    s, nsf = uinf.critical_nu_sigma_f(_med(name, BASE[name]), _pre(name), _H(name), LOOP, **ZF)
    rec = TRUTH['s021'][name]
    assert isinstance(s, float) and nsf.shape == (2,) and nsf[0] == 0.0
    assert abs(nsf[1]/float(rec['F'])-1) <= 1e-12
    record_property('margin:test_u3_critical_nu_sigma_f:1',
                    float(abs(nsf[1]/float(rec['F'])-1)))
    record_property('limit:test_u3_critical_nu_sigma_f:1', float(1e-12))
    assert abs(s/float(rec['roots'][0]['factor'])-1) <= 1e-12
    record_property('margin:test_u3_critical_nu_sigma_f:2',
                    float(abs(s/float(rec['roots'][0]['factor'])-1)))
    record_property('limit:test_u3_critical_nu_sigma_f:2', float(1e-12))
    assert nsf[1] == BASE[name]*s


@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_static_state(name, record_property):
    """The scan's state: fluxes and currents per group at the 31 points,
    the 60 cell averages and C0 within 1e-9 of the truth (unit
    production; measured phi 9.0e-14, J 7.2e-12, cells 1.7e-12, C0
    9.1e-13); C_x = C0 at every point; estimate <= 1e-6 (<= 1.6e-12) and
    > 0; the returned factor is critical_nu_sigma_f's, bit for bit."""
    st = _static(name)
    rec = TRUTH['s021'][name]['static']
    s, nsf = _crit(name)
    assert st['nu_sigma_f_factor'] == s and st['nu_sigma_f'][1] == nsf
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for g in range(2):
        assert _rel(st['phi_x'][g], rec['phi'][g]) <= 1e-9, g
        assert _rel(st['J_x'][g], rec['J'][g]) <= 1e-9, g
        assert _rel(st['phi0'][g], rec['cells'][g]) <= 1e-9, g
        _p3a_worst_1 = max(_p3a_worst_1, float(_rel(st['phi_x'][g], rec['phi'][g])))
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(st['J_x'][g], rec['J'][g])))
        _p3a_worst_3 = max(_p3a_worst_3, float(_rel(st['phi0'][g], rec['cells'][g])))
    record_property('margin:test_u3_static_state:1', float(_p3a_worst_1))
    record_property('limit:test_u3_static_state:1', float(1e-9))
    record_property('margin:test_u3_static_state:2', float(_p3a_worst_2))
    record_property('limit:test_u3_static_state:2', float(1e-9))
    record_property('margin:test_u3_static_state:3', float(_p3a_worst_3))
    record_property('limit:test_u3_static_state:3', float(1e-9))
    assert abs(st['C0'][0]/rec['C0'][0]-1) <= 1e-9
    record_property('margin:test_u3_static_state:4',
                    float(abs(st['C0'][0]/rec['C0'][0]-1)))
    record_property('limit:test_u3_static_state:4', float(1e-9))
    assert _rel(st['C_x'][0], np.full(31, st['C0'][0])) <= 1e-10
    record_property('margin:test_u3_static_state:5',
                    float(_rel(st['C_x'][0], np.full(31, st['C0'][0]))))
    record_property('limit:test_u3_static_state:5', float(1e-10))
    assert 0 < st['error_estimate'] <= 1e-6
    record_property('margin:test_u3_static_state:6', float(st['error_estimate']))
    record_property('limit:test_u3_static_state:6', float(1e-6))


@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_point_sources(name, record_property):
    """A unit point source in each group at H/2, omega in {1e-3, 1e-2, 1,
    1e2, 1e3, 1e4} rad/s, at msrnoise's own critical nu_sigma_f: phi and J
    per group at the 31 points and C within 1e-8 of the truth (truth at
    the double nearest the decimal root; msrnoise's root lies within its
    bisection width 1e-13 of it, measured <= 2.2e-14); measured <= 1.2e-9
    at 1e-3 rad/s (fast: msrnoise's root, 2.2e-14 below the truth's
    double, amplified near criticality; 3.5e-11 at that double) and
    <= 1.04e-10 above; every estimate <= 1e-6 (<= 2.6e-10) and > 0. green_function: G_D =
    -response and G_grad2 = -D_group response (each row, D_group the
    source group's)."""
    _, nsf = _crit(name)
    rec = TRUTH['s021'][name]
    assert abs(nsf/rec['F_double']-1) <= 1e-12
    record_property('margin:test_u3_point_sources:1',
                    float(abs(nsf/rec['F_double']-1)))
    record_property('limit:test_u3_point_sources:1', float(1e-12))
    H, xs = _H(name), _pts(name)
    D = ms2g.doubles(name)
    Dg = (D['D1'], D['D2'])
    _p3a_worst_2, _p3a_worst_3, _p3a_worst_4 = 0.0, 0.0, 0.0
    _p3a_worst_5, _p3a_worst_6 = 0.0, 0.0
    for g in (0, 1):
        for w in PS_OMEGAS:
            r = uinf.point_source_response(_med(name, nsf), _pre(name), H, LOOP, xs, H/2, w,
                                           group=g, **ZF)
            t = rec['point'][f'{g}/{w!r}']
            for h in range(2):
                assert _rel(r['phi'][h], _cplx(t['phi'][h])) <= 1e-8, (g, w, h)
                assert _rel(r['J'][h], _cplx(t['J'][h])) <= 1e-8, (g, w, h)
                _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][h], _cplx(t['phi'][h]))))
                _p3a_worst_3 = max(_p3a_worst_3, float(_rel(r['J'][h], _cplx(t['J'][h]))))
            assert _rel(r['C'][0], _cplx(t['C'])) <= 1e-8, (g, w)
            assert _rel(r['C'][0], np.full(31, r['C'][0][0])) <= 1e-10    # uniform
            assert 0 < r['error_estimate'] <= 1e-6
            _p3a_worst_4 = max(_p3a_worst_4, float(_rel(r['C'][0], _cplx(t['C']))))
            _p3a_worst_5 = max(_p3a_worst_5,
                               float(_rel(r['C'][0], np.full(31, r['C'][0][0]))))
            _p3a_worst_6 = max(_p3a_worst_6, float(r['error_estimate']))
            if w in (1e-3, 1e4):
                gd = uinf.green_function(_med(name, nsf), _pre(name), H, LOOP, xs, H/2, w,
                                         form='D', group=g, **ZF)
                g2 = uinf.green_function(_med(name, nsf), _pre(name), H, LOOP, xs, H/2, w,
                                         form='grad2', group=g, **ZF)
                assert np.array_equal(gd['phi'], -r['phi'])
                assert np.array_equal(gd['C'], -r['C'])
                assert np.array_equal(g2['phi'], -Dg[g]*r['phi'])
    record_property('margin:test_u3_point_sources:2', float(_p3a_worst_2))
    record_property('limit:test_u3_point_sources:2', float(1e-8))
    record_property('margin:test_u3_point_sources:3', float(_p3a_worst_3))
    record_property('limit:test_u3_point_sources:3', float(1e-8))
    record_property('margin:test_u3_point_sources:4', float(_p3a_worst_4))
    record_property('limit:test_u3_point_sources:4', float(1e-8))
    record_property('margin:test_u3_point_sources:5', float(_p3a_worst_5))
    record_property('limit:test_u3_point_sources:5', float(1e-10))
    record_property('margin:test_u3_point_sources:6', float(_p3a_worst_6))
    record_property('limit:test_u3_point_sources:6', float(1e-6))


@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_propagating_sigma_a2(name, record_property):
    """The Figs. 6-9 forcing {'sigma_a': [0, 1]} with k = omega/u_p (u_p =
    150, 182.88, 150 cm/s), omega in {0.1, 1, 7, 10, 20, 50}: phi per group
    at the 31 points and the 60 cell averages, and C, within 1e-8 of the
    truth (measured 3.6e-11, C 2.3e-10); estimate <= 1e-6 (<= 3.3e-10) and
    > 0; the factor msrnoise's own."""
    s, _ = _crit(name)
    rec = TRUTH['s021'][name]['propagating']
    H, xs = _H(name), _pts(name)
    m = slab_1d(H, 60)
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0
    for w in PROP_OMEGAS:
        t = rec[repr(w)]
        k = w/UP[name]
        assert k == t['k']
        r = uinf.propagating_reference_cell_averages(
            _med(name, BASE[name]), _pre(name), m, w, LOOP, {'sigma_a': [0.0, 1.0]}, k=k,
            x=xs, nu_sigma_f_factor=s, **ZF)
        for g in range(2):
            assert _rel(r['phi_x'][g], _cplx(t['phi'][g])) <= 1e-8, (w, g)
            assert _rel(r['phi'][g], _cplx(t['cells'][g])) <= 1e-8, (w, g)
            _p3a_worst_1 = max(_p3a_worst_1, float(_rel(r['phi_x'][g], _cplx(t['phi'][g]))))
            _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][g], _cplx(t['cells'][g]))))
        assert _rel(r['C'], _cplx(t['C'])) <= 1e-8, w
        assert _rel(r['C_x'][0], np.full(31, r['C'][0])) <= 1e-10
        assert r['k'] == k and r['nu_sigma_f_factor'] == s
        assert 0 < r['error_estimate'] <= 1e-6
        _p3a_worst_3 = max(_p3a_worst_3, float(_rel(r['C'], _cplx(t['C']))))
        _p3a_worst_4 = max(_p3a_worst_4, float(_rel(r['C_x'][0], np.full(31, r['C'][0]))))
        _p3a_worst_5 = max(_p3a_worst_5, float(r['error_estimate']))
    record_property('margin:test_u3_propagating_sigma_a2:1', float(_p3a_worst_1))
    record_property('limit:test_u3_propagating_sigma_a2:1', float(1e-8))
    record_property('margin:test_u3_propagating_sigma_a2:2', float(_p3a_worst_2))
    record_property('limit:test_u3_propagating_sigma_a2:2', float(1e-8))
    record_property('margin:test_u3_propagating_sigma_a2:3', float(_p3a_worst_3))
    record_property('limit:test_u3_propagating_sigma_a2:3', float(1e-8))
    record_property('margin:test_u3_propagating_sigma_a2:4', float(_p3a_worst_4))
    record_property('limit:test_u3_propagating_sigma_a2:4', float(1e-10))
    record_property('margin:test_u3_propagating_sigma_a2:5', float(_p3a_worst_5))
    record_property('limit:test_u3_propagating_sigma_a2:5', float(1e-6))


@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_propagating_nu_sigma_f(name, record_property):
    """One {'nu_sigma_f': [0, 1e-4]} forcing at 1 rad/s per system (it
    drives the I row with beta dnu_sigma_f and the prompt row with
    (1 - beta) dnu_sigma_f), within 1e-8 (measured 1.6e-11); the
    amplitude is absolute (not
    scaled by the factor s = 0.44, 0.90, 0.58); the factor from the scan
    (nu_sigma_f_factor None) is the same."""
    rec = TRUTH['s021'][name]['propagating_nsf']
    H, xs = _H(name), _pts(name)
    r = uinf.propagating_reference_cell_averages(
        _med(name, BASE[name]), _pre(name), slab_1d(H, 60), 1.0, LOOP,
        {'nu_sigma_f': [0.0, 1e-4]}, k=rec['k'], x=xs, **ZF)
    assert r['nu_sigma_f_factor'] == _crit(name)[0]
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3, _p3a_worst_4 = 0.0, 0.0, 0.0, 0.0
    for g in range(2):
        assert _rel(r['phi_x'][g], _cplx(rec['phi'][g])) <= 1e-8, g
        assert _rel(r['phi'][g], _cplx(rec['cells'][g])) <= 1e-8, g
        _p3a_worst_1 = max(_p3a_worst_1, float(_rel(r['phi_x'][g], _cplx(rec['phi'][g]))))
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][g], _cplx(rec['cells'][g]))))
    assert _rel(r['C'], _cplx(rec['C'])) <= 1e-8
    assert 0 < r['error_estimate'] <= 1e-6
    _p3a_worst_3 = float(_rel(r['C'], _cplx(rec['C'])))
    _p3a_worst_4 = float(r['error_estimate'])
    record_property('margin:test_u3_propagating_nu_sigma_f:1', float(_p3a_worst_1))
    record_property('limit:test_u3_propagating_nu_sigma_f:1', float(1e-8))
    record_property('margin:test_u3_propagating_nu_sigma_f:2', float(_p3a_worst_2))
    record_property('limit:test_u3_propagating_nu_sigma_f:2', float(1e-8))
    record_property('margin:test_u3_propagating_nu_sigma_f:3', float(_p3a_worst_3))
    record_property('limit:test_u3_propagating_nu_sigma_f:3', float(1e-8))
    record_property('margin:test_u3_propagating_nu_sigma_f:4', float(_p3a_worst_4))
    record_property('limit:test_u3_propagating_nu_sigma_f:4', float(1e-6))


@pytest.mark.parametrize('name', SYSTEMS)
def test_u3_open_inlet(name, record_property):
    """loop_length None on S021: the prompt-critical factor and the group-1
    point source at 1 rad/s against the truth (1e-12, 1e-8; measured
    3.1e-14, 3.4e-10); C exactly 0."""
    rec = TRUTH['s021'][name]['open']
    s, nsf = uinf.critical_nu_sigma_f(_med(name, BASE[name]), _pre(name), _H(name), None,
                                      **ZF)
    assert abs(s/float(rec['factor'])-1) <= 1e-12
    record_property('margin:test_u3_open_inlet:1',
                    float(abs(s/float(rec['factor'])-1)))
    record_property('limit:test_u3_open_inlet:1', float(1e-12))
    H, xs = _H(name), _pts(name)
    r = uinf.point_source_response(_med(name, rec['F_double']), _pre(name), H, None, xs,
                                   H/2, 1.0, group=1, **ZF)
    t = rec['point_1/1.0']
    _p3a_worst_2 = 0.0
    for h in range(2):
        assert _rel(r['phi'][h], _cplx(t['phi'][h])) <= 1e-8
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][h], _cplx(t['phi'][h]))))
    record_property('margin:test_u3_open_inlet:2', float(_p3a_worst_2))
    record_property('limit:test_u3_open_inlet:2', float(1e-8))
    assert np.array_equal(r['C'], np.zeros((1, 31)))


# ==========================================================================
# R2: chi_prompt != chi, two families, fission in both groups, mixed faces
# ==========================================================================

def test_r2_critical_and_static(record_property):
    """R2 (closed, 80 cm loop): the factor within 1e-12, the state at 25
    points (phi, J per group), 24 cell averages and both families' C0
    within 1e-9 (UM5 delayed born with chi_prompt, IM6 the total beta in
    every family's row, IM3 in-group prompt fission, the faces; measured
    2.5e-14, 4.6e-13, 5.2e-12)."""
    s, nsf = _r2_crit()
    rec = TRUTH['r2']
    assert abs(s/float(rec['roots'][0]['factor'])-1) <= 1e-12
    record_property('margin:test_r2_critical_and_static:1',
                    float(abs(s/float(rec['roots'][0]['factor'])-1)))
    record_property('limit:test_r2_critical_and_static:1', float(1e-12))
    assert np.array_equal(nsf, np.array(R2['nu_sigma_f'])*s)
    st = uinf.static_reference_cell_averages(R2, R2_PRE, R2_L, R2_LOOP, slab_1d(R2_L, 24),
                                             x=R2_X, **R2_FACES)
    t = rec['static']
    _p3a_worst_2, _p3a_worst_3, _p3a_worst_4 = 0.0, 0.0, 0.0
    _p3a_worst_5, _p3a_worst_6 = 0.0, 0.0
    for g in range(2):
        assert _rel(st['phi_x'][g], t['phi'][g]) <= 1e-9, g
        assert _rel(st['J_x'][g], t['J'][g]) <= 1e-9, g
        assert _rel(st['phi0'][g], t['cells'][g]) <= 1e-9, g
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(st['phi_x'][g], t['phi'][g])))
        _p3a_worst_3 = max(_p3a_worst_3, float(_rel(st['J_x'][g], t['J'][g])))
        _p3a_worst_4 = max(_p3a_worst_4, float(_rel(st['phi0'][g], t['cells'][g])))
    for i in range(2):
        assert abs(st['C0'][i]/t['C0'][i]-1) <= 1e-9, i
        assert _rel(st['C_x'][i], np.full(25, st['C0'][i])) <= 1e-10
        _p3a_worst_5 = max(_p3a_worst_5, float(abs(st['C0'][i]/t['C0'][i]-1)))
        _p3a_worst_6 = max(_p3a_worst_6, float(_rel(st['C_x'][i], np.full(25, st['C0'][i]))))
    record_property('margin:test_r2_critical_and_static:2', float(_p3a_worst_2))
    record_property('limit:test_r2_critical_and_static:2', float(1e-9))
    record_property('margin:test_r2_critical_and_static:3', float(_p3a_worst_3))
    record_property('limit:test_r2_critical_and_static:3', float(1e-9))
    record_property('margin:test_r2_critical_and_static:4', float(_p3a_worst_4))
    record_property('limit:test_r2_critical_and_static:4', float(1e-9))
    record_property('margin:test_r2_critical_and_static:5', float(_p3a_worst_5))
    record_property('limit:test_r2_critical_and_static:5', float(1e-9))
    record_property('margin:test_r2_critical_and_static:6', float(_p3a_worst_6))
    record_property('limit:test_r2_critical_and_static:6', float(1e-10))


def test_r2_point_sources_and_grad2(record_property):
    """R2 point sources in each group at x0 = 37.5 cm (omega 0.5 and 50
    rad/s): phi, J per group and both families' C within 1e-8 (measured
    5.6e-13); the grad2
    Green's function is -D_group times the response in EVERY row (D = 1.4,
    0.6: IM9 scales row h by D_h)."""
    nsf = TRUTH['r2']['nsf_double']
    med = _r2_med(nsf)
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3, _p3a_worst_4 = 0.0, 0.0, 0.0, 0.0
    for g in (0, 1):
        for w in (0.5, 50.0):
            r = uinf.point_source_response(med, R2_PRE, R2_L, R2_LOOP, R2_X, R2_X0, w,
                                           group=g, **R2_FACES)
            t = TRUTH['r2']['point'][f'{g}/{w!r}']
            for h in range(2):
                assert _rel(r['phi'][h], _cplx(t['phi'][h])) <= 1e-8, (g, w, h)
                assert _rel(r['J'][h], _cplx(t['J'][h])) <= 1e-8, (g, w, h)
                _p3a_worst_1 = max(_p3a_worst_1, float(_rel(r['phi'][h], _cplx(t['phi'][h]))))
                _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['J'][h], _cplx(t['J'][h]))))
            for i in range(2):
                assert abs(r['C'][i][0]/complex(*t['C'][i])-1) <= 1e-8, (g, w, i)
                _p3a_worst_3 = max(_p3a_worst_3,
                                  float(abs(r['C'][i][0]/complex(*t['C'][i])-1)))
            assert 0 < r['error_estimate'] <= 1e-6
            _p3a_worst_4 = max(_p3a_worst_4, float(r['error_estimate']))
            g2 = uinf.green_function(med, R2_PRE, R2_L, R2_LOOP, R2_X, R2_X0, w, form='grad2',
                                     group=g, **R2_FACES)
            assert np.array_equal(g2['phi'], -R2['D'][g]*r['phi'])
            assert np.array_equal(g2['C'], -R2['D'][g]*r['C'])
    record_property('margin:test_r2_point_sources_and_grad2:1', float(_p3a_worst_1))
    record_property('limit:test_r2_point_sources_and_grad2:1', float(1e-8))
    record_property('margin:test_r2_point_sources_and_grad2:2', float(_p3a_worst_2))
    record_property('limit:test_r2_point_sources_and_grad2:2', float(1e-8))
    record_property('margin:test_r2_point_sources_and_grad2:3', float(_p3a_worst_3))
    record_property('limit:test_r2_point_sources_and_grad2:3', float(1e-8))
    record_property('margin:test_r2_point_sources_and_grad2:4', float(_p3a_worst_4))
    record_property('limit:test_r2_point_sources_and_grad2:4', float(1e-6))


def test_r2_propagating_mixed_forcing(record_property):
    """R2, {'sigma_a': [1e-3, 2e-3], 'nu_sigma_f': [1e-4, 5e-4]} at 2 rad/s,
    k = 0.02 rad/cm, at the truth's factor (supplied): phi at 25 points, 24
    cells and both C within 1e-8 (measured 2.6e-13)."""
    rec = TRUTH['r2']
    r = uinf.propagating_reference_cell_averages(
        R2, R2_PRE, slab_1d(R2_L, 24), 2.0, R2_LOOP,
        {'sigma_a': [1e-3, 2e-3], 'nu_sigma_f': [1e-4, 5e-4]}, k=0.02, x=R2_X,
        nu_sigma_f_factor=rec['roots'][0]['factor_double'], **R2_FACES)
    t = rec['propagating']
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for g in range(2):
        assert _rel(r['phi_x'][g], _cplx(t['phi'][g])) <= 1e-8, g
        assert _rel(r['phi'][g], _cplx(t['cells'][g])) <= 1e-8, g
        _p3a_worst_1 = max(_p3a_worst_1, float(_rel(r['phi_x'][g], _cplx(t['phi'][g]))))
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][g], _cplx(t['cells'][g]))))
    for i in range(2):
        assert abs(r['C'][i]/complex(*t['C'][i])-1) <= 1e-8, i
        _p3a_worst_3 = max(_p3a_worst_3, float(abs(r['C'][i]/complex(*t['C'][i])-1)))
    assert 0 < r['error_estimate'] <= 1e-6
    record_property('margin:test_r2_propagating_mixed_forcing:1', float(_p3a_worst_1))
    record_property('limit:test_r2_propagating_mixed_forcing:1', float(1e-8))
    record_property('margin:test_r2_propagating_mixed_forcing:2', float(_p3a_worst_2))
    record_property('limit:test_r2_propagating_mixed_forcing:2', float(1e-8))
    record_property('margin:test_r2_propagating_mixed_forcing:3', float(_p3a_worst_3))
    record_property('limit:test_r2_propagating_mixed_forcing:3', float(1e-8))
    record_property('margin:test_r2_propagating_mixed_forcing:4', float(r['error_estimate']))
    record_property('limit:test_r2_propagating_mixed_forcing:4', float(1e-6))


def test_r2_open_inlet(record_property):
    """R2 with an open inlet: the factor (beta_h kept in the prompt term,
    every family's C = 0) within 1e-12 and a group-1 point source at 0.5
    rad/s within 1e-8 (measured 2.6e-14, 3.6e-12; UM6, IM12 on two
    families)."""
    s, _ = _r2_crit(None)
    rec = TRUTH['r2']['open']
    assert abs(s/float(rec['factor'])-1) <= 1e-12
    record_property('margin:test_r2_open_inlet:1',
                    float(abs(s/float(rec['factor'])-1)))
    record_property('limit:test_r2_open_inlet:1', float(1e-12))
    r = uinf.point_source_response(_r2_med(rec['nsf_double']), R2_PRE, R2_L, None, R2_X,
                                   R2_X0, 0.5, group=1, **R2_FACES)
    t = rec['point_1/0.5']
    _p3a_worst_2 = 0.0
    for h in range(2):
        assert _rel(r['phi'][h], _cplx(t['phi'][h])) <= 1e-8
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(r['phi'][h], _cplx(t['phi'][h]))))
    record_property('margin:test_r2_open_inlet:2', float(_p3a_worst_2))
    record_property('limit:test_r2_open_inlet:2', float(1e-8))
    assert np.array_equal(r['C'], np.zeros((2, 25)))


# ==========================================================================
# U4: the limit of the finite-u (P4b) path, msrnoise-internal bands
# ==========================================================================

U4_G = ((1e-3, 1e5, 1e-4), (1e-2, 1e5, 1e-4), (1.0, 1e6, 1e-5),
        (1e2, 1e7, 1e-6), (1e3, 1e7, 1e-6), (1e4, 1e7, 1e-6))


def _richardson_point(name: str, nsf: float, w: float, uR: float, g: int):
    H, xs = _H(name), _pts(name)
    X = [flowing.point_source_response(_med(name, nsf) | {'u': u}, _pre(name), H, LOOP/u, 1.0,
                                       xs, H/2, w, group=g, **ZF) for u in (uR, 2*uR)]
    return 2*X[1]['phi']-X[0]['phi']


@pytest.mark.parametrize('name', SYSTEMS)
def test_u4_green_richardson_within_bands(name, record_property):
    """G by Richardson R = 2 X(2 u_R) - X(u_R) of flowing.point_source_response
    (nu_sigma_f fixed at the uinf critical value, loop_time_s = 400/u)
    against uinf: u_R = 1e5 at 1e-3, 1e-2 rad/s (band 1e-4; measured <=
    6.9e-6, fast at 1e-3), u_R = 1e6 at 1 rad/s (band 1e-5; <= 3.7e-8),
    u_R = 1e7 at 1e2..1e4 rad/s (band 1e-6; <= 3.9e-9); per response group,
    worst over both source groups. Beyond a band is a stop for the owner
    (OQ-P4c-6)."""
    _, nsf = _crit(name)
    H, xs = _H(name), _pts(name)
    _p3a_worst_1 = 0.0
    for w, uR, band in U4_G:
        for g in (0, 1):
            ref = uinf.point_source_response(_med(name, nsf), _pre(name), H, LOOP, xs, H/2, w,
                                             group=g, **ZF)['phi']
            R = _richardson_point(name, nsf, w, uR, g)
            for h in range(2):
                assert _rel(R[h], ref[h]) <= band, (w, g, h)
                _p3a_worst_1 = max(_p3a_worst_1, float(_rel(R[h], ref[h])/band))
    record_property('margin:test_u4_green_richardson_within_bands:1',
                    float(_p3a_worst_1))
    record_property('limit:test_u4_green_richardson_within_bands:1', float(1.0))


def _u4_propagating(name: str, omegas) -> tuple[float, dict]:
    """Worst U4 propagation error of Richardson at u_R = 2e5 (static
    reference per u for sigma_a and root_bracket)."""
    _, nsf = _crit(name)
    H, xs = _H(name), _pts(name)
    m = slab_1d(H, 60)
    med = _med(name, nsf)
    statics = {}
    for u in (2e5, 4e5):
        statics[u] = flowing.static_reference_cell_averages(
            med | {'u': u}, _pre(name), H, LOOP/u, 1.0, m, steady='multiple_shooting', **ZF)
    worst = 0.
    for w in omegas:
        k = w/UP[name]
        ref = uinf.propagating_reference_cell_averages(
            med, _pre(name), m, w, LOOP, {'sigma_a': [0.0, 1.0]}, k=k, x=xs, **ZF)['phi_x']
        X = [flowing.propagating_reference_cell_averages(
            med | {'u': u}, _pre(name), m, w, LOOP/u, 1.0, {'sigma_a': [0.0, 1.0]}, k=k,
            x=xs, sigma_a=statics[u]['sigma_a'], root_bracket=statics[u]['root_bracket'],
            steady='multiple_shooting', **ZF)['phi_x'] for u in (2e5, 4e5)]
        R = 2*X[1]-X[0]
        worst = max(worst, max(_rel(R[g], ref[g]) for g in range(2)))
    return worst, statics


def test_u4_propagating_richardson_thorium(record_property):
    """Propagation by Richardson at u_R = 2e5 (P4b path,
    steady='multiple_shooting', nu_sigma_f the uinf critical value, sigma_a
    and root_bracket from the P4b static reference at each u) against
    uinf, thorium at 1 and 50 rad/s: band 1e-5 (measured <= 2.4e-7 over
    all systems and the six frequencies; all with MSRNOISE_P4CU_FULL=1).
    The P4b static sigma_a at the uinf critical nu_sigma_f is also critical
    at the medium's sigma_a within 1e-9 (the root agreement of U4's first
    bullet, measured on the sigma_a factor: 1.2e-12 at 2e5, 4.7e-12 at
    4e5)."""
    worst, statics = _u4_propagating('thorium', (1.0, 50.0))
    assert worst <= 1e-5
    record_property('margin:test_u4_propagating_richardson_thorium:1', float(worst))
    record_property('limit:test_u4_propagating_richardson_thorium:1', float(1e-5))
    sa = ms2g.doubles('thorium')
    _p3a_worst_2 = 0.0
    for u, st in statics.items():
        f = np.asarray(st['sigma_a'])/np.array([sa['sa1'], sa['sa2']])
        assert np.all(np.abs(f-1) <= 1e-9), (u, f)
        _p3a_worst_2 = max(_p3a_worst_2, float(np.abs(f-1).max()))
    record_property('margin:test_u4_propagating_richardson_thorium:2',
                    float(_p3a_worst_2))
    record_property('limit:test_u4_propagating_richardson_thorium:2', float(1e-9))


@full_only
@pytest.mark.parametrize('name', SYSTEMS)
def test_u4_full_critical_and_propagating(name, record_property):
    """MSRNOISE_P4CU_FULL=1: flowing.critical_nu_sigma_f at u = 2e5
    (steady='multiple_shooting', loop_time_s = 400/u) within 1e-10 of
    uinf.critical_nu_sigma_f (measured 2.2e-12, 7.2e-12, 1.4e-11), and the
    propagation at every PROP_OMEGAS within 1e-5 (<= 2.4e-7)."""
    u = 2e5
    _, nsf = flowing.critical_nu_sigma_f(_med(name, BASE[name]) | {'u': u}, _pre(name),
                                         _H(name), LOOP/u, 1.0, steady='multiple_shooting',
                                         **ZF)
    ref = _crit(name)[1]
    assert abs(nsf[1]/ref-1) <= 1e-10
    record_property('margin:test_u4_full_critical_and_propagating:1',
                    float(abs(nsf[1]/ref-1)))
    record_property('limit:test_u4_full_critical_and_propagating:1', float(1e-10))
    worst, _ = _u4_propagating(name, PROP_OMEGAS)
    assert worst <= 1e-5
    record_property('margin:test_u4_full_critical_and_propagating:2', float(worst))
    record_property('limit:test_u4_full_critical_and_propagating:2', float(1e-5))


# ==========================================================================
# U5: the fundamental
# ==========================================================================

@pytest.mark.parametrize('name', SYSTEMS)
def test_u5_fundamental_is_the_smallest_positive_root(name, record_property):
    """The returned factor is the truth's smallest det root on [0.25, 4],
    whose state is positive; the truth's next root above it (thorium
    0.50325, BWR 0.91548, fast 0.60208: antisymmetric, lobes -+1) is
    refused when supplied: its state is not positive (the det does change
    sign there, so the refusal is not the criticality window)."""
    roots = TRUTH['s021'][name]['roots']
    s, _ = _crit(name)
    assert abs(s/float(roots[0]['factor'])-1) <= 1e-12 and roots[0]['positive']
    record_property('margin:test_u5_fundamental_is_the_smallest_positive_root:1',
                    float(abs(s/float(roots[0]['factor'])-1)))
    record_property('limit:test_u5_fundamental_is_the_smallest_positive_root:1',
                    float(1e-12))
    nxt = roots[1]['factor_double']
    assert not roots[1]['positive']
    with pytest.raises(ValueError, match=r'^uinf\.static_reference_cell_averages: .*'
                                         r'(not positive|undetermined)'):
        uinf.static_reference_cell_averages(_med(name, BASE[name]), _pre(name), _H(name), LOOP,
                                            slab_1d(_H(name), 60), nu_sigma_f_factor=nxt, **ZF)


@pytest.mark.parametrize('name', SYSTEMS)
def test_u5_supplied_factor_window(name, record_property):
    """A supplied factor s (1 + 1e-4) is refused (no det sign change across
    (1 -+ 1e-5)), s (1 + 1e-7) and s (1 - 1e-7) are accepted, s the
    truth's root as a double (not 1: the window is about s)."""
    s = TRUTH['s021'][name]['roots'][0]['factor_double']
    H = _H(name)
    kw = dict(**ZF)
    for bad in (s*(1+1e-4), s*(1-1e-4)):
        with pytest.raises(ValueError, match=r'^uinf\.static_reference_cell_averages: '
                                             r'nu_sigma_f_factor = .* is not critical'):
            uinf.static_reference_cell_averages(_med(name, BASE[name]), _pre(name), H, LOOP,
                                                slab_1d(H, 60), nu_sigma_f_factor=bad, **kw)
    _p3a_worst_1 = 0.0
    for good in (s*(1+1e-7), s*(1-1e-7)):
        st = uinf.static_reference_cell_averages(_med(name, BASE[name]), _pre(name), H, LOOP,
                                                 slab_1d(H, 60), nu_sigma_f_factor=good, **kw)
        assert st['nu_sigma_f_factor'] == good
        assert _rel(st['phi0'][1], TRUTH['s021'][name]['static']['cells'][1]) <= 1e-5
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(_rel(st['phi0'][1],
                                      TRUTH['s021'][name]['static']['cells'][1])))
    record_property('margin:test_u5_supplied_factor_window:1', float(_p3a_worst_1))
    record_property('limit:test_u5_supplied_factor_window:1', float(1e-5))


def test_u5_supplied_factor_window_propagating():
    """The same window on the propagating reference (thorium)."""
    s = TRUTH['s021']['thorium']['roots'][0]['factor_double']
    m = slab_1d(300.0, 60)
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: '
                                         r'nu_sigma_f_factor = .* is not critical'):
        uinf.propagating_reference_cell_averages(
            _med('thorium', 0.01), _pre('thorium'), m, 1.0, LOOP, {'sigma_a': [0., 1.]},
            k=1/150, nu_sigma_f_factor=s*(1+1e-4), **ZF)
    r = uinf.propagating_reference_cell_averages(
        _med('thorium', 0.01), _pre('thorium'), m, 1.0, LOOP, {'sigma_a': [0., 1.]},
        k=1/150, nu_sigma_f_factor=s*(1+1e-7), **ZF)
    assert r['nu_sigma_f_factor'] == s*(1+1e-7)


def test_u5_energy_mode_refused_in_every_group(record_property):
    """E2 (reflecting, 50 cm, loop 50 cm; one family born thermal, beta only
    from thermal fission): its flat energy mode at the factor 12 has phi_1 =
    -2 phi_2 > 0, so its largest |phi| is the fast flux and a fast-only
    positivity test passes it (UM10). Supplied, it is refused as not
    positive; the scan returns the fundamental 0.8333 (the truth's first
    root)."""
    rec = TRUTH['e2']
    er = [r for r in rec['roots'] if abs(r['factor_double']-12) < 1e-3][0]
    (lo0, hi0), (lo1, hi1) = er['lobes']
    assert lo0 > 0.99 and -0.51 < lo1 <= hi1 < -0.49 and rec['energy_sign_change_1e-5']
    record_property('margin:test_u5_energy_mode_refused_in_every_group:1', float(lo0))
    record_property('limit:test_u5_energy_mode_refused_in_every_group:1', float(0.99))
    record_property('margin:test_u5_energy_mode_refused_in_every_group:2', float(lo1))
    record_property('limit:test_u5_energy_mode_refused_in_every_group:2', float(-0.51))
    record_property('margin:test_u5_energy_mode_refused_in_every_group:3', float(hi1))
    record_property('limit:test_u5_energy_mode_refused_in_every_group:3', float(-0.49))
    with pytest.raises(ValueError, match=r'^uinf\.static_reference_cell_averages: .*'
                                         r'supplied nu_sigma_f_factor is not positive'):
        uinf.static_reference_cell_averages(E2, E2_PRE, 50.0, 50.0, slab_1d(50.0, 10),
                                            nu_sigma_f_factor=rec['energy_root_double'],
                                            **E2_REFL)
    s, _ = uinf.critical_nu_sigma_f(E2, E2_PRE, 50.0, 50.0, **E2_REFL)
    assert abs(s/float(rec['roots'][0]['factor'])-1) <= 1e-12
    record_property('margin:test_u5_energy_mode_refused_in_every_group:4',
                    float(abs(s/float(rec['roots'][0]['factor'])-1)))
    record_property('limit:test_u5_energy_mode_refused_in_every_group:4', float(1e-12))


def test_u5_walk_skips_non_positive_roots(record_property):
    """Thorium with nu_sigma_f = F/0.24: its fundamental (factor 0.24) lies
    below the grid's 0.25, and the first root the upward walk meets (0.2733,
    the truth's antisymmetric second root) has a negative lobe. The walk
    skips it and every higher mode above, and raises naming them (UM11
    returns 0.2733)."""
    rec = TRUTH['s021']['thorium']
    F = float(rec['F'])
    base = F/0.24
    r1 = float(rec['roots'][1]['factor'])*BASE['thorium']/base
    assert 0.25 < r1 < 0.3
    record_property('margin:test_u5_walk_skips_non_positive_roots:1', float(r1))
    record_property('limit:test_u5_walk_skips_non_positive_roots:1', float(0.3))
    with pytest.raises(ValueError, match=r'^uinf\.critical_nu_sigma_f: no positive-fundamental '
                                         r'criticality root.*root\(s\) at nu_sigma_f factors '
                                         r'.* not positive in every group') as exc:
        uinf.critical_nu_sigma_f(_med('thorium', base), _pre('thorium'), 300.0, LOOP, **ZF)
    first = float(re.search(r'root\(s\) at nu_sigma_f factors (\S+) \.\.', str(exc.value))[1])
    assert abs(first/r1-1) <= 1e-9            # the skipped root is the truth's second
    record_property('margin:test_u5_walk_skips_non_positive_roots:2',
                    float(abs(first/r1-1)))
    record_property('limit:test_u5_walk_skips_non_positive_roots:2', float(1e-9))


# ==========================================================================
# U6: refusals (ValueError naming the function)
# ==========================================================================

def _th(nsf=None):
    return _med('thorium', BASE['thorium'] if nsf is None else nsf), _pre('thorium')


def _prop(**kw):
    med, pre = _th()
    args = dict(medium=med, precursors=pre, mesh=slab_1d(300.0, 30), omega=1.0,
                loop_length=LOOP, forcing={'sigma_a': [0.0, 1.0]}, k=1/150, **ZF)
    args.update(kw)
    return uinf.propagating_reference_cell_averages(**args)


def _ps(**kw):
    med, pre = _th(_crit('thorium')[1])
    args = dict(medium=med, precursors=pre, length=300.0, loop_length=LOOP,
                x=[10.0, 150.0], x0=150.0, omega=1.0, group=1, **ZF)
    args.update(kw)
    return uinf.point_source_response(**args)


@pytest.mark.parametrize('forcing', ({'sigma_a': [0.0, 1.0], 'u': 1.0}, {'u': 1.0},
                                     {'u': [0.0, 1.0], 'nu_sigma_f': 1e-4}))
def test_u6_velocity_forcing_refused(forcing):
    """A forcing key 'u' raises whatever comes with it (UM12 drops it)."""
    with pytest.raises(ValueError, match=r"^uinf\.propagating_reference_cell_averages: forcing "
                                         r"key 'u'"):
        _prop(forcing=forcing)


@pytest.mark.parametrize('k', (None, float('inf'), float('-inf'), float('nan')))
def test_u6_k_required_and_finite(k):
    """k None (UM13 would take omega/medium['u']) or not finite raises."""
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: k '):
        _prop(k=k)


@pytest.mark.parametrize('omega', (0.0, -0.0, float('inf'), float('nan')))
def test_u6_propagating_omega(omega):
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: omega '
                                         r'must be finite and nonzero'):
        _prop(omega=omega)


@pytest.mark.parametrize('omega', (float('inf'), float('nan')))
def test_u6_point_source_omega(omega):
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: omega '):
        _ps(omega=omega)


@pytest.mark.parametrize('loop', (-1.0, -1e-300, float('inf'), float('nan'), True, 1j))
def test_u6_loop_length(loop):
    """loop_length negative, not finite, a bool or complex: every entry
    point refuses, naming itself."""
    med, pre = _th()
    m = slab_1d(300.0, 30)
    calls = {
        'critical_nu_sigma_f': lambda: uinf.critical_nu_sigma_f(med, pre, 300.0, loop, **ZF),
        'static_reference_cell_averages': lambda: uinf.static_reference_cell_averages(
            med, pre, 300.0, loop, m, **ZF),
        'point_source_response': lambda: _ps(loop_length=loop),
        'green_function': lambda: uinf.green_function(med, pre, 300.0, loop, [1.0], 150.0, 1.0,
                                                      form='D', group=0, **ZF),
        'propagating_reference_cell_averages': lambda: _prop(loop_length=loop),
    }
    for fname, call in calls.items():
        with pytest.raises(ValueError, match=rf'^uinf\.{fname}: loop_length'):
            call()


@pytest.mark.parametrize('face', ('vacuum', 'robin', 'periodic'))
def test_u6_faces(face):
    """Faces other than reflecting / zero_flux, on either side, refuse."""
    med, pre = _th()
    m = slab_1d(300.0, 30)
    for side in ('left', 'right'):
        faces = dict(ZF, **{side: face})
        calls = {
            'critical_nu_sigma_f': lambda: uinf.critical_nu_sigma_f(med, pre, 300.0, LOOP,
                                                                    **faces),
            'static_reference_cell_averages': lambda: uinf.static_reference_cell_averages(
                med, pre, 300.0, LOOP, m, **faces),
            'point_source_response': lambda: _ps(**faces),
            'green_function': lambda: uinf.green_function(med, pre, 300.0, LOOP, [1.0], 150.0,
                                                          1.0, form='D', group=0, **faces),
            'propagating_reference_cell_averages': lambda: _prop(**faces),
        }
        for fname, call in calls.items():
            with pytest.raises(ValueError, match=rf'^uinf\.{fname}: {side} boundary'):
                call()


def test_u6_precursor_row_source_refused():
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: precursor-row '
                                         r'sources \(family=\)'):
        _ps(family=0)
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: precursor-row'):
        _ps(family=0, group=None)


@pytest.mark.parametrize('x0', (0.0, 300.0, -1.0, 301.0, float('nan'), float('inf')))
def test_u6_x0_outside(x0):
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: x0 = .* must lie '
                                         r'inside the slab'):
        _ps(x0=x0)
    med, pre = _th(_crit('thorium')[1])
    with pytest.raises(ValueError, match=r'^uinf\.green_function: x0 '):
        uinf.green_function(med, pre, 300.0, LOOP, [1.0], x0, 1.0, form='D', group=0, **ZF)


def test_u6_points_outside_and_mesh_length():
    """Points outside [0, L], and a mesh whose length is not the slab's."""
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: x must be finite '
                                         r'points'):
        _ps(x=[10.0, 300.5])
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: x must'):
        _prop(x=[-0.5])
    med, pre = _th()
    with pytest.raises(ValueError, match=r'^uinf\.static_reference_cell_averages: mesh length'):
        uinf.static_reference_cell_averages(med, pre, 300.0, LOOP, slab_1d(299.0, 30), **ZF)


def test_u6_no_root_in_the_grid():
    """A medium 30 times subcritical: no det sign change on [0.25, 4]."""
    med, pre = _th(BASE['thorium']/30)
    with pytest.raises(ValueError, match=r'^uinf\.critical_nu_sigma_f: no positive-fundamental '
                                         r'criticality root .* no sign change of the det'):
        uinf.critical_nu_sigma_f(med, pre, 300.0, LOOP, **ZF)


def _tol_double() -> float:
    """A discrepancy d with _NULL_EST_FACTOR * d == _NULL_TOL exactly (and
    the next double above d giving an estimate above _NULL_TOL)."""
    d = flowing._NULL_TOL/flowing._NULL_EST_FACTOR
    for _ in range(8):
        e = flowing._NULL_EST_FACTOR*d
        if e == flowing._NULL_TOL:
            assert flowing._NULL_EST_FACTOR*np.nextafter(d, 1.0) > flowing._NULL_TOL
            return float(d)
        d = np.nextafter(d, 0.0 if e > flowing._NULL_TOL else 1.0)
    raise AssertionError('no exact double')


def test_u6_steady_estimate_above_null_tol(monkeypatch, record_property):
    """The steady estimate (1.25 x the per-group shape discrepancy): above
    _NULL_TOL the scan's root is refused as undetermined and so is a
    supplied factor; exactly at it, accepted (the reported estimate is
    _NULL_TOL)."""
    med, pre = _th()
    s = TRUTH['s021']['thorium']['roots'][0]['factor_double']
    m = slab_1d(300.0, 30)
    d = _tol_double()
    monkeypatch.setattr(uinf, '_shape_discrepancy', lambda a, b: np.nextafter(d, 1.0))
    with pytest.raises(ValueError, match=r'^uinf\.critical_nu_sigma_f: no positive-fundamental '
                                         r'criticality root: the root at .* numerically '
                                         r'undetermined'):
        uinf.critical_nu_sigma_f(med, pre, 300.0, LOOP, **ZF)
    with pytest.raises(ValueError, match=r'^uinf\.static_reference_cell_averages: the u = '
                                         r'infinity steady state is numerically undetermined'):
        uinf.static_reference_cell_averages(med, pre, 300.0, LOOP, m, nu_sigma_f_factor=s, **ZF)
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: the u = '
                                         r'infinity steady state is numerically undetermined'):
        _prop(nu_sigma_f_factor=s)
    monkeypatch.setattr(uinf, '_shape_discrepancy', lambda a, b: d)
    st = uinf.static_reference_cell_averages(med, pre, 300.0, LOOP, m, nu_sigma_f_factor=s,
                                             **ZF)
    assert st['error_estimate'] == flowing._NULL_TOL
    record_property('margin:test_u6_steady_estimate_above_null_tol:1',
                    float(st['error_estimate']))
    record_property('limit:test_u6_steady_estimate_above_null_tol:1',
                    float(flowing._NULL_TOL))


def test_u6_dynamic_estimate_above_null_tol(monkeypatch, record_property):
    """The point-source and propagating estimates (1.25 x the per-component
    discrepancy): above _NULL_TOL refused, exactly at it accepted (IM17
    disables the refusal)."""
    d = _tol_double()
    s = TRUTH['s021']['thorium']['roots'][0]['factor_double']
    monkeypatch.setattr(uinf, '_component_discrepancy', lambda a, b: np.nextafter(d, 1.0))
    with pytest.raises(ValueError, match=r'^uinf\.point_source_response: the point-source '
                                         r'response at omega = 1 rad/s is numerically '
                                         r'undetermined'):
        _ps()
    with pytest.raises(ValueError, match=r'^uinf\.green_function: the point-source response'):
        med, pre = _th(_crit('thorium')[1])
        uinf.green_function(med, pre, 300.0, LOOP, [1.0], 150.0, 1.0, form='D', group=0, **ZF)
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: the '
                                         r'propagating-forcing response at omega = 1 rad/s is '
                                         r'numerically undetermined'):
        _prop(nu_sigma_f_factor=s)
    monkeypatch.setattr(uinf, '_component_discrepancy', lambda a, b: d)
    assert _ps()['error_estimate'] == flowing._NULL_TOL
    record_property('margin:test_u6_dynamic_estimate_above_null_tol:1',
                    float(_ps()['error_estimate']))
    record_property('limit:test_u6_dynamic_estimate_above_null_tol:1',
                    float(flowing._NULL_TOL))
    assert _prop(nu_sigma_f_factor=s)['error_estimate'] == flowing._NULL_TOL
    record_property('margin:test_u6_dynamic_estimate_above_null_tol:2',
                    float(_prop(nu_sigma_f_factor=s)['error_estimate']))
    record_property('limit:test_u6_dynamic_estimate_above_null_tol:2',
                    float(flowing._NULL_TOL))


def test_u6_green_form_and_group():
    """green_function's form has no default and is validated; group must be
    a neutron group index."""
    med, pre = _th(_crit('thorium')[1])
    with pytest.raises(ValueError, match=r"^uinf\.green_function: form must be one of"):
        uinf.green_function(med, pre, 300.0, LOOP, [1.0], 150.0, 1.0, form='grad', group=0,
                            **ZF)
    with pytest.raises(TypeError):
        uinf.green_function(med, pre, 300.0, LOOP, [1.0], 150.0, 1.0, group=0, **ZF)
    for g in (2, -1, True):
        with pytest.raises(ValueError, match=r'^uinf\.point_source_response: group must be'):
            _ps(group=g)


def test_u6_no_fission_and_forcing_inputs():
    """nu_sigma_f = 0 everywhere (no fundamental), unknown and all-zero
    forcing amplitudes, a forcing of the wrong group count."""
    med, pre = _th(0.0)
    with pytest.raises(ValueError, match=r'^uinf\.critical_nu_sigma_f: nu_sigma_f is zero'):
        uinf.critical_nu_sigma_f(med, pre, 300.0, LOOP, **ZF)
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: unknown '
                                         r'forcing key'):
        _prop(forcing={'D': [0.0, 1.0]})
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: forcing: '
                                         r'every amplitude is zero'):
        _prop(forcing={'sigma_a': [0.0, 0.0]})
    with pytest.raises(ValueError, match=r'^uinf\.propagating_reference_cell_averages: forcing '
                                         r'sigma_a: a scalar or one value per group'):
        _prop(forcing={'sigma_a': [0.0, 1.0, 2.0]})


# ==========================================================================
# U7: open inlet = the prompt-only medium
# ==========================================================================

def _prompt_only(nsf, beta) -> list:
    """nu_sigma_f'_h = (1 - beta_h) nu_sigma_f_h with (1 - beta_h) rounded
    first (the card's construction; nsf - beta*nsf differs by an ulp,
    which the near-prompt-critical response amplifies to ~2.5e-12)."""
    return [(1.0-b)*n for n, b in zip(nsf, beta)]


def test_u7_open_inlet_equals_prompt_only_s021_thorium(record_property):
    """loop_length None equals precursors = [] on (1 - beta_h) nu_sigma_f_h
    within 1e-13: the critical factor (measured 0, bit for bit) and G at
    1 rad/s for a source in each group (measured 0)."""
    med, pre = _th()
    beta = pre[0]['beta']
    s_o, nsf_o = uinf.critical_nu_sigma_f(med, pre, 300.0, None, **ZF)
    po = dict(med, nu_sigma_f=_prompt_only(med['nu_sigma_f'], beta))
    s_p, _ = uinf.critical_nu_sigma_f(po, [], 300.0, None, **ZF)
    assert abs(s_o/s_p-1) <= 1e-13
    record_property('margin:test_u7_open_inlet_equals_prompt_only_s021_thorium:1',
                    float(abs(s_o/s_p-1)))
    record_property('limit:test_u7_open_inlet_equals_prompt_only_s021_thorium:1',
                    float(1e-13))
    s_c, _ = uinf.critical_nu_sigma_f(po, [], 300.0, 123.0, **ZF)     # no families: no circuit
    assert s_c == s_p
    xs = _pts('thorium')
    _p3a_worst_2 = 0.0
    for g in (0, 1):
        a = uinf.green_function(dict(med, nu_sigma_f=list(nsf_o)), pre, 300.0, None, xs, 150.0,
                                1.0, form='D', group=g, **ZF)['phi']
        b = uinf.green_function(dict(med, nu_sigma_f=_prompt_only(nsf_o, beta)), [], 300.0,
                                None, xs, 150.0, 1.0, form='D', group=g, **ZF)['phi']
        assert _rel(a, b) <= 1e-13, g
        _p3a_worst_2 = max(_p3a_worst_2, float(_rel(a, b)))
    record_property('margin:test_u7_open_inlet_equals_prompt_only_s021_thorium:2',
                    float(_p3a_worst_2))
    record_property('limit:test_u7_open_inlet_equals_prompt_only_s021_thorium:2',
                    float(1e-13))


def test_u7_open_inlet_equals_prompt_only_lecture(record_property):
    """The same on the U2 slab (one group)."""
    so = uinf.critical_nu_sigma_f(_lec(0.01), LEC_PRE, LEC['H'], None, **ZF)
    sp = uinf.critical_nu_sigma_f(_lec((1.0-LEC['beta'])*0.01), [], LEC['H'], None, **ZF)
    assert abs(so/(sp/(1.0-LEC['beta']))-1) <= 1e-13
    record_property('margin:test_u7_open_inlet_equals_prompt_only_lecture:1',
                    float(abs(so/(sp/(1.0-LEC['beta']))-1)))
    record_property('limit:test_u7_open_inlet_equals_prompt_only_lecture:1',
                    float(1e-13))
    v = _lec_v(so)
    a = uinf.green_function(_lec(so, v), LEC_PRE, LEC['H'], None, X31_LEC, 150.0, 1.0,
                            form='D', group=0, **ZF)['phi']
    b = uinf.green_function(_lec((1.0-LEC['beta'])*so, v), [], LEC['H'], None, X31_LEC, 150.0,
                            1.0, form='D', group=0, **ZF)['phi']
    assert _rel(a, b) <= 1e-13
    record_property('margin:test_u7_open_inlet_equals_prompt_only_lecture:2',
                    float(_rel(a, b)))
    record_property('limit:test_u7_open_inlet_equals_prompt_only_lecture:2',
                    float(1e-13))


# ==========================================================================
# U8: cost
# ==========================================================================

@uinf_cost_only
def test_u8_cost():
    """One S021 critical_nu_sigma_f within 60 s and one point source within
    0.5 s (wall clock at the suite's thread setting; measured on owl 0.13-
    0.28 s and 0.03 s at one thread)."""
    med, pre = _th()
    t = time.perf_counter()
    uinf.critical_nu_sigma_f(_med('fast', 1.0), _pre('fast'), 300.0, LOOP, **ZF)
    assert time.perf_counter()-t <= 60.0
    nsf = TRUTH['s021']['fast']['F_double']
    t = time.perf_counter()
    uinf.point_source_response(_med('fast', nsf), _pre('fast'), 300.0, LOOP, _pts('fast'), 150.0,
                               1e-3, group=0, **ZF)
    assert time.perf_counter()-t <= 0.5


# ==========================================================================
# the test author's own mutants and API details
# ==========================================================================

def test_strength_and_linearity(record_property):
    """strength scales the response linearly (complex strength included)."""
    a = _ps()
    b = _ps(strength=2.0-0.5j)
    assert _rel(b['phi'], (2.0-0.5j)*a['phi']) <= 1e-14
    record_property('margin:test_strength_and_linearity:1',
                    float(_rel(b['phi'], (2.0-0.5j)*a['phi'])))
    record_property('limit:test_strength_and_linearity:1', float(1e-14))
    assert _rel(b['C'], (2.0-0.5j)*a['C']) <= 1e-14
    record_property('margin:test_strength_and_linearity:2',
                    float(_rel(b['C'], (2.0-0.5j)*a['C'])))
    record_property('limit:test_strength_and_linearity:2', float(1e-14))


def test_scalar_forcing_is_every_group():
    """A scalar forcing amplitude applies to every group: {'sigma_a': 1e-3}
    equals {'sigma_a': [1e-3, 1e-3]}."""
    s = TRUTH['s021']['thorium']['roots'][0]['factor_double']
    a = _prop(forcing={'sigma_a': 1e-3}, nu_sigma_f_factor=s)
    b = _prop(forcing={'sigma_a': [1e-3, 1e-3]}, nu_sigma_f_factor=s)
    assert np.array_equal(a['phi'], b['phi']) and np.array_equal(a['C'], b['C'])


def test_one_group_shapes_and_family_beta_zero(record_property):
    """One group: 1-D phi, J, phi_x; a family with beta = 0 everywhere keeps
    C = 0 exactly and changes nothing."""
    pre2 = LEC_PRE+[{'beta': 0.0, 'lambda': 2.0}]
    a = uinf.critical_nu_sigma_f(_lec(0.01), LEC_PRE, LEC['H'], LEC['L'], **ZF)
    b = uinf.critical_nu_sigma_f(_lec(0.01), pre2, LEC['H'], LEC['L'], **ZF)
    assert a == b
    st = uinf.static_reference_cell_averages(_lec(0.01), pre2, LEC['H'], LEC['L'],
                                             slab_1d(LEC['H'], 30), x=[150.0], **ZF)
    assert st['C0'].shape == (2,) and st['C0'][1] == 0.0 and st['C0'][0] > 0
    record_property('margin:test_one_group_shapes_and_family_beta_zero:1',
                    float(abs(st['C0'][1])))
    record_property('limit:test_one_group_shapes_and_family_beta_zero:1',
                    float(0.0))
    record_property('margin:test_one_group_shapes_and_family_beta_zero:2',
                    float(st['C0'][0]))
    record_property('limit:test_one_group_shapes_and_family_beta_zero:2',
                    float(0.0))
    assert st['phi0'].ndim == 1 and st['phi_x'].shape == (1,) and st['J_x'].shape == (1,)
    r = uinf.point_source_response(_lec(a, _lec_v(a)), pre2, LEC['H'], LEC['L'], [10.0, 20.0],
                                   150.0, 1.0, group=0, **ZF)
    assert r['phi'].shape == (2,) and r['C'].shape == (2, 2) and np.all(r['C'][1] == 0)
    record_property('margin:test_one_group_shapes_and_family_beta_zero:3',
                    float(np.max(np.abs(r['C'][1]))))
    record_property('limit:test_one_group_shapes_and_family_beta_zero:3',
                    float(0.0))


@full_only
def test_fixture_regenerates(tmp_path):
    """MSRNOISE_P4CU_FULL=1: the generator, run with a python that has
    mpmath (this one or python3 on PATH), reproduces the fixture."""
    exe = None
    for cand in (sys.executable, shutil.which('python3')):
        if cand and subprocess.run([cand, '-c', 'import mpmath'], capture_output=True,
                                   env={k: v for k, v in os.environ.items()
                                        if not k.startswith('GIT_')}).returncode == 0:
            exe = cand
            break
    if exe is None:
        pytest.skip('no python with mpmath found')
    out = tmp_path/'uinf_references.json'
    gen = Path(__file__).parent/'fixtures'/'make_uinf_references.py'
    subprocess.run([exe, str(gen), str(out)], check=True,
                   env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')})
    new, old = json.loads(out.read_text()), json.loads(FIXTURE.read_text())
    new['meta'].pop('seconds')
    old['meta'].pop('seconds')
    assert new == old
