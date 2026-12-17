"""TASK-20261003-01 P4b: the opt-in multiple-shooting steady path
(steady='multiple_shooting', G >= 2) of flowing.critical_sigma_a,
critical_nu_sigma_f, static_reference_cell_averages (with point values x=)
and the steady checks of propagating_reference_cell_averages; the harmonic
reference refuses the keyword. Written by the P4b test author from the
card, Jonsson & Pazsit, ANE 38:1238 (2011) (S021) and the committed
implementation (5e114bb); the references are the test author's own.

References (no msrnoise code):
* tests/fixtures/ms_2g_references.json, from tests/exact_ms_2g.py (mpmath,
  60 digits for states and point sources, 160 for determinant scans; the
  S021 eigen-modes with explicit eigenvectors, the single-shooting
  transfer-matrix determinant for criticality roots, anchored modes for
  states; the u = infinity closed form of S021 Eqs. (12)-(18) re-derived;
  generator tests/fixtures/make_ms_2g_references.py) and, for the shipped
  2-G medium of B2, the 60-digit decimal transfer matrix of
  tests/exact_flowing.py (TASK-20261004-01 test author);
* tests/propagating_exact.py (double-precision eigen-modes; extended here
  to the S021 media with a well-conditioned anchored-mode criticality
  root, critical_anchored) for the propagating perturbation (B5);
* closed forms: the bare-slab critical nu_sigma_f without precursors,
  (D1 B^2 + Sigma_1)(D2 B^2 + Sigma_2)/Sigma_R, and the flat (infinite
  medium) energy-mode construction of tests/test_review_g1_fixes.py.

Gates, as the owner decided them (card execution record 2026-10-09; the
original wordings are kept there as history):
* B1 default unchanged: the default path's outputs bitwise equal to the
  phase base 431bc91 (subprocess on a git archive; skips without git or
  the commit);
* B2 "root-aware + decimal": the new root against the default path's
  root-aware root (its multiple-shooting bracket) <= 1e-11 and against the
  decimal truth <= 1e-11; states per group <= 1e-8 (101 points);
* B3: S021 thorium, BWR, fast at u in {0.1, 1, 50} cm/s against the
  decimal truths: critical nu_sigma_f <= 1e-10, flux and precursor shapes
  per group <= 1e-8 (cell averages and point values at unit production);
  u = infinity by Richardson R = 2 X(2u) - X(u) inside the reach limit
  (ladder below) against the closed form: root <= 1e-9, shapes <= 1e-8;
* B4: the returned root is the largest det root with a positive state
  (truth), the next root below has a negative lobe (truth) and is refused
  when supplied; the energy-mode construction is refused or ranked;
* B5 "shared root + truth": both paths at the shared root-aware root are
  bitwise equal; the new path against the eigen-mode truth <= 1e-9
  (shipped medium) and <= 1e-8, estimate <= 1e-6 (S021, u = 50);
* B6: point sources at the multiple-shooting root against the decimal
  truth per component (31 points) <= 1e-8, <= 1e-7 at 1e-3 rad/s;
* B7 "split gate": FV order >= 0.9 with the precursor family, >= 1.8
  without it (600/1200/2400 cells, every group, omega in {1, 10, 100});
* the reach (owner 2026-10-09, first "record limit, decide in P4c", then
  "Refuse large u in P4b", card P4b-G): steady precision degrades at large
  u; up to u = 2e7 cm/s the states and roots are resolved (asserted
  against the finite-u truths); beyond the reach the path refuses
  (da710ce): q = eps/min_i loss_i > 1e-9, loss_i = 1 - r exp(-lambda_i
  (loop_time_s + L/u)) every family, before any det, on every entry point
  (G1-G4, G6, G7: the bound against the test author's decimal closed
  form, the refusal set with spies, the acceptance set, the threshold
  edge, the message, the precedence of the earlier checks; before the
  guard the path returned wrong roots there: test_reach_beyond_the_limit_
  refuses, history in its docstring).

The default suite runs the CI-sized variants; MSRNOISE_P4B_FULL=1 adds the
critical_nu_sigma_f outer root on every B3 configuration, the full B7 set,
the live recomputation of the B2 decimal truths, and the regeneration of
the JSON fixture (when mpmath is importable). Mutants (implementer's list
M1-M25 and the test author's T1-T6) and the tests that kill them: the
report of this phase; the white-box tests of the scan rules monkeypatch
flowing._ms_det_sign / flowing._ms_steady_pair (the selection logic of the
specification, on synthetic determinant signs and states).
"""
from __future__ import annotations

import functools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, mesh

import exact_flowing as ef
import exact_ms_2g as ms2g
import propagating_exact as pe

REPO_ROOT = Path(__file__).parents[1]
FIXTURE = Path(__file__).parent/'fixtures'/'ms_2g_references.json'
TRUTH = json.loads(FIXTURE.read_text())
FULL = os.environ.get('MSRNOISE_P4B_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_P4B_FULL=1')

MS = 'multiple_shooting'
ZF = dict(left='zero_flux', right='zero_flux')
SYSTEMS = ms2g.SYSTEMS
_SHIPPED = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
FUEL, PRE = _SHIPPED['medium'], _SHIPPED['precursors']
ONE_G = dict(D=1.3, v=2.2e5, sigma_a=.01, nu_sigma_f=.0102, u=20.)
ONE_G_PRE = [{'beta': .0064, 'lambda': .0784}]


# ==========================================================================
# helpers
# ==========================================================================

def _uk(u: float) -> str:
    return repr(float(u))


def _finite(name: str, u: float) -> dict:
    return TRUTH['systems'][name]['finite'][_uk(u)]


def _H(name: str) -> float:
    return ms2g.doubles(name)['H']


def _rel(a, t) -> float:
    """max|a - t| / max|t| (abs-max denominator, AGENTS.md)."""
    a, t = np.asarray(a), np.asarray(t)
    return float(np.abs(a-t).max()/np.abs(t).max())


def _cplx(pairs) -> np.ndarray:
    return np.array([complex(re, im) for re, im in pairs])


def _factor(st: dict, name: str, u: float, nsf: float) -> float:
    """Common sigma_a factor of a returned critical sigma_a (group 2's)."""
    return float(np.asarray(st['sigma_a'])[1])/ms2g.s021_medium(name, u, nsf)['sigma_a'][1]


def _at_root(name: str, u: float, nsf: float, sigma_a) -> dict:
    """The S021 medium with the returned critical sigma_a (exact doubles)."""
    med = ms2g.s021_medium(name, u, nsf)
    med['sigma_a'] = [float(s) for s in np.real(np.asarray(sigma_a))]
    return med


@functools.lru_cache(maxsize=None)
def _static(name: str, u: float, which: str = 'finite', n_cells: int = 60) -> dict:
    """static_reference_cell_averages on the multiple-shooting path (default
    sigma_a: its own scan) for S021 system `name` at u, nu_sigma_f = the
    double nearest the truth's critical value at u (which='finite') or at
    u = infinity (which='uinf'), with the truth's 31 points as x."""
    rec = TRUTH['systems'][name]['uinf' if which == 'uinf' else 'finite']
    nsf = rec['F_double'] if which == 'uinf' else rec[_uk(u)]['F_double']
    H = _H(name)
    return flowing.static_reference_cell_averages(
        ms2g.s021_medium(name, u, nsf), ms2g.s021_precursors(name), H,
        ms2g.loop_time(name, u), 1.0, mesh.slab_1d(H, n_cells), **ZF, steady=MS,
        x=ms2g.points(name))


def _production(st: dict, nsf, widths) -> complex:
    return sum(float(n)*np.sum(np.asarray(st['phi0'][g])*widths)
               for g, n in enumerate(nsf))


# ==========================================================================
# keyword, refusals and outputs
# ==========================================================================

def test_steady_paths_and_constants():
    assert flowing.STEADY_PATHS == ('single_shooting', 'multiple_shooting')
    assert flowing._NULL_TOL == 1e-3 and flowing._NULL_EST_FACTOR == 1.25
    assert flowing._MS_ROOT_RTOL == 1e-13 and flowing._CRIT_RTOL == 1e-5
    assert TRUTH['meta']['dps'] >= 50 and TRUTH['meta']['hi_dps'] >= 150


_BAD_STEADY = ('ms', 'multiple-shooting', 'Multiple_Shooting', 'multiple_shooting ', '',
               None, 1, True, ('multiple_shooting',))


def _calls(steady, medium=FUEL, pre=PRE, L=60.):
    m = mesh.slab_1d(L, 12)
    return {
        'critical_sigma_a': lambda: flowing.critical_sigma_a(
            medium, pre, L, 8., 1., steady=steady),
        'critical_nu_sigma_f': lambda: flowing.critical_nu_sigma_f(
            medium, pre, L, 8., 1., steady=steady),
        'static': lambda: flowing.static_reference_cell_averages(
            medium, pre, L, 8., 1., m, steady=steady),
        'harmonic': lambda: flowing.harmonic_reference_cell_averages(
            medium, pre, m, 1., 8., 1., 1e-3, steady=steady),
        'propagating': lambda: flowing.propagating_reference_cell_averages(
            medium, pre, m, 1., 8., 1., {'sigma_a': 1e-3}, steady=steady),
    }


@pytest.mark.parametrize('bad', _BAD_STEADY, ids=repr)
def test_invalid_steady_value_refused_everywhere(bad):
    for fn, call in _calls(bad).items():
        with pytest.raises(ValueError, match='steady must be one of'):
            call()


def test_one_group_refused_under_the_keyword():
    """One group keeps its own (default) scan; the keyword names it."""
    calls = _calls(MS, ONE_G, ONE_G_PRE)
    for fn in ('critical_sigma_a', 'critical_nu_sigma_f', 'static', 'propagating'):
        with pytest.raises(ValueError, match=r"multigroup \(G >= 2\).*one group uses the "
                                             r"default steady='single_shooting'"):
            calls[fn]()
    # the default path still serves one group
    sa = flowing.critical_sigma_a(ONE_G, ONE_G_PRE, 60., 8., 1.)
    assert isinstance(sa, float) and sa > 0


@pytest.mark.parametrize('medium, pre', [(FUEL, PRE), (ONE_G, ONE_G_PRE)])
def test_harmonic_reference_refuses_multiple_shooting(medium, pre):
    with pytest.raises(ValueError, match=r"harmonic_reference_cell_averages has no "
                                         r"steady='multiple_shooting' path"):
        _calls(MS, medium, pre)['harmonic']()
    # explicit default accepted
    out = _calls('single_shooting', medium, pre)['harmonic']()
    assert np.all(np.isfinite(np.asarray(out)))


def test_point_values_x_only_on_the_multiple_shooting_path():
    m = mesh.slab_1d(60., 12)
    with pytest.raises(ValueError, match=r"x \(point values of the returned state\) is an "
                                         r"output of steady='multiple_shooting'"):
        flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m, x=[1., 2.])
    for bad in ([-1e-9], [60.000001], [np.nan], [[1., 2.]]):
        with pytest.raises(ValueError, match=r'x must be finite points in \[0, 60\]'):
            flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m, steady=MS,
                                                   x=bad)
    st = flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m, steady=MS)
    assert st['phi_x'] is None and st['J_x'] is None and st['C_x'] is None
    st = flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m, steady=MS, x=7.5)
    assert st['phi_x'].shape == (2, 1) and st['J_x'].shape == (2, 1)
    assert st['C_x'].shape == (1, 1)


def test_root_bracket_needs_a_supplied_sigma_a_on_the_multiple_shooting_path():
    m = mesh.slab_1d(60., 12)
    with pytest.raises(ValueError, match='root_bracket goes with a supplied sigma_a'):
        flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m, steady=MS,
                                               root_bracket=(1., 1.))


def test_explicit_default_keyword_is_the_default_path_bitwise():
    """steady='single_shooting' is the default path (the same doubles)."""
    m = mesh.slab_1d(60., 12)
    a = flowing.critical_sigma_a(FUEL, PRE, 60., 8., 1.)
    b = flowing.critical_sigma_a(FUEL, PRE, 60., 8., 1., steady='single_shooting')
    assert a[0] == b[0] and a[1].tobytes() == b[1].tobytes()
    a = flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m)
    b = flowing.static_reference_cell_averages(FUEL, PRE, 60., 8., 1., m,
                                               steady='single_shooting')
    assert set(a) == set(b) == {'sigma_a', 'phi0', 'C0', 'coefficient', 'root_bracket'}
    for k in ('phi0', 'C0', 'coefficient', 'sigma_a'):
        assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k


# ==========================================================================
# S021 truths: fixture sanity (generator cross-checks)
# ==========================================================================

def test_fixture_cross_checks():
    assert TRUTH['meta']['table'] == ms2g.S021
    for name in SYSTEMS:
        sysr = TRUTH['systems'][name]
        for uk, rec in sysr['finite'].items():
            assert rec['positive'], (name, uk)
            assert rec['mode_residual'] < 1e-50 and rec['null_residual'] < 1e-50, (name, uk)
            assert abs(rec['production']-1.) < 1e-14 and rec['imag'] < 1e-40
            # a criticality value inside the physical window [F0, F0/(1 - beta)]
            t = ms2g.doubles(name)
            B2 = (math.pi/t['H'])**2
            F0 = (t['D1']*B2+t['S1'])*(t['D2']*B2+t['S2'])/t['SR']
            assert F0 < rec['F_double'] < F0/(1-t['beta']), (name, uk)
        # the u = infinity root is the card's (planner's) derived Eq. (19)
        # root, P4.0 (4.4190477483e-3, 8.9648614493e-2, 5.8422182784e-1 /cm)
        ui = sysr['uinf']
        assert ui['eq19_derived_rel'] < 1e-40
        card = {'thorium': 4.4190477483e-3, 'bwr': 8.9648614493e-2, 'fast': 5.8422182784e-1}
        assert abs(ui['F_double']/card[name]-1.) < 2e-11
        assert abs(ui['production']-1.) < 1e-14
        # F(u) increases toward the u = infinity value (delayed neutrons lost)
        Fs = [sysr['finite'][_uk(u)]['F_double'] for u in (0.1, 1., 50., 1e6, 2e6, 1e7, 2e7)]
        assert all(a < b for a, b in zip(Fs, Fs[1:])) and Fs[-1] < ui['F_double']
    th = TRUTH['b2_thorium']
    # the mpmath anchored model and the decimal transfer matrix agree
    assert abs(float(th['f_decimal'])/th['f_double']-1.) < 1e-14
    assert th['decimal_state_dev'] < 1e-14 and th['positive']
    for key, rec in TRUTH['b2_shipped'].items():
        assert rec['positive'], key


def test_propagating_exact_s021_extension_agrees_with_the_decimal_truth():
    """The double-precision anchored-mode criticality (critical_anchored)
    and Slab.steady on the S021 media against the 60-digit truth."""
    for name in SYSTEMS:
        for u in (1., 50.):
            rec = _finite(name, u)
            F = pe.critical_anchored(lambda v: pe.s021_slab(name, u, v), rec['F_double'])
            assert abs(F/rec['F_double']-1.) < 1e-14, (name, u)
            st = pe.s021_slab(name, u, rec['F_double'])
            edges = np.array([k*_H(name)/60 for k in range(61)])
            cells = st.steady_cells(edges)
            for row, key in ((0, 'phi1'), (2, 'phi2'), (4, 'C')):
                assert _rel(cells[row].real, rec['cells'][key]) < 1e-10, (name, u, key)


# ==========================================================================
# B3: S021 against the decimal truths, u in {0.1, 1, 50} cm/s
# ==========================================================================

B3_U = (0.1, 1.0, 50.0)
B3_CASES = [(n, u) for n in SYSTEMS for u in B3_U]


@pytest.mark.parametrize('name, u', B3_CASES)
def test_b3_root_against_decimal_truth(name, u):
    """At nu_sigma_f = the double nearest the truth's critical value the
    critical common sigma_a factor is 1 (to ~2e-16); the multiple-shooting
    scan's root, as the static reference returns it, within 1e-10
    (measured 3.6e-14 at u = 50). The single-shooting default path refuses
    the BWR and the fast system (test_default_path_refuses_the_s021_systems)
    but returns a root for thorium at these speeds, off in f by -6.7e-7,
    +8.9e-8 and +2.0e-7 at u = 0.1, 1 and 50 (owl, SkylakeX; not asserted;
    card P4.0 reported all three systems refused)."""
    rec = _finite(name, u)
    st = _static(name, u)
    assert abs(_factor(st, name, u, rec['F_double'])-1.) <= 1e-10
    # the root bracket of the root the determinacy check solved at
    lo, hi = st['root_bracket']
    assert isinstance(lo, float) and isinstance(hi, float)
    assert 1.-1e-12 < lo <= hi < 1.+1e-12 and hi-lo < 1e-12


def _crit_nsf(name: str, u: float) -> float:
    rec = _finite(name, u)
    med = ms2g.s021_medium(name, u, rec['F_double'])
    s, nsf = flowing.critical_nu_sigma_f(med, ms2g.s021_precursors(name), _H(name),
                                         ms2g.loop_time(name, u), 1.0, **ZF, steady=MS)
    assert abs(nsf[0]) == 0.
    return float(nsf[1])


@pytest.mark.parametrize('name, u', [('thorium', 50.), ('fast', 0.1)])
def test_b3_critical_nu_sigma_f_against_decimal_truth(name, u):
    """critical_nu_sigma_f(..., steady='multiple_shooting') (passed through
    to every critical_sigma_a call) within 1e-10 of the decimal F (CI pair;
    every configuration with MSRNOISE_P4B_FULL=1)."""
    F = float(_finite(name, u)['F'])
    assert abs(_crit_nsf(name, u)/F-1.) <= 1e-10


@full_only
@pytest.mark.parametrize('name, u', B3_CASES)
def test_b3_critical_nu_sigma_f_against_decimal_truth_full(name, u):
    F = float(_finite(name, u)['F'])
    assert abs(_crit_nsf(name, u)/F-1.) <= 1e-10


@pytest.mark.parametrize('name, u', B3_CASES)
def test_b3_shapes_against_decimal_truth(name, u):
    """Flux and precursor cell averages (60 cells) and point values (31
    points, faces included: phi, J and C) at unit fission production, per
    group and family, within 1e-8 of the truth (abs-max denominators);
    the estimate is returned and positive (refine 2 differs from refine 1)."""
    rec = _finite(name, u)
    st = _static(name, u)
    for g, key in ((0, 'phi1'), (1, 'phi2')):
        assert _rel(st['phi0'][g], rec['cells'][key]) <= 1e-8, key
        assert _rel(st['phi_x'][g], rec['points'][key]) <= 1e-8, key
        jkey = 'J1' if g == 0 else 'J2'
        assert _rel(st['J_x'][g], rec['points'][jkey]) <= 1e-8, jkey
    assert len(st['C0']) == 1
    assert _rel(st['C0'][0], rec['cells']['C']) <= 1e-8
    assert _rel(st['C_x'][0], rec['points']['C']) <= 1e-8
    # unit fission production from the cell averages, with nu_sigma_f weights
    widths = mesh.slab_1d(_H(name), 60).cell_widths
    nsf = [0., rec['F_double']]
    assert abs(_production(st, nsf, widths)-1.) < 1e-12
    # and not the bare flux integral (a normalization without the weights)
    assert abs(sum(np.sum(np.asarray(st['phi0'][g]).real*widths) for g in range(2))-1.) > 1e-2
    assert 0. < st['error_estimate'] < 1e-9


# --------------------------------------------------------------------------
# B3, u = infinity: Richardson R = 2 X(2u) - X(u) toward u -> infinity
# --------------------------------------------------------------------------
#
# The ladder u_R = 1e5 cm/s (2e5), chosen inside the reach: in the truth
# itself the critical F converges like 1/u^2 (8e-12 at 1e5) and R's flux
# shapes are off by <= 3.4e-11 (the precursor density by 5e-9..8e-9, the
# O(1/u^2) truncation); msrnoise's states there are good to <= 5.4e-11
# (fluxes). At the card's u_R = 1e7 the fast system FAILS the gate (owl,
# SkylakeX: root R off by 3.0e-9 > 1e-9, flux shapes 2.3e-8 > 1e-8; thorium
# and BWR pass with 2.6-3x margin): the large-u precision law (reach), not
# the truncation. The precursor density at u = infinity (uniform, C =
# beta/(lambda T) at unit production) is not part of S021 Eqs. (14)-(18):
# held to 1e-7 (measured <= 1.3e-8).

U_R = 1e5


@pytest.mark.parametrize('name', SYSTEMS)
def test_b3_uinf_root_by_richardson(name):
    """At nu_sigma_f = the u = infinity critical value the u = infinity
    critical factor is 1: R = 2 f(2 u_R) - f(u_R) of the scan roots within
    1e-9 of it (measured <= 1.5e-11). With MSRNOISE_P4B_FULL=1 the same for
    critical_nu_sigma_f itself."""
    Fi = TRUTH['systems'][name]['uinf']['F_double']
    fa = _factor(_static(name, U_R, 'uinf'), name, U_R, Fi)
    fb = _factor(_static(name, 2*U_R, 'uinf'), name, 2*U_R, Fi)
    assert abs(2*fb-fa-1.) <= 1e-9


@full_only
@pytest.mark.parametrize('name', SYSTEMS)
def test_b3_uinf_critical_nu_sigma_f_by_richardson(name):
    Fi = float(TRUTH['systems'][name]['uinf']['F'])
    X = [_crit_nsf(name, u) for u in (U_R, 2*U_R)]
    assert abs((2*X[1]-X[0])/Fi-1.) <= 1e-9


@pytest.mark.parametrize('name', SYSTEMS)
def test_b3_uinf_shapes_by_richardson(name):
    """R of the unit-production states (60 cell averages, 31 points)
    against the u = infinity closed form: fluxes <= 1e-8 (measured <=
    5.5e-11), precursor density <= 1e-7 (measured <= 1.3e-8)."""
    ui = TRUTH['systems'][name]['uinf']
    a, b = _static(name, U_R, 'uinf'), _static(name, 2*U_R, 'uinf')
    for g, key in ((0, 'phi1'), (1, 'phi2')):
        R = 2*np.asarray(b['phi0'][g])-np.asarray(a['phi0'][g])
        assert _rel(R, ui['cells'][key]) <= 1e-8, key
        R = 2*b['phi_x'][g]-a['phi_x'][g]
        assert _rel(R, ui['points'][key]) <= 1e-8, key
    assert _rel(2*np.asarray(b['C0'][0])-np.asarray(a['C0'][0]), ui['cells']['C']) <= 1e-7
    assert _rel(2*b['C_x'][0]-a['C_x'][0], ui['points']['C']) <= 1e-7
    # the raw states at u_R are 1/u away from the limit (Richardson is needed)
    assert _rel(a['phi0'][0], ui['cells']['phi1']) > 1e-7


# ==========================================================================
# B4: fundamental-mode selection
# ==========================================================================

B4_U = (0.1, 1.0, 50.0, 1e7)
B4_CASES = [(n, u) for n in SYSTEMS for u in B4_U]


@pytest.mark.parametrize('name, u', B4_CASES)
def test_b4_truth_largest_root_is_the_positive_one(name, u):
    """Decimal truth: every det root in f in [0.25, 4] at the critical F
    (double); the largest is 1 (the fundamental, positive in both groups
    with outward slopes on both faces), the next one below has an O(1)
    negative lobe (a higher spatial mode)."""
    rr = TRUTH['systems'][name]['roots'][_uk(u)]
    roots = [float(r) for r in rr['roots']]
    assert roots == sorted(roots, reverse=True) and len(roots) >= 2
    assert abs(roots[0]-1.) < 1e-14
    top, nxt = rr['top']
    assert top['positive'] and min(top['min_rel']) > -1e-30
    assert min(top['slope0']) > 0 and min(top['slopeH']) > 0
    assert top['null_residual'] < 1e-40 and nxt['null_residual'] < 1e-40
    assert not nxt['positive'] and min(nxt['min_rel']) < -0.1
    assert 0.25 < roots[1] < roots[0]-1e-3


@pytest.mark.parametrize('name, u', [(n, 1e7) for n in SYSTEMS])
def test_b4_scan_returns_the_largest_positive_root_at_large_u(name, u):
    """u = 1e7 (B3 covers 0.1, 1 and 50): the scan's root is the truth's
    largest positive root, 1 at the critical F (the next root lies 1.5e-2
    to 1.1e-1 below), within 1e-8: at this speed the root itself is
    resolved only to ~6e-10 (measured 3.9e-11, 4.5e-11, 6.1e-10; the reach,
    below)."""
    rec = _finite(name, u)
    st = _static(name, u)
    assert abs(_factor(st, name, u, rec['F_double'])-1.) <= 1e-8


@pytest.mark.parametrize('name, u', [(n, u) for n in SYSTEMS for u in (0.1, 50.0)])
def test_b4_next_root_supplied_is_refused_as_not_positive(name, u):
    """The next root below the fundamental (truth), supplied as sigma_a, is
    critical (the multiple-shooting det changes sign about it) but not
    positive: refused, pointing to the scan."""
    rr = TRUTH['systems'][name]['roots'][_uk(u)]
    f2 = float(rr['top'][1]['f'])
    nsf = rr['F_double']
    med = ms2g.s021_medium(name, u, nsf)
    sa = np.array(med['sigma_a'])*f2
    H = _H(name)
    with pytest.raises(ValueError, match=r'supplied sigma_a is not positive beyond its '
                                         r'estimated error.*omit sigma_a'):
        flowing.static_reference_cell_averages(med, ms2g.s021_precursors(name), H,
                                               ms2g.loop_time(name, u), 1.0,
                                               mesh.slab_1d(H, 30), sigma_a=sa, **ZF,
                                               steady=MS)


# The energy-mode construction of tests/test_review_g1_fixes.py (M4 there):
# delayed neutrons born thermal (beta only in the thermal group, chi =
# (0, 1)), so the flat balance (sa f - a1)(sa f - a2) = (1 - B) nsf2 S10,
# a1 = nsf1 - S10, a2 = B nsf2, has two positive roots; the larger f+ has
# a positive (phi1, phi2) null vector, the smaller f- has phi2/phi1 < 0: an
# energy mode whose fast flux is positive and thermal flux negative. With
# sa = 0.01 only f- ~ 1.96 lies in [0.25, 4] (f+ ~ 5.03): a fast-only
# positivity test would return it.
_S10, _B = .01, .95
_NSF = (.06, .021)
_CRAFT_PRE = [{'beta': [0., _B], 'chi': [0., 1.], 'lambda': .0784}]


def _crafted(sa: float) -> dict:
    return dict(D=[1., 1.], v=[2.2e5, 1.1e4], sigma_a=[sa, sa], nu_sigma_f=list(_NSF),
                u=20., scatter=[[0., 0.], [_S10, 0.]], chi_prompt=[1., 0.])


def _crafted_roots(sa: float) -> tuple[float, float]:
    a1, a2 = _NSF[0]-_S10, _B*_NSF[1]
    b, c = -(a1+a2), a1*a2-(1.-_B)*_NSF[1]*_S10
    disc = math.sqrt(b*b-4*c)
    return (-b+disc)/2/sa, (-b-disc)/2/sa


@pytest.mark.parametrize('bc', ['reflecting', 'zero_flux'])
def test_b4_energy_mode_is_refused(bc):
    fp, fm = _crafted_roots(.01)
    assert fp > 4. and .25 < fm < 4.
    a1, b = _NSF[0]-_S10, (1.-_B)*_NSF[1]
    assert (.01*fm-a1)/b < 0 < (.01*fp-a1)/b        # phi2/phi1 of f- and f+
    with pytest.raises(ValueError, match=r"no positive-fundamental criticality root in "
                                         r"\[0.25, 4.0\] \(steady='multiple_shooting'.*"
                                         r"not positive in every group"):
        flowing.critical_sigma_a(_crafted(.01), _CRAFT_PRE, 100., 0., 1., left=bc,
                                 right=bc, steady=MS)
    # supplied at the energy mode (flat: exact on a reflecting slab)
    if bc == 'reflecting':
        with pytest.raises(ValueError, match='supplied sigma_a is not positive beyond'):
            flowing.static_reference_cell_averages(
                _crafted(.01), _CRAFT_PRE, 100., 0., 1., mesh.slab_1d(100., 20),
                sigma_a=np.array([.01, .01])*fm, steady=MS)


# A second construction, in which the energy mode's FAST flux dominates
# (|phi2/phi1| = 0.26 at f-): with the state oriented by its largest |phi|
# a fast-group-only positivity test then accepts it (in the construction
# above the thermal flux dominates, so the orientation already flags it).
# Flat balance as above with nsf = (0.02, 0.05): a1 = 0.01, a2 = 0.0475;
# sa = 0.01: f- = 0.934478 in range, f+ = 4.8155 above it.
_NSF2 = (.02, .05)


def _crafted2(sa: float) -> dict:
    return dict(_crafted(sa), nu_sigma_f=list(_NSF2))


@pytest.mark.parametrize('bc', ['reflecting', 'zero_flux'])
def test_b4_fast_dominant_energy_mode_is_refused(bc):
    a1, a2 = _NSF2[0]-_S10, _B*_NSF2[1]
    c = (1.-_B)*_NSF2[1]*_S10
    d = math.sqrt((a1-a2)**2+4*c)
    fp, fm = (a1+a2+d)/2/.01, (a1+a2-d)/2/.01
    assert fp > 4. and .25 < fm < 4.
    ratio = _S10/(.01*fm-a2)                          # phi2/phi1 of the flat f- mode
    assert -1. < ratio < 0.                           # fast positive, dominant
    d_ex = ef.medium_data(_crafted2(.01), _CRAFT_PRE)
    sp = ef.flat_spectrum(d_ex, fm)                   # exact rationals (flat mode)
    assert abs(float(sp[1])/float(sp[0])-ratio) < 1e-9
    with pytest.raises(ValueError, match=r"no positive-fundamental criticality root in "
                                         r"\[0.25, 4.0\] \(steady='multiple_shooting'.*"
                                         r"not positive in every group"):
        flowing.critical_sigma_a(_crafted2(.01), _CRAFT_PRE, 100., 0., 1., left=bc,
                                 right=bc, steady=MS)


def test_b4_energy_mode_ranked_below_the_fundamental():
    """sa = 0.02: both roots in range, the scan returns f+ (the exact flat
    root on a reflecting slab with tau = 0, r = 1: exact rationals)."""
    sa = .02
    fp, fm = _crafted_roots(sa)
    assert .25 < fm < fp < 4.
    d = ef.medium_data(_crafted(sa), _CRAFT_PRE)
    exact = float(ef.flat_critical_scale(d))
    assert abs(exact/fp-1.) < 1e-13
    f, sig = flowing.critical_sigma_a(_crafted(sa), _CRAFT_PRE, 30., 0., 1., steady=MS)
    assert abs(f/exact-1.) < 1e-12
    assert np.array_equal(sig, np.array([sa, sa])*f)


# ==========================================================================
# B6: point sources at the multiple-shooting root
# ==========================================================================

B6_OMEGAS = (1e-3, 1.0, 1e2, 1e4)


def _b6_errors(name: str, u: float) -> dict:
    """{omega: worst per-component error over both source groups} of
    point_source_response at the multiple-shooting root against the
    decimal truth at its exact root (phi1, phi2, C at 31 points)."""
    rec = _finite(name, u)
    st = _static(name, u)
    med = _at_root(name, u, rec['F_double'], st['sigma_a'])
    H, xs = _H(name), ms2g.points(name)
    pts = TRUTH['systems'][name]['point'][_uk(u)]
    out = {}
    for w in B6_OMEGAS:
        worst = 0.
        for g in (0, 1):
            r = flowing.point_source_response(med, ms2g.s021_precursors(name), H,
                                              ms2g.loop_time(name, u), 1.0, xs, H/2, w,
                                              group=g, **ZF)
            tr = pts[_uk(w)][str(g)]
            for comp, got in (('phi1', r['phi'][0]), ('phi2', r['phi'][1]),
                              ('C', r['C'][0])):
                worst = max(worst, _rel(got, _cplx(tr[comp])))
        out[w] = worst
    return out


@pytest.mark.parametrize('name, u', [(n, u) for n in SYSTEMS for u in (1.0, 50.0)])
def test_b6_point_sources_against_decimal_truth(name, u):
    """A unit point source density in each group at H/2: phi1, phi2 and C
    at 31 points (faces included), per component, within 1e-8 of the
    decimal truth at its exact root (1e-7 at 1e-3 rad/s, near-critical
    sensitivity to the root), msrnoise at its multiple-shooting root.
    Measured (owl, SkylakeX): <= 4.4e-9 at 1e-3 rad/s, <= 4.9e-11 above."""
    for w, e in _b6_errors(name, u).items():
        assert e <= (1e-7 if w == 1e-3 else 1e-8), (w, e)


def test_b6_point_sources_at_1e7_known_limit():
    """u = 1e7 cm/s, the third B6 speed: the card's tolerances FAIL there
    (owl, SkylakeX: 1.6e-5 to 9.3e-5 at 1e-3 rad/s, 3.6e-8 to 7.6e-6 at
    1, 1e2, 1e4 rad/s), and not because of the steady path: at the
    truth's own root (sigma_a exact to ~1e-16) point_source_response is
    off by 1.5e-6 to 1.1e-4 and 1.5e-7 to 6.9e-6 (its dynamic multiple-
    shooting solve, older than P4b, has the same large-u precision law).
    Pinned: the measured level, with >= 10x margin."""
    for name in SYSTEMS:
        for w, e in _b6_errors(name, 1e7).items():
            assert e <= (1e-3 if w == 1e-3 else 1e-4), (name, w, e)


@pytest.mark.xfail(strict=True, reason='B6 at u = 1e7 cm/s exceeds the card tolerance '
                   '(point_source_response precision at large u; reported)')
def test_b6_point_sources_at_1e7_card_tolerance():
    for name in SYSTEMS:
        for w, e in _b6_errors(name, 1e7).items():
            assert e <= (1e-7 if w == 1e-3 else 1e-8), (name, w, e)


# ==========================================================================
# B7: FV convergence at the new root (owner 2026-10-09: split gate)
# ==========================================================================

def _bare_nsf_no_precursors(name: str) -> float:
    """Critical thermal nu_sigma_f of the bare zero-flux slab with every
    neutron prompt (no precursor family): flat spectrum, fundamental
    sin(pi x/H), (D1 B^2 + Sigma_1)(D2 B^2 + Sigma_2) = Sigma_R nsf."""
    t = ms2g.doubles(name)
    B2 = (math.pi/t['H'])**2
    return (t['D1']*B2+t['sa1']+t['SR'])*(t['D2']*B2+t['sa2'])/t['SR']


def _fv_orders(name: str, precursors: bool, omegas, cells=(600, 1200, 2400)) -> dict:
    u, H = 50., _H(name)
    pre = ms2g.s021_precursors(name) if precursors else []
    if precursors:
        rec = _finite(name, u)
        nsf, st = rec['F_double'], _static(name, u)
        sig = st['sigma_a']
    else:
        nsf = _bare_nsf_no_precursors(name)
        f, sig = flowing.critical_sigma_a(ms2g.s021_medium(name, u, nsf), [], H, None, 1.,
                                          **ZF, steady=MS)
        assert abs(f-1.) < 1e-10              # the closed form is the MS root
    med = _at_root(name, u, nsf, sig)
    tau = ms2g.loop_time(name, u) if precursors else None
    out = {}
    for w in omegas:
        errs = []
        for n in cells:
            m = mesh.slab_1d(H, n)
            k = flowing.cell_index(m, H/2)
            fv = flowing.fv_green_function(m, med, pre, w, tau, 1.0, k, form='D', group=1,
                                           **ZF)
            ex = flowing.green_function(med, pre, H, tau, 1.0, m.cell_centers,
                                        float(m.cell_centers[k]), w, form='D', group=1, **ZF)
            errs.append([_rel(fv['phi'][g], ex['phi'][g]) for g in range(2)])
        e = np.array(errs)
        out[w] = dict(errors=e, orders=np.log2(e[:-1]/e[1:]))
    return out


B7_CI = [('fast', True), ('fast', False), ('thorium', True)]


@pytest.mark.parametrize('name, precursors', B7_CI)
def test_b7_fv_convergence_split_gate(name, precursors):
    """K1 thermal point source at H/2, omega in {1, 10, 100}, u = 50: the
    observed order on both mesh pairs, every group, >= 0.9 with the
    precursor family (FV's first-order upwind precursor balance; measured
    min 0.998) and >= 1.8 without it (the diffusion part second order;
    measured min 1.989); full set of systems with MSRNOISE_P4B_FULL=1."""
    res = _fv_orders(name, precursors, (1., 10., 100.))
    gate = 0.9 if precursors else 1.8
    for w, r in res.items():
        assert np.all(r['orders'] >= gate), (w, r['orders'], r['errors'])
        assert np.all(r['errors'] < 2e-2)


@full_only
@pytest.mark.parametrize('name, precursors', [(n, p) for n in SYSTEMS for p in (True, False)])
def test_b7_fv_convergence_split_gate_full(name, precursors):
    res = _fv_orders(name, precursors, (1., 10., 100.))
    gate = 0.9 if precursors else 1.8
    for w, r in res.items():
        assert np.all(r['orders'] >= gate), (w, r['orders'], r['errors'])


# ==========================================================================
# B5: the propagating reference on the multiple-shooting path
# ==========================================================================

def test_b5_shipped_medium_shared_root_bitwise_and_against_eigenmodes():
    """Shipped 2-G medium, 100 cm (reflecting), u = 20, loop 8 s, forcing
    sigma_a = (0, 1e-3), k = omega/u and omega/(2u), omega in {0.1, 1, 10}:
    with the shared root-aware root (the multiple-shooting static
    reference's sigma_a and root bracket) both steady paths give the same
    response bit for bit (the response solve is common); the new path's
    response (also with its own scan, sigma_a omitted) within 1e-9 of the
    eigen-mode truth at that sigma_a (owner 2026-10-09, "shared root +
    truth")."""
    L, tau = 100., 8.
    m = mesh.slab_1d(L, 40)
    st = flowing.static_reference_cell_averages(FUEL, PRE, L, tau, 1., m, steady=MS)
    sig, br = st['sigma_a'], st['root_bracket']
    slab = pe.Slab(dict(FUEL, sigma_a=list(np.real(sig))), PRE, L, tau, 1.,
                   bc=('reflecting', 'reflecting'))
    edges = np.concatenate([[0.], np.cumsum(m.cell_widths)])
    forcing = {'sigma_a': [0., 1e-3]}
    for w in (0.1, 1., 10.):
        for k in (w/20., w/40.):
            a = flowing.propagating_reference_cell_averages(
                FUEL, PRE, m, w, tau, 1., forcing, k=k, sigma_a=sig, root_bracket=br,
                steady='single_shooting')
            b = flowing.propagating_reference_cell_averages(
                FUEL, PRE, m, w, tau, 1., forcing, k=k, sigma_a=sig, root_bracket=br,
                steady=MS)
            assert a['phi'].tobytes() == b['phi'].tobytes()
            assert a['C'][0].tobytes() == b['C'][0].tobytes()
            got_all = [b]
            if w == 1. and k == w/20.:          # once: the path's own scan (slow)
                got_all.append(flowing.propagating_reference_cell_averages(
                    FUEL, PRE, m, w, tau, 1., forcing, k=k, steady=MS))
            ex = slab.propagating(w, forcing, k=k)['cells'](edges)
            for got in got_all:
                assert _rel(got['phi'][0], ex[0]) <= 1e-9
                assert _rel(got['phi'][1], ex[2]) <= 1e-9
                assert _rel(got['C'][0], ex[4]) <= 1e-9
                assert got['error_estimate'] <= 1e-6


@pytest.mark.parametrize('name', SYSTEMS)
def test_b5_s021_propagating_against_eigenmodes(name):
    """S021 at u = 50, omega in {1, 10}, a propagating thermal absorption
    perturbation dSigma_a = (0, 1.0) carried at u_p = H/2 per second
    (k = omega/u_p): the multiple-shooting path (its own scan) within 1e-8
    of the eigen-mode truth at the eigen-modes' own critical point
    (critical_anchored), estimate <= 1e-6 (measured <= 1.8e-10 and <= 2.7e-10
    on owl, SkylakeX and Haswell)."""
    u, H = 50., _H(name)
    rec = _finite(name, u)
    med = ms2g.s021_medium(name, u, rec['F_double'])
    pre, tau = ms2g.s021_precursors(name), ms2g.loop_time(name, u)
    m = mesh.slab_1d(H, 30)
    f_pe = pe.critical_anchored(lambda f: pe.s021_slab(name, u, rec['F_double'], f=f), 1.)
    assert abs(f_pe-1.) < 1e-14
    slab = pe.s021_slab(name, u, rec['F_double'], f=f_pe)
    edges = np.concatenate([[0.], np.cumsum(m.cell_widths)])
    forcing, up = {'sigma_a': [0., 1.0]}, H/2
    sig = br = None
    for w in (1., 10.):
        r = flowing.propagating_reference_cell_averages(
            med, pre, m, w, tau, 1., forcing, k=w/up, x=ms2g.points(name), sigma_a=sig,
            root_bracket=br, steady=MS, **ZF)
        ex = slab.propagating(w, forcing, k=w/up)
        cl = ex['cells'](edges)
        pts = ex['at'](np.array(ms2g.points(name)))
        assert _rel(r['phi'][0], cl[0]) <= 1e-8 and _rel(r['phi'][1], cl[2]) <= 1e-8
        assert _rel(r['C'][0], cl[4]) <= 1e-8
        assert _rel(r['phi_x'][0], pts[0]) <= 1e-8 and _rel(r['phi_x'][1], pts[2]) <= 1e-8
        assert r['error_estimate'] <= 1e-6
        assert abs(_factor(r, name, u, rec['F_double'])-1.) <= 1e-10
        if sig is None:                   # the second omega at the first's root
            st = _static(name, u)
            sig, br = st['sigma_a'], st['root_bracket']


# ==========================================================================
# B2: agreement where both paths are determined (owner 2026-10-09:
# "root-aware + decimal")
# ==========================================================================

B2_KEYS = ['reflecting-None', 'reflecting-8.0', 'zero_flux-None', 'zero_flux-8.0', 'thorium']


def _b2_setup(key: str) -> tuple:
    """(medium, precursors, L, tau, faces kw, truth record)."""
    if key == 'thorium':
        rec = TRUTH['b2_thorium']
        return (ms2g.s021_medium('thorium', 50., rec['nsf']), ms2g.s021_precursors('thorium'),
                100., ms2g.loop_time('thorium', 50.), ZF, rec)
    bc, tau = key.split('-')
    rec = TRUTH['b2_shipped'][key]
    return (FUEL, PRE, 100., None if tau == 'None' else float(tau), dict(left=bc, right=bc),
            rec)


@functools.lru_cache(maxsize=None)
def _b2_runs(key: str) -> dict:
    med, pre, L, tau, faces, rec = _b2_setup(key)
    m = mesh.slab_1d(L, 40)
    xs = rec['x']
    ms = flowing.static_reference_cell_averages(med, pre, L, tau, 1., m, **faces, steady=MS,
                                                x=xs)
    f_scan = flowing.critical_sigma_a(med, pre, L, tau, 1., **faces, steady=MS)[0]
    de = flowing.static_reference_cell_averages(med, pre, L, tau, 1., m, **faces)
    sa0 = np.asarray(med['sigma_a'], dtype=float)
    f_def = float(np.real(de['sigma_a'])[1]/sa0[1])
    lo, hi = de['root_bracket']
    medd = dict(med, sigma_a=[float(s) for s in np.real(de['sigma_a'])])
    pts = flowing.state_at_points(medd, pre, L, de['coefficient'], xs)
    # the default path at the shared root (the new path's sigma_a and bracket)
    sh = flowing.static_reference_cell_averages(med, pre, L, tau, 1., m, **faces,
                                                sigma_a=ms['sigma_a'],
                                                root_bracket=ms['root_bracket'])
    meds = dict(med, sigma_a=[float(s) for s in np.real(ms['sigma_a'])])
    shared = flowing.state_at_points(meds, pre, L, sh['coefficient'], xs)
    return dict(ms=ms, f_scan=f_scan, f_ms=float(np.real(ms['sigma_a'])[1]/sa0[1]),
                f_def=f_def, f_root_aware=f_def*0.5*(lo+hi), default_points=pts,
                shared_points=shared, shared_bracket=sh['root_bracket'])


@pytest.mark.parametrize('key', B2_KEYS)
def test_b2_root_against_root_aware_root_and_decimal_truth(key):
    """The new root (critical_sigma_a and the static reference agree on it)
    within 1e-11 of the default path's root-aware root (its
    multiple-shooting bracket about its scan root) and of the 60-digit
    decimal truth (measured <= 8.3e-14 and <= 3.6e-14)."""
    rec = _b2_setup(key)[-1]
    r = _b2_runs(key)
    truth = float(rec['f'])
    assert r['f_scan'] == r['f_ms']
    assert abs(r['f_ms']/truth-1.) <= 1e-11
    assert abs(r['f_ms']/r['f_root_aware']-1.) <= 1e-11
    assert abs(r['f_root_aware']/truth-1.) <= 1e-11


@pytest.mark.parametrize('key', B2_KEYS)
def test_b2_states_per_group(key):
    """Flux per group at 101 points, abs-max per group, at unit fission
    production: the new path within 1e-8 of the default path's state, each
    at its own root (the original B2 state criterion, kept by the owner;
    measured <= 7.4e-9 on SkylakeX, the default state's root bias of
    -5.3e-11 / +2.3e-11 on the reflecting slabs), and within 1e-8 of the
    decimal truth (measured <= 5.5e-14; precursors too, <= 2.3e-11). The
    precursor density of the default path at its biased root is off by up
    to 3.5e-8 (not a state-per-group item; reported)."""
    rec = _b2_setup(key)[-1]
    r = _b2_runs(key)
    ms, de = r['ms'], r['default_points']
    for g, k in ((0, 'phi1'), (1, 'phi2')):
        assert _rel(ms['phi_x'][g], rec[k]) <= 1e-8, k
        assert _rel(ms['phi_x'][g], de['phi'][g]) <= 1e-8, k
    assert _rel(ms['C_x'][0], rec['C']) <= 1e-8


@pytest.mark.parametrize('key', B2_KEYS)
def test_b2_states_at_the_shared_root(key):
    """The blanket reading (owner 2026-10-09): both paths at the shared
    root-aware root, i.e. the default path given the new path's sigma_a and
    root bracket: fluxes within 1e-8 (measured <= 3.0e-9 on owl: the
    single-shooting state's own roundoff on 100 cm, e^16.6; the default
    path's root bias, which dominates at its own root, is gone); the
    precursor density within 1e-6 (measured <= 4.8e-8: the single-shooting
    C, e.g. C(0) = -1.3e-11 at an open inlet where it is 0)."""
    r = _b2_runs(key)
    ms, sh = r['ms'], r['shared_points']
    for g in range(2):
        assert _rel(sh['phi'][g], ms['phi_x'][g]) <= 1e-8, g
    assert _rel(sh['C'][0], ms['C_x'][0]) <= 1e-6
    assert r['shared_bracket'] == ms['root_bracket']


# ==========================================================================
# The scan's selection rules on synthetic determinant signs and states
# (white box: flowing._ms_det_sign and flowing._ms_steady_pair replaced;
# the walk, bisection, judgment and selection code of the multiple-shooting
# scan runs unchanged). Specification (card P4b): walk the multigroup grid
# DOWN from its top on the sign; a strict sign change is bisected to
# _MS_ROOT_RTOL, an exact zero on a grid factor is a root, a NaN sign is a
# refusal; the first determined, positive root met is returned; a
# determined non-positive root is skipped; an undetermined root met first
# makes the scan raise.
# ==========================================================================

GRID = np.linspace(0.25, 4.0, 1501)
L_SYN = 60.


def _syn_probe(kind: str, L: float = L_SYN, G: int = 2, C: int = 1) -> np.ndarray:
    x = flowing._probe_x(L)
    st = np.zeros((x.size, 2*G+C), dtype=complex)
    amp, D = (1., 1e-2), (1.4, 0.6)
    for g in range(G):
        mode = 2 if kind == 'negative' else 1             # a spatial lobe in every group
        sgn = -1. if (kind == 'thermal_negative' and g == 1) else 1.
        st[:, 2*g] = sgn*amp[g]*np.sin(mode*np.pi*x/L)
        st[:, 2*g+1] = sgn*D[g]*amp[g]*mode*np.pi/L*np.cos(mode*np.pi*x/L)
    st[:, 2*G:] = 0.3
    return st


class _Synthetic:
    """roots: {f: kind}; kind in 'positive', 'negative' (a spatial-mode
    lobe in every group), 'thermal_negative' (fast positive, thermal
    negative), 'undetermined' (estimate 1). zeros: roots where the sign is
    exactly 0 (sign(f) == 0 iff f is one). nan: (lo, hi) open intervals of
    NaN sign."""

    def __init__(self, roots: dict, zeros=(), nan=()):
        self.roots, self.zeros, self.nan = dict(roots), set(zeros), list(nan)
        self.judged: list = []

    def sign(self, regions, precursors, betas, chis, G, loop_time_s, return_fraction,
             scale, bc=None):
        f = float(np.atleast_1d(scale)[0])
        if any(lo < f < hi for lo, hi in self.nan):
            return float('nan')
        if f in self.zeros:
            return 0.
        s = 1.
        for r in self.roots:
            s *= 1. if f > r else -1.
        return s

    def pair(self, regions, precursors, betas, chis, G, loop_time_s, return_fraction,
             scale, check_scale, length, bc, cells=None, xs=None):
        f = float(np.atleast_1d(scale)[0])
        r = min(self.roots, key=lambda q: abs(q-f))
        assert abs(r-f) <= 1e-9*r, (r, f)
        self.judged.append(f)
        kind = self.roots[r]
        st = _syn_probe('positive' if kind == 'undetermined' else kind, length, G)
        return dict(ms=None, probe=st, err=1. if kind == 'undetermined' else 1e-12)


@pytest.fixture
def synthetic(monkeypatch):
    def install(roots, zeros=(), nan=()):
        syn = _Synthetic(roots, zeros, nan)
        monkeypatch.setattr(flowing, '_ms_det_sign', syn.sign)
        monkeypatch.setattr(flowing, '_ms_steady_pair', syn.pair)
        return syn
    return install


def _scan():
    return flowing.critical_sigma_a(FUEL, PRE, L_SYN, 8., 1., **ZF, steady=MS)


R_HI, R_LO = 3.0001234567, 1.0001234567


def test_scan_rule_largest_positive_root_bisected_to_ms_root_rtol(synthetic):
    syn = synthetic({R_HI: 'positive', R_LO: 'positive'})
    f, sig = _scan()
    assert abs(f-R_HI) <= 1e-13*R_HI                     # walked down, bisected to 1e-13
    assert np.array_equal(sig, np.asarray(FUEL['sigma_a'])*f)
    assert syn.judged == [f]                              # nothing below it judged


def test_scan_rule_determined_non_positive_root_above_is_skipped(synthetic):
    for kind in ('negative', 'thermal_negative'):
        syn = synthetic({R_HI: kind, R_LO: 'positive'})
        f, _ = _scan()
        assert abs(f-R_LO) <= 1e-13*R_LO, kind
        assert len(syn.judged) == 2


def test_scan_rule_undetermined_root_above_the_positive_one_raises(synthetic):
    synthetic({R_HI: 'undetermined', R_LO: 'positive'})
    with pytest.raises(ValueError, match=r"no positive-fundamental criticality root "
                                         r"\(steady='multiple_shooting'\): the root at the "
                                         r"common sigma_a factor 3\.0001234\d* has a "
                                         r"numerically undetermined.*it can be the "
                                         r"fundamental, so no root below it is returned"):
        _scan()


def test_scan_rule_undetermined_root_below_the_fundamental_is_not_reached(synthetic):
    syn = synthetic({R_HI: 'positive', R_LO: 'undetermined'})
    f, _ = _scan()
    assert abs(f-R_HI) <= 1e-13*R_HI and len(syn.judged) == 1


def test_scan_rule_no_positive_root_raises_and_lists_the_skipped(synthetic):
    synthetic({R_HI: 'negative', R_LO: 'thermal_negative'})
    with pytest.raises(ValueError, match=r"no positive-fundamental criticality root in "
                                         r"\[0\.25, 4\.0\].*; 2 root\(s\) at common sigma_a "
                                         r"factors 3\.000123457 \.\. 1\.000123457 have a "
                                         r"determined steady state that is not positive"):
        _scan()
    synthetic({})
    with pytest.raises(ValueError, match='no sign change of the det'):
        _scan()


def test_scan_rule_exact_zero_on_a_grid_factor_is_a_root(synthetic):
    g700 = float(GRID[700])
    assert g700 == 2.0
    synthetic({g700: 'positive'}, zeros=[g700])
    f, _ = _scan()
    assert f == 2.0                                       # the grid factor itself
    synthetic({4.0: 'positive'}, zeros=[4.0])             # the top of the grid
    assert _scan()[0] == 4.0
    syn = synthetic({4.0: 'negative', g700: 'positive'}, zeros=[4.0, g700])
    assert _scan()[0] == 2.0 and syn.judged == [4.0, 2.0]


def test_scan_rule_nan_sign_is_a_refusal(synthetic):
    synthetic({R_LO: 'positive'}, nan=[(3.5, 3.6)])       # NaN on grid factors above
    with pytest.raises(ValueError, match=r"is not computable at the common sigma_a factor "
                                         r"3\.5\d*.*refused"):
        _scan()
    synthetic({R_LO: 'positive'}, nan=[(3.99, 4.01)])      # at the top itself
    with pytest.raises(ValueError, match=r'is not computable at the common sigma_a factor 4 '):
        _scan()
    # NaN met only inside the bisection of a sign change: refused too
    synthetic({R_LO: 'positive'}, nan=[(R_LO-1e-7, R_LO+1e-7)])
    with pytest.raises(ValueError, match=r'bisection of the multiple-shooting det sign change '
                                         r'in the common sigma_a factors.*failed'):
        _scan()


# ---------------------------------------------------------- _ms_positive

def _positive(st, err, bc=('zero_flux', 'zero_flux')):
    return flowing._ms_positive(st, err, 2, bc)


def test_ms_positive_accepts_the_fundamental_any_orientation():
    st = _syn_probe('positive')
    for z in (1., -1., np.exp(0.7j), 3e-9):
        assert _positive(st*z, 1e-10)


def test_ms_positive_skips_the_pinned_zero_flux_face_probes():
    """The probes 1e-12 cm from a zero_flux face hold phi ~ 0, its sign
    roundoff: not judged (the outward slope is); judged on a reflecting
    face."""
    st = _syn_probe('positive')
    st[0, 0] = st[-1, 0] = st[0, 2] = st[-1, 2] = -1e-30
    assert _positive(st, 1e-10)
    assert not _positive(st, 1e-10, ('reflecting', 'reflecting'))
    assert not _positive(st, 1e-10, ('zero_flux', 'reflecting'))


def test_ms_positive_judges_the_outward_slopes_on_zero_flux_faces():
    for row, val in ((0, -1e-6), (-1, +1e-6)):
        for g in (0, 1):
            st = _syn_probe('positive')
            st[row, 2*g+1] = val*abs(st[:, 2*g+1]).max()
            assert not _positive(st, 1e-10), (row, g)
            # a reflecting face has no slope test
            bc = ('reflecting', 'zero_flux') if row == 0 else ('zero_flux', 'reflecting')
            for h in (0, 1):                               # that face's probe is judged
                st[row, 2*h] = abs(st[:, 2*h]).max()*1e-3
            assert _positive(st, 1e-10, bc), (row, g)


def test_ms_positive_every_group():
    assert not _positive(_syn_probe('thermal_negative'), 1e-10)
    assert not _positive(_syn_probe('negative'), 1e-10)
    st = _syn_probe('positive')
    st[200, 2] = -1e-3*abs(st[:, 2]).max()                # one interior thermal probe
    assert not _positive(st, 1e-10)


def test_ms_positive_margin_is_the_estimate_times_each_groups_own_maximum():
    """The interior minimum of sin(pi x/L) on the probes is sin(pi/400) =
    7.85e-3 of the maximum, in both groups (thermal at 1e-2 of fast)."""
    st = _syn_probe('positive')
    m = math.sin(math.pi/400)
    assert _positive(st, 0.9*m)            # per-group margin below the minimum
    assert not _positive(st, 1.1*m)        # a computed positive sign is not enough
    # a margin from one maximum over all groups (the fast group's) would
    # refuse the thermal group, 100x below the fast one
    assert _positive(st, 0.5*m) and 0.5*m*1. > m*1e-2


def test_ms_positive_degenerate_states():
    st = _syn_probe('positive')
    assert not _positive(st*0., 1e-10)
    bad = st.copy()
    bad[5, 0] = np.nan
    assert not _positive(bad, 1e-10)


# ==========================================================================
# the estimate, the criticality test of a supplied sigma_a, normalization
# ==========================================================================

def _my_shape_discrepancy(a: np.ndarray, b: np.ndarray, common: bool = False) -> float:
    """The documented per-group shape metric, written here: each array
    divided by its own entry at the position of the largest |a| over all
    groups; per group max|an - bn| over that group's max|bn| (common=True:
    over the largest |bn| of all groups, the M6 variant); worst group."""
    i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    an, bn = a/a[i], b/b[i]
    dens = [np.abs(bn[:, g]).max() for g in range(a.shape[1])]
    big = max(dens)
    return max(float(np.abs(an[:, g]-bn[:, g]).max()/(big if common else dens[g]))
               for g in range(a.shape[1]))


@pytest.mark.parametrize('name', ['fast', 'bwr'])
def test_estimate_is_1p25_times_the_refine_1_vs_refine_2_per_group_discrepancy(name):
    """Supplied critical sigma_a (no bracket: both solves at sigma_a): the
    returned error_estimate is 1.25 x the per-group shape discrepancy of
    the refine-1 and refine-2 multiple-shooting states over the 401 probe
    points, the sampled cells and the points x (recomputed here from the
    solves, flowing._ms_steady_nodes with refine 1 and 2, and the metric
    written above). On the fast system (thermal flux at ~3 % of the fast
    one) a common maximum over the groups gives a different value
    (checked)."""
    u, H = 50., _H(name)
    rec = _finite(name, u)
    med = ms2g.s021_medium(name, u, rec['F_double'])
    pre, tau = ms2g.s021_precursors(name), ms2g.loop_time(name, u)
    st0 = _static(name, u)
    sig = np.real(st0['sigma_a'])
    m = mesh.slab_1d(H, 60)
    xs = ms2g.points(name)
    st = flowing.static_reference_cell_averages(med, pre, H, tau, 1., m, sigma_a=sig, **ZF,
                                                steady=MS, x=xs)
    assert st['root_bracket'] is None
    reg = flowing._region_tables(None, H, 2, med)
    betas, chis = flowing._precursor_arrays(pre, 2)
    scale = sig/np.asarray(med['sigma_a'])
    bc = ('zero_flux', 'zero_flux')
    left = m.cell_centers-m.cell_widths/2
    cells = [(left[i], m.cell_widths[i]) for i in flowing._sampled_cells(m)]
    sets = []
    for refine in (1, 2):
        nd = flowing._ms_steady_nodes(reg, pre, betas, chis, 2, tau, 1., scale, refine=refine,
                                      bc=bc)
        rows = [flowing._ms_points(nd['segs'], nd['amat'], nd['y'], flowing._probe_x(H))[:, [0, 2]],
                flowing._ms_cells(reg, nd['segs'], nd['amat'], nd['rates'], nd['y'], cells,
                                  [0, 2]),
                flowing._ms_points(nd['segs'], nd['amat'], nd['y'], xs)[:, [0, 2]]]
        sets.append(np.vstack(rows))
    mine = _my_shape_discrepancy(*sets)
    common = _my_shape_discrepancy(*sets, common=True)
    assert mine > 0.
    if name == 'fast':                  # the thermal group's discrepancy dominates
        assert common < 0.5*mine
    assert st['error_estimate'] == pytest.approx(1.25*mine, rel=1e-9, abs=0.)


@pytest.mark.parametrize('reference', ['static', 'propagating'])
@pytest.mark.parametrize('supplied', [False, True])
def test_references_refuse_an_undetermined_state(reference, supplied, monkeypatch):
    """REV-bc56cb1-01: the references' own determinacy refusal on the
    multiple-shooting path (_ms_critical_steady: estimate > _NULL_TOL ->
    "numerically undetermined"), the only one when sigma_a is supplied
    (no scan runs). White box: _ms_steady_pair's estimate is replaced by
    a chosen value in the references' calls only (those pass cells; the
    scan's calls do not and stay real), on the shipped 2-G medium with its
    sigma_a divided by 3.8 (critical factor ~3.9, near the top of the scan
    grid: a short walk), 60 cm, loop 8 s. Above _NULL_TOL: refused;
    exactly _NULL_TOL: accepted (the check is err <= _NULL_TOL), the
    estimate returned (static)."""
    L, tau = 60., 8.
    med = dict(FUEL, sigma_a=[s/3.8 for s in FUEL['sigma_a']])
    m = mesh.slab_1d(L, 12)
    f, sig = flowing.critical_sigma_a(med, PRE, L, tau, 1., steady=MS)
    assert 3.5 < f < 4.
    sig = sig if supplied else None
    real = flowing._ms_steady_pair

    def call():
        if reference == 'static':
            return flowing.static_reference_cell_averages(med, PRE, L, tau, 1., m,
                                                          sigma_a=sig, steady=MS)
        return flowing.propagating_reference_cell_averages(
            med, PRE, m, 1., tau, 1., {'sigma_a': [0., 1e-3]}, sigma_a=sig, steady=MS)

    seen = []
    for err, refused in ((2.*flowing._NULL_TOL, True), (float('inf'), True),
                         (flowing._NULL_TOL, False)):
        def pair(*a, _err=err, **k):
            out = real(*a, **k)
            if k.get('cells') is not None:          # a reference's call, not the scan's
                seen.append(_err)
                out = dict(out, err=_err)
            return out
        monkeypatch.setattr(flowing, '_ms_steady_pair', pair)
        if refused:
            with pytest.raises(ValueError, match=r"the multiple-shooting steady state is "
                                                 r"numerically undetermined \(steady="
                                                 r"'multiple_shooting'\): its estimated "
                                                 r"flux-shape error .* exceeds 1e-03"):
                call()
        else:
            out = call()
            if reference == 'static':
                assert out['error_estimate'] == flowing._NULL_TOL
    assert seen == [2.*flowing._NULL_TOL, float('inf'), flowing._NULL_TOL]


def test_supplied_sigma_a_must_be_critical_on_the_multiple_shooting_det():
    """sigma_a*(1 + 1e-4) has no multiple-shooting det sign change within
    1 -+ 1e-5: refused; 1 + 1e-7 lies within: accepted (no bracket)."""
    name, u = 'thorium', 50.
    rec = _finite(name, u)
    med = ms2g.s021_medium(name, u, rec['F_double'])
    pre, tau, H = ms2g.s021_precursors(name), ms2g.loop_time(name, u), _H(name)
    sig = np.real(_static(name, u)['sigma_a'])
    m = mesh.slab_1d(H, 30)
    for off in (1e-4, -1e-4, 3e-5):
        with pytest.raises(ValueError, match=r'sigma_a is not critical: det of the multiple-'
                                             r'shooting steady system has no sign change'):
            flowing.static_reference_cell_averages(med, pre, H, tau, 1., m, sigma_a=sig*(1+off),
                                                   **ZF, steady=MS)
        with pytest.raises(ValueError, match='sigma_a is not critical'):
            flowing.propagating_reference_cell_averages(med, pre, m, 1., tau, 1.,
                                                        {'sigma_a': [0., 1.]},
                                                        sigma_a=sig*(1+off), **ZF, steady=MS)
    st = flowing.static_reference_cell_averages(med, pre, H, tau, 1., m, sigma_a=sig*(1+1e-7),
                                                **ZF, steady=MS)
    assert st['root_bracket'] is None and st['error_estimate'] < 1e-6
    # and a supplied root bracket is refined to the multiple-shooting root
    st = flowing.static_reference_cell_averages(med, pre, H, tau, 1., m, sigma_a=sig,
                                                root_bracket=(1.-1e-5, 1.+1e-5), **ZF,
                                                steady=MS)
    lo, hi = st['root_bracket']
    assert hi-lo < 1e-12 and lo <= 1.+1e-12 and hi >= 1.-1e-12


@pytest.mark.filterwarnings('ignore:overflow encountered in det:RuntimeWarning',
                            'ignore:invalid value encountered in det:RuntimeWarning')
def test_default_path_refuses_the_s021_systems():
    """The reason for the keyword (card P4.0): the default multigroup scan
    finds no determined root on the BWR and the fast system (the
    single-shooting det overflows: hundreds of undetermined roots). At the
    critical nu_sigma_f the thorium system (e^30) returns a root on the
    default path at u = 50 (not asserted here). CI: the fast system; both
    with MSRNOISE_P4B_FULL=1."""
    for name in (('bwr', 'fast') if FULL else ('fast',)):
        rec = _finite(name, 50.)
        with pytest.raises(ValueError, match=r'no positive-fundamental criticality root in '
                                             r'\[0\.25, 4\.0\]; \d+ root\(s\) .*numerically '
                                             r'undetermined'):
            flowing.critical_sigma_a(ms2g.s021_medium(name, 50., rec['F_double']),
                                     ms2g.s021_precursors(name), _H(name),
                                     ms2g.loop_time(name, 50.), 1., **ZF)


def test_shipped_medium_beyond_the_default_reach():
    """The shipped 2-G medium on 200 cm (loop 8 s, reflecting; the default
    path resolves it to 168 cm, AGENTS.md): the default propagating
    reference refuses, the multiple-shooting path returns, its root within
    1e-11 of the 60-digit decimal truth (tests/exact_flowing.py, live)."""
    L, tau = 200., 8.
    m = mesh.slab_1d(L, 40)
    forcing = {'sigma_a': [0., 1e-3]}
    with pytest.raises(ValueError, match=r'no positive-fundamental criticality root in '
                                         r'\[0\.25, 4\.0\]; \d+ root\(s\).*undetermined'):
        flowing.propagating_reference_cell_averages(FUEL, PRE, m, 1., tau, 1., forcing)
    r = flowing.propagating_reference_cell_averages(FUEL, PRE, m, 1., tau, 1., forcing,
                                                    steady=MS)
    assert r['error_estimate'] < 1e-9
    f = float(np.real(r['sigma_a'])[1]/FUEL['sigma_a'][1])
    truth = ef.slab_critical_scale([(0., L, FUEL)], PRE, tau, 1.0, f, prec=60, rel=1e-6)
    assert abs(f/float(truth)-1.) <= 1e-11


# ==========================================================================
# B1: the default path bitwise equal to the phase base
# ==========================================================================

_BASE = '431bc91'          # the parent of 5e114bb (P4b's base)

_DUMP = r'''
import sys
from pathlib import Path
import numpy as np
from msrnoise import flowing, mesh
dest = Path(sys.argv[1])
fuel = dict(D=[1.45, .85], v=[1.8e7, 4e5], sigma_a=[2e-3, 1.73e-2],
            nu_sigma_f=[1e-3, 2.02e-2], u=20., scatter=[[0., 0.], [8.3e-3, 0.]],
            chi_prompt=[1., 0.])
pre = [dict(beta=[6.4e-3, 6.4e-3], chi=[1., 0.], **{'lambda': .0784})]
one = dict(D=1.3, v=2.2e5, sigma_a=.01, nu_sigma_f=.0102, u=20.)
pre1 = [{'beta': .0064, 'lambda': .0784}]
out = {}
def put(tag, d):
    if isinstance(d, dict):
        for k, v in d.items():
            if v is not None:
                out[tag+'/'+k] = np.asarray(v, dtype=complex)
    elif isinstance(d, tuple):
        for i, v in enumerate(d):
            out[tag+'/%d' % i] = np.asarray(v, dtype=complex)
    else:
        out[tag] = np.asarray(d, dtype=complex)
for L, tau, bc in ((100., 8., 'reflecting'), (100., None, 'zero_flux'), (60., 8., 'zero_flux')):
    tag = '2g-%g-%s-%s' % (L, tau, bc)
    kw = dict(left=bc, right=bc)
    m = mesh.slab_1d(L, 40)
    put(tag+'/crit', flowing.critical_sigma_a(fuel, pre, L, tau, 1., **kw))
    st = flowing.static_reference_cell_averages(fuel, pre, L, tau, 1., m, **kw)
    put(tag+'/static', st)
    sig, br = st['sigma_a'], st['root_bracket']
    for w in (1., 100.):
        put(tag+'/harm/%g' % w, flowing.harmonic_reference_cell_averages(
            fuel, pre, m, w, tau, 1., 1e-3, **kw))
        put(tag+'/harm-sup/%g' % w, flowing.harmonic_reference_cell_averages(
            fuel, pre, m, w, tau, 1., 1e-3, sigma_a=sig, root_bracket=br, **kw))
        r = flowing.propagating_reference_cell_averages(
            fuel, pre, m, w, tau, 1., {'sigma_a': [0., 1e-3]}, x=[3., 50.], **kw)
        put(tag+'/prop/%g' % w, {k: v for k, v in r.items() if k not in ('k', 'source_inlet')})
    medd = dict(fuel, sigma_a=list(np.real(sig)))
    put(tag+'/points', flowing.state_at_points(medd, pre, L, st['coefficient'], [0., 7., L]))
    put(tag+'/psr', flowing.point_source_response(fuel, pre, L, tau, 1., [1., 30.], L/3, 2.,
                                                  group=1, **kw))
put('2g-nsf', flowing.critical_nu_sigma_f(fuel, pre, 80., 8., 1., left='zero_flux',
                                          right='zero_flux'))
m = mesh.slab_1d(300., 30)
put('1g/crit', flowing.critical_sigma_a(one, pre1, 300., 8., 1.))
put('1g/nsf', flowing.critical_nu_sigma_f(one, pre1, 300., 8., 1., left='zero_flux',
                                          right='zero_flux'))
put('1g/static', flowing.static_reference_cell_averages(one, pre1, 300., 8., 1., m))
put('1g/harm', flowing.harmonic_reference_cell_averages(one, pre1, m, 3., 8., 1., 1e-3))
put('1g/prop', {k: v for k, v in flowing.propagating_reference_cell_averages(
    one, pre1, m, 3., 8., 1., {'sigma_a': 1e-3}).items() if k not in ('k', 'source_inlet')})
np.savez(dest/'dump.npz', **out)
print(hasattr(flowing, 'STEADY_PATHS'))
print(flowing.__file__)
'''


def _git_env() -> dict:
    """os.environ without any GIT_* key (an inherited GIT_DIR must not make
    git read another repository)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _base_archive() -> bytes | None:
    if shutil.which('git') is None:
        return None
    try:
        top = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, check=True, text=True, timeout=60,
                             env=_git_env()).stdout.strip()
        subprocess.run(['git', '-C', top, 'cat-file', '-e', f'{_BASE}^{{commit}}'],
                       capture_output=True, check=True, timeout=60, env=_git_env())
        return subprocess.run(['git', '-C', top, 'archive', _BASE, 'src'],
                              capture_output=True, check=True, timeout=300,
                              env=_git_env()).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@pytest.mark.skipif(shutil.which('git') is None, reason='git not available')
def test_b1_default_path_bitwise_equal_to_the_phase_base(tmp_path):
    """Every default-path output of the edited functions (critical_sigma_a,
    critical_nu_sigma_f, static / harmonic / propagating references,
    state_at_points, point_source_response; one and two groups, reflecting
    and zero_flux faces, open inlet and loop) bitwise equal between the
    base export and the code under test, one BLAS thread in both."""
    arch = _base_archive()
    if arch is None:
        pytest.skip(f'base commit {_BASE} not available (no git work tree, shallow '
                    'checkout, or a git failure)')
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arch, check=True)
    src_now = Path(flowing.__file__).parents[1]
    procs = {}
    for tag, src in (('base', base/'src'), ('now', src_now)):
        dest = tmp_path/f'out-{tag}'
        dest.mkdir()
        env = dict(_git_env(), PYTHONPATH=str(src), TMPDIR=str(tmp_path),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        procs[tag] = subprocess.Popen([sys.executable, '-c', _DUMP, str(dest)], env=env,
                                      cwd=str(tmp_path), stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE)
    lines = {}
    for tag, p in procs.items():
        out, err = p.communicate(timeout=900)
        assert p.returncode == 0, (tag, err.decode()[-3000:])
        lines[tag] = out.decode().split()
    assert Path(lines['base'][-1]).resolve().is_relative_to((base/'src').resolve())
    assert Path(lines['now'][-1]).resolve().is_relative_to(src_now.resolve())
    assert lines['base'][-2] == 'False' and lines['now'][-2] == 'True'   # control
    with np.load(tmp_path/'out-base'/'dump.npz') as zb, \
            np.load(tmp_path/'out-now'/'dump.npz') as zn:
        assert sorted(zb.files) == sorted(zn.files) and len(zb.files) > 80
        for k in zb.files:
            assert zb[k].shape == zn[k].shape and zb[k].tobytes() == zn[k].tobytes(), k


# ==========================================================================
# the reach (owner 2026-10-09: first "record limit, decide in P4c", then
# "Refuse large u in P4b": the P4b-G reach guard)
# ==========================================================================
#
# The steady path loses precision at large fuel speed. Within u = 2e7 cm/s
# (S021 circuits) the roots and fluxes are resolved to <= 6e-10 and 5e-9,
# the precursor densities only to <= 6.5e-7 (test_reach_resolved_*; the
# estimate covers the fluxes only). History (bc56cb1, before the guard;
# owl, SkylakeX, 5e114bb): far beyond, at u >= 1e12, the scan returned
# roots off by up to 0.7 relative and the static reference accepted some of
# them with estimates of 1e-5 to 1e-4 (the refine-2 check compares two
# solves at one sigma_a and cannot see the root's error); the one refusal
# the implementer had recorded (the fast system's static reference at
# 1.6e11) depended on the configuration: at nu_sigma_f = the u = infinity
# critical value it was accepted (estimate 1.1e-4, root 1.6e-7 off). The
# guard (da710ce, card P4b-G) refuses every such call before any det: q =
# eps/min_i loss_i > _MS_REACH_Q = 1e-9, loss_i = 1 - r exp(-lambda_i
# (loop_time_s + L/u)), every family (beta = 0 included), 1 for an open
# inlet or r = 0; the eps u/(lambda L) hypothesis with the loop length
# replaced by the circuit length.

REACH_U = (1e6, 2e6, 1e7, 2e7)


def _reach_check(name: str, u: float) -> None:
    """Measured on owl (SkylakeX), u = 1e6..2e7, worst of the three systems:
    root 6.1e-10, fluxes 4.7e-9 (cell averages and points), currents
    2.1e-8, precursors 6.5e-7 (the fast system at 1e7), estimate 2.8e-8
    (fluxes only: the precursor rows are not in it). Bounds >= 10x above."""
    rec = _finite(name, u)
    st = _static(name, u)
    assert abs(_factor(st, name, u, rec['F_double'])-1.) <= 1e-8, u
    for g, key in ((0, 'phi1'), (1, 'phi2')):
        assert _rel(st['phi0'][g], rec['cells'][key]) <= 1e-7, (u, key)
        assert _rel(st['phi_x'][g], rec['points'][key]) <= 1e-7, (u, key)
        jkey = 'J1' if g == 0 else 'J2'
        assert _rel(st['J_x'][g], rec['points'][jkey]) <= 3e-7, (u, jkey)
    assert _rel(st['C0'][0], rec['cells']['C']) <= 1e-5, u
    assert _rel(st['C_x'][0], rec['points']['C']) <= 1e-5, u
    assert 0. < st['error_estimate'] <= 1e-6, (u, st['error_estimate'])


@pytest.mark.parametrize('name', SYSTEMS)
def test_reach_resolved_at_2e7(name):
    """u = 2e7 cm/s, the top of the recorded resolved range, against the
    finite-u truth (bounds of _reach_check)."""
    _reach_check(name, 2e7)


@full_only
@pytest.mark.parametrize('name, u', [(n, u) for n in SYSTEMS for u in REACH_U])
def test_reach_resolved_full(name, u):
    _reach_check(name, u)


# --------------------------------------------------------------------------
# P4b-G: the reach guard (gates G1-G8 of the card; the test author's own
# closed form and spies; the implementer's drivers are not used)
# --------------------------------------------------------------------------

REACH_Q = 1e-9                        # owner OQ-P4b-G1, "1e-9, all loops"
EPS = 2.0**-52                        # np.finfo(float).eps, exactly
REACH_MSG = 'beyond the reach of the multiple-shooting steady path'


def _q_decimal(u: float, lambdas, length: float, tau, r: float) -> float:
    """q = eps/min_i loss_i, loss_i = 1 - r exp(-lambda_i (tau + L/u)), in
    50-digit decimal on the exact binary values of the doubles given
    (loss_i = 1 for tau None or r = 0; q = eps without families)."""
    from decimal import Decimal as Dd, localcontext
    with localcontext() as ctx:
        ctx.prec = 50
        if not lambdas:
            return EPS
        losses = []
        for lam in lambdas:
            if tau is None or r == 0.:
                losses.append(Dd(1))
                continue
            x = Dd(float(lam))*(Dd(float(tau))+Dd(float(length))/Dd(float(u)))
            losses.append(1-Dd(float(r))*(-x).exp())
        return float(Dd(EPS)/min(losses))


def _u_max(name: str) -> float:
    """The largest accepted S021 speed (tau_L = L_loop/u, r = 1): q = 1e-9
    at lambda T/u = -log(1 - eps/1e-9), T = L_loop + H (decimal)."""
    from decimal import Decimal as Dd, localcontext
    t = ms2g.doubles(name)
    with localcontext() as ctx:
        ctx.prec = 50
        x = -(1-Dd(EPS)/Dd(REACH_Q)).ln()
        return float(Dd(t['lam'])*(Dd(t['L'])+Dd(t['H']))/x)


_ZERO_BETA = {'beta': [0., 0.], 'chi': [1., 0.], 'lambda': 0.01}


def test_g1_bound_against_the_decimal_closed_form():
    """_ms_reach_bound against the decimal closed form within 1e-12, and
    the card's G1 table (its printed digits)."""
    t = ms2g.doubles('thorium')
    lam, H = [t['lam']], t['H']
    um = _u_max('thorium')
    assert abs(um/2.0460e8-1.) < 5e-5
    assert abs(_u_max('bwr')/2.9176e8-1.) < 5e-5 and abs(_u_max('fast')/2.7112e8-1.) < 5e-5
    rows = [((1e7, lam, H, 400./1e7, 1.), 4.8876e-11),
            ((2e8, lam, H, 400./2e8, 1.), 9.7752e-10),
            ((4e8, lam, H, 400./4e8, 1.), 1.9550e-9),
            ((.99*um, lam, H, 400./(.99*um), 1.), 9.900e-10),
            ((1.01*um, lam, H, 400./(1.01*um), 1.), 1.0100e-9),
            ((20., [.0784], 100., 0., 1.), 6.8470e-16),
            ((1e15, lam, H, 400./1e15, .9), 2.2204e-15),
            ((1e15, lam, H, None, 1.), EPS),
            ((1e15, lam, H, 400./1e15, 0.), EPS),
            ((1e15, [], H, 400./1e15, 1.), EPS),
            ((1e8, lam+[.01], H, 400./1e8, 1.), 3.1721e-9),
            ((1e8, lam, H, 400./1e8, 1.), 4.8876e-10),
            ((1e9, lam, H, 0., 1.), 1.14e-8),            # L_loop = 0 (R2)
            ((1e10, lam, H, 4000./1e10, 1.), 7.96e-9),   # L_loop = 4000 cm (R2)
            ((1e9, lam, H, 4000./1e9, 1.), 7.96e-10)]    # (A3)
    for (u, lams, L, tau, r), card in rows:
        got = flowing._ms_reach_bound(u, lams, L, tau, r)
        mine = _q_decimal(u, lams, L, tau, r)
        assert abs(got/mine-1.) <= 1e-12, (u, lams, tau, r, got, mine)
        digits = len(repr(card).split('e')[0].replace('.', '').lstrip('0'))
        assert abs(mine/card-1.) <= 0.6*10.**(1-digits), (u, lams, tau, r, mine, card)
    assert flowing._MS_REACH_Q == REACH_Q


def test_g1_bound_without_floating_point_warnings():
    """r = 0 and the open inlet give loss = 1 directly (no log(0), no
    warning)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert flowing._ms_reach_bound(1e15, [.0649], 300., 1e-13, 0.) == EPS
        assert flowing._ms_reach_bound(1e15, [.0649], 300., None, 1.) == EPS


def test_g1_threshold_is_inclusive(monkeypatch):
    """q = 1e-9 exactly is accepted, the next double refused (G.1)."""
    pre = ms2g.s021_precursors('thorium')
    for q, refused in ((REACH_Q, False), (float(np.nextafter(REACH_Q, 1.)), True)):
        monkeypatch.setattr(flowing, '_ms_reach_bound', lambda *a, _q=q: _q)
        if refused:
            with pytest.raises(ValueError, match=REACH_MSG):
                flowing._ms_reach_guard('x', 1e9, pre, 300., .4, 1.)
        else:
            assert flowing._ms_reach_guard('x', 1e9, pre, 300., .4, 1.) is None


class _Reached(Exception):
    """Raised by the spies when a det, LU or solve is reached."""


def _spies(monkeypatch, exc) -> None:
    def boom(*a, **k):
        raise exc('the multiple-shooting steady system was reached')
    for fn in ('_ms_det_sign', '_ms_steady_nodes', '_ms_steady_system'):
        monkeypatch.setattr(flowing, fn, boom)


def _entry_calls(name: str, u: float, *, tau='loop', r: float = 1., pre=None,
                 regions=None, nsf=None) -> dict:
    """The six multiple-shooting entry calls of card G2 on S021 system
    `name` (zero flux, nu_sigma_f = the u = infinity critical value unless
    given), keyed by the name the refusal must carry."""
    H = _H(name)
    nsf = TRUTH['systems'][name]['uinf']['F_double'] if nsf is None else nsf
    med = ms2g.s021_medium(name, u, nsf)
    pre = ms2g.s021_precursors(name) if pre is None else pre
    tau = ms2g.loop_time(name, u) if tau == 'loop' else tau
    m = mesh.slab_1d(H, 30)
    sig = np.array(med['sigma_a'])
    kw = dict(ZF, steady=MS, regions=regions)
    st = 'static_reference_cell_averages'
    return {
        ('critical_sigma_a', 'critical_sigma_a'): lambda: flowing.critical_sigma_a(
            med, pre, H, tau, r, **kw),
        ('critical_nu_sigma_f', 'critical_sigma_a'): lambda: flowing.critical_nu_sigma_f(
            med, pre, H, tau, r, **kw),
        ('static', st): lambda: flowing.static_reference_cell_averages(
            med, pre, H, tau, r, m, **kw),
        ('static-supplied', st): lambda: flowing.static_reference_cell_averages(
            med, pre, H, tau, r, m, sigma_a=sig, **kw),
        ('static-bracket', st): lambda: flowing.static_reference_cell_averages(
            med, pre, H, tau, r, m, sigma_a=sig, root_bracket=(1.-1e-5, 1.+1e-5), **kw),
        ('propagating', 'propagating_reference_cell_averages'):
            lambda: flowing.propagating_reference_cell_averages(
                med, pre, m, 1., tau, r, {'sigma_a': [0., 1.]}, k=1./(H/2), **kw),
    }


def _check_reach_message(msg: str, entry: str, u: float, pre, length: float, tau,
                         r: float) -> None:
    """G7: the entry point, the keyword, 'precursor', the bound and the
    threshold, the family index and its lambda, u, loop_time_s,
    return_fraction, L and the family's loss, each against the closed form."""
    import re
    lams = [float(p['lambda']) for p in pre]
    q = _q_decimal(u, lams, length, tau, r)
    per = [_q_decimal(u, [lam], length, tau, r) for lam in lams]
    i = int(np.argmax(per))
    assert msg.startswith(f"{entry} (steady='multiple_shooting'): {REACH_MSG}"), msg
    assert 'precursor' in msg and f'{q:.2e} exceeds 1e-09' in msg, msg
    fam = re.search(r'precursor family (\d+) \(lambda = (\S+) /s\) loses only (\S+) of', msg)
    assert fam and int(fam.group(1)) == i, msg
    assert abs(float(fam.group(2))/lams[i]-1.) < 1e-5
    assert abs(float(fam.group(3))/(EPS/per[i])-1.) < 2e-3
    vals = {k: float(v) for k, v in re.findall(
        r'\b(u|loop_time_s|return_fraction|L) = ([-+0-9.e]+)', msg)}
    assert abs(vals['u']/u-1.) < 1e-5 and abs(vals['L']/length-1.) < 1e-5, msg
    assert abs(vals['return_fraction']-r) < 1e-5*max(r, 1.), msg
    assert abs(vals['loop_time_s']-float(tau)) <= 1e-5*abs(float(tau)), msg
    eq = re.search(r'eps/loss = (\S+) exceeds', msg)
    assert eq and abs(float(eq.group(1))/q-1.) < 6e-3


R1_U = (4e8, 1e9, 1e10, 1e11, 1.6e11, 1e12, 1e13, 1e14, 1e15)


@pytest.mark.parametrize('name', SYSTEMS)
def test_g2_refusal_set_r1_before_any_det(name, monkeypatch):
    """R1: every entry point refuses with the reach message, a supplied
    sigma_a with and without root_bracket included, and no det, LU or
    solve runs first (the spies raise AssertionError); G7 on each."""
    _spies(monkeypatch, AssertionError)
    H, pre = _H(name), ms2g.s021_precursors(name)
    for u in R1_U:
        assert _q_decimal(u, [p['lambda'] for p in pre], H, ms2g.loop_time(name, u),
                          1.) > REACH_Q
        for (label, entry), call in _entry_calls(name, u).items():
            with pytest.raises(ValueError, match=REACH_MSG) as ei:
                call()
            _check_reach_message(str(ei.value), entry, u, pre, H, ms2g.loop_time(name, u),
                                 1.)


def test_g2_refusal_set_r2_before_any_det(monkeypatch):
    """R2: thorium with a zero-length loop at 1e9 (q = 1.14e-8), with a
    4000 cm loop at 1e10 (7.96e-9), and with a beta = 0 family of lambda =
    0.01 /s at 1e8 (3.17e-9; thorium alone 4.89e-10 is accepted): the
    family named is the one with the smallest loss, family 1, also when the
    families are listed the other way round (family 0)."""
    _spies(monkeypatch, AssertionError)
    H = _H('thorium')
    pre0 = ms2g.s021_precursors('thorium')
    cases = [(1e9, 0., pre0), (1e10, 4000./1e10, pre0), (1e8, 400./1e8, pre0+[_ZERO_BETA]),
             (1e8, 400./1e8, [_ZERO_BETA]+pre0)]
    for u, tau, pre in cases:
        for (label, entry), call in _entry_calls('thorium', u, tau=tau, pre=pre).items():
            with pytest.raises(ValueError, match=REACH_MSG) as ei:
                call()
            _check_reach_message(str(ei.value), entry, u, pre, H, tau, 1.)
            if len(pre) == 2:
                want = 1 if pre[1] is _ZERO_BETA else 0
                assert f'precursor family {want} (lambda = 0.01 /s)' in str(ei.value)


def test_reach_beyond_the_limit_refuses():
    """R3 (the bc56cb1 strict xfail, converted): at u = 1e12 to 1e15 every
    S021 static reference (nu_sigma_f = the u = infinity critical value)
    refuses with the reach message. History, what the path did before the
    guard (5e114bb, owl SkylakeX; f - 1 of the returned root, estimate):
    thorium 1e12 -6.4e-6 accepted (2.3e-5), 1e13 refused (no det sign
    change across 1 -+ 1e-5), 1e14 +6.2e-5 accepted (8.7e-6), 1e15 +3.25e-2
    accepted (2.5e-5); BWR 1e12 -1.8e-6 (4.9e-5), 1e13 -7.9e-5 (3.7e-5),
    1e14 -4.3e-4 (1.0e-4) accepted, 1e15 refused; fast refused at all four
    (the 1.6e11 row accepted, 1.6e-7 off, estimate 1.1e-4). Now refused
    before any det (q >= 3.4e-6)."""
    for name in SYSTEMS:
        nsf = TRUTH['systems'][name]['uinf']['F_double']
        H = _H(name)
        for u in (1e12, 1e13, 1e14, 1e15):
            with pytest.raises(ValueError, match=REACH_MSG) as ei:
                flowing.static_reference_cell_averages(
                    ms2g.s021_medium(name, u, nsf), ms2g.s021_precursors(name), H,
                    ms2g.loop_time(name, u), 1.0, mesh.slab_1d(H, 30), **ZF, steady=MS)
            _check_reach_message(str(ei.value), 'static_reference_cell_averages', u,
                                 ms2g.s021_precursors(name), H, ms2g.loop_time(name, u), 1.)


# configurations the guard must let through (G3: A2, A3 and the B tests)
A2_U = (50., 1e5, 1e7, 2e7, 1e8, 2e8)


def _a3_cases() -> list:
    """(label, entry-call kwargs for _entry_calls on thorium, u)."""
    out = []
    for u in (1e9, 1e12, 1e15):
        out.append((f'r=0.9 u={u:g}', u, dict(r=.9)))
        out.append((f'open u={u:g}', u, dict(tau=None)))
    out.append(('L_loop=4000 u=1e9', 1e9, dict(tau=4000./1e9)))
    return out


@pytest.mark.parametrize('name', SYSTEMS)
def test_g3_acceptance_set_reaches_the_steady_system(name, monkeypatch):
    """A2 speeds (every entry point): the guard lets the call through to the
    first det or solve (the spies raise _Reached there): 50 cm/s to 2e8
    (q <= 9.8e-10). A3 (thorium): r = 0.9 and the open inlet at 1e9,
    1e12 and 1e15 (q = 2.2e-15 and eps), a 4000 cm loop at 1e9 (7.96e-10)."""
    _spies(monkeypatch, _Reached)
    cases = [(f'u={u:g}', u, {}) for u in A2_U]
    if name == 'thorium':
        cases += _a3_cases()
    for label, u, kw in cases:
        for (entry, _), call in _entry_calls(name, u, **kw).items():
            with pytest.raises(_Reached):
                call()


def test_g3_acceptance_crafted_and_short_loops(monkeypatch):
    """The crafted tau_L = 0 media of B4 (q = 6.8e-16 on 100 cm, 2.0e-15 on
    30 cm) and the two-region slab whose first region is shorter than the
    slab (q from the slab length L, not the first region's: thorium split
    at 150 cm, u = 0.9 u_max, accepted; from 150 cm it would be refused)."""
    _spies(monkeypatch, _Reached)
    for L in (100., 30.):
        assert _q_decimal(20., [.0784], L, 0., 1.) < 1e-14
        with pytest.raises(_Reached):
            flowing.critical_sigma_a(_crafted(.01), _CRAFT_PRE, L, 0., 1., steady=MS)
        with pytest.raises(_Reached):
            flowing.static_reference_cell_averages(
                _crafted(.01), _CRAFT_PRE, L, 0., 1., mesh.slab_1d(L, 10),
                sigma_a=[.01, .01], steady=MS)
    u = .9*_u_max('thorium')
    tau, H = ms2g.loop_time('thorium', u), _H('thorium')
    lam = [ms2g.doubles('thorium')['lam']]
    assert _q_decimal(u, lam, H, tau, 1.) < REACH_Q < _q_decimal(u, lam, H/2, tau, 1.)
    med = ms2g.s021_medium('thorium', u, TRUTH['systems']['thorium']['uinf']['F_double'])
    regions = [dict(x0=0., x1=H/2, medium=med), dict(x0=H/2, x1=H, medium=med)]
    for (entry, _), call in _entry_calls('thorium', u, regions=regions).items():
        with pytest.raises(_Reached):
            call()


def test_g6_threshold_edge_full_calls(monkeypatch):
    """One full static call each side of thorium's u_max: 0.99 u_max
    returns (root within 1e-6 of the u = infinity critical factor 1,
    estimate <= 1e-6), 1.01 u_max refuses before any det."""
    um = _u_max('thorium')
    H, pre = _H('thorium'), ms2g.s021_precursors('thorium')
    nsf = TRUTH['systems']['thorium']['uinf']['F_double']
    lam = [pre[0]['lambda']]
    u = .99*um
    assert _q_decimal(u, lam, H, ms2g.loop_time('thorium', u), 1.) < REACH_Q
    st = flowing.static_reference_cell_averages(
        ms2g.s021_medium('thorium', u, nsf), pre, H, ms2g.loop_time('thorium', u), 1.,
        mesh.slab_1d(H, 30), **ZF, steady=MS)
    assert abs(_factor(st, 'thorium', u, nsf)-1.) <= 1e-6
    assert st['error_estimate'] <= 1e-6
    _spies(monkeypatch, AssertionError)
    u = 1.01*um
    assert _q_decimal(u, lam, H, ms2g.loop_time('thorium', u), 1.) > REACH_Q
    with pytest.raises(ValueError, match=REACH_MSG) as ei:
        flowing.static_reference_cell_averages(
            ms2g.s021_medium('thorium', u, nsf), pre, H, ms2g.loop_time('thorium', u), 1.,
            mesh.slab_1d(H, 30), **ZF, steady=MS)
    _check_reach_message(str(ei.value), 'static_reference_cell_averages', u, pre, H,
                         ms2g.loop_time('thorium', u), 1.)


def test_g4_default_path_never_refuses_for_the_reach():
    """The default path is not guarded: the 1-G default scan at u = 1e12
    returns (card G4: 0.0101432...); the 2-G default scan on S021 thorium
    at 1e12 refuses with its own message, not the reach one (the bitwise
    default path: test_b1_default_path_bitwise_equal_to_the_phase_base)."""
    sa = flowing.critical_sigma_a(dict(ONE_G, u=1e12), ONE_G_PRE, 60., 400./1e12, 1.)
    assert isinstance(sa, float) and abs(sa/0.0101432-1.) < 1e-5
    nsf = TRUTH['systems']['thorium']['uinf']['F_double']
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(ms2g.s021_medium('thorium', 1e12, nsf),
                                 ms2g.s021_precursors('thorium'), _H('thorium'),
                                 ms2g.loop_time('thorium', 1e12), 1., **ZF)
    assert REACH_MSG not in str(ei.value) and 'numerically undetermined' in str(ei.value)


def test_reach_precedence_earlier_errors_win(monkeypatch):
    """Errors of the earlier checks are unchanged (card G.3): with a loop,
    lambda <= 0 is refused by operators.check_precursors at every entry,
    and a negative loop time or a return fraction above 1 by
    loop_transfer's own ValueError (neither is the reach one, which a
    non-positive loss would give); one group under the keyword at u = 1e12
    gets the multigroup message; root_bracket without sigma_a gets its
    own. Retargeted for TASK-20261011-01 B93 (owner 2026-10-11, "Retarget
    the test", R-H1a): critical_sigma_a, critical_nu_sigma_f and the static
    reference now run check_precursors at entry, so their lambda <= 0 rows
    expect its message, as the propagating reference's always did (until
    a43e49f they got loop_transfer's)."""
    _spies(monkeypatch, AssertionError)
    u = 1e12
    lt = 'finite omega, positive decay, nonnegative time, and return_fraction in'
    cp = 'finite nonnegative beta and positive lambda required'
    for lam, tau, r in ((0., 400./u, 1.), (-1., 400./u, 1.), (.0649, -1., 1.),
                        (.0649, 400./u, 1.5)):
        pre = [dict(ms2g.s021_precursors('thorium')[0], **{'lambda': lam})]
        calls = _entry_calls('thorium', u, tau=tau, r=r, pre=pre)
        for (label, entry), call in calls.items():
            with pytest.raises(ValueError) as ei:
                call()
            assert REACH_MSG not in str(ei.value), (label, lam, tau, r, str(ei.value))
            if lam <= 0.:                   # check_precursors refuses lambda first
                assert str(ei.value) == cp, (label, lam, tau, r, str(ei.value))
            else:
                assert lt in str(ei.value), (label, lam, tau, r, str(ei.value))
    m = mesh.slab_1d(60., 12)
    one, tau1 = dict(ONE_G, u=u), 400./u
    assert _q_decimal(u, [ONE_G_PRE[0]['lambda']], 60., tau1, 1.) > REACH_Q
    for call in (lambda: flowing.critical_sigma_a(one, ONE_G_PRE, 60., tau1, 1., steady=MS),
                 lambda: flowing.critical_nu_sigma_f(one, ONE_G_PRE, 60., tau1, 1.,
                                                     steady=MS),
                 lambda: flowing.static_reference_cell_averages(one, ONE_G_PRE, 60., tau1, 1.,
                                                                m, steady=MS),
                 lambda: flowing.propagating_reference_cell_averages(
                     one, ONE_G_PRE, m, 1., tau1, 1., {'sigma_a': 1e-3}, steady=MS)):
        with pytest.raises(ValueError, match=r'multigroup \(G >= 2\)'):
            call()
    H = _H('thorium')
    med = ms2g.s021_medium('thorium', u, TRUTH['systems']['thorium']['uinf']['F_double'])
    pre, tau = ms2g.s021_precursors('thorium'), ms2g.loop_time('thorium', u)
    mh = mesh.slab_1d(H, 30)
    for call in (lambda: flowing.static_reference_cell_averages(
                     med, pre, H, tau, 1., mh, root_bracket=(1., 1.), **ZF, steady=MS),
                 lambda: flowing.propagating_reference_cell_averages(
                     med, pre, mh, 1., tau, 1., {'sigma_a': [0., 1.]},
                     root_bracket=(1., 1.), **ZF, steady=MS)):
        with pytest.raises(ValueError, match='root_bracket goes with a supplied sigma_a'):
            call()


_A_BASE = 'cc7b080'        # the parent of da710ce (P4b-G's base)

_DUMP_A = r"""
import json, sys
from pathlib import Path
import numpy as np
tests, dest, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(tests))
import exact_ms_2g as ms2g
from msrnoise import flowing, mesh
T = json.loads((tests/'fixtures'/'ms_2g_references.json').read_text())
ZF = dict(left='zero_flux', right='zero_flux', steady='multiple_shooting')
out, msgs = {}, {}
def put(tag, fn):
    try:
        d = fn()
    except ValueError as e:
        msgs[tag] = str(e)
        return
    if isinstance(d, tuple):
        d = dict(enumerate(d))
    for k, v in d.items():
        if v is not None and k != 'source_inlet':
            out['%s/%s' % (tag, k)] = np.asarray(v, dtype=complex)
def static(name, u, tau='loop', r=1.):
    H = ms2g.doubles(name)['H']
    nsf = T['systems'][name]['uinf']['F_double']
    tau = ms2g.loop_time(name, u) if tau == 'loop' else tau
    return lambda: flowing.static_reference_cell_averages(
        ms2g.s021_medium(name, u, nsf), ms2g.s021_precursors(name), H, tau, r,
        mesh.slab_1d(H, 60), x=ms2g.points(name), **ZF)
full = which == 'full'
for name in ms2g.SYSTEMS:
    H = ms2g.doubles(name)['H']
    for u in ((50., 1e5, 1e7, 2e7, 1e8, 2e8) if full else (50., 1e7, 2e8)):
        put('%s/static/%g' % (name, u), static(name, u))
    nsf = T['systems'][name]['uinf']['F_double']
    if full or name == 'thorium':
        put('%s/prop/50' % name, lambda: flowing.propagating_reference_cell_averages(
            ms2g.s021_medium(name, 50., nsf), ms2g.s021_precursors(name), mesh.slab_1d(H, 30),
            1., ms2g.loop_time(name, 50.), 1., {'sigma_a': [0., 1.]}, k=1./(H/2),
            x=ms2g.points(name), **ZF))
    if full:
        for u in (50., 1e7):
            put('%s/nsf/%g' % (name, u), lambda: flowing.critical_nu_sigma_f(
                ms2g.s021_medium(name, u, nsf), ms2g.s021_precursors(name), H,
                ms2g.loop_time(name, u), 1., **ZF))
a3 = [(1e9, 'loop', .9), (1e15, 'loop', .9), (1e12, None, 1.), (1e9, 4000./1e9, 1.)]
if full:
    a3 += [(1e12, 'loop', .9), (1e9, None, 1.), (1e15, None, 1.)]
for u, tau, r in a3:
    put('thorium/a3/%g/%s/%g' % (u, tau, r), static('thorium', u, tau, r))
craft = dict(D=[1., 1.], v=[2.2e5, 1.1e4], sigma_a=[.02, .02], nu_sigma_f=[.06, .021],
             u=20., scatter=[[0., 0.], [.01, 0.]], chi_prompt=[1., 0.])
cpre = [{'beta': [0., .95], 'chi': [0., 1.], 'lambda': .0784}]
for L in ((100., 30.) if full else (100.,)):
    put('craft/%g' % L, lambda: flowing.critical_sigma_a(craft, cpre, L, 0., 1.,
                                                          steady='multiple_shooting'))
np.savez(dest/'dump.npz', **out)
(dest/'msgs.json').write_text(json.dumps(msgs, sort_keys=True))
print(hasattr(flowing, '_MS_REACH_Q'))
print(flowing.__file__)
"""


def _archive(commit: str) -> bytes | None:
    if shutil.which('git') is None:
        return None
    try:
        top = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, check=True, text=True, timeout=60,
                             env=_git_env()).stdout.strip()
        subprocess.run(['git', '-C', top, 'cat-file', '-e', f'{commit}^{{commit}}'],
                       capture_output=True, check=True, timeout=60, env=_git_env())
        return subprocess.run(['git', '-C', top, 'archive', commit, 'src'],
                              capture_output=True, check=True, timeout=300,
                              env=_git_env()).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@pytest.mark.skipif(shutil.which('git') is None, reason='git not available')
def test_g3_accepted_results_bitwise_equal_to_the_guard_base(tmp_path):
    """G3 A2/A3: the guard is a pure pre-check. Every returned array of the
    accepted calls (S021 static references at u = 50, 1e7 and 2e8, the
    thorium propagating reference at 50; thorium with r = 0.9 at 1e9 and
    1e15, an open inlet at 1e12, a 4000 cm loop at 1e9; the crafted
    tau_L = 0 medium) bitwise equal between cc7b080 and the code under test,
    and no refusal message differs (one BLAS thread in both). The full A2
    set (u = 50 to 2e8, critical_nu_sigma_f at 50 and 1e7, every system's
    propagating reference) and A3 set with MSRNOISE_P4B_FULL=1."""
    arch = _archive(_A_BASE)
    if arch is None:
        pytest.skip(f'base commit {_A_BASE} not available (no git work tree, shallow '
                    'checkout, or a git failure)')
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arch, check=True)
    src_now = Path(flowing.__file__).parents[1]
    procs = {}
    for tag, src in (('base', base/'src'), ('now', src_now)):
        dest = tmp_path/f'out-{tag}'
        dest.mkdir()
        env = dict(_git_env(), PYTHONPATH=str(src), TMPDIR=str(tmp_path),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        procs[tag] = subprocess.Popen(
            [sys.executable, '-c', _DUMP_A, str(Path(__file__).parent), str(dest),
             'full' if FULL else 'ci'], env=env, cwd=str(tmp_path),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = {}
    for tag, p in procs.items():
        out, err = p.communicate(timeout=1800)
        assert p.returncode == 0, (tag, err.decode()[-3000:])
        lines[tag] = out.decode().split()
    assert Path(lines['base'][-1]).resolve().is_relative_to((base/'src').resolve())
    assert Path(lines['now'][-1]).resolve().is_relative_to(src_now.resolve())
    assert lines['base'][-2] == 'False' and lines['now'][-2] == 'True'   # control
    mb = json.loads((tmp_path/'out-base'/'msgs.json').read_text())
    mn = json.loads((tmp_path/'out-now'/'msgs.json').read_text())
    assert mb == mn
    assert not any(REACH_MSG in v for v in mn.values())
    with np.load(tmp_path/'out-base'/'dump.npz') as zb, \
            np.load(tmp_path/'out-now'/'dump.npz') as zn:
        assert sorted(zb.files) == sorted(zn.files) and len(zb.files) > 60
        for k in zb.files:
            assert zb[k].shape == zn[k].shape and zb[k].tobytes() == zn[k].tobytes(), k


# ==========================================================================
# opt-in: the truths recomputed
# ==========================================================================

@full_only
@pytest.mark.parametrize('key', [k for k in B2_KEYS if k != 'thorium'])
def test_b2_decimal_truth_recomputed(key):
    """The B2 shipped-medium roots from tests/exact_flowing.py (60-digit
    decimal transfer matrix), live, against the fixture."""
    med, pre, L, tau, faces, rec = _b2_setup(key)
    bc = (faces['left'], faces['right'])
    f = ef.slab_critical_scale([(0., L, med)], pre, tau, 1.0, float(rec['f']), prec=60,
                               rel=1e-6, bc=bc)
    assert abs(float(f)/float(rec['f'])-1.) < 1e-25


@full_only
def test_fixture_regenerates(tmp_path):
    """tests/fixtures/make_ms_2g_references.py (about 25 minutes) reproduces
    the fixture; needs mpmath in this interpreter."""
    try:
        import mpmath  # noqa: F401
    except ImportError:
        pytest.skip('mpmath is not importable here: regenerate with '
                    'python3 tests/fixtures/make_ms_2g_references.py <out.json>')
    out = tmp_path/'ms_2g_references.json'
    gen = Path(__file__).parent/'fixtures'/'make_ms_2g_references.py'
    subprocess.run([sys.executable, str(gen), str(out)], check=True, timeout=7200,
                   env=dict(_git_env(), TMPDIR=str(tmp_path)), capture_output=True)
    assert json.loads(out.read_text()) == TRUTH
