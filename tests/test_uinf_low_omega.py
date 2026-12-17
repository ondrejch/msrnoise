"""TASK-20261023-01 P2: the near-critical low-frequency guard of the
``msrnoise.uinf`` dynamic responses (backlog B117).

The guard (feat 386f714) repeats the refine-1 solve with nu_sigma_f scaled
by 1 + 2**-32 (the propagating forcing: only its dynamic block A_omega) and
refuses when 100 eps S > 1e-6 or S is not finite, after the existing
estimate refusal. The tests here are derived from the card's P2 rule,
preregistered rows A-G and gates G2.1-G2.4 and G2.6, not from the
implementation:

* G2.1 (rule): white-box threshold tests with a monkeypatched S (exactly
  1e-6 accepted, just above refused, inf and NaN refused), the refusal
  message word for word for both kinds, and the estimate refusal first.
* G2.2 (predictions): every preregistered row outside the 0.5-2 S_max band
  decides as predicted, through point_source_response, green_function (A
  and C rows) and propagating_reference_cell_averages (F), and every row
  accepted at the base and refused at the tip names the new guard.
* G2.3 (S accuracy): the module's S against S_exact from the 160-digit
  tests/exact_uinf.py, same definition and rows, within 5 %, at the card's
  six rows.
* G2.4 (bound): every accepted row's error against the exact solve of the
  input doubles is at most max(error_estimate, 100 eps S), per component,
  worst component.
* G2.6 (cost): a guarded point source and propagating call within the U8
  cost budget; the test_uinf.py wall-time ratio against f8169b5 is measured
  by the test author and reported in the hand-off (the suite cannot know
  the base time). The two calls run in the default suite; their wall-clock
  bounds only with MSRNOISE_UINF_COST=1, as U8 (B151; owner decision
  2026-10-28, "Opt-in like U8").
* The card's white-box mutant rows: UM-L4 (the step), UM-L5 (nu_sigma_f
  scaled, not sigma_a), UM-L6 (the refine-1 layout and its rate), UM-L11
  (the propagating steady state), and the implementer's IM-L1..IM-L6;
  UM-L1..UM-L3, UM-L7..UM-L10 and UM-L12 are also killed here (the kill
  matrix is the test author's 00runs/ scratch record).

The module carries no permanent ``kernel_sensitive`` marker, so the
reviewed eight-module set of ``scripts/kernel_set.py`` and
``tests/test_tiers.py`` stays as reviewed. The gate's both-kernel duty is
run through
``scripts/run_cross.py --trigger new-roundoff-check --touched
tests/test_uinf_low_omega.py``, which puts this module into the trigger-(b)
union. The G2.2 decisions were identical on the native and Haswell kernels
in the test author's runs and in the implementer's predictions; the module
was run natively and with ``OPENBLAS_CORETYPE=Haswell`` as the P2 evidence.

The truths are read from tests/fixtures/uinf_low_omega_references.json,
written by tests/fixtures/make_uinf_low_omega_references.py with mpmath at
160 digits (this module imports no mpmath). The row's
nu_sigma_f is the card's ``uinf.critical_nu_sigma_f`` value with its scan
started from the bare F0 (the fixture's ``f0`` field), recorded in the
fixture and locked bitwise by test_row_inputs_are_the_critical_values so
the truth is computed at the exact doubles the module is given; for the
propagating row the fixture also records the scan factor the module lands
on (the truth is the exact solve at that factor). The fixture's ``base``
record holds f8169b5's own decisions at every checked frequency (the
generator runs a scratch copy of the base uinf): a row the base accepted
and the tip refuses must name the new guard, while one the base refused
keeps the estimate's message. Every row's critical scan starts from the
card's bare zero-flux value F0 = (D1 B^2 + Sigma_1)(D2 B^2 + Sigma_2)/
Sigma_R, B = pi/H (tests/exact_ms_2g.bare_F0): on this host the base
accepts A at 1e-10 with estimate 7.5031e-4, as the card records, so the
new-guard attribution is A at 1e-8, 1e-9 and 1e-10, C and D at 1e-6, and
F at 1e-8.

MSRNOISE_GUARDS_FULL=1 adds a heavier but redundant frequency sweep per row
(the default set already exercises every gate).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

from msrnoise import uinf
from msrnoise.mesh import slab_1d

import exact_ms_2g as ms2g

FIXTURE = Path(__file__).parent / 'fixtures' / 'uinf_low_omega_references.json'
REF = json.loads(FIXTURE.read_text())
ROWS = REF['rows']
FULL = os.environ.get('MSRNOISE_GUARDS_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_GUARDS_FULL=1')
# G2.6's wall-clock bounds, opt-in with U8's variable (tests/test_uinf.py;
# owner decision 2026-10-28 on TASK-20261023-01, "Opt-in like U8")
UINF_COST = os.environ.get('MSRNOISE_UINF_COST') == '1'
uinf_cost_only = pytest.mark.skipif(not UINF_COST,
    reason='G2.6 wall-clock bounds: opt-in (MSRNOISE_UINF_COST=1) as U8; wall time flakes under host load '
           '(B151; owner decision 2026-10-28, "Opt-in like U8")')

EPS = np.finfo(float).eps
TOL = 1e-6                 # _LOWW_TOL
C_GUARD = 100.0            # _LOWW_C
H = 2.0**-32               # the guard's step
S_MAX = TOL / (C_GUARD * EPS)          # 45035996.27370496
PROP_FORCING = {'sigma_a': [0.0, 1.0]}

# The card's preregistered predictions (P2, "Preregistered sets"). 'band':
# 0.5 S_max <= S <= 2 S_max, either decision passes; the record says which.
PREREG = {
    'A': {1.0: 'accepted', 1e-3: 'accepted', 1e-6: 'band',
          1e-8: 'refused', 1e-9: 'refused', 1e-10: 'refused'},
    'B': {1e4: 'accepted', 1.0: 'accepted', 0.03: 'accepted', 1e-3: 'accepted'},
    'C': {1.0: 'accepted', 0.1: 'accepted', 1e-3: 'band', 1e-6: 'refused'},
    'D': {1e-3: 'accepted', 1e-6: 'refused'},
    'E': {1e4: 'accepted', 1e-3: 'accepted'},
    'F': {0.1: 'accepted', 1.0: 'accepted', 7.0: 'accepted', 1e-8: 'refused'},
    'G': {0.0: 'accepted'},
}
# The base decisions are the fixture's own f8169b5 runs (the generator's
# child): a row it accepted and the tip refuses must name the new guard; a
# row it refused too keeps the estimate's message. With the card's bare
# start the base accepts every row's checked frequency, A at 1e-10
# included (estimate 7.5031e-4), so every refused row is attributable to
# the new guard.
BASE = REF['base']

# the card's G2.3 rows
G23 = [('A', 1e-3), ('A', 1e-6), ('B', 1.0), ('C', 0.1), ('D', 1e-3),
       ('F', 0.1)]


# ==========================================================================
# the rows
# ==========================================================================

def _rec(rid: str) -> dict:
    return ROWS[rid]


def _H(rid: str) -> float:
    return float(ms2g.doubles(_rec(rid)['system'])['H'])


def _xs(rid: str) -> np.ndarray:
    return np.asarray(_rec(rid)['x'], dtype=float)


def _faces(rid: str) -> dict:
    left, right = _rec(rid)['faces']
    return dict(left=left, right=right)


def _precursors(rid: str) -> list[dict]:
    rec = _rec(rid)
    t = ms2g.doubles(rec['system'])
    beta = t['beta'] if rec['beta'] is None else float(rec['beta'])
    return [{'beta': [beta, beta], 'chi': [1.0, 0.0], 'lambda': t['lam']}]


def _medium(rid: str) -> dict:
    rec = _rec(rid)
    med = ms2g.s021_medium(rec['system'], 1.0, rec['nsf'][1])
    med['nu_sigma_f'] = list(rec['nsf'])
    return med


def _bare_f0(name: str) -> float:
    """The card's bare zero-flux critical F0 = (D1 B^2 + Sigma_1)
    (D2 B^2 + Sigma_2)/Sigma_R, B = pi/H, in double: the 1e-12 check of the
    fixture's mpmath-rounded f0 (the scan start)."""
    t = ms2g.doubles(name)
    B2 = (math.pi/t['H'])**2
    return (t['D1']*B2 + t['S1'])*(t['D2']*B2 + t['S2'])/t['SR']


def _call(rid: str, omega: float, entry: str = 'point', factor=None):
    """The row's call through the named entry point."""
    rec = _rec(rid)
    med, pre = _medium(rid), _precursors(rid)
    Hh, xs = _H(rid), _xs(rid)
    faces = _faces(rid)
    if entry == 'point':
        return uinf.point_source_response(
            med, pre, Hh, rec['loop'], xs, rec['x0'], float(omega),
            group=rec['group'], **faces)
    if entry == 'green':
        return uinf.green_function(
            med, pre, Hh, rec['loop'], xs, rec['x0'], float(omega),
            form='D', group=rec['group'], **faces)
    if entry == 'prop':
        kw = {} if factor is None else {'nu_sigma_f_factor': float(factor)}
        return uinf.propagating_reference_cell_averages(
            med, pre, slab_1d(Hh, REF['meta']['n_cells']), float(omega),
            rec['loop'], dict(PROP_FORCING), k=float(omega) / 150.0, x=xs,
            **faces, **kw)
    raise AssertionError(entry)


def _spy_s(monkeypatch) -> list:
    """Capture every S the module's guard helper returns (wraps it)."""
    seen: list = []
    orig = uinf._fission_sensitivity

    def wrapped(base, pert, h):
        value = orig(base, pert, h)
        seen.append(value)
        return value
    monkeypatch.setattr(uinf, '_fission_sensitivity', wrapped)
    return seen


def _c(pairs) -> np.ndarray:
    return np.array([complex(re, im) for re, im in pairs], dtype=complex)


def _rel(a, b) -> float:
    """max|a - b| / max|b| (abs-max denominator, AGENTS.md)."""
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    den = float(np.abs(b).max()) if b.size else 0.0
    if den == 0.0:
        return 0.0 if not np.any(a) else float('inf')
    return float(np.abs(a-b).max()/den)


def _truth_error(rid: str, omega: float, got: dict) -> float:
    """The G2.4 error: worst component of phi_g, J_g (or the cell averages)
    and C against the exact base solve, each relative to its own maximum."""
    base = _rec(rid)['omega'][repr(float(omega))]['base']
    worst = 0.0
    if _rec(rid)['kind'] == 'point':
        for g, row in enumerate(base['phi']):
            worst = max(worst, _rel(np.asarray(got['phi'])[g], _c(row)))
        for g, row in enumerate(base['J']):
            worst = max(worst, _rel(np.asarray(got['J'])[g], _c(row)))
        got_c = np.asarray(got['C'], dtype=complex)
        for i, cv in enumerate(base['C']):
            row = got_c[i] if got_c.ndim == 2 else got_c
            worst = max(worst, _rel(row, np.full(np.shape(row), complex(*cv))))
    else:
        for g, row in enumerate(base['phi_cells']):
            worst = max(worst, _rel(np.asarray(got['phi'])[g], _c(row)))
        got_c = np.asarray(got['C'], dtype=complex).ravel()
        for i, cv in enumerate(base['C']):
            worst = max(worst, _rel([got_c[i]], [complex(*cv)]))
    return worst


# ==========================================================================
# the fixture and its inputs
# ==========================================================================

def test_fixture_self_checks():
    """The fixture's own checks: every row is critical where the truth
    solves (G excepted: its subcritical source problem has no sign change),
    the ODE and current residuals are at the 160-digit floor, the 200-digit
    reruns agree, and the base record covers every checked frequency."""
    assert REF['meta']['dps'] == 160 and REF['meta']['h'] == H
    assert 'bare_F0' in REF['meta']['nsf_start'], REF['meta']['nsf_start']
    for rid, rec in ROWS.items():
        assert rec['f0'] > 0., rid
        assert rec['criticality']['sign_change'] is (rid != 'G'), rid
        for w in rec['omega']:
            assert rec['omega'][w]['base'] is not None, (rid, w)
    for rid in ('A', 'F'):
        for key, value in ROWS[rid]['checks'].items():
            assert value < 1e-100, (rid, key, value)
    for rid, rec in ROWS.items():
        for key, value in rec.items():
            if key.startswith('dps200_rel_'):
                assert value < 1e-12, (rid, key, value)
        for w in PREREG[rid]:
            assert repr(float(w)) in BASE[rid], (rid, w)
        assert set(BASE[rid]) == {repr(float(w)) for w in PREREG[rid]}, rid


def test_row_inputs_are_the_critical_values():
    """The fixture's nu_sigma_f is the card's row input: the module's
    critical value with the scan started from the bare F0 (the fixture's
    f0, checked against the card's formula to 1e-12), bitwise; for the
    propagating row its scan factor on the critical medium is the factor
    the truth uses."""
    for rid, rec in ROWS.items():
        name = rec['system']
        f0 = float(rec['f0'])
        formula = _bare_f0(name)
        assert abs(f0/formula - 1.0) <= 1e-12, (rid, f0, formula)
        base = ms2g.s021_medium(name, 1.0, f0)
        res = uinf.critical_nu_sigma_f(base, _precursors(rid), _H(rid),
                                       rec['loop'], **_faces(rid))
        nsf = [float(v) for v in (res[1] if isinstance(res, tuple) else [res])]
        assert nsf == rec['nsf_critical'], rid
        if rec['kind'] == 'prop':
            res2 = uinf.critical_nu_sigma_f(_medium(rid), _precursors(rid),
                                            _H(rid), rec['loop'], **_faces(rid))
            factor = float(res2[0] if isinstance(res2, tuple) else 1.0)
            assert factor == rec['factor'], rid


# ==========================================================================
# G2.1: the rule
# ==========================================================================

@pytest.mark.parametrize('entry,rid,omega', [('point', 'A', 1.0),
                                             ('prop', 'F', 1.0)])
def test_g21_threshold_and_non_unity(entry, rid, omega, monkeypatch):
    """e_S exactly 1e-6 is accepted, just above refused, S = inf and NaN
    refused (UM-L9's >= and IM-L4's NaN both show)."""
    for S, accepted in ((S_MAX, True),
                        (np.nextafter(S_MAX, np.inf), False),
                        (float('inf'), False),
                        (float('nan'), False)):
        rec_value = S
        monkeypatch.setattr(uinf, '_fission_sensitivity',
                            lambda *a, _S=rec_value: _S)
        if accepted:
            _call(rid, omega, entry)
        else:
            with pytest.raises(ValueError, match=r'too close to criticality'):
                _call(rid, omega, entry)


def _message(kind: str, omega: float, S: float, err: float) -> str:
    """The card's item-4 text (with the uinf.<function>: prefix)."""
    e = C_GUARD*EPS*S
    return (f'the {kind} at omega = {omega:g} rad/s is too close to '
            'criticality to be resolved in double precision: its '
            'sensitivity to the fission rate '
            f"is S = {S:.3e} (each component's change relative to its own "
            'maximum when nu_sigma_f is scaled by 1 + 2^-32, divided by '
            '2^-32), so the rounding of the coefficients and of the solve '
            'can move it by up to '
            f'{C_GUARD:g} x eps x S = {e:.2e}, above {TOL:.0e}, which the '
            f'segment-halving estimate ({err:.1e}) does not see; raise '
            'omega or move the medium away from criticality: refused')


@pytest.mark.parametrize('entry,rid,omega,fn,kind', [
    ('point', 'A', 1.0, 'point_source_response', 'point-source response'),
    ('prop', 'F', 1.0, 'propagating_reference_cell_averages',
     'propagating-forcing response')])
def test_g21_message_exact(entry, rid, omega, fn, kind, monkeypatch):
    """The refusal message equals the card's text with the row's numbers
    (both kinds; the estimate is the accepted call's own value)."""
    monkeypatch.setattr(uinf, '_fission_sensitivity', lambda *a: 0.0)
    err = _call(rid, omega, entry)['error_estimate']
    S = np.nextafter(S_MAX, np.inf)
    monkeypatch.setattr(uinf, '_fission_sensitivity', lambda *a: S)
    with pytest.raises(ValueError) as ei:
        _call(rid, omega, entry)
    assert str(ei.value) == f'uinf.{fn}: ' + _message(kind, omega, S, err)


@pytest.mark.parametrize('entry,rid,omega', [('point', 'A', 1.0),
                                             ('prop', 'F', 1.0)])
def test_g21_estimate_refusal_first(entry, rid, omega, monkeypatch):
    """The existing estimate refusal still comes first: err > 1e-3 with
    S = inf raises the 'numerically undetermined' message (UM-L8 fails)."""
    d = np.nextafter(1e-3/1.25, np.inf)
    monkeypatch.setattr(uinf, '_component_discrepancy', lambda a, b: d)
    monkeypatch.setattr(uinf, '_fission_sensitivity', lambda *a: float('inf'))
    with pytest.raises(ValueError) as ei:
        _call(rid, omega, entry)
    msg = str(ei.value)
    assert 'numerically undetermined' in msg, msg
    assert 'too close to criticality' not in msg, msg


# ==========================================================================
# G2.2: the preregistered decisions
# ==========================================================================

DECISIONS = [(rid, w, 'point') for rid, row in PREREG.items()
             for w in row if ROWS[rid]['kind'] == 'point']
DECISIONS += [(rid, w, 'green') for rid in ('A', 'C') for w in PREREG[rid]]
DECISIONS += [(rid, w, 'prop') for rid, row in PREREG.items()
              if ROWS[rid]['kind'] == 'prop' for w in row]


@pytest.mark.parametrize('rid,omega,entry', DECISIONS)
def test_g22_predictions(rid, omega, entry):
    """Every row outside the band decides as predicted; a refusal at a row
    the base accepted names the new guard (the base decisions are the
    fixture's f8169b5 runs), and a row the base refused keeps the
    estimate's message."""
    key = repr(float(omega))
    base = BASE[rid][key]
    pred = PREREG[rid][omega]
    if pred == 'band':
        try:
            _call(rid, omega, entry)
        except ValueError as e:
            if base['accepted']:
                assert 'too close to criticality' in str(e), (rid, omega, e)
        return
    if pred == 'accepted':
        assert base['accepted'], (rid, omega, base)
        _call(rid, omega, entry)
        return
    with pytest.raises(ValueError) as ei:
        _call(rid, omega, entry)
    msg = str(ei.value)
    if base['accepted']:
        assert 'too close to criticality' in msg, (rid, omega, base, msg)
    else:
        assert base['kind'] == 'undetermined', (rid, omega, base)
        assert 'numerically undetermined' in msg, (rid, omega, base, msg)


def test_propagating_row_factor_matches_the_fixture():
    """The propagating row's scan returns the factor its truth was solved
    at (the fixture's exact solve is at that double)."""
    r = _call('F', 1.0, 'prop')
    assert r['nu_sigma_f_factor'] == ROWS['F']['factor']


# ==========================================================================
# G2.3: S against the exact definition
# ==========================================================================

@pytest.mark.parametrize('rid,omega', G23)
def test_g23_s_accuracy(rid, omega, monkeypatch):
    """The module's S against S_exact (160 digits, the same rows and
    columns, the propagating one with the dynamic-only factor) within 5 %
    (UM-L4's coarse h and UM-L5's sigma_a scaling both show)."""
    seen = _spy_s(monkeypatch)
    _call(rid, omega, 'prop' if ROWS[rid]['kind'] == 'prop' else 'point')
    assert len(seen) == 1, (rid, omega, seen)
    exact = float(ROWS[rid]['omega'][repr(float(omega))]['S_exact'])
    assert abs(seen[0]/exact - 1.0) <= 0.05, (rid, omega, seen[0], exact)


# ==========================================================================
# G2.4: the bound on accepted results
# ==========================================================================

def _all_truth_rows() -> list:
    return [(rid, float(w)) for rid, rec in ROWS.items() for w in rec['omega']]


@pytest.mark.parametrize('rid,omega', _all_truth_rows())
def test_g24_accepted_bound(rid, omega, monkeypatch):
    """Every accepted row's exact error is at most max(error_estimate,
    100 eps S), per component, worst component; the band rows may decide
    either way."""
    seen = _spy_s(monkeypatch)
    entry = 'prop' if ROWS[rid]['kind'] == 'prop' else 'point'
    try:
        got = _call(rid, omega, entry)
    except ValueError as e:
        assert PREREG[rid][omega] == 'band', (rid, omega, str(e))
        return
    assert seen, (rid, omega)
    S = seen[-1]
    bound = max(float(got['error_estimate']), C_GUARD*EPS*S)
    err = _truth_error(rid, omega, got)
    assert err <= bound, (rid, omega, err, bound, got['error_estimate'], S)


# ==========================================================================
# G2.6: cost
# ==========================================================================

def test_g26_guarded_calls_run(monkeypatch):
    """G2.6's two guarded calls in the default suite, untimed: the point
    source (row A at 1 rad/s) and the propagating call (row F at 0.1 rad/s)
    pass through the guard and are accepted (the timing is
    test_g26_guarded_call_cost, opt-in)."""
    seen = _spy_s(monkeypatch)
    got = _call('A', 1.0, 'point')
    assert len(seen) == 1 and np.all(np.isfinite(got['phi']))
    got = _call('F', 0.1, 'prop')
    assert len(seen) == 2 and np.all(np.isfinite(got['phi']))
    assert all(math.isfinite(s) and C_GUARD*EPS*s <= TOL for s in seen), seen


@uinf_cost_only
def test_g26_guarded_call_cost():
    """A guarded point source keeps U8's 0.5 s and a guarded propagating
    call stays under 5 s (measured 0.02-0.25 s at 6 threads). Opt-in as U8
    (MSRNOISE_UINF_COST=1; owner decision 2026-10-28, "Opt-in like U8", after
    0.749 s at load 45-55 on owl's Haswell leg of gateway P3b)."""
    t = time.perf_counter()
    _call('A', 1.0, 'point')
    assert time.perf_counter()-t <= 0.5
    t = time.perf_counter()
    _call('F', 0.1, 'prop')
    assert time.perf_counter()-t <= 5.0


# ==========================================================================
# white-box mutant rows
# ==========================================================================

def test_step_tolerance_and_cost_are_the_card_values():
    """The card's constants: h = 2**-32, C = 100, TOL = 1e-6 (UM-L4's coarse
    step and UM-L3's threshold both start by moving one of these)."""
    assert uinf._LOWW_H == 2.0**-32
    assert uinf._LOWW_C == 100.0
    assert uinf._LOWW_TOL == 1e-6
    assert S_MAX == 1e-6/(100.0*EPS)


def test_point_s_perturbs_nu_sigma_f_not_sigma_a(monkeypatch):
    """The perturbed point solve scales nu_sigma_f by 1 + h (the _a factor),
    leaving the medium's sigma_a unchanged (UM-L5's white-box row)."""
    seen: list = []
    orig = uinf._a

    def spy(m, factor, omega):
        seen.append((float(factor), float(omega),
                     tuple(float(v) for v in np.atleast_1d(m['p']['sigma_a']))))
        return orig(m, factor, omega)
    monkeypatch.setattr(uinf, '_a', spy)
    _call('A', 1.0, 'point')
    t = ms2g.doubles(_rec('A')['system'])
    sa = (t['sa1'], t['sa2'])
    assert sum(1 for f, w, s in seen if f == 1.0+H and w == 1.0) == 1, seen
    assert all(s == sa for f, w, s in seen), seen


def test_metric_is_the_card_rule(monkeypatch):
    """S = D(a', a)/h with D the per-column max|change| / max|base|, worst
    column; the denominator is the base's maximum (IM-L1) and a non-finite
    or base-vanishing column is inf."""
    assert uinf._fission_sensitivity(np.array([[1.0+0j]]),
                                     np.array([[1.5+0j]]), H) == 0.5/H
    base = np.array([[1.0+0j, 1.0+0j], [1.0+0j, 1.0+0j]])
    pert = np.array([[1.5+0j, 1.0+0j], [2.5+0j, 1.0+0j]])
    assert uinf._fission_sensitivity(base, pert, H) == 1.5/H
    assert uinf._fission_sensitivity(np.array([[np.nan]]), np.array([[1.0+0j]]),
                                     H) == float('inf')
    assert uinf._fission_sensitivity(np.array([[1.0+0j]]), np.array([[np.inf]]),
                                     H) == float('inf')
    assert uinf._fission_sensitivity(np.zeros((1, 1)), np.ones((1, 1)), H) \
        == float('inf')
    assert uinf._fission_sensitivity(np.zeros((1, 2)), np.zeros((1, 2)), H) == 0.0


def test_point_perturbed_solve_uses_the_refine1_layout(monkeypatch):
    """The guard's point-source solve is refine 1 on the base solve's own
    rate, passed explicitly (UM-L6, IM-L2, IM-L3)."""
    calls: list = []
    orig = uinf._system

    def spy(m, factor, omega, refine=1, x0=None, rate=None):
        sysm = orig(m, factor, omega, refine, x0=x0, rate=rate)
        calls.append(dict(factor=float(factor), refine=int(refine), x0=x0,
                          rate=rate,
                          rates=None if sysm is None else list(sysm['rates'])))
        return sysm
    monkeypatch.setattr(uinf, '_system', spy)
    _call('A', 1.0, 'point')
    rec = _rec('A')
    base = [c for c in calls if c['factor'] == 1.0 and c['x0'] == rec['x0']
            and c['refine'] == 1]
    assert len(base) == 1, calls
    base_rate = base[0]['rates'][0]
    pert = [c for c in calls if c['factor'] == 1.0+H]
    assert len(pert) == 1, calls
    assert pert[0]['refine'] == 1, pert[0]
    assert pert[0]['x0'] == rec['x0'], pert[0]
    assert pert[0]['rate'] == base_rate, (pert[0]['rate'], base_rate)


def test_propagating_s_does_not_perturb_the_steady_state(monkeypatch):
    """The propagating sensitivity keeps the steady state and the layout:
    _steady_nodes never sees the perturbed factor (UM-L11)."""
    seen: list = []
    orig = uinf._steady_nodes

    def spy(m, factor, refine=1, rate=None):
        seen.append(float(factor))
        return orig(m, factor, refine, rate=rate)
    monkeypatch.setattr(uinf, '_steady_nodes', spy)
    _call('F', 0.1, 'prop', factor=1.0)
    assert seen and all(v == 1.0 for v in seen), seen
    assert not any(abs(v-1.0-H) <= 1e-12 for v in seen), seen


def test_propagating_s_does_not_perturb_the_static_block(monkeypatch):
    """The propagating sensitivity scales only the dynamic block A_omega:
    the A_0 - i k I block keeps the base factor (IM-L5)."""
    seen: list = []
    orig = uinf._a

    def spy(m, factor, omega):
        seen.append((float(factor), float(omega)))
        return orig(m, factor, omega)
    monkeypatch.setattr(uinf, '_a', spy)
    _call('F', 0.1, 'prop', factor=1.0)
    assert (1.0, 0.1) in seen, seen
    assert (1.0, 0.0) in seen, seen
    assert not any(abs(f-(1.0+H)) <= 1e-12 and w == 0.0 for f, w in seen), seen
    assert sum(1 for f, w in seen if abs(f-(1.0+H)) <= 1e-12 and w == 0.1) == 1


def test_propagating_s_uses_the_estimate_rows(monkeypatch):
    """The propagating metric is on the estimate's own rows: the sampled
    cells plus x, not every cell (IM-L6)."""
    shapes: list = []
    orig = uinf._fission_sensitivity

    def spy(base, pert, h):
        shapes.append((np.asarray(base).shape, np.asarray(pert).shape))
        return orig(base, pert, h)
    monkeypatch.setattr(uinf, '_fission_sensitivity', spy)
    _call('F', 0.1, 'prop')
    idx = ROWS['F']['omega']['0.1']['sampled_cells']
    n = len(idx)+len(_xs('F'))
    assert shapes == [((n, 3), (n, 3))], shapes


def test_point_metric_rows_include_the_probe_points(monkeypatch):
    """A point-source S is over the 401 probe points plus x, not x alone
    (UM-L7)."""
    shapes: list = []
    orig = uinf._fission_sensitivity

    def spy(base, pert, h):
        shapes.append(np.asarray(base).shape)
        return orig(base, pert, h)
    monkeypatch.setattr(uinf, '_fission_sensitivity', spy)
    _call('A', 1.0, 'point')
    # two groups: phi_1, J_1, phi_2, J_2 and the family's K
    assert shapes == [(REF['meta']['n_probe']+len(_xs('A')), 5)], shapes


def test_sensitivity_does_not_call_component_discrepancy(monkeypatch):
    """The sensitivity helper reimplements the metric: the module attribute
    _component_discrepancy is still called once per response (UM-L12; the
    VM4b/VM10 spies of tests/test_backlog_20261011_numerics.py)."""
    calls: list = []
    orig = uinf._component_discrepancy

    def spy(a, b):
        calls.append(1)
        return orig(a, b)
    monkeypatch.setattr(uinf, '_component_discrepancy', spy)
    _call('A', 1.0, 'point')
    assert len(calls) == 1, calls


# ==========================================================================
# a propagating call without x (repair round 1, REV-386f714-02): S on the
# sampled cells alone. With x the points can carry the worst column and
# hide wrong cell rows of the perturbed set (FM-1, FM-3, FM-4 of the
# repair's mutant list; FM-3, the cells from the unperturbed solve, gives
# S = 0 without x).
# ==========================================================================

def _call_prop_no_x(omega: float):
    """Row F's propagating call (its medium, forcing and k = omega/150)
    with x = None."""
    rec = _rec('F')
    return uinf.propagating_reference_cell_averages(
        _medium('F'), _precursors('F'), slab_1d(_H('F'), REF['meta']['n_cells']),
        float(omega), rec['loop'], dict(PROP_FORCING), k=float(omega)/150.0,
        **_faces('F'))


def test_propagating_without_x_s_on_the_sampled_cells(monkeypatch):
    """Without x the propagating S is over the sampled cells alone (31 rows,
    phi_g and K) and equals S_exact_cells (160 digits, the same rows and
    columns, dynamic-only factor) within 5 % at row F, 0.1 rad/s; the call
    is accepted and returns no point values."""
    shapes: list = []
    seen: list = []
    orig = uinf._fission_sensitivity

    def spy(base, pert, h):
        shapes.append((np.asarray(base).shape, np.asarray(pert).shape))
        value = orig(base, pert, h)
        seen.append(value)
        return value
    monkeypatch.setattr(uinf, '_fission_sensitivity', spy)
    r = _call_prop_no_x(0.1)
    n = len(ROWS['F']['omega']['0.1']['sampled_cells'])
    assert shapes == [((n, 3), (n, 3))], shapes
    exact = float(ROWS['F']['omega']['0.1']['S_exact_cells'])
    assert abs(seen[0]/exact-1.0) <= 0.05, (seen, exact)
    assert r['phi_x'] is None and r['C_x'] is None


def test_propagating_without_x_refused_near_criticality(monkeypatch):
    """Row F at 1e-8 rad/s without x (accepted with x at f8169b5): the new
    guard refuses it on the sampled cells alone, S at least 10 S_max, with
    the card's message; the estimate stays below 1e-3."""
    seen: list = []
    orig = uinf._loww_guard

    def spy(kind, omega, S, err):
        seen.append((kind, omega, S, err))
        return orig(kind, omega, S, err)
    monkeypatch.setattr(uinf, '_loww_guard', spy)
    with pytest.raises(ValueError) as ei:
        _call_prop_no_x(1e-8)
    assert len(seen) == 1, seen
    kind, omega, S, err = seen[0]
    assert kind == 'propagating-forcing response' and omega == 1e-8
    assert err <= 1e-3 and S >= 10*S_MAX, (S, err)
    assert str(ei.value) == ('uinf.propagating_reference_cell_averages: '
                             + _message(kind, omega, S, err))


def _metric(base, pert) -> float:
    """The card's D (rule 2), transcribed: per column max|pert - base| /
    max|base|, worst column."""
    base, pert = np.asarray(base, dtype=complex), np.asarray(pert, dtype=complex)
    return float(max(np.abs(pert[:, c]-base[:, c]).max()/np.abs(base[:, c]).max()
                     for c in range(base.shape[1])))


def test_propagating_s_point_rows_are_perturbed(monkeypatch):
    """REV-3a42b07-01: the x rows of the propagating S (the sampled cells
    plus x) come from the perturbed solve. The base rows at x are found by
    the returned phi_x (bitwise); the metric on those rows alone, over h,
    equals S_exact_points (160 digits, the points alone) within 5 % at row
    F, 0.1 rad/s (R2g, the unperturbed x rows: 0)."""
    args: list = []
    orig = uinf._fission_sensitivity

    def spy(base, pert, h):
        args.append((np.array(base), np.array(pert), h))
        return orig(base, pert, h)
    monkeypatch.setattr(uinf, '_fission_sensitivity', spy)
    r = _call('F', 0.1, 'prop')
    assert len(args) == 1
    base, pert, h = args[0]
    phi_x = np.asarray(r['phi_x'], dtype=complex)            # (G, nx)
    rows = []
    for i in range(phi_x.shape[1]):
        hit = [j for j in range(base.shape[0])
               if np.array_equal(base[j, :phi_x.shape[0]], phi_x[:, i])]
        assert len(hit) == 1, (i, hit)
        rows += hit
    assert len(set(rows)) == len(_xs('F'))
    S_points = _metric(base[rows], pert[rows])/h
    exact = float(ROWS['F']['omega']['0.1']['S_exact_points'])
    assert abs(S_points/exact-1.0) <= 0.05, (S_points, exact)


# ==========================================================================
# opt-in heavy sweep (redundant with the default gates)
# ==========================================================================

SWEEP = {
    'A': (1e-2, 1e-4, 1e-5, 1e-7),
    'B': (1e-2, 1e-4, 1e-5),
    'C': (1e-2, 1e-4, 1e-5),
    'D': (1e-2, 1e-4, 1e-5),
    'E': (1e-2, 1e-5),
    'F': (1e-2, 1e-4, 1e-6),
    'G': (1e-3, 1e-6),
}


@full_only
@pytest.mark.parametrize('rid', list(SWEEP))
def test_full_omega_sweep_self_consistent(rid, monkeypatch):
    """MSRNOISE_GUARDS_FULL=1: over a wider frequency grid every decision
    follows the call's own S (an accepted call has 100 eps S <= 1e-6; a
    new-guard refusal has it above), the estimate refusals aside."""
    entry = 'prop' if ROWS[rid]['kind'] == 'prop' else 'point'
    orig = uinf._fission_sensitivity
    for omega in SWEEP[rid]:
        seen: list = []

        def spy(base, pert, h, _seen=seen, _orig=orig):
            value = _orig(base, pert, h)
            _seen.append(value)
            return value
        monkeypatch.setattr(uinf, '_fission_sensitivity', spy)
        try:
            _call(rid, omega, entry)
        except ValueError as e:
            msg = str(e)
            if 'numerically undetermined' in msg:
                continue
            assert 'too close to criticality' in msg, (rid, omega, msg)
            assert seen and C_GUARD*EPS*seen[-1] > TOL, (rid, omega, seen)
        else:
            assert seen and C_GUARD*EPS*seen[-1] <= TOL, (rid, omega, seen)
