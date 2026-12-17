"""TASK-20261023-01 P1: the precursor reach guard on the multiple-shooting
flowing references (B112).

Rule (card, P1): Q_C = q T/(beta_T L), q = flowing._ms_reach_bound (every
family), T = u loop_time_s + L, beta_T the smallest total delayed fraction
B_h = sum_i beta_ih of a fissile group h (nu_sigma_f,h > 0 in some region)
with B_h > 0; Q_C = 0 for an open inlet, return_fraction 0, no family or
no such group; refused (ValueError, the card's message) when Q_C > 1e-5,
immediately after the reach guard, before any det, LU or solve, in
static_reference_cell_averages and propagating_reference_cell_averages
under steady='multiple_shooting' only.

Truths (tests/fixtures/ms_precursor_reach_references.json, written by
tests/fixtures/make_ms_precursor_reach_references.py with mpmath; this
module imports none): the one-family rows' exact roots and states from
tests/exact_ms_2g.py. The tests/exact_flowing.py truths (stdlib decimal)
are recomputed here: the Keepin rows' truth and the card's cross-check of
the two truths on the thorium one-family rows.

Repair round 1 (REV-71e859c-02, -03, -04; owner decision 2026-10-25 on
G1.3 row OI, "Gate root and fluxes; report C"): the open-inlet row's
precursor truth is the exact one (round 0 stored zeros and checked an
absolute 1e-12), its root and fluxes are gated and its precursor error is
reported (junit property), not judged; every row's precursor density is
compared like with like (cell averages with exact cell averages, the 31
point values with exact point values), per family relative to its own
truth maximum, with k per family; the cross-check of the two truths is
added; white-box rows pin the family that sets q (RM11) and the two
clauses of the beta_T rule (fissile in some region, the smallest B_h).
"""
from __future__ import annotations

import decimal
import json
import math
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from msrnoise import flowing, mesh

import exact_flowing as ef
import exact_ms_2g as ms2g

FIXTURE_PATH = Path(__file__).parent/'fixtures'/'ms_precursor_reach_references.json'
FIXTURE = json.loads(FIXTURE_PATH.read_text())

MS = 'multiple_shooting'
ZF = dict(left='zero_flux', right='zero_flux')
BC = ('zero_flux', 'zero_flux')
REACH_QC = 1e-5
K_C = 100.
NULL_TOL = 1e-3
FLUX_TOL = 1e-6
ROOT_TOL = 1e-6      # the test's bound on the root (the card's flux bound)
N_CELLS = 60
STATIC = 'static_reference_cell_averages'
PROPAGATING = 'propagating_reference_cell_averages'

FULL = os.environ.get('MSRNOISE_GUARDS_FULL') == '1'


def _keepin() -> list[dict]:
    abund = (0.033, 0.219, 0.196, 0.395, 0.115, 0.042)
    lams = (0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01)
    return [{'beta': [0.0065*a, 0.0065*a], 'chi': [1., 0.], 'lambda': lam}
            for a, lam in zip(abund, lams)]


def _one(beta, lam: float = 0.0649) -> list[dict]:
    b = list(beta) if isinstance(beta, (list, tuple)) else [beta, beta]
    return [{'beta': [float(b[0]), float(b[1])], 'chi': [1., 0.], 'lambda': lam}]


# The card's preregistered set: system, loop (cm; None = open inlet),
# u (cm/s), families, decision.
CARD_ROWS = {
    'CX': ('thorium', 40000., 1e10, lambda: _one(3e-5), 'refused'),
    'P7': ('thorium', 40000., 1e10, lambda: ms2g.s021_precursors('thorium'), 'refused'),
    'P8': ('thorium', 400., 2e8, lambda: _one(3e-5), 'refused'),
    'K400': ('thorium', 400., 3.4986664e7, _keepin, 'accepted'),
    'K4000': ('thorium', 4000., 2.1011544e8, _keepin, 'accepted'),
    'G3': ('thorium', 4000., 1e9, lambda: ms2g.s021_precursors('thorium'), 'accepted'),
    'UM-th': ('thorium', 400., 2.04e8, lambda: ms2g.s021_precursors('thorium'), 'accepted'),
    'UM-bwr': ('bwr', 400., 2.91e8, lambda: ms2g.s021_precursors('bwr'), 'accepted'),
    'UM-fast': ('fast', 400., 2.70e8, lambda: ms2g.s021_precursors('fast'), 'accepted'),
    'E-below': ('thorium', 4000., 2.3675e8, lambda: _one(3e-4), 'accepted'),
    'E-above': ('thorium', 4000., 2.8936e8, lambda: _one(3e-4), 'refused'),
    'FM': ('thorium', 4000., 1e9, lambda: _one((1e-5, 3e-3)), 'accepted'),
    'OI': ('thorium', None, 1e10, lambda: ms2g.s021_precursors('thorium'), 'accepted'),
}
REFUSED = sorted(k for k, v in CARD_ROWS.items() if v[4] == 'refused')
ACCEPTED = sorted(k for k, v in CARD_ROWS.items() if v[4] == 'accepted')
KEEPIN = ['K400', 'K4000']
# the thorium one-family rows (the card's cross-check of the two truths)
CROSS = ['CX', 'E-below', 'FM', 'G3', 'OI', 'UM-th']

NSF_TH = FIXTURE['rows']['G3']['nsf']     # a thorium nu_sigma_f (refused rows only)


def _row(rid: str) -> dict:
    """The card row's inputs (nu_sigma_f from the fixture, checked)."""
    system, loop, u, fams, decision = CARD_ROWS[rid]
    rec = FIXTURE['rows'][rid]
    pre = fams()
    assert rec['precursors'] == pre and rec['u'] == u and rec['loop'] == loop, rid
    H = ms2g.doubles(system)['H']
    med = ms2g.s021_medium(system, u, rec['nsf'])
    return dict(medium=med, precursors=pre, length=H,
                loop_time_s=None if loop is None else loop/u,
                return_fraction=1.0, regions=None, decision=decision,
                system=system)


# White-box rows (REV-71e859c-04), each refused by the rule and accepted by
# the named mutant:
# * RM11: two families; the smallest beta (1e-4) is the fastest family
#   (lambda 3.01), the smallest loss the slowest (0.0124). q from the
#   smallest-beta family is 243 times smaller: Q_C 3.1e-5 -> 1.3e-7.
# * V1: the fast group is fissile only outside the root medium (region
#   [150, 300] cm), B = (1e-4, 3e-3): beta_T = 1e-4, Q_C 1.0e-4; from the
#   root medium alone beta_T = 3e-3, Q_C 3.4e-6.
# * V4: both groups fissile in the one medium, B = (1e-4, 3e-3): the
#   smallest B_h; max gives Q_C 3.4e-6.
# * B0: q over every family, beta = 0 included (rule 3): a beta = 0 family
#   (lambda 0.0124) has the smallest loss; without it q comes from the
#   lambda = 3.01 family: Q_C 3.2e-5 -> 1.3e-7.
def _white(rid: str) -> dict:
    t = ms2g.doubles('thorium')
    H = t['H']
    if rid in ('RM11', 'B0'):
        u, loop = 1.6e9, 40000.
        if rid == 'RM11':
            pre = [{'beta': [1e-4, 1e-4], 'chi': [1., 0.], 'lambda': 3.01},
                   {'beta': [3e-3, 3e-3], 'chi': [1., 0.], 'lambda': 0.0124}]
        else:
            pre = [{'beta': [3e-3, 3e-3], 'chi': [1., 0.], 'lambda': 3.01},
                   {'beta': [0., 0.], 'chi': [1., 0.], 'lambda': 0.0124}]
        med = ms2g.s021_medium('thorium', u, NSF_TH)
        regions = None
    else:
        u, loop = 9e8, 4000.
        pre = _one((1e-4, 3e-3))
        med = ms2g.s021_medium('thorium', u, NSF_TH)
        both = dict(med, nu_sigma_f=[0.2*NSF_TH, NSF_TH])
        if rid == 'V1':
            regions = [dict(x0=0.0, x1=150.0, medium=med),
                       dict(x0=150.0, x1=H, medium=both)]
        else:
            med, regions = both, None
    return dict(medium=med, precursors=pre, length=H, loop_time_s=loop/u,
                return_fraction=1.0, regions=regions, decision='refused',
                system='thorium')


WHITE = ['RM11', 'V1', 'V4', 'B0']


def _inputs(rid: str) -> dict:
    return _white(rid) if rid in WHITE else _row(rid)


# ---------------------------------------------------------------------------
# independent transcriptions of the rule
# ---------------------------------------------------------------------------

def _beta_T(a: dict) -> float | None:
    """Card rule 3: min over fissile groups h (nu_sigma_f,h > 0 in some
    region; the root medium without regions) with B_h > 0 of B_h."""
    meds = [a['medium']] if a['regions'] is None else [r['medium'] for r in a['regions']]
    G = len(a['medium']['D'])
    out = []
    for h in range(G):
        if any(float(m['nu_sigma_f'][h]) > 0. for m in meds):
            B = sum(float(p['beta'][h]) for p in a['precursors'])
            if B > 0.:
                out.append(B)
    return min(out) if out else None


def _qc_exact(a: dict) -> Decimal:
    """Q_C in 50-digit decimal on the exact binary values of the doubles."""
    bt = _beta_T(a)
    tau, r = a['loop_time_s'], float(a['return_fraction'])
    if tau is None or r == 0. or not a['precursors'] or bt is None:
        return Decimal(0)
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        u, L, t, R = (Decimal(float(x)) for x in (a['medium']['u'], a['length'], tau, r))
        losses = [1-R*(-Decimal(float(p['lambda']))*(t+L/u)).exp()
                  for p in a['precursors']]
        q = Decimal(2)**-52/min(losses)
        return q*(u*t+L)/(Decimal(bt)*L)


def _qc_float(a: dict) -> tuple[float, float, float, float | None]:
    """(Q_C, q, T, beta_T) in float64 in the card's order: q (the module
    attribute _ms_reach_bound, every family), then q*T, then /(beta_T*L)."""
    bt = _beta_T(a)
    u, L, tau = float(a['medium']['u']), float(a['length']), a['loop_time_s']
    lams = [float(p['lambda']) for p in a['precursors']]
    q = float(flowing._ms_reach_bound(u, lams, L, tau, a['return_fraction']))
    if tau is None or float(a['return_fraction']) == 0. or not lams or bt is None:
        return 0., q, float('nan'), bt
    T = u*float(tau)+L
    return q*T/(bt*L), q, T, bt


def _message(name: str, a: dict) -> str:
    """The card's message (rule 5) with the row's numbers."""
    qc, q, T, bt = _qc_float(a)
    L = float(a['length'])
    return (f"{name} (steady='multiple_shooting'): the precursor density is beyond the "
            f"reach of the multiple-shooting steady path: q T/(beta_T L) = {qc:.2e} "
            f"exceeds {REACH_QC:.0e} (q = eps/min_i loss_i = {q:.2e}; circuit T = u "
            f"loop_time_s + L = {T:.6g} cm; L = {L:.6g} cm; beta_T = {bt:.6g}, the "
            "smallest total delayed fraction of a fissile group): the root's offset "
            "reaches the precursor density amplified by T/(beta_T L), and the error "
            "estimate (flux rows only) does not see it: refused")


def _guard(a: dict, name: str = 'x'):
    """The module guard on the row, with the module's own region table and
    betas (white-box)."""
    G = len(a['medium']['D'])
    betas, _ = flowing._precursor_arrays(a['precursors'], G)
    reg = flowing._region_tables(a['regions'], a['length'], G, a['medium'])
    return flowing._ms_precursor_reach_guard(
        name, a['medium']['u'], a['precursors'], a['length'], a['loop_time_s'],
        a['return_fraction'], betas, reg)


def _static(a: dict, **kw):
    return flowing.static_reference_cell_averages(
        a['medium'], a['precursors'], a['length'], a['loop_time_s'],
        a['return_fraction'], mesh.slab_1d(a['length'], N_CELLS),
        regions=a['regions'], steady=MS, **ZF, **kw)


def _propagating(a: dict, **kw):
    return flowing.propagating_reference_cell_averages(
        a['medium'], a['precursors'], mesh.slab_1d(a['length'], N_CELLS), 1.,
        a['loop_time_s'], a['return_fraction'], {'sigma_a': [0., 1.]},
        k=1./150., regions=a['regions'], steady=MS, **ZF, **kw)


# ==========================================================================
# G1.1: the rule
# ==========================================================================

@pytest.mark.parametrize('rid', list(CARD_ROWS)+WHITE)
def test_g11_qc_exact_and_decision(rid: str):
    """The module bound equals the card's float64 order bitwise and the
    50-digit transcription within 1e-14 (card rows: also the fixture's
    80-digit mpmath value); the guard decides as predicted."""
    a = _inputs(rid)
    qc, q, T, bt = _qc_float(a)
    lams = [float(p['lambda']) for p in a['precursors']]
    got = flowing._ms_precursor_reach_bound(a['medium']['u'], lams, a['length'],
                                            a['loop_time_s'], a['return_fraction'], bt)
    assert got == qc, (rid, got, qc)
    ex = _qc_exact(a)
    if ex == 0:
        assert got == 0., rid
    else:
        assert abs(Decimal(got)/ex-1) <= Decimal('1e-14'), (rid, got, ex)
    if rid in CARD_ROWS:
        mp80 = FIXTURE['rows'][rid]['qc']
        assert (mp80 == 0. and got == 0.) or abs(got/mp80-1.) <= 1e-14, (rid, got, mp80)
        assert FIXTURE['rows'][rid]['beta_T'] == bt
    if a['decision'] == 'refused':
        assert qc > REACH_QC
        with pytest.raises(ValueError) as ei:
            _guard(a)
        assert str(ei.value) == _message('x', a)
    else:
        assert not qc > REACH_QC
        assert _guard(a) is None


def test_g11_card_predictions():
    """The card's predicted Q_C digits (P1 table) and its K4000 / RM2
    argument: with the smallest family beta instead of beta_T, K4000
    (accepted) would be refused."""
    pred = {'CX': '3.8015e-3', 'P7': '3.7564e-5', 'P8': '7.6030e-5', 'K400': '3.2128e-7',
            'K4000': '1.9295e-6', 'G3': '3.7564e-6', 'UM-th': '7.66e-7',
            'UM-bwr': '3.62e-7', 'UM-fast': '5.81e-7', 'E-below': '9.0000e-6',
            'E-above': '1.1000e-5', 'FM': '3.8015e-6'}
    for rid, s in pred.items():
        # within one unit of the last printed digit (the card rounds or
        # truncates: UM-bwr 3.6253e-7 is printed 3.62e-7)
        digits = len(s.split('e')[0].replace('.', ''))-1
        unit = 10.**(math.floor(math.log10(float(s)))-digits)
        assert abs(_qc_float(_row(rid))[0]-float(s)) <= unit, rid
    assert _qc_float(_row('OI'))[0] == 0.
    a = _row('K4000')
    qc, q, T, bt = _qc_float(a)
    smallest_family = min(p['beta'][1] for p in a['precursors'])
    assert q*T/(smallest_family*a['length']) > REACH_QC


class _Reached(Exception):
    """Raised by the spies when a det, LU or solve is reached."""


def _spies(monkeypatch) -> None:
    def boom(*a, **k):
        raise _Reached('the multiple-shooting steady system was reached')
    for fn in ('_ms_det_sign', '_ms_steady_nodes', '_ms_null_states', 'splu'):
        if hasattr(flowing, fn):
            monkeypatch.setattr(flowing, fn, boom)


CALLS = ['static', 'static-supplied', 'static-bracket', 'propagating',
         'propagating-supplied']


def _call(a: dict, call: str):
    sig = np.array(a['medium']['sigma_a'], dtype=float)
    br = dict(root_bracket=(1.-1e-6, 1.+1e-6))
    return {'static': lambda: _static(a),
            'static-supplied': lambda: _static(a, sigma_a=sig),
            'static-bracket': lambda: _static(a, sigma_a=sig, **br),
            'propagating': lambda: _propagating(a),
            'propagating-supplied': lambda: _propagating(a, sigma_a=sig, **br)}[call]


@pytest.mark.parametrize('rid', REFUSED+WHITE)
@pytest.mark.parametrize('call', CALLS)
def test_g11_refusal_before_any_det_lu_or_solve(rid, call, monkeypatch):
    """Both references refuse every refused row (a supplied sigma_a with
    and without root_bracket too) with the card's message, named after the
    reference, before _ms_det_sign, _ms_steady_nodes or splu run."""
    a = _inputs(rid)
    _spies(monkeypatch)
    with pytest.raises(ValueError) as ei:
        _call(a, call)()
    name = STATIC if call.startswith('static') else PROPAGATING
    assert str(ei.value) == _message(name, a)


def test_g11_reach_guard_first(monkeypatch):
    """The precursor guard follows the reach guard: a row beyond both
    (CX at u = 1e11 cm/s: q 8.5e-9) keeps the reach guard's message."""
    a = _row('CX')
    a['medium'] = dict(a['medium'], u=1e11)
    a['loop_time_s'] = 40000./1e11
    assert _qc_float(a)[1] > 1e-9 and _qc_float(a)[0] > REACH_QC
    _spies(monkeypatch)
    for fn in (lambda: _static(a), lambda: _propagating(a)):
        with pytest.raises(ValueError, match='precursor family 0') as ei:
            fn()
        assert 'the precursor density is beyond' not in str(ei.value)


def test_g11_threshold_inclusive(monkeypatch):
    """Q_C = 1e-5 exactly is accepted (the reference goes on to the
    steady system), the next double above is refused."""
    a = _row('CX')
    _spies(monkeypatch)
    monkeypatch.setattr(flowing, '_ms_precursor_reach_bound', lambda *x, **k: REACH_QC)
    assert _guard(a) is None
    with pytest.raises(_Reached):
        _static(a)
    above = math.nextafter(REACH_QC, 1.)
    monkeypatch.setattr(flowing, '_ms_precursor_reach_bound', lambda *x, **k: above)
    with pytest.raises(ValueError, match=r'q T/\(beta_T L\) = 1\.00e-05 exceeds 1e-05'):
        _guard(a)


# ==========================================================================
# G1.2: scope and the Q_C = 0 cases
# ==========================================================================

def _assert_component_bitwise(got, expected: dict, what: str) -> None:
    arr = np.asarray(got)
    assert arr.dtype.str == expected['dtype'], (what, arr.dtype.str)
    assert list(arr.shape) == list(expected['shape']), (what, arr.shape)
    truth = np.asarray(expected['values'], dtype=arr.dtype).reshape(expected['shape'])
    assert arr.tobytes() == truth.tobytes(), (what, arr, truth)


def _assert_result_bitwise(got, expected: dict, what: str) -> None:
    if expected['type'] == 'tuple':
        assert isinstance(got, tuple) and len(got) == len(expected['components']), what
        for i, (part, comp) in enumerate(zip(got, expected['components'])):
            _assert_component_bitwise(part, comp, f'{what}[{i}]')
    else:
        assert not isinstance(got, tuple), what
        _assert_component_bitwise(got, expected['components'][0], what)


@pytest.mark.parametrize('rid', REFUSED)
def test_g12_critical_functions_still_accept_refused_rows(rid: str):
    """critical_sigma_a and critical_nu_sigma_f under the keyword accept the
    rows the references refuse and return bitwise what f8169b5 returns (the
    fixture's base runs, equal on the native and Haswell kernels)."""
    a = _row(rid)
    args = (a['medium'], a['precursors'], a['length'], a['loop_time_s'],
            a['return_fraction'])
    base = FIXTURE['base_critical'][rid]
    _assert_result_bitwise(flowing.critical_sigma_a(*args, steady=MS, **ZF),
                           base['critical_sigma_a'], f'{rid} critical_sigma_a')
    _assert_result_bitwise(flowing.critical_nu_sigma_f(*args, steady=MS, **ZF),
                           base['critical_nu_sigma_f'], f'{rid} critical_nu_sigma_f')


def _qc_zero_variants() -> dict:
    """CX (Q_C 3.8e-3) with each not-applicable clause of rule 3."""
    cx = _row('CX')
    v = {}
    v['open inlet'] = dict(cx, loop_time_s=None)
    v['r = 0'] = dict(cx, return_fraction=0.)
    v['no family'] = dict(cx, precursors=[])
    v['beta = 0'] = dict(cx, precursors=_one(0.))
    # the delayed fraction only in the non-fissile fast group: B_thermal = 0
    v['no fissile B_h > 0'] = dict(cx, precursors=_one((3e-3, 0.)))
    return v


@pytest.mark.parametrize('case', list(_qc_zero_variants()))
def test_g12_qc_zero_cases(case: str):
    """Open inlet, r = 0, no family, beta = 0 everywhere and no fissile
    group with B_h > 0 give Q_C = 0: the bound returns 0 and the guard
    accepts CX's speeds."""
    a = _qc_zero_variants()[case]
    bt = _beta_T(a)
    lams = [float(p['lambda']) for p in a['precursors']]
    assert flowing._ms_precursor_reach_bound(a['medium']['u'], lams, a['length'],
                                             a['loop_time_s'], a['return_fraction'],
                                             bt) == 0.
    assert _qc_exact(a) == 0
    assert _guard(a) is None


def test_g12_zero_delayed_fraction_group_is_skipped():
    """A fissile group with B_h = 0 beside one with B_h > 0: beta_T is the
    positive one (B = (0, 3e-3), both groups fissile; G3's speeds: Q_C
    3.8e-6, accepted), never 0."""
    a = _row('G3')
    a['medium'] = dict(a['medium'], nu_sigma_f=[0.2*NSF_TH, NSF_TH])
    a['precursors'] = _one((0., 3e-3))
    assert _beta_T(a) == 3e-3
    qc = _qc_float(a)[0]
    assert 1e-6 < qc < REACH_QC
    assert _guard(a) is None


# ==========================================================================
# G1.3: the accepted rows against the exact truths
# ==========================================================================

_EF_CACHE: dict = {}


def _ef_truth(rid: str, f0: float) -> dict:
    """The tests/exact_flowing.py truth (prec 60, from the module root f0,
    bracketing step 1e-6): root, the 31-point states, the 60 cell averages."""
    if rid not in _EF_CACHE:
        a = _inputs(rid)
        fund = ef.slab_fundamental([(0.0, a['length'], a['medium'])], a['precursors'],
                                   a['loop_time_s'], a['return_fraction'], f0=f0,
                                   prec=60, bc=BC, rel=1e-6)
        assert fund['positive'], rid
        C = len(a['precursors'])
        xs = ms2g.points(a['system'])
        cells = ef.slab_steady_component_cells(fund, N_CELLS, [0, 2]+[4+i for i in range(C)])
        _EF_CACHE[rid] = dict(f=float(fund['f']), x=xs,
                              state=ef.slab_steady_points(fund, xs),
                              phi_cells=cells[:2], C_cells=cells[2:])
    return _EF_CACHE[rid]


def _rel_rows(got, truth) -> list[float]:
    """Per row: max |got - truth| / max |truth| (np.abs(.).max() denominators)."""
    got, truth = np.atleast_2d(np.asarray(got, float)), np.atleast_2d(np.asarray(truth, float))
    assert got.shape == truth.shape, (got.shape, truth.shape)
    return [float(np.abs(g-t).max()/np.abs(t).max()) for g, t in zip(got, truth)]


def _truth(rid: str, f_mod: float) -> dict:
    """The row's truth: exact_ms_2g (fixture) for one family, exact_flowing
    (computed here) for the Keepin rows."""
    if rid in KEEPIN:
        return _ef_truth(rid, f_mod)
    return FIXTURE['truth'][rid]


def _compare(rid: str, out: dict, a: dict, t: dict) -> dict:
    """Root, flux and per-family precursor errors of a static reference
    result against the truth t."""
    G, C = 2, len(a['precursors'])
    st = np.asarray(t['state'], dtype=float)                     # (31, 2G + C)
    f_mod = float(np.asarray(out['sigma_a'])[1]/a['medium']['sigma_a'][1])
    phi_cells = np.real(np.asarray([np.asarray(p) for p in out['phi0']]))
    phi_x = np.real(np.asarray(out['phi_x']))
    C0 = np.real(np.asarray([np.asarray(c) for c in out['C0']]))
    C_x = np.real(np.asarray(out['C_x']))
    flux = max(_rel_rows(phi_cells, t['phi_cells'])+_rel_rows(phi_x, st[:, 0:2*G:2].T))
    fam_cells = _rel_rows(C0, t['C_cells'])
    fam_points = _rel_rows(C_x, st[:, 2*G:2*G+C].T)
    fam = [max(c, p) for c, p in zip(fam_cells, fam_points)]
    return dict(root=abs(f_mod/t['f']-1.), flux=flux, family=fam,
                family_cells=fam_cells, family_points=fam_points, f_mod=f_mod)


@pytest.mark.parametrize('rid', ACCEPTED)
def test_g13_accepted_rows_within_truth(rid: str, request):
    """G1.3 (both kernels): root within 1e-6 (the test's bound) and the
    fluxes (60 cell averages and the 31 points, per group relative to its
    maximum) within 1e-6 of the exact truth on every accepted row; the
    precursor density, each family relative to its own truth maximum
    (cells against exact cells, points against exact points), within 1e-3
    with k = error/Q_C <= 100 on every row but OI, whose precursor error is
    reported (owner 2026-10-25: the open inlet's small precursor density is
    out of the guard's scope, OQ-P4b-G3)."""
    a = _row(rid)
    out = _static(a, x=ms2g.points(a['system']))
    f_mod = float(np.asarray(out['sigma_a'])[1]/a['medium']['sigma_a'][1])
    t = _truth(rid, f_mod)
    e = _compare(rid, out, a, t)
    qc = _qc_float(a)[0]
    ks = [err/qc for err in e['family']] if qc > 0. else []
    # the report (pytest -rP, or the node's user_properties)
    request.node.user_properties += [('root_error', e['root']), ('flux_error', e['flux']),
                                     ('C_error_per_family', e['family']), ('k', ks)]
    print(f'{rid}: root {e["root"]:.3e}, flux {e["flux"]:.3e}, precursor per family '
          + ', '.join(f'{x:.3e}' for x in e['family'])
          + ('' if not ks else ', k '+', '.join(f'{k:.3g}' for k in ks)))
    assert e['root'] <= ROOT_TOL, (rid, e['root'])
    assert e['flux'] <= FLUX_TOL, (rid, e['flux'])
    if rid == 'OI':
        assert all(math.isfinite(x) for x in e['family'])
        print(f'OI precursor density error (reported, not judged): {e["family"][0]:.4e} '
              f'(cells {e["family_cells"][0]:.4e}, points {e["family_points"][0]:.4e})')
        return
    assert qc > 0.
    for i, err in enumerate(e['family']):
        assert err <= NULL_TOL, (rid, i, err)
        assert err/qc <= K_C, (rid, i, err, err/qc)


def test_g13_oi_truth_is_the_exact_small_density():
    """REV-71e859c-02: the open-inlet truth is not zero. C(0) = 0 (open
    inlet), C nondecreasing along the core, and at the outlet
    C(H) = (beta/u) int_0^H F phi_2 exp(-lambda (H - x)/u) dx, which at
    unit fission production lies in [beta/u exp(-lambda H/u), beta/u]
    (about 3.0e-13 here); both truths."""
    a = _row('OI')
    beta = a['precursors'][0]['beta'][1]
    lam, u, H = a['precursors'][0]['lambda'], a['medium']['u'], a['length']
    hi, lo = beta/u, beta/u*math.exp(-lam*H/u)
    for t in (FIXTURE['truth']['OI'], _ef_truth('OI', FIXTURE['truth']['OI']['f'])):
        C = np.asarray(t['state'], dtype=float)[:, 4]
        assert abs(C[0]) <= 1e-12*np.abs(C).max()
        assert np.all(np.diff(C) >= 0.)
        assert lo*(1-1e-12) <= C[-1] <= hi*(1+1e-12), (C[-1], lo, hi)
        assert np.abs(np.asarray(t['C_cells'])).max() > 1e-14


@pytest.mark.parametrize('rid', CROSS)
def test_g13_two_truths_agree(rid: str):
    """The card's cross-check on the thorium one-family rows: the fixture's
    exact_ms_2g truth and the exact_flowing truth computed here agree
    within 1e-9 relative on C at x = 0 (rows with a loop; the open inlet's
    C(0) is 0 in both), and on the root, every component at the 31 points
    and the cell averages (each relative to its own maximum)."""
    t2 = FIXTURE['truth'][rid]
    t1 = _ef_truth(rid, t2['module_root_used'])
    s1, s2 = np.asarray(t1['state'], float), np.asarray(t2['state'], float)
    if rid != 'OI':
        assert abs(s1[0, 4]/s2[0, 4]-1.) <= 1e-9, (rid, s1[0, 4], s2[0, 4])
    assert abs(t1['f']/t2['f']-1.) <= 1e-12
    for k in range(s2.shape[1]):
        assert np.abs(s1[:, k]-s2[:, k]).max() <= 1e-9*np.abs(s2[:, k]).max(), (rid, k)
    assert max(_rel_rows(t1['phi_cells'], t2['phi_cells'])) <= 1e-9
    assert max(_rel_rows(t1['C_cells'], t2['C_cells'])) <= 1e-9
    ref = FIXTURE['truth_ef'][rid]        # the generator's exact_flowing record
    assert max(_rel_rows(np.asarray(t1['state']).T, np.asarray(ref['state']).T)) <= 1e-12


@pytest.mark.parametrize('rid', KEEPIN)
def test_g13_keepin_truth_matches_record(rid: str):
    """The Keepin truth computed here equals the generator's record (a
    stale-fixture check) and has a positive, near-uniform precursor
    density per family."""
    ref = FIXTURE['truth'][rid]
    t = _ef_truth(rid, ref['module_root_used'])
    assert abs(t['f']/ref['f']-1.) <= 1e-14
    assert max(_rel_rows(np.asarray(t['state']).T, np.asarray(ref['state']).T)) <= 1e-12
    assert max(_rel_rows(t['C_cells'], ref['C_cells'])) <= 1e-12
    assert max(_rel_rows(t['phi_cells'], ref['phi_cells'])) <= 1e-12
    C = np.asarray(t['state'], float)[:, 4:]
    assert np.all(C > 0.)


# ==========================================================================
# G1.4: the motivating case
# ==========================================================================

@pytest.mark.parametrize('leg', ['native', 'haswell'])
def test_g14_cx_wrong_at_base(leg: str):
    """At f8169b5 (the fixture's base runs on both kernels) CX is accepted
    with a precursor density off by more than 1e-3 against both truths
    (cells and points; 1.7386e-2 when generated, on both kernels, with the
    fixture's nu_sigma_f; the card's and the round-1 review's 1.02e-2 is
    the same call at the double one ulp away, the bare start evaluated in
    float)."""
    rec = FIXTURE['base_cx'][leg]
    if leg == 'haswell':
        assert rec['kernel'][0] == 'Haswell'
    for key in ('err_C_cells_ms2g', 'err_C_points_ms2g', 'err_C_cells_ef',
                'err_C_points_ef'):
        assert rec[key] > 1e-3, (leg, key, rec[key])
    t = FIXTURE['truth']['CX']
    assert max(_rel_rows(rec['C0'], t['C_cells'])) > 1e-3
    assert max(_rel_rows(rec['C_x'], np.asarray(t['state'])[:, 4])) > 1e-3


def test_g14_cx_refused_and_wrong_without_the_guard(monkeypatch):
    """At the tip CX is refused; with the precursor guard switched off the
    same call (f8169b5's path) returns root and fluxes within 1e-6 but a
    precursor density off by more than 1e-3 on this kernel."""
    a = _row('CX')
    with pytest.raises(ValueError) as ei:
        _static(a)
    assert str(ei.value) == _message(STATIC, a)
    monkeypatch.setattr(flowing, '_ms_precursor_reach_guard', lambda *x, **k: None)
    out = _static(a, x=ms2g.points('thorium'))
    e = _compare('CX', out, a, FIXTURE['truth']['CX'])
    assert e['root'] <= ROOT_TOL and e['flux'] <= FLUX_TOL, e
    assert e['family'][0] > 1e-3, e


# ==========================================================================
# opt-in (MSRNOISE_GUARDS_FULL=1): every refused row's base-path error
# ==========================================================================

@pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_GUARDS_FULL=1')
@pytest.mark.parametrize('rid', ['P7', 'P8', 'E-above'])
def test_full_refused_rows_without_the_guard(rid: str, monkeypatch):
    """The other refused rows with the guard off: root and fluxes within
    1e-6 of the exact_flowing truth; the precursor error reported."""
    a = _row(rid)
    monkeypatch.setattr(flowing, '_ms_precursor_reach_guard', lambda *x, **k: None)
    out = _static(a, x=ms2g.points('thorium'))
    f_mod = float(np.asarray(out['sigma_a'])[1]/a['medium']['sigma_a'][1])
    e = _compare(rid, out, a, _ef_truth(rid, f_mod))
    print(f'{rid}: precursor error {e["family"][0]:.3e}, k {e["family"][0]/_qc_float(a)[0]:.2f}')
    assert e['root'] <= ROOT_TOL and e['flux'] <= FLUX_TOL, e
