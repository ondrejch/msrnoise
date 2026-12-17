"""TASK-20261025-07 phase RB (level b): the refits B1-B8 (and the Fig. 11 summary F11)
of ``scripts/msre_void_replication.py refit`` on the digitized figures.

Independence: every reference below is the test author's own computation from the card
(addendum of 2026-11-12, section G, "Readings") and the 2026-11-13 owner rulings:
the three alpha estimators are re-derived (and cross-checked by ``scipy`` least squares), their
first-order uncertainty is a complex-step derivative (the implementation uses central
differences), B3 is solved with ``scipy.optimize.lsq_linear`` on the box, B4 re-draws with
``numpy.random.default_rng(2026111202)``, the B5 weights are exact ``Fraction`` overlaps, and the
printed inputs come from the independent transcription in
``tests/fixtures/msre_void_printed_independent.yaml``. Synthetic digitized documents carry
values chosen so that each rule is decided far from its boundary (1.5 u inside, 2.5 u outside).

- RB-R1  B1 count within 2u, missing nodes, the 3.7e-6 scale, V in vol %.
- RB-R2  B2 three estimators, first-order u_alpha, the 2 u_alpha word (1.5 vs 2.5).
- RB-R3  B3 box-constrained fit, clamps, residual ratios.
- RB-R4  B4 draws (seed, factor, order), quantiles, fractions.
- RB-R5  B5 overlap weights, ambiguous bin makes it unavailable, the all-bins value beside it.
- RB-R6  B6 pairs inside 0.2-3 cps, ratio direction, fall in decades.
- RB-R7  B7 chain at 0.025 cps, nearest symbol in log frequency.
- RB-R8  B8 difference in linear NPSD, band means, fits at the report voids.
- RB-R9  F11: the two excluded Fig. 11 dots are listed, not counted.
- RB-R10 the CLI on the committed digitized YAMLs (independent recomputation; refusals).
- RB-R11 record binding (skips without 00runs/).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.optimize import lsq_linear

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_replication.py'
PRINTED = ROOT / 'configs' / 'void' / 'msre_printed.yaml'
DIGITIZED = ROOT / 'configs' / 'void' / 'msre_digitized'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'msre_void_printed_independent.yaml'


def _record():
    """The stored refit record, or None; probed at run time."""
    if os.environ.get('MSRNOISE_RB_REFIT_RECORD'):
        return Path(os.environ['MSRNOISE_RB_REFIT_RECORD'])
    for p in [ROOT, *ROOT.parents]:
        r = (p if p.name == '00runs' else p / '00runs') / 'void' / '2026-11-13' / 'rb-refit-r3'
        if readable_dir(r):
            return r
    return None


_spec = importlib.util.spec_from_file_location('msre_void_replication_rb_under_test', SCRIPT)
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)

LOADED = M.load_printed(PRINTED)
ITEMS = LOADED['items']
FIX = yaml.safe_load(FIXTURE.read_text())

ALPHA0 = 4.34e-6         # printed, V0 = 0
ALPHA01 = 1.17e-6        # printed, V0 = 0.1
SCALE = 3.7e-6


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ---------------------------------------------------------------------------
# builders of synthetic digitized documents
# ---------------------------------------------------------------------------
def pt(xv, yv, amb=False, log=(False, False), **kw):
    """A stored value: axis coordinates follow the axis scale."""
    r = dict(x_value=xv, y_value=yv, ambiguous=amb,
             x=math.log10(xv) if log[0] else xv, y=math.log10(yv) if log[1] else yv)
    if amb:
        r['reason'] = 'synthetic'
    r.update(kw)
    return r


def pts(rows, log=(False, False)):
    out = []
    for i, row in enumerate(rows):
        xv, yv = row[0], row[1]
        amb = len(row) > 2 and bool(row[2])
        p = pt(xv, yv, amb, log)
        p['index'] = i
        out.append(p)
    return out


def pset(sid, points, ux, uy):
    return dict(id=sid, points=points, reading=dict(uncertainty=dict(x=ux, y=uy)))


def doc_of(fid, **panel):
    return dict(doc=dict(id=fid, panels=[dict(id='main', **panel)]), sha256='0' * 64)


X0 = [0.00073, 0.00084, 0.0019, 0.0045, 0.0135, 0.0446]     # spread like the digitized abscissas
X01 = [0.0008, 0.0016, 0.0036, 0.009, 0.02, 0.045]


def v_of(x, alpha, v0=0.0):
    return math.sqrt(SCALE * x / alpha) - v0


def _rowsf(xs, vs, flags=None):
    flags = flags or [False] * len(xs)
    return [(x, v, f) for x, v, f in zip(xs, vs, flags)]


def make_fig10(noise0=None, noise01=None, flags0=None, flags01=None, u=0.0014, ux=2.5e-4):
    noise0 = noise0 or [1.0, 0.93, 1.07, 0.96, 1.04, 0.99]
    noise01 = noise01 or [1.02, 0.95, 1.05, 0.98, 1.03, 0.97]
    v0 = [v_of(x, ALPHA0) * n for x, n in zip(X0, noise0)]
    v01 = [v_of(x, ALPHA01, 0.1) * n + 0.1 for x, n in zip(X01, noise01)]
    nodes0 = [dict(node=0.005 * (i + 1), y_value=v_of(0.005 * (i + 1), ALPHA0), ambiguous=False)
              for i in range(10)]
    nodes01 = [dict(node=0.005 * (i + 1), y_value=v_of(0.005 * (i + 1), ALPHA01), ambiguous=False)
               for i in range(4)]
    d = doc_of('tm2315_fig10',
               curves=[dict(id='v0_0', reading=dict(uncertainty=dict(x=ux, y=u), nodes=nodes0)),
                       dict(id='v0_0p1', reading=dict(uncertainty=dict(x=ux, y=u), nodes=nodes01))],
               point_sets=[pset('v0_0', pts(_rowsf(X0, v0, flags0)), ux, u),
                           pset('v0_0p1', pts(_rowsf(X01, v01, flags01)), ux, u)])
    return {'tm2315_fig10': d, 'doc': d['doc']}      # the dig mapping; ['doc'] is the document


# ---------------------------------------------------------------------------
# independent references
# ---------------------------------------------------------------------------
def est_a(N, V):          # minimize sum (V - sqrt(N/alpha))^2
    s = np.sqrt(N)
    return (np.sum(N) / np.sum(V * s)) ** 2


def est_b(N, V):          # N on V^2 through the origin
    return np.sum(N * V ** 2) / np.sum(V ** 4)


def est_c(N, V):          # sqrt(N) on V through the origin
    s = np.sqrt(N)
    return (np.sum(s * V) / np.sum(V ** 2)) ** 2


EST = {'ls_in_V': est_a, 'N_on_V2': est_b, 'sqrtN_on_V': est_c}


def u_alpha_ref(fn, xs, vs, ux, uv):
    """First order, independent u_x and u_V: complex-step derivatives."""
    xs = np.asarray(xs, float)
    vs = np.asarray(vs, float)
    h = 1e-30
    tot = 0.0
    for i in range(xs.size):
        z = xs.astype(complex)
        z[i] += 1j * h
        tot += (fn(SCALE * z, vs).imag / h * ux) ** 2
        w = vs.astype(complex)
        w[i] += 1j * h
        tot += (fn(SCALE * xs, w).imag / h * uv) ** 2
    return math.sqrt(tot)


def b3_ref(N, dV):
    N = np.asarray(N, float)
    dV = np.asarray(dV, float)
    s = np.sqrt(N)
    res = lsq_linear(np.column_stack([s, -np.ones_like(s)]), dV,
                     bounds=([0.0, 0.0], [np.inf, 0.3]), method='bvls', tol=1e-14)
    b, v0 = res.x
    rmin = float(np.sum((dV - (b * s - v0)) ** 2))

    def r_at(v):
        bb = np.sum((dV + v) * s) / np.sum(s * s)
        return float(np.sum((dV + v - bb * s) ** 2))
    with np.errstate(divide='ignore'):
        alpha = 1.0 / b ** 2
    return dict(alpha=alpha, b=b, V0=v0, R_min=rmin, R0=r_at(0.0), R01=r_at(0.1))


def rel(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)


# ---------------------------------------------------------------------------
# RB-R1  B1
# ---------------------------------------------------------------------------
def test_b1_counts_scale_and_units():
    d = make_fig10(u=0.0014)
    u = 0.0014
    # offsets in units of u at the curve nodes: 0 and 1.5 and -1.9 inside, 2.1 and 3 outside
    offs = [0.0, 1.5, -1.9, 2.1, 3.0, 0.2, -0.3, 1.9, -2.5, 0.0]
    nodes = d['doc']['panels'][0]['curves'][0]['reading']['nodes']
    for n, o in zip(nodes, offs):
        n['y_value'] = v_of(n['node'], ALPHA0) + o * u
    nodes[1]['ambiguous'] = True
    nodes[4]['ambiguous'] = True
    nodes[9] = dict(node=0.05, missing=True, reason='outside')
    c01 = d['doc']['panels'][0]['curves'][1]['reading']['nodes']
    for n, o in zip(c01, [0.5, 2.2, -2.3, 1.0]):
        n['y_value'] = v_of(n['node'], ALPHA01) + o * u
    out = M.reading_b1(d, ITEMS)['curves']
    a = out['v0_0']
    assert a['n_missing'] == 1 and a['n_nodes'] == 9
    # within 2u: offs 0, 1.5, -1.9, 0.2, -0.3, 1.9 (indices 0,1,2,5,6,7); outside 2.1, 3.0, -2.5
    assert a['n_within_2u'] == 6
    assert a['n_unflagged'] == 7
    assert a['n_unflagged_within_2u'] == 5   # node 1 is within but flagged
    for row, off, n in zip(a['nodes'][:9], offs, nodes):
        assert rel(row['V_printed_fit'], math.sqrt(3.7e-6 * n['node'] / 4.34e-6), 1e-12)
        assert rel(row['deviation_u'], off, 1e-6) or abs(row['deviation_u'] - off) < 1e-8
        assert row['within_2u'] == (abs(off) <= 2.0)
    assert a['nodes'][9].get('missing') is True
    b = out['v0_0p1']
    assert b['n_nodes'] == 4 and b['n_within_2u'] == 2 and b['n_unflagged_within_2u'] == 2
    assert b['alpha_printed'] == '1.17 x 10^-6'
    assert a['alpha_printed'] == '4.34 x 10^-6'
    assert a['u_V'] == u


# ---------------------------------------------------------------------------
# RB-R2  B2
# ---------------------------------------------------------------------------
def _b2_expected(ps, alpha_p):
    pts_ = ps['points']
    xs = np.array([p['x_value'] for p in pts_])
    vs = np.array([p['y_value'] for p in pts_])
    ux, uv = ps['reading']['uncertainty']['x'], ps['reading']['uncertainty']['y']
    out = {}
    for key, fn in EST.items():
        al = float(fn(SCALE * xs, vs))
        ua = u_alpha_ref(fn, xs, vs, ux, uv)
        out[key] = dict(alpha=al, u_alpha=ua, difference=al - alpha_p,
                        word='consistent' if abs(al - alpha_p) <= 2.0 * ua else 'differs',
                        factor=al / alpha_p)
    return out


def test_b2_estimators_agree_with_scipy_and_closed_forms():
    xs = np.array(X0)
    vs = np.array([v_of(x, ALPHA0) * n for x, n in zip(X0, [1.0, 0.93, 1.07, 0.96, 1.04, 0.99])])
    N = SCALE * xs
    from scipy.optimize import minimize_scalar
    # (a) least squares in V
    ra = minimize_scalar(lambda lg: np.sum((vs - np.sqrt(N / 10 ** lg)) ** 2),
                         bounds=(-8, -4), method='bounded', options=dict(xatol=1e-12))
    assert rel(10 ** ra.x, est_a(N, vs), 1e-6)
    # (b) N on V^2 through the origin; (c) sqrt(N) on V through the origin
    assert rel(np.linalg.lstsq((vs ** 2)[:, None], N, rcond=None)[0][0], est_b(N, vs), 1e-10)
    assert rel(np.linalg.lstsq(vs[:, None], np.sqrt(N), rcond=None)[0][0] ** 2, est_c(N, vs), 1e-10)


def test_b2_values_uncertainty_and_unflagged_subset():
    d = make_fig10(flags0=[False, False, True, False, False, False])
    ps = d['doc']['panels'][0]['point_sets'][0]
    out = M.reading_b2(d, ITEMS)['sets']['v0_0']
    for variant, sub in (('all', ps['points']), ('unflagged', [p for p in ps['points']
                                                                if not p['ambiguous']])):
        sset = dict(points=sub, reading=ps['reading'])
        exp = _b2_expected(sset, ALPHA0)
        assert out[variant]['n_points'] == len(sub)
        for key in EST:
            got = out[variant]['estimators'][key]
            assert rel(got['alpha'], exp[key]['alpha'], 1e-12), (variant, key)
            assert rel(got['u_alpha'], exp[key]['u_alpha'], 1e-5), (variant, key)
            assert rel(got['factor'], exp[key]['factor'], 1e-12)
            assert got['alpha_printed'] == '4.34 x 10^-6'
    assert out['all']['n_points'] == 6 and out['unflagged']['n_points'] == 5
    assert out['u_x'] == 2.5e-4 and out['u_V'] == 0.0014


@pytest.mark.parametrize('target', [1.5, 2.5])
def test_b2_word_at_1p5_and_2p5_u_alpha(target):
    """The consistency word compares |alpha - printed| with 2 u_alpha (a missing factor 2
    flips the 1.5 case); the reading uncertainty is scaled so that the N-on-V^2 estimate
    sits at ``target`` first-order uncertainties from the printed constant."""
    d = make_fig10()
    ps = d['doc']['panels'][0]['point_sets'][0]
    base_ux, base_uv = 2.5e-4, 0.0014
    xs = np.array([p['x_value'] for p in ps['points']])
    vs = np.array([p['y_value'] for p in ps['points']])
    diff = abs(float(est_b(SCALE * xs, vs)) - ALPHA0)
    u1 = u_alpha_ref(est_b, xs, vs, base_ux, base_uv)
    t = diff / (target * u1)
    ps['reading']['uncertainty'] = dict(x=base_ux * t, y=base_uv * t)
    out = M.reading_b2(d, ITEMS)['sets']['v0_0']['all']['estimators']
    exp = _b2_expected(ps, ALPHA0)
    assert abs(abs(out['N_on_V2']['difference_u']) - target) < 1e-4 * target
    assert out['N_on_V2']['word'] == ('consistent' if target < 2 else 'differs')
    for key in EST:
        assert out[key]['word'] == exp[key]['word']


def test_b2_second_set_uses_its_own_printed_constant():
    d = make_fig10()
    out = M.reading_b2(d, ITEMS)['sets']['v0_0p1']['all']['estimators']
    ps = d['doc']['panels'][0]['point_sets'][1]
    exp = _b2_expected(ps, ALPHA01)
    for key in EST:
        assert rel(out[key]['alpha'], exp[key]['alpha'], 1e-12)
        assert out[key]['alpha_printed'] == '1.17 x 10^-6'
        assert rel(out[key]['difference'], exp[key]['difference'], 1e-9)


# ---------------------------------------------------------------------------
# RB-R3  B3
# ---------------------------------------------------------------------------
def _b3_case(v0_true, alpha=ALPHA0, noise=(1.0, 0.96, 1.04, 0.98, 1.03, 0.99), xs=X0):
    N = SCALE * np.array(xs)
    dv = (np.sqrt(N / alpha) - v0_true) * np.array(noise)
    return xs, dv


@pytest.mark.parametrize('v0_true, clamped', [(0.1, None), (0.6, 'upper'), (-0.15, 'lower')])
def test_b3_fit_against_scipy_box(v0_true, clamped):
    xs, dv = _b3_case(v0_true, alpha=1.0e-7, xs=[0.004, 0.009, 0.016, 0.027, 0.038, 0.049])
    d = make_fig10()
    d['doc']['panels'][0]['point_sets'][0]['points'] = pts(list(zip(xs, dv)))
    out = M.reading_b3(d, ITEMS)['fits']['all']
    ref = b3_ref(SCALE * np.array(xs), dv)
    assert out['clamped'] == clamped
    assert abs(out['V0'] - ref['V0']) < 1e-7
    assert rel(out['alpha'], ref['alpha'], 1e-6)
    assert rel(out['R_min'], ref['R_min'], 1e-6)
    assert rel(out['R_V0_0'], ref['R0'], 1e-9) and rel(out['R_V0_0p1'], ref['R01'], 1e-9)
    assert rel(out['ratio_R0_over_Rmin'], ref['R0'] / ref['R_min'], 1e-6)
    assert rel(out['ratio_R0p1_over_Rmin'], ref['R01'] / ref['R_min'], 1e-6)
    assert bool(out['b_positive']) is True
    if clamped == 'upper':
        assert out['V0'] == 0.3
    if clamped == 'lower':
        assert out['V0'] == 0.0
    if clamped is None:
        assert 0.0 < out['V0'] < 0.3 and out['ratio_R0_over_Rmin'] > 1.0


def test_b3_all_and_unflagged_use_the_v0_equals_0_ordinates():
    d = make_fig10(flags0=[True, False, False, False, False, False])
    out = M.reading_b3(d, ITEMS)['fits']
    assert out['all']['n_points'] == 6 and out['unflagged']['n_points'] == 5
    pts_ = d['doc']['panels'][0]['point_sets'][0]['points'][1:]
    ref = b3_ref(SCALE * np.array([p['x_value'] for p in pts_]), [p['y_value'] for p in pts_])
    assert rel(out['unflagged']['alpha'], ref['alpha'], 1e-6)


# ---------------------------------------------------------------------------
# RB-R4  B4
# ---------------------------------------------------------------------------
def _b4_ref(xs):
    N = SCALE * np.array(xs)
    s = np.sqrt(N)
    rng = np.random.default_rng(2026111202)
    res = {}
    for v0t, alpha in ((0.0, ALPHA0), (0.1, ALPHA01)):
        dv_true = np.sqrt(N / alpha) - v0t
        f = rng.uniform(0.5, 1.5, size=(10000, 6))
        dv = dv_true[None, :] * f
        n = 6
        S1, S2 = s.sum(), (s * s).sum()
        Y = dv.sum(axis=1)
        YS = dv @ s
        b = (n * YS - S1 * Y) / (n * S2 - S1 ** 2)
        v0 = np.clip(-(Y - b * S1) / n, 0.0, 0.3)
        b = ((dv + v0[:, None]) @ s) / S2           # the slope refitted at the clamped V0
        res[v0t] = (v0, dv_true, b)
    return res


def test_b4_closed_form_fit_matches_scipy_box_on_draws():
    """The clamp-then-refit shortcut used by the reference below is the box solution."""
    N = SCALE * np.array(X0)
    s = np.sqrt(N)
    rng = np.random.default_rng(7)
    dv_true = np.sqrt(N / ALPHA0)
    for _ in range(60):
        dv = dv_true * rng.uniform(0.5, 1.5, 6) - rng.choice([0.0, 0.05, 0.4])
        ref = b3_ref(N, dv)
        n = 6
        b = (n * (dv @ s) - s.sum() * dv.sum()) / (n * (s @ s) - s.sum() ** 2)
        v0 = float(np.clip(-(dv.sum() - b * s.sum()) / n, 0, 0.3))
        assert abs(v0 - ref['V0']) < 1e-6


def test_b4_draws_seed_factor_and_order():
    d = make_fig10()
    out = M.reading_b4(d, ITEMS)
    assert out['seed'] == 2026111202 and out['draws'] == 10000
    xs = [p['x_value'] for p in d['doc']['panels'][0]['point_sets'][0]['points']]
    ref = _b4_ref(xs)
    for key, v0t in (('0', 0.0), ('0.1', 0.1)):
        v0fit, dv_true, _b = ref[v0t]
        got = out['truths'][key]
        assert got['fraction_V0_fit_le_0p05'] == float(np.mean(v0fit <= 0.05))
        assert np.allclose(got['dV_true'], dv_true, rtol=1e-12)
        q = np.quantile(v0fit, [0.05, 0.25, 0.5, 0.75, 0.95])
        for name, qq in zip(('p05', 'p25', 'p50', 'p75', 'p95'), q):
            assert abs(got['V0_fit_quantiles'][name] - qq) < 1e-12
    assert out['truths']['0']['alpha_true'] == '4.34 x 10^-6'
    assert out['truths']['0.1']['alpha_true'] == '1.17 x 10^-6'


def test_b4_statistical_content_independent_of_draw_layout():
    """A factor on [0.5, 1.5] leaves a V0 = 0 truth below 0.05 (all draws) and a V0 = 0.1
    truth mostly above (the identifiability reading); a factor on [0, 2] would not."""
    d = make_fig10()
    real = [p['x_value'] for p in _load_dig()['tm2315_fig10']['doc']['panels'][0]
            ['point_sets'][0]['points']]
    for p, x in zip(d['doc']['panels'][0]['point_sets'][0]['points'], real):
        p['x_value'] = x
    out = M.reading_b4(d, ITEMS)['truths']
    assert out['0']['fraction_V0_fit_le_0p05'] > 0.999
    assert out['0.1']['fraction_V0_fit_le_0p05'] < 0.02
    # spread of the fitted V0 under the V0 = 0.1 truth: bounded by what +-50 % of the
    # ordinates can do with these abscissas (a wider factor widens the quantiles)
    q = out['0.1']['V0_fit_quantiles']
    assert 0.0 <= q['p05'] <= q['p50'] <= q['p95'] <= 0.3
    assert q['p05'] > 0.03


def test_b4_slope_count_equals_the_reference_and_fractions_use_all_draws():
    """With the two truths of the card (V0 = 0 and 0.1) and these abscissas no draw fits
    b <= 0 (mutant M39, which drops such draws, is equivalent here: reported as such); the
    count is the reference's and the fraction is over all draws."""
    d = make_fig10()
    xs = [0.00312, 0.00314, 0.00316, 0.00318, 0.00320, 0.00322]
    for p, x in zip(d['doc']['panels'][0]['point_sets'][0]['points'], xs):
        p['x_value'] = x
    out = M.reading_b4(d, ITEMS)['truths']
    ref = _b4_ref(xs)
    for key, v0t in (('0', 0.0), ('0.1', 0.1)):
        v0fit, _, b = ref[v0t]
        assert out[key]['draws_b_not_positive'] == int(np.sum(b <= 0))
        assert out[key]['fraction_V0_fit_le_0p05'] == float(np.mean(v0fit <= 0.05))


def test_b4_needs_six_abscissas():
    d = make_fig10()
    d['doc']['panels'][0]['point_sets'][0]['points'].pop()
    with pytest.raises(M.UsageError):
        M.reading_b4(d, ITEMS)


# ---------------------------------------------------------------------------
# RB-R5  B5
# ---------------------------------------------------------------------------
def test_b5_weights_are_exact_overlaps_of_the_centered_bins():
    d = Fraction(15, 128)
    w = M.b5_weights()
    assert sorted(w) == list(range(4, 18))
    for k in range(4, 18):
        lo, hi = d * k - d / 2, d * k + d / 2
        ov = max(Fraction(0), min(hi, Fraction(2)) - max(lo, Fraction(1, 2)))
        assert w[k] == ov / d
    assert w[4] == Fraction(7, 30) and w[17] == Fraction(17, 30)
    assert all(w[k] == 1 for k in range(5, 17))
    assert M.BIN_EDGES(4) == (Fraction(15, 128) * 7 / 2, Fraction(15, 128) * 9 / 2)


def _fig8(levels_a, levels_b, flag_a=(), flag_b=(), missing_b=()):
    def hist(hid, levels, flags, missing=()):
        bins = []
        for k in range(1, 35):
            b = dict(k=k, ambiguous=k in flags)
            if k not in missing:
                b['y_value'] = levels[k]
            else:
                b['ambiguous'] = True
                b['reason'] = 'no run'
            if k in flags:
                b['reason'] = 'flagged'
            bins.append(b)
        return dict(id=hid, bins=bins)
    return dict(histograms=[hist('max_void', levels_a, flag_a), hist('min_void', levels_b, flag_b,
                                                                       missing_b)])


def _levels(scale, tilt):
    return {k: scale * (1.0 + tilt * ((k * 7) % 5)) for k in range(1, 35)}


def _fig7():
    return dict(point_sets=[
        pset('p9psig', pts([(1150.0, 4.0e-8), (1180.0, 1.4e-7), (1225.0, 2.8e-9)]), 0.3, 0.015),
        pset('p5psig', pts([(1179.0, 6.0e-8), (1180.5, 5.0e-8), (1225.0, 3.2e-9)]), 0.3, 0.015),
        pset('p3psig', pts([(1180.0, 2.0e-8), (1224.0, 2.667e-9)]), 0.3, 0.015)])


def _dig_b5(fig8_panel):
    dig = {'tm2315_fig08': doc_of('tm2315_fig08', **fig8_panel),
           'tm2315_fig07': doc_of('tm2315_fig07', **_fig7()),
           'tm2315_fig10': make_fig10()['tm2315_fig10']}
    return dig


def test_b5_weighted_mean_and_all_bins_value():
    la, lb = _levels(1.0e-7, 0.4), _levels(3.0e-9, 0.7)
    dig = _dig_b5(_fig8(la, lb))
    out = M.reading_b5(dig, ITEMS)
    w = {k: float(Fraction(7, 30)) if k == 4 else float(Fraction(17, 30)) if k == 17 else 1.0
         for k in range(4, 18)}
    for hid, lev in (('max_void', la), ('min_void', lb)):
        want = sum(w[k] * lev[k] for k in range(4, 18)) / sum(w.values())
        rec = out['npsd_bar_fig8']['spectra'][hid]
        assert rec['available'] is True
        assert rel(rec['npsd_bar'], want, 1e-12)
        assert rel(rec['npsd_bar_all_stored_bins'], want, 1e-12)
        assert rec['weights']['4'] == '7/30' and rec['weights']['17'] == '17/30'
        assert rec['weights']['9'] == '1/1'
        unweighted = sum(lev[k] for k in range(4, 18)) / 14
        assert not rel(unweighted, want, 1e-6)       # the case discriminates
    assert out['npsd_bar_fig8']['available'] is True


def test_b5_ambiguous_bin_makes_it_unavailable_all_bins_beside():
    la, lb = _levels(1.0e-7, 0.4), _levels(3.0e-9, 0.7)
    dig = _dig_b5(_fig8(la, lb, flag_a=(9,), flag_b=()))
    out = M.reading_b5(dig, ITEMS)['npsd_bar_fig8']
    a = out['spectra']['max_void']
    assert a['available'] is False and 'npsd_bar' not in a
    assert list(a['flagged_bins']) == ['9']
    w = {k: float(Fraction(7, 30)) if k == 4 else float(Fraction(17, 30)) if k == 17 else 1.0
         for k in range(4, 18)}
    want_all = sum(w[k] * la[k] for k in range(4, 18)) / sum(w.values())
    assert rel(a['npsd_bar_all_stored_bins'], want_all, 1e-12)     # the flagged bin is not replaced
    assert out['spectra']['min_void']['available'] is True
    assert out['available'] is True      # one spectrum available
    # a flagged bin outside 4..17 does not matter
    dig = _dig_b5(_fig8(la, lb, flag_a=(3, 18, 30), flag_b=(1,)))
    out = M.reading_b5(dig, ITEMS)['npsd_bar_fig8']
    assert out['spectra']['max_void']['available'] is True
    assert out['spectra']['min_void']['available'] is True


def test_b5_missing_bin_unavailable_and_no_all_bins_value():
    la, lb = _levels(1.0e-7, 0.4), _levels(3.0e-9, 0.7)
    dig = _dig_b5(_fig8(la, lb, missing_b=(12,)))
    b = M.reading_b5(dig, ITEMS)['npsd_bar_fig8']['spectra']['min_void']
    assert b['available'] is False and b['missing_bins'] == [12]
    assert b['npsd_bar_all_stored_bins'] is None


def test_b5_beside_values_ratios_and_fig10_extremes():
    dig = _dig_b5(_fig8(_levels(1e-7, 0.4), _levels(3e-9, 0.7)))
    out = M.reading_b5(dig, ITEMS)
    assert out['fig7_beside']['9psig_1180F']['npsd_bar'] == 1.4e-7
    assert out['fig7_beside']['3psig_1225F']['T'] == 1224.0
    r9 = out['fig7_ratios_1180_over_1225']['9psig']
    assert r9['printed'] == '50' and r9['T_high'] == 1225.0
    assert [r['ratio'] for r in r9['ratios']] == [1.4e-7 / 2.8e-9]
    r5 = out['fig7_ratios_1180_over_1225']['5psig']
    assert r5['printed'] == '15'
    assert sorted(r['T'] for r in r5['ratios']) == [1179.0, 1180.5]
    assert [r['ratio'] for r in sorted(r5['ratios'], key=lambda r: r['T'])] == \
        [6.0e-8 / 3.2e-9, 5.0e-8 / 3.2e-9]
    ex = out['fig10_extreme_npsd_bar']
    assert rel(ex['min'], 3.7e-6 * min(X0), 1e-14) and rel(ex['max'], 3.7e-6 * max(X0), 1e-14)


# ---------------------------------------------------------------------------
# RB-R6  B6
# ---------------------------------------------------------------------------
def _fig4():
    f = [0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 3.0, 5.0]
    r = [3.0, 9.0, 12.0, 8.0, 10.0, 7.0, 11.0, 5.0]       # ratios 0.30 % over 0.095 %
    y95 = [-1.0, -1.1, -1.4, -1.9, -2.0, -2.8, -3.0, -3.5]
    s095 = pts([(a, 10 ** b) for a, b in zip(f, y95)], log=(True, True))
    f30 = [0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 3.0, 5.0]
    y30 = [b + math.log10(c) for b, c in zip(y95, r)]
    s30 = pts([(a, 10 ** b) for a, b in zip(f30, y30)], log=(True, True))
    s30[2]['ambiguous'] = True
    s30[2]['reason'] = 'flagged'
    return doc_of('tm2315_fig04', point_sets=[pset('vf030', s30, 0.0153, 0.015),
                                              pset('vf0095', s095, 0.0153, 0.015)]), f, r, y30, y95


def test_b6_pairs_ratio_direction_band_and_fall():
    dig_one, f, r, y30, y95 = _fig4()
    out = M.reading_b6({'tm2315_fig04': dig_one})
    assert rel(out['square_of_void_ratio'], (0.30 / 0.095) ** 2, 1e-14)
    # pairs inside 0.2-3 cps: 0.2, 0.4, 0.8, 1, 2, 3 (0.1 and 5 outside)
    inband = [i for i, x in enumerate(f) if 0.2 <= x <= 3.0]
    rd = out['readings']
    assert rd['all']['n_pairs'] == 6
    assert [p['f'] for p in rd['all']['pairs']] == [f[i] for i in inband]
    for p, i in zip(rd['all']['pairs'], inband):
        assert rel(p['ratio'], r[i], 1e-12)          # 0.30 over 0.095, not the inverse
    gm = 10 ** (sum(math.log10(r[i]) for i in inband) / len(inband))
    assert rel(rd['all']['geometric_mean_ratio'], gm, 1e-12)
    # unflagged pairs drop the flagged 0.4 cps symbol
    assert rd['unflagged']['n_pairs'] == 5
    assert 0.4 not in [p['f'] for p in rd['unflagged']['pairs']]
    # fall 0.2 to 1 cps in decades: both are symbol frequencies here
    assert rel(rd['all']['fall_decades_0p2_to_1']['vf0095'], y95[1] - y95[4], 1e-12)
    assert rel(rd['all']['fall_decades_0p2_to_1']['vf030'], y30[1] - y30[4], 1e-12)


def test_b6_fall_interpolates_in_log_frequency_between_symbols():
    pts_ = pts([(0.1, 1e-1), (0.3, 1e-2), (0.5, 1e-3), (1.5, 1e-5)], log=(True, True))
    dig = doc_of('tm2315_fig04', point_sets=[pset('vf030', pts_, 0.0153, 0.015),
                                             pset('vf0095', copy.deepcopy(pts_), 0.0153, 0.015)])
    fall = M.reading_b6({'tm2315_fig04': dig})['readings']['all']['fall_decades_0p2_to_1']
    y = lambda f: float(np.interp(math.log10(f), np.log10([0.1, 0.3, 0.5, 1.5]),
                                  [-1, -2, -3, -5]))
    assert rel(fall['vf030'], y(0.2) - y(1.0), 1e-12)
    # linear interpolation in f (not in log f) would give a different number
    lin = float(np.interp(0.2, [0.1, 0.3], [-1, -2])) - float(np.interp(1.0, [0.5, 1.5], [-3, -5]))
    assert abs(lin - fall['vf030']) > 1e-3


# ---------------------------------------------------------------------------
# RB-R7  B7
# ---------------------------------------------------------------------------
def _fig3a(node_y=0.0021, sym=((0.0195, 0.0022), (0.0312, 0.0019), (0.2, 0.001))):
    nodes = [dict(node=0.025, y_value=node_y, ambiguous=False, missing=False),
             dict(node=0.05, y_value=0.0015, ambiguous=False)]
    return doc_of('tm2318_fig03a',
                  curves=[dict(id='calculated',
                               reading=dict(nodes=nodes, uncertainty=dict(x=0.01, y=0.015)))],
                  point_sets=[pset('experimental', pts(list(sym), log=(True, True)), 0.01, 0.015)])


def test_b7_chain_at_0p025_and_nearest_symbol_in_log_frequency():
    dig = {'tm2318_fig03a': _fig3a()}
    out = M.reading_b7(dig, LOADED['cfg'], ITEMS)
    gA, gB = float(FIX['table4_calc']['A'][0]), float(FIX['table4_calc']['B'][0])
    vf_ref = float(FIX['table4_calc']['VF_ref'])
    assert vf_ref == 0.064
    a_v = 0.18 / 100.0
    for m, g in (('A', gA), ('B', gB)):
        drdp = g / 0.0021
        assert rel(out['models'][m]['drho_dP_per_psi'], drdp, 1e-12)
        assert rel(out['models'][m]['P_equivalent_psia'], a_v * vf_ref / drdp, 1e-12)
    assert rel(out['void_coefficient_per_vol_pct'], 0.0018, 1e-12)
    assert out['VF_ref_vol_pct'] == 0.064
    assert out['beside_P_bowl_psia'] == 19.696
    s = out['symbol_nearest_0p025']
    # log-nearest of {0.0195, 0.0312} to 0.025 is 0.0312 (linear-nearest would pick 0.0195)
    assert s['f'] == 0.0312 and s['G'] == 0.0019
    assert rel(s['over_curve_node'], 0.0019 / 0.0021, 1e-12)
    assert out['curve_node_0p025']['G_N_rho'] == 0.0021


def test_b7_refuses_a_missing_node():
    d = _fig3a()
    d['doc']['panels'][0]['curves'][0]['reading']['nodes'][0] = dict(node=0.025, missing=True,
                                                                     ambiguous=True)
    with pytest.raises(M.UsageError):
        M.reading_b7({'tm2318_fig03a': d}, LOADED['cfg'], ITEMS)


# ---------------------------------------------------------------------------
# RB-R8  B8
# ---------------------------------------------------------------------------
def _fig9():
    a = pts([(0.0195, 3.0e-6), (0.0312, 2.0e-6), (0.5, 9e-9)], log=(True, True))
    b_rows = [(0.0195, 6.0e-7, False), (0.0312, 4.0e-7, False), (0.3, 5e-9, False),
              (0.6, 2.0e-9, False), (0.9, 3.0e-9, True), (1.5, 1.0e-9, False), (2.0, 2.0e-9, False),
              (2.4, 8e-10, False)]
    b = pts(b_rows, log=(True, True))
    return doc_of('tm2318_fig09', point_sets=[pset('a_with', a, 0.01, 0.017),
                                              pset('b_without', b, 0.01, 0.017)])


def _b5_stub(avail=True):
    sp = {'max_void': dict(available=avail, npsd_bar=2e-9 if avail else None,
                           npsd_bar_all_stored_bins=1.9e-9),
          'min_void': dict(available=avail, npsd_bar=1e-9 if avail else None,
                           npsd_bar_all_stored_bins=0.9e-9)}
    if not avail:
        return {'npsd_bar_fig8': dict(available=False, spectra=sp)}
    return {'npsd_bar_fig8': dict(available=True, spectra=sp)}


def test_b8_difference_is_linear_npsd_at_the_log_nearest_symbols():
    out = M.reading_b8({'tm2318_fig09': _fig9()}, ITEMS, _b5_stub())
    assert out['A']['f'] == 0.0312 and out['B']['f'] == 0.0312      # log-nearest to 0.025
    assert rel(out['A_minus_B'], 2.0e-6 - 4.0e-7, 1e-12)
    assert out['A_minus_B'] > 0                                       # linear, not decades
    assert rel(out['eq49_over_difference_cps'], 1.652e-8 / (2.0e-6 - 4.0e-7), 1e-12)
    assert out['eq49_printed'] == '1.652 x 10^-8'
    assert out['beside_bandwidth']['printed'] == '0.0125'


def test_b8_band_means_and_report_void_fits():
    out = M.reading_b8({'tm2318_fig09': _fig9()}, ITEMS, _b5_stub(avail=False))
    inband = [2.0e-9, 3.0e-9, 1.0e-9, 2.0e-9]      # 0.6, 0.9 (flagged), 1.5, 2.0 cps
    m = out['curve_B_mean_0p5_to_2']
    assert m['all']['n'] == 4 and rel(m['all']['mean'], sum(inband) / 4, 1e-12)
    assert m['unflagged']['n'] == 3 and rel(m['unflagged']['mean'], (2e-9 + 1e-9 + 2e-9) / 3, 1e-12)
    # 0.5 cps is in the A curve only; 0.3 and 2.4 cps are outside the band
    assert out['B5_minimum'] is None and 'B5_minimum_unavailable' in out
    assert rel(out['B5_minimum_all_stored_bins'], 0.9e-9, 1e-14)
    assert rel(out['curve_B_mean_over_B5_minimum_all_stored_bins'], (sum(inband) / 4) / 0.9e-9, 1e-12)
    assert out['curve_B_mean_over_B5_minimum'] is None
    f = out['fits_at_report_voids']
    for a_txt, a in (('4.34 x 10^-6', 4.34e-6), ('1.17 x 10^-6', 1.17e-6)):
        for v in (0.023, 0.045):
            e = f[f'{a_txt} V^2 at V = {v}']
            assert rel(e['value'], a * v * v, 1e-12)
            assert rel(e['curve_B_mean_over_value'], (sum(inband) / 4) / (a * v * v), 1e-12)
    assert 'factor of 2' in out['sidedness']
    out = M.reading_b8({'tm2318_fig09': _fig9()}, ITEMS, _b5_stub(avail=True))
    assert out['B5_minimum'] == 1e-9
    assert rel(out['curve_B_mean_over_B5_minimum'], (sum(inband) / 4) / 1e-9, 1e-12)


# ---------------------------------------------------------------------------
# RB-R9  F11
# ---------------------------------------------------------------------------
def _fig11():
    u = 0.015
    t = {('d_analog_cpsd', '0.050'): '0.00088', ('fourco', '0.050'): '0.00080',
         ('cabs', '0.025'): '0.00117', ('analog', '0.025'): '0.00128'}
    sets = []
    for scheme in ('d_analog_cpsd', 'fourco'):
        tv = float(t[(scheme, '0.050')])
        p = pt(0.05, tv * 10 ** (1.0 * u), False, log=(False, True))
        p.update(index=0, scheme=scheme, frequency_cps='0.050', role='value')
        sets.append(dict(id=scheme, points=[p], reading=dict(uncertainty=dict(x=0.0005, y=u))))
    dots = []
    for i, (scheme, other) in enumerate((('cabs', 'analog'), ('analog', 'cabs'))):
        # these two dots sit at the swapped table value (0.2 u away) and 3.4 u / 2.3 u from the label's
        p = pt(0.025, float(t[(other, '0.025')]) * 10 ** (0.2 * u), False, log=(False, True))
        p.update(index=i, scheme=scheme, frequency_cps='0.025', role='value',
                 exclude_from_refits='owner ruling')
        dots.append(p)
    cal = pt(0.0175, 0.0012, True, log=(False, True))
    cal.update(index=2, scheme='analog', frequency_cps='0.025', role='callout')
    dots.append(cal)
    sets.append(dict(id='dots', points=dots, reading=dict(uncertainty=dict(x=0.0005, y=u))))
    return doc_of('tm2318_fig11', point_sets=sets)


def test_f11_excluded_dots_are_listed_not_counted():
    out = M.reading_f11({'tm2318_fig11': _fig11()}, LOADED['cfg'], ITEMS)
    assert out['n_value_points'] == 2 and out['n_within_2u'] == 2
    assert sorted(r['scheme'] for r in out['value_points']) == ['d_analog_cpsd', 'fourco']
    assert [r['scheme'] for r in out['excluded']] == ['cabs', 'analog']
    ex = out['excluded'][0]
    assert ex['swapped_label'] == 'analog'
    assert ex['distance_u_swapped'] < 0.5 and ex['distance_u'] > 2.0
    assert ex['G_table'] == '0.00117'
    assert 'owner' in ex['exclude_from_refits']
    for r in out['value_points']:
        assert abs(r['distance_u'] - 1.0) < 1e-9
    # the callout is neither a value point nor excluded
    assert all(r['index'] != 2 for r in out['value_points'] + out['excluded'])


# ---------------------------------------------------------------------------
# RB-R10  CLI on the committed digitized YAMLs
# ---------------------------------------------------------------------------
def _refit(out, digitized=None, config=None, sources=None):
    cmd = [sys.executable, str(SCRIPT), 'refit', '--output-dir', str(out)]
    if digitized is not None:
        cmd += ['--digitized-dir', str(digitized)]
    if config is not None:
        cmd += ['--config', str(config)]
    if sources is not None:
        cmd += ['--sources-dir', str(sources)]
    return subprocess.run(cmd, env=_clean_env(), capture_output=True, text=True, check=False,
                          cwd=str(ROOT))


def _load_dig(directory=DIGITIZED):
    return {p.stem: dict(doc=yaml.safe_load(p.read_text()), sha256='') for p in
            sorted(Path(directory).glob('*.yaml'))}


@pytest.fixture(scope='module')
def refit_cli(tmp_path_factory):
    out = tmp_path_factory.mktemp('rb') / '00runs' / 'refit'
    proc = _refit(out)
    assert proc.returncode == 0, proc.stderr
    return out, json.loads((out / 'readings.json').read_text()), \
        json.loads((out / 'manifest.json').read_text())


def test_cli_record_shape_and_pins(refit_cli):
    out, body, man = refit_cli
    assert set(body['readings']) == {'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'F11'}
    assert man['msrnoise_model_values_seen'] is False
    assert man['artifacts']['readings.json']
    assert set(man['digitized']['files']) == set(M.DIGITIZED_IDS)
    for fid, sha in man['digitized']['files'].items():
        import hashlib
        assert sha == hashlib.sha256((DIGITIZED / f'{fid}.yaml').read_bytes()).hexdigest()
    assert body['stand_ins']['P_bowl_psia'] == 19.696
    assert not (out / 'readings.json.tmp').exists()


def test_cli_ruled_behaviors_on_the_committed_figures(refit_cli):
    _, body, _ = refit_cli
    r = body['readings']
    dig = _load_dig()
    # owner ruling 2026-11-13: a flagged bin in 4..17 makes B5 unavailable; the all-bins value beside it
    f8 = dig['tm2315_fig08']['doc']['panels'][0]
    for h in f8['histograms']:
        bins = {b['k']: b for b in h['bins']}
        flagged = [k for k in range(4, 18) if bins[k]['ambiguous']]
        rec = r['B5']['npsd_bar_fig8']['spectra'][h['id']]
        assert rec['available'] is (not flagged)
        assert sorted(int(k) for k in rec['flagged_bins']) == flagged
        w = {k: float(v) for k, v in M.b5_weights().items()}
        allv = sum(w[k] * bins[k]['y_value'] for k in range(4, 18)) / sum(w.values())
        assert rel(rec['npsd_bar_all_stored_bins'], allv, 1e-12)
        if flagged:
            assert 'npsd_bar' not in rec
    assert r['B5']['npsd_bar_fig8']['available'] == any(
        v['available'] for v in r['B5']['npsd_bar_fig8']['spectra'].values())
    # the two Fig. 11 dots with the arrows kept as printed are excluded from F11
    f11 = r['F11']
    assert len(f11['excluded']) == 2 and f11['n_value_points'] == 10
    assert {(e['scheme'], e['frequency_cps']) for e in f11['excluded']} == \
        {('cabs', '0.025'), ('analog', '0.025')}
    assert all(e['distance_u'] > 2.0 and e['distance_u_swapped'] < 2.0 for e in f11['excluded'])
    assert f11['n_within_2u'] == 10


def test_cli_b1_to_b4_equal_the_independent_recomputation(refit_cli):
    _, body, _ = refit_cli
    r = body['readings']
    dig = _load_dig()
    p10 = dig['tm2315_fig10']['doc']['panels'][0]
    # B1
    for cid, alpha in (('v0_0', ALPHA0), ('v0_0p1', ALPHA01)):
        curve = next(c for c in p10['curves'] if c['id'] == cid)
        u = curve['reading']['uncertainty']['y']
        nodes = [n for n in curve['reading']['nodes'] if not n.get('missing')]
        within = sum(abs(n['y_value'] - math.sqrt(3.7e-6 * n['node'] / alpha)) <= 2 * u
                     for n in nodes)
        got = r['B1']['curves'][cid]
        assert got['n_nodes'] == len(nodes) and got['n_within_2u'] == within
    # B2 (all points) and B3
    for sid, alpha in (('v0_0', ALPHA0), ('v0_0p1', ALPHA01)):
        ps = next(s for s in p10['point_sets'] if s['id'] == sid)
        exp = _b2_expected(ps, alpha)
        got = r['B2']['sets'][sid]['all']['estimators']
        for key in EST:
            assert rel(got[key]['alpha'], exp[key]['alpha'], 1e-12)
            assert rel(got[key]['u_alpha'], exp[key]['u_alpha'], 1e-5)
            assert got[key]['word'] == exp[key]['word']
    ps0 = next(s for s in p10['point_sets'] if s['id'] == 'v0_0')
    ref = b3_ref(SCALE * np.array([p['x_value'] for p in ps0['points']]),
                 [p['y_value'] for p in ps0['points']])
    b3 = r['B3']['fits']['all']
    assert abs(b3['V0'] - ref['V0']) < 1e-7 and rel(b3['alpha'], ref['alpha'], 1e-6)
    assert rel(b3['ratio_R0p1_over_Rmin'], ref['R01'] / ref['R_min'], 1e-6)
    # B4
    ref4 = _b4_ref([p['x_value'] for p in ps0['points']])
    for key, v0t in (('0', 0.0), ('0.1', 0.1)):
        assert r['B4']['truths'][key]['fraction_V0_fit_le_0p05'] == float(np.mean(ref4[v0t][0] <= 0.05))


def test_cli_b5_to_b8_on_the_committed_figures(refit_cli):
    _, body, _ = refit_cli
    r = body['readings']
    dig = _load_dig()
    # B6: ratio direction and band on the real points
    p4 = dig['tm2315_fig04']['doc']['panels'][0]
    s30 = next(s for s in p4['point_sets'] if s['id'] == 'vf030')
    s95 = next(s for s in p4['point_sets'] if s['id'] == 'vf0095')
    ux = max(s30['reading']['uncertainty']['x'], s95['reading']['uncertainty']['x'])
    pairs = []
    for p in sorted(s30['points'], key=lambda p: p['x_value']):
        if 0.2 <= p['x_value'] <= 3.0:
            q = min(s95['points'], key=lambda q: abs(q['x'] - p['x']))
            if abs(q['x'] - p['x']) <= 2 * ux:
                pairs.append(10 ** (p['y'] - q['y']))
    got = r['B6']['readings']['all']
    assert got['n_pairs'] == len(pairs) and len(pairs) >= 5
    assert rel(got['geometric_mean_ratio'], 10 ** np.mean(np.log10(pairs)), 1e-12)
    # B7 chain
    p3 = dig['tm2318_fig03a']['doc']['panels'][0]
    node = next(n for n in p3['curves'][0]['reading']['nodes'] if abs(n['node'] - 0.025) < 1e-12)
    for m, g in (('A', FIX['table4_calc']['A'][0]), ('B', FIX['table4_calc']['B'][0])):
        drdp = float(g) / node['y_value']
        assert rel(r['B7']['models'][m]['drho_dP_per_psi'], drdp, 1e-12)
        assert rel(r['B7']['models'][m]['P_equivalent_psia'], 0.0018 * 0.064 / drdp, 1e-12)
    # B8 difference in linear NPSD at the log-nearest symbols
    p9 = dig['tm2318_fig09']['doc']['panels'][0]
    sa = next(s for s in p9['point_sets'] if s['id'] == 'a_with')
    sb = next(s for s in p9['point_sets'] if s['id'] == 'b_without')
    near = lambda s: min(s['points'], key=lambda p: abs(math.log10(p['x_value']) - math.log10(0.025)))
    assert rel(r['B8']['A_minus_B'], near(sa)['y_value'] - near(sb)['y_value'], 1e-12)
    # B5 beside values: Fig. 10 extremes carry the 3.7e-6 scale
    p10 = dig['tm2315_fig10']['doc']['panels'][0]
    xs = [p['x_value'] for p in p10['point_sets'][0]['points']]
    assert rel(r['B5']['fig10_extreme_npsd_bar']['min'], 3.7e-6 * min(xs), 1e-12)


def test_cli_refuses_existing_output_and_outside_00runs(tmp_path, refit_cli):
    out, _, _ = refit_cli
    p = _refit(out)
    assert p.returncode == 2 and 'exists' in p.stderr
    if not Path('/dev/shm').is_dir():
        pytest.skip('no /dev/shm')
    # a path with no 00runs component (the scratch of a worktree may lie below one)
    p = _refit(Path('/dev/shm') / 'msrnoise_rb_never_written')
    assert p.returncode == 2 and '00runs' in p.stderr
    assert not Path('/dev/shm/msrnoise_rb_never_written').exists()


def _copy_dig(tmp_path):
    d = tmp_path / '00runs' / 'dig'
    d.mkdir(parents=True)
    for p in DIGITIZED.glob('*.yaml'):
        (d / p.name).write_bytes(p.read_bytes())
    return d


def test_cli_refuses_a_digitized_file_without_msrnoise_values_seen(tmp_path):
    for mode in ('absent', 'true'):
        d = _copy_dig(tmp_path / mode)
        p = d / 'tm2315_fig10.yaml'
        doc = yaml.safe_load(p.read_text())
        if mode == 'absent':
            del doc['msrnoise_values_seen']
        else:
            doc['msrnoise_values_seen'] = True
        p.write_text(yaml.safe_dump(doc))
        r = _refit(tmp_path / mode / '00runs' / 'o', digitized=d)
        assert r.returncode == 2, mode
        assert 'msrnoise_values_seen' in r.stderr
        assert not (tmp_path / mode / '00runs' / 'o' / 'readings.json').exists()


def test_cli_refuses_a_source_pin_that_differs_from_the_transcription(tmp_path):
    d = _copy_dig(tmp_path)
    p = d / 'tm2318_fig09.yaml'
    doc = yaml.safe_load(p.read_text())
    doc['source']['sha256'] = '0' * 64
    p.write_text(yaml.safe_dump(doc))
    r = _refit(tmp_path / '00runs' / 'o', digitized=d)
    assert r.returncode == 2 and 'pin' in r.stderr
    d2 = _copy_dig(tmp_path / 'b')
    doc = yaml.safe_load((d2 / 'tm2318_fig09.yaml').read_text())
    doc['source']['file'] = 'other.pdf'
    (d2 / 'tm2318_fig09.yaml').write_text(yaml.safe_dump(doc))
    assert _refit(tmp_path / 'b' / '00runs' / 'o', digitized=d2).returncode == 2


def test_cli_refuses_missing_extra_wrongformat_and_wrong_id(tmp_path):
    d = _copy_dig(tmp_path / 'm')
    (d / 'tm2315_fig04.yaml').unlink()
    assert _refit(tmp_path / 'm' / '00runs' / 'o', digitized=d).returncode == 2
    d = _copy_dig(tmp_path / 'e')
    (d / 'extra.yaml').write_text('a: 1\n')
    r = _refit(tmp_path / 'e' / '00runs' / 'o', digitized=d)
    assert r.returncode == 2 and 'unknown files' in r.stderr
    d = _copy_dig(tmp_path / 'f')
    doc = yaml.safe_load((d / 'tm2315_fig07.yaml').read_text())
    doc['format'] = 'msrnoise-msre-void-digitized/2'
    (d / 'tm2315_fig07.yaml').write_text(yaml.safe_dump(doc))
    assert _refit(tmp_path / 'f' / '00runs' / 'o', digitized=d).returncode == 2
    d = _copy_dig(tmp_path / 'i')
    doc = yaml.safe_load((d / 'tm2315_fig07.yaml').read_text())
    doc['id'] = 'tm2315_fig04'
    (d / 'tm2315_fig07.yaml').write_text(yaml.safe_dump(doc))
    assert _refit(tmp_path / 'i' / '00runs' / 'o', digitized=d).returncode == 2
    assert _refit(tmp_path / '00runs' / 'nodir', digitized=tmp_path / 'nonexistent').returncode == 2


def test_cli_wrong_pdf_pin_in_sources_dir_refuses(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'ORNL-TM-2315.pdf').write_bytes(b'not the report')
    (src / 'ORNL-TM-2318.pdf').write_bytes(b'not the report either')
    r = _refit(tmp_path / '00runs' / 'o', sources=src)
    assert r.returncode == 2 and not (tmp_path / '00runs' / 'o').exists()


# ---------------------------------------------------------------------------
# RB-R11  record binding (skips without 00runs/)
# ---------------------------------------------------------------------------
def test_stored_record_equals_a_fresh_refit(refit_cli):
    RECORD = _record()
    if RECORD is None or not readable_file(RECORD / 'readings.json'):
        pytest.skip('record 00runs/void/2026-11-13/rb-refit-r3 absent')
    _, body, _ = refit_cli
    stored = json.loads((RECORD / 'readings.json').read_text())
    assert stored['digitized'] == body['digitized']        # the YAMLs are the ones of record

    def same(a, b, path=''):
        if isinstance(a, dict):
            assert isinstance(b, dict) and a.keys() == b.keys(), path
            for k in a:
                same(a[k], b[k], f'{path}/{k}')
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f'{path}[{i}]')
        elif isinstance(a, float):
            assert rel(a, b, 1e-9), (path, a, b)
        else:
            assert a == b, path
    same(stored['readings'], body['readings'])
