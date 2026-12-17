"""TASK-20261012-01 P1: the IET book two-group static-fuel closed form of
``msrnoise.literature`` (``iet_cross_sections``, ``iet_roots``,
``iet_green_matrix``, ``iet_collapse``, ``iet_kinf``), gates A1-A7 of the card.

Written by the test author from the card, the notebook cells (read with the
test author's own box reader, never evaluated) and the committed
implementation (6c0afe0); every reference is the test author's own.

Source, used with the author's permission relayed by the owner (2026-10-12):
I. Pazsit, *IET_book* (companion files of I. Pazsit, H.-N. Tran, Z. Elter
(eds.), *Surveillance and Diagnostics of Next Generation Nuclear Reactors*,
IET 2025, doi:10.1049/PBPO233E), https://github.com/imre-chalmers-se/IET_book,
commit 4c73e8281f5e2917e8ad6767561d111fe545391c: ``twogroup_unified.nb`` (git
blob c2b6ed20f, oracle O1), ``twogroup.nb`` (blob fd1a119, oracle O2, a
disclosed post-look regression selection) and the data files
``data/msfr_erg4_inf.json`` and ``data/active/<core>.json``. No LICENSE at
that commit; only derived numbers are committed (OQ-1, OQ-2).

Fixtures (``tests/fixtures``):

* ``iet_book_nb_oracle.json`` (``make_iet_book_nb_fixture.py``, stdlib only,
  ``python3 -I``): the decimated stored plot coordinates of both notebooks,
  every 10th point of each stored segment plus its last, each with the blob
  sha, cell label, segment and point index, colour and component;
* ``iet_book_references.json`` (``make_iet_book_references.py``, system
  ``python3`` with mpmath, no msrnoise, no numpy): the test author's
  transcription of the ten data files (verified bit for bit with
  ``--check-data``), the collapse, k_inf and omega = 0 roots at 60 digits, the
  roots at 50 digits and the Green's matrix by 4 x 4 single shooting at 94-196
  digits (A4).

The model, in the notebook's terms (D form with +delta, exp(+i omega t),
centred x in [-a, a], zero flux at x = +-a; In[86]):
    D1 G1j'' - Sigma_1 G1j + N_2 G2j = delta_1j delta(x - x0),
    D2 G2j'' - Sigma_2 G2j + Sigma_R2 G1j = delta_2j delta(x - x0),
    chi_g(w) = (1 - beta) chi_pg + beta lambda/(lambda + i w) chi_dg,
    Sigma_1 = Sigma_a1 + i w/v1 + Sigma_R - chi_1 nuSf1, Sigma_2 = Sigma_a2 +
    i w/v2 - chi_2 nuSf2, Sigma_R2 = Sigma_R + chi_2 nuSf1, N_2 = chi_1 nuSf2,
with Sigma_R = SigR1 - Siga1 (In[3]) and the collapse Sigma_ag <- Sigma_ag +
D_g (B_m^2 - (pi/(2a))^2) (In[28], In[75]-In[76]). The plots show
ArgDeg[z] = Arg[z] 180/pi (In[120]) of the quantity named in the fixture.

Every tolerance is the card's, preregistered; the value measured at 6c0afe0
(owl, native kernel; the closed form uses no BLAS) is given per test. The
module needs no 00runs/ data. An opt-in check regenerates the oracle fixture
from the notebook copies (``MSRNOISE_IET_NB_DIR``, a directory holding
``twogroup_unified.nb`` and ``twogroup.nb``) and judges every stored point.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import msrnoise.literature as lit

FIX = Path(__file__).parent / 'fixtures'
ORACLE = json.loads((FIX / 'iet_book_nb_oracle.json').read_text())
REFS = json.loads((FIX / 'iet_book_references.json').read_text())
SYS = REFS['systems']
NAMES = tuple(SYS)                                    # the card's ten systems
FAST = ('Allegro', 'LFRSMR', 'MSFR', 'SFR', 'MSFR_erg4_nb')
THERMAL = ('FHR', 'LWRSMR', 'MSDR', 'MSRE', 'PWRSMR')
EPS = np.finfo(float).eps

STATIC = ('D1', 'D2', 'nu_sigma_f1', 'nu_sigma_f2', 'sigma_a1', 'sigma_a2', 'sigma_r',
          'beta', 'chi_p1', 'chi_p2', 'chi_d1', 'chi_d2')
KINF = tuple(k for k in STATIC if k not in ('D1', 'D2'))

OMEGA_BAND = tuple(10 ** (-1 + k / 5) for k in range(26))       # card grids
OMEGA_DC = tuple(10 ** (-3 + k / 5) for k in range(10))
F_X0 = (0.1, 0.31, 0.5, 0.9)
A5_OMEGAS = (1.0e-3, 0.1, 10.0, 1.0e4)

# SSM 2013:04 Table 9 (report p. 31), the four systems of A6 (a = H/2); as in
# tests/test_literature_closed_forms.py and configs/benchmarks/ssm2013_04_2g.yaml.
T9 = {
    'MOX': dict(H=367.0, D1=1.4719, D2=0.5364, nu_sigma_f1=0.0189, nu_sigma_f2=0.2839,
                sigma_a1=0.0168, sigma_a2=0.2818, sigma_r=0.0083, lam=0.0860, beta=0.0040,
                v1=5.0806e7, v2=2.8216e5),
    'PWR': dict(H=365.8, D1=1.4375, D2=0.3723, nu_sigma_f1=0.0056, nu_sigma_f2=0.1405,
                sigma_a1=0.0112, sigma_a2=0.1022, sigma_r=0.0151, lam=0.0881, beta=0.0054,
                v1=1.8222e7, v2=4.1388e5),
    'BWR': dict(H=368.0, D1=1.7986, D2=0.4342, nu_sigma_f1=0.0039, nu_sigma_f2=0.0740,
                sigma_a1=0.0074, sigma_a2=0.0581, sigma_r=0.0131, lam=0.0848, beta=0.0058,
                v1=1.7549e7, v2=3.9040e5),
    'CANDU': dict(H=594.0, D1=1.4068, D2=0.8696, nu_sigma_f1=0.0007, nu_sigma_f2=0.0084,
                  sigma_a1=0.0011, sigma_a2=0.0057, sigma_r=0.0100, lam=0.0848, beta=0.0058,
                  v1=4.3740e9, v2=2.4190e6),
}

# twogroup.nb In[194] (BKP 1979), the data of O2: Sigma_1 = Sigma_a1 + Sigma_R = 0.02004 is
# set directly (the cell's Sigma_a1 = 0.07254 is unused), chi = (1, 0); a = H/2 with H =
# 368.01680180719 (In[207]). 0.02004 - 0.01271 + 0.01271 == 0.02004 in doubles.
BKP = dict(D1=1.709, D2=0.5290, nu_sigma_f1=0.004653, nu_sigma_f2=0.07254,
           sigma_a1=0.02004 - 0.01271, sigma_a2=0.05940, sigma_r=0.01271, beta=0.007, lam=0.1,
           v1=1.7549e7, v2=3.9040e5, chi_p1=1.0, chi_p2=0.0, chi_d1=1.0, chi_d2=0.0)
BKP_A = 184.008400903595

# notebook prints (twogroup_unified.nb): k_inf In[28] (raw data) and In[79] (collapsed)
KINF_PRINTED = {'raw': 1.0030082783984726, 'collapsed': 1.0087437990518642}


def raw(name):
    return dict(SYS[name]['raw'])


def collapsed(name):
    """The collapsed set through the module (iet_collapse at the system's a)."""
    p = raw(name)
    c = lit.iet_collapse(a=SYS[name]['a'], **{k: p[k] for k in STATIC})
    return dict(p, sigma_a1=c['sigma_a1'], sigma_a2=c['sigma_a2'])


def G(name, x, x0, w, *, form='D', xs=None, a=None):
    xs = collapsed(name) if xs is None else xs
    return lit.iet_green_matrix(x, x0, w, a=SYS[name]['a'] if a is None else a, form=form,
                                **xs)


def my_terms(p, w):
    """The test author's In[86]: (Sigma_1, Sigma_2, Sigma_R2, N_2) at omega w."""
    s = 1j * w
    delayed = p['beta'] * p['lam'] / (p['lam'] + s)
    chi1 = (1 - p['beta']) * p['chi_p1'] + delayed * p['chi_d1']
    chi2 = (1 - p['beta']) * p['chi_p2'] + delayed * p['chi_d2']
    S1 = p['sigma_a1'] + s / p['v1'] + p['sigma_r'] - chi1 * p['nu_sigma_f1']
    S2 = p['sigma_a2'] + s / p['v2'] - chi2 * p['nu_sigma_f2']
    return S1, S2, p['sigma_r'] + chi2 * p['nu_sigma_f1'], chi1 * p['nu_sigma_f2']


def wrapped_deg(d):
    return np.abs((np.asarray(d) + 180.0) % 360.0 - 180.0)


# ----------------------------------------------------------------- the oracle fixture

IJ = {'G11': (0, 0), 'G12': (0, 1), 'G21': (1, 0), 'G22': (1, 1)}


def quantity(Gm, comp):
    """The plotted quantity: G_ij, -G_ij, G11 - G12, -G11 + G12, G21 - G22, -G21 + G22
    and the adjoint G^dag_ij (twogroup.nb In[50]-In[55]: N_2 and Sigma_R exchanged, i.e.
    the transposed operator, so G^dag(x, x0) = G(x0, x)^T = G(x, x0)^T by the symmetry
    in (x, x0) of A5)."""
    g = lambda c: Gm[..., IJ[c][0], IJ[c][1]]                       # noqa: E731
    if comp.endswith('dag'):
        i, j = IJ[comp[:3]]
        return Gm[..., j, i]
    table = {'G11-G12': lambda: g('G11') - g('G12'), '-G11+G12': lambda: -g('G11') + g('G12'),
             'G21-G22': lambda: g('G21') - g('G22'), '-G21+G22': lambda: -g('G21') + g('G22')}
    if comp in table:
        return table[comp]()
    if comp.startswith('-'):
        return -g(comp[1:])
    return g(comp)


def plot(cell, notebook):
    found = [p for p in ORACLE['plots'] if p['cell'] == cell and p['notebook'] == notebook]
    assert len(found) == 1
    return found[0]


def plot_rows(p):
    rows = [r for r in ORACLE['rows'] if r[0] == p['blob'] and r[1] == p['cell']]
    assert rows
    return rows


def model_vs_stored(p, xs, a):
    """Per component (a curve: the union of its segments): (model, stored, x) arrays of
    the plot's fixture points."""
    out = {}
    for r in plot_rows(p):
        out.setdefault(r[5], []).append((r[6], r[7]))
    res = {}
    for comp, pts in out.items():
        xv = np.array([u for u, _ in pts])
        yv = np.array([v for _, v in pts])
        if p['axis'] == 'x':
            Gm = lit.iet_green_matrix(xv, float(p['x0']), float(p['omega']), a=a, form='D',
                                      **xs)
        else:
            Gm = lit.iet_green_matrix(float(p['x']), float(p['x0']), np.exp(xv), a=a,
                                      form='D', **xs)
        q = quantity(Gm, comp)
        if p['kind'] == 'abs':
            m = np.abs(q)
        elif p['kind'] == 'ln_abs':
            m = np.log(np.abs(q))
        else:
            m = np.degrees(np.angle(q))
        res[comp] = (m, yv, xv)
    return res


O1_SPATIAL = ('Out[145]', 'Out[150]', 'In[137]', 'Out[151]', 'Out[152]', 'Out[153]')
O1_FREQ = ('Out[157]', 'Out[167]')
O2_SPATIAL = ('Out[222]', 'Out[223]', 'Out[59]', 'Out[63]')
U_NB, T_NB = 'twogroup_unified.nb', 'twogroup.nb'
ERG4_A = 220.0


def test_reference_systems_are_the_card_systems():
    """The ten systems of the references (the test author's transcription of the JSON
    literals, checked bit for bit against the files at 4c73e82 by the generator's
    --check-data) carry the card's facts (F1): a = R for the nine cores, 220 for the
    notebook's case; Sigma_R = SigR1 - Siga1 in doubles (In[3]); fast cores with chi_p2 >
    0 and chi_d != chi_p, thermal cores with chi_p = chi_d = (1, 0); Chi1p + Chi2p = 1
    exactly in all ten; Chi1d + Chi2d - 1 = +4e-7 (Allegro, LFRSMR), -4e-7 (MSFR), -3e-7
    (SFR), 0 elsewhere (to 1e-15: the raw delayed spectra of A4 and the solver
    normalization of OQ-5)."""
    assert set(NAMES) == set(FAST) | set(THERMAL) and len(NAMES) == 10
    assert SYS['MSFR_erg4_nb']['a'] == 220.0
    miss = {'Allegro': 4e-7, 'LFRSMR': 4e-7, 'MSFR': -4e-7, 'SFR': -3e-7}
    for name in NAMES:
        p = raw(name)
        assert p['sigma_r'] > 0 and p['chi_p1'] + p['chi_p2'] == 1.0
        assert abs(p['chi_d1'] + p['chi_d2'] - 1 - miss.get(name, 0.0)) <= 1e-15, name
        if name in THERMAL:
            assert (p['chi_p1'], p['chi_p2'], p['chi_d1'], p['chi_d2']) == (1.0, 0.0, 1.0, 0.0)
        else:
            assert p['chi_p2'] > 0 and p['chi_d1'] != p['chi_p1']
        assert SYS[name]['collapsed']['sigma_r'] == p['sigma_r']
    assert SYS['MSFR']['a'] == 112.75 and SYS['LWRSMR']['a'] == 139.77366
    assert SYS['MSFR_erg4_nb']['raw']['sigma_r'] == 0.032988 - 0.00260927 == 0.030378730000000003


def test_oracle_fixture_is_the_declared_decimation():
    """The fixture holds exactly the points of the rule (index % 10 == 0 plus the last of
    every stored segment), each carrying the notebook's blob sha, the cell label, the
    segment and point index, the colour and the component of its plot's segment table;
    the thirteen plots of A1-A3 are there with the components of their plot commands."""
    blobs = {v['blob'] for v in ORACLE['notebooks'].values()}
    assert blobs == {'c2b6ed20fd3f91a401c745d1f9278b2b60d15027',
                     'fd1a1191877c4c42c4cd565fbadc5d9041511711'}
    assert ORACLE['commit'] == '4c73e8281f5e2917e8ad6767561d111fe545391c'
    assert ORACLE['columns'] == ['blob', 'cell', 'segment', 'point', 'colour', 'component',
                                 'x', 'y']
    cells = {(p['notebook'], p['cell']) for p in ORACLE['plots']}
    assert cells == {(U_NB, c) for c in O1_SPATIAL + O1_FREQ} | \
        {(T_NB, c) for c in O2_SPATIAL + ('Out[120]',)}
    seen = set()
    for p in ORACLE['plots']:
        assert p['blob'] == ORACLE['notebooks'][p['notebook']]['blob']
        rows = plot_rows(p)
        by_seg = {}
        for r in rows:
            by_seg.setdefault(r[2], []).append(r)
        assert sorted(by_seg) == [s['segment'] for s in p['segments']]
        for s in p['segments']:
            want = sorted({i for i in range(s['points']) if i % 10 == 0} | {s['points'] - 1})
            got = [r[3] for r in by_seg[s['segment']]]
            assert got == want, (p['cell'], s['segment'])
            assert {(r[4], r[5]) for r in by_seg[s['segment']]} == {(s['colour'],
                                                                    s['component'])}
            assert p['tags'][str(s['tag'])] == s['component']
        for r in rows:
            key = (r[0], r[1], r[2], r[3])
            assert key not in seen
            seen.add(key)
            assert all(math.isfinite(v) for v in r[6:])
    assert len(seen) == len(ORACLE['rows'])
    # the plot commands' list orders (In[142]: PlotStyle {Blue, Green, Orange, Red})
    assert plot('Out[145]', U_NB)['tags'] == {'1': 'G11', '2': 'G12', '3': 'G21', '4': 'G22'}
    assert plot('Out[222]', T_NB)['tags'] == {'1': 'G11', '2': 'G21', '3': 'G12', '4': 'G22'}
    assert {s['colour'] for s in plot('Out[145]', U_NB)['segments']} == {
        'RGBColor[0,0,1]', 'RGBColor[0,1,0]', 'RGBColor[1,0.5,0]', 'RGBColor[1,0,0]'}


# ----------------------------------------------------------------- A1, A2 (oracle O1)

@pytest.mark.parametrize('cell', O1_SPATIAL)
def test_A1_spatial_curves_of_twogroup_unified(cell):
    """A1: MSFR erg4 data (blob 5784b17), a = 220 with the module's collapse, raw spectra:
    at every fixture point |model - stored| <= 1e-9 x the curve's max |stored|
    (magnitudes) and <= 1e-8 degrees (phases, mod 360). Measured at 6c0afe0: <= 1.6e-13
    of the curve maximum and <= 2.9e-13 degrees."""
    p = plot(cell, U_NB)
    xs = collapsed('MSFR_erg4_nb')
    assert xs['chi_p1'] + xs['chi_p2'] == 1.0 and xs['chi_d1'] + xs['chi_d2'] == 1.0
    for comp, (m, y, x) in model_vs_stored(p, xs, ERG4_A).items():
        if p['kind'] == 'abs':
            assert np.abs(m - y).max() <= 1e-9 * np.abs(y).max(), (cell, comp)
        else:
            assert wrapped_deg(m - y).max() <= 1e-8, (cell, comp)


def _count_rule(p, xs, a, tight, loose):
    """A2's rule per curve: at most 5 fixture points above the tight limit, none above
    the loose one. Returns {component: (count above tight, max deviation)}."""
    out = {}
    for comp, (m, y, x) in model_vs_stored(p, xs, a).items():
        d = np.abs(m - y) if p['kind'] == 'ln_abs' else wrapped_deg(m - y)
        out[comp] = (int((d > tight).sum()), float(d.max()))
        assert (d > tight).sum() <= 5 and d.max() <= loose, (p['cell'], comp, out[comp])
    return out


@pytest.mark.parametrize('cell', O1_FREQ)
def test_A2_frequency_curves_of_twogroup_unified(cell):
    """A2: Out[157] (ln |G_ij(100, 0, omega)| against ln omega) and Out[167] (degrees),
    omega in [0.05, 2e4]: per curve at most 5 fixture points with |delta ln|G|| > 1e-9
    (resp. |delta phase| > 1e-7 deg) and none above 1e-3 (resp. 1e-2 deg). Measured at
    6c0afe0 on the fixture: no point above the tight limits (<= 2.3e-13 ln, Out[157] G21
    at 11.19 rad/s; <= 5.1e-11 deg, Out[167] -G11 at 0.05 rad/s); on every stored point
    (opt-in check) 1-3 points per curve, max 1.38e-4 ln and 7.3e-4 deg (Mathematica
    plotting artifacts, card F3)."""
    p = plot(cell, U_NB)
    tight, loose = (1e-9, 1e-3) if p['kind'] == 'ln_abs' else (1e-7, 1e-2)
    out = _count_rule(p, collapsed('MSFR_erg4_nb'), ERG4_A, tight, loose)
    assert set(out) == ({'G11', 'G12', 'G21', 'G22'} if p['kind'] == 'ln_abs'
                        else {'-G11', '-G12', '-G21', '-G22'})


# ----------------------------------------------------------------- A3 (oracle O2)

@pytest.mark.parametrize('cell', O2_SPATIAL)
def test_A3_twogroup_regression_spatial(cell):
    """A3 (disclosed post-look regression, OQ-11): twogroup.nb with the BKP 1979 data,
    chi = (1, 0), a = 184.008400903595 cm: Out[222] (|G11|, |G21|, |G12|, |G22|, In[222]'s
    order), Out[223] (|G21 - G22|), Out[59] (the adjoint |G^dag_ij| = |G_ji|) and Out[63]
    (|G22^dag|, |G22|) at x0 = 0, omega = 10: <= 1e-9 of the curve maximum. Measured
    <= 5.5e-15 (Out[222] G12 and Out[59] G21^dag at x = -10.85 cm; 6.0e-15 on every
    stored point)."""
    p = plot(cell, T_NB)
    for comp, (m, y, x) in model_vs_stored(p, BKP, BKP_A).items():
        assert np.abs(m - y).max() <= 1e-9 * np.abs(y).max(), (cell, comp)


def test_A3_twogroup_regression_frequency():
    """A3: Out[120] (ln |G_ij(0, 0, omega)|, omega in [1e-3, 1e3]) under A2's count rule.
    Measured: one fixture point per curve above 1e-9 (omega = 1.806 rad/s, <= 6.2e-8; on
    every stored point two per curve, <= 3.7e-6), the rest <= 9.5e-14 (G21 at 16.76
    rad/s, a fixture point; the same on every stored point)."""
    out = _count_rule(plot('Out[120]', T_NB), BKP, BKP_A, 1e-9, 1e-3)
    assert set(out) == {'G11', 'G12', 'G21', 'G22'}


# ----------------------------------------------------------------- A4 (mpmath)

@pytest.mark.parametrize('case', range(len(REFS['a4'])))
def test_A4_matches_the_extended_precision_shooting(case):
    """A4: MSFR_erg4_nb (a = 220), MSFR and LWRSMR (a = R, raw chi_d), omega in {1e-3,
    0.1, 10, 1e4}, x0 in {0, 0.37a}, nine x in [-0.95a, 0.95a]: the module agrees with the
    4 x 4 shooting at 94-196 digits to <= 1e-10 relative to the maximum per component.
    Both sides take the same doubles (the collapsed Sigma_a as the nearest doubles of the
    exact collapse; the module's own collapse is checked against them below). Measured at
    6c0afe0: <= 8.2e-14 for omega >= 0.1; at 1e-3 rad/s, where the slab is near critical
    and G ~ 1/omega amplifies the roundoff of mu^2 (its P carries a cancellation of about
    two digits), 2.97e-11 (erg4), 1.57e-11 (MSFR), 6.5e-12 (LWRSMR): margins 3.4, 6.4,
    15."""
    r = REFS['a4'][case]
    xs = SYS[r['system']]['collapsed']
    Gm = lit.iet_green_matrix(np.array(r['x']), r['x0'], r['omega'], a=r['a'], form='D', **xs)
    ref = np.array([[[complex(*r['G'][k][i][j]) for j in (0, 1)] for i in (0, 1)]
                    for k in range(len(r['x']))])
    err = np.abs(Gm - ref).max(axis=0) / np.abs(ref).max(axis=0)
    assert (err <= 1e-10).all(), (r['system'], r['omega'], r['x0'], err)


def test_roots_match_the_references_and_vieta():
    """iet_roots of the collapsed sets against the 50-digit roots, each root relative to
    itself <= 1e-11 (measured <= 1.6e-13, LWRSMR at 10 rad/s); Vieta's relations nu^2 -
    mu^2 = s and mu^2 nu^2 = -p of the module's own terms."""
    for r in REFS['roots']:
        xs = SYS[r['system']]['collapsed']
        mu2, nu2 = lit.iet_roots(r['omega'], **xs)
        m, n = complex(*r['mu2']), complex(*r['nu2'])
        assert abs(mu2 - m) <= 1e-11 * abs(m) and abs(nu2 - n) <= 1e-11 * abs(n), r
        S1, S2, SR2, N2 = my_terms(xs, r['omega'])
        s = S1 / xs['D1'] + S2 / xs['D2']
        q = (S1 * S2 - SR2 * N2) / (xs['D1'] * xs['D2'])
        assert abs(nu2 - mu2 - s) <= 1e-13 * abs(nu2)
        assert abs(mu2 * nu2 + q) <= 1e-12 * abs(q)


@pytest.mark.parametrize('w', (0.0, 0.5))
def test_roots_vieta_stable_on_both_branches(w):
    """'Vieta-stable as b5_roots' (card P1): with no coupling (nu_sigma_f = 0, Sigma_R =
    0) the roots are exact, -Sigma_2/D2 and Sigma_1/D1 (Re s > 0) or -Sigma_1/D1 and
    Sigma_2/D2 (Re s < 0, a group-1 production above its removal), one of them 1e-8 of
    the other: the root formed with cancellation loses eight digits, the module's must not
    (<= 1e-12 relative; measured <= 2e-16). Kills an inverted Vieta branch (M13). Third
    case, complex s with Im s > Re s > 0 (REV-b7b62cf-01): Sigma_1 = 1e-8 + 1e-30 i,
    Sigma_2 = 0.1 + 1 i (omega = 1 rad/s, v2 = 1 cm/s), roots exactly -Sigma_1/D1 and
    Sigma_2/D2 (the principal root r = (Sigma_2 - Sigma_1)/2 has Re r > 0); the branch
    test must use Re(conj(s) r), since Re(s r) < 0 here picks the cancelling form (the
    no-conj mutant V23 is off by 1.7e-10; the module within 1.7e-16)."""
    base = dict(D1=1.0, D2=1.0, nu_sigma_f2=0.0, sigma_r=0.0, beta=0.0, lam=0.1, v1=1.0e30,
                v2=1.0e30, chi_p1=1.0, chi_p2=0.0, chi_d1=1.0, chi_d2=0.0)
    s2 = 1.0e-8 * (1 + 0.25j * (w > 0))
    # branch Re s > 0: Sigma_1 = 1, Sigma_2 = 1e-8 (x (1 + 0.25 i) at w > 0 via v2)
    xs = dict(base, nu_sigma_f1=0.0, sigma_a1=1.0, sigma_a2=1.0e-8)
    if w:
        xs['v2'] = w / (0.25e-8)
    mu2, nu2 = lit.iet_roots(w, **xs)
    assert abs(mu2 - (-s2)) <= 1e-12 * abs(s2) and abs(nu2 - 1.0) <= 1e-12
    # branch Re s < 0: Sigma_1 = 1 - 2 = -1 (chi_1 nu_sigma_f1 = 2), Sigma_2 = 1e-8
    xs = dict(base, nu_sigma_f1=2.0, sigma_a1=1.0, sigma_a2=1.0e-8)
    if w:
        xs['v2'] = w / (0.25e-8)
    S1, S2, _, _ = my_terms(xs, w)
    assert (S1 / xs['D1'] + S2 / xs['D2']).real < 0
    mu2, nu2 = lit.iet_roots(w, **xs)
    assert abs(mu2 - 1.0) <= 1e-12 and abs(nu2 - s2) <= 1e-12 * abs(s2)
    # complex s, Im s > Re s: the exact Sigma_g written out (In[86] with no coupling)
    xs = dict(base, nu_sigma_f1=0.0, sigma_a1=1.0e-8, sigma_a2=0.1, v2=1.0)
    sig1, sig2 = complex(1.0e-8, 1.0 / 1.0e30), complex(0.1, 1.0)
    s3 = sig1 + sig2
    assert s3.imag > s3.real > 0 and (s3 * (sig2 - sig1) / 2).real < 0
    mu2, nu2 = lit.iet_roots(1.0, **xs)
    assert abs(mu2 + sig1) <= 1e-12 * abs(sig1) and abs(nu2 - sig2) <= 1e-12 * abs(sig2)


# ----------------------------------------------------------------- collapse and k_inf

@pytest.mark.parametrize('name', NAMES)
def test_collapse_matches_the_references(name):
    """iet_collapse at the system's a (R; 220 for the notebook's case) against the
    60-digit collapse of the same doubles: the collapsed Sigma_a within 1e-13 relative of
    the nearest doubles (measured <= 5.1e-16), B_m^2 within 1e-12 (<= 4.5e-14, erg4, a
    cancellation of the printed In[28] form), B2diff within 1e-11 (the shift is negative
    for PWRSMR and erg4: absorption removed); the other inputs are returned unchanged."""
    s = SYS[name]
    p = raw(name)
    c = lit.iet_collapse(a=s['a'], **{k: p[k] for k in STATIC})
    assert set(c) == {'sigma_a1', 'sigma_a2', 'B2_material', 'B2diff'}
    for g in ('sigma_a1', 'sigma_a2'):
        assert abs(c[g] - s['collapsed'][g]) <= 1e-13 * s['collapsed'][g], (name, g)
    assert abs(c['B2_material'] - float(s['B2_material'])) <= 1e-12 * float(s['B2_material'])
    assert abs(c['B2diff'] - float(s['B2diff'])) <= 1e-11 * abs(float(s['B2diff']))
    assert (float(s['B2diff']) < 0) == (name in ('PWRSMR', 'MSFR_erg4_nb'))


@pytest.mark.parametrize('name', NAMES)
def test_A7_collapsed_slab_is_critical(name):
    """A7: iet_roots(0, collapsed) gives |mu^2(0)/(pi/(2a))^2 - 1| <= 1e-11 on the ten
    systems (measured <= 1.2e-14, MSDR 1.11e-14; erg4 6.2e-15); nu^2(0) > 0 and both
    roots real at omega = 0."""
    a = SYS[name]['a']
    mu2, nu2 = lit.iet_roots(0.0, **collapsed(name))
    assert abs(mu2 / (math.pi / (2 * a)) ** 2 - 1) <= 1e-11
    assert mu2.imag == 0 and nu2.imag == 0 and nu2.real > 0


def test_kinf_as_printed_and_as_referenced():
    """iet_kinf (In[28], a diagnostic): the notebook prints 1.0030082783984726 before and
    1.0087437990518642 after the collapse (In[79]); the module gives both within 4 ulps
    (measured: equal) from the raw data and from its own collapse; on the ten systems
    within 4 ulps of the 60-digit value of the same doubles (measured <= 1 ulp)."""
    p = raw('MSFR_erg4_nb')
    assert abs(lit.iet_kinf(**{k: p[k] for k in KINF}) - KINF_PRINTED['raw']) \
        <= 4 * EPS * KINF_PRINTED['raw']
    c = collapsed('MSFR_erg4_nb')
    assert abs(lit.iet_kinf(**{k: c[k] for k in KINF}) - KINF_PRINTED['collapsed']) \
        <= 4 * EPS * KINF_PRINTED['collapsed']
    for name in NAMES:
        for which, xs in (('kinf_raw', SYS[name]['raw']),
                          ('kinf_collapsed', SYS[name]['collapsed'])):
            want = float(SYS[name][which])
            got = lit.iet_kinf(**{k: xs[k] for k in KINF})
            assert abs(got - want) <= 4 * EPS * want, (name, which)


# ----------------------------------------------------------------- cross sections

def test_cross_sections_as_printed():
    """iet_cross_sections is In[86] (the test author's transcription, my_terms) to 1e-15
    of the largest term (measured 1.6e-16), on the ten systems at omega = 0, 10, Omega_band's
    ends and -7 rad/s; Sigma(-w) = conj(Sigma(w)) (real coefficients)."""
    for name in NAMES:
        p = collapsed(name)
        for w in (0.0, 0.1, 10.0, 1.0e4, -7.0):
            got = lit.iet_cross_sections(w, **p)
            want = my_terms(p, w)
            scale = max(abs(p['sigma_a1']) + abs(p['sigma_r']) + p['nu_sigma_f1'],
                        p['sigma_a2'] + p['nu_sigma_f2'], abs(w) / p['v2'])
            for g, m in zip(got, want):
                assert abs(g - m) <= 1e-15 * max(scale, abs(m)), (name, w)
            neg = lit.iet_cross_sections(-w, **p)
            for g, m in zip(got, neg):
                assert abs(g - np.conj(m)) <= 1e-15 * max(scale, abs(g))


# ----------------------------------------------------------------- A5 (self-consistency)

C8 = np.array([-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560])
# one-sided first derivative, 5 points, 4th order: f'(0) ~ (-25 f0 + 48 f1 - 36 f2 + 16 f3
# - 3 f4)/(12 h), truncation -h^4 f^(5)/5
D1_FWD = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / 12.0


def x0_centred(name, f):
    a = SYS[name]['a']
    return f * 2 * a - a


@pytest.mark.parametrize('name', NAMES)
def test_A5_boundaries_symmetries(name):
    """A5: |G(+-a, x0)| <= 1e-14 max|G| per component (measured: exactly 0);
    G(x, x0) = G(x0, x) and G(-x, -x0) = G(x, x0) within 1e-12 of max|G| per component
    (measured: the swap exactly 0, the mirror <= 5.3e-15), on X_ref x F_x0, omega in
    {1e-3, 0.1, 10, 1e4}."""
    a = SYS[name]['a']
    xs = collapsed(name)
    xr = np.array([2 * a * (k + 1) / 38 for k in range(37)]) - a
    fine = np.linspace(-a, a, 1001)
    for w in A5_OMEGAS:
        for f in F_X0:
            x0 = x0_centred(name, f)
            gmax = np.abs(G(name, fine, x0, w, xs=xs)).max(axis=0)
            faces = np.abs(G(name, np.array([-a, a]), x0, w, xs=xs))
            assert (faces <= 1e-14 * gmax).all(), (name, w, f)
            g = G(name, xr, x0, w, xs=xs)
            swap = G(name, x0, xr, w, xs=xs)
            mirror = G(name, -xr, -x0, w, xs=xs)
            assert (np.abs(g - swap).max(axis=0) <= 1e-12 * gmax).all(), (name, w, f)
            assert (np.abs(g - mirror).max(axis=0) <= 1e-12 * gmax).all(), (name, w, f)


JUMP_OMEGAS = (1.0e-3, 1.0e-2, 0.1, 1.0, 10.0, 1.0e4)


def _jumps(name, w, f, form, xs):
    """[G_ij'] at x0 from 5-point 4th-order one-sided differences of step h = 1e-4 a
    (truncation h^4 |G^(5)|/5), D form scaled by D_j; and the roundoff estimate
    eps |G_ij(x0)| (2 sum|c_k|)/h D_j of that difference (a diagnostic only)."""
    a = SYS[name]['a']
    h = 1e-4 * a
    Dd = np.array([xs['D1'], xs['D2']])
    x0 = x0_centred(name, f)
    k = np.arange(5)
    right = G(name, x0 + k * h, x0, w, form=form, xs=xs)
    left = G(name, x0 - k * h, x0, w, form=form, xs=xs)
    jump = (np.tensordot(D1_FWD, right, axes=(0, 0))
            + np.tensordot(D1_FWD, left, axes=(0, 0))) / h          # d_right - d_left
    scale = Dd[None, :] if form == 'D' else np.ones((1, 2))
    rnd = EPS * np.abs(right[0]) * 2 * np.abs(D1_FWD).sum() / h * scale
    return np.abs(jump * scale - np.eye(2)), rnd


@pytest.mark.parametrize('name', NAMES)
def test_A5_current_jumps_at_the_source(name):
    """A5: D_j [G_jj'] = 1 and [G_ij'] = 0 (i != j) at x0, by one-sided differences of
    step h = 1e-4 a on each side, to <= 1e-6 (D form); the grad2 form has [G_ij'] =
    delta_ij. The difference is the 5-point 4th-order one-sided formula, truncation
    h^4 |G^(5)|/5 (<= 6.5e-10 here, LWRSMR; a 2nd-order formula floors near 3e-6);
    omega in {1e-3, 1e-2, 0.1, 1, 10, 1e4}, x0 = f 2a - a, f in F_x0. The card's 1e-6 is
    the gate at every one of these frequencies (owner decision P1-A5, 2026-10-12, after
    the results). Measured at 6c0afe0: <= 1.4e-9 for omega >= 0.1 (Allegro, 0.1 rad/s);
    near DC, where the slab is near critical and |G| reaches 1e6, the differences are
    roundoff-limited: 4.4e-7 in the D form and 5.0e-7 in grad2 (Allegro, 1e-3 rad/s,
    margins 2.3 and 2.0), <= 1.4e-8 at 1e-2 rad/s (margin 70). The roundoff estimate
    eps |G(x0)| 2 sum|c|/h D_j (measured 0.9 x at Allegro, 1e-3 rad/s) is a diagnostic
    only: it appears in the assertion message and is not part of the gate."""
    xs = collapsed(name)
    for w in JUMP_OMEGAS:
        for f in F_X0:
            for form in ('D', 'grad2'):
                err, rnd = _jumps(name, w, f, form, xs)
                assert err.max() <= 1e-6, (name, w, f, form, err, 'roundoff estimate', rnd)


def _interior(a, x0, h, n=11):
    """n points in [-a + 5h, a - 5h] at least 5h from x0."""
    pts = np.linspace(-a + 5 * h, a - 5 * h, 4 * n)
    pts = pts[np.abs(pts - x0) >= 5 * h]
    return pts[np.linspace(0, len(pts) - 1, n).astype(int)]


@pytest.mark.parametrize('name', NAMES)
def test_A5_ode_residual(name):
    """A5: away from x0 the columns solve the test author's In[86] equations:
    D1 G1j'' - Sigma_1 G1j + N_2 G2j = 0 and D2 G2j'' - Sigma_2 G2j + Sigma_R2 G1j = 0,
    G'' by the 8th-order central difference (step min(0.5, 0.1/max|root|)); per row the
    residual <= 1e-8 of the sum of its term magnitudes (the TASK-20261003-01 P1 rule, the
    dimensionally consistent reading of the card's 'of max|G|') and <= 1e-8 max|G_ij|.
    Measured <= 3.8e-12 of the terms and <= 1.6e-13 of max|G_ij|, omega in {1e-3, 0.1, 10,
    1e4}. The cross sections are the test author's, so a wrong
    Sigma(omega) in the module fails here too."""
    a = SYS[name]['a']
    xs = collapsed(name)
    for w in A5_OMEGAS:
        S1, S2, SR2, N2 = my_terms(xs, w)
        mu2, nu2 = lit.iet_roots(w, **xs)
        rate = max(abs(np.sqrt(mu2)), abs(np.sqrt(nu2)))
        h = min(0.5, 0.1 / rate)
        for f in F_X0:
            x0 = x0_centred(name, f)
            pts = _interior(a, x0, h)
            st = pts[:, None] + h * np.arange(-4, 5)
            Gs = G(name, st, x0, w, xs=xs)                      # (n, 9, 2, 2)
            g0 = Gs[:, 4]
            g2 = np.einsum('nkij,k->nij', Gs, C8) / h ** 2
            gmax = np.abs(G(name, np.linspace(-a, a, 401), x0, w, xs=xs)).max(axis=0)
            for j in (0, 1):
                r1 = xs['D1'] * g2[:, 0, j] - S1 * g0[:, 0, j] + N2 * g0[:, 1, j]
                t1 = (np.abs(xs['D1'] * g2[:, 0, j]) + np.abs(S1 * g0[:, 0, j])
                      + np.abs(N2 * g0[:, 1, j]))
                r2 = xs['D2'] * g2[:, 1, j] - S2 * g0[:, 1, j] + SR2 * g0[:, 0, j]
                t2 = (np.abs(xs['D2'] * g2[:, 1, j]) + np.abs(S2 * g0[:, 1, j])
                      + np.abs(SR2 * g0[:, 0, j]))
                assert np.abs(r1).max() <= 1e-8 * t1.max(), (name, w, f, j)
                assert np.abs(r2).max() <= 1e-8 * t2.max(), (name, w, f, j)
                assert np.abs(r1).max() <= 1e-8 * gmax[0, j]
                assert np.abs(r2).max() <= 1e-8 * gmax[1, j]


@pytest.mark.parametrize('w', (0.1, 10.0, 1.0e4))
def test_overflow_free_on_a_wide_slab(w):
    """Overflow-free evaluation (card P1): the erg4 data collapsed to a = 4000 cm, where
    2 Re(nu) a = 1217 and sinh(2 nu a) overflows a double: G is finite, zero at the faces,
    symmetric, the columns solve the test author's equations away from x0 (8th-order
    second difference, <= 1e-8 of the terms) and the current jumps hold to 1e-6 (one-sided
    4th-order differences of step 0.022 cm = 1e-4 x 220: at 1e-4 a = 0.4 cm the truncation
    (h nu)^4/5 would be 3e-6). Measured: residual <= 1.1e-12, jumps <= 5.7e-11."""
    a = 4000.0
    p = raw('MSFR_erg4_nb')
    c = lit.iet_collapse(a=a, **{k: p[k] for k in STATIC})
    xs = dict(p, sigma_a1=c['sigma_a1'], sigma_a2=c['sigma_a2'])
    mu2, nu2 = lit.iet_roots(w, **xs)
    assert 2 * np.sqrt(nu2).real * a > 1000
    S1, S2, SR2, N2 = my_terms(xs, w)
    fine = np.linspace(-a, a, 2001)
    Dd = np.array([xs['D1'], xs['D2']])
    for x0 in (-0.6 * a, 0.0, 0.83 * a):
        g = lit.iet_green_matrix(fine, x0, w, a=a, form='D', **xs)
        assert np.isfinite(g).all()
        gmax = np.abs(g).max(axis=0)
        assert (gmax > 0).all() and (g[[0, -1]] == 0).all()
        sw = lit.iet_green_matrix(x0, fine, w, a=a, form='D', **xs)
        assert (np.abs(g - sw).max(axis=0) <= 1e-12 * gmax).all()
        h = 0.1 / max(abs(np.sqrt(mu2)), abs(np.sqrt(nu2)))
        pts = _interior(a, x0, h)
        st = pts[:, None] + h * np.arange(-4, 5)
        Gs = lit.iet_green_matrix(st, x0, w, a=a, form='D', **xs)
        g0, g2 = Gs[:, 4], np.einsum('nkij,k->nij', Gs, C8) / h ** 2
        for j in (0, 1):
            r1 = xs['D1'] * g2[:, 0, j] - S1 * g0[:, 0, j] + N2 * g0[:, 1, j]
            t1 = (np.abs(xs['D1'] * g2[:, 0, j]) + np.abs(S1 * g0[:, 0, j])
                  + np.abs(N2 * g0[:, 1, j]))
            r2 = xs['D2'] * g2[:, 1, j] - S2 * g0[:, 1, j] + SR2 * g0[:, 0, j]
            t2 = (np.abs(xs['D2'] * g2[:, 1, j]) + np.abs(S2 * g0[:, 1, j])
                  + np.abs(SR2 * g0[:, 0, j]))
            assert np.abs(r1).max() <= 1e-8 * t1.max() and np.abs(r2).max() <= 1e-8 * t2.max()
        hj = 1e-4 * ERG4_A
        k = np.arange(5)
        right = lit.iet_green_matrix(x0 + k * hj, x0, w, a=a, form='D', **xs)
        left = lit.iet_green_matrix(x0 - k * hj, x0, w, a=a, form='D', **xs)
        jump = (np.tensordot(D1_FWD, right, axes=(0, 0))
                + np.tensordot(D1_FWD, left, axes=(0, 0))) / hj
        assert np.abs(jump * Dd[None, :] - np.eye(2)).max() <= 1e-6


def test_no_spectrum_sum_rule():
    """Input rules (card P1): no spectrum-sum rule, the caller owns the normalization
    (OQ-5): spectra summing to 0.7 and 1.3 are accepted and enter linearly, as In[86]
    writes them (Sigma_R2 and N_2 by the test author's terms)."""
    xs = dict(collapsed('MSFR'), chi_p1=0.5, chi_p2=0.2, chi_d1=0.9, chi_d2=0.4)
    a = SYS['MSFR']['a']
    g = lit.iet_green_matrix(np.linspace(-a, a, 7), 0.1 * a, 3.0, a=a, form='D', **xs)
    assert np.isfinite(g).all()
    for got, want in zip(lit.iet_cross_sections(3.0, **xs), my_terms(xs, 3.0)):
        assert abs(got - want) <= 1e-15 * max(abs(want), 1e-3)
    c = lit.iet_collapse(a=a, **{k: xs[k] for k in STATIC})
    assert c['sigma_a1'] > 0 and lit.iet_kinf(**{k: xs[k] for k in KINF}) > 0


# ----------------------------------------------------------------- A6 (thermal limit)

def _a6_cases():
    for name in THERMAL:
        yield name, SYS[name]['a'], None
    for name in T9:
        yield name, T9[name]['H'] / 2, T9[name]


@pytest.mark.parametrize('name,a,t9', list(_a6_cases()), ids=[c[0] for c in _a6_cases()])
def test_A6_thermal_limit_is_b5(name, a, t9):
    """A6: chi_p = chi_d = (1, 0): iet_green_matrix(x - a, x0 - a, ...) equals
    b5_green_matrix(x, x0, ..., H = 2a) within 1e-10 of the maximum per component, on the
    five thermal cores (a = R, collapsed) and the four SSM Table 9 systems (a = H/2, as
    tabulated), omega in Omega_band and Omega_DC, x0 = f 2a (f in F_x0), x in X_ref.
    Measured at 6c0afe0: <= 1.2e-13 on Omega_band (MSRE, 0.1 rad/s, f = 0.1), <= 1.2e-11
    on Omega_DC (MSRE, 1e-3 rad/s, f = 0.31)."""
    if t9 is None:
        xs = collapsed(name)
        assert (xs['chi_p1'], xs['chi_p2'], xs['chi_d1'], xs['chi_d2']) == (1.0, 0.0, 1.0, 0.0)
        b5 = {k: xs[k] for k in ('D1', 'D2', 'nu_sigma_f1', 'nu_sigma_f2', 'sigma_a1',
                                 'sigma_a2', 'sigma_r', 'beta', 'lam', 'v1', 'v2')}
    else:
        b5 = {k: v for k, v in t9.items() if k != 'H'}
        xs = dict(b5, chi_p1=1.0, chi_p2=0.0, chi_d1=1.0, chi_d2=0.0)
    xr = np.array([2 * a * (k + 1) / 38 for k in range(37)])
    for w in OMEGA_BAND + OMEGA_DC:
        for f in F_X0:
            x0 = f * 2 * a
            gi = lit.iet_green_matrix(xr - a, x0 - a, w, a=a, form='D', **xs)
            gb = lit.b5_green_matrix(xr, x0, w, H=2 * a, form='D', **b5)
            err = np.abs(gi - gb).max(axis=0) / np.abs(gb).max(axis=0)
            assert (err <= 1e-10).all(), (name, w, f, err)


# ----------------------------------------------------------------- A7 (forms, refusals)

def test_A7_form_is_required():
    """A7: form has no default (TypeError without it) and only 'D' and 'grad2' pass."""
    xs = collapsed('MSFR_erg4_nb')
    with pytest.raises(TypeError):
        lit.iet_green_matrix(0.0, 10.0, 1.0, a=ERG4_A, **xs)
    for bad in ('d', 'Grad2', None, ''):
        with pytest.raises(ValueError):
            lit.iet_green_matrix(0.0, 10.0, 1.0, a=ERG4_A, form=bad, **xs)


@pytest.mark.parametrize('name', ('MSFR_erg4_nb', 'LWRSMR', 'SFR'))
def test_A7_grad2_scales_columns_by_D(name):
    """A7: grad2 = the D form times D_j per column (the source group's D), at D1 != D2,
    both != 1 (erg4 1.757 / 1.042; LWRSMR 1.528 / 0.386; SFR 2.662 / 1.250): within 4
    eps of the maximum; the off-diagonal ratios are D_j, not D_i."""
    a = SYS[name]['a']
    xs = collapsed(name)
    Dd = np.array([xs['D1'], xs['D2']])
    assert xs['D1'] != 1 and xs['D2'] != 1 and xs['D1'] != xs['D2']
    x = np.linspace(-0.9 * a, 0.9 * a, 13)
    for w in (0.1, 10.0):
        gd = G(name, x, 0.2 * a, w, xs=xs)
        gg = G(name, x, 0.2 * a, w, form='grad2', xs=xs)
        want = gd * Dd[None, None, :]
        assert np.abs(gg - want).max() <= 4 * EPS * np.abs(want).max()
        k = np.abs(gd[:, 0, 1]).argmax()
        assert gg[k, 0, 1] / gd[k, 0, 1] == pytest.approx(xs['D2'], rel=1e-14)
        assert gg[k, 1, 0] / gd[k, 1, 0] == pytest.approx(xs['D1'], rel=1e-14)


def test_green_matrix_shapes_broadcast():
    """Result shape broadcast(x, x0, omega) + (2, 2); scalars give (2, 2); each entry is
    the scalar evaluation within 1e-12 of its maximum (vectorized and scalar numpy paths
    differ in the last bits, amplified near criticality: measured 6.2e-14 at 0.1 rad/s,
    MSFR)."""
    xs = collapsed('MSFR')
    a = SYS['MSFR']['a']
    assert lit.iet_green_matrix(0.0, 1.0, 1.0, a=a, form='D', **xs).shape == (2, 2)
    x = np.linspace(-a, a, 5)
    w = np.array([[0.1], [10.0], [1e3]])
    g = lit.iet_green_matrix(x, 3.0, w, a=a, form='D', **xs)
    assert g.shape == (3, 5, 2, 2)
    for i in range(3):
        for k in range(5):
            s = lit.iet_green_matrix(x[k], 3.0, float(w[i, 0]), a=a, form='D', **xs)
            assert np.abs(g[i, k] - s).max() <= 1e-12 * np.abs(s).max()


def _bad_inputs():
    """(keyword, bad values) for the IET input rules: D_g, v_g, lam > 0; cross sections
    and spectra finite and >= 0; beta in [0, 1)."""
    for k in ('D1', 'D2', 'lam', 'v1', 'v2'):
        yield k, (0.0, -1.0, math.nan, math.inf)
    for k in ('nu_sigma_f1', 'nu_sigma_f2', 'sigma_a1', 'sigma_a2', 'sigma_r', 'chi_p1',
              'chi_p2', 'chi_d1', 'chi_d2'):
        yield k, (-1e-6, math.nan, math.inf)
    yield 'beta', (1.0, 1.5, -1e-6, math.nan)


@pytest.mark.parametrize('key,values', list(_bad_inputs()), ids=[k for k, _ in _bad_inputs()])
def test_A7_refusals_of_the_inputs(key, values):
    """A7: negative, NaN or infinite inputs, zero D/v/lambda and beta outside [0, 1) raise
    ValueError in iet_cross_sections, iet_roots and iet_green_matrix; the static ones in
    iet_collapse and iet_kinf too."""
    base = collapsed('MSFR_erg4_nb')
    for v in values:
        bad = dict(base, **{key: v})
        with pytest.raises(ValueError):
            lit.iet_cross_sections(1.0, **bad)
        with pytest.raises(ValueError):
            lit.iet_roots(1.0, **bad)
        with pytest.raises(ValueError):
            lit.iet_green_matrix(0.0, 10.0, 1.0, a=ERG4_A, form='D', **bad)
        if key in STATIC:
            with pytest.raises(ValueError):
                lit.iet_collapse(a=ERG4_A, **{k: bad[k] for k in STATIC})
        if key in KINF:
            with pytest.raises(ValueError):
                lit.iet_kinf(**{k: bad[k] for k in KINF})


def test_A7_refusals_of_positions_and_a():
    """A7: x or x0 outside [-a, a] (one ulp beyond the face included) or NaN, and a <= 0
    or NaN raise ValueError; the faces themselves are accepted."""
    xs = collapsed('MSFR_erg4_nb')
    a = ERG4_A
    beyond = math.nextafter(a, math.inf)
    for x, x0 in ((beyond, 0.0), (-beyond, 0.0), (0.0, beyond), (0.0, -beyond),
                  (np.array([0.0, 1.5 * a]), 0.0), (math.nan, 0.0), (0.0, math.nan)):
        with pytest.raises(ValueError):
            lit.iet_green_matrix(x, x0, 1.0, a=a, form='D', **xs)
    for bad_a in (0.0, -220.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            lit.iet_green_matrix(0.0, 0.0, 1.0, a=bad_a, form='D', **xs)
        with pytest.raises(ValueError):
            lit.iet_collapse(a=bad_a, **{k: xs[k] for k in STATIC})
    with pytest.raises(ValueError):
        lit.iet_green_matrix(0.0, 0.0, math.nan, a=a, form='D', **xs)
    g = lit.iet_green_matrix(np.array([-a, a]), 0.0, 1.0, a=a, form='D', **xs)
    assert np.isfinite(g).all() and (g == 0).all()


def test_refusal_when_no_neutron_is_born_fast():
    """Beyond the card's list (the implementation's documented refusal): N_2 =
    chi_1(omega) nu_sigma_f2 = 0, which c_mu and c_nu divide by, raises ValueError in
    iet_green_matrix: nu_sigma_f2 = 0; chi_p1 = 0 with chi_d1 = 0; chi_p1 = 0 with beta =
    0. With chi_p1 = 0 but beta, chi_d1 > 0 a fast birth remains and G is finite."""
    xs = collapsed('MSFR_erg4_nb')
    for change in (dict(nu_sigma_f2=0.0), dict(chi_p1=0.0, chi_d1=0.0),
                   dict(chi_p1=0.0, beta=0.0)):
        with pytest.raises(ValueError, match='N_2'):
            lit.iet_green_matrix(0.0, 10.0, 1.0, a=ERG4_A, form='D', **dict(xs, **change))
    g = lit.iet_green_matrix(0.0, 10.0, 1.0, a=ERG4_A, form='D', **dict(xs, chi_p1=0.0))
    assert np.isfinite(g).all()


def test_collapse_refuses_negative_absorption():
    """iet_collapse raises ValueError when a collapsed Sigma_a would be negative: erg4 at
    a = 20 cm (B2diff = -6.2e-3, both groups), and a set where only group 2 goes
    negative (Sigma_a2/D2 < -B2diff < Sigma_a1/D1); at a = 220 it is accepted with a
    negative shift."""
    p = raw('MSFR_erg4_nb')
    with pytest.raises(ValueError, match='negative absorption'):
        lit.iet_collapse(a=20.0, **{k: p[k] for k in STATIC})
    c = lit.iet_collapse(a=ERG4_A, **{k: p[k] for k in STATIC})
    assert c['B2diff'] < 0 and c['sigma_a1'] > 0 and c['sigma_a2'] > 0
    # group 2 only: D1 = D2 = 1, Sigma_a1 = 0.05, Sigma_a2 = 0.002; B_m^2 ~ 1.0e-3 here
    q = dict(D1=1.0, D2=1.0, nu_sigma_f1=0.0, nu_sigma_f2=0.06, sigma_a1=0.05,
             sigma_a2=0.002, sigma_r=0.02, beta=0.0, chi_p1=1.0, chi_p2=0.0, chi_d1=1.0,
             chi_d2=0.0)
    bm = lit.iet_collapse(a=1.0e4, **q)['B2_material']
    # a with (pi/(2a))^2 = B_m^2 + 0.01: group 1 keeps 0.04 > 0, group 2 -0.008 < 0
    a = math.pi / (2 * math.sqrt(bm + 0.01))
    with pytest.raises(ValueError, match='negative absorption'):
        lit.iet_collapse(a=a, **q)


def test_kinf_refuses_zero_denominator():
    """iet_kinf raises ValueError when Sigma_a2 (Sigma_a1 + Sigma_R) = 0."""
    p = raw('MSFR_erg4_nb')
    with pytest.raises(ValueError):
        lit.iet_kinf(**dict({k: p[k] for k in KINF}, sigma_a2=0.0))
    with pytest.raises(ValueError):
        lit.iet_kinf(**dict({k: p[k] for k in KINF}, sigma_a1=0.0, sigma_r=0.0))


# ----------------------------------------------------------------- opt-in: the notebooks

NB_DIR = os.environ.get('MSRNOISE_IET_NB_DIR')
needs_nb = pytest.mark.skipif(not NB_DIR, reason='opt-in: MSRNOISE_IET_NB_DIR (a directory '
                              'with the notebook copies at 4c73e82) not set')


def _run_generator(out, *flags):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    nb = Path(NB_DIR)
    subprocess.run([sys.executable, '-I', str(FIX / 'make_iet_book_nb_fixture.py'), *flags,
                    str(nb / U_NB), str(nb / T_NB), str(out)], check=True, env=env,
                   cwd=str(out.parent), capture_output=True)
    return json.loads(out.read_text())


@needs_nb
def test_opt_in_fixture_regenerates_from_the_notebooks(tmp_path):
    """The generator (python3 -I, stdlib only; the copies checked against their sha256 and
    blob) rebuilds the committed oracle fixture byte for byte."""
    out = tmp_path / 'oracle.json'
    _run_generator(out)
    assert out.read_bytes() == (FIX / 'iet_book_nb_oracle.json').read_bytes()


@needs_nb
def test_opt_in_every_stored_point(tmp_path):
    """A1-A3 on every stored point (11863), not only the fixture: spatial curves <= 1e-9
    of the maximum / 1e-8 deg; the frequency curves under A2's count rule (measured 1-3
    points per curve above the tight limits, max 1.38e-4 ln and 7.3e-4 deg on O1, 3.7e-6
    on O2)."""
    full = _run_generator(tmp_path / 'full.json', '--full')
    global ORACLE
    saved, ORACLE = ORACLE, full
    try:
        for cell in O1_SPATIAL:
            test_A1_spatial_curves_of_twogroup_unified(cell)
        for cell in O1_FREQ:
            test_A2_frequency_curves_of_twogroup_unified(cell)
        for cell in O2_SPATIAL:
            test_A3_twogroup_regression_spatial(cell)
        test_A3_twogroup_regression_frequency()
    finally:
        ORACLE = saved
