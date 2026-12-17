"""TASK-20261121-04 P1: ``scripts/msre_void_pressure.py``, the core-pressure and
measured-modulus readings of level (c) (card, section P1).

Independence: every reference below is the test author's own arithmetic from the card's
rules, on the test author's own transcription of ORNL-TM-728 and ORNL-TM-2318
(``tests/fixtures/msre_loop_pressures_independent.yaml``, read from page images), with
``fractions.Fraction`` for the pressures, an own log-frequency interpolation, an own copy of
the bracket and pressure word rules (RC: closed bracket 0.023-0.045 vol %, nearest end;
0.01-0.05 psi; factor to three significant digits), and own synthetic records decided far from
every tolerance.

- CP-T1  transcription: the independent fixture equals the YAML item for item; the loader's
         values equal the fixture's numbers; loader refusals (unknown or missing keys, units,
         numbers, qualifiers, page and source pins, the density column).
- CP-T2  Q1 and Q2 by hand: exact ``Fraction`` values on the real transcription; synthetic
         values that separate T3 from T5, T2 from T4, the primary from the sensitivity
         bracket, and the closed bracket; refusal of a non-absolute scale.
- CP-T3  Q3 at a pressure: the factor P/19.696 on V_M1 and every R5 rms, the words; CP-J3.
- CP-T4  Q4 on synthetic symbols (K = 10/f, log interpolation) and on the tracked Fig. 3a
         symbols; the pooled 1/n^2 mean and m(r_T); CP-J4 on synthetic R1 entries.
- CP-T5  Q5 on synthetic summaries: ambiguous, excluded and null points dropped, omega_n =
         2 pi f_n, g = 10^log10_g, the applied product.
- CP-T6  CP-J5 completeness and CP-J6 module checks; the source imports no numpy.
- CP-T7  the CLI: a full run in a child process on synthetic records (pins and git stubbed),
         exit 0 with numpy absent, exit 1 with the record written, manifest last; refusals
         (existing or outside output directory, chunk, host label, record and PDF pins).
- CP-T8  record binding (skips without the gitignored records; MSRNOISE_CP_RECORD_ROOT names
         a tree or an ``00runs/`` holding them, MSRNOISE_CP_SOURCES the PDF directory): pins,
         the CLI run of record inputs, and CP-J3, CP-J4, Q1-Q5 recomputed.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_pressure.py'
CONFIG = ROOT / 'configs' / 'void' / 'msre_loop_pressures.yaml'
PRINTED = ROOT / 'configs' / 'void' / 'msre_printed.yaml'
DIGITIZED = ROOT / 'configs' / 'void' / 'msre_digitized'
FIG3A = DIGITIZED / 'tm2318_fig03a.yaml'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'msre_loop_pressures_independent.yaml'

_spec = importlib.util.spec_from_file_location('msre_void_pressure_under_test', SCRIPT)
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)
R = M._replication()

# --- the card's settings, written here independently ----------------------------------------
ATM = Fraction('14.696')            # psi, one atmosphere (as in 19.696)
P_BOWL = Fraction('19.696')         # psia, RC's pressure at the voids
A_V = 0.18                          # per unit void fraction
VF_REF = 0.064                      # vol %, [2318] p. 40
F0 = Fraction('0.025')              # cps
HARM = (1, 2, 3, 4, 5, 6)
RTS = ('0', '0p5', '1')
BRACKET = (0.023, 0.045)            # vol %, [2318] p. 42
PBRACKET = (0.01, 0.05)             # psi, [2315] p. 15
FUEL = ('thorium_uranium', 'highly_enriched', 'partially_enriched')
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if not k.startswith('GIT_') and not k.startswith('NOISEDT_GW_')}

# record pins of the card (F-3, F-5), full digests
REC_SHA = {
    'rc_readings': ('void/2026-11-13/rc-summary/readings.json',
                    'd96814564bcb3334678094941dc34445f504fd0e3b8c73025573357781f2cc71'),
    'p5c_summary': ('feedback/2026-11-09/p5c-summary-M4096/summary.json',
                    '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'),
    'p6c_summary': ('feedback/2026-11-14/p6c-summary2-M4096/summary.json',
                    '3e1093b4f4d587e5bb6b42bbc68059e2dd918fd9f16b5670c39f94cf67e913d0'),
    'p5_summary': ('feedback/2026-11-18/atpower-p5-summary-M4096-r2/summary.json',
                   'd5af21d6f83b7d33e76157891af30d444fbaac1e45cddeeca7302ad79a71e19d'),
}
PDF_SHA = {'ORNL-TM-0728.pdf': '088d2e9f23a4f899f3bdca0635cd294dc73bb84d1438d187949e4a5bfff667cd',
           'ORNL-TM-2315.pdf': '44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9',
           'ORNL-TM-2318.pdf': '8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779'}

FIX = yaml.safe_load(FIXTURE.read_text(encoding='utf-8'))
FV = {iid: {k: Fraction(v['number']) for k, v in it['values'].items()}
      for iid, it in FIX['items'].items()}


# --- own helpers --------------------------------------------------------------------------
def own_word(values):
    """RC's R2 rule (card F-3), written here: closed bracket, nearest end and r_T."""
    lo, hi = BRACKET
    if any(v is None for v in values):
        return 'unavailable', None
    ins = [lo <= v <= hi for v in values]
    if all(ins):
        return "inside the reports' bracket", None
    if any(ins):
        return 'partly inside', None
    x = min(lo / v if v < lo else v / hi for v in values)
    return f'outside by a factor {x:.3g}', x


def own_pword(r):
    lo, hi = PBRACKET
    if lo <= r <= hi:
        return 'inside the printed 0.01 to 0.05 psi', None
    x = lo / r if r < lo else r / hi
    return f'outside by a factor {x:.3g}', x


def own_interp(pts, x):
    """y at x, linear in (log10 x, y) between the bracketing points; None outside."""
    pts = sorted(pts, key=lambda p: p[0])
    lx = math.log10(x)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        a, b = math.log10(x0), math.log10(x1)
        if b > a and a <= lx <= b:
            return y0 + (y1 - y0) * (lx - a) / (b - a)
    return None


def own_q1(v, rho):
    t3 = v['T3']['reactor_outlet']
    inlet = max(v['T2']['reactor_inlet'], v['T4']['distributor_inlet'])
    vessel = v['T8']['vessel_height']                     # ft
    graphite = v['T8']['graphite_height'] / 12            # in. -> ft
    return dict(Q1a=t3 + ATM, Q1b=inlet + ATM + vessel * rho / 144,
                Q1c=t3 + ATM + graphite / 2 * rho / 144)


def own_q2(t0_f, ratio):
    rank = t0_f + Fraction('459.67')
    kelv = rank * Fraction(5, 9)
    return dict(i=rank / ratio, ii=kelv / ratio, iii=kelv / ratio * ATM, iv=rank / ratio * ATM)


def rel(a, b):
    return abs(a - b) / abs(b)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fig3a_symbols():
    doc = yaml.safe_load(FIG3A.read_text(encoding='utf-8'))
    ps = [s for s in doc['panels'][0]['point_sets'] if s['id'] == 'experimental']
    assert len(ps) == 1
    return [(p['x_value'], p['y']) for p in ps[0]['points'] if p['ambiguous'] is False]


def printed_rows():
    pr = R.load_printed(PRINTED)
    return R._printed_g(pr['cfg'], pr['items'])


# =============================================================================================
# CP-T1 transcription
# =============================================================================================
def test_independent_transcription_equals_yaml_item_for_item():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    items = {it['id']: it for it in cfg['items']}
    assert sorted(items, key=lambda s: int(s[1:])) == [f'T{i}' for i in range(1, 12)]
    assert set(items) == set(FIX['items'])
    for iid, mine in FIX['items'].items():
        theirs = items[iid]
        for k in ('source', 'pdf_page', 'printed_page'):
            assert theirs[k] == mine[k], (iid, k)
        assert [v['key'] for v in theirs['values']] == list(mine['values']), iid
        for v in theirs['values']:
            m = mine['values'][v['key']]
            for k in ('printed', 'number', 'unit', 'qualifier'):
                assert v[k] == m[k], (iid, v['key'], k)
            assert v['number'] in theirs['quote'], (iid, v['key'])
        # the transcribed sentence and the locator's own words (H1-T1)
        assert ' '.join(theirs['quote'].split()) == ' '.join(mine['quote'].split()), \
            (iid, 'quote', theirs['quote'], mine['quote'])
        for token in mine['locator_tokens']:
            assert token in theirs['locator'], (iid, 'locator', token, theirs['locator'])
    for sid, digest in FIX['sources'].items():
        assert cfg['sources'][sid]['sha256'] == digest
    assert cfg['fuel_density_column']['column'] == 'partially_enriched'
    assert cfg['fuel_density_column']['basis'] == 'stand-in'      # OQ-8 default: no locator


def test_loader_values_are_the_printed_numbers():
    t = M.load_transcription(CONFIG)
    assert t['values'] == FV
    assert t['sha256'] == sha(CONFIG)
    assert t['column']['column'] == 'partially_enriched'
    assert M.PDF_PINS == {'TM728': ('ORNL-TM-0728.pdf', PDF_SHA['ORNL-TM-0728.pdf']),
                          'TM2315': ('ORNL-TM-2315.pdf', PDF_SHA['ORNL-TM-2315.pdf']),
                          'TM2318': ('ORNL-TM-2318.pdf', PDF_SHA['ORNL-TM-2318.pdf'])}
    # T1 + 1 atm is RC's bowl pressure (the stand-in G5)
    assert FV['T1']['base_cover_gas'] + ATM == P_BOWL == Fraction(repr(R.RC_P0_PSIA))


def _cfg():
    return yaml.safe_load(CONFIG.read_text(encoding='utf-8'))


def _item(cfg, iid):
    return [it for it in cfg['items'] if it['id'] == iid][0]


def _edit_top_unknown(c):
    c['extra'] = 1


def _edit_item_unknown(c):
    _item(c, 'T2')['comment'] = 'x'


def _edit_value_unknown(c):
    _item(c, 'T2')['values'][0]['note'] = 'x'


def _edit_missing_item(c):
    c['items'] = [it for it in c['items'] if it['id'] != 'T5']


def _edit_duplicate_item(c):
    c['items'].append(copy.deepcopy(_item(c, 'T3')))


def _edit_unknown_item(c):
    it = copy.deepcopy(_item(c, 'T3'))
    it['id'] = 'T12'
    c['items'].append(it)


def _edit_missing_value_key(c):
    del _item(c, 'T3')['values'][0]['qualifier']


def _edit_missing_value(c):
    _item(c, 'T6')['values'].pop()


def _edit_unit_psia(c):
    v = _item(c, 'T2')['values'][0]
    v['unit'] = 'psia'


def _edit_printed_psia(c):
    v = _item(c, 'T2')['values'][0]
    v['printed'] = '35 psia'


def _edit_number_differs(c):
    v = _item(c, 'T2')['values'][0]
    v['number'] = '36'
    _item(c, 'T2')['quote'] += ' 36'


def _edit_qualifier_missing(c):
    _item(c, 'T7')['values'][1]['qualifier'] = None


def _edit_qualifier_spurious(c):
    _item(c, 'T3')['values'][0]['qualifier'] = '~'


def _edit_pdf_page(c):
    _item(c, 'T4')['pdf_page'] = 42


def _edit_printed_page(c):
    _item(c, 'T9')['printed_page'] = 9


def _edit_source(c):
    _item(c, 'T10')['source'] = 'TM2315'


def _edit_source_sha(c):
    c['sources']['TM728']['sha256'] = '0' * 64


def _edit_source_file(c):
    c['sources']['TM2318']['file'] = 'ORNL-TM-2318-copy.pdf'


def _edit_format(c):
    c['format'] = 'msrnoise-msre-loop-pressures/2'


def _edit_seen(c):
    c['msrnoise_values_seen'] = True


def _edit_column_flush(c):
    c['fuel_density_column']['column'] = 'flush_coolant'


def _edit_basis(c):
    c['fuel_density_column']['basis'] = 'guess'


def _edit_number_not_in_quote(c):
    _item(c, 'T3')['quote'] = 'leaves the reactor at seven psig'


def _edit_value_order(c):
    _item(c, 'T6')['values'].reverse()


def _edit_temp_unit(c):
    v = _item(c, 'T11')['values'][0]
    v['printed'] = '1175°C'


def _edit_graphite_ft(c):
    v = _item(c, 'T8')['values'][1]
    v['unit'] = 'ft'


@pytest.mark.parametrize('edit', [
    _edit_top_unknown, _edit_item_unknown, _edit_value_unknown, _edit_missing_item,
    _edit_duplicate_item, _edit_unknown_item, _edit_missing_value_key, _edit_missing_value,
    _edit_unit_psia, _edit_printed_psia, _edit_number_differs, _edit_qualifier_missing,
    _edit_qualifier_spurious, _edit_pdf_page, _edit_printed_page, _edit_source,
    _edit_source_sha, _edit_source_file, _edit_format, _edit_seen, _edit_column_flush,
    _edit_basis, _edit_number_not_in_quote, _edit_value_order, _edit_temp_unit,
    _edit_graphite_ft], ids=lambda f: f.__name__[6:])
def test_loader_refuses(tmp_path, edit):
    c = _cfg()
    edit(c)
    p = tmp_path / 'pressures.yaml'
    p.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding='utf-8')
    with pytest.raises(M.UsageError):
        M.load_transcription(p)


def test_loader_accepts_the_dumped_copy(tmp_path):
    """The refusals above are the edits, not the dump."""
    p = tmp_path / 'pressures.yaml'
    p.write_text(yaml.safe_dump(_cfg(), allow_unicode=True, sort_keys=False), encoding='utf-8')
    assert M.load_transcription(p)['values'] == FV


# =============================================================================================
# CP-T2 Q1, Q2
# =============================================================================================
def test_q1_q2_exact_on_the_transcription():
    qq = M.q1_q2(FV, 'partially_enriched')
    prim = qq['prim']
    # by hand: Q1a = 7 + 14.696; Q1c = Q1a + (64/12/2) 134/144 = Q1a + 67/27;
    # Q1b = 35 + 14.696 + 8 x 134/144 = 49.696 + 67/9
    assert prim['Q1a'] == Fraction('21.696')
    assert prim['Q1c'] == Fraction('21.696') + Fraction(67, 27)
    assert prim['Q1b'] == Fraction('49.696') + Fraction(67, 9)
    assert prim == own_q1(FV, Fraction(134))
    q1 = qq['q1']
    assert q1['rho_lb_ft3'] == '134/1' and q1['rho_column'] == 'partially_enriched'
    for k in ('Q1a', 'Q1b', 'Q1c'):
        assert q1[k]['psia'] == float(prim[k])
        assert Fraction(q1[k]['exact']) == prim[k]
    # sensitivity: the smallest and largest FUEL column (130, 140), never the flush salt (120)
    s = q1['sensitivity']
    assert s['rho_min']['column'] == 'highly_enriched' and s['rho_min']['rho_lb_ft3'] == '130/1'
    assert s['rho_max']['column'] == 'thorium_uranium' and s['rho_max']['rho_lb_ft3'] == '140/1'
    for tag, rho in (('rho_min', 130), ('rho_max', 140)):
        ref = own_q1(FV, Fraction(rho))
        for k in ('Q1a', 'Q1b', 'Q1c'):
            assert Fraction(s[tag][k]['exact']) == ref[k], (tag, k)
    assert Fraction(s['rho_min']['Q1c']['exact']) == Fraction('21.696') + Fraction(65, 27)
    assert q1['T1_plus_atm_equals_rc_P0'] is True
    # Q2: T0 = 1200 F, ratio 40
    q2 = qq['q2']
    assert Fraction(q2['T0_degF']) == 1200 and Fraction(q2['ratio']) == 40
    ref = own_q2(Fraction(1200), Fraction(40))
    assert ref['i'] == Fraction('41.49175')
    for tag in ('i', 'ii', 'iii', 'iv'):
        assert qq['q2_exact'][tag] == ref[tag], tag
        assert Fraction(q2['cases'][tag]['exact']) == ref[tag]
    assert q2['cases']['i']['temperature_scale'] == 'R' and q2['cases']['ii']['temperature_scale'] == 'K'
    assert q2['cases']['iii']['pressure_unit'] == 'atm' and q2['cases']['i']['pressure_unit'] == 'psia'
    # 21.696 <= 41.49, 23.05 <= 57.14 inside; 338.8 and 609.8 outside
    words = {t: q2['cases'][t]['words'] for t in ('i', 'ii', 'iii', 'iv')}
    assert words == {'i': 'inside the Q1 bracket', 'ii': 'inside the Q1 bracket',
                     'iii': 'outside the Q1 bracket', 'iv': 'outside the Q1 bracket'}


def _synthetic_values(over):
    v = copy.deepcopy(FV)
    for (iid, key), x in over.items():
        v[iid][key] = Fraction(x)
    return v


def test_q1_synthetic_separates_t3_t5_t2_t4():
    # T5 != T3, T4 > T2, other heights and densities: every term is visible
    v = _synthetic_values({('T5', 'reactor_top_outlet'): 9, ('T3', 'reactor_outlet'): 6,
                             ('T4', 'distributor_inlet'): 41, ('T2', 'reactor_inlet'): 33,
                             ('T8', 'vessel_height'): 10, ('T8', 'graphite_height'): 60,
                             ('T9', 'highly_enriched'): 125})
    got = M.q1_bounds(v, Fraction(125))
    assert got['Q1a'] == 6 + ATM
    assert got['Q1b'] == 41 + ATM + Fraction(10 * 125, 144)
    assert got['Q1c'] == 6 + ATM + Fraction(60, 12) / 2 * Fraction(125, 144)
    # T2 > T4 picks T2
    v2 = _synthetic_values({('T4', 'distributor_inlet'): 12})
    assert M.q1_bounds(v2, Fraction(134))['Q1b'] == 35 + ATM + Fraction(8 * 134, 144)
    # the primary column is the one named
    qq = M.q1_q2(v, 'highly_enriched')
    assert qq['prim'] == own_q1(v, Fraction(125))
    assert qq['q1']['sensitivity']['rho_min']['column'] == 'highly_enriched'


def test_q2_bracket_is_the_primary_closed_bracket():
    # a ratio that puts Q2(i) at exactly 57: above Q1b at rho_min (56.918), below Q1b (57.140)
    t0r = Fraction('1659.67')
    v = _synthetic_values({('T10', 't0_over_p0'): t0r / 57})
    qq = M.q1_q2(v, 'partially_enriched')
    assert qq['q2_exact']['i'] == 57
    assert Fraction(qq['q1']['sensitivity']['rho_min']['Q1b']['exact']) < 57 < qq['prim']['Q1b']
    assert qq['q2']['cases']['i']['words'] == 'inside the Q1 bracket'
    # Q2(i) exactly at Q1a (T3 chosen so): inside (closed bracket)
    v = _synthetic_values({('T3', 'reactor_outlet'): Fraction('41.49175') - ATM})
    qq = M.q1_q2(v, 'partially_enriched')
    assert qq['q2_exact']['i'] == qq['prim']['Q1a']
    assert qq['q2']['cases']['i']['words'] == 'inside the Q1 bracket'
    # just below Q1a: outside
    v = _synthetic_values({('T3', 'reactor_outlet'): Fraction('41.49176') - ATM})
    assert M.q1_q2(v, 'partially_enriched')['q2']['cases']['i']['words'] == 'outside the Q1 bracket'


@pytest.mark.parametrize('scale', ['F', 'C', 'degF', None])
def test_q2_refuses_a_non_absolute_scale(scale):
    with pytest.raises(M.UsageError):
        M.q2_pressure(Fraction(1200), Fraction(40), scale, 'psia')


def test_q2_units_and_refusals():
    assert M.q2_pressure(Fraction(1200), Fraction(40), 'R', 'psia') == Fraction('41.49175')
    assert M.q2_pressure(Fraction(1200), Fraction(40), 'K', 'atm') == \
        Fraction('1659.67') * Fraction(5, 9) / 40 * ATM
    for bad in (dict(temp_scale='R', pressure_unit='bar'), dict(temp_scale='K', pressure_unit='psig')):
        with pytest.raises(M.UsageError):
            M.q2_pressure(Fraction(1200), Fraction(40), **bad)
    with pytest.raises(M.UsageError):
        M.q2_pressure(Fraction(1200), Fraction(0), 'R', 'psia')


# =============================================================================================
# synthetic records (RC, P5c, P6c)
# =============================================================================================
VM1_SYN = {'0': 0.0154, '0p5': 0.0133, '1': 0.0117}
RMS_SYN = (0.03, 0.08, 0.004, 0.012)


def synthetic_rc():
    rows = printed_rows()
    by_rt = {}
    for j, rt in enumerate(RTS):
        ents = []
        for scheme, f, n, g in rows:
            gp = 0.0051 / n ** 0.5 * (1 + 0.1 * j)
            ents.append(dict(scheme=scheme, frequency_cps=f, harmonic=n, G_exp=g, G_P_modulus=gp,
                             V_M=float(Fraction(g)) * VF_REF / gp))
        by_rt[rt] = ents
    r5 = {}
    for j, case in enumerate(('P5__rT0', 'P5__rT0p5', 'P5__rT1')):
        lay = {}
        for li, name in enumerate(('primary', 'secondary_pre_ruling')):
            al = {}
            for ai, a in enumerate(('1.17 x 10^-6', '4.34 x 10^-6')):
                r1 = RMS_SYN[(j + li + ai) % 4] * (1 + 0.01 * j)
                r2 = RMS_SYN[(j + li + ai + 1) % 4] * (1 + 0.01 * j)
                al[a] = dict(one_sided=dict(rms_psi=r1, words=own_pword(r1)[0], x=own_pword(r1)[1]),
                             two_sided=dict(rms_psi=r2, words=own_pword(r2)[0], x=own_pword(r2)[1]))
            lay[name] = dict(alpha=al)
        r5[case] = lay
    w, x = own_word([VM1_SYN[rt] for rt in RTS])
    return dict(R1=dict(VF_ref_vol_pct=VF_REF, by_r_T=by_rt),
                R2=dict(V_M1_vol_pct=dict(VM1_SYN), words=w, factor=x, P0_psia=19.696),
                R5=dict(by_case=r5))


Q5_KEYS = (('p5c_summary', 'm1__235U__P8__rT0__N4096', '0', 1.0),
           ('p5c_summary', 'm1__235U__P8__rT0p5__N4096', '0p5', 1.2),
           ('p5c_summary', 'm1__235U__P8__rT1__N4096', '1', 1.5),
           ('p6c_summary', 'p1__235U__P8__N4096', None, 0.7))


def q5_points(scale):
    """log10 g = scale (log10 omega + 1) on the unambiguous points; poison elsewhere."""
    pts = [dict(omega=0.1, log10_g=0.0, ambiguous=False, excluded_v6=False),
           dict(omega=0.3, log10_g=5.0, ambiguous=True, excluded_v6=False),
           dict(omega=0.5, log10_g=-3.0, ambiguous=False, excluded_v6=True),
           dict(omega=0.7, log10_g=None, ambiguous=False, excluded_v6=False),
           dict(omega=1.0, log10_g=scale, ambiguous=False, excluded_v6=False)]
    for p in pts:
        p['g'] = None if p['log10_g'] is None else 10 ** p['log10_g']
    return pts


def synthetic_summaries():
    out = {'p5c_summary': {'readings': {}}, 'p6c_summary': {'readings': {}}}
    for sname, key, _, scale in Q5_KEYS:
        out[sname]['readings'][key] = dict(r1=[
            dict(key='e2_fig13/gain/other', points=q5_points(9.0)),
            dict(key='e2_fig13/gain/cabs', points=q5_points(scale))])
    return out


@pytest.fixture(scope='module')
def syn():
    trans = M.load_transcription(CONFIG)
    printed = R.load_printed(PRINTED)
    dig = R.load_digitized(DIGITIZED)
    rc = synthetic_rc()
    res = M.compute(trans, rc, synthetic_summaries(), printed, dig)
    return dict(trans=trans, rc=rc, res=res, rows=R._printed_g(printed['cfg'], printed['items']))


# =============================================================================================
# CP-T3 Q3 and CP-J3
# =============================================================================================
def test_q3_scales_v_m1_and_rms(syn):
    rc = syn['rc']
    P = Fraction(2) * P_BOWL                      # factor exactly 2
    q = M.q3_at(rc, P)
    assert q['factor'] == 2.0
    assert q['V_M1_vol_pct'] == {rt: 2 * VM1_SYN[rt] for rt in RTS}
    w, x = own_word([2 * VM1_SYN[rt] for rt in RTS])
    assert (q['words'], q['x']) == (w, x) == ("inside the reports' bracket", None)
    assert len(q['rms']) == 24
    for case, c in rc['R5']['by_case'].items():
        for lay, cl in c.items():
            for a, al in cl['alpha'].items():
                for side in ('one_sided', 'two_sided'):
                    got = q['rms'][f'{case}/{lay}/{a}/{side}']
                    r = 2 * al[side]['rms_psi']
                    assert got['rms_psi'] == r
                    assert (got['words'], got['x']) == own_pword(r)
    # factor 1.8: r_T = 0 and 0.5 inside, r_T = 1 below (0.02106): partly inside
    q = M.q3_at(rc, Fraction('1.8') * P_BOWL)
    assert q['words'] == own_word([VM1_SYN[rt] * 1.8 for rt in RTS])[0] == 'partly inside'
    # factor 4: all above 0.045, nearest end and r_T is r_T = 1 (0.0468/0.045 = 1.04)
    q = M.q3_at(rc, 4 * P_BOWL)
    w, x = own_word([VM1_SYN[rt] * 4 for rt in RTS])
    assert q['words'] == w == 'outside by a factor 1.04' and q['x'] == pytest.approx(x, rel=1e-15)
    # a factor below 1: P = 19.696/4
    q = M.q3_at(rc, P_BOWL / 4)
    assert q['factor'] == 0.25
    assert q['words'] == own_word([VM1_SYN[rt] / 4 for rt in RTS])[0]
    assert q['words'].startswith('outside by a factor') and q['x'] == pytest.approx(0.023 / (0.0154 / 4), rel=1e-12)


def test_q3_in_compute_at_every_pressure(syn):
    res, trans = syn['res'], syn['trans']
    q3 = res['readings']['Q3']
    assert sorted(q3) == sorted(('P_bowl', 'Q1a', 'Q1c', 'Q1b', 'Q2_i', 'Q2_ii'))
    prim = own_q1(trans['values'], Fraction(134))
    q2 = own_q2(Fraction(1200), Fraction(40))
    want = dict(P_bowl=P_BOWL, Q1a=prim['Q1a'], Q1c=prim['Q1c'], Q1b=prim['Q1b'],
                Q2_i=q2['i'], Q2_ii=q2['ii'])
    for tag, P in want.items():
        assert Fraction(q3[tag]['P']['exact']) == P, tag
        f = float(P / P_BOWL)
        for rt in RTS:
            assert rel(q3[tag]['V_M1_vol_pct'][rt], VM1_SYN[rt] * f) <= 4e-16, (tag, rt)
        assert q3[tag]['words'] == own_word([q3[tag]['V_M1_vol_pct'][rt] for rt in RTS])[0]
    # Q1c factor 24.1775/19.696 = 1.2275; 0.0154 x 1.2275 = 0.0189 < 0.023: outside by 1.22
    assert q3['Q1c']['words'] == 'outside by a factor 1.22'
    assert q3['P_bowl']['factor'] == 1.0


def test_cpj3_is_bitwise(syn):
    rc = syn['rc']
    q = M.q3_at(rc, P_BOWL)
    assert M.cpj3(rc, q)['passed'] is True
    assert M.cpj3(rc, q)['n_rms'] == 24
    for edit in ('vm1', 'vm1_unavailable', 'rms', 'words', 'rms_words'):
        qq = copy.deepcopy(q)
        if edit == 'vm1':
            qq['V_M1_vol_pct']['0p5'] = math.nextafter(qq['V_M1_vol_pct']['0p5'], 1.0)
        elif edit == 'vm1_unavailable':
            # REV-84a6836-01: an unavailable V_M1 form where R2 holds a float
            qq['V_M1_vol_pct']['0p5'] = dict(M.V_M1_UNAVAILABLE)
        elif edit == 'rms':
            k = sorted(qq['rms'])[5]
            qq['rms'][k]['rms_psi'] = math.nextafter(qq['rms'][k]['rms_psi'], 1.0)
        elif edit == 'words':
            qq['words'] = 'partly inside'
        else:
            k = sorted(qq['rms'])[-1]
            qq['rms'][k]['words'] = 'x'
        res = M.cpj3(rc, qq)
        assert res['passed'] is False, edit
        if edit == 'vm1_unavailable':
            assert 'V_M1 r_T 0p5' in res['failures'], res['failures']
    # a factor that is not exactly 1
    q2 = M.q3_at(rc, P_BOWL * Fraction(10 ** 15 + 1, 10 ** 15))
    assert M.cpj3(rc, q2)['passed'] is False
    assert syn['res']['checks']['CP-J3']['passed'] is True
    # the factor check on its own: an RC record with nothing to scale
    blank = copy.deepcopy(rc)
    blank['R2']['V_M1_vol_pct'] = {rt: None for rt in RTS}
    blank['R2']['words'] = 'unavailable'
    for c in blank['R5']['by_case'].values():
        for cl in c.values():
            for al in cl['alpha'].values():
                for side in ('one_sided', 'two_sided'):
                    al[side] = dict(rms_psi=None, words='unavailable', x=None)
    assert M.cpj3(blank, M.q3_at(blank, P_BOWL))['passed'] is True
    assert M.cpj3(blank, M.q3_at(blank, 2 * P_BOWL))['passed'] is False


# =============================================================================================
# CP-T4 Q4 and CP-J4
# =============================================================================================
def test_q4_synthetic_symbols():
    # y = 1 - log10 f between f = 0.01 and 0.1, so K = 10/f: 400, 200, 133.3, 100 at n = 1..4
    symbols = [dict(x_value=0.01, y=3.0), dict(x_value=0.1, y=2.0)]
    rows = [('analog', '0.025', 1, '0.00128'), ('d_analog_cpsd', '0.025', 1, '0.00121'),
            ('fourco', '0.025', 1, '0.0011'), ('cabs', '0.025', 1, '0.0013'),
            ('cabs', '0.05', 2, '0.0005'), ('fourco', '0.075', 3, '0.0004'),
            ('cabs', '0.125', 5, '0.0002')]
    pres = dict(P_bowl=P_BOWL, Q1c=Fraction(30), Q1a=Fraction(20), Q1b=Fraction(50))
    vm1 = {'0': 0.015, '0p5': 0.013, '1': 0.011}
    q = M.q4(rows, symbols, pres, vm1)
    K = {n: 10.0 / float(F0 * n) for n in (1, 2, 3, 4)}
    for n in HARM:
        km = q['K_meas'][str(n)]
        assert km['f_cps'] == float(F0 * n)
        if n <= 4:
            assert rel(km['K_meas'], K[n]) <= 1e-12, n
        else:
            assert 'K_meas' not in km and km['status'] == 'unavailable' and km['reason']
    for e, (scheme, f, n, g) in zip(q['entries'], rows):
        assert (e['scheme'], e['harmonic']) == (scheme, n)
        if n == 5:
            assert e['status'] == 'unavailable' and e['reason'] and 'V_A' not in e
            continue
        for tag, P in pres.items():
            want = 100 * float(Fraction(g)) * float(P) / (A_V * K[n])
            assert rel(e['V_A'][tag], want) <= 1e-12, (scheme, n, tag)
    for tag, P in pres.items():
        b = q['by_pressure'][tag]
        n1 = [100 * float(Fraction(g)) * float(P) / (A_V * K[1]) for _, _, n, g in rows if n == 1]
        assert rel(b['V_A1_vol_pct'], sum(n1) / 4) <= 1e-12, tag
        av = [(n, 100 * float(Fraction(g)) * float(P) / (A_V * K[n])) for _, _, n, g in rows if n != 5]
        pooled = sum(v / n ** 2 for n, v in av) / sum(1 / n ** 2 for n, _ in av)
        assert rel(b['pooled_weighted_vol_pct'], pooled) <= 1e-12, tag
        assert b['pooled_unavailable'] == ['cabs 0.125']
        assert b['words'] == own_word([b['V_A1_vol_pct']])[0]
    v1 = q['by_pressure']['P_bowl']['V_A1_vol_pct']
    # 100 x 0.0012475 x 19.696/(0.18 x 400) = 0.0341: inside
    assert q['by_pressure']['P_bowl']['words'] == "inside the reports' bracket"
    assert q['by_pressure']['Q1b']['words'].startswith('outside by a factor')
    for rt in RTS:
        assert q['model_form_factor_m'][rt] == pytest.approx(v1 / vm1[rt], rel=1e-15)
        assert q['model_form_factor_m'][rt] > 1
    assert q['a_V'] == A_V


def test_q4_on_the_tracked_fig3a_symbols(syn):
    """K_meas from the unflagged experimental symbols only, by an own log interpolation."""
    q4 = syn['res']['readings']['Q4']
    sym = fig3a_symbols()
    doc = yaml.safe_load(FIG3A.read_text(encoding='utf-8'))
    allp = [s for s in doc['panels'][0]['point_sets'] if s['id'] == 'experimental'][0]['points']
    assert any(p['ambiguous'] for p in allp)              # the flag matters
    assert q4['n_symbols_unflagged'] == len(sym)
    K = {}
    for n in HARM:
        y = own_interp(sym, float(F0 * n))
        km = q4['K_meas'][str(n)]
        if y is None:
            assert km['status'] == 'unavailable'
        else:
            K[n] = 10 ** y
            assert rel(km['K_meas'], K[n]) <= 1e-12, n
    assert 1 in K
    rows = syn['rows']
    assert len(rows) == len(q4['entries']) == 17
    trans = syn['trans']
    prim = own_q1(trans['values'], Fraction(134))
    pres = dict(P_bowl=P_BOWL, Q1c=prim['Q1c'], Q1a=prim['Q1a'], Q1b=prim['Q1b'])
    for e, (scheme, f, n, g) in zip(q4['entries'], rows):
        if n not in K:
            assert e['status'] == 'unavailable'
            continue
        for tag, P in pres.items():
            assert rel(e['V_A'][tag], 100 * float(Fraction(g)) * float(P) / (A_V * K[n])) <= 1e-12
    for tag, P in pres.items():
        n1 = [100 * float(Fraction(g)) * float(P) / (A_V * K[1]) for _, _, n, g in rows if n == 1]
        assert len(n1) == 4
        assert rel(q4['by_pressure'][tag]['V_A1_vol_pct'], sum(n1) / 4) <= 1e-12
    v1 = q4['by_pressure']['P_bowl']['V_A1_vol_pct']
    for rt in RTS:
        assert rel(q4['model_form_factor_m'][rt], v1 / VM1_SYN[rt]) <= 1e-15


def test_cpj4_synthetic(syn):
    rc = syn['rc']
    c = M.cpj4(rc, VF_REF)
    assert c['passed'] is True and c['n_entries'] == 51 == c['n_within']
    assert c['worst_rel'] <= 1e-14
    # one entry off by 1e-9 relative: fails (tolerance 1e-12)
    bad = copy.deepcopy(rc)
    bad['R1']['by_r_T']['0p5'][7]['V_M'] *= 1 + 1e-9
    c = M.cpj4(bad, VF_REF)
    assert c['passed'] is False and c['n_within'] == 50
    # an entry without V_M, and a VF_ref that differs from the printed one
    bad = copy.deepcopy(rc)
    bad['R1']['by_r_T']['1'][0]['V_M'] = None
    assert M.cpj4(bad, VF_REF)['passed'] is False
    bad = copy.deepcopy(rc)
    bad['R1']['VF_ref_vol_pct'] = 0.065
    assert M.cpj4(bad, VF_REF)['passed'] is False
    # no entries: not a pass
    empty = copy.deepcopy(rc)
    empty['R1']['by_r_T'] = {}
    assert M.cpj4(empty, VF_REF)['passed'] is False
    assert syn['res']['checks']['CP-J4']['passed'] is True


def test_cpj4_formula_pieces():
    # K = |G_P| x 19.696 x 100/(0.18 x 0.064); V = 100 |G| P/(a_V K) = |G| 0.064/|G_P|
    K = M.k_from_gp(0.005, 19.696, A_V, VF_REF)
    assert rel(K, 0.005 * 19.696 * 100 / (0.18 * 0.064)) <= 1e-15
    assert rel(M.void_from_modulus(0.00128, K, 19.696, A_V), 0.00128 * 0.064 / 0.005) <= 1e-14
    assert rel(M.void_from_modulus(0.001, 50.0, 30.0, A_V), 100 * 0.001 * 30 / (0.18 * 50)) <= 1e-15


# =============================================================================================
# CP-T5 Q5
# =============================================================================================
def test_q5_synthetic(syn):
    q5 = syn['res']['readings']['Q5']
    assert q5['entry'] == 'e2_fig13/gain/cabs'
    for sname, key, rt, scale in Q5_KEYS:
        s = q5['series'][key]
        assert s['n_points_unambiguous'] == 2 and s['r_T'] == rt
        assert sorted(s['g']) == [str(n) for n in HARM]
        for n in HARM:
            om = 2 * math.pi * float(F0 * n)
            g = s['g'][str(n)]
            assert rel(g['omega'], om) <= 1e-15
            # log10 g = scale (log10 omega + 1)
            assert abs(g['log10_g'] - scale * (math.log10(om) + 1)) <= 1e-13
            assert rel(g['g'], 10 ** (scale * (math.log10(om) + 1))) <= 1e-12
    ap = q5['V_M1_times_g1_vol_pct']
    assert sorted(ap) == sorted(RTS)
    for sname, key, rt, scale in Q5_KEYS[:3]:
        g1 = 10 ** (scale * (math.log10(2 * math.pi * 0.025) + 1))
        assert rel(ap[rt], VM1_SYN[rt] * g1) <= 1e-12


def test_q5_unavailable_outside_and_refusals():
    pts = [dict(omega=0.2, log10_g=0.1, ambiguous=False, excluded_v6=False),
           dict(omega=0.5, log10_g=0.3, ambiguous=False, excluded_v6=False)]
    summ = {'p5c_summary': {'readings': {}}, 'p6c_summary': {'readings': {}}}
    for sname, key, _, _ in Q5_KEYS:
        summ[sname]['readings'][key] = dict(r1=[dict(key='e2_fig13/gain/cabs', points=pts)])
    q = M.q5(summ, dict(VM1_SYN))
    s = q['series']['m1__235U__P8__rT0__N4096']['g']
    avail = {n for n in HARM if 'g' in s[str(n)]}
    assert avail == {2, 3}                      # 0.314, 0.471 rad/s inside [0.2, 0.5]
    assert s['1']['status'] == 'unavailable' and s['1']['reason']
    assert q['V_M1_times_g1_vol_pct']['0']['status'] == 'unavailable'
    # two cabs entries, or none: refused
    for ents in ([], [dict(key='e2_fig13/gain/cabs', points=pts)] * 2):
        bad = copy.deepcopy(summ)
        bad['p6c_summary']['readings']['p1__235U__P8__N4096']['r1'] = ents
        with pytest.raises(M.UsageError):
            M.q5(bad, dict(VM1_SYN))
    bad = copy.deepcopy(summ)
    del bad['p5c_summary']['readings']['m1__235U__P8__rT1__N4096']
    with pytest.raises(M.UsageError):
        M.q5(bad, dict(VM1_SYN))


# =============================================================================================
# CP-T6 CP-J5, CP-J6
# =============================================================================================
def test_cpj5_complete_and_detects_gaps(syn):
    res = syn['res']
    rd = res['readings']
    n_rows = len(syn['rows'])
    assert res['checks']['CP-J5']['passed'] is True
    assert M.cpj5(rd, n_rows, 24)['passed'] is True
    # the harmonics are n = 1..6 in Q4 and Q5 (never fewer)
    assert sorted(rd['Q4']['K_meas']) == [str(n) for n in HARM]
    for s in rd['Q5']['series'].values():
        assert sorted(s['g']) == [str(n) for n in HARM]
    assert len(rd['Q4']['entries']) == n_rows
    edits = []

    def e1(r):
        del r['Q4']['K_meas']['6']
    edits.append(e1)

    def e2(r):
        del r['Q5']['series']['p1__235U__P8__N4096']['g']['6']
    edits.append(e2)

    def e3(r):
        r['Q4']['entries'][3] = dict(scheme='x', frequency_cps='0.025', harmonic=1,
                                     status='unavailable', reason='')
    edits.append(e3)

    def e4(r):
        r['Q4']['entries'].pop()
    edits.append(e4)

    def e5(r):
        r['Q1']['Q1c']['psia'] = float('nan')
    edits.append(e5)

    def e6(r):
        del r['Q3']['Q1b']
    edits.append(e6)

    def e7(r):
        r['Q2']['cases']['iii']['words'] = 'maybe'
    edits.append(e7)

    def e8(r):
        k = sorted(r['Q3']['Q1c']['rms'])[0]
        del r['Q3']['Q1c']['rms'][k]
    edits.append(e8)

    def e9(r):
        r['Q4']['model_form_factor_m']['0p5'] = dict(status='unavailable')
    edits.append(e9)

    def e10(r):
        r['Q5']['V_M1_times_g1_vol_pct']['1'] = None
    edits.append(e10)

    def e11(r):
        r['Q1']['sensitivity']['rho_max']['Q1b']['psia'] = float('inf')
    edits.append(e11)

    for e in edits:
        r = copy.deepcopy(rd)
        e(r)
        assert M.cpj5(r, n_rows, 24)['passed'] is False, e.__name__
    # an rms count that differs from the RC record's
    assert M.cpj5(rd, n_rows, 25)['passed'] is False
    assert M.cpj5(rd, n_rows + 1, 24)['passed'] is False


@pytest.mark.parametrize('mods,ok', [
    (['json', 'yaml', 'fractions', 'math'], True),
    (['json', 'numpy'], False),
    (['json', 'numpy.core'], False),
    (['json', 'scipy', 'scipy.linalg'], False),
    (['json', '_openblas'], False),
    (['msrnoise', 'json'], False),
    (['numpyish', 'json'], True),
])
def test_cpj6_rule(mods, ok):
    c = M.cpj6(sorted(mods))
    assert c['passed'] is ok
    assert c['numpy_loaded'] is ('numpy' in mods)


def test_script_source_imports_no_numpy():
    import ast
    for path in (SCRIPT,):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split('.')[0])
        assert names <= {'__future__', 'argparse', 'hashlib', 'importlib', 'json', 'math', 'os',
                         'platform', 're', 'sys', 'traceback', 'fractions', 'pathlib', 'yaml',
                         'datetime'}, names


# =============================================================================================
# CP-T7 the CLI
# =============================================================================================
CHILD = r'''
import importlib.util, json, pathlib, sys
script, out, rc_dir, p5c, p6c, p5, report, mode, label = sys.argv[1:10]
if mode == 'site':
    import types
    sys.modules['sitecustomize'] = types.ModuleType('sitecustomize')
    sys.modules['usercustomize'] = types.ModuleType('usercustomize')
spec = importlib.util.spec_from_file_location('mvp_child', script)
m = importlib.util.module_from_spec(spec)
sys.modules['mvp_child'] = m
spec.loader.exec_module(m)
R = m._replication()
R.tree_identity = lambda: dict(commit='0' * 40, tree='1' * 40, dirty=False, dirty_paths=[])
def pins(paths, sources_dir):
    files = {k: dict(path=k, sha256='e' * 64) for k in m.TREE_PINS}
    files.update({k: dict(default_path=k, sha256='f' * 64) for k in paths})
    return dict(files=files, pdfs={})
m.check_pins = pins
order = []
P = pathlib.Path
wb, wt = P.write_bytes, P.write_text
def rb(self, data):
    order.append(self.name)
    return wb(self, data)
def rt(self, data, *a, **k):
    order.append(self.name)
    return wt(self, data, *a, **k)
P.write_bytes, P.write_text = rb, rt
if mode == 'numpy':
    import numpy  # noqa: F401
who = ['--chunk', '0/1'] if label == 'CHUNK' else ['--host-label', label]
code = m.main(['run', '--output-dir', out, *who, '--rc-summary', rc_dir,
               '--p5c-summary', p5c, '--p6c-summary', p6c, '--p5-summary', p5])
P.write_bytes, P.write_text = wb, wt
with open(report, 'w') as fh:
    json.dump(dict(code=code, order=order, numpy='numpy' in sys.modules), fh)
'''


def _write_inputs(tmp_path, rc=None, sub='in'):
    rc = synthetic_rc() if rc is None else rc
    d = tmp_path / sub
    (d / 'rc').mkdir(parents=True)
    (d / 'rc' / 'readings.json').write_text(json.dumps(dict(
        schema='msrnoise.void.msre_replication.rc', readings=rc)))
    s = synthetic_summaries()
    (d / 'p5c.json').write_text(json.dumps(s['p5c_summary']))
    (d / 'p6c.json').write_text(json.dumps(s['p6c_summary']))
    (d / 'p5.json').write_text('{}')
    return d


def _child(tmp_path, rc=None, mode='plain', label='test runner', sub='in', env=None, rcode=0):
    """One CLI run in a child; label 'CHUNK' runs --chunk 0/1 (label from the environment)."""
    d = _write_inputs(tmp_path, rc, sub)
    child = tmp_path / f'child-{sub}.py'
    child.write_text(CHILD)
    out = tmp_path / '00runs' / f'rec-{sub}'
    report = tmp_path / f'report-{sub}.json'
    p = subprocess.run([sys.executable, str(child), str(SCRIPT), str(out), str(d / 'rc'),
                        str(d / 'p5c.json'), str(d / 'p6c.json'), str(d / 'p5.json'),
                        str(report), mode, label],
                       env={k: v for k, v in {**CLEAN_ENV, **(env or {})}.items() if v is not None},
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(report.read_text()), out


def test_cli_run_synthetic_exit0_no_numpy(tmp_path):
    rep, out = _child(tmp_path)
    assert rep['code'] == 0 and rep['numpy'] is False
    assert rep['order'] == ['readings.json', 'chunk-driver.json', 'manifest.json']   # manifest last
    body = json.loads((out / 'readings.json').read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert body['passed'] is True and man['passed'] is True
    assert sorted(body['checks']) == [f'CP-J{i}' for i in range(1, 7)]
    assert all(c['passed'] for c in body['checks'].values())
    assert body['checks']['CP-J6']['numpy_loaded'] is False
    assert 'numpy' not in man['modules'] and 'yaml' in man['modules']
    assert man['artifacts']['readings.json'] == sha(out / 'readings.json')
    assert 'host_label' not in man and 'created_utc' not in man
    # readings hold no host, path or time
    raw = (out / 'readings.json').read_text()
    assert str(tmp_path) not in raw and 'test runner' not in raw and 'created_utc' not in raw
    assert Fraction(body['readings']['Q1']['Q1c']['exact']) == Fraction('21.696') + Fraction(67, 27)


def test_cli_run_exit1_with_the_record_written(tmp_path):
    rc = synthetic_rc()
    rc['R1']['by_r_T']['0'][2]['V_M'] *= 1 + 1e-9         # CP-J4 fails
    rep, out = _child(tmp_path, rc)
    assert rep['code'] == 1
    assert rep['order'] == ['readings.json', 'chunk-driver.json', 'manifest.json']
    body = json.loads((out / 'readings.json').read_text())
    assert body['passed'] is False and body['checks']['CP-J4']['passed'] is False
    assert json.loads((out / 'manifest.json').read_text())['checks']['CP-J4'] is False
    assert json.loads((out / 'chunk-driver.json').read_text())['exit_code'] == 1     # N10
    assert json.loads((out / 'chunk-driver.json').read_text())['passed'] is False


def test_cli_run_with_numpy_loaded_fails_cpj6(tmp_path):
    rep, out = _child(tmp_path, mode='numpy')
    assert rep['code'] == 1 and rep['numpy'] is True
    body = json.loads((out / 'readings.json').read_text())
    assert body['checks']['CP-J6']['passed'] is False
    assert [k for k, c in body['checks'].items() if not c['passed']] == ['CP-J6']


def _cli(args, tmp_path):
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=CLEAN_ENV,
                          capture_output=True, text=True, timeout=120, cwd=str(tmp_path))


def test_cli_refuses_record_pin_mismatch(tmp_path):
    d = _write_inputs(tmp_path)                 # synthetic records: sha256 differs from the pins
    out = tmp_path / '00runs' / 'r'
    p = _cli(['run', '--output-dir', str(out), '--host-label', 'test runner',
              '--rc-summary', str(d / 'rc'), '--p5c-summary', str(d / 'p5c.json'),
              '--p6c-summary', str(d / 'p6c.json'), '--p5-summary', str(d / 'p5.json')], tmp_path)
    assert p.returncode == 2, p.stderr
    assert 'sha256' in p.stderr
    assert not out.exists()


def test_cli_refusals(tmp_path, monkeypatch, capsys):
    for k in list(os.environ):
        if k.startswith('NOISEDT_GW_') or k.startswith('GIT_'):
            monkeypatch.delenv(k)

    def refused(argv, words):
        capsys.readouterr()
        assert M.main(argv) == 2
        err = capsys.readouterr().err
        assert words in err, err

    existing = tmp_path / '00runs' / 'exists'
    existing.mkdir(parents=True)
    base = ['run', '--host-label', 'test runner']
    refused(base + ['--output-dir', str(existing)], '--output-dir exists')
    with pytest.raises(M.UsageError, match='exists'):
        M._out_dir(existing)
    with pytest.raises(M.UsageError, match='00runs'):
        M._out_dir(Path('/proc/msrnoise-no-such-dir/out'))
    fresh = str(tmp_path / '00runs' / 'fresh')
    refused(['run', '--output-dir', fresh, '--chunk', '0/1'], 'NOISEDT_GW_WORKER_LABEL')
    monkeypatch.setenv('NOISEDT_GW_WORKER_LABEL', 'necluster worker 3')
    refused(['run', '--output-dir', fresh, '--chunk', '1/2'], '--chunk must be 0/1')
    refused(['run', '--output-dir', fresh, '--chunk', '0/2'], '--chunk must be 0/1')
    monkeypatch.delenv('NOISEDT_GW_WORKER_LABEL')
    node = platform.node()
    if node:
        refused(['run', '--output-dir', fresh, '--host-label', f'box {node}'], 'host name')
    assert not Path(fresh).exists()
    # the gateway output directory: accepted only empty
    gw = tmp_path / 'gwout'
    gw.mkdir()
    (gw / 'x').write_text('x')
    monkeypatch.setenv('NOISEDT_GW_OUT', str(gw))
    with pytest.raises(M.UsageError):
        M._out_dir(gw)
    (gw / 'x').unlink()
    assert M._out_dir(gw) == gw.resolve()


@pytest.mark.parametrize('label', ['', 'a\nb', 'host.example.org', '10.0.0.1 box', 'user@box',
                                   '/home/x', 'node-17 c01'],
                         ids=['empty', 'newline', 'fqdn', 'ipv4', 'email', 'path', 'node-class'])
def test_host_label_refusals(label):
    with pytest.raises(M.UsageError):
        M.check_host_label(label, node='node-17.cluster')


def test_host_label_accepts():
    assert M.check_host_label('c01 worker 0', node='node-17.cluster') == 'c01 worker 0'
    assert M.check_host_label('owl', node='owl') == 'owl'


def test_check_pins_pdfs(tmp_path, monkeypatch):
    monkeypatch.setattr(M, 'RECORD_PINS', {})
    src = tmp_path / 'src'
    src.mkdir()
    for f in PDF_SHA:
        (src / f).write_bytes(b'not the pdf')
    with pytest.raises(M.UsageError, match='mismatch'):
        M.check_pins({}, src)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(M.UsageError, match='missing'):
        M.check_pins({}, empty)
    # without --sources-dir the PDFs are recorded as not checked; the tree pins hold
    r = M.check_pins({}, None)
    assert all(v['checked'] is False for v in r['pdfs'].values())
    assert r['files']['replication_script']['sha256'] == sha(ROOT / 'scripts' / 'msre_void_replication.py')


def test_check_pins_record_mismatch(tmp_path):
    paths = {}
    for k in REC_SHA:
        p = tmp_path / f'{k}.json'
        p.write_text('{}')
        paths[k] = p
    with pytest.raises(M.UsageError, match='sha256'):
        M.check_pins(paths, None)
    (tmp_path / 'rc_readings.json').unlink()
    with pytest.raises(M.UsageError, match='missing'):
        M.check_pins(paths, None)


def test_pins_are_the_cards():
    assert {k: v[1] for k, v in M.RECORD_PINS.items()} == {k: v[1] for k, v in REC_SHA.items()}
    # re-pinned by TASK-20261124-03 P3 (OQ-6, card V12): the replication script of the OCR S4
    # fixes; the pressure run of record (2026-11-21) ran on 3042ae6b...
    # re-pinned again by TASK-20261025-07 RD2a (closed-loop R = 1024, --chunk-records, the
    # partial overlap): 7b998635... -> cdb56d77...
    # re-pinned again by TASK-20261025-07 RD2a-fix (the chunk drivers' unit_count is the plan
    # length, so the gateway's gather accepts N > 1 chunks): cdb56d77... -> c0844b61...
    # re-pinned by TASK-20261128-01 P2 (unit manifests without actual_path, the probed
    # blas_kernel): c0844b61... -> 6e36afc9...
    assert M.TREE_PINS['replication_script'][1] == \
        '6e36afc9a73701691668c7a658676c9ebf6e71045868336ab47d5735a5a73ef9'
    for name, (rel_path, digest) in M.TREE_PINS.items():
        assert sha(ROOT / rel_path) == digest, name
    assert sha(PRINTED).startswith('83434f73') and sha(FIG3A).startswith('99fb1cda')
    assert M.CPJ4_RTOL == 1e-12 and tuple(M.HARMONICS) == HARM


# =============================================================================================
# CP-T8 record binding (skips without the gitignored records)
# =============================================================================================
def _record_base():
    env = os.environ.get('MSRNOISE_CP_RECORD_ROOT')
    cands = []
    if env:
        p = Path(env)
        cands = [p, p / '00runs']
    else:
        cands = [ROOT / '00runs']
    for c in cands:
        if all(readable_file(c / rel) for rel, _ in REC_SHA.values()):
            return c
    if env:
        pytest.fail(f'MSRNOISE_CP_RECORD_ROOT={env!r} holds no complete record set; unset it to skip')
    pytest.skip('the RC, P5c, P6c and P5 records (gitignored 00runs/) are absent')


def _sources_dir():
    env = os.environ.get('MSRNOISE_CP_SOURCES')
    for c in ([Path(env)] if env else []) + [ROOT / '00runs' / 'void' / 'msre_sources' / '2026-11-21']:
        if readable_dir(c) and all(readable_file(c / f) for f in PDF_SHA):
            return c
    return None


def test_source_pdfs_match_the_pins():
    src = _sources_dir()
    if src is None:
        pytest.skip('the three source PDFs are not present')
    for f, digest in PDF_SHA.items():
        assert sha(src / f) == digest, f


@pytest.fixture(scope='module')
def record_run(tmp_path_factory):
    base = _record_base()
    for k, (rel_path, digest) in REC_SHA.items():
        assert sha(base / rel_path) == digest, k
    tmp = tmp_path_factory.mktemp('cp-record')
    out = tmp / '00runs' / 'rec'
    args = ['run', '--output-dir', str(out), '--host-label', 'test runner',
            '--rc-summary', str((base / REC_SHA['rc_readings'][0]).parent),
            '--p5c-summary', str(base / REC_SHA['p5c_summary'][0]),
            '--p6c-summary', str(base / REC_SHA['p6c_summary'][0]),
            '--p5-summary', str(base / REC_SHA['p5_summary'][0])]
    src = _sources_dir()
    if src is not None:
        args += ['--sources-dir', str(src)]
    p = subprocess.run([sys.executable, str(SCRIPT), *args], env=CLEAN_ENV, capture_output=True,
                       text=True, timeout=300, cwd=str(ROOT))
    rc = json.loads((base / REC_SHA['rc_readings'][0]).read_text())['readings']
    summ = {k: json.loads((base / REC_SHA[k][0]).read_text()) for k in ('p5c_summary', 'p6c_summary')}
    return dict(proc=p, out=out, rc=rc, summ=summ, src=src)


def test_record_run_passes(record_run):
    p = record_run['proc']
    assert p.returncode == 0, p.stderr[-3000:]
    body = json.loads((record_run['out'] / 'readings.json').read_text())
    man = json.loads((record_run['out'] / 'manifest.json').read_text())
    assert body['passed'] is True
    assert all(c['passed'] for c in body['checks'].values())
    assert 'numpy' not in man['modules']
    pdfs = body['checks']['CP-J1']['pdfs']
    assert all(v['checked'] is (record_run['src'] is not None) for v in pdfs.values())
    assert body['checks']['CP-J4']['n_entries'] == 51          # 17 per r_T (card: 18)


def test_record_cpj3_cpj4_by_hand(record_run):
    rc = record_run['rc']
    body = json.loads((record_run['out'] / 'readings.json').read_text())
    # CP-J4: V_M = |G|_exp VF_ref/|G_P| for all 51 entries (R1's own model modulus)
    n = 0
    for rt in RTS:
        assert len(rc['R1']['by_r_T'][rt]) == 17
        for e in rc['R1']['by_r_T'][rt]:
            assert rel(float(Fraction(e['G_exp'])) * VF_REF / e['G_P_modulus'], e['V_M']) <= 1e-12
            n += 1
    assert n == 51 and rc['R1']['VF_ref_vol_pct'] == VF_REF
    # CP-J3: Q3 at 19.696 psia is R2 and R5 bit for bit
    q = body['readings']['Q3']['P_bowl']
    assert q['factor'] == 1.0
    assert q['V_M1_vol_pct'] == rc['R2']['V_M1_vol_pct']
    assert q['words'] == rc['R2']['words'] == 'outside by a factor 1.49'
    cnt = 0
    for case, c in rc['R5']['by_case'].items():
        for lay in ('primary', 'secondary_pre_ruling'):
            for a, al in c[lay]['alpha'].items():
                for side in ('one_sided', 'two_sided'):
                    got = q['rms'][f'{case}/{lay}/{a}/{side}']
                    assert got['rms_psi'] == al[side]['rms_psi'] and got['words'] == al[side]['words']
                    cnt += 1
    assert cnt == 24


def test_record_q1_to_q5_by_hand(record_run):
    rc, summ = record_run['rc'], record_run['summ']
    rd = json.loads((record_run['out'] / 'readings.json').read_text())['readings']
    prim = own_q1(FV, Fraction(134))
    for k in ('Q1a', 'Q1b', 'Q1c'):
        assert Fraction(rd['Q1'][k]['exact']) == prim[k]
    vm1 = rc['R2']['V_M1_vol_pct']
    assert vm1 == {'0': 0.015443359025276944, '0p5': 0.013302459725414464, '1': 0.01173519422640306}
    # Q3 at Q1c: V_M1 x 1.2275..., all three below 0.023: outside by 0.023/(0.015443 x 1.2275)
    f = float(prim['Q1c'] / P_BOWL)
    for rt in RTS:
        assert rel(rd['Q3']['Q1c']['V_M1_vol_pct'][rt], vm1[rt] * f) <= 4e-16
    w, x = own_word([vm1[rt] * f for rt in RTS])
    assert rd['Q3']['Q1c']['words'] == w == 'outside by a factor 1.21'
    assert rel(rd['Q3']['Q1c']['x'], x) <= 1e-15
    for r in rd['Q3']['Q1c']['rms'].values():
        assert r['words'] == own_pword(r['rms_psi'])[0]
    # Q4 at 19.696 psia from own interpolation of the Fig. 3a symbols
    sym = fig3a_symbols()
    K1 = 10 ** own_interp(sym, 0.025)
    rows = printed_rows()
    n1 = [100 * float(Fraction(g)) * 19.696 / (A_V * K1) for _, _, n, g in rows if n == 1]
    v1 = sum(n1) / 4
    q4 = rd['Q4']
    assert rel(q4['by_pressure']['P_bowl']['V_A1_vol_pct'], v1) <= 1e-12
    assert q4['by_pressure']['P_bowl']['words'] == own_word([v1])[0]
    assert rel(q4['by_pressure']['Q1c']['V_A1_vol_pct'], v1 * float(prim['Q1c']) / 19.696) <= 1e-12
    for rt in RTS:
        assert rel(q4['model_form_factor_m'][rt], v1 / vm1[rt]) <= 1e-12
    # pooled 1/n^2 mean over all 17 entries (n = 6 included), own arithmetic
    num = den = 0.0
    for _, _, n, g in rows:
        Kn = 10 ** own_interp(sym, 0.025 * n)
        num += (100 * float(Fraction(g)) * 19.696 / (A_V * Kn)) / n ** 2
        den += 1 / n ** 2
    assert len(rows) == 17 and any(r[2] == 6 for r in rows)
    assert q4['by_pressure']['P_bowl']['pooled_unavailable'] == []
    assert rel(q4['by_pressure']['P_bowl']['pooled_weighted_vol_pct'], num / den) <= 1e-12
    # Q5 from own interpolation of the unambiguous CABS points
    for sname, key, rt, _ in Q5_KEYS:
        ent = [e for e in summ[sname]['readings'][key]['r1'] if e['key'] == 'e2_fig13/gain/cabs'][0]
        pts = [(p['omega'], p['log10_g']) for p in ent['points']
               if not p['ambiguous'] and not p.get('excluded_v6') and p['log10_g'] is not None]
        s = rd['Q5']['series'][key]
        assert s['n_points_unambiguous'] == len(pts)
        for n in HARM:
            y = own_interp(pts, 2 * math.pi * 0.025 * n)
            g = s['g'][str(n)]
            if y is None:
                assert g['status'] == 'unavailable' and g['reason']
            else:
                assert rel(g['g'], 10 ** y) <= 1e-12
        # the CABS points end at 0.823 rad/s < omega_6 = 0.942: n = 6 unavailable
        assert max(x for x, _ in pts) < 2 * math.pi * 0.025 * 6
        assert s['g']['6']['status'] == 'unavailable'
        if rt is not None:
            y1 = own_interp(pts, 2 * math.pi * 0.025)
            assert rel(rd['Q5']['V_M1_times_g1_vol_pct'][rt], vm1[rt] * 10 ** y1) <= 1e-12
    assert sorted(rd['Q5']['V_M1_times_g1_vol_pct']) == sorted(RTS)


def test_check_pins_refuses_a_tree_pin_mismatch(monkeypatch):
    pins = dict(M.TREE_PINS)
    rel_path, _ = pins['printed']
    pins['printed'] = (rel_path, '0' * 64)
    monkeypatch.setattr(M, 'TREE_PINS', pins)
    monkeypatch.setattr(M, 'RECORD_PINS', {})
    with pytest.raises(M.UsageError, match='sha256'):
        M.check_pins({}, None)


def test_q4_v_a1_needs_all_four_schemes_at_n1():
    symbols = [dict(x_value=0.01, y=3.0), dict(x_value=0.1, y=2.0)]
    rows = [('analog', '0.025', 1, '0.00128'), ('d_analog_cpsd', '0.025', 1, '0.00121'),
            ('fourco', '0.025', 1, '0.0011'), ('cabs', '0.05', 2, '0.0005')]
    q = M.q4(rows, symbols, dict(P_bowl=P_BOWL), {'0': 0.015, '0p5': 0.013, '1': 0.011})
    b = q['by_pressure']['P_bowl']
    assert b['V_A1_vol_pct']['status'] == 'unavailable' and b['V_A1_vol_pct']['reason']
    assert b['words'] == 'unavailable'
    assert all(m['status'] == 'unavailable' for m in q['model_form_factor_m'].values())
    assert isinstance(b['pooled_weighted_vol_pct'], float)


# =============================================================================================
# the farm plumbing (paper B P2 run 1): chunk-driver.json, host-free compared outputs
# =============================================================================================
def _driver(out):
    return json.loads((out / 'chunk-driver.json').read_text())


def test_two_runs_give_bitwise_identical_compared_outputs(tmp_path):
    """Different label, input location, HOME, OPENBLAS_CORETYPE: readings.json and manifest.json
    equal byte for byte (N4); the host fields live in chunk-driver.json only."""
    _, a = _child(tmp_path, label='alpha host', sub='a', env={'HOME': str(tmp_path / 'ha'), 'OPENBLAS_CORETYPE': None})
    _, b = _child(tmp_path, label='beta rig 2', sub='b', mode='site',
                  env={'HOME': str(tmp_path / 'hb'), 'OPENBLAS_CORETYPE': 'Haswell'})
    for f in ('readings.json', 'manifest.json'):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    da, db = _driver(a), _driver(b)
    assert da['host_label'] == 'alpha host' and db['host_label'] == 'beta rig 2'
    assert da['openblas_coretype'] is None and db['openblas_coretype'] == 'Haswell'
    assert da['inputs'] != db['inputs']                       # paths differ, hashes equal
    for k in da['inputs']:
        assert da['inputs'][k]['sha256'] == db['inputs'][k]['sha256']
    for out, lab in ((a, 'alpha host'), (b, 'beta rig 2')):
        for f in ('readings.json', 'manifest.json'):
            txt = (out / f).read_text()
            for bad in (lab, str(tmp_path), 'created_utc', 'host_label', 'started_utc',
                        'openblas_coretype', 'OPENBLAS', platform.python_version(),
                        'modules_loaded'):
                assert bad not in txt, (f, bad)
        man = json.loads((out / 'manifest.json').read_text())
        assert 'host_label' not in man and 'python' not in man
        assert all(set(v) == {'sha256'} for v in man['inputs'].values())


def test_chunk_driver_follows_the_farm_convention(tmp_path):
    _, out = _child(tmp_path, label='CHUNK', env={'NOISEDT_GW_WORKER_LABEL': 'necluster worker 3',
                                                   'HOME': str(tmp_path)})
    d = _driver(out)
    assert d['units'] == ['readings'] and d['unit_count'] == 1          # N1, N2
    assert type(d['unit_count']) is int and d['unit_count'] == len(d['units'])
    assert d['blas_kernel'] is None                                      # N3
    assert d['host_label'] == 'necluster worker 3' and d['chunk'] == '0/1'      # N9
    assert d['exit_code'] == 0 and d['passed'] is True
    # provenance: the readings hash, the manifest hash of the same bytes, scrubbed paths
    rs = sha(out / 'readings.json')
    assert d['artifacts'] == {'readings.json': rs}                       # N11
    assert json.loads((out / 'manifest.json').read_text())['artifacts'] == {'readings.json': rs}
    assert json.loads((out / 'manifest.json').read_text())['chunk'] == '0/1'
    txt = json.dumps(d)
    assert str(tmp_path) not in txt and all(                              # N12
        v['path'].startswith(('<repo>', '<home>')) for v in d['inputs'].values())
    assert set(d['inputs']) == {'rc_readings', 'p5c_summary', 'p6c_summary', 'p5_summary'}
    assert d['started_utc'] <= d['finished_utc'] and d['python'] == platform.python_version()
    assert 'chunk-driver.json' not in json.loads((out / 'manifest.json').read_text())['artifacts']
    assert sorted(p.name for p in out.iterdir()) == ['chunk-driver.json', 'manifest.json',
                                                      'readings.json']


def test_driver_written_with_host_label_mode_too(tmp_path):
    _, out = _child(tmp_path, label='owl')
    d = _driver(out)
    assert d['host_label'] == 'owl' and d['units'] == ['readings'] and d['chunk'] is None


def test_chunk_mode_checks_the_gateway_label(tmp_path):
    base = ['run', '--output-dir', str(tmp_path / '00runs' / 'o1'), '--chunk', '0/1']
    r = _cli(base, tmp_path)                                  # no NOISEDT_GW_WORKER_LABEL
    assert r.returncode == 2 and 'NOISEDT_GW_WORKER_LABEL' in r.stderr
    r = subprocess.run([sys.executable, str(SCRIPT), *base[:2], str(tmp_path / '00runs' / 'o2'),
                        '--chunk', '0/1'], env={**CLEAN_ENV, 'NOISEDT_GW_WORKER_LABEL':
                                                platform.node() + ' x'},
                       capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert r.returncode == 2 and 'host name' in r.stderr      # raw label still checked (N9)


def test_count_excludes_site_customizations(tmp_path):
    """n_modules (CP-J6) and manifest modules are equal with and without sitecustomize (N6)."""
    _, a = _child(tmp_path, sub='a')
    _, b = _child(tmp_path, sub='b', mode='site')
    ca = json.loads((a / 'readings.json').read_text())['checks']['CP-J6']
    cb = json.loads((b / 'readings.json').read_text())['checks']['CP-J6']
    assert ca == cb and ca['count_excludes'] == ['sitecustomize', 'usercustomize']
    assert ca['passed'] is True
    ma = json.loads((a / 'manifest.json').read_text())['modules']
    mb = json.loads((b / 'manifest.json').read_text())['modules']
    assert ma == mb and 'sitecustomize' not in mb and 'usercustomize' not in mb
    assert ca['n_modules'] == len(ma)
    da, db = _driver(a), _driver(b)
    # (owl's interpreter loads a system sitecustomize itself, so a is not asserted empty)
    assert db['site_customizations_loaded'] == ['sitecustomize', 'usercustomize']
    assert set(da['site_customizations_loaded']) <= {'sitecustomize', 'usercustomize'}
    assert (len(db['modules_loaded']) - len(db['site_customizations_loaded'])
            == len(da['modules_loaded']) - len(da['site_customizations_loaded']) == len(ma))


def test_counted_modules_filter_exactly():
    mods = sorted(['json', 'site', 'sitecustomizer', 'user', 'customize', 'usercustomizer',
                   'sitecustomize', 'sitecustomize.sub', 'usercustomize', 'apport_python_hook'])
    got = M.counted_modules(mods)
    assert got == [m for m in mods if m not in ('sitecustomize', 'sitecustomize.sub',
                                                'usercustomize')]
    for keep in ('site', 'sitecustomizer', 'usercustomizer', 'customize', 'user'):
        assert keep in got
    base = ['json', 'yaml']
    assert (M.cpj6(base)['n_modules'] == M.cpj6(base + ['sitecustomize'])['n_modules'] == 2
            == M.cpj6(base + ['usercustomize', 'sitecustomize'])['n_modules'])
    assert M.cpj6(base + ['sitecustomizer'])['n_modules'] == 3
    # judgment stays on the full list: a flagged module is still flagged beside a site module
    c = M.cpj6(sorted(base + ['sitecustomize', 'numpy']))
    assert c['passed'] is False and c['numpy_loaded'] is True and c['n_modules'] == 3
