"""TASK-20261025-07 phase RA (level a): printed inputs of the MSRE void-fraction
reports and the inference arithmetic of ``scripts/msre_void_replication.py``.

Independence: the reference here is the test author's own transcription of the
printed strings (``tests/fixtures/msre_void_printed_independent.yaml``, read from
page images of ORNL-TM-2318 and ORNL-TM-2315) and an exact ``fractions.Fraction``
interval implementation written in this module. Nothing is taken from
``configs/void/msre_printed.yaml`` except in the one test (RA-J1) that compares
the two transcriptions item for item.

- RA-J1  the committed YAML equals the independent transcription, string for
  string (whitespace normalized), tables and items, in both directions.
- RA-J2  every interval endpoint of readings A1-A8 equals the exact
  recomputation below; three cases are also worked by hand.
- RA-J3  record completeness (manifest keys, pins, hashes, fresh directory,
  readings written before the manifest marker).
- RA-J4  refusals (exit 2): unknown or missing keys at every level, a
  non-decimal string, a PDF whose sha256 differs, an existing output directory.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_replication.py'
CONFIG = ROOT / 'configs' / 'void' / 'msre_printed.yaml'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'msre_void_printed_independent.yaml'
PDF_DIR = Path(os.environ.get('MSRNOISE_RA_PDF_DIR',
                               ROOT / '00runs' / 'data' / 'lit' / 'ornl-tm-2315-2318'))
SHIPPED_RECORD = Path(os.environ.get('MSRNOISE_RA_RECORD', ROOT / '00runs' / 'void' / '2026-11-12' / 'ra-r2'))
PIN_2315 = '44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9'
PIN_2318 = '8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779'


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _run(out: Path | None = None, config=None, sources=None):
    cmd = [sys.executable, str(SCRIPT), 'arithmetic']
    if config is not None:
        cmd += ['--config', str(config)]
    if out is not None:
        cmd += ['--output-dir', str(out)]
    if sources is not None:
        cmd += ['--sources-dir', str(sources)]
    return subprocess.run(cmd, env=_clean_env(), capture_output=True, text=True, check=False,
                          cwd=str(ROOT))


def _out(tmp_path: Path, name: str = 'rec') -> Path:
    """A fresh output path that has a 00runs component whatever TMPDIR is."""
    return tmp_path / '00runs' / name


# --------------------------------------------------------------------------
# the test author's own exact arithmetic
# --------------------------------------------------------------------------
PI_LO, PI_HI = Fraction('3.141592653589793'), Fraction('3.141592653589794')
_NUM = re.compile(r'^(-?)(\d+)(?:\.(\d+))?(?: x 10\^(-?\d+))?$')


def sq(text):
    """(value, unit of the last printed digit) of a printed decimal string."""
    sign, whole, frac, ex = _NUM.match(text).groups()
    frac = frac or ''
    scale = Fraction(10) ** int(ex) if ex else Fraction(1)
    v = Fraction(int(whole + frac), 10 ** len(frac)) * scale
    return (-v if sign else v), Fraction(1, 10 ** len(frac)) * scale


def iv(text, magnitude=False):
    v, q = sq(text)
    if magnitude:
        v = abs(v)
    return (v - q / 2, v + q / 2)


def mul(a, b):
    return (a[0] * b[0], a[1] * b[1])


def div(a, b):
    return (a[0] / b[1], a[1] / b[0])


def sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def sqr(a):
    return (a[0] * a[0], a[1] * a[1])


def pt(x):
    return (Fraction(x), Fraction(x))


def mid(a):
    return (a[0] + a[1]) / 2


def touches(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def mean(xs):
    return (sum(x[0] for x in xs) / len(xs), sum(x[1] for x in xs) / len(xs))


def wmean(pairs):
    w = sum(p[0] for p in pairs)
    return (sum(p[0] * p[1][0] for p in pairs) / w, sum(p[0] * p[1][1] for p in pairs) / w)


@pytest.fixture(scope='module')
def fx():
    return yaml.safe_load(FIXTURE.read_text())


@pytest.fixture(scope='module')
def impl_cfg():
    return yaml.safe_load(CONFIG.read_text())


@pytest.fixture(scope='module')
def record(tmp_path_factory):
    out = tmp_path_factory.mktemp('ra') / '00runs' / 'rec'
    proc = _run(out)
    assert proc.returncode == 0, proc.stderr
    return dict(out=out, stdout=proc.stdout,
                readings=json.loads((out / 'readings.json').read_text())['readings'],
                body=json.loads((out / 'readings.json').read_text()),
                manifest=json.loads((out / 'manifest.json').read_text()))


def _tx(fx):
    """Frequencies, |G|_exp per scheme, Table 4 and Table 5 of the fixture."""
    f = fx['freq']
    text = {(r, p if isinstance(p, int) else p[0], s) for r, p, s in fx['text']}
    assert (2318, 33, '0.00128') in text
    gexp = {'analog': {'0.025': '0.00128'},
            'd_analog_cpsd': dict(zip(f, fx['table1_danalog']['G'])),
            'fourco': dict(zip(f, fx['table2_fourco']['G'])),
            'cabs': dict(zip(f, fx['table3_cabs']['G']))}
    t4 = {m: dict(zip(f, fx['table4_calc'][m])) for m in 'AB'}
    t5 = {}
    for key, scheme in (('analog', 'analog'), ('danalog', 'd_analog_cpsd'), ('fourco', 'fourco'),
                        ('cabs', 'cabs')):
        for m in 'AB':
            col = fx['table5_vact'][f'{key}_{m}']
            t5[(scheme, m)] = {f[i]: c for i, c in enumerate(col) if c != '-'}
    return f, gexp, t4, t5, fx['table4_calc']['VF_ref']


def _norm(s):
    return ' '.join(str(s).split())


def _fr(rec):
    return (Fraction(rec['lo']), Fraction(rec['hi']))


def _ck(rec, ref):
    assert _fr(rec) == ref
    assert rec['lo_float'] == float(ref[0]) and rec['hi_float'] == float(ref[1])


def _cmp(c, rec_iv, printed, magnitude=True, scale=1, word=True):
    """A comparison record against the exact reference."""
    assert _fr(c['recomputed']) == rec_iv
    pi = iv(printed, magnitude=magnitude)
    pi = (pi[0] * scale, pi[1] * scale)
    assert _fr(c['printed_interval']) == pi
    pv = abs(sq(printed)[0]) * scale
    d = (mid(rec_iv) - pv) / pv
    assert Fraction(c['d_exact']) == d
    assert c['d'] == float(d)
    if word:
        assert c['word'] == ('consistent within rounding' if touches(rec_iv, pi) else 'different')
    else:
        assert c['word'] is None


# ==========================================================================
# RA-J1  the two transcriptions agree
# ==========================================================================
def test_j1_tables_equal(fx, impl_cfg):
    tb = impl_cfg['tables']
    dash = '—'
    norm = lambda c: '-' if c == dash else c
    f = fx['freq']
    assert [r[0] for r in tb['tm2318_table1']['rows']] == f
    assert [r[1] for r in tb['tm2318_table1']['rows']] == fx['table1_danalog']['G']
    assert [r[2] for r in tb['tm2318_table1']['rows']] == fx['table1_danalog']['coh']
    assert [r[0] for r in tb['tm2318_table2']['rows']] == f[:4]
    assert [r[1] for r in tb['tm2318_table2']['rows']] == fx['table2_fourco']['G']
    assert [r[1] for r in tb['tm2318_table3']['rows']] == fx['table3_cabs']['G']
    assert [r[2] for r in tb['tm2318_table3']['rows']] == fx['table3_cabs']['coh']
    assert [r[0] for r in tb['tm2318_table4']['rows']] == f
    assert [r[1] for r in tb['tm2318_table4']['rows']] == fx['table4_calc']['A']
    assert [r[2] for r in tb['tm2318_table4']['rows']] == fx['table4_calc']['B']
    rows5 = tb['tm2318_table5']['rows']
    assert [r[0] for r in rows5] == f[:5]
    order = ['analog_A', 'analog_B', 'danalog_A', 'danalog_B', 'fourco_A', 'fourco_B', 'cabs_A',
             'cabs_B']
    for j, k in enumerate(order):
        assert [norm(r[j + 1]) for r in rows5] == fx['table5_vact'][k], k
    assert sum(c != '-' for k in order for c in fx['table5_vact'][k]) == 26


def _expected_items(fx):
    """{(source, page, printed)} the independent transcription asks for."""
    exp = set()
    for r, p, s in fx['text']:
        page = p if isinstance(p, int) else p[0]
        exp.add((f'TM{r}', page, _norm(s)))
    for r, key, page in ((2315, 'fig2_legend_p11', 11), (2315, 'fig8_legend_p23', 23)):
        legend = fx[key]
        if key.startswith('fig8'):       # two spectra, three lines each
            exp.add((f'TM{r}', page, _norm('; '.join(legend[:3]))))
            exp.add((f'TM{r}', page, _norm('; '.join(legend[3:]))))
        else:
            exp.add((f'TM{r}', page, _norm('; '.join(legend))))
    ax = fx['fig9_knet_axis_p25']
    exp.add(('TM2315', 25, _norm(f'{ax[0]}; {ax[-1]}')))
    return exp


def test_j1_items_equal_both_directions(fx, impl_cfg):
    got = {}
    for it in impl_cfg['items']:
        pr = _norm(((it['qualifier'] or '') + ' ' + it['printed']).strip())
        got[(it['source'], it['page'], pr)] = it['id']
    exp = _expected_items(fx)
    assert set(got) - exp == set(), sorted(set(got) - exp)
    assert exp - set(got) == set(), sorted(exp - set(got))
    assert len(got) == len(impl_cfg['items'])
    # the printed decimal numbers a reading uses must occur in the printed string
    for it in impl_cfg['items']:
        for v in it['value']:
            assert v in it['printed']


def test_j1_fig9_axis_labels_are_in_my_transcription(fx, impl_cfg):
    it = {i['id']: i for i in impl_cfg['items']}['tm2315_p25_fig9_knet_axis']
    assert it['value'] == [fx['fig9_knet_axis_p25'][0], fx['fig9_knet_axis_p25'][-1]]
    assert fx['fig9_knet_axis_p25'] == ['0', '-0.04', '-0.08', '-0.12', '-0.16', '-0.20', '-0.24',
                                        '-0.28']


def test_j1_sources_pinned(impl_cfg):
    assert impl_cfg['sources']['TM2315']['sha256'] == PIN_2315
    assert impl_cfg['sources']['TM2318']['sha256'] == PIN_2318
    assert impl_cfg['sources']['TM2315']['file'] == 'ORNL-TM-2315.pdf'
    assert impl_cfg['sources']['TM2318']['file'] == 'ORNL-TM-2318.pdf'
    assert impl_cfg['msrnoise_values_seen'] is False


# ==========================================================================
# RA-J2  exact endpoints
# ==========================================================================
def test_j2_a1_all_26_entries(fx, record):
    f, gexp, t4, t5, vfs = _tx(fx)
    vf = iv(vfs)
    ents = record['readings']['A1']['entries']
    assert len(ents) == 26 and record['readings']['A1']['n_entries'] == 26
    seen = set()
    for e in ents:
        s, m, fr = e['scheme'], e['model'], e['frequency_cps']
        seen.add((s, m, fr))
        ref = div(mul(iv(gexp[s][fr]), vf), iv(t4[m][fr]))
        _cmp(e, ref, t5[(s, m)][fr])
        assert e['harmonic'] == int(Fraction(fr) / Fraction('0.025'))
    assert seen == {(s, m, fr) for (s, m), d in t5.items() for fr in d}
    n_ok = sum(1 for e in ents if e['word'] == 'consistent within rounding')
    assert record['readings']['A1']['n_consistent'] == n_ok
    for key, field in (('counts_by_scheme', 'scheme'), ('counts_by_harmonic', 'harmonic'),
                       ('counts_by_model', 'model')):
        cnt = record['readings']['A1'][key]
        for k, v in cnt.items():
            sel = [e for e in ents if str(e[field]) == k]
            assert v['entries'] == len(sel)
            assert v['consistent'] == sum(e['word'] == 'consistent within rounding' for e in sel)
            assert v['different'] == v['entries'] - v['consistent']
        assert sum(v['entries'] for v in cnt.values()) == 26
    assert {k: v['entries'] for k, v in record['readings']['A1']['counts_by_scheme'].items()} == {
        'analog': 2, 'd_analog_cpsd': 10, 'fourco': 8, 'cabs': 6}
    assert {k: v['entries'] for k, v in record['readings']['A1']['counts_by_harmonic'].items()} == {
        '1': 8, '2': 6, '3': 6, '4': 4, '5': 2}


def test_j2_hand_worked_a1_cases(record):
    """Three entries worked by hand from the printed strings (not the module)."""
    ents = {(e['scheme'], e['model'], e['frequency_cps']): e for e in record['readings']['A1']['entries']}
    # (1) analog, Model A, 0.025: |G|_exp = 0.00128, VF_ref = 0.064, |G|_calc = 0.00176.
    #     lo = 0.001275 x 0.0635 / 0.001765, hi = 0.001285 x 0.0645 / 0.001755
    e = ents[('analog', 'A', '0.025')]
    assert _fr(e['recomputed']) == (Fraction(1275, 10**6) * Fraction(635, 10**4) / Fraction(1765, 10**6),
                                    Fraction(1285, 10**6) * Fraction(645, 10**4) / Fraction(1755, 10**6))
    assert 0.0458 < e['recomputed']['lo_float'] < 0.0459      # 0.045873...
    assert 0.0472 < e['recomputed']['hi_float'] < 0.0473      # 0.047225...
    assert e['word'] == 'different'                          # printed [0.0445, 0.0455] misses lo
    # (2) CABS, Model B, 0.075: 0.00130 x 0.064 / 0.00185 = 0.04497; printed 0.045
    e = ents[('cabs', 'B', '0.075')]
    assert _fr(e['recomputed']) == (Fraction(1295, 10**6) * Fraction(635, 10**4) / Fraction(1855, 10**6),
                                    Fraction(1305, 10**6) * Fraction(645, 10**4) / Fraction(1845, 10**6))
    assert e['word'] == 'consistent within rounding'
    # (3) FOURCO, Model A, 0.100: 0.00104 x 0.064 / 0.000596 = 0.11168; printed 0.111
    e = ents[('fourco', 'A', '0.100')]
    assert _fr(e['recomputed']) == (Fraction(1035, 10**6) * Fraction(635, 10**4) / Fraction(5965, 10**7),
                                    Fraction(1045, 10**6) * Fraction(645, 10**4) / Fraction(5955, 10**7))
    assert abs(e['recomputed']['mid_float'] - 0.11168) < 2e-4


def test_j2_headline_at_0p025(fx, record):
    f, gexp, t4, t5, vfs = _tx(fx)
    vf = iv(vfs)
    diff = []
    for (s, m), d in t5.items():
        ref = div(mul(iv(gexp[s]['0.025']), vf), iv(t4[m]['0.025']))
        pi = iv(d['0.025'], True)
        if not touches(ref, pi):
            pv = sq(d['0.025'])[0]
            diff.append((s, m, (mid(ref) - pv) / pv))
    h = record['readings']['headline']
    assert h['entries_at_0p025'] == 8 and h['different'] == len(diff)
    if diff:
        worst = max(diff, key=lambda t: abs(t[2]))
        assert h['words'] == (f'follows except {len(diff)} of the 8 entries at 0.025 cps '
                              f'(largest d = {100 * float(worst[2]):+.1f} %)')
        assert (h['largest']['scheme'], h['largest']['model']) == worst[:2]
        assert sorted((e['scheme'], e['model']) for e in h['different_entries']) == sorted(
            t[:2] for t in diff)
    else:
        assert h['words'] == 'the printed void bracket follows from the printed inputs'
    assert record['stdout'].splitlines()[0] == h['words']


def test_j2_headline_pinned_per_configuration(record):
    """Decision pinned for the shipped transcription (exact fractions, not near a tolerance:
    the different entries miss the printed interval by >= 1e-5 in void %)."""
    h = record['readings']['headline']
    words = h['words']
    assert words.startswith('follows except ') or words == (
        'the printed void bracket follows from the printed inputs')
    # every entry at 0.025 that is called consistent must intersect, different must not
    for e in record['readings']['A1']['entries']:
        if e['frequency_cps'] != '0.025':
            continue
        p, r = _fr(e['printed_interval']), _fr(e['recomputed'])
        assert (e['word'] == 'consistent within rounding') == (r[0] <= p[1] and p[0] <= r[1])
        if e['word'] == 'different':
            gap = max(r[0] - p[1], p[0] - r[1])
            assert gap > 0


def test_j2_a2_analog_chain(fx, record):
    a2 = record['readings']['A2']
    eq49, used, ppsd = iv('1.652 x 10^-8'), iv('8.26 x 10^-9'), iv('5.0 x 10^-3')
    half = div(eq49, pt(2))
    # by hand: [1.6515e-8, 1.6525e-8] / 2
    assert half == (Fraction('8.2575e-9'), Fraction('8.2625e-9'))
    _cmp(a2['half'], half, '8.26 x 10^-9')
    assert a2['half']['word'] == 'consistent within rounding'
    gsq = div(used, ppsd)
    mod = a2['modulus']
    assert _fr(mod['recomputed']['squared']) == gsq
    assert mod['recomputed']['lo_float'] == float(gsq[0]) ** 0.5
    assert mod['recomputed']['hi_float'] == float(gsq[1]) ** 0.5
    assert _fr(mod['printed_interval']) == iv('0.00128')
    assert _fr(mod['printed_squared']) == sqr(iv('0.00128'))
    assert mod['word'] == ('consistent within rounding' if touches(gsq, sqr(iv('0.00128')))
                           else 'different')
    # without the half
    wh = a2['without_half']
    full = div(eq49, ppsd)
    assert _fr(wh['G']['squared']) == full
    fac = div(eq49, used)
    assert _fr(wh['factor_on_analog_voids']['squared']) == fac
    assert 1.41 < wh['factor_on_analog_voids']['mid_float'] < 1.42
    f, gexp, t4, t5, vfs = _tx(fx)
    vf = iv(vfs)
    for m in 'AB':
        vsq = mul(full, sqr(div(vf, iv(t4[m]['0.025']))))
        r = wh['analog_voids'][m]
        assert _fr(r['squared']) == vsq
        assert r['mid_float'] == (float(vsq[0]) ** 0.5 + float(vsq[1]) ** 0.5) / 2
        assert r['printed_table5'] == t5[('analog', m)]['0.025']


def test_j2_a3_sawtooth(record):
    a3 = record['readings']['A3']
    pi = (PI_LO, PI_HI)
    a = Fraction('0.3')
    p = div(pt(a * a), mul(pt(2), sqr(pi)))
    _ck(a3['fundamental_power'], p)
    assert 0.00455 < a3['fundamental_power']['mid_float'] < 0.00456      # 0.0045594 by hand
    for key, text in (('against_calculated', '0.0045'), ('against_analyzer', '0.0050')):
        _cmp(a3[key], p, text, word=False)       # "about 0.3 psi": an exact point, no word
    # amplitude that gives each printed value: a^2 = 2 pi^2 PPSD
    for key, text in (('calculated', '0.0045'), ('analyzer', '0.0050')):
        asq = mul(mul(pt(2), sqr(pi)), iv(text))
        r = a3['amplitude_giving'][key]
        assert _fr(r['squared']) == asq
        assert r['lo_float'] == float(asq[0]) ** 0.5 and r['hi_float'] == float(asq[1]) ** 0.5
    assert 0.2979 < a3['amplitude_giving']['calculated']['mid_float'] < 0.2981
    c, m = iv('0.0045'), iv('0.0050')
    hundred = pt(100)
    _cmp(a3['deviation_over_calculated'], mul(div(sub(m, c), c), hundred), '10')
    _cmp(a3['deviation_over_analyzer'], mul(div(sub(m, c), m), hundred), '10')
    # by hand: (0.0050 - 0.0045)/0.0045 = 11.1 %, /0.0050 = 10 %
    assert abs(a3['deviation_over_calculated']['recomputed']['mid_float'] - 100 * 5 / 45 - 0) < 5
    # Eq. (50), ideal sawtooth: P_n/P_0 = 1/n^2 exactly
    e50 = a3['eq50']
    assert e50['all_equal'] is True and [h['k'] for h in e50['harmonics']] == [1, 2, 3, 4, 5, 6]
    for h in e50['harmonics']:
        assert Fraction(h['eq50']) == Fraction(1, h['k'] ** 2)
        assert Fraction(h['ideal_ratio']) == Fraction(1, h['k'] ** 2)


def test_j2_a4_means(fx, record):
    f, gexp, t4, t5, vfs = _tx(fx)
    vf = iv(vfs)
    a4 = record['readings']['A4']
    for m, target in (('A', '0.045'), ('B', '0.023')):
        schemes = ['analog', 'd_analog_cpsd', 'fourco', 'cabs']
        pr = mean([iv(t5[(s, m)]['0.025']) for s in schemes])
        a1 = mean([div(mul(iv(gexp[s]['0.025']), vf), iv(t4[m]['0.025'])) for s in schemes])
        _cmp(a4[m]['mean_of_printed'], pr, target)
        _cmp(a4[m]['mean_of_a1'], a1, target)
        assert a4[m]['mean_of_printed']['printed'] == target
        assert a4[m]['mean_of_printed']['entries'] == [t5[(s, m)]['0.025'] for s in schemes]
    # by hand, Model A: (0.045 + 0.044 + 0.046 + 0.042)/4 = 0.04425
    assert abs(a4['A']['mean_of_printed']['recomputed']['mid_float'] - 0.04425) < 1e-15
    assert abs(a4['B']['mean_of_printed']['recomputed']['mid_float'] - 0.02325) < 1e-15


def test_j2_a5_weighted(fx, record):
    f, gexp, t4, t5, vfs = _tx(fx)
    a5 = record['readings']['A5']
    schemes = ['analog', 'd_analog_cpsd', 'fourco', 'cabs']
    for m, target in (('A', '0.045'), ('B', '0.023')):
        rows = []
        for s in schemes:
            for fr, cell in t5[(s, m)].items():
                n = Fraction(fr) / Fraction('0.025')
                assert n.denominator == 1
                rows.append((s, Fraction(1) / (n * n), iv(cell)))
        pooled = wmean([(w, x) for _, w, x in rows])
        _cmp(a5[m]['primary_pooled'], pooled, target)
        assert a5[m]['n_entries'] == len(rows)
        per = {}
        for s in schemes:
            sel = [(w, x) for s2, w, x in rows if s2 == s]
            per[s] = wmean(sel)
            r = a5[m]['secondary']['per_scheme'][s]
            assert r['n_entries'] == len(sel)
            _ck(r, per[s])
        _cmp(a5[m]['secondary']['mean_of_schemes'], mean(list(per.values())), target)
    # by hand: Model A pooled = sum (1/n^2) v / sum (1/n^2) with 26-entry weights (the
    # 0.025 entries carry weight 1; 0.050 weight 1/4; ...); mid within 0.003 of 0.0447
    mid_a = a5['A']['primary_pooled']['recomputed']['mid_float']
    assert 0.040 < mid_a < 0.050


def test_j2_a6_beta(record):
    a6 = record['readings']['A6']
    static = iv('0.00666')
    loss = div(iv('0.212'), pt(100))
    pm = Fraction('0.004') / 100
    carried = (loss[0] - pm, loss[1] + pm)
    _cmp(a6['rounding_only'], sub(static, loss), '0.00454')
    wp = a6['with_pm_carried']
    _ck(wp['loss_interval'], carried)
    _cmp(wp, sub(static, carried), '0.00454')
    # by hand: 0.00666 - 0.00212 = 0.00454 exactly at the midpoints
    assert Fraction(a6['rounding_only']['recomputed']['lo']) < Fraction('0.00454') < Fraction(
        a6['rounding_only']['recomputed']['hi'])
    assert abs(a6['rounding_only']['recomputed']['mid_float'] - 0.00454) < 1e-15
    assert a6['rounding_only']['word'] == 'consistent within rounding'
    # the plus-minus 0.004 % dk/k widens the interval by 4e-5 on each side
    assert Fraction(wp['loss_interval']['hi']) - Fraction(wp['loss_interval']['lo']) == \
        Fraction('0.0010') / 100 + 2 * Fraction('0.004') / 100


def test_j2_a7_ratios(record):
    a7 = record['readings']['A7']
    ratio = div(iv('4.34 x 10^-6'), iv('1.17 x 10^-6'))
    _cmp(a7['alpha_ratio'], ratio, '3.7 x 10^-6', magnitude=False, scale=10 ** 6)
    assert 3.68 < a7['alpha_ratio']['recomputed']['mid_float'] < 3.72      # 3.709 by hand
    knet = mul(iv('0.18'), pt(Fraction('1.5')))
    k = a7['knet_of_voids']
    _ck(k['value'], knet)
    assert k['axis_labels'] == ['0', '-0.28']
    _ck(k['fraction_of_axis_span'], div(knet, iv('0.28')))
    assert k['word'] is None
    # 1.5 x 0.18 = 0.27 % dk/k, against the axis end 0.28
    assert abs(k['value']['mid_float'] - 0.27) < 1e-15
    lp = a7['loop_frequency']
    _cmp(lp, pt(Fraction(1, 25)), '0.05', word=False)
    assert abs(lp['d'] - (-0.2)) < 1e-15
    assert lp['word'] is None


def test_j2_a8_ratios(fx, record):
    f, gexp, t4, t5, vfs = _tx(fx)
    a8 = record['readings']['A8']
    assert [r['frequency_cps'] for r in a8['table4']] == f
    for r in a8['table4']:
        a, b = iv(t4['A'][r['frequency_cps']]), iv(t4['B'][r['frequency_cps']])
        _ck(r['A_over_B'], div(a, b))
        _ck(r['B_over_A'], div(b, a))
        assert r['A'] == t4['A'][r['frequency_cps']] and r['B'] == t4['B'][r['frequency_cps']]
    for s in ['analog', 'd_analog_cpsd', 'fourco', 'cabs']:
        r = a8['table5_at_0p025'][s]
        _ck(r['A_over_B'], div(iv(t5[(s, 'A')]['0.025']), iv(t5[(s, 'B')]['0.025'])))
    _ck(a8['pressure_release'], div(iv('2.5'), iv('1.6')))
    # by hand: 2.5 / 1.6 = 1.5625; Table 4 at 0.025: 0.00176/0.00343 = 0.5131
    assert abs(a8['pressure_release']['mid_float'] - 1.5625) < 5e-3
    assert abs(a8['table4'][0]['A_over_B']['mid_float'] - 0.5131) < 1e-3


def test_j2_d_denominator_is_printed_midpoint(record):
    """d = (recomputed midpoint - printed midpoint)/printed midpoint, not the reverse."""
    e = {(x['scheme'], x['model'], x['frequency_cps']): x for x in record['readings']['A1']['entries']}[
        ('analog', 'A', '0.025')]
    rm = (Fraction(e['recomputed']['lo']) + Fraction(e['recomputed']['hi'])) / 2
    assert Fraction(e['d_exact']) == (rm - Fraction('0.045')) / Fraction('0.045')
    assert Fraction(e['d_exact']) != (rm - Fraction('0.045')) / rm


# --------------------------------------------------------------------------
# rules checked at touching endpoints, through the CLI and the module
# --------------------------------------------------------------------------
def _write_cfg(tmp_path, edit, name='cfg.yaml'):
    cfg = yaml.safe_load(CONFIG.read_text())
    edit(cfg)
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return p


def test_j2_closed_intervals_touching_endpoints(tmp_path):
    """1.65 x 10^-8 / 2 = [8.225, 8.275] e-9 and 8.28 x 10^-9 = [8.275, 8.285] e-9 touch at
    8.275e-9: closed intervals call that consistent within rounding."""
    def edit(cfg):
        for it in cfg['items']:
            if it['id'] == 'tm2318_p33_npsd_eq49':
                it['printed'], it['value'] = '1.65 x 10^-8', ['1.65 x 10^-8']
            if it['id'] == 'tm2318_p33_npsd_used':
                it['printed'], it['value'] = '8.28 x 10^-9', ['8.28 x 10^-9']
    cfg = _write_cfg(tmp_path, edit)
    out = _out(tmp_path)
    proc = _run(out, config=cfg)
    assert proc.returncode == 0, proc.stderr
    half = json.loads((out / 'readings.json').read_text())['readings']['A2']['half']
    assert _fr(half['recomputed']) == (Fraction('8.225e-9'), Fraction('8.275e-9'))
    assert _fr(half['printed_interval']) == (Fraction('8.275e-9'), Fraction('8.285e-9'))
    assert half['word'] == 'consistent within rounding'
    # one unit lower in the printed value: no touch, different
    def edit2(cfg):
        edit(cfg)
        for it in cfg['items']:
            if it['id'] == 'tm2318_p33_npsd_used':
                it['printed'], it['value'] = '8.29 x 10^-9', ['8.29 x 10^-9']
    out2 = _out(tmp_path, 'rec2')
    assert _run(out2, config=_write_cfg(tmp_path, edit2, 'cfg2.yaml')).returncode == 0
    half2 = json.loads((out2 / 'readings.json').read_text())['readings']['A2']['half']
    assert half2['word'] == 'different'


def _load_module():
    spec = importlib.util.spec_from_file_location('msre_void_replication_under_test', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_j2_interval_rule_units():
    m = _load_module()
    cases = {'0.00121': (Fraction('0.00121'), Fraction('1e-5')),
             '0.0050': (Fraction('0.005'), Fraction('1e-4')),
             '5.0 x 10^-3': (Fraction('0.005'), Fraction('1e-4')),
             '8.26 x 10^-9': (Fraction('8.26e-9'), Fraction('1e-11')),
             '1.652 x 10^-8': (Fraction('1.652e-8'), Fraction('1e-11')),
             '2.5': (Fraction('2.5'), Fraction('0.1')), '10': (Fraction(10), Fraction(1)),
             '-0.18': (Fraction('-0.18'), Fraction('0.01')),
             '3.7 x 10^-6': (Fraction('3.7e-6'), Fraction('1e-7'))}
    for text, (s, q) in cases.items():
        assert m.parse_printed(text, 't') == (s, q), text
        x = m.Interval.printed(text, 't')
        assert (x.lo, x.hi) == (s - q / 2, s + q / 2)
    a, b = m.Interval(0, 1), m.Interval(1, 2)
    assert a.intersects(b) and b.intersects(a)
    assert not m.Interval(0, 1).intersects(m.Interval(Fraction(101, 100), 2))
    d = m.compare(m.Interval(Fraction('8.225e-9'), Fraction('8.275e-9')), '8.28 x 10^-9', 't')
    assert d['word'] == 'consistent within rounding'


def test_j2_square_root_compared_by_squaring():
    m = _load_module()
    # sqrt([2.5e-5 .. 2.7e-5]) against 0.0050 = [0.00495, 0.00505]: squared [2.45025e-5, 2.55025e-5]
    x = m.Interval(Fraction('2.5e-5'), Fraction('2.7e-5'))
    c = m.compare_sqrt(x, '0.0050', 't')
    assert c['word'] == 'consistent within rounding'   # [2.5, 2.7] meets [2.45, 2.55] e-5
    x2 = m.Interval(Fraction('2.6e-5'), Fraction('2.7e-5'))
    assert m.compare_sqrt(x2, '0.0050', 't')['word'] == 'different'
    # dropping the root would compare 2.6e-5 with 0.005 itself: not the squared interval
    assert Fraction(c['printed_squared']['lo']) == Fraction('0.00495') ** 2
    assert Fraction(c['printed_squared']['hi']) == Fraction('0.00505') ** 2


# ==========================================================================
# RA-J3  record completeness
# ==========================================================================
def test_j3_manifest(record):
    man = record['manifest']
    for k in ('schema', 'task', 'subcommand', 'created_utc', 'config', 'sources', 'commit',
              'tree', 'dirty', 'script', 'msrnoise_model_values_seen', 'artifacts', 'headline'):
        assert k in man, k
    assert man['msrnoise_model_values_seen'] is False
    assert man['subcommand'] == 'arithmetic'
    assert man['config']['sha256'] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    assert man['config']['format'] == 'msrnoise-msre-void-printed/1'
    assert man['script']['sha256'] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert man['sources']['TM2315']['sha256_pinned'] == PIN_2315
    assert man['sources']['TM2318']['sha256_pinned'] == PIN_2318
    assert man['sources']['TM2315']['checked'] is False       # no --sources-dir given
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], env=_clean_env(),
                          capture_output=True, text=True, check=True).stdout.strip()
    assert man['commit'] == head and re.fullmatch(r'[0-9a-f]{40}', man['commit'])
    assert man['artifacts']['readings.json'] == hashlib.sha256(
        (record['out'] / 'readings.json').read_bytes()).hexdigest()
    assert man['headline'] == record['readings']['headline']['words']
    assert sorted(p.name for p in record['out'].iterdir()) == ['manifest.json', 'readings.json']
    assert record['body']['config']['sha256'] == man['config']['sha256']
    # nothing in the record names a host, an account or a home path
    text = (record['out'] / 'manifest.json').read_text() + (record['out'] / 'readings.json').read_text()
    assert str(Path.home()) not in text


def test_j3_every_reading_present(record):
    r = record['readings']
    assert set(r) == {'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'headline'}
    assert set(r['A2']) == {'half', 'modulus', 'without_half'}
    assert {'against_calculated', 'against_analyzer', 'amplitude_giving', 'deviation_over_calculated',
            'deviation_over_analyzer', 'eq50', 'fundamental_power'} <= set(r['A3'])
    assert set(r['A4']) == {'A', 'B'} and set(r['A5']) == {'A', 'B'}
    assert {'rounding_only', 'with_pm_carried'} <= set(r['A6'])
    assert {'alpha_ratio', 'knet_of_voids', 'loop_frequency'} <= set(r['A7'])
    assert {'table4', 'table5_at_0p025', 'pressure_release'} <= set(r['A8'])


def test_j3_deterministic_readings(tmp_path, record):
    out = _out(tmp_path, 'again')
    assert _run(out).returncode == 0
    assert (out / 'readings.json').read_bytes() == (record['out'] / 'readings.json').read_bytes()


def test_j3_fresh_directory_and_marker_order(tmp_path, monkeypatch):
    out = _out(tmp_path, 'fresh')
    assert _run(out).returncode == 0
    again = _run(out)
    assert again.returncode == 2 and again.stderr.startswith('error: ') and 'exists' in again.stderr
    # the manifest is the completion marker: a failure while writing readings.json leaves none
    m = _load_module()
    out2 = _out(tmp_path, 'marker')
    real = Path.write_bytes

    def boom(self, data):
        if self.name == 'readings.json':
            raise OSError('disk full')
        return real(self, data)
    monkeypatch.setattr(Path, 'write_bytes', boom)
    rc = m.main(['arithmetic', '--output-dir', str(out2)])
    assert rc == 2
    assert not (out2 / 'manifest.json').exists()


def test_j3_sources_dir_pins_checked(tmp_path):
    if not readable_file(PDF_DIR / 'ORNL-TM-2315.pdf'):
        pytest.skip('private PDFs absent')
    out = _out(tmp_path, 'pins')
    proc = _run(out, sources=PDF_DIR)
    assert proc.returncode == 0, proc.stderr
    man = json.loads((out / 'manifest.json').read_text())
    for sid, pin in (('TM2315', PIN_2315), ('TM2318', PIN_2318)):
        assert man['sources'][sid]['checked'] is True and man['sources'][sid]['sha256_found'] == pin


# ==========================================================================
# RA-J4  refusals (exit 2)
# ==========================================================================
def _refused(tmp_path, edit, needle=None):
    cfg = _write_cfg(tmp_path, edit)
    out = _out(tmp_path, 'refused')
    proc = _run(out, config=cfg)
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert proc.stderr.startswith('error: '), proc.stderr      # a refusal, not a traceback
    assert not (out / 'manifest.json').exists() and not (out / 'readings.json').exists()
    if needle:
        assert needle in proc.stderr


def test_j4_unknown_keys(tmp_path):
    _refused(tmp_path, lambda c: c.update(extra=1), 'unknown keys')
    _refused(tmp_path, lambda c: c['sources']['TM2315'].update(extra=1), 'unknown keys')
    _refused(tmp_path, lambda c: c['tables']['tm2318_table1'].update(extra=1), 'unknown keys')
    _refused(tmp_path, lambda c: c['items'][0].update(extra=1), 'unknown keys')
    _refused(tmp_path, lambda c: c['sources'].update(TM9999={}), 'unknown keys')
    _refused(tmp_path, lambda c: c['tables'].update(tm2318_table6=copy.deepcopy(
        c['tables']['tm2318_table1'])), 'unknown keys')


def test_j4_missing_keys(tmp_path):
    _refused(tmp_path, lambda c: c.pop('items'), 'missing keys')
    _refused(tmp_path, lambda c: c.pop('sources'), 'missing keys')
    _refused(tmp_path, lambda c: c['sources']['TM2318'].pop('sha256'), 'missing keys')
    _refused(tmp_path, lambda c: c['tables']['tm2318_table4'].pop('rows'), 'missing keys')
    _refused(tmp_path, lambda c: c['tables'].pop('tm2318_table5'), 'missing keys')
    _refused(tmp_path, lambda c: c['items'][3].pop('qualifier'), 'missing keys')
    _refused(tmp_path, lambda c: c['items'][3].pop('printed'), 'missing keys')
    _refused(tmp_path, lambda c: c['items'].pop(5), 'missing item ids')
    _refused(tmp_path, lambda c: c['items'].append(copy.deepcopy(c['items'][0])), 'duplicate')


def test_j4_every_item_id_is_required(tmp_path, impl_cfg):
    for i in range(len(impl_cfg['items'])):
        _refused(tmp_path, lambda c, i=i: c['items'].pop(i), 'missing item ids')


def test_j4_non_decimal_string(tmp_path):
    def table_cell(c):
        c['tables']['tm2318_table1']['rows'][0][1] = '0.0O121'
    _refused(tmp_path, table_cell, 'not a printed decimal string')

    def table5_cell(c):
        c['tables']['tm2318_table5']['rows'][0][1] = '0.O45'
    _refused(tmp_path, table5_cell, 'not a printed decimal string')

    def item_value(c):
        for it in c['items']:
            if it['id'] == 'tm2318_p33_g_analog':
                it['printed'] = '0.0O128'
                it['value'] = ['0.0O128']
    _refused(tmp_path, item_value, 'not a printed decimal string')

    def comma(c):
        for it in c['items']:
            if it['id'] == 'tm2318_p33_ppsd_used':
                it['printed'] = '5,0 x 10^-3'
                it['value'] = ['5,0 x 10^-3']
    _refused(tmp_path, comma, 'not a printed decimal string')

    def number(c):
        c['tables']['tm2318_table4']['rows'][0][1] = 0.00176      # a float, not a string
    _refused(tmp_path, number, 'string')


def test_j4_value_not_in_printed_and_qualifier_rules(tmp_path):
    def f(c):
        for it in c['items']:
            if it['id'] == 'tm2318_p31_ppsd_calculated':
                it['value'] = ['0.0046']
    _refused(tmp_path, f, 'does not occur')

    def q(c):       # a reading takes this value as an interval: it must not be qualified
        for it in c['items']:
            if it['id'] == 'tm2318_p33_g_analog':
                it['qualifier'] = 'about'
    _refused(tmp_path, q, 'must not be qualified')

    def q2(c):      # a point value must carry its qualifier
        for it in c['items']:
            if it['id'] == 'tm2318_p22_rise':
                it['qualifier'] = None
    _refused(tmp_path, q2, 'qualified')


def test_j4_wrong_format_and_values_seen(tmp_path):
    _refused(tmp_path, lambda c: c.update(format='msrnoise-msre-void-printed/2'), 'format')
    _refused(tmp_path, lambda c: c.update(msrnoise_values_seen=True), 'msrnoise_values_seen')


def test_j4_table_shape(tmp_path):
    _refused(tmp_path, lambda c: c['tables']['tm2318_table4'].update(page=41), 'page')
    _refused(tmp_path, lambda c: c['tables']['tm2318_table1']['rows'][2].pop(), 'strings are required')
    _refused(tmp_path, lambda c: c['tables']['tm2318_table1']['rows'].append(
        copy.deepcopy(c['tables']['tm2318_table1']['rows'][0])), 'duplicate frequency')
    # a Table 5 entry with no |G| row to divide (0.150 absent from Table 2) is refused
    def extra(c):
        c['tables']['tm2318_table5']['rows'][0][5] = '0.046'
        c['tables']['tm2318_table2']['rows'].pop(0)
    _refused(tmp_path, extra)


def test_j4_pdf_sha256_differs(tmp_path):
    src = tmp_path / 'pdfs'
    src.mkdir()
    (src / 'ORNL-TM-2315.pdf').write_bytes(b'not the report')
    (src / 'ORNL-TM-2318.pdf').write_bytes(b'not the report either')
    out = _out(tmp_path, 'badpdf')
    proc = _run(out, sources=src)
    assert proc.returncode == 2 and proc.stderr.startswith('error: ') and 'sha256 mismatch' in proc.stderr
    assert not out.exists()


def test_j4_pdf_missing_and_one_wrong(tmp_path):
    src = tmp_path / 'pdfs2'
    src.mkdir()
    out = _out(tmp_path, 'nopdf')
    proc = _run(out, sources=src)
    assert proc.returncode == 2 and proc.stderr.startswith('error: ') and 'missing' in proc.stderr
    assert not (out / 'manifest.json').exists()


def test_j4_one_pdf_right_other_wrong(tmp_path):
    if not readable_file(PDF_DIR / 'ORNL-TM-2315.pdf'):
        pytest.skip('private PDFs absent')
    src = tmp_path / 'pdfs3'
    src.mkdir()
    (src / 'ORNL-TM-2315.pdf').symlink_to(PDF_DIR / 'ORNL-TM-2315.pdf')
    (src / 'ORNL-TM-2318.pdf').write_bytes(b'x')
    out = _out(tmp_path, 'onewrong')
    proc = _run(out, sources=src)
    assert proc.returncode == 2 and proc.stderr.startswith('error: ') and 'TM2318' in proc.stderr
    assert not (out / 'manifest.json').exists()


def test_j4_existing_output_dir(tmp_path):
    out = _out(tmp_path, 'exists')
    out.mkdir(parents=True)
    (out / 'keep.txt').write_text('x')
    proc = _run(out)
    assert proc.returncode == 2 and proc.stderr.startswith('error: ') and 'exists' in proc.stderr
    assert sorted(p.name for p in out.iterdir()) == ['keep.txt']


def test_j4_missing_config_and_usage(tmp_path):
    out = _out(tmp_path, 'nocfg')
    proc = _run(out, config=tmp_path / 'absent.yaml')
    assert proc.returncode == 2
    proc2 = subprocess.run([sys.executable, str(SCRIPT), 'arithmetic'], env=_clean_env(),
                           capture_output=True, text=True, check=False, cwd=str(ROOT))
    assert proc2.returncode == 2      # --output-dir is required (argparse exits 2)


def test_j2_decisions_pinned_for_the_shipped_transcription(record):
    """Per-configuration decisions, far from any interval edge (the nearest miss is 3.7e-4 in
    void %, the printed unit being 1e-3): one of the 26 Table 5 entries differs, analog Model A."""
    r = record['readings']
    h = r['headline']
    assert h['words'] == 'follows except 1 of the 8 entries at 0.025 cps (largest d = +3.4 %)'
    assert h['different'] == 1 and h['largest']['scheme'] == 'analog' and h['largest']['model'] == 'A'
    assert abs(h['largest']['d'] - 0.03441778380399721) < 1e-12
    assert r['A1']['n_consistent'] == 25
    diff = [(e['scheme'], e['model'], e['frequency_cps']) for e in r['A1']['entries']
            if e['word'] != 'consistent within rounding']
    assert diff == [('analog', 'A', '0.025')]
    assert r['A2']['half']['word'] == 'consistent within rounding'
    assert r['A2']['modulus']['word'] == 'consistent within rounding'
    assert r['A5']['A']['primary_pooled']['word'] == 'different'
    assert r['A5']['B']['primary_pooled']['word'] == 'consistent within rounding'
    for m in 'AB':
        assert r['A4'][m]['mean_of_printed']['word'] == 'consistent within rounding'
    assert r['A6']['rounding_only']['word'] == 'consistent within rounding'
    assert r['A6']['with_pm_carried']['word'] == 'consistent within rounding'
    assert r['A7']['alpha_ratio']['word'] == 'consistent within rounding'


def test_j3_shipped_record_matches_a_fresh_run(record):
    if not readable_file(SHIPPED_RECORD / 'readings.json'):
        pytest.skip('00runs record absent')
    """Needs the gitignored 00runs record of the implementer (readings are deterministic)."""
    assert (SHIPPED_RECORD / 'readings.json').read_bytes() == (
        record['out'] / 'readings.json').read_bytes()
    man = json.loads((SHIPPED_RECORD / 'manifest.json').read_text())
    assert man['msrnoise_model_values_seen'] is False
    assert man['config']['sha256'] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()


def test_j2_headline_largest_d_is_over_the_different_entries_only(tmp_path, fx):
    """Printed analog Model A "0.0457" stays different (d = +1.9 %) while Model B at FOURCO has
    |d| = 2.0 % and is consistent: the largest d is taken over the different entries only."""
    cfg = _write_cfg(tmp_path, lambda c: c['tables']['tm2318_table5']['rows'][0].__setitem__(1, '0.0457'))
    out = _out(tmp_path)
    assert _run(out, config=cfg).returncode == 0
    h = json.loads((out / 'readings.json').read_text())['readings']['headline']
    f, gexp, t4, t5, vfs = _tx(fx)
    ref = div(mul(iv(gexp['analog']['0.025']), iv(vfs)), iv(t4['A']['0.025']))
    d = (mid(ref) - Fraction('0.0457')) / Fraction('0.0457')
    assert not touches(ref, iv('0.0457'))
    assert h['different'] == 1 and (h['largest']['scheme'], h['largest']['model']) == ('analog', 'A')
    assert h['words'] == f'follows except 1 of the 8 entries at 0.025 cps (largest d = {100 * float(d):+.1f} %)'
    assert h['words'].endswith('(largest d = +1.9 %)')


def test_j2_headline_all_consistent_wording(tmp_path):
    """Printed analog Model A "0.046" meets the recomputed interval: all 8 consistent."""
    cfg = _write_cfg(tmp_path, lambda c: c['tables']['tm2318_table5']['rows'][0].__setitem__(1, '0.046'))
    out = _out(tmp_path)
    assert _run(out, config=cfg).returncode == 0
    rec = json.loads((out / 'readings.json').read_text())['readings']['headline']
    assert rec['words'] == 'the printed void bracket follows from the printed inputs'
    assert rec['different'] == 0 and rec['largest'] is None and rec['different_entries'] == []


def test_j4_table5_must_hold_26_entries(tmp_path):
    """A dash replaced by a value that has a |G| row (CABS at 0.100) makes 27 entries: refused."""
    _refused(tmp_path, lambda c: c['tables']['tm2318_table5']['rows'][3].__setitem__(7, '0.050'),
             '26 entries')
