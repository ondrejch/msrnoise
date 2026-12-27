"""Tests of scripts/msre_void_numbers.py, and of its list of numbers configs/void/paper_numbers.json.

Two references are independent of the script:

* the printed numbers of the paper, for everything that needs no input: every one of these entries must agree;
* invented inputs, for the rest. This file makes a response of the slab, statistics of synthetic records, two
  statepoint results, and nine figures in the form of release 0.4.1, and calculates from them, with the definitions of
  the list, every number that the script takes from such inputs. No figure, record, or model result of the paper is
  needed, and none of the values resembles one.

The verdict on each number is derived a second time from its rule, with fractions. Changed entries, changed files,
incomplete inputs, and the three exit codes have tests of their own. The last test runs the commands that the manual
prints for these calculations, on a coarse mesh.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy import integrate, special, stats

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_numbers.py'
CONFIG = ROOT / 'configs' / 'void'
SECOND = ROOT / 'tests' / 'fixtures' / 'msre_void_printed_independent.yaml'
INPUT_FILES = ('msre_slab.yaml', 'msre_printed.yaml', 'msre_loop_pressures.yaml', 'paper_numbers.json')

CELLS = 64                                # of the invented model; the model itself is tested in another module
REPLICATES = 256
PSIA = {'19.696': 19.696, '21.696': 7 + 14.696, '24.177': 7 + 14.696 + 64 / 24 * 134 / 144, '37.9': 37.9,
        '57.140': 35 + 14.696 + 8 * 134 / 144}
KAPPA = {'V0_0': 4.34e-6, 'V0_0.1': 1.17e-6}
RETURNS = {'rT0': 0.0, 'rT0.5': 0.5, 'rT1': 1.0}
ESTIMATORS = ('E1', 'E2', 'E3')
STUDIES = {'snr10': 10.0, 'snr1': 1.0}
OURS = math.log(1.023106 / 1.009985) / math.log(65.25 / 61.884)        # void coefficient of two OpenMC runs
F1 = 0.025
BIN = 15 / 128


# ---------------------------------------------------------------------------
# The script, and its list
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def script():
    """The script as a module. It may import the model script, which sets thread variables; both are taken back."""
    names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
    environment, path = {name: os.environ.get(name) for name in names}, list(sys.path)
    spec = importlib.util.spec_from_file_location('msre_void_numbers_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.path[:] = path
    sys.modules.pop(spec.name)
    sys.modules.pop('msre_void_model', None)
    sys.modules.pop('msre_void_numbers', None)
    for name, value in environment.items():
        os.environ.pop(name, None) if value is None else os.environ.update({name: value})


@pytest.fixture(scope='module')
def paper():
    return json.loads((CONFIG / 'paper_numbers.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def entries(paper):
    return {entry['id']: entry for entry in paper['numbers']}


def fraction(text):
    a, _, b = text.replace(' x 10^', 'e').partition('/')
    return Fraction(Decimal(a)) / (Fraction(Decimal(b)) if b else 1)


def agrees(entry, value, more=0.0):
    """The verdict of the rules as the list describes them."""
    if not math.isfinite(value):
        return False
    x, printed = Fraction(value), fraction(entry['printed'])
    if entry['rule'] in ('exact', 'setting'):
        return abs(x - printed) <= Fraction(1, 10 ** 9) * (abs(printed) or 1)
    if entry['rule'] == 'within':
        return abs(x - printed) <= fraction(entry['tolerance']) * abs(printed)
    half = fraction(entry['rounding_step']) * Fraction(1000001, 2000000) + Fraction(more)
    return bool({'rounds': abs(x - printed) <= half, 'at_most': x <= printed + half,
                 'at_least': x >= printed - half}[entry['rule']])


def test_the_list_is_well_formed(paper, script):
    numbers = paper['numbers']
    figures = yaml.safe_load((CONFIG / 'msre_slab.yaml').read_text(encoding='utf-8'))['figures']
    known = {'model', 'records', 'coefficient'} | {f'readings: {name}' for name in figures}
    assert paper['format'] == 'msre-void-paper-numbers/1'
    assert max(Counter(e['id'] for e in numbers).values()) == 1
    # a step wider than the last printed digit: "about 500 m/s", "about 200 m/s", and one entry of section 6.8
    wider = {'sound.low': '100', 'sound.high': '100', 'correction.B.before': '0.0001'}
    for entry in numbers:
        name = entry['id']
        assert entry['class'] in paper['classes'] and entry['rule'] in paper['rules'], name
        assert set(entry['needs']) <= known and entry['place'] and entry['definition'], name
        assert (entry['class'] == 'not rerun') == (entry['rule'] == 'none') == bool(entry.get('reason')), name
        assert (entry['rule'] == 'within') == ('tolerance' in entry), name
        assert (entry['rule'] in ('rounds', 'at_most', 'at_least')) == bool(entry['rounding_step']), name
        assert (entry['class'] in ('model', 'extrema')) <= ('model' in entry['needs']), name
        assert (entry['class'] == 'records') <= ('records' in entry['needs']), name
        if entry['rule'] == 'rounds' and '/' not in entry['printed']:
            digit = Fraction(Decimal(1).scaleb(Decimal(entry['printed']).as_tuple().exponent))
            assert fraction(entry['rounding_step']) in (digit, fraction(wider.get(name, '0'))), name


# ---------------------------------------------------------------------------
# Rules of the comparison
# ---------------------------------------------------------------------------
def rule(name, printed, **values):
    return dict(rule=name, printed=printed, **values)


@pytest.mark.parametrize('entry, inside, outside', [
    (rule('rounds', '887', rounding_step='1'), (886.5, 887.0, 887.5), (886.47, 886.4999, 887.5001, 877.0, -887.0)),
    (rule('rounds', '0.0160', rounding_step='0.0001'), (0.01595, 0.01605), (0.0159499, 0.0160501, 0.0165)),
    (rule('rounds', '4.34e-6', rounding_step='1e-8'), (4.335e-6, 4.345e-6), (4.3349e-6, 4.3451e-6, 4.34e-4)),
    (rule('rounds', '-3.03', rounding_step='0.01'), (-3.035, -3.025), (-3.0351, -3.0249, 3.03)),
    (rule('rounds', '500', rounding_step='100'), (450.0, 550.0), (449.9, 550.1)),
    (rule('at_most', '6', rounding_step='1'), (6.5, 5.0, -7.0), (6.5001, 7.0, 60.0)),
    (rule('at_least', '20', rounding_step='1'), (19.5, 25.0), (19.4999, 2.0, -20.0)),
    (rule('within', '1449', tolerance='0.01'), (1434.52, 1463.48), (1434.5, 1463.5, 1449 * 1.02)),
    (rule('within', '0.0126', tolerance='0.03'), (0.0122221, 0.0129779), (0.0122219, 0.0129781)),
    (rule('exact', '25'), (25, Fraction(25)), (24, 26, 25.0000001)),
    (rule('exact', '0'), (0, 1e-10), (1, 1e-8, -1e-8)),
    (rule('exact', '8/3'), (8 / 3, Fraction(8, 3)), (2.6667, 2.67)),
    (rule('setting', '0.934'), (0.934, 0.934 * (1 + 5e-10)), (0.9340001, 0.93, 0.066)),
    (rule('setting', '4096'), (4096, 4096.0), (4095, 2048)),
])
def test_each_rule_at_its_edge(script, entry, inside, outside):
    for value in inside:
        assert script.allowed(entry, value) and agrees(entry, value), value
    for value in (*outside, math.nan, math.inf, -math.inf):
        assert not script.allowed(entry, value) and not agrees(entry, value), value


def test_every_entry_refuses_a_value_beyond_its_limit(script, entries):
    """The printed value passes, and one further off than the rule permits does not."""
    for name, entry in entries.items():
        if entry['rule'] == 'none':
            continue
        printed = fraction(entry['printed'])
        if entry['rounding_step']:
            limit = fraction(entry['rounding_step']) / 2
        elif entry['rule'] == 'within':
            limit = Fraction(entry['tolerance']) * abs(printed)
        else:
            limit = (abs(printed) or 1) * Fraction(1, 10 ** 9)
        above, below = (script.allowed(entry, printed + sign * limit * Fraction(101, 100)) for sign in (1, -1))
        assert script.allowed(entry, printed), name
        assert all(script.allowed(entry, printed + sign * limit * Fraction(99, 100)) for sign in (1, -1)), name
        assert (above, below) == (entry['rule'] == 'at_least', entry['rule'] == 'at_most'), name


def test_printed_numbers_and_ratios(script):
    """A ratio has two parts; a half-written one is refused and not read as its first part."""
    for text, value in (('15/128', Fraction(15, 128)), ('5', 5), ('0.0650', Fraction(13, 200)),
                        ('4.34 x 10^-6', Fraction(434, 10 ** 8))):
        assert script.number(text) == value
    for text in ('5/', '/5', '/', '1/2/3', '', 'x'):
        with pytest.raises(script.InputError, match='not a printed decimal number'):
            script.number(text)


def test_the_statistical_allowance_is_added_to_half_a_digit(script):
    entry = rule('rounds', '0.50', rounding_step='0.01')
    for value, good in ((0.5249, True), (0.5251, False), (0.4751, True), (0.4749, False)):
        assert script.allowed(entry, value, 0.02) is good
    assert not script.allowed(rule('exact', '5'), 5.01, 0.02) and not script.allowed(rule('setting', '5'), 5.01, 0.02)


# ---------------------------------------------------------------------------
# Without any input
# ---------------------------------------------------------------------------
def start(*words):
    """The script as a reader starts it."""
    environment = os.environ | dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, words)], env=environment, capture_output=True,
                          text=True, timeout=120)


def read_table(directory):
    data = json.loads((directory / 'table.json').read_text(encoding='utf-8'))
    return data, {row['id']: row for row in data['numbers']}


def read_figure(directory, k):
    with open(directory / f'figure-{k}.csv', newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope='module')
def plain(tmp_path_factory):
    out = tmp_path_factory.mktemp('plain') / 'new' / 'out'
    done = start('--out', out)
    return SimpleNamespace(out=out, done=done, **dict(zip(('data', 'rows'), read_table(out))))


def test_without_input_all_printed_arithmetic_agrees(plain, entries):
    """What needs no input agrees with the paper; everything else is listed with the input that it needs."""
    assert plain.done.returncode == 0, plain.done.stderr
    assert list(plain.rows) == list(entries)
    option = {'model': '--model', 'records': '--records', 'coefficient': '--coefficient'}
    for name, entry in entries.items():
        row = plain.rows[name]
        assert all(row[key] == entry.get(key) for key in ('place', 'printed', 'unit', 'class', 'rule', 'definition'))
        if entry['class'] == 'not rerun':
            assert (row['result'], row['remark'], row['computed']) == ('not rerun', entry['reason'], None), name
        elif entry['needs']:
            assert row['result'] == 'input missing' and row['computed'] is None, name
            assert all(option.get(need, need.replace('readings: ', '')) in row['remark'] for need in entry['needs'])
        else:
            values = row['computed'] if isinstance(row['computed'], list) else [row['computed']]
            assert row['result'] == 'agrees' and all(agrees(entry, value) for value in values), name
    counts = Counter(row['result'] for row in plain.rows.values())
    assert plain.data['counts'] == {'disagrees': 0, 'not judged': 0} | counts
    assert counts['agrees'] == sum(not e['needs'] and e['class'] != 'not rerun' for e in entries.values())
    # 75 numbers are only transcribed; six more are, too, but count as settings, and no number counts twice
    assert '(211 calculated, 75 transcribed, 122 settings)' in plain.done.stdout and counts['agrees'] == 211 + 75 + 122
    assert sum(entry['rule'] == 'setting' for entry in entries.values()) == 122
    text = (plain.out / 'table.txt').read_text(encoding='utf-8')
    assert all(name in text for name in entries) and 'Disagreements' not in text


def second_transcription():
    data = yaml.safe_load(SECOND.read_text(encoding='utf-8'))
    measured = {'analog': {1: '0.00128'}}
    for scheme, table in (('cpsd', 'table1_danalog'), ('fourco', 'table2_fourco'), ('cabs', 'table3_cabs')):
        measured[scheme] = dict(enumerate(data[table]['G'], 1))
    calculated = {m: dict(enumerate(data['table4_calc'][m], 1)) for m in 'AB'}
    names = dict(analog='analog', cpsd='danalog', fourco='fourco', cabs='cabs')
    voids = {(m, scheme, n): text for m in 'AB' for scheme, name in names.items()
             for n, text in enumerate(data['table5_vact'][f'{name}_{m}'], 1) if text != '-'}
    return data, measured, calculated, voids


def test_two_transcriptions_are_equal():
    data, measured, calculated, voids = second_transcription()
    first = yaml.safe_load((CONFIG / 'msre_printed.yaml').read_text(encoding='utf-8'))
    tables = {name: [dict(zip(t['columns'], row)) for row in t['rows']] for name, t in first['tables'].items()}
    for table, scheme in (('tm2318_table1', 'cpsd'), ('tm2318_table2', 'fourco'), ('tm2318_table3', 'cabs')):
        assert [row['G'] for row in tables[table]] == list(measured[scheme].values())
        assert [row['frequency_cps'] for row in tables[table]] == data['freq'][:len(tables[table])]
    for table, name in (('tm2318_table1', 'table1_danalog'), ('tm2318_table3', 'table3_cabs')):
        assert [row['coherence'] for row in tables[table]] == data[name]['coh']
    for m in 'AB':
        assert [row[f'model_{m}'] for row in tables['tm2318_table4']] == list(calculated[m].values())
    names = dict(analog='analog', cpsd='d_analog_cpsd', fourco='fourco', cabs='cabs')
    found = {(m, scheme, n): row[f'{name}_{m}'] for m in 'AB' for scheme, name in names.items()
             for n, row in enumerate(tables['tm2318_table5'], 1) if row[f'{name}_{m}'] != '\u2014'}
    assert found == voids and len(voids) == 26

    def digits(text):
        return re.findall(r'\d[\d,.]*(?: x 10\^-?\d+)?', text)
    pages = {}
    for report, page, text in data['text']:
        for p in page if isinstance(page, list) else [page]:
            pages.setdefault((f'TM{report}', p), []).extend(digits(text))
    for item in first['items']:
        on_page = [n.rstrip('.,') for n in pages.get((item['source'], item['page']), [])]
        if not on_page:                                               # Fig. 9: the labels of its axis have a key there
            axis, = (labels for key, labels in data.items() if key.startswith('fig9_knet_axis'))
            on_page = [label.lstrip('-') for label in axis]
        assert all(set(digits(value)) <= set(on_page) for value in item['value']), item['id']


def rounding(text):
    """The numbers that round to a printed one."""
    x = Decimal(text)
    half = Fraction(Decimal(1).scaleb(x.as_tuple().exponent)) / 2
    return Fraction(x) - half, Fraction(x) + half


def test_figure_1_is_the_arithmetic_of_the_reports(plain):
    """V = 0.064 vol% x measured/calculated modulus, with all inputs anywhere within their rounding."""
    _, measured, calculated, voids = second_transcription()
    rows = {(r['model'], r['scheme'], int(r['harmonic'])): r for r in read_figure(plain.out, 1)}
    assert set(rows) == set(voids)
    disagreeing = set()
    for (m, scheme, n), printed in voids.items():
        (a, b), (c, d), (e, f) = map(rounding, (measured[scheme][n], '0.064', calculated[m][n]))
        low, high = a * c / f, b * d / e
        first, last = rounding(printed)
        row = rows[m, scheme, n]
        for key, value in (('recomputed_low', low), ('recomputed_high', high), ('printed_low', first),
                           ('printed_high', last)):
            assert float(row[key]) == pytest.approx(float(value / Fraction(printed)), rel=1e-9)
        good = low <= last and first <= high
        assert row['consistent'] == ('yes' if good else 'no')
        disagreeing |= set() if good else {(m, scheme, n)}
    assert disagreeing == {('A', 'analog', 1)}
    # one entry with whole numbers: 0.00128 x 0.064/0.00343 = 8192/343 x 10^-3
    row = rows['B', 'analog', 1]
    assert 0.024 * float(row['recomputed_low']) < 8.192 / 343 < 0.024 * float(row['recomputed_high'])


def test_figures_2_to_4_without_a_model(plain):
    _, measured, calculated, _ = second_transcription()
    found = {(row['curve'], int(row['harmonic'])): float(row['modulus_over_fundamental'])
             for row in read_figure(plain.out, 2)}
    curves = {f'report, Model {m}': calculated[m] for m in 'AB'}
    curves |= {f'measured, {scheme}': g for scheme, g in measured.items() if scheme != 'analog'}
    assert found == {(name, n): pytest.approx(float(Fraction(g) / Fraction(row[1])), rel=1e-9)
                     for name, row in curves.items() for n, g in row.items()}
    assert sorted(p.name for p in plain.out.iterdir()) == ['figure-1.csv', 'figure-2.csv', 'table.json', 'table.txt']


def test_band_weights(script):
    """Bins 4 to 17 of 15/128 Hz cover 0.5 to 2 Hz; the first and the last only in part."""
    weights = script.band_weights()
    assert sorted(weights) == list(range(4, 18))
    assert weights[4] == pytest.approx(7 / 30) and weights[17] == pytest.approx(17 / 30)
    assert all(weights[k] == 1.0 for k in range(5, 17))
    moved = script.band_weights(Fraction(1, 2))                    # bins from 15/32 to 135/64 Hz
    assert moved[4] == pytest.approx(22 / 30) and moved[17] == pytest.approx(2 / 30)
    assert sum(moved.values()) == pytest.approx(1.5 / BIN)


# ---------------------------------------------------------------------------
# Closed form of the bias
# ---------------------------------------------------------------------------
def rice(s):
    """Mean of |1 + n|, n complex normal with the mean square 1/s, by an integral over the Rice distribution."""
    width = 1.0 / math.sqrt(2.0 * s)

    def weighted(r):
        return r * 2 * s * r * math.exp(-s * (r - 1) ** 2) * special.i0e(2 * s * r)
    return integrate.quad(weighted, max(0.0, 1 - 14 * width), 1 + 14 * width, epsabs=0, epsrel=1e-11, limit=300)[0]


def rice_less_noise(s):
    """Mean of (|1 + n|^2 - |m|^2)^(1/2) where it is real, n and m alike: a double integral over r and the root t,
    with |m|^2 = r^2 - t^2, |m|^2 being exponential with the mean 1/s."""
    x, w = np.polynomial.legendre.leggauss(400)
    top = 1 + 14 / math.sqrt(2 * s)
    bottom = max(0.0, 1 - 14 / math.sqrt(2 * s))
    r = (bottom + (x + 1) / 2 * (top - bottom))[:, None]
    lowest = np.sqrt(np.maximum(r * r - 45.0 / s, 0.0))              # |m|^2 above 45/s has no weight
    t = lowest + (x + 1) / 2 * (r - lowest)
    density = w[:, None] * r * np.exp(-s * (r - 1) ** 2) * special.i0e(2 * s * r)
    both = density * w * (r - lowest) * t * np.exp(-s * (r * r - t * t))
    return float((both * t).sum() / both.sum())


# Half-overlapping Hann windows of 2048 samples add up to 1, but for the first and the last 1024 samples of 32768.
WELCH = 32768 * (30720 + 768) / (31 * 1024) ** 2


def bias(snr, ratio):
    """s and the relative bias of the three estimators; ratio is |G(f_n)|/(n |G(f_1)|)."""
    s = 64.0 * snr * ratio ** 2                                      # 0.0125 Hz times 5120 s
    return dict(s=s, E1=rice_less_noise(s) - 1, E2=rice(s / WELCH) - 1, E3=rice(s) - 1)


@pytest.mark.parametrize('s', [0.7, 2.0, 9.0, 64.0, 640.0])
def test_closed_forms_against_integrals(script, s):
    assert script.rice_mean(s) == pytest.approx(rice(s), rel=1e-9)
    assert script.difference_mean(s) == pytest.approx(rice_less_noise(s), rel=1e-7)


def test_welch_factor(script):
    assert script.welch_factor(32768, 2048) == pytest.approx(WELCH, rel=1e-12)
    assert WELCH == pytest.approx(1.024, abs=5e-4)
    assert script.welch_factor(2048, 2048) == pytest.approx(1.5, rel=1e-12)          # one Hann window


# ---------------------------------------------------------------------------
# Invented inputs
# ---------------------------------------------------------------------------
def response(f, residence='baseline', power=5.0, r_T=0.5, source='absorption', coefficients='kerlin'):
    """An invented |K(f)|, with a maximum, a minimum, and a maximum below 0.2 Hz."""
    size = 700.0 + 260.0 * r_T - (180.0 if residence == 'calibrated' else 0.0) - 37.0 * (power == 8.0)
    size *= (1.0 + 2.0e-3 * (coefficients == 'steffy')) * (1.0 + 3.0e-4 * (source == 'fission'))
    period = 0.05 + 0.002 * r_T
    return size * (1.0 + (0.3 + 0.2 * r_T) * np.sin(2 * math.pi * np.asarray(f) / period) * np.exp(-30.0 * f)
                   ) / (1.0 + 0.9 * np.asarray(f)) + 40.0 * (power == 8.0) * np.exp(-np.asarray(f) / 0.03)


# Figures: {name: {curve: (panel, kind of points, name of the points, ux, uy, [(x, y, flagged), ...])}}
GAINS_LATER = [(w, 500.0 + 40.0 * math.sin(3.1 * w) + 7.0 * (k % 3), k % 5 == 4)
               for k, w in enumerate(np.round(np.geomspace(0.13, 0.85, 34), 4).tolist())]
FIGURES = {
    'tm2315_fig04': {
        'void_0.30': ('main', 'point_sets', 'vf030', 0.018, 0.02, [
            (0.12, 30.0, False), (0.205, 21.0, False), (0.4, 22.0, True), (0.7, 26.0, False), (0.98, 24.0, False),
            (1.015, 28.0, False), (1.05, 90.0, False)]),
        'void_0.095': ('main', 'point_sets', 'vf0095', 0.02, 0.02, [
            (0.12, 1.0, False), (0.2, 2.0, False), (0.41, 2.1, False), (0.6, 0.1, False), (1.0, 2.3, False),
            (1.05, 2.0, False)])},
    'tm2315_fig07': {'pressure_9_psig': ('main', 'point_sets', 'p9psig', 1.0, 0.02, [
        (1181.0, 8.1e-5, False), (1190.0, 5.0e-5, False), (1210.0, 1.0e-5, False), (1224.0, 1.7e-6, False)])},
    'tm2315_fig08': {
        'maximum_void': ('main', 'histograms', 'max_void', 0.0, 0.02,
                         [(k, 1.0e-7 * (1 + 0.1 * k + 0.02 * k * k), k == 6) for k in range(2, 21)]),
        'minimum_void': ('main', 'histograms', 'min_void', 0.0, 0.02,
                         [(k, 9.0e-9 / (1 + 0.3 * k) * (1 + 0.1 * (k % 3)), k == 5) for k in range(1, 19)])},
    'tm2315_fig10': {
        'points_V0_0': ('main', 'point_sets', 'v0_0', 2.5e-4, 1.4e-3, [
            (0.0011, 0.036, False), (0.0045, 0.069, False), (0.011, 0.120, False), (0.021, 0.139, True),
            (0.035, 0.196, False), (0.047, 0.208, False)]),
        'points_V0_0.1': ('main', 'point_sets', 'v0_0p1', 2.5e-4, 1.4e-3, [
            (0.0013, 0.160, False), (0.006, 0.195, False), (0.012, 0.225, False), (0.023, 0.260, False),
            (0.036, 0.330, False), (0.044, 0.358, False)]),
        # one constant of the second set lies 1.6 standard errors from the printed one, the other five at least 7;
        # the drawn points lie, from the printed constants: at the value, 1.9 uncertainties above, 2.5 below, 0.5 above
        'drawn_V0_0': ('main', 'curves', 'v0_0', 2.5e-4, 1.4e-3, [
            (0.01, math.sqrt(3.7e-8 / 4.34e-6), False), (0.02, math.sqrt(7.4e-8 / 4.34e-6) + 1.9 * 1.4e-3, False)]),
        'drawn_V0_0.1': ('main', 'curves', 'v0_0p1', 2.5e-4, 1.4e-3, [
            (0.01, math.sqrt(3.7e-8 / 1.17e-6) - 2.5 * 1.4e-3, False),
            (0.02, math.sqrt(7.4e-8 / 1.17e-6) + 0.7e-3, False)])},
    'tm2318_fig03a': {
        'calculated': ('modulus', 'curves', 'calculated', 0.01, 0.015, [
            (0.0015, 2100.0, False), (0.006, 1000.0, False), (0.008, 930.0, False), (0.02, 610.0, False),
            (0.025, 640.0, False), (0.06, 350.0, False), (0.09, 300.0, True), (0.11, 310.0, False),
            (0.2, 240.0, False)]),
        'measured': ('modulus', 'point_sets', 'experimental', 0.01, 0.015, [
            (0.002, 700.0, False), (0.0065, 903.0, False), (0.01, 600.0, False), (0.022, 520.0, False),
            (0.0245, 90.0, True), (0.03, 470.0, False), (0.05, 390.0, False), (0.08, 305.0, False),
            (0.12, float(response(0.12)) * 1.05, False), (0.16, 280.0, False)])},
    'tm2318_fig09': {'without_test': ('main', 'point_sets', 'b_without', 0.01, 0.02, [
        (0.45, 9.0e-9, False), (0.5, 2.0e-9, False), (0.9, 1.5e-9, False), (2.0, 1.9e-9, False),
        (2.1, 7.0e-9, False)])},
    'tm2318_fig11': {},
    'kerlin1971_fig13': {
        'calculated': ('gain', 'curves', 'theory', 0.01, 0.015, [
            (0.02, 800.0, False), (0.3, 640.0, False), (0.45, 610.0, False), (0.5, 600.0, True), (0.6, 590.0, False),
            (0.9, 420.0, False)]),
        'measured': ('gain', 'point_sets', 'cabs', 0.01, 0.015, [
            (0.015, 100.0, False), (0.02, 610.0, False), (0.06, 640.0, False), (0.1, 700.0, False),
            (0.12, 50.0, True), (0.15, 300.0, False), (0.4, 100.0, False), (0.42, 480.0, False), (0.48, 440.0, False),
            (0.7, 470.0, False), (0.8, 430.0, True), (0.85, 410.0, False)])},
    'kerlin1971_fig14': {'measured': ('gain', 'point_sets', 'fourco_cabs_cpsd', 0.01, 0.015, GAINS_LATER)},
}
GAIN_AXES = ('kerlin1971_fig13', 'kerlin1971_fig14')


def points(figure, curve, clear=False):
    return [(x, y) for x, y, flagged in FIGURES[figure][curve][5] if not (clear and flagged)]


def write_release(root, slab_text, order=1):
    """The figures as files of release 0.4.1, and the slab file with their digests. Every figure has an empty panel
    too, the first one, or with order = -1 the last one, as in the release, where the model script takes the first."""
    slab = yaml.safe_load(slab_text)
    for name, curves in FIGURES.items():
        panels = {'other': dict(id='other', curves=[], point_sets=[], histograms=[])}
        for panel, kind, key, ux, uy, rows in curves.values():
            data = dict(id=key, reading=dict(uncertainty=dict(x=ux, y=uy)))
            if kind == 'histograms':
                data['bins'] = [dict(k=k, y_value=y, ambiguous=a) for k, y, a in rows] + [dict(k=33, ambiguous=False)]
            else:
                a, b = ('omega', 'gain') if name in GAIN_AXES else ('x_value', 'y_value')
                rows = [{a: x, b: y, 'ambiguous': f} for x, y, f in rows] + [{'node': 1.0, 'missing': True}]
                target = data if kind == 'point_sets' else data['reading']
                target['points' if kind == 'point_sets' else 'nodes'] = rows[::-1]
            panels.setdefault(panel, dict(id=panel, curves=[], point_sets=[], histograms=[]))[kind].append(data)
        path = root / slab['figures'][name]['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(dict(panels=list(panels.values())[::order])), encoding='utf-8')
        slab_text = slab_text.replace(slab['figures'][name]['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
    return slab_text


def write_model(directory, digest, **changes):
    grid = np.concatenate([np.geomspace(1.5e-3, 0.2, 300), F1 * np.arange(1, 7), BIN * np.arange(4, 18),
                           BIN * (np.arange(4, 18) + 0.5), [0.2, 1.0, 4.0],
                           [x for curve in ('calculated', 'measured') for x, _ in points('tm2318_fig03a', curve)],
                           [x / (2 * math.pi) for x, _ in points('kerlin1971_fig13', 'measured')]])
    grid = np.unique(grid)
    cases = [(residence, power, r_T, 'absorption', 'kerlin') for residence in ('baseline', 'calibrated')
             for power in (5.0, 8.0) for r_T in RETURNS.values()]
    cases += [('baseline', 5.0, 0.5, 'absorption', 'steffy'), ('baseline', 5.0, 0.5, 'fission', 'kerlin')]
    curves = []
    for case in cases:
        K = response(grid, *case) * np.exp(1j * (0.3 - grid))
        curves.append(dict(zip(('residence', 'power_MW', 'r_T', 'input', 'coefficients'), case), f_hz=grid.tolist(),
                           re=K.real.tolist(), im=K.imag.tolist()))
    loss = dict(baseline=dict(loss=3.1e-3, circulating_fraction=3.5e-3), design=dict(loss=2.6e-3),
                calibrated=dict(loss=2.12e-3 + 4e-13, circulating_fraction=4.4e-3), converted=dict(factor=[0.8, 0.9]))
    data = dict(format='msre-void-model/1', cells=CELLS, inputs_sha256=digest, loss=loss, residence_s=14.2,
                checks=dict(fig03a=True, mesh=dict(largest=0.0071), reference=dict(largest=5.5e-4, frequencies=61)),
                curves=curves) | changes
    directory.mkdir(parents=True)
    (directory / 'model.json').write_text(json.dumps(data), encoding='utf-8')
    return directory


def study(snr, replicates):
    """Invented statistics; those of the fundamental lie near the closed form, as the t statistics need."""
    scale, one = 1.0 / math.sqrt(snr), bias(snr, 1.0)
    estimators = {}
    for i, e in enumerate(ESTIMATORS):
        n = np.arange(1, 7)
        used = [replicates - (3 * k * k if e == 'E1' and k > 2 else 0) for k in range(6)]
        sd = scale * (0.08 + 0.01 * i) * n ** 1.3
        mean = 1.0 + 0.01 * scale * n ** 2.1 * (1 + 0.1 * i)
        mean[0] = 1.0 + one[e] + 0.9 * sd[0] / math.sqrt(replicates)
        estimators[e] = dict(mean=mean.tolist(), sd=sd.tolist(), n=used)
    tests = {name: dict(mean=0.0, standard_error=(k + 1) * 1.0e-3 * scale * 32 / math.sqrt(replicates), t=t, scale=0.5)
             for k, (name, t) in enumerate((('E1_line', 0.3), ('E2_real', -1.4), ('E2_imag', 0.2), ('E3_real', 1.1),
                                            ('E3_imag', -0.6)))}
    return dict(snr=snr, estimators=estimators, negative_E1_fraction=[0.0, 0.01, 0.03, 0.06, 0.11 * scale, 0.19],
                coherence=dict(mean=[0.96, 0.7, 0.5, 0.35, 0.2, 0.12], sd=[0.01, 0.05, 0.08, 0.09, 0.1, 0.11]),
                spread_fundamental=dict(n=replicates, median=0.002 / scale, largest=0.031),
                scatter_E2_median=dict(first3=0.09 * scale, first4=0.14 * scale, first5=0.2 * scale),
                differences_fundamental=tests)


def used_response(model):
    """The complex response at six harmonics of the test in the curve that the synthetic records use."""
    case = dict(residence='baseline', power_MW=5.0, r_T=0.5, input='absorption', coefficients='kerlin')
    curve, = (c for c in json.loads((model / 'model.json').read_text(encoding='utf-8'))['curves']
              if case.items() <= c.items())
    where = [curve['f_hz'].index(F1 * n) for n in range(1, 7)]
    return {key: [curve[key][i] for i in where] for key in ('f_hz', 're', 'im')}


def write_records(directory, digest, replicates=REPLICATES, model=None, **changes):
    """`model` is the directory of the model whose response the records name; a change to None leaves the key out."""
    if model:
        changes = dict(model_cells=CELLS, response=used_response(model)) | changes
    data = dict(format='msre-void-records/1', inputs_sha256=digest, replicates=replicates, harmonics=[1, 2, 3, 4, 5, 6],
                studies=[study(snr, replicates) for snr in STUDIES.values()]) | changes
    directory.mkdir(parents=True)
    text = json.dumps({key: value for key, value in data.items() if value is not None})
    (directory / 'records.json').write_text(text, encoding='utf-8')
    return directory


def write_coefficient(path, value=0.25, uncertainty=0.004):
    path.write_text(json.dumps(dict(format='msre-void-coefficient/1', coefficient=value, uncertainty=uncertainty)),
                    encoding='utf-8')
    return path


@pytest.fixture(scope='module')
def invented(tmp_path_factory):
    """All inputs, with a copy of the configuration that knows the invented figures and a model of 64 cells."""
    root = tmp_path_factory.mktemp('invented')
    config = root / 'config'
    config.mkdir()
    for name in INPUT_FILES:
        shutil.copy(CONFIG / name, config / name)
    text = write_release(root / 'release', (config / 'msre_slab.yaml').read_text(encoding='utf-8'))
    text, count = re.subn(r'(?m)^(  cells:) 4096$', rf'\1 {CELLS}', text)
    assert count == 1
    (config / 'msre_slab.yaml').write_text(text, encoding='utf-8')
    digest = hashlib.sha256((config / 'msre_slab.yaml').read_bytes()).hexdigest()
    model = write_model(root / 'model', digest)
    return SimpleNamespace(root=root, config=config, digest=digest, release=root / 'release', model=model,
                           records=write_records(root / 'records', digest, model=model),
                           coefficient=write_coefficient(root / 'coefficient.json'))


def run(script, config, out, *words):
    """The command within this process on another configuration directory."""
    before, script.CONFIG = script.CONFIG, config
    try:
        return script.main(['--out', str(out), *map(str, words)])
    finally:
        script.CONFIG = before


@pytest.fixture(scope='module')
def full(script, invented):
    out = invented.root / 'full'
    code = run(script, invented.config, out, '--release-041', invented.release, '--model', invented.model, '--records',
               invented.records, '--coefficient', invented.coefficient)
    return SimpleNamespace(out=out, code=code, **dict(zip(('data', 'rows'), read_table(out))))


# ---------------------------------------------------------------------------
# What the script should get from the invented inputs: {id: value or list}
# ---------------------------------------------------------------------------
def ends(name, values):
    return {f'{name}.lowest': min(values), f'{name}.highest': max(values)}


def moduli():
    return {(scheme, n): float(g) for scheme, row in second_transcription()[1].items() for n, g in row.items()}


MEAN = (0.00128 + 0.00121 + 0.00126 + 0.00117) / 4                  # 1/psi, at the fundamental


def band(k, shift=0.0):
    """Average of k^2 over 0.5 to 2 Hz, bin by bin."""
    edges = [max(0.5, min(2.0, (n - 0.5 + shift) * BIN)) for n in range(4, 19)]
    widths = np.diff(edges)
    return float(sum(w * k((n + shift) * BIN) ** 2 for n, w in zip(range(4, 18), widths)) / sum(widths))


def three_extrema(r_T):
    data = np.unique(np.concatenate([np.geomspace(1.5e-3, 0.2, 300), F1 * np.arange(1, 7), [
        x for curve in ('calculated', 'measured') for x, _ in points('tm2318_fig03a', curve)], [
        x / (2 * math.pi) for x, _ in points('kerlin1971_fig13', 'measured')], [BIN * 4]]))
    k = response(data, r_T=r_T)
    turning = [i for i in range(1, len(k) - 1) if (k[i] - k[i - 1]) * (k[i + 1] - k[i]) < 0]
    assert k[turning[0]] > k[turning[1]] < k[turning[2]]
    return [(float(data[i]), float(k[i])) for i in turning[:3]]


def expected_model():
    a, v = 0.18, {}
    v |= {'loss.baseline.fraction': 3.5e-3, 'loss.baseline': 3.1e-3, 'loss.baseline.ratio': 3.1 / 2.12,
          'loss.design': 2.6e-3, 'loss.design.ratio': 2.6 / 2.12, 'loss.converted.change.lowest': 10.0,
          'loss.converted.change.highest': 20.0, 'loss.converted.lowest': 0.8 * 2.12e-3,
          'loss.converted.highest': 0.9 * 2.12e-3, 'loss.converted.ratio': [3.1 / 2.12 / 0.8, 3.1 / 2.12 / 0.9],
          'residence.precision': 4e-13, 'residence.time': 14.2, 'residence.speed': 170.027 / 14.2,
          'residence.loop_time': 8.46 + 16.73 - 14.2, 'residence.fraction': 4.4e-3, 'conclusions.residence': 14.2}
    second = []
    for tag, r_T in RETURNS.items():
        first, middle, last = three_extrema(r_T)
        names = dict(minimum=middle, maximum=last) if tag == 'rT0' else dict(maximum=first, minimum=middle, second=last)
        v |= {f'extrema.{tag}.{name}': k for name, (_, k) in names.items()}
        v |= {f'extrema.{tag}.{name}.frequency': f for name, (f, _) in names.items()}
        second += [last[0]] * (tag != 'rT0')
    v |= ends('extrema.second.frequency', second)
    # uniform compression: V = 100 |G| P/(a K), in vol%
    void = {}
    for tag, r_T in RETURNS.items():
        k = v[f'modulus.{tag}'] = float(response(F1, r_T=r_T))
        slow = float(response(F1, 'calibrated', r_T=r_T))
        v[f'response.fundamental.{tag}'] = 0.18 * 6.4e-4 / 19.696 * k
        for scheme, g in (('analog', 0.00128), ('cpsd', 0.00121), ('fourco', 0.00126), ('cabs', 0.00117)):
            v[f'void.{scheme}.{tag}'] = 100 * g * 19.696 / (a * k)
        v |= {f'modulus.ratio.{tag}': k / 588.8, f'model_over_measured.{tag}': k / 432.2,
              f'modulus.calibrated.ratio.{tag}': slow / 588.8, f'model_over_measured.calibrated.{tag}': slow / 432.2,
              f'modulus.8MW.{tag}': float(response(F1, power=8.0, r_T=r_T)) / k}
        for name, modulus in (('baseline', k), ('calibrated', slow)):
            for label, p in PSIA.items():
                void[name, label, tag] = v[f'void.{name}.{label}.{tag}'] = 100 * MEAN * p / (a * modulus)
        v[f'void.mean.{tag}'] = void['baseline', '19.696', tag]
        v[f'void.estimate.{tag}'], v[f'void.engel.{tag}'] = (void['baseline', p, tag] for p in ('24.177', '37.9'))
    v |= ends('modulus.fundamental', [v[f'modulus.{tag}'] for tag in RETURNS])
    for m, reported in (('A', 0.045), ('B', 0.023)):
        for name, key in (('baseline', 'matching'), ('calibrated', 'matching.calibrated')):
            psia = [19.696 * reported / void[name, '19.696', tag] for tag in RETURNS]
            v |= {f'{key}.{m}.{tag}': p for tag, p in zip(RETURNS, psia)} | ends(f'{key}.{m}', psia)
            v |= ends(f'{key}.ours.{m}', [p * OURS / a for p in psia])
    largest = {key: max(void[*key, tag] for tag in RETURNS) for key in {k[:2] for k in void}}
    v |= {'void.mean.shortfall': 0.023 / largest['baseline', '19.696'],
          'void.estimate.shortfall': 0.023 / largest['baseline', '24.177'],
          'void.engel.shortfall': 0.023 / min(void['baseline', '37.9', tag] for tag in RETURNS),
          'void.calibrated.shortfall': 0.023 / largest['calibrated', '19.696'],
          'conclusions.void.baseline.lowest': void['baseline', '24.177', 'rT1'],
          'conclusions.void.baseline.highest': void['baseline', '37.9', 'rT0'],
          'conclusions.void.calibrated.lowest': void['calibrated', '24.177', 'rT1'],
          'conclusions.void.calibrated.highest': void['calibrated', '37.9', 'rT0']}
    # harmonics and the band
    one = float(response(F1))
    v |= {f'harmonics.model.n{n}': float(response(n * F1)) / one for n in range(1, 7)}
    v['void.pooled'] = pooled(lambda n: float(response(n * F1)), 19.696)
    k2, slow2 = band(response), band(lambda f: response(f, 'calibrated'))
    v |= {'band.K2': k2, 'band.K2.calibrated': slow2, 'band.shift': abs(band(response, 0.5) / k2 - 1),
          'noise.calibrated.factor': k2 / slow2, 'noise.calibrated.rms_factor': math.sqrt(k2 / slow2)}
    for tag, kappa in KAPPA.items():
        for label in ('19.696', '24.177', '37.9'):
            density = kappa * (100 * PSIA[label] / a) ** 2 / k2
            v |= {f'noise.density.{tag}.{label}': density, f'noise.rms_band.{tag}.{label}': math.sqrt(1.5 * density),
                  f'noise.rms_interval.{tag}.{label}': math.sqrt(density * 15 / 128),
                  f'noise.calibrated.{tag}.{label}': density * k2 / slow2}
    v |= {'conclusions.noise.lowest': v['noise.density.V0_0.1.24.177'],
          'conclusions.noise.highest': v['noise.density.V0_0.24.177']}
    plain_noise = 1.82e-9 / ((MEAN / 432.2) ** 2 * k2)
    low, middle, high = (float(response(f)) ** 2 for f in (0.2, 1.0, 4.0))
    steffy, fission = (lambda f: response(f, coefficients='steffy')), (lambda f: response(f, source='fission'))
    v |= {'noise.unnormalized': plain_noise, 'noise.raised.highest': plain_noise * 1.95 ** 2,
          'shape.low.value': low / middle, 'shape.high.value': high / middle, 'shape.fall': math.log10(low / middle),
          'sensitivity.coefficients.void': 100 * (one / float(steffy(F1)) - 1),
          'sensitivity.coefficients.band': 100 * (band(steffy) / k2 - 1),
          'sensitivity.input': max(abs(one / float(fission(F1)) - 1), abs(band(fission) / k2 - 1))}
    # signal-to-noise ratio in one bin, and the bias that follows from it
    line = 0.3 ** 2 / (2 * math.pi ** 2)
    for tag, snr in STUDIES.items():
        v[f'records.flux_density.{tag}'] = (0.18 * 4.5e-4 / 19.696 * one) ** 2 * line / (snr * 0.0125)
        for n in range(1, 7):
            form = bias(snr, float(response(n * F1)) / one / n)
            v[f'bias.{tag}.n{n}.s'] = form['s']
            v |= {f'bias.{tag}.n{n}.{e}.exact': 100 * form[e] for e in ESTIMATORS}
    return v | {'results.bias.n6.snr10': [v[f'bias.snr10.n6.{e}.exact'] for e in ('E2', 'E3')],
                'results.E1.n3': -v['bias.snr10.n3.E1.exact'], 'results.E1.n4': -v['bias.snr10.n4.E1.exact'],
                'results.bias.n6.snr1.lowest': v['bias.snr1.n6.E3.exact'],
                'results.bias.n6.snr1.highest': v['bias.snr1.n6.E2.exact']}


def pooled(k, pressure):
    """Mean of 100 |G| P/(a K) over the 17 measured moduli with the weights 1/n^2."""
    rows = moduli()
    assert len(rows) == 17
    return sum(100 * g * pressure / (0.18 * k(n)) / n ** 2 for (_, n), g in rows.items()) / sum(
        1 / n ** 2 for _, n in rows)


def between(rows, x):
    """Straight line in the logarithms of both axes."""
    x0, y0 = zip(*sorted(rows))
    return float(np.exp(np.interp(np.log(x), np.log(x0), np.log(y0))))


def expected_calibration():
    """Fig. 10: abscissas in 3.7e-6, the constant of N = kappa V^2 by three regressions, and the joint fit."""
    v, ratios, consistent = {}, [], 0
    for tag, printed in KAPPA.items():
        x, void = np.array(points('tm2315_fig10', f'points_{tag}')).T
        N = 3.7e-6 * x

        def fits(N, void):
            root = np.sqrt(N)[:, None]
            return dict(density_on_V2=np.linalg.lstsq(void[:, None] ** 2, N)[0][0],
                        V_on_root=np.linalg.lstsq(root, void)[0][0] ** -2 if len(N) else 0,
                        root_on_V=np.linalg.lstsq(void[:, None], root[:, 0])[0][0] ** 2)
        value = fits(N, void)
        # V on sqrt(N/kappa) through the origin: 1/sqrt(kappa) = sum(V sqrt(N))/sum(N)
        assert value['V_on_root'] == pytest.approx((N.sum() / (void * np.sqrt(N)).sum()) ** 2, rel=1e-12)
        variance = dict.fromkeys(value, 0.0)
        for i in range(len(N)):
            for du, dv in ((3.7e-6 * 2.5e-4, 0.0), (0.0, 1.4e-3)):
                e = np.eye(len(N))[i] * 1e-4
                up, down = fits(N + e * du, void + e * dv), fits(N - e * du, void - e * dv)
                variance = {k: s + ((up[k] - down[k]) / 2e-4) ** 2 for k, s in variance.items()}
        v |= {f'kappa.{k}.{tag}': x for k, x in value.items()}
        v |= {f'kappa.{k}.{tag}.ratio': x / printed for k, x in value.items()}
        v |= ends(f'kappa.uncertainty.{tag}', [math.sqrt(s) for s in variance.values()])
        v[f'kappa.spread.{tag}'] = 100 * (max(value.values()) - min(value.values())) / printed
        ratios += [x / printed for x in value.values()]
        consistent += sum(abs(value[k] - printed) <= 2 * math.sqrt(variance[k]) for k in value)
    v |= {'kappa.ratio.lowest': min(ratios), 'kappa.ratio.highest': max(ratios), 'kappa.consistent': consistent,
          'curves.nodes': 4, 'curves.within': 3, 'curves.exception': 2.5}

    x, change = np.array(points('tm2315_fig10', 'points_V0_0')).T
    root = np.sqrt(3.7e-6 * x)

    def joint(rows):
        """Least squares of change = b root - V0, one row of changes at a time; V0 is held at a bound that it passes."""
        b, minus = np.linalg.lstsq(np.stack([root, np.ones(6)], axis=1), rows.T)[0]
        V0 = np.minimum(np.maximum(-minus, 0.0), 0.3)
        return V0, np.linalg.lstsq(root[:, None], (rows + V0[:, None]).T)[0][0]
    V0, b = joint(change[None])
    residual = [np.linalg.lstsq(root[:, None], change + shift)[1][0] for shift in (0.1, 0.0)]
    v |= {'joint.V0': V0[0], 'joint.kappa': b[0] ** -2, 'joint.residual_ratio': residual[0] / residual[1],
          'lowest.density': 3.7e-6 * 0.0011, 'largest.density': 3.7e-6 * 0.047,
          'lowest.void': math.sqrt(3.7e-6 * 0.0011 / 4.34e-6)}
    draws = np.random.default_rng(2026111202)
    for true, kappa, name in ((0.0, 4.34e-6, 'draws.zero_below'), (0.1, 1.17e-6, 'draws.below')):
        rows = (root / math.sqrt(kappa) - true) * (0.5 + draws.random((10000, 6)))
        v[name] = int((joint(rows)[0] <= 0.05).sum())
    return v


def expected_spectra():
    """Figs. 4, 7, and 8 of the first report, Fig. 9 of the second."""
    v = {}
    for name, sign in (('minimum_void', 1), ('maximum_void', -1)):
        bins = dict(points('tm2315_fig08', name))
        weights = {k: 1.0 for k in range(5, 17)} | {4: 7 / 30, 17: 17 / 30}
        v['band.' + name[:7]] = sum(w * bins[k] for k, w in weights.items()) / 12.8
        v[f'shape.{name}'] = sign * math.log10(bins[2] / bins[9])
    v['band.maximum.excess'] = 100 * (v['band.maximum'] / (3.7e-6 * 0.047) - 1)
    # pairs from 0.2 to 1.0233 Hz whose frequencies differ by at most 0.04 decade: 0.205, 0.4, 0.98, and 1.015 Hz
    v |= ends('spectra.ratio', [21.0 / 2.0, 22.0 / 2.1, 24.0 / 2.3, 28.0 / 2.3])
    high, low = (points('tm2315_fig04', name) for name in ('void_0.30', 'void_0.095'))
    v['shape.report.pressure'] = max(abs(math.log10(between(s, 0.2) / between(s, 1.0))) for s in (high, low))
    return v | {'fig7.ratio': 8.1e-5 / 1.7e-6, 'no_test.density': 1.8e-9, 'no_test.symbols': 3}


def expected_response_figure():
    """Fig. 3a: the calculated and the measured modulus, without the flagged points where values are taken."""
    calculated, measured = (points('tm2318_fig03a', c, clear=True) for c in ('calculated', 'measured'))
    calc, meas = ({n: between(rows, n * F1) for n in range(1, 7)} for rows in (calculated, measured))
    _, g, table, _ = second_transcription()
    model = {m: {n: float(x) for n, x in row.items()} for m, row in table.items()}
    v = {'curve.modulus': calc[1], 'measured.modulus': meas[1], 'measured.points': 9, 'measured.maximum': 903.0,
         'measured.maximum.frequency': 0.0065, 'measured.last_frequency': 0.16, 'fig3a.curve.end.frequency': 0.0015,
         'fig3a.curve.points': 9, 'fig3a.symbols.points': 10}
    v |= {f'responses.K.{f}Hz': calc[n] for f, n in (('0.025', 1), ('0.050', 2), ('0.100', 4), ('0.150', 6))}
    v |= {f'identity.ratio_{m}.{f}Hz': 0.18 * 6.4e-4 / 19.696 * calc[n] / model[m][n]
          for f, n in (('0.05', 2), ('0.10', 4)) for m in 'AB'}
    v['second.correction'] = calc[1] / meas[1] * meas[2] / calc[2]
    v |= {f'void.measured.pooled.{p}': pooled(meas.get, PSIA[p]) for p in ('19.696', '24.177')}
    per = {(s, n): float(x) / meas[n] / (float(g[s][1]) / meas[1]) for s in ('cpsd', 'fourco', 'cabs')
           for n, x in g[s].items()}
    v |= ends('shape.5MW', [x for (_, n), x in per.items() if n == 2])
    v |= ends('shape.5MW.higher', [x for (_, n), x in per.items() if n in (3, 4, 5)])
    v |= {f'shape.5MW.sixth.{s}': per[s, 6] for s in ('cpsd', 'cabs')}
    for m in 'AB':
        logs = [math.log(float(g[s][n]) / (model[m][n] * meas[n] / calc[n])
                         / (float(g[s][1]) / (model[m][1] * meas[1] / calc[1]))) for s, n in per if n in (2, 3, 4, 5)]
        assert len(logs) == 11
        v[f'misfit.{m}'] = math.sqrt(sum(x * x for x in logs) / 11)
    w = math.log(0.025 / 0.022) / math.log(0.03 / 0.022)
    v['correction.uncertainty'] = 100 * math.log(10) * 0.015 * math.sqrt(1 + w * w + (1 - w) ** 2)
    # with the model at r_T = 0.5
    for name, curve in (('curve', 'calculated'), ('symbols', 'measured')):
        ratio = {x: float(response(x)) / y for x, y in points('tm2318_fig03a', curve)}
        clear = [ratio[x] for x, _ in points('tm2318_fig03a', curve, clear=True) if x > 0.007]
        v |= ends(f'fig3a.{name}', clear) | {f'fig3a.{name}.end': ratio[min(ratio)]}
        v[f'fig3a.{name}.within'] = sum(abs(math.log10(r)) <= 0.03 for r in ratio.values())
    v['measured.maximum.half'] = 0.0065 / three_extrema(0.5)[0][0]
    return v | {'verified.curve.lowest': v['fig3a.curve.lowest'], 'verified.curve.highest': v['fig3a.curve.highest'],
                'checks.mesh': 0.0071, 'checks.reference': 5.5e-4, 'checks.reference.frequencies': 61}


def expected_later_figure():
    """Fig. 13 in rad/s: the gains from 0.4, and those from 0.02 to 0.15 rad/s."""
    gains, curve = points('kerlin1971_fig13', 'measured', clear=True), points('kerlin1971_fig13', 'calculated')
    high = [(x, y) for x, y in gains if x > 0.4]
    # the curve is hidden from 0.45 to 0.6 rad/s, where it has a flagged point
    v = {'fig13.points': 4, 'fig13.curve': 10 ** statistics.median(
        math.log10(between(curve, x) / y) for x, y in high if not 0.45 < x <= 0.6)}
    for name, chosen in (('high', high), ('low', [(x, y) for x, y in gains if 0.02 <= x < 0.15])):
        for residence in ('baseline', 'calibrated'):
            v |= ends(f'fig13.{name}.{residence}', [10 ** statistics.median(
                math.log10(float(response(x / (2 * math.pi), residence, 8.0, r_T)) / y) for x, y in chosen)
                for r_T in RETURNS.values()])
    return v


MODULI_LATER = ((0.024, 0.074, 0.008), (0.034, 0.12, 0.02), (0.049, 0.24, 0.05), (0.068, 0.13, 0.02),
                (0.073, 0.18, 0.02), (0.098, 0.20, 0.02), (0.122, 0.16, 0.03))


def expected_repeated_test():
    """Seven moduli at 8 MW with the gains of Fig. 14 within 12 % of each frequency, flagged ones included."""
    gains = points('kerlin1971_fig14', 'measured')
    f, m, sigma = np.array(MODULI_LATER).T

    def near(width):
        return np.array([[abs(x - 2 * math.pi * hz) <= width * 2 * math.pi * hz for x, _ in gains] for hz in f], float)
    logs = np.log([y for _, y in gains])
    member = near(0.12)
    count = member.sum(axis=1)
    K = np.exp(member @ logs / count)
    scatter = np.array([np.std(logs[row > 0], ddof=1) for row in member])
    u = np.maximum(scatter, 0.05)
    shared = member @ member.T / np.sqrt(np.outer(count, count))
    of_gains = shared * np.outer(u, u)
    per_void = 0.447 * K / 3500                                       # 1/psi per vol%
    V = m / per_void

    def weighted(x, y, covariance):
        """Least squares after a change to independent errors: value, uncertainty, and the sum of squares."""
        whiten = np.linalg.inv(np.linalg.cholesky(covariance))
        (b,), (rest,), _, _ = np.linalg.lstsq((whiten @ x)[:, None], whiten @ y)
        return b, 1 / np.linalg.norm(whiten @ x), rest
    of_logs = np.diag((sigma / m) ** 2) + of_gains
    every, _, chi2 = weighted(np.ones(7), np.log(V), of_logs)
    six, _, six_chi2 = weighted(np.ones(6), np.log(V[1:]), of_logs[1:, 1:])
    fit, error, fit_chi2 = weighted(per_void, m, np.diag(sigma ** 2))
    both = fit
    for _ in range(300):                                              # the errors of the gains at the fitted moduli
        fitted = both * per_void
        both, both_error, _ = weighted(per_void, m, np.diag(sigma ** 2) + np.outer(fitted, fitted) * of_gains)
    changes = []
    for width in (0.05, 0.08, 0.12, 0.15, 0.20, 0.25, 0.30):
        rows = near(width)
        changes += [abs(K[i] / math.exp(row @ logs / row.sum()) - 1) for i, row in enumerate(rows) if row.any()]
    v = {f'test8.void.{hz:.3f}': x for hz, x in zip(f, V)} | ends('test8.points', count) | ends('test8.K', K)
    v |= ends('test8.six', V[1:] / 0.6)
    return v | {
        'test8.K.uncertainty': 100 * scatter.max(), 'test8.correlation.1': shared[3, 4],
        'test8.correlation.2': shared[5, 6], 'test8.windows.change': 100 * max(changes),
        'test8.spread': V.max() / V.min(), 'test8.chi2': chi2, 'test8.first.ratio': V[0] / 0.6,
        'test8.six.chi2': six_chi2, 'test8.six.probability': stats.chi2(5).sf(six_chi2),
        'test8.six.mean': math.exp(six),
        'test8.six.mean.ratio': math.exp(six) / 0.6, 'test8.fit': fit, 'test8.fit.uncertainty': error,
        'test8.fit.chi2': fit_chi2, 'test8.fit.ratio': fit / 0.6, 'test8.fit_all': both,
        'test8.fit_all.uncertainty': both_error, 'test8.log_mean': math.exp(every)}


def expected_records(replicates, with_model=True):
    """({id: value or list}, {id: statistical allowance or None where fewer than 1024 replicates are not compared}).

    The replicates are the first of the 1024 of the paper, so a mean may differ by 3 s (1/R + 1/1024)^(1/2), a
    standard deviation by that over 2^(1/2); an estimate that a part p of the replicates gives has p R and 1024 p."""
    v, more, to_paper = {}, {}, math.sqrt(replicates / 1024)

    def mean(name, value, sd, used=replicates):
        share = used / replicates
        v[name], more[name] = value, 3 * sd * math.sqrt(1 / (replicates * share) + 1 / (1024 * share))

    def sd(name, value):
        v[name], more[name] = value, 3 * abs(value) * math.sqrt((1 / replicates + 1 / 1024) / 2)

    def not_compared(name, value):
        v[name], more[name] = value, None
    records = {tag: study(snr, replicates) for tag, snr in STUDIES.items()}
    over_bias = []
    for tag, s in records.items():
        for e, r in s['estimators'].items():
            for n in range(1, 7):
                m, d, used = (r[k][n - 1] for k in ('mean', 'sd', 'n'))
                mean(f'bias.{tag}.n{n}.{e}.mean', 100 * (m - 1), 100 * d, used)
                sd(f'bias.{tag}.n{n}.{e}.standard_error', 100 * d / math.sqrt(used) * to_paper)
        first = {e: s['estimators'][e]['sd'][0] for e in ESTIMATORS}
        exact = bias(STUDIES[tag], 1.0)
        over_bias += [d / abs(exact[e]) for e, d in first.items()]
        for end, x in ends('x', first.values()).items():
            sd(f'results.sd.{tag}{end[1:]}', 100 * x)
        E2 = s['estimators']['E2']['sd']
        sd(f'results.sd_E2.{tag}.n1', E2[0])
        sd(f'results.sd_E2.{tag}.n6', E2[5])
        sd(f'results.sd_growth.{tag}', E2[5] / E2[0])
        more[f'results.sd_growth.{tag}'] *= math.sqrt(2)              # both standard deviations scatter
        share = s['negative_E1_fraction'][5 if tag == 'snr10' else 4]
        mean(f'results.negative.{tag}', share, math.sqrt(share * (1 - share)))
        for n in (1, 5, 6):
            mean(f'results.coherence.{tag}.n{n}', s['coherence']['mean'][n - 1], s['coherence']['sd'][n - 1])
        not_compared(f'results.spread.{tag}', 100 * s['spread_fundamental']['median'])
        not_compared(f'results.spread.{tag}.largest', 100 * s['spread_fundamental']['largest'])
        for k in (3, 4, 5):
            not_compared(f'results.scatter.{tag}.first{k}', s['scatter_E2_median'][f'first{k}'])
    sd('bias.scatter_ratio', min(over_bias))
    noisy, exact = records['snr1']['estimators'], bias(1.0, 1.0)
    parts = [(100 * (noisy[e]['mean'][0] - 1 - exact[e]), 100 * noisy[e]['sd'][0]) for e in ESTIMATORS]
    mean('results.fundamental_difference', [x for x, _ in parts], max(s for _, s in parts))
    sixth = sorted((noisy[e]['mean'][5], noisy[e]['sd'][5], noisy[e]['n'][5]) for e in ESTIMATORS)
    mean('results.mean.n6.lowest', *sixth[0])
    mean('results.mean.n6.highest', *sixth[-1])
    v['bias.sixth'], more['bias.sixth'] = v['results.mean.n6.lowest'], more['results.mean.n6.lowest']
    v['conclusions.sixth'] = [m for m, _, _ in sixth]
    more['conclusions.sixth'] = max(3 * d * math.sqrt(1 / n + replicates / n / 1024) for _, d, n in sixth)
    v['second.scatter'] = [100 * noisy[e]['sd'][1] for e in ('E2', 'E3')]
    sd('second.scatter_', max(v['second.scatter']))
    more['second.scatter'] = more.pop('second.scatter_')
    del v['second.scatter_']
    tests = records['snr10']['differences_fundamental']
    not_compared('detection.t', 1.4)
    bound = stats.t(1023).isf((1 - 0.95 ** 0.2) / 2)
    part = {k: 100 * bound * t['standard_error'] / t['scale'] * to_paper for k, t in tests.items()}
    sd('detection.line', part.pop('E1_line'))
    sd('detection.components.lowest', min(part.values()))
    sd('detection.components.highest', max(part.values()))
    if with_model:
        one, t = float(response(F1)), {}
        for tag, snr in STUDIES.items():
            for n in range(1, 7):
                form = bias(snr, float(response(n * F1)) / one / n)
                for e, r in records[tag]['estimators'].items():
                    t[tag, e, n] = (r['mean'][n - 1] - 1 - form[e]) * math.sqrt(r['n'][n - 1]) / r['sd'][n - 1]
        not_compared('results.largest_t', max(map(abs, t.values())))
        not_compared('results.fundamental_t', [t['snr1', e, 1] for e in ESTIMATORS])
    return v, more


def expected_heat_removal():
    """|K| of the slab model at the fundamental, with the salt heat removal of the design report (1200 gpm, 134 lb/ft^3,
    0.47 Btu/(lb degF)) and with that of a heat capacity of 4.19 MW s/degF in the core, against the invented |K|."""
    model = model_script()
    per_degree = {'smaller': 1200 * 231 / 1728 / 60 * 134 * 0.47 * 1055.056e-6, 'larger': 4.19 / 8.46}      # MW/degF
    v = {}
    for name, rate in per_degree.items():
        model.inputs()['thermal']['core_rise_F'] = 8.0 / rate
        v |= ends(f'slab.heat.{name}', [100 * abs(abs(model.response(
            CELLS, None, 5.0, r_T, 'absorption', 'kerlin', [F1])[0]) / float(response(F1, r_T=r_T)) - 1)
            for r_T in RETURNS.values()])
    return v


@pytest.fixture(scope='module')
def expected(script):                                              # `script` restores the thread variables
    records, more = expected_records(REPLICATES)
    values = (expected_model() | expected_calibration() | expected_spectra() | expected_response_figure()
              | expected_later_figure() | expected_repeated_test() | expected_heat_removal() | records
              | {'coefficient.ours': 0.25})
    return values, more


def test_numbers_from_invented_inputs(full, entries, expected):
    """Every number that needs an input, recalculated here from the definition in the list."""
    values, _ = expected
    names = {name for name, entry in entries.items() if entry['needs']}
    assert not names - set(values), names - set(values)
    wrong = {name: (full.rows[name]['computed'], values[name]) for name in names
             if full.rows[name]['computed'] != pytest.approx(values[name], rel=2e-6, abs=1e-12)}
    assert not wrong


def test_verdicts_on_invented_inputs(full, entries, expected):
    """Most of the invented numbers disagree with the paper, and the script says so for exactly these."""
    _, more = expected
    results = Counter()
    for name, entry in entries.items():
        row = full.rows[name]
        if entry['class'] == 'not rerun':
            continue
        results[row['result']] += 1
        if 'records' in entry['needs'] and more[name] is None:
            assert row['result'] == 'not judged' and 'only with exactly 1024 replicates' in row['remark'], name
            continue
        if name == 'coefficient.ours':                              # |0.25 - 0.244| against 3 (0.004^2 + 0.002^2)^(1/2)
            assert row['result'] == 'agrees'
            continue
        computed = row['computed'] if isinstance(row['computed'], list) else [row['computed']]
        allowance = more.get(name, 0.0)
        if allowance:
            shown = float(re.search(r'allowance (\S+),', row['remark']).group(1))
            assert shown == pytest.approx(allowance, rel=0.051), name
        if len(computed) == 1 or not allowance:                     # the parts of a list have allowances of their own
            good = all(agrees(entry, x, allowance) for x in computed)
            assert row['result'] == ('agrees' if good else 'disagrees'), name
    assert full.code == 1 and results['disagrees'] > 300 and full.rows['slab.cells']['result'] == 'disagrees'
    assert full.data['counts'] == {'input missing': 0} | results | {
        'not rerun': sum(e['class'] == 'not rerun' for e in entries.values())}
    text = (full.out / 'table.txt').read_text(encoding='utf-8')
    parts = [int(n) for n in re.search(r'\((\d+) calculated, (\d+) transcribed, (\d+) settings\)', text).groups()]
    assert sum(parts) == results['agrees'] and parts[1:] == [75, 121]          # the cells of the invented slab differ
    listed = text.split('Disagreements')[1].split('Values of the figures')[0]
    assert all((f'  {name}: ' in listed) == (row['result'] == 'disagrees') for name, row in full.rows.items())


def test_figures_from_invented_inputs(full):
    k = {r_T: float(response(F1, r_T=r_T)) for r_T in RETURNS.values()}
    rows = {(r['curve'], int(r['harmonic'])): float(r['modulus_over_fundamental']) for r in read_figure(full.out, 2)}
    for r_T, one in k.items():
        for n in range(1, 7):
            assert rows[f'model, r_T = {r_T:g}', n] == pytest.approx(float(response(n * F1, r_T=r_T)) / one, rel=1e-8)
    rows = read_figure(full.out, 3)
    measured = sorted((float(r['frequency_hz']), float(r['modulus'])) for r in rows if r['curve'] == 'measured')
    assert np.array(measured) == pytest.approx(np.array(points('tm2318_fig03a', 'measured', clear=True)), rel=1e-8)
    curve = [(float(r['frequency_hz']), float(r['modulus'])) for r in rows if r['curve'] == 'model, r_T = 1']
    assert len(curve) > 200 and min(curve)[0] >= 0.005 and max(curve)[0] <= 0.2
    assert all(y == pytest.approx(float(response(x, r_T=1.0)), rel=1e-7) for x, y in curve)
    rows = {(r['signal_to_noise'], r['estimator'], int(r['harmonic']), r['source']): r
            for r in read_figure(full.out, 4)}
    assert len(rows) == 2 * 3 * 6 * 2
    for tag, snr in STUDIES.items():
        form = bias(snr, float(response(3 * F1)) / k[0.5] / 3)
        for e in ESTIMATORS:
            exact = float(rows[f'{snr:g}', e, 3, 'closed form']['void_over_true'])
            assert exact == pytest.approx(1 + form[e], rel=1e-6)
            row, r = rows[f'{snr:g}', e, 5, 'records'], study(snr, REPLICATES)['estimators'][e]
            assert float(row['void_over_true']) == pytest.approx(r['mean'][4], rel=1e-9)
            assert float(row['standard_deviation']) == pytest.approx(r['sd'][4], rel=1e-9)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
def test_a_changed_entry_is_a_disagreement(script, tmp_path, capsys):
    """A wrong number, a wrong setting, a wrong count, and an unknown number are reported, and the list stays."""
    config = tmp_path / 'config'
    config.mkdir()
    for name in INPUT_FILES:
        shutil.copy(CONFIG / name, config / name)
    paper = json.loads((config / 'paper_numbers.json').read_text(encoding='utf-8'))
    by_id = {entry['id']: entry for entry in paper['numbers']}
    changed = {'chain.modulus.deviation': None, 'slab.salt_power': '0.943', 'arithmetic.consistent': '26'}
    changed['chain.modulus.deviation'] = str(Decimal(by_id['chain.modulus.deviation']['printed'])
                                             + Decimal(by_id['chain.modulus.deviation']['rounding_step']))
    for name, printed in changed.items():
        by_id[name]['printed'] = printed
    by_id['sawtooth.power']['id'] = 'sawtooth.unknown'
    changed['sawtooth.unknown'] = by_id['sawtooth.power']['printed']
    text = json.dumps(paper)
    (config / 'paper_numbers.json').write_text(text, encoding='utf-8')
    assert run(script, config, tmp_path / 'out') == 1
    _, rows = read_table(tmp_path / 'out')
    assert {name: row['printed'] for name, row in rows.items() if row['result'] == 'disagrees'} == changed
    assert rows['arithmetic.consistent']['computed'] == 25 and rows['slab.salt_power']['computed'] == 0.934
    assert rows['sawtooth.unknown']['computed'] is None and 'not calculated' in rows['sawtooth.unknown']['remark']
    assert re.search(r'disagrees +4\n', capsys.readouterr().out)
    assert (config / 'paper_numbers.json').read_text(encoding='utf-8') == text


@pytest.mark.parametrize('name, printed', [
    ('slab.length', '170.0'), ('means.consistent', '3'), ('band.width', '1.4'), ('kappa.printed.V0_0', '4.35e-6')])
def test_one_changed_entry_gives_exit_code_1(script, tmp_path, capsys, name, printed):
    config = tmp_path / 'config'
    config.mkdir()
    for file in INPUT_FILES:
        shutil.copy(CONFIG / file, config / file)
    paper = json.loads((config / 'paper_numbers.json').read_text(encoding='utf-8'))
    paper['numbers'] = [entry for entry in paper['numbers'] if entry['id'] == name]
    paper['numbers'][0]['printed'] = printed
    (config / 'paper_numbers.json').write_text(json.dumps(paper), encoding='utf-8')
    assert run(script, config, tmp_path / 'out') == 1
    assert read_table(tmp_path / 'out')[1][name]['result'] == 'disagrees'
    assert '(0 calculated, 0 transcribed, 0 settings)' in capsys.readouterr().out


def test_incomplete_moduli(script, tmp_path, capsys):
    """One of the seven moduli of the later test without a value is refused; one that is left out is reported."""
    config = tmp_path / 'config'
    config.mkdir()
    for name in INPUT_FILES:
        shutil.copy(CONFIG / name, config / name)
    path = config / 'msre_slab.yaml'
    text, row = path.read_text(encoding='utf-8'), "    - ['41', '0.049', '0.24', '0.05']\n"
    assert text.count(row) == 1
    path.write_text(text.replace(row, row.replace('0.24', '')), encoding='utf-8')
    assert run(script, config, tmp_path / 'out') == 2 and not (tmp_path / 'out').exists()
    assert 'not a printed decimal number' in capsys.readouterr().err
    path.write_text(text.replace(row, ''), encoding='utf-8')
    assert run(script, config, tmp_path / 'out') == 1
    rows = read_table(tmp_path / 'out')[1]
    assert {'article.modulus.0.049Hz', 'test8.frequency.0.049', 'test8.dof', 'test8.frequencies'} <= {
        name for name, r in rows.items() if r['result'] == 'disagrees'}


def situation(**changes):
    slab = dict(records=dict(replicates=1024), geometry=dict(cells=4096))
    return SimpleNamespace(**dict(slab=slab, absent={}, failed={}, own=False, example=False, replicates=1024,
                                  records_cells=4096, model=SimpleNamespace(cells=4096)) | changes)


def entry_of(kind, *needs, printed='0.50', **values):
    return dict(id='x', needs=list(needs), rule='rounds', rounding_step='0.01', printed=printed, **values) | {
        'class': kind}


def test_verdict_with_the_statistical_allowance(script):
    """Three standard errors of the difference from the paper, and half of the last digit."""
    entry = entry_of('records', 'records')
    for replicates in (32, 256, 1023, 1024, 1025, 4096):
        more = 0.0 if replicates == 1024 else 3 * 0.2 * math.sqrt(1 / replicates + 1 / 1024)
        for sign in (1, -1):
            for off, result in ((0.999, 'agrees'), (1.001, 'disagrees')):
                value = 0.5 + sign * off * (more + 0.005)
                row = script.judge(situation(replicates=replicates), entry, {'x': script.Sample(value, 0.2)})
                assert row['result'] == result
    few = situation(replicates=31)
    assert script.judge(few, entry, {'x': script.Sample(0.5, 0.2)})['result'] == 'not judged'
    one_off = [script.Sample(0.5, 0.0), script.Sample(0.6, 0.0)]
    assert script.judge(situation(replicates=512), entry, {'x': one_off})['result'] == 'disagrees'
    for replicates in (31, 512, 1023, 1025, 4096):                    # without a spread there is no allowance
        for x in (script.Sample(0.5), [script.Sample(0.5, 0.2), script.Sample(9.0)]):
            row = script.judge(situation(replicates=replicates), entry, {'x': x})
            assert row['result'] == 'not judged' and 'only with exactly 1024 replicates' in row['remark']
    assert script.judge(situation(), entry, {'x': script.Sample(0.5)})['result'] == 'agrees'


def test_verdict_on_a_void_coefficient(script):
    entry = entry_of('coefficient', 'coefficient', printed='0.244', printed_uncertainty='0.002')
    limit = 3 * math.hypot(0.006, 0.002)
    for value, u, result in ((0.244 + 0.999 * limit, 0.006, 'agrees'), (0.244 - 1.001 * limit, 0.006, 'disagrees'),
                             (0.244, 0.0201, 'not judged'), (0.9, 0.0201, 'not judged'), (0.9, 0.02, 'disagrees')):
        assert script.judge(situation(), entry, {'x': script.Sample(value, u)})['result'] == result


def test_verdict_with_other_inputs(script):
    entry = entry_of('model', 'model')
    assert script.judge(situation(), entry, {'x': 0.5})['result'] == 'agrees'
    assert script.judge(situation(), entry, {'x': 0.6})['result'] == 'disagrees'
    coarse = script.judge(situation(model=SimpleNamespace(cells=2048)), entry, {'x': 0.5})
    assert coarse['result'] == 'not judged' and '2048 cells' in coarse['remark']
    for cells, reason in ((2048, 'from a model with 2048 cells, not 4096'),
                          (None, 'do not name their model; repeat `msre_void_model.py records`')):
        for more in ({}, dict(replicates=64)):
            row = script.judge(situation(records_cells=cells, **more), entry_of('records', 'records'),
                               {'x': script.Sample(0.5, 0.2)})
            assert row['result'] == 'not judged' and reason in row['remark'] and row['computed'] == 0.5
        assert script.judge(situation(records_cells=cells), entry, {'x': 0.5})['result'] == 'agrees'
    missing = script.judge(situation(absent={'model': 'model (--model)'}), entry, {'x': 0.5})
    assert missing == dict(result='input missing', computed=None, remark='model (--model)')
    assert script.judge(situation(failed={('model',): 'why'}), entry, {}) == dict(
        result='input missing', computed=None, remark='why')
    assert script.judge(situation(), entry, {})['result'] == 'disagrees'
    figure = entry_of('readings', 'readings: tm2315_fig07')
    own = script.judge(situation(own=True), figure, {'x': 0.5})
    assert own == dict(result='not judged', computed=0.5, remark='your own readings; computed/printed 1')
    for x in (0.5, 0.6):
        both = script.judge(situation(own=True), entry_of('model', 'model', 'readings: tm2318_fig03a'), {'x': x})
        assert both['result'] == 'not judged' and 'your own readings' in both['remark'] and both['computed'] == x
    assert script.judge(situation(own=True), entry_of('exact'), {'x': 0.6})['result'] == 'disagrees'
    for kind in (figure, entry_of('exact')):
        assert script.judge(situation(own=True, example=True), kind, {'x': 0.5})['result'] == 'not judged'


# ---------------------------------------------------------------------------
# The reader's own files
# ---------------------------------------------------------------------------
def own_readings(path, **changes):
    figures = {}
    for name, curves in FIGURES.items():
        unit = BIN if name == 'tm2315_fig08' else 1                   # Hz per bin
        if curves:
            figures[name] = dict(curves={k: [[x * unit, y] for x, y, _ in sorted(c[5])] for k, c in curves.items()})
    path.write_text(yaml.safe_dump(dict(format='msre-void-readings/1', figures=figures | changes)), encoding='utf-8')
    return path


def test_own_readings_are_not_judged(script, invented, entries, expected, tmp_path):
    """They stand beside the paper with the ratio. What needs reading uncertainties or an absent figure is missing."""
    path = own_readings(tmp_path / 'own.yaml')
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    del data['figures']['tm2318_fig09']
    path.write_text(yaml.safe_dump(data), encoding='utf-8')
    code = run(script, CONFIG, tmp_path / 'out', '--readings', path)
    table, rows = read_table(tmp_path / 'out')
    assert code == 0 and table['readings'] == 'own' and table['invented_numbers'] is False
    uncertain = {name for name in entries if name.startswith('kappa.uncertainty')} | {
        'kappa.consistent', 'curves.within', 'curves.exception'}
    for name, entry in entries.items():
        if not entry['needs']:
            assert rows[name]['result'] in ('agrees', 'not rerun'), name
        elif name in uncertain or {'model', 'records', 'coefficient', 'readings: tm2318_fig09'} & set(entry['needs']):
            assert rows[name]['result'] == 'input missing', name
        else:
            assert rows[name]['result'] == 'not judged' and 'your own readings' in rows[name]['remark'], name
    # equal to the values with the figures of the release where no flag matters
    for name in ('kappa.V_on_root.V0_0', 'draws.below', 'fig7.ratio', 'band.maximum', 'test8.fit_all'):
        assert rows[name]['computed'] == pytest.approx(expected[0][name], rel=1e-9)


def test_own_readings_with_a_model_are_not_judged(script, invented, entries, tmp_path):
    """Nor are the numbers that compare the model with a figure; those of the model and the records alone are."""
    path = own_readings(tmp_path / 'own.yaml')
    run(script, invented.config, tmp_path / 'out', '--readings', path, '--model', invented.model, '--records',
        invented.records)
    rows = read_table(tmp_path / 'out')[1]
    both = [name for name, e in entries.items() if len(e['needs']) > 1 and 'model' in e['needs']
            and any(need.startswith('readings') for need in e['needs'])]
    assert len(both) == 21
    for name in both:
        assert rows[name]['result'] == 'not judged' and 'your own readings' in rows[name]['remark'], name
        assert rows[name]['computed'] is not None, name
    alone = {rows[name]['result'] for name, e in entries.items() if e['needs'] == ['model']}
    assert alone <= {'agrees', 'disagrees'}
    assert 'agrees' in {rows[name]['result'] for name, e in entries.items() if e['needs'] == ['records']}


def test_example_file_compares_nothing(script, entries, tmp_path, capsys):
    code = run(script, CONFIG, tmp_path / 'out', '--readings', CONFIG / 'readings_example.yaml')
    table, rows = read_table(tmp_path / 'out')
    assert code == 0 and table['invented_numbers'] is True and table['readings'] == 'example'
    assert table['counts']['agrees'] == table['counts']['disagrees'] == 0 < table['counts']['not judged']
    assert 'INVENTED NUMBERS' in capsys.readouterr().out
    assert all(rows[name]['result'] == 'not judged' for name, e in entries.items()
               if not e['needs'] and e['class'] != 'not rerun')


def test_model_without_the_frequencies_of_a_figure(script, invented):
    model = script.Model(invented.model, invented.digest)
    assert model.at(F1) == pytest.approx(float(response(F1)), rel=1e-12)
    with pytest.raises(script.Missing, match='same readings'):
        model.at(F1 * 1.0001)
    with pytest.raises(script.InputError, match='lacks the curve'):
        model.at(F1, 0.7)


def test_a_known_void_fraction_is_recovered(script, invented):
    """Moduli made from 1.7 vol% give 1.7 vol% at each frequency and in each fit."""
    slab = copy.deepcopy(yaml.safe_load((invented.config / 'msre_slab.yaml').read_text(encoding='utf-8')))
    figures = script.release_figures(invented.release, slab)
    gains = expected_repeated_test()
    known = {f: float(m * 1.7 / gains[f'test8.void.{f:.3f}']) for f, m, _ in MODULI_LATER}
    for row in slab['test_8MW']['measured_moduli']['rows']:
        row[2] = repr(known[float(row[1])])
    v = script.repeated_test(SimpleNamespace(slab=slab, figures=figures))
    names = [f'test8.void.{f:.3f}' for f in known]
    for name in ('test8.six.mean', 'test8.fit', 'test8.fit_all', 'test8.log_mean', *names):
        assert v[name] == pytest.approx(1.7, rel=1e-12), name
    assert abs(v['test8.chi2']) < 1e-18 and v['test8.spread'] == pytest.approx(1.0, rel=1e-12)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
@pytest.fixture
def refused(script, invented, tmp_path, capsys):
    """Exit code 2, one line on the error stream, and no output directory."""
    def check(message, *words, config=invented.config):
        capsys.readouterr()
        assert run(script, config, tmp_path / 'out', *words) == 2
        error = capsys.readouterr().err
        assert re.search(message, error, re.S) and 'Traceback' not in error, error
        assert not (tmp_path / 'out').exists()
    return check


def test_an_existing_output_is_refused(tmp_path):
    (tmp_path / 'keep').write_text('kept', encoding='utf-8')
    done = start('--out', tmp_path)
    assert done.returncode == 2 and 'exists already' in done.stderr and 'Traceback' not in done.stderr
    assert [p.name for p in tmp_path.iterdir()] == ['keep']


def test_a_changed_figure_of_the_release_is_refused(refused, invented, tmp_path):
    release = shutil.copytree(invented.release, tmp_path / 'release')
    for path in sorted(release.rglob('*.yaml')):
        before = path.read_bytes()
        path.write_bytes(before + b'\n')
        refused(f'{path.name}.*sha256 differs', '--release-041', release)
        path.write_bytes(before)
    path.unlink()
    refused(rf'{path.name}: No such file.*; --release-041 takes a checkout of the tag v0\.4\.1', '--release-041',
            release)


def test_files_of_the_model_script_are_checked(refused, invented, tmp_path):
    refused(r'model\.json: No such file.*; make it with msre_void_model\.py run --out', '--model', tmp_path)
    refused('another msre_slab.yaml; repeat `msre_void_model.py run`\n', '--model',
            write_model(tmp_path / 'm1', '0' * 64))
    refused('msre-void-model/1', '--model', write_model(tmp_path / 'm2', invented.digest, format='other/1'))
    refused('not a complete model file', '--model', write_model(tmp_path / 'm3', invented.digest, curves=[{}]))
    refused('lacks the curve', '--model', write_model(tmp_path / 'm4', invented.digest, curves=[]))
    refused(r'records\.json: No such file.*; make it with msre_void_model\.py records --model', '--records', tmp_path)
    refused(r'coefficient\.json: No such file.*; make it with msre_void_model\.py coefficient read', '--coefficient',
            tmp_path / 'coefficient.json')
    refused('another msre_slab.yaml; repeat `msre_void_model.py run` and `records`', '--records',
            write_records(tmp_path / 'r1', '0' * 64))
    refused('six harmonics', '--records', write_records(tmp_path / 'r2', invented.digest, harmonics=[1, 2, 3]))
    refused('noise levels', '--records', write_records(tmp_path / 'r3', invented.digest, studies=[study(10.0, 64)]))
    few = [study(snr, 64) for snr in STUDIES.values()]
    few[1]['estimators']['E1']['sd'][5] = None
    refused('too few replicates', '--records', write_records(tmp_path / 'r4', invented.digest, studies=few))
    for k, bad in enumerate(((None, 0.1), (0.2, 0.0), (-0.2, 0.1), ('0.2', 0.1), (0.2, math.nan))):
        refused('positive `coefficient`', '--coefficient', write_coefficient(tmp_path / f'{k}.json', *bad))


def changed_curves(model, change, own=True):
    """The curves of a model with `change(f, K)` in place of K in the curve of the records, or in all others."""
    curves = json.loads((model / 'model.json').read_text(encoding='utf-8'))['curves']
    for c in curves:
        used = (c['residence'], c['power_MW'], c['r_T'], c['input'], c['coefficients']) == (
            'baseline', 5.0, 0.5, 'absorption', 'kerlin')
        if used == own:
            f, K = change(np.array(c['f_hz']), np.array(c['re']) + 1j * np.array(c['im']))
            c.update(f_hz=f.tolist(), re=K.real.tolist(), im=K.imag.tolist())
    return curves


@pytest.mark.parametrize('change', [
    dict(cells=CELLS // 2),
    lambda f, K: (f, K * (1 + 1e-6)), lambda f, K: (f, K * (1 + 1e-8)),
    lambda f, K: (f, K * np.exp(1e-6j)), lambda f, K: (f, K.conj()),          # the same modulus
    lambda f, K: (f, np.where(np.isclose(f, 6 * F1), K * (1 + 1e-6), K)),     # at one harmonic
    lambda f, K: (f * (1 + 1e-6), K)])
def test_records_of_another_model_are_refused(refused, invented, tmp_path, change):
    """Another mesh, or another complex response at a harmonic, also where only the phase or the frequency differs."""
    changes = change if isinstance(change, dict) else dict(curves=changed_curves(invented.model, change))
    refused('not made from the model of --model; repeat `msre_void_model.py records`', '--model',
            write_model(tmp_path / 'model', invented.digest, **changes), '--records', invented.records)


def more_frequencies(f, K):
    """The response between the old frequencies, and roundoff as between two computers at the old ones."""
    new, noise = f[:-1] + 0.3 * np.diff(f), 1 + 2e-10 * np.exp(1j * np.arange(len(f)))
    order = np.argsort(np.concatenate([f, new]))
    return np.concatenate([f, new])[order], np.concatenate([K * noise, 3 * K[:-1]])[order]


@pytest.mark.parametrize('what', ['residence and checks', 'other curves', 'more frequencies'])
def test_records_go_with_every_model_of_the_same_response(script, invented, entries, tmp_path, what):
    """A model with the frequencies of the digitized figures is another file with the same response at the harmonics."""
    changes = {'residence and checks': dict(residence_s=14.3, checks=None, readings='release 0.4.1'),
               'other curves': dict(curves=changed_curves(invented.model, lambda f, K: (f, 2 * K), own=False)),
               'more frequencies': dict(curves=changed_curves(invented.model, more_frequencies))}[what]
    model = write_model(tmp_path / 'model', invented.digest, **changes)
    assert run(script, invented.config, tmp_path / 'out', '--model', model, '--records', invented.records) == 1
    rows = read_table(tmp_path / 'out')[1]
    assert Counter(rows[name]['result'] for name, e in entries.items() if e['needs'] == ['records'])['agrees'] > 0


@pytest.mark.parametrize('changes', [
    dict(f_hz=[], re=[], im=[]), dict(re=None), dict(im=[1.0, 2.0]), dict(f_hz=['x'] * 6), dict(more=[1.0])])
def test_an_unusable_response_is_refused(refused, invented, tmp_path, changes):
    named = {key: value for key, value in (used_response(invented.model) | changes).items() if value is not None}
    records = write_records(tmp_path / 'records', invented.digest, model=invented.model, response=named)
    refused(r'records\.json: ', '--model', invented.model, '--records', records)


def test_a_changed_slab_file_refuses_older_results(script, refused, invented, tmp_path):
    """One more comment is enough: the files name the digest of the inputs that they were made with."""
    config = shutil.copytree(invented.config, tmp_path / 'config')
    with open(config / 'msre_slab.yaml', 'a', encoding='utf-8') as handle:
        handle.write('# a comment\n')
    refused('model.json: made with another', '--model', invented.model, config=config)
    refused('records.json: made with another', '--records', invented.records, config=config)


@pytest.mark.parametrize('replicates', [128, 1024])
@pytest.mark.parametrize('changes, reason', [
    (dict(model_cells=CELLS // 2), f'records from a model with {CELLS // 2} cells, not {CELLS}'),
    (dict(model_cells=None, response=None), 'records do not name their model; repeat `msre_void_model.py records`'),
    (dict(response=None), 'records do not name their model'), (dict(model_cells=None), 'records do not name')])
def test_records_from_another_mesh_are_not_judged(script, invented, entries, tmp_path, changes, reason, replicates):
    """They are shown, with the reason, and add nothing to the numbers that agree or disagree. Next to the model of the
    right mesh, records from another one are refused."""
    records = write_records(tmp_path / 'records', invented.digest, replicates, invented.model, **changes)
    model = [] if changes.get('model_cells') else ['--model', invented.model]
    tables = {}
    for name, words in (('without', []), ('with', ['--records', records])):
        run(script, invented.config, tmp_path / name, *model, *words)
        tables[name] = read_table(tmp_path / name)
    (before, old), (after, new) = tables['without'], tables['with']
    names = {name for name, entry in entries.items()
             if 'records' in entry['needs'] and (model or 'model' not in entry['needs'])}
    assert len(names) > 100
    for name, row in new.items():
        if name in names:
            assert row['result'] == 'not judged' and reason in row['remark'] and row['computed'] is not None, name
        elif 'records' in entries[name]['needs']:
            assert row['result'] == 'input missing', name
        else:
            assert row == old[name], name
    assert before['counts'] | {'input missing': before['counts']['input missing'] - len(names),
                               'not judged': len(names)} == after['counts']


def test_records_of_the_right_mesh_are_judged_in_full_with_all_replicates(script, invented, entries, tmp_path):
    records = write_records(tmp_path / 'records', invented.digest, 1024, invented.model)
    run(script, invented.config, tmp_path / 'out', '--model', invented.model, '--records', records)
    rows = read_table(tmp_path / 'out')[1]
    values, _ = expected_records(1024)
    for name, entry in entries.items():
        if 'records' in entry['needs']:
            computed = values[name] if isinstance(values[name], list) else [values[name]]
            good = all(agrees(entry, x) for x in computed)
            assert rows[name]['result'] == ('agrees' if good else 'disagrees') and not rows[name]['remark'], name


def test_more_replicates_than_the_paper(script, invented, entries, tmp_path):
    """Means and standard deviations are compared with an allowance; what has no spread is shown and not judged, and
    does not stop the comparison."""
    records = write_records(tmp_path / 'records', invented.digest, 1100, invented.model)
    words = ['--model', invented.model, '--records', records]
    assert run(script, invented.config, tmp_path / 'all', *words) == 1         # invented numbers disagree
    rows, (_, allowances) = read_table(tmp_path / 'all')[1], expected_records(1100)
    names = {name for name, e in entries.items() if 'records' in e['needs']}
    without = {name for name in names if allowances[name] is None}
    assert len(without) > 10
    for name in names:
        row = rows[name]
        if name in without:
            assert row['result'] == 'not judged' and 'exactly 1024' in row['remark'] and row['computed'], name
        else:
            assert row['result'] in ('agrees', 'disagrees') and 'statistical allowance' in row['remark'], name
    # the same without the numbers that disagree
    config = shutil.copytree(invented.config, tmp_path / 'config')
    data = json.loads((config / 'paper_numbers.json').read_text(encoding='utf-8'))
    data['numbers'] = [e for e in data['numbers'] if rows[e['id']]['result'] != 'disagrees']
    (config / 'paper_numbers.json').write_text(json.dumps(data), encoding='utf-8')
    assert run(script, config, tmp_path / 'some', *words) == 0
    table, some = read_table(tmp_path / 'some')
    assert table['counts']['disagrees'] == 0 and {n for n, r in some.items() if r['result'] == 'not judged'} == without


@pytest.mark.parametrize('replicates', [1, 2])
def test_one_or_two_replicates_are_refused(script, tmp_path, capsys, replicates):
    """The records command writes them; a standard deviation at every harmonic needs more."""
    def harmonics(f, K):
        f = F1 * np.arange(1, 128)
        return f, response(f) * np.exp(1j * (0.3 - f))
    digest = hashlib.sha256((CONFIG / 'msre_slab.yaml').read_bytes()).hexdigest()
    short = write_model(tmp_path / 'short', digest)
    model = write_model(tmp_path / 'model', digest, curves=changed_curves(short, harmonics))
    records = tmp_path / 'records'
    assert model_script().main(['records', '--model', str(model), '--out', str(records), '--replicates',
                                str(replicates)]) == 0
    assert run(script, CONFIG, tmp_path / 'out', '--records', records) == 2
    error = capsys.readouterr().err
    assert 'too few replicates' in error and 'Traceback' not in error and not (tmp_path / 'out').exists()


def model_script():
    spec = importlib.util.spec_from_file_location('slab_model', ROOT / 'scripts' / 'msre_void_model.py')
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


@pytest.mark.parametrize('edit', [
    '', 'without a figure', 'no figures', 'empty', 'unknown figure', 'missing curve', 'unknown curve', 'no curves',
    'descending', 'negative', 'zero', 'text', 'one number', 'nan', 'example', 'format', 'not a mapping', 'not yaml'])
def test_both_scripts_take_the_same_readings(script, tmp_path, edit):
    """The model script reads the frequencies of two figures, and yet refuses what this script refuses in any figure."""
    path = own_readings(tmp_path / 'own.yaml')
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    figures = data['figures']
    curves = figures['tm2318_fig03a']['curves']
    match edit:
        case 'without a figure': del figures['tm2318_fig03a']
        case 'no figures': del data['figures']
        case 'empty': figures.clear()
        case 'unknown figure': figures['tm2318_fig3a'] = figures.pop('tm2318_fig03a')
        case 'missing curve': del curves['measured']
        case 'unknown curve': curves['drawn'] = [[0.01, 1.0]]
        case 'no curves': figures['tm2315_fig07'] = dict(pressure_9_psig=[[1180.0, 1.0]])
        case 'descending': curves['measured'].reverse()
        case 'negative': figures['tm2315_fig07']['curves']['pressure_9_psig'][0][1] = -1.0
        case 'zero': curves['measured'][0][0] = 0.0
        case 'text': curves['measured'][0][0] = 'x'
        case 'one number': curves['measured'][0] = [0.01]
        case 'nan': curves['measured'][0][1] = math.nan
        case 'example': data['example'] = 'maybe'
        case 'format': data['format'] = 'msre-void-readings/2'
    text = {'not a mapping': '- 1\n', 'not yaml': 'a: [\n'}.get(edit) or yaml.safe_dump(data)
    path.write_text(text, encoding='utf-8')
    model = model_script()
    if edit in ('', 'without a figure'):
        assert set(script.own_figures(path)[0]) == set(figures)
        label, found = model.reader_frequencies(path, None)
        assert label == 'own' and set(found) == {'tm2318_fig03a', 'kerlin1971_fig13'} & set(figures)
        for name, factor in (('tm2318_fig03a', 1.0), ('kerlin1971_fig13', 2 * math.pi)):
            if name in found:
                assert sorted(found[name]) == pytest.approx(sorted(
                    x / factor for rows in figures[name]['curves'].values() for x, _ in rows), rel=1e-14)
        return
    with pytest.raises(script.InputError) as here:
        script.own_figures(path)
    with pytest.raises(model.UsageError) as there:
        model.reader_frequencies(path, None)
    assert str(here.value) == str(there.value) and str(path) in str(here.value)


def test_readings_are_checked(refused, tmp_path):
    def curve(rows):
        return dict(tm2315_fig07=dict(curves=dict(pressure_9_psig=rows)))
    path = tmp_path / 'own.yaml'
    refused('unknown figure', '--readings', own_readings(path, tm2315_fig99=dict(curves={})))
    refused('must hold maximum_void, minimum_void', '--readings', own_readings(path, tm2315_fig08=dict(curves={})))
    for rows in ([[1200, 1.0], [1180, 1.0]], [[1180, -1.0]], [[0, 1.0]], [], [[1180, math.nan]]):
        refused('finite pairs with positive', '--readings', own_readings(path, **curve(rows)))
    for rows in ([[1180]], [['a', 1.0]], 5):
        refused('lists of pairs', '--readings', own_readings(path, **curve(rows)))
    path.write_text('format: msre-void-readings/1\nexample: maybe\nfigures: {}\n', encoding='utf-8')
    refused('`figures`', '--readings', path)
    path.write_text('format: other/1\n', encoding='utf-8')
    refused('msre-void-readings/1', '--readings', path)
    refused('No such file', '--readings', tmp_path / 'absent.yaml')


def test_two_sources_of_readings_are_refused(tmp_path):
    done = start('--out', tmp_path / 'out', '--readings', CONFIG / 'readings_example.yaml', '--release-041', tmp_path)
    assert done.returncode == 2 and 'not allowed with' in done.stderr and not (tmp_path / 'out').exists()


# ---------------------------------------------------------------------------
# The commands of the manual
# ---------------------------------------------------------------------------
MANUAL = ROOT / 'docs' / 'METHODS.md'
HEADING = 'Rerunning the void-fraction calculations'
K_OF_RUNS = dict(full=(1.023106, 7.3e-5), thin=(1.009985, 7.8e-5))


def printed_commands():
    """The section of the manual, and the lines of its shell blocks in order, with continued lines joined."""
    text = MANUAL.read_text(encoding='utf-8')
    section, = re.findall(rf'(?ms)^### [\d.]+ {HEADING}$(.*?)(?=^##)', text)
    blocks = re.findall(r'(?ms)^( *)```sh\n(.*?)^\1```$', section)
    assert section.count('```') == 2 * len(blocks)                    # no block in another form is overlooked
    lines = '\n'.join(block for _, block in blocks).replace('\\\n', ' ').splitlines()
    return section, [line.strip() for line in lines if line.strip()]


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A small clone with stand-ins: the invented figures, in place of a checkout of v0.4.1, whose own numbers are
    taken out of the list; 8 harmonics in the records in place of 127, whose entry goes too; 16 points on a curve in
    place of 400; and every third point of the two figures that set frequencies of the model. In `brief.py` the model
    script calculates two frequencies only."""
    root = tmp_path / 'clone'
    for name in ('scripts', 'configs/void', 'reactors'):
        (root / name).mkdir(parents=True)
    shutil.copytree(ROOT / 'reactors' / 'MSRE-OpenMC_c3', root / 'reactors' / 'MSRE-OpenMC_c3')
    for name in INPUT_FILES:
        shutil.copy(CONFIG / name, root / 'configs' / 'void' / name)
    shutil.copy(SCRIPT, root / 'scripts')

    def shorten(source, target, changes):
        text = source.read_text(encoding='utf-8')
        for old, new in changes.items():
            assert text.count(old) == 1, f'{source.name}: {old}'
            text = text.replace(old, new)
        target.write_text(text, encoding='utf-8')
    model, slab = ROOT / 'scripts' / 'msre_void_model.py', root / 'configs' / 'void' / 'msre_slab.yaml'
    shorten(model, root / 'scripts' / model.name, {
        'np.geomspace(1.5e-3, 1.0, 400)': 'np.geomspace(1.5e-3, 1.0, 16)'})
    shorten(model, root / 'scripts' / 'brief.py', {
        'short = sorted(set(own_frequencies()).union(*read.values()))': 'short = own_frequencies()[:2]',
        'long = sorted(set(short + curve_frequencies()))': 'long = short'})
    shorten(slab, slab, {'\n  harmonics: 127\n': '\n  harmonics: 8\n'})
    for name in ('tm2318_fig03a', 'kerlin1971_fig13'):
        monkeypatch.setitem(FIGURES, name, {k: (*c[:5], c[5][::3]) for k, c in FIGURES[name].items()})
    slab.write_text(write_release(tmp_path / 'tag', slab.read_text(encoding='utf-8'), order=-1), encoding='utf-8')
    numbers = root / 'configs' / 'void' / 'paper_numbers.json'
    data = json.loads(numbers.read_text(encoding='utf-8'))
    data['numbers'] = [e for e in data['numbers'] if e['class'] != 'readings' and e['id'] != 'records.harmonics']
    numbers.write_text(json.dumps(data), encoding='utf-8')
    return root


def test_the_printed_commands_run_in_order(clone, tmp_path):
    """A reader who types the commands of the manual never sees exit code 2, and no number disagrees.

    The commands come from the text. Added are the coarsest mesh and four processes to `run`, and 32 replicates to
    `records`; a model that no later command reads has two frequencies. OpenMC is not started: its two results are small
    files under the names that it would give them. So this test shows that the commands fit each other, and no number of
    the model."""
    h5py = pytest.importorskip('h5py')
    section, lines = printed_commands()
    environment = os.environ | dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    done, tables = Counter(), {}

    def python(script, *words):
        command = words[0] if script.endswith('model.py') else 'numbers'
        words = list(words)
        out = words[words.index('--out') + 1]
        if command == 'run' and sum(out in shlex.split(line) for line in lines) == 1:
            script = script.replace('msre_void_model.py', 'brief.py')
        for option, value in {'run': {'--cells': '32', '--jobs': '4'}, 'records': {'--replicates': '32'}}.get(
                command, {}).items():
            if option in words:
                words[words.index(option) + 1] = value
            else:
                words += [option, value]
        ended = subprocess.run([sys.executable, script, *words], cwd=clone, env=environment, capture_output=True,
                               text=True, timeout=120)
        # the checks of `run` may exceed their limit on this mesh, which is exit code 1
        coarse = command == 'run' and '--checks' in words and 'check mesh: largest' in ended.stdout
        assert ended.returncode in ((0, 1) if coarse else (0,)), f'{script} {" ".join(words)}\n{ended.stderr}'
        done[' '.join(words[:2]) if command == 'coefficient' else command] += 1
        if command == 'numbers':
            data, rows = read_table(clone / out)
            assert data['counts']['disagrees'] == 0 and data['counts']['agrees'] > 400
            tables[frozenset(word for word in words if word.startswith('--'))] = rows

    for line in lines:
        words = shlex.split(line)
        if words[0] == '.venv/bin/python':
            python(*words[1:])
        elif words[:3] == ['git', 'worktree', 'add']:
            assert words[4:] == ['v0.4.1']
            shutil.copytree(tmp_path / 'tag', clone / words[3])
        elif found := re.fullmatch(r'\(cd (\S+) && \S+/bin/openmc\)', line):
            folder = clone / found[1]
            assert {p.name for p in folder.iterdir()} >= {'geometry.xml', 'materials.xml', 'settings.xml'}
            batches, = re.findall(r'<batches>(\d+)</batches>', (folder / 'settings.xml').read_text(encoding='utf-8'))
            with h5py.File(folder / f'statepoint.{batches}.h5', 'w') as data:
                data['k_combined'] = np.array(K_OF_RUNS[folder.name])
            done['openmc'] += 1
        else:
            assert re.fullmatch(r'export OPENMC_CROSS_SECTIONS=\S+', line), f'unknown command: {line}'
    assert set(done) == {'run', 'records', 'numbers', 'coefficient decks', 'coefficient read', 'openmc'}
    assert '`--coefficient`' in section
    python('scripts/msre_void_numbers.py', '--out', 'out/last', '--coefficient', 'out/coefficient.json')
    assert tables[frozenset({'--out', '--coefficient'})]['coefficient.ours']['result'] == 'agrees'
    # model and records were taken together, both without the figures and with a model made for their frequencies
    both = {'--out', '--model', '--records'}
    first, rows = tables[frozenset(both)], tables[frozenset(both | {'--release-041'})]
    for table in (first, rows):
        shown = [row for row in table.values() if row['class'] == 'records']
        assert len(shown) > 100 and all(row['result'] == 'not judged' and row['computed'] for row in shown)
    # with every option but the coefficient nothing else is missing: the model has the frequencies of the figures
    assert [name for name, row in rows.items() if row['result'] == 'input missing'] == ['coefficient.ours']
