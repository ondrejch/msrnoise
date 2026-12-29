"""Tests of scripts/salt_speed_numbers.py and of its list of printed numbers, configs/salt_speed/paper_numbers.json.

The expected values come from this file and not from the script:

* the tables of the paper are typed in below, and every share is worked out again from its count;
* the exact test for two counts is summed again, and both sides of every bound are found with it;
* the results that the script reads are invented here, record by record, so that their counts are those of the paper;
  the numbers of the text that need the records are found by plain loops;
* the rate at which a whole table has a row outside comes from a small fixed simulation of pairs of tables, in which
  each side sets its thresholds on calibration records of its own.

No record of the model is simulated, and the guard below refuses the random numbers of salt_speed_model.py.
"""
import copy
import csv
import importlib.util
import json
import math
import re
import statistics
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.special
import scipy.stats

ROOT = Path(__file__).resolve().parents[1]
SCRIPT, LIST = ROOT/'scripts'/'salt_speed_numbers.py', ROOT/'configs'/'salt_speed'/'paper_numbers.json'


def load_script():
    """The script as a module; its folder is on the path meanwhile, as when it is started from the command line."""
    spec = importlib.util.spec_from_file_location('salt_speed_numbers_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPT.parent))
    return module


sn = load_script()

SETS = ('1g-C1', '1g-C2', '1g-C3', '2g-C1', '2g-C2', '2g-C3')
SLIPS = {'slip-1': 1, 'slip-2': 2, 'slip-5': 5, 'slip-10': 10, 'slip-20': 20}
CASES = [(d, s) for d in SETS for s in SLIPS]
SEED = {'quick': [20261228, 1], 'full': [20261228, 2]}
INSIDE, OUTSIDE, BESIDE, MISSING = ('inside the allowance', 'outside the allowance', 'beside, not judged',
                                    'input missing')
SENTENCES = [
    'All records are simulated and Gaussian, from the same linear model as the fit: those of the sets fixed and '
    'averaged on its mesh, all others on one twice as fine. The analyst knows the noise, the detectors, and the '
    'reactor exactly, and the source is white.',
    'The fitted speed is limited to 10 to 40 cm/s and the level to 0.1 to 10, by choice, while the second bubble '
    'class moves at up to 60 cm/s. At the end of the range an interval is narrow because the range ends.',
    'On a plant the check would also respond to every other misfit, and an alarm does not name its cause.',
    'The two studies use different random records. A row inside the allowance does not show that they are equal.']

# The paper's table for one bubble speed: records of 1000 (central, conformal) and of 200 (fixed speed), then the
# percentages by five ranges of the speed.
ONE_SPEED = {
    '1g-C1': (900, 908, 177, 92, 92, 89, 91, 87), '1g-C2': (900, 901, 178, 91, 90, 90, 92, 88),
    '1g-C3': (896, 897, 177, 91, 85, 91, 88, 93), '2g-C1': (904, 912, 182, 91, 94, 91, 87, 90),
    '2g-C2': (910, 902, 184, 92, 91, 91, 90, 91), '2g-C3': (901, 895, 167, 87, 90, 90, 91, 92)}
ALARMS = dict(zip(SETS, (64, 46, 59, 35, 52, 59)))
RESOLVED = dict(zip(SETS, (309, 878, 1000, 263, 882, 1000)))
AVERAGED = {'1g-C3': 112, '2g-C3': 101}
# The table for two speeds, a row per slip: covered, percent found, limit, unseen, and covered after the check.
TWO_SPEEDS = {
    '1g-C1': ((374, 4.8, 5.3, 121, 355), (288, 5.4, 5.6, 204, 269), (151, 6.8, 15.2, 323, 143),
              (93, 12.0, 20.2, 356, 84), (44, 34.4, 51.0, 290, 38)),
    '1g-C2': ((234, 5.0, 5.5, 251, 224), (73, 7.4, 6.4, 392, 71), (5, 7.8, 19.4, 457, 4),
              (0, 22.8, 33.9, 386, 0), (2, 58.4, 74.9, 208, 0)),
    '1g-C3': ((22, 12.8, 13.7, 416, 20), (2, 24.0, 29.7, 380, 0), (0, 33.2, 41.7, 334, 0),
              (0, 44.0, 48.8, 280, 0), (0, 81.2, None, 94, 0)),
    '2g-C1': ((405, 4.8, 5.4, 90, 386), (309, 4.0, 5.9, 181, 299), (165, 4.8, 9.2, 315, 161),
              (93, 11.4, 21.7, 354, 89), (61, 33.2, 55.2, 284, 50)),
    '2g-C2': ((216, 6.2, 7.4, 260, 209), (87, 5.8, 9.5, 387, 84), (10, 9.0, 19.0, 447, 8),
              (2, 24.0, 35.1, 379, 1), (0, 61.0, 77.7, 195, 0)),
    '2g-C3': ((14, 11.0, 15.0, 433, 12), (1, 20.6, 33.0, 396, 1), (0, 36.4, 40.7, 318, 0),
              (0, 42.2, 49.7, 289, 0), (1, 78.8, None, 106, 0))}
TWO_SPEEDS = {(d, s): (k, round(5*found), limit, unseen, after)
              for d, rows in TWO_SPEEDS.items() for s, (k, found, limit, unseen, after) in zip(SLIPS, rows)}
WITHIN = dict(zip(SETS, ((79, 266), (116, 256), (175, 258), (70, 247), (103, 225), (167, 260))))
JUDGED_LIMITS = [(d, 'slip-10') for d in SETS] + [(d, 'slip-20') for d in SETS if d[3:] != 'C3']
MEDIAN_SD = dict(zip(SETS, ('0.077', '0.027', '0.0084', '0.083', '0.026', '0.0078')))
OTHERS = {'near': (734, 814), 'end/1': (33, 98), 'end/5': (445, 586), 'end/away': (5686, 6276),
          'top/one': (57, 6000), 'top/two': (125, 12407)}


def paper_counts():
    """Every single count and every sum of the paper, but not those by ranges of the speed: they are not printed."""
    out = dict(OTHERS)
    for d, (central, conformal, fixed, *_ranges) in ONE_SPEED.items():
        out |= {f'central/{d}': (central, 1000), f'conformal/{d}': (conformal, 1000), f'fixed/{d}': (fixed, 200),
                f'resolved/{d}': (RESOLVED[d], 1000), f'alarm/{d}': (ALARMS[d], 1000), f'within/{d}': WITHIN[d]}
    out |= {f'averaged/{d}': (k, 400) for d, k in AVERAGED.items()}
    for (d, s), (covered, found, _limit, unseen, after) in TWO_SPEEDS.items():
        out |= {f'covered/{d}/{s}': (covered, 500), f'found/{d}/{s}': (found, 500),
                f'unseen/{d}/{s}': (unseen, 500 - covered), f'after/{d}/{s}': (after, 500 - found)}
    for name in ('central', 'conformal', 'fixed', 'alarm', 'covered', 'found', 'unseen', 'after'):
        rows = [v for k, v in out.items() if k.startswith(name + '/')]
        out[f'sum/{name}'] = tuple(map(sum, zip(*rows)))
    return out


COUNTS = paper_counts()


# ---- nothing is drawn from the model ----
@pytest.fixture(autouse=True)
def no_records(monkeypatch):
    """The published comparison rests on records that are drawn once. No test may draw one, not even by mistake."""
    def refuse(*args, **kw):
        raise AssertionError('a test asked for random numbers of the model')
    monkeypatch.setattr(sn.model, 'generator', refuse)
    monkeypatch.setattr(sn.model, '_record', refuse)
    monkeypatch.setattr(sn.model, 'run', refuse)


# ---- the list ----
@pytest.fixture(scope='module')
def listed():
    return json.loads(LIST.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def by_id(listed):
    return {e['id']: e for e in listed['entries']}


def digits(text):
    """The place of the last digit, as a power of ten."""
    mantissa, _, power = text.partition('e')
    return int(power or 0) - len(mantissa.partition('.')[2])


def rounds_to(value, text):
    return abs(value - float(text)) <= 0.5000001*10.0**digits(text)


def exact_interval(k, n):
    ci = scipy.stats.binomtest(k, n).proportion_ci(0.95, method='exact')
    return 100.0*k/n, 100.0*ci.low, 100.0*ci.high


def test_every_entry_has_a_name_a_class_a_place_and_a_value(listed):
    entries = listed['entries']
    assert listed['format'] == 1 and len({e['id'] for e in entries}) == len(entries) == 338
    place = re.compile(r'Abstract|(Table|Figure|Section) \d(\.\d)?')
    needed, other = {'id', 'class', 'place', 'text'}, {'also_in', 'note'}
    for e in entries:
        assert all(isinstance(e[k], str) and e[k].strip() for k in needed), e
        assert all(place.fullmatch(p) for p in (e['place'], *e.get('also_in', ()))), e
        assert e['place'] not in e.get('also_in', ()), e
        if e['class'] in ('count', 'sum'):
            assert set(e) - needed - other - {'percent'} == {'k', 'n'} and 0 <= e['k'] <= e['n'] > 0, e
        else:
            assert e['class'] in ('setting', 'curve', 'mean', 'reading'), e
            assert e['values'] and all(math.isfinite(float(v)) for v in e['values']), e
            more = {'values'} | ({'standard_error'} if e['id'].startswith('limit/') and e['class'] == 'mean' else set())
            assert set(e) - needed - other - {'rule'} == more, e
    assert [e['id'] for e in entries if 'rule' in e] == ['longer records/longest/C3']
    assert set(listed['classes']) == {'setting', 'curve', 'count', 'sum', 'mean', 'reading'}
    assert all(e['place'] and e['text'] and e['reason'] for e in listed['not_listed'])


def test_the_judged_rows(by_id):
    """194 single counts, 8 sums, and 16 means, no more and no fewer, each with the numbers of the paper."""
    counts = {k: (e['k'], e['n']) for k, e in by_id.items() if e['class'] in ('count', 'sum')}
    ranges = {f'speed/{d}/{i}' for d in SETS for i in range(1, 6)}
    assert set(counts) == set(COUNTS) | ranges and {k: v for k, v in counts.items() if k not in ranges} == COUNTS
    assert {k for k, e in by_id.items() if e['class'] == 'sum'} == {k for k in COUNTS if k.startswith('sum/')}
    for d in SETS:
        rows = [counts[f'speed/{d}/{i}'] for i in range(1, 6)]
        assert [round(100*k/n) for k, n in rows] == list(ONE_SPEED[d][3:])
        assert tuple(map(sum, zip(*rows))) == counts[f'central/{d}']
    means = {k: e for k, e in by_id.items() if e['class'] == 'mean'}
    assert set(means) == {f'median sd/{d}' for d in SETS} | {f'limit/{d}/{s}' for d, s in JUDGED_LIMITS}
    assert all(by_id[f'median sd/{d}']['values'] == by_id[f'standard error/{d}']['values'] == [v]
               for d, v in MEDIAN_SD.items())
    limits = {f'limit/{d}/{s}': [str(row[2])] for (d, s), row in TWO_SPEEDS.items() if row[2] is not None}
    assert {k: e['values'] for k, e in by_id.items() if re.fullmatch('limit/.*/slip-.*', k)} == limits
    assert all(1.5 < means[k]['standard_error'] < 4.0 for k in means if k.startswith('limit/'))
    number = [sum(e['class'] == c for e in by_id.values()) for c in ('count', 'sum', 'mean')]
    assert number == [194, 8, 16]


def test_printed_percentages_follow_from_their_counts(by_id):
    """In the paper's rounding; an interval is that of Clopper and Pearson."""
    assert sum('percent' in e for e in by_id.values()) == 98
    for e in by_id.values():
        for value, text in zip(exact_interval(e['k'], e['n']), e['percent']) if 'percent' in e else ():
            assert rounds_to(value, text), (e['id'], value, text)


def numerals(text):
    """The numbers in a text; words for small ones count too."""
    for word, number in zip('one two four five six eight ten twice all'.split(), '1 2 4 5 6 8 10 2 1000'.split()):
        text = re.sub(rf'\b{word}\b', f'{word} {number}', text)
    return [float(v) for v in re.findall(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?', text)]


def test_every_value_stands_in_the_printed_text(by_id):
    """An entry says in words what it compares, so a value that is changed alone does not go unseen."""
    for e in by_id.values():
        shown = numerals(e['text'].replace(' to -', ' to minus -'))
        want = e['values'] if 'values' in e else e.get('percent', [])
        for k, n in re.findall(r'(\d+) of (\d+)', e['text']) if 'k' in e else ():
            assert (int(k), int(n)) == (e['k'], e['n']), e['id']
        for v in want:
            assert any(abs(abs(float(v)) - abs(s)) < 1e-9*abs(s) + 1e-12 for s in shown), (e['id'], v, shown)


# ---- the rule for two counts ----
def fisher(k1, n1, k2, n2):
    """The two-sided exact test: the tables that are no more probable than the one found."""
    x = np.arange(max(0, k1 + k2 - n2), min(n1, k1 + k2) + 1)
    cells = x, n1 - x, k1 + k2 - x, n2 - k1 - k2 + x
    ways = sum(scipy.special.gammaln(np.add(v, 1.0)) for v in cells)
    weight = np.exp(ways.min() - ways)
    return weight[weight <= weight[k1 - x[0]]*(1.0 + 1e-7)].sum()/weight.sum()


def test_the_exact_test_of_this_file():
    """The gamma functions above against whole numbers."""
    for k1, n1, k2, n2 in ((9, 20, 2, 15), (0, 30, 7, 25), (167, 200, 184, 200), (450, 500, 405, 500)):
        ways = {x: math.comb(n1, x)*math.comb(n2, k1 + k2 - x) for x in range(n1 + 1) if 0 <= k1 + k2 - x <= n2}
        want = sum(w for w in ways.values() if w <= ways[k1])/math.comb(n1 + n2, k1 + k2)
        assert fisher(k1, n1, k2, n2) == pytest.approx(want, rel=1e-9)


def inside(k1, n1, k2, n2, level):
    """1 point, but no more than half of the paper's share or of its distance to 100 %; else the exact test."""
    share, other = Fraction(k1, n1), Fraction(k2, n2)
    return abs(share - other) <= min(Fraction(1, 100), share/2, (1 - share)/2) or fisher(k1, n1, k2, n2) >= level


ONE, SUM = 0.004/194, 0.004/8
ONE_SET, SUM_SET = 1.0e-6, 1.0e-5            # for a count that also depends on a threshold set on calibration records
WITH_THRESHOLD = ('conformal', 'alarm', 'found', 'unseen', 'after', 'within')


def level_of(key):
    """The level at which a row is judged: a sum or a single count, with or without such a threshold."""
    measure = key.removeprefix('sum/').split('/')[0]
    return {(False, False): ONE, (False, True): ONE_SET, (True, False): SUM, (True, True): SUM_SET}[
        key.startswith('sum/'), measure in WITH_THRESHOLD]


def last_inside(k1, n1, n2, level, sign):
    """The last count inside, above or below the paper's share, or None if there is none outside."""
    a, b = round(k1*n2/n1), n2 if sign > 0 else 0                              # the rule changes once on each side
    if inside(k1, n1, b, n2, level):
        return None
    while abs(b - a) > 1:
        m = (a + b)//2
        a, b = (m, b) if inside(k1, n1, m, n2, level) else (a, m)
    return a


@pytest.mark.parametrize('k1, n1, n2, level', [
    (450, 500, 500, ONE), (250, 500, 500, ONE), (24, 500, 500, ONE), (2, 500, 500, ONE), (0, 500, 500, ONE),
    (0, 334, 351, ONE), (1000, 1000, 1000, ONE), (900, 1000, 1000, ONE), (167, 200, 200, ONE), (33, 98, 70, ONE),
    (95, 95, 80, ONE), (734, 814, 610, ONE), (5686, 6276, 4700, ONE), (57, 6000, 6000, ONE), (125, 12407, 12350, ONE),
    (250, 500, 500, ONE_SET), (24, 500, 500, ONE_SET), (0, 334, 351, ONE_SET), (901, 1000, 1000, ONE_SET),
    (3566, 15000, 15000, SUM_SET), (315, 6000, 6000, SUM_SET), (5411, 6000, 6000, SUM),
    (315, 6000, 6000, SUM), (1065, 1200, 1200, SUM), (2652, 15000, 15000, SUM)])
def test_both_sides_of_the_bound_for_two_counts(k1, n1, n2, level):
    """The first count outside, above and below, is where the exact rule puts it."""
    start, bounds = round(k1*n2/n1), 0
    assert inside(k1, n1, start, n2, level) and sn.compare_counts(k1, n1, start, n2, level)
    for sign, end in ((1, n2), (-1, 0)):
        a = last_inside(k1, n1, n2, level, sign)
        if a is None:
            assert sn.compare_counts(k1, n1, end, n2, level)
            continue
        assert [sn.compare_counts(k1, n1, a + sign*i, n2, level) for i in (-1, 0, 1, 2)
                if 0 <= a + sign*i <= n2] == [True, True, False, False][:3 + (0 <= a + 2*sign <= n2)]
        assert not sn.compare_counts(k1, n1, end, n2, level)
        bounds += 1
    assert bounds == 2 - (k1 in (0, 1000, 95, 2, 24) and (k1 in (0, n1) or inside(k1, n1, 0, n2, level)))


def test_every_row_is_judged_at_its_own_level(monkeypatch, by_id):
    """All 202 rows go through the table with the last count inside and the first outside, above and below. The levels
    are told apart: at that of a sum many single counts would be outside earlier."""
    words, checked = {}, {}
    for sign in (1, -1):
        last = {k: last_inside(e['k'], e['n'], e['n'], level_of(k), sign)
                for k, e in by_id.items() if e['class'] in ('count', 'sum')}
        last = {k: a for k, a in last.items() if a is not None}
        for step, want in ((0, INSIDE), (sign, OUTSIDE)):
            there = {k: (a + step, by_id[k]['n']) for k, a in last.items()}
            words = count_words(monkeypatch, [by_id[k] for k in there], there)
            assert {k: w for k, w in words.items() if w != want} == {}, (sign, step)
        for k, a in last.items():
            others = {last_inside(by_id[k]['k'], by_id[k]['n'], by_id[k]['n'], v, sign)
                      for v in (ONE, ONE_SET, SUM, SUM_SET) if v != level_of(k)}
            checked.setdefault((k.split('/')[0], k.startswith('sum/') and k), []).append(a not in others)
    assert all(any(v) for v in checked.values()), checked           # every kind of row has one that tells all levels


def count_words(monkeypatch, entries, there):
    """The words of rows for counts alone; ``there[id]`` is the count of the calculation."""
    paper = simple_table(monkeypatch)
    results = sn.Results()
    results.mode, paper.entries = 'full', entries
    monkeypatch.setattr(results, 'count', there.get)
    monkeypatch.setattr(sn, 'total', lambda source, measure: there.get(f'sum/{measure}'))
    return {r['id']: r['word'] for r in sn.make_rows(paper, results)}


def simple_table(monkeypatch):
    """The list, and a table without settings, curves, and readings."""
    for name in ('settings_numbers', 'curve_numbers', 'count_readings'):
        monkeypatch.setattr(sn, name, lambda *args: {})
    monkeypatch.setattr(sn, 'record_readings', lambda results: ({}, {}))
    return sn.Paper()


def test_the_allowance_near_nothing_and_near_everything():
    """With so many records that chance plays no part, only the allowed distance is left."""
    n = 10**8
    for share, allowed in ((0.5, 0.01), (0.03, 0.01), (0.02, 0.01), (0.01, 0.005), (0.001, 0.0005), (0.0, 0.0)):
        for a, sign in ((share, 1), (share, -1), (1.0 - share, 1), (1.0 - share, -1)):
            k, step = round(a*n), round(allowed*n)
            assert sn.compare_counts(k, n, k + sign*step, n, ONE)
            if 0 <= k + sign*(step + n//2000) <= n:
                assert not sn.compare_counts(k, n, k + sign*(step + n//2000), n, ONE), (a, sign)


def test_what_a_row_can_show():
    """5 points in a sum and 20 points in a count of 500 are outside; 0.9 points are inside, but for the two rows within
    2 % of nothing, where the allowance is half of the share and the exact test decides."""
    outside = {('top/one', -1), ('top/two', -1), ('top/two', 1)}
    for key, (k, n) in COUNTS.items():
        for sign in (1, -1):
            level, near = level_of(key), k + sign*round(0.009*n)
            if 0 <= near <= n:
                assert sn.compare_counts(k, n, near, n, level) == ((key, sign) not in outside), key
            far = k + sign*math.ceil((0.05 if key.startswith('sum/') else 0.2)*n)
            if (key.startswith('sum/') or key.startswith(('covered/', 'found/'))) and 0 <= far <= n:
                assert not sn.compare_counts(k, n, far, n, level), key


def test_within_the_last_printed_digit():
    for value, text, more, want in (
            (0.0774, '0.077', 0, True), (0.0775, '0.077', 0, True), (0.07751, '0.077', 0, False),
            (0.0765, '0.077', 0, True), (0.07649, '0.077', 0, False), (1.0549, '1.0', 0, False),
            (1.049, '1.0', 0, True),
            (1.049, '1', 0, True), (1.51, '1', 0, False), (6.4e7, '6e7', 0, True), (6.6e7, '6e7', 0, False),
            (0.12e6, '1e5', 0, True), (-0.0084, '-0.008', 0, True), (0.008, '-0.008', 0, False),
            (141.51, '142', 0, True), (141.49, '142', 0, False), (0.080, '0.077', 0.0025, True),
            (0.0801, '0.077', 0.0025, False), (20.2 + 5.04, '20.2', 5.0, True), (20.2 + 5.06, '20.2', 5.0, False)):
        assert sn.near(value, text, more) is want or sn.near(value, text, more) == want, (value, text)


def test_small_statistics():
    x = np.random.default_rng(5).normal(size=200)
    middle, lo, hi = sn.median_interval(x)
    order, below = sorted(x), [0.0]
    for i in range(200):
        below.append(below[-1] + math.comb(200, i)/2**200)                 # below[i]: fewer than i of 200 coins
    rank = next(i for i in range(200) if below[i + 1] >= 0.025)
    assert middle == pytest.approx(statistics.median(order)) and (lo, hi) == (order[rank - 1], order[200 - rank])
    for v in ([0.05, 0.07, 0.2, 0.9], list(np.random.default_rng(6).uniform(0.05, 1.0, 100)), [0.5]*3):
        mean = 100*statistics.fmean(v) + 200*statistics.stdev(v)/math.sqrt(len(v))
        assert mean - 1e-6 <= sn.limit_percent(v) < mean + 0.1 and sn.limit_percent(v) == round(sn.limit_percent(v), 1)
    for k, n in ((0, 20), (20, 20), (7, 98), (900, 1000)):
        assert sn.share_interval(k, n) == pytest.approx(exact_interval(k, n), abs=1e-8)


# ---- invented results with the paper's counts ----
CURVES = {      # per data set, read off the paper: one detector, above 3 rad/s in percent, unknown smooth spectrum,
    # background unknown, known, and independent, shifts at a spread of 5 % and 10 %, limits for 1 and 64 records
    '1g-C1': (6.2, 0.03, 4.5, 8.0, 5.4, 1.2, 0.03, 0.13, 0.05, 0.07),
    '1g-C2': (4.9, 0.11, 2.6, 60.0, 45.0, 2.1, 0.30, 1.2, 0.06, 0.13),
    '1g-C3': (3.2, 3.1, 1.12, 79.0, 55.0, 6.26, 2.1, 8.3, 0.13, 0.99),
    '2g-C1': (9.5, 0.01, 4.1, 7.6, 5.5, 1.2, -0.02, 0.1, 0.05, 0.07),
    '2g-C2': (5.0, 0.09, 2.7, 70.0, 50.0, 2.2, -0.28, 1.1, 0.06, 0.13),
    '2g-C3': (3.3, 4.3, 1.1, 142.0, 76.0, 6.9, 2.3, -9.2, 0.15, 0.97)}
SIGNALS = {'1g': (0.0194, 0.00179), '2g': (0.0266, 0.00273)}         # at 0.3 rad/s and at 0.2344 Hz


def own_counts(q, thresholds, on=None):
    """The counts of a set by a plain loop."""
    names = ('records covered conformal interval_not_above found wrong unseen not_found covered_after at_highest_u '
             'at_lowest_u at_highest_s at_lowest_s').split()
    out = dict.fromkeys(names, 0)
    for i, v in enumerate(q['v']):
        if on is not None and not on[i]:
            continue
        holds, found = 0.05 <= v <= 0.95, q['T'][i] > thresholds['check']
        for name, yes in zip(names, (
                True, holds, q['score'][i] <= thresholds['conformal'], v >= 0.05, found, not holds,
                not holds and not found, not found, holds and not found,
                q['at_u'][i] == 1, q['at_u'][i] == -1, q['at_s'][i] == 1, q['at_s'][i] == -1)):
            out[name] += bool(yes)
    return out


def spread_out(k, n):
    """``k`` of ``n`` flags, evenly spread."""
    return [(i + 1)*k//n > i*k//n for i in range(n)]


def one_speed_u(numbers):
    """Speeds with given numbers in the five ranges, evenly spread in ln u."""
    edges = [10.0*4.0**(i/5) for i in range(6)]
    return [edges[i]*4.0**((j + 0.5)/(5*n)) for i, n in enumerate(numbers) for j in range(n)]


def wrong_flags(name, u, wrong):
    """``wrong`` flags; near the ends of the range more of them in C1, as in the paper."""
    d = [min(math.log(v/10.0), math.log(40.0/v)) for v in u]
    out = [False]*len(u)
    if name.endswith('C1'):
        for lo, hi, rate in ((0.0, 0.01, 0.66), (0.01, 0.05, 0.155)):
            on = [i for i in range(len(u)) if lo <= d[i] < hi]
            for i, yes in zip(on, spread_out(min(round(rate*len(on)), wrong - sum(out)), len(on)) if on else ()):
                out[i] = yes
    rest = [i for i in range(len(u)) if not out[i] and (d[i] >= 0.05 or not name.endswith('C1'))]
    for i, yes in zip(rest, spread_out(wrong - sum(out), len(rest))):
        out[i] = yes
    return out


def limit_values(percent, standard_error, n):
    """``n`` detection rates of at least 5 % whose limit is ``percent``, with this standard error in points."""
    sd = standard_error*math.sqrt(n)
    mean = percent - 0.05 - 2.0*standard_error
    for high in range(n - 1, 0, -1):                                # high ones, the others low
        a = sd*math.sqrt((n - 1)/n)
        low, top = mean - a*math.sqrt(high/(n - high)), mean + a*math.sqrt((n - high)/high)
        if low >= 5.0 and top <= 100.0:
            return [top/100.0]*high + [low/100.0]*(n - high)
    raise AssertionError((percent, standard_error))


def records(u, scores, alarms, at_u, seconds=None, sd=None, median=None, order=None):
    """The values per record as in a result file; ``order`` mixes the records."""
    n = len(u)
    fit = [40.0 if a == 1 else min(39.9, w) for a, w in zip(at_u, seconds or u)]
    q = dict(u=u, s=[1.0]*n, second_u=seconds or u, second_share=[0.0]*n if seconds is None else
             [1.0/(1.0 + 1.5*(0.05/0.08)**6*(w/v)**2) for v, w in zip(u, seconds)],
             v=[0.5 + (0.5 if i % 2 else -0.5)*e for i, e in enumerate(scores)], score=scores, fit_u=fit, fit_s=[1.0]*n,
             at_u=at_u, at_s=[0]*n, median_lnu=median or [math.log(v) for v in fit],
             T=[3.0 + 0.001*i if a else 1.0 for i, a in enumerate(alarms)])
    if sd:
        q['sd_lnu'] = sd
    order = np.random.default_rng(3).permutation(n) if order is None else order
    return {k: [v[i] for i in order] for k, v in q.items()}


def numbers_within():
    """How many of the 500 second classes move at 40 cm/s or less; 12407 together."""
    out = {(d, s): 490 - 11*SLIPS[s] + SLIPS[s]**2//10 for d, s in CASES}
    out |= {(d, 'slip-20'): WITHIN[d][1] for d in SETS}
    free = [c for c in CASES if c[1] != 'slip-20']
    while (left := 12407 - sum(out.values())):
        for c in free[:abs(left)]:
            out[c] += 1 if left > 0 else -1
    return out


NUMBERS_WITHIN = numbers_within()


def two_speed_case(name, slip, top):
    """500 records with two speeds: the paper's counts of covered, found, unseen, and of the second class within."""
    covered, found, _limit, unseen, after = TWO_SPEEDS[name, slip]
    s, within = SLIPS[slip], NUMBERS_WITHIN[name, slip]
    kinds = [(True, True)]*(covered - after) + [(False, True)]*(500 - covered - unseen)         # (covered, found)
    quiet = [(True, False)]*after + [(False, False)]*unseen
    seen_within = WITHIN[name][0] if s == 20 else round(found*within/500)
    kinds = kinds[:seen_within] + quiet[:within - seen_within] + kinds[seen_within:] + quiet[within - seen_within:]
    u = [10.0*((40.0 - s)/10.0)**((i + 0.5)/within) for i in range(within)]
    u += [(40.0 - s)*(40.0/(40.0 - s))**((i + 0.5)/(500 - within)) for i in range(500 - within)]
    more = {('2g-C1', 'slip-1'): 11}.get((name, slip), 0)                    # wrong ones in the conformal interval
    low = {('2g-C1', 'slip-1'): 14}.get((name, slip), 3)                    # intervals below the salt speed
    scores, sign, wrong = [], [], 0
    for holds, _found in kinds:
        wrong += not holds
        scores.append(0.4 if holds else 0.905 if wrong <= more else 0.98)
        sign.append(1 if holds or wrong <= low else -1)
    at_u = [1 if i < top else 0 for i in range(within)] + [int(i % 10 < 9) for i in range(500 - within)]
    seconds = [v + s for v in u]
    offset = {'C1': 0.08, 'C2': 0.03, 'C3': 0.006}[name[3:]]*(1.1 if name[0] == '1' else 0.9)*s/20.0
    median = [min(math.log(w), math.log(40.0)) - offset + 0.002*(i % 7 - 3) for i, w in enumerate(seconds)]
    order = np.random.default_rng(4).permutation(500)
    q = records(u, scores, [f for _c, f in kinds], at_u, seconds, median=median, order=order)
    q['v'] = [0.5 + 0.5*sign[i]*scores[i] for i in order]
    return q


def invented_result(name, by_id, errors):
    """A result file of the full version for one data set, with the counts of the paper."""
    central, conformal, fixed, *_ = ONE_SPEED[name]
    rows = [(by_id[f'speed/{name}/{i}']['k'], by_id[f'speed/{name}/{i}']['n']) for i in range(1, 6)]
    power = 0.9 if conformal >= central else 1.1                    # the 1800th smallest score is 0.9**power
    sets = {}

    scores = [(i/2000)**power for i in range(1, 2000)]
    u = [10.0*4.0**((i + 0.5)/1999) for i in range(1999)]
    good, bad = [v for v in scores if v <= 0.9], [v for v in scores if v > 0.9]
    mix = iter(np.random.default_rng(8).permutation(good).tolist()), iter(bad)
    q = records(u, [next(mix[w]) for w in wrong_flags(name, u, len(bad))], [False]*1999, [0]*1999)
    q['T'] = [i/1000 for i in np.random.default_rng(9).permutation(np.arange(1, 2000)).tolist()]
    sets['calibration'] = dict(values=q)
    thresholds = dict(conformal=(1800/2000)**power, check=1.9)

    u, wrong = one_speed_u([n for _k, n in rows]), []
    for i, (k, n) in enumerate(rows):
        start = sum(n for _k, n in rows[:i])
        wrong += wrong_flags(name, u[start:start + n], n - k)
    left = {True: max(conformal - central, 0), False: max(central - conformal, 0)}      # between the two thresholds
    scores = []
    for w in wrong:
        between, left[w] = left[w] > 0, left[w] - 1
        scores.append((0.905 if between else 0.98) if w else (0.895 if between else 0.4))
    top = dict(zip(SETS, (21, 10, 1, 20, 4, 1)))[name]
    at_u = [1 if i >= 1000 - top else 0 for i in range(1000)]
    sd = [None if a else 0.04 if yes else 0.08 for a, yes in zip(at_u, spread_out(RESOLVED[name], 1000))]
    sets['control'] = dict(values=records(u, scores, spread_out(ALARMS[name], 1000), at_u, sd=sd),
                           limit=limit_values(5.4 if name[0] == '2' else 5.2, 0.001, 200))
    middle = float(MEDIAN_SD[name])
    sets['fixed'] = dict(values=records([20.0]*200, [0.4]*fixed + [0.98]*(200 - fixed), spread_out(10, 200), [0]*200,
                                        sd=[middle*(1.0 + 0.0005*(i - 99.5)) for i in range(200)]))
    for s in SLIPS:
        nr = CASES.index((name, s))
        percent = TWO_SPEEDS[name, s][2] or 90.0
        sets[s] = dict(values=two_speed_case(name, s, 4 + (nr % 6 == 0)),
                       limit=limit_values(percent, errors.get((name, s), 0.0), 100))
    if name in AVERAGED:
        k = AVERAGED[name]
        sets['averaged'] = dict(values=dict(u=[20.0]*400, v=[0.5]*k + [0.99]*(400 - k)),
                                counts=dict(records=400, covered=k))
    for law, case in sets.items():
        if law != 'averaged':
            case['counts'] = own_counts(case['values'], thresholds)
        if law == 'control':
            case['counts']['resolved'] = RESOLVED[name]
        if law in SLIPS:
            case['counts_second_class_within_range'] = own_counts(
                case['values'], thresholds, [w <= 40.0 for w in case['values']['second_u']])
        if law in ('slip-1', 'slip-2'):
            case['median_distance_of_classes_in_sd'] = 0.64 if law == 'slip-1' else 1.37

    se, c = middle, CURVES[name]
    edges = sn.model.TABLES['band_edges_rad_s']
    omega = [0.1 + 0.01*i for i in range(580)]
    peak = [math.exp(-((w - 0.47)/0.08)**2) + 20.0*math.exp(-w/0.05) for w in omega]
    return dict(
        dataset=name, mode='full', seed=SEED['full'], sentences=SENTENCES, thresholds=thresholds, sets=sets,
        precision=dict(
            u=20.0, s=1.0, standard_error=se, band_edges_rad_s=edges,
            by_band_edge=[se*(1.0 + c[1]/100.0) if e == 3.0 else se*(1.5 if e < 3.0 else 1.0) for e in edges],
            six_detectors=2.0*se, one_detector=c[0]*se, smooth_spectrum=c[2]*se,
            background=dict(power=[0.1, 1.0], unknown=[2.0*se, c[3]*se], known=[1.5*se, c[4]*se],
                            independent=[1.1*se, c[5]*se]),
            spread=[dict(relative_sd=v, fitted_u=20.0, shift_in_standard_errors=x)
                    for v, x in ((0.05, c[6]), (0.1, c[7]))],
            longer_records=dict(slip=2.0, lengths=[1, 4, 16, 64], limit=[c[8], 0.066, 0.1, c[9]])),
        signal_over_noise=dict(omega=omega, u20=peak, u25=[2.0*v for v in peak]),
        signal_of_all_channels={'at_0.3_rad_s': SIGNALS[name[:2]][0], 'at_0.2344_hz': SIGNALS[name[:2]][1],
                                'mean_0.5_to_2_hz': 1.2e-5*SIGNALS[name[:2]][0]})


def write_run(folder, docs, mode='full', names=None):
    folder.mkdir(parents=True)
    for name, doc in docs.items():
        (folder/f'{name}.json').write_text(json.dumps(doc))
    (folder/'settings.json').write_text(json.dumps(dict(mode=mode, datasets=list(names or docs))))
    return folder


@pytest.fixture(scope='module')
def docs(by_id):
    errors = {(d, s): by_id[f'limit/{d}/{s}']['standard_error'] for d, s in JUDGED_LIMITS}
    return {name: invented_result(name, by_id, errors) for name in SETS}


@pytest.fixture(scope='module')
def runs(docs, tmp_path_factory):
    """One finished run for each data set."""
    base = tmp_path_factory.mktemp('runs')
    return {name: write_run(base/name, {name: doc}) for name, doc in docs.items()}


@pytest.fixture(scope='module', autouse=True)
def settings_once():
    """The numbers from the settings are calculated once: they do not depend on a test."""
    kept, function = [], sn.settings_numbers

    def once():
        kept[:] = kept or [function()]
        return copy.deepcopy(kept[0])
    patch = pytest.MonkeyPatch()
    patch.setattr(sn, 'settings_numbers', once)
    yield
    patch.undo()



@pytest.fixture(scope='module')
def whole(runs, tmp_path_factory):
    """The command with all six data sets, once."""
    out = tmp_path_factory.mktemp('whole')/'table'
    code = sn.main(['--out', str(out), '--model', *map(str, runs.values())])
    return code, out, json.loads((out/'table.json').read_text())


def test_the_papers_own_counts_are_inside(whole, by_id):
    """All six data sets with the counts of the paper: every judged row is inside, and the exit status is 0."""
    code, _out, table = whole
    rows = {r['id']: r for r in table['rows']}
    assert [r['id'] for r in table['rows']] == list(by_id) and table['outside'] == []
    assert code == 0 and (table['mode'], table['datasets']) == ('full', list(SETS))
    want = {'reading': BESIDE}
    assert {k: r['word'] for k, r in rows.items()} == {k: want.get(e['class'], INSIDE) for k, e in by_id.items()}
    assert table['words'] == {INSIDE: 338 - 61, OUTSIDE: 0, BESIDE: 61, MISSING: 0}
    by_other_numbers = {'near', 'end/1', 'end/5', 'end/away'}                  # the paper has more records there
    assert all(rows[k]['counts'] == list(v) for k, v in COUNTS.items() if k not in by_other_numbers)
    assert all(rows[k]['counts'] == [by_id[k]['k'], by_id[k]['n']] for k in rows if k.startswith('speed/'))
    assert {r.get('paper_arithmetic') for r in rows.values()} == {None, 'follows from the listed counts'}
    assert sum('paper_arithmetic' in r for r in rows.values()) == 98 + 8 + 21


def test_counts_over_several_sets(whole, docs):
    """True speeds in a range and near the ends: a plain loop over the records of the files."""
    rows = {r['id']: r for r in whole[2]['rows']}

    def loop(names, keep):
        found = [0, 0]
        for name in names:
            for law in ('calibration', 'control'):
                q = docs[name]['sets'][law]['values']
                for u, v in zip(q['u'], q['v']):
                    if keep(u):
                        found = [found[0] + (0.05 <= v <= 0.95), found[1] + 1]
        return found
    away = lambda u: min(math.log(u/10.0), math.log(40.0/u))
    ends = ['1g-C1', '2g-C1']
    assert rows['near']['counts'] == loop(['2g-C3'], lambda u: 17.4 < u < 23.0)
    assert rows['end/1']['counts'] == loop(ends, lambda u: away(u) < 0.01)
    assert rows['end/5']['counts'] == loop(ends, lambda u: away(u) < 0.05)
    assert rows['end/away']['counts'] == loop(ends, lambda u: away(u) > 0.15)


def numbers(row):
    """The numbers in the column of the calculation, without the intervals behind them."""
    return [float(v) for v in row['here'].split(' (')[0].split(',')]


def test_the_numbers_beside_the_measured_noise(whole):
    """The two densities of a reactor's noise as printed, 1.9e-8 and 3.0e-7 per hertz, in a band of 2277/524.288 s."""
    rows, band = {r['id']: r for r in whole[2]['rows']}, 2277/524.288
    levels = [(density/at, noise) for noise, at in SIGNALS.values() for density in (1.9e-8, 3.0e-7)]
    void, counts = [100.0*math.sqrt(x*band) for x, _n in levels], [2.0/(0.01*x*n) for x, n in levels]
    for key, want in (('void fraction', void), ('counts per second', counts)):
        assert numbers(rows[key]) == pytest.approx([min(want), max(want)], rel=5e-3 if key[0] == 'c' else 6e-4), key


def test_the_readings(whole, docs, by_id):
    """What the text says about many cases, found by loops, in the row of the table."""
    rows = {r['id']: r for r in whole[2]['rows']}
    cases = {(d, s): docs[d]['sets'][s] for d, s in CASES}

    def offsets(names, slip, of, everything=False):
        out = []
        for d in names:
            q, x = cases[d, slip]['values'], []
            for u, w, f, m in zip(q['u'], q['second_u'], q['second_share'], q['median_lnu']):
                if everything or w <= 40.0:
                    x.append(m - math.log({'salt': u, 'second': w, 'mean': (1.0 - f)*u + f*w}[of]))
            out.append(statistics.median(x))
        return [min(out), max(out)]
    want = {f'fitted speed at 20 cm/s/{c}/{of}': offsets([f'1g-{c}', f'2g-{c}'], 'slip-20', of)
            for c in ('C1', 'C2', 'C3') for of in ('second', 'mean')}
    want['fitted speed/salt/slip 1'] = offsets(SETS, 'slip-1', 'salt')
    want['fitted speed/salt/slip 20'] = offsets(SETS, 'slip-20', 'salt')
    want['fitted speed/salt/slip 20, all records'] = offsets(SETS, 'slip-20', 'salt', True)
    at = {c: 0.2*cases[c]['counts']['at_highest_u'] for c in CASES}
    for name, slips in (('slips 1 and 2', ('slip-1', 'slip-2')), ('slip 5', ('slip-5',)), ('slip 10', ('slip-10',)),
                        ('slip 20', ('slip-20',))):
        some = [v for (_d, s), v in at.items() if s in slips]
        want[f'fits at 40 cm/s/{name}'] = [min(some), max(some)]
    every = round(5*sum(at.values()))
    want |= {'fits at 40 cm/s/one speed': [0.1, 2.1], 'fits at 40 cm/s/second class above': [every - 125, every],
             'two speeds/conformal': [416], 'a wider range': [419, 83.8], 'limit/one speed': [5.2, 5.4],
             'distance of the classes': [0.64, 1.37]}
    small = [100.0*statistics.median(c['limit']) for (d, s), c in cases.items()
             if d[3:] != 'C3' and s in ('slip-1', 'slip-2')]
    want |= {'limit/median of the pairs': [min(small), max(small)], 'limit/highest pair in 2g-C2': [
        100.0*max(cases['2g-C2', s]['limit']) for s in ('slip-1', 'slip-2')]}
    within = [c['counts_second_class_within_range'] for c in cases.values()]
    want['second class within the range/unseen'] = [sum(
        exact_interval(c['unseen'], c['wrong'])[1] > 50.0 for c in within if c['wrong'])]
    for key, value in want.items():
        assert numbers(rows[key]) == pytest.approx(value, rel=6e-4, abs=1e-12), key
    limits = {f'limit/{d}/{s}' for d, s in CASES if (d, s) not in JUDGED_LIMITS and TWO_SPEEDS[d, s][2]}
    others = {k for k, e in by_id.items() if e['class'] == 'reading'} - set(want)
    assert limits < others
    for key in others:                                        # with the paper's counts they are the paper's numbers
        assert all(rounds_to(v, t) for v, t in zip(numbers(rows[key]), by_id[key]['values'], strict=True)), key


# ---- means ----
def mean_rows(monkeypatch, entries, cases):
    """The words of rows for medians and limits alone; ``cases[set][law]`` holds what the rule needs."""
    paper, results = simple_table(monkeypatch), sn.Results()
    results.mode, results.sets = 'full', {d: {'sets': v} for d, v in cases.items()}
    paper.entries = entries
    return [r['word'] for r in sn.make_rows(paper, results)]


def test_both_sides_of_the_bound_for_a_limit(monkeypatch, by_id):
    """4.37 standard errors of the difference, from the errors of both sides, and half of the last digit."""
    e = by_id['limit/1g-C1/slip-10']
    assert (e['values'], e['standard_error']) == (['20.2'], 1.988)
    for own, other in ((2.0, 2.0), (1.0, 3.0), (3.0, 1.0), (0.2, 2.5), (2.5, 0.2)):
        allowed = 4.37*math.hypot(own, other) + 0.05
        for sign in (1, -1):
            for near, want in ((-0.11, INSIDE), (0.11, OUTSIDE)):                 # a limit is given in steps of 0.1
                there = 50.0 + sign*(allowed + near)
                values = limit_values(round(there, 1), other, 100)
                assert np.std(values, ddof=1)*10.0 == pytest.approx(other, rel=1e-9)
                entry = dict(e, values=['50.0'], standard_error=own)
                assert mean_rows(monkeypatch, [entry], {'1g-C1': {'slip-10': dict(limit=values)}}) == [want]


def test_the_standard_error_of_a_limit():
    results, x = sn.Results(), [0.05, 0.2, 0.3, 0.9]
    results.sets = {'1g-C1': {'sets': {'slip-10': dict(limit=x)}}}
    assert sn.mean_row(results, 'limit/1g-C1/slip-10') == pytest.approx(
        (sn.limit_percent(x), 100.0*statistics.stdev(x)/2.0), rel=1e-12)


def test_both_sides_of_the_bound_for_a_median(monkeypatch, by_id):
    """3.84 standard errors of the difference: that of the calculation here for both sides, a quarter of the width of
    the 95 % interval of the median."""
    e = by_id['median sd/1g-C1']
    x = [0.08*(1.0 + 0.002*(i - 99.5)) for i in range(200)]
    x_with_gaps = [*x, None, None]                                                    # two records at a limit
    ranks = [sum(math.comb(200, i) for i in range(j))/2**200 for j in range(201)]
    j = next(i for i in range(200) if ranks[i + 1] >= 0.025)
    error = 0.25*(x[200 - j] - x[j - 1])
    allowed = 3.84*math.sqrt(2.0)*error + 0.0005
    for sign in (1, -1):
        for near, want in ((-2e-5, INSIDE), (2e-5, OUTSIDE)):
            shift = 0.077 + sign*(allowed + near) - 0.08
            values = [v if v is None else v + shift for v in x_with_gaps]
            case = {'1g-C1': {'fixed': dict(values=dict(sd_lnu=np.array(values, dtype=float)))}}
            assert mean_rows(monkeypatch, [e], case) == [want], (sign, near)


def pairs_of_counts(g, pairs):
    """Counts of ``pairs`` pairs of tables, both drawn at the paper's rates: id -> (2, pairs) counts and numbers.

    Each side sets its two thresholds for a data set on 1999 calibration records of its own. The share of records with
    one speed above the 1800th or the 1900th smallest value follows a beta law with 200 and 1800 or 100 and 1900. All
    rows of the data set share it. A record with two speeds is found more often if the threshold is lower: the value of
    the check is taken as normal, with a spread for two speeds that is 1.35 times that for one. Then the sums over all
    cases scatter about 1.3 times as much as a binomial count, as in the paper's records."""
    out, size = {}, (2, pairs)

    def put(key, k, n):
        out[key] = k, np.broadcast_to(n, size)

    def found_at(share, false_alarms):
        lower = scipy.stats.norm.isf(false_alarms) - scipy.stats.norm.isf(0.05)
        return scipy.stats.norm.sf(lower/1.35 + scipy.stats.norm.isf(share))
    listed = {e['id']: (e['k'], e['n']) for e in json.loads(LIST.read_text())['entries'] if 'k' in e}
    for key, (k, n) in listed.items():
        if key.split('/')[0] in ('speed', 'fixed', 'resolved', 'averaged', 'near', 'end', 'top'):
            put(key, g.binomial(n, k/n, size), n)
    for d in SETS:
        put(f'central/{d}', sum(out[f'speed/{d}/{i}'][0] for i in range(1, 6)), 1000)
        put(f'conformal/{d}', g.binomial(1000, listed[f'conformal/{d}'][0]/900*(1.0 - g.beta(200, 1800, size))), 1000)
        alarms = g.beta(100, 1900, size)
        put(f'alarm/{d}', g.binomial(1000, listed[f'alarm/{d}'][0]/50*alarms), 1000)
        put(f'within/{d}', g.binomial(WITHIN[d][1], found_at(WITHIN[d][0]/WITHIN[d][1], alarms)), WITHIN[d][1])
        for s in SLIPS:
            covered, _found, _limit, unseen, after = TWO_SPEEDS[d, s]
            here = g.binomial(500, covered/500, size)
            quiet = here - g.binomial(here, found_at(1.0 - after/covered, alarms) if covered else 0.0)
            missed = 500 - here - g.binomial(500 - here, found_at(1.0 - unseen/(500 - covered), alarms))
            for name, k, n in (('covered', here, 500), ('found', 500 - quiet - missed, 500),
                               ('unseen', missed, 500 - here), ('after', quiet, quiet + missed)):
                put(f'{name}/{d}/{s}', k, n)
    for name in ('central', 'conformal', 'fixed', 'alarm', 'covered', 'found', 'unseen', 'after'):
        rows = [v for k, v in out.items() if k.startswith(name + '/')]
        put(f'sum/{name}', sum(k for k, _n in rows), sum(n for _k, n in rows))
    assert set(out) == set(listed)
    return out


def levels_used(monkeypatch, by_id):
    """The level that the script hands to its rule for each row."""
    rows, used = [e for e in by_id.values() if 'k' in e], []
    with monkeypatch.context() as patch:
        patch.setattr(sn, 'compare_counts', lambda k1, n1, k2, n2, level: used.append(level) or True)
        count_words(patch, rows, {e['id']: (e['k'], e['n']) for e in rows})
    return dict(zip((e['id'] for e in rows), used, strict=True))


def test_how_often_a_whole_table_has_a_row_outside(monkeypatch, by_id):
    """Two calculations of the same model differ by chance alone, and a whole table should seldom have a row outside
    for that reason: in at most 1.7 % of pairs of tables, both drawn at the paper's rates. Here 3000 pairs are drawn
    once and for all; the detection rates behind a limit follow a beta law on 5 to 100 % with the paper's mean and
    spread, and the standard deviations behind a median spread by 5 %. These laws leave out the scatter of the two
    thresholds, which each side sets anew on its own calibration records, so what they give is not the rate of a
    correct repeat: that is the manual's about 1.4 %, which includes this scatter. About 0.6 % is expected of these
    laws alone (0.4 % from the counts, by 40,000 pairs) with an uncertainty of 0.15 points; 0.2 to 1.7 % is accepted. If the counts with
    a threshold were judged like the others, at 0.004/194 and 0.004/8, it would be about 3 %, and the test fails."""
    pairs, g = 3000, np.random.default_rng(20)
    outside, asked, levels = np.zeros(pairs, dtype=bool), 0, levels_used(monkeypatch, by_id)
    for key, ((a, b), (n, m)) in pairs_of_counts(g, pairs).items():
        pooled = (a + b)/(n + m)
        far = np.abs(a/n - b/m) > 3.0*np.sqrt(np.maximum(pooled*(1.0 - pooled)*(1.0/n + 1.0/m), 1e-12))
        far[::500] = True                                    # the exact test where it can matter, and at a few more
        for i in np.flatnonzero(far):
            asked += 1
            outside[i] |= not sn.compare_counts(int(a[i]), int(n[i]), int(b[i]), int(m[i]), levels[key])
    counts_outside = outside.mean()

    entries = [by_id[f'median sd/{d}'] for d in SETS] + [by_id[f'limit/{d}/{s}'] for d, s in JUDGED_LIMITS]
    law = {}
    for e in entries[6:]:
        mean, sd = ((float(e['values'][0]) - 0.05 - 2.0*e['standard_error'])/100.0 - 0.05)/0.95, e['standard_error']/9.5
        total = mean*(1.0 - mean)/sd**2 - 1.0
        law[e['id']] = 0.05 + 0.95*g.beta(mean*total, (1.0 - mean)*total, (pairs, 2, 100))
    medians = {e['id']: float(e['values'][0])*np.exp(0.05*g.normal(size=(pairs, 2, 200))) for e in entries[:6]}
    limits_outside = 0
    with monkeypatch.context() as patch:
        for i in range(pairs):
            now, cases = [], {d: {} for d in SETS}
            for e in entries:
                name, *slip = e['id'].split('/')[1:]
                if slip:
                    paper, here = law[e['id']][i]
                    e = dict(e, values=[str(sn.limit_percent(paper))], standard_error=10.0*float(paper.std(ddof=1)))
                    cases[name][slip[0]] = dict(limit=here)
                else:
                    paper, here = medians[e['id']][i]
                    e = dict(e, values=[f"{statistics.median(paper):.{-digits(e['values'][0])}f}"])
                    cases[name]['fixed'] = dict(values=dict(sd_lnu=here))
                now.append(e)
            words = mean_rows(patch, now, cases)
            limits_outside += OUTSIDE in words[6:]
            outside[i] |= OUTSIDE in words
    print('whole table', outside.mean(), 'counts', counts_outside, 'limits', limits_outside/pairs, 'tests', asked)
    assert asked > 2000 and 0.002 <= outside.mean() <= 0.017 and limits_outside/pairs <= 0.006


# ---- input that cannot be used ----
def quick_result(doc, change=None):
    """A result of the quick version, cut out of one of the full version."""
    plan, sets = sn.model.QUICK['records'], {}
    for law, n in plan.items():
        sets[law] = dict(values={k: v[:n] for k, v in doc['sets'][law]['values'].items()})
        if change:
            change(law, sets[law]['values'])
    q = sets['calibration']['values']
    n = plan['calibration']                             # ranks of 0.9 (n + 1) and 0.95 (n + 1), rounded up
    thresholds = dict(conformal=sorted(q['score'])[-(-9*(n + 1)//10) - 1], check=sorted(q['T'])[-(-19*(n + 1)//20) - 1])
    for law, case in sets.items():
        q = case['values']
        case['counts'] = own_counts(q, thresholds)
        if law == 'control':
            case['counts']['resolved'] = sum(v is not None and v <= 0.05 for v in q['sd_lnu'])
        if law in SLIPS:
            case['counts_second_class_within_range'] = own_counts(q, thresholds, [w <= 40.0 for w in q['second_u']])
        if law in SLIPS or law == 'control':
            case['limit'] = [0.06]*len(range(0, plan[law], 5))
        if law in ('slip-1', 'slip-2'):
            case['median_distance_of_classes_in_sd'] = 1.0
    return dict(doc, mode='quick', seed=SEED['quick'], thresholds=thresholds, sets=sets)


@pytest.fixture(scope='module')
def quick_run(docs, tmp_path_factory):
    return write_run(tmp_path_factory.mktemp('quick')/'1g-C2', {'1g-C2': quick_result(docs['1g-C2'])}, 'quick')


def refused(capsys, tmp_path, *directories, words=()):
    """Exit status 2 with one line that says why, and nothing written."""
    out = tmp_path/'table'
    capsys.readouterr()
    assert sn.main(['--out', str(out), '--model', *map(str, directories)]) == 2
    said = capsys.readouterr()
    assert said.err.startswith('error: ') and said.err.count('\n') == 1 and said.out == '' and not out.exists()
    assert all(w in said.err for w in words), said.err


def test_runs_that_do_not_go_together(capsys, tmp_path, runs, quick_run):
    refused(capsys, tmp_path, runs['1g-C1'], quick_run, words=['full', 'quick'])
    refused(capsys, tmp_path, quick_run, runs['1g-C1'], words=['full', 'quick'])
    refused(capsys, tmp_path, runs['1g-C2'], quick_run, words=['full', 'quick'])
    refused(capsys, tmp_path, runs['1g-C2'], runs['1g-C1'], runs['1g-C2'], words=['1g-C2', 'twice'])
    refused(capsys, tmp_path, quick_run, quick_run, words=['1g-C2', 'twice'])


def test_folders_that_are_not_a_finished_run(capsys, tmp_path, docs, runs):
    refused(capsys, tmp_path, tmp_path/'nowhere')
    doc = {'1g-C2': docs['1g-C2']}
    unfinished = write_run(tmp_path/'unfinished', doc)
    (unfinished/'settings.json').unlink()
    refused(capsys, tmp_path, unfinished, words=['settings.json'])
    refused(capsys, tmp_path, write_run(tmp_path/'development', doc, 'development'), words=['finished run'])
    refused(capsys, tmp_path, write_run(tmp_path/'unknown', doc, names=['1g-C4']), words=['finished run'])
    refused(capsys, tmp_path, write_run(tmp_path/'none', {}), words=['finished run'])
    refused(capsys, tmp_path, write_run(tmp_path/'lost', doc, names=['1g-C2', '2g-C2']), words=['2g-C2.json'])
    broken = write_run(tmp_path/'broken', doc)
    (broken/'1g-C2.json').write_text('{"dataset": ')
    refused(capsys, tmp_path, broken)
    taken = tmp_path/'taken'
    taken.mkdir()
    assert sn.main(['--out', str(taken), '--model', str(runs['1g-C2'])]) == 2
    assert 'exists' in capsys.readouterr().err and list(taken.iterdir()) == []


PARTS = [('sets', 'slip-1', 'values'), ('sets', 'slip-1', 'counts'), ('sets', 'slip-1'), ('sets',), ('thresholds',),
         ('precision',), ('precision', 'background'), ('precision', 'background', 'unknown'),
         ('precision', 'background', 'known'), ('precision', 'longer_records'), ('precision', 'spread'),
         ('precision', 'by_band_edge'), ('signal_over_noise',), ('signal_over_noise', 'omega'),
         ('signal_of_all_channels',), ('sets', 'slip-20', 'limit'), ('sets', 'control', 'values', 'v')]


@pytest.mark.parametrize('part', PARTS, ids='/'.join)
def test_damaged_results(capsys, tmp_path, docs, runs, part):
    """A part of another kind, or none: exit status 2 and one line, no table, and no other way out of the command."""
    for i, wrong in enumerate(([], None, 7, {}, [None])):
        *way, last = part
        doc = inner = dict(docs['1g-C3'])
        for k in way:                                                 # copies on the way to the part, nothing else
            inner[k] = dict(inner[k])
            inner = inner[k]
        inner[last] = wrong
        if part[-1] == 'limit' and wrong in ([], {}):
            continue                                                  # a result may come without its limits
        refused(capsys, tmp_path, write_run(tmp_path/str(i), {'1g-C3': doc}), runs['2g-C3'])


@pytest.mark.parametrize('file', ['settings.json', '1g-C3.json'])
def test_damaged_files(capsys, tmp_path, docs, file):
    for i, text in enumerate(('[]', 'null', '3', '"full"', '{}', '', '[[]]', '\x00', '{"mode": "full", "datasets": 3}',
                              '{"mode": ["full"], "datasets": ["1g-C3"]}',
                              '{"mode": "full", "datasets": [["1g-C3"]]}')):
        run = write_run(tmp_path/str(i), {'1g-C3': docs['1g-C3']})
        (run/file).write_text(text)
        refused(capsys, tmp_path, run)


def changed(name, value):
    return lambda doc: doc.update({name: value})


def one_count(law, name, by, part='counts'):
    def change(doc):
        doc['sets'][law][part][name] += by
    return change


def one_value(law, name, value, record=0):
    def change(doc):
        doc['sets'][law]['values'][name][record] = value
    return change


def fewer(law, n):
    def change(doc):
        case = doc['sets'][law]
        case['values'] = {k: v[:n] for k, v in case['values'].items()}
        case['counts'] = own_counts(case['values'], doc['thresholds'])
        case['counts_second_class_within_range'] = own_counts(
            case['values'], doc['thresholds'], [w <= 40.0 for w in case['values']['second_u']])
    return change


@pytest.mark.parametrize('change, words', [
    (changed('seed', [20261228, 1]), 'not a result of the full mode'),
    (changed('seed', [20261228, 9]), 'not a result of the full mode'),
    (changed('seed', [20261229, 2]), 'not a result of the full mode'),
    (changed('mode', 'quick'), 'not a result of the full mode'),
    (changed('dataset', '1g-C1'), 'not a result of the full mode'),
    (lambda doc: doc['sets'].pop('slip-5'), 'not a result of the full mode'),
    (lambda doc: doc['sets'].update(averaged=doc['sets']['fixed']), 'not a result of the full mode'),
    (fewer('slip-5', 499), '500 records'),
    (lambda doc: doc['sets']['slip-1']['values']['v'].pop(), '500 records'),
    (lambda doc: doc['sets']['slip-10']['limit'].pop(), '500 records'),
    (one_count('control', 'covered', 1), 'counts do not follow'),
    (one_count('fixed', 'covered', -1), 'counts do not follow'),
    (one_count('slip-1', 'found', 1), 'counts do not follow'),
    (one_count('slip-20', 'unseen', -1), 'counts do not follow'),
    (one_count('control', 'resolved', -20), 'counts do not follow'),
    (one_count('control', 'resolved', 11), 'counts do not follow'),
    (one_count('slip-20', 'found', 1, 'counts_second_class_within_range'), 'counts do not follow'),
    (one_value('slip-2', 'at_u', -1), 'counts do not follow'),
    (lambda doc: doc['thresholds'].update(check=1.9005), 'thresholds do not follow'),
    (lambda doc: doc['thresholds'].update(conformal=doc['thresholds']['conformal'] + 1e-9), 'thresholds do not follow'),
])
def test_results_that_are_not_those_of_the_script(tmp_path, docs, change, words):
    doc = copy.deepcopy(docs['1g-C2'])
    change(doc)
    with pytest.raises(ValueError, match=words) as error:
        sn.Results([write_run(tmp_path/'run', {'1g-C2': doc})])
    assert str(error.value).startswith('1g-C2')


def test_a_resolved_record_at_a_limit(tmp_path, docs):
    """Its standard deviation is not in the file, so the count may be larger by such records, here by up to 10."""
    doc = copy.deepcopy(docs['1g-C2'])
    assert doc['sets']['control']['values']['sd_lnu'].count(None) == 10
    sure = sum(v is not None and v <= 0.05 for v in doc['sets']['control']['values']['sd_lnu'])
    for count, fits in ((sure - 1, False), (sure, True), (sure + 10, True), (sure + 11, False)):
        doc['sets']['control']['counts']['resolved'] = count
        run = write_run(tmp_path/str(count), {'1g-C2': doc})
        if fits:
            assert sn.Results([run]).count('resolved/1g-C2') == (count, 1000)
        else:
            with pytest.raises(ValueError, match='counts do not follow'):
                sn.Results([run])


# ---- exit status and words ----
def run_table(tmp_path, *directories, name='table'):
    out = tmp_path/name
    code = sn.main(['--out', str(out), *(['--model', *map(str, directories)] if directories else [])])
    table = json.loads((out/'table.json').read_text())
    return code, table, {r['id']: r for r in table['rows']}


def test_without_results_only_the_settings_are_compared(tmp_path, by_id):
    code, table, rows = run_table(tmp_path)
    assert code == 0 and table['mode'] is None and table['datasets'] == []
    assert {k: r['word'] for k, r in rows.items()} == {
        k: INSIDE if e['class'] == 'setting' else MISSING for k, e in by_id.items()}
    assert all((r['here'] is None) == (r['word'] == MISSING) for r in rows.values())
    assert table['words'] == {INSIDE: 26, OUTSIDE: 0, BESIDE: 0, MISSING: 312}


def with_more_covered(doc, law, more):
    """``more`` wrong intervals of a set hold the salt speed after all."""
    doc = copy.deepcopy(doc)
    case = doc['sets'][law]
    q = case['values']
    for i in [i for i, v in enumerate(q['v']) if not 0.05 <= v <= 0.95][:more]:
        q['v'][i], q['score'][i] = 0.5, 0.0
    case['counts'] = own_counts(q, doc['thresholds'])
    case['counts_second_class_within_range'] = own_counts(q, doc['thresholds'], [w <= 40.0 for w in q['second_u']])
    return doc


def test_one_data_set_with_a_row_outside(tmp_path, docs, by_id, capsys):
    """Exit status 1 with the table written; rows without their input are missing and never inside."""
    run = write_run(tmp_path/'run', {'1g-C2': with_more_covered(docs['1g-C2'], 'slip-2', 60)})
    code, table, rows = run_table(tmp_path, run)
    assert code == 1 and table['outside'] == ['covered/1g-C2/slip-2']
    assert rows['covered/1g-C2/slip-2']['counts'] == [133, 500]
    said = capsys.readouterr().out
    assert 'outside the allowance: covered/1g-C2/slip-2' in said and all(s in said for s in SENTENCES)
    for k, e in by_id.items():
        here = '/1g-C2' in k
        if e['class'] == 'setting' or here and e['class'] in ('count', 'mean', 'curve') and k not in table['outside']:
            assert rows[k]['word'] == INSIDE, k
        elif k not in table['outside'] and not here:
            assert rows[k]['word'] == (MISSING if e['class'] != 'reading' or not rows[k]['here'] else BESIDE), k
    assert sorted(p.name for p in (tmp_path/'table').iterdir()) == [
        *(f'figure-{i}.csv' for i in range(1, 7)), 'table.json', 'table.txt']


def test_every_kind_of_row_can_be_outside(tmp_path, docs):
    """A limit, a median, a curve, and a sum each give exit status 1 alone."""
    doc = copy.deepcopy(docs['1g-C2'])
    doc['sets']['slip-10']['limit'] = limit_values(55.0, 2.8, 100)
    code, table, _rows = run_table(tmp_path, write_run(tmp_path/'a', {'1g-C2': doc}), name='limit')
    assert (code, table['outside']) == (1, ['limit/1g-C2/slip-10'])
    doc = copy.deepcopy(docs['1g-C2'])
    q = doc['sets']['fixed']['values']
    q['sd_lnu'] = [1.05*v for v in q['sd_lnu']]
    code, table, _rows = run_table(tmp_path, write_run(tmp_path/'b', {'1g-C2': doc}), name='median')
    assert (code, table['outside']) == (1, ['median sd/1g-C2'])
    doc = copy.deepcopy(docs['1g-C3'])
    doc['precision']['longer_records']['limit'][-1] = 0.79                # the text says more than 80 %
    both = write_run(tmp_path/'c', {'1g-C3': doc, '2g-C3': docs['2g-C3']})
    code, table, _rows = run_table(tmp_path, both, name='curve')
    assert (code, table['outside']) == (1, ['longer records/longest/C3'])
    paper, results = sn.Paper(), sn.Results()
    for key, far, want in (('sum/found', 750, OUTSIDE), ('sum/found', 150, INSIDE), ('sum/covered', -750, OUTSIDE)):
        name, (k, n) = key[4:], COUNTS[key]
        counts = {c: v for c, v in COUNTS.items() if c.startswith(name + '/')}
        first = [c for c in counts if 0 <= counts[c][0] + far/10 <= 500][:10]
        results.count = lambda c: (counts[c][0] + (far//10 if c in first else 0), counts[c][1]) if c in counts else None
        results.mode, paper.entries = 'full', [e for e in sn.Paper().entries if e['id'] == key]
        assert [(r['counts'], r['word']) for r in sn.make_rows(paper, results)] == [([k + far, n], want)]


def test_quick_results_are_never_judged(tmp_path, docs, quick_run, by_id):
    """Beside the paper's numbers at best, with exit status 0, whatever they are."""
    code, table, rows = run_table(tmp_path, quick_run, name='plain')

    def none_covered(law, q):
        if law != 'calibration':
            q['v'], q['score'] = [0.99]*len(q['v']), [0.98]*len(q['v'])
    wild = write_run(tmp_path/'wild', {'1g-C2': quick_result(docs['1g-C2'], none_covered)}, 'quick')
    other_code, _table, other = run_table(tmp_path, wild, name='wild table')
    assert code == other_code == 0 and other['covered/1g-C2/slip-1']['counts'] == [0, 100]
    for result in (rows, other):
        for k, e in by_id.items():
            want = (INSIDE,) if e['class'] == 'setting' else (BESIDE,) if result[k]['here'] else (MISSING,)
            assert result[k]['word'] in want, k
    assert {k for k, r in rows.items() if r['word'] == BESIDE} >= {
        'covered/1g-C2/slip-1', 'found/1g-C2/slip-5', 'after/1g-C2/slip-1', 'standard error/1g-C2', 'central/1g-C2'}
    assert rows['covered/1g-C2/slip-2']['word'] == rows['sum/covered']['word'] == MISSING
    assert table['mode'] == 'quick' and 'quick mode' in (tmp_path/'plain'/'table.txt').read_text()


@pytest.fixture
def other_list(monkeypatch, tmp_path, listed):
    """The command reads another list."""
    Paper = sn.Paper

    def use(change):
        doc = copy.deepcopy(listed)
        change(doc, {e['id']: e for e in doc['entries']})
        (tmp_path/'list.json').write_text(json.dumps(doc))
        monkeypatch.setattr(sn, 'Paper', lambda: Paper(tmp_path/'list.json'))
    return use


def test_a_changed_list(other_list, tmp_path, runs, capsys):
    other_list(lambda doc, e: e['cylinder'].update(values=['75', '100', '20', '8.5', '0.0064', '0.0784']))
    code, table, _rows = run_table(tmp_path, name='setting')
    assert (code, table['outside']) == (1, ['cylinder'])
    other_list(lambda doc, e: e['found/1g-C2/slip-5'].update(k=40))        # the printed 7.8 % is 39 of 500
    code, table, rows = run_table(tmp_path, runs['1g-C2'], name='count')
    text = (tmp_path/'count'/'table.txt').read_text()
    assert code == 0 and rows['found/1g-C2/slip-5']['paper_arithmetic'] == 'does not follow from the listed counts'
    assert rows['sum/found']['paper_arithmetic'] == 'does not follow from the listed counts'
    assert text.count('does not follow from the listed counts') == 2
    for i, change in enumerate((
            lambda doc, e: doc['entries'].remove(e['covered/1g-C1/slip-1']),
            lambda doc, e: doc['entries'].remove(e['sum/found']),
            lambda doc, e: doc['entries'].remove(e['median sd/1g-C1']),
            lambda doc, e: e['cylinder'].update(id='record'),
            lambda doc, e: e['cylinder'].update({'class': 'other'}), lambda doc, e: e['end/1'].update(id='start/1'),
            lambda doc, e: e['limit/1g-C1/slip-5'].update({'class': 'mean'}))):
        other_list(change)
        assert sn.main(['--out', str(tmp_path/f'refused {i}'), '--model', str(runs['1g-C2'])]) == 2, i
        assert not (tmp_path/f'refused {i}').exists() and capsys.readouterr().err.startswith('error: ')


# ---- what is said, and what is not ----
def test_the_words_of_the_output(whole, quick_run, tmp_path, capsys):
    """Four words for a row, the four sentences with every table, and no word that claims more."""
    assert sn.WORDS == (INSIDE, OUTSIDE, BESIDE, MISSING) and list(sn.SENTENCES) == SENTENCES
    capsys.readouterr()
    run_table(tmp_path, quick_run)
    said = capsys.readouterr().out
    texts = [said.replace(str(tmp_path), 'folder')]                    # the name of a folder is not the script's word
    assert str(tmp_path) not in texts[0] and 'written: folder' in texts[0]
    for out in (whole[1], tmp_path/'table'):
        text, table = (out/'table.txt').read_text(), json.loads((out/'table.json').read_text())
        assert all(s in text for s in SENTENCES) and table['sentences'] == SENTENCES
        assert {r['word'] for r in table['rows']} <= {INSIDE, OUTSIDE, BESIDE, MISSING}
        assert table['data_sets'] in text and '1g' in table['data_sets'] and 'C3' in table['data_sets']
        assert table['not_shown'] in text and 'does not show' in table['not_shown'] and all(
            r['place'] in text and r['text'] in text for r in table['rows'])
        texts += [f.read_text() for f in out.iterdir()]
        rows = {r['id']: r for r in table['rows']}
        for key in rows:
            if key.startswith('fitted speed') and '20' in key:                       # many of these fits end at 40 cm/s
                assert 'lower bound' in rows[key]['note'], key
        known = set('id class place also_in text note paper here counts word paper_arithmetic'.split())
        assert all(set(r) <= known for r in rows.values())
    assert all(s in said for s in SENTENCES)
    claims = re.compile(r'agree|valid|confirm|verif|reproduc|\bprove|\bproof|\bpass(ed|es)?\b|\bfail', re.I)
    for text in texts:
        assert not claims.search(text), claims.search(text)
        for name in ('w90', 'covers_second', 'covers_mean', 'sd_lnu', 'width'):
            assert name not in text.replace('half width by range', '').replace('half-widths', '').replace(
                'whole width', ''), name


def test_the_numbers_of_the_figures(whole, docs, by_id):
    tables = {}
    for i in range(1, 7):
        with (whole[1]/f'figure-{i}.csv').open(newline='') as f:
            header, *rows = csv.reader(f)
        assert rows and all(len(r) == len(header) for r in rows)
        tables[i] = [dict(zip(header, r)) for r in rows]
    number = lambda row, *names: [float(row[k]) for k in names]

    one = [r for r in tables[1] if r['data set'] == '1g-C3']
    s, share = docs['1g-C3']['signal_over_noise'], 1.0/(1.0 + (0.4/0.6)*(0.08/0.05)**6*(20.0/25.0)**2)
    assert len(tables[1]) == 6*580 and len(one) == 580
    for row, w, a, b in zip(one, s['omega'], s['u20'], s['u25']):
        assert number(row, 'rad/s', 'signal over noise, 20 cm/s', 'signal over noise, 20 and 25 cm/s') == pytest.approx(
            [w, a, share*a + (1.0 - share)*b], rel=1e-9)

    grows = {r['quantity']: float(r['value']) for r in tables[2] if r['data set'] == '2g-C2' and not r['rad/s']}
    assert grows == pytest.approx({
        'growth with an unknown smooth spectrum': 2.7, 'growth with six detectors': 2.0,
        'growth with a background, unknown': 70.0, 'growth with a background, known': 50.0,
        'growth with a background, independent': 2.2})
    edge = [r for r in tables[2] if r['data set'] == '1g-C3' and r['rad/s']]
    assert [number(r, 'rad/s', 'value') for r in edge] == [
        list(v) for v in zip(*(docs['1g-C3']['precision'][k] for k in ('band_edges_rad_s', 'by_band_edge')))]

    for i, name in ((3, 'covered'), (6, 'found')):
        rows = [r for r in tables[i] if i == 3 or r['records'] == 'all']
        assert [(r['data set'], f"slip-{r['slip cm/s']}") for r in rows] == CASES
        for r, (d, s) in zip(rows, CASES):
            k, n = COUNTS[f'{name}/{d}/{s}']
            want = [k, 100.0*k/n, *exact_interval(k, n)[1:], 100.0*k/n]
            assert number(r, name, 'percent', 'low', 'high', 'paper percent') == pytest.approx(want, abs=1e-8)
            if i == 6:                                       # no limit where it is above 80 %
                limit = TWO_SPEEDS[d, s][2]
                assert r['limit percent'] == ('' if limit is None else str(limit)), (d, s)
    within = [r for r in tables[6] if r['records'] != 'all']
    assert [(r['data set'], int(r['found'])) for r in within] == [(d, WITHIN[d][0]) for d in SETS]
    assert all(r['limit percent'] == '' and '40 cm/s or less' in r['records'] for r in within)

    assert len(tables[4]) == 6*500
    q = docs['2g-C1']['sets']['slip-20']['values']
    for r in [r for r in tables[4] if r['data set'] == '2g-C1'][::50]:
        i = int(r['record'])
        u, w, f = q['u'][i], q['second_u'][i], q['second_share'][i]
        names = ('salt speed cm/s', 'mean bubble speed cm/s', 'second class cm/s', 'fitted speed cm/s',
                 'fit at the 40 cm/s limit')
        assert number(r, *names) == pytest.approx([u, (1.0 - f)*u + f*w, w, q['fit_u'][i], float(q['at_u'][i] == 1)])

    by_speed = [r for r in tables[5] if r['records'] == 'by speed of the second class']
    assert len(tables[5]) - len(by_speed) == 36
    for c in ('C1', 'C2', 'C3'):
        for r in [r for r in by_speed if r['data set or channel'] == c]:
            lo, hi = map(float, r['slip or speed cm/s'].split(' to '))
            at = [a == 1 for m in ('1g', '2g') for s in SLIPS for w, a in zip(*(
                docs[f'{m}-{c}']['sets'][s]['values'][k] for k in ('second_u', 'at_u'))) if lo <= w < hi]
            assert number(r, 'at 40 cm/s', 'number', 'percent') == pytest.approx(
                [sum(at), len(at), 100*sum(at)/len(at)])
        assert sum(int(r['number']) for r in by_speed if r['data set or channel'] == c) == 5000
    others = [r for r in tables[5] if r not in by_speed]
    assert sum(int(r['at 40 cm/s']) for r in others if r['records'] == 'one speed') == 57


def test_a_table_is_the_same_each_time(whole, runs, tmp_path):
    out = tmp_path/'again'
    assert sn.main(['--out', str(out), '--model', *map(str, runs.values())]) == 0
    assert {f.name: f.read_bytes() for f in out.iterdir()} == {f.name: f.read_bytes() for f in whole[1].iterdir()}
