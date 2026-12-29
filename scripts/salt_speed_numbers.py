#!/usr/bin/env python3
"""The printed numbers of the paper on salt-speed intervals from bubble noise, beside a calculation of your own.

The list configs/salt_speed/paper_numbers.json holds every number that the paper prints: where it stands, how it is
printed, and, for a share of records, the count behind it. This script calculates what follows from the settings alone
and reads the results of salt_speed_model.py for the rest:

    python scripts/salt_speed_numbers.py --out out/speed-table
    python scripts/salt_speed_numbers.py --out out/speed-table --model out/speed-1g-C1 out/speed-1g-C2 ...

Six data sets make the whole table. Without --model only the settings are compared. Results of the quick mode stand
beside the paper's numbers and are not judged. Written are table.txt, table.json, and figure-1.csv to figure-6.csv.

Exit status: 0 every judged row is inside, 1 a row is outside (the table is written), 2 an input cannot be used.
"""
import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, fisher_exact

import salt_speed_model as model

LIST = Path(__file__).resolve().parents[1]/'configs'/'salt_speed'/'paper_numbers.json'
SETS, SLIPS = model.DATASETS, tuple(model.SLIPS)
CASES, NO_LIMIT = [(d, s) for d in SETS for s in SLIPS], ('C3', 'slip-20')      # its limit is above 80 %
WORDS = INSIDE, OUTSIDE, BESIDE, MISSING = (
    'inside the allowance', 'outside the allowance', 'beside, not judged', 'input missing')
SENTENCES = (*model.SENTENCES[:3], 'The two studies use different random records. A row inside the allowance does not '
             'show that they are equal.')
FOLLOWS, DIFFERS = 'follows from the listed counts', 'does not follow from the listed counts'

# The comparison. The paper and the calculation here each set the thresholds of the conformal interval and of the check
# on their own calibration records, and Fisher's test does not know that; measures with a threshold are therefore judged
# at smaller levels. Of 40,000 pairs of tables, with every record drawn again on both sides, 1.4 % have a row outside.
NUMBER, LEVEL = {'count': 194, 'sum': 8, 'mean': 16}, {'count': 0.004/194, 'sum': 0.004/8}
WITH_THRESHOLD, SMALL = ('conformal', 'alarm', 'found', 'unseen', 'after', 'within'), {'count': 1.0e-6, 'sum': 1.0e-5}
NEAR = 0.01                                    # such shares are inside; less within 2 % of 0 or 100 %: compare_counts
Z = 3.84                                       # two-sided 0.002/16 of a normal distribution
Z_LIMIT = 4.37                                 # any of the ten limits is outside in 0.30 % of 200,000 such pairs
ROUNDING = 0.5*(1.0 + 1.0e-6)                  # of the last printed digit
MEASURED = (1.9e-8, 3.0e-7)                    # noise of a reactor at 0.2344 Hz, per hertz, as printed in the paper


# ---- printed numbers and small statistics ----
def near(value: float, text: str, more: float = 0.0) -> bool:
    """Within half of the last printed digit of ``text`` and ``more``."""
    return abs(value - float(text)) <= more + ROUNDING*10.0**Decimal(text).as_tuple().exponent


def share_interval(k: int, n: int) -> tuple:
    """The share in percent with its 95 % interval of Clopper and Pearson."""
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100.0*k/n, 100.0*float(lo), 100.0*float(hi)


def median_interval(x) -> tuple:
    """The median and its 95 % interval from the order statistics."""
    x, n = np.sort(x), len(x)
    i = int(binom.ppf(0.025, n, 0.5))
    return float(np.median(x)), float(x[max(i - 1, 0)]), float(x[min(n - i, n - 1)])


def limit_percent(x) -> float:
    """The limit for any test in percent: mean plus two standard errors, rounded up to 0.1."""
    x = 100.0*np.asarray(x)
    return math.ceil(10.0*(x.mean() + 2.0*x.std(ddof=1)/math.sqrt(x.size)) - 1.0e-9)/10.0


def compare_counts(k1: int, n1: int, k2: int, n2: int, level: float) -> bool:
    """The paper's ``k1`` of ``n1`` against ``k2`` of ``n2``; near 0 and 100 % the 1 point shrinks with the share."""
    tolerance = min(NEAR, 0.5*k1/n1, 0.5*(n1 - k1)/n1)*(1.0 + 1.0e-9)
    return abs(k1/n1 - k2/n2) <= tolerance or float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]) >= level


def mean_speed(q: dict) -> np.ndarray:
    """The mean bubble speed of every record, weighted by the shares of the two classes."""
    return (1.0 - q['second_share'])*q['u'] + q['second_share']*q['second_u']


# ---- the list ----
class Paper:
    """The list, and the counts and limits printed in the paper."""
    def __init__(self, path: Path = LIST):
        self.doc = read(path)
        self.entries = self.doc['entries']
        self.by_id = {e['id']: e for e in self.entries}
        number = {c: sum(e['class'] == c for e in self.entries) for c in self.doc['classes']}
        if len(self.by_id) != len(self.entries) or sum(number.values()) != len(self.entries) or \
                any(number[c] != n for c, n in NUMBER.items()):
            raise ValueError(f'the list needs different names, known classes, and {NUMBER} judged rows')

    def count(self, key: str):
        e = self.by_id[key]
        return e['k'], e['n']

    def limit(self, name: str, slip: str):
        e = self.by_id.get(f'limit/{name}/{slip}')
        return float(e['values'][0]) if e else None


# ---- the results of salt_speed_model.py ----
WITHIN = 'counts_second_class_within_range'
MEASURES = dict(
    central=('control', 'covered', 'records'), conformal=('control', 'conformal', 'records'),
    fixed=('fixed', 'covered', 'records'), resolved=('control', 'resolved', 'records'),
    alarm=('control', 'found', 'records'), averaged=('averaged', 'covered', 'records'),
    covered=(None, 'covered', 'records'), found=(None, 'found', 'records'),
    unseen=(None, 'unseen', 'wrong'), after=(None, 'covered_after', 'not_found'),
    within=('slip-20', 'found', 'records', WITHIN))


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


class Results:
    """The files ``<data set>.json`` of one or more finished runs."""
    def __init__(self, directories=()):
        self.sets, self.mode = {}, None
        for d in map(Path, directories):
            settings = read(d/'settings.json')
            mode, names = settings.get('mode'), settings.get('datasets')
            if mode not in ('full', 'quick') or not names or not set(names) <= set(SETS):
                raise ValueError(f'{d}: not a finished run of salt_speed_model.py')
            if self.mode not in (None, mode):
                raise ValueError('runs of the full and the quick mode cannot be read together')
            self.mode = mode
            for name in names:
                if name in self.sets:
                    raise ValueError(f'{name} is given twice')
                self.sets[name] = self.check(name, read(d/f'{name}.json'))

    def check(self, name: str, doc: dict) -> dict:
        """Refuses a file whose mode, seed, or numbers of records are not those of the script, or whose counts do not
        follow from its values per record."""
        plan = dict(full=model.FULL, quick=model.QUICK)[self.mode]['records']
        want = {k: n for k, n in plan.items() if k != 'averaged' or name.split('-')[1] in model.AVERAGED}
        if (doc.get('dataset'), doc.get('mode'), doc.get('seed')) != \
                (name, self.mode, [model.SEED, model.BRANCHES[self.mode]]) or list(doc['sets']) != list(want):
            raise ValueError(f'{name}: not a result of the {self.mode} mode')
        for law, case in doc['sets'].items():
            q = case['values'] = {k: np.array([math.nan if x is None else x for x in v], dtype=float)
                                  for k, v in case['values'].items()}
            limits = len(range(0, want[law], model.LIMIT_STRIDE))
            if {v.size for v in q.values()} != {want[law]} or len(case.get('limit', range(limits))) != limits:
                raise ValueError(f'{name}, {law}: {want[law]} records and their limits are needed')
            counts = model.case_counts(q, doc['thresholds']) if 'T' in q else \
                dict(records=q['v'].size, covered=int(model.covers(q['v']).sum()))
            sure = int((q['sd_lnu'] <= 0.05).sum()) if law == 'control' else 0      # without those at a limit
            if not sure <= case['counts'].get('resolved', 0) <= sure + int(np.isnan(q.get('sd_lnu', 0.0)).sum()) or \
                    any(case['counts'].get(k) != n for k, n in counts.items()) or \
                    (law in SLIPS and case[WITHIN] != model.case_counts(q, doc['thresholds'], q['second_u'] <= 40.0)):
                raise ValueError(f'{name}, {law}: the counts do not follow from the values per record')
        q = doc['sets']['calibration']['values']
        if doc['thresholds'] != dict(conformal=model.rank(q['score'], 10), check=model.rank(q['T'], 5)):
            raise ValueError(f'{name}: the thresholds do not follow from the calibration records')
        return doc

    def case(self, name: str, law: str):
        return self.sets.get(name, {}).get('sets', {}).get(law)

    def values(self, name: str, law: str):
        return (self.case(name, law) or {}).get('values')

    def cases(self, names, laws):
        """The results of all these sets of records, or None if one is missing."""
        out = [self.case(d, s) for d in names for s in laws]
        return None if None in out else out

    def count(self, key: str):
        """``(k, n)`` of a row, or None if its input is missing."""
        measure, *rest = key.split('/')
        if measure in MEASURES:
            law, k, n, part = (*MEASURES[measure], 'counts')[:4]
            case = self.case(rest[0], law or rest[1])
            return case and (case[part][k], case[part][n])
        if measure in ('speed', 'near', 'end'):             # one bubble speed, drawn from the whole range
            sets = {'speed': rest[:1], 'near': ['2g-C3'], 'end': ['1g-C1', '2g-C1']}[measure]
            c = self.cases(sets, ('control',) if measure == 'speed' else ('calibration', 'control'))
            if c is None:
                return None
            u, v = (np.concatenate([x['values'][k] for x in c]) for k in 'uv')
            d = np.minimum(np.log(u/10.0), np.log(40.0/u))
            on = np.digitize(u, np.geomspace(10.0, 40.0, 6)[1:-1]) == int(rest[1]) - 1 if measure == 'speed' else \
                {'near': (u > 17.4) & (u < 23.0), '1': d < 0.01, '5': d < 0.05, 'away': d > 0.15}[key.split('/')[-1]]
            return int((model.covers(v) & on).sum()), int(on.sum())
        if measure == 'top':
            c = self.cases(SETS, ('control',) if rest[0] == 'one' else SLIPS)
            c = c and [x[WITHIN if rest[0] == 'two' else 'counts'] for x in c]
            return c and (sum(x['at_highest_u'] for x in c), sum(x['records'] for x in c))
        raise ValueError(f'the list has an unknown entry: {key}')

    def limit(self, name: str, slip: str):
        case = self.case(name, slip)
        return limit_percent(case['limit']) if case else None


def total(source, measure: str):
    """The sum of the counts of a measure over all sets or cases."""
    law = MEASURES[measure][0]
    keys = [f'{measure}/{d}' for d in SETS] if law else [f'{measure}/{d}/{s}' for d, s in CASES]
    counts = [source.count(k) for k in keys]
    return None if None in counts else tuple(map(sum, zip(*counts)))


# ---- numbers from the settings ----
def detectable(n: int, lo: int, hi: int) -> list:
    """The coverages in percent below and above which a count outside ``lo..hi`` of ``n`` has a probability of 0.9."""
    p = np.linspace(0.5, 1.0, 500001)[:-1]
    outside = binom.cdf(lo - 1, n, p) + binom.sf(hi, n, p)
    middle = int(np.argmin(outside))
    return [100.0*p[:middle][outside[:middle] >= 0.9][-1], 100.0*p[middle:][outside[middle:] >= 0.9][0]]


def settings_numbers() -> dict:
    """Every number of class ``setting``."""
    speed, bins, n = model.disk_speed, model.disk_bins, model.FULL['records']
    one, two = (speed.make_disk(m, 'fit', 16) for m in model.MEDIA)
    omega, channels, detectors = bins.bin_omegas(), speed.channel_shapes(), speed.detectors('1g')
    a, b, family, H, u = one.medium, two.medium, one.precursors[0], one.height_cm, one.u
    loop, time_s = one.fundamental.loop_time_s, 2.0*math.pi/(omega[1] - omega[0])
    slips, order, cells = list(model.SLIPS.values()), np.arange(1, n['calibration'] + 1), model.FULL['cells']
    top, v, lengths = math.exp(speed.LNU_HI), np.arange(0, 1001)/1000.0, model.TABLES['lengths']
    return {
        'cylinder': [one.radius_cm, H, u, loop, np.ravel(family['beta'])[0], family['lambda']],
        'one group': [a['D'], a['v'], a['sigma_a']],
        'two groups': [*b['D'], *b['v'], *b['sigma_a'], *np.divide(b['nu_sigma_f'], two.nu_scale), b['scatter'][1][0]],
        'channels': [channels[0].radius_cm, *(v for c in channels for v in (c.r_cm, c.theta_deg))],
        'detectors': [len(detectors), detectors[0].standoff_cm, len({d.theta_deg for d in detectors}),
                      len({d.z_cm for d in detectors})],
        'noise': [100.0*speed.noise(np.ones(48), np.ones(48))[1][0], speed.OMEGA_REF_RAD_S],
        'record': [time_s, omega.size, omega[0], omega[-1]],
        'bubble classes': [v for d, n in zip(model.DIAMETERS_CM, model.NUMBERS) for v in (d, 100.0*n)] + slips,
        'fitted ranges': [math.exp(speed.LNU_LO), top, *np.exp([speed.LNS_LO, speed.LNS_HI]), top + max(slips)],
        'circuit and zeros': [H/u + loop, 4.0*math.pi*u/H, 2.0*math.pi*u/H],
        'share of the second class': [model.two_classes(20.0, v)[1][1] for v in (1.0, 20.0)],
        'numbers of records': [n['control'], n['fixed'], n['slip-1'], n['averaged'], 6*n['fixed'], 6*n['control'],
                               len(CASES)], 'finer model': [cells['data'], cells['data']/cells['fit']],
        'frequency scale': [omega.size/time_s, speed.OMEGA_REF_RAD_S/(2.0*math.pi)],
        'phase of the pattern': [3.0*H/u, 3.0*H/u/(2.0*math.pi)], 'pairs of a limit': [n['slip-1']/model.LIMIT_STRIDE],
        'comparison spectra': [model.TABLES['background']['omega_rad_s'], len(model.BANDS)]
        + [100.0*v for v in model.TABLES['spread']['relative_sd']],
        'thresholds': [order.size, model.rank(order, 10), model.rank(order, 5)],
        'detectable coverage': detectable(1000, 860, 940) + detectable(500, 423, 473),
        'lowest of six': [100.0*(1.0 - (1.0 - binom.cdf(167, 200, 0.9))**6)],
        'fixed speed': [*model.FIXED, model.two_classes(20.0, 5.0)[0][1]],
        'central interval': [100.0*float(v[model.covers(v)][0]), 100.0*float(np.ptp(v[model.covers(v)]))],
        'ranges of the speed': np.geomspace(math.exp(speed.LNU_LO), top, 6).tolist(),
        'speeds of the check': [bins.U_NODES, 100.0*model.CHECK['level']],
        'longest record': [max(lengths), max(lengths)*time_s/3600.0], 'averaged bands': [speed.N_BLOCKS]}


# ---- numbers from the model without a simulated record ----
def curve_numbers(results: Results) -> dict:
    """Every number of class ``curve`` whose data sets are there."""
    p = {d: doc['precision'] for d, doc in results.sets.items()}
    out = {f'standard error/{d}': [q['standard_error']] for d, q in p.items()}
    ends, each, most = (lambda v: (min(v), max(v))), list, (lambda v: [max(v)])

    def over(name: str, sets, function, pick):
        if all(d in p for d in sets):
            out[name] = [float(x) for x in pick([function(p[d], p[d]['standard_error']) for d in sets])]
    by = {c: [d for d in SETS if d.endswith(c)] for c in model.CHANNELS}
    outer = by['C1'] + by['C2']
    over('standard error in percent', SETS, lambda q, e: 100.0*e, ends)
    over('one detector', SETS, lambda q, e: q['one_detector']/e, ends)
    above = lambda q, e: 100.0*(q['by_band_edge'][q['band_edges_rad_s'].index(3.0)]/e - 1.0)
    over('above 3 rad/s/C1 and C2', outer, above, most)
    over('above 3 rad/s/C3', by['C3'], above, each)
    over('smooth spectrum/C1 and C2', outer, lambda q, e: q['smooth_spectrum']/e, ends)
    over('smooth spectrum/C3', by['C3'], lambda q, e: q['smooth_spectrum']/e, each)
    over('background/unknown', SETS, lambda q, e: q['background']['unknown'][1]/e, ends)
    over('background/known', SETS, lambda q, e: q['background']['known'][1]/e, ends)
    for c in model.CHANNELS:
        over(f'background/independent/{c}', by[c], lambda q, e: q['background']['independent'][1]/e, ends)
        over(f'longer records/one/{c}', by[c], lambda q, e: 100.0*q['longer_records']['limit'][0], each)
        over(f'longer records/longest/{c}', by[c], lambda q, e: 100.0*q['longer_records']['limit'][-1], each)
        for i, spread in enumerate(('5', '10')):
            over(f'spread of speeds/{spread}/{c}', by[c],
                 lambda q, e, j=i: abs(q['spread'][j]['shift_in_standard_errors']), most)
    if '1g-C3' in results.sets:
        s = results.sets['1g-C3']['signal_over_noise']
        w, y = np.array(s['omega']), np.array(s['u20'])
        top = 1 + np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (w[1:-1] > 0.3) & (w[1:-1] < 0.8))
        out['peak of the circuit'] = [float(w[top[np.argmax(y[top])]])] if top.size else [0.0]
    size = list({d[:2]: doc['signal_of_all_channels'] for d, doc in results.sets.items()}.values())
    if len(size) == 2:                                      # the measured noise as printed, at the same frequency
        omega = model.disk_bins.bin_omegas()
        band = omega.size*(omega[1] - omega[0])/(2.0*math.pi)
        level = [(density/v['at_0.2344_hz'], v['at_0.3_rad_s']) for v in size for density in MEASURED]
        out['void fraction'] = [100.0*math.sqrt(x*band) for x in ends([x for x, _v in level])]
        out['counts per second'] = ends([2.0/(0.01*x*v) for x, v in level])
        out['cancellation'] = [v['at_0.3_rad_s']/v['mean_0.5_to_2_hz'] for v in size]
    return out


# ---- readings: numbers that are shown and not judged ----
def count_readings(source) -> dict:
    """What the text says about all sets together, from counts and limits: of the paper or of the calculation here."""
    out = {}

    def put(name: str, measure: str, function, rows=None):
        c = [source.count(f'{measure}/{r}') for r in rows or [f'{d}/{s}' for d, s in CASES]]
        if None not in c and all(n for _k, n in c):
            out[name] = [float(v) for v in function(c)]
    share = lambda c: [100.0*k/n for k, n in c]
    first = lambda c: [k for k, _n in c]
    ends = lambda v: (min(v), max(v))
    bars = lambda c: [share_interval(*x) for x in c]
    ranges = [f'{d}/{i}' for d in SETS for i in range(1, 6)]
    put('one speed/central', 'central', lambda c: ends(first(c)) + ends(share(c)), SETS)
    put('one speed/conformal', 'conformal', lambda c: ends(first(c)), SETS)
    put('one speed/fixed, without the lowest', 'fixed', lambda c: ends(sorted(share(c))[1:]), SETS)
    put('one speed/fixed, lowest', 'fixed', lambda c: [min(share(c))], SETS)
    put('false alarms by set', 'alarm', lambda c: ends(first(c)), SETS)
    put('one speed/by range', 'speed', lambda c: ends(share(c)), ranges)
    put('one speed/half width by range', 'speed', lambda c: ends([0.5*(v[2] - v[1]) for v in bars(c)]), ranges)
    put('two speeds/covered', 'covered', lambda c: (*ends(share(c)), max(first(c))))
    put('two speeds/found', 'found', lambda c: ends(share(c)))
    put('two speeds/found like false alarms', 'found', lambda c: [sum(v[1] <= 5.0 <= v[2] for v in bars(c))])
    put('two speeds/most wrong intervals unseen', 'unseen', lambda c: [sum(v[1] > 50.0 for v in bars(c))])
    put('two speeds/covered after', 'after', lambda c: ends(share(c)))
    put('two speeds/change by the check', 'after', lambda c: ends(
        [a - 100.0*k/n for a, (k, n) in zip(share(c), (source.count(f'covered/{d}/{s}') for d, s in CASES))]))
    deep = [f'{d}/{s}' for d, s in CASES if d.endswith('C3') and model.SLIPS[s] >= 5.0]
    small = [f'{d}/{s}' for d, s in CASES if not d.endswith('C3') and model.SLIPS[s] <= 2.0]
    put('C3 from 5 cm/s/covered', 'covered', lambda c: map(sum, zip(*c)), deep)
    put('C3 from 5 cm/s/unseen', 'unseen', lambda c: ends(share(c)), deep)
    put('small slips/lost', 'covered', lambda c: ends([100.0 - v for v in share(c)]), small)
    limits = {f'{d}/{s}': source.limit(d, s) for d, s in CASES if (d[3:], s) != NO_LIMIT}
    if None not in limits.values():
        out['small slips/limit'] = [max(limits[v] for v in small)]
        out['limits below one half'] = [sum(v < 50.0 for v in limits.values()), len(limits)]
        for c in model.CHANNELS:
            rows = [v for v in limits if v[3:5] == c]
            put(f'distance to the limit/{c}', 'found',
                lambda c, r=rows: [max(limits[v] - x for v, x in zip(r, share(c)))], rows)
    return out


def record_readings(results: Results) -> tuple:
    """The readings that need the values per record. An offset of the fitted speed (median of ln u) is a pair of
    values over the data sets, beside the outermost ends of their 95 % intervals."""
    out, spans = {}, {}
    ends = lambda v: [min(v), max(v)]

    def offset(name: str, sets, slip: str, of: str, everything: bool = False):
        rows = []
        for q in [c['values'] for c in results.cases(sets, (slip,)) or ()]:
            speed = {'salt': q['u'], 'second': q['second_u'], 'mean': mean_speed(q)}[of]
            keep = everything | (q['second_u'] <= 40.0)
            rows.append(median_interval((q['median_lnu'] - np.log(speed))[keep]))
        if rows:
            out[name] = ends([r[0] for r in rows])
            spans[name] = min(r[1] for r in rows), max(r[2] for r in rows)
    for c in model.CHANNELS:
        for of in ('second', 'mean'):
            offset(f'fitted speed at 20 cm/s/{c}/{of}', [f'{m}-{c}' for m in model.MEDIA], 'slip-20', of)
    offset('fitted speed/salt/slip 1', SETS, 'slip-1', 'salt')
    offset('fitted speed/salt/slip 20', SETS, 'slip-20', 'salt')
    offset('fitted speed/salt/slip 20, all records', SETS, 'slip-20', 'salt', True)
    for name, laws in {'slips 1 and 2': SLIPS[:2], 'slip 5': SLIPS[2:3], 'slip 10': SLIPS[3:4], 'slip 20': SLIPS[4:],
                       'one speed': ('control',)}.items():
        if c := results.cases(SETS, laws):
            at = [100.0*v['counts']['at_highest_u']/v['counts']['records'] for v in c]
            out[f'fits at 40 cm/s/{name}'] = ends(at)
    if c := results.cases(SETS, ('control',)):
        out['limit/one speed'] = ends([limit_percent(v['limit']) for v in c])
    if c := results.cases(SETS, SLIPS):
        every, within = results.count('top/every')[0], results.count('top/two')[0]
        out['fits at 40 cm/s/second class above'] = [every - within, every]
        out['two speeds/conformal'] = [max(v['counts']['conformal'] for v in c)]
        most = max(v['counts']['interval_not_above'] for v in c)
        out['a wider range'] = [most, 100.0*most/c[0]['counts']['records']]
        out['second class within the range/unseen'] = [sum(
            v[WITHIN]['wrong'] > 0 and share_interval(v[WITHIN]['unseen'], v[WITHIN]['wrong'])[1] > 50.0 for v in c)]
    if c := results.cases(('1g-C1', '2g-C1'), SLIPS[:2]):
        out['distance of the classes'] = ends([v['median_distance_of_classes_in_sd'] for v in c])
    if c := results.cases(('1g-C1', '2g-C1', '1g-C2', '2g-C2'), SLIPS[:2]):
        out['limit/median of the pairs'] = ends([100.0*float(np.median(v['limit'])) for v in c])
        out['limit/highest pair in 2g-C2'] = [100.0*max(v['limit']) for v in c[-2:]]
    return out, spans


# ---- the table ----
def show(values) -> str:
    return ', '.join(f'{v:.4g}' if abs(v) < 1.0e+4 else f'{v:.3g}' for v in values)


def share_text(k: int, n: int) -> str:
    return f'{k} of {n}, ' + '{:.1f} % ({:.1f} to {:.1f})'.format(*share_interval(k, n))


def mean_row(results: Results, key: str):
    """``(value, standard error)`` of a median standard deviation or of a limit for any test."""
    _kind, name, *law = key.split('/')
    case = results.case(name, *(law or ('fixed',)))
    if case and law:
        return limit_percent(case['limit']), 100.0*float(np.std(case['limit'], ddof=1))/math.sqrt(len(case['limit']))
    if case:
        x, lo, hi = median_interval([v for v in case['values']['sd_lnu'] if v == v])
        return x, 0.25*(hi - lo)


def make_rows(paper: Paper, results: Results) -> list:
    """One row per entry: the printed text, the value here, and a word."""
    records, spans = record_readings(results)
    here = dict(setting=settings_numbers(), curve=curve_numbers(results), reading=count_readings(results) | records)
    printed, rows = count_readings(paper), []
    for e in paper.entries:
        kind, key, value, word, follows = e['class'], e['id'], None, MISSING, None
        row = {k: e[k] for k in ('id', 'class', 'place', 'also_in', 'text', 'note') if k in e}
        if kind in LEVEL:
            found = total(results, key[4:]) if kind == 'sum' else results.count(key)
            row['paper'] = share_text(e['k'], e['n'])
            if found and found[1]:
                value, row['counts'] = share_text(*found), list(found)
                level = (SMALL if key.removeprefix('sum/').split('/')[0] in WITH_THRESHOLD else LEVEL)[kind]
                word = INSIDE if compare_counts(e['k'], e['n'], *found, level) else OUTSIDE
            if kind == 'sum':
                follows = total(paper, key[4:]) == (e['k'], e['n'])
            elif 'percent' in e:
                follows = all(near(v, t) for v, t in zip(share_interval(e['k'], e['n']), e['percent']))
        else:
            row['paper'] = ', '.join(e['values'])
            if kind == 'mean':
                if found := mean_row(results, key):
                    value = f'{found[0]:.4g} (standard error {found[1]:.2g})'
                    z, own = (Z_LIMIT, e['standard_error']) if key.startswith('limit/') else (Z, found[1])
                    word = INSIDE if near(found[0], e['values'][0], z*math.hypot(own, found[1])) else OUTSIDE
            else:
                found = here[kind][key] if kind == 'setting' else here[kind].get(key)
                if found is None and '/slip-' in key and results.cases(*([v] for v in key.split('/')[1:])):
                    found = [results.limit(*key.split('/')[1:])]
                if found is not None:
                    value = show(found) + (f' (95 % intervals within {show(spans[key])})' if key in spans else '')
                    tests = [v > float(t) if e.get('rule') == 'above' else near(v, t)
                             for v, t in zip(found, e['values'], strict=True)]
                    word = BESIDE if kind == 'reading' else INSIDE if all(tests) else OUTSIDE
                if kind == 'reading' and key in printed:
                    follows = all(near(v, t) for v, t in zip(printed[key], e['values'], strict=True))
        if kind != 'setting' and value is not None and results.mode != 'full':
            word = BESIDE
        arithmetic = {} if follows is None else dict(paper_arithmetic=FOLLOWS if follows else DIFFERS)
        rows.append(dict(row, here=value, word=word, **arithmetic))
    return rows


def table_text(paper: Paper, results: Results, rows: list, counts: dict) -> str:
    doc, here = paper.doc, f'{results.mode} mode, {", ".join(results.sets)}' if results.sets else 'only the settings'
    lines = [doc['paper'], doc['data_sets'], f'Calculation here: {here}', '; '.join(f'{w}: {counts[w]}' for w in WORDS),
             '', *SENTENCES, doc['not_shown'], '', *(f'{k}: {v}' for k, v in doc['classes'].items())]
    for before, r in zip([{'place': None}, *rows], rows):
        lines += ['', r['place']] if r['place'] != before['place'] else []
        lines += [f'  {r["id"]} [{r["class"]}]: {r["word"]}',
                  f'      printed: {r["text"]}' + (f' (also {", ".join(r["also_in"])})' if 'also_in' in r else ''),
                  f'      paper: {r["paper"]}; here: {r["here"] or "-"}']
        lines += [f'      {r[k]}' for k in ('note', 'paper_arithmetic') if r.get(k, FOLLOWS) != FOLLOWS]
    lines += ['', 'Numbers of the paper that are left out']
    lines += [f'  {e["place"]}: {e["text"]}\n      {e["reason"]}' for e in doc['not_listed']]
    return '\n'.join(lines) + '\n'


# ---- the figures as numbers ----
def figure_tables(paper: Paper, results: Results) -> dict:
    """Header and rows of the six tables; a figure without its input has the header only."""
    interval = ('percent', 'low', 'high')
    out = {1: [('data set', 'rad/s', 'signal over noise, 20 cm/s', 'signal over noise, 20 and 25 cm/s')],
           2: [('data set', 'quantity', 'rad/s', 'value')],
           3: [('data set', 'slip cm/s', 'covered', 'records', *interval, 'paper percent')],
           4: [('data set', 'record', 'salt speed cm/s', 'mean bubble speed cm/s', 'second class cm/s',
                'fitted speed cm/s', 'fit at the 40 cm/s limit')],
           5: [('data set or channel', 'records', 'slip or speed cm/s', 'at 40 cm/s', 'number', 'percent')],
           6: [('data set', 'records', 'slip cm/s', 'found', 'number', *interval, 'limit percent', 'paper percent')]}
    counted = lambda key: (*results.count(key), *share_interval(*results.count(key)))
    printed = lambda key: share_interval(*paper.count(key))[0]
    for d, doc in results.sets.items():
        s, p, share = doc['signal_over_noise'], doc['precision'], model.two_classes(20.0, 5.0)[1]
        out[1] += [(d, w, a, share[0]*a + share[1]*b) for w, a, b in zip(s['omega'], s['u20'], s['u25'])]
        out[2] += [(d, 'standard error up to this frequency', w, y)
                   for w, y in zip(p['band_edges_rad_s'], p['by_band_edge'])]
        out[2] += [(d, f'growth with {name}', '', v/p['standard_error']) for name, v in {
            'an unknown smooth spectrum': p['smooth_spectrum'], 'six detectors': p['six_detectors'],
            **{f'a background, {k}': v[1] for k, v in p['background'].items() if k != 'power'}}.items()]
        for law, case in doc['sets'].items():
            c, slip = case['counts'], f'{model.SLIPS.get(law, 0.0):g}'
            if law in SLIPS or law == 'control':
                out[5].append((d, 'by slip' if law in SLIPS else 'one speed', slip, c['at_highest_u'], c['records'],
                               100.0*c['at_highest_u']/c['records']))
            if law in SLIPS:
                key, limited = f'{d}/{law}', (d[3:], law) != NO_LIMIT
                out[3].append((d, slip, *counted(f'covered/{key}'), printed(f'covered/{key}')))
                out[6].append((d, 'all', slip, *counted(f'found/{key}'), results.limit(d, law) if limited else '',
                               printed(f'found/{key}')))
        if q := results.values(d, 'slip-20'):
            out[4] += [(d, i, *map(float, v[:4]), int(v[4] == 1)) for i, v in
                       enumerate(zip(q['u'], mean_speed(q), q['second_u'], q['fit_u'], q['at_u']))]
            out[6].append((d, 'second class at 40 cm/s or less', '20', *counted(f'within/{d}'), '',
                           printed(f'within/{d}')))
    for c in model.CHANNELS:
        q = [v for m in model.MEDIA for s in SLIPS if (v := results.values(f'{m}-{c}', s))]
        speed, at = (np.concatenate([v[k] for v in q]) if q else np.zeros(0) for k in ('second_u', 'at_u'))
        for lo in range(10, 60, 5):
            on = (speed >= lo) & (speed < lo + 5)
            if on.any():
                k, n = int((at[on] == 1).sum()), int(on.sum())
                out[5].append((c, 'by speed of the second class', f'{lo} to {lo + 5}', k, n, 100.0*k/n))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, metavar='DIR', help='a new directory')
    parser.add_argument('--model', type=Path, nargs='+', default=[], metavar='DIR',
                        help='directories written by salt_speed_model.py run')
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise ValueError(f'{args.out} exists')
        paper, results = Paper(), Results(args.model)
        rows, figures = make_rows(paper, results), figure_tables(paper, results)
        counts = {w: sum(r['word'] == w for r in rows) for w in WORDS}
        outside = [r['id'] for r in rows if r['word'] == OUTSIDE]
        doc = {k: paper.doc[k] for k in ('paper', 'data_sets', 'not_shown', 'classes')}
        doc |= dict(sentences=SENTENCES, mode=results.mode, datasets=list(results.sets), words=counts, outside=outside,
                    rows=rows, left_out=paper.doc['not_listed'])
        text, table = table_text(paper, results, rows, counts), json.dumps(doc, indent=1, allow_nan=False) + '\n'
        args.out.mkdir(parents=True)
        for i, lines in figures.items():
            with (args.out/f'figure-{i}.csv').open('x', newline='', encoding='utf-8') as f:
                csv.writer(f, lineterminator='\n').writerows(lines)
        (args.out/'table.txt').write_text(text, encoding='utf-8')
        (args.out/'table.json').write_text(table, encoding='utf-8')
    except Exception as exc:                                # noqa: BLE001
        print(f'error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print('; '.join(f'{w}: {counts[w]}' for w in WORDS), *(f'{OUTSIDE}: {k}' for k in outside),
          f'written: {args.out}', paper.doc['data_sets'], *SENTENCES, paper.doc['not_shown'], sep='\n')
    return 1 if outside else 0


if __name__ == '__main__':
    sys.exit(main())
