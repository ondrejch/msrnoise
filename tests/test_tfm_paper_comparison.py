"""Comparison of a rerun with the printed numbers (``scripts/tfm_paper_numbers.py``): the verdicts, and the whole program.

The program works here on a made-up work directory (``tfm_paper_runs.py``) with the full number of small runs. Their
answers follow from closed forms, so the values and their standard errors are worked out here a second time, without the
program: means over the runs, ratios of runs on the same histories, offsets that are multiplied and not added, and
standard errors by leaving out one run after another. No transport, no record of our runs, and no ``openmc`` package.

The rule under test: every exact number agrees; of the statistical ones no more than one, or 2 %, whichever is more, lie
outside max(limit, tolerance), and none beyond twice that; the kernels are held to the same rule by themselves. The limit takes
the scatter of one run from both sides together and is t standard errors of the difference; so one run is enough to be judged.
The factor t is that of Student's distribution for 0.27 % on both sides together. Only runs as long as ours are judged, and the
kernels of the MSRE above 100 rad/s, with what takes them in, only with as many runs as ours; the others stand beside our values
without a verdict. Limits are worked out here from the formula (:func:`limit_of`), with t from the incomplete beta function, held
against the table of the Guide to the Expression of Uncertainty in Measurement (GUM, table G.2), and the share of honest runs
outside is counted with random numbers. The exit status is 0 passed, 1 not passed or nothing judged, 2 invalid input.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import tfm_paper_runs as made
from tfm_paper_runs import BINS, OMEGA, SERIES, SINGLE, TYPES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tfm_paper_numbers as N  # noqa: E402

LISTED = json.loads((ROOT / 'configs' / 'tfm' / 'paper_numbers.json').read_text(encoding='utf-8'))
JUDGED = ('agrees', 'outside', 'far outside')
NOT_JUDGED = 'not judged'
SHORTER, LONGER, FEWER, MORE = (f'{x} runs than ours' for x in ('shorter', 'longer', 'fewer', 'more'))
FIXED, SALT = 'triga-fixed-source', 'msre-second-salt'
# t for 99.73 % by degrees of freedom (GUM, table G.2)
TABLE = {1: 235.80, 2: 19.21, 3: 9.22, 4: 6.62, 5: 5.51, 6: 4.90, 8: 4.28, 10: 3.96, 20: 3.42, 25: 3.33, 50: 3.16, 100: 3.077}


def student(degrees):
    """What |t| exceeds as often as a normal variable exceeds three standard deviations."""
    from scipy.optimize import brentq
    from scipy.special import betainc
    if math.isinf(degrees):
        return 3.0
    often = math.erfc(3 / math.sqrt(2))
    return brentq(lambda t: betainc(degrees / 2, 0.5, degrees / (degrees + t * t)) - often, 2.9, 1e3, xtol=1e-13, rtol=1e-14)


def limit_of(ours, theirs):
    """(limit, degrees of freedom) from {set: (standard deviation for one run, runs, degrees of freedom, ...)}.

    One set: S^2 = ((n - 1) s^2 + (m - 1) s'^2)/(n + m - 2), and t^2 S^2 (1/n + 1/m) is the square of the limit. The variances of
    several sets are added; a share a of the sum with nu degrees of freedom adds a^2/nu to the reciprocal of theirs."""
    variance, freedom = [], []
    for name, (s, n, nu, *_) in ours.items():
        s2, m, nu2, *_ = theirs[name]
        variance.append((nu * (s or 0) ** 2 + nu2 * (s2 or 0) ** 2) / (nu + nu2) * (1 / n + 1 / m))
        freedom.append(nu + nu2)
    total = sum(variance)
    degrees = 1 / sum((v / total) ** 2 / nu for v, nu in zip(variance, freedom))
    return student(degrees) * math.sqrt(total), degrees


def runs(s, n):
    return N.Scatter(s, n, n - 1)


def entry(kind='statistical', rule='rounds', printed='1.0', step='0.1', unit='1', name='text.x', **more):
    return {'id': name, 'class': kind, 'rule': rule, 'printed': printed, 'rounding_step': step, 'unit': unit, **more}


def listed_entry(name):
    return next(e for e in LISTED['numbers'] if e['id'] == name)


def judge(x, value, tol=0.1, ours=None, here=None, complete=False, **kw):
    """(verdict, limit, degrees of freedom, reason) of a number with these scatters by set."""
    return N.compare(entry(**kw), (x, here or {}), {'value': value, 'scatter': ours or {}, 'tol': tol}, complete)


# ------------------------------------------------------------------ one number

def test_the_factors_are_those_of_the_table():
    for degrees, t in TABLE.items():
        assert student(degrees) == pytest.approx(t, abs=0.006 if t < 100 else 0.06), degrees


# (s, n, h) of our runs, the same of those here, degrees of freedom, and the variance of the difference, worked out by hand
@pytest.mark.parametrize('ours, here, degrees, variance', [
    ((2, 5), (None, 1), 4, 4 * (1 / 5 + 1)),                            # one run here, or in our own set: the scatter of the other
    ((None, 1), (2, 3), 2, 4 * (1 + 1 / 3)), ((None, 1), (1, 2), 1, 1.5),
    ((2, 5), (3, 5), 8, 6.5 * 2 / 5), ((2, 3), (3, 9), 10, 8 * (1 / 3 + 1 / 9)),
    ((3, 9), (2, 3), 10, 8 * (1 / 3 + 1 / 9)), ((7, 2), (1, 50), 50, 1.96 * (1 / 2 + 1 / 50)),
    ((0, 4), (3, 4), 6, 4.5 * 2 / 4), ((0, 5), (None, 1), 4, 0)])                                           # no scatter at all
def test_the_limit_of_one_set_of_runs(ours, here, degrees, variance):
    """The limit itself is inside, twice the limit is not yet far outside, and a larger tolerance takes the place of the limit."""
    limit = TABLE[degrees] * math.sqrt(variance)
    a, b = {'triga': runs(*ours)}, {'triga': runs(*here)}
    says, given, nu, why = judge(8.0, 8.0, 1e-3, a, b)
    assert (says, nu, why) == ('agrees', pytest.approx(degrees, rel=1e-12), None)
    assert given == pytest.approx(max(limit, 1e-3), rel=2e-3)                                # the table has three digits
    if not limit:
        return
    limit = student(degrees) * math.sqrt(variance)
    assert given == pytest.approx(limit, rel=1e-9) == pytest.approx(limit_of(a, b)[0], rel=1e-9)
    small = [{'triga': x['triga']._replace(sd=None if x['triga'].sd is None else 1e-9 * x['triga'].sd)} for x in (a, b)]
    assert judge(8.0, 8.0, 1e-12, *small)[1] == pytest.approx(1e-9 * limit, rel=1e-9)
    for sign in (1, -1):
        for off, says in ((1 - 1e-8, 'agrees'), (1 + 1e-8, 'outside'), (2 - 1e-8, 'outside'), (2 + 1e-8, 'far outside')):
            assert judge(sign * off * limit, 0.0, 1e-3, a, b)[0] == says, (sign, off)
    assert judge(3 * limit, 0.0, 2 * limit, a, b)[:2] == ('outside', 2 * limit)


def test_limits_against_sixty_runs():
    """What the help of the program says: about 3.2, 2.2, 1.8, 1.6, and 0.8 standard deviations of one run."""
    limits = [judge(0.0, 0.0, 1e-9, {'triga': runs(1.0, 60)}, {'triga': runs(1.0 if m > 1 else None, m)})[1] for m in (1, 2, 3, 4, 20)]
    assert limits == pytest.approx([3.2, 2.2, 1.8, 1.6, 0.8], abs=0.055)


def test_the_limit_of_several_sets():
    """Variances 9 and 16 with 4 and 8 degrees of freedom: 25^2/(81/4 + 256/8) = 11.96 degrees of freedom."""
    a = {'triga': runs(math.sqrt(7.5), 5), FIXED: runs(math.sqrt(40), 5)}
    b = {'triga': runs(None, 1), FIXED: runs(math.sqrt(40), 5)}
    degrees = 625 / (81 / 4 + 256 / 8)
    for scale in (1.0, 1e-90):                                               # the squares of small variances do not vanish
        x, y = ({k: v._replace(sd=None if v.sd is None else scale * v.sd) for k, v in z.items()} for z in (a, b))
        assert N.pooled_limit(x, y) == (pytest.approx(5 * scale * student(degrees), rel=1e-9), pytest.approx(degrees, rel=1e-12), None)
    assert limit_of(a, b) == pytest.approx((5 * student(degrees), degrees), rel=1e-12)
    # a set without scatter has no part, whatever its number of runs
    a[FIXED], b[FIXED] = runs(0.0, 2), runs(0.0, 60)
    assert N.pooled_limit(a, b) == (pytest.approx(3 * student(4), rel=1e-9), pytest.approx(4, rel=1e-12), None)
    # one run of one of the sets here
    a = {'triga': runs(1.0, 60), FIXED: runs(2.0, 4)}
    b = {'triga': runs(1.5, 3), FIXED: runs(None, 1)}
    assert N.pooled_limit(a, b)[:2] == pytest.approx(limit_of(a, b), rel=1e-9)


def test_two_errors_of_zero_leave_the_tolerance():
    for m in (1, 2, 60):
        here = {'triga': runs(0.0 if m > 1 else None, m)}
        assert [judge(8.0 + x, 8.0, 0.25, {'triga': runs(0.0, 60)}, here)[:2] for x in (0.25, 0.5, 0.75)] == [
            ('agrees', 0.25), ('outside', 0.25), ('far outside', 0.25)]


@pytest.mark.parametrize('m', [1, 2, 4])
def test_honest_runs_are_outside_in_a_quarter_of_a_percent(m):
    """Sixty runs of ours and m here, drawn from one normal distribution: 0.27 % of the differences are beyond the limit, with
    four standard deviations of the count allowed."""
    g, draws = np.random.default_rng(20261226 + 10 * m), 400_000
    ours = g.standard_normal(draws) / math.sqrt(60)
    s = np.sqrt(g.chisquare(59, draws) / 59)
    here = g.standard_normal((m, draws))
    s2 = here.std(axis=0, ddof=1) if m > 1 else np.zeros(draws)
    limit = student(58 + m) * np.sqrt((59 * s ** 2 + (m - 1) * s2 ** 2) / (58 + m) * (1 / 60 + 1 / m))
    off = np.abs(here.mean(axis=0) - ours)
    assert np.mean(off > limit) == pytest.approx(0.0027, abs=4 * math.sqrt(0.0027 / draws))
    assert np.mean(off > 2 * limit) < 2e-5
    given = [N.pooled_limit({'triga': runs(a, 60)}, {'triga': runs(b if m > 1 else None, m)})[0] for a, b in zip(s[:25], s2[:25])]
    assert given == pytest.approx(limit[:25], rel=1e-9)


@pytest.mark.parametrize('ours, here, reason', [
    ({}, {}, 'its error is not from the scatter of runs'), ({}, {'triga': runs(1.0, 60)}, 'its error is not from the scatter of runs'),
    ({'triga': runs(1.0, 60), FIXED: runs(1.0, 4)}, {'triga': runs(1.0, 60)}, 'no runs of triga-fixed-source'),
    ({'triga': runs(1.0, 60)}, {}, 'no runs of triga'),
    ({'triga': runs(None, 1)}, {'triga': runs(None, 1)}, 'rests on one run, also in our own set'),
    ({'triga': runs(1.0, 60)}, {'triga': runs(1.0, 60), 'msre': runs(1.0, 60)}, 'does not depend on msre in our own set')])
def test_a_value_whose_scatter_is_not_known_is_not_judged(ours, here, reason):
    """That is neither a reason to pass nor one to fail, and the reason is given."""
    for x in (8.0, 9.0, 800.0):
        assert judge(x, 8.0, 0.5, ours, here, True) == (NOT_JUDGED, None, None, reason)


def test_one_run_of_a_set_that_does_not_matter_in_ours():
    """What it does to the number cannot be seen from one run here, and in our own set it is nothing: the others decide."""
    a = {'triga': runs(1.0, 60)}
    assert judge(8.0, 8.0, 1e-3, a, {**a, FIXED: runs(None, 1)}) == judge(8.0, 8.0, 1e-3, a, a)


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_what_is_not_a_number_never_agrees(bad):
    sets = {'triga': runs(1.0, 60)}
    assert judge(bad, 8.0, 1e9, sets, sets)[0] == judge(bad, 8.0, 1e9, sets)[0] == 'far outside'
    assert judge(bad, 8.0, None, kind='full only', complete=True)[0] == 'outside'
    assert judge(bad, 8.0, None, kind='full only', complete=True, rule='exact')[0] == 'outside'
    for rule in ('rounds', 'at_most', 'at_least', 'exact', 'setting'):
        assert N.compare(entry('exact', rule), (bad, {}), None, True)[0] == 'outside', rule
    if math.isnan(bad):
        assert judge(8.0, bad, 1e9, sets, sets)[0] == 'far outside'


def test_a_full_only_number_agrees_within_a_factor_and_only_in_the_full_set():
    def says(x, value=3.0, complete=True, **kw):
        return judge(x, value, None, kind='full only', complete=complete, **kw)[0]
    assert [says(x) for x in (4.5, 4.51, 2.0, 1.99, -3.0, 0.0)] == ['agrees', 'outside', 'agrees', 'outside', 'outside', 'outside']
    assert says(-4.4, -3.0) == 'agrees' and says(3.0, -3.0) == 'outside'
    assert says(0.0, 0.0) == 'agrees' and says(1e-9, 0.0) == 'outside'
    assert {says(x, complete=False) for x in (3.0, 300.0)} == {'only for the full set'}
    # a number of frequencies: within 3, whatever the factor
    assert [says(x, 40, rule='exact') for x in (37, 43, 36, 44)] == ['agrees', 'agrees', 'outside', 'outside']
    assert says(5, 2, rule='exact') == 'agrees'
    assert says(5, 2, rule='exact', unit='rad/s') == 'outside'


@pytest.mark.parametrize('rule, printed, step, inside, outside', [
    ('rounds', '4.29', '0.01', (4.285, 4.2949), (4.2849, 4.2951)), ('exact', '60', '1', (60,), (59, 61, 60.4)),
    ('setting', '1/3', '0.1', (1 / 3,), (0.33,)), ('exact', '10^7', '1', (1e7,), (1.0001e7,)),
    ('at_most', '2e-14', '1e-14', (2.4e-14, 0.0, -1.0), (2.6e-14,)), ('at_least', '61', '1', (60.6, 100), (60.4,))])
def test_an_exact_number_gives_the_printed_digits(rule, printed, step, inside, outside):
    for values, says in ((inside, 'agrees'), (outside, 'outside')):
        for x in values:
            assert N.compare(entry('exact', rule, printed, step), (x, {}), None, False)[0] == says, x


def test_a_limit_of_the_paper_replaces_the_printed_number():
    e = entry('exact', 'at_most', '3e-9', '1e-9', limit='2e-8')
    assert [N.compare(e, (x, {}), None, True)[0] for x in (2e-8, 2.1e-8)] == ['agrees', 'outside']


def test_what_is_never_judged():
    """Reported numbers, those about our own runs, and numbers without a value or without an expected value."""
    sets = {'triga': runs(1.0, 60)}
    want, rest = {'value': 1.0, 'scatter': sets, 'tol': 0.1}, (None, None, None)
    for x in (1.0, -50.0, math.nan):
        assert N.compare(entry('reported', 'reported'), (x, sets), want, True) == ('reported', *rest)
        assert N.compare(entry('not rerun', no_group='from cited work'), (x, sets), want, True) == (
            'not compared', None, None, 'from cited work')
    assert N.compare(entry('not rerun'), None, None, True) == ('not compared', *rest)
    assert N.compare(entry(), None, want, True) == N.compare(entry('exact'), None, None, True) == ('not computed', *rest)
    assert N.compare(entry('exact', 'setting'), None, None, True) == ('setting', *rest)
    assert N.compare(entry(), (1.0, sets), None, True) == ('no expected value', *rest)
    assert N.gives_printed(entry('reported', 'reported'), 1.0) is None and N.gives_printed(entry(), None) is None


@pytest.mark.parametrize('name, value, tol', [
    ('triga.k', 1.02, 2e-4), ('scalars.k_prompt.msre_C2', 0.99, 2e-4), ('columns.k', -1.5e-5, 2e-4),
    ('beta.blind.triga_R1', 0.0065, 6.5e-6), ('beta.blind.difference.triga_R1', -9.7, None),
    ('time.ifp.triga', 5e-5, 5e-8), ('text.decay.ifp', -140.0, 0.14), ('text.absorption_time.prompt', 137.0, 0.137),
    ('kernels.triga.gain.1-10', 0.3, None), ('text.conditional_matrix.eigenvalue', 1.02, 2e-4)])
def test_the_least_limits(name, value, tol):
    """2e-4 for k; 0.1 % for delayed fractions, times, and decay constants; else half of the last printed digit."""
    e = next(x for x in LISTED['numbers'] if x['id'] == name)
    assert N.tolerance(e, value) == pytest.approx(0.5 * float(e['rounding_step']) if tol is None else tol, rel=1e-12)


def test_the_scatter_of_a_number_over_its_runs():
    """A mean has the standard deviation of its runs. A run without weight is not counted, and one that cannot be left out
    counts, but gives no degree of freedom."""
    x = np.array([2.0, 5.0, 11.0, 4.0])
    rest = [np.delete(x, i).mean() for i in range(4)]
    got = N.scatter_of(x.mean(), rest)
    assert got[1:] == (4, 3) and got.sd == pytest.approx(x.std(ddof=1), rel=1e-12)
    assert got.variance == pytest.approx(x.var(ddof=1) / 4, rel=1e-12)
    assert N.scatter_of(x.mean(), [*rest, x.mean(), x.mean()]) == got
    for lost in (None, math.nan):
        got = N.scatter_of(x.mean(), [lost, *rest[1:]])
        assert got[1:] == (4, 2) and got.sd == pytest.approx(x[1:].std(ddof=1), rel=1e-12)       # of the other three runs
        assert N.scatter_of(1.0, [lost, 1.0]) == (None, 1, 0) and N.scatter_of(1.0, [lost, 2.0]) == (None, 2, 0)
    assert N.scatter_of(1.0, [1.0, 1.0]) is None and N.Scatter(None, 1, 0).variance is None


def test_runs_behind_the_values_of_the_parts():
    """Their standard errors come from the set that is left out one run after another; the mean over the columns has the error of
    its tallies, so no scatter of runs."""
    from tfm_rerun import read_config, run_sets
    sets = {'columns.median': (SALT, 5), 'one_speed.k.mean': ('one-speed/box', 10), 'text.time.step_R1_to_R2.limit': (SERIES, 5),
            'columns.mean': None}
    values, _ = N.compute(N.Runs({}, {}, {**{k: (1.5, 0.25) for k in sets}, 'columns.other': (1.5, None)}), run_sets(read_config()), {})
    for k, x in sets.items():
        value, got = values[k]
        assert value == 1.5 and got == ({x[0]: (pytest.approx(0.25 * math.sqrt(x[1]), rel=1e-14), x[1], x[1] - 1)} if x else {})
    assert values['columns.other'] == (1.5, {})


# ------------------------------------------------------------------ many numbers

def test_one_may_lie_outside_in_a_small_set():
    """One number of a hundred or fewer; two are too many, and one far outside is, however few there are."""
    for judged in (2, 5, 49, 50, 99):
        rest = ['agrees'] * (judged - 2) + ['not judged', 'not computed'] * 100
        assert N.passes(rest + ['outside', 'agrees']) and not N.passes(rest + ['outside', 'outside']), judged
        assert not N.passes(rest + ['far outside', 'agrees']), judged
    assert N.passes(['outside']) and not N.passes(['far outside'])


def test_two_percent_may_lie_outside():
    for judged, allowed in ((100, 2), (149, 2), (150, 3), (199, 3), (200, 4), (450, 9)):
        for others in ([], ['not judged', 'not computed', 'only for the full set'] * 500):
            for n in (allowed, allowed + 1):
                assert N.passes(['outside'] * n + ['agrees'] * (judged - n) + others) is (n == allowed), (judged, n)
    assert not N.passes(['far outside'] + ['agrees'] * 10_000)
    assert N.passes(['agrees'] * 3)


def test_the_limits_of_the_kernels():
    """After the real and the imaginary part come the standard deviations for one run, of every set in ``runs``. The distance is
    that of complex numbers, and the least limit 0.1 % of the expected modulus."""
    want = {'case': {'runs': {'triga': 60, FIXED: 4}, 'births/nu': [[3.0, 4.0, 0.3, 0.1], [3.0, 4.0, 0.3, 0.1], [3.0, 4.0, 1e-9, 0.0]]}}
    spread = [(0.9, 0.2), (0.0, 0.0), (1e-9, 0.0)]
    limits = [limit_of({'triga': (0.3, 60, 59), FIXED: (0.1, 4, 3)}, {'triga': (a, 3, 2), FIXED: (b, 2, 1)})[0]
              for a, b in spread[:2]] + [0.005]
    for off, says in ((0.999, 'agrees'), (1.001, 'outside'), (1.999, 'outside'), (2.001, 'far outside')):
        for way in (1.0, 1j, 0.6 - 0.8j):
            k = [3 + 4j + off * x * way for x in limits]
            got = {'case': {'omega': [1.0, 2.0, 3.0], 'runs': {'triga': 3, FIXED: 2},
                            'births/nu': [[z.real, z.imag, *s] for z, s in zip(k, spread)]}}
            rows = N.compare_kernels(got, want)
            assert [r['limit'] for r in rows] == pytest.approx(limits, rel=1e-9) and {r['verdict'] for r in rows} == {says}
            assert [r['omega'] for r in rows] == [1.0, 2.0, 3.0] and {r['why'] for r in rows} == {None}
            assert [r['difference'] for r in rows] == pytest.approx([off * x for x in limits], rel=1e-9)


def test_kernels_that_are_not_judged():
    """Without fixed-source runs; one fixed-source run takes the scatter of ours."""
    want = {'case': {'runs': {'triga': 60, FIXED: 4}, 'births/nu': [[3.0, 4.0, 0.3, 0.1]]}}

    def row(sets, spread):
        got = {'case': {'omega': [1.0], 'runs': sets, 'births/nu': [[3.0, 4.0, *spread]]}}
        x, = N.compare_kernels(got, want)
        return x['verdict'], x['why'], x['limit']
    assert row({'triga': 60}, [0.3]) == (NOT_JUDGED, 'no runs of triga-fixed-source', None)
    says, why, limit = row({'triga': 60, FIXED: 1}, [0.3, None])
    assert (says, why) == ('agrees', None) and limit == pytest.approx(limit_of(
        {'triga': (0.3, 60, 59), FIXED: (0.1, 4, 3)}, {'triga': (0.3, 60, 59), FIXED: (None, 1, 0)})[0], rel=1e-9)
    assert not N.passes([NOT_JUDGED, 'far outside']) and N.passes([NOT_JUDGED] * 9)


# ------------------------------------------------------------------ the whole program

def listed_for_the_small_meshes():
    """The list of the printed numbers with the bins and boxes of the made-up meshes: x first, and the edges of x and z."""
    out = json.loads(json.dumps(LISTED))
    value = {}
    for tag, mesh in (('A', 'A'), ('R1', 'R1'), ('R2', 'R2'), ('A_prime', 'Ap'), ('R3', 'R3')):
        dims, size = made.DIMS[mesh], made.SIZE[mesh]
        for i, n in enumerate(dims):
            value[f'time.mesh.{tag}.bins_{"xyz"[i]}'] = value[f'mesh.{tag}.bins.{i + 1}'] = n
        value[f'time.mesh.{tag}.bin_size'] = size
        for i, x in enumerate((-dims[0], dims[0], -dims[2], dims[2]), 1):
            value[f'mesh.{tag}.box.{i}'] = x * size / 2
    value['abstract.bin_size.R2'] = made.SIZE['R2']
    for e in out['numbers']:
        if e['id'] in value:
            e['printed'] = repr(value[e['id']])
    return out


def call(work, out, *options):
    return N.main(['--work', str(work), '--out', str(out), '--jobs', '2', *map(str, options)])


def change_without_one_run(cache, work, mesh, seeds):
    """The file of the part for these replicas, which are all that the result of the kernels has."""
    files = [made.folder(work, 'triga', s) for s in seeds] + [
        made.folder(work, FIXED, s, f'export_{mesh}') for s in made.SEEDS[FIXED]]
    key = [N.READER] + [json.loads((x / 'manifest.json').read_text())['artifacts_sha256']['matrices.npz'] for x in files]
    change = {k: v.tolist() for k, v in made.without_one_run(f'triga_{mesh}').items()}
    (cache / 'parts').mkdir(parents=True, exist_ok=True)
    (cache / 'parts' / f'part-fixed-source-runs-{mesh}.json').write_text(
        json.dumps({'key': key, 'values': {f'_without_one_run.{mesh}': [change, None]}}))


@pytest.fixture(scope='module', autouse=True)
def real_exports_only():
    """Two parts need exports that msrnoise accepts, which the made-up runs are not: they are taken off the list, and returned."""
    names = ('kernel-form', 'pooled-point-kinetics')
    with pytest.MonkeyPatch.context() as mp:
        parts = {name: N.PARTS[name] for name in names}
        for name in names:
            mp.delitem(N.PARTS, name)
        yield parts


@pytest.fixture(scope='module')
def base(tmp_path_factory, real_exports_only):
    """The work directory, the expected values that the program writes from it, and its comparison with them."""
    root = tmp_path_factory.mktemp('paper')
    b = types.SimpleNamespace(root=root, work=made.write_work(root / 'work'), numbers=root / 'numbers.json',
                              expected=root / 'expected.json', first=root / 'first', out=root / 'out')
    b.numbers.write_text(json.dumps(listed_for_the_small_meshes()))
    # the series of the one-speed slab take half a minute; their printed values stand for them (another module has them)
    exact = {e['id']: [N.number(e['printed']), None] for e in LISTED['numbers']
             if e['class'] == 'exact' and (e['id'].endswith('.exact') or e['id'].startswith(('one_speed_slab.', 'one_speed_box.t')))
             and not e['run_groups']}
    b.cache = root / 'cache'
    (b.cache / 'parts').mkdir(parents=True)
    (b.cache / 'parts' / 'part-one-speed-exact.json').write_text(json.dumps({'key': [N.READER], 'values': exact}))
    # and what follows from the operator without one of the fixed-source runs (another module has that too)
    for mesh in ('A', 'R1'):
        change_without_one_run(b.cache, b.work, mesh, made.SEEDS['triga'])
    leave_one_out, b.errors = N.jackknife, {}

    def remember(f, d, value):
        found = leave_one_out(f, d, value)
        b.errors.update(found)
        return found
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(N, 'jackknife', remember)
        b.status = [call(b.work, b.first, '--numbers', b.numbers, '--write-expected', b.expected, '--reuse', b.cache)]
        known_errors(b, mp)
        b.status.append(call(b.work, b.out, '--numbers', b.numbers, '--expected', b.expected, '--reuse', b.first, '--reuse', b.cache))
    b.table = json.loads((b.out / 'table.json').read_text())
    b.rows = {r['id']: r for r in b.table['numbers']}
    return b


def known_errors(b, monkeypatch):
    """Take the standard errors of the first call for the same runs: to leave out one run after another takes most of the
    time."""
    monkeypatch.setattr(N, 'jackknife', lambda f, d, value: {k: dict(b.errors[k]) for k in value})


@pytest.fixture
def again(base, tmp_path, monkeypatch, capsys):
    """Compare once more after changes of the expected values or of the list, with the standard errors that are known."""
    known_errors(base, monkeypatch)

    def run(expected=lambda x: None, listed=lambda x: None, work=base.work, *options):
        numbers, values = json.loads(base.numbers.read_text()), json.loads(base.expected.read_text())
        listed(numbers)
        expected(values)
        a, b = tmp_path / 'numbers.json', tmp_path / 'expected.json'
        a.write_text(json.dumps(numbers))
        values['numbers_sha256'] = made.hashlib.sha256(a.read_bytes()).hexdigest()
        b.write_text(json.dumps(values))
        out = tmp_path / f'out{len(list(tmp_path.glob("out*")))}'
        capsys.readouterr()
        status = call(work, out, '--numbers', a, '--expected', b, '--reuse', base.first, '--reuse', base.cache, *options)
        text = capsys.readouterr()
        table = json.loads((out / 'table.json').read_text()) if (out / 'table.json').is_file() else None
        return types.SimpleNamespace(status=status, out=text.out, err=text.err, table=table, folder=out,
                                     rows={r['id']: r for r in table['numbers']} if table else None)
    return run


def value_of(values, name):
    return next(x for x in values['values'] if x['id'] == name)


def statistical(base, verdicts=('agrees',)):
    return [k for k, r in base.rows.items() if r['class'] == 'statistical' and r['verdict'] in verdicts]


def test_the_same_runs_pass_and_every_number_has_a_row(base):
    assert base.status == [0, 0] and base.table['passed'] is True
    assert [r['id'] for r in base.table['numbers']] == [e['id'] for e in LISTED['numbers']]
    kinds = {e['id']: (e['class'], e['rule']) for e in LISTED['numbers']}
    for k, r in base.rows.items():
        kind, rule = kinds[k]
        allowed = {'exact': {'agrees', 'not computed', 'setting'}, 'not rerun': {'not compared'},
                   'reported': {'reported', 'not computed'}, 'statistical': {'agrees', 'not computed', NOT_JUDGED},
                   'full only': {'agrees', 'not computed', 'outside'}}[kind]
        assert r['verdict'] in allowed, r
        assert (r['verdict'] == 'setting') <= (rule == 'setting') and r['class'] == kind
        assert r['why'] if kind == 'not rerun' else True
    given = [r for r in base.rows.values() if r['class'] == 'statistical' and r['computed'] is not None]
    assert judged_line(base.rows) in base.table['summary'] and len(given) - len(statistical(base)) == len(SINGLE_RUN)
    assert len(statistical(base)) > 200 and len(base.table['kernels']) == 4 * 4 * 13
    text = (base.out / 'table.txt').read_text()
    assert all(f'\n{k} ' in text for k in base.rows) and text.endswith('passed\n')
    assert 'Kernels: 208 values compared, none outside.' in text


def test_runs_that_are_not_there_are_named(base):
    missing = base.table['notes']
    for words in ('one-speed/box: 0 of 10 runs', 'triga-earlier-fixed-source: 0 of 2 runs',
                  'msre-columns-and-time-bins/columns: 0 of 2 runs', 'salt-columns: missing 2 of 2 runs of '
                  'msre-columns-and-time-bins/columns-second-salt', 'diffusion-cross-sections: missing 5 of 5 runs'):
        assert any(words in x for x in missing), words
    assert not [x for x in missing if x.startswith(('triga:', 'msre:', 'evaluate', SERIES + ':'))]
    assert base.rows['columns.first_salt.beta']['verdict'] == 'not computed'
    assert all(f'left out: {x}' in base.table['summary'] for x in missing)


def test_the_file_of_expected_values(base):
    """Only the numbers that are compared; no value of a single run and nothing that the exact ones need."""
    kinds = {e['id']: e['class'] for e in LISTED['numbers']}
    x = json.loads(base.expected.read_text())
    assert x['format'] == 'tfm-expected-values/2' and x['n'] == len(x['values'])
    assert x['numbers_sha256'] == made.hashlib.sha256(base.numbers.read_bytes()).hexdigest()
    for v in x['values']:
        r = base.rows[v['id']]
        assert set(v) == ({'id', 'value', 'tol', 'scatter'} if kinds[v['id']] == 'statistical' else {'id', 'value'})
        assert kinds[v['id']] in ('statistical', 'full only', 'reported')
        assert v['value'] == pytest.approx(r['computed'], rel=1e-5, abs=1e-300)
        if v.get('scatter') and None not in [s for s, _, _ in v['scatter'].values()]:
            u = math.sqrt(sum(s ** 2 / n for s, n, _ in v['scatter'].values()))
            assert u == pytest.approx(r['standard_error'], rel=1e-3) and {k: n for k, (_, n, _) in v['scatter'].items()} == r['runs']
            assert abs(v['value'] - r['computed']) <= max(0.01 * u, 1e-11 * abs(v['value']))
    scatter = {v['id']: {k: tuple(s[1:]) for k, s in v['scatter'].items()} for v in x['values'] if 'scatter' in v}
    assert [scatter[k] for k in ('msre.k', 'msre_second_salt.k', 'time_bins.late.msre.production', 'scalars.generation_time_critical.triga_A',
                                 'text.offset.random', 'text.offset.runs', 'time.step.R3_from_R2', 'text.time.unweighted')] == [
        {'msre': (60, 59)}, {SALT: (5, 4)}, {BINS: (2, 1)}, {'triga': (60, 59), FIXED: (4, 3)},
        {'triga': (60, 59), 'triga-random-sites': (8, 7)}, {FIXED: (4, 3)}, {SINGLE: (1, 4)}, {SERIES: (1, 0)}]
    assert x['histories'] == {k: made.HISTORIES[k] for k in {n for v in scatter.values() for n in v}}
    assert 'expected values written, nothing compared' in (base.first / 'table.txt').read_text()


def test_a_new_file_keeps_the_values_that_are_the_same():
    """To the digits written: only a new error is written then, and a value that differs is replaced."""
    def of(*sets):                                                           # standard errors, each from four runs
        return {name: N.Scatter(2 * u, 4, 3) for name, u in zip(('triga', 'msre'), sets)}
    values = {'text.a': (1.2345678, of(0.06, 0.08)), 'text.b': (1.2345678, of(0.1)), 'text.c': (2.5, {}), 'text.d': (0.5, of(1e-9)),
              'text.e': (3.5, {'msre': N.Scatter(None, 1, 0)})}
    text = N.expected_text([entry(name=k) for k in values], values, {}, 'x', {'text.a': 1.23456801, 'text.b': 1.234, 'text.c': 2.5},
                           {'triga': 1e7, 'msre': None, SERIES: 1e6})
    new = json.loads(text)
    assert {x['id']: (x['value'], x['tol'], x['scatter']) for x in new['values']} == {
        'text.a': (1.23456801, 0.05, {'triga': [0.12, 4, 3], 'msre': [0.16, 4, 3]}), 'text.b': (1.23457, 0.05, {'triga': [0.2, 4, 3]}),
        'text.c': (2.5, 0.05, {}), 'text.d': (0.5, 0.05, {'triga': [2e-9, 4, 3]}), 'text.e': (3.5, 0.05, {'msre': [None, 1, 0]})}
    assert new['histories'] == {'triga': 1e7, 'msre': None}


def test_two_percent_of_the_statistical_numbers_may_lie_outside(base, again):
    """The share is taken of the judged statistical numbers alone, not of all the numbers on the
    list."""
    names = statistical(base)
    allowed = len(names) // 50

    def shift(count, by):
        def edit(values):
            for k in names[:count]:
                value_of(values, k)['value'] += by * base.rows[k]['limit']
        return edit
    good, bad = again(shift(allowed, 1.5)), again(shift(allowed + 1, 1.5))
    assert (good.status, bad.status) == (0, 1) and (good.table['passed'], bad.table['passed']) == (True, False)
    assert [r['id'] for r in bad.table['numbers'] if r['verdict'] == 'outside' and r['class'] == 'statistical'] == names[:allowed + 1]
    assert all(f'outside: {k}: ' in bad.out for k in names[:allowed + 1]) and 'NOT PASSED' in bad.out
    far = again(shift(1, 2.5))
    assert far.status == 1 and far.rows[names[0]]['verdict'] == 'far outside'


def test_the_kernels_are_held_to_the_rule_by_themselves(base, again):
    def shift(count, by):
        def edit(values):
            for i in range(count):
                row = values['kernels']['msre_C2']['births/src'][i]
                row[0] += by * max(student(118) * row[2] * math.sqrt(2 / 60), 1e-3 * abs(complex(*row[:2])))
        return edit
    runs = [again(shift(4, 1.5)), again(shift(5, 1.5)), again(shift(1, 2.5))]
    assert [x.status for x in runs] == [0, 1, 1]
    assert [sum(r['verdict'] == 'outside' for r in x.table['kernels']) for x in runs] == [4, 5, 0]
    assert all(r['verdict'] == 'agrees' for r in runs[1].table['numbers'] if r['class'] == 'statistical' and r['verdict'] in JUDGED)
    text = (runs[1].folder / 'table.txt').read_text()
    assert 'Kernels outside their limits:' in text and 'not finite' not in text
    for r in [r for r in runs[1].table['kernels'] if r['verdict'] == 'outside']:
        assert f'\n  {r["kernel"]} at {r["omega"]:.4g} rad/s: {r["difference"]:.3g} against {r["limit"]:.3g}\n' in text


def test_what_decides_and_what_does_not(base, again):
    """A full-only number outside is named, a reported one is not judged, and one exact number that differs is enough."""
    def edit(values):
        value_of(values, 'triga.k.standard_error')['value'] *= 1.6
        value_of(values, 'msre.k.standard_error')['value'] *= 1.4
        value_of(values, 'text.beta.blind.z.triga_R1')['value'] *= -100
    x = again(edit)
    assert x.status == 0 and 'outside: triga.k.standard_error: ' in x.out
    assert [x.rows[k]['verdict'] for k in ('triga.k.standard_error', 'msre.k.standard_error', 'text.beta.blind.z.triga_R1')] == [
        'outside', 'agrees', 'reported']

    def another_list(listed):
        next(e for e in listed['numbers'] if e['id'] == 'time.mesh.R1.bins_z')['printed'] = '3'
    x = again(listed=another_list)
    assert x.status == 1 and x.rows['time.mesh.R1.bins_z']['verdict'] == 'outside'


def linked(work, sets, seeds=None):
    """A work directory with some of the runs."""
    for name in sets:
        for seed in seeds or made.SEEDS[name]:
            target = Path(work) / name / f'seed{seed:03d}'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(sets[name] / name / f'seed{seed:03d}')
    return Path(work)


def compared(base, tmp_path, work, name='out', *options):
    status = call(work, tmp_path / name, '--numbers', base.numbers, '--expected', base.expected, '--reuse', base.first,
                  '--reuse', base.cache, *options)
    path = tmp_path / name / 'table.json'
    return status, {r['id']: r for r in json.loads(path.read_text())['numbers']} if path.is_file() else None


def limits_again(base, rows):
    """The verdict of every judged number that rests on one set of runs, once more from the values and errors in the table and
    the file of expected values; returns the numbers inside, outside, and far outside."""
    want, count = {x['id']: x for x in json.loads(base.expected.read_text())['values']}, {'agrees': 0, 'outside': 0, 'far outside': 0}
    for k, r in rows.items():
        if r['class'] == 'statistical' and r['verdict'] in JUDGED:
            assert set(r['runs']) == set(want[k]['scatter']), k
            if len(r['runs']) == 1:
                (name, m), = r['runs'].items()
                here = (None if m == 1 else r['standard_error'] * math.sqrt(m), m, m - 1)
                limit, degrees = limit_of(want[k]['scatter'], {name: here})
                assert r['limit'] == pytest.approx(max(limit, want[k]['tol']), rel=1e-9), k
                assert r['degrees_of_freedom'] == pytest.approx(degrees, rel=1e-9), k
            share = abs(r['computed'] - want[k]['value']) / r['limit']
            assert r['verdict'] == ('agrees' if share <= 1 else 'outside' if share <= 2 else 'far outside'), k
            count[r['verdict']] += 1
    return list(count.values())


@pytest.mark.parametrize('n', [1, 3, 4])
def test_part_of_the_runs(base, tmp_path, capsys, n):
    """One, three, or four of sixty: the statistical numbers are judged, the full-only ones are not."""
    work = linked(tmp_path / 'work', {'msre': base.work, SALT: base.work}, seeds=range(1, n + 1))
    if n == 1:
        for case in ('msre_C1', 'msre_C2'):                                # the kernels of one replica are not compared
            made.write_case(work, case, seeds=[1])
    status, rows = compared(base, tmp_path, work)
    out = capsys.readouterr().out
    inside, outside, far = limits_again(base, rows)
    assert json.loads((tmp_path / 'out' / 'table.json').read_text())['kernels'] == [] and 'kernels: ' not in out
    assert (rows['scalars.k.msre_C2']['verdict'] == 'agrees') is (n == 1)
    assert inside > 30 and status == int(far > 0 or outside > max(1, (inside + outside) // 50)) == 0
    assert judged_line(rows).startswith(f'judged: {inside + outside} of the ') and judged_line(rows) in out
    assert f'left out: msre: {n} of 60 runs' in out and f'left out: msre-second-salt: {n} of 5 runs' in out
    k = [made.ifp_of('msre', s)[0]['k'] for s in range(1, n + 1)]
    row = rows['msre.k']
    assert row['computed'] == pytest.approx(np.mean(k), rel=1e-14) and (row['verdict'], row['why'], row['runs']) == ('agrees', None, {'msre': n})
    assert row['degrees_of_freedom'] == 58 + n and row['limit'] < 3.3 / math.sqrt(n) * 4.6e-4
    assert row['standard_error'] == (None if n == 1 else pytest.approx(np.std(k, ddof=1) / math.sqrt(n), rel=1e-9))
    assert {r['verdict'] for r in rows.values() if r['class'] == 'full only'} == {'only for the full set', 'not computed'}
    assert rows['msre.k.standard_error']['verdict'] == ('not computed' if n == 1 else 'only for the full set')


def judged_line(rows):
    given = [r['verdict'] for r in rows.values() if r['class'] == 'statistical' and r['verdict'] in (*JUDGED, NOT_JUDGED)]
    n = sum(e['class'] == 'statistical' for e in LISTED['numbers'])
    return f'judged: {sum(v in JUDGED for v in given)} of the {len(given)} statistical numbers that these runs give, of {n} in the paper'


@pytest.mark.parametrize('n', [1, 2, 3])
def test_wrong_runs_do_not_pass(base, tmp_path, capsys, n):
    """The same one, two, or three runs as they are, with a k that is 5 % too high, and with a generation time that is half as
    long again: the first pass, the others do not."""
    def high_k(arrays):
        arrays['k_combined_mean'] *= 1.05
        arrays['ifp_time_num_mean'] *= 1.05

    def long_time(arrays):
        arrays['ifp_time_num_mean'] *= 1.5
    time = 'text.time.msre.ifp'
    for change, wrong in ((lambda arrays: None, ()), (high_k, ('msre.k',)), (long_time, (time,))):
        work = tmp_path / (change.__name__ if wrong else 'right')
        for seed in range(20, 20 + n):
            made.write_run(work, 'msre', seed, change)
        status, rows = compared(base, tmp_path, work, name=f'out-{work.name}')
        out = capsys.readouterr().out
        limits_again(base, rows)
        assert status == bool(wrong) and ('NOT PASSED' in out) is bool(wrong)
        assert {k: rows[k]['verdict'] for k in ('msre.k', time)} == {k: 'far outside' if k in wrong else 'agrees' for k in ('msre.k', time)}


def test_two_runs_of_the_triga(base, tmp_path, capsys):
    """Every statistical number that two replicas and the four fixed-source runs give is judged, the kernels too."""
    seeds, work = (25, 26), linked(tmp_path / 'work', {'triga': base.work}, seeds=(25, 26))
    linked(work, {FIXED: base.work})
    for case in ('triga_A', 'triga_R1'):
        made.write_case(work, case, seeds=seeds)
        change_without_one_run(tmp_path / 'known', work, case[6:], seeds)
    status, rows = compared(base, tmp_path, work, 'out', '--reuse', tmp_path / 'known')
    out = capsys.readouterr().out
    assert limits_again(base, rows)[0] > 100 and status == 0 and 'NOT PASSED' not in out
    given = {k: r for k, r in rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    unknown = {k for k, r in given.items() if r['verdict'] == NOT_JUDGED}
    assert not unknown and 'text.truncation.R1' in given                  # zero, or nearly: then the scatter is that of ours
    row = rows['scalars.generation_time_critical.triga_R1']
    x = made.case_values('triga_R1')['scalars']['Lambda_c_op_s']
    u = [error_of(x[24:26]), leave_one(made.without_one_run('triga_R1')['Lambda_c_op_s'])]
    assert row['runs'] == {'triga': 2, FIXED: 4} and row['standard_error'] == pytest.approx(math.hypot(*u), rel=1e-6)
    own = {'triga': (error_of(x) * math.sqrt(60), 60, 59), FIXED: (2 * u[1], 4, 3)}
    limit, degrees = limit_of(own, {'triga': (u[0] * math.sqrt(2), 2, 1), FIXED: (2 * u[1], 4, 3)})
    assert (row['limit'], row['degrees_of_freedom']) == pytest.approx((limit, degrees), rel=1e-3)      # four digits in the file
    kernels = json.loads((tmp_path / 'out' / 'table.json').read_text())['kernels']
    assert len(kernels) == 2 * 4 * 13 and {r['verdict'] for r in kernels} <= {'agrees', 'outside'}


# The number of fixed-source runs shifts the generation time on the mesh R1 and what follows from it. With n runs here in place
# of our four, x = 4/n - 1, a value is compared with expected + s x (s real, or complex for a kernel), and the limit t sqrt(V) of
# the scatter becomes sqrt(t^2 (V + (u x)^2) + (3 q x (x - 3))^2). The file has [s, u, q] for every number.
EARLIER = 'triga-earlier-fixed-source'
REAL = json.loads((ROOT / 'configs' / 'tfm' / 'expected_values.json').read_text(encoding='utf-8'))
MOVED = REAL['few_histories']
NOT_KNOWN = 'the kernel results rest on different numbers of fixed-source runs, or on none'


def wider(limit, t, u, q, x):
    """The limit from that of the scatter alone, for t standard errors."""
    return math.sqrt(limit ** 2 + (t * u * x) ** 2 + (3 * q * x * (x - 3)) ** 2)


@pytest.mark.parametrize('x, shift, error, missed', [
    (0, 0, 0, 0), (1, 2, 0.1, 0.02), (3, 6, 0.3, 0), (1 / 3, 2 / 3, 0.1 / 3, 0.01 * 8 / 9), (-0.5, -1, 0.05, 0.0175)])
def test_the_shift_and_what_is_not_known_of_it(x, shift, error, missed):
    """From s = 2, u = 0.1, and q = 0.01: the shift keeps its sign, and changes it beyond our runs."""
    for q in (0.01, -0.01):
        assert N.shifted([2, 0.1, q], x) == pytest.approx((shift, error, missed), rel=1e-12)
        assert N.shifted([-2, 0.1, q], x) == pytest.approx((-shift, error, missed), rel=1e-12)
        got = N.shifted([1.2, -1.6, 0.1, q], x)
        assert got[0] == pytest.approx((0.6 - 0.8j) * shift, rel=1e-12) and got[1:] == pytest.approx((error, missed), rel=1e-12)
    assert N.shifted([2, 0.1, 0.01], None) is None and N.shifted([1.2, -1.6, 0.1, 0.01], None) is None


def test_which_runs_a_number_and_a_kernel_go_by():
    """The kernels of a case by its own runs; the numbers by those of both meshes, so there is no shift if they differ. One, two,
    or three runs in place of four are x = 3, 1, and 1/3, and four leave exactly nothing. The two earlier runs move nothing."""
    from tfm_rerun import read_config, run_sets
    sets = run_sets(read_config())
    few = {FIXED: {'numbers': {'a': [2.0, 0.1, 0.01], 'b': [-3.0, 0.2, 0.01]}, 'kernels': {
        'triga_A': {'births/nu': [[1.0, 1.0, 0.1, 0.01]]}, 'triga_R1': {'births/nu': [[4.0, 0.0, 0.1, 0.01], [0.0, 5.0, 0.1, 0.01]]}}},
        EARLIER: {'numbers': {'c': [7.0, 0.1, 0.01]}}}

    def of(a, r1):
        cases = {k: types.SimpleNamespace(fixed_source_runs=n) for k, n in (('triga_A', a), ('triga_R1', r1), ('msre_C1', 0)) if n is not None}
        got = N.shifts(few, cases, sets)
        return {k: [x and pytest.approx(x[0]) for x in v] if isinstance(v, list) else v and pytest.approx(v[0]) for k, v in got.items()}
    assert of(1, 1) == {'a': 6, 'b': -9, 'triga_A births/nu': [3 + 3j], 'triga_R1 births/nu': [12, 15j]}
    assert of(2, 2) == {'a': 2, 'b': -3, 'triga_A births/nu': [1 + 1j], 'triga_R1 births/nu': [4, 5j]}
    assert of(None, 3) == {'a': 2 / 3, 'b': -1, 'triga_R1 births/nu': [4 / 3, 5j / 3]}
    assert of(4, 1) == {'a': None, 'b': None, 'triga_A births/nu': [0], 'triga_R1 births/nu': [12, 15j]}
    assert of(0, 1) == {'a': 6, 'b': -9, 'triga_A births/nu': [None], 'triga_R1 births/nu': [12, 15j]}
    assert N.shifts(few, {'triga_A': types.SimpleNamespace(fixed_source_runs=4)}, sets)['a'] == (0, 0, 0)


@pytest.mark.parametrize('x, s', [(3, 2.0), (1, -2.0), (1 / 3, 2.0), (-1 / 2, -2.0)])
def test_a_number_is_compared_with_the_shifted_value(x, s):
    """The value moves by s x, on either side of ours; the errors of the shift widen the limit, and the degrees of freedom stay."""
    ours, here, u, q = {'triga': runs(0.3, 60)}, {'triga': runs(0.4, 3)}, 0.02, 0.005
    plain, degrees = limit_of(ours, here)
    limit = wider(plain, student(degrees), u, q, x)
    want = {'value': 10.0, 'scatter': ours, 'tol': 1e-3}
    for off, says in ((0, 'agrees'), (0.999, 'agrees'), (1.001, 'outside'), (1.999, 'outside'), (2.001, 'far outside')):
        for sign in (1, -1):
            got = N.compare(entry(), (10 + s * x + sign * off * limit, here), want, False, N.shifted([s, u, q], x))
            assert got == (says, pytest.approx(limit, rel=1e-9), pytest.approx(degrees, rel=1e-9), None), (off, sign)
    assert limit > plain
    assert N.compare(entry(), (10 + s * x, here), {**want, 'tol': 2 * limit}, False, N.shifted([s, u, q], x))[:2] == ('agrees', 2 * limit)
    # no scatter at all: three times the error of the shift, and what its form may miss
    none = {'triga': runs(0.0, 60)}
    assert N.compare(entry(), (10 + s * x, none), {**want, 'scatter': none, 'tol': 0.0}, False, N.shifted([s, u, q], x))[1] == (
        pytest.approx(wider(0, 3, u, q, x), rel=1e-9))


def test_which_reason_comes_first():
    """What no scatter tells first, then the unknown shift, then the number of runs. The length of the runs goes before all of
    them, and none hides what is not a finite number. No other class of number takes part."""
    many, one = {'triga': runs(1.0, 60)}, {'triga': runs(None, 1)}
    want = {'value': 1.0, 'scatter': many, 'tol': 0.1}

    def says(x, here=many, ours=many, shift=N.NO_SHIFT, **more):
        got = N.compare(entry(), (x, here), {**want, 'scatter': ours}, True, shift, **more)
        assert got[0] != NOT_JUDGED or got[1:3] == (None, None)
        return got[0] if got[0] != NOT_JUDGED else got[3]
    for x in (1.0, 50.0):
        assert says(x, shift=None) == says(x, shift=None, unlike=FEWER) == NOT_KNOWN
        assert says(x, one, one, None, unlike=FEWER) == 'rests on one run, also in our own set'
        assert says(x, {}, shift=None, unlike=FEWER) == 'no runs of triga'
        assert [says(x, unlike=y) for y in (FEWER, MORE)] == [FEWER, MORE]
        assert says(x, one, one, None, length=SHORTER, unlike=FEWER) == says(x, length=SHORTER) == SHORTER
    assert says('no such value', length=SHORTER, unlike=FEWER) == 'no such value'
    for x in (math.nan, math.inf, -math.inf):
        for here, ours in ((many, many), (one, one), (one, many), ({}, many), (many, {}), ({**many, 'msre': runs(1.0, 3)}, many)):
            for more in ({}, {'length': SHORTER}, {'length': LONGER}, {'unlike': FEWER}, {'unlike': MORE}, {'length': SHORTER, 'unlike': FEWER}):
                assert says(x, here, ours, **more) == says(x, here, ours, None, **more) == 'far outside', (x, here, ours, more)
        for more in ({}, {'length': SHORTER}):
            assert N.compare(entry('reported'), (x, {}), want, True, **more) == ('reported', None, None, None)
    for lengths, first in (({'triga': LONGER, FIXED: SHORTER}, SHORTER), ({'triga': LONGER, FIXED: LONGER}, LONGER), ({'msre': SHORTER}, None)):
        assert N.other_length(['triga', FIXED], lengths) == N.other_length([FIXED, 'triga'], lengths) == first
    assert N.compare(entry(), (1.0, many), None, True, length=SHORTER)[0] == 'no expected value'
    for e in LISTED['numbers']:
        if e['class'] != 'statistical':
            assert N.compare(e, (1.0, many), want, True, (50.0, 1.0, 1.0), SHORTER, FEWER) == N.compare(e, (1.0, many), want, True), e['id']
            if e['class'] != 'not rerun':                                # a text says why there is no value
                assert N.compare(e, ('no such value', {}), want, True) == (NOT_JUDGED, None, None, 'no such value')


@pytest.mark.parametrize('x', [3, 1])
def test_kernels_move_in_the_complex_plane(x):
    """Every frequency and pair by its own shift, with real and imaginary part. The least limit stays 0.1 % of our own value."""
    sets, plain = {'triga': (0.3, 60, 59), FIXED: (0.1, 4, 3)}, []
    known = {'births/nu': [3 + 4j, -30 + 40j], 'births/src': [1j, 500.0 + 0j]}
    few = {'births/nu': [[0.5, -0.2, 0.01, 0.002], [-0.3, 0.7, 0.02, 0.001]], 'births/src': [[0.1, 0.9, 0.01, 0.002], [100.0, 0.0, 1e-9, 0.0]]}
    small = {'births/nu': 1.0, 'births/src': 1e-6}                          # so that the least limit decides for the second pair
    want = {'case': {'runs': {'triga': 60, FIXED: 4}, **{p: [[z.real, z.imag, 0.3 * small[p], 0.1 * small[p]] for z in v] for p, v in known.items()}}}
    moved = {f'case {p}': [N.shifted(row, x) for row in v] for p, v in few.items()}
    for off, says in ((0.0, 'agrees'), (0.999, 'agrees'), (1.001, 'outside'), (2.001, 'far outside')):
        got, limits, aims = {'case': {'omega': [1.0, 2.0], 'runs': {'triga': 3, FIXED: 1}}}, [], []
        for p, v in known.items():
            plain, nu = limit_of({k: (r[0] * small[p], *r[1:]) for k, r in sets.items()},
                                 {'triga': (0.2 * small[p], 3, 2), FIXED: (None, 1, 0)})
            for z, (a, b, u, q) in zip(v, few[p]):
                limits.append(max(wider(plain, student(nu), u, q, x), 1e-3 * abs(z)))
                aims.append(z + complex(a, b) * x)
                k = aims[-1] + off * limits[-1] * (0.6 - 0.8j)
                got['case'].setdefault(p, []).append([k.real, k.imag, 0.2 * small[p], None])
        rows = N.compare_kernels(got, want, moved)
        assert [r['limit'] for r in rows] == pytest.approx(limits, rel=1e-9) and {r['verdict'] for r in rows} == {says}
        assert [complex(*r['compared_with']) for r in rows] == pytest.approx(aims) and [r['difference'] for r in rows] == pytest.approx(
            [off * v for v in limits], abs=1e-12)
        assert [complex(*r['shift']) for r in rows] == pytest.approx([x * complex(*r[:2]) for v in few.values() for r in v])
        assert [r['expected'] for r in rows] == [[z.real, z.imag] for v in known.values() for z in v]
    assert limits[-1] == 0.5                                               # 800 or 600 is compared with, and 500 is ours
    rows = N.compare_kernels(got, want, {**moved, 'case births/src': [None, None]})
    assert [(r['verdict'], r['why'], r['limit'], r['shift']) for r in rows[2:]] == [(NOT_JUDGED, NOT_KNOWN, None, None)] * 2
    assert [r['why'] for r in rows[:2]] == [None, None]


def test_the_shifts_in_the_file_belong_together():
    """All follow from one shift of the generation time on R1, s/time = -0.16 %: the decay constant takes the opposite sign, the
    offset is the ratio itself, and the earlier runs, with other histories, have their share of it. On the coarser mesh there is
    next to none. The kernels are held against the point model with that generation time, which is near them below 500 rad/s."""
    from tfm_rerun import read_config, run_sets
    each = run_sets(read_config())
    assert set(MOVED) == {FIXED, EARLIER} and set(MOVED[FIXED]['kernels']) == {'triga_A', 'triga_R1'}
    value, s = {r['id']: r['value'] for r in REAL['values']}, {k: v[0] for x in MOVED.values() for k, v in x['numbers'].items()}
    kinds = {e['id']: e['class'] for e in LISTED['numbers']}
    assert {kinds[k] for k in s} == {'statistical'} and set(s) <= set(value)
    assert all(len(v) == 3 and v[1] > 0 for x in MOVED.values() for v in x['numbers'].values())
    time = s['scalars.generation_time_critical.triga_R1'] / value['scalars.generation_time_critical.triga_R1']
    assert time == pytest.approx(-1.62e-3, rel=0.01)
    for k in ('scalars.effective_lifetime.triga_R1', 'text.mesh.generation_time.R1'):
        assert s[k] / value[k] == pytest.approx(time, rel=0.02), k
    for k in ('scalars.decay_matrices.triga_R1', 'scalars.decay_prompt_method.triga_R1', 'text.residue.over_generation_time.R1'):
        assert s[k] / value[k] == pytest.approx(-time, rel=0.02), k
    for k in ('text.offset.binned', 'text.mesh.offset.R1'):
        assert s[k] / 100 == pytest.approx(time, rel=0.02), k
    # what is missing is in the last time bin, with a share f of the first moment: d ln(f)/d ln(time) = (1 - f)/f
    k = 'time_bins.late.triga_R1.first_moment'
    assert s[k] / value[k] == pytest.approx(time * (100 - value[k]) / value[k], rel=0.02)
    k = 'text.diffusion.target.generation_time'
    assert s[k] / value[k] == pytest.approx(time * 4 * N.histories(each[FIXED]) / (2 * N.histories(each[EARLIER])), rel=0.02)
    for k in ('scalars.generation_time_critical.triga_A', 'scalars.decay_matrices.triga_A'):
        assert abs(s[k] / value[k]) < 0.01 * abs(time)

    x = made.case_values('triga_R1')
    share, beta, t = x['share'].mean(axis=0), x['beta_f'].mean(axis=0), value['scalars.generation_time_critical.triga_R1']
    ours, w = REAL['kernels']['triga_R1'], np.array(REAL['kernels']['triga_R1']['omega'])
    model = made.two_births(w, beta, share, t * (1 + 1e-3 * time)) / made.two_births(w, beta, share, t) - 1
    for i, detector in enumerate(('births', 'production')):
        for j, mode in enumerate(('nu', 'src')):
            pair = f'{detector}/{mode}'
            rows, known = (np.array([r[:2] for r in v[pair]]) @ [1, 1j] for v in (MOVED[FIXED]['kernels']['triga_R1'], ours))
            coarse = np.array([r[:2] for r in MOVED[FIXED]['kernels']['triga_A'][pair]]) @ [1, 1j]
            far = np.abs(rows / known - 1e3 * model[:, i, j])
            assert far[w < 500].max() < 0.1 * abs(time) and far.max() < 0.4 * abs(time) and np.abs(rows / known).max() > 0.9 * abs(time), pair
            assert np.abs(coarse / known).max() < 0.02 * abs(time)


def test_what_a_short_generation_time_shifts(base, again, tmp_path):
    """With one fixed-source run the generation time of mesh R1 comes out 0.49 % too short. Put that into the point model behind
    the made-up kernels, and into what follows from the operator: what moves by 0.3 of its limit or more has a shift in the file,
    with this sign, and that of the time itself and of what is proportional to it has the size as well."""
    short = 1 + 3 * MOVED[FIXED]['numbers']['scalars.generation_time_critical.triga_R1'][0] / 5.157e-5
    work = linked(tmp_path / 'work', {n: base.work for n in made.SEEDS})
    for case in made.CASES:
        made.write_case(work, case, change=(lambda *x: with_time(short, *x)) if case == 'triga_R1' else lambda manifest, arrays: None)
    rows, moved = again(work=work).rows, {}
    for k, r in rows.items():
        if base.rows[k]['verdict'] in JUDGED and r['class'] == 'statistical':
            move = r['computed'] - base.rows[k]['computed']
            if abs(move) > 1e-6 * abs(r['computed']):
                moved[k] = move, abs(move) / r['limit']
    few = {k: 3 * v[0] for k, v in MOVED[FIXED]['numbers'].items()}
    assert {k for k, (_, share) in moved.items() if share > 0.3} <= set(few) and len(set(moved) & set(few)) > 25
    assert not {k: (v, few[k]) for k, v in moved.items() if k in few and v[0] * few[k] < 0 
                and not k.startswith(('kernels.', 'text.mesh.')) and 'lifetime' not in k}      # these go by the coarser mesh as well
    for k in OF_THE_TIME:
        assert moved[k][0] == pytest.approx(few[k], rel=0.05), k


def with_time(short, manifest, arrays):
    """The result of the case ``triga_R1`` with a generation time that is longer by a factor, in all that follows from it."""
    x = made.case_values('triga_R1')
    ratio = np.ones((60, 61, 3, 3), dtype=complex)
    ratio[:, :, *made.PAIR] = np.array([made.two_births(OMEGA, b, s, short * t) / made.two_births(OMEGA, b, s, t)
                                        for b, s, t in zip(x['beta_f'], x['share'], x['time'])])
    ratio = ratio[:len(manifest['replicas'])]
    wp5 = manifest['reporting']['wp5']
    for factor, names in ((short, ('Lambda_c_op_s', 'Lambda_c_op_over_k_s', 'l_eff_s')),
                          (1 / short, ('alpha_rapid_per_s', 'alpha_pk_per_s', 'l_eff_eq37_as_printed_s'))):
        for k in names:
            wp5['scalars'][k]['per_replica'] = [factor * v for v in wp5['scalars'][k]['per_replica']]
    late = wp5['overflow_sensitivity']
    for row in (late['mass_share_at_and_above'], late['first_moment_share_at_and_above']):       # it is the late part that is missing
        row['per_replica'] = [v * short ** 6 for v in row['per_replica']]
    for r in (*manifest['parameters']['primary'], *manifest['parameters']['born_independent']):
        r['parameters']['operator']['Lambda_c_s'] *= short
    for k in {'K', 'K_variant_born_independent', 'kernel_set_loo_K'} & set(arrays):
        arrays[k] = arrays[k] * ratio
    for k in ('kernel_set_loo_K_mean', 'stats_K_mean', 'stats_K_pooled', 'stats_band_kernel_K_mean'):
        arrays[k] = arrays[k] * ratio.mean(axis=0)


def triga_work(base, tmp_path, number, seeds=(25, 26, 27), histories=made.HISTORIES[FIXED], run=lambda arrays: None,
               case=lambda name, manifest, arrays: None):
    """A work directory with some replicas of the TRIGA, of which ``run`` changes the arrays, and this number of fixed-source runs;
    ``case`` changes the results of the kernels. Returns it and the options that go with it."""
    work = tmp_path / 'work'
    if run.__name__ == '<lambda>':
        linked(work, {'triga': base.work}, seeds=seeds)
    else:
        for seed in seeds:
            made.write_run(work, 'triga', seed, run)
    there = {0: 0, 2: 2, 3: 3}.get(number, 4)            # of one run in use, the directory has all four, and what they change is known
    for seed in made.SEEDS[FIXED][:there]:
        made.write_run(work, FIXED, seed, histories=histories)
        made.write_export(made.folder(work, FIXED, seed, 'export_A'), seed, {'seed': seed}, histories=histories)
    for mesh in ('A', 'R1') if there == 4 else ():
        change_without_one_run(tmp_path / 'known', work, mesh, seeds)
    for name in ('triga_A', 'triga_R1'):
        def change(manifest, arrays, name=name):
            if number > 2:
                for k in ('kernel_set_loo_K', 'kernel_set_loo_K_mean', 'stats_band_kernel_K_mean'):
                    arrays[k] = arrays[k][np.arange(number) % 4]
            else:                                                        # with one or two, the kernels are of the first
                del arrays['kernel_set_loo_K']
                if not number:                                           # only their histograms have a last time bin
                    manifest['reporting']['wp5']['overflow_sensitivity'] = None
                manifest['inputs'] = {'fixed_source': [{'id': i} for i in range(number)] or None}
            case(name, manifest, arrays)
        made.write_case(work, name, seeds=seeds, change=change)
    return work, *(('--reuse', tmp_path / 'known') if there == 4 else ())


def expected_file(base, path, x=0.0, of=1.0, change=lambda values: None):
    """The file of expected values of a right set of runs at this x: since the made-up kernels are the same whatever the runs,
    ours differ from them by s x. ``of``: factor for the shifts and their errors, 0 for none."""
    values = json.loads(base.expected.read_text())
    few = values['few_histories'][FIXED]
    for row in values['values']:
        if row['id'] in few['numbers']:
            row['value'] -= few['numbers'][row['id']][0] * x
    for case, pairs in few['kernels'].items():
        for pair, rows in pairs.items():
            for row, (a, b, *_) in zip(values['kernels'][case][pair], rows):
                row[0], row[1] = row[0] - a * x, row[1] - b * x
    values['few_histories'] = json.loads(json.dumps(values['few_histories']), parse_float=lambda v: of * float(v))
    change(values)
    path.write_text(json.dumps(values))
    return path


def judged_with(base, tmp_path, work, expected, name, *options):
    """(status, rows by id, kernels, summary, text of the table)."""
    status = call(work, tmp_path / name, '--numbers', base.numbers, '--expected', expected, '--reuse', base.first, '--reuse', base.cache,
                  *options)
    table = json.loads((tmp_path / name / 'table.json').read_text())
    return types.SimpleNamespace(status=status, rows={r['id']: r for r in table['numbers']}, kernels=table['kernels'],
                                 summary=table['summary'], text=(tmp_path / name / 'table.txt').read_text())


SHIFT_LINE = ('fewer fixed-source runs than behind the paper: {} numbers and {} kernel values are compared with our values moved by '
              'the shift that this gives (column "shift")')


@pytest.mark.parametrize('number, used', [(1, 1), (2, 1), (3, 3), (4, 4)])
def test_the_triga_with_other_fixed_source_runs(base, tmp_path, number, used):
    """Every shifted number against its value and limit worked out here, and the others as without any shift; with one run or two
    the kernels are of the first. With four runs the table is the same to the last digit."""
    work, *options = triga_work(base, tmp_path, number)
    x = 4 / used - 1
    few = json.loads(base.expected.read_text())['few_histories'][FIXED]

    def no_tolerance(values):
        for row in values['values']:
            if row['id'] in few['numbers']:
                row['tol'] = 0.0
    plain = judged_with(base, tmp_path, work, expected_file(
        base, tmp_path / 'plain.json', of=0.0, change=no_tolerance if x else lambda values: None), 'plain', *options)
    right = judged_with(base, tmp_path, work, expected_file(base, tmp_path / 'right.json', x), 'right', *options)
    assert right.status == 0 and right.summary[-1] == 'passed' and not [k for k, r in right.rows.items() if 'far' in r['verdict']]
    assert judged_line(right.rows) in right.summary and judged_line(right.rows) == judged_line(plain.rows)
    given = {k for k, r in right.rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    moved, tol = given & set(few['numbers']), {r['id']: r.get('tol') for r in json.loads(base.expected.read_text())['values']}
    assert len(moved) > 35 and right.rows['scalars.k.triga_R1']['runs'] == {'triga': 3}
    assert right.rows['scalars.generation_time_critical.triga_R1']['runs'] == {'triga': 3, FIXED: used}
    assert (right.rows['text.offset.z']['computed'] is None) is (used < 4)                 # what four runs change is not that of one
    if x == 0:
        assert (right.rows, right.kernels, right.summary, right.text) == (plain.rows, plain.kernels, plain.summary, plain.text)
        assert not {r['shift'] for r in right.rows.values()} - {None, 0} and {tuple(r['shift']) for r in right.kernels} == {(0, 0)}
        assert 'fixed-source runs than behind' not in right.text
        return

    # the numbers
    lines, before = ({y.split()[0]: y for y in z.text.splitlines() if y.split()} for z in (right, plain))
    for k, r in right.rows.items():
        if k not in moved:
            assert r == plain.rows[k] or k in few['numbers'] and r['computed'] is None, k
            assert lines[k] == before[k] or k in few['numbers'], k
            continue
        s, u, q = few['numbers'][k]
        value, old = plain.rows[k]['expected'], plain.rows[k]                # without a tolerance: the limit of the scatter alone
        assert (r['expected'], r['shift'], r['compared_with']) == pytest.approx((value - s * x, s * x, value), rel=1e-9), k
        assert r['difference'] == pytest.approx(r['computed'] - value, abs=1e-9 * abs(value)), k
        limit = max(wider(old['limit'], student(old['degrees_of_freedom']), u, q, x), tol[k])
        assert r['limit'] == pytest.approx(limit, rel=1e-8) and r['degrees_of_freedom'] == old['degrees_of_freedom'], k
        assert r['verdict'] == 'agrees', k
        assert all(f' {format(r[c], ".3g")} ' in lines[k] for c in ('shift', 'difference', 'limit')), k
    assert SHIFT_LINE.format(len(moved), 104) in right.summary
    assert right.rows['scalars.k.triga_R1']['shift'] == 0

    # the kernels
    checked = 0
    for r, old in zip(right.kernels, plain.kernels):
        case, pair = r['kernel'].split()
        a, b, u, q = few['kernels'][case][pair][made_index(base, case, r['omega'])]
        value = complex(*old['expected'])
        assert complex(*r['compared_with']) == pytest.approx(value, rel=1e-12) and complex(*r['shift']) == pytest.approx(complex(a, b) * x)
        assert r['difference'] == pytest.approx(abs(complex(*r['computed']) - value), abs=1e-9 * abs(value)) and r['verdict'] == 'agrees'
        if old['limit'] > 1.0001e-3 * abs(value):
            limit = max(wider(old['limit'], student(old['degrees_of_freedom']), u, q, x), 1e-3 * abs(complex(*r['expected'])))
            assert r['limit'] == pytest.approx(limit, rel=1e-8)
            checked += 1
    assert len(right.kernels) == 104 and checked > 52


def made_index(base, case, omega):
    return json.loads(base.expected.read_text())['kernels'][case]['omega'].index(omega)


def test_the_triga_without_its_fixed_source_runs(base, tmp_path, capsys):
    """What was computed without them is not judged, and the table says why; the rest is as ever."""
    why = f'no runs of {FIXED}'
    work, = triga_work(base, tmp_path, 0)
    x = judged_with(base, tmp_path, work, base.expected, 'out')
    given = {k: r for k, r in x.rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    refused = {k for k, r in given.items() if r['verdict'] == NOT_JUDGED}
    assert x.status == 0 and {(x.rows[k]['why'] or '').split(';')[0] for k in set(MOVED[FIXED]['numbers']) & set(given)} == {why}
    assert x.rows['scalars.k.triga_R1']['verdict'] == 'agrees' and x.rows['scalars.k.triga_R1']['runs'] == {'triga': 3}
    assert judged_line(x.rows) in x.summary and judged_line(x.rows).startswith(f'judged: {len(given) - len(refused)} of the {len(given)} ')
    lines = {y.split()[0]: y for y in x.text.splitlines() if y.split()}
    for k in refused:
        r = x.rows[k]
        assert r['limit'] is None and lines[k].endswith(f' -  not judged: {r["why"]}'), k
        assert r['difference'] == pytest.approx(r['computed'] - r['expected'], rel=1e-9) and f' {format(r["difference"], ".3g")} ' in lines[k], k
    assert {(r['verdict'], r['why'], r['limit'], r['shift']) for r in x.kernels} == {(NOT_JUDGED, why, None, None)} and len(x.kernels) == 104
    assert 'Kernels: 0 values compared, none outside.\n' in x.text
    assert f'Kernels: 104 values not judged: {why}\n' in x.text and FEWER not in x.text and 'fewer fixed-source runs than behind' not in x.text
    assert not {k for k in given if k.startswith(('text.born_type_kernels.', 'time_bins.late.'))} and 'could not be computed' not in x.text


def test_runs_from_a_partial_source_are_named(base, tmp_path):
    """The rerun leaves partial_source.json beside the manifest of such an export. The summary names the seeds, and nothing else
    changes; one that lies beside the export, in the directory of the run, says nothing."""
    work, *options = triga_work(base, tmp_path, 3)
    note = f'note: {FIXED}: seed {{}} from a partial source: compared, but the values and shifts of the paper belong to the full one'

    def ask(name, *places):
        for path in places:
            (path / 'partial_source.json').write_text(json.dumps({'missing': [7, 9]}))
        x = judged_with(base, tmp_path, work, base.expected, name, *options)
        said = [line for line in x.summary if 'partial source' in line]
        assert all(f'{line}\n' in x.text for line in said) and x.text.count('partial source') == len(said)
        return x, said
    first, second, third = (made.folder(work, FIXED, seed) for seed in (801, 802, 803))
    before, said = ask('before', second.parent)
    assert not said and [line for line in before.summary if line.startswith(f'left out: {FIXED}: ')] == [f'left out: {FIXED}: 3 of 4 runs']
    for name, place, seeds in (('one', first, '801'), ('two', third, '801, 803')):
        x, said = ask(name, place)
        assert said == [note.format(seeds)]
        assert (x.status, x.rows, x.kernels) == (before.status, before.rows, before.kernels)
        assert [line for line in x.summary if line not in said] == before.summary
    assert not (second / 'partial_source.json').exists()


@pytest.mark.parametrize('count, number, value', [(1, '1 number', '1 kernel value'), (2, '2 numbers', '2 kernel values')])
def test_one_number_is_not_several(count, number, value):
    row = {'id': 'text.a', 'class': 'statistical', 'verdict': 'agrees', 'computed': 1.0, 'expected': 0.9, 'compared_with': 1.0, 'shift': 0.1,
           'why': None, 'limit': 0.6}
    lines = N.summary([row] * count, [{**row, 'shift': [0.1, 0.0]}] * count, [], True, False)
    assert SHIFT_LINE.replace('{} numbers and {} kernel values', f'{number} and {value}') in lines


OF_THE_TIME = ('scalars.generation_time_critical.triga_R1', 'text.mesh.generation_time.R1', 'scalars.effective_lifetime.triga_R1',
               'scalars.decay_matrices.triga_R1', 'scalars.decay_prompt_method.triga_R1', 'text.offset.binned', 'text.mesh.offset.R1',
               'text.offset.shift')


def real_scatter(values):
    """The scatter that our own runs had, for the times and what follows from them: that of the made-up ones is larger."""
    ours = {r['id']: r['scatter'] for r in REAL['values'] if 'scatter' in r}
    for row in values['values']:
        if row['id'] in OF_THE_TIME:
            assert set(row['scatter']) == set(ours[row['id']])
            row['scatter'] = ours[row['id']]


def test_times_that_are_wrong_by_one_percent_do_not_pass(base, tmp_path):
    """Nor does a set that is shifted the other way, as far as it should be; the right one passes."""
    times = OF_THE_TIME[0], OF_THE_TIME[2]
    for i, (factor, way) in enumerate(((1.0, 1), (1.01, 1), (0.99, 1), (1.0, -1))):
        folder = tmp_path / str(i)
        folder.mkdir()
        work, *options = triga_work(base, folder, 1, case=lambda name, *y, f=factor: name == 'triga_R1' and with_time(f, *y))
        got = judged_with(base, folder, work, expected_file(base, folder / 'x.json', way * 3, change=real_scatter), 'out', *options)
        right = factor == way == 1
        assert got.status == (0 if right else 1), (factor, way)
        assert [got.rows[k]['verdict'] == 'agrees' for k in times] == [right] * 2


def test_the_shifts_stay_when_expected_values_are_written(base, tmp_path, capsys):
    """Those of the file so far, digit by digit, for the numbers that are there; and no comparison without them."""
    new = json.loads(base.expected.read_text())
    ids = {r['id'] for r in new['values']}
    assert set(new['few_histories']) == set(MOVED) and new['few_histories'][FIXED]['kernels'] == MOVED[FIXED]['kernels']
    for name, x in MOVED.items():
        assert new['few_histories'][name]['numbers'] == {k: v for k, v in x['numbers'].items() if k in ids}
    assert len(new['few_histories'][FIXED]['numbers']) > 40
    assert json.loads(N.expected_text([], {}, {}, 'x', {}, {}))['few_histories'] == {}
    del new['few_histories']
    (tmp_path / 'old.json').write_text(json.dumps(new))
    assert call(base.work, tmp_path / 'out', '--numbers', base.numbers, '--expected', tmp_path / 'old.json') == 2
    assert 'has no few_histories' in capsys.readouterr().err and not (tmp_path / 'out').exists()


@pytest.mark.parametrize('number', [1, 3])
def test_wrong_runs_do_not_pass_with_few_fixed_source_runs(base, tmp_path, number):
    """What is judged is enough to find a wrong k, a wrong time of the runs, a wrong time on the coarser mesh, and wrong kernels
    there, with any number of fixed-source runs."""
    def high_k(arrays):
        arrays['k_combined_mean'] *= 1.05
        arrays['ifp_time_num_mean'] *= 1.05

    def long_time(arrays):
        arrays['ifp_time_num_mean'] *= 1.5

    def long_scalar(which, manifest, arrays):
        if which == 'triga_A':
            row = manifest['reporting']['wp5']['scalars']['Lambda_c_op_s']
            row['per_replica'] = [1.5 * x for x in row['per_replica']]

    def kernels(which, manifest, arrays):
        if which == 'triga_A':
            arrays['K'] = 1.5 * arrays['K']
    wrong = {'triga.k': {'run': high_k}, 'time.ifp.triga': {'run': long_time},
             'scalars.generation_time_critical.triga_A': {'case': long_scalar}, None: {'case': kernels}}
    for i, (name, change) in enumerate(wrong.items()):
        folder = tmp_path / str(i)
        folder.mkdir()
        work, *options = triga_work(base, folder, number, **change)
        status, rows = compared(base, folder, work, 'out', *options)
        assert status == 1, name
        if name:
            assert rows[name]['verdict'] == 'far outside'
        else:
            table = json.loads((folder / 'out' / 'table.json').read_text())['kernels']
            assert {r['verdict'] for r in table if 'triga_A' in r['kernel']} & {'outside', 'far outside'}


def test_the_offset_in_standard_errors_without_fixed_source_runs(tmp_path):
    """With one run the part of its standard error that these runs make is not known, so there is no such number."""
    d = N.Runs({'triga': {s: {'ifp': made.ifp_of('triga', s)[0]} for s in (1, 2, 3)}}, {}, {})
    x = {k: v[:3] for k, v in made.case_values('triga_R1')['scalars'].items()}
    ref = np.array([d.run('triga', s)['ifp'][k] for k in ('k', 'time') for s in (1, 2, 3)]).reshape(2, 3).prod(axis=0)
    time, want = x['Lambda_c_op_s'], (0.0, None, made.without_one_run('triga_R1')['Lambda_c_op_s'])
    for i, change in enumerate(want):
        def edit(manifest, arrays, i=i):
            if i < 2:
                del arrays['kernel_set_loo_K']
                manifest['inputs'] = {'fixed_source': [{}] * i}
        for case in ('triga_A', 'triga_R1'):
            d.cases[case] = N.Case(made.write_case(tmp_path / str(i), case, seeds=[1, 2, 3], change=edit))
            d.cases[case].changes = {k: v.tolist() for k, v in made.without_one_run(case).items()} if i == 2 else {}
        got, missing = N.evaluate_topic(N.triga_lifetimes, d)
        assert missing is None and 'text.offset.binned' in got
        if change is None:
            assert not {'text.offset.z', 'text.offset.paired_z'} & set(got)
            continue
        u = 0.0 if i == 0 else leave_one(change)
        assert got['text.offset.z'] == pytest.approx((time.mean() - ref.mean()) / math.hypot(error_of(time), error_of(ref), u), rel=1e-9)
        assert got['text.offset.paired_z'] == pytest.approx((time - ref).mean() / math.hypot(error_of(time - ref), u), rel=1e-9)


def test_the_scatter_of_a_topic():
    """One run after another is left out of each set. A number that needs every run, or an error that one run cannot give, has no
    scatter there, and the others of the same topic keep theirs."""
    def made_up(*sizes):
        return N.Runs({name: {s: {'x': 1.0 + s * s} for s in range(1, n + 1)} for name, n in zip(('msre', SALT), sizes)}, {}, {})

    def topic(d):
        x, y = d.col('msre', 'x'), d.col(SALT, 'x')
        return {'mean': x.mean(), 'both': x.mean() + y.mean(), 'scatter': N.se(x), 'bound': x.mean() + 2 * N.se(x),
                **({'all': x.sum()} if len(x) == 3 else {})}

    def scatter(d):
        return N.jackknife(topic, d, topic(d))

    def of(n):
        return pytest.approx(np.std(1.0 + np.arange(1, n + 1) ** 2, ddof=1), rel=1e-12), n, n - 1
    got = scatter(made_up(3, 4))
    assert got['mean'] == {'msre': of(3)} and got['both'] == {'msre': of(3), SALT: of(4)}
    assert got['all'] == {'msre': (None, 3, 0)} and got['scatter']['msre'][1:] == (3, 2)
    # of two runs, the scatter of the one that is left does not exist
    got = scatter(made_up(2, 4))
    assert got['mean'] == {'msre': of(2)} and got['scatter'] == got['bound'] == {'msre': (None, 2, 0)}
    # one run: what rests on it is known, and its scatter is not
    d = made_up(1, 4)
    value, _ = N.evaluate_topic(topic, d)
    assert set(value) == {'mean', 'both'} and math.isnan(N.se([1.0]))        # no error and no bound, and nothing is left of them
    assert N.jackknife(topic, d, value) == {'mean': {'msre': (None, 1, 0)}, 'both': {'msre': (None, 1, 0), SALT: of(4)}}


def test_sets_on_the_same_histories_go_together():
    """The seed is left out of both, and the first set has the scatter."""
    five = 'triga-five-generations'
    records = {'triga': {s: {'x': float(s * s)} for s in range(1, 6)}, five: {s: {'x': 3.0 * s} for s in (4, 5)}}

    def ratio(d):
        return {'ratio': d.col('triga', 'x', seeds=d.both('triga', five)).mean() / d.col(five, 'x').mean()}
    each = [(16 / 12), (25 / 15)]
    d = N.Runs(records, {}, {})
    assert N.jackknife(ratio, d, ratio(d)) == {'ratio': {'triga': (pytest.approx(np.std(each, ddof=1), rel=1e-12), 2, 1)}}


# Numbers that the paper takes from the run with seed 1 alone.
SINGLE_RUN = ('text.time.unweighted', 'text.time.inverse_velocity', 'text.absorption_time.prompt',
              'text.absorption_time.delayed.lowest', 'text.absorption_time.delayed.highest')


def test_a_value_from_one_run_on_both_sides_is_never_judged(base):
    assert {(base.rows[k]['verdict'], base.rows[k]['why']) for k in SINGLE_RUN} == {(NOT_JUDGED, 'rests on one run, also in our own set')}
    assert {base.rows[k]['standard_error'] for k in SINGLE_RUN} == {None}
    text = (base.out / 'table.txt').read_text()
    assert text.count('  not judged: rests on one run, also in our own set\n') == len(SINGLE_RUN)


def test_one_seed_that_two_sets_share(base, tmp_path, capsys):
    """One run of each of two sets that go together: their ratio is judged, and what one run cannot give is not a clash."""
    five = 'triga-five-generations'
    work = linked(tmp_path / 'work', {'triga': base.work, five: base.work}, seeds=(21,))
    status, rows = compared(base, tmp_path, work)
    out = capsys.readouterr()
    assert status == 0 and not out.err and 'NOT PASSED' not in out.out and judged_line(rows) in out.out
    k = made.ifp_of('triga', 21)[0]['k']
    assert (rows['triga.k']['verdict'], rows['triga.k']['runs']) == ('agrees', {'triga': 1}) and rows['triga.k']['computed'] == pytest.approx(k)
    assert limits_again(base, rows)[0] > 20


def test_a_value_that_is_not_there_has_no_scatter():
    """An error that one run cannot give rests on no set, also if the seed is one of two sets."""
    five = 'triga-five-generations'
    records = {name: {21: {'x': x}} for name, x in (('triga', 2.0), (five, 3.0))}
    d = N.Runs(records, {}, {})

    def topic(d):
        return {'mean': d.col('triga', 'x').mean(), 'error': None}
    got = N.jackknife(topic, d, {'mean': 2.0, 'error': None})
    assert got == {'mean': {'triga': (None, 1, 0)}, 'error': {}}


def test_one_run_alone_is_judged(base, tmp_path, capsys):
    """One run of the mesh series passes, and its steps from mesh to mesh are compared with the scatter of our five."""
    status, rows = compared(base, tmp_path, linked(tmp_path / 'work', {SERIES: base.work}, seeds=(1,)))
    assert status == 0 and limits_again(base, rows)[0] > 5 and judged_line(rows) in capsys.readouterr().out
    assert rows['time.step.R2_from_R1']['verdict'] == 'agrees' and rows['time.step.R2_from_R1']['degrees_of_freedom'] == 4
    assert {rows[k]['verdict'] for k in SINGLE_RUN if rows[k]['computed'] is not None} == {NOT_JUDGED}


# Numbers that rest on one run of the finest meshes, with the scatter of the five runs of the series.
ONE_REPLICA = {'time.step.A_prime_from_R1', 'time.offset.A_prime', 'time.step.R3_from_R2', 'time.offset.R3', 'text.time.remaining',
               'text.time.converged.R3.lower', 'text.time.converged.R3.upper', 'text.truncation.R3', 'text.truncation.R2.one_replica'}


def test_numbers_of_one_replica_are_judged_and_named(base):
    why = 'one run, its scatter from others'
    assert {k for k, r in base.rows.items() if why in (r['why'] or '')} == ONE_REPLICA
    text = (base.out / 'table.txt').read_text()
    assert text.count(f'  agrees ({why})\n') == len(ONE_REPLICA) == 9


def test_the_scatter_of_one_replica_follows_its_histories(truth):
    """The standard deviation of the step over the five runs, times the root of their histories over its own; without two of
    them, or without the numbers of histories, it is not known."""
    s, a10 = (truth.series['R2']['time'] / truth.series['R1']['time'] - 1), truth.series['R2']['after_10']
    records = {SERIES: {i + 1: {m: {k: v[i] for k, v in truth.series[m].items()} for m in ('R1', 'R2')} for i in range(5)}}
    for own, ratio in ((1e6, 1.0), (4e6, 0.5)):
        got = N.of_one_run(N.Runs(records, {}, {}, {SERIES: 1e6, SINGLE: own}))
        assert set(got) == ONE_REPLICA
        for k, (name, x) in got.items():
            first = k == 'text.truncation.R2.one_replica'
            u = 100 * np.std(a10 if k.startswith('text.truncation') else s, ddof=1) * (1 if first else ratio)
            assert (name, x[1:]) == (SERIES if first else SINGLE, (1, 4)) and x.sd == pytest.approx(u, rel=1e-6), k
    for few, each in ((records, {SERIES: 1e6}), (records, {SINGLE: 1e6}), ({SERIES: {1: records[SERIES][1]}}, {SERIES: 1e6, SINGLE: 1e6}), ({}, {})):
        assert {x for k, (_, x) in N.of_one_run(N.Runs(few, {}, {}, each)).items() if k.startswith('time.')} == {(None, 1, 0)}


def test_corrected_numbers_are_judged_without_the_correction(base, again):
    """The table adds what the paper prints, whatever the verdict."""
    corrected = {e['id']: e['corrected'] for e in LISTED['numbers'] if 'corrected' in e}
    assert len(corrected) == 5
    text = (base.out / 'table.txt').read_text()
    for k, words in corrected.items():
        r = base.rows[k]
        says = 'not computed' if 'open_bin' in k else 'agrees'                       # that part is not in the made-up directory
        assert r['corrected'] == words and r['why'] == f'the paper: {words}' and r['verdict'] == says
        line, = [x for x in text.splitlines() if x.startswith(f'{k} ')]
        assert line.endswith(f'{says} (the paper: {words})')
    assert {r['corrected'] for k, r in base.rows.items() if k not in corrected} == {None}
    name = 'text.mesh.offset.R1'
    x = again(lambda values: value_of(values, name).update(value=base.rows[name]['computed'] + 1.5 * base.rows[name]['limit']))
    assert (x.rows[name]['verdict'], x.rows[name]['why']) == ('outside', 'the paper: 1.2 to 1.3')


def test_a_small_set_with_one_number_outside(base, again, tmp_path):
    """One run group with a single statistical number: outside is allowed, far outside is not."""
    work = linked(tmp_path / 'work', {'msre-second-salt': base.work})
    limit = base.rows['msre_second_salt.k']['limit']
    for share, status in ((0.0, 0), (1.5, 0), (2.5, 1)):
        x = again(lambda values: value_of(values, 'msre_second_salt.k').update(
            value=base.rows['msre_second_salt.k']['computed'] + share * limit), work=work)
        judged = [r for r in x.table['numbers'] if r['class'] == 'statistical' and r['verdict'] in JUDGED]
        assert len(judged) == 1 and x.status == status, share


@pytest.mark.parametrize('n', [1, 3])
def test_runs_that_do_not_differ_are_judged_by_the_scatter_of_ours(base, tmp_path, again, monkeypatch, n):
    """No run here changes the number when it is left out. In our own set each does, so the number has a limit all the same."""
    work, name = tmp_path / 'work', 'msre.k'
    for seed in range(1, n + 1):
        made.write_run(work, 'msre', seed, lambda arrays: arrays.update(k_combined_mean=0.75))
    monkeypatch.undo()
    x = again(lambda values: value_of(values, name).update(value=0.75, tol=0.0), work=work)
    r, (s, sixty, nu) = x.rows[name], value_of(json.loads(base.expected.read_text()), name)['scatter']['msre']
    assert (r['verdict'], r['computed'], r['runs'], r['standard_error']) == ('agrees', 0.75, {'msre': n}, 0.0 if n > 1 else None)
    assert (r['limit'], r['degrees_of_freedom']) == pytest.approx(limit_of({'msre': (s, sixty, nu)}, {'msre': (0.0, n, n - 1)}), rel=1e-9)


def test_kernels_of_part_of_the_seeds_are_no_full_set(base, tmp_path, monkeypatch, capsys):
    """The full-only numbers need the kernels of every replica, also when every run is there."""
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'msre').symlink_to(base.work / 'msre')
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=[1, 2, 3, 4, 5] if name == 'msre_C1' else None)
    known_errors(base, monkeypatch)
    _, rows = compared(base, tmp_path, work)
    assert rows['msre.k.standard_error']['verdict'] == 'only for the full set'
    assert 'evaluate msre_C1: 5 of 60 replicas' in capsys.readouterr().out


# ------------------------------------------------------------------ what stands beside our values without a verdict

# The six numbers of the MSRE that take in a kernel above 100 rad/s, and the note on them.
HIGH = {f'kernels.msre.{x}.{y}' for x in ('gain', 'angle') for y in ('100-1000', '1000-10000')} | {'text.claim.msre.gain', 'text.claim.msre.phase'}
# What the paper says of the bias of the replica means and of the meshes without it: only for all sixty runs.
WITHOUT_BIAS = {f'text.mesh.msre.without_bias.{x}.{y}' for x in ('gain', 'angle', 'ratio') for y in ('100-1000', '1000-10000')} | {
    'text.claim.msre.gain.without_bias', 'text.claim.msre.phase.without_bias', 'text.point_kinetics.ifp.msre_C2.without_bias',
    'text.band.linear_term.msre.half_from', 'text.msre_bias.mean.C2', 'text.msre_bias.mean.C1', 'text.msre_bias.pooled',
    'text.time.mesh_msre_from', 'text.limits.msre_bias', 'text.conclusions.mesh.msre.gain'}
NUMBER_NOTE = ('note: msre_C1, msre_C2: {}; the values above 100 rad/s depend slightly on how many runs are combined, so they stand '
               'beside ours and are not judged')
LENGTH_NOTE = 'note: {}: {}, so the values that rest on them stand beside ours and are not judged'
NO_VERDICT = {'verdict': NOT_JUDGED, 'limit': None, 'degrees_of_freedom': None}


def stands_beside(x, why, key, numbers, kernels):
    """These rows, and no others, are not judged for this reason: the table has their values, ours, the difference, and both
    standard errors. ``key``: where the row says why, 'length' or 'number_of_runs'. x: a result with rows, table, and text."""
    ours, text = json.loads((x.folder / '..' / 'expected.json').read_text()), (x.folder / 'table.txt').read_text()
    want, lines = {r['id']: r for r in ours['values']}, {y.split()[0]: y for y in text.splitlines() if y.split()}

    def errors(here, scatter):
        own = math.sqrt(sum(s ** 2 / n for s, n in scatter))
        return own, f'; standard error {"not known" if here is None else format(here, ".2g")}, of ours {format(own, ".2g")}'
    assert {k for k, r in x.rows.items() if r[key]} == set(numbers)
    for k in numbers:
        r = x.rows[k]
        assert (r | NO_VERDICT, r[key], r['shift'], r['gives_printed']) == (r, why, 0, None) and r['why'].startswith(why), k
        assert r['expected'] == r['compared_with'] == want[k]['value'] and r['difference'] == pytest.approx(r['computed'] - r['expected']), k
        if all(s is not None for s, *_ in want[k]['scatter'].values()):
            own, end = errors(r['standard_error'], [s[:2] for s in want[k]['scatter'].values()])
            assert r['expected_standard_error'] == pytest.approx(own, rel=1e-9) and lines[k].endswith(f' -  not judged: {r["why"]}{end}'), k
        assert all(f' {v} ' in lines[k] for v in (f'{r["expected"]:.7g}', f'{r["computed"]:.7g}', f'{r["difference"]:.3g}')), k
    rows = [r for r in x.table['kernels'] if r[key]]
    assert {(r['kernel'].split()[0], f'{r["omega"]:.4g}') for r in rows} == set(kernels) and len(rows) == 4 * len(kernels)
    for r in rows:
        (case, pair), a, b = r['kernel'].split(), r['computed'], r['expected']
        known = ours['kernels'][case]
        own, end = errors(r['standard_error'], zip(known[pair][known['omega'].index(r['omega'])][2:], known['runs'].values()))
        assert r | NO_VERDICT == r and r['why'] == r[key] == why and r['shift'] == [0, 0] and r['compared_with'] == b
        assert r['difference'] == pytest.approx(math.dist(a, b)) and r['expected_standard_error'] == pytest.approx(own, rel=1e-9)
        assert f'\n  {r["kernel"]} at {r["omega"]:.4g} rad/s: {a}, ours {b}, difference {r["difference"]:.3g}{end}\n' in text
    assert (f'\nKernels: {len(rows)} values not judged: {why}\nKernels beside ours, [real, imaginary part]:\n' in text) is bool(rows)
    assert judged_line(x.rows) in x.table['summary']


@pytest.mark.parametrize('here, ours, why', [(4, 60, FEWER), (59, 60, FEWER), (60, 59, MORE)])
def test_msre_kernels_above_100_need_as_many_runs_as_ours(base, tmp_path, again, monkeypatch, here, ours, why):
    """On both meshes, with what takes them in; the rest is judged as ever. The runs behind the kernels count, not those in the
    directory, and ours are those of the file."""
    work = linked(tmp_path / 'work', {'msre': base.work}, seeds=range(1, here + 1) if here == 4 else None)
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=range(1, here + 1), change=lambda manifest, arrays: here == 4 and manifest.update(shape_source='pooled'))
    if here == 4:
        monkeypatch.undo()                                                   # the scatter of these runs, not that of all

    def of_ours(values):
        for name in ('msre_C1', 'msre_C2'):
            values['kernels'][name]['runs']['msre'] = ours
    x = again(of_ours, work=work)
    stands_beside(x, why, 'number_of_runs', HIGH, {(c, w) for c in ('msre_C1', 'msre_C2') for w in ('316.2', '1000', '3162', '1e+04')})
    assert x.status == 0 and x.table['summary'][-1] == 'passed' and x.table['summary'].count(NUMBER_NOTE.format(why)) == 1
    assert sum('how many runs' in y for y in x.table['summary']) == 1 and 'could not' not in x.out
    rest = [r for r in x.table['kernels'] if not r['number_of_runs']]
    assert len(rest) == 72 and max(r['omega'] for r in rest) == pytest.approx(100) and {r['verdict'] for r in rest} == {'agrees'}
    assert 'Kernels: 72 values compared, none outside.\n' in (x.folder / 'table.txt').read_text()
    judged = {k for k, r in x.rows.items() if r['verdict'] in JUDGED and r['class'] == 'statistical'}
    assert 'kernels.msre.gain.10-100' in judged and len(judged) > 40 and not {r['length'] for r in x.rows.values()} - {None}
    assert {x.rows[k]['verdict'] for k in WITHOUT_BIAS} == {'agrees' if here == 60 else 'only for the full set'}
    if here == 60:                                                           # nothing else has changed
        assert {k: r for k, r in x.rows.items() if k in judged} == {k: base.rows[k] for k in judged}
        assert x.rows['kernels.msre.band.100-1000'] == base.rows['kernels.msre.band.100-1000']


def test_as_many_runs_as_ours_are_judged_everywhere(base):
    assert {(base.rows[k]['verdict'], base.rows[k]['standard_error']) for k in WITHOUT_BIAS} == {('agrees', None)}
    assert not {r['number_of_runs'] or r['length'] for r in (*base.rows.values(), *base.table['kernels'])} - {None}
    assert {base.rows[k]['verdict'] for k in HIGH} == {'agrees'} and not [x for x in base.table['summary'] if x.startswith('note')]
    assert 'beside ours' not in (base.out / 'table.txt').read_text()


def test_which_values_go_by_the_number_of_runs(tmp_path):
    """The cases whose shapes come from all eigenvalue runs, there and here; and every number that takes in one of their kernels
    above 100 rad/s, also where the largest value of a range lies below. The kernels stay as they are."""
    def case(name, n, change=lambda manifest, arrays: None, **more):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        return N.Case(made.write_case(folder, name, seeds=range(1, n + 1), change=lambda *x: (x[0].update(more), change(*x))))

    def no_fixed_source_runs(manifest, arrays):
        del arrays['kernel_set_loo_K']
    ours = REAL['kernels']
    few = {'msre_C1': case('msre_C1', 60), 'msre_C2': case('msre_C2', 4, shape_source='pooled'),
           'triga_A': case('triga_A', 3, no_fixed_source_runs), 'triga_R1': case('triga_R1', 3, shape_source='pooled')}
    assert N.other_number(few, ours) == {'msre_C2': FEWER}
    assert N.other_number({'msre_C2': case('msre_C2', 4, shape_source='own')}, ours) == {}
    assert N.other_number(few, {**ours, 'msre_C1': {'runs': {'msre': 59}}, 'msre_C2': {'runs': {'msre': 4}}}) == {'msre_C1': MORE}
    assert N.other_number(few, {}) == N.other_number({'triga_R1': few['triga_R1']}, {'triga_R1': {'runs': {'triga': 60}}}) == {}

    def low(manifest, arrays):
        arrays['cross_mesh_K'][:, 5] *= 3 + 2j                                # 0.03 rad/s
    c = case('msre_C2', 4, low)
    d = N.Runs({}, {'msre_C2': c}, {}, {})
    before = N.msre_kernels(d)
    assert before['text.claim.msre.gain'] * 100 == before['kernels.msre.gain.0.01-0.1'] > 200
    assert N.rest_on_shapes(d, {'msre_C2': MORE}) == dict.fromkeys(HIGH, MORE) and N.rest_on_shapes(d, {}) == {}
    assert N.msre_kernels(d) == before
    blank, up = c.without_kernels(100.0), OMEGA > 101
    for name in ('K', 'cross_mesh_K'):
        assert np.isnan(blank.raw(name)[:, up]).all() and np.array_equal(blank.raw(name)[:, ~up], c.raw(name)[:, ~up])
        assert np.isfinite(c.raw(name)).all()
    assert np.array_equal(blank.raw('stats_band_rel_half_width'), c.raw('stats_band_rel_half_width'))


@pytest.mark.filterwarnings('ignore:invalid value', 'ignore:divide by zero')
@pytest.mark.parametrize('here, ours, why, bad, where', [
    (4, 60, FEWER, math.nan, ('msre_C1', 'msre_C2')), (59, 60, FEWER, math.inf, ('msre_C1',)), (59, 60, FEWER, math.nan, ('msre_C2',)),
    (60, 60, None, math.inf, ('msre_C2',)), (60, 59, MORE, math.nan, ('msre_C1',)), (60, 59, MORE, -math.inf, ('msre_C2',))])
def test_the_number_of_runs_does_not_hide_what_is_not_a_number(base, tmp_path, again, here, ours, why, bad, where):
    """One pair of a mesh at 316 rad/s: far outside among the kernels, and so are the numbers that take it in."""
    def broken(manifest, arrays):
        arrays['K'][:, 45, 1, 2] = bad

    def of_ours(values):
        for name in ('msre_C1', 'msre_C2'):
            values['kernels'][name]['runs']['msre'] = ours
    work = tmp_path / 'work'
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=range(1, here + 1), change=broken if name in where else lambda manifest, arrays: None)
    x = again(of_ours, work=work)
    assert x.status == 1 and x.table['summary'][-1] == 'NOT PASSED'
    far = {(r['kernel'], f'{r["omega"]:.4g}', r['why'], r['number_of_runs']) for r in x.table['kernels'] if r['verdict'] == 'far outside'}
    assert far == {(f'{name} production/src', '316.2', None, None) for name in where}
    text = (x.folder / 'table.txt').read_text()
    assert text.count(': not finite\n') == len(where) and all(f'\n  {name} production/src at 316.2 rad/s: not finite\n' in text for name in where)
    high = [r for r in x.table['kernels'] if r['omega'] > 101 and r['verdict'] != 'far outside']
    assert len(high) == 32 - len(where) and {(r['verdict'], r['why']) for r in high} == {(NOT_JUDGED if why else 'agrees', why)}
    for k in ('kernels.msre.gain.100-1000', 'text.claim.msre.gain'):
        assert (x.rows[k]['verdict'] == 'far outside') is ('msre_C2' in where)
    assert x.rows['kernels.msre.gain.1000-10000']['why'] == why


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf, complex(1, math.nan), complex(1, -math.inf)], ids=str)
def test_a_kernel_that_is_not_a_number_is_far_outside(bad):
    """With any number of runs, also of another length, where the shift is not known, and without a limit: what is finite is not
    judged there."""
    want = {'case': {'runs': {'msre': 60}, 'births/nu': [[3.0, 4.0, 0.3]] * 3}}

    def rows(n, k, **more):
        z = [3 + 4j, 3 + 4j, complex(k)]
        got = {'case': {'omega': [100.0, 200.0, 300.0], 'runs': {'msre': n}, 'births/nu': [[x.real, x.imag, 0.3 if n > 1 else None] for x in z]}}
        out = N.compare_kernels(got, want, **more)
        for r in out:                                                        # a limit only where there is a comparison
            assert (r['limit'] is None) is (r['why'] is not None or not np.isfinite(complex(*r['computed']))) is (r['degrees_of_freedom'] is None)
            assert r['length'] == (r['why'] if r['why'] in (SHORTER, LONGER) else None)
        return [(r['verdict'], r['why'], r['number_of_runs']) for r in out]
    far = ('far outside', None, None)
    for n, why in ((1, FEWER), (4, FEWER), (59, FEWER), (60, None), (61, MORE)):
        unlike, beside = {'case': why} if why else {}, (NOT_JUDGED, why, why) if why else ('agrees', None, None)
        assert rows(n, bad, unlike=unlike) == [('agrees', None, None), beside, far], n
        assert rows(n, 3 + 4j, unlike=unlike) == [('agrees', None, None), beside, beside]
        assert rows(n, bad, unlike=unlike, moved={'case births/nu': [None] * 3}) == [(NOT_JUDGED, NOT_KNOWN, None)] * 2 + [far]
        for length in (SHORTER, LONGER):
            assert rows(n, bad, unlike=unlike, lengths={'msre': length}) == [(NOT_JUDGED, length, None)] * 2 + [far]
    for ours, spread, why in (({'msre': 1}, [None], 'rests on one run, also in our own set'), ({'msre': 60, FIXED: 4}, [0.3, 0.1], f'no runs of {FIXED}')):
        want['case'].update({'runs': ours, 'births/nu': [[3.0, 4.0, *spread]] * 3})
        assert rows(1, bad, unlike={'case': FEWER}) == [(NOT_JUDGED, why, None)] * 2 + [far]
        assert rows(1, bad, lengths={'msre': LONGER}) == [(NOT_JUDGED, LONGER, None)] * 2 + [far]                 # the length is named first


@pytest.mark.parametrize('name, histories, why', [
    (SALT, [1_000_000] * 5, SHORTER), (SALT, [10_000_001] * 5, LONGER), (SALT, [10_000_000] * 4 + [1_000_000], SHORTER),
    (SALT, [20_000_000, 1_000_000], SHORTER), (SERIES, [100_000] * 5, SHORTER)])
def test_runs_of_another_length_are_not_judged(base, tmp_path, name, histories, why):
    """Nor is anything else that rests on their group. The other groups are, and the comparison can pass."""
    work = linked(tmp_path / 'work', {'msre': base.work, TYPES: base.work}, seeds=(1, 2, 3))
    for seed, n in enumerate(histories, 1):
        made.write_run(work, name, seed, histories=n)
    shutil.copy(base.expected, tmp_path / 'expected.json')
    status, rows = compared(base, tmp_path, work)
    table = json.loads((tmp_path / 'out' / 'table.json').read_text())
    groups = {e['id']: {name, name.split('/')[0]} & set(e['run_groups'] or ()) for e in LISTED['numbers']}
    given = {k for k, r in rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    rest = {k for k in given if groups[k]}
    stands_beside(types.SimpleNamespace(rows=rows, table=table, folder=tmp_path / 'out'), why, 'length', rest, ())
    assert rest and rest != given and {rows[k]['verdict'] for k in given - rest - set(SINGLE_RUN)} == {'agrees'} and status == 0
    assert {r['verdict'] for k, r in rows.items() if r['class'] == 'full only' and groups[k]} <= {'only for the full set', 'not computed'}
    assert table['summary'].count(LENGTH_NOTE.format(name, why)) == 1 and table['summary'][-1] == 'passed'


def test_short_fixed_source_runs_are_not_judged(base, tmp_path):
    """No shift is applied to what rests on them, and the numbers of the replicas alone are judged."""
    work, *options = triga_work(base, tmp_path, 1, histories=2_000_000)
    x = judged_with(base, tmp_path, work, shutil.copy(base.expected, tmp_path / 'expected.json'), 'out', *options)
    x.table, x.folder = json.loads((tmp_path / 'out' / 'table.json').read_text()), tmp_path / 'out'
    given = {k for k, r in x.rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    rest = {e['id'] for e in LISTED['numbers'] if FIXED in (e['run_groups'] or ())} & given
    stands_beside(x, SHORTER, 'length', rest, {(c, f'{w:.4g}') for c in ('triga_A', 'triga_R1') for w in OMEGA[::5]})
    assert len(rest) > 40 and x.rows['triga.k']['verdict'] == 'agrees' and x.status == 0 and x.summary[-1] == 'passed'
    assert not [y for y in x.summary if 'fewer' in y] and LENGTH_NOTE.format(FIXED, SHORTER) in x.summary


def test_nothing_judged_is_not_passed(base, tmp_path, again):
    """Four short runs of the MSRE, with their kernels: a table without a verdict, and the length is the reason everywhere."""
    work = tmp_path / 'work'
    for seed in range(1, 5):
        made.write_run(work, 'msre', seed, histories=1_000_000)
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=range(1, 5))
    x = again(work=work)
    given = {k for k, r in x.rows.items() if r['class'] == 'statistical' and r['computed'] is not None}
    stands_beside(x, SHORTER, 'length', given, {(c, f'{w:.4g}') for c in ('msre_C1', 'msre_C2') for w in OMEGA[::5]})
    summary = x.table['summary']
    assert len(given) > 40 and x.status == 1 and x.table['passed'] is False and summary[-1] == 'nothing was judged'
    assert f'judged: 0 of the {len(given)} statistical' in x.out and 'how many runs' not in x.out and 'NOT PASSED' not in x.out


def test_without_any_run_nothing_is_judged(base, tmp_path, again, monkeypatch):
    """Unless an exact number is wrong, or something could not be computed: that is not passed."""
    (tmp_path / 'work').mkdir()
    x, name = again(work=tmp_path / 'work'), 'one_speed_box.t_critical'
    assert x.status == 1 and x.table['summary'][-1] == 'nothing was judged' and x.rows[name]['verdict'] == 'agrees'
    assert 'left out: triga: 0 of 60 runs' in x.out and 'left out: evaluate msre_C2: no result' in x.out
    x = again(listed=lambda values: next(e for e in values['numbers'] if e['id'] == name).update(printed='1.0'), work=tmp_path / 'work')
    assert x.status == 1 and x.table['summary'][-1] == 'NOT PASSED' and x.rows[name]['verdict'] == 'outside'

    def ratios(d):
        return {'text.x': 1 // 0}
    monkeypatch.setattr(N, 'TOPICS', [*N.TOPICS, (ratios, (), False)])
    x = again(work=tmp_path / 'work')
    assert x.status == 1 and x.table['summary'][-1] == 'NOT PASSED'
    assert [y for y in x.table['summary'] if y.startswith('left out: ratios could not be computed: ZeroDivisionError')]
    assert call(tmp_path / 'work', tmp_path / 'new', '--numbers', base.numbers, '--write-expected', tmp_path / 'new.json',
                '--reuse', base.cache) == 2
    assert not (tmp_path / 'new.json').exists()


def test_a_value_that_these_runs_do_not_have(base, tmp_path, again):
    """The meshes differ by less than the band everywhere, so there is no first frequency above it: the table says so, and the
    other numbers are judged."""
    def wide(manifest, arrays):
        arrays['stats_band_rel_half_width'] = arrays['stats_band_stat_half_width'] = np.full((61, 3, 3), 1e9)
    work = linked(tmp_path / 'work', {'msre': base.work})
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, change=wide)
    x, why = again(work=work), 'the difference of the meshes exceeds the band at no frequency'
    names = ['text.mesh.msre.frequencies.1', 'text.mesh.msre.frequencies.2']
    for k in names:
        r = x.rows[k]
        assert (r['verdict'], r['why'], r['computed'], r['difference'], r['gives_printed']) == (NOT_JUDGED, why, None, None, None)
        assert f'  not judged: {why}\n' in (x.folder / 'table.txt').read_text()
    assert x.status == 0 and x.table['summary'][-1] == 'passed' and x.rows['kernels.msre.gain.1000-10000']['verdict'] == 'agrees'
    note, = [y for y in x.table['summary'] if why in y]
    assert note == f'note: {", ".join(names)}: no value in these runs, so not judged: {why}'
    for k in ('text.time.mesh_msre_from', 'text.band.linear_term.msre.half_from'):
        assert (x.rows[k]['verdict'], x.rows[k]['why'], x.rows[k]['computed']) == (NOT_JUDGED, TO_THE_END, None)
    # nor is there an expected value from such runs
    assert json.loads(N.expected_text([entry()], {'text.x': (why, {})}, {}, 'x', {}, {}))['values'] == []


# ------------------------------------------------------------------ kernels whose checks failed

@pytest.mark.parametrize('passed', [False, None, 'yes', 1], ids=['failed', 'not-said', 'text', 'number'])
def test_a_case_that_failed_a_check_is_left_out_and_nothing_passes(base, again, tmp_path, passed):
    """Its numbers are not computed, a result with fewer seeds does not take its place, and the status is 1, not 2."""
    work = tmp_path / 'work'
    work.mkdir()
    for path in base.work.iterdir():
        if path.name != 'evaluate':
            (work / path.name).symlink_to(path)
    (work / 'evaluate').mkdir()
    for name in made.CASES:
        if name != 'msre_C2':
            (work / 'evaluate' / f'{name}-60-seeds').symlink_to(base.work / 'evaluate' / f'{name}-60-seeds')
    made.write_case(work, 'msre_C2', verification_passed=passed)
    made.write_case(work, 'msre_C2', seeds=list(range(1, 10)))
    x = again(work=work)
    assert x.status == 1 and x.table['passed'] is False
    assert 'left out: evaluate msre_C2: a check failed when the kernels were computed' in x.out
    assert not [r for r in x.table['kernels'] if 'msre_C2' in r['kernel']] and len(x.table['kernels']) == 3 * 4 * 13
    assert x.rows['kernels.msre.gain.1-10']['verdict'] == 'not computed' and x.rows['msre.k']['verdict'] == 'agrees'
    assert all(r['verdict'] != 'far outside' for r in x.table['numbers'])
    new = tmp_path / 'new.json'
    assert call(work, tmp_path / 'write', '--numbers', base.numbers, '--write-expected', new, '--reuse', base.first,
                '--reuse', base.cache) == 2
    assert not new.exists()


# ------------------------------------------------------------------ input that cannot be used

def tree(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob('*') if p.is_file()}


def test_invalid_input_ends_with_2_and_leaves_everything(base, tmp_path, capsys):
    def refused(words, *options, work=base.work, out=tmp_path / 'new'):
        assert call(work, out, *options) == 2, words
        err = capsys.readouterr().err
        assert err.startswith('tfm_paper_numbers: ') and words in err and err.count('\n') == 1, err
    before = tree(base.out)
    refused('results are not overwritten', out=base.out)
    assert tree(base.out) == before
    refused('is not a directory', work=tmp_path / 'none')
    refused('belongs to another list of numbers', '--numbers', base.numbers)             # the expected values of the paper
    other = tmp_path / 'other.json'
    for text, words in (('{', 'cannot read'), ('[]', 'is not a tfm-expected-values/2 file'),
                        (base.numbers.read_text(), 'is not a tfm-expected-values/2 file'),
                        (json.dumps({**json.loads(base.expected.read_text()), 'format': 'tfm-expected-values/1'}), 'is not a'), ('{}', 'is not a')):
        other.write_text(text)
        refused(words, '--expected', other)
    refused('is not a tfm-paper-numbers/3 file', '--numbers', base.expected)
    refused('is missing', '--expected', tmp_path / 'none.json')
    refused('exists', '--write-expected', base.expected)
    refused('unknown part sixty', '--only', 'triga', 'sixty')
    refused('--jobs must be positive', '--jobs', '0')
    assert not (tmp_path / 'new').exists()


def of_another_seed(work):
    shutil.rmtree(work / 'msre-second-salt' / 'seed002')
    shutil.copytree(work / 'msre-second-salt' / 'seed003', work / 'msre-second-salt' / 'seed002')


def cut_off(work):
    path = made.folder(work, 'msre-second-salt', 2) / 'manifest.json'
    path.write_text(path.read_text()[:-20])


def no_arrays_named(work):
    path = made.folder(work, 'msre-second-salt', 2) / 'manifest.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), 'artifacts_sha256': {}}))


def changed_arrays(work):
    (made.folder(work, 'msre-second-salt', 2) / 'matrices.npz').write_bytes(b'other')


def no_arrays(work):
    (made.folder(work, 'msre-second-salt', 2) / 'matrices.npz').unlink()


def cut_with_its_sha256(work):
    path = made.folder(work, 'msre-second-salt', 2)
    data = (path / 'matrices.npz').read_bytes()
    (path / 'matrices.npz').write_bytes(b'PK' + b'\0' * (len(data) - 2))
    m = json.loads((path / 'manifest.json').read_text())
    m['artifacts_sha256'] = {'matrices.npz': made.hashlib.sha256((path / 'matrices.npz').read_bytes()).hexdigest()}
    (path / 'manifest.json').write_text(json.dumps(m))


def of_another_group(work):
    made.write_export(made.folder(work, 'msre-second-salt', 2), 2, made.arrays_of('triga-fixed-source', 801), histories=1)


@pytest.mark.parametrize('damage, words', [
    (of_another_seed, 'is a run with the seed 3'), (cut_off, 'no readable manifest.json'),
    (no_arrays_named, 'no readable manifest.json'), (changed_arrays, 'not the file that its manifest names'),
    (no_arrays, 'is gone'), (cut_with_its_sha256, 'seed002'), (of_another_group, 'ifp_')], ids=lambda x: getattr(x, '__name__', ''))
def test_a_damaged_or_foreign_run_ends_with_2(base, tmp_path, capsys, damage, words):
    work = tmp_path / 'work'
    for seed in (1, 2, 3):
        made.write_run(work, 'msre-second-salt', seed)
    damage(work)
    status = call(work, tmp_path / 'out', '--numbers', base.numbers, '--expected', base.expected, '--reuse', base.cache)
    err = capsys.readouterr().err
    assert status == 2 and words in err and 'msre-second-salt' in err and 'Traceback' not in err
    assert not (tmp_path / 'out' / 'table.json').exists()


@pytest.mark.parametrize('file', ['manifest.json', 'tfm_kernel.npz'])
def test_a_damaged_kernel_result_ends_with_2(base, tmp_path, capsys, file):
    path = made.write_case(tmp_path / 'work', 'msre_C1', seeds=[1, 2, 3])
    (path / file).write_text('{"replicas": [{"label": "one"}]}' if file == 'manifest.json' else 'no arrays')
    assert compared(base, tmp_path, tmp_path / 'work')[0] == 2
    assert 'does not hold the result of a kernel case' in capsys.readouterr().err


def test_a_run_that_is_not_a_number_does_not_agree(base, tmp_path):
    def broken(arrays):
        arrays['k_combined_mean'] = math.nan
    work = linked(tmp_path / 'work', {'msre-second-salt': base.work}, seeds=(1, 2, 3, 4))
    made.write_run(work, 'msre-second-salt', 5, broken)
    status, rows = compared(base, tmp_path, work)
    assert status == 1 and rows['msre_second_salt.k']['verdict'] == 'far outside'
    assert rows['msre_second_salt.k.standard_error']['verdict'] == 'outside'


@pytest.mark.filterwarnings('ignore:invalid value')
def test_short_runs_that_are_not_a_number_do_not_pass(base, tmp_path, again):
    """Four short runs with one kernel and one k that are not finite: these are far outside, and nothing else is judged."""
    work = tmp_path / 'work'
    for seed in range(1, 5):
        made.write_run(work, SALT, seed, lambda arrays: arrays.update(k_combined_mean=math.inf) if seed == 2 else None, histories=1_000_000)
        made.write_run(work, 'msre', seed, histories=1_000_000)
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=range(1, 5), change=lambda manifest, arrays: name == 'msre_C1' and arrays['K'].__setitem__((2, 5, 0, 0), math.nan))
    x = again(work=work)
    r = x.rows['msre_second_salt.k']
    assert (r['verdict'], r['why'], r['length'], r['limit'], r['gives_printed']) == ('far outside', None, None, None, False)
    assert {k for k, r in x.rows.items() if r['class'] == 'statistical' and r['verdict'] in JUDGED} == {'msre_second_salt.k'}
    assert [(r['kernel'], r['length'], r['limit']) for r in x.table['kernels'] if r['verdict'] != NOT_JUDGED] == [('msre_C1 births/nu', None, None)]
    assert x.status == 1 and x.table['summary'][-1] == 'NOT PASSED' and 'outside: msre_second_salt.k: ' in x.out
    assert 'at 0.03162 rad/s: not finite' in (x.folder / 'table.txt').read_text()


# ------------------------------------------------------------------ parts whose calculation fails

@pytest.mark.parametrize('error', [ZeroDivisionError, FloatingPointError, KeyError, IndexError, TypeError, ValueError, OSError])
def test_a_part_that_fails_is_told_from_one_that_cannot_begin(monkeypatch, error):
    def fails(runs):
        raise error('made up') from RuntimeError('of another kind')

    def without_the_package(runs):
        try:
            import openmc
        except ImportError as exc:
            raise ValueError('needs the package') from exc
    monkeypatch.setitem(N.PARTS, 'made-up', (fails, {}))
    monkeypatch.setitem(N.PARTS, 'other', (without_the_package, {}))
    monkeypatch.setitem(sys.modules, 'openmc', None)
    assert N.make_part(('made-up', {'runs': []})) == ('made-up', None, f'made-up could not be computed: {error.__name__}: {error("made up")}')
    assert N.make_part(('other', {'runs': []})) == ('other', None, 'other: ValueError: needs the package')

    def refuses(runs):
        raise N.InputError('no such input')
    monkeypatch.setitem(N.PARTS, 'made-up', (refuses, {}))
    with pytest.raises(N.InputError, match='no such input'):
        N.make_part(('made-up', {'runs': []}))


def test_a_part_that_fails_with_all_its_runs_does_not_pass(base, again, tmp_path, monkeypatch, capsys, real_exports_only):
    """msrnoise refuses the made-up exports: the numbers of the part are missing, the others agree, and the status is 1. Without
    one of its runs the part is only left out."""
    name = 'kernel-form'
    monkeypatch.setitem(N.PARTS, name, real_exports_only[name])
    x = again()
    note, = [y for y in x.table['notes'] if y.startswith(name)]
    assert note.startswith(f'{name} could not be computed: ') and f'left out: {note}' in x.table['summary']
    assert (x.status, x.table['passed'], x.table['summary'][-1]) == (1, False, 'NOT PASSED')
    assert x.rows == base.rows and x.table['kernels'] == base.table['kernels']                   # nothing else tells of it
    new = tmp_path / 'new.json'
    assert call(base.work, tmp_path / 'write', '--numbers', base.numbers, '--write-expected', new, '--reuse', base.first, '--reuse', base.cache) == 2
    err = capsys.readouterr().err
    assert err == f'tfm_paper_numbers: no expected values: {note}\n' and not new.exists()
    monkeypatch.undo()                                                       # the scatter of these runs, not that of all
    monkeypatch.setitem(N.PARTS, name, real_exports_only[name])
    x = again(work=linked(tmp_path / 'work', {'msre': base.work, TYPES: base.work}, seeds=(1, 2, 3, 4)))
    assert x.status == 0 and x.table['summary'][-1] == 'passed' and f'left out: {name}: missing 1 of 5 runs of {TYPES}' in x.table['summary']


def test_without_the_package_of_openmc_a_part_is_left_out(base, again, tmp_path, monkeypatch):
    h5py = pytest.importorskip('h5py')
    from concurrent.futures import ThreadPoolExecutor

    from tfm_rerun import read_config, run_dir, run_sets
    s, work = run_sets(read_config())['diffusion-cross-sections'], linked(tmp_path / 'work', {'msre': base.work})
    for seed in s.seeds:
        folder = run_dir(work, s, seed)
        folder.mkdir(parents=True)
        with h5py.File(folder / N.STATEPOINT, 'w') as f:
            f.update({'seed': seed, 'n_particles': N.histories(s) // 100, 'n_batches': 150, 'n_inactive': 50})
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setattr(N, 'ProcessPoolExecutor', ThreadPoolExecutor)        # a new process would not know of that
    x = again(work=work)
    assert x.status == 0 and x.table['summary'][-1] == 'passed'
    assert 'left out: diffusion-cross-sections: ValueError: the cross sections need the Python package of OpenMC' in x.table['summary']


# ------------------------------------------------------------------ input that says less than it must

@pytest.mark.parametrize('histories', [None, 0, -5, '10000000', 'absent'], ids=str)
def test_a_run_that_does_not_say_its_length_ends_with_2(base, tmp_path, capsys, histories):
    work = tmp_path / 'work'
    made.write_run(work, SALT, 1)
    made.write_run(work, SALT, 2, histories=histories)
    path = made.folder(work, SALT, 2)
    if histories == 'absent':
        m = json.loads((path / 'manifest.json').read_text())
        del m['histories']
        (path / 'manifest.json').write_text(json.dumps(m))
    assert compared(base, tmp_path, work)[0] == 2
    assert capsys.readouterr().err == f'tfm_paper_numbers: {path}: the manifest does not say how many active histories the run has\n'
    assert not (tmp_path / 'out' / 'table.json').exists()


def longer(manifest, arrays):
    arrays['K'] = np.concatenate([arrays['K'], arrays['K'][:1]])


def shorter(manifest, arrays):
    arrays['K'] = arrays['K'][:-1]


def no_first_label(manifest, arrays):
    del manifest['replicas'][0]


def one_label_more(manifest, arrays):
    manifest['replicas'].append({'label': 'seed61'})


def less_of(*keys):
    def change(manifest, arrays):
        for k in keys:
            manifest = manifest[k]
        del manifest[-1]
    change.__name__ = keys[-2] if keys[-1] == 'per_replica' else keys[-1]
    return change


@pytest.mark.parametrize('change', [
    longer, shorter, no_first_label, one_label_more, less_of('parameters', 'primary'), less_of('parameters', 'born_independent'),
    less_of('reporting', 'wp5', 'scalars', 'k', 'per_replica'), less_of('reporting', 'wp5', 'scalars', 'alpha_rapid_per_s', 'per_replica')],
    ids=lambda f: f.__name__)
def test_a_kernel_result_with_two_numbers_of_replicas_ends_with_2(base, tmp_path, capsys, change):
    path = made.write_case(tmp_path / 'work', 'msre_C2', change=change)
    assert compared(base, tmp_path, tmp_path / 'work')[0] == 2
    err = capsys.readouterr().err
    assert err.startswith(f'tfm_paper_numbers: {path} names ') and 'does not hold as many values of each kind' in err and err.count('\n') == 1
    assert not (tmp_path / 'out' / 'table.json').exists()


def test_one_replica_more_than_ours_is_compared(base, tmp_path, again):
    """All its values are there, so everything is judged but the kernels above 100 rad/s and what takes them in."""
    def renamed(manifest, arrays):
        manifest['replicas'][-1]['label'] = 'seed61'
    work = linked(tmp_path / 'work', {'msre': base.work})
    for name in ('msre_C1', 'msre_C2'):
        made.write_case(work, name, seeds=[*range(1, 61), 30], change=renamed)
    x = again(work=work)
    stands_beside(x, MORE, 'number_of_runs', HIGH, {(c, w) for c in ('msre_C1', 'msre_C2') for w in ('316.2', '1000', '3162', '1e+04')})
    assert x.status == 0 and x.table['summary'][-1] == 'passed' and 'could not be computed' not in x.out
    assert [r['verdict'] for r in x.table['kernels'] if not r['number_of_runs']] == ['agrees'] * 72


def test_a_crash_is_not_a_comparison_that_did_not_pass(base, tmp_path, monkeypatch, capsys):
    def crash(*args):
        raise ZeroDivisionError('made up')
    monkeypatch.setattr(N, 'read_runs', crash)
    assert call(base.work, tmp_path / 'out', '--numbers', base.numbers, '--expected', base.expected) == 2
    assert 'ZeroDivisionError: made up' in capsys.readouterr().err


# ------------------------------------------------------------------ parts of an earlier call

def test_the_parts_of_an_earlier_call_are_taken_only_for_the_same_runs(base, tmp_path, monkeypatch):
    """--only reads some sets and compares nothing; a changed run is read again although the earlier call has it."""
    work, first = tmp_path / 'work', tmp_path / 'first'
    for seed in (1, 2):
        made.write_run(work, 'msre-second-salt', seed)
        made.write_run(work, 'triga-five-generations', seed + 20)
    options = ('--numbers', base.numbers, '--only', 'msre-second-salt')
    assert call(work, first, *options) == 0
    assert sorted(p.name for p in first.rglob('*') if p.is_file()) == ['msre-second-salt-seed001.json', 'msre-second-salt-seed002.json']
    assert call(work, tmp_path / 'same', *options, '--reuse', first) == 0
    assert not list((tmp_path / 'same').rglob('*.json'))

    def another(arrays):
        arrays['k_combined_mean'] = 0.5
    made.write_run(work, 'msre-second-salt', 2, another)
    assert call(work, tmp_path / 'changed', *options, '--reuse', first) == 0
    new = [p for p in (tmp_path / 'changed').rglob('*.json')]
    assert [p.name for p in new] == ['msre-second-salt-seed002.json']
    assert json.loads(new[0].read_text())['values']['ifp']['k'] == 0.5


@pytest.mark.parametrize('damage', [lambda x: x[:len(x) // 2], lambda x: b'', lambda x: b'[]', lambda x: b'{"key": 1}'],
                         ids=['half', 'empty', 'list', 'no-values'])
def test_a_part_that_was_cut_off_ends_with_2(base, tmp_path, capsys, damage):
    """It is named in one line, so that it can be removed; nothing is computed in its place without a word."""
    old = tmp_path / 'old' / 'parts' / 'msre-second-salt-seed002.json'
    old.parent.mkdir(parents=True)
    old.write_bytes(damage((base.first / 'parts' / old.name).read_bytes()))
    work = linked(tmp_path / 'work', {'msre-second-salt': base.work})
    options = ('--numbers', base.numbers, '--expected', base.expected, '--only', 'msre-second-salt')
    assert call(work, tmp_path / 'out', *options, '--reuse', tmp_path / 'old') == 2
    err = capsys.readouterr().err
    assert err.startswith('tfm_paper_numbers: ') and str(old) in err and err.count('\n') == 1 and 'Traceback' not in err
    assert not (tmp_path / 'out' / 'table.json').exists()
    old.unlink()
    assert call(work, tmp_path / 'again', *options, '--reuse', tmp_path / 'old') == 0


def test_a_file_that_is_there_is_complete(tmp_path):
    """Writing that stops halfway leaves nothing under the name of the file, and a file is never written over."""
    path = tmp_path / 'new' / 'part.json'
    with pytest.raises(UnicodeEncodeError):
        N.write_new(path, 'a' * 100_000 + '\ud800')
    assert not path.exists() and [x for x in path.parent.iterdir() if x.suffix == '.json'] == []
    N.write_new(path, 'whole')
    assert [x.name for x in path.parent.iterdir()] == ['part.json'] and path.read_text() == 'whole'
    with pytest.raises(FileExistsError):
        N.write_new(path, 'other')
    assert path.read_text() == 'whole'


def test_a_statepoint_without_h5py_ends_with_2(base, tmp_path, capsys, monkeypatch):
    from tfm_rerun import read_config, run_dir, run_sets
    s = run_sets(read_config())['diffusion-cross-sections']
    file = run_dir(tmp_path / 'work', s, s.seeds[0]) / N.STATEPOINT
    file.parent.mkdir(parents=True)
    file.write_bytes(b'')
    monkeypatch.setitem(sys.modules, 'h5py', None)
    assert call(tmp_path / 'work', tmp_path / 'out', '--numbers', base.numbers, '--expected', base.expected, '--reuse', base.cache) == 2
    err = capsys.readouterr().err
    assert err.startswith('tfm_paper_numbers: the package h5py is not installed') and str(file) in err and err.count('\n') == 1


def test_the_changes_belong_to_the_replicas_of_each_result(base, tmp_path):
    """What the operator changes by without a fixed-source run is that of the replicas that the kernels on this mesh have."""
    from tfm_rerun import read_config, run_sets
    sets, only = run_sets(read_config()), {'fixed-source-runs-A', 'fixed-source-runs-R1'}
    work = linked(tmp_path / 'work', {'triga': base.work}, seeds=range(1, 8))
    linked(work, {FIXED: base.work})
    for mesh, seeds in (('A', [1, 2, 3]), ('R1', [2, 3, 4, 5, 7])):
        made.write_case(work, f'triga_{mesh}', seeds=seeds)
        change_without_one_run(tmp_path / 'known', work, mesh, seeds)
    values, notes = N.make_parts(work, sets, tmp_path / 'out', [tmp_path / 'known'], only, 1)
    assert set(values) == {'_without_one_run.A', '_without_one_run.R1'} and notes == []
    (work / 'evaluate' / 'triga_A-3-seeds' / 'result' / 'manifest.json').unlink()
    values, notes = N.make_parts(work, sets, tmp_path / 'out', [tmp_path / 'known'], only, 1)
    assert set(values) == {'_without_one_run.R1'} and notes == ['fixed-source-runs-A: missing the result of evaluate triga_A']


def test_the_step_of_the_reactivity_is_part_of_the_key(base):
    """The step in dollars takes its delayed fraction from the first run, so what is kept of the others depends on it."""
    beta = made.ifp_of('triga', 1)[0]['beta']
    for seed in (1, 60):
        kept = json.loads((base.first / 'parts' / f'triga-seed{seed:03d}.json').read_text())
        assert kept['key'][2] == pytest.approx(beta, rel=1e-14) and kept['values']['step_beta'] == kept['key'][2]


def test_the_command_by_itself(tmp_path):
    """The file runs as a program, and its help states the rule and the exit status."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    command = [sys.executable, str(ROOT / 'scripts' / 'tfm_paper_numbers.py')]
    text = subprocess.run([*command, '--help'], capture_output=True, text=True, env=env, check=True).stdout
    text = ' '.join(text.split())
    assert 'no more of the statistical ones are outside than one or 2 % of them, whichever is more' in text
    assert 'with a probability of 0.27 %' in text and 'judged from one run on' in text and '1 not passed' in text and '2 invalid input' in text
    done = subprocess.run([*command, '--work', str(tmp_path / 'none'), '--out', str(tmp_path / 'out')],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 2 and done.stderr.startswith('tfm_paper_numbers: ') and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ the values, from the closed forms

def error_of(x):
    """Standard error of the mean."""
    x = np.asarray(x, dtype=float)
    return math.sqrt(((x - x.sum(axis=0) / len(x)) ** 2).sum() / (len(x) - 1) / len(x))


def leave_out(function, *numbers_of_runs):
    """Standard error of ``function(kept of set 1, kept of set 2, ...)`` by leaving out one run of one set after another."""
    every, total = [list(range(n)) for n in numbers_of_runs], 0.0
    for i, runs in enumerate(every):
        x = np.array([function(*every[:i], [r for r in runs if r != lost], *every[i + 1:]) for lost in runs])
        total += (len(runs) - 1) / len(runs) * ((x - x.mean()) ** 2).sum()
    return math.sqrt(total)


def leave_one(x):
    """The same for a mean, from what it is (or changes by) without one run after another."""
    x = np.asarray(x)
    return math.sqrt((len(x) - 1) / len(x) * ((x - x.mean()) ** 2).sum())


@pytest.fixture(scope='module')
def truth():
    """Parameters of every run from the closed forms: [seed] arrays by set, mesh, grouping, and name."""
    out = types.SimpleNamespace(ifp={}, born={}, series={}, single={})
    for name in ('triga', 'msre', SERIES, 'triga-five-generations', 'msre-second-salt'):
        runs = [made.ifp_of(name, s)[0] for s in made.SEEDS[name]]
        out.ifp[name] = {k: np.array([r[k] for r in runs]) for k in runs[0]}
    for name, meshes in (('triga', ('A', 'R1')), ('msre', ('C1', 'C2'))):
        for mesh in meshes:
            runs = [made.born_types(name, mesh, s) for s in made.SEEDS[name]]
            out.born[mesh] = runs
            for grouping in made.GROUPS:
                x = [made.exact(*r, grouping) for r in runs]
                out.born[mesh, grouping] = {k: np.array([v[k] for v in x]) for k in ('k', 'beta', 'beta_f', 'time')}
    for mesh in ('A', 'R1', 'R2'):
        x = [made.series_run(SERIES, mesh, s).truth() for s in made.SEEDS[SERIES]]
        out.series[mesh] = {k: np.array([v[k] for v in x]) for k in x[0]}
    out.single = {mesh: made.series_run(SINGLE, mesh, 1).truth() for mesh in ('Ap', 'R1', 'R3')}
    return out


@pytest.fixture
def same(base):
    """Compare numbers of the table with {id: value}, or {id: (value, standard error)}."""
    def check(values, rel=1e-9):
        for k, v in values.items():
            r = base.rows[k]
            x, u = v if isinstance(v, tuple) else (v, None)
            assert r['computed'] == pytest.approx(x, rel=rel, abs=1e-13), k
            if u is not None:
                assert r['standard_error'] == pytest.approx(u, rel=1e-6), k
    return check


@pytest.mark.parametrize('name, tag, fine, coarse', [('triga', 'triga_', 'R1', 'A'), ('msre', 'msre_', 'C2', 'C1')])
def test_delayed_fractions(truth, same, name, tag, fine, coarse):
    """Means over sixty runs, the ratio of two means, and its error from leaving a run out of both."""
    ref = truth.ifp[name]['beta']
    values = {f'beta.ifp.{name}': (ref.mean(), error_of(ref)), f'beta.ifp.{name}.standard_error': error_of(ref),
              f'{name}.k': (truth.ifp[name]['k'].mean(), error_of(truth.ifp[name]['k']))}
    for mesh in (fine, coarse):
        for kind in ('blind', 'pooled'):
            x = truth.born[mesh, kind]['beta']
            values[f'beta.{kind}.{tag}{mesh}'] = (x.mean(), error_of(x))
            values[f'beta.{kind}.difference.{tag}{mesh}'] = (
                100 * (x.mean() / ref.mean() - 1), leave_out(lambda i: 100 * (x[i].mean() / ref[i].mean() - 1), 60))
            u = math.sqrt(error_of(x) ** 2 + error_of(ref) ** 2)
            if (kind, mesh) != ('pooled', 'C1'):
                values[f'beta.{kind}.difference.uncertainty.{tag}{mesh}'] = 100 * u / ref.mean()
            if kind == 'pooled':
                values[f'beta.pooled.z.{tag}{mesh}'] = abs(x.mean() - ref.mean()) / u
    blind, pooled = (truth.born[fine, kind]['beta'].mean() / ref.mean() - 1 for kind in ('blind', 'pooled'))
    values |= {f'abstract.beta_blind_deficit.{name}': -100 * blind, f'abstract.beta_pooled_bound.{name}': 100 * abs(pooled)}
    same(values)


@pytest.mark.parametrize('name, fine', [('triga', 'R1'), ('msre', 'C2')])
def test_factors_of_the_importance(truth, same, name, fine):
    """The importance of delayed births over that of prompt ones is the product of a location and a same-bin factor."""
    where = f'{name}_{fine}'
    ratio, place, share = [], [], []
    for w, q, _ in truth.born[fine]:
        late, w_late = q[1:].sum(axis=0), (w[1:] * q[1:]).sum(axis=0) / q[1:].sum(axis=0)
        prompt = (w[0] * q[0]).sum() / q[0].sum()
        ratio.append((w_late * late).sum() / late.sum() / prompt)
        place.append((w[0] * late).sum() / late.sum() / prompt)
        share.append(late.sum())
    ratio, place, share = map(np.array, (ratio, place, share))
    blind, pooled = (truth.born[fine, kind]['beta'].mean() for kind in ('blind', 'pooled'))
    b0, r, sites = share.mean(), ratio.mean(), blind / share.mean()
    same({f'text.importance.ratio.{where}': (r, error_of(ratio)), f'text.importance.location.{where}': (place.mean(), error_of(place)),
          f'text.importance.same_bin.{where}': ((ratio / place).mean(), error_of(ratio / place)),
          f'text.importance.same_bin.{where}.standard_deviation': error_of(ratio / place) * math.sqrt(60),
          f'text.importance.blind_at_delayed_sites.{where}': sites,
          f'text.importance.beta_ratio.{where}': r / ((1 + b0 * (r - 1)) * sites),
          f'text.source_importance.{where}': (1 - pooled) / (1 - b0) - 1, f'{name}.delayed_births': 100 * b0})
    if name == 'triga':
        per_birth = np.mean([(w * q).sum(axis=1) / q.sum(axis=1) for w, q, _ in truth.born['R1']], axis=0)
        assert min(per_birth[1:]) < per_birth[4] < max(per_birth[1:]) != per_birth[6]      # fixed families, not the extremes here
        for k, family in (('lowest', 4), ('highest', 6)):
            assert f'family {family}, ' in listed_entry(f'text.production_per_birth.delayed.{k}')['definition']
        same({'triga.delayed_histories': 1e7 * b0, 'triga.prompt_histories': 1e7 * (1 - b0),
              'text.beta.blind_over_share': 100 * abs(blind / b0 - 1), 'text.production_per_birth.prompt': per_birth[0],
              'text.production_per_birth.delayed.lowest': per_birth[4],
              'text.production_per_birth.delayed.highest': per_birth[6],
              'text.joint_matrix.eigenvalue': np.mean([joint_eigenvalue(*r[:2]) for r in truth.born['A']]),
              'text.conditional_matrix.eigenvalue': truth.born['A', 'blind']['k'].mean()})


def joint_eigenvalue(w, q):
    """The joint matrix is q(d) (sum of w q over the types)(b): its one eigenvalue is their product summed over the bins."""
    return (q.sum(axis=0) * (w * q).sum(axis=0)).sum()


@pytest.mark.parametrize('name, mesh', [('triga', 'A'), ('triga', 'R1'), ('msre', 'C1'), ('msre', 'C2')])
def test_variation_of_the_importance(truth, same, name, mesh):
    """Neighbors in x, y, and z, x fastest; the relative change to the mean of the two, weighted by their births."""
    nx, ny, nz = made.DIMS[mesh]
    x = []
    for w, q, _ in truth.born[mesh]:
        p, births = w[0], q.sum(axis=0)
        pairs = [(a, a + jump) for k in range(nz) for j in range(ny) for i in range(nx) for a in [i + nx * (j + ny * k)]
                 for jump, inside in ((1, i + 1 < nx), (nx, j + 1 < ny), (nx * ny, k + 1 < nz)) if inside]
        x.append(sum(abs(p[a] - p[b]) / (p[a] + p[b]) * (births[a] + births[b]) for a, b in pairs)
                 / sum(0.5 * (births[a] + births[b]) for a, b in pairs))
    same({f'text.importance.variation.{name}_{mesh}': (np.mean(x), error_of(x))})


def test_families(truth, same):
    ref = truth.ifp['triga']['beta_f']
    for grouping in ('pooled', 'family'):
        x = truth.born['R1', grouping]['beta_f']
        z = [(x[:, i].mean() - ref[:, i].mean()) / math.hypot(error_of(x[:, i]), error_of(ref[:, i])) for i in range(6)]
        if grouping == 'pooled':
            same({f'text.beta.family_{i + 1}.z.triga_R1': z[i] for i in range(6)})
            same({'text.beta.family_3.difference.triga_R1': 100 * (x[:, 2].mean() / ref[:, 2].mean() - 1),
                  'text.beta.families_within_two': sum(abs(v) < 2 for v in z)})
        else:
            same({'text.beta.family.largest_z.triga_R1': max(map(abs, z))})


def test_generation_times_of_many_runs(truth, same):
    """Runs on two meshes have the same histories, so a step from one to the other is the mean of the ratios run by run."""
    ref, a, r1 = truth.ifp['triga']['time'], truth.born['A', 'blind']['time'], truth.born['R1', 'blind']['time']
    pooled = {m: truth.born[m, 'pooled']['time'] for m in ('A', 'R1')}
    same({'time.ifp.triga': (ref.mean(), error_of(ref)), 'time.offset.A': 100 * (a.mean() / ref.mean() - 1),
          'time.step.R1_from_A': (100 * (r1 / a - 1).mean(), 100 * error_of(r1 / a)),
          'time.step.R1_from_A.standard_error': 100 * error_of(r1 / a),
          'time.pooled_over_blind': max(abs(pooled['A'].mean() / a.mean() - 1), abs(pooled['R1'].mean() / r1.mean() - 1))})
    b1, ba = (truth.born[m, 'pooled']['beta'] for m in ('R1', 'A'))
    same({'text.beta.step_A_to_R1': (100 * (b1 / ba - 1).mean(), 100 * error_of(b1 / ba))})
    ref, c1, c2 = truth.ifp['msre']['time'], *(truth.born[m, 'pooled']['time'] for m in ('C1', 'C2'))
    d = c1 - ref
    same({'text.time.msre_C1.difference': (100 * (c1.mean() / ref.mean() - 1),
                                           leave_out(lambda i: 100 * (c1[i].mean() / ref[i].mean() - 1), 60)),
          'text.time.msre_C1.paired_z': d.mean() / error_of(d),
          'text.time.msre_C1.z': d.mean() / math.hypot(error_of(c1), error_of(ref)),
          'text.time.msre.step_C1_to_C2': (100 * (c2 / c1 - 1).mean(), 100 * error_of(c2 / c1)),
          'abstract.time_deficit.msre': -100 * (c2.mean() / ref.mean() - 1)})


def test_the_prompt_decay_constant(truth, same):
    ifp, x = truth.ifp['triga'], truth.born['R1', 'pooled']
    rho = 1 - 1 / ifp['k']
    a, b = (rho - x['beta']) / x['time'], (rho - ifp['beta']) / ifp['time']
    same({'text.decay.ifp': (b.mean(), error_of(b)), 'text.decay.R1': (a.mean(), error_of(a)),
          'text.decay.R1.difference': 100 * (a.mean() / b.mean() - 1), 'text.decay.R1.paired_z': (a - b).mean() / error_of(a - b),
          'text.decay.R1.standard_error': max(error_of(a), error_of(b)),
          'text.decay.R1.part.beta': 100 * abs((rho.mean() - x['beta'].mean()) / (rho.mean() - ifp['beta'].mean()) - 1),
          'text.decay.R1.part.generation_time': 100 * abs(ifp['time'].mean() / x['time'].mean() - 1)})


def test_offsets_on_finer_meshes_are_multiplied(base, truth, same):
    """The offset on R2 is (1 + offset on R1)(1 + step from R1 to R2) - 1, the step from five runs; the runs of the long set
    and those of the series are left out in turn. The next step comes from one run each, with the spread of the first step as
    its uncertainty."""
    ref, r1 = truth.ifp['triga']['time'], truth.born['R1', 'blind']['time']
    s = truth.series['R2']['time'] / truth.series['R1']['time'] - 1

    def anchored(i=range(60), j=range(5)):
        return r1[list(i)].mean() / ref[list(i)].mean() * (1 + s[list(j)].mean())
    x, u = 100 * (anchored() - 1), 100 * leave_out(anchored, 60, 5)
    added = 100 * (r1.mean() / ref.mean() - 1 + s.mean())
    assert abs(x - added) > 1e-5 * abs(x)                 # the test can tell a product from a sum
    u1 = math.hypot(error_of(ref), error_of(r1)) / ref.mean()
    same({'time.offset.R2': (x, u), 'abstract.time_excess.triga_R2': (x, u),
          'time.offset.R2.uncertainty': 100 * math.hypot(u1, error_of(s)), 'time.step.R2_from_R1': (100 * s.mean(), 100 * error_of(s)),
          'time.step.R2_from_R1.standard_deviation': 100 * error_of(s) * math.sqrt(5)})
    last = truth.single['R3']['time'] / truth.series['R2']['time'][0]
    prime = truth.single['Ap']['time'] / truth.single['R1']['time']
    spread = 100 * error_of(s) * math.sqrt(5)

    def with_last(i=range(60), j=range(5)):
        return anchored(i, j) * last
    same({'time.step.R3_from_R2': 100 * (last - 1), 'time.step.A_prime_from_R1': (100 * (prime - 1), spread),
          'time.offset.A_prime': 100 * (r1.mean() / ref.mean() * prime - 1), 'text.time.remaining': 100 * (with_last() - 1)})
    # the error of R3: seed 1 of the series cannot be left out, since the last step needs it; the other four give the scatter of one run
    four = np.array([with_last(j=[k for k in range(5) if k != lost]) for lost in range(1, 5)])
    parts = 1e4 * (4 * four.std(ddof=1)) ** 2 / 5, 1e4 * leave_out(lambda i: with_last(i=i), 60) ** 2
    same({'time.offset.R3': (100 * (with_last() - 1), math.sqrt(sum(parts) + spread ** 2))})
    # limits of two like sides: twice each variance, with twice the degrees of freedom
    def of_two(tol, *terms):
        total = sum(2 * v for v, _ in terms)
        return max(tol, student(1 / sum((2 * v / total) ** 2 / (2 * nu) for v, nu in terms)) * math.sqrt(total))
    long, short = (1e4 * leave_out(f, n) ** 2 for f, n in ((lambda i: anchored(i=i), 60), (lambda j: anchored(j=j), 5)))
    v = 1e4 * error_of(s) ** 2
    assert base.rows['time.offset.R2']['runs'] == {'triga': 60, SERIES: 5}
    assert base.rows['time.offset.R3']['runs'] == {'triga': 60, SERIES: 5, SINGLE: 1}
    assert {k: base.rows[k]['limit'] for k in ('time.offset.R2', 'time.step.R2_from_R1', 'time.step.A_prime_from_R1', 'time.offset.R3')} == (
        pytest.approx({'time.offset.R2': of_two(0.005, (long, 59), (short, 4)), 'time.step.R2_from_R1': of_two(0.005, (v, 4)),
                       'time.step.A_prime_from_R1': of_two(0.005, (5 * v, 4)),
                       'time.offset.R3': of_two(0.005, (parts[0], 3), (parts[1], 59), (5 * v, 4))}, rel=1e-3))


def test_truncation_of_the_importance(truth, same):
    """Ten generations instead of all, the measured step from ten to five on the same histories (seeds 21 to 32), and the
    first scaled by the measured step over that of the matrices."""
    a5, a10 = (truth.series['R2'][k] for k in ('after_5', 'after_10'))
    assert min(abs(a5)) > 1e-5                                            # there is something to see
    five, ten = truth.ifp['triga-five-generations']['time'], truth.ifp['triga']['time']

    def scaled(j=range(5), i=range(12)):
        i, j = np.array(i), list(j)
        step = (five[i] / ten[20 + i] - 1).mean()
        return 100 * a10[j].mean() / (a5[j].mean() - a10[j].mean()) * step
    step = five / ten[20:32] - 1
    same({'text.truncation.R2': (100 * a10.mean(), 100 * error_of(a10)), 'text.truncation.step.runs': (100 * step.mean(), None),
          'text.truncation.step.runs.standard_error': 100 * error_of(step), 'text.truncation.scaled': scaled(),
          'text.truncation.step.matrices': 100 * ((1 + a5.mean()) / (1 + a10.mean()) - 1)}, rel=1e-7)
    ref, r1 = truth.ifp['triga']['time'], truth.born['R1', 'blind']['time']
    x1 = r1.mean() / ref.mean()
    x2 = x1 * (truth.series['R2']['time'] / truth.series['R1']['time']).mean()
    same({'text.time.converged.R1.lower': 100 * (x1 * (1 + a10.mean()) - 1), 'text.time.converged.R1.upper': 100 * (x1 * (1 + scaled() / 100) - 1),
          'text.time.converged.R2.lower': 100 * (x2 * (1 + a10.mean()) - 1), 'text.time.converged.R2.upper': 100 * (x2 * (1 + scaled() / 100) - 1)})


def test_the_error_of_a_step_between_two_sets_on_the_same_histories(base, truth):
    """A seed that both sets have is left out of both; the 48 that the short one has not change nothing and are not counted."""
    x = truth.ifp['triga-five-generations']['time'] / truth.ifp['triga']['time'][20:32] - 1
    row = base.rows['text.truncation.step.runs']
    assert row['standard_error'] == pytest.approx(100 * error_of(x), rel=1e-6)
    assert row['runs'] == {'triga': 12} and row['degrees_of_freedom'] == 22


def test_the_error_of_k_with_the_second_salt(base, truth):
    k = truth.ifp['msre-second-salt']['k']
    assert base.rows['msre_second_salt.k.standard_error']['computed'] == pytest.approx(error_of(k), rel=1e-9)
    assert base.rows['msre_second_salt.k']['standard_error'] == pytest.approx(error_of(k), rel=1e-6)
    assert base.rows['msre_second_salt.k']['runs'] == {SALT: 5} and base.rows['msre_second_salt.k']['degrees_of_freedom'] == 8


def test_values_of_the_first_run_of_the_series(same, truth):
    run, ref = made.series_run(SERIES, 'A', 1), truth.ifp[SERIES]['time'][0]
    m0, m1 = run.k, run.k * (run.s * run.times).sum()                      # production and first moment of all bins
    flux = made.arrays_of(SERIES, 1)['inverse_velocity_mean'].sum()
    t = 1e6 * made.absorption_times(1)
    second = [2 * r.k ** 2 * (2 * r.mean_square * r.s).sum() / (2 * (r.k * (r.s * r.times).sum()) ** 2) - 1
              for r in (made.series_run(SERIES, 'A', s) for s in made.SEEDS[SERIES])]
    same({'text.time.unweighted': m1 / (run.k * m0) / ref, 'text.time.inverse_velocity': flux / m0 / ref,
          'text.absorption_time.prompt': t[0], 'text.absorption_time.delayed.lowest': min(t[1:]),
          'text.absorption_time.delayed.highest': max(t[1:]), 'text.series.second_moment': np.mean(second)})


def test_growth_after_a_step_of_the_reactivity(truth, same):
    """With matrices of rank one the largest eigenvalue at the rate s is k [(1 - beta)/(1 + s T) + sum beta_f l_f/(l_f + s)];
    the reference is point kinetics with the values of the same run. One step for all runs, from the first."""
    from scipy.optimize import brentq
    ifp = truth.ifp['triga']
    for dollars in ('0.5', '0.8'):
        rho = float(dollars) * ifp['beta'][0]
        for kind in ('blind', 'pooled'):
            x = []
            for i, (w, q, t) in enumerate(truth.born['R1']):
                b = truth.born['R1', kind]['beta_f'][i]
                root = brentq(lambda s: (1 - b.sum()) / (1 + s * t[0, 0]) + (b * made.DECAY / (made.DECAY + s)).sum() - 1 + rho,
                              1e-6, 1e6, xtol=1e-14, rtol=1e-14)
                bi = ifp['beta_f'][i]
                ref = brentq(lambda s: s * ifp['time'][i] + (bi * s / (s + made.DECAY)).sum() - rho, 1e-6, 1e6, xtol=1e-14, rtol=1e-14)
                x.append(100 * (root / ref - 1))
            same({f'text.inhour.{dollars}.{kind}': (np.mean(x), error_of(x))}, rel=1e-7)


def test_fixed_source_runs(truth, same):
    """Each of the four runs starts from the prompt-born sites of five replicas and is compared with these."""
    from tfm_rerun import read_config
    fixed = [made.time_binned('triga-fixed-source', s)[0]['mean_time'] for s in range(801, 805)]
    source = read_config()['groups']['triga-fixed-source']['source']['runs']
    x = []
    for mean, seed in zip(fixed, range(801, 805)):
        m = np.array([[(w[0] * q[0]).sum(), ((w[0] * q[0]).sum() * (q * t).sum())] for w, q, t in
                      (truth.born['R1'][i - 1] for i in source[seed]['seeds'])]).sum(axis=0)
        x.append(mean / (m[1] / m[0]) - 1)
    from scipy.stats import t as student
    mean, u = np.mean(x), error_of(x)
    same({'text.offset.runs': (100 * mean, 100 * u), 'text.offset.runs.t': mean / u,
          'text.offset.runs.limit': 100 * (abs(mean) + student.ppf(0.975, 3) * u)})
    # random sites: the mean time on the mesh against the mean of the sixty replicas
    ref = np.array([(q * t).sum() for w, q, t in truth.born['R1']])
    y = np.array([made.time_binned('triga-random-sites', s)[0]['matrix_mean_time'] for s in range(831, 839)])
    z = y.mean() / ref.mean() - 1
    same({'text.offset.random': (-100 * z, leave_out(lambda i, j: 100 * y[i].mean() / ref[j].mean(), 8, 60)),
          'text.offset.random.t': z / math.hypot(error_of(y) / ref.mean(), error_of(ref) / ref.mean())})
    late = [made.time_binned(BINS, s)[0] for s in (901, 902)]
    same({'time_bins.late.msre.production': 50 * sum(v['late_production'] for v in late),
          'time_bins.late.msre.first_moment': 50 * sum(v['late_first_moment'] for v in late)})


# ------------------------------------------------------------------ the values from the kernels

RANGES = [('0.01-0.1', 0, 11), ('0.1-1', 10, 21), ('1-10', 20, 31), ('10-100', 30, 41), ('100-1000', 40, 51), ('1000-10000', 50, 61)]


@pytest.mark.parametrize('case, tag', [('triga_R1', 'triga'), ('msre_C2', 'msre')])
def test_kernels_on_two_meshes(same, case, tag):
    """The mean on the coarser mesh over the mean on the finer one, ten frequencies to a decade, both ends included."""
    x = made.case_values(case)
    q = x['coarse_K'].mean(axis=0) / x['K'].mean(axis=0)
    for name, i, j in RANGES:
        same({f'kernels.{tag}.gain.{name}': 100 * abs(abs(q[i:j]) - 1).max(), f'kernels.{tag}.angle.{name}': abs(np.angle(q[i:j])).max(),
              f'kernels.{tag}.band.{name}': 100 * x['half'][i:j].max(),
              f'kernels.{tag}.ratio.{name}': (abs(q[i:j] - 1) / x['half'][i:j]).max()})

    def gain(i, low=30, high=41):
        r = x['coarse_K'][i].mean(axis=0) / x['K'][i].mean(axis=0)
        return 100 * abs(abs(r[low:high]) - 1).max()
    fixed = 0.0
    if x['shift'] is not None:             # and the four fixed-source runs, each left out of both meshes: a kernel times 1 + shift
        r = np.array([100 * abs(abs(q[30:41] * (1 + u) / (1 + v)) - 1).max() for u, v in zip(made.SHIFT['triga_A'], x['shift'])])
        fixed = 3 / 4 * ((r - r.mean()) ** 2).sum()
    same({f'kernels.{tag}.gain.10-100': (gain(range(60)), math.sqrt(leave_out(gain, 60) ** 2 + fixed))})
    if tag == 'triga':
        by_frequency = (abs(q - 1) / x['half']).max(axis=(1, 2))
        same({'text.mesh.gain.triga': 100 * abs(abs(q[40:]) - 1).max(), 'text.mesh.phase.39.8': abs(np.angle(q[36])).max(),
              'text.mesh.ratio.triga.below_10.highest': by_frequency[:31].max(),
              'text.mesh.ratio.triga.above_100.lowest': by_frequency[40:].min(),
              'text.claim.triga.points': 47, 'text.claim.triga.highest': OMEGA[46]})
    else:
        same({'text.claim.msre.gain': abs(abs(q) - 1).max(), 'text.claim.msre.phase': abs(np.angle(q)).max(),
              'text.conclusions.mesh.msre.gain': 100 * abs(abs(q) - 1).max()})


def test_the_meshes_of_the_msre_without_the_bias_of_the_means(same):
    """The kernel of the pooled matrices less its own bias stands for the exact one on either mesh; the difference of the meshes
    is that of the coarser from the finer one, in units of the statistical part of the band of the mean on the finer one."""
    mean, pooled, bias, own, added = ({m: made.case_values(f'msre_{m}')['arrays'][f'stats_{k}'][:, *made.PAIR] for m in ('C1', 'C2')}
                                      for k in ('K_mean', 'K_pooled', 'K_jackknife_bias', 'band_stat_half_width', 'band_sys_half_width'))
    exact = {m: pooled[m] - bias[m] for m in mean}
    change = exact['C1'] / exact['C2']
    gain, angle = np.abs(np.abs(change) - 1), np.abs(np.angle(change))
    ratio = np.abs((exact['C1'] - exact['C2']) / exact['C2']) * np.abs(mean['C2']) / own['C2']
    off = {m: np.abs(pooled[m] / mean[m] - 1).max() for m in mean}
    point = made.case_values('msre_C2')['exact_K'].mean(axis=0)[:, 0, 1] * 1.002
    same({'text.claim.msre.gain.without_bias': gain.max(), 'text.claim.msre.phase.without_bias': angle.max(),
          'text.msre_bias.mean.C2': off['C2'], 'text.limits.msre_bias': 100 * off['C2'], 'text.msre_bias.mean.C1': off['C1'],
          'text.msre_bias.pooled': max(np.abs(bias[m] / mean[m]).max() for m in mean),
          'text.point_kinetics.ifp.msre_C2.without_bias': 100 * np.abs(exact['C2'][:, 0, 1] / point - 1).max()}, rel=1e-8)
    for name, i, j in RANGES[-2:]:
        same({f'text.mesh.msre.without_bias.gain.{name}': 100 * gain[i:j].max(), f'text.mesh.msre.without_bias.angle.{name}': angle[i:j].max(),
              f'text.mesh.msre.without_bias.ratio.{name}': ratio[i:j].max()}, rel=1e-8)
    # both frequencies lie inside the grid, and one pair exceeds its limit before all four do
    first = max(i for i in range(61) if not (ratio[i] > 1).any()) + 1
    half = max(i for i in range(61) if not (added['C2'][i] > own['C2'][i]).all()) + 1
    assert 5 < first < 55 and 5 < half < 55 and not (ratio[first] > 1).all() and (added['C2'][half - 1] > own['C2'][half - 1]).any()
    same({'text.time.mesh_msre_from': OMEGA[first], 'text.band.linear_term.msre.half_from': OMEGA[half]})


def test_scalars_of_the_kernel_cases(same, truth):
    """The reference of the critical generation time is k times that by iterated fission probability, k that of each run."""
    for case, name in made.CASES.items():
        x = made.case_values(case)
        s = x['scalars']
        same({f'scalars.k.{case}': (s['k'].mean(), error_of(s['k'])), f'scalars.beta.{case}': (s['beta_op'].mean(), error_of(s['beta_op'])),
              f'scalars.k_prompt.{case}': s['k_p'].mean(), f'scalars.decay_prompt_method.{case}': s['alpha_rapid_per_s'].mean(),
              f'scalars.decay_matrices.{case}': s['alpha_pk_per_s'].mean(),
              f'scalars.decay_ifp.{case}': (s['alpha_ifp_per_s'] / s['k']).mean(),
              f'scalars.effective_lifetime.{case}': s['l_eff_s'].mean(),
              f'scalars.generation_time_critical.{case}': s['Lambda_c_op_s'].mean()})
    ifp, x = truth.ifp['triga'], made.case_values('triga_R1')
    ref, time = ifp['k'] * ifp['time'], x['scalars']['Lambda_c_op_s']
    of_the_matrices = (x['scalars']['k'] * ifp['time']).mean()
    assert abs(of_the_matrices / ref.mean() - 1) > 1e-6                   # the two k are not the same
    u = leave_one(made.without_one_run('triga_R1')['Lambda_c_op_s'])      # of the four fixed-source runs, for all replicas alike
    same({'text.offset.ifp': (ref.mean(), error_of(ref)), 'text.mesh.offset.R1': 100 * (time.mean() / ref.mean() - 1),
          'text.offset.z': (time.mean() - ref.mean()) / math.sqrt(error_of(time) ** 2 + error_of(ref) ** 2 + u ** 2),
          'text.offset.paired_z': (time - ref).mean() / math.hypot(error_of(time - ref), u),
          'text.offset.shift': 100 * (1 - (time / x['scalars']['k']).mean() / x['scalars']['Lambda_TFM_p3_s'].mean()),
          'text.born_type_kernels.R1': ((time - x['independent']).mean(), error_of(time - x['independent'])),
          'text.residue.over_generation_time.R1': (1 + x['delay'] / time).mean(),
          'text.residue.delayed_part': 100 * (x['delay'] / (x['delay'] + time)).mean(),
          'time_bins.late.triga_R1.first_moment': 100 * x['late']['first'].mean(), 'triga.pooled_minus_mean.beta': 3e-4,
          'text.mesh.corner': x['beta_f'].sum(axis=1).mean() / time.mean()})


def test_errors_of_what_follows_from_the_fixed_source_runs(base, truth, same):
    """One replica after another is left out, and then one of the four fixed-source runs, in both cases at once."""
    ifp = truth.ifp['triga']
    ref, every = ifp['k'] * ifp['time'], list(range(60))

    def values(kept=every, run=None):
        """The numbers from these replicas, without this fixed-source run."""
        out, each = {}, {}
        for tag in ('triga_A', 'triga_R1'):
            x, change = made.case_values(tag), made.without_one_run(tag)
            each[tag] = v = {k: x['scalars'][k][kept].mean() + (0 if run is None else change[k][run]) for k in made.OF_THE_OPERATOR}
            late = {k: x['late'][name][kept].mean() + (0 if run is None else change[k][run]) for k, name in made.LAST_BIN.items()}
            out.update({f'scalars.generation_time_critical.{tag}': v['Lambda_c_op_s'], f'scalars.effective_lifetime.{tag}': v['l_eff_s'],
                        f'scalars.decay_matrices.{tag}': v['alpha_pk_per_s'], f'scalars.decay_prompt_method.{tag}': v['alpha_rapid_per_s'],
                        f'text.scalars.lifetime_as_printed.{tag}': v['l_eff_eq37_as_printed_s'] / v['l_eff_s'],
                        f'time_bins.late.{tag}.production': 100 * late['mass_share_at_and_above'],
                        f'time_bins.late.{tag}.first_moment': 100 * late['first_moment_share_at_and_above'],
                        f'text.mesh.offset.{tag[6:]}': 100 * (v['Lambda_c_op_s'] / ref[kept].mean() - 1)})
        a, r1, own = each['triga_A'], each['triga_R1'], made.case_values('triga_R1')['scalars']['Lambda_TFM_p3_s']
        beta, w = made.case_values('triga_R1')['scalars']['beta_op'][kept].mean(), OMEGA[36]
        out.update({'text.mesh.generation_time': 100 * (a['Lambda_c_op_s'] / r1['Lambda_c_op_s'] - 1),
                    'text.offset.binned': out['text.mesh.offset.R1'], 'text.mesh.corner': beta / r1['Lambda_c_op_s'],
                    'text.offset.shift': 100 * (1 - r1['Lambda_c_op_over_k_s'] / own[kept].mean()),
                    'text.scalars.lifetime.triga': 100 * max(abs(x['l_eff_over_Lambda_c_op'] - 1) for x in (a, r1)),
                    'text.mesh.phase.39.8.first_order': (a['Lambda_c_op_s'] - r1['Lambda_c_op_s']) * w / beta
                    / (1 + (w * r1['Lambda_c_op_s'] / beta) ** 2)})
        return out
    whole = values()
    replicas = [values([i for i in every if i != lost]) for lost in every]
    kernels = [values(run=j) for j in range(4)]
    for k, x in whole.items():
        both = [(len(v) - 1) / len(v) * ((v - v.mean()) ** 2).sum() for v in (np.array([y[k] for y in z]) for z in (replicas, kernels))]
        assert both[1] > 0.1 * both[0], k                                   # these runs matter
        same({k: (x, math.sqrt(sum(both)))})
        assert base.rows[k]['runs'] == {'triga': 60, FIXED: 4}, k
        assert base.rows[k]['degrees_of_freedom'] == pytest.approx(sum(both) ** 2 / (both[0] ** 2 / 118 + both[1] ** 2 / 6), rel=2e-3), k
    # k and the delayed fraction are those of the replicas alone, and so is the change by birth types
    for k in ('scalars.k.triga_R1', 'scalars.beta.triga_R1', 'text.born_type_kernels.R1'):
        assert base.rows[k]['runs'] == {'triga': 60}, k


@pytest.mark.parametrize('case', ['triga_R1', 'msre_C2'])
def test_point_kinetics_of_the_kernels(same, case):
    """The point model with a prompt and a delayed kind of births, solved as linear equations, is what the program writes in
    closed form."""
    x = made.case_values(case)
    each, mean = x['K'] / x['exact_K'], x['K'].mean(axis=0) / x['exact_K'].mean(axis=0)
    same({f'text.point_kinetics.mean.{case}': abs(mean[:31] - 1).max(), f'text.point_kinetics.worst.{case}': abs(each[:, :31] - 1).max(),
          f'text.point_kinetics.lowest_frequency.{case}': abs(mean[0] - 1).max(), f'text.point_kinetics.one.{case}': abs(mean[20] - 1).max(),
          f'text.point_kinetics.ifp.{case}': 100 * abs(x['K'].mean(axis=0)[:, 0, 1] / x['exact_K'].mean(axis=0)[:, 0, 1] / 1.002 - 1).max()},
         rel=1e-6)
    # without the two factors: every birth has the same importance
    plain = np.array([made.two_births(OMEGA[:31], b, b, t) for b, t in zip(x['beta_f'], x['time'])])
    want = abs(x['K'][:, :31] / plain - 1).max()
    assert abs(want / abs(each[:, :31] - 1).max() - 1) > 0.02             # the births by kind do matter here
    same({f'text.point_kinetics.without_factors.{case}': want}, rel=1e-6)


def test_the_written_kernels(base):
    """Mean at every fifth frequency, and the standard deviations for one run: over the replicas, and over the fixed-source runs
    from leaving out one after another."""
    kernels = json.loads(base.expected.read_text())['kernels']
    assert set(kernels) == set(made.CASES)
    for case in ('triga_A', 'msre_C2'):
        x = made.case_values(case)
        assert kernels[case]['omega'] == pytest.approx(list(OMEGA[::5]), rel=1e-12)
        assert kernels[case]['runs'] == ({'msre': 60} if x['shift'] is None else {'triga': 60, FIXED: 4})
        for (i, j), pair in {(0, 0): 'births/nu', (0, 1): 'births/src', (1, 0): 'production/nu', (1, 1): 'production/src'}.items():
            k = x['K'][:, ::5, i, j]
            mean, got = k.mean(axis=0), np.array(kernels[case][pair])
            assert got[:, 0] == pytest.approx(mean.real, rel=1e-5) and got[:, 1] == pytest.approx(mean.imag, rel=1e-5)
            assert got[:, 2] == pytest.approx(np.sqrt((abs(k - mean) ** 2).sum(axis=0) / 59), rel=1e-3), (case, pair)
            assert got.shape[1] == (3 if x['shift'] is None else 4)
            if x['shift'] is not None:
                assert got[:, 3] == pytest.approx(3 * np.std(x['shift'], ddof=1) * abs(mean), rel=1e-3), (case, pair)


# ------------------------------------------------------------------ ranges of frequencies, on made-up spectra

def case_with(tmp_path, name, **arrays):
    """A kernel case with some arrays replaced, as the topics of the program take it."""
    case = N.Case(made.write_case(tmp_path, name, seeds=[1, 2, 3], change=lambda manifest, own: own.update(arrays)))
    return types.SimpleNamespace(case={name: case}.__getitem__)


def test_the_middle_range_of_the_band_begins_above_100(tmp_path):
    """100 rad/s belongs to what is up to 100, 1000 rad/s to the middle; [frequency, detector, mode]."""
    half = np.full((61, 3, 3), 1e-3)
    half[40, 2, 1], half[41, 0, 1], half[50, 1, 1], half[51, 2, 0] = 0.5, 0.2, 0.3, 0.7           # 100, 126, 1000, 1259 rad/s
    got = N.triga_band(case_with(tmp_path, 'triga_R1', stats_band_rel_half_width=half))
    assert [got[f'text.band.{x}'] for x in ('low', 'middle', 'high')] == pytest.approx([50, 30, 70], rel=1e-12)
    half[50, 1, 1] = 0.01
    got = N.triga_band(case_with(tmp_path / 'other', 'triga_R1', stats_band_rel_half_width=half))
    assert got['text.band.middle'] == pytest.approx(20, rel=1e-12)


@pytest.mark.parametrize('above, first, last, count', [
    (range(36, 53), 36, 50, 3), (range(36, 61), 36, 50, 11), (range(36, 51), 36, 50, 1), (range(36, 48), 36, 47, 0),
    (range(51, 54), 51, None, 3), ((), None, None, 0),
    ([*range(30, 34), *range(36, 53)], 30, 33, 3), ([*range(36, 45), 46, *range(50, 56)], 36, 44, 6), ([38], 38, 38, 0)])
def test_the_frequencies_at_which_the_mesh_matters(tmp_path, above, first, last, count):
    """The first run of frequencies without a gap at which the change by the mesh exceeds the band ends at 1000 rad/s at the
    latest; those from 1000 rad/s on are counted, also beyond a gap. Without such a frequency a text says so."""
    x = made.case_values('msre_C2')
    ratio = abs(x['coarse_K'][:3].mean(axis=0) / x['K'][:3].mean(axis=0) - 1)
    half = np.full((61, 3, 3), 1e-9)                                          # another detector and mode have no part in it
    half[:, *made.PAIR] = 2 * ratio
    half[list(above), 1, 2] = 0.5 * ratio[list(above), 1, 1]                                 # production, source
    got = N.msre_band(case_with(tmp_path, 'msre_C2', stats_band_rel_half_width=half))
    none = 'the difference of the meshes exceeds the band at no frequency'
    for k, i, text in (('mesh.msre.frequencies.1', first, none), ('mesh.msre.frequencies.2', last, none if first is None else f'{none} up to 1000 rad/s')):
        assert got[f'text.{k}'] == (text if i is None else pytest.approx(OMEGA[i], rel=1e-12)), k
    assert got['text.mesh.msre.above.count'] == count and not {'text.time.mesh_msre_from', 'abstract.mesh_over_band.msre'} & set(got)


def two_meshes(tmp_path, change=0.0, own=1e-3, added=0.0, bias=(0, 0)):
    """Both meshes of the MSRE with mean kernels of one. bias: by the jackknife, of the finer and the coarser mesh; change: of the coarser mesh; own and added: the parts of the
    band of the finer one; [frequency, births or production, nu or src]. The other detector and mode have no part in it."""
    def full(x, other, kind=float):
        out = np.full((61, 3, 3), other, dtype=kind)
        out[:, *made.PAIR] = x
        return out
    shared = {'stats_K_mean': full(1, 7, complex)}
    fine = {**shared, 'stats_K_jackknife_bias': full(bias[0], 7, complex), 'stats_K_pooled': full(1, 7, complex), 'stats_band_stat_half_width': full(own, 1e-9),
            'stats_band_sys_half_width': full(added, 0)}
    coarse = {**shared, 'stats_K_jackknife_bias': full(bias[1], 7, complex), 'stats_K_pooled': full(1 + change, 70, complex), 'stats_band_stat_half_width': full(1e-9, 1e-9),
              'stats_band_sys_half_width': full(1e9, 0)}
    cases = {name: N.Case(made.write_case(tmp_path, name, seeds=[1, 2, 3], change=lambda manifest, arrays, x=x: arrays.update(x)))
             for name, x in (('msre_C2', fine), ('msre_C1', coarse))}
    return N.msre_without_bias(types.SimpleNamespace(case=cases.__getitem__))


TO_THE_END = 'there is no frequency from which it holds up to the highest one'


@pytest.mark.parametrize('above, first', [
    (range(40, 61), 40), (range(61), 0), ((), None), (range(20, 60), None), ([60], 60), ([*range(10, 30), *range(31, 61)], 31),
    ([0, *range(2, 61)], 2), ([*range(0, 20), 59, 60], 59), ([5], None)],
    ids=['above', 'everywhere', 'never', 'not-the-highest', 'only-the-highest', 'gap', 'gap-at-the-start', 'long-gap', 'one'])
def test_the_frequency_from_which_it_holds_to_the_highest(tmp_path, above, first):
    """After the last gap. One pair is enough for the meshes to differ; the term added linearly is more than half of the band
    only if it is so in every pair."""
    change, added = np.full((61, 2, 2), 0.9e-3), np.full((61, 2, 2), 1.1e-3)
    change[list(above), 1, 0] = -1.1e-3
    added[[i for i in range(61) if i not in above], 0, 1] = 0.9e-3
    got = two_meshes(tmp_path, change, added=added)
    want = TO_THE_END if first is None else pytest.approx(OMEGA[first], rel=1e-12)
    assert got['text.time.mesh_msre_from'] == got['text.band.linear_term.msre.half_from'] == want


def test_as_much_as_the_statistical_part_is_not_above_it(tmp_path):
    got = two_meshes(tmp_path, 0.5, own=0.5, added=0.5)
    assert got['text.time.mesh_msre_from'] == got['text.band.linear_term.msre.half_from'] == TO_THE_END


@pytest.mark.parametrize('bias, gain', [((3e-4, 5e-4), 2 / 9997), ((-5e-4, 3e-4), 8 / 10005)])
def test_the_bias_of_the_pooled_kernels_is_that_of_either_mesh(tmp_path, bias, gain):
    """The larger one, and each mesh is freed from its own."""
    got = two_meshes(tmp_path, bias=bias)
    assert got['text.msre_bias.pooled'] == pytest.approx(5e-4, rel=1e-12) and got['text.msre_bias.mean.C2'] == 0
    assert got['text.claim.msre.gain.without_bias'] == pytest.approx(gain, rel=1e-9)


def test_the_meshes_without_the_bias_by_decade(tmp_path):
    """100 and 10,000 rad/s belong to the ranges that they end, 1000 rad/s to both, and what lies below 100 rad/s to neither."""
    names = ('100-1000', '1000-10000')
    for i, inside in ((39, ()), (40, names[:1]), (41, names[:1]), (49, names[:1]), (50, names), (51, names[1:]), (60, names[1:])):
        change, own = np.zeros((61, 2, 2), dtype=complex), np.full((61, 2, 2), 1e-3)
        change[i, 1, 1], own[i, 1, 1] = 0.03 + 0.04j, 0.02
        got = two_meshes(tmp_path / str(i), change, own)
        want = {'gain': 100 * (abs(1.03 + 0.04j) - 1), 'angle': math.atan(0.04 / 1.03), 'ratio': 0.05 / 0.02}
        for name in names:
            for k, v in want.items():
                assert got[f'text.mesh.msre.without_bias.{k}.{name}'] == pytest.approx(v if name in inside else 0, rel=1e-9, abs=1e-15), (i, name, k)
        assert got['text.claim.msre.gain.without_bias'] == pytest.approx(want['gain'] / 100, rel=1e-9)


# ------------------------------------------------------------------ runs that keep their statepoint

def test_a_run_without_an_export_is_known_from_its_statepoint(tmp_path):
    """Seed and active histories are read from it, so runs of another length are known there too."""
    h5py = pytest.importorskip('h5py')
    from tfm_rerun import read_config, run_dir, run_sets
    sets = run_sets(read_config())
    s = sets['diffusion-cross-sections']

    def write(seed, particles, batches=150, inactive=50, written=None):
        folder = run_dir(tmp_path, s, seed)
        folder.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder / 'statepoint.150.h5', 'w') as f:
            for k, v in (('seed', written or seed), ('n_particles', particles), ('n_batches', batches), ('n_inactive', inactive)):
                f[k] = v
    particles = N.histories(s) // 100

    def read():
        _, notes, complete, _, lengths = N.read_runs(tmp_path, sets, tmp_path / 'out', [], set(), 1)
        assert not set(lengths) - {s.path}
        return complete[s.path], lengths.get(s.path), [x for x in notes if x.startswith(s.path)]
    for seed in s.seeds:
        assert read() == (False, None, [f'{s.path}: {list(s.seeds).index(seed)} of {len(s.seeds)} runs'])
        write(seed, particles)
    assert read() == (True, None, [])
    write(s.seeds[1], 2 * particles)
    assert read() == (False, LONGER, [])
    write(s.seeds[0], particles // 10)                                       # one longer and one shorter
    assert read() == (False, SHORTER, [])
    write(s.seeds[0], particles)
    write(s.seeds[1], particles, inactive=60)
    assert read()[:2] == (False, SHORTER)
    write(s.seeds[1], particles, written=77)
    with pytest.raises(N.InputError, match='is a run with the seed 77'):
        read()
    (run_dir(tmp_path, s, s.seeds[1]) / 'statepoint.150.h5').write_bytes(b'other')
    with pytest.raises(N.InputError, match='is not a statepoint that can be read'):
        read()
