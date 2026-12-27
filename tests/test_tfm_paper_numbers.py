"""Structure of ``configs/tfm/paper_numbers.json``, the list of the printed numbers of the matrix paper.

The list says for each number where it is printed, which runs give it, and how a rerun is compared with it. These
tests need no run: every entry must be complete, unambiguous, and readable by a program. The last ones hold
``configs/tfm/expected_values.json``, the values and errors that a rerun is compared with, against the list.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / 'configs' / 'tfm' / 'paper_numbers.json'
EXPECTED = ROOT / 'configs' / 'tfm' / 'expected_values.json'
CLASSES = {'exact', 'statistical', 'full only', 'reported', 'not rerun'}
RULES = {'rounds', 'at_most', 'at_least', 'exact', 'setting', 'reported'}
KEYS = {'id', 'place', 'printed', 'unit', 'class', 'run_groups', 'rule', 'rounding_step', 'printed_uncertainty',
        'definition'}
OPTIONAL = {'also_in', 'no_group', 'limit', 'critical_value', 'side', 'corrected'}
DECIMAL = re.compile(r'[+-]?\d+(\.\d+)?([eE][+-]?\d+)?')


def no_double_keys(pairs):
    keys = [k for k, _ in pairs]
    assert len(set(keys)) == len(keys), f'a key is given twice: {keys}'
    return dict(pairs)


@pytest.fixture(scope='module')
def listed():
    return json.loads(LIST.read_text(encoding='utf-8'), object_pairs_hook=no_double_keys)


def last_digit(printed: str) -> Decimal:
    """Value of one unit in the last printed digit: '0.0071' -> 1e-4, '1.30e-5' -> 1e-7, '12' -> 1."""
    return Decimal(1).scaleb(Decimal(printed).as_tuple().exponent)


def test_header(listed):
    assert listed['format'].startswith('tfm-paper-numbers/')
    assert set(listed['classes']) == CLASSES and set(listed['rules']) >= RULES
    for part in ('classes', 'rules', 'run_groups'):
        assert all(isinstance(v, str) and v.strip() for v in listed[part].values())
    assert listed['paper'] and listed['scope'] and all(isinstance(x, str) for x in listed['not_included'])


def test_entries_are_complete_and_ids_unique(listed):
    numbers = listed['numbers']
    assert numbers
    assert [k for k, n in Counter(x['id'] for x in numbers).items() if n > 1] == []
    for x in numbers:
        assert KEYS <= set(x) <= KEYS | OPTIONAL, x['id']
        assert re.fullmatch(r'[A-Za-z0-9_]+(\.[A-Za-z0-9_\-]+)+', x['id']), x['id']
        assert all(isinstance(x[k], str) and x[k].strip() for k in ('place', 'printed', 'unit', 'definition')), x['id']


def test_classes_groups_and_rules(listed):
    """A number that a rerun can give names its runs; one that no run gives says why."""
    used = set()
    for x in listed['numbers']:
        groups = x['run_groups']
        assert x['class'] in CLASSES and x['rule'] in listed['rules'], x['id']
        assert len(set(groups)) == len(groups) and set(groups) <= set(listed['run_groups']), x['id']
        used |= set(groups)
        if x['class'] in ('statistical', 'full only', 'reported'):
            assert groups and 'no_group' not in x, x['id']
        if x['class'] == 'not rerun' or not groups:
            assert x.get('no_group', '').strip(), x['id']
        if x['rule'] == 'setting':
            assert x['class'] in ('exact', 'not rerun'), x['id']
    assert used == set(listed['run_groups'])
    assert {x['class'] for x in listed['numbers']} == CLASSES


def test_printed_digits_and_rounding_steps(listed):
    """The printed text is a number, and the rounding step is one unit of its last digit."""
    for x in listed['numbers']:
        printed, step = x['printed'], x['rounding_step']
        if x['rule'] == 'setting' and not DECIMAL.fullmatch(printed):      # '1/3' or '2^20'
            base, _, power = printed.partition('^')
            assert Fraction(base) > 0 and (not power or int(power) > 0), x['id']
            continue
        assert DECIMAL.fullmatch(printed), x['id']
        assert (step is None) == (x['rule'] in ('setting', 'exact')), x['id']
        zeros = len(printed) - len(printed.rstrip('0')) if printed.isdigit() else 0
        if zeros and step is not None and Decimal(step) != 1:
            # 'about 1400': the zeros at the end are not digits of the result, and the entry says so
            assert 'printed: about' in x['definition'] and Decimal(step) == 10 ** zeros, x['id']
        elif step is not None:
            assert Decimal(step) == last_digit(printed), x['id']
        if x['printed_uncertainty'] is not None:
            assert DECIMAL.fullmatch(x['printed_uncertainty']) and Decimal(x['printed_uncertainty']) > 0, x['id']


def test_limits_are_those_of_the_paper(listed):
    """A limit replaces the printed value in the comparison, so it must itself be a printed number: a setting on this
    list, from the same section. Values at roundoff differ between machines and are judged by a limit or not at all."""
    settings = {(x['place'], x['printed']) for x in listed['numbers'] if x['rule'] == 'setting'}
    for x in listed['numbers']:
        if 'limit' in x:
            assert x['rule'] == 'at_most' and x['class'] not in ('reported', 'not rerun'), x['id']
            assert (x['place'], x['limit']) in settings, x['id']
            assert abs(Decimal(x['printed'])) <= Decimal(x['limit']), x['id']
        elif x['rule'] not in ('setting', 'reported') and x['class'] != 'not rerun':
            assert not 0 < abs(Decimal(x['printed'])) < Decimal('1e-10'), x['id']


def test_numbers_that_the_paper_corrects(listed, expected):
    """The paper prints them without the bias of the fixed-source kernels on mesh R1; the runs give the value with it. The
    correction moves the last printed digit, else there would be nothing to say."""
    values = {x['id']: x for x in expected['values']}
    found = {x['id']: (x['printed'], x['corrected']) for x in listed['numbers'] if 'corrected' in x}
    assert found == {
        'text.scalars.lifetime_as_printed.triga_R1': ('1210', '1230 to 1240'), 'text.mesh.offset.R1': ('1.0', '1.2 to 1.3'),
        'time_bins.late.triga_R1.first_moment': ('14.3', '14.5'), 'time_bins.open_bin.highest': ('0.88', '0.87'),
        'text.conclusions.open_bin.lowest': ('12', '13')}
    for x in listed['numbers']:
        if 'corrected' in x:
            low, high = map(float, (x['corrected'].split(' to ') * 2)[:2])
            half = 0.5 * float(x['rounding_step'])
            assert x['class'] == 'statistical' and 'triga-fixed-source' in values[x['id']]['scatter'], x['id']
            assert not low - half <= values[x['id']]['value'] <= high + half, x['id']
    # printed with the scatter of the four fixed-source runs: 24.6 and 25.6 without it
    z = {x['id']: x['printed'] for x in listed['numbers'] if x['id'] in ('text.offset.z', 'text.offset.paired_z')}
    assert z == {'text.offset.z': '20', 'text.offset.paired_z': '21'}
    assert [round(values[k]['value']) for k in ('text.offset.z', 'text.offset.paired_z')] == [20, 21]


def test_reported_numbers_are_not_judged(listed):
    """z, t, T^2, and probabilities change from run to run by about one: no rule of comparison applies to them. The
    difference that such a number belongs to is a statistical entry."""
    numbers = {x['id']: x for x in listed['numbers']}
    test_values = re.compile(r'(?:z|t|t2|p|\w+_z)')
    seen = 0
    for x in listed['numbers']:
        assert (x['class'] == 'reported') == (x['rule'] == 'reported'), x['id']
        if x['class'] == 'reported':
            assert 'limit' not in x and x['printed_uncertainty'] is None, x['id']
        parts = x['id'].split('.')
        if any(test_values.fullmatch(p) and p != 'bins_z' for p in parts[1:]):
            seen += 1
            assert x['class'] in ('reported', 'not rerun'), x['id']
            parent = numbers.get('.'.join(parts[:-1]))
            assert parent is None or parent['class'] != 'reported', parent['id']
    assert seen > 20


def test_sides_of_the_critical_values(listed):
    """``side`` says where the paper puts a reported value: against a critical value that the paper prints, or in
    words. It must be true for the printed value itself."""
    printed = {x['printed'] for x in listed['numbers'] if x['class'] == 'exact'}
    for x in listed['numbers']:
        if x['class'] != 'reported':
            assert 'side' not in x and 'critical_value' not in x, x['id']
            continue
        side, value = x.get('side'), abs(Decimal(x['printed']))
        assert side in (None, 'below', 'above', 'resolved', 'not resolved'), x['id']
        assert ('critical_value' in x) == (side in ('below', 'above')), x['id']
        if 'critical_value' in x:
            assert x['critical_value'] in printed, x['id']
            assert (value > Decimal(x['critical_value'])) == (side == 'above'), x['id']
        elif side and x['id'].endswith('.p'):
            assert (value < Decimal('0.05')) == (side == 'resolved'), x['id']
        elif side:
            assert side == 'not resolved' or value > 2, x['id']


def test_results_of_two_meshes_name_the_single_replica(listed):
    """Only one run has the meshes A' and R3, so every result on them names it; no other result does."""
    group = 'triga-single-replica'
    assert "A', R1, and R3" in listed['run_groups'][group]
    assert 'A, R1, and R2' in listed['run_groups']['triga-mesh-series']
    for x in listed['numbers']:
        if x['class'] == 'statistical':
            on = re.search(r'A_prime|R3', x['id']) or re.search(r"\bA'|\bR3\b", x['definition'])
            assert bool(on) == (group in x['run_groups']), x['id']


def test_no_path_or_address_of_a_person(listed):
    """The file is read by people outside: it holds no path of a computer and no e-mail address."""
    text = LIST.read_text(encoding='utf-8')
    for pattern in (r'/home/', r'~/', r'\b[\w.]+@[\w.]+'):
        assert re.findall(pattern, text) == [], pattern


# --------------------------------------------- the values that a rerun is compared with

@pytest.fixture(scope='module')
def expected():
    return json.loads(EXPECTED.read_text(encoding='utf-8'), object_pairs_hook=no_double_keys)


@pytest.fixture(scope='module')
def program():
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        import tfm_paper_numbers
    finally:
        sys.path.remove(str(ROOT / 'scripts'))          # by value: the program puts its own directories first
    return tfm_paper_numbers


def test_expected_values_are_those_of_this_list(listed, expected):
    """The file names the list by its sha256, so a list that has changed since shows. One value for each number that
    runs give, in the order of the list, and none for the others."""
    assert expected['format'] == 'tfm-expected-values/2'
    assert expected['numbers_sha256'] == hashlib.sha256(LIST.read_bytes()).hexdigest()
    ids = [x['id'] for x in expected['values']]
    assert ids == [e['id'] for e in listed['numbers'] if e['class'] in ('statistical', 'full only', 'reported')]
    assert expected['n'] == len(ids) == len(set(ids))


@pytest.fixture(scope='module')
def sets(program):
    from tfm_rerun import read_config, run_sets
    return run_sets(read_config())


# What rests on one replica of the finest meshes, or of the mesh series, has the scatter of the five runs of that series.
ONE_REPLICA = {'time.step.A_prime_from_R1', 'time.offset.A_prime', 'time.step.R3_from_R2', 'time.offset.R3', 'text.time.remaining',
               'text.time.converged.R3.lower', 'text.time.converged.R3.upper', 'text.truncation.R3', 'text.truncation.R2.one_replica'}


def test_expected_values_have_the_scatter_of_their_runs(listed, expected, program, sets):
    """For each set of runs: the standard deviation for one run, the runs that matter, and the degrees of freedom."""
    entries = {e['id']: e for e in listed['numbers']}
    used = {n for c in expected['kernels'].values() for n in c['runs']}
    for x in expected['values']:
        e = entries[x['id']]
        assert set(x) == {'id', 'value'} | ({'tol', 'scatter'} if e['class'] == 'statistical' else set()), x['id']
        assert type(x['value']) in (int, float) and math.isfinite(x['value']), x['id']
        if e['class'] == 'statistical':
            assert x['tol'] > 0 and x['tol'] == float(f'{program.tolerance(e, x["value"]):.3g}'), x['id']
            used |= set(x['scatter'])
            for name, (s, n, freedom) in x['scatter'].items():
                assert type(n) is type(freedom) is int and 1 <= n <= len(sets[name].seeds), x['id']
                if x['id'] in ONE_REPLICA and n == 1:
                    assert s > 0 and freedom == 4, x['id']
                else:
                    assert (s is None and n == 1 and freedom == 0) or (0 < s < math.inf and 1 <= freedom <= n - 1), x['id']
                assert s is None or s > 1e-9 * abs(x['value']), x['id']                     # no roundoff
    assert expected['histories'] == {n: program.histories(sets[n]) for n in used}


def test_the_run_groups_name_every_set_behind_a_value(listed, expected):
    """Without the runs of a set that is left out here a number would not be judged, and the list would not say why."""
    groups = {e['id']: set(e['run_groups'] or ()) for e in listed['numbers']}
    rest = {x['id']: {name.split('/')[0] for name in x.get('scatter', ())} - groups[x['id']] for x in expected['values']}
    assert {k: v for k, v in rest.items() if v} == {}


def test_runs_behind_the_expected_values(expected):
    """A value of one run has no scatter, and one number has the error of the tallies within its runs: these are not judged."""
    scatter = {x['id']: {n: tuple(s[1:]) for n, s in x['scatter'].items()} for x in expected['values'] if 'scatter' in x}
    assert {k for k, x in scatter.items() if any(nu == 0 for _, nu in x.values())} == {
        'text.time.unweighted', 'text.time.inverse_velocity', 'text.absorption_time.prompt',
        'text.absorption_time.delayed.lowest', 'text.absorption_time.delayed.highest'}
    assert {k for k, x in scatter.items() if not x} == {'columns.mean'}
    assert {k for k, x in scatter.items() if any(n == 1 and nu for n, nu in x.values())} == ONE_REPLICA
    series, bins, fixed = 'triga-mesh-series/mesh-r2', 'msre-columns-and-time-bins/time-bins', {'triga': (60, 59), 'triga-fixed-source': (4, 3)}
    assert {k: scatter[k] for k in ('triga.k', 'msre.k', 'msre_second_salt.k', 'one_speed.k.mean', 'time.step.R2_from_R1', 'time.offset.R2',
                                    'time_bins.late.msre.production', 'scalars.effective_lifetime.triga_R1', 'kernels.triga.gain.1-10',
                                    'text.offset.runs', 'text.truncation.step.runs')} == {
        'triga.k': {'triga': (60, 59)}, 'msre.k': {'msre': (60, 59)}, 'msre_second_salt.k': {'msre-second-salt': (5, 4)},
        'one_speed.k.mean': {'one-speed/box': (10, 9)}, 'time.step.R2_from_R1': {series: (5, 4)},
        'time.offset.R2': {'triga': (60, 59), series: (5, 4)}, 'time_bins.late.msre.production': {bins: (2, 1)},
        'scalars.effective_lifetime.triga_R1': fixed, 'kernels.triga.gain.1-10': fixed,
        'text.offset.runs': {'triga-fixed-source': (4, 3)}, 'text.truncation.step.runs': {'triga': (12, 11)}}


def test_expected_values_give_the_printed_numbers(listed, expected, program):
    values = {x['id']: x['value'] for x in expected['values']}
    off = [e['id'] for e in listed['numbers'] if e['id'] in values and program.gives_printed(e, values[e['id']]) is False]
    assert off == []


def test_expected_kernels(expected):
    """Two meshes of each reactor, two detectors, and two modes, at 13 frequencies: real part, imaginary part, and the standard
    deviation for one run over the replicas and, for the TRIGA, over the fixed-source runs."""
    assert set(expected['kernels']) == {'triga_A', 'triga_R1', 'msre_C1', 'msre_C2'}
    for name, c in expected['kernels'].items():
        assert set(c) == {'omega', 'runs', 'births/nu', 'births/src', 'production/nu', 'production/src'}
        assert c['runs'] == ({'msre': 60} if name.startswith('msre') else {'triga': 60, 'triga-fixed-source': 4})
        assert c['omega'] == pytest.approx([10 ** (-2 + i / 2) for i in range(13)], rel=1e-12)
        for pair in set(c) - {'omega', 'runs'}:
            assert len(c[pair]) == 13 and all(len(x) == 2 + len(c['runs']) and all(map(math.isfinite, x)) for x in c[pair]), (name, pair)
            assert all(0 < u < 0.1 * math.hypot(*x[:2]) for x in c[pair] for u in x[2:]), (name, pair)


def test_expected_values_are_small(expected):
    text = EXPECTED.read_text(encoding='utf-8')
    assert len(text) < 200_000 and set(expected) == {
        'format', 'text', 'numbers_sha256', 'n', 'histories', 'values', 'kernels', 'few_histories'}
    assert not re.search(r'(?<![A-Za-z])/(home|opt|tmp|usr)/|@', text)
