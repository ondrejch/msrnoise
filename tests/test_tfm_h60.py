"""TASK-20261127-01 P1: the budget of record ``h-1e5-60`` of ``tools/tfm_c.py eigen-replica
generate``: h-1e5 extended to 60 runs of record.

Every expected value comes from the card (P1 items 1-4, criteria C1-C7, facts F1, F4), from
the outputs of the base commit ``9b38df39`` (pinned here as literals, never read from the base
at test time) or from P3's generated inputs of TASK-20261121-03
(``00runs/TASK-20261121-03/P3/triga/gen/t_s01``, ``t_s20``; the pins below are their sha256,
and the records test re-reads them when present):

* C1: ``h-1e5-60`` with ``p3`` or ``p3bt`` admits exactly seeds 21..60, the values of h-1e5
  (100000 x 150, 50 inactive); seeds 1, 20, 61 and 1001 exit 2 and write nothing.
* C2: every other (budget, tally set) seed rule equals 9b38df39's (table ``BASE_RULES``);
  seed 21 at h-1e5 still exits 2 with F1's text; the budget order of 9b38df39 is kept and
  ``h-1e5-60`` comes last.
* C3: build necluster or tacc, inheritance on, p3bt with source points: production true;
  inheritance off, p3, or no source points: false.
* C4: seed 21's geometry, materials and tallies are F4's; its settings equal seed 1's except
  the ``<seed>`` line.
* C5: seed 20 at h-1e5 writes F4's XML; its record key set is 9b38df39's; its spec equals
  9b38df39's (and P3's) up to run-dependent keys (``generated``, paths, tool sha256s).
* C6: ``extended_set`` = {task, extends h-1e5, seeds [21, 60]} only in h-1e5-60 records,
  which carry their own production rule.
* C7: ``ms`` or ``ms-r3blind`` at h-1e5-60 exits 2 and writes nothing.

Tiers: (1) pure (seed rule, refusals before any generation, the CLI); (2) generate on the
tracked TRIGA deck, which needs the venv's ``openmc`` (``pytest.importorskip`` in the test
body; no transport; about 1 s a run directory); (3) one records test on P3's generated
inputs under ``00runs/`` (this checkout or the main checkout of a linked one; skipped when
absent). Every git spawn runs without any ``GIT_*`` variable; nothing probes a path or runs
git at import.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_h60', ROOT / 'tools' / 'tfm_c.py')   # puts ROOT/tools on sys.path
B3 = importlib.import_module('tfm_b_p3')
B = TC.B


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key, raising=False)


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ card and base literals
TASK = 'TASK-20261127-01'
H60 = 'h-1e5-60'
DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
TALLY_SETS = ('p3', 'p3bt', 'ms', 'ms-r3blind')
H1E5 = {'particles': 100000, 'batches': 150, 'inactive': 50}      # card A1.2, P1 item 1
H60_SEEDS = tuple(range(21, 61))                                    # card P1 item 2, C1
EXTENDED_SET = {'task': TASK, 'extends': 'h-1e5', 'seeds': [21, 60]}   # card P1 item 4
# 9b38df39: list(H_BUDGETS) (the --budget choices) and H_RECORD_BUDGETS
BASE_BUDGET_ORDER = ['default', 'h-1e5', 'h-5e4', 'h-2.5e4', 'h-pilot-1e5', 'h-pilot-2.5e4']
BASE_VALUES = {'default': (10000, 150, 50), 'h-1e5': (100000, 150, 50),
               'h-5e4': (50000, 150, 50), 'h-2.5e4': (25000, 150, 50),
               'h-pilot-1e5': (100000, 55, 50), 'h-pilot-2.5e4': (25000, 55, 50)}
BASE_RECORD_BUDGETS = ('h-1e5', 'h-5e4', 'h-2.5e4')
_P1A = 'P1a: seeds 1-20, tally sets p3 and p3bt (the mesh series needs an h budget)'
_PILOT = 'pilot budget (card P2, P1t4): seeds 1001-1999, not of record'


def _runs(n_act, n):
    return f'card A1.2/P3: n_runs = 2e8 / {n_act} = {n}, seeds 1..{n}'


def _ms(n_act, n):
    return f'card P3m: n_ms = 5e7 / {n_act} = {n}, seeds 201..{200 + n}'


# 9b38df39's replica_seed_rule for every (budget, tally set): (first, last) of the
# contiguous admitted seeds (None: none), active histories, rule text
BASE_RULES = {
    ('default', 'p3'): ((1, 20), 1000000, _P1A), ('default', 'p3bt'): ((1, 20), 1000000, _P1A),
    ('default', 'ms'): (None, 1000000, _P1A), ('default', 'ms-r3blind'): (None, 1000000, _P1A),
    ('h-1e5', 'p3'): ((1, 20), 10000000, _runs(10000000, 20)),
    ('h-1e5', 'p3bt'): ((1, 20), 10000000, _runs(10000000, 20)),
    ('h-1e5', 'ms'): ((201, 205), 10000000, _ms(10000000, 5)),
    ('h-1e5', 'ms-r3blind'): ((201, 205), 10000000, _ms(10000000, 5)),
    ('h-5e4', 'p3'): ((1, 40), 5000000, _runs(5000000, 40)),
    ('h-5e4', 'p3bt'): ((1, 40), 5000000, _runs(5000000, 40)),
    ('h-5e4', 'ms'): ((201, 210), 5000000, _ms(5000000, 10)),
    ('h-5e4', 'ms-r3blind'): ((201, 210), 5000000, _ms(5000000, 10)),
    ('h-2.5e4', 'p3'): ((1, 80), 2500000, _runs(2500000, 80)),
    ('h-2.5e4', 'p3bt'): ((1, 80), 2500000, _runs(2500000, 80)),
    ('h-2.5e4', 'ms'): ((201, 220), 2500000, _ms(2500000, 20)),
    ('h-2.5e4', 'ms-r3blind'): ((201, 220), 2500000, _ms(2500000, 20)),
    **{(b, t): ((1001, 1999), n, _PILOT) for b, n in (('h-pilot-1e5', 500000),
                                                      ('h-pilot-2.5e4', 125000))
       for t in TALLY_SETS}}
# F1 (run by the planner at 9b38df39)
F1_TEXT = ('budget h-1e5 with tally set p3bt admits seeds [1, 20] (card A1.2/P3: n_runs = '
           '2e8 / 10000000 = 20, seeds 1..20)')
# 9b38df39's production rule of an h budget record
BASE_H_PRODUCTION_RULE = ('build in H_RECORD_BUILDS, birth inheritance on, budget of record '
                          '(h-1e5, h-5e4, h-2.5e4), and tally set p3bt with source points '
                          '(card P3) or ms / ms-r3blind (card P3m)')
# 9b38df39's record keys of seed 20 at h-1e5, p3bt, source points, build necluster (equal to
# P3's t_s20/tfm_c_replica_generate.json)
BASE_RECORD_KEYS = frozenset({
    'birth_inheritance', 'budget', 'budget_name', 'build_name', 'code_snapshot', 'deck_dir',
    'expected_build', 'final_inputs_sha256', 'generated', 'generated_inputs_sha256',
    'inputs_checks', 'kind', 'label', 'opt_in', 'phase', 'phase_p1d', 'production_rule',
    'production_settings', 'reference_run', 'run_conditions', 'seed', 'seed_rule',
    'source_points', 'spec', 'tally_memory', 'tally_set', 'task', 'tool'})
# F4: P3's gen/t_s20 (seed 20, h-1e5, p3bt, source points, inheritance on)
F4_S20 = {'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
          'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
          'settings.xml': '2b9ce9c88b7c532f3c337f5314829c5aab7249b2ce2f691a1edada19fa17b6e8',
          'tallies.xml': 'f6fb770d2d4ae5e292a9ddada2ab7f0c39765b40ceaf5bc5afd5999a13bead39'}
P3_S01_SETTINGS = '408c0d7c66be32cc5b3e55aa044f15cbb851d68a5c253e457ba02ba58f7130a8'  # t_s01
# canonical sha256 (sort_keys, compact separators) of the specs of seed 20 at h-1e5 without
# the run-dependent keys RUN_KEYS at any depth: 9b38df39's, equal to P3's t_s20
SPEC_S20 = {B.SPEC: 'a9c751fb107a0b3fc4d3f67da7340bf7a471d14ed508fd8b6ce6962229e3bcdd',
            'tfm_b_spec.generate.json':
                'd7430441a5fdce35700ff3b765782e0878fd7c59687e9bc95c1b3abdc0d250ad'}
RUN_KEYS = ('generated', 'deck_dir', 'path', 'sha256_at_import', 'tool_sha256')
REPROV_INPUTS = {   # reprov/eig_seed1/run_info.json inputs_sha256 (TASK-20261121-03 T-1, F7)
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'settings.xml': 'e2c3f1721ab62639e56ae51eefc2df8266fa48add5f183fbf0ea15cac5f28cb1',
    'tallies.xml': '274067e776a276144bde2dcc38deed6b49640b027de74df2fe155b0b17b3a02a'}


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in RUN_KEYS}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _spec_sha(p) -> str:
    return hashlib.sha256(json.dumps(_strip(read_json(p)), sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def _cli(tmp_path, seed, budget, tally_set, out, *extra):
    return TC.main(['eigen-replica', 'generate', '--deck-dir', str(DECK), '--seed', str(seed),
                    '--reference-run-dir', str(tmp_path / 'no-ref'), '--birth-inheritance', 'on',
                    '--build', 'necluster', '--tally-set', tally_set, '--budget', budget,
                    '--out-dir', str(out), *extra])


# ===================================================================== tier 1 =====
def test_h60_values_are_h1e5s_and_the_order_is_kept():
    assert TC.H_BUDGETS[H60] == H1E5 == TC.H_BUDGETS['h-1e5']
    assert list(TC.H_BUDGETS) == BASE_BUDGET_ORDER + [H60]
    got = {k: (v['particles'], v['batches'], v['inactive']) for k, v in TC.H_BUDGETS.items()
           if k != H60}
    assert got == BASE_VALUES
    # beside the budgets of record, not inside them (card P1 item 1, F1: the ms branch)
    assert TC.H_RECORD_BUDGETS == BASE_RECORD_BUDGETS and H60 not in TC.H_RECORD_BUDGETS


def test_budget_choices_of_the_cli(capsys, monkeypatch):
    monkeypatch.setenv('COLUMNS', '250')
    with pytest.raises(SystemExit) as e:
        TC.main(['eigen-replica', 'generate', '--help'])
    assert e.value.code == 0
    out = capsys.readouterr().out
    m = re.findall(r'--budget \{([^}]*)\}', out)
    assert m and all(x.split(',') == BASE_BUDGET_ORDER + [H60] for x in m)


@pytest.mark.parametrize('tally_set', ['p3', 'p3bt'])
def test_h60_seed_rule_admits_21_to_60(tally_set):
    r = TC.replica_seed_rule(H60, tally_set)
    assert tuple(r['admits']) == H60_SEEDS
    assert r['seeds'] == [21, 60] and r['n_seeds'] == 40
    assert r['budget'] == H60 and r['values'] == H1E5
    assert r['active_histories'] == 100000 * (150 - 50)
    assert TASK in r['rule'] and 'h-1e5' in r['rule']
    assert not {1, 20, 61, 1001} & set(r['admits'])


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_h60_seed_rule_admits_no_mesh_series(tally_set):
    r = TC.replica_seed_rule(H60, tally_set)
    assert tuple(r['admits']) == () and r['seeds'] is None and r['n_seeds'] == 0
    assert r['budget'] == H60 and r['values'] == H1E5


@pytest.mark.parametrize('budget,tally_set', sorted(BASE_RULES))
def test_every_other_seed_rule_is_the_base_commits(budget, tally_set):
    span, n_act, rule = BASE_RULES[(budget, tally_set)]
    want = () if span is None else tuple(range(span[0], span[1] + 1))
    p, b, i = BASE_VALUES[budget]
    r = TC.replica_seed_rule(budget, tally_set)
    assert tuple(r['admits']) == want
    assert {k: v for k, v in r.items() if k != 'admits'} == {
        'budget': budget, 'values': {'particles': p, 'batches': b, 'inactive': i},
        'active_histories': n_act, 'seeds': None if span is None else list(span),
        'n_seeds': len(want), 'rule': rule}


@pytest.mark.parametrize('seed', [1, 20, 61, 1001, 0, 21.0, True])
@pytest.mark.parametrize('tally_set', ['p3', 'p3bt'])
def test_h60_generate_refuses_seeds_outside_21_60(tmp_path, seed, tally_set):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match=re.escape(
            f'budget {H60} with tally set {tally_set} admits seeds [21, 60]')):
        TC.eigen_replica_generate(tmp_path / 'no-deck', seed, tmp_path / 'no-ref', 'on', out,
                                  build_name='necluster', tally_set=tally_set, budget=H60)
    assert not out.exists()


@pytest.mark.parametrize('seed', [1, 20, 61, 1001])
def test_h60_cli_refuses_seeds_outside_21_60_exit_2(tmp_path, capsys, seed):
    out = tmp_path / 'o'
    assert _cli(tmp_path, seed, H60, 'p3bt', out, '--source-points') == 2
    assert f'budget {H60} with tally set p3bt admits seeds [21, 60]' in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize('seed', [21, 60, 201, 205])
@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_h60_mesh_series_exits_2_and_writes_nothing(tmp_path, capsys, seed, tally_set):
    out = tmp_path / 'o'
    assert _cli(tmp_path, seed, H60, tally_set, out) == 2
    err = capsys.readouterr().err
    assert f'budget {H60} with tally set {tally_set} admits no seed' in err, err
    assert 'None' not in err, err
    assert not out.exists()


@pytest.mark.parametrize('tally_set', ['p3', 'p3bt'])
def test_seed_21_at_h1e5_still_exits_2_with_f1s_text(tmp_path, capsys, tally_set):
    out = tmp_path / 'o'
    assert _cli(tmp_path, 21, 'h-1e5', tally_set, out, '--source-points') == 2
    err = capsys.readouterr().err
    assert F1_TEXT.replace('p3bt', tally_set) in err
    assert not out.exists()


@pytest.mark.parametrize('budget,tally_set,seed', [
    (H60, 'p3bt', 21), (H60, 'p3bt', 60), (H60, 'p3', 40), ('h-1e5', 'p3bt', 20),
    ('h-1e5', 'p3bt', 1)])
def test_admitted_seeds_pass_the_seed_rule(tmp_path, budget, tally_set, seed):
    """An admitted seed passes the seed rule: the call fails later (no reference run)."""
    with pytest.raises(Exception) as e:
        TC.eigen_replica_generate(DECK, seed, tmp_path / 'no-ref', 'on', tmp_path / 'out',
                                  build_name='necluster', tally_set=tally_set, budget=budget)
    assert 'admits seeds' not in str(e.value) and 'replica seeds are' not in str(e.value)
    assert '--budget' not in str(e.value)


# ===================================================================== tier 2 =====
# openmc of the venv (tfm_b_p3.generate builds the tallies); no transport
def _reference_run(tmp: Path) -> Path:
    d = tmp / 'reference_seed1'
    d.mkdir(parents=True)
    (d / B.RUN_INFO).write_text(json.dumps({'inputs_sha256': dict(REPROV_INPUTS)}))
    return d


def _gen(tmp: Path, seed, budget, tally_set='p3bt', sp=True, bi='on', build='necluster'):
    pytest.importorskip('openmc')
    out = tmp / f'{build}_{budget}_{tally_set}_{seed}_{bi}_{int(sp)}'
    TC.eigen_replica_generate(DECK, seed, _reference_run(tmp / f'ref_{out.name}'), bi, out,
                              build_name=build, tally_set=tally_set, source_points=sp,
                              budget=budget)
    return out, read_json(out / TC.REPLICA_GEN)


def test_seed20_at_h1e5_is_unchanged(tmp_path):
    out, rec = _gen(tmp_path, 20, 'h-1e5')
    assert {n: sha_file(out / n) for n in F4_S20} == F4_S20                # C5, F4
    assert frozenset(rec) == BASE_RECORD_KEYS and 'extended_set' not in rec
    assert rec['production_settings'] is True
    assert rec['production_rule'] == BASE_H_PRODUCTION_RULE
    span, n_act, rule = BASE_RULES[('h-1e5', 'p3bt')]
    assert rec['seed_rule'] == {'budget': 'h-1e5', 'values': H1E5, 'active_histories': n_act,
                                'seeds': list(span), 'n_seeds': 20, 'rule': rule}
    for name, want in SPEC_S20.items():
        assert _spec_sha(out / name) == want, name


def test_seed21_at_h60_is_seed1_but_for_the_seed_line(tmp_path):
    out, rec = _gen(tmp_path, 21, H60)
    for n in ('geometry.xml', 'materials.xml', 'tallies.xml'):                 # C4
        assert sha_file(out / n) == F4_S20[n], n
    s21 = (out / 'settings.xml').read_text()
    assert s21.count('<seed>21</seed>') == 1
    assert hashlib.sha256(s21.replace('<seed>21</seed>', '<seed>1</seed>').encode()
                          ).hexdigest() == P3_S01_SETTINGS
    one, _ = _gen(tmp_path, 1, 'h-1e5')
    s1 = (one / 'settings.xml').read_text()
    assert sha_file(one / 'settings.xml') == P3_S01_SETTINGS
    diff = [d for d in difflib.unified_diff(s1.splitlines(), s21.splitlines(), lineterm='', n=0)
            if not d.startswith(('---', '+++', '@@'))]
    assert diff == ['-  <seed>1</seed>', '+  <seed>21</seed>']
    for n in ('geometry.xml', 'materials.xml', 'tallies.xml'):
        assert (one / n).read_bytes() == (out / n).read_bytes(), n
    # the record (C3, C6)
    assert rec['production_settings'] is True and rec['budget_name'] == H60
    assert rec['extended_set'] == EXTENDED_SET
    assert frozenset(rec) == BASE_RECORD_KEYS | {'extended_set'}
    assert rec['seed_rule'] == {k: v for k, v in TC.replica_seed_rule(H60, 'p3bt').items()
                                if k != 'admits'}
    assert rec['seed_rule']['seeds'] == [21, 60] and rec['seed_rule']['n_seeds'] == 40
    pr = rec['production_rule']
    assert pr != BASE_H_PRODUCTION_RULE and H60 in pr and TASK in pr and 'ms' not in pr
    assert all(c['pass'] for c in rec['inputs_checks'].values())
    assert rec['inputs_checks']['settings.xml']['budget_lines']['values'] == H1E5


def test_h60_cli_generates_seed_60(tmp_path):
    pytest.importorskip('openmc')
    out = tmp_path / 'o'
    ref = _reference_run(tmp_path / 'r')
    assert TC.main(['eigen-replica', 'generate', '--deck-dir', str(DECK), '--seed', '60',
                    '--reference-run-dir', str(ref), '--birth-inheritance', 'on', '--build',
                    'necluster', '--tally-set', 'p3bt', '--source-points', '--budget', H60,
                    '--out-dir', str(out)]) == 0
    rec = read_json(out / TC.REPLICA_GEN)
    assert rec['seed'] == 60 and rec['production_settings'] is True
    assert rec['extended_set'] == EXTENDED_SET


@pytest.mark.parametrize('build,bi,tally_set,sp,prod', [
    ('tacc', 'on', 'p3bt', True, True), ('necluster', 'off', 'p3bt', True, False),
    ('tacc', 'off', 'p3bt', True, False), ('necluster', 'on', 'p3bt', False, False),
    ('necluster', 'on', 'p3', True, False)])
def test_h60_production_conditions(tmp_path, build, bi, tally_set, sp, prod):
    out, rec = _gen(tmp_path, 33, H60, tally_set=tally_set, sp=sp, bi=bi, build=build)
    assert rec['production_settings'] is prod and rec['build_name'] == build
    assert rec['extended_set'] == EXTENDED_SET                                # C6: always
    assert frozenset(rec) - {'phase_p1t3'} == BASE_RECORD_KEYS | {'extended_set'}


def test_h60_production_needs_a_record_build(tmp_path, monkeypatch):
    monkeypatch.setattr(TC, 'H_RECORD_BUILDS', ('tacc',))      # necluster not of record
    _, rec = _gen(tmp_path, 21, H60)
    assert rec['production_settings'] is False


@pytest.mark.parametrize('budget,seed,tally_set,sp', [
    ('h-5e4', 40, 'p3', True), ('h-2.5e4', 21, 'p3bt', True),
    ('h-pilot-1e5', 1001, 'p3bt', True), ('default', 7, 'p3bt', True),
    ('h-1e5', 201, 'ms', False)])
def test_extended_set_only_in_h60_records(tmp_path, budget, seed, tally_set, sp):
    _, rec = _gen(tmp_path, seed, budget, tally_set=tally_set, sp=sp)
    assert 'extended_set' not in rec
    if budget != 'default':
        assert rec['production_rule'] == BASE_H_PRODUCTION_RULE


# ===================================================================== tier 3 =====
def _p3_gen_dir():
    """P3's generated inputs of TASK-20261121-03 in this checkout or the main checkout of a
    linked one; None when absent (git without any GIT_* variable)."""
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        g = c / '00runs' / 'TASK-20261121-03' / 'P3' / 'triga' / 'gen'
        if all(readable_file(g / d / n) for d in ('t_s01', 't_s20') for n in F4_S20):
            return g
    return None


def test_pins_are_p3s_generated_inputs():
    g = _p3_gen_dir()
    if g is None:
        pytest.skip('00runs/TASK-20261121-03/P3/triga/gen (t_s01, t_s20) not present')
    assert {n: sha_file(g / 't_s20' / n) for n in F4_S20} == F4_S20
    assert sha_file(g / 't_s01' / 'settings.xml') == P3_S01_SETTINGS
    for name, want in SPEC_S20.items():
        if readable_file(g / 't_s20' / name):
            assert _spec_sha(g / 't_s20' / name) == want, name
    rec = g / 't_s20' / TC.REPLICA_GEN
    if readable_file(rec):
        r = read_json(rec)
        assert frozenset(r) == BASE_RECORD_KEYS
        assert r['production_rule'] == BASE_H_PRODUCTION_RULE
