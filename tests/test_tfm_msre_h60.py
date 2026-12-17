"""TASK-20261127-01 P4: the eigen budget ``production-h-60`` of
``tools/tfm_msre.py`` (MSRE deck c3, seeds 21-60 of record) and the
60-replica rule of ``eigen analyze``.

References are the test author's own:

- the card (P4, criteria C1-M..C6-M): production-h-60 = production-h's
  budget (1e5 x 150, 50 inactive), seeds of record 21..60, deck c3 only,
  the necluster build and site only, of record with ``--tallies full-bt``;
  its spec's ``h_budget`` carries ``extended_set`` = {task, extends:
  production-h, seeds: [21, 60]}; ``eigen analyze`` of production-h seeds
  1-20 plus production-h-60 seeds 21-60, each of record, with the N-M1
  pair (full-bt, full) and XB1 evaluated is of record (before the c3
  rule); every other combination is not;
- the base tool ``9b38df39`` (the feature's parent), run by the test
  author from ``git archive`` on this venv: the C3-M grid below (exit
  code, of_record, seeds_of_record per cell) and the spec key set of a
  production-h spec on deck c3 (this module's harness, stub tallies);
- P3-M's generated run directories (``00runs/TASK-20261121-03/P3-M/gen/``,
  the MSRE paper-H runs of record): the sha256 of seed 20's four run
  inputs, read by the test author from the record.

What is checked:

1. The tables: the -60 budget is production's values in its own dict,
   seeds 21..60, built and of record on necluster only, a c3 budget; the
   other tables keep their entries.
2. eigen generate (C1-M, C2-M, C5-M): seeds 21..60 of record at full-bt;
   1, 20, 61, 901 written not of record; full, an override, not of record;
   deck c2, a salt variant's path (c2 branch) and the p7b2 build refused
   with no run directory; the c3 I5 readings read as production-h's; the
   spec's h_budget with extended_set on -60 only; the spec key set.
3. C3-M: the grid {pilot, production, neutrality, production-h} x seeds
   {1, 5, 20, 21, 60} x {full, full-bt} x {c2, c3} gives 9b38df39's exit
   code, of_record and seeds_of_record.
4. C4-M: seed 21's geometry, materials (and, with openmc, tallies) equal
   production-h seed 20's; settings differ only at ``<seed>``; with openmc
   production-h seed 20's four inputs are P3-M's seed 20 (pinned sha256,
   and the record files when present).
5. eigen run: the -60 budget runs at --site necluster and is refused at
   tnas before anything runs (on a c2-labelled spec too, where the c3 site
   rule does not apply).
6. eigen analyze (C6-M): the mixed 60 of record; 21-60 alone, 1-20 plus
   21-59, 1-20 plus 22-61, the 60 plus a production replica, a
   production-h seed 21, a -60 seed 20, a replica not of record, the legacy
   or reversed pair, a pair not of record, no XB1 are not; a duplicated
   seed is refused (exit 2, no gate record).
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

import test_tfm_msre_p2 as P2T
import test_tfm_msre_p3a as P3AT
import test_tfm_msre_p12a as P12AT
from path_probe import readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
C3_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json = P2T.write_json
fake = P3AT.fake                                           # the fake identity fixture
_scrubs_on_a_fake_account = P3AT._scrubs_on_a_fake_account  # its autouse guard (REV-f76e7c5-01)


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records): no inherited GIT_*
    variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ------------------------------------------------------------------ card values

H, H60, BT = 'production-h', 'production-h-60', 'full-bt'
H_VALUES = {'particles': 100000, 'batches': 150, 'inactive': 50}
H_SEEDS = list(range(1, 21))
H60_SEEDS = list(range(21, 61))
H60_CARD = 'TASK-20261127-01 P4'
H_CARD = 'TASK-20261121-03 P1b'
EXTENDED = {'task': 'TASK-20261127-01', 'extends': H, 'seeds': [21, 60]}
OLD_BUDGETS = {'pilot': {'particles': 100000, 'batches': 30, 'inactive': 10},
               'production': {'particles': 100000, 'batches': 150, 'inactive': 50},
               'neutrality': {'particles': 20000, 'batches': 20, 'inactive': 10},
               'salt-baseline': {'particles': 200000, 'batches': 250, 'inactive': 50}}

#: P3-M's gen/m_s20 (production-h seed 20 on deck c3, the run of record);
#: sha256 read by the test author from 00runs/TASK-20261121-03/P3-M/gen/m_s20
P3M_S20 = {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
           'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
           'settings.xml': 'a250e5837b2d783e252e4cccaab640a2faa1e272f6d0c13948c3f501b170adf3',
           'tallies.xml': '73999f04d6ea8a3a5904af04e2366bd1004c5beecfb5d6dfa7dae26d41dfea88'}
P3M_GEN_REL = Path('TASK-20261121-03') / 'P3-M' / 'gen'

#: 9b38df39's top-level spec keys of a production-h spec on deck c3 (this
#: module's harness, stub tallies; test author, git archive of 9b38df39)
BASE_C3_H_SPEC_KEYS = sorted([
    'artifact_schema_version', 'baseline_record', 'bt_moment_tallies', 'budget', 'budget_name',
    'budget_of_record', 'build_name', 'build_record', 'build_source',
    'cross_sections_expected_sha256', 'deck', 'deck_dir', 'deck_label', 'deck_of_record',
    'deck_sha256', 'deck_sha256_definition', 'delayed_families', 'expected_build',
    'filter_order', 'generated', 'h_budget', 'host', 'ifp', 'inputs_sha256', 'kind', 'label',
    'mesh_bin_order', 'meshes', 'normalization_basis', 'of_record', 'orientation', 'phase',
    'score_semantics', 'seeds_of_record', 'settings', 'settings_record', 'tallies',
    'tally_memory', 'tally_set', 'task', 'threads_expected', 'tool', 'units', 'volume_record'])
BASE_H_BUDGET_KEYS = sorted(['card', 'budget', 'equals_budget', 'seeds_of_record',
                             'tally_set_of_record', 'builds', 'sites'])


# ------------------------------------------------------------------ harness

def _world(tmp: Path, mp) -> dict:
    """Stubs for what generate reads from 00runs (test_tfm_msre_p2's harness,
    stub tallies unless openmc is wanted), the c2 P1 baseline record (pin
    patched) and the c3 I5 readings (pin patched)."""
    tmp.mkdir(parents=True, exist_ok=True)
    bl = P2T._generate_harness(mp, tmp, stub_tallies=True, baseline_inactive=50)
    r5 = P12AT._i5_readings(tmp, mp)
    return {'baseline': bl, 'i5': r5}


def _gen(tmp: Path, w: dict, name: str, *, deck='c3', budget=H60, seed=21, tallies=BT,
         build='necluster', extra=()):
    """eigen generate into tmp/name: deck c3 with the I5 readings, deck c2
    with the P1 baseline record for production and production-h. Returns
    (rc, run dir, spec or None)."""
    out = tmp / name
    args = ['eigen', 'generate', '--deck', str(C3_DECK if deck == 'c3' else C2_DECK),
            '--out-dir', str(out), '--budget', budget, '--seed', str(seed), '--tallies', tallies,
            '--build', build]
    if build != 'necluster':
        args += ['--build-record', str(tmp / 'br.json')]
    if deck == 'c3':
        args += ['--i5-readings', str(w['i5'])]
    elif budget in ('production', H, H60):
        args += ['--baseline-record', str(w['baseline'])]
    rc = TM.main([*args, *extra])
    p = out / TM.EIGEN_SPEC_JSON
    return rc, out, (json.loads(p.read_text()) if p.is_file() else None)


# ================================================================ 1. the tables

def test_h60_tables():
    """The -60 budget: production's values in its own dict (a copy of
    neither production's nor production-h's), seeds 21..60 (not 20, not
    61), of record on necluster, one of deck c3's budgets; production-h's
    seeds stay 1..20."""
    assert TM.EIGEN_BUDGETS_H[H60] == H_VALUES == TM.ALL_EIGEN_BUDGETS[H60]
    assert TM.EIGEN_BUDGETS_H[H60] is not TM.EIGEN_BUDGETS['production']
    assert TM.EIGEN_BUDGETS_H[H60] is not TM.EIGEN_BUDGETS_H[H]
    assert list(TM.H60_SEEDS) == H60_SEEDS and list(TM.H_SEEDS) == H_SEEDS
    assert TM.OF_RECORD_BUILD_ALL[H60] == 'necluster'
    assert tuple(TM.C3_EIGEN_BUDGETS) == ('production', 'neutrality', H, H60)
    assert TM.EIGEN_BUDGETS == OLD_BUDGETS and H60 not in TM.OF_RECORD_BUILD
    assert 'production-h seeds 1-20 plus production-h-60 seeds 21-60' in TM.C3_OF_RECORD_RULE


def test_cli_budget_choice(tmp_path):
    """eigen generate --budget offers production-h-60 after the old names
    (argparse accepts it; deck c2 then refuses it, exit 2)."""
    import argparse
    box = {}
    orig = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        box['p'] = self
        raise SystemExit(0)
    argparse.ArgumentParser.parse_args = stop
    try:
        with pytest.raises(SystemExit):
            TM.main(['--help'])
    finally:
        argparse.ArgumentParser.parse_args = orig
    gen = _sub(_sub(box['p'], 'eigen'), 'generate')
    ch = {a.dest: tuple(a.choices) for a in gen._actions if a.dest == 'budget'}
    assert ch['budget'] == (*OLD_BUDGETS, H, H60)
    out = tmp_path / 'never'
    rc = TM.main(['eigen', 'generate', '--deck', str(C2_DECK), '--budget', H60, '--seed', '21',
                  '--out-dir', str(out)])
    assert rc == 2 and not out.exists()


def _sub(parser, name):
    for a in parser._actions:
        if getattr(a, 'choices', None) and isinstance(a.choices, dict) and name in a.choices:
            return a.choices[name]
    raise AssertionError(f'no subcommand {name}')


# ================================================================ 2. eigen generate

OF_RECORD_SEEDS = {21: True, 22: True, 40: True, 59: True, 60: True,
                   1: False, 20: False, 61: False, 901: False}


@pytest.mark.parametrize('seed', list(OF_RECORD_SEEDS))
def test_generate_h60_of_record_per_seed(tmp_path, monkeypatch, capsys, seed):
    """C1-M: production-h-60, full-bt, deck c3, necluster: seeds 21..60 of
    record; 1, 20, 61 and 901 written (exit 0) not of record; the spec's
    budget, seeds of record and h_budget (with extended_set) are the card's,
    settings.xml carries the budget and the seed."""
    w = _world(tmp_path, monkeypatch)
    rc, out, s = _gen(tmp_path, w, 'run', seed=seed)
    assert rc == 0, capsys.readouterr().err
    assert s['of_record'] is OF_RECORD_SEEDS[seed]
    assert s['budget_name'] == H60 and s['budget'] == H_VALUES == s['budget_of_record']
    assert s['seeds_of_record'] == H60_SEEDS and s['build_name'] == 'necluster'
    assert s['tally_set'] == BT and s[TM.DECK_LABEL] == 'c3'
    assert s['h_budget'] == {'card': H60_CARD, 'budget': H60, 'equals_budget': 'production',
                             'seeds_of_record': H60_SEEDS, 'tally_set_of_record': BT,
                             'builds': ['necluster'], 'sites': ['necluster'],
                             'extended_set': EXTENDED}
    import xml.etree.ElementTree as ET
    root = ET.parse(out / 'settings.xml').getroot()
    assert {t: root.findtext(t) for t in ('particles', 'batches', 'inactive', 'seed')} == {
        'particles': '100000', 'batches': '150', 'inactive': '50', 'seed': str(seed)}


NOT_OF_RECORD = {   # case -> (tallies, extra args)
    'full': ('full', ()), 'ifp': ('ifp', ()),
    'particles 50000': (BT, ('--particles', '50000')),
    'batches 149': (BT, ('--batches', '149')),
    'inactive 51': (BT, ('--inactive', '51')),
}


@pytest.mark.parametrize('case', list(NOT_OF_RECORD))
def test_generate_h60_other_tallies_or_overrides_not_of_record(tmp_path, monkeypatch, capsys,
                                                              case):
    """C2-M: --tallies full (or ifp), or a budget override, at seed 21 is
    written but not of record; the budget of record stays the card's."""
    tallies, extra = NOT_OF_RECORD[case]
    w = _world(tmp_path, monkeypatch)
    rc, out, s = _gen(tmp_path, w, 'run', tallies=tallies, extra=extra)
    assert rc == 0, capsys.readouterr().err
    assert s['of_record'] is False and s['budget_of_record'] == H_VALUES


REFUSALS = {   # case -> (generate kwargs, substring of the message)
    'deck c2': (dict(deck='c2'), 'deck c3 only'),
    'deck c2 at seed 60': (dict(deck='c2', seed=60), 'deck c3 only'),
    'deck c2 with full': (dict(deck='c2', tallies='full'), 'deck c3 only'),
    'the p7b2 build on c3': (dict(build='p7b2'), "not 'p7b2'"),
    'deck c2 on p7b2': (dict(deck='c2', build='p7b2'), 'deck c3 only'),
}


@pytest.mark.parametrize('case', list(REFUSALS))
def test_generate_h60_refusals(tmp_path, monkeypatch, capsys, case):
    """C2-M: the -60 budget on deck c2 (any seed or tally set) or on the
    p7b2 build exits 2 with no run directory; deck c2's message names the
    budget."""
    kw, why = REFUSALS[case]
    w = _world(tmp_path, monkeypatch)
    capsys.readouterr()
    rc, out, s = _gen(tmp_path, w, 'run', **kw)
    err = capsys.readouterr().err
    assert rc == 2 and not out.exists() and s is None, err
    assert why in err, err
    if kw.get('deck') == 'c2':
        assert H60 in err


def test_generate_h60_on_c2_with_i5_readings_is_refused(tmp_path, monkeypatch, capsys):
    """C2-M: deck c2 with the -60 budget and c3's I5 readings is refused
    (exit 2, no run directory)."""
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / 'run'
    rc = TM.main(['eigen', 'generate', '--deck', str(C2_DECK), '--out-dir', str(out),
                  '--budget', H60, '--seed', '21', '--tallies', BT, '--build', 'necluster',
                  '--i5-readings', str(w['i5'])])
    assert rc == 2 and not out.exists(), capsys.readouterr().err


def test_rev_426def8_01_generate_h60_c2_with_a_deck_record_is_refused(tmp_path, monkeypatch, capsys):
    """C2-M: deck c2 with a salt variant's record and the -60 budget is
    refused (exit 2, no run directory) by the c2 refusal, whose message
    names the salt variant; the record is entered only through
    ``--deck-record``, so this is the c2 branch and not c3's."""
    deck_record = tmp_path / 'variant_record.json'
    deck_record.write_text('{}\n')
    monkeypatch.setattr(
        TM, 'load_deck_record',
        lambda rec, deck: {'deck': str(deck), 'deck_sha256': {}})
    out = tmp_path / 'run'
    rc = TM.main(['eigen', 'generate', '--deck', str(C2_DECK), '--deck-record',
                  str(deck_record), '--out-dir', str(out), '--budget', H60, '--seed', '21',
                  '--tallies', BT, '--build', 'necluster'])
    err = capsys.readouterr().err
    assert rc == 2 and not out.exists(), err
    assert 'deck c3 only' in err and 'salt variant' in err, err


def test_generate_h60_reads_the_c3_i5_as_production_h(tmp_path, monkeypatch, capsys):
    """c3 I5: the -60 spec's baseline record is production-h's (the c3 I5
    readings at the pin, I5 (iii) = 50 inactive batches); readings with 40
    inactive batches are refused (exit 2, no run directory) for both."""
    w = _world(tmp_path, monkeypatch)
    rc, _, s60 = _gen(tmp_path, w, 'h60')
    rc2, _, sh = _gen(tmp_path, w, 'h', budget=H, seed=20)
    assert rc == rc2 == 0, capsys.readouterr().err
    assert s60['baseline_record'] == sh['baseline_record']
    b = s60['baseline_record']
    assert b['deck'] == 'c3' and b['I5_iii_P3_inactive'] == 50
    assert b['sha256'] == TM.C3_I5_PINS['readings_sha256']
    bad = tmp_path / 'bad'
    bad.mkdir()
    w['i5'] = P12AT._i5_readings(bad, monkeypatch, inactive=40)
    for budget, seed in ((H60, 21), (H, 20)):
        capsys.readouterr()
        rc, out, _ = _gen(bad, w, f'run-{budget}', budget=budget, seed=seed)
        err = capsys.readouterr().err
        assert rc == 2 and not out.exists() and 'inactive batches' in err, (budget, err)


def test_generate_spec_keys_and_extended_set_on_h60_only(tmp_path, monkeypatch, capsys):
    """C5-M: a production-h spec on c3 has 9b38df39's key set and h_budget
    (no extended_set, card TASK-20261121-03 P1b, seeds 1..20); the -60 spec
    has the same key set, and its h_budget production-h's keys plus
    extended_set; no other budget's spec has an h_budget."""
    w = _world(tmp_path, monkeypatch)
    rc, _, sh = _gen(tmp_path, w, 'h', budget=H, seed=20)
    rc2, _, s60 = _gen(tmp_path, w, 'h60', seed=21)
    rc3, _, sp = _gen(tmp_path, w, 'prod', budget='production', seed=1, tallies='full')
    assert rc == rc2 == rc3 == 0, capsys.readouterr().err
    assert sorted(sh) == BASE_C3_H_SPEC_KEYS == sorted(s60)
    assert sorted(sh['h_budget']) == BASE_H_BUDGET_KEYS
    assert sh['h_budget'] == {'card': H_CARD, 'budget': H, 'equals_budget': 'production',
                              'seeds_of_record': H_SEEDS, 'tally_set_of_record': BT,
                              'builds': ['necluster'], 'sites': ['necluster']}
    assert sorted(s60['h_budget']) == sorted([*BASE_H_BUDGET_KEYS, 'extended_set'])
    assert s60['h_budget']['extended_set'] == EXTENDED
    assert sh['of_record'] is True and s60['of_record'] is True
    assert 'h_budget' not in sp


# ================================================================ 3. C3-M: the old budgets

#: 9b38df39's (exit code, of_record, seeds_of_record) per (deck, budget,
#: seed, tallies), this module's harness (necluster build, stub tallies),
#: run by the test author on a git archive of 9b38df39; None where exit 2
_PILOT, _P5, _N1, _HS = [901, 902], [1, 2, 3, 4, 5], [1], H_SEEDS
BASE_GRID = {   # 80 cells; c3 refuses the pilot (exit 2, no run directory)
    ('c2', 'pilot', 1, 'full'): (0, False, _PILOT),
    ('c2', 'production', 1, 'full'): (0, True, _P5),
    ('c2', 'neutrality', 1, 'full'): (0, True, _N1),
    ('c2', 'production-h', 1, 'full'): (0, False, _HS),
    ('c2', 'pilot', 1, 'full-bt'): (0, False, _PILOT),
    ('c2', 'production', 1, 'full-bt'): (0, False, _P5),
    ('c2', 'neutrality', 1, 'full-bt'): (0, True, _N1),
    ('c2', 'production-h', 1, 'full-bt'): (0, True, _HS),
    ('c2', 'pilot', 5, 'full'): (0, False, _PILOT),
    ('c2', 'production', 5, 'full'): (0, True, _P5),
    ('c2', 'neutrality', 5, 'full'): (0, False, _N1),
    ('c2', 'production-h', 5, 'full'): (0, False, _HS),
    ('c2', 'pilot', 5, 'full-bt'): (0, False, _PILOT),
    ('c2', 'production', 5, 'full-bt'): (0, False, _P5),
    ('c2', 'neutrality', 5, 'full-bt'): (0, False, _N1),
    ('c2', 'production-h', 5, 'full-bt'): (0, True, _HS),
    ('c2', 'pilot', 20, 'full'): (0, False, _PILOT),
    ('c2', 'production', 20, 'full'): (0, False, _P5),
    ('c2', 'neutrality', 20, 'full'): (0, False, _N1),
    ('c2', 'production-h', 20, 'full'): (0, False, _HS),
    ('c2', 'pilot', 20, 'full-bt'): (0, False, _PILOT),
    ('c2', 'production', 20, 'full-bt'): (0, False, _P5),
    ('c2', 'neutrality', 20, 'full-bt'): (0, False, _N1),
    ('c2', 'production-h', 20, 'full-bt'): (0, True, _HS),
    ('c2', 'pilot', 21, 'full'): (0, False, _PILOT),
    ('c2', 'production', 21, 'full'): (0, False, _P5),
    ('c2', 'neutrality', 21, 'full'): (0, False, _N1),
    ('c2', 'production-h', 21, 'full'): (0, False, _HS),
    ('c2', 'pilot', 21, 'full-bt'): (0, False, _PILOT),
    ('c2', 'production', 21, 'full-bt'): (0, False, _P5),
    ('c2', 'neutrality', 21, 'full-bt'): (0, False, _N1),
    ('c2', 'production-h', 21, 'full-bt'): (0, False, _HS),
    ('c2', 'pilot', 60, 'full'): (0, False, _PILOT),
    ('c2', 'production', 60, 'full'): (0, False, _P5),
    ('c2', 'neutrality', 60, 'full'): (0, False, _N1),
    ('c2', 'production-h', 60, 'full'): (0, False, _HS),
    ('c2', 'pilot', 60, 'full-bt'): (0, False, _PILOT),
    ('c2', 'production', 60, 'full-bt'): (0, False, _P5),
    ('c2', 'neutrality', 60, 'full-bt'): (0, False, _N1),
    ('c2', 'production-h', 60, 'full-bt'): (0, False, _HS),
    ('c3', 'pilot', 1, 'full'): (2, None, None),
    ('c3', 'production', 1, 'full'): (0, True, _P5),
    ('c3', 'neutrality', 1, 'full'): (0, True, _N1),
    ('c3', 'production-h', 1, 'full'): (0, False, _HS),
    ('c3', 'pilot', 1, 'full-bt'): (2, None, None),
    ('c3', 'production', 1, 'full-bt'): (0, False, _P5),
    ('c3', 'neutrality', 1, 'full-bt'): (0, True, _N1),
    ('c3', 'production-h', 1, 'full-bt'): (0, True, _HS),
    ('c3', 'pilot', 5, 'full'): (2, None, None),
    ('c3', 'production', 5, 'full'): (0, True, _P5),
    ('c3', 'neutrality', 5, 'full'): (0, False, _N1),
    ('c3', 'production-h', 5, 'full'): (0, False, _HS),
    ('c3', 'pilot', 5, 'full-bt'): (2, None, None),
    ('c3', 'production', 5, 'full-bt'): (0, False, _P5),
    ('c3', 'neutrality', 5, 'full-bt'): (0, False, _N1),
    ('c3', 'production-h', 5, 'full-bt'): (0, True, _HS),
    ('c3', 'pilot', 20, 'full'): (2, None, None),
    ('c3', 'production', 20, 'full'): (0, False, _P5),
    ('c3', 'neutrality', 20, 'full'): (0, False, _N1),
    ('c3', 'production-h', 20, 'full'): (0, False, _HS),
    ('c3', 'pilot', 20, 'full-bt'): (2, None, None),
    ('c3', 'production', 20, 'full-bt'): (0, False, _P5),
    ('c3', 'neutrality', 20, 'full-bt'): (0, False, _N1),
    ('c3', 'production-h', 20, 'full-bt'): (0, True, _HS),
    ('c3', 'pilot', 21, 'full'): (2, None, None),
    ('c3', 'production', 21, 'full'): (0, False, _P5),
    ('c3', 'neutrality', 21, 'full'): (0, False, _N1),
    ('c3', 'production-h', 21, 'full'): (0, False, _HS),
    ('c3', 'pilot', 21, 'full-bt'): (2, None, None),
    ('c3', 'production', 21, 'full-bt'): (0, False, _P5),
    ('c3', 'neutrality', 21, 'full-bt'): (0, False, _N1),
    ('c3', 'production-h', 21, 'full-bt'): (0, False, _HS),
    ('c3', 'pilot', 60, 'full'): (2, None, None),
    ('c3', 'production', 60, 'full'): (0, False, _P5),
    ('c3', 'neutrality', 60, 'full'): (0, False, _N1),
    ('c3', 'production-h', 60, 'full'): (0, False, _HS),
    ('c3', 'pilot', 60, 'full-bt'): (2, None, None),
    ('c3', 'production', 60, 'full-bt'): (0, False, _P5),
    ('c3', 'neutrality', 60, 'full-bt'): (0, False, _N1),
    ('c3', 'production-h', 60, 'full-bt'): (0, False, _HS),
}


@pytest.mark.parametrize('deck', ['c2', 'c3'])
def test_old_budgets_grid_is_the_bases(tmp_path, monkeypatch, capsys, deck):
    """C3-M: {pilot, production, neutrality, production-h} x seeds {1, 5,
    20, 21, 60} x {full, full-bt} on each deck: exit code, of_record and
    seeds_of_record are 9b38df39's; an exit 2 leaves no run directory."""
    w = _world(tmp_path, monkeypatch)
    got, want = {}, {}
    for key, val in BASE_GRID.items():
        if key[0] != deck:
            continue
        _, budget, seed, t = key
        rc, out, s = _gen(tmp_path, w, f'{budget}-{seed}-{t}', deck=deck, budget=budget,
                          seed=seed, tallies=t)
        got[key] = (rc, None if s is None else s['of_record'],
                    None if s is None else s['seeds_of_record'])
        want[key] = val
        assert rc == 0 or not out.exists(), key
    capsys.readouterr()
    assert got == want


# ================================================================ 4. C4-M, C5-M: the run inputs

def _differ_only_at_seed(a: bytes, b: bytes, sa: int, sb: int) -> bool:
    return a.replace(f'<seed>{sa}</seed>'.encode(), b'@') == \
        b.replace(f'<seed>{sb}</seed>'.encode(), b'@') and a != b


@pytest.mark.parametrize('seed', [21, 60])
def test_h60_inputs_differ_from_production_h_seed_20_only_at_the_seed(tmp_path, monkeypatch,
                                                                     capsys, seed):
    """C4-M (default suite, stub tallies): the -60 run's geometry, materials
    and stub tallies equal production-h seed 20's; settings.xml differs only
    at <seed> (budget lines equal); geometry and materials are P3-M's."""
    w = _world(tmp_path, monkeypatch)
    rc, h20, _ = _gen(tmp_path, w, 'h20', budget=H, seed=20)
    rc2, h60, _ = _gen(tmp_path, w, 'h60', seed=seed)
    assert rc == rc2 == 0, capsys.readouterr().err
    for n in ('geometry.xml', 'materials.xml', 'tallies.xml'):
        assert (h60 / n).read_bytes() == (h20 / n).read_bytes(), n
    for n in ('geometry.xml', 'materials.xml'):
        assert P2T.sha256(h60 / n) == P3M_S20[n], n
    assert _differ_only_at_seed((h20 / 'settings.xml').read_bytes(),
                                (h60 / 'settings.xml').read_bytes(), 20, seed)


def _clean_world(tmp: Path, mp) -> dict:
    """As _world, but the real tallies (openmc)."""
    tmp.mkdir(parents=True, exist_ok=True)
    P2T._generate_harness(mp, tmp, stub_tallies=False)
    return {'i5': P12AT._i5_readings(tmp, mp)}


@lru_cache(maxsize=None)
def _main_checkout() -> Path | None:
    """The main checkout of a linked worktree (git common dir's parent), or
    None (called at test time only)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel',
                            '--git-common-dir'], capture_output=True, text=True, timeout=60,
                           env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    lines = p.stdout.split() if p.returncode == 0 else []
    if len(lines) != 2 or Path(lines[0]).resolve() != ROOT.resolve():
        return None
    common = Path(lines[1])
    return (common if common.is_absolute() else ROOT / common).resolve().parent


def _p3m_s20() -> Path | None:
    """P3-M's gen/m_s20 under this tree's 00runs or its main checkout's."""
    cands = [ROOT / '00runs']
    main = _main_checkout()
    if main is not None:
        cands.append(main / '00runs')
    for c in cands:
        d = c / P3M_GEN_REL / 'm_s20'
        if all(readable_file(d / n) for n in P3M_S20):
            return d
    return None


@pytest.mark.parametrize('seed', [21, 60])
def test_h60_xml_against_p3m_seed_20(tmp_path, monkeypatch, capsys, seed):
    """C4-M, C5-M (openmc's tally writer): production-h seed 20's four run
    inputs are P3-M's gen/m_s20 (pinned sha256; the record's files byte for
    byte when present); the -60 run's geometry, materials and tallies equal
    them, its settings differ only at <seed>."""
    pytest.importorskip('openmc')
    w = _clean_world(tmp_path, monkeypatch)
    args = ['--deck', str(C3_DECK), '--build', 'necluster', '--tallies', BT,
            '--i5-readings', str(w['i5'])]
    h20, h60 = tmp_path / 'h20', tmp_path / 'h60'
    assert TM.main(['eigen', 'generate', *args, '--budget', H, '--seed', '20',
                    '--out-dir', str(h20)]) == 0, capsys.readouterr().err
    assert TM.main(['eigen', 'generate', *args, '--budget', H60, '--seed', str(seed),
                    '--out-dir', str(h60)]) == 0, capsys.readouterr().err
    assert {n: P2T.sha256(h20 / n) for n in P3M_S20} == P3M_S20
    for n in ('geometry.xml', 'materials.xml', 'tallies.xml'):
        assert P2T.sha256(h60 / n) == P3M_S20[n], n
    assert _differ_only_at_seed((h20 / 'settings.xml').read_bytes(),
                                (h60 / 'settings.xml').read_bytes(), 20, seed)
    rec = _p3m_s20()
    if rec is None:
        pytest.skip('P3-M gen/m_s20 is not here (pinned sha256 checked)')
    for n in P3M_S20:
        assert (h20 / n).read_bytes() == (rec / n).read_bytes(), n
    assert _differ_only_at_seed((rec / 'settings.xml').read_bytes(),
                                (h60 / 'settings.xml').read_bytes(), 20, seed)


# ================================================================ 5. eigen run

def _h60_spec(**over):
    return dict({'budget_name': H60, 'budget': dict(H_VALUES), 'tally_set': BT,
                 'of_record': True}, **over)


def test_run_h60_at_necluster(tmp_path, monkeypatch, fake, capsys):
    """The -60 spec runs at --site necluster (stubbed OpenMC)."""
    r = P3AT.Run(tmp_path, monkeypatch, fake, spec_kw=_h60_spec())
    assert r.rc == 0 and r.calls['run'] == 1, capsys.readouterr().err
    assert r.rec['site'] == 'necluster'


@pytest.mark.parametrize('deck', ['c2 label', 'c3 label'])
def test_run_h60_at_tnas_is_refused(tmp_path, monkeypatch, fake, capsys, deck):
    """The -60 spec at --site tnas is refused (exit 2) before the preflight
    and before OpenMC runs; the message is the H site rule's, naming the
    budget, also where the c3 site rule would refuse it later."""
    if deck == 'c3 label':
        P12AT._c3_spec_dir(monkeypatch, H60)
    r = P3AT.Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None,
                 build='necluster', spec_kw=_h60_spec())
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.calls['tnas_preflight'] == 0, err
    assert r.rec is None
    assert f'the {H60} budget runs at the site(s)' in err and "'tnas'" in err, err
    assert H60_CARD in err, err


# ================================================================ 6. eigen analyze (C6-M)

@pytest.fixture(scope='module')
def pool(tmp_path_factory):
    """Synthetic necluster exports (test_tfm_msre_p3a's): production-h seeds
    1..21, production-h-60 seeds 20..61, one production-budget export (seed
    101, not one of that budget's seeds) and two not of record (production-h
    seed 1, -60 seed 60), plus a second -60 seed 60 (the duplicate)."""
    base = tmp_path_factory.mktemp('h60_pool')
    ex = {}
    for s in range(1, 22):
        ex[(H, s, True)] = P3AT.nec_export(base, seed=s, name=f'h_{s}', budget_name=H,
                                           of_record=True)
    for s in range(20, 62):
        ex[(H60, s, True)] = P3AT.nec_export(base, seed=s, name=f'h60_{s}', budget_name=H60,
                                             of_record=True)
    ex[(H, 1, False)] = P3AT.nec_export(base, seed=1, name='h_1_nr', budget_name=H,
                                        of_record=False)
    ex[(H60, 60, False)] = P3AT.nec_export(base, seed=60, name='h60_60_nr', budget_name=H60,
                                           of_record=False)
    ex['dup60'] = P3AT.nec_export(base, seed=60, name='h60_60_dup', budget_name=H60,
                                  of_record=True)
    ex['prod101'] = P3AT.nec_export(base, seed=101, name='prod_101', budget_name='production',
                                    of_record=True)
    return ex


def _sel(pool, h, h60, *, not_of_record=(), extra=()):
    out = [pool[(H, s, (H, s) not in not_of_record)] for s in h]
    out += [pool[(H60, s, (H60, s) not in not_of_record)] for s in h60]
    return out + [pool[e] for e in extra]


def _ks(n):
    """n replica k values about the card's I5 k (XB1 z well below 2)."""
    return tuple(P3AT.K5 + 1e-5 * (i - (n - 1) / 2) for i in range(n))


def _h_neut(tally_sets, of_record=True):
    """A stand-in neutrality gate (test_tfm_msre_p3a.Analyze's) naming its
    tally sets, of the necluster build."""
    nb = P3AT.NB

    def neut(a, b, replica_builds):
        rb = [{'name': 'necluster', 'executable_sha256': nb['executable_sha256'],
               'libopenmc_sha256': nb['libopenmc_sha256'],
               'commit_printed': nb['commit_hash_printed'], 'what': x} for x in 'ab']
        rb += [{'name': x['build_name'],
                **{k if k != 'commit_hash_printed' else 'commit_printed': v
                   for k, v in TM.C.binary_values(x['binary']).items()},
                'what': x['export']} for x in replica_builds]
        return {'pass': True, 'replica_builds': rb, 'same_host': True,
                'reference_statepoint_sha256': 'r' * 64, 'tally_sets': list(tally_sets),
                'relative_differences': {'k_combined': 0.0}, 'of_record': of_record,
                'runs': {lab: {'run_dir': lab, 'build_name': 'necluster', 'build': dict(nb)}
                         for lab in 'ab'}}
    return neut


_OPENED: dict = {}     # export root -> its opened artifact (read only by eigen analyze)


def _open_once(mp):
    """msrnoise.tfm.open_artifact run once per pool export (the validator's
    0.18 s per export; the tool's analyze code itself runs every time)."""
    from msrnoise import tfm
    orig = _OPENED.setdefault('__orig__', tfm.open_artifact)

    def opened(path, **kw):
        key = (str(Path(path).resolve()), tuple(sorted(kw.items())))
        if key not in _OPENED:
            _OPENED[key] = orig(path, **kw)
        return _OPENED[key]
    mp.setattr(tfm, 'open_artifact', opened)


def _analyze(tmp, mp, exports, *, pair=(BT, 'full'), pair_of_record=True, baseline='card'):
    _open_once(mp)
    mp.setattr(TM, 'neutrality_gate', _h_neut(pair, pair_of_record))
    return P3AT.Analyze(tmp, mp, seeds=[e.m()['budget']['seed'] for e in exports],
                        ks=_ks(len(exports)), neutrality=None, exports=exports,
                        baseline=baseline,
                        extra=['--neutrality', str(Path(tmp) / 'run_a'),
                               str(Path(tmp) / 'run_b')])


R1_20, R21_60 = range(1, 21), range(21, 61)
ANALYZE_CASES = {   # case -> (production-h seeds, -60 seeds, kwargs of _sel, of _analyze, want)
    '1-20 plus 21-60 (the 60)': (R1_20, R21_60, {}, {}, True),
    '21-60 alone (the 40)': ((), R21_60, {}, {}, False),
    '1-20 plus 21-59': (R1_20, range(21, 60), {}, {}, False),
    '1-20 plus -60 22-61': (R1_20, range(22, 62), {}, {}, False),
    'the 60 plus a production replica': (R1_20, R21_60, {'extra': ['prod101']}, {}, False),
    '1-20 plus 22-60': (R1_20, range(22, 61), {}, {}, False),
    'a production-h seed 21 (1-21 plus 22-60)': (range(1, 22), range(22, 61), {}, {}, False),
    'a -60 seed 20 (1-19 plus 20-60)': (range(1, 20), range(20, 61), {}, {}, False),
    '1-19 plus 21-60': (range(1, 20), R21_60, {}, {}, False),
    'a -60 replica not of record': (R1_20, R21_60, {'not_of_record': [(H60, 60)]}, {}, False),
    'a production-h replica not of record': (R1_20, R21_60, {'not_of_record': [(H, 1)]}, {},
                                             False),
    'legacy pair (full, ifp)': (R1_20, R21_60, {}, {'pair': ('full', 'ifp')}, False),
    'pair reversed (full, full-bt)': (R1_20, R21_60, {}, {'pair': ('full', BT)}, False),
    'pair not of record': (R1_20, R21_60, {}, {'pair_of_record': False}, False),
    'XB1 not evaluated (no baseline record)': (R1_20, R21_60, {}, {'baseline': None}, False),
    'production-h 1-20 alone (P1b, unchanged)': (R1_20, (), {}, {}, True),
}


@pytest.mark.parametrize('case', list(ANALYZE_CASES))
def test_analyze_h60_of_record(pool, tmp_path, monkeypatch, capsys, fake, case):
    """C6-M: of record (before the c3 rule) only for production-h seeds
    exactly 1-20 plus production-h-60 seeds exactly 21-60, each of record,
    with the N-M1 pair (full-bt, full) of record and XB1 evaluated; the
    40 alone (21-60 or the shifted 22-61), a short or shifted split, a
    replica not of record, a production replica, another pair or no XB1 are
    not; production-h 1-20 alone keeps P1b's rule."""
    h, h60, skw, akw, want = ANALYZE_CASES[case]
    exports = _sel(pool, h, h60, **skw)
    seeds = sorted([*h, *h60] + [pool[e].m()['budget']['seed'] for e in skw.get('extra', ())])
    a = _analyze(tmp_path, monkeypatch, exports, **akw)
    assert a.rc == 0, capsys.readouterr().err
    assert a.man['of_record'] is want and a.analysis['of_record'] is want
    assert a.gates['XB1_k_vs_I5']['evaluated'] is (akw.get('baseline', 'card') is not None)
    assert [r['seed'] for r in a.analysis['exports']] == seeds
    assert a.analysis['aggregates']['k_combined']['n'] == len(seeds)
    capsys.readouterr()


@pytest.mark.parametrize('case', ['-60 seed 60 twice', 'seed 20 under both budgets'])
def test_analyze_duplicate_seed_is_refused(pool, tmp_path, monkeypatch, capsys, fake, case):
    """C6-M: a duplicated seed in the mixed set (a second -60 seed 60, or
    seed 20 under production-h and -60) is refused: exit 2, no gate
    record."""
    if case == '-60 seed 60 twice':
        ex = _sel(pool, R1_20, R21_60, extra=['dup60'])
    else:
        ex = _sel(pool, R1_20, range(20, 61))
    a = _analyze(tmp_path, monkeypatch, ex)
    err = capsys.readouterr().err
    assert a.rc == 2 and a.man is None and not (tmp_path / 'gates').exists(), err
    assert 'not distinct' in err, err
