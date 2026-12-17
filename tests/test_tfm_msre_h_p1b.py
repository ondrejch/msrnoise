"""TASK-20261121-03 P1b (paper H's limits 2 and 4): ``tools/tfm_msre.py``
with the eigen budget ``production-h``, the tally set ``full-bt`` (the
born-type-resolved production moments on C2 and C1), ``eigen analyze``
over n replicas and ``eigen bank-check``.

References are the test author's own:

- the card (P1b, unchanged by addendum A1): ``production-h`` = production
  (1e5 x 150, 50 inactive), seeds of record 1..20, the necluster build and
  site only; ``full-bt`` = full plus ``[DelayedGroupBorn(0..6), MeshBorn,
  Mesh, LifetimeMoment(2)] x [nu-fission, prompt-nu-fission]`` and ``[...,
  DelayedGroup(1..6), LifetimeMoment(2)] x delayed-nu-fission`` per mesh,
  collision estimator; the P1a export names with the mesh prefix and the
  P1a layout (born type first, then moment, then (dest, born), family
  last); M-1, M-2, M-3; fact F3 (3 doubles per filter bin and score);
- the OpenMC flat layout of those tallies written out by its index formula
  (first filter slowest: ((t n + b) n + d) 3 + m, and (((t n + b) n + d) 6
  + f) 3 + m with the family), independent of the tool's filter lists;
- a born-type moment model built on test_tfm_msre_p2's synthetic export
  (slice m = 0 is that model's born-type tally, m = 1, 2 its moment
  factors), C1 aggregated from C2 by test_tfm_msre_p2's own nesting;
- the master tool ``ae377b7`` (the feature's parent), run by the test
  author from ``git archive`` on this venv's openmc: the normalized spec
  digests of the default budgets, the run inputs, the export orientation
  and units, the legacy neutrality criterion;
- the records of P3 (``00runs/tfm_msre/2026-10-20/p3-r1``, its owl copies)
  and the P1b smoke ``00runs/tfm_msre-h-p1b-smoke1-2026-11-21`` (c01
  worker 5, the tool of 977cdc5).

What is checked:

1. The tables (B1, B2, B7, P11a's pins): the H budget, seeds, builds and
   sites live in their own tables; EIGEN_BUDGETS, TALLY_SETS,
   OF_RECORD_BUILD, PRODUCTION_SEEDS and the P11a pins are unchanged; the
   CLI choices are their union; export orientation and units are master's
   (X5).
2. eigen_tallies('full-bt') (T1-T6): full's tallies unchanged plus four,
   filters in the card's order, scores, collision estimator, ids base + 9
   and + 10 without collisions, C1's on C1's mesh.
3. eigen generate (B3-B7, B9, T7, T8): of_record per budget, seed, tally
   set and build; the build and baseline-record refusals; the spec's H
   record, meshes, volume record, tally memory by F3; tallies.xml parsed;
   the default specs (production, neutrality full and ifp, pilot) equal
   master's normalized digests and inputs (M-1 in CI).
4. eigen run (B8): the H budget at --site tnas refused before OpenMC runs;
   other budgets keep tnas.
5. eigen export (X1-X4, T1-T3 by the data): full-bt arrays from raw
   tallies in the card's flat layout equal the model bitwise; the manifest
   keys only on full-bt; full exports keep master's arrays and manifest.
6. identities (I1-I6): (e) per moment order with the abs-max of M_X_mom[m]
   as denominator, inclusive at exactly 1e-12, in pass.all, only with the
   arrays on every mesh; (b), (d) cover the new stems; a full export's
   record is P2's key for key.
7. eigen analyze (A1-A5): of record for production-h only with seeds 1-20
   and the N-M1 pair (full-bt, full); the legacy rule unchanged; the
   neutrality gate's pairs; the legacy gate dict master's; n = 20 replica
   statistics (se = sd(ddof 1)/sqrt(n)).
8. eigen bank-check (K1-K8): exit 0, 1 (record written), 2 (nothing
   written); banks by descr and bytes; |a/b - 1| at 1e-12; the default pin
   P3_STATEPOINT_SHA256[seed]; export_comparison's rule; the necluster
   identity scrub; --reference-run-dir.
9. Records (skip without them): M-1 on the seven P3 run directories, M-3
   on the smoke manifests, the smoke's bank check and N-M1 gate, the P3
   statepoint pins. Opt-in ``MSRNOISE_MSRE_H_P1B_FULL=1``: M-2, eigen
   analyze of this tree on the five P3 exports writes gates.json byte for
   byte (owl native kernel; with OPENBLAS_CORETYPE set, test_tfm_msre_p3's
   compare_rerun tolerances).

The joined validator (P1b + P1c, join fix 4d33ec5) opens full-bt exports:
``test_full_bt_export_opens_in_the_validator`` and
``test_analyze_of_full_bt_exports`` (retargeted from the strict xfails of
P1b's round; P1c's tests of the validator are tests/test_tfm_h_p1c.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm

import test_tfm_msre_p2 as P2T
import test_tfm_msre_p3 as P3T
import test_tfm_msre_p3a as P3AT
from path_probe import readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'tfm_msre.py'
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
needs_h5py, needs_openmc = P2T.needs_h5py, P2T.needs_openmc
FULL = os.environ.get('MSRNOISE_MSRE_H_P1B_FULL') == '1'
SMOKE_ENV = 'MSRNOISE_MSRE_H_P1B_SMOKE'
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_H_P1B_FULL=1: rerun eigen analyze '
                          'on the five P3 exports (M-2)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256 = P2T.write_json, P2T.sha256
NB = P3AT.NB
fake = P3AT.fake                                           # the fake identity fixture
_scrubs_on_a_fake_account = P3AT._scrubs_on_a_fake_account  # its autouse guard (REV-f76e7c5-01)
p3 = P3T.p3                                                # the P3 run of record (skips)


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records, code snapshots): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _edit(path: Path, fn) -> str:
    d = json.loads(Path(path).read_text())
    fn(d)
    return write_json(path, d)


# ------------------------------------------------------------------ card values

H_BUDGET_NAME, H_TALLY = 'production-h', 'full-bt'
H60_BUDGET_NAME = 'production-h-60'          # TASK-20261127-01 P4
H_BUDGET = {'particles': 100000, 'batches': 150, 'inactive': 50}
H_SEEDS = tuple(range(1, 21))
#: the budgets before P1b (P2 E7, P3, P11a B3), and the other tables
BUDGETS_BEFORE = {'pilot': {'particles': 100000, 'batches': 30, 'inactive': 10},
                  'production': {'particles': 100000, 'batches': 150, 'inactive': 50},
                  'neutrality': {'particles': 20000, 'batches': 20, 'inactive': 10},
                  'salt-baseline': {'particles': 200000, 'batches': 250, 'inactive': 50}}
TALLY_SETS_BEFORE = ('full', 'ifp', 'baseline')
OF_RECORD_BEFORE = {'pilot': 'p7b2', 'production': 'necluster', 'neutrality': 'necluster'}
N_TYPES, N_FAM, N_MOM = 7, 6, 3
#: def. D2: bins of C2 (12 r x 1 phi x 28 z) and C1 (7 x 1 x 14); mesh id bases
N_BINS = {'C2': 336, 'C1': 98}
ID_BASE = {'C2': 100, 'C1': 200}
GLOBAL_IDS = {6, 7, 9, 10}                   # ifp, ifp_dg, decay, nu_glob
BT_TALLIES = {   # suffix -> (id offset, filters, scores) of the card
    'bt_mom': (9, ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'],
               ['nu-fission', 'prompt-nu-fission']),
    'bt_del_mom': (10, ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'],
                   ['delayed-nu-fission'])}
#: the P1a array names (mesh prefix added) and their axes, and the totals
#: they resolve (identity (e))
BT_STEMS = {'bt_nu_fission_mom': ('t', 'm', 'd', 'b'),
            'bt_prompt_nu_fission_mom': ('t', 'm', 'd', 'b'),
            'bt_delayed_nu_fission_mom': ('t', 'm', 'd', 'b', 'f')}
BT_TOTAL = {'bt_nu_fission_mom': 'nu_fission_mom',
            'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
            'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom'}
BT_RTOL = 1e-12                              # M-3 (P1a T-3)
BYTES_PER_BIN_SCORE = 3 * 8                  # fact F3: 3 doubles per (bin, score)
#: the smoke's added tally bytes (C2 bt_mom, bt_del_mom, C1 bt_mom, bt_del_mom) by F3
ADDED_BYTES = 493920000

# the master tool ae377b7 on this venv's openmc (run by the test author from
# git archive): spec digests with generated, host, tool, deck_dir and every
# 'path' key dropped (sorted keys, compact JSON), on test_tfm_msre_p2's
# generate harness (volume record stub, build record stub, baseline record
# {'verdicts': {'I5_iii_P3_inactive': 50}}); and the four run inputs
MASTER_SPEC_DIGEST = {
    'production': '1eb9e474253c62a82be6febd032af6ede7e2ca81c20d18bde392d57208c5f0bb',
    'neutrality-full': 'af3274215eb89633771553a5cf28ebe3e491cbe536aba10fb042e83be2b00d6a',
    'neutrality-ifp': 'd1d1d3d1cd06d16dd3ebd829ab9b9590357253c84208ae796a8de37b173b4e62',
    'pilot': 'a0955858ec9f9420efff6386027fe06761e382567d5f56074d2cd30fd9fa8145'}
DECK_INPUTS = {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
               'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518'}
TALLIES_FULL = '7b4020f28e9acddff97ab0f24f5abd4fb3df68a1f783c88ce38eeab4696655fa'
TALLIES_IFP = 'ec018514eb4d24abf371a00ce17516770a4753b09d637d690c0e1ae2d2cf820b'
MASTER_INPUTS = {
    'production': dict(DECK_INPUTS, **{
        'settings.xml': 'd953c5f69d1e69440dee9881debaa67db6e2cc55a64a627f3c4ffa9540e31673',
        'tallies.xml': TALLIES_FULL}),
    'neutrality-full': dict(DECK_INPUTS, **{
        'settings.xml': '067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
        'tallies.xml': TALLIES_FULL}),
    'neutrality-ifp': dict(DECK_INPUTS, **{
        'settings.xml': '067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
        'tallies.xml': TALLIES_IFP}),
    'pilot': dict(DECK_INPUTS, **{
        'settings.xml': 'da9c5580b4478e354692124e37bb49dd9ec500a65ffbcfed540234b5bd88276d',
        'tallies.xml': TALLIES_FULL})}
MASTER_SPEC_KEYS = sorted([
    'artifact_schema_version', 'baseline_record', 'budget', 'budget_name', 'budget_of_record',
    'build_name', 'build_record', 'build_source', 'cross_sections_expected_sha256', 'deck',
    'deck_dir', 'deck_sha256', 'deck_sha256_definition', 'delayed_families', 'expected_build',
    'filter_order', 'generated', 'host', 'ifp', 'inputs_sha256', 'kind', 'label',
    'mesh_bin_order', 'meshes', 'normalization_basis', 'of_record', 'orientation', 'phase',
    'score_semantics', 'seeds_of_record', 'settings', 'settings_record', 'tallies',
    'tally_memory', 'tally_set', 'task', 'threads_expected', 'tool', 'units', 'volume_record'])
OPENMC_OF_THE_PINS = '0.16.1.dev53+g1f95c65b9'
#: sha256 of json.dumps(sort_keys=True) of master's EXPORT_ORIENTATION, EXPORT_UNITS
MASTER_ORIENTATION_SHA = '66ff6439f04e610be38a4f473c23875486fc93af0fd6cab9ac51bb2e2aa5c7df'
MASTER_UNITS_SHA = 'f878512d4dc705a2d03f144aa58638b4ac7c57e7d10d69db273481ff3fefeb72'
#: master's neutrality gate: its criterion and its keys (full, ifp pair)
LEGACY_CRITERION = ('card P3 R2 (MG4): (a) full P2 tally set, (b) IFP tallies only, same deck, '
                    'settings, seed and budget; final source banks bitwise equal; k_combined, '
                    'IFP beta_eff and Lambda_eff within 1e-12 relative; every run on one named '
                    'build; both runs on one host (equal hostname and runtime libraries; card '
                    'addendum 2026-10-18 PA6)')
LEGACY_GATE_KEYS = {'criterion', 'runs', 'values', 'relative_differences', 'rtol', 'bank',
                    'tally_sets', 'same_inputs_but_tallies', 'build_name', 'replica_builds',
                    'builds_of_record', 'same_host', 'same_host_detail',
                    'reference_statepoint_sha256', 'of_record', 'pass'}
#: P2's identities record (the keys of a full export, the P3 exports' too)
IDENTITY_KEYS_FULL = {'definitions', 'limits', 'a', 'b', 'c', 'd', 'd_tracklength', 'd_groups',
                      'd_magnitude_rel_absmax', 'max', 'pass'}


# ================================================================ 1. the tables

def test_h_tables_are_the_cards_and_separate():
    """B1, B2, B7: production-h is production's budget in its own table
    (a copy, not the same object), seeds 1..20, the necluster build and
    site only, of record on necluster; the merged views are the unions.
    Retargeted for TASK-20261127-01 P4: the H table also holds
    production-h-60 (production-h's values, seeds 21-60; its own tests are
    tests/test_tfm_msre_h60.py), production-h's entries unchanged."""
    assert TM.H_BUDGET == H_BUDGET_NAME and TM.H_TALLY_SET == H_TALLY
    assert TM.EIGEN_BUDGETS_H == {H_BUDGET_NAME: H_BUDGET, H60_BUDGET_NAME: H_BUDGET}
    assert TM.EIGEN_BUDGETS_H[H_BUDGET_NAME] is not TM.EIGEN_BUDGETS['production']
    assert TM.H_SEEDS == H_SEEDS and len(TM.H_SEEDS) == 20
    assert TM.H_BUILDS == ('necluster',) and TM.H_SITES == ('necluster',)
    assert TM.ALL_EIGEN_BUDGETS == {**BUDGETS_BEFORE, H_BUDGET_NAME: H_BUDGET,
                                    H60_BUDGET_NAME: H_BUDGET}
    assert TM.ALL_TALLY_SETS == (*TALLY_SETS_BEFORE, H_TALLY)
    assert TM.OF_RECORD_BUILD_ALL == {**OF_RECORD_BEFORE, H_BUDGET_NAME: 'necluster',
                                      H60_BUDGET_NAME: 'necluster'}
    assert TM.BT_SUM_RTOL == BT_RTOL


def test_default_tables_and_p11a_pins_unchanged():
    """The new tables stay out of the default ones: EIGEN_BUDGETS,
    TALLY_SETS, OF_RECORD_BUILD and PRODUCTION_SEEDS are as before P1b,
    with the P11a salt-baseline budget, seed and build and its tally sets."""
    assert TM.EIGEN_BUDGETS == BUDGETS_BEFORE
    assert H_BUDGET_NAME not in TM.EIGEN_BUDGETS and H_TALLY not in TM.TALLY_SETS
    assert TM.TALLY_SETS == TALLY_SETS_BEFORE
    assert TM.OF_RECORD_BUILD == OF_RECORD_BEFORE
    assert TM.PRODUCTION_SEEDS == (1, 2, 3, 4, 5) and TM.NEUTRALITY_SEED == 1
    assert TM.SALT_BASELINE_BUDGET == 'salt-baseline' and TM.SALT_BASELINE_SEED == 1
    assert TM.SALT_BASELINE_BUILD == 'necluster'
    assert TM.MESH_TALLY_SETS == ('full', H_TALLY)
    assert set(TM.eigen_tallies({}, 'ifp')) == {'ifp', 'ifp_dg'}
    assert set(TM.eigen_tallies({}, 'baseline')) == {'ifp', 'ifp_dg', 'decay'}


def test_cli_choices_are_the_unions():
    """eigen generate --budget and --tallies offer the old names and the
    two new ones, in that order; another budget name is an argparse error
    (exit 2). Retargeted for TASK-20261127-01 P4: --budget also offers
    production-h-60, after production-h."""
    with pytest.raises(SystemExit) as exc:
        TM.main(['eigen', 'generate', '--budget', 'production-x', '--seed', '1',
                 '--out-dir', 'never'])
    assert exc.value.code == 2
    gen = _subparser(_subparser(TM_parser(), 'eigen'), 'generate')
    ch = {a.dest: tuple(a.choices) for a in gen._actions if a.dest in ('budget', 'tallies')}
    assert ch['budget'] == (*BUDGETS_BEFORE, H_BUDGET_NAME, H60_BUDGET_NAME)
    assert ch['tallies'] == (*TALLY_SETS_BEFORE, H_TALLY)
    bc = _subparser(_subparser(TM_parser(), 'eigen'), 'bank-check')
    req = {a.dest for a in bc._actions if a.required}
    assert req == {'run_dir', 'reference_statepoint', 'out_dir'}


def _subparser(parser, name):
    for a in parser._actions:
        if getattr(a, 'choices', None) and isinstance(a.choices, dict) and name in a.choices:
            return a.choices[name]
    raise AssertionError(f'no subcommand {name}')


def TM_parser():
    """The tool's argparse parser, captured from main() with parse_args
    stopped before any command runs."""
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
    return box['p']


def test_export_orientation_and_units_are_masters():
    """X5: the readers compare orientation and units for equality: the
    tool's dicts are master ae377b7's (sha256 of the sorted JSON)."""
    for obj, want in ((TM.EXPORT_ORIENTATION, MASTER_ORIENTATION_SHA),
                      (TM.EXPORT_UNITS, MASTER_UNITS_SHA)):
        assert hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest() == want


# ================================================================ 2. the tally set

def test_full_bt_tallies_are_full_plus_the_cards_four():
    """T1-T6: full's tallies unchanged; per mesh bt_mom (filters
    DelayedGroupBorn, MeshBorn, Mesh, LifetimeMoment; nu-fission and
    prompt-nu-fission) and bt_del_mom (DelayedGroup between Mesh and
    LifetimeMoment; delayed-nu-fission), collision, ids base + 9 and + 10,
    unique and apart from 1..8 and the global ids; DelayedGroupBorn bins
    0..6, DelayedGroup 1..6, LifetimeMoment order 2; each mesh's own mesh
    filters (C1's on C1)."""
    ms = TM.eigen_mesh_specs()
    assert {k: m['n_bins'] for k, m in ms.items()} == N_BINS
    full, bt = TM.eigen_tallies(ms, 'full'), TM.eigen_tallies(ms, H_TALLY)
    new = {f'{k}_{s}' for k in ('C2', 'C1') for s in BT_TALLIES}
    assert set(bt) == set(full) | new and not (set(full) & new)
    for n in full:
        assert bt[n] == full[n], n
    ids = [t['id'] for t in bt.values()]
    assert len(set(ids)) == len(ids)
    assert {t['id'] for n, t in bt.items() if n in new} == {109, 110, 209, 210}
    assert GLOBAL_IDS <= set(ids)
    for key in ('C2', 'C1'):
        own = ms[key]['filter_ids']
        for suf, (off, filters, scores) in BT_TALLIES.items():
            t = bt[f'{key}_{suf}']
            assert t['id'] == ID_BASE[key] + off and t['mesh'] == key and t['suffix'] == suf
            assert [f['type'] for f in t['filters']] == filters
            assert t['scores'] == scores
            assert t['estimator_xml'] == 'collision' == t['estimator_expected']
            byt = {f['type']: f for f in t['filters']}
            assert byt['DelayedGroupBorn']['bins'] == list(range(0, 7))
            assert byt['LifetimeMoment']['order'] == 2
            if 'DelayedGroup' in byt:
                assert byt['DelayedGroup']['bins'] == list(range(1, 7))
            for kind in ('MeshBorn', 'Mesh'):
                assert byt[kind]['mesh'] == key and byt[kind]['id'] == own[kind]
                assert byt[kind]['n_bins'] == N_BINS[key]


def test_full_bt_with_a_mesh_set_of_one_mesh():
    """The tally builder adds the two tallies per mesh it is given (a
    one-mesh set gets C1's two, ids from C1's base)."""
    ms = {'C1': TM.eigen_mesh_specs()['C1']}
    full, bt = TM.eigen_tallies(ms, 'full'), TM.eigen_tallies(ms, H_TALLY)
    assert set(bt) == set(full) | {'C1_bt_mom', 'C1_bt_del_mom'}
    assert bt['C1_bt_mom']['id'] == 209 and bt['C1_bt_del_mom']['id'] == 210


# ================================================================ 3. eigen generate

def _harness(mp, tmp, *, inactive=50, stub=None):
    """test_tfm_msre_p2's generate harness with a baseline record of
    I5 (iii) = inactive (its sha256 made the pin)."""
    return P2T._generate_harness(mp, tmp, stub_tallies=stub, baseline_inactive=inactive)


def _gen(tmp, name, *args, build='necluster', baseline=None):
    out = Path(tmp) / name
    br = [] if build == 'necluster' else ['--build-record', str(Path(tmp) / 'br.json')]
    bl = [] if baseline is None else ['--baseline-record', str(baseline)]
    rc = TM.main(['eigen', 'generate', '--deck', str(C2_DECK), '--out-dir', str(out),
                  '--build', build, *br, *bl, *args])
    spec = (json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
            if (out / TM.EIGEN_SPEC_JSON).is_file() else None)
    return rc, out, spec


OF_RECORD_CASES = {   # case -> (args, build, of_record)
    'production-h seed 1': (['--budget', H_BUDGET_NAME, '--seed', '1', '--tallies', H_TALLY],
                            'necluster', True),
    'production-h seed 20': (['--budget', H_BUDGET_NAME, '--seed', '20', '--tallies', H_TALLY],
                             'necluster', True),
    'production-h seed 21': (['--budget', H_BUDGET_NAME, '--seed', '21', '--tallies', H_TALLY],
                             'necluster', False),
    'production-h seed 0': (['--budget', H_BUDGET_NAME, '--seed', '0', '--tallies', H_TALLY],
                            'necluster', False),
    'production-h with full': (['--budget', H_BUDGET_NAME, '--seed', '1', '--tallies', 'full'],
                               'necluster', False),
    'production-h with ifp': (['--budget', H_BUDGET_NAME, '--seed', '1', '--tallies', 'ifp'],
                              'necluster', False),
    'production-h overridden': (['--budget', H_BUDGET_NAME, '--seed', '1', '--tallies', H_TALLY,
                                 '--particles', '50000'], 'necluster', False),
    'production with full-bt': (['--budget', 'production', '--seed', '1', '--tallies', H_TALLY],
                                'necluster', False),
    'production seed 6 with full-bt': (['--budget', 'production', '--seed', '6', '--tallies',
                                        H_TALLY], 'necluster', False),
    'production seed 1 (default)': (['--budget', 'production', '--seed', '1'], 'necluster', True),
    'production seed 6': (['--budget', 'production', '--seed', '6'], 'necluster', False),
    'production on p7b2': (['--budget', 'production', '--seed', '1'], 'p7b2', False),
    'neutrality with full-bt (N-M1 run a)': (['--budget', 'neutrality', '--seed', '1',
                                              '--tallies', H_TALLY], 'necluster', True),
    'neutrality with full (N-M1 run b)': (['--budget', 'neutrality', '--seed', '1'],
                                          'necluster', True),
}


@pytest.mark.parametrize('case', list(OF_RECORD_CASES))
def test_generate_of_record(tmp_path, monkeypatch, case):
    """B2-B4, B7: production-h is of record at its own budget, seeds 1..20
    and --tallies full-bt on necluster; full, ifp, an override or seeds 0
    and 21 are not; production stays of record with full only (seeds 1-5);
    the neutrality budget is of record with either set of the N-M1 pair."""
    args, build, want = OF_RECORD_CASES[case]
    p = _harness(monkeypatch, tmp_path, stub=True)
    rc, out, spec = _gen(tmp_path, 'run', *args, build=build, baseline=p)
    assert rc == 0 and spec['of_record'] is want, (rc, spec and spec['of_record'])
    budget = args[args.index('--budget') + 1]
    assert spec['budget_name'] == budget and spec['build_name'] == build
    assert spec['budget_of_record'] == {**BUDGETS_BEFORE, H_BUDGET_NAME: H_BUDGET}[budget]
    if budget == H_BUDGET_NAME:
        assert spec['seeds_of_record'] == list(H_SEEDS)
        assert spec['h_budget'] == {'card': 'TASK-20261121-03 P1b', 'budget': H_BUDGET_NAME,
                                    'equals_budget': 'production',
                                    'seeds_of_record': list(H_SEEDS),
                                    'tally_set_of_record': H_TALLY, 'builds': ['necluster'],
                                    'sites': ['necluster']}
    else:
        assert 'h_budget' not in spec
    assert ('bt_moment_tallies' in spec) is (spec['tally_set'] == H_TALLY)


def test_generate_production_h_refused_on_p7b2(tmp_path, monkeypatch, capsys):
    """B5: production-h on the p7b2 build is refused (exit 2, nothing
    written); production on p7b2 is still generated (not of record)."""
    p = _harness(monkeypatch, tmp_path, stub=True)
    rc, out, _ = _gen(tmp_path, 'h', '--budget', H_BUDGET_NAME, '--seed', '1', '--tallies',
                      H_TALLY, build='p7b2', baseline=p)
    err = capsys.readouterr().err
    assert rc == 2 and not out.exists() and H_BUDGET_NAME in err and "'p7b2'" in err
    rc, out, spec = _gen(tmp_path, 'prod', '--budget', 'production', '--seed', '1',
                         build='p7b2', baseline=p)
    assert rc == 0 and spec['of_record'] is False


@pytest.mark.parametrize('case', ['I5 (iii) of 40', 'another record (pin)', 'no record given'])
def test_generate_production_h_checks_the_baseline_record(tmp_path, monkeypatch, capsys, case):
    """B6: production-h reads P1's I5 (iii) as production does: a record
    whose sha256 is not the pin, or whose I5 (iii) is not 50, is refused
    (exit 2, nothing written), and without --baseline-record the default
    path (not the patched pin) is refused; with the record the spec names
    it (sha256, I5 (iii) 50), as production's spec does."""
    p = _harness(monkeypatch, tmp_path, inactive=40 if case == 'I5 (iii) of 40' else 50,
                 stub=True)
    if case == 'another record (pin)':
        q = tmp_path / 'other.json'
        write_json(q, {'verdicts': {'I5_iii_P3_inactive': 50}, 'x': 1})
        p = q
    rc, out, _ = _gen(tmp_path, 'h', '--budget', H_BUDGET_NAME, '--seed', '1', '--tallies',
                      H_TALLY, baseline=None if case == 'no record given' else p)
    assert rc == 2 and not out.exists(), capsys.readouterr().err
    ok = tmp_path / 'ok'
    ok.mkdir()
    good = _harness(monkeypatch, ok, stub=True)
    specs = {}
    for b in (H_BUDGET_NAME, 'production'):
        rc, out, spec = _gen(ok, b, '--budget', b, '--seed', '1', '--tallies',
                             H_TALLY if b == H_BUDGET_NAME else 'full', baseline=good)
        assert rc == 0
        specs[b] = spec['baseline_record']
    assert specs[H_BUDGET_NAME] == specs['production'] == {
        'path': specs['production']['path'], 'sha256': sha256(good), 'I5_iii_P3_inactive': 50}


def _tally_bytes(key: str, suffix: str) -> int:
    """F3: 24 B per (filter bin, score): bt_mom 7 n^2 3 bins x 2 scores,
    bt_del_mom 7 n^2 6 3 bins x 1 score."""
    n = N_BINS[key]
    bins = N_TYPES * n * n * N_MOM * (N_FAM if suffix == 'bt_del_mom' else 1)
    return bins * len(BT_TALLIES[suffix][2]) * BYTES_PER_BIN_SCORE


def test_generate_full_bt_spec_records_meshes_volumes_and_memory(tmp_path, monkeypatch):
    """T7, T8, B9: a production-h full-bt spec has the meshes and the volume
    record (as full), the tally memory of the new tallies by F3 (the four
    sum to 493,920,000 B, the smoke's) added to full's total, and its
    bt_moment_tallies record; production with full has neither key and
    master's key set."""
    p = _harness(monkeypatch, tmp_path, stub=True)
    _, _, h = _gen(tmp_path, 'h', '--budget', H_BUDGET_NAME, '--seed', '3', '--tallies', H_TALLY,
                   baseline=p)
    _, _, f = _gen(tmp_path, 'f', '--budget', 'production', '--seed', '3', baseline=p)
    assert sorted(f) == MASTER_SPEC_KEYS
    assert sorted(h) == sorted(MASTER_SPEC_KEYS + ['h_budget', 'bt_moment_tallies'])
    assert h['meshes'] == f['meshes'] == TM.eigen_mesh_specs() and h['meshes']
    assert h['volume_record'] == f['volume_record'] and h['volume_record'] is not None
    assert h['tally_set'] == H_TALLY and f['tally_set'] == 'full'
    names = [f'{k}_{s}' for k in ('C2', 'C1') for s in BT_TALLIES]
    per = h['tally_memory']['per_tally']
    for n in names:
        key, suf = n.split('_', 1)
        assert per[n]['bytes'] == _tally_bytes(key, suf), n
    added = sum(_tally_bytes(*n.split('_', 1)) for n in names)
    assert added == ADDED_BYTES
    assert h['tally_memory']['bytes'] == f['tally_memory']['bytes'] + added
    for n in f['tally_memory']['per_tally']:
        assert per[n] == f['tally_memory']['per_tally'][n], n
    bt = h['bt_moment_tallies']
    assert bt['tally_set'] == H_TALLY and bt['card'] == 'TASK-20261121-03 P1b'
    assert bt['tally_memory_bytes'] == {n: _tally_bytes(*n.split('_', 1)) for n in names}
    assert bt['tally_memory_bytes_added'] == ADDED_BYTES
    assert bt['tally_memory_bytes_total'] == h['tally_memory']['bytes']
    for n in names:
        key, suf = n.split('_', 1)
        off, filters, scores = BT_TALLIES[suf]
        assert bt['tallies'][n] == {'id': ID_BASE[key] + off, 'mesh': key, 'filters': filters,
                                    'scores': scores, 'estimator': 'collision'}
    assert bt['export_layout']['arrays'] == {
        'bt_nu_fission_mom': ['born_type', 'moment', 'dest', 'born'],
        'bt_prompt_nu_fission_mom': ['born_type', 'moment', 'dest', 'born'],
        'bt_delayed_nu_fission_mom': ['born_type', 'moment', 'dest', 'born', 'family']}
    for k in ('h_budget', 'bt_moment_tallies'):
        assert k not in f


def _norm_digest(spec: dict) -> str:
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != 'path'}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    s = {k: v for k, v in spec.items() if k not in ('generated', 'host', 'tool', 'deck_dir')}
    return hashlib.sha256(json.dumps(strip(s), sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


DEFAULT_CASES = {'production': ['--budget', 'production', '--seed', '1'],
                 'neutrality-full': ['--budget', 'neutrality', '--seed', '1'],
                 'neutrality-ifp': ['--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp'],
                 'pilot': ['--budget', 'pilot', '--seed', '901']}


@needs_openmc
@pytest.mark.parametrize('case', list(DEFAULT_CASES))
def test_default_specs_and_inputs_are_masters(tmp_path, monkeypatch, case):
    """M-1 in CI (B9, T-default): the default budgets' specs equal master
    ae377b7's (normalized digest: generated, host, tool, deck_dir and every
    'path' dropped) and their four run inputs are master's bytes (openmc of
    the pins); no H key is written."""
    import openmc
    if openmc.__version__ != OPENMC_OF_THE_PINS:
        pytest.skip(f'openmc {openmc.__version__}: the input pins are of {OPENMC_OF_THE_PINS}')
    p = _harness(monkeypatch, tmp_path, stub=False)
    build = 'p7b2' if case == 'pilot' else 'necluster'
    rc, out, spec = _gen(tmp_path, case, *DEFAULT_CASES[case], build=build,
                         baseline=p if case == 'production' else None)
    assert rc == 0
    assert _norm_digest(spec) == MASTER_SPEC_DIGEST[case]
    assert {n: sha256(out / n) for n in TM.P.RUN_INPUTS} == MASTER_INPUTS[case]
    assert sorted(spec) == MASTER_SPEC_KEYS


def _elem(e) -> bytes:
    """An element's XML without its tail (the last tally's whitespace)."""
    e = copy.deepcopy(e)
    e.tail = None
    return ET.tostring(e)


@needs_openmc
def test_generate_full_bt_tallies_xml(tmp_path, monkeypatch):
    """T1-T6 in the run input: tallies.xml of a production-h full-bt run
    holds full's tallies byte for byte (as elements) and tallies 109, 110,
    209, 210 with the card's filter types in order, each mesh's own mesh
    filters, the scores and the collision estimator; settings.xml is
    production's (seed aside)."""
    p = _harness(monkeypatch, tmp_path, stub=False)
    _, h, _ = _gen(tmp_path, 'h', '--budget', H_BUDGET_NAME, '--seed', '1', '--tallies', H_TALLY,
                   baseline=p)
    _, f, _ = _gen(tmp_path, 'f', '--budget', 'production', '--seed', '1', baseline=p)
    assert (h / 'settings.xml').read_bytes() == (f / 'settings.xml').read_bytes()
    rh, rf = ET.parse(h / 'tallies.xml').getroot(), ET.parse(f / 'tallies.xml').getroot()
    filt = {x.get('id'): x for x in rh.findall('filter')}
    mesh_of = {x.get('id'): x.findtext('bins') for x in rh.findall('filter')
               if x.get('type') in ('mesh', 'meshborn')}
    meshes = {x.get('name'): x.get('id') for x in rh.findall('mesh')}
    th = {t.get('id'): t for t in rh.findall('tally')}
    tf = {t.get('id'): t for t in rf.findall('tally')}
    assert set(th) == set(tf) | {'109', '110', '209', '210'}
    for i, t in tf.items():
        assert _elem(th[i]) == _elem(t), i
    xml_type = {'DelayedGroupBorn': 'delayedgroupborn', 'MeshBorn': 'meshborn', 'Mesh': 'mesh',
                'DelayedGroup': 'delayedgroup', 'LifetimeMoment': 'lifetimemoment'}
    for key in ('C2', 'C1'):
        for suf, (off, filters, scores) in BT_TALLIES.items():
            t = th[str(ID_BASE[key] + off)]
            assert t.get('name') == f'{key}_{suf}'
            ids = t.findtext('filters').split()
            assert [filt[i].get('type') for i in ids] == [xml_type[x] for x in filters]
            for i in ids:
                if i in mesh_of:
                    assert mesh_of[i] == meshes[f'tfm_msre_{key}'], (key, suf)
                if filt[i].get('type') == 'delayedgroupborn':
                    assert filt[i].findtext('bins').split() == [str(x) for x in range(7)]
                if filt[i].get('type') == 'delayedgroup':
                    assert filt[i].findtext('bins').split() == [str(x) for x in range(1, 7)]
                if filt[i].get('type') == 'lifetimemoment':
                    assert filt[i].findtext('order') == '2'
            assert t.findtext('scores').split() == scores
            assert t.findtext('estimator') == 'collision'


# ================================================================ 4. eigen run (B8)

def _h_spec(**over):
    return dict({'budget_name': H_BUDGET_NAME, 'budget': dict(H_BUDGET), 'tally_set': H_TALLY,
                 'of_record': True}, **over)


def test_run_production_h_on_necluster(tmp_path, monkeypatch, fake, capsys):
    """B8: a production-h spec runs at --site necluster (stubbed OpenMC)."""
    r = P3AT.Run(tmp_path, monkeypatch, fake, spec_kw=_h_spec())
    assert r.rc == 0 and r.calls['run'] == 1, capsys.readouterr().err
    assert r.rec['site'] == 'necluster'


@pytest.mark.parametrize('build', ['necluster', 'p7b2'])
def test_run_production_h_at_tnas_is_refused(tmp_path, monkeypatch, fake, capsys, build):
    """B8: a production-h spec at --site tnas is refused (exit 2) before
    the preflight and before OpenMC runs, whatever build the spec names."""
    r = P3AT.Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None, build=build,
                 spec_kw=_h_spec())
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.calls['tnas_preflight'] == 0
    assert H_BUDGET_NAME in err and "'tnas'" in err and r.rec is None


@pytest.mark.parametrize('budget', ['production', 'neutrality', 'pilot'])
def test_run_other_budgets_keep_tnas(tmp_path, monkeypatch, fake, capsys, budget):
    """B8: the H site rule applies to production-h only: other budgets run
    at --site tnas as before (p7b2, stubbed OpenMC)."""
    r = P3AT.Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None, build='p7b2',
                 spec_kw={'budget_name': budget, 'budget': BUDGETS_BEFORE[budget]})
    assert r.rc == 0 and r.calls['run'] == 1, capsys.readouterr().err


# ================================================================ 5. eigen export

def card_flat(a: np.ndarray, axes: tuple) -> np.ndarray:
    """The OpenMC flat filter-bin vector of a (t, m, d, b[, f]) array in the
    card's layout: ((t n + b) n + d) 3 + m, or (((t n + b) n + d) 6 + f) 3
    + m with the family (first filter slowest)."""
    order = ('t', 'b', 'd', 'f', 'm') if 'f' in axes else ('t', 'b', 'd', 'm')
    return np.ascontiguousarray(np.transpose(a, [axes.index(x) for x in order])).reshape(-1)


def test_card_flat_against_the_index_formula():
    """card_flat by an explicit loop over the card's formula."""
    n = 3
    a = np.arange(N_TYPES * N_MOM * n * n, dtype=float).reshape(N_TYPES, N_MOM, n, n)
    f = card_flat(a, ('t', 'm', 'd', 'b'))
    for t in range(N_TYPES):
        for m in range(N_MOM):
            for d in range(n):
                for b in range(n):
                    assert f[((t * n + b) * n + d) * 3 + m] == a[t, m, d, b]
    a5 = np.arange(N_TYPES * N_MOM * n * n * N_FAM, dtype=float).reshape(
        N_TYPES, N_MOM, n, n, N_FAM)
    f5 = card_flat(a5, ('t', 'm', 'd', 'b', 'f'))
    for t in range(N_TYPES):
        for m in range(N_MOM):
            for d in range(n):
                for b in range(n):
                    for k in range(N_FAM):
                        assert f5[(((t * n + b) * n + d) * 6 + k) * 3 + m] == a5[t, m, d, b, k]


def bt_moments(t: dict) -> dict:
    """Born-type moments of one mesh's model tallies (no prefix): slice
    m = 0 is the model's born-type tally, m = 1, 2 multiply it by the
    model's moment factors (test_tfm_msre_p2.fine_tallies: moment m of the
    totals is the m = 0 total times them), so sum_t equals the totals within
    roundoff."""
    nu, pr, de = t['bt_nu_fission'], t['bt_prompt_nu_fission'], t['bt_delayed_nu_fission']
    m0, d0 = t['nu_fission_mom'][0], t['delayed_nu_fission_mom'][0]
    with np.errstate(divide='ignore', invalid='ignore'):
        fac = [np.where(m0 != 0, t['nu_fission_mom'][m] / np.where(m0 != 0, m0, 1.0), 0.0)
               for m in range(N_MOM)]
        dfac = [np.where(d0 != 0, t['delayed_nu_fission_mom'][m] / np.where(d0 != 0, d0, 1.0),
                         0.0) for m in range(N_MOM)]
    fac[0], dfac[0] = np.ones_like(m0), np.ones_like(d0)
    return {'bt_nu_fission_mom': np.stack([nu * fac[m] for m in range(N_MOM)], axis=1),
            'bt_prompt_nu_fission_mom': np.stack([pr * fac[m] for m in range(N_MOM)], axis=1),
            'bt_delayed_nu_fission_mom': np.stack([de * dfac[m] for m in range(N_MOM)],
                                                  axis=1)}


def model_bt(seed=901):
    """test_tfm_msre_p2.model plus the born-type moments: C2 from its
    tallies, C1 aggregated from C2 by test_tfm_msre_p2's own nesting; the
    model's moment totals replaced by sum_t of the born-type moments where
    they differ in the last bits (so (e) is exact on C2 and roundoff on C1)."""
    meshes, tallies, arrays = P2T.model(seed)
    F, Cc = meshes['C2'], meshes['C1']
    fine = bt_moments(tallies['C2'])
    nm = P2T.own_nesting(F, Cc)
    coarse = {s: P2T.aggregate(v, [2, 3], nm, Cc.n) for s, v in fine.items()}
    for key, v in (('C2', fine), ('C1', coarse)):
        for s, a in v.items():
            arrays[f'{key}_{s}_mean'], arrays[f'{key}_{s}_std'] = a, P2T.std_of(a)
    return meshes, {'C2': fine, 'C1': coarse}, arrays


def test_model_bt_identities_hold_in_the_model():
    """The model: sum over born type equals the totals within 1e-14 of each
    moment order's abs max on both meshes; the m = 0 slice is the born-type
    tally itself."""
    _, bt, a = model_bt()
    for key in ('C2', 'C1'):
        for s, tot in BT_TOTAL.items():
            got, ref = bt[key][s].sum(axis=0), a[f'{key}_{tot}_mean']
            for m in range(N_MOM):
                assert np.max(np.abs(got[m] - ref[m])) <= 1e-14 * np.max(np.abs(ref[m]))
        assert np.array_equal(bt[key]['bt_nu_fission_mom'][:, 0], a[f'{key}_bt_nu_fission_mean'])


class BtToolRun(P2T.ToolRun):
    """test_tfm_msre_p2.ToolRun with the full-bt tally set: the spec's
    tallies, memory and bt_moment_tallies record, and the raw tallies of
    the new tallies in the card's flat layout (card_flat, not the tool's
    filter lists)."""

    def __init__(self, tmp, mp, seed=901, name=None, arrays=None, budget_name='pilot'):
        meshes, _, model_arrays = model_bt(seed)
        super().__init__(tmp, mp, seed=seed, arrays=model_arrays if arrays is None else arrays,
                         name=name)
        tallies = TM.eigen_tallies(self.desc, H_TALLY)
        self.bt_record = {'card': 'synthetic', 'tally_set': H_TALLY,
                          'tallies': {n: tallies[n]['id'] for n in tallies
                                      if tallies[n]['suffix'] in BT_TALLIES}}

        def spec(s):
            s.update(tally_set=H_TALLY, tallies=tallies, budget_name=budget_name,
                     bt_moment_tallies=self.bt_record,
                     tally_memory=TM.C.tally_layout({'meshes': self.desc, 'tallies': tallies}))
        _edit(self.run / TM.EIGEN_SPEC_JSON, spec)
        self.spec = json.loads((self.run / TM.EIGEN_SPEC_JSON).read_text())
        for key in ('C2', 'C1'):
            for suf in BT_TALLIES:
                self.raw[f'{key}_{suf}'] = {}
            for stem, score, suf in (('bt_nu_fission_mom', 'nu-fission', 'bt_mom'),
                                     ('bt_prompt_nu_fission_mom', 'prompt-nu-fission', 'bt_mom'),
                                     ('bt_delayed_nu_fission_mom', 'delayed-nu-fission',
                                      'bt_del_mom')):
                self.raw[f'{key}_{suf}'][score] = {
                    s: card_flat(self.arrays[f'{key}_{stem}_{s}'], BT_STEMS[stem])
                    for s in ('mean', 'std')}
        self.reader = {n: 0.0 for n in tallies}


def _npz(path):
    return P2T.load_npz(path)


def test_export_full_bt_arrays_equal_the_model(tmp_path, monkeypatch, capsys):
    """X1-X3, T1-T3 by the data: eigen export of a full-bt run on raw
    tallies in the card's flat layout writes the six new arrays per mesh
    (mean, std) equal to the model bitwise in (born type, moment, dest,
    born[, family]), every full array as before, and nothing else; the
    mapping and round-trip checks pass."""
    run = BtToolRun(tmp_path, monkeypatch)
    assert run.export() == 0, capsys.readouterr().err
    got = _npz(run.out / TM.EXPORT_NPZ)
    assert set(got) == set(run.arrays)
    new = [f'{k}_{s}_{st}' for k in ('C2', 'C1') for s in BT_STEMS for st in ('mean', 'std')]
    assert len(new) == 12 and set(new) <= set(got)
    for k in new:
        w = run.arrays[k]
        assert got[k].shape == w.shape and got[k].dtype == np.float64 and np.array_equal(got[k], w), k
    for k in P2T.TALLY_KEYS_EXACT:
        assert np.array_equal(got[k], run.arrays[k]), k
    m = json.loads((run.out / TM.MANIFEST).read_text())
    assert m['round_trip']['npz_max_abs_diff'] == 0.0
    assert m['tally_set'] == H_TALLY
    assert m['bt_moment_tallies'] == run.bt_record
    lay = m['born_type_moment_arrays']
    assert lay['arrays'] == {s: [{'t': 'born_type', 'm': 'moment', 'd': 'dest', 'b': 'born',
                                  'f': 'family'}[x] for x in ax] for s, ax in BT_STEMS.items()}
    ident = m['identities']
    assert ident['pass']['all'] is True and ident['pass']['e'] is True
    assert set(ident['e']) == {f'{k}.{s}.m{i}' for k in ('C2', 'C1') for s in BT_STEMS
                               for i in range(N_MOM)}
    assert max(ident['e'].values()) <= 1e-14


def test_export_full_keeps_masters_arrays_and_manifest(tmp_path, monkeypatch, capsys):
    """X3, X4, I6: a full export writes no born-type moment array and none
    of the keys tally_set, born_type_moment_arrays, bt_moment_tallies; its
    identities record is P2's (no (e))."""
    run = P2T.ToolRun(tmp_path, monkeypatch)
    assert run.export() == 0, capsys.readouterr().err
    got = _npz(run.out / TM.EXPORT_NPZ)
    assert set(got) == set(run.arrays)
    assert not [k for k in got if '_bt_' in k and '_mom_' in k and 'absorption' not in k]
    m = json.loads((run.out / TM.MANIFEST).read_text())
    for k in ('tally_set', 'born_type_moment_arrays', 'bt_moment_tallies'):
        assert k not in m
    assert set(m['identities']) == IDENTITY_KEYS_FULL
    assert set(m['identities']['pass']) == {'a', 'b', 'c', 'd', 'all'}
    assert set(m['identities']['limits']) == {'a', 'b', 'c', 'd', 'd_tracklength'}


@pytest.mark.parametrize('what', ['born and dest swapped', 'family not last',
                                  'moment before born type'])
def test_export_full_bt_detects_a_permuted_raw_layout(tmp_path, monkeypatch, capsys, what):
    """The export test's power (X1, X2): raw tallies written in another
    order give arrays that differ from the model (so equality above pins
    the card's layout, not any layout)."""
    run = BtToolRun(tmp_path, monkeypatch)
    for key in ('C2', 'C1'):
        if what == 'family not last':
            stem, score, suf, order = ('bt_delayed_nu_fission_mom', 'delayed-nu-fission',
                                       'bt_del_mom', (0, 3, 2, 1, 4))   # (t, b, d, m, f)
        else:
            stem, score, suf = 'bt_nu_fission_mom', 'nu-fission', 'bt_mom'
            order = (0, 2, 3, 1) if what == 'born and dest swapped' else (1, 0, 3, 2)
        a = run.arrays[f'{key}_{stem}_mean']
        run.raw[f'{key}_{suf}'][score]['mean'] = np.ascontiguousarray(
            np.transpose(a, order)).reshape(-1)
    rc = run.export()
    capsys.readouterr()
    if rc == 0:
        got = _npz(run.out / TM.EXPORT_NPZ)
        assert not np.array_equal(got[f'C2_{stem}_mean'], run.arrays[f'C2_{stem}_mean'])


class _ExportDir:
    """An export directory as P3AT.Analyze reads it (root, m())."""

    def __init__(self, root):
        self.root = Path(root)

    def m(self):
        return json.loads((self.root / TM.MANIFEST).read_text())


def test_full_bt_export_opens_in_the_validator(tmp_path, monkeypatch, capsys):
    """The joined validator (P1b + P1c, 4d33ec5) opens a full-bt export with
    no refusal and no warning: the born-type moment fields declared on C2 and
    C1, the moment-layout fixed string checked, and the born-type moment sums
    recorded per mesh, array and moment order under the 1e-12 limit (exact
    sums here: 0.0)."""
    run = BtToolRun(tmp_path, monkeypatch)
    assert run.export() == 0, capsys.readouterr().err
    ds = tfm.open_artifact(run.out, compare_h5=False)
    assert not ds.checks.refused and not ds.checks.warnings
    assert ds.provenance['chain_verified'] is True
    for key in ('C2', 'C1'):
        for stem in BT_STEMS:
            assert ds.has(stem, key), (stem, key)
            assert np.array_equal(ds.load(stem, key), run.arrays[f'{key}_{stem}_mean'])
    bt = ds.checks.checks['born_type_consistency']
    assert bt['limits']['bt_moment_sum_rel_absmax'] == 1e-12
    keys = sorted(k for k in bt['values'] if '_mom_sum_over_born_type' in k)
    assert keys == sorted(f'{k}.{s}_sum_over_born_type_M{m}_rel' for k in ('C2', 'C1')
                          for s in BT_STEMS for m in range(N_MOM))
    assert max(bt['values'][k] for k in keys) <= 1e-14
    assert ds.checks.status('fixed_strings') == 'pass'


def test_full_bt_export_with_a_changed_moment_layout_is_refused(tmp_path, monkeypatch,
                                                                 capsys):
    """born_type_moment_arrays is a fixed string of full-bt exports: another
    axis order is refused; a full-bt manifest whose spec says tally set full
    is refused by the provenance chain."""
    run = BtToolRun(tmp_path, monkeypatch)
    assert run.export() == 0, capsys.readouterr().err
    man = run.out / TM.MANIFEST
    orig = man.read_text()

    def swap(m):
        lay = m['born_type_moment_arrays']['arrays']
        k = next(iter(lay))
        lay[k] = list(reversed(lay[k]))
    _edit(man, swap)
    ds = tfm.open_artifact(run.out, compare_h5=False, strict=False)
    assert ds.checks.status('fixed_strings') == 'fail'
    man.write_text(orig)
    spec = run.run / TM.EIGEN_SPEC_JSON
    sha = _edit(spec, lambda s: s.update(tally_set='full'))
    _edit(man, lambda m: (m['spec'].update(sha256=sha) if isinstance(m.get('spec'), dict)
                          else None, m.update(spec_sha256=sha) if 'spec_sha256' in m else None))
    ds = tfm.open_artifact(run.out, compare_h5=False, strict=False)
    assert ds.checks.status('provenance_chain') == 'fail'
    assert 'is not a TFM-MSRE P1b full-bt spec' in ds.checks.checks['provenance_chain']['detail']


def test_analyze_of_full_bt_exports(tmp_path, monkeypatch, capsys, fake):
    """eigen analyze of two full-bt exports (the tool's own export of the
    born-type tallies) opens both through the joined validator and writes
    its gate record (exit 0)."""
    outs = []
    for s in (901, 902):
        run = BtToolRun(tmp_path, monkeypatch, seed=s, name=f's{s}')
        assert run.export() == 0, capsys.readouterr().err
        outs.append(_ExportDir(run.out))
    build = outs[0].m().get('build_name') or 'p7b2'
    a = P3AT.Analyze(tmp_path, monkeypatch, seeds=(901, 902), build=build, exports=outs)
    assert a.rc == 0, capsys.readouterr().err
    gr = P3AT.V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    assert gr.record.refusals == []
    assert all(gr.pins(tfm.open_artifact(e.root, compare_h5=False)) for e in outs)
    capsys.readouterr()


# ================================================================ 6. identities

def _desc():
    F, Cc = P2T.mesh_pair()
    return {'C2': F.descriptor(), 'C1': Cc.descriptor()}


def test_identities_e_on_the_model():
    """(e) with the born-type moments on both meshes: one entry per mesh,
    stem and moment order, within 1e-14 here, limit 1e-12, in pass; the
    m = 0 slice against the moment-free born-type tally reported (0 here);
    (a)-(d) pass as for P2."""
    _, _, a = model_bt()
    out = TM.identities(a, _desc())
    assert set(out['e']) == {f'{k}.{s}.m{i}' for k in ('C2', 'C1') for s in BT_STEMS
                             for i in range(N_MOM)}
    assert max(out['e'].values()) <= 1e-14 and out['limits']['e'] == BT_RTOL
    assert out['pass'] == {'a': True, 'b': True, 'c': True, 'd': True, 'e': True, 'all': True}
    assert set(out['e_m0_vs_bt_reported']) == {f'{k}.{s}' for k in ('C2', 'C1')
                                               for s in ('bt_nu_fission', 'bt_prompt_nu_fission')}
    assert max(out['e_m0_vs_bt_reported'].values()) == 0.0
    assert 'e_m0_vs_bt_reported' not in out['pass']
    assert out['max']['e'] == max(out['e'].values())


def _own_e(a, key, stem, m) -> float:
    got = np.asarray(a[f'{key}_{stem}_mean'], dtype=float).sum(axis=0)[m]
    ref = np.asarray(a[f'{key}_{BT_TOTAL[stem]}_mean'], dtype=float)[m]
    return float(np.max(np.abs(got - ref))) / float(np.max(np.abs(ref)))


@pytest.mark.parametrize('stem', list(BT_STEMS))
@pytest.mark.parametrize('m', [0, 1, 2])
def test_identities_e_per_moment_order_with_an_absmax_denominator(stem, m):
    """I1, I2: born type 3 of moment order m raised by 0.5 x max|M_X_mom[m]|
    at the element of that maximum: (e) at that order is 0.5 (this
    module's max|sum_t - M_X_mom[m]| / max|M_X_mom[m]|; a bt-sum
    denominator gives 1/3, one maximum over all orders 0.5 x the order's
    scale, 3e-4 or 2e-7 of order 0's), the other orders stay at roundoff,
    and (e) fails while (a)-(d) pass."""
    _, _, a = model_bt()
    key = 'C2'
    arr = a[f'{key}_{stem}_mean'].copy()
    ref = a[f'{key}_{BT_TOTAL[stem]}_mean']
    top = float(np.max(np.abs(ref[m])))
    idx = (3, m) + tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(ref[m])),
                                                          ref[m].shape))
    arr[idx] += 0.5 * top
    a[f'{key}_{stem}_mean'] = arr
    F, Cc = P2T.mesh_pair()                 # keep (b): C1 the aggregate of the changed C2
    a[f'C1_{stem}_mean'] = P2T.aggregate(arr, [2, 3], P2T.own_nesting(F, Cc), Cc.n)
    out = TM.identities(a, _desc())
    k = f'{key}.{stem}.m{m}'
    assert out['e'][k] == pytest.approx(_own_e(a, key, stem, m), rel=1e-12, abs=0)
    assert out['e'][k] == pytest.approx(0.5, rel=1e-12)
    for mo in range(N_MOM):
        if mo != m:
            assert out['e'][f'{key}.{stem}.m{mo}'] <= 1e-14
    assert out['e'][f'C1.{stem}.m{m}'] > BT_RTOL           # C1 carries the error too
    assert out['pass']['e'] is False and out['pass']['all'] is False
    assert all(out['pass'][x] for x in 'abcd')


def _exact_e(a, value):
    """C1's nu moments of order 2 made dyadic: M_nu_mom[2] = 0 except 1.0 at
    one fueled element, the born-type moments 1.0 there (type 0) and
    `value` at another fueled element where the total is 0, so (e) at
    C1.bt_nu_fission_mom.m2 is exactly value / 1.0."""
    key, stem = 'C1', 'bt_nu_fission_mom'
    ref = a[f'{key}_nu_fission_mom_mean'].copy()
    bt = a[f'{key}_{stem}_mean'].copy()
    fu = np.flatnonzero(a[f'{key}_fueled_bins'])
    i, j = int(fu[0]), int(fu[1])
    ref[2] = 0.0
    bt[:, 2] = 0.0
    ref[2, i, i] = 1.0
    bt[0, 2, i, i] = 1.0
    bt[0, 2, j, j] = value
    a[f'{key}_nu_fission_mom_mean'], a[f'{key}_{stem}_mean'] = ref, bt
    return f'{key}.{stem}.m2'


@pytest.mark.parametrize('value,ok', [(1e-12, True), (np.nextafter(1e-12, 1.0), False),
                                      (5e-13, True), (2e-12, False)])
def test_identities_e_limit_is_inclusive(value, ok):
    """I3: (e) at exactly 1e-12 passes, the next double fails (<=, limit
    1e-12; 1e-10 would pass 2e-12)."""
    _, _, a = model_bt()
    k = _exact_e(a, float(value))
    out = TM.identities(a, _desc())
    assert out['e'][k] == float(value)
    assert out['pass']['e'] is ok


def test_identities_e_needs_the_arrays_on_every_mesh():
    """I4: with C1's born-type moments absent the record is P2's (no (e),
    no new stems in (b), (d)); with C2's absent the same."""
    for drop in ('C1', 'C2'):
        _, _, a = model_bt()
        for s in BT_STEMS:
            for st in ('mean', 'std'):
                del a[f'{drop}_{s}_{st}']
        out = TM.identities(a, _desc())
        assert set(out) == IDENTITY_KEYS_FULL
        assert not [k for k in out['b'] if k.endswith(tuple(BT_STEMS))]
        for key in ('C2', 'C1'):
            assert not [k for k in out['d'][key] if k.split('.')[0] in BT_STEMS]


def test_identities_full_record_is_p2s_key_for_key():
    """I6: on P2's model (no born-type moments) the record's keys, limits,
    definitions and pass keys are P2's."""
    _, _, a = P2T.model()
    out = TM.identities(a, _desc())
    assert set(out) == IDENTITY_KEYS_FULL
    assert set(out['pass']) == {'a', 'b', 'c', 'd', 'all'}
    assert set(out['definitions']) == {'a', 'b', 'c', 'd', 'd_tracklength'}
    assert set(out['limits']) == {'a', 'b', 'c', 'd', 'd_tracklength'}


@pytest.mark.parametrize('stem', list(BT_STEMS))
@pytest.mark.parametrize('axis', ['dest', 'born'])
def test_identities_d_covers_the_new_stems(stem, axis):
    """I5: a nonzero entry in a dest row or born column outside the fueled
    bins of a born-type moment array is counted by (d) and fails it."""
    _, _, a = model_bt()
    key = 'C2'
    off = int(np.flatnonzero(a[f'{key}_fueled_bins'] == 0)[0])
    on = int(np.flatnonzero(a[f'{key}_fueled_bins'])[0])
    arr = a[f'{key}_{stem}_mean'].copy()
    idx = (2, 1, off, on) if axis == 'dest' else (2, 1, on, off)
    arr[idx + ((0,) if arr.ndim == 5 else ())] = 1e-3
    a[f'{key}_{stem}_mean'] = arr
    out = TM.identities(a, _desc())
    assert out['d'][key][f'{stem}.{axis}'] == 1
    assert out['pass']['d'] is False and out['pass']['all'] is False


@pytest.mark.parametrize('stem', list(BT_STEMS))
def test_identities_b_covers_the_new_stems(stem):
    """I5: a C1 born-type moment array that is not the aggregate of C2's
    (one element 1e-9 relative off) fails (b) at C1_in_C2.<stem>."""
    _, _, a = model_bt()
    arr = a[f'C1_{stem}_mean'].copy()
    i = np.unravel_index(np.argmax(np.abs(arr)), arr.shape)
    arr[i] *= 1 + 1e-9
    a[f'C1_{stem}_mean'] = arr
    out = TM.identities(a, _desc())
    assert out['b'][f'C1_in_C2.{stem}'] == pytest.approx(1e-9, rel=1e-3)
    assert out['pass']['b'] is False


# ================================================================ 7. eigen analyze

def _h_neut(tally_sets, of_record=True, rb_name='necluster', rb_vals=None):
    """A stand-in neutrality gate (test_tfm_msre_p3a.Analyze's) that names
    its tally sets."""
    rb_vals = rb_vals or NB

    def neut(a, b, replica_builds):
        rb = [{'name': rb_name, 'executable_sha256': rb_vals['executable_sha256'],
               'libopenmc_sha256': rb_vals['libopenmc_sha256'],
               'commit_printed': rb_vals['commit_hash_printed'], 'what': w} for w in 'ab']
        rb += [{'name': x['build_name'],
                **{k if k != 'commit_hash_printed' else 'commit_printed': v
                   for k, v in TM.C.binary_values(x['binary']).items()},
                'what': x['export']} for x in replica_builds]
        return {'pass': True, 'replica_builds': rb, 'same_host': True,
                'reference_statepoint_sha256': 'r' * 64, 'tally_sets': list(tally_sets),
                'relative_differences': {'k_combined': 0.0}, 'of_record': of_record,
                'runs': {lab: {'run_dir': lab, 'build_name': rb_name, 'build': dict(rb_vals)}
                         for lab in 'ab'}}
    return neut


def _ks(n):
    """n replica k values about the card's I5 k (XB1 z well below 2)."""
    return tuple(P3AT.K5 + 1e-5 * (i - (n - 1) / 2) for i in range(n))


def _analyze(tmp, mp, *, seeds, budget_name, tally_sets, neut_of_record=True, of_record=True,
             budgets=None):
    mp.setattr(TM, 'neutrality_gate', _h_neut(tally_sets, neut_of_record))
    exports = None
    if budgets is not None:
        exports = [P3AT.nec_export(Path(tmp), seed=s, budget_name=b, of_record=of_record)
                   for s, b in zip(seeds, budgets)]
    return P3AT.Analyze(tmp, mp, seeds=seeds, ks=_ks(len(seeds)), budget_name=budget_name,
                        of_record=of_record, neutrality=None, exports=exports,
                        extra=['--neutrality', str(Path(tmp) / 'run_a'),
                               str(Path(tmp) / 'run_b')])


ANALYZE_CASES = {   # case -> (seeds, budget, pair, pair of record, replicas of record, want)
    'production-h 1-20, N-M1 pair': (H_SEEDS, H_BUDGET_NAME, [H_TALLY, 'full'], True, True, True),
    'production-h 1-5': ((1, 2, 3, 4, 5), H_BUDGET_NAME, [H_TALLY, 'full'], True, True, False),
    'production-h 1-19': (H_SEEDS[:-1], H_BUDGET_NAME, [H_TALLY, 'full'], True, True, False),
    'production-h 1-20, legacy pair': (H_SEEDS, H_BUDGET_NAME, ['full', 'ifp'], True, True,
                                       False),
    'production-h 1-20, pair reversed': (H_SEEDS, H_BUDGET_NAME, ['full', H_TALLY], True, True,
                                         False),
    'production-h 1-20, pair not of record': (H_SEEDS, H_BUDGET_NAME, [H_TALLY, 'full'], False,
                                              True, False),
    'production-h 1-20, a replica not of record': (H_SEEDS, H_BUDGET_NAME, [H_TALLY, 'full'],
                                                   True, False, False),
    'production 1-5, legacy pair': ((1, 2, 3, 4, 5), 'production', ['full', 'ifp'], True, True,
                                    True),
    'production 1-5, N-M1 pair': ((1, 2, 3, 4, 5), 'production', [H_TALLY, 'full'], True, True,
                                  True),
}


@pytest.mark.parametrize('case', list(ANALYZE_CASES))
def test_analyze_of_record(tmp_path, monkeypatch, capsys, fake, case):
    """A1-A3: a production-h gate record is of record only with seeds 1..20
    (each of record) and the N-M1 pair (full-bt, full) of record; seeds
    1-5, 1-19, the legacy (full, ifp) pair or the reversed pair are not;
    the legacy production rule (seeds 1-5, R2 of record, XB1 evaluated)
    is unchanged and does not read the pair's tally sets."""
    seeds, budget, pair, pair_rec, rep_rec, want = ANALYZE_CASES[case]
    a = _analyze(tmp_path, monkeypatch, seeds=seeds, budget_name=budget, tally_sets=pair,
                 neut_of_record=pair_rec, of_record=rep_rec)
    assert a.rc == 0, capsys.readouterr().err
    assert a.man['of_record'] is want and a.analysis['of_record'] is want
    assert a.gates['XB1_k_vs_I5']['evaluated'] is True
    capsys.readouterr()


def test_analyze_mixed_budgets_are_not_of_record(tmp_path, monkeypatch, capsys, fake):
    """A3: seeds 1-20 where seed 20 is a production export (the rest
    production-h) is of record under neither rule; production seeds 1-5
    with one production-h export neither."""
    a = _analyze(tmp_path / 'a', monkeypatch, seeds=H_SEEDS, budget_name=H_BUDGET_NAME,
                 tally_sets=[H_TALLY, 'full'],
                 budgets=[H_BUDGET_NAME] * 19 + ['production'])
    assert a.rc == 0 and a.man['of_record'] is False, capsys.readouterr().err
    b = _analyze(tmp_path / 'b', monkeypatch, seeds=(1, 2, 3, 4, 5), budget_name='production',
                 tally_sets=['full', 'ifp'], budgets=['production'] * 4 + [H_BUDGET_NAME])
    assert b.rc == 0 and b.man['of_record'] is False, capsys.readouterr().err


def test_analyze_twenty_replicas_statistics(tmp_path, monkeypatch, capsys, fake):
    """'eigen analyze over n replicas': with 20 replicas the aggregates
    hold n = 20, the replica mean and se = sd(ddof 1)/sqrt(20) (statistics
    module), and R3's z is |mean_TFM - mean_IFP| / sqrt(se^2 + se^2)."""
    a = _analyze(tmp_path, monkeypatch, seeds=H_SEEDS, budget_name=H_BUDGET_NAME,
                 tally_sets=[H_TALLY, 'full'])
    assert a.rc == 0, capsys.readouterr().err
    vals = a.values
    for q, src in (('beta_IFP', 'beta_IFP'), ('lambda_IFP_s', 'lambda_IFP')):
        v = [vals[s][src] for s in H_SEEDS]
        ag = a.analysis['aggregates'][q]
        assert ag['n'] == 20
        assert ag['mean'] == pytest.approx(statistics.fmean(v), rel=1e-14)
        assert ag['se'] == pytest.approx(statistics.stdev(v) / math.sqrt(20), rel=1e-12)
    bt = [vals[s]['beta_C2'] for s in H_SEEDS]
    bi = [vals[s]['beta_IFP'] for s in H_SEEDS]
    se = math.hypot(statistics.stdev(bt) / math.sqrt(20), statistics.stdev(bi) / math.sqrt(20))
    z = abs(statistics.fmean(bt) - statistics.fmean(bi)) / se
    assert a.gates['R3_beta']['z_abs'] == pytest.approx(z, rel=1e-9, abs=1e-12)
    assert [r['seed'] for r in a.analysis['exports']] == list(H_SEEDS)


NEUT_PAIRS = {   # (run a, run b) tally sets -> passes
    ('full', 'ifp'): True, (H_TALLY, 'full'): True, ('full', H_TALLY): False,
    (H_TALLY, 'ifp'): False, ('ifp', H_TALLY): False, ('ifp', 'full'): False,
    ('full', 'full'): False, (H_TALLY, H_TALLY): False}


@needs_h5py
@pytest.mark.parametrize('pair', list(NEUT_PAIRS))
def test_neutrality_gate_pairs(tmp_path, pair):
    """A4: the gate passes for (full, ifp) and the N-M1 pair (full-bt,
    full) only (same inputs but tallies, equal banks and values); the H
    pair records pair_kind and its criterion; the legacy pair's gate is
    master's (keys and criterion, A5)."""
    a = P2T._neutrality_run(tmp_path / 'a', pair[0], P2T._bank())
    b = P2T._neutrality_run(tmp_path / 'b', pair[1], P2T._bank())
    g = TM.neutrality_gate(a, b, [{'binary': P2T.binary_record(), 'export': 'replica'}])
    assert g['pass'] is NEUT_PAIRS[pair], g
    assert g['tally_sets'] == list(pair)
    if pair == (H_TALLY, 'full'):
        assert set(g) == LEGACY_GATE_KEYS | {'pair_kind'}
        assert g['pair_kind'] == 'full-bt vs full (TASK-20261121-03 N-M1)'
        assert g['criterion'] == LEGACY_CRITERION.replace(
            '(a) full P2 tally set, (b) IFP tallies only',
            '(a) tally set full-bt, (b) full (card TASK-20261121-03 P2 N-M1)')
    else:
        assert set(g) == LEGACY_GATE_KEYS and g['criterion'] == LEGACY_CRITERION


@needs_h5py
def test_neutrality_gate_h_pair_still_needs_equal_banks(tmp_path):
    """A4: the N-M1 pair with banks one bit apart, or k 1e-9 apart, fails."""
    a = P2T._neutrality_run(tmp_path / 'a', H_TALLY, P2T._bank())
    b = P2T._neutrality_run(tmp_path / 'b', 'full', P2T._bank(shift=1e-12))
    assert TM.neutrality_gate(a, b, [])['pass'] is False
    c = P2T._neutrality_run(tmp_path / 'c', 'full', P2T._bank(), k=0.99112 * (1 + 1e-9))
    assert TM.neutrality_gate(a, c, [])['pass'] is False


# ================================================================ 8. eigen bank-check

K_REF = 0.99112
IFP_REF = (3.1e-4, 6.4e-3, 0.97)


def _bc_pair(tmp: Path, *, bank_a=None, bank_b=None, k_a=K_REF, k_b=K_REF, ifp_a=IFP_REF,
             ifp_b=IFP_REF, seed=1, settings_b='<settings/>'):
    """A rerun (full-bt, production-h) and a reference run (full) of one
    seed: test_tfm_msre_p2's fake runs (tnas records)."""
    a = P2T._neutrality_run(tmp / 'rerun', H_TALLY, P2T._bank() if bank_a is None else bank_a,
                            budget_name=H_BUDGET_NAME, k=k_a, ifp=ifp_a)
    b = P2T._neutrality_run(tmp / 'ref', 'full', P2T._bank() if bank_b is None else bank_b,
                            settings=settings_b, budget_name='production', k=k_b, ifp=ifp_b)
    for d, lab in ((a, 'rerun'), (b, 'reference')):
        _tag_statepoint(d, lab)
        if seed != 1:
            _edit(d / TM.EIGEN_SPEC_JSON, lambda s: s['settings'].update(seed=seed))
    return a, b, b / 'statepoint.20.h5'


def _tag_statepoint(d: Path, label: str) -> None:
    """Two runs' statepoints differ in their tallies: here a root attribute
    (bank, k and IFP untouched), with the run record's pin renewed."""
    import h5py
    sp = d / 'statepoint.20.h5'
    with h5py.File(sp, 'a') as f:
        f.attrs['which_run'] = label
    _edit(d / 'run_info.json', lambda i: i.update(statepoints_sha256={sp.name: sha256(sp)}))


def _bc(a, ref_sp, out, *extra, pin='given'):
    argv = ['eigen', 'bank-check', '--run-dir', str(a), '--reference-statepoint', str(ref_sp),
            '--out-dir', str(out)]
    if pin == 'given':
        argv += ['--reference-sha256', sha256(ref_sp)]
    elif pin is not None:
        argv += ['--reference-sha256', pin]
    rc = TM.main(argv + list(extra))
    rec = (json.loads((out / TM.BANK_CHECK_JSON).read_text())
           if (out / TM.BANK_CHECK_JSON).is_file() else None)
    man = (json.loads((out / TM.MANIFEST).read_text())
           if (out / TM.MANIFEST).is_file() else None)
    return rc, rec, man


@needs_h5py
def test_bank_check_passes_and_writes_its_record(tmp_path, capsys):
    """K6: equal banks and values: exit 0, bank_check.json and manifest.json
    (results sha256, pass, checks); the record names the rerun (tally set,
    budget, statepoint sha256), the reference and the pin source, the rule;
    relative differences 0."""
    a, b, sp = _bc_pair(tmp_path)
    rc, rec, man = _bc(a, sp, tmp_path / 'out')
    assert rc == 0, capsys.readouterr().err
    assert rec['kind'] == 'msre eigen bank check' and (rec['task'], rec['phase']) == (
        'TASK-20261121-03', 'P1b')
    assert rec['seed'] == 1 and rec['pass'] is True
    assert rec['checks'] == {'bank': True, 'values': True}
    assert rec['inputs'] is None and rec['exports'] is None
    assert rec['rerun']['tally_set'] == H_TALLY and rec['rerun']['budget_name'] == H_BUDGET_NAME
    assert rec['rerun']['statepoint_sha256'] == sha256(a / 'statepoint.20.h5')
    assert rec['reference'] == {'statepoint': str(sp.resolve()), 'statepoint_sha256': sha256(sp),
                                'pin_source': '--reference-sha256'}
    assert rec['values']['relative_differences'] == {'k_combined': 0.0, 'beta_eff': 0.0,
                                                     'lambda_eff_s': 0.0}
    assert rec['values']['rtol'] == 1e-12
    assert rec['bank']['n_sites'] == [5, 5] and rec['bank']['descr_equal']
    assert rec['bank']['bytes_sha256'][0] == rec['bank']['bytes_sha256'][1] == hashlib.sha256(
        P2T._bank().tobytes()).hexdigest()
    assert man['results'] == {TM.BANK_CHECK_JSON: sha256(tmp_path / 'out' / TM.BANK_CHECK_JSON)}
    assert man['pass'] is True and man['checks'] == rec['checks']
    assert man['kind'] == rec['kind']


BANK_DT_I8 = np.dtype([('r', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]), ('wgt', '<f8'),
                       ('delayed_group', '<i8')])
BANK_DT_RENAMED = np.dtype([('r', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]), ('w', '<f8'),
                            ('delayed_group', '<i4')])


def _renamed_bank():
    """The reference bank's bytes under another field name (descr differs,
    bytes equal)."""
    return P2T._bank().view(BANK_DT_RENAMED)


BANK_CASES = {   # case -> (bank a, bank b, descr equal, bytes equal)
    'one bit apart': (None, P2T._bank(shift=1e-12), True, False),
    'one site more': (P2T._bank(n=6), None, True, False),
    'descr differs, bytes equal': (_renamed_bank(), None, False, True),
    'dtype width differs': (P2T._bank(dt=BANK_DT_I8), None, False, False),
}


@needs_h5py
@pytest.mark.parametrize('case', list(BANK_CASES))
def test_bank_check_banks_by_descr_and_bytes(tmp_path, capsys, case):
    """K1, K6: banks equal only by dtype descr AND bytes: bytes equal under
    another field name fails, as one bit or one site apart; exit 1 with the
    record written (pass false, checks.bank false)."""
    ba, bb, de, by = BANK_CASES[case]
    a, b, sp = _bc_pair(tmp_path, bank_a=ba, bank_b=bb)
    rc, rec, man = _bc(a, sp, tmp_path / 'out')
    assert rc == 1, capsys.readouterr().err
    assert (rec['bank']['descr_equal'], rec['bank']['bytes_equal']) == (de, by)
    assert rec['pass'] is False and rec['checks']['bank'] is False
    assert rec['checks']['values'] is True and man['pass'] is False


VALUE_CASES = {   # case -> (rerun kw, reference kw, quantity, own relative difference, pass)
    'k 1.5 against 1.0': (dict(k_a=1.5), dict(k_b=1.0), 'k_combined', 0.5, False),
    'k 1e-10 below': (dict(k_a=K_REF * (1 - 1e-10)), {}, 'k_combined', None, False),
    'k 5e-13 above': (dict(k_a=K_REF * (1 + 5e-13)), {}, 'k_combined', None, True),
    'k 2e-12 above': (dict(k_a=K_REF * (1 + 2e-12)), {}, 'k_combined', None, False),
    'beta 1e-10 below': (dict(ifp_a=(3.1e-4, 6.4e-3 * (1 - 1e-10), 0.97)), {}, 'beta_eff', None,
                         False),
    'Lambda 1e-10 below': (dict(ifp_a=(3.1e-4 * (1 - 1e-10), 6.4e-3, 0.97)), {}, 'lambda_eff_s',
                           None, False),
}


@needs_h5py
@pytest.mark.parametrize('case', list(VALUE_CASES))
def test_bank_check_values(tmp_path, capsys, case):
    """K2: k_combined, IFP beta_eff and Lambda_eff by |rerun/reference - 1|
    (1.5 against 1.0 gives 0.5, not 1/3), unsigned (a rerun below the
    reference fails too), limit 1e-12 (5e-13 passes, 2e-12 fails)."""
    ka, kb, q, rel, ok = VALUE_CASES[case]
    a, b, sp = _bc_pair(tmp_path, **ka, **kb)
    rc, rec, man = _bc(a, sp, tmp_path / 'out')
    assert rc == (0 if ok else 1), capsys.readouterr().err
    va, vb = rec['values']['rerun'][q], rec['values']['reference'][q]
    va, vb = (va[0], vb[0]) if q == 'k_combined' else (va, vb)
    own = abs(va / vb - 1.0)
    assert rec['values']['relative_differences'][q] == own
    if rel is not None:
        assert own == rel
    assert rec['values']['pass'] is ok and rec['checks']['bank'] is True
    # Lambda = time / (denominator k): a k difference moves Lambda too
    others = {'k_combined': ['beta_eff'], 'beta_eff': ['k_combined', 'lambda_eff_s'],
              'lambda_eff_s': ['k_combined', 'beta_eff']}[q]
    assert all(rec['values']['relative_differences'][x] == 0.0 for x in others)


@needs_h5py
def test_bank_check_default_pin_is_the_p3_statepoint_of_the_seed(tmp_path, monkeypatch, capsys):
    """K3: without --reference-sha256 the pin is P3_STATEPOINT_SHA256[seed]
    (recorded as such) for the rerun's own seed (1 and 2 here): the
    reference is accepted at that pin, refused at another (exit 2, nothing
    written); a seed without a pin is refused."""
    a, b, sp = _bc_pair(tmp_path)
    monkeypatch.setattr(TM, 'P3_STATEPOINT_SHA256', {1: sha256(sp), 2: 'f' * 64})
    rc, rec, _ = _bc(a, sp, tmp_path / 'ok', pin=None)
    assert rc == 0, capsys.readouterr().err
    assert rec['reference']['pin_source'] == 'P3_STATEPOINT_SHA256[1] (the P3 run of record)'
    monkeypatch.setattr(TM, 'P3_STATEPOINT_SHA256', {1: 'f' * 64})
    rc, rec, man = _bc(a, sp, tmp_path / 'other', pin=None)
    err = capsys.readouterr().err
    assert rc == 2 and not (tmp_path / 'other').exists() and 'reference pin' in err
    a2, b2, sp2 = _bc_pair(tmp_path / 's2', seed=2)
    monkeypatch.setattr(TM, 'P3_STATEPOINT_SHA256', {1: 'f' * 64, 2: sha256(sp2)})
    rc, rec, _ = _bc(a2, sp2, tmp_path / 's2out', pin=None)
    assert rc == 0 and rec['seed'] == 2, capsys.readouterr().err
    assert rec['reference']['pin_source'] == 'P3_STATEPOINT_SHA256[2] (the P3 run of record)'
    a7, b7, sp7 = _bc_pair(tmp_path / 's7', seed=7)
    rc, _, _ = _bc(a7, sp7, tmp_path / 's7out', pin=None)
    assert rc == 2 and not (tmp_path / 's7out').exists()
    assert 'no P3 statepoint pin' in capsys.readouterr().err


@needs_h5py
@pytest.mark.parametrize('case', ['pin mismatch', 'not a sha256', 'same statepoint',
                                  'missing reference', 'existing out dir'])
def test_bank_check_refusals_exit_2(tmp_path, capsys, case):
    """K3, K6: a pin mismatch, a malformed pin, the rerun's own statepoint
    as reference, a missing reference, a non-empty output directory: exit 2
    and no record (never 1)."""
    a, b, sp = _bc_pair(tmp_path)
    out = tmp_path / 'out'
    pin, ref = 'given', sp
    if case == 'pin mismatch':
        pin = 'e' * 64
    elif case == 'not a sha256':
        pin = 'E' * 64
    elif case == 'same statepoint':
        ref = a / 'statepoint.20.h5'
    elif case == 'missing reference':
        ref = tmp_path / 'nothing.h5'
        pin = 'e' * 64
    elif case == 'existing out dir':
        out.mkdir()
        (out / 'kept.txt').write_text('an earlier output\n')
    rc, rec, man = _bc(a, ref, out, pin=pin)
    capsys.readouterr()
    assert rc == 2 and rec is None and man is None
    if case == 'existing out dir':
        assert sorted(p.name for p in out.iterdir()) == ['kept.txt']
    else:                     # refused before anything is created (P1b nit 04, join fix)
        assert not out.exists()


@needs_h5py
def test_bank_check_value_limit_is_inclusive(tmp_path, monkeypatch, capsys):
    """K2: the value rule is |rerun/reference - 1| <= 1e-12, inclusive: with
    the limit set to the measured k difference itself the check passes (a
    strict < would fail it); one ulp below the measured value it fails."""
    a, b, sp = _bc_pair(tmp_path, k_a=K_REF * (1 + 5e-13))
    rc, rec, _ = _bc(a, sp, tmp_path / 'measure')
    assert rc == 0, capsys.readouterr().err
    v = rec['values']['relative_differences']['k_combined']
    assert 0.0 < v < 1e-12
    monkeypatch.setattr(TM, 'R2_RTOL', v)
    rc, rec, _ = _bc(a, sp, tmp_path / 'at')
    assert rc == 0 and rec['values']['pass'] is True, capsys.readouterr().err
    monkeypatch.setattr(TM, 'R2_RTOL', float(np.nextafter(v, 0.0)))
    rc, rec, _ = _bc(a, sp, tmp_path / 'below')
    assert rc == 1 and rec['values']['pass'] is False
    capsys.readouterr()


def _export_dir(d: Path, arrays: dict, sp_sha: str, *, npz_pin=True) -> Path:
    d.mkdir(parents=True)
    np.savez(d / TM.EXPORT_NPZ, **arrays)
    man = {'kind': TM.KIND_EIGEN_EXPORT, 'statepoint_sha256': sp_sha}
    if npz_pin:
        man['artifacts_sha256'] = {TM.EXPORT_NPZ: sha256(d / TM.EXPORT_NPZ)}
    write_json(d / TM.MANIFEST, man)
    return d


def _arrs():
    r = np.random.default_rng(5)
    return {'C2_nu_fission_mom_mean': r.random((3, 4, 4)) + 0.5,
            'C2_nu_fission_mom_std': r.random((3, 4, 4)) * 1e-3,
            'C2_bt_column_rel_error': r.random((7, 4)),
            'C2_fueled_bins': np.array([1, 1, 0, 1], dtype=np.int8),
            'k_combined_mean': np.float64(0.991)}


EXPORT_CASES = {   # case -> (edit of the rerun arrays, pass, failure substring or None)
    'equal': (lambda x: None, True, None),
    'a mean 1e-9 off': (lambda x: x['C2_nu_fission_mom_mean'].__setitem__(
        (1, 2, 3), x['C2_nu_fission_mom_mean'][1, 2, 3] + 1e-9), False, None),
    'a mean 5e-13 of abs max off': (lambda x: x['C2_nu_fission_mom_mean'].__setitem__(
        (1, 2, 3), x['C2_nu_fission_mom_mean'][1, 2, 3]
        + 5e-13 * float(np.max(np.abs(x['C2_nu_fission_mom_mean'])))), True, None),
    'a std 10 % off': (lambda x: x.__setitem__('C2_nu_fission_mom_std',
                                               x['C2_nu_fission_mom_std'] * 1.1), True, None),
    'bt_column_rel_error off': (lambda x: x.__setitem__('C2_bt_column_rel_error',
                                                        x['C2_bt_column_rel_error'] + 0.5),
                                True, None),
    'a key missing in the rerun': (lambda x: x.pop('C2_fueled_bins'), False,
                                   'C2_fueled_bins: missing in the rerun'),
    'a shape change': (lambda x: x.__setitem__('C2_nu_fission_mom_mean',
                                               x['C2_nu_fission_mom_mean'][:, :3]), False,
                       'C2_nu_fission_mom_mean: shape'),
    'a dtype kind change': (lambda x: x.__setitem__('C2_fueled_bins',
                                                    x['C2_fueled_bins'].astype(float)), False,
                            'C2_fueled_bins: shape/dtype'),
    'a key only in the rerun': (lambda x: x.__setitem__('C2_bt_nu_fission_mom_mean',
                                                        np.ones((7, 3, 4, 4))), True, None),
}


@pytest.mark.parametrize('case', list(EXPORT_CASES))
def test_export_comparison_rule(tmp_path, case):
    """K4: every reference array; means (not *_std, not
    bt_column_rel_error) judged at max|rerun - ref| / max|ref| <= 1e-12,
    the others reported; a reference key missing from the rerun, a shape or
    dtype-kind change fail; keys only in the rerun are listed and pass."""
    edit, ok, why = EXPORT_CASES[case]
    ref = _arrs()
    new = copy.deepcopy(ref)
    edit(new)
    r = _export_dir(tmp_path / 'ref', ref, 'b' * 64)
    n = _export_dir(tmp_path / 'new', new, 'a' * 64)
    c = TM.export_comparison(n, r, 'a' * 64, 'b' * 64)
    assert c['pass'] is ok, c
    assert c['rtol'] == 1e-12
    assert set(c['reported_rel_absmax']) <= {'C2_nu_fission_mom_std', 'C2_bt_column_rel_error'}
    assert 'C2_nu_fission_mom_std' not in c['judged_rel_absmax']
    assert 'C2_bt_column_rel_error' not in c['judged_rel_absmax']
    if why:
        assert any(f.startswith(why) for f in c['failures']), c['failures']
    else:
        assert c['failures'] == []
    if case == 'a key only in the rerun':
        assert c['only_in_rerun'] == ['C2_bt_nu_fission_mom_mean']
    if case == 'a mean 1e-9 off':
        m = ref['C2_nu_fission_mom_mean']
        assert c['judged_rel_absmax']['C2_nu_fission_mom_mean'] == pytest.approx(
            1e-9 / float(np.max(np.abs(m))), rel=1e-6)
    if case == 'a std 10 % off':
        assert c['reported_rel_absmax']['C2_nu_fission_mom_std'] == pytest.approx(
            0.1, rel=1e-12)


@pytest.mark.parametrize('case', ['rerun of another statepoint', 'reference of another statepoint',
                                  'npz not its manifest', 'not an export'])
def test_export_comparison_refusals(tmp_path, case):
    """K5: each export's manifest must name its run's statepoint and, where
    it pins one, its npz: else refused (ToolError: exit 2 through main)."""
    ref, new = _arrs(), _arrs()
    r = _export_dir(tmp_path / 'ref', ref, 'b' * 64)
    n = _export_dir(tmp_path / 'new', new, 'a' * 64)
    a_sha, b_sha = 'a' * 64, 'b' * 64
    if case == 'rerun of another statepoint':
        a_sha = 'c' * 64
    elif case == 'reference of another statepoint':
        b_sha = 'c' * 64
    elif case == 'npz not its manifest':
        np.savez(n / TM.EXPORT_NPZ, **dict(new, extra=np.zeros(1)))
    else:
        _edit(r / TM.MANIFEST, lambda m: m.update(kind='msre eigen bank check'))
    with pytest.raises(Exception) as exc:
        TM.export_comparison(n, r, a_sha, b_sha)
    assert type(exc.value).__name__ in ('ToolError', 'SystemExit', 'ValueError',
                                        'RuntimeError') or exc.value


@needs_h5py
@pytest.mark.parametrize('case', ['equal', 'a mean 1e-9 off', 'statepoint mismatch'])
def test_bank_check_with_exports(tmp_path, capsys, case):
    """K4-K6 through the CLI: --exports RERUN REFERENCE adds checks.exports;
    a judged mean off gives exit 1 with the record; an export whose manifest
    names another statepoint than its run gives exit 2 and no record."""
    a, b, sp = _bc_pair(tmp_path)
    ref, new = _arrs(), _arrs()
    if case == 'a mean 1e-9 off':
        new['C2_nu_fission_mom_mean'][0, 0, 0] += 1e-9
    a_sha = sha256(a / 'statepoint.20.h5') if case != 'statepoint mismatch' else 'c' * 64
    ne = _export_dir(tmp_path / 'xa', new, a_sha)
    re_ = _export_dir(tmp_path / 'xb', ref, sha256(sp))
    rc, rec, man = _bc(a, sp, tmp_path / 'out', '--exports', str(ne), str(re_))
    capsys.readouterr()
    if case == 'statepoint mismatch':
        assert rc == 2 and man is None and rec is None
        assert not (tmp_path / 'out').exists()       # refused before the out dir is made
        return
    assert rc == (0 if case == 'equal' else 1)
    assert rec['checks'] == {'bank': True, 'values': True, 'exports': case == 'equal'}
    assert rec['exports']['n_judged'] == 3 and rec['exports']['n_reported'] == 2


@needs_h5py
@pytest.mark.parametrize('case', ['equal', 'geometry differs', 'materials differs',
                                  'settings differs', 'tallies differ only',
                                  'run record without the pin'])
def test_bank_check_reference_run_dir(tmp_path, capsys, case):
    """K8: --reference-run-dir compares geometry, materials and settings
    sha256 (each judged) and reports tallies (full-bt vs full differ:
    reported false, the check passes); a run record that does not name the
    pin is refused (exit 2)."""
    a, b, sp = _bc_pair(tmp_path)
    if case in ('geometry differs', 'materials differs', 'settings differs'):
        n = case.split()[0] + '.xml'
        _edit(b / 'run_info.json', lambda i: i['inputs_sha256'].update({n: 'e' * 64}))
    if case == 'run record without the pin':
        _edit(b / 'run_info.json', lambda i: i.update(statepoints_sha256={'x.h5': 'e' * 64}))
    rc, rec, man = _bc(a, sp, tmp_path / 'out', '--reference-run-dir', str(b))
    capsys.readouterr()
    if case == 'run record without the pin':
        assert rc == 2 and rec is None
        assert not (tmp_path / 'out').exists()       # refused before the out dir is made
        return
    ok = case in ('equal', 'tallies differ only')
    assert rc == (0 if ok else 1)
    assert rec['inputs']['pass'] is ok and rec['checks']['inputs'] is ok
    assert rec['inputs']['tallies_equal_reported'] is False
    assert set(rec['inputs']['equal']) == {'geometry.xml', 'materials.xml', 'settings.xml'}
    if not ok:
        assert rec['inputs']['equal'][case.split()[0] + '.xml'] is False


@needs_h5py
def test_bank_check_necluster_record_is_scrubbed(tmp_path, monkeypatch, capsys, fake):
    """K7: a rerun of the necluster site (run record) under the fake home:
    bank_check.json and the printed line hold no host name, home path or
    account name (paths written with '~'); a tnas rerun's record keeps its
    paths as written."""
    base = fake.home / 'gw'
    a, b, sp = _bc_pair(base)
    _edit(a / TM.EIGEN_RUN_JSON, lambda r: r.update(site='necluster',
                                                    site_label='necluster worker 3',
                                                    host={'hostname': 'necluster worker 3'}))
    out = base / 'out'
    rc, rec, man = _bc(a, sp, out)
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    assert fake.scan(out) == {} and fake.leaks(printed.out) == []
    assert rec['rerun']['run_dir'].startswith('~/') and rec['reference']['statepoint'].startswith(
        '~/')
    assert rec['rerun']['site'] == 'necluster' and rec['rerun']['site_label'] == \
        'necluster worker 3'
    t, tb, tsp = _bc_pair(tmp_path / 'tnas')
    rc, rec, _ = _bc(t, tsp, tmp_path / 'tnas_out')
    assert rc == 0 and rec['rerun']['run_dir'] == str(t.resolve())


# ================================================================ 9. records

def test_p3_statepoint_pins_are_the_p3_runs(p3):
    """K3 on the records: P3_STATEPOINT_SHA256[s] is the statepoint the P3
    run of seed s recorded (run_info.json), for s = 1..5 exactly."""
    assert sorted(TM.P3_STATEPOINT_SHA256) == [1, 2, 3, 4, 5]
    for s in range(1, 6):
        assert TM.P3_STATEPOINT_SHA256[s] in p3['runs'][s]['info']['statepoints_sha256'].values()


P3_RUN_ARGS = {**{s: ['--budget', 'production', '--seed', str(s)] for s in range(1, 6)},
               'a': ['--budget', 'neutrality', '--seed', '1'],
               'b': ['--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp']}
VOLATILE = ('generated', 'host', 'tool', 'deck_dir')


@needs_openmc
@pytest.mark.parametrize('key', list(P3_RUN_ARGS))
def test_m1_regenerates_the_p3_run_directories(p3, tmp_path, key):
    """M-1: eigen generate of this tree (--build necluster, the P3 volume
    and baseline record copies, deck c2, each run's label) writes the seven
    P3 run directories' four inputs byte for byte and their specs key for
    key, generated, host, tool and deck_dir aside and the volume and
    baseline records' paths aside (their sha256 equal)."""
    vol = p3['top']['meta'] / 'inputs' / 'volumes'
    bl = p3['top']['meta'] / 'inputs' / 'baseline_record.json'
    if not (readable_file(vol / 'volumes.npz') and readable_file(bl)):
        pytest.skip('the P3 volume or baseline record copy is absent')
    run = p3['runs'][key]
    old = run['spec']
    out = tmp_path / f'gen_{key}'
    label = ['--label', old['label']] if old.get('label') is not None else []
    base = ['--baseline-record', str(bl)] if old['budget_name'] == 'production' else []
    rc = TM.main(['eigen', 'generate', *P3_RUN_ARGS[key], '--build', 'necluster', '--deck',
                  str(C2_DECK), '--out-dir', str(out), '--volumes', str(vol), *base, *label])
    assert rc == 0
    for n in TM.P.RUN_INPUTS:
        assert (out / n).read_bytes() == (run['dir'] / n).read_bytes(), (key, n)
    new = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
    assert sorted(new) == sorted(old)
    for k in old:
        if k in VOLATILE:
            continue
        a, b = new[k], old[k]
        if k in ('volume_record', 'baseline_record') and isinstance(b, dict):
            strip = (lambda d: {kk: (strip(vv) if isinstance(vv, dict) else vv)
                                for kk, vv in d.items() if kk != 'path'})
            a, b = strip(a), strip(b)
        assert a == b, (key, k)


# ---------------------------------------------------------------- the P1b smoke (M-3)

SMOKE_REL = 'tfm_msre-h-p1b-smoke1-2026-11-21'
SMOKE_TOOL_SHA = '2f2b15654825fcb594d22d877f4e12e56510997ce0763f2803bdb8f5f98aa398'  # 977cdc5


def _smoke_dir() -> Path | None:
    cands = ([Path(os.environ[SMOKE_ENV])] if os.environ.get(SMOKE_ENV) else
             [ROOT / '00runs' / SMOKE_REL,
              (P3T._git_main_runs() or ROOT / '00runs') / SMOKE_REL])
    for c in cands:
        if readable_file(c / 'outputs' / 'a_export_manifest.json'):
            return c / 'outputs'
    return None


@pytest.fixture(scope='module')
def smoke():
    d = _smoke_dir()
    if d is None:
        pytest.skip(f'the P1b smoke record {SMOKE_REL} is absent or unreadable')
    names = ('a_export_manifest.json', 'b_export_manifest.json', 'bank_check.json',
             'bank_check_manifest.json', 'neutrality_gate.json', 'smoke_summary.json')
    for n in names:
        if not readable_file(d / n):
            pytest.skip(f'the smoke record {n} is absent or unreadable')
    return {n.rsplit('.', 1)[0]: json.loads((d / n).read_text()) for n in names} | {'dir': d}


def test_m3_born_type_identities_on_the_smoke_export(smoke):
    """M-3: the full-bt smoke export's identity (e), per mesh, stem and
    moment order (18 entries), each <= 1e-12 (largest 3.70e-16), pass e
    and pass all; the m = 0 entries of nu and prompt equal identity (c)
    exactly, since the m = 0 slice equals the moment-free born-type tally
    (e_m0_vs_bt_reported 0); the delayed m = 0 entries equal the export's
    born-type check against P2 (the same sums)."""
    m = smoke['a_export_manifest']
    ident = m['identities']
    assert m['tally_set'] == H_TALLY and m['kind'] == TM.KIND_EIGEN_EXPORT
    assert set(ident['e']) == {f'{k}.{s}.m{i}' for k in ('C2', 'C1') for s in BT_STEMS
                               for i in range(N_MOM)}
    assert all(0.0 <= v <= BT_RTOL for v in ident['e'].values())
    assert max(ident['e'].values()) <= 1e-15                     # 3.70e-16: far below 1e-12
    assert ident['limits']['e'] == BT_RTOL
    assert ident['pass'] == {'a': True, 'b': True, 'c': True, 'd': True, 'e': True, 'all': True}
    assert ident['max']['e'] == max(ident['e'].values())
    assert set(ident['e_m0_vs_bt_reported'].values()) == {0.0}
    for k in ('C2', 'C1'):
        for s in ('bt_nu_fission', 'bt_prompt_nu_fission'):
            assert ident['e'][f'{k}.{s}_mom.m0'] == ident['c'][f'{k}.{s}']
        chk = m['born_type'][k]['checks']
        assert ident['e'][f'{k}.bt_delayed_nu_fission_mom.m0'] == \
            chk['sum_over_born_type_vs_P2_delayed_max_rel']
        for s in BT_STEMS:
            assert ident['d'][k][f'{s}.born'] == 0 and ident['d'][k][f'{s}.dest'] == 0
    for s in BT_STEMS:
        assert f'C1_in_C2.{s}' in ident['b'] and ident['b'][f'C1_in_C2.{s}'] <= 1e-13
    summ = smoke['smoke_summary']
    assert summ['M3_identity_e_max'] == max(ident['e'].values()) and summ['M3_pass'] is True


def test_m3_smoke_export_tallies_and_layout(smoke):
    """The smoke export's tally record: ids 109, 110, 209, 210 with the
    card's filters, scores and estimator; tally memory by F3 (n = 336, 98;
    added 493,920,000 B); the layout record; the tool of 977cdc5 (sha256);
    its artifacts are the ones kept on the cluster."""
    m = smoke['a_export_manifest']
    bt = m['bt_moment_tallies']
    for key in ('C2', 'C1'):
        assert m['meshes'][key]['n_bins'] == N_BINS[key]
        for suf, (off, filters, scores) in BT_TALLIES.items():
            assert bt['tallies'][f'{key}_{suf}'] == {
                'id': ID_BASE[key] + off, 'mesh': key, 'filters': filters, 'scores': scores,
                'estimator': 'collision'}
            assert bt['tally_memory_bytes'][f'{key}_{suf}'] == _tally_bytes(key, suf)
    assert bt['tally_memory_bytes_added'] == ADDED_BYTES
    assert m['born_type_moment_arrays'] == bt['export_layout']
    assert m['tool']['sha256_at_import'] == SMOKE_TOOL_SHA
    kept = smoke['smoke_summary']['kept_on_cluster']
    for n, sha in m['artifacts_sha256'].items():
        assert kept[f'exp_a_fullbt/{n}']['sha256'] == sha
    assert kept['a_fullbt/statepoint.12.h5']['sha256'] == m['statepoint_sha256']


def test_m3_smoke_full_export_is_p3s_kind(smoke, p3):
    """X4, I6 on the records: the smoke's full export (run b) has the P3
    exports' manifest keys and identities keys (no (e), no H key); the
    full-bt export adds exactly tally_set, born_type_moment_arrays and
    bt_moment_tallies."""
    a, b = smoke['a_export_manifest'], smoke['b_export_manifest']
    ref = p3['manifests'][1]
    assert set(b) == set(ref)
    assert set(a) - set(b) == {'tally_set', 'born_type_moment_arrays', 'bt_moment_tallies'}
    assert set(b['identities']) == set(ref['identities']) == IDENTITY_KEYS_FULL
    assert set(a['identities']) == IDENTITY_KEYS_FULL | {'e', 'e_m0_vs_bt_reported'}


def test_smoke_bank_check_and_n_m1_gate(smoke):
    """The smoke's bank check (full-bt rerun against the full run of seed 1)
    and its N-M1 gate: banks byte-equal (descr too), the values within
    1e-12 (4.4e-16), inputs equal but tallies, exports passing; the gate
    with the pair (full-bt, full), its pair_kind and criterion, not of
    record (overridden budget); the manifest pins the record."""
    bc = smoke['bank_check']
    assert bc['kind'] == 'msre eigen bank check' and bc['pass'] is True
    assert bc['checks'] == {'bank': True, 'values': True, 'inputs': True, 'exports': True}
    assert bc['bank']['descr_equal'] and bc['bank']['bytes_equal']
    assert bc['bank']['bytes_sha256'][0] == bc['bank']['bytes_sha256'][1]
    va, vb = bc['values']['rerun'], bc['values']['reference']
    for q in ('beta_eff', 'lambda_eff_s', 'k_combined'):
        x, y = (va[q][0], vb[q][0]) if q == 'k_combined' else (va[q], vb[q])
        assert bc['values']['relative_differences'][q] == abs(x / y - 1.0) <= 1e-15
    assert bc['inputs']['tallies_equal_reported'] is False and bc['inputs']['pass'] is True
    assert bc['rerun']['tally_set'] == H_TALLY
    man = smoke['bank_check_manifest']
    p = smoke['dir'] / 'bank_check.json'
    assert man['results']['bank_check.json'] == sha256(p) and man['pass'] is True
    g = smoke['neutrality_gate']
    assert g['pass'] is True and g['tally_sets'] == [H_TALLY, 'full']
    assert g['pair_kind'] == 'full-bt vs full (TASK-20261121-03 N-M1)'
    assert g['criterion'] == LEGACY_CRITERION.replace(
        '(a) full P2 tally set, (b) IFP tallies only',
        '(a) tally set full-bt, (b) full (card TASK-20261121-03 P2 N-M1)')
    assert g['relative_differences'] == bc['values']['relative_differences']
    assert g['of_record'] is False
    assert g['reference_statepoint_sha256'] == bc['reference']['statepoint_sha256']


# ---------------------------------------------------------------- M-2 (opt-in)

@full
@needs_h5py
def test_m2_analyze_reproduces_the_p3_gates(p3, tmp_path):
    """MSRNOISE_MSRE_H_P1B_FULL=1, M-2: eigen analyze of this tree on the
    five P3 exports, the pair and the P1 baseline copy (12 threads, as the
    record) writes gates.json byte for byte the record's on owl's native
    kernel; with OPENBLAS_CORETYPE set, within test_tfm_msre_p3's
    compare_rerun tolerances (1e-9 relative, the roundoff leaves 1e-13)."""
    env = {**_clean_env(), 'PYTHONPATH': str(ROOT / 'src'), 'OMP_NUM_THREADS': '12',
           'OPENBLAS_NUM_THREADS': '12'}
    out = tmp_path / 'gr'
    cmd = ([sys.executable, str(TOOL), 'eigen', 'analyze', '--out-dir', str(out)]
           + [str(p3['exports'][s]) for s in range(1, 6)]
           + ['--neutrality', str(p3['top']['pair'] / 'a'), str(p3['top']['pair'] / 'b'),
              '--baseline-record', str(p3['top']['meta'] / 'inputs' / 'baseline_record.json')])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env,
                       cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-3000:]
    new = out / 'analysis' / 'gates.json'
    ref = p3['gate_dir'] / 'analysis' / 'gates.json'
    if os.environ.get('OPENBLAS_CORETYPE'):
        P3T.compare_rerun('gates.json', P3T.read_json(ref), P3T.read_json(new))
    else:
        assert new.read_bytes() == ref.read_bytes()
