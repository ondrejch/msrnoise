"""TASK-20261127-01 P3a-M: the 60-replica static MSRE cases with the owner-pinned R4 waiver.

New files (commit ``9471a9b3`` on ``f351db41``): ``configs/tfm/msre_c3_h60_C2.yaml``,
``msre_c3_h60_C1.yaml``, the register ``configs/tfm/registers/msre_c3_h60.yaml`` and the
waiver ``configs/tfm/waivers/msre_c3_h60_r4.json`` (pinned at
``source.gate_records[0].waiver``; the owner's ruling on OQ-M2 of 2026-11-27).

Every expected value is this module's. The npz pins of seeds 21-60 were hashed by the test
author from the owl exports (``sha256sum`` of each ``tfm_msre_matrices.npz``); the A60
gate-record manifest, the P5 record and the base files were hashed likewise; the Lambda
numbers are re-derived here from A60's ``analysis.json`` (per-replica means, se = sd/sqrt(n),
unpaired z = difference / sqrt(se_T^2 + se_I^2)). The expected configs are built from
``msre_c3_h_C2``/``_C1`` by the card's change table (name, description, ``outputs.dir``,
replicas, gate record with its waiver, register); nothing is read from the implementer's
tooling or records.

Default suite (no records needed):

1. Layout: the four files exist; the base cases and register are byte-unchanged (pinned
   sha256 of the ``f351db41`` files); the four new files have the sha256 of their commit.
2. CH-1, raw and resolved: each new config equals the expected one; the differing keys
   are exactly the listed classes; seeds 1..60 in order, 1-20 the base's entries.
3. The waiver record: kind, ``waives`` only R4_lambda, ``gate_record_sha256`` = the pinned
   A60 manifest, the ruling text (the card's, verbatim up to the apostrophe), R4 numbers
   self-consistent; the loader resolves it and refuses a waiver naming another record,
   waiving more, or differing from its pin, and the gate pin of P3-M's record beside it;
   ``validate`` accepts it only against a failed R4 of the pinned record.
4. The register: ids, match patterns and owners of ``msre_c3_h.yaml`` in order; texts on
   A60's numbers (R4 z 2.668, offset 0.047 %, refinement 0.146 %, 25.1 rad/s).

Records tests (skip, naming ``00runs/``, unless the gitignored records are found in this
tree, the main checkout of a linked worktree, or ``$MSRNOISE_H60M_RECORDS_ROOT``): every pin
verifies (an export npz against its manifest's ``artifacts_sha256``, in full with
``MSRNOISE_H60M_HASH_RECORDS=1``); the 60 replicas are A60's exports; ``load_gate_record``
refuses A60 without the waiver and accepts it with the resolved one (R4_lambda waived,
caveated, not of record); the waiver's and register's numbers are A60's.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import statistics
from pathlib import Path

import pytest
import yaml

from msrnoise import config
from msrnoise.config import ConfigError
from msrnoise.tfm import compare, validate
from msrnoise.tfm.validate import TFMDataError

from path_probe import readable_dir, readable_file
from support_tfm import _classes, _flat, _pinned, _real_roots, _sha_file

ROOT = Path(__file__).resolve().parents[1]
TFM = ROOT / 'configs' / 'tfm'
REG = TFM / 'registers'
WAIVERS = TFM / 'waivers'
RECORDS_ENV = 'MSRNOISE_H60M_RECORDS_ROOT'
HASH_ENV = 'MSRNOISE_H60M_HASH_RECORDS'
R = '../../00runs/'

CASES = ('msre_c3_h60_C2', 'msre_c3_h60_C1')
NEW_BASE = {'msre_c3_h60_C2': 'msre_c3_h_C2', 'msre_c3_h60_C1': 'msre_c3_h_C1'}
REGISTER = 'msre_c3_h60.yaml'
REGISTER_BASE = 'msre_c3_h.yaml'
WAIVER = 'msre_c3_h60_r4.json'
NEW_FILES = sorted([f'configs/tfm/{c}.yaml' for c in CASES]
                   + [f'configs/tfm/registers/{REGISTER}', f'configs/tfm/waivers/{WAIVER}'])

# base files at f351db41 (git show f351db41:<path> | sha256sum)
BASE_FILE_SHA256 = {
    'msre_c3_h_C2.yaml': 'd21594d1f5cab3c03ff065f4d8840953f588aa371451c472a4e9df1e908cbf6f',
    'msre_c3_h_C1.yaml': '824e2e5ea23936d2a4e42edd09163df302a09dd65c08e20aedabfc9d319450ce',
    'registers/msre_c3_h.yaml': 'c4a711f92f6c6b66189be7446944212ff43632851c409edc815f7e10b5a0cd22',
}
# the owner-pinned waiver file (sha256sum of the committed file)
WAIVER_SHA256 = 'c917e57d0efaec173b09479d322749f33b41aa67a2ea9686f85988d085ec630a'

# A60: the 60-replica gate record of TASK-20261127-01 P5 (sha256 of manifest.json)
A60_GATE = ('TASK-20261127-01/P5/gate_record/manifest.json',
            'ca3e5ef2b47b6b62c14989a8f067438f12d88be2d04910a955bf278f8f0baa4e')
A60_SUMMARY = {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': False,
               'R4_refinement': True, 'R5_k': None, 'R6_prompt_k': None,
               'XB1_k_vs_I5': True}
P3M_GATE_SHA256 = '92b7ba7d957f657f648e5587982255c71937d2905963331eb13fb81365e9e442'
P5_RECORD = ('TASK-20261127-01/P5/p5_record.json',
             '0cd65ad55c5bc0c4ce6daf9c4e6c6e2f6c17bd2ab2756553705972b977482800')
GATE_ID = 'msre_gates_p3'

# seeds 21-60: the P5 exports (sha256 of tfm_msre_matrices.npz, hashed by the test author)
P5_DIR = 'TASK-20261127-01-P5-1-s{i}-t1-export-2026-11-27/export'
P5_NPZ = [
    '00384157da7014136540eedd8fea2d505fb3f742cd6d398d4363a50e402d591e',  # seed21
    '7b2de2101fe42bf7aac3cbaa3499fd65064e9d05ad8e7e595310720cc77da297',  # seed22
    '3f7757358869d40a08dc259425a89bf11e0681ac0614f3e00885a5dff2e99ea5',  # seed23
    'd472e123d1c5eef87cd8ce1dac9a30ccfd895acec1815556644d88f8b847ee1d',  # seed24
    'bed8ac4983717c9e5e5b6cc547580db2be384d88f5109bd65f0dc5e29ceeaa13',  # seed25
    '62cc2bba61a31c680dd617c914a3cb623a7e6b0e82547684b68611bcfa8260bf',  # seed26
    '68f0ed4abf619ea5c2509e80a1c640ef5a3feb2cf808c3a01005dc9cba1527f9',  # seed27
    'd76cfb754a7a869789a350c1dd0807847fcf485577dfa6d646dfac12b04114fb',  # seed28
    '8324c6232f5db28c9fe663620cf30d78adaf398397d9210def35f9dcd30517ef',  # seed29
    '8183d87c34ad610c1cef8798ba4556c9175cb8f03ee552cc9f855899334c60de',  # seed30
    '3fd9c618b608209b7fb99e40047b786e9edb759d732500e63aad4ac8c0ee3c7a',  # seed31
    '853698b1d14294b9eb728218d2c2096b91d847d1c69301ad95a9c77a5f088316',  # seed32
    '5484ca7500fd640ad1960295efc4722aa70318f3441ac3c28de1e7552b151e1e',  # seed33
    'b6d0f5d33627079f22f24362d40778cd6d53667bdd717e53ac9382f72fbe3670',  # seed34
    '2ec3ee4e7de8b342b2b01e2783fc37d579ddb9c661d021ee1a4220f8c68f2d66',  # seed35
    'f0522897e48ba3155ca23ca8ec86afcb9715216370a126fe9f32d18666ea51b4',  # seed36
    '151b654ed9653f0b45d172b2ef84335c9772ec20c43d78879eced76815f79bd3',  # seed37
    '8f530de24120b8e903c816ea57822165f1b28e1d8769090434bb170829f497ab',  # seed38
    '33928852f07a3317aef8dfc69065177bba16d334dea2edb1e641622d912855c5',  # seed39
    '058a8f04cb0e4592f5d916f876a4e3fbb72ba130232aae954502c7ace1bc0998',  # seed40
    '5b05e6377439904f734e17d0971545a9d69ca44aa3ffcfad3ec78ca808701ed3',  # seed41
    '7a712e6ec587d612d9ee45036a188c9a129432babec86be74a882331f709e163',  # seed42
    'c7498f25e2eef60ea122969716f4e5fc4ce767a23d1a70cef844305a3f02554d',  # seed43
    'efbc278beb2197e6982dc2feb56e2ed58dbea56a31c96a4adee4b7ef5a12d28b',  # seed44
    '6c3100b9628ab2f41a0f3aab087dcddc2c83726823d8c995b2e19bf1ace54910',  # seed45
    '04d919d5c3d039a6f0b5a87fbd05e686ee0251d60a9a7a21b065d47ba7d98fbe',  # seed46
    '783cd69fadfcff6fc2300202ebf0096a55282900a1f81cff557fdb506bd2d7c7',  # seed47
    '241c13c1291738833842f0fbd7d85fbf7085467924aed550f400b266a7c5567c',  # seed48
    'f4d3f89ffde02f28b0bad0e50ed58d56fda92d92fbdc993940714f5be3f0f63b',  # seed49
    '0a383a5393f2477b85c49e264f09faf4e2981fd9e192cb3c4b21f62c77b0a7df',  # seed50
    'e970bbda1fda71072e5fcd71ab6be351dbe603b1d2b8087a95eb6dff8111bf33',  # seed51
    'd68837c89890ce7ddac33307a09ea024858eb6580ff2e6cac9d27e2d3a2471a5',  # seed52
    '293503f8786aa84fe9739dcf689b78f8d12063a3aead1801725446fa8cd4124a',  # seed53
    '4deb28a107cb87b1521339d36d1995a1af71844a7df18835e4d8457319980444',  # seed54
    '52f92c555d54783c496e29f2d5011c276296efd4a44c19c88e906af829b5901b',  # seed55
    '298643b550767616a37ab26216643825ea569bd57bc3db8df3bdc9768c865e1a',  # seed56
    '49c3f35469b7783416042899d36bccc9d4d879819970d0cba45b599811014c80',  # seed57
    '493b76545efc738f41ccb81999c972f800e9b37e72f7f88702b3b4795e5427b9',  # seed58
    'f9e9cf37fb85bb96d2ae257be227ec619085fd6220a5c7653094d8b67ea045a8',  # seed59
    '5b953df5902ae045c50b801061636a441397ec5fe97b716a2f2341e93667df20',  # seed60
]
P3M_DIR = 'TASK-20261121-03-P3m3-s{i:02d}-export-2026-11-24/export'

# the owner's words (card execution record 2026-11-27, OQ-M2), verbatim
RULING = ('Pinned waiver: the 60-replica MSRE configs and analysis (P3a-M, P3b-M) go ahead. '
          "The paper's MSRE table uses 60 replicas and states the Λ offset as one number, "
          '0.047 % below IFP. Later cards judge such checks against a stated tolerance, not z '
          'alone.')

# CH-1: the listed key classes (flat keys, list indices collapsed)
LISTED = ('name', 'outputs.dir', 'source.replicas', 'source.gate_records', 'reporting.register')
_BOOKKEEPING = ('source_path', 'sha256', 'physics_sha256')


# ------------------------------------------------------------------ helpers

def _raw(path) -> dict:
    return config.load_yaml(path)


def _diff_keys(a, b) -> list:
    fa, fb = dict(_flat(a)), dict(_flat(b))
    return sorted(k for k in set(fa) | set(fb)
                  if fa.get(k, '<absent>') != fb.get(k, '<absent>'))


def _strip_description(d: dict) -> dict:
    d = copy.deepcopy(d)
    d.pop('description', None)
    return d


def _mesh(case: str) -> str:
    return case.rsplit('_', 1)[1]


def expected_raw(case: str) -> dict:
    """The new config as the card builds it from msre_c3_h_<mesh> (description excluded)."""
    e = _strip_description(_raw(TFM / f'{NEW_BASE[case]}.yaml'))
    e['name'] = case
    e['outputs'] = dict(e['outputs'], dir=f'00runs/tfm_msre/{case}')
    src = e['source']
    assert [r['id'] for r in src['replicas']] == [f'seed{i}' for i in range(1, 21)]
    src['replicas'] = src['replicas'] + [
        {'id': f'seed{i}', 'path': R + P5_DIR.format(i=i), 'sha256': s}
        for i, s in enumerate(P5_NPZ, start=21)]
    assert [g['id'] for g in src['gate_records']] == [GATE_ID]
    src['gate_records'] = [{'id': GATE_ID, 'path': R + A60_GATE[0], 'sha256': A60_GATE[1],
                            'waiver': {'path': f'waivers/{WAIVER}', 'sha256': WAIVER_SHA256}}]
    e['reporting']['register'] = {'path': f'registers/{REGISTER}',
                                  'sha256': _sha_file(REG / REGISTER),
                                  'require_registered': True}
    return e


# ------------------------------------------------------------------ records and staging


def _records_root():
    env = os.environ.get(RECORDS_ENV)
    roots = [Path(env)] if env else _real_roots()
    for r in roots:
        if (readable_file(r / '00runs' / A60_GATE[0])
                and readable_file(r / '00runs' / P5_DIR.format(i=60) / 'manifest.json')
                and readable_file(r / '00runs' / P3M_DIR.format(i=1) / 'manifest.json')):
            return r
    return None


@pytest.fixture(scope='module')
def records_root():
    return _records_root()


@pytest.fixture(scope='module')
def records(records_root):
    if records_root is None:
        pytest.skip('the P3a-M input records (the gitignored 00runs/TASK-20261127-01 gate '
                    'record and the P3-M and P5 exports) are absent')
    return records_root / '00runs'


@pytest.fixture(scope='module')
def stage(tmp_path_factory, records_root):
    """A copy of the four configs, the registers and the waivers in a scratch tree whose
    00runs/ links to the records' (when found)."""
    top = tmp_path_factory.mktemp('h60m_stage')
    tfm = top / 'configs' / 'tfm'
    tfm.mkdir(parents=True)
    for name in list(CASES) + list(NEW_BASE.values()):
        shutil.copyfile(TFM / f'{name}.yaml', tfm / f'{name}.yaml')
    shutil.copytree(REG, tfm / 'registers')
    shutil.copytree(WAIVERS, tfm / 'waivers')
    if records_root is not None:
        (top / '00runs').symlink_to((records_root / '00runs').resolve(),
                                    target_is_directory=True)
    return {'tfm': tfm, 'top': top, 'records': records_root is not None}


def _write(stage, name: str, doc: dict) -> Path:
    p = stage['tfm'] / f'{name}.yaml'
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


_LOADED: dict = {}


def _load(p: Path) -> dict:
    key = (str(p), _sha_file(p))
    if key not in _LOADED:
        _LOADED[key] = config.load_tfm_case(p)
    return copy.deepcopy(_LOADED[key])


def _strip_loaded(c: dict) -> dict:
    c = copy.deepcopy(c)
    for k in ('source_path', 'sha256'):
        c.pop(k)
    c['resolved_config'].pop('description', None)
    c['resolved_config'].pop('name', None)
    c.pop('name', None)
    return c


def _gate_entry(c: dict) -> dict:
    gr = c['source']['gate_records']
    assert len(gr) == 1
    return gr[0]


def _resolved_gates(c: dict) -> list:
    """The resolved gate records of a loaded case (load_tfm_case's ``source``)."""
    gr = c['source']['gate_records']
    assert gr and all('resolved_path' in g for g in gr)
    return gr


# ================================================================== 1. layout and CH-4

def test_layout_four_new_files():
    for case in CASES:
        assert (TFM / f'{case}.yaml').is_file(), case
    assert (REG / REGISTER).is_file()
    assert (WAIVERS / WAIVER).is_file()
    assert sorted(p.name for p in TFM.glob('msre_c3_h60_*.yaml')) == sorted(
        f'{c}.yaml' for c in CASES)


@pytest.mark.parametrize('rel', sorted(BASE_FILE_SHA256))
def test_base_files_byte_unchanged(rel):
    assert _sha_file(TFM / rel) == BASE_FILE_SHA256[rel]


# The four files as committed at 9471a9b3 (git show 9471a9b3:<path> | sha256sum, TASK-20261130-01 P5:
# the stored digest stands in for the git-backed comparison; the commit's file list, an
# immutable property of git history, is no longer re-read).
IMPL_FILE_SHA256 = {
    'configs/tfm/msre_c3_h60_C1.yaml': 'de528ecbefff0afa28b8389984071cad9e5f53ca9f409435cccaa391158e67e5',
    'configs/tfm/msre_c3_h60_C2.yaml': '2f4779a6ba3f61dc5d704230fbd6712fb8ed85fbfdfa0680fd039b5fdd4991f3',
    'configs/tfm/registers/msre_c3_h60.yaml': '430f58d6134549c495400632744d82d6ee9bd7024c159324b8ee6fd155745ec5',
    'configs/tfm/waivers/msre_c3_h60_r4.json': 'c917e57d0efaec173b09479d322749f33b41aa67a2ea9686f85988d085ec630a',
}


def test_committed_files_have_the_implementation_commits_sha256():
    """The four files of this tree are the ones committed at 9471a9b3 (their stored sha256)."""
    assert sorted(IMPL_FILE_SHA256) == NEW_FILES
    for rel, pin in IMPL_FILE_SHA256.items():
        assert _sha_file(ROOT / rel) == pin, rel


# ================================================================== 2. CH-1

@pytest.mark.parametrize('case', CASES)
def test_raw_config_equals_base_with_the_listed_changes(case):
    got = _strip_description(_raw(TFM / f'{case}.yaml'))
    exp = expected_raw(case)
    assert _diff_keys(exp, got) == []
    assert got == exp


@pytest.mark.parametrize('case', CASES)
def test_raw_differences_are_exactly_the_listed_key_classes(case):
    base = _strip_description(_raw(TFM / f'{NEW_BASE[case]}.yaml'))
    new = _strip_description(_raw(TFM / f'{case}.yaml'))
    hit, bad = _classes(_diff_keys(base, new), LISTED)
    assert bad == []
    assert hit == set(LISTED)


@pytest.mark.parametrize('case', CASES)
def test_name_description_and_outputs(case):
    d = _raw(TFM / f'{case}.yaml')
    base = _raw(TFM / f'{NEW_BASE[case]}.yaml')
    assert d['name'] == case
    assert d['outputs']['dir'] == f'00runs/tfm_msre/{case}' != base['outputs']['dir']
    desc = d['description']
    assert isinstance(desc, str) and desc != base['description']
    flat = ' '.join(desc.split())
    assert 'the 60 paper-H replicas' in flat and 'the 20 paper-H replicas' not in flat
    assert 'waiver' in flat and 'caveat' in flat
    assert f'mesh {_mesh(case)}' in desc


@pytest.mark.parametrize('case', CASES)
def test_replicas_are_seed1_to_seed60(case):
    d = _raw(TFM / f'{case}.yaml')
    base = _raw(TFM / f'{NEW_BASE[case]}.yaml')
    reps = d['source']['replicas']
    assert [r['id'] for r in reps] == [f'seed{i}' for i in range(1, 61)]
    assert reps[:20] == base['source']['replicas']
    assert [r['sha256'] for r in reps[20:]] == P5_NPZ
    assert [r['path'] for r in reps[20:]] == [R + P5_DIR.format(i=i) for i in range(21, 61)]
    assert len({r['sha256'] for r in reps}) == 60
    assert len({r['path'] for r in reps}) == 60
    assert all(re.search(rf's{int(r["id"][4:]):02d}-', r['path']) for r in reps)


def test_both_meshes_share_replicas_and_gate_record():
    c2, c1 = (_raw(TFM / f'{c}.yaml') for c in CASES)
    assert c2['source']['replicas'] == c1['source']['replicas']
    assert c2['source']['gate_records'] == c1['source']['gate_records']
    assert c2['reporting']['register'] == c1['reporting']['register']


@pytest.mark.parametrize('case', CASES)
def test_resolved_config_equals_the_expected_one(stage, case):
    got = _strip_loaded(_load(stage['tfm'] / f'{case}.yaml'))
    exp = _strip_loaded(_load(_write(stage, f'_expected_{case}', expected_raw(case))))
    assert _diff_keys(exp, got) == []
    assert got == exp


@pytest.mark.parametrize('case', CASES)
def test_resolved_differences_are_exactly_the_listed_key_classes(stage, case):
    base = _load(stage['tfm'] / f'{NEW_BASE[case]}.yaml')
    new = _load(stage['tfm'] / f'{case}.yaml')
    assert new['physics_sha256'] != base['physics_sha256']
    keys = []
    for k in _diff_keys(_strip_loaded(base), _strip_loaded(new)):
        if k.startswith('resolved_config.'):
            k = k[len('resolved_config.'):]
        keys.append(k)
    keys = [k for k in keys if k not in _BOOKKEEPING and k != 'description']
    hit, bad = _classes(keys, tuple(c for c in LISTED if c != 'name'))
    assert bad == []
    assert hit == set(LISTED) - {'name'}


# ================================================================== 3. the waiver

def _waiver() -> dict:
    return json.loads((WAIVERS / WAIVER).read_text())


def test_waiver_file_pin():
    assert _sha_file(WAIVERS / WAIVER) == WAIVER_SHA256
    for case in CASES:
        g = _gate_entry(_raw(TFM / f'{case}.yaml'))
        assert g['waiver'] == {'path': f'waivers/{WAIVER}', 'sha256': WAIVER_SHA256}
        assert g['sha256'] == A60_GATE[1] and g['path'] == R + A60_GATE[0]
        assert g['id'] == GATE_ID


def test_waiver_record_names_a60_and_waives_r4_lambda_only():
    w = _waiver()
    assert w['kind'] == config.TFM_GATE_WAIVER_KIND == 'msre gate waiver'
    assert w['waives'] == ['R4_lambda']
    assert w['gate_record_sha256'] == A60_GATE[1]
    assert w['gate_record_sha256'] != P3M_GATE_SHA256
    assert w['cases'] == list(CASES)
    assert w['task'] == 'TASK-20261127-01' and w['phase'] == 'P3a-M'
    gr = w['gate_record']
    assert gr['path'] == '00runs/' + A60_GATE[0]
    assert gr['of_record'] is False and gr['n_replicas'] == 60 and gr['analysis'] == 'A60'


def test_waiver_ruling_is_the_owners():
    r = _waiver()['ruling']
    assert r['id'] == 'OQ-M2' and r['date'] == '2026-11-27'
    assert r['by'].startswith('owner')
    # the card quotes the owner with an ASCII apostrophe, the waiver with U+2019
    assert r['ruling'].replace('’', "'") == RULING
    assert r['declined'] == ['Keep 20, mention offset']
    assert 'no waiver' in r['original'] and '2.668' in r['original']
    assert r['record'] == {'path': '00runs/' + P5_RECORD[0], 'sha256': P5_RECORD[1]}


def test_waiver_r4_block_is_self_consistent():
    """The R4 reading in the waiver: difference = mean_T - mean_I, sigma = hypot(se, se),
    z = |difference|/sigma > 2, offset = difference/mean_I = -0.047 %; n = 60."""
    r4 = _waiver()['R4']
    t, i = r4['lambda_TFM_C2_pooled_s'], r4['lambda_IFP_s']
    assert t['n'] == i['n'] == 60
    diff = t['mean'] - i['mean']
    assert r4['difference_s'] == pytest.approx(diff, rel=1e-12)
    sigma = math.hypot(t['se'], i['se'])
    assert r4['sigma_s'] == pytest.approx(sigma, rel=1e-12)
    assert r4['z'] == pytest.approx(abs(diff) / sigma, rel=1e-12)
    assert r4['relative_offset'] == pytest.approx(diff / i['mean'], rel=1e-12)
    assert r4['pass'] is False and r4['z'] > 2
    assert f"{r4['z']:.3f}" == '2.668'
    assert f"{100 * r4['relative_offset']:.3f}" == '-0.047'
    cav = _waiver()['caveat']
    assert '2.668' in cav and '0.047 %' in cav and all(c in cav for c in CASES)


@pytest.mark.parametrize('case', CASES)
def test_loader_resolves_the_waiver(stage, case):
    c = _load(stage['tfm'] / f'{case}.yaml')
    (g,) = _resolved_gates(c)
    assert g['id'] == GATE_ID and g['sha256'] == A60_GATE[1]
    w = g['waiver']
    assert w['sha256'] == WAIVER_SHA256
    assert w['gate_record_sha256'] == A60_GATE[1]
    assert w['waives'] == ['R4_lambda']
    assert Path(w['resolved_path']) == (stage['tfm'] / 'waivers' / WAIVER).resolve()
    assert w['ruling'] == _waiver()['ruling'] and w['caveat'] == _waiver()['caveat']


def _refused_with_waiver(stage, case, tag, edit=None, edit_case=None):
    """A copy of the case and its waiver, the waiver edited and repinned (so the loader
    reaches its content checks), the case edited."""
    wdir = stage['tfm'] / f'waivers_{tag}'
    wdir.mkdir(exist_ok=True)
    w = _waiver()
    if edit is not None:
        edit(w)
    wf = wdir / WAIVER
    wf.write_text(json.dumps(w, indent=2))
    doc = _raw(stage['tfm'] / f'{case}.yaml')
    g = doc['source']['gate_records'][0]
    g['waiver'] = {'path': f'waivers_{tag}/{WAIVER}', 'sha256': _sha_file(wf)}
    if edit_case is not None:
        edit_case(doc)
    return _write(stage, f'_w_{tag}_{case}', doc)


@pytest.mark.parametrize('case', CASES)
def test_loader_accepts_the_repinned_unedited_copy(stage, case):
    """The control of the refusals below: the same copy without an edit loads."""
    c = config.load_tfm_case(_refused_with_waiver(stage, case, 'ctl'))
    assert _resolved_gates(c)[0]['waiver']['waives'] == ['R4_lambda']


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('tag,edit,match', [
    ('p3m', lambda w: w.update(gate_record_sha256=P3M_GATE_SHA256), 'names the gate record'),
    ('r3', lambda w: w.update(waives=['R4_lambda', 'R3_beta']), 'waives'),
    ('ref', lambda w: w.update(waives=['R4_refinement']), 'waives'),
    ('kind', lambda w: w.update(kind='gate waiver'), 'not a'),
])
def test_loader_refuses_an_edited_waiver(stage, case, tag, edit, match):
    with pytest.raises(ConfigError, match=match):
        config.load_tfm_case(_refused_with_waiver(stage, case, tag, edit=edit))


@pytest.mark.parametrize('case', CASES)
def test_loader_refuses_a_waiver_differing_from_its_pin(stage, case):
    doc = _raw(stage['tfm'] / f'{case}.yaml')
    doc['source']['gate_records'][0]['waiver']['sha256'] = '0' * 64
    with pytest.raises(ConfigError, match='differs from its pin'):
        config.load_tfm_case(_write(stage, f'_badpin_{case}', doc))


@pytest.mark.parametrize('case', CASES)
def test_loader_refuses_the_waiver_beside_another_gate_record(stage, case):
    """The waiver binds A60: beside P3-M's gate record pin it is refused."""
    doc = _raw(stage['tfm'] / f'{case}.yaml')
    g = doc['source']['gate_records'][0]
    g['path'] = R + 'TASK-20261121-03/P3-M/gate_record/manifest.json'
    g['sha256'] = P3M_GATE_SHA256
    with pytest.raises(ConfigError, match='names the gate record'):
        config.load_tfm_case(_write(stage, f'_p3mgate_{case}', doc))


def test_validate_applies_the_waiver_only_to_a60s_failed_r4(stage):
    """validate's waiver check on the resolved waiver: accepted against A60's pin and
    gate summary (R4_lambda false), refused against a passing R4, another pin, or a
    changed waiver file."""
    (g,) = _resolved_gates(_load(stage['tfm'] / f'{CASES[0]}.yaml'))
    w = g['waiver']
    ok, vals, detail = validate._msre_waiver_check(w, A60_GATE[1], dict(A60_SUMMARY))
    assert ok, detail
    assert vals['waives'] == ['R4_lambda'] and vals['gate_record_sha256'] == A60_GATE[1]
    ok, _, _ = validate._msre_waiver_check(w, A60_GATE[1], dict(A60_SUMMARY, R4_lambda=True))
    assert not ok
    ok, _, _ = validate._msre_waiver_check(w, P3M_GATE_SHA256, dict(A60_SUMMARY))
    assert not ok
    ok, _, _ = validate._msre_waiver_check(dict(w, sha256='0' * 64), A60_GATE[1],
                                           dict(A60_SUMMARY))
    assert not ok
    # the only failed gate of A60 is the waived one
    assert [k for k, v in A60_SUMMARY.items() if v is False] == list(validate.MSRE_GATES_WAIVABLE)


# ================================================================== 4. the register

def _reg(name) -> dict:
    return _raw(REG / name)


def test_register_pin_of_each_case_loads():
    for case in CASES:
        reg = _raw(TFM / f'{case}.yaml')['reporting']['register']
        assert reg == {'path': f'registers/{REGISTER}', 'sha256': _sha_file(REG / REGISTER),
                       'require_registered': True}
        assert reg['sha256'] != BASE_FILE_SHA256['registers/msre_c3_h.yaml']
        assert compare.load_register(REG / REGISTER, reg['sha256']) is not None


def test_register_layout_equals_the_h_register():
    base, new = _reg(REGISTER_BASE), _reg(REGISTER)
    assert new['name'] == 'msre_c3_h60'
    assert [(e['id'], e['match'], e['owner']) for e in new['entries']] == [
        (e['id'], e['match'], e['owner']) for e in base['entries']]
    assert len(new['entries']) == 7
    assert set(new) == set(base)
    for b, n in zip(base['entries'], new['entries']):
        assert set(n) == set(b), n['id']


def test_register_texts_on_a60s_numbers():
    base, new = _reg(REGISTER_BASE), _reg(REGISTER)
    n_lambda = 0
    for b, n in zip(base['entries'], new['entries']):
        if '1.578' in b['cause_hypothesis']:
            n_lambda += 1
            assert 'z = 2.668' in n['cause_hypothesis'], n['id']
            assert '0.047 %' in n['cause_hypothesis'], n['id']
            assert 'waived' in n['cause_hypothesis'], n['id']
        if '0.146 %' in b['cause_hypothesis']:
            assert '0.146 %' in n['cause_hypothesis'], n['id']
        assert 'R = 40' not in n.get('next_experiment', ''), n['id']
    assert n_lambda == 2
    text = (REG / REGISTER).read_text()
    assert 'z = 2.668' in text and '0.047 %' in text and '0.146 %' in text
    assert 'ca3e5ef2' in text and '92b7ba7d' not in text
    assert f'waivers/{WAIVER}' in text
    assert '25.1 rad/s' in text and '0.0068935/2.7509e-4' in text
    assert '20 replicas' not in text and 'R = 40' not in text
    assert 'over the 60 replicas' in text
    # the 20-replica z survives only as the comparison "at 20"
    assert all(re.search(r'1\.578 at 20', m.string[max(0, m.start() - 4):m.end() + 6])
               for m in re.finditer(r'1\.578', text))


# ================================================================== 5. records


def _pin_target(p: Path) -> Path:
    if readable_file(p):
        return p
    if readable_file(p / 'volume_record.json'):
        return p / 'volume_record.json'
    npz = sorted(p.glob('*.npz'))
    assert len(npz) == 1, (p, npz)
    return npz[0]


_SMALL = 1 << 26


def _verify_pin(target: Path, pin: str) -> str:
    if target.stat().st_size <= _SMALL or os.environ.get(HASH_ENV) == '1':
        return _sha_file(target)
    man = json.loads((target.parent / 'manifest.json').read_text())
    return man['artifacts_sha256'][target.name]


@pytest.mark.parametrize('case', CASES)
def test_new_config_loads_with_every_pin_verifying(stage, records, case):
    p = stage['tfm'] / f'{case}.yaml'
    c = _load(p)
    assert c['name'] == case and c['source_kind'] == 'exports'
    doc = _raw(p)
    n, missing = 0, []
    for where, rel, pin in _pinned(doc):
        q = p.parent / rel
        if not (readable_file(q) or readable_dir(q)):
            missing.append(rel)
            continue
        assert _verify_pin(_pin_target(q), pin) == pin.lower(), (case, where)
        n += 1
    assert missing == []
    assert n >= 60 + 2 + 1


def _analysis(records) -> tuple[dict, dict]:
    gate = records / A60_GATE[0]
    man = json.loads(gate.read_text())
    ap = gate.parent / 'analysis' / 'analysis.json'
    assert _sha_file(ap) == man['results']['analysis.json']
    return man, json.loads(ap.read_text())


def test_replicas_are_a60s_exports(records):
    gate = records / A60_GATE[0]
    assert _sha_file(gate) == A60_GATE[1]
    man, a = _analysis(records)
    assert man['kind'] == 'msre_gates_v1' and man['deck_label'] == 'c3'
    assert man['of_record'] is False
    assert man['gate_summary'] == A60_SUMMARY
    by_seed = {r['seed']: r['export_manifest_sha256'] for r in a['replicas']}
    assert sorted(by_seed) == list(range(1, 61))
    reps = _raw(TFM / f'{CASES[0]}.yaml')['source']['replicas']
    seen = []
    for i, r in enumerate(reps, start=1):
        d = records / (P3M_DIR.format(i=i) if i <= 20 else P5_DIR.format(i=i))
        assert R + str(d.relative_to(records)) == r['path'], i
        mp = d / 'manifest.json'
        ms = _sha_file(mp)
        assert ms == by_seed[i], i
        mj = json.loads(mp.read_text())
        assert mj['artifacts_sha256']['tfm_msre_matrices.npz'] == r['sha256'], i
        assert mj['budget']['seed'] == i
        seen.append(ms)
    assert sorted(seen) == sorted(man['inputs']['exports'].values())


def test_load_gate_record_refuses_a60_without_the_waiver(records):
    with pytest.raises(TFMDataError, match='R4_lambda'):
        validate.load_gate_record(records / A60_GATE[0], A60_GATE[1])


def test_load_gate_record_accepts_a60_with_the_waiver(stage, records):
    (g,) = _resolved_gates(_load(stage['tfm'] / f'{CASES[0]}.yaml'))
    rec = validate.load_gate_record(g['resolved_path'], g['sha256'], waiver=g['waiver'])
    assert rec.waiver is not None and rec.waiver['waived'] == ['R4_lambda']
    assert rec.gate_summary == A60_SUMMARY and rec.sha256 == A60_GATE[1]
    assert rec.record.subject['caveated'] is True
    assert rec.record.subject['of_record'] is False
    assert rec.record.checks['gate_record_waiver']['status'] == 'pass'
    assert rec.record.checks['gate_record_of_record']['status'] == 'warn'
    # a waiver of R4 with another pin is no waiver
    with pytest.raises(TFMDataError):
        validate.load_gate_record(g['resolved_path'], g['sha256'],
                                  waiver=dict(g['waiver'], gate_record_sha256=P3M_GATE_SHA256))


def _lambda_readings(a: dict) -> dict:
    """This module's own reading of A60's analysis.json (and of its first 20 replicas)."""
    reps = sorted(a['replicas'], key=lambda r: r['seed'])

    def mse(x):
        return statistics.fmean(x), statistics.stdev(x) / math.sqrt(len(x))

    out = {}
    for tag, rr in (('60', reps), ('20', reps[:20])):
        mt, st = mse([r['resolved']['C2']['pooled']['lambda_s'] for r in rr])
        mi, si = mse([r['lambda_IFP_s'] for r in rr])
        m1, _ = mse([r['resolved']['C1']['pooled']['lambda_s'] for r in rr])
        mb, _ = mse([r['beta_IFP'] for r in rr])
        out[tag] = {'mt': mt, 'st': st, 'mi': mi, 'si': si, 'm1': m1, 'beta': mb,
                    'z': abs(mt - mi) / math.hypot(st, si), 'offset': mt / mi - 1,
                    'refinement': mt / m1 - 1, 'beta_over_lam': mb / mi}
    return out


def test_waiver_and_register_numbers_are_a60s(records):
    man, a = _analysis(records)
    d = _lambda_readings(a)
    w = _waiver()['R4']
    six = d['60']
    assert w['lambda_TFM_C2_pooled_s']['mean'] == pytest.approx(six['mt'], rel=1e-12)
    assert w['lambda_TFM_C2_pooled_s']['se'] == pytest.approx(six['st'], rel=1e-9)
    assert w['lambda_IFP_s']['mean'] == pytest.approx(six['mi'], rel=1e-12)
    assert w['lambda_IFP_s']['se'] == pytest.approx(six['si'], rel=1e-9)
    assert w['z'] == pytest.approx(six['z'], rel=1e-9)
    g = json.loads((records / A60_GATE[0]).parent.joinpath('analysis', 'gates.json').read_text())
    assert g['R4_lambda']['pass'] is False
    assert g['R4_lambda']['z_abs'] == pytest.approx(six['z'], rel=1e-9)
    assert g['R4_refinement']['value'] == pytest.approx(abs(six['refinement']), rel=1e-9)
    # the phrases of the register and the waiver, as written
    text = (REG / REGISTER).read_text()
    assert f"z = {six['z']:.3f}" in text
    assert f"{-100 * six['offset']:.3f} %" in text
    assert f"{100 * six['refinement']:.3f} %" in text
    assert f"{six['beta']:.7f}/{six['mi']:.4e}".replace('e-04', 'e-4') in text
    assert f"{six['beta_over_lam']:.1f} rad/s" in text
    assert f"z = {d['20']['z']:.3f} at 20" in text
    assert f"{d['20']['z']:.3f}" == '1.578'
    assert w['reading'].startswith(f"Lambda_TFM(C2) pooled {-100 * six['offset']:.3f} % below")


def test_ruling_record_pin(records):
    assert _sha_file(records / P5_RECORD[0]) == P5_RECORD[1]


def test_without_records_the_records_tests_skip(monkeypatch, tmp_path):
    monkeypatch.setenv(RECORDS_ENV, str(tmp_path / 'absent'))
    assert _records_root() is None
