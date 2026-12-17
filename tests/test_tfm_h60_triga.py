"""TASK-20261127-01 P3a: the 60-replica paper-H TRIGA cases and their register.

New files (commit ``bc6d43a2`` on ``f351db41``): ``configs/tfm/triga_h60_R1.yaml``,
``triga_h60_A.yaml`` and ``configs/tfm/registers/triga_h60.yaml``.

Every expected value is this module's. The npz pins of seeds 21-60 were hashed by the test
author from the owl exports (``sha256sum`` of each ``tfm_b_matrices.npz``, the twin seed-20
export included as a refusal); the P3b step-1 analysis, its gates, the P2 record and the
base files were hashed likewise. The expected configs are built from ``triga_h_R1`` and
``triga_h_A`` by the card's change table as corrected in the execution record (name,
description, ``outputs.dir``, ``source.replicas``, ``verification.identity.analysis``,
``reporting.register``); the register's numbers are re-derived here from the analysis
(per-replica means, se = sd/sqrt(n), unpaired z = difference / sqrt(se_a^2 + se_b^2), the
paired z of the per-replica ratio, alpha = (rho - beta)/Lambda). Nothing is read from the
implementer's tooling or records.

Default suite (no records needed):

1. Layout: the three files exist; the base cases and register are byte-unchanged (pinned
   sha256 of the ``f351db41`` files); the three files are the last commit's on HEAD.
2. CH-1, raw and resolved: each new config equals the expected one; the differing keys are
   exactly the listed classes; seeds 1..60 in order, 1-20 the base's entries, 21-60 the P2
   exports (s38 its second attempt), the twin never; A and R1 share replicas, analysis and
   register. Without the records the loads take a stub analysis in both files.
3. The identity analysis pin: P3b step 1's 60-replica ``analysis.json`` (6313b787), not
   P5's 20-replica one (08a0c9a2).
4. The register: pin, load, ids, match patterns, owners, entry keys and order of
   ``triga_h.yaml``; the texts quote the 60-replica numbers (table below), none of the
   20-replica numbers outside an "at 20 replicas" phrase, and no unaccounted number.

Records tests (skip, naming ``00runs/``, unless the gitignored records are found in this
tree, the main checkout of a linked worktree, or ``$MSRNOISE_H60T_RECORDS_ROOT``): every
pin verifies (an export npz against its manifest's ``artifacts_sha256``, in full with
``MSRNOISE_H60T_HASH_RECORDS=1``); the 60 replicas are the analysis's exports by manifest
sha256 and ``verification.check_analysis_replicas`` passes on them (and refuses P5's
analysis, a dropped and a repeated replica); seeds 1-20 are P5's; the P2 index and record
agree with the pins; the register's numbers are the analysis's.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from msrnoise import config
from msrnoise.tfm import compare
from msrnoise.tfm import verification as vf
from msrnoise.tfm.validate import TFMDataError

from path_probe import readable_dir, readable_file
from support_tfm import _classes, _flat, _pinned, _real_roots, _sha_file

ROOT = Path(__file__).resolve().parents[1]
TFM = ROOT / 'configs' / 'tfm'
REG = TFM / 'registers'
IMPL = 'bc6d43a2'
RECORDS_ENV = 'MSRNOISE_H60T_RECORDS_ROOT'
HASH_ENV = 'MSRNOISE_H60T_HASH_RECORDS'
R = '../../00runs/'

CASES = ('triga_h60_R1', 'triga_h60_A')
NEW_BASE = {'triga_h60_R1': 'triga_h_R1', 'triga_h60_A': 'triga_h_A'}
REGISTER = 'triga_h60.yaml'
REGISTER_BASE = 'triga_h.yaml'
REGISTER_SHA256 = '53bc19d9ca79b8c0e8f901114613b6a398fed96ea2fd3431e9c2de93ae3f7be1'
NEW_FILES = sorted([f'configs/tfm/{c}.yaml' for c in CASES]
                   + [f'configs/tfm/registers/{REGISTER}'])

# base files at f351db41 (git show f351db41:<path> | sha256sum)
BASE_FILE_SHA256 = {
    'triga_h_R1.yaml': '940fb31d0e7e0b58765a6d31276af68c1f6b55e7ff60e80fd773de60d893fc9f',
    'triga_h_A.yaml': '4a354db7132470c4f31ffd7d487d9c1ad9d4be956e1a43d43606dabf536bd93b',
    'registers/triga_h.yaml': 'e6b1468211eab06759c0f15f0cce4a55ceb7c02025eef9afdfde836905cb1423',
}

# P3b step 1: tools/tfm_b_p3.py analyze over the 60 exports (sha256 of the files)
ANALYSIS = ('TASK-20261127-01/P3b/identity_analysis/analysis.json',
            '6313b787b2a69c25e9d001f8f225878af4ca4dad3d7e4c7574804c93ca25c92f')
GATES = ('TASK-20261127-01/P3b/identity_analysis/gates.json',
         '2f12d0c7864813e41429514e1318d9a69d1bab94f17eb4e9a175b168dc7f1aa7')
GATES_SUMMARY = {'G2': False, 'G6': True, 'lambda_resolved_vs_IFP_2sigma': False,
                 'neutrality': False}
# P5's 20-replica analysis (the base cases' pin)
ANALYSIS_20 = ('TASK-20261121-03/P5/identity_analysis/analysis.json',
               '08a0c9a279b7560b19bf7d3fb765cdf55dfe80721a5cd6642c0562c3a7edaa78')
P2_RECORD = ('TASK-20261127-01/P2/p2_record.json',
             '824fa94c5c67a5137a302bcc428fc13b61f8d9b409b1fe8b50b6fb7d4aef14b9')
P2_INDEX = 'TASK-20261127-01/P2/records_index.json'

# seeds 21-60: the P2 exports (sha256 of tfm_b_matrices.npz, hashed by the test author)
P2_REPLICAS = [
    (21, 'TASK-20261127-01-P2-1-s21-t1-export-2026-11-27', 'f508611bfe42c3a3ec0cac01f441ebb4cb61c4618a6e41f1dba18dec7a96a155'),
    (22, 'TASK-20261127-01-P2-1-s22-t1-export-2026-11-27', '85297d893550bb0cefc68e6a90e0c00328adf5eb1af8799643fbaf049949afa6'),
    (23, 'TASK-20261127-01-P2-1-s23-t1-export-2026-11-27', '2e211ff016a6375e509fdaadb0fe554c6dfef783699dd3a71733543178167b50'),
    (24, 'TASK-20261127-01-P2-1-s24-t1-export-2026-11-27', '91403f363a3bdbbe026fa7e080facf751c498b29671a2cce0bedffa95516645e'),
    (25, 'TASK-20261127-01-P2-1-s25-t1-export-2026-11-27', '5fa59f334fa14ac23bc54dcf22a2aaf187cbfcced782f644278fcb43c08a5e55'),
    (26, 'TASK-20261127-01-P2-1-s26-t1-export-2026-11-27', 'b8898d5c2089e31fa7bc2942221e1dae18c21b4c9f3922e8d35e5787efa255c0'),
    (27, 'TASK-20261127-01-P2-1-s27-t1-export-2026-11-27', '3f7e8436160709437839685f909219c5ffb2f8ba6e552c103e6c7fc852ebf654'),
    (28, 'TASK-20261127-01-P2-1-s28-t1-export-2026-11-27', 'd854c6ee9c01e8a4160c9aabe510fdd9ccfdd13b10b23e81013cae704fbbca44'),
    (29, 'TASK-20261127-01-P2-1-s29-t1-export-2026-11-27', '9ed6560bd8df0e1ada79482d3260e15a1966ebc72b5b25732f5d587b931319c2'),
    (30, 'TASK-20261127-01-P2-1-s30-t1-export-2026-11-27', '221ac36724f59577e94dd333db56afba03058b884b5b537f9964b9a2a7fdbbf8'),
    (31, 'TASK-20261127-01-P2-1-s31-t1-export-2026-11-27', '48dd86e7ebcbcd441edd2c5b5b17748effd1a309abec5d87ee1eed00933c71cd'),
    (32, 'TASK-20261127-01-P2-1-s32-t1-export-2026-11-27', '1c8bf4f883a40b66f9eb2d5c5bfd010219d89ed5158e24b709d22a06f4d89d24'),
    (33, 'TASK-20261127-01-P2-1-s33-t1-export-2026-11-27', '920ea3a7f9c861e6a52762a3fe81052bd55b1f27106322632ce084e5726bc83f'),
    (34, 'TASK-20261127-01-P2-1-s34-t1-export-2026-11-27', 'f39d3179f931356f02686c8a15da4e74f79ad1024643df89089cf7a4c5d59d05'),
    (35, 'TASK-20261127-01-P2-1-s35-t1-export-2026-11-27', '7dfdbfb4e7948f1ff4d89c7a5bfd27b5087f2eb770a546f8d331efa8a1922b13'),
    (36, 'TASK-20261127-01-P2-1-s36-t1-export-2026-11-27', '9d8a14a94eb7dc70a68e09ca9af021d153e84a9240be527e68fa4b4df6573abb'),
    (37, 'TASK-20261127-01-P2-1-s37-t1-export-2026-11-27', '7905f7e3a6829ba5cdd5cd9046d8ac5ceba30ba707015a26c1e535d108db4a78'),
    (38, 'TASK-20261127-01-P2-1-s38-t2-export-2026-11-27', '3a6ba051761d4904c258333af7ef94fbc814c55311bcb675343b9bb2d97978dd'),
    (39, 'TASK-20261127-01-P2-1-s39-t1-export-2026-11-27', '704c6686e24689c89ce6a45b566f4a49f18e85de819fe4eb6585fa74256b03e2'),
    (40, 'TASK-20261127-01-P2-1-s40-t1-export-2026-11-27', 'f2edff825e68f0f588e6208e6a7df78489fa8be90ff85f1a9a5a0ae869092a21'),
    (41, 'TASK-20261127-01-P2-1-s41-t1-export-2026-11-27', '196b0441d6bd6ce2f98d2c8f7ab8fd92611c5f248fd05d7ced98b6d5ca1d040a'),
    (42, 'TASK-20261127-01-P2-1-s42-t1-export-2026-11-27', '874b9777c46fe2f86c4a4ff9070bedd5d80d271adff8b150abec7b829f0e5832'),
    (43, 'TASK-20261127-01-P2-1-s43-t1-export-2026-11-27', 'dcce4b272f088147029b5f21424a74641ef9a2b7d1b27f1fce8b8eb101a57bb1'),
    (44, 'TASK-20261127-01-P2-1-s44-t1-export-2026-11-27', '9e8f741a71a333bc307fc6111905e676b2a7dad38d650cee115e32ba90cfc26c'),
    (45, 'TASK-20261127-01-P2-1-s45-t1-export-2026-11-27', '9af11efba89ceeb178ed964384c8d34552f04b24400ef4c41985f8ee1f490de7'),
    (46, 'TASK-20261127-01-P2-1-s46-t1-export-2026-11-27', '30a64001b6c9b105cc31c377a89c8f396fc4f17d3b5d3e7deaee764c6246aec1'),
    (47, 'TASK-20261127-01-P2-1-s47-t1-export-2026-11-27', 'a8aac4eba7622c762b322f89a3ff22081c12a020431ef638d3eb2546d17f929f'),
    (48, 'TASK-20261127-01-P2-1-s48-t1-export-2026-11-27', '1e0631024c6edbffd5ac0c8e3d194b97f7920ddbd1a56d2717f2e8412735fdb9'),
    (49, 'TASK-20261127-01-P2-1-s49-t1-export-2026-11-27', '608bef2c8e9566cb4b90a7298b9f5c35be3cb7539820755ce034ab1397267630'),
    (50, 'TASK-20261127-01-P2-1-s50-t1-export-2026-11-27', '9727b7d9f8372e59267cdeb35836558f10134520ac5580f3e17e5bba5755570d'),
    (51, 'TASK-20261127-01-P2-1-s51-t1-export-2026-11-27', 'fa3ae4d6eac8680ef97f2147e2c8e448a5c5bed22667e1ef9d01bfb236dcdb23'),
    (52, 'TASK-20261127-01-P2-1-s52-t1-export-2026-11-27', '1e0c4c41ffe0a032b0a23c4686e1069b67e5eeb0e68dfb7aef2239c333456ac0'),
    (53, 'TASK-20261127-01-P2-1-s53-t1-export-2026-11-27', 'ac7773c7af2b6ea896530e57c7ea76174b6f49db3b6506ab084c2c3fd3d6a0c6'),
    (54, 'TASK-20261127-01-P2-1-s54-t1-export-2026-11-27', 'a3a1989f3af448975826fc1dfc0aada60a17e616a13f30c6f5bdae4531191673'),
    (55, 'TASK-20261127-01-P2-1-s55-t1-export-2026-11-27', '19b0cc723f79d48c7b16813ae8fb72acc4be88a7b7e63702b0808430c0b1172b'),
    (56, 'TASK-20261127-01-P2-1-s56-t1-export-2026-11-27', '6e259b706a6a725a31d7940643a48675f3883d2d52c51638360bcf14e3ba035d'),
    (57, 'TASK-20261127-01-P2-1-s57-t1-export-2026-11-27', '569794b307bcae6405d58f038114c901e15a644b408064f6eaabf2402b13a56e'),
    (58, 'TASK-20261127-01-P2-1-s58-t1-export-2026-11-27', 'c99b267a7b9f719c750c30ebca54cd91d355cdf97a045501d566b757d6a83dbb'),
    (59, 'TASK-20261127-01-P2-1-s59-t1-export-2026-11-27', '0b85a8c712bdd1f69359eb4300bcde1b6429b0631bfd37569672df880a017b82'),
    (60, 'TASK-20261127-01-P2-1-s60-t1-export-2026-11-27', '1f802a74c1b3efcd7634bb965e1186b989172d5fccfe6a2d7918b0866e4e2963'),
]
# the packing twin of seed 20 (P2 TW), never a replica
TWIN = ('TASK-20261127-01-P2-1-s20t-t1-export-2026-11-27',
        '9319f4f9e6fa92d80295997905034f8e6e66cef3dde0d0c16c80d7a00c05ffe6')

# CH-1: the listed key classes (flat keys, list indices collapsed)
LISTED = ('name', 'outputs.dir', 'source.replicas', 'verification.identity.analysis',
          'reporting.register')
LISTED_RESOLVED_EXTRA = ('identity_analysis',)
_BOOKKEEPING = ('source_path', 'sha256', 'physics_sha256')


# ------------------------------------------------------------------ helpers

def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git(*args, timeout=60):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True,
                          timeout=timeout, env=_git_env())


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


def _p2_entries() -> list:
    return [{'id': f'seed{i}', 'path': f'{R}{d}/export', 'sha256': s}
            for i, d, s in P2_REPLICAS]


def expected_raw(case: str, analysis=None) -> dict:
    """The new config as the card builds it from triga_h_<mesh> (description excluded).
    ``analysis`` replaces the identity analysis pin (stub loads)."""
    e = _strip_description(_raw(TFM / f'{NEW_BASE[case]}.yaml'))
    e['name'] = case
    e['outputs'] = dict(e['outputs'], dir=f'00runs/tfm_c/{case}')
    src = e['source']
    assert [r['id'] for r in src['replicas']] == [f'seed{i}' for i in range(1, 21)]
    src['replicas'] = src['replicas'] + _p2_entries()
    e['verification']['identity']['analysis'] = analysis or {'path': R + ANALYSIS[0],
                                                             'sha256': ANALYSIS[1]}
    e['reporting']['register'] = {'path': f'registers/{REGISTER}', 'sha256': REGISTER_SHA256,
                                  'require_registered': True}
    return e


# ------------------------------------------------------------------ records and staging


def _records_root():
    env = os.environ.get(RECORDS_ENV)
    roots = [Path(env)] if env else _real_roots()
    for r in roots:
        if (readable_file(r / '00runs' / ANALYSIS[0])
                and readable_file(r / '00runs' / P2_REPLICAS[-1][1] / 'export' / 'manifest.json')
                and readable_file(r / '00runs' / ANALYSIS_20[0])):
            return r
    return None


@pytest.fixture(scope='module')
def records_root():
    return _records_root()


@pytest.fixture(scope='module')
def records(records_root):
    if records_root is None:
        pytest.skip('the P3a input records (the gitignored 00runs/TASK-20261127-01 P3b '
                    'analysis and P2 exports, the TASK-20261121-03 P3 exports and P5 '
                    'analysis) are absent')
    return records_root / '00runs'


_STUB = {'kind': 'analysis', 'phase': 'TFM-B P3', 'replicas': [],
         'note': 'test stub: the P3b analysis is a gitignored record'}


@pytest.fixture(scope='module')
def stage(tmp_path_factory, records_root):
    """A copy of the four configs and the registers in a scratch tree whose 00runs/ links
    to the records' (when found); a stub identity analysis beside."""
    top = tmp_path_factory.mktemp('h60t_stage')
    tfm = top / 'configs' / 'tfm'
    tfm.mkdir(parents=True)
    for name in list(CASES) + list(NEW_BASE.values()):
        shutil.copyfile(TFM / f'{name}.yaml', tfm / f'{name}.yaml')
    shutil.copytree(REG, tfm / 'registers')
    if records_root is not None:
        (top / '00runs').symlink_to((records_root / '00runs').resolve(),
                                    target_is_directory=True)
    stub = top / 'stub' / 'analysis.json'
    stub.parent.mkdir()
    stub.write_text(json.dumps(_STUB))
    return {'tfm': tfm, 'records': records_root is not None,
            'stub': {'path': '../../stub/analysis.json', 'sha256': _sha_file(stub)}}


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


def _with_stub(stage, case_path: Path, tag: str) -> Path:
    doc = _raw(case_path)
    doc['verification']['identity']['analysis'] = dict(stage['stub'])
    return _write(stage, f'_stub_{tag}', doc)


def _new_path(stage, case) -> Path:
    if not stage['records']:
        return _with_stub(stage, stage['tfm'] / f'{case}.yaml', f'new_{case}')
    return stage['tfm'] / f'{case}.yaml'


def _base_path(stage, case) -> Path:
    base = NEW_BASE[case]
    if not stage['records']:
        return _with_stub(stage, stage['tfm'] / f'{base}.yaml', f'base_{base}')
    return stage['tfm'] / f'{base}.yaml'


def _expected_path(stage, case) -> Path:
    analysis = None if stage['records'] else dict(stage['stub'])
    return _write(stage, f'_expected_{case}', expected_raw(case, analysis=analysis))


def _strip_loaded(c: dict) -> dict:
    c = copy.deepcopy(c)
    for k in ('source_path', 'sha256'):
        c.pop(k)
    c['resolved_config'].pop('description', None)
    c['resolved_config'].pop('name', None)
    c.pop('name', None)
    return c


# ================================================================== 1. layout and CH-4

def test_layout_three_new_files():
    for case in CASES:
        assert (TFM / f'{case}.yaml').is_file(), case
    assert (REG / REGISTER).is_file()
    assert sorted(p.name for p in TFM.glob('triga_h60_*.yaml')) == sorted(
        f'{c}.yaml' for c in CASES)
    assert _sha_file(REG / REGISTER) == REGISTER_SHA256


@pytest.mark.parametrize('rel', sorted(BASE_FILE_SHA256))
def test_base_files_byte_unchanged(rel):
    assert _sha_file(TFM / rel) == BASE_FILE_SHA256[rel]


def _latest_commit_of_new_files():
    """The last commit on HEAD touching the three files (the implementation commit or a
    later fix of it, e.g. 175d8e8e's header comments); None without git or such a commit."""
    p = _git('log', '-1', '--format=%H', 'HEAD', '--', *NEW_FILES)
    sha = p.stdout.decode().strip() if p.returncode == 0 else ''
    return sha or None


def test_committed_files_equal_the_implementation_commit():
    """The three files of this tree are the committed ones, at the last commit on HEAD
    that touches them, which descends from the implementation commit (git-backed)."""
    if _git('cat-file', '-e', f'{IMPL}^{{commit}}').returncode != 0:
        pytest.skip(f'commit {IMPL} is not in this repository')
    latest = _latest_commit_of_new_files()
    if latest is None:
        pytest.skip('no commit on HEAD touches the three files')
    assert _git('merge-base', '--is-ancestor', IMPL, latest).returncode == 0, latest
    for rel in NEW_FILES:
        p = _git('show', f'{latest}:{rel}')
        assert p.returncode == 0, rel
        assert p.stdout == (ROOT / rel).read_bytes(), rel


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
    assert d['name'] == case != base['name']
    assert d['outputs']['dir'] == f'00runs/tfm_c/{case}' != base['outputs']['dir']
    assert d['outputs'] == dict(base['outputs'], dir=f'00runs/tfm_c/{case}')
    assert 'from the 20 paper-H' in base['description']
    assert d['description'] == base['description'].replace('from the 20 paper-H',
                                                           'from the 60 paper-H')
    assert f"mesh {case.rsplit('_', 1)[1]} " in d['description']


@pytest.mark.parametrize('case', CASES)
def test_replicas_are_seed1_to_seed60(case):
    d = _raw(TFM / f'{case}.yaml')
    base = _raw(TFM / f'{NEW_BASE[case]}.yaml')
    reps = d['source']['replicas']
    assert [r['id'] for r in reps] == [f'seed{i}' for i in range(1, 61)]
    assert reps[:20] == base['source']['replicas']
    assert reps[20:] == _p2_entries()
    assert len({r['sha256'] for r in reps}) == 60
    assert len({r['path'] for r in reps}) == 60
    assert all(re.search(rf's{int(r["id"][4:]):02d}-', r['path']) for r in reps)
    assert all(r['path'].endswith('-export-2026-11-27/export') for r in reps[20:])
    # the seed-38 export is its second attempt; no run (-out-) directory
    assert reps[37]['path'] == R + 'TASK-20261127-01-P2-1-s38-t2-export-2026-11-27/export'
    assert not any('-out-' in r['path'] for r in reps)


@pytest.mark.parametrize('case', CASES)
def test_the_packing_twin_is_never_a_replica(case):
    reps = _raw(TFM / f'{case}.yaml')['source']['replicas']
    assert TWIN[1] not in {r['sha256'] for r in reps}
    assert not any('s20t' in r['path'] or TWIN[0] in r['path'] for r in reps)
    assert not any(r['id'].endswith('t') or 'twin' in r['id'] for r in reps)


def test_both_meshes_share_replicas_analysis_and_register():
    r1, a = (_raw(TFM / f'{c}.yaml') for c in CASES)
    assert r1['source']['replicas'] == a['source']['replicas']
    assert (r1['verification']['identity']['analysis']
            == a['verification']['identity']['analysis'])
    assert r1['reporting']['register'] == a['reporting']['register']
    assert r1['source']['cluster_build_record'] == a['source']['cluster_build_record']


@pytest.mark.parametrize('case', CASES)
def test_resolved_config_equals_the_expected_one(stage, case):
    got = _strip_loaded(_load(_new_path(stage, case)))
    exp = _strip_loaded(_load(_expected_path(stage, case)))
    assert _diff_keys(exp, got) == []
    assert got == exp


@pytest.mark.parametrize('case', CASES)
def test_resolved_differences_are_exactly_the_listed_key_classes(stage, case):
    base = _load(_base_path(stage, case))
    new = _load(_new_path(stage, case))
    assert new['physics_sha256'] != base['physics_sha256']
    keys = []
    for k in _diff_keys(_strip_loaded(base), _strip_loaded(new)):
        if k.startswith('resolved_config.'):
            k = k[len('resolved_config.'):]
        keys.append(k)
    keys = [k for k in keys if k not in _BOOKKEEPING and k != 'description']
    listed = tuple(c for c in LISTED if c != 'name') + LISTED_RESOLVED_EXTRA
    if not stage['records']:     # both files take the stub analysis: no difference there
        listed = tuple(c for c in listed if 'analysis' not in c)
    hit, bad = _classes(keys, listed)
    assert bad == []
    assert hit == set(listed)


# ================================================================== 3. the identity analysis

@pytest.mark.parametrize('case', CASES)
def test_identity_analysis_is_the_60_replica_analysis(case):
    d = _raw(TFM / f'{case}.yaml')
    ident = d['verification']['identity']
    assert ident['analysis'] == {'path': R + ANALYSIS[0], 'sha256': ANALYSIS[1]}
    assert ident['analysis']['sha256'] != ANALYSIS_20[1]
    assert 'gate_record' not in ident
    base = _raw(TFM / f'{NEW_BASE[case]}.yaml')['verification']['identity']
    assert base['analysis'] == {'path': R + ANALYSIS_20[0], 'sha256': ANALYSIS_20[1]}
    assert {k: v for k, v in ident.items() if k != 'analysis'} == {
        k: v for k, v in base.items() if k != 'analysis'}


# ================================================================== 4. the register

def _reg(name) -> dict:
    return _raw(REG / name)


@pytest.mark.parametrize('case', CASES)
def test_register_pin_of_each_case_loads(case):
    reg = _raw(TFM / f'{case}.yaml')['reporting']['register']
    assert reg == {'path': f'registers/{REGISTER}', 'sha256': REGISTER_SHA256,
                   'require_registered': True}
    assert reg['sha256'] == _sha_file(REG / REGISTER)
    assert reg['sha256'] != BASE_FILE_SHA256['registers/triga_h.yaml']
    assert compare.load_register(REG / REGISTER, reg['sha256']) is not None


def test_register_layout_equals_the_h_register():
    base, new = _reg(REGISTER_BASE), _reg(REGISTER)
    assert new['name'] == 'triga_h60' and base['name'] == 'triga_h'
    assert len(base['entries']) == len(new['entries']) == 25
    assert [(e['id'], e['match'], e['owner']) for e in new['entries']] == [
        (e['id'], e['match'], e['owner']) for e in base['entries']]
    assert set(new) == set(base)
    for b, n in zip(base['entries'], new['entries']):
        assert set(n) == set(b), n['id']
    # the base's texts that cite no replica number stay word for word
    same = [n['id'] for b, n in zip(base['entries'], new['entries']) if b == n]
    assert 'secondary-convention' in same and 'kernel-form-high-omega' in same


# The 60-replica numbers of registers/triga_h60.yaml: (where, phrase, the phrase's
# numbers by derivation key). 'header' is the comment header, else an entry id (its
# cause_hypothesis, notes and next_experiment). The keys ending in _20 are the first 20
# replicas of the same analysis; the r6_* and w3_* keys are P3's R-6 and P4's W3 quoted
# from triga_h.yaml (test_tfm_h_p5 derives them). Each other key is re-derived from the
# analysis by test_register_numbers_against_the_analysis.
H60_NUMBERS = [
    ('header', 'Lambda_TFM/Lambda_IFP (resolved, pooled) 1.0768 on A (z 161.6) and 1.0127 on '
               'R1 (z 26.9; paired 29.6)',
     [('lam_ratio_A', '1.0768'), ('lam_z_A', '161.6'), ('lam_ratio_R1', '1.0127'),
      ('lam_z_R1', '26.9'), ('lam_paired_R1', '29.6')]),
    ('header', "A Lambda_TFM 6.3 % above R1's", [('lam_A_over_R1', '6.3')]),
    ('header', 'R1 resolved Lambda of the primary seed against IFP +1.391 % (z 3.799, the '
               "analysis's lambda_check, gate lambda_resolved_vs_IFP_2sigma false)",
     [('lc_rel', '+1.391'), ('lc_z', '3.799')]),
    ('header', 'beta_TFM (resolved, pooled) against beta_IFP -0.25 % on R1 (z -1.25) and '
               '-0.99 % on A (z -4.94)',
     [('beta_rel_R1', '-0.25'), ('beta_z_R1', '-1.25'), ('beta_rel_A', '-0.99'),
      ('beta_z_A', '-4.94')]),
    ('header', 'beta_IFP 7.162e-3, Lambda_IFP 5.1318e-5 s, beta/Lambda 139.6 rad/s',
     [('beta_ifp', '7.162e-3'), ('lam_ifp', '5.1318e-5'), ('beta_over_lam', '139.6')]),
    ('header', 'alpha_TFM,PK on R1 -241.83 +- 0.89 1/s against alpha_PK(IFP) -245.26 +- 0.92 '
               '1/s, -1.40 % (z 2.68 > 2; at 20 replicas -1.39 %, z 1.44)',
     [('g2_tfm', '-241.83'), ('g2_tfm_se', '0.89'), ('g2_ifp', '-245.26'),
      ('g2_ifp_se', '0.92'), ('g2_rel', '-1.40'), ('g2_z', '2.68'), ('g2_rel_20', '-1.39'),
      ('g2_z_20', '1.44')]),
    ('header', 'At 20 replicas (P3 R-6): Lambda_c^op against k Lambda_IFP +1.24 % (z 14.8, '
               'paired 20.3), Lambda_c^op = k_TFM Lambda_TFM within 3.3e-9',
     [('r6_rel', '+1.24'), ('r6_z', '14.8'), ('r6_paired', '20.3'), ('r6_k_lambda', '3.3e-9')]),
    ('header', '|O| <= B95 = 0.39 % (O -0.059 %)', [('w3_b95', '0.39'), ('w3_o', '-0.059')]),
    ('A-lambda-bias-ifp', 'Mesh A carries a +7.68 % Lambda bias against IFP (60 replicas: '
                          'Lambda_TFM/Lambda_IFP = 1.0768 on A, 1.0127 on R1)',
     [('lam_bias_A', '+7.68'), ('lam_ratio_A', '1.0768'), ('lam_ratio_R1', '1.0127')]),
    ('A-lambda-bias-ifp-scalar', 'Mesh A carries a +7.68 % Lambda bias against IFP',
     [('lam_bias_A', '+7.68')]),
    ('A-lambda-bias-cross-mesh', "Mesh A carries a +7.68 % Lambda bias (A Lambda_TFM about "
                                 "6.3 % above R1's, 60 replicas)",
     [('lam_bias_A', '+7.68'), ('lam_A_over_R1', '6.3')]),
    ('A-lambda-bias-cross-mesh', 'beta/Lambda (~140 rad/s)', [('beta_over_lam_0', '140')]),
    ('A-lambda-bias-cross-mesh-scalar', 'Mesh A carries a +7.68 % Lambda bias',
     [('lam_bias_A', '+7.68')]),
    ('beta-tfm-vs-ifp', '-0.25 % on R1 (z -1.25) and -0.99 % on A (z -4.94), with the '
                        'per-family TFM fraction of family 3 below IFP at |z| > 2',
     [('beta_rel_R1', '-0.25'), ('beta_z_R1', '-1.25'), ('beta_rel_A', '-0.99'),
      ('beta_z_A', '-4.94')]),
    ('beta-tfm-vs-ifp-scalar', 'beta_TFM against IFP: -0.25 % on R1, -0.99 % on A',
     [('beta_rel_R1', '-0.25'), ('beta_rel_A', '-0.99')]),
    ('beta-tfm-vs-ifp-high', 'R1 -0.25 %, A -0.99 %',
     [('beta_rel_R1', '-0.25'), ('beta_rel_A', '-0.99')]),
    ('eigen-vs-fixed-source-moments', '|O| <= B95 = 0.39 % (O -0.059 %, four groups)',
     [('w3_b95', '0.39'), ('w3_o', '-0.059')]),
    ('born-type-independence', 'paired over the 60 replicas', []),
    ('element-mean-time-dispersion', 'the 60 replicas of 1e7 histories', [('budget', '1e7')]),
    ('r1-lambda-vs-ifp', 'R1 Lambda against IFP at 60 replicas: Lambda_TFM/Lambda_IFP 1.0127 '
                         '(z 26.9), the resolved R1 Lambda of the primary seed +1.391 % (z '
                         '3.799); at 20 replicas Lambda_c^op of the two-moment R1 operator was '
                         '+1.24 % against k Lambda_IFP (P3 R-6, z 14.8, paired 20.3; '
                         'Lambda_c^op = k_TFM Lambda_TFM within 3.3e-9)',
     [('lam_ratio_R1', '1.0127'), ('lam_z_R1', '26.9'), ('lc_rel', '+1.391'), ('lc_z', '3.799'),
      ('r6_rel', '+1.24'), ('r6_z', '14.8'), ('r6_paired', '20.3'),
      ('r6_k_lambda', '3.3e-9')]),
    ('r1-lambda-vs-ifp', 'alpha_TFM,PK on R1 -1.40 % from alpha_PK(IFP) (z 2.68, G2 of the '
                         '60-replica analysis)', [('g2_rel', '-1.40'), ('g2_z', '2.68')]),
    ('r1-lambda-vs-ifp-scalar', 'the pooled R1 Lambda_TFM/Lambda_IFP is 1.0127 (z 26.9) and the '
                                'resolved R1 Lambda_TFM of the primary seed +1.391 % above '
                                'Lambda_IFP (z 3.799); at 20 replicas Lambda_c^op of the '
                                'two-moment R1 operator was +1.24 % above k Lambda_IFP (P3 R-6, '
                                'z 14.8)',
     [('lam_ratio_R1', '1.0127'), ('lam_z_R1', '26.9'), ('lc_rel', '+1.391'), ('lc_z', '3.799'),
      ('r6_rel', '+1.24'), ('r6_z', '14.8')]),
    ('r1-lambda-vs-ifp-scalar', "which P4's W3 bounds at |O| <= 0.39 %", [('w3_b95', '0.39')]),
    ('r5-family-5-beta-vs-ifp', 'family 5 beta_TFM 1.13960e-3 against beta_IFP 1.14774e-3, '
                                '-0.71 % (z -1.66), within |z| <= 2 (P3 R-5 at 20 replicas: '
                                '-1.88 %, z -3.39, a finding); family 3 -1.05 % (z -2.32) '
                                'recorded, the only family above |z| = 2; families 1, 2, 4, 6 '
                                'within |z| <= 1.19',
     [('fam5_tfm', '1.13960e-3'), ('fam5_ifp', '1.14774e-3'), ('fam5_rel', '-0.71'),
      ('fam5_z', '-1.66'), ('fam5_rel_20', '-1.88'), ('fam5_z_20', '-3.39'),
      ('fam3_rel', '-1.05'), ('fam3_z', '-2.32'), ('fam_other_absz', '1.19')]),
]
# the 20-replica numbers of registers/triga_h.yaml that change at 60 (none may stay)
H20_STALE = ['1.0765', '85.6', '1.0124', '14.6', '3.656', '+7.65', '-0.30', '-1.03', '-3.71',
             '7.166e-3', '5.1335e-5', '1.13971e-3', '1.16159e-3', '-1.59', '-2.24']
# the 20-replica numbers kept as "at 20" comparisons, each with its phrase
H20_KEPT = {'-1.88': 'at 20 replicas: -1.88 %', '-3.39': 'z -3.39, a finding',
            '-1.39': 'at 20 replicas -1.39 %', '1.44': 'z 1.44)'}
# five-replica numbers quoted from registers/triga_h.yaml (also in triga_p3.yaml)
H_FIVE_REPLICA = [
    ('kernel-form-high-omega', '0.24 % / 0.44 % / 2.54 %'),
    ('kernel-form-high-omega', '0.81 % / 2.39 % / 13.5 %'),
    ('binning-shape', '0.018 % / 0.050 % / 0.26 %'),
    ('born-type-independence', '1.55e-7 s'),
    ('born-type-independence', '0.14 % / 0.18 % / 0.30 %'),
    ('r1-family-summed-delayed-kernel', '2.3e-5'),
    ('regional-higher-modes', '2.5e-3 to 2.8e-3'),
    ('regional-higher-modes', '31.6 rad/s'),
    ('r1-lambda-vs-ifp', 'z 1.98'),
    ('A-lambda-bias-ifp', '22.5 x 22.5 x 20 cm'),
]
# numbers of no record (as test_tfm_h_p5): the BT-4 bound, the budgets, the finding id,
# P7c's offset; the sha256 prefixes are digits only by chance
H_OTHER_NUMBERS = {'4.2e-7', '-4.2e-7', '1e5', '1e6', '1e7', '5e7558', '+0.97'}
_NUM = re.compile(r'(?<![\w.])[-+]?\d+\.\d+(?:e[-+]?\d+)?|(?<![\w.])[-+]?\d+e[-+]?\d+')


def _norm_ws(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()


def _texts(name=REGISTER) -> dict:
    raw = (REG / name).read_text()
    header = _norm_ws(' '.join(re.sub(r'^#\s?', '', ln) for ln in raw.splitlines()
                               if ln.startswith('#')))
    out = {'header': header}
    for e in _reg(name)['entries']:
        out[e['id']] = _norm_ws(' '.join(str(e.get(k, '')) for k in
                                         ('cause_hypothesis', 'notes', 'next_experiment')))
    return out


def _whole_text(name=REGISTER) -> str:
    return _norm_ws(re.sub(r'(?m)^\s*#\s?', '', (REG / name).read_text()))


def test_register_quotes_the_60_replica_numbers():
    texts = _texts()
    written = {}
    for where, phrase, nums in H60_NUMBERS:
        assert _norm_ws(phrase) in texts[where], (where, phrase)
        assert _NUM.findall(phrase) == [w for _, w in nums if _NUM.fullmatch(w)], phrase
        for key, w in nums:
            assert w in phrase, (key, w)
            assert written.setdefault(key, w) == w, key


def test_register_keeps_no_stale_20_replica_number():
    text = _whole_text()
    found = set(_NUM.findall(text))
    assert sorted(found & set(H20_STALE)) == []
    for num, phrase in H20_KEPT.items():
        assert phrase in text, phrase
        assert text.count(num) == text.count(phrase) == 1, num
    # "20 replicas" only as the comparison "at 20 replicas"
    for m in re.finditer(r'\b20 replicas', text):
        assert text[max(0, m.start() - 3):m.start()].lower() == 'at ', text[m.start() - 30:m.end()]
    assert 'over the 20' not in text and 'sqrt(20)' not in text
    # every 20-replica quote of the base register is in H20_STALE or kept
    base_found = set(_NUM.findall(_whole_text(REGISTER_BASE)))
    assert set(H20_STALE) <= base_found
    assert {'-1.88', '-3.39'} <= base_found


def test_register_five_replica_quotes_are_the_base_registers():
    texts, base = _texts(), _whole_text(REGISTER_BASE)
    p3 = _norm_ws(re.sub(r'(?m)^\s*#\s?', '', (REG / 'triga_p3.yaml').read_text()))
    for where, phrase in H_FIVE_REPLICA:
        assert phrase in texts[where], (where, phrase)
        assert phrase in base and phrase in p3, phrase


def test_register_numbers_are_all_accounted_for():
    text = _whole_text()
    table = {w for _, _, nums in H60_NUMBERS for _, w in nums}
    p3 = {t.lstrip('+-') for t in _NUM.findall(
        _norm_ws(re.sub(r'(?m)^\s*#\s?', '', (REG / 'triga_p3.yaml').read_text())))}
    stray = sorted({t for t in _NUM.findall(text) if t not in table
                    and t not in H_OTHER_NUMBERS and t.lstrip('+-') not in p3})
    assert stray == []
    for t in H20_STALE:                 # the base-register allowance never admits these
        assert t not in _NUM.findall(text)


def test_register_header_names_the_analysis_and_the_base():
    header = _texts()['header']
    assert ANALYSIS[0] in header and ANALYSIS[1][:8] in header
    assert GATES[1][:8] in header
    assert BASE_FILE_SHA256['registers/triga_h.yaml'] in header
    assert ANALYSIS_20[1][:8] not in _whole_text()
    assert 'sqrt(60)' in header


# ================================================================== 5. records


def _pin_target(p: Path) -> Path:
    if readable_file(p):
        return p
    npz = sorted(p.glob('*.npz'))
    assert len(npz) == 1, (p, npz)
    return npz[0]


_SMALL = 1 << 26


def _verify_pin(target: Path, pin: str) -> str:
    """Hash small files; an export's large npz against the sha256 its manifest records
    (``artifacts_sha256`` or ``kernel_export``), in full with $MSRNOISE_H60T_HASH_RECORDS=1."""
    if target.stat().st_size <= _SMALL or os.environ.get(HASH_ENV) == '1':
        return _sha_file(target)
    man = json.loads((target.parent / 'manifest.json').read_text())
    if target.name in (man.get('artifacts_sha256') or {}):
        return man['artifacts_sha256'][target.name]
    ke = man.get('kernel_export') or {}
    assert ke.get('file') == target.name, target
    return ke['sha256']


@pytest.mark.parametrize('case', CASES)
def test_new_config_loads_with_every_pin_verifying(stage, records, case):
    p = stage['tfm'] / f'{case}.yaml'
    c = _load(p)
    assert c['name'] == case and c['source_kind'] == 'exports'
    assert c['identity_analysis']['sha256'] == ANALYSIS[1]
    assert Path(c['identity_analysis']['resolved_path']) == (records / ANALYSIS[0]).resolve()
    n, missing = 0, []
    for where, rel, pin in _pinned(_raw(p)):
        q = p.parent / rel
        if not (readable_file(q) or readable_dir(q)):
            missing.append(rel)
            continue
        assert _verify_pin(_pin_target(q), pin) == pin.lower(), (case, where)
        n += 1
    assert missing == []
    assert n >= 60 + 4 + 1 + 1


def _analysis(records, which=ANALYSIS) -> dict:
    assert _sha_file(records / which[0]) == which[1]
    return json.loads((records / which[0]).read_text())


def _datasets(records, reps) -> list:
    """Stand-ins of run_tfm's datasets for check_analysis_replicas: the replica id and
    its export manifest sha256 (the npz is not read)."""
    return [SimpleNamespace(label=r['id'],
                            manifest_sha256=_sha_file(records / r['path'][len(R):]
                                                      / 'manifest.json'))
            for r in reps]


def test_replicas_are_the_analysis_exports(records):
    a = _analysis(records)
    assert a['kind'] == 'analysis' and a['phase'] == 'TFM-B P3'
    assert a['gate_mesh'] == 'R1' and a['primary_seed'] == 1
    assert a['gates_summary'] == GATES_SUMMARY
    by_seed = {r['seed']: r['export_manifest_sha256'] for r in a['replicas']}
    assert sorted(by_seed) == list(range(1, 61)) and len(a['replicas']) == 60
    reps = _raw(TFM / f'{CASES[0]}.yaml')['source']['replicas']
    for i, (r, ds) in enumerate(zip(reps, _datasets(records, reps)), start=1):
        assert ds.manifest_sha256 == by_seed[i], i
        man = json.loads((records / r['path'][len(R):] / 'manifest.json').read_text())
        assert man['artifacts_sha256']['tfm_b_matrices.npz'] == r['sha256'], i
        if i > 20:
            assert man['budget']['seed'] == i, i


@pytest.mark.parametrize('case', CASES)
def test_check_analysis_replicas_passes_on_the_60(records, case):
    reps = _raw(TFM / f'{case}.yaml')['source']['replicas']
    ds = _datasets(records, reps)
    vf.check_analysis_replicas(_analysis(records), ds)
    # P5's 20-replica analysis lists none of seeds 21-60
    with pytest.raises(TFMDataError, match='other than once'):
        vf.check_analysis_replicas(_analysis(records, ANALYSIS_20), ds)
    with pytest.raises(TFMDataError, match='not in the case'):
        vf.check_analysis_replicas(_analysis(records), ds[:-1])
    # a replica the analysis does not list (the packing twin in place of seed 20)
    twin = SimpleNamespace(label='seed20', manifest_sha256=_sha_file(
        records / TWIN[0] / 'export' / 'manifest.json'))
    with pytest.raises(TFMDataError, match='other than once'):
        vf.check_analysis_replicas(_analysis(records), ds[:19] + [twin] + ds[20:])


def test_seeds_1_to_20_are_p5s(records):
    a60, a20 = _analysis(records), _analysis(records, ANALYSIS_20)
    s60 = {r['seed']: r['export_manifest_sha256'] for r in a60['replicas']}
    s20 = {r['seed']: r['export_manifest_sha256'] for r in a20['replicas']}
    assert sorted(s20) == list(range(1, 21))
    assert {i: s60[i] for i in s20} == s20


def test_p2_index_and_record_agree_with_the_pins(records):
    assert _sha_file(records / P2_RECORD[0]) == P2_RECORD[1]
    rec = json.loads((records / P2_RECORD[0]).read_text())
    assert rec['pooling']['seeds_21_60_pooled'] is True
    assert rec['pooling']['twin_pooled'] is False
    rows = json.loads((records / P2_INDEX).read_text())['rows']
    by_tag = {r['tag']: r for r in rows}
    assert sorted(by_tag) == sorted([f's{i}' for i in range(21, 61)] + ['s20t'])
    for i, d, npz in P2_REPLICAS:
        row = by_tag[f's{i}']
        assert row['export_dir'] == d and row['npz_sha256'] == npz, i
    assert by_tag['s20t']['export_dir'] == TWIN[0]
    assert by_tag['s20t']['npz_sha256'] == TWIN[1]


def _mean_se(v):
    import numpy as np
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def _unpaired(a, b):
    (ma, sa), (mb, sb) = _mean_se(a), _mean_se(b)
    return ma / mb - 1.0, (ma - mb) / math.hypot(sa, sb)


def _derived(a: dict) -> dict:
    """The register's numbers from the analysis, as written (this module's formulas)."""
    import numpy as np
    rep = sorted(a['replicas'], key=lambda r: r['seed'])
    assert [r['seed'] for r in rep] == list(range(1, 61))
    pooled = {m: [r['resolved'][m]['pooled'] for r in rep] for m in ('A', 'R1')}
    lam_ifp = [r['lambda_IFP_s'] for r in rep]
    beta_ifp = [r['beta_IFP'] for r in rep]
    d = {}
    for m in ('A', 'R1'):
        lam = [p['lambda_s'] for p in pooled[m]]
        d[f'lam_ratio_{m}'] = f"{_mean_se([p['lambda_over_IFP'] for p in pooled[m]])[0]:.4f}"
        d[f'lam_z_{m}'] = f'{_unpaired(lam, lam_ifp)[1]:.1f}'
        rel, z = _unpaired([p['beta'] for p in pooled[m]], beta_ifp)
        d[f'beta_rel_{m}'], d[f'beta_z_{m}'] = f'{100 * rel:+.2f}', f'{z:+.2f}'
    ratio = np.array([p['lambda_s'] for p in pooled['R1']]) / np.array(lam_ifp) - 1.0
    d['lam_paired_R1'] = f'{ratio.mean() / (ratio.std(ddof=1) / math.sqrt(ratio.size)):.1f}'
    d['lam_bias_A'] = f"{100 * (_mean_se([p['lambda_over_IFP'] for p in pooled['A']])[0] - 1):+.2f}"
    lam_a = _mean_se([p['lambda_s'] for p in pooled['A']])[0]
    lam_r1 = _mean_se([p['lambda_s'] for p in pooled['R1']])[0]
    d['lam_A_over_R1'] = f'{100 * (lam_a / lam_r1 - 1):.1f}'
    b, lm = _mean_se(beta_ifp)[0], _mean_se(lam_ifp)[0]
    d['beta_ifp'], d['lam_ifp'] = f'{1e3 * b:.3f}e-3', f'{1e5 * lm:.4f}e-5'
    d['beta_over_lam'], d['beta_over_lam_0'] = f'{b / lm:.1f}', f'{b / lm:.0f}'
    r1, li = np.array([p['lambda_s'] for p in pooled['R1']]), np.array(lam_ifp)
    d['lc_rel'] = f'{100 * (r1[0] / li[0] - 1):+.3f}'
    d['lc_z'] = f'{(r1[0] - li[0]) / math.hypot(r1.std(ddof=1), li.std(ddof=1)):.3f}'
    absz = {}
    for tag, n in (('', 60), ('_20', 20)):
        for f in (1, 2, 3, 4, 5, 6):
            t = [p['beta_by_family'][f - 1] for p in pooled['R1'][:n]]
            i = [r['beta_IFP_by_family'][f - 1] for r in rep[:n]]
            rel, z = _unpaired(t, i)
            d[f'fam{f}_rel{tag}'], d[f'fam{f}_z{tag}'] = f'{100 * rel:+.2f}', f'{z:+.2f}'
            if not tag:
                absz[f] = abs(z)
            if f == 5 and not tag:
                d['fam5_tfm'] = f'{1e3 * _mean_se(t)[0]:.5f}e-3'
                d['fam5_ifp'] = f'{1e3 * _mean_se(i)[0]:.5f}e-3'
    d['fam_other_absz'] = f'{max(absz[f] for f in (1, 2, 4, 6)):.2f}'
    d['_absz'] = absz
    # G2: alpha = (rho - beta)/Lambda per replica, R1 pooled against IFP
    at = np.array([(r['rho_combined'] - p['beta']) / p['lambda_s']
                   for r, p in zip(rep, pooled['R1'])])
    ai = np.array([(r['rho_combined'] - r['beta_IFP']) / r['lambda_IFP_s'] for r in rep])
    for tag, n in (('', 60), ('_20', 20)):
        (mt, st), (mi, si) = _mean_se(at[:n]), _mean_se(ai[:n])
        d[f'g2_rel{tag}'] = f'{100 * (mt / mi - 1):+.2f}'
        d[f'g2_z{tag}'] = f'{abs(mt - mi) / math.hypot(st, si):.2f}'
        if not tag:
            d['g2_tfm'], d['g2_tfm_se'] = f'{mt:.2f}', f'{st:.2f}'
            d['g2_ifp'], d['g2_ifp_se'] = f'{mi:.2f}', f'{si:.2f}'
    d['_alpha'] = (at, ai)
    return d


# P3's R-6 and P4's W3 at 20 replicas: the triga_h.yaml quotes (derived in test_tfm_h_p5)
_QUOTED_FROM_H = {'r6_rel', 'r6_z', 'r6_paired', 'r6_k_lambda', 'w3_b95', 'w3_o'}


def test_register_numbers_against_the_analysis(records):
    a = _analysis(records)
    d = _derived(a)
    for where, phrase, nums in H60_NUMBERS:
        for key, w in nums:
            if key in _QUOTED_FROM_H or key == 'budget':      # budget: the card's h-1e5
                continue
            assert d[key] == w, (key, d[key], w, where)
    # the only family above |z| = 2 at 60 is family 3 (the register's words)
    assert [f for f, z in d['_absz'].items() if z > 2] == [3]
    # the analysis's own G2 and lambda_check read the same
    g = json.loads((records / GATES[0]).read_text())
    assert _sha_file(records / GATES[0]) == GATES[1]
    at, ai = d['_alpha']
    assert max(abs(x - y) for x, y in zip(at, g['G2']['alpha_TFM_PK_per_replica']['values'])) \
        <= 1e-12 * max(abs(at))
    assert max(abs(x - y) for x, y in zip(ai, g['G2']['alpha_PK_IFP_per_replica']['values'])) \
        <= 1e-12 * max(abs(ai))
    assert f"{100 * g['G2']['relative_difference']:+.2f}" == d['g2_rel']
    assert f"{g['G2']['z']:.2f}" == d['g2_z'] and g['G2']['pass'] is False
    lc = g['lambda_check']
    assert lc['mesh'] == 'R1' and lc['variant'] == 'pooled'
    assert f"{100 * lc['resolved_over_IFP_minus_1']:+.3f}" == d['lc_rel']
    assert f"{lc['vs_IFP_z']:.3f}" == d['lc_z'] and lc['vs_IFP_pass_2sigma'] is False
    # the 20-replica comparisons are the first 20 replicas' (P5's analysis)
    a20 = _analysis(records, ANALYSIS_20)
    assert [r['resolved']['R1']['pooled']['beta_by_family'] for r in
            sorted(a20['replicas'], key=lambda r: r['seed'])] == [
        r['resolved']['R1']['pooled']['beta_by_family'] for r in
        sorted(a['replicas'], key=lambda r: r['seed'])[:20]]


def test_register_quotes_of_triga_h_are_unchanged():
    """The R-6 and W3 numbers quoted at 20 replicas read as in triga_h.yaml."""
    base = _whole_text(REGISTER_BASE)
    for key in _QUOTED_FROM_H:
        (w,) = {w for _, _, nums in H60_NUMBERS for k, w in nums if k == key}
        assert w in base, key


def test_without_records_the_records_tests_skip(monkeypatch, tmp_path):
    monkeypatch.setenv(RECORDS_ENV, str(tmp_path / 'absent'))
    assert _records_root() is None
