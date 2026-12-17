"""TFM-C P8b: the TRIGA cases of record opt in to ``reporting.wp5`` and are
rerun (card TASK-20261002-02, P8 addendum: "Configuration", the guards
G1-G7, B1-B7, the consistency bound C2, the C3 cross-check and the data
mutants DMW1-DMW3; the owner's P8b-G4 decision of 2026-10-11: G4 passes
with the register's absolute path mapped across run roots).

Written from the card, the committed configs (4e80b65) and the records:
the P8b runs of record ``00runs/tfm_c/2026-10-11/p8-r1/{A,R1,A_haswell,
attribution}`` against the P7c2 runs of record ``00runs/tfm_c/2026-10-09/
p7c-r1/r2``. ``evidence/wp5_report.json`` is read as data (its C2 numbers
are compared with the ones derived here), never as an oracle.

Without ``00runs/`` (CI) the config tests run:

* G1: each committed TRIGA config holds the card's block byte for byte,
  once, directly before ``  register:`` inside ``reporting:``, and
  deleting it gives the pre-P8b file (pinned sha256; ``git show`` of
  1437e08, c76c05d and fc24ac3 where the history exists). With the
  history: the P8b commit changes these two files only, ``configs/tfm/``
  is otherwise as at 1437e08, and the register is 48fc20ea....
* G2: case and physics sha256 of the committed configs; physics as
  before P8b, and the resolved config without its ``reporting.wp5`` hashes
  to the pre-P8b case sha256; the pre-P8b configs load to the r2 digests.
* Config mutants DM1-DM5 (the implementer's list): each is caught (by G1,
  by the loader or by the register pin); DM1 inside ``reporting:`` and DM4
  leave every hash unchanged, so only the G1 bytes test sees them.

With ``00runs/`` the real-data tests (each skipped before it builds a
path without the data; REV-ad7cb72-01):

* B7: ``evidence/sha256sums.txt`` (pinned) lists every file of the run
  tree, each with its sha256 (DM16).
* B1/G2: the runs ran the committed configs (case and physics sha256 of
  manifest, npz and resolved config) and the committed source (the
  manifests' source_sha256 recomputed from ``git archive 4e80b65``).
* G3: every r2 array is bitwise in P8b but case_sha256 and source_sha256
  (A 64 of 66, R1 78 of 80), the rest are the 14 ``wp5_`` arrays (DMW2;
  DM13: the Haswell run is not bitwise).
* G4 (owner P8b-G4): the manifests without the card's keys and
  ``reporting.wp5`` differ literally in exactly one leaf,
  ``reporting.register.register.path``, which differs only by the run-root
  prefix, with the register sha256 equal; mapped, they are equal JSON
  values; resolved configs equal without ``reporting.wp5`` (DM6, DM12,
  DM13).
* G5-G7: the candidates (DM7), the R1 claim band recomputed from the npz
  (DM8), the attribution table rows, decompose arrays and per-mesh records
  (DM9).
* B2: exit-0 records, every V6 gate, W1-W5 and C1 re-judged at the card's
  limits; W3c and W4 recomputed from the record's declared values; C3.
* The scalars re-derived with no msrnoise call: K0 from
  ``tools/tfm_b_p3.grouped_operator`` (pooled born types) on each TFM-B P3
  export (and on the replica-mean tallies for the pooled value), Perron
  pairs by ``numpy.linalg.eig``, T_0 from the card's definition (the
  fixed-source M1/M0 where the binned_moment tilt is not clipped, the
  clipped tilt's mean where it is, the eigenvalue type-0 moments M1/M0
  elsewhere, total moments where those are missing): k, k_p, k_d,
  beta_prompt_method, beta^op, l_eff (R-a), W1, the k_d flags and the k_d
  of record; the statistics (DMW3, DM11).
* C2 per replica paired by label, against the report's recorded values
  (B4; DM14, DM15).
* DMW1: the RAPID-slow K by an independent tRAPID-form assembly (dense
  numpy, per production type; births = sum z, production through
  F^(h)) on every A replica and R1 seed 1 (all five R1 replicas with
  ``MSRNOISE_P8B_ALL_R1=1``); and the stored spreads, the informative
  masks, the per-replica counts, the flavors' masks and counts, vs_pk_own
  and the claim-band intersection recomputed from the arrays (DM10).
* The partial flavors' K values (REV-843f070-01): ``rapid_slow_prompt_only``
  (1/(1 + s l_eff) on the prompt-born columns, the primary's element
  kernels on the delayed-born ones) and ``rapid_slow_delayed_only`` (the
  primary's element kernels on the prompt-born columns, 1 on the
  delayed-born ones), and the primary itself, by the same assembly on
  every A replica (R1 with ``MSRNOISE_P8B_ALL_R1=1``). The G_i blocks are
  grouped_operator's; only the element-kernel values F_i[d, b](s) come
  from the library, read off the primary operator that the library builds
  as run_tfm does (validated exports and binding, pooled shapes); the
  test checks that operator's entries against the G_i blocks first.
* B6: the Haswell A run passes every gate and identity, and its
  informative band equals the native one.

Every git process started here gets an environment without ``GIT_*``.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, tfm
from path_probe import readable, readable_file

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
pytestmark = pytest.mark.kernel_sensitive

# P3a.2 margin record (TASK-20261024-02 P3a; additive only): at every
# assertion comparing a computed float with a tolerance, threshold or pinned
# value, the test records record_property('margin:<test>:<k>', value) and
# record_property('limit:<test>:<k>', limit). k numbers the in-scope
# assertion sites of the test function in source order from 1; value is the
# compared quantity as a Python float (worst over the test's own loop);
# limit is the constant compared with (a literal, module constant or pinned
# table entry); where the assertion compares against a computed bound
# err <= tol*scale, value = err/scale and limit = tol. Exact == checks
# against stored structure (counts, flags, sha, dicts) are not sites; ==
# against a pinned table entry is. No assertion, constant, parametrize,
# skip/skipif or fixture-scope line changes. This module's test_real_*
# functions are also called directly by
# test_without_00runs_every_real_data_test_skips, so they take no fixture
# parameter: the pairs are queued by _p3a_rec and flushed onto the test
# node by the autouse fixture _p3a_flush_margin_properties (both added;
# request.node.user_properties becomes junit properties exactly like the
# record_property fixture does).

_P3A_PROPS: list = []


def _p3a_rec(name: str, value: float) -> None:
    """Queue one P3a.2 margin/limit pair for the autouse fixture (added)."""
    _P3A_PROPS.append((name, float(value)))


@pytest.fixture(autouse=True)
def _p3a_flush_margin_properties(request):
    """Flush the queued P3a.2 pairs onto the test node (added)."""
    _P3A_PROPS.clear()
    yield
    for _p3a_name, _p3a_value in _P3A_PROPS:
        request.node.user_properties.append((_p3a_name, _p3a_value))
    _P3A_PROPS.clear()

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load('_tfm_p8b_configs_for_p8b', TESTS / 'tfm_p8b_configs.py')


def _git_env():
    """os.environ without any GIT_* key, for every git process here."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def canon(x) -> str:
    """A type-aware canonical dump (1 and 1.0, True and 1 differ)."""
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def _get(d, path, default=None):
    for k in path:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and isinstance(k, int) and 0 <= k < len(d):
            d = d[k]
        else:
            return default
    return d


def leaves(x, p=()):
    """(path, canonical leaf) of a JSON value; empty containers are leaves."""
    if isinstance(x, dict):
        if not x:
            yield p, '{}'
        for k, v in x.items():
            yield from leaves(v, p + (k,))
    elif isinstance(x, list):
        if not x:
            yield p, '[]'
        for i, v in enumerate(x):
            yield from leaves(v, p + (i,))
    else:
        yield p, canon(x)


def differing_leaves(a, b) -> list:
    la, lb = dict(leaves(a)), dict(leaves(b))
    return sorted((p for p in set(la) | set(lb) if la.get(p) != lb.get(p)), key=str)


# ======================================================================= G1

@pytest.mark.parametrize('case', C.CASES)
def test_g1_committed_config_is_the_pre_p8b_file_plus_the_card_block(case):
    """G1/B1: the committed config holds the card's block byte for byte,
    once, directly before ``  register:`` inside ``reporting:``; deleting
    it reproduces the pre-P8b bytes (pinned); YAML reads the block as the
    card's values, the key directly before ``register``."""
    text = C.config_path(ROOT, case).read_bytes()
    assert C.g1_failures(text, case) == []
    assert C.sha_bytes(text) == C.P8B_FILE_SHA[case]
    raw = yaml.safe_load(text)
    assert raw['reporting']['wp5'] == C.WP5_RESOLVED
    keys = list(raw['reporting'])
    assert keys[keys.index('wp5') + 1] == 'register'
    old = yaml.safe_load(C.without_block(text))
    new = copy.deepcopy(raw)
    del new['reporting']['wp5']
    assert new == old


def test_g1_register_is_the_pinned_register():
    """G1: the register stays 48fc20ea... and both configs pin it."""
    reg = ROOT / 'configs' / 'tfm' / 'registers' / 'triga_p3.yaml'
    assert sha_file(reg) == C.REGISTER_SHA
    for case in C.CASES:
        raw = yaml.safe_load(C.config_path(ROOT, case).read_text())
        assert raw['reporting']['register'] == {'path': 'registers/triga_p3.yaml',
                                                'sha256': C.REGISTER_SHA,
                                                'require_registered': True}


_HAS_HISTORY = all(C.git_has(ROOT, r) for r in (C.PRE_P8B, C.RUNS_OF_RECORD, C.P8B_BASE,
                                                C.P8B_COMMIT))


@pytest.mark.skipif(not _HAS_HISTORY, reason='commits 1437e08, c76c05d, fc24ac3 and 4e80b65 '
                                             'not in this repository (shallow CI checkout)')
def test_g1_from_git_history():
    """G1 against git: the configs at 1437e08, c76c05d and fc24ac3 are the
    committed ones minus the block; the P8b commit (fc24ac3..4e80b65)
    changes exactly the two TRIGA configs (no src/, tools/ or other config
    file), each passing G1; configs/tfm/ is otherwise as at 1437e08 (the
    only other configs/ change since, the S021 finite-u benchmark
    definition, landed before the P8b base: TASK-20261003-01 P4d); the
    register is unchanged since 1437e08."""
    for case in C.CASES:
        rel = f'configs/tfm/triga_p3_{case}.yaml'
        head = C.without_block(C.config_path(ROOT, case).read_bytes())
        for rev in (C.PRE_P8B, C.RUNS_OF_RECORD, C.P8B_BASE):
            assert C.git_show(ROOT, rev, rel) == head, (rev, case)
        at = C.git_show(ROOT, C.P8B_COMMIT, rel)
        assert C.g1_failures(at, case) == [] and C.sha_bytes(at) == C.P8B_FILE_SHA[case]
    want = ['configs/tfm/triga_p3_A.yaml', 'configs/tfm/triga_p3_R1.yaml']
    assert sorted(C.git_lines(ROOT, 'diff', '--name-only', C.P8B_BASE, C.P8B_COMMIT)) == want
    assert sorted(C.git_lines(ROOT, 'diff', '--name-only', C.PRE_P8B, C.P8B_COMMIT, '--',
                              'configs/tfm')) == want
    assert sorted(C.git_lines(ROOT, 'diff', '--name-only', C.PRE_P8B, C.P8B_BASE, '--',
                              'configs')) == ['configs/benchmarks/jonsson2011_2g_finite_u.yaml']
    for rev in (C.PRE_P8B, C.P8B_COMMIT):
        assert C.sha_bytes(C.git_show(ROOT, rev, 'configs/tfm/registers/triga_p3.yaml')) == \
            C.REGISTER_SHA


# ======================================================================= G2

@pytest.mark.parametrize('case', C.CASES)
def test_g2_case_and_physics_sha256_of_the_committed_configs(case):
    """G2: the committed configs load with the P8b case sha256 and the
    unchanged physics_sha256; the resolved config is the pre-P8b one plus
    ``reporting.wp5`` (without it, it hashes to the r2 case sha256: no
    other key moved)."""
    c = config.load_tfm_case(C.config_path(ROOT, case))
    assert (c['sha256'], c['physics_sha256']) == C.P8B_CASE[case]
    assert c['physics_sha256'] == C.PRE_P8B_CASE[case][1]
    assert config.config_hash(c['resolved_config']) == C.P8B_CASE[case][0]
    rc = copy.deepcopy(c['resolved_config'])
    assert rc['reporting'].pop('wp5') == C.WP5_RESOLVED
    assert config.config_hash(rc) == C.PRE_P8B_CASE[case][0]
    assert c['reporting']['wp5'] == C.WP5_RESOLVED


def test_g2_pre_p8b_configs_load_to_the_run_of_record_digests(tmp_path):
    """The pre-P8b configs (git show c76c05d, else the committed ones minus
    the block, both checked by file sha256) load to the r2 digests with no
    wp5 key."""
    for case in C.CASES:
        c = config.load_tfm_case(C.write_pre_p8b(ROOT, tmp_path, case))
        assert (c['sha256'], c['physics_sha256']) == C.PRE_P8B_CASE[case]
        assert 'wp5' not in (c['reporting'] or {})
        assert 'wp5' not in (c['resolved_config'].get('reporting') or {})


# ======================================================= config mutants

CONFIG_MUTANTS = ('DM1_end_of_reporting', 'DM1_start_of_reporting', 'DM1_under_pk',
                  'DM2_unsigned_exponent', 'DM3_gain_max', 'DM3_overflow_edge',
                  'DM4_comment_in_block', 'DM4_comment_elsewhere')


def _config_mutant(case, name) -> bytes:
    text = C.config_path(ROOT, case).read_bytes()
    base = C.without_block(text)
    if name == 'DM1_end_of_reporting':        # after the register's sub-keys
        i = base.index(b'\noutputs:\n') + 1
        return base[:i] + C.BLOCK + base[i:]
    if name == 'DM1_start_of_reporting':
        i = base.index(b'\nreporting:\n') + len(b'\nreporting:\n')
        return base[:i] + C.BLOCK + base[i:]
    if name == 'DM1_under_pk':
        nested = b''.join(b'  ' + ln for ln in C.BLOCK.splitlines(keepends=True))
        i = base.index(b'\n  pk:\n') + len(b'\n  pk:\n')
        return base[:i] + nested + base[i:]
    if name == 'DM2_unsigned_exponent':
        return text.replace(b'overflow_bin_s: [1.0e-3, 1.0e+0]', b'overflow_bin_s: [1.0e-3, 1.0e0]')
    if name == 'DM3_gain_max':
        return text.replace(b'gain_max: 2.0e-2', b'gain_max: 2.5e-2')
    if name == 'DM3_overflow_edge':
        return text.replace(b'overflow_bin_s: [1.0e-3,', b'overflow_bin_s: [1.0e-4,')
    if name == 'DM4_comment_in_block':
        return text.replace(b'variant, reported only', b'variant, reported  only')
    if name == 'DM4_comment_elsewhere':
        return text.replace(b'YAML exponents are signed.', b'YAML exponents are signed!')
    raise KeyError(name)


# what the loader does with each mutant: 'refused', 'hash' (another case sha256,
# same physics) or 'same' (bitwise the P8b digests: only the G1 bytes test sees it)
LOADER_EFFECT = {'DM1_end_of_reporting': 'same', 'DM1_start_of_reporting': 'same',
                 'DM1_under_pk': 'refused', 'DM2_unsigned_exponent': 'refused',
                 'DM3_gain_max': 'hash', 'DM3_overflow_edge': 'hash',
                 'DM4_comment_in_block': 'same', 'DM4_comment_elsewhere': 'same'}


@pytest.mark.parametrize('case', C.CASES)
@pytest.mark.parametrize('name', CONFIG_MUTANTS)
def test_config_mutants_are_detected(case, name, tmp_path):
    """DM1-DM4 (the implementer's config mutants): every one fails G1; the
    loader refuses DM1 under pk and DM2 (a PyYAML string), DM3 moves the
    case sha256 (physics unchanged), and DM1 inside reporting and DM4 keep
    every digest, so only the G1 bytes test sees them (by design)."""
    text = _config_mutant(case, name)
    assert text != C.config_path(ROOT, case).read_bytes()
    assert C.g1_failures(text, case) != []
    p = tmp_path / 'configs' / 'tfm' / f'triga_p3_{case}.yaml'
    p.parent.mkdir(parents=True)
    p.write_bytes(text)
    effect = LOADER_EFFECT[name]
    if effect == 'refused':
        with pytest.raises(config.ConfigError, match='tfm_case validation failed'):
            config.load_tfm_case(p)
        return
    c = config.load_tfm_case(p)
    assert c['physics_sha256'] == C.P8B_CASE[case][1]
    if effect == 'same':
        assert c['sha256'] == C.P8B_CASE[case][0]
    else:
        assert c['sha256'] != C.P8B_CASE[case][0]


def test_dm5_register_edit_is_refused_by_the_pin(tmp_path):
    """DM5: one byte of a register note changed: its sha256 is not the
    pin (the G1 register test) and loading it with the pin raises."""
    reg = ROOT / 'configs' / 'tfm' / 'registers' / 'triga_p3.yaml'
    text = reg.read_bytes()
    bad = text.replace(b'Post-results notes update', b'Post-results notes updatE', 1)
    assert bad != text and C.sha_bytes(bad) != C.REGISTER_SHA
    p = tmp_path / 'triga_p3.yaml'
    p.write_bytes(bad)
    assert tfm.load_register(reg, C.REGISTER_SHA) is not None
    with pytest.raises(Exception, match='sha256'):
        tfm.load_register(p, C.REGISTER_SHA)


# ================================================================ real data

P8_REL = Path('00runs') / 'tfm_c' / '2026-10-11' / 'p8-r1'
R2_REL = Path('00runs') / 'tfm_c' / '2026-10-09' / 'p7c-r1' / 'r2'


def _real_root():
    """The repository root holding 00runs: this checkout, or the main
    worktree of a linked one (git rev-parse --git-common-dir)."""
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
        if readable_file(c / P8_REL / 'R1' / 'manifest.json') and \
                readable_file(c / R2_REL / 'R1' / 'manifest.json'):
            return c
    return None


REAL = _real_root()
P8 = None if REAL is None else REAL / P8_REL
R2 = None if REAL is None else REAL / R2_REL
EXPORTS = None if REAL is None else REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'reprov'
FS_A = None if REAL is None else (REAL / '00runs' / 'tfm_b_p2' / '2026-10-02' / 'analysis_run'
                                  / 'fixed_source_check' / 'fixed_source_kernel.npz')
FS_R1 = None if REAL is None else tuple(
    REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1' / f'fs_seed{s}' / 'export_R1'
    / 'tfm_c_ce_fixed_source_kernel.npz' for s in (701, 702))

ALL_R1 = os.environ.get('MSRNOISE_P8B_ALL_R1', '') == '1'

# the record: evidence/sha256sums.txt of the run tree (it lists every other file)
SUMS_SHA = '46eca08fee7282e68a5b03eaf98bf2e326394a2bb2130243aa4a55d11311473e'
# input pins (the configs' replica and kernel sha256)
EXPORT_SHA = ('d6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf',
              '14b16077c85f9015761eed48be50506d6966844b07df29dfcb9c364196c28cfe',
              '0b7a89b8738e9335462d0d12d3f7883d3cc96bfea6d3bb97831b0c524aa153b6',
              '48ba983701343cf9e826d67e62e68c0df93eb91fcc9a11981dd0386d89acab7a',
              '8d27008259e96a8bbfbc086d95d5551afc310849e18b2dce37f1d019d5fdb1fd')
FS_A_SHA = '2af84610a1717bfd4e6225c2b5fb034212b00842cca7f3453ee536b6dd2e9d76'
FS_R1_SHA = ('018021ca175f825a1f017d860eb5d2be5fca07b84724448ab8f12e1a54ddfa9b',
             'd965ddc9efabcd30546c8c3c93e09dab1d28bf3d022341fdbb081c77ab6224bc')
R2_SHA = {'A/manifest.json': '6931ae7734e2c96b3dd0707a885688658adb19040c1df4dd470c05ec4beb6ff3',
          'A/tfm_kernel.npz': 'ad40de0c0932ee4723942decbfc834738bb022814d14a87c840fdd69c8f01032',
          'R1/manifest.json': '1c7865e748b691a2a835ace59b2c0945828523d3b70a1018fbabb817aeb4be4a',
          'R1/tfm_kernel.npz': '67a2222c4b6c32b21370506e899311d89e2a1db486023aa6cf0671bce13c0198',
          'attribution/attribution_table.json':
              '26ea0208c1d0d3400e7f5e539b1692639a9fab837d05d10d616b5f30c0b51c50'}
SOURCE_SHA = {'p8': '17a2b446cdc29cac2fa82483c251de651106f60a30cfe172d0b0b515e0a50007',
              'r2': '03a95919147166094fe566f7284f9d425b22bbd7e1b9cbf474950dbd06ae3c82'}

real = pytest.mark.skipif(REAL is None, reason='real P8b runs not present or unreadable (00runs: '
                                               '00runs/tfm_c/2026-10-11/p8-r1)')


def _need(*paths):
    if REAL is None or not all(p is not None and readable(p) for p in paths):
        pytest.skip('real P8b run records not present or unreadable (00runs)')


def _tree(which):
    return {'p8': P8, 'r2': R2}[which]


@functools.lru_cache(maxsize=None)
def _man(which, case):
    return json.loads((_tree(which) / case / 'manifest.json').read_text())


@functools.lru_cache(maxsize=None)
def _npz(which, case):
    with np.load(_tree(which) / case / 'tfm_kernel.npz') as z:
        return {k: z[k] for k in z.files}


def man(which, case):
    _need()
    return copy.deepcopy(_man(which, case))


def npz(which, case):
    """A shallow copy (arrays shared: copy one before mutating it)."""
    _need()
    return dict(_npz(which, case))


def rconf(which, case):
    _need()
    return json.loads((_tree(which) / case / 'resolved_config.json').read_text())


# ----------------------------------------------------------------------- B7

def sums_failures(tree: Path, text: str) -> list:
    """What a sha256 list violates of B7: every file of the tree (but the
    list itself) listed once with its sha256, nothing else listed."""
    listed = {}
    bad = []
    for ln in text.splitlines():
        h, rel = ln.split('  ', 1)
        if rel in listed:
            bad.append(f'listed twice: {rel}')
        listed[rel] = h
    files = {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()}
    files.discard('evidence/sha256sums.txt')
    if sorted(files - set(listed)):
        bad.append(f'not listed: {sorted(files - set(listed))}')
    if sorted(set(listed) - files):
        bad.append(f'listed but absent: {sorted(set(listed) - files)}')
    for rel in sorted(files & set(listed)):
        if sha_file(tree / rel) != listed[rel]:
            bad.append(f'sha256 differs: {rel}')
    return bad


@real
def test_real_b7_sha256sums_cover_the_run_tree():
    """B7: the pinned sha256 list covers the run tree (48 files with the
    list); DM16 (one run file dropped from the list) fails."""
    _need(P8)
    lst = P8 / 'evidence' / 'sha256sums.txt'
    assert sha_file(lst) == SUMS_SHA
    text = lst.read_text()
    assert sums_failures(P8, text) == []
    names = [ln.split('  ', 1)[1] for ln in text.splitlines()]
    assert len(names) == 47 and {'A/tfm_kernel.npz', 'R1/tfm_kernel.npz',
                                 'A_haswell/tfm_kernel.npz', 'evidence/wp5_report.json',
                                 'attribution/attribution_table.json'} <= set(names)
    dm16 = '\n'.join(ln for ln in text.splitlines() if not ln.endswith('  R1/tfm_kernel.npz'))
    assert sums_failures(P8, dm16) == ['not listed: [\'R1/tfm_kernel.npz\']']
    wrong = text.replace(text.split('  ', 1)[0], '0' * 64, 1)
    assert sums_failures(P8, wrong) != []


# ------------------------------------------------------------------- B1, G2

def _source_hash(src_root: Path) -> str:
    """The run manifests' source_sha256, written from its definition: the
    sha256 over the package's .py and .json files in sorted path order,
    each as relative posix path, NUL, bytes, NUL."""
    h = hashlib.sha256()
    for p in sorted(src_root.rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            h.update(p.relative_to(src_root).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_b1_runs_ran_the_committed_configs(case):
    """B1/G2 on the records: manifest, npz and resolved config carry the
    committed config's case sha256 and the unchanged physics_sha256 (equal
    to r2's); the resolved config is the committed config's; the r2 run
    carries the pre-P8b digests; both ran 12 threads."""
    mn, mo = man('p8', case), man('r2', case)
    zn = npz('p8', case)
    want = C.P8B_CASE[case]
    assert (mn['case_sha256'], mn['physics_sha256']) == want
    assert (str(zn['case_sha256']), str(zn['physics_sha256'])) == want
    assert (mo['case_sha256'], mo['physics_sha256']) == C.PRE_P8B_CASE[case]
    assert mn['physics_sha256'] == mo['physics_sha256']
    rc = rconf('p8', case)
    assert config.config_hash(rc) == want[0]
    loaded = config.load_tfm_case(C.config_path(ROOT, case))['resolved_config']
    assert canon(json.loads(json.dumps(loaded))) == canon(rc)
    for m in (mn, mo):
        assert m['threads']['required'] == 12 and m['threads']['match'] is True
    assert mn['verification_passed'] is True


@real
@pytest.mark.skipif(not C.git_has(ROOT, C.P8B_COMMIT),
                    reason='commit 4e80b65 not in this repository (shallow CI checkout)')
def test_real_b1_runs_ran_the_committed_source(tmp_path):
    """The P8b runs' source_sha256 is the package at 4e80b65 (git archive;
    equal to fc24ac3's: P8b changes no src/), recomputed here; r2's is
    another (the P8a code is new)."""
    _need(P8)
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', C.P8B_COMMIT,
                          'src/msrnoise'], capture_output=True, timeout=120, check=True,
                         env=_git_env()).stdout
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(tmp_path, filter='data')
    got = _source_hash(tmp_path / 'src' / 'msrnoise')
    assert got == SOURCE_SHA['p8']
    for case in C.CASES + ('A_haswell',):
        assert man('p8', case)['source_sha256'] == got
        assert str(npz('p8', case)['source_sha256']) == got
    assert man('r2', 'A')['source_sha256'] == SOURCE_SHA['r2'] != got


# ----------------------------------------------------------------------- G3

G3_EXCEPT = ('case_sha256', 'source_sha256')
CARD_WP5_ARRAYS = ('wp5_rapid_slow_K', 'wp5_rapid_slow_prompt_only_K',
                   'wp5_rapid_slow_delayed_only_K', 'wp5_backward_error', 'wp5_informative',
                   'wp5_gain_spread', 'wp5_phase_spread', 'wp5_mode_ids', 'wp5_detector_ids',
                   'wp5_flavors')
WP5_ARRAYS = CARD_WP5_ARRAYS + ('wp5_flavor_informative', 'wp5_informative_n_replicas',
                                'wp5_l_eff_s', 'wp5_pk_own_K')
N_R2_ARRAYS = {'A': 66, 'R1': 80}


def _bitwise(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def g3_failures(zo, zn, case) -> list:
    """What a P8b npz (dict) violates of G3 against the r2 npz."""
    bad = []
    if len(zo) != N_R2_ARRAYS[case]:
        bad.append(f'r2 holds {len(zo)} arrays')
    gone = sorted(set(zo) - set(zn))
    if gone:
        bad.append(f'r2 arrays missing: {gone}')
    differ = sorted(k for k in zo if k in zn and not _bitwise(zo[k], zn[k]))
    if differ != sorted(G3_EXCEPT):
        bad.append(f'differing arrays: {differ}')
    new = sorted(set(zn) - set(zo))
    if new != sorted(WP5_ARRAYS) or not all(k.startswith('wp5_') for k in new):
        bad.append(f'new arrays: {new}')
    return bad


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_g3_every_r2_array_is_bitwise_in_p8b(case):
    """G3: every r2 array is bitwise (dtype, shape, bytes) in the P8b run
    but case_sha256 and source_sha256 (A 64 of 66, R1 78 of 80); the new
    arrays are the card's ten wp5_ arrays plus four (all wp5_); the two
    excepted carry the r2 and P8b digests. DMW2: one pre-existing array
    changed in its last bit fails it."""
    _need()
    _need(R2 / case / 'tfm_kernel.npz')
    assert sha_file(R2 / case / 'tfm_kernel.npz') == R2_SHA[f'{case}/tfm_kernel.npz']
    zo, zn = npz('r2', case), npz('p8', case)
    assert g3_failures(zo, zn, case) == []
    assert sum(_bitwise(zo[k], zn[k]) for k in zo) == N_R2_ARRAYS[case] - 2
    assert (str(zo['case_sha256']), str(zn['case_sha256'])) == (C.PRE_P8B_CASE[case][0],
                                                                C.P8B_CASE[case][0])
    assert (str(zo['source_sha256']), str(zn['source_sha256'])) == (SOURCE_SHA['r2'],
                                                                    SOURCE_SHA['p8'])
    assert set(CARD_WP5_ARRAYS) <= set(zn)
    for key, idx in (('K', (0, 0, 0, 0)), ('backward_error', (2, 30)), ('k', (4,))):
        a = zn[key].copy()
        flat = a.view(np.uint64).reshape(-1)          # complex: the real part's word
        pos = int(np.ravel_multi_index(idx, a.shape)) * (2 if a.dtype.kind == 'c' else 1)
        flat[pos] ^= np.uint64(1)
        got = g3_failures(zo, dict(zn, **{key: a}), case)
        assert got == [f'differing arrays: {sorted(G3_EXCEPT + (key,))}'], key


@real
def test_real_dm13_the_haswell_run_is_not_the_run_of_record():
    """DM13: the Haswell A run in place of A fails G3 (BLAS-bit arrays
    differ) and G4 (gate values differ in their last digits), while its
    configs and digests are A's."""
    _need()
    _need(P8 / 'A_haswell' / 'manifest.json')
    zo, zh = npz('r2', 'A'), npz('p8', 'A_haswell')
    bad = g3_failures(zo, zh, 'A')
    assert bad and bad[0].startswith('differing arrays:')
    assert 'backward_error' in bad[0]
    assert g4_failures(man('r2', 'A'), man('p8', 'A_haswell')) != []
    assert canon(rconf('p8', 'A_haswell')) == canon(rconf('p8', 'A'))
    assert str(zh['case_sha256']) == C.P8B_CASE['A'][0]


# ----------------------------------------------------------------------- G4

G4_DROP = ('timestamp_utc', 'wall_time_s', 'peak_rss_bytes', 'repo', 'source_sha256',
           'case_sha256', 'artifacts_sha256')
REG_PATH = ('reporting', 'register', 'register', 'path')
_SCRATCH_TAIL = '/00runs/tmp/TASK-20261002-02/'
_R2_ROOT_TAIL = _SCRATCH_TAIL + 'P7c2/implementer/1/runroot_p7c2_r2/'


def _records_scratch():
    """The run roots' prefix as the records hold it: the r2 A manifest's
    register path up to and including _SCRATCH_TAIL (absolute paths of the
    tree that ran them, whatever root holds the records now); the bare tail
    when the records are absent or the path does not have the r2 run root."""
    if R2 is None or not readable_file(R2 / 'A' / 'manifest.json'):
        return _SCRATCH_TAIL
    try:
        path = _get(json.loads((R2 / 'A' / 'manifest.json').read_text()), REG_PATH)
    except (OSError, ValueError, KeyError, TypeError):
        return _SCRATCH_TAIL
    if not isinstance(path, str) or _R2_ROOT_TAIL not in path:
        return _SCRATCH_TAIL
    return path[:path.index(_R2_ROOT_TAIL)] + _SCRATCH_TAIL


_SCRATCH = _records_scratch()
R2_RUN_ROOT = _SCRATCH + 'P7c2/implementer/1/runroot_p7c2_r2/'     # owner P8b-G4 (2026-10-11)
P8B_RUN_ROOT = _SCRATCH + 'P8b/implementer/1/runroot/'


def _g4_strip(m):
    m = copy.deepcopy(m)
    for k in G4_DROP:
        m.pop(k, None)
    if isinstance(m.get('reporting'), dict):
        m['reporting'].pop('wp5', None)
    return m


def g4_failures(mo, mn) -> list:
    """G4 with the owner's P8b-G4 mapping: the stripped manifests may differ
    literally in REG_PATH only, by the run-root prefix only, with the
    register's sha256 equal; mapped, they are equal JSON values."""
    bad = []
    if 'wp5' not in (mn.get('reporting') or {}):
        bad.append('no reporting.wp5 in the P8b manifest')
    a, b = _g4_strip(mo), _g4_strip(mn)
    diff = differing_leaves(a, b)
    if [p for p in diff if p != REG_PATH]:
        bad.append(f'differing leaves: {[p for p in diff if p != REG_PATH]}')
    pa, pb = _get(a, REG_PATH), _get(b, REG_PATH)
    if not (isinstance(pa, str) and isinstance(pb, str) and pa.startswith(R2_RUN_ROOT)
            and pb.startswith(P8B_RUN_ROOT) and pa[len(R2_RUN_ROOT):] == pb[len(P8B_RUN_ROOT):]):
        bad.append(f'register path not mapped by the run roots: {pa!r} -> {pb!r}')
    sha = [_get(m, ('reporting', 'register', 'register', 'sha256')) for m in (a, b)]
    if sha != [C.REGISTER_SHA] * 2:
        bad.append(f'register sha256 {sha}')
    if isinstance(pb, str) and pb.startswith(P8B_RUN_ROOT):
        b['reporting']['register']['register']['path'] = R2_RUN_ROOT + pb[len(P8B_RUN_ROOT):]
    if canon(a) != canon(b):
        bad.append('manifests differ after the mapping')
    return bad


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_g4_manifests_equal_but_the_mapped_register_path(case):
    """G4 (owner P8b-G4, 2026-10-11): without the card's keys and
    reporting.wp5 the literally differing leaves are exactly
    reporting.register.register.path, which differs only by the run-root
    prefix (register sha256 48fc20ea... in both); mapped, the manifests are
    equal JSON values (type-aware), so verification.gates and
    verification_passed are equal; the resolved configs are equal without
    reporting.wp5. Mutants: a gate value in its last digit (DM6), 6
    threads (DM12), another register file name, a second differing leaf."""
    _need()
    _need(R2 / case / 'manifest.json')
    assert sha_file(R2 / case / 'manifest.json') == R2_SHA[f'{case}/manifest.json']
    mo, mn = man('r2', case), man('p8', case)
    assert differing_leaves(_g4_strip(mo), _g4_strip(mn)) == [REG_PATH]
    assert g4_failures(mo, mn) == []
    assert mn['verification'] == mo['verification'] and mn['verification_passed'] is True
    ro, rn = rconf('r2', case), rconf('p8', case)
    assert rn['reporting'].pop('wp5') == C.WP5_RESOLVED
    assert canon(ro) == canon(rn)
    # mutants
    dm6 = copy.deepcopy(mn)
    g = dm6['verification']['gates']['backward_error']
    g['max'] = float(np.nextafter(g['max'], 1.0))
    assert g4_failures(mo, dm6) != []
    dm12 = copy.deepcopy(mn)
    dm12['threads']['required'] = 6
    dm12['threads']['environment'] = {k: '6' for k in dm12['threads']['environment']}
    assert g4_failures(mo, dm12) != []
    other = copy.deepcopy(mn)
    other['reporting']['register']['register']['path'] = P8B_RUN_ROOT + 'configs/tfm/other.yaml'
    assert g4_failures(mo, other) != []
    second = copy.deepcopy(mn)
    second['inputs']['replicas'][0]['path'] += '/'
    assert g4_failures(mo, second) != []
    typed = copy.deepcopy(mn)
    typed['verification']['gates']['discrepancy_register']['max'] = 0
    assert canon(typed['verification']) != canon(mn['verification'])
    assert g4_failures(mo, typed) != []          # 0 against 0.0: JSON values are typed here


# ----------------------------------------------------------------------- G5

N_CANDIDATES = {'A': 33, 'R1': 46}


def _cand_keys(m):
    return [(c['comparison'], c['observable'], c['band'], tuple(c['registered_by']))
            for c in m['reporting']['register']['candidates']]


def g5_failures(mo, mn, case) -> list:
    bad = []
    if _cand_keys(mo) != _cand_keys(mn):
        bad.append('candidates differ')
    if len(_cand_keys(mn)) != N_CANDIDATES[case]:
        bad.append(f'{len(_cand_keys(mn))} candidates')
    if mn['reporting']['register']['unregistered'] != [] or \
            not all(c['registered_by'] for c in mn['reporting']['register']['candidates']):
        bad.append('an unregistered candidate')
    if mn['reporting']['candidates'] != mo['reporting']['candidates']:
        bad.append('reporting.candidates differ')
    if mn['reporting']['register']['exit_code'] != 0:
        bad.append('register exit code')
    return bad


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_g5_candidates_equal_r2(case):
    """G5: the candidates are r2's (A 33, R1 46) with the same comparison,
    observable, band and registered_by, none unregistered (register exit
    code 0); no candidate names a wp5 quantity. DM7 (one registered_by
    changed, one candidate dropped) fails."""
    mo, mn = man('r2', case), man('p8', case)
    assert g5_failures(mo, mn, case) == []
    assert not any('wp5' in canon(c) or 'rapid' in canon(c)
                   for c in mn['reporting']['register']['candidates'])
    dm7 = copy.deepcopy(mn)
    dm7['reporting']['register']['candidates'][0]['registered_by'].append('secondary-convention')
    assert g5_failures(mo, dm7, case) != []
    dm7b = copy.deepcopy(mn)
    del dm7b['reporting']['register']['candidates'][-1]
    assert g5_failures(mo, dm7b, case) != []


# ----------------------------------------------------------------------- G6

CLAIM = [[0.01, 39.810717055349734], [1e4, 1e4]]


def claim_failures(m, z) -> list:
    """G6 on a R1 manifest and npz: the claimed set recomputed from the
    replica means (strict 0.02 gain and phase on every cross-mesh
    observable) is the npz mask and the record's 38-point band."""
    bad = []
    modes, dets = list(z['mode_ids']), list(z['detector_ids'])
    cm = m['reporting']['cross_mesh']
    KR = z['K'].mean(axis=0)[:, [dets.index(d) for d in cm['detectors']]][
        ..., [modes.index(x) for x in cm['modes']]]
    r = z['cross_mesh_K'].mean(axis=0) / KR
    mine = np.all((np.abs(np.abs(r) - 1) < 0.02) & (np.abs(np.angle(r)) < 0.02), axis=(1, 2))
    if not np.array_equal(mine, z['claim_claimed']):
        bad.append('claim_claimed is not the recomputed mask')
    cb = cm['claim_band']
    if cb['n_claimed'] != int(mine.sum()) or int(mine.sum()) != 38:
        bad.append(f"n_claimed {cb['n_claimed']} / {int(mine.sum())}")
    w = z['omega']
    if len(cb['claimed_intervals_rad_s']) != 2 or \
            not np.allclose(cb['claimed_intervals_rad_s'], CLAIM, rtol=1e-12, atol=0):
        bad.append(f"claimed intervals {cb['claimed_intervals_rad_s']}")
    if not (np.all(mine[w <= 39.82]) and not mine[(w > 39.82) & (w < 1e4)].any() and mine[-1]):
        bad.append('the claimed points are not [0.01, 39.81] plus 1e4 rad/s')
    return bad


@real
def test_real_g6_claim_band_unchanged():
    """G6: the R1 claim band is r2's ([0.01, 39.81] rad/s plus 1e4 rad/s,
    38 points), recomputed from the npz; DM8 (one claimed point removed
    from the mask or the record) fails."""
    mo, mn = man('r2', 'R1'), man('p8', 'R1')
    zn = npz('p8', 'R1')
    assert claim_failures(mn, zn) == []
    cb = 'reporting', 'cross_mesh', 'claim_band'
    assert _get(mn, cb) == _get(mo, cb)
    cc = zn['claim_claimed'].copy()
    cc[5] = False
    assert claim_failures(mn, dict(zn, claim_claimed=cc)) != []
    dm8 = copy.deepcopy(mn)
    dm8['reporting']['cross_mesh']['claim_band']['n_claimed'] = 37
    assert claim_failures(dm8, zn) != []


# ----------------------------------------------------------------------- G7

def _attr(which, name):
    return json.loads((_tree(which) / 'attribution' / name).read_text())


def g7_failures(ta, tb) -> list:
    """G7 on two attribution tables: the rows equal, only the register and
    run paths differ at the top level; 79/79 ok, exactness <= 1e-12."""
    bad = []
    if ta['rows'] != tb['rows']:
        bad.append('rows differ')
    top = sorted(k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k))
    if top != ['register', 'run']:
        bad.append(f'top-level differences {top}')
    if not (tb['n_candidates'] == tb['n_ok'] == len(tb['rows']) == 79 and tb['all_ok'] is True
            and all(r['ok'] is True for r in tb['rows'])):
        bad.append('not 79/79')
    if not tb['decomposition_exactness_max_rel'] <= 1e-12:
        bad.append('exactness')
    return bad


@real
def test_real_g7_attribution_equals_r2():
    """G7: the P8b attribution table's rows are r2's in every field, the top
    level differs only in the register and run paths (79/79, exactness
    2.06e-16 <= 1e-12, register 48fc20ea pinned by both runs); the
    decompose arrays are bitwise r2's and the per-mesh records equal but
    their wall time; the decompose inputs are the committed configs (file
    and case sha256) and the table read the run files of record. DM9 (one
    row value changed) fails."""
    _need()
    _need(R2 / 'attribution' / 'attribution_table.json')
    assert sha_file(R2 / 'attribution' / 'attribution_table.json') == \
        R2_SHA['attribution/attribution_table.json']
    ta, tb = _attr('r2', 'attribution_table.json'), _attr('p8', 'attribution_table.json')
    assert g7_failures(ta, tb) == []
    assert tb['register_sha256'] == C.REGISTER_SHA and tb['register_matches_the_runs_pin'] is True
    assert tb['register_pinned_by_the_runs'] == {'A': C.REGISTER_SHA, 'R1': C.REGISTER_SHA}
    assert tb['run'].endswith('/' + P8_REL.as_posix())
    assert ta['run'].endswith('/' + R2_REL.as_posix())
    assert tb['register'] == P8B_RUN_ROOT + 'configs/tfm/registers/triga_p3.yaml'
    for mesh in C.CASES:
        with np.load(R2 / 'attribution' / f'attribution_arrays_{mesh}.npz') as x, \
                np.load(P8 / 'attribution' / f'attribution_arrays_{mesh}.npz') as y:
            assert sorted(x.files) == sorted(y.files)
            assert all(_bitwise(x[k], y[k]) for k in x.files), mesh
        a, b = _attr('r2', f'attribution_{mesh}.json'), _attr('p8', f'attribution_{mesh}.json')
        a.pop('wall_s')
        b.pop('wall_s')
        assert canon(a) == canon(b)
        dm = _attr('p8', f'decompose_{mesh}_manifest.json')
        case = dm['inputs']['case']
        assert (case['sha256'], case['case_sha256'], case['physics_sha256']) == (
            C.P8B_FILE_SHA[mesh],) + C.P8B_CASE[mesh]
        files = dm['inputs']['run']['files']
        assert {k: v['sha256'] for k, v in files.items()} == {
            k: sha_file(P8 / mesh / k) for k in files}
        assert dm['code']['files_sha256']['tools/tfm_c_attribution.py'] == \
            _attr('r2', f'decompose_{mesh}_manifest.json')['code']['files_sha256'][
                'tools/tfm_c_attribution.py']
    tm = _attr('p8', 'table_manifest.json')
    assert tm['all_ok'] is True and tm['n_ok'] == tm['n_candidates'] == 79
    assert tm['outputs']['attribution_table.json'] == sha_file(P8 / 'attribution'
                                                               / 'attribution_table.json')
    for mesh, files in tm['inputs']['runs'].items():
        for name, rec in files.items():
            assert rec['sha256'] == sha_file(P8 / mesh / name), (mesh, name)
    dm9 = copy.deepcopy(tb)
    dm9['rows'][7]['residual_metric'] = float(np.nextafter(dm9['rows'][7]['residual_metric'], 1))
    assert g7_failures(ta, dm9) != []


# ----------------------------------------------------------------------- B2

WLIM = {'W1': 1e-12, 'W3a': 1e-12, 'W3b': 1e-10, 'W3c': 1e-12, 'W4': 1e-12, 'W5': 1e-12}
C1_LIMIT = 1e-3


def identity_failures(w) -> list:
    """W1-W5 of a reporting.wp5 record re-judged at the card's limits: every
    replica and the pooled-matrix operator, each identity holding with
    |value| <= its card limit (W2: holds, its bound recomputed)."""
    bad = []
    ids = w['identities']
    labels = w['labels']
    if ids['all_hold'] is not True:
        bad.append('all_hold')
    for lab in labels + ['pooled']:
        rec = ids['per_replica'][lab]
        names = {'W1', 'W2'} if lab == 'pooled' else {'W1', 'W2', 'W3c', 'W4', 'W5'} | {
            f'{w3}:{f}' for w3 in ('W3a', 'W3b') for f in FLAVORS}
        if set(rec) != names:
            bad.append(f'{lab}: identities {sorted(rec)}')
        for name, r in rec.items():
            base = name.split(':')[0]
            if r['holds'] is not True:
                bad.append(f'{lab} {name} does not hold')
            if base == 'W2':
                lo, hi = r['T0_range_s']
                if not (lo * (1 - 1e-12) <= r['l_eff_s'] <= hi * (1 + 1e-12)):
                    bad.append(f'{lab} W2 bound')
            elif not abs(r['value']) <= WLIM[base] or r['limit'] != WLIM[base]:
                bad.append(f'{lab} {name} {r["value"]} / {r["limit"]}')
    return bad


FLAVORS = ('rapid_slow', 'rapid_slow_prompt_only', 'rapid_slow_delayed_only')


def _sc(w, name):
    return w['scalars'][name]


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_b2_gates_identities_and_c1(case):
    """B2: verification_passed, every V6 gate passing at or below its limit
    (equal to r2's by G4), the register exit code 0; W1-W5 at the card's
    limits per replica and pooled; W3c and W4 recomputed from the declared
    Lambda_c and the scalars; W5 from the npz (outside the backward_error
    gate, which is r2's); C1 recomputed from the scalars and <= 1e-3; C3:
    the record's k, beta^op, beta_p3, Lambda_c^op and Lambda_TFM_p3 per
    replica are the manifest's primary operators' values bitwise. A broken
    identity recorded as holding fails the re-judgment."""
    m = man('p8', case)
    z = npz('p8', case)
    assert m['verification_passed'] is True
    gates = m['verification']['gates']
    assert set(gates) == set(man('r2', case)['verification']['gates'])
    _p3a_worst_1 = 0.0
    for name, g in gates.items():
        assert g['pass'] is True, name
        if isinstance(g.get('max'), (int, float)) and isinstance(g.get('limit'), (int, float)):
            assert g['max'] <= g['limit'], name
            if g['limit']:
                _p3a_worst_1 = max(_p3a_worst_1, float(g['max']/g['limit']))
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:1',
                    float(_p3a_worst_1))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:1',
                    float(1.0))
    assert m['reporting']['register']['exit_code'] == 0
    w = m['reporting']['wp5']
    assert w['used_by'].startswith('reported only')
    assert identity_failures(w) == []
    labels = w['labels']
    assert labels == [r['replica'] for r in m['operators']['primary']['per_replica']]
    dl = w['rapid_slow']['declared_Lambda_c_s']
    leff, bop = _sc(w, 'l_eff_s')['per_replica'], _sc(w, 'beta_op')['per_replica']
    _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0
    for r in range(len(labels)):
        w3c = dl['rapid_slow']['per_replica'][r] / (leff[r] * (1 - bop[r])) - 1
        assert abs(w3c) <= 1e-12
        _p3a_worst_2 = max(_p3a_worst_2, float(abs(w3c)))
        lp = dl['primary']['per_replica'][r]
        lf = {f: dl[f]['per_replica'][r] for f in FLAVORS}
        w4 = (lp + lf['rapid_slow'] - lf['rapid_slow_prompt_only']
              - lf['rapid_slow_delayed_only']) / lp
        assert abs(w4) <= 1e-12
        _p3a_worst_3 = max(_p3a_worst_3, float(abs(w4)))
        assert lp == _sc(w, 'Lambda_c_op_s')['per_replica'][r]
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:2',
                    float(_p3a_worst_2))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:2',
                    float(1e-12))
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:3',
                    float(_p3a_worst_3))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:3',
                    float(1e-12))
    be = z['wp5_backward_error']
    assert be.shape == (3, 5, z['omega'].size) and list(z['wp5_flavors']) == list(FLAVORS)
    assert float(be.max()) <= 1e-12
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:4',
                    float(be.max()))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:4',
                    float(1e-12))
    assert gates['backward_error'] == man('r2', case)['verification']['gates']['backward_error']
    cons = w['consistency']['per_replica']
    _p3a_worst_5, _p3a_worst_6 = 0.0, 0.0
    for lab, r in [(lab, i) for i, lab in enumerate(labels)] + [('pooled', None)]:
        pm = _sc(w, 'beta_prompt_method')
        bo = _sc(w, 'beta_op')
        v = (pm['pooled'] / bo['pooled'] if r is None else
             pm['per_replica'][r] / bo['per_replica'][r]) - 1
        assert abs(v) <= C1_LIMIT
        _p3a_worst_5 = max(_p3a_worst_5, float(abs(v)))
        assert cons[lab]['C1']['holds'] is True
        assert cons[lab]['C1']['value'] == pytest.approx(v, rel=1e-12, abs=1e-15)
        _p3a_worst_6 = max(_p3a_worst_6, float(
            abs(cons[lab]['C1']['value']-v)/(1e-15+1e-12*abs(v))))
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:5',
                    float(_p3a_worst_5))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:5',
                    float(C1_LIMIT))
    _p3a_rec('margin:test_real_b2_gates_identities_and_c1:6',
                    float(_p3a_worst_6))
    _p3a_rec('limit:test_real_b2_gates_identities_and_c1:6',
                    float(1.0))
    for r, op in enumerate(m['operators']['primary']['per_replica']):
        prm = op['parameters']
        assert _sc(w, 'k')['per_replica'][r] == op['k']
        assert _sc(w, 'beta_op')['per_replica'][r] == prm['operator']['beta']
        assert _sc(w, 'beta_p3')['per_replica'][r] == prm['p3']['beta']
        assert _sc(w, 'Lambda_c_op_s')['per_replica'][r] == prm['operator']['Lambda_c_s']
        assert _sc(w, 'Lambda_TFM_p3_s')['per_replica'][r] == prm['p3']['Lambda_TFM_s']
    bad = copy.deepcopy(w)
    bad['identities']['per_replica'][labels[0]]['W3c']['value'] = 3e-12
    assert identity_failures(bad) != []


# ============================================= the scalars, re-derived

@functools.lru_cache(maxsize=None)
def _b3():
    return _load('_tfm_b_p3_for_p8b', ROOT / 'tools' / 'tfm_b_p3.py')


def perron_np(M):
    """(root, vector summing to 1) of the eigenvalue of largest real part
    (numpy.linalg.eig)."""
    w, V = np.linalg.eig(M)
    i = int(np.argmax(w.real))
    v = np.real(V[:, i])
    return float(w[i].real), v / v.sum()


def participation(v) -> float:
    v = np.abs(v)
    return float(v.sum() ** 2 / (v * v).sum())


def fixed_source_means(case):
    """(T_fs, ok) on the full (dest, born) grid: the binned_moment kernel's
    mean of the case's fixed-source binding (A: the P2 kernel; R1: the
    plain mean of the P7c R1 set, equal histories). The histogram's
    normalized weights W over the time bins give hist_mean = W . mid; a
    linear tilt a in [-1, 1] within each bin moves the mean by a dt/6, so
    the kernel's mean is the tallied M1/M0 where the required tilt
    (M1/M0 - hist_mean) / (W . dt/6) lies in [-1, 1], else the clipped
    tilt's mean. ok: a histogram with positive M0 and M1."""
    if case == 'A':
        with np.load(FS_A) as f:
            a, mm, e = f['A_mean'], f['M_mean'], f['edges_A_s']
    else:
        a = mm = None
        for p in FS_R1:
            with np.load(p) as f:
                a = f['A_mean'] if a is None else a + f['A_mean']
                mm = f['M_mean'] if mm is None else mm + f['M_mean']
                e = f['edges_A_s']
        a, mm = a / 2.0, mm / 2.0
    tot = a.sum(axis=-1)
    ok = (tot > 0) & (mm[0] > 0) & (mm[1] > 0)
    mid, dt = 0.5 * (e[:-1] + e[1:]), np.diff(e)
    with np.errstate(divide='ignore', invalid='ignore'):
        wgt = a / np.where(tot > 0, tot, 1.0)[..., None]
        del a
        hm, half = wgt @ mid, wgt @ (dt / 6.0)
        del wgt
        target = mm[1] / np.where(mm[0] > 0, mm[0], 1.0)
        tilt = np.clip((target - hm) / np.where(half > 0, half, 1.0), -1.0, 1.0)
    return np.where(ok, hm + tilt * half, np.nan), ok


def _export_arrays(case, r):
    pre = '' if case == 'A' else 'r1_'
    with np.load(EXPORTS / f'eig_seed{r}' / 'export' / 'tfm_b_matrices.npz') as z:
        return {'nu': z[f'{pre}bt_nu_fission_mean'], 'de': z[f'{pre}bt_delayed_nu_fission_mean'],
                'pm': z[f'{pre}prompt_nu_fission_mom_mean'], 'tm': z[f'{pre}nu_fission_mom_mean'],
                'lam': np.asarray(z['decay_constant_per_s'], dtype=float)}


def scalars_from(case, arr, T_fs, ok_fs, keep=False) -> dict:
    """The WP5 scalars of one set of tallies, independently: K0 from
    tools/tfm_b_p3.grouped_operator (pooled born types), Perron pairs by
    numpy eig, T_0 from the fixed-source means or the type-0 eigenvalue
    moments (total moments where those lack a positive M0 and M1)."""
    B3 = _b3()
    mesh = 'A' if case == 'A' else 'R1'
    pre = B3.B._PREFIX[mesh]
    prod, s, _ = B3.production_by_type({f'{pre}bt_nu_fission_mean': arr['nu'],
                                        f'{pre}bt_delayed_nu_fission_mean': arr['de']}, mesh)
    op = B3.grouped_operator(prod, s, B3.GROUPINGS['pooled'])
    K0, off, idx = op['K'], op['off'], op['idx']
    p, d = slice(off[0], off[1]), slice(off[1], off[2])
    k, x0 = perron_np(K0)
    _, psi = perron_np(K0.T)
    psi = psi / (psi @ x0)
    app, apd, adp, add = K0[p, p], K0[p, d], K0[d, p], K0[d, d]
    k_p, P = perron_np(app)
    _, Ps = perron_np(app.T)
    defined = np.array_equal(idx[0], idx[1])
    k_d, D = perron_np(apd) if defined else (None, None)
    schur = app + apd @ np.linalg.solve(k * np.eye(add.shape[0]) - add, adp)
    w1 = perron_np(schur)[0] / k - 1.0
    i0 = idx[0]
    pm, tm = arr['pm'][:, i0][:, :, i0], arr['tm'][:, i0][:, :, i0]
    with np.errstate(divide='ignore', invalid='ignore'):
        own = (pm[0] > 0) & (pm[1] > 0)
        t_eig = np.where(own, pm[1] / np.where(pm[0] > 0, pm[0], 1.0),
                         tm[1] / np.where(tm[0] > 0, tm[0], 1.0))
    sub = np.ix_(i0, i0)
    T0 = np.where(ok_fs[sub], T_fs[sub], t_eig)
    T0 = np.where(app > 0, T0, 0.0)
    if not np.all(np.isfinite(T0)):
        raise AssertionError('a pp element without a mean time')
    weight = Ps[:, None] * app * P[None, :]
    l_eff = float((weight * T0).sum() / weight.sum())
    beta_op = float(psi[d] @ (K0[d, :] @ x0) / k)
    out = {'k': k, 'k_p': k_p, 'k_d': k_d, 'beta_prompt_method': 1.0 - k_p / k,
           'beta_op': beta_op, 'l_eff_s': l_eff, 'W1': w1,
           'T0_range_s': (float(T0[weight > 0].min()), float(T0[weight > 0].max())),
           'PR_P': participation(P), 'PR_D': None if D is None else participation(D),
           'n_fs': int((ok_fs[sub] & (app > 0)).sum()), 'n_pp': int((app > 0).sum())}
    if keep:
        G = np.zeros((prod.shape[0], off[-1], off[-1]))
        for i in range(prod.shape[0]):
            g = op['gmap'][i]
            for h, mem in enumerate(op['groups']):
                G[i][off[g]:off[g + 1], off[h]:off[h + 1]] = (
                    prod[i, mem].sum(axis=0)[np.ix_(idx[g], idx[h])] / op['sg'][h][idx[h]][None, :])
        out.update(G=G, x0=x0, n_prompt=off[1], lam=arr['lam'])
    return out


@functools.lru_cache(maxsize=None)
def rederived(case) -> dict:
    """{'replicas': [5 dicts], 'pooled': dict}: every replica and the
    replica-mean tallies (the pooled-matrix estimate: per source neutron,
    equal budgets)."""
    _need()
    _need(EXPORTS, FS_A, *FS_R1)
    T_fs, ok_fs = fixed_source_means(case)
    reps, sums = [], None
    keep = {1, 2, 3, 4, 5} if (case == 'A' or ALL_R1) else {1}
    for r in range(1, 6):
        arr = _export_arrays(case, r)
        reps.append(scalars_from(case, arr, T_fs, ok_fs, keep=r in keep))
        if sums is None:
            sums = {k: v.astype(float, copy=True) for k, v in arr.items() if k != 'lam'}
        else:
            for k in sums:
                sums[k] += arr[k]
        del arr
    pooled = scalars_from(case, {k: v / 5.0 for k, v in sums.items()}, T_fs, ok_fs)
    return {'replicas': reps, 'pooled': pooled}


RTOL = {'k': 1e-11, 'k_p': 1e-11, 'k_d': 1e-11, 'l_eff_s': 1e-11, 'beta_op': 1e-11}
BETA_ATOL = 1e-13          # beta_prompt_method = 1 - k_p/k: absolute (cancellation)
SCALARS = ('k', 'k_p', 'k_d', 'beta_prompt_method', 'beta_op', 'l_eff_s')


def scalar_failures(w, mine) -> list:
    """The record's per-replica and pooled scalars against the re-derived
    ones; the statistics (mean, sd ddof 1, se) against the per-replica
    values; the k_d flags and the k_d of record (OQ-P8-5)."""
    bad = []

    def close(name, a, b):
        if name == 'beta_prompt_method':
            return abs(a - b) <= BETA_ATOL
        return abs(a / b - 1.0) <= RTOL[name]
    for name in SCALARS:
        s = w['scalars'][name]
        vals = s['per_replica']
        for r, mr in enumerate(mine['replicas']):
            if not close(name, vals[r], mr[name]):
                bad.append(f'{name} replica {r + 1}: {vals[r]!r} vs {mr[name]!r}')
        if not close(name, s['pooled'], mine['pooled'][name]):
            bad.append(f'{name} pooled: {s["pooled"]!r} vs {mine["pooled"][name]!r}')
        arr = np.asarray(vals, dtype=float)
        sd = float(np.std(arr, ddof=1))
        if not (s['R'] == 5 and math.isclose(s['mean'], float(np.mean(arr)), rel_tol=1e-13)
                and math.isclose(s['sd'], sd, rel_tol=1e-9)
                and math.isclose(s['se'], sd / math.sqrt(5), rel_tol=1e-9)):
            bad.append(f'{name} statistics')
    kd = w['scalars']['k_d']
    res = w['k_d_resolution']['per_replica']
    for r, (lab, mr) in enumerate(zip(w['labels'], mine['replicas'])):
        ratio = mr['PR_D'] / mr['PR_P']
        flag = bool(ratio >= 0.5)
        if res[lab]['resolved'] != flag or kd['per_replica_resolved'][r] != flag:
            bad.append(f'k_d flag replica {r + 1}')
        if not math.isclose(res[lab]['ratio'], ratio, rel_tol=1e-6):
            bad.append(f'k_d PR ratio replica {r + 1}: {res[lab]["ratio"]} vs {ratio}')
    pr = mine['pooled']['PR_D'] / mine['pooled']['PR_P']
    if pr >= 0.5:
        if not (kd['of_record'] == kd['pooled'] == w['k_d_resolution']['of_record']):
            bad.append('k_d of record is not the pooled value')
    elif kd['of_record'] is not None:
        bad.append('k_d of record on an unresolved pooled operator')
    return bad


# measured re-derivation agreement (owl, 2026-10-11): k, k_p, k_d, l_eff <= 7e-15
# relative, beta_prompt_method <= 6.3e-15 absolute; replica-vs-pooled differences
# (DMW3) are >= 1e-5 relative
@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_scalars_rederived_independently(case):
    """k, k_p, k_d, beta_prompt_method, beta^op and l_eff (R-a) per replica
    and pooled from the grouped_operator K0 and numpy eig with T_0 written
    here; W1 (<= 1e-12) and the W2 range from the same blocks; the
    statistics; the k_d resolution flags (PR(D) >= 0.5 PR(P)) and the k_d
    of record (the pooled value, resolved; owner OQ-P8-5). DMW3: a
    per-replica value or the mean replaced by the pooled value fails; DM11
    (k_d of record = the replica mean) fails."""
    m = man('p8', case)
    w = m['reporting']['wp5']
    mine = rederived(case)
    assert scalar_failures(w, mine) == []
    assert npz('p8', case)['wp5_l_eff_s'].tolist() == w['scalars']['l_eff_s']['per_replica']
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3, _p3a_worst_4 = 0.0, 0.0, 0.0, 0.0
    for r, mr in enumerate(mine['replicas'] + [mine['pooled']]):
        assert abs(mr['W1']) <= 1e-12
        _p3a_worst_1 = max(_p3a_worst_1, float(abs(mr['W1'])))
        assert 0 < mr['k_p'] < mr['k'] and 0 < mr['beta_prompt_method'] < 1 and mr['k_d'] > 0
        lab = 'pooled' if r == 5 else w['labels'][r]
        rec = w['identities']['per_replica'][lab]['W2']
        assert rec['T0_range_s'] == pytest.approx(list(mr['T0_range_s']), rel=1e-12, abs=0)
        _p3a_worst_2 = max(_p3a_worst_2, float(
            max(abs(a/b-1) for a, b in zip(rec['T0_range_s'], mr['T0_range_s']))))
        assert mr['T0_range_s'][0] <= mr['l_eff_s'] <= mr['T0_range_s'][1]
        _p3a_worst_3 = max(_p3a_worst_3,
                           float(mr['l_eff_s']/mr['T0_range_s'][1]))
        assert 0.9 < mr['n_fs'] / mr['n_pp'] <= 1.0
        _p3a_worst_4 = max(_p3a_worst_4, float(mr['n_fs']/mr['n_pp']))
    _p3a_rec('margin:test_real_scalars_rederived_independently:1',
                    float(_p3a_worst_1))
    _p3a_rec('limit:test_real_scalars_rederived_independently:1',
                    float(1e-12))
    _p3a_rec('margin:test_real_scalars_rederived_independently:2',
                    float(_p3a_worst_2))
    _p3a_rec('limit:test_real_scalars_rederived_independently:2',
                    float(1e-12))
    _p3a_rec('margin:test_real_scalars_rederived_independently:3',
                    float(_p3a_worst_3))
    _p3a_rec('limit:test_real_scalars_rederived_independently:3',
                    float(1.0))
    _p3a_rec('margin:test_real_scalars_rederived_independently:4',
                    float(_p3a_worst_4))
    _p3a_rec('limit:test_real_scalars_rederived_independently:4',
                    float(1.0))
    assert w['scalars']['k_d']['of_record'] == w['scalars']['k_d']['pooled']
    # DMW3: a per-replica value, or the mean, replaced by the pooled value
    _p3a_worst_5 = float('inf')
    for name in ('k_p', 'k_d', 'beta_prompt_method', 'l_eff_s'):
        s = w['scalars'][name]
        assert abs(s['per_replica'][2] / s['pooled'] - 1) > 1e-5
        _p3a_worst_5 = min(_p3a_worst_5, float(abs(s['per_replica'][2]/s['pooled']-1)))
        dm = copy.deepcopy(w)
        dm['scalars'][name]['per_replica'][2] = s['pooled']
        assert scalar_failures(dm, mine) != [], name
        dm = copy.deepcopy(w)
        dm['scalars'][name]['mean'] = s['pooled']
        assert scalar_failures(dm, mine) != [], name
    _p3a_rec('margin:test_real_scalars_rederived_independently:5',
                    float(_p3a_worst_5))
    _p3a_rec('limit:test_real_scalars_rederived_independently:5',
                    float(1e-5))
    dm11 = copy.deepcopy(w)
    dm11['scalars']['k_d']['of_record'] = w['scalars']['k_d']['mean']
    assert scalar_failures(dm11, mine) != []


# measured k_d flags of record (the R1 localization, H-11): A resolved in every
# replica; R1 resolved in replica 4 only; both pooled resolved
KD_RESOLVED = {'A': [True] * 5, 'R1': [False, False, False, True, False]}


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_k_d_flags_of_record(case):
    w = man('p8', case)['reporting']['wp5']
    assert w['scalars']['k_d']['per_replica_resolved'] == KD_RESOLVED[case]
    mine = rederived(case)
    assert [mr['PR_D'] / mr['PR_P'] >= 0.5 for mr in mine['replicas']] == KD_RESOLVED[case]
    _p3a_rec('margin:test_real_k_d_flags_of_record:1',
                    float(min(mr['PR_D']/mr['PR_P'] for mr in mine['replicas'])))
    _p3a_rec('limit:test_real_k_d_flags_of_record:1', float(0.5))
    assert mine['pooled']['PR_D'] / mine['pooled']['PR_P'] >= 0.5
    _p3a_rec('margin:test_real_k_d_flags_of_record:2',
                    float(mine['pooled']['PR_D']/mine['pooled']['PR_P']))
    _p3a_rec('limit:test_real_k_d_flags_of_record:2', float(0.5))


# ----------------------------------------------------------------------- C2

C2_LIMITS = {'k': 1e-6, 'k_p': 1e-3, 'l_eff_over_Lambda_c_ratio': 1e-2}


def c2_values(wa, wr, lambda_name='Lambda_c_op_s', by='label') -> dict:
    """C2 per replica of the A and R1 records, paired by label (or by
    position): k_A/k_R1 - 1, k_p,A/k_p,R1 - 1 and (l_A/l_R1)/(L_A/L_R1) - 1."""
    out = {}
    for i, lab in enumerate(wa['labels']):
        j = wr['labels'].index(lab) if by == 'label' else i

        def v(w, name, n):
            return w['scalars'][name]['per_replica'][n]
        out[lab] = {
            'k_ratio_minus_1': v(wa, 'k', i) / v(wr, 'k', j) - 1,
            'k_p_ratio_minus_1': v(wa, 'k_p', i) / v(wr, 'k_p', j) - 1,
            'l_eff_over_Lambda_c_ratio_minus_1':
                (v(wa, 'l_eff_s', i) / v(wr, 'l_eff_s', j))
                / (v(wa, lambda_name, i) / v(wr, lambda_name, j)) - 1}
    return out


def c2_failures(vals) -> list:
    bad = []
    for lab, v in vals.items():
        if not abs(v['k_ratio_minus_1']) <= C2_LIMITS['k']:
            bad.append(f'{lab} k')
        if not abs(v['k_p_ratio_minus_1']) <= C2_LIMITS['k_p']:
            bad.append(f'{lab} k_p')
        lim = C2_LIMITS['l_eff_over_Lambda_c_ratio']
        if not abs(v['l_eff_over_Lambda_c_ratio_minus_1']) <= lim:
            bad.append(f'{lab} l_eff/Lambda_c')
    return bad


def report_failures(rep, vals) -> list:
    """The report's C2 record against the values derived here (1e-13
    absolute on each ratio minus 1)."""
    c2 = rep['B4']['C2']
    bad = []
    if c2['limits'] != C2_LIMITS:
        bad.append('limits')
    if sorted(c2['per_replica']) != sorted(vals):
        bad.append('labels')
    for lab, v in vals.items():
        r = c2['per_replica'].get(lab, {})
        for key, x in v.items():
            if not (key in r and abs(r[key] - x) <= 1e-13):
                bad.append(f'{lab} {key}')
        if r.get('holds') != {'k': True, 'k_p': True, 'l_eff_over_Lambda_c_ratio': True}:
            bad.append(f'{lab} holds')
    if c2['holds'] is not True:
        bad.append('holds')
    return bad


@real
def test_real_c2_a_against_r1_and_the_report():
    """C2 (B4): per replica, paired by label: |k_A/k_R1 - 1| <= 1e-6 (the
    status-3 effect, 3.7e-8 at most), |k_p,A/k_p,R1 - 1| <= 1e-3 and
    |(l_eff ratio)/(Lambda_c^op ratio) - 1| <= 1e-2; the report
    (evidence/wp5_report.json, listed in the sha256 list) records these
    values. DM14 (Lambda_c^op/k for Lambda_c^op: 3.7e-8 off on seeds 4-5)
    and DM15 (the pairing by position with one list reversed) fail."""
    _need()
    _need(P8 / 'evidence' / 'wp5_report.json')
    wa = man('p8', 'A')['reporting']['wp5']
    wr = man('p8', 'R1')['reporting']['wp5']
    assert wa['labels'] == wr['labels']
    vals = c2_values(wa, wr)
    assert c2_failures(vals) == []
    assert max(abs(v['k_ratio_minus_1']) for v in vals.values()) <= 4e-8
    _p3a_rec('margin:test_real_c2_a_against_r1_and_the_report:1',
                    float(max(abs(v['k_ratio_minus_1']) for v in vals.values())))
    _p3a_rec('limit:test_real_c2_a_against_r1_and_the_report:1',
                    float(4e-8))
    assert max(abs(v['k_p_ratio_minus_1']) for v in vals.values()) <= 1e-4
    _p3a_rec('margin:test_real_c2_a_against_r1_and_the_report:2',
                    float(max(abs(v['k_p_ratio_minus_1']) for v in vals.values())))
    _p3a_rec('limit:test_real_c2_a_against_r1_and_the_report:2',
                    float(1e-4))
    assert max(abs(v['l_eff_over_Lambda_c_ratio_minus_1']) for v in vals.values()) <= 1e-3
    _p3a_rec('margin:test_real_c2_a_against_r1_and_the_report:3',
                    float(max(abs(v['l_eff_over_Lambda_c_ratio_minus_1'])
                              for v in vals.values())))
    _p3a_rec('limit:test_real_c2_a_against_r1_and_the_report:3',
                    float(1e-3))
    rep = json.loads((P8 / 'evidence' / 'wp5_report.json').read_text())
    assert report_failures(rep, vals) == []
    dm14 = c2_values(wa, wr, lambda_name='Lambda_c_op_over_k_s')
    assert c2_failures(dm14) == []                    # a bound test cannot see it
    assert report_failures(rep, dm14) != []           # the definition pin does
    rev = copy.deepcopy(wr)
    for name in rev['scalars']:
        if isinstance(rev['scalars'][name].get('per_replica'), list):
            rev['scalars'][name]['per_replica'] = rev['scalars'][name]['per_replica'][::-1]
    assert c2_failures(c2_values(wa, rev, by='position')) != []
    rev['labels'] = rev['labels'][::-1]
    assert c2_failures(c2_values(wa, rev)) == []      # pairing by label is immune


# ============================================================== DMW1

def rapid_slow_assembly(mr, l_eff, omega) -> np.ndarray:
    """K_slow[omega, (births, production), (nu, src)] in the tRAPID form,
    from the per-type blocks G_i: K_slow(s) = (1/k) sum_i H_i(s) G_i F^(h),
    F = 1/(1 + s l_eff) on prompt-born columns, 1 on delayed-born ones;
    z = (I - K_slow)^-1 q; src: q = the prompt-born x0 at unit birth rate;
    nu: q = sum_i H_i P_i, P_i = G_i x0 / k, with the direct term sum P on
    production; births = sum z; production = (1/k) sum_i 1^T G_i F^(h) z
    (production at the fission instant through F^(h))."""
    G, x0, n0, lam = mr['G'], mr['x0'], mr['n_prompt'], mr['lam']
    k = mr['k']
    nst = x0.size
    prompt = np.arange(nst) < n0
    P_i = np.einsum('iab,b->ia', G, x0) / k
    q_src = np.where(prompt, x0, 0.0) / x0[prompt].sum()
    colsum = G.sum(axis=1)
    out = np.empty((omega.size, 2, 2), dtype=complex)
    for n, w in enumerate(omega):
        s = 1j * w
        H = np.concatenate([[1.0], lam / (lam + s)])
        F = np.where(prompt, 1.0 / (1.0 + s * l_eff), 1.0)
        Ks = np.tensordot(H, G, axes=1) * F[None, :] / k
        q = np.stack([np.tensordot(H, P_i, axes=1), q_src.astype(complex)], axis=1)
        zz = np.linalg.solve(np.eye(nst) - Ks, q)
        R = colsum.sum(axis=0) * F / k
        out[n, 0] = zz.sum(axis=0)
        out[n, 1] = R @ zz + np.array([P_i.sum(), 0.0])
    return out


def assembly_errors(mine, rec) -> tuple:
    """(abs-max metric per observable, pointwise relative maximum)."""
    absmax = float((np.abs(mine - rec).max(axis=0) / np.abs(mine).max(axis=0)).max())
    point = float((np.abs(mine - rec) / np.abs(mine)).max())
    return absmax, point


# measured (owl): abs-max and pointwise <= 4.2e-12 on A, 7.8e-12 on R1 seed 1
ASSEMBLY_TOL = 1e-9


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_dmw1_rapid_slow_k_by_an_independent_assembly(case):
    """The RAPID-slow K of record against the tRAPID-form assembly written
    here (K0 blocks from grouped_operator, the re-derived l_eff), on every A
    replica and R1 seed 1 (every R1 replica with MSRNOISE_P8B_ALL_R1=1):
    <= 1e-9 with abs-max denominators per observable (the card's metric)
    and pointwise. DMW1: one entry x (1 + 1e-6), at the largest and at the
    smallest |K| of a replica, fails."""
    z = npz('p8', case)
    assert list(z['wp5_mode_ids']) == ['nu', 'src']
    assert list(z['wp5_detector_ids']) == ['births', 'production']
    mine = rederived(case)
    reps = range(5) if (case == 'A' or ALL_R1) else (0,)
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for r in reps:
        mr = mine['replicas'][r]
        assert z['wp5_l_eff_s'][r] == pytest.approx(mr['l_eff_s'], rel=1e-11, abs=0)
        _p3a_worst_1 = max(_p3a_worst_1, float(
            0.0 if mr['l_eff_s'] == 0
            else abs(z['wp5_l_eff_s'][r]/mr['l_eff_s']-1)))
        ks = rapid_slow_assembly(mr, mr['l_eff_s'], z['omega'])
        rec = z['wp5_rapid_slow_K'][r]
        absmax, point = assembly_errors(ks, rec)
        assert absmax <= ASSEMBLY_TOL and point <= ASSEMBLY_TOL, (r, absmax, point)
        _p3a_worst_2 = max(_p3a_worst_2, float(absmax))
        _p3a_worst_3 = max(_p3a_worst_3, float(point))
        for pos in (np.unravel_index(np.argmax(np.abs(rec)), rec.shape),
                    np.unravel_index(np.argmin(np.abs(rec)), rec.shape)):
            bad = rec.copy()
            bad[pos] *= 1 + 1e-6
            assert assembly_errors(ks, bad)[1] > 100 * ASSEMBLY_TOL
    _p3a_rec('margin:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:1',
                    float(_p3a_worst_1))
    _p3a_rec('limit:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:1',
                    float(1e-11))
    _p3a_rec('margin:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:2',
                    float(_p3a_worst_2))
    _p3a_rec('limit:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:2',
                    float(ASSEMBLY_TOL))
    _p3a_rec('margin:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:3',
                    float(_p3a_worst_3))
    _p3a_rec('limit:test_real_dmw1_rapid_slow_k_by_an_independent_assembly:3',
                    float(ASSEMBLY_TOL))


# REV-843f070-01: the partial flavors (card P8 addendum, "Two partial flavors"), per
# column group: (prompt-born columns, delayed-born columns), 'E' the primary's element
# kernel F_i[d, b](s), 'X' 1/(1 + s l_eff), '1' instantaneous
FLAVOR_COLUMNS = {'primary': ('E', 'E'), 'rapid_slow': ('X', '1'),
                  'rapid_slow_prompt_only': ('X', 'E'), 'rapid_slow_delayed_only': ('E', '1')}


def library_primaries(case, reps):
    """Yield (r, op): the library's primary operator of replica r (1-based)
    of the committed case, built as run_tfm builds it (the validated
    exports, fixed-source binding and gate records the config pins; the
    pooled replica moments as kernel shapes), one alive at a time. Only its
    element-kernel values are used here."""
    from msrnoise.tfm import validate
    from msrnoise.tfm.operator import DATA_INPUTS, TFMOperator, operator_inputs
    from msrnoise.tfm.uncertainty import ReplicaPool
    cfg = yaml.safe_load(C.config_path(ROOT, case).read_text())
    base = REAL / 'configs' / 'tfm'       # the configs' paths are relative to configs/tfm

    def where(rel):
        return Path(os.path.normpath(base / rel))
    src, oc = cfg['source'], cfg['operator']
    mesh = src['mesh']
    ds = [validate.open_artifact(where(r['path']), pin=r['sha256']) for r in src['replicas']]
    gates = [validate.load_gate_record(where(g['path']), g['sha256'])
             for g in src['gate_records']]
    fs = src['fixed_source']
    if 'replicas' in fs:
        kerns = [validate.open_artifact(where(k['path']), pin=k['sha256'])
                 for k in fs['replicas']]
        binding = validate.bind_fixed_source_set(kerns, ds, gate_records=gates, mesh=mesh,
                                                 ids=[k['id'] for k in fs['replicas']],
                                                 set_id=fs['id'])
    else:
        binding = validate.bind_fixed_source(
            validate.open_artifact(where(fs['path']), pin=fs['sha256']), ds,
            gate_records=gates, mesh=fs.get('mesh', mesh))
    pool = ReplicaPool()
    for d in ds:
        pool.add(operator_inputs(d, mesh, binding=binding), d.label)
    shapes = pool.inputs()['moments']
    assert oc['shape_source'] == 'pooled' and oc['delayed_kernel'] == 'element'
    for r in reps:
        inp = operator_inputs(ds[r - 1], mesh, binding=binding)
        op = TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, shape_moments=shapes,
                                     grouping=oc['grouping'], normalization=oc['normalization'],
                                     kernel_policy=oc['kernel_policy'],
                                     delayed_kernel=oc['delayed_kernel'],
                                     absorption_kernel=oc['absorption_kernel'])
        yield r, op
        del op, inp


def flavor_assembly(mr, op, omega, l_eff, flavors) -> dict:
    """{flavor: K[omega, (births, production), (nu, src)]} in the z form of
    rapid_slow_assembly, with K_f(s) = (1/k) sum_i H_i(s) G_i o F_f,i(s), the
    column kernels of FLAVOR_COLUMNS; production through the same F_f,i.
    G_i, x0, k and the decay constants are the re-derived ones (mr); the
    library operator gives only F_i[d, b](s) on its entries, which must be
    exactly the nonzero entries of G_i, with its values."""
    G, x0, n0, lam, k = mr['G'], mr['x0'], mr['n_prompt'], mr['lam'], mr['k']
    nst = x0.size
    if op.n_states != nst or not (np.all(op.state_group[:n0] == op.gmap[0])
                                  and np.all(op.state_group[n0:] != op.gmap[0])):
        raise AssertionError('library state layout')
    ents = []
    for b in op.blocks:
        g = G[b.i][b.rows, b.cols]
        if not (np.count_nonzero(G[b.i]) == b.rows.size
                and np.allclose(b.vals, g, rtol=1e-12, atol=0)):
            raise AssertionError(f'library entries of type {b.i}')
        ents.append((b.i, b.rows * nst + b.cols, b.cols, g, b.cols < n0))
    if sorted(e[0] for e in ents) != list(range(G.shape[0])):
        raise AssertionError('library production types')

    def scatter(idx, v, size):
        return (np.bincount(idx, weights=v.real, minlength=size)
                + 1j * np.bincount(idx, weights=v.imag, minlength=size))
    prompt = np.arange(nst) < n0
    P_i = np.einsum('iab,b->ia', G, x0) / k
    q_src = np.where(prompt, x0, 0.0) / x0[prompt].sum()
    out = {f: np.empty((omega.size, 2, 2), dtype=complex) for f in flavors}
    for n, w in enumerate(omega):
        s = 1j * w
        H = np.concatenate([[1.0], lam / (lam + s)])
        F = op.entry_values(s, 'F')
        Ffl = op.entry_values(s, 'F_flight')
        X = 1.0 / (1.0 + s * l_eff)
        q = np.stack([np.tensordot(H, P_i, axes=1), q_src.astype(complex)], axis=1)
        if not all(np.array_equal(fe, ff) for fe, ff in zip(F, Ffl)):
            raise AssertionError('flight kernels differ (delayed_kernel element)')
        for f in flavors:
            kp, kd = FLAVOR_COLUMNS[f]
            hk, gk, flat, cols = [], [], [], []
            for (i, fl, c, g, pc), fe in zip(ents, F):
                gf = g * np.where(pc, fe if kp == 'E' else (X if kp == 'X' else 1.0),
                                  fe if kd == 'E' else (X if kd == 'X' else 1.0))
                hk.append(H[i] * gf)
                gk.append(gf)
                flat.append(fl)
                cols.append(c)
            flat, cols = np.concatenate(flat), np.concatenate(cols)
            Ks = scatter(flat, np.concatenate(hk) / k, nst * nst).reshape(nst, nst)
            R = scatter(cols, np.concatenate(gk) / k, nst)
            zz = np.linalg.solve(np.eye(nst) - Ks, q)
            out[f][n, 0] = zz.sum(axis=0)
            out[f][n, 1] = R @ zz + np.array([P_i.sum(), 0.0])
    return out


# measured (owl, 2026-10-12), pointwise, the primary and all three flavors: <= 4.2e-12 on
# every A replica (about 25 s, mostly opening the validated exports), 7.8e-12 on R1
# seed 1. R1 runs with the opt-in only: about 2 min for seed 1 alone (the library's R1
# binding of the 1.1 GB kernel set and the pooled shapes) and 6.6 min, 2.7 GB, for all
# five replicas
PARTIAL_FLAVORS = ('rapid_slow_prompt_only', 'rapid_slow_delayed_only')


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_partial_flavors_and_primary_k_by_the_same_assembly(case):
    """REV-843f070-01: the partial flavors' K of record
    (wp5_rapid_slow_prompt_only_K, wp5_rapid_slow_delayed_only_K) and the
    primary's K at the wp5 observables against the z-form assembly written
    here with the card's column kernels (prompt_only: 1/(1 + s l_eff) on
    the prompt-born columns, the primary's element kernels on the
    delayed-born ones; delayed_only: the element kernels on the prompt-born
    columns, 1 on the delayed-born ones), every A replica (R1 with
    MSRNOISE_P8B_ALL_R1=1: the library's R1 operators need the 1.1 GB
    kernel set): pointwise and abs-max <= 1e-9; rapid_slow by the same code
    agrees with rapid_slow_assembly. V13 (one entry x (1 + 1e-3)) and
    entries x (1 + 1e-6) at the largest and smallest |K| of each flavor
    fail."""
    z = npz('p8', case)
    if case == 'R1' and not ALL_R1:
        pytest.skip('R1 partial flavors with MSRNOISE_P8B_ALL_R1=1 (the R1 kernel set, '
                    'about 7 min)')
    _need(EXPORTS, FS_A, *FS_R1)
    mine = rederived(case)
    reps = range(1, 6) if (case == 'A' or ALL_R1) else ()
    keyed = {'primary': _wp5_K(z), 'rapid_slow': z['wp5_rapid_slow_K']}
    keyed.update({f: z[f'wp5_{f}_K'] for f in PARTIAL_FLAVORS})
    assert set(PARTIAL_FLAVORS) <= set(z['wp5_flavors'].tolist())
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for r, op in library_primaries(case, reps):
        mr = mine['replicas'][r - 1]
        got = flavor_assembly(mr, op, z['omega'], mr['l_eff_s'], tuple(FLAVOR_COLUMNS))
        ref = rapid_slow_assembly(mr, mr['l_eff_s'], z['omega'])
        assert assembly_errors(ref, got['rapid_slow'])[1] <= 1e-12
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(assembly_errors(ref, got['rapid_slow'])[1]))
        for f, rec in keyed.items():
            absmax, point = assembly_errors(got[f], rec[r - 1])
            assert absmax <= ASSEMBLY_TOL and point <= ASSEMBLY_TOL, (r, f, absmax, point)
            _p3a_worst_2 = max(_p3a_worst_2, float(absmax), float(point))
        for f in PARTIAL_FLAVORS:
            rec = keyed[f][r - 1]
            for pos, fac in (((20, 0, 0), 1 + 1e-3),
                             (np.unravel_index(np.argmax(np.abs(rec)), rec.shape), 1 + 1e-6),
                             (np.unravel_index(np.argmin(np.abs(rec)), rec.shape), 1 + 1e-6)):
                bad = rec.copy()
                bad[pos] *= fac
                assert assembly_errors(got[f], bad)[1] > 100 * ASSEMBLY_TOL, (r, f, pos)
    _p3a_rec('margin:test_real_partial_flavors_and_primary_k_by_the_same_assembly:1',
                    float(_p3a_worst_1))
    _p3a_rec('limit:test_real_partial_flavors_and_primary_k_by_the_same_assembly:1',
                    float(1e-12))
    _p3a_rec('margin:test_real_partial_flavors_and_primary_k_by_the_same_assembly:2',
                    float(_p3a_worst_2))
    _p3a_rec('limit:test_real_partial_flavors_and_primary_k_by_the_same_assembly:2',
                    float(ASSEMBLY_TOL))


def _wp5_K(z):
    modes, dets = list(z['mode_ids']), list(z['detector_ids'])
    return z['K'][:, :, [dets.index(d) for d in z['wp5_detector_ids']]][
        ..., [modes.index(m) for m in z['wp5_mode_ids']]]


def _spread(a, b):
    r = a / b
    return np.abs(np.abs(r) - 1.0), np.abs(np.angle(r))


def _mask(a, b, gmax=0.02, pmax=0.02):
    g, p = _spread(a, b)
    return np.all((g < gmax) & (p < pmax), axis=(1, 2))


def _anchored(mask, omega, anchor=0.01):
    i = int(np.flatnonzero(np.isclose(omega, anchor, rtol=1e-12, atol=0))[0])
    if not mask[i]:
        return None
    lo, hi = i, i
    while lo > 0 and mask[lo - 1]:
        lo -= 1
    while hi + 1 < mask.size and mask[hi + 1]:
        hi += 1
    return [lo, hi]


def band_failures(m, z) -> list:
    """The stored spreads, masks and band records recomputed from the
    arrays: replica means of rapid_slow against the primary (strict 2 % and
    0.02 rad on every wp5 observable), the per-replica counts, the flavors,
    vs_pk_own, the headline run anchored at 0.01 rad/s and, on R1, the
    intersection with the claim band."""
    bad = []
    w = m['reporting']['wp5']['rapid_slow']
    om = z['omega']
    K = _wp5_K(z)
    ks = z['wp5_rapid_slow_K']
    g, p = _spread(ks.mean(axis=0), K.mean(axis=0))
    if not (np.abs(g - z['wp5_gain_spread']).max() <= 1e-13
            and np.abs(p - z['wp5_phase_spread']).max() <= 1e-13):
        bad.append('stored spreads')
    mask = _mask(ks.mean(axis=0), K.mean(axis=0))
    if not np.array_equal(mask, z['wp5_informative']):
        bad.append('wp5_informative')
    per = np.array([_mask(ks[r], K[r]) for r in range(ks.shape[0])])
    if not np.array_equal(per.sum(axis=0), z['wp5_informative_n_replicas']):
        bad.append('per-replica counts')
    ib = w['informative_band']
    if ib['n_informative'] != int(mask.sum()) or \
            ib['headline']['index_range'] != _anchored(mask, om):
        bad.append('headline')
    for i, f in enumerate(z['wp5_flavors']):
        fm = _mask(z[f'wp5_{f}_K'].mean(axis=0), K.mean(axis=0))
        if not np.array_equal(fm, z['wp5_flavor_informative'][i]):
            bad.append(f'flavor {f}')
        rec = ib if f == 'rapid_slow' else w['partial_flavors'][str(f)]
        if rec['n_informative'] != int(fm.sum()):
            bad.append(f'flavor {f} count')
    pk = _mask(ks.mean(axis=0), z['wp5_pk_own_K'].mean(axis=0))
    if w['vs_pk_own']['n_informative'] != int(pk.sum()):
        bad.append('vs_pk_own')
    if 'claim_claimed' in z:
        both = mask & z['claim_claimed']
        it = w['intersection_with_claim_band']
        if it['n_points'] != int(both.sum()) or \
                it['run_from_anchor']['index_range'] != _anchored(both, om):
            bad.append('intersection with the claim band')
    return bad


# measured: every spread lies >= 5.0e-4 (A) / 8.7e-4 (R1) from 0.02
BAND = {'run': [0, 42], 'n': 43, 'flavors': (43, 43, 61), 'pk': 61}


@real
@pytest.mark.parametrize('case', C.CASES)
def test_real_dmw1_informative_band_recomputed_from_the_arrays(case):
    """The informative band of record recomputed from the arrays (the strict
    OD-3 rule on replica means, rapid_slow against the primary): the stored
    spreads to 1e-13, the masks, the per-replica counts (5 everywhere on
    the band, 0 above it), the headline [0.01, 158.5] rad/s (43 points) on
    both meshes, the flavors (43, 43, 61 points), vs_pk_own (61) and the R1
    intersection with the claim band ([0.01, 39.81] rad/s, 37 points);
    every spread far from 0.02. DMW1 on any replica (one entry x (1 +
    1e-6)) breaks the stored spreads; DM10 (one mask point flipped)
    fails."""
    m, z = man('p8', case), npz('p8', case)
    assert band_failures(m, z) == []
    ib = m['reporting']['wp5']['rapid_slow']['informative_band']
    assert ib['headline']['index_range'] == BAND['run'] and ib['n_informative'] == BAND['n']
    assert ib['headline']['run_rad_s'] == pytest.approx([0.01, 158.48931924611142], rel=1e-12,
                                                        abs=0)
    _p3a_rec('margin:test_real_dmw1_informative_band_recomputed_from_the_arrays:1',
                    float(np.abs(np.asarray(ib['headline']['run_rad_s'])
                                 / np.array([0.01, 158.48931924611142])-1).max()))
    _p3a_rec('limit:test_real_dmw1_informative_band_recomputed_from_the_arrays:1',
                    float(1e-12))
    assert ib['runs_rad_s'] == [ib['headline']['run_rad_s']] and ib['also_within_rule_rad_s'] == []
    assert tuple(int(x.sum()) for x in z['wp5_flavor_informative']) == BAND['flavors']
    n = z['wp5_informative_n_replicas']
    assert np.all(n[:43] == 5) and np.all(n[43:] == 0)
    g, p = z['wp5_gain_spread'], z['wp5_phase_spread']
    assert np.min(np.abs(np.concatenate([g.ravel(), p.ravel()]) - 0.02)) > 4e-4
    _p3a_rec('margin:test_real_dmw1_informative_band_recomputed_from_the_arrays:2',
                    float(np.min(np.abs(np.concatenate([g.ravel(), p.ravel()])-0.02))))
    _p3a_rec('limit:test_real_dmw1_informative_band_recomputed_from_the_arrays:2',
                    float(4e-4))
    if case == 'R1':
        it = m['reporting']['wp5']['rapid_slow']['intersection_with_claim_band']
        assert (it['n_points'], it['run_from_anchor']['index_range']) == (37, [0, 36])
    for r in (0, 4):
        ks = z['wp5_rapid_slow_K'].copy()
        ks[r, 3, 1, 0] *= 1 + 1e-6
        assert band_failures(m, dict(z, wp5_rapid_slow_K=ks)) != [], r
    dm10 = z['wp5_informative'].copy()
    dm10[20] = ~dm10[20]
    assert band_failures(m, dict(z, wp5_informative=dm10)) != []


# ----------------------------------------------------------------------- B6

@real
def test_real_b6_haswell_a_run():
    """B6: the A case under OPENBLAS_CORETYPE=Haswell (a fresh run): every
    V6 gate passes, W1-W5 and C1 hold at the card's limits, W5 from its
    npz, and its informative band (recomputed) equals the native one, with
    the same headline; its K differ from the native run's in rounding
    only."""
    _need()
    _need(P8 / 'A_haswell' / 'manifest.json')
    mh, zh = man('p8', 'A_haswell'), npz('p8', 'A_haswell')
    mn, zn = man('p8', 'A'), npz('p8', 'A')
    assert mh['verification_passed'] is True
    assert all(g['pass'] is True for g in mh['verification']['gates'].values())
    assert sorted(mh['verification']['gates']) == sorted(mn['verification']['gates'])
    wh = mh['reporting']['wp5']
    assert identity_failures(wh) == []
    assert all(abs(c['C1']['value']) <= C1_LIMIT and c['C1']['holds'] is True
               for c in wh['consistency']['per_replica'].values())
    _p3a_rec('margin:test_real_b6_haswell_a_run:1',
                    float(max(abs(c['C1']['value'])
                              for c in wh['consistency']['per_replica'].values())))
    _p3a_rec('limit:test_real_b6_haswell_a_run:1', float(C1_LIMIT))
    assert float(zh['wp5_backward_error'].max()) <= 1e-12
    _p3a_rec('margin:test_real_b6_haswell_a_run:2',
                    float(zh['wp5_backward_error'].max()))
    _p3a_rec('limit:test_real_b6_haswell_a_run:2', float(1e-12))
    assert band_failures(mh, zh) == []
    assert np.array_equal(zh['wp5_informative'], zn['wp5_informative'])
    assert wh['rapid_slow']['informative_band']['headline'] == \
        mn['reporting']['wp5']['rapid_slow']['informative_band']['headline']
    ref = zn['wp5_rapid_slow_K']
    assert float(np.abs(zh['wp5_rapid_slow_K'] - ref).max() / np.abs(ref).max()) <= 1e-10
    _p3a_rec('margin:test_real_b6_haswell_a_run:3',
                    float(np.abs(zh['wp5_rapid_slow_K']-ref).max()/np.abs(ref).max()))
    _p3a_rec('limit:test_real_b6_haswell_a_run:3', float(1e-10))
    assert not _bitwise(zh['backward_error'], zn['backward_error'])


# ----------------------------------------------------------------------- B5

B5_NUMERIC = ('R', 'mean', 'sd', 'se', 'pooled', 'per_replica')


def read_from(rep, rec) -> bool:
    """rep is rec or a part of it: every key the report carries is in the
    record with an equal value (type-aware), recursively."""
    if isinstance(rep, dict):
        return isinstance(rec, dict) and all(k in rec and read_from(v, rec[k])
                                             for k, v in rep.items())
    return canon(rep) == canon(rec)


def report_b5_failures(rep, mans) -> list:
    """The report's B5 tables against the run records they are read from:
    every scalar's statistics, the k_d of record, the k_d resolution, the
    informative band (headline, runs), the partial flavors, vs_pk_own, the
    declared Lambda_c and, on R1, the claim-band intersection; the B5
    headline is the R1 case of record's, with A beside it."""
    bad = []
    for case, m in mans.items():
        w, b = m['reporting']['wp5'], rep['B5'][case]
        if (b['labels'], b['modes'], b['detectors'], b['used_by']) != (
                w['labels'], w['modes'], w['detectors'], w['used_by']):
            bad.append(f'{case}: labels/observables/used_by')
        for name, s in w['scalars'].items():
            got = b['scalars'].get(name, {})
            if any(canon(got.get(k)) != canon(s.get(k)) for k in B5_NUMERIC if k in s):
                bad.append(f'{case}: scalar {name}')
        if b['k_d_of_record']['value'] != w['scalars']['k_d']['of_record']:
            bad.append(f'{case}: k_d of record')
        if canon(b['k_d_resolution']) != canon(w['k_d_resolution']):
            bad.append(f'{case}: k_d resolution')
        rs = w['rapid_slow']
        for key in ('headline', 'runs_rad_s', 'also_within_rule_rad_s', 'n_informative'):
            if canon(b['informative_band'][key]) != canon(rs['informative_band'][key]):
                bad.append(f'{case}: informative band {key}')
        for key, ref in (('partial_flavors', rs['partial_flavors']), ('vs_pk_own', rs['vs_pk_own']),
                         ('declared_Lambda_c_s', rs['declared_Lambda_c_s'])):
            if not (b[key] and read_from(b[key], ref)):
                bad.append(f'{case}: {key}')
        if case == 'R1' and not read_from(b['intersection_with_claim_band'],
                                          rs['intersection_with_claim_band']):
            bad.append('R1: claim-band intersection')
    h = rep['B5']['headline']
    if canon(h['R1_case_of_record']) != canon(
            mans['R1']['reporting']['wp5']['rapid_slow']['informative_band']['headline']) or \
            canon(h['A_beside']) != canon(
                mans['A']['reporting']['wp5']['rapid_slow']['informative_band']['headline']):
        bad.append('headline')
    return bad


@real
def test_real_b5_report_tables_are_the_run_records():
    """B5 (reported, not gated): the report's tables are read from the run
    records: the scalars with their statistics, k_d of record and its
    resolution, the informative band with the R1 headline and A beside it,
    the claim-band intersection, the partial flavors, vs_pk_own and the
    declared Lambda_c; the report pins the run files it read (their
    sha256). A scalar of the report replaced by its pooled value fails."""
    _need()
    _need(P8 / 'evidence' / 'wp5_report.json')
    rep = json.loads((P8 / 'evidence' / 'wp5_report.json').read_text())
    mans = {case: man('p8', case) for case in C.CASES}
    assert report_b5_failures(rep, mans) == []
    for rel, h in rep['inputs'].items():
        if isinstance(h, str):
            assert sha_file(P8 / rel) == h, rel
    bad = copy.deepcopy(rep)
    s = bad['B5']['R1']['scalars']['l_eff_s']
    s['per_replica'][0] = s['pooled']
    assert report_b5_failures(bad, mans) == ['R1: scalar l_eff_s']


# ------------------------------------------------------------- skip check

def test_without_00runs_every_real_data_test_skips(monkeypatch):
    """CI's checkout has no 00runs: with the real-data roots set to None,
    every test_real_* of this module skips before building a path."""
    for name in ('REAL', 'P8', 'R2', 'EXPORTS', 'FS_A', 'FS_R1'):
        monkeypatch.setitem(globals(), name, None)
    for f in (_man, _npz, rederived):
        f.cache_clear()
    try:
        calls = {
            'test_real_b7_sha256sums_cover_the_run_tree':
                test_real_b7_sha256sums_cover_the_run_tree,
            'test_real_b1_runs_ran_the_committed_configs':
                lambda: test_real_b1_runs_ran_the_committed_configs('A'),
            'test_real_b1_runs_ran_the_committed_source':
                lambda: test_real_b1_runs_ran_the_committed_source(None),
            'test_real_g3_every_r2_array_is_bitwise_in_p8b':
                lambda: test_real_g3_every_r2_array_is_bitwise_in_p8b('R1'),
            'test_real_dm13_the_haswell_run_is_not_the_run_of_record':
                test_real_dm13_the_haswell_run_is_not_the_run_of_record,
            'test_real_g4_manifests_equal_but_the_mapped_register_path':
                lambda: test_real_g4_manifests_equal_but_the_mapped_register_path('A'),
            'test_real_g5_candidates_equal_r2': lambda: test_real_g5_candidates_equal_r2('R1'),
            'test_real_g6_claim_band_unchanged': test_real_g6_claim_band_unchanged,
            'test_real_g7_attribution_equals_r2': test_real_g7_attribution_equals_r2,
            'test_real_b2_gates_identities_and_c1':
                lambda: test_real_b2_gates_identities_and_c1('A'),
            'test_real_scalars_rederived_independently':
                lambda: test_real_scalars_rederived_independently('R1'),
            'test_real_k_d_flags_of_record': lambda: test_real_k_d_flags_of_record('R1'),
            'test_real_c2_a_against_r1_and_the_report': test_real_c2_a_against_r1_and_the_report,
            'test_real_dmw1_rapid_slow_k_by_an_independent_assembly':
                lambda: test_real_dmw1_rapid_slow_k_by_an_independent_assembly('A'),
            'test_real_dmw1_informative_band_recomputed_from_the_arrays':
                lambda: test_real_dmw1_informative_band_recomputed_from_the_arrays('R1'),
            'test_real_b6_haswell_a_run': test_real_b6_haswell_a_run,
            'test_real_b5_report_tables_are_the_run_records':
                test_real_b5_report_tables_are_the_run_records,
            'test_real_partial_flavors_and_primary_k_by_the_same_assembly':
                lambda: test_real_partial_flavors_and_primary_k_by_the_same_assembly('A')}
        assert sorted(calls) == sorted(n for n in globals() if n.startswith('test_real_'))
        for name, fn in calls.items():
            with pytest.raises(pytest.skip.Exception, match='not present'):
                fn()
    finally:
        for f in (_man, _npz, rederived):
            f.cache_clear()
