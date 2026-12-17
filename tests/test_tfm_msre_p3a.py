"""TASK-20261012-04 P3a (card addendum 2026-10-18): the cluster route of the
MSRE eigenvalue tool (``tools/tfm_msre.py eigen generate|run|export|
analyze``), its named builds and sites, the host-name and identity scrubs
of necluster records, and the readers and validator of the necluster build
(``readers.TFM_MSRE_BUILDS``, ``validate._check_msre_chain``,
``validate.load_msre_gate_record``, one-build replica sets).

References are the test author's own:

- the card: fact Z1 (the necluster build's three values, written out in
  full below), fact O1 (the P7b2 build, full values as the P2 records and
  master f6d041d's readers hold them), PA1-PA10, XB1 and XB2 (4.3), the
  cluster preflight rule (PA4: 1-minute load <= 32.0, no process named
  ``*openmc*``, CPU model ``AMD EPYC 7543P 32-Core Processor``), X6 and Z8
  (P1 I5 and I6);
- XB1's z by hand (``statistics`` mean and stdev, ddof 1, divided by
  sqrt(R)), and at its two thresholds on dyadic numbers for which every
  operation is exact (z = 2 and z = 3 exactly, and the next double);
- the ldd output format (``name => path (0x..)``, ``/abs/path (0x..)``,
  ``name (0x..)``, ``name => not found``) through a stand-in ``ldd`` on
  PATH, with every sha256 from hashlib;
- the scrubs on a fake identity only: the host name ``fakehost-x7q``
  (``platform.node`` patched), the account ``qzxacct`` and its home under
  ``tmp_path`` (HOME, USER and LOGNAME patched). No test names a real
  host, user or cluster path, and none needs the cluster. An autouse guard
  fails a test any of whose identity scrubs reads another account than a
  fake one (REV-f76e7c5-01).

What is checked:

1. Constants (PA7): ``readers.TFM_MSRE_BUILDS`` exactly (p7b2 = O1 with the
   build record 8356a9ce..., necluster = Z1 with none), the P2 constants
   unchanged, the necluster entry equal to ``tools/tfm_c.py``'s
   ``NECLUSTER_BUILD`` (``src/`` imports no tool); the tool's named builds,
   sites, of-record builds, preflight rule, XB thresholds and X6.
2. generate (PA1): ``--build necluster`` (spec ``build_name``, three
   expected values, ``build_record`` null), a ``--build-record`` beside it
   refused, p7b2 the default, of_record by budget and build.
3. run (PA2-PA4): ``--site`` required; necluster needs ``--worker-index``
   and ``--env-record`` (measured on this host, recorded by path and
   sha256), tnas refuses them and ``--site-config-sha256``; the spec's
   named build at the pre-run check (a necluster spec with O1's binary
   refused), 12 threads and the library on both sites; the runtime
   libraries (PA3, real ``runtime_libraries`` on a stand-in ldd); the
   cluster preflight at its boundaries (32.0 passes, 32.01 and the next
   double above 32 are refused, exit 3, ``refused-<UTC>.json``), its wait
   loop and its rule text; the cap gate at equality on both sites; the
   host label (no host name in the run record, the pre-run check,
   run_info, the OpenMC log, the refusal records), the log scrub after a
   quiet wait and always by an atomic rename, the account home and name
   written as ``~``; tnas records unchanged.
4. export (PA5): a necluster run exports (``build_name``, ``run_site``,
   ``build_record`` null) and validates; O1's binary, a build record, a
   pre-run check on another build refused; the necluster manifest
   scrubbed and still verified on the machine that wrote it.
5. analyze (PA6): one named build (mixed replicas and neutrality runs of
   another build refused), R2's same host (``_same_host`` case by case,
   the neutrality gate on fake statepoints), the gate record's build name
   and null build record, XB1 (by hand, thresholds, of_record) and XB2,
   R6's two sides, the analyze outputs scrubbed for necluster.
6. validate (PA7, PA10): the necluster chain and its one-at-a-time
   mutants, p7b2 as before, a replica set mixing builds refused even when
   gate records would link it, ``load_msre_gate_record`` by
   ``build.name`` with XB1 required for necluster only, the identity scrub
   function and the check CLI's scrub.
7. The round-1 fixes (dce6412): the check CLI scrubs the record and stderr
   of a necluster subject found by its arguments (a refused export by its
   directory or manifest file and its run site or, since 6e742ad
   (REV-dce6412-01), its build name, the rule of the tool's
   _necluster_export_dir; a --gate-record of build necluster, an accepted
   one beside a tnas export included (REV-6f5ac70-01); a --fixed-source of
   run site or build necluster) or by an opened artifact, an unreadable or
   malformed manifest names no site, other records stay byte for byte
   those under a second fake account, _verify_file records a path as
   written (REV-7f893c4-01); the tool's printed refused/failed lines of
   necluster commands (cap gate, cluster preflight, pre-run check, env
   record, export, analyze) follow the identity rule, the host name
   becoming the label only for eigen run, and other commands' lines are
   unchanged, with exits 3 and 2 (REV-7f893c4-02); the run-record identity
   scrub inside _host_label with an empty host name, and the label state
   restored after the block, an exception and a nested block
   (REV-7f893c4-03).
8. Real data (skip without the records; probes through
   ``tests/path_probe.py``): PA8, the P2 pilot exports' check outcomes and
   the P2 trial gate records' load outcomes, pinned from master f6d041d's
   validator; the tool's P2 pilot k values against the pilot manifests;
   with the P1 baseline record, XB1 and R6 read its I5 and I6. PA9, the
   cluster smoke of record ``00runs/msre-p3a-smoke-r2-*`` (found in this
   checkout, the main worktree of a linked one, or
   ``MSRNOISE_MSRE_P3A_SMOKE``): the run records (site label, build, host
   fields, preflight, runtime libraries, same host, DX1 against I5), the
   export validated with its chain relinked to the owl copies, E3 by this
   module's code, R2's three relative differences re-derived from the
   export of run (a) and the state point of run (b), and SHA256SUMS.

The default tests need numpy; the R2 statepoint cases need h5py.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import readers
from msrnoise.tfm import validate as V

import test_tfm_msre_p2 as P2T
from path_probe import readable_dir, readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
HAVE_H5PY = P2T.HAVE_H5PY
needs_h5py = P2T.needs_h5py
SMOKE_ENV = 'MSRNOISE_MSRE_P3A_SMOKE'
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256 = P2T.write_json, P2T.sha256

# ------------------------------------------------------------------ card values

# fact Z1 (card addendum 2026-10-18): the necluster build of record
NB = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
      'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
# fact O1: the P7b2 build (the P2 run records and master f6d041d's readers)
O1 = {'executable_sha256': 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912',
      'libopenmc_sha256': '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
O1_BUILD_RECORD = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
XS = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'
NAMED = {'p7b2': O1, 'necluster': NB}
CPU_MODEL = 'AMD EPYC 7543P 32-Core Processor'          # PA4: the E1 model
LOAD_MAX = 32.0                                           # PA4
XB1_STOP, XB1_CONSISTENT = 3.0, 2.0                       # 4.3 XB1 (Q25: gated)
X6 = (0.9907012, 0.0002877)                               # P0 DT2 on c2 (addendum X6)
NEUT_BUDGET = {'particles': 20000, 'batches': 20, 'inactive': 10}   # P3 R2 pair
# the fake identity of these tests (never a real host, user or path)
FAKE_HOST = 'fakehost-x7q'
FAKE_USER = 'qzxacct'
LABEL = 'necluster worker 3'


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


def bin_rec(build: dict, exe: Path) -> dict:
    """A binary_provenance record of the stand-in executable ``exe``."""
    return {'sha256': build['executable_sha256'], 'path': str(exe), 'resolved': str(exe),
            'libopenmc': {'sha256': build['libopenmc_sha256'],
                          'path': str(Path(exe).parent.parent / 'lib' / 'libopenmc.so')},
            'commit_hash_printed': build['commit_hash_printed'], 'version': [0, 0, 0]}


class Fake:
    """The fake identity of one test: host name FAKE_HOST (platform.node),
    account FAKE_USER with its home under tmp_path (HOME, USER, LOGNAME)."""

    def __init__(self, tmp: Path, mp):
        home = Path(tmp) / 'home' / FAKE_USER
        home.mkdir(parents=True)
        self.home = home.resolve()         # the tool resolves run directories
        mp.setenv('HOME', str(self.home))
        mp.setenv('USER', FAKE_USER)
        mp.setenv('LOGNAME', FAKE_USER)
        mp.setattr(platform, 'node', lambda: FAKE_HOST)
        self.node = platform.node

    def leaks(self, text: str) -> list:
        """Every trace of the fake identity in a text (substrings, the
        account name in any case)."""
        out = []
        if FAKE_HOST in text:
            out.append('host')
        if str(self.home) in text:
            out.append('home')
        if FAKE_USER in text.lower():
            out.append('user')
        return out

    def scan(self, *dirs) -> dict:
        """{file: leaks} over every file below dirs (bytes read as latin-1)."""
        bad = {}
        for d in dirs:
            for p in sorted(Path(d).rglob('*')):
                if p.is_file():
                    found = self.leaks(p.read_bytes().decode('latin-1'))
                    if found:
                        bad[str(p)] = found
        return bad


def _pinned_account(home, user, base: Path) -> bool:
    """True when (home, user) is one of this module's fake accounts: the name
    FAKE_USER or OTHER_USER and its home ``.../home/<name>`` below the pytest
    base temporary directory (Fake, _as_account)."""
    if user not in (FAKE_USER, OTHER_USER) or not isinstance(home, str) or not home:
        return False
    h = Path(home).resolve()
    return h.name == user and h.parent.name == 'home' and h.is_relative_to(base)


@pytest.fixture(autouse=True)
def _scrubs_on_a_fake_account(monkeypatch, tmp_path_factory):
    """REV-f76e7c5-01 guard: every necluster identity scrub of a test (the
    tool's export, run and analyze records and lines, the check CLI) reads
    the process account through ``validate._process_account``; each read
    must find a fake account (request ``fake``, or Fake / _as_account),
    never the runner's. Under the runner's own account a run directory
    whose path holds the account name (``/tmp/pytest-of-<account>/``) is
    written with '~' and its chain no longer resolves (CI, f76e7c5). The
    reads are recorded and judged at teardown; the account is not printed.
    A renamed lookup leaves the spy uncalled, which
    test_guard_sees_an_export_without_a_fake_account reports."""
    real, seen = getattr(V, '_process_account', None), []

    def spy():
        got = real()
        seen.append(got)
        return got
    monkeypatch.setattr(V, '_process_account', spy, raising=False)
    yield seen
    base = tmp_path_factory.getbasetemp().resolve()
    bad = sum(not _pinned_account(h, u, base) for h, u in seen)
    assert bad == 0, (f'{bad} of {len(seen)} identity scrubs read an account that is not '
                      f'a fake one of this module (request the fake fixture)')


# ================================================================ 1. constants (PA7)

def test_readers_named_builds_are_the_cards():
    """PA7: TFM_MSRE_BUILDS holds exactly the two named builds, p7b2 = fact
    O1 with the build record 8356a9ce..., necluster = fact Z1 with none;
    TFM_MSRE_BUILD and TFM_MSRE_BUILD_RECORD_SHA256 keep their P2 values;
    absent names select p7b2 (MV1, MV2)."""
    assert readers.TFM_MSRE_BUILDS == {
        'p7b2': {'build': O1, 'build_record_sha256': O1_BUILD_RECORD},
        'necluster': {'build': NB, 'build_record_sha256': None}}
    assert readers.TFM_MSRE_BUILD == O1
    assert readers.TFM_MSRE_BUILD_RECORD_SHA256 == O1_BUILD_RECORD
    assert readers.TFM_MSRE_XS_SHA256 == XS
    assert readers.TFM_MSRE_DEFAULT_BUILD == 'p7b2'
    assert V.GATES_MSRE_REQUIRED == ('R2_neutrality', 'R3_beta', 'R4_lambda', 'R4_refinement')
    assert V.GATES_MSRE_REQUIRED_NECLUSTER == V.GATES_MSRE_REQUIRED + ('XB1_k_vs_I5',)


def test_readers_necluster_entry_is_tfm_c_necluster_build():
    """PA7: the readers' necluster entry equals tools/tfm_c.py's
    NECLUSTER_BUILD (and its P7b2 build record pin), which the card's Z1
    names; the tools' other pins are unchanged (PA8); no module of the
    package imports a tool (src never imports tools/)."""
    C = TM.C
    assert readers.TFM_MSRE_BUILDS['necluster']['build'] == C.NECLUSTER_BUILD == NB
    assert C.NECLUSTER_BUILD_NAME == 'necluster'
    assert C.BUILD_RECORD_SHA256 == O1_BUILD_RECORD
    assert C.P3_BUILD['libopenmc_sha256'].startswith('d02cc69b')
    tools = {p.stem for p in (ROOT / 'tools').glob('*.py')}
    for p in sorted((ROOT / 'src' / 'msrnoise').rglob('*.py')):
        for node in ast.walk(ast.parse(p.read_text(), str(p))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split('.')[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split('.')[0]]
            assert not (set(names) & tools), (p, names)


def test_tool_named_builds_sites_and_rules_are_the_cards():
    """The tool's named builds (PA1), the budgets' builds of record (owner,
    2026-10-18), the two sites (PA2), the cluster preflight (PA4), XB1's
    thresholds (4.3, Q25) and X6 (XB2)."""
    assert TM.NAMED_BUILDS == {'p7b2': O1, 'necluster': NB}
    assert TM.DEFAULT_BUILD == 'p7b2' and TM.BUILD_OF_RECORD == O1
    assert TM.OF_RECORD_BUILD == {'pilot': 'p7b2', 'production': 'necluster',
                                  'neutrality': 'necluster'}
    assert TM.SITES == ('tnas', 'necluster')
    assert TM.CLUSTER_PREFLIGHT == {'load_max': LOAD_MAX, 'poll_s': 15, 'wait_s': 300,
                                    'cpu_model': CPU_MODEL}
    rule = TM.CLUSTER_PREFLIGHT_RULE
    assert "owner's rule of 2026-10-18" in rule and '<= 32.0' in rule and CPU_MODEL in rule
    assert "'openmc'" in rule
    assert (TM.XB1_Z_CONSISTENT, TM.XB1_Z_STOP) == (XB1_CONSISTENT, XB1_STOP)
    assert (TM.X6_K, TM.X6_K_SD) == X6
    assert TM.EIGEN_BUDGETS['neutrality'] == NEUT_BUDGET


# ================================================================ 2. generate (PA1)

def _spec_of(out: Path) -> dict:
    return json.loads((out / TM.EIGEN_SPEC_JSON).read_text())


@pytest.mark.parametrize('args,of_record', [
    (['--budget', 'neutrality', '--seed', '1'], True),
    (['--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp'], True),
    (['--budget', 'neutrality', '--seed', '999'], False),
    (['--budget', 'pilot', '--seed', '901'], False)])
def test_generate_necluster_spec(tmp_path, monkeypatch, args, of_record):
    """PA1: --build necluster takes resolve_build_pins('necluster', None):
    the spec records build_name, expected_build (exactly the three values
    of Z1) and build_record null; the neutrality budget is of record there
    (seed 1), the pilot budget is not (MA2, MA3, MA4, MA5)."""
    P2T._generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    out = tmp_path / 'run'
    assert TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir', str(out),
                    '--build', 'necluster', *args]) == 0
    spec = _spec_of(out)
    assert spec['build_name'] == 'necluster'
    assert spec['expected_build'] == NB            # exactly the three keys (MA5)
    assert 'build_record' in spec and spec['build_record'] is None
    assert spec['of_record'] is of_record
    assert TM.spec_build(spec) == ('necluster', NB)


def test_generate_necluster_production_is_of_record(tmp_path, monkeypatch):
    """PA1: the production budget (seeds 1-5, I from P1 I5 (iii)) is of
    record with --build necluster, not with the default p7b2 (MA3)."""
    p = P2T._generate_harness(monkeypatch, tmp_path, stub_tallies=True, baseline_inactive=50)
    for build, want in (('necluster', True), ('p7b2', False)):
        out = tmp_path / f'prod_{build}'
        br = [] if build == 'necluster' else ['--build-record', str(tmp_path / 'br.json')]
        assert TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir', str(out),
                        '--budget', 'production', '--seed', '5', '--baseline-record', str(p),
                        '--build', build, *br]) == 0
        spec = _spec_of(out)
        assert spec['of_record'] is want and spec['build_name'] == build
        assert spec['expected_build'] == NAMED[build]


def test_generate_necluster_refuses_a_build_record(tmp_path, monkeypatch, capsys):
    """PA1, PA10: --build necluster beside --build-record names two builds:
    exit 2, nothing written (MA1)."""
    P2T._generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    br = tmp_path / 'build_record.json'
    br.write_text('{}\n')
    out = tmp_path / 'run'
    assert TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir', str(out),
                    '--build', 'necluster', '--build-record', str(br), '--budget', 'neutrality',
                    '--seed', '1']) == 2
    assert '--build-record' in capsys.readouterr().err and not out.exists()


def test_generate_p7b2_is_the_default(tmp_path, monkeypatch):
    """PA1: without --build the spec is p7b2's (fact O1, the build record's
    path and sha256), as P2; another name is an argparse error."""
    P2T._generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    out = tmp_path / 'run'
    assert TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir', str(out),
                    '--build-record', str(tmp_path / 'br.json'), '--budget', 'pilot',
                    '--seed', '901']) == 0
    spec = _spec_of(out)
    assert spec['build_name'] == 'p7b2' and spec['expected_build'] == O1
    assert spec['build_record'] == {'path': str(tmp_path / 'br.json'),
                                    'sha256': O1_BUILD_RECORD}
    assert spec['of_record'] is True
    with pytest.raises(SystemExit) as exc:
        TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir',
                 str(tmp_path / 'x'), '--build', 'xbuild', '--budget', 'pilot', '--seed', '901'])
    assert exc.value.code == 2


def test_generate_refuses_a_build_record_naming_another_build(tmp_path, monkeypatch, capsys):
    """MA6: a p7b2 build record whose values are not O1 is refused."""
    P2T._generate_harness(monkeypatch, tmp_path, build=NB, stub_tallies=True)
    out = tmp_path / 'run'
    assert TM.main(['eigen', 'generate', '--deck', str(P2T.C2_DECK), '--out-dir', str(out),
                    '--build-record', str(tmp_path / 'br.json'), '--budget', 'pilot',
                    '--seed', '901']) == 2
    assert 'not the build of record' in capsys.readouterr().err and not out.exists()


# ================================================================ 3. eigen run (PA2-PA4)

LOG_HOST_LINES = (f'[{FAKE_HOST}:04242] PMIX ERROR: NO-PERMISSIONS in file dstore_base.c at '
                  'line 237\n', f'[{FAKE_HOST}:04243] PMIX ERROR: NO-PERMISSIONS in file '
                  'dstore_base.c at line 237\n')
RATES_LOG = (' Calculation Rate (inactive)   =  21000.0 particles/second\n'
             ' Calculation Rate (active)     =  3000.0 particles/second\n')


def libs_ok(home: Path) -> dict:
    lib = str(home / 'opt' / 'lib' / 'libopenmc.so')
    return {'executable': str(home / 'opt' / 'bin' / 'openmc'), 'method': 'stub',
            'returncode': 0, 'stderr': None,
            'libraries': [{'name': 'libopenmc.so', 'path': lib, 'resolved': lib,
                           'sha256': 'c' * 64}],
            'n_libraries': 1, 'without_path': [], 'not_found': [], 'ok': True}


def _spec_dir(d: Path, *, build_name='necluster', expected=None, budget=None,
              budget_name='neutrality', tally_set='full', of_record=False) -> Path:
    d.mkdir(parents=True)
    for n in TM.P.RUN_INPUTS:
        (d / n).write_text(f'<{n.split(".")[0]}/>\n')
    spec = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': budget_name,
            'tally_set': tally_set, 'of_record': of_record,
            'expected_build': dict(expected or NAMED[build_name or 'p7b2']),
            'budget': dict(budget or NEUT_BUDGET),
            'inputs_sha256': {n: sha256(d / n) for n in TM.P.RUN_INPUTS}}
    if build_name is not None:
        spec['build_name'] = build_name
    write_json(d / TM.EIGEN_SPEC_JSON, spec)
    return d


class Run:
    """One ``eigen run`` with stub binaries in a run directory under the fake
    home: what B.binary_provenance hashes, the cross-section index, the
    runtime libraries (stubbed unless real_ldd), the cluster preflight's
    inputs (ps names, CPU model, load), the data-file hashes and a stand-in
    OpenMC (tools/tfm_b.py run's run_info.json and log, recording
    platform.node() while it runs). The tnas preflight is a counting
    stub."""

    def __init__(self, tmp, mp, fake: Fake, *, site='necluster', worker='3', env='ok',
                 build='necluster', binary=None, load=1.0, comms=('bash', 'python3'),
                 cpu=CPU_MODEL, extra=(), omp='12', blas='12', xs=XS, libs=None,
                 real_ldd=False, spec_kw=None, quiet=0.0, log_lines=None, writer=None,
                 name='run', tail_bytes=b'', fail=False):
        self.fake = fake
        self.d = _spec_dir(fake.home / 'gw' / name, build_name=build, **(spec_kw or {}))
        self.calls = {'tnas_preflight': 0, 'run': 0, 'node_in_run': None}
        mp.setenv('OMP_NUM_THREADS', omp)
        mp.setenv('OPENBLAS_NUM_THREADS', blas)
        self.exe = fake.home / 'opt' / 'bin' / 'openmc'
        b = NAMED.get(build, O1) if binary is None else binary
        mp.setattr(TM.C.B, 'binary_provenance', lambda p: bin_rec(b, self.exe))
        self.xs_path = fake.home / 'openmc-data' / 'cross_sections.xml'
        mp.setattr(TM.C.P, 'cross_section_library', lambda path, run_dir=None: {
            'path': str(self.xs_path), 'resolved': str(self.xs_path), 'sha256': xs})
        if not real_ldd:
            mp.setattr(TM, 'runtime_libraries',
                       lambda e: copy.deepcopy(libs if libs is not None else libs_ok(fake.home)))

        def tnas_pf(*a, **k):
            self.calls['tnas_preflight'] += 1
            return {'pass': True, 'ci_job': False, 'rule': 'tnas stub'}
        mp.setattr(TM, 'preflight', tnas_pf)
        mp.setattr(TM, '_ps_comms', lambda: list(comms))
        mp.setattr(TM, '_cpu_model', lambda: cpu)
        mp.setattr(os, 'getloadavg', lambda: (load, 2.5, 3.5))
        mp.setattr(TM, 'data_files_hash', lambda *a: {'files_sha256': {}, 'complete': True,
                                                      'library': str(self.xs_path)})
        mp.setattr(TM, 'LOG_QUIET_S', quiet)
        self.log_lines = (list(LOG_HOST_LINES) + [f' Reading cross sections from '
                                                  f'{self.xs_path}\n', RATES_LOG]
                          if log_lines is None else log_lines)
        self.writer, self.tail_bytes, self.fail = writer, tail_bytes, fail
        self.threads = []
        mp.setattr(TM.B, 'run', self._openmc)
        argv = ['eigen', 'run', '--run-dir', str(self.d), '--openmc-binary', str(self.exe),
                '--preflight-wait-s', '0']
        if site is not None:
            argv += ['--site', site]
        if worker is not None:
            argv += ['--worker-index', worker]
        self.env = fake.home / 'gw' / 'env' / 'worker3.json'
        if env is not None:
            self.env.parent.mkdir(parents=True, exist_ok=True)
            if env == 'ok':
                self.env_sha = write_json(self.env, {'host': FAKE_HOST, 'gate': 'E1',
                                                     'measured_utc': '2026-10-18T01:02:03+00:00'})
            else:
                self.env.write_text(env)
                self.env_sha = sha256(self.env)
            argv += ['--env-record', str(self.env)]
        self.rc = TM.main(argv + list(extra))
        for t in self.threads:
            t.join()
        p = self.d / TM.EIGEN_RUN_JSON
        self.rec = json.loads(p.read_text()) if p.is_file() else None
        self.refused = sorted(self.d.glob('refused-*.json'))
        self.node_after = platform.node()

    def _openmc(self, run_dir, binary_path, xs_arg):
        """tools/tfm_b.py run's outputs: the log (host names from the MPI
        runtime, the library path) and run_info.json with platform.node()."""
        self.calls['run'] += 1
        self.calls['node_in_run'] = platform.node()
        run_dir = Path(run_dir)
        log = open(run_dir / TM.B.RUN_LOG, 'wb')
        log.write(''.join(self.log_lines).encode() + self.tail_bytes)
        log.flush()
        if self.writer is None:
            log.close()
        else:                             # a process still holding the log open
            t = threading.Thread(target=self.writer, args=(log,))
            t.start()
            self.threads.append(t)
        sp = run_dir / 'statepoint.20.h5'
        sp.write_bytes(b'stand-in statepoint')
        self.run_info_text = json.dumps({
            'tool': 'tfm_b run', 'run_dir': str(run_dir), 'cwd': str(run_dir), 'returncode': 0,
            'host': platform.node(), 'OPENMC_CROSS_SECTIONS': str(xs_arg),
            'openmc_binary': {'path': str(binary_path)}, 'note': f'account {FAKE_USER.upper()}',
            'statepoints_sha256': {sp.name: sha256(sp)}}, indent=1)
        (run_dir / TM.B.RUN_INFO).write_text(self.run_info_text)
        if self.fail:
            raise RuntimeError(f'OpenMC exited with 1; see {run_dir / TM.B.RUN_LOG}')
        return run_dir / TM.B.RUN_INFO


@pytest.fixture
def fake(tmp_path, monkeypatch):
    return Fake(tmp_path, monkeypatch)


def test_run_necluster_records_the_site_and_no_host_name(tmp_path, monkeypatch, fake, capsys):
    """PA2 (7be43c3, 7f893c4): a necluster run records site, the label
    'necluster worker K', the worker index, the env record (path written
    with '~', sha256, measured on this host), the pre-run check
    build_of_record {name, expected, equal} on the spec's build, the
    runtime libraries, the interpreter and the policies. While it runs
    platform.node() is the label (the pre-run check, the host record,
    run_info, the preflight polls hold it); after it, platform.node() is
    restored. No file of the run directory holds the host name, the home
    path or the account name; the log's PMIx host names are the label and
    its paths start with '~' (MB2-MB4, MB6, MH1, MH2, MH4, MH7)."""
    r = Run(tmp_path, monkeypatch, fake)
    out = capsys.readouterr().out
    assert r.rc == 0 and r.calls['run'] == 1 and r.calls['tnas_preflight'] == 0
    rec = r.rec
    assert (rec['site'], rec['site_label'], rec['worker_index']) == ('necluster', LABEL, 3)
    assert rec['env_record'] == {'path': '~/gw/env/worker3.json', 'sha256': r.env_sha,
                                 'gate': 'E1', 'measured_utc': '2026-10-18T01:02:03+00:00',
                                 'host_equal': True}
    assert rec['site_config_sha256'] is None
    assert rec['build_name'] == 'necluster'
    assert rec['prerun_check']['build_of_record'] == {'name': 'necluster', 'expected': NB,
                                                     'equal': True}
    assert rec['prerun_check']['pass'] is True and rec['prerun_check']['host'] == LABEL
    assert rec['host']['hostname'] == LABEL
    assert r.calls['node_in_run'] == LABEL
    assert json.loads((r.d / TM.B.RUN_INFO).read_text())['host'] == LABEL
    assert [p['host'] for p in rec['preflight']['polls']] == [LABEL]
    assert r.node_after == FAKE_HOST and platform.node is fake.node and TM._REAL_NODE[0] is None
    assert rec['host_name_policy'] == TM.HOST_NAME_POLICY
    assert rec['identity_policy'] == TM.IDENTITY_POLICY
    assert rec['runtime_libraries']['ok'] is True
    assert rec['runtime_libraries']['libraries'][0]['path'] == '~/opt/lib/libopenmc.so'
    assert set(rec['interpreter']['packages']) == {'numpy', 'scipy', 'h5py', 'openmc'}
    assert rec['run_dir'] == '~/gw/run' and rec['error'] is None
    assert fake.scan(r.d) == {}
    log = (r.d / TM.B.RUN_LOG).read_text()
    assert log.count(f'[{LABEL}:0424') == 2
    assert ' Reading cross sections from ~/openmc-data/cross_sections.xml\n' in log
    assert rec['log_host_names_replaced'] == 2 == rec['log_host_scrub']['replaced']
    assert rec['log_host_scrub']['home_paths_replaced'] == 1
    info = r.run_info_text
    assert rec['run_info_identity_scrub'] == {
        'present': True, 'home_paths_replaced': info.count(str(fake.home)),
        'user_names_replaced': 1}
    assert info.count(str(fake.home)) >= 3
    assert 'run finished: ~/gw/run\n' in out and fake.leaks(out) == []


def test_run_necluster_failed_run_is_still_scrubbed(tmp_path, monkeypatch, fake, capsys):
    """A necluster run whose OpenMC fails (exit 2, the error recorded) still
    has its log and run_info scrubbed and its run record written under the
    label, and platform.node() restored (test author's mutant OM1: the
    scrub only on success)."""
    r = Run(tmp_path, monkeypatch, fake, fail=True)
    assert r.rc == 2 and r.calls['run'] == 1
    assert r.rec['error'].startswith('RuntimeError: OpenMC exited with 1')
    assert r.rec['log_host_names_replaced'] == 2 and r.rec['host']['hostname'] == LABEL
    assert fake.scan(r.d) == {}
    assert r.node_after == FAKE_HOST and TM._REAL_NODE[0] is None
    capsys.readouterr()


def test_run_necluster_site_config_sha256(tmp_path, monkeypatch, fake, capsys):
    """MH6: --site-config-sha256 is recorded for necluster when it is a
    sha256 (64 lowercase hex), refused otherwise (exit 2, no run)."""
    good = 'a1' * 32
    r = Run(tmp_path, monkeypatch, fake, extra=['--site-config-sha256', good])
    assert r.rc == 0 and r.rec['site_config_sha256'] == good
    for i, bad in enumerate(('g' * 64, 'a1' * 31, 'A1' * 32)):
        r = Run(tmp_path, monkeypatch, fake, extra=['--site-config-sha256', bad],
                name=f'bad{i}')
        assert r.rc == 2 and r.calls['run'] == 0 and r.rec is None
    capsys.readouterr()


@pytest.mark.parametrize('case', ['no worker index', 'no env record', 'negative worker index',
                                  'env record of another host', 'env record not JSON',
                                  'env record a list', 'env record missing',
                                  'tnas with a worker index', 'tnas with an env record',
                                  'tnas with a site-config sha256'])
def test_run_site_refusals(tmp_path, monkeypatch, fake, capsys, case):
    """PA2, PA10: --site necluster without --worker-index or --env-record,
    a negative index, an env record not measured on this host (or not a
    JSON object, or absent), and --site tnas with any necluster option:
    exit 2 before the preflight and the run, no run record and no refusal
    record (MB2, MB2b, MB3, MB4, MH6)."""
    kw = {'no worker index': dict(worker=None), 'no env record': dict(env=None),
          'negative worker index': dict(worker='-1'),
          'env record of another host': dict(env=json.dumps({'host': 'otherhost-k2q'})),
          'env record not JSON': dict(env='host: x\n'), 'env record a list': dict(env='[1]'),
          'env record missing': dict(env=None, extra=['--env-record', str(
              fake.home / 'nowhere.json')]),
          'tnas with a worker index': dict(site='tnas', env=None, worker='0', build='p7b2'),
          'tnas with an env record': dict(site='tnas', worker=None, build='p7b2'),
          'tnas with a site-config sha256': dict(site='tnas', worker=None, env=None,
                                                 build='p7b2',
                                                 extra=['--site-config-sha256', 'a1' * 32])}[case]
    r = Run(tmp_path, monkeypatch, fake, **kw)
    assert r.rc == 2, case
    assert r.calls == {'tnas_preflight': 0, 'run': 0, 'node_in_run': None}
    assert r.rec is None and r.refused == []
    assert r.node_after == FAKE_HOST
    err = capsys.readouterr().err
    why = {'no worker index': '--site necluster requires --worker-index K',
           'no env record': '--site necluster requires --env-record PATH',
           'env record of another host': 'was not measured on this host',
           'tnas with a worker index': 'belong to --site necluster'}.get(case)
    if why:
        assert why in err, err


@pytest.mark.parametrize('argv', [[], ['--site', 'xbuild'], ['--site', 'necluster',
                                                            '--worker-index', 'one']])
def test_run_site_is_required_and_an_integer_index(tmp_path, monkeypatch, fake, capsys, argv):
    """PA2: --site is required (no default) and takes tnas or necluster;
    --worker-index is an integer (MB1)."""
    d = _spec_dir(fake.home / 'gw' / 'run')
    with pytest.raises(SystemExit) as exc:
        TM.main(['eigen', 'run', '--run-dir', str(d), '--openmc-binary', '/x/openmc', *argv])
    assert exc.value.code == 2
    assert not (d / TM.EIGEN_RUN_JSON).exists()
    capsys.readouterr()


@pytest.mark.parametrize('case', ['necluster spec, O1 binary', 'p7b2 spec, necluster binary',
                                  'necluster spec expecting O1', 'necluster spec, OMP 6',
                                  'necluster spec, OpenBLAS 6', 'necluster spec, other library',
                                  'spec of an unknown build'])
def test_run_refuses_another_build_threads_or_library(tmp_path, monkeypatch, fake, capsys,
                                                      case):
    """PA2, PA10: the three build values must be the spec's named build (a
    necluster spec run by a stub reporting fact O1's values is refused, and
    the reverse), 12 threads and the library 2789cb61... on the cluster too:
    exit 2 before the preflight and the run, no run record (MB5, MB6)."""
    kw = {'necluster spec, O1 binary': dict(binary=O1),
          'p7b2 spec, necluster binary': dict(site='tnas', worker=None, env=None, build='p7b2',
                                              binary=NB),
          'necluster spec expecting O1': dict(spec_kw=dict(expected=O1)),
          'necluster spec, OMP 6': dict(omp='6'), 'necluster spec, OpenBLAS 6': dict(blas='6'),
          'necluster spec, other library': dict(xs='f' * 64),
          'spec of an unknown build': dict(build='xbuild', binary=NB,
                                           spec_kw=dict(expected=NB))}[case]
    r = Run(tmp_path, monkeypatch, fake, **kw)
    assert r.rc == 2, case
    assert r.calls['run'] == 0 and r.calls['tnas_preflight'] == 0
    assert r.rec is None and r.refused == [] and r.node_after == FAKE_HOST
    err = capsys.readouterr().err
    if case == 'necluster spec, O1 binary':
        assert "pre-run check fails (the build 'necluster'" in err


def test_run_tnas_keeps_its_preflight_host_and_paths(tmp_path, monkeypatch, fake, capsys):
    """PA2: --site tnas runs today's preflight (not the cluster's), records
    site tnas, and is not scrubbed: its host name, home paths and log stay
    as written (tnas records unchanged); platform.node() is never relabelled
    (MB7)."""
    def no_cluster(*a, **k):
        raise AssertionError('the cluster preflight ran for --site tnas')
    monkeypatch.setattr(TM, 'preflight_cluster', no_cluster)
    r = Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None, build='p7b2')
    assert r.rc == 0 and r.calls['tnas_preflight'] == 1 and r.calls['run'] == 1
    rec = r.rec
    assert (rec['site'], rec['site_label'], rec['worker_index'], rec['env_record']) == (
        'tnas', 'tnas', None, None)
    assert rec['host']['hostname'] == FAKE_HOST and r.calls['node_in_run'] == FAKE_HOST
    assert rec['prerun_check']['build_of_record'] == {'name': 'p7b2', 'expected': O1,
                                                     'equal': True}
    assert rec['run_dir'] == str(r.d) and 'log_host_scrub' not in rec
    assert (r.d / TM.B.RUN_LOG).read_text() == ''.join(r.log_lines)
    assert (r.d / TM.B.RUN_INFO).read_text() == r.run_info_text
    assert 'host_name_policy' not in rec
    assert f'run finished: {r.d}\n' in capsys.readouterr().out


def test_run_necluster_never_runs_the_tnas_preflight(tmp_path, monkeypatch, fake):
    """MB7: --site necluster runs the cluster preflight only."""
    r = Run(tmp_path, monkeypatch, fake)
    assert r.rc == 0 and r.calls['tnas_preflight'] == 0
    assert r.rec['preflight']['site'] == 'necluster'
    assert r.rec['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_RULE


# ------------------------------------------------------------------ PA3 runtime libraries

def _fake_ldd(tmp: Path, mp, text: str, rc: int = 0) -> None:
    """A stand-in ldd first on PATH that prints ``text`` and exits rc."""
    b = tmp / 'fakebin'
    b.mkdir(exist_ok=True)
    out = tmp / 'ldd_output.txt'
    out.write_text(text)
    ldd = b / 'ldd'
    ldd.write_text(f'#!/bin/sh\ncat "{out}"\nexit {rc}\n')
    ldd.chmod(0o755)
    mp.setenv('PATH', f'{b}{os.pathsep}{os.environ.get("PATH", "")}')


def _libs_tree(tmp: Path) -> dict:
    """Stand-in shared libraries: libopenmc (a symlink to its versioned
    file), libhdf5, and the dynamic loader at an absolute path."""
    lib = tmp / 'lib'
    lib.mkdir(exist_ok=True)
    (lib / 'libopenmc.so.0.16').write_bytes(b'openmc stand-in')
    os.symlink(lib / 'libopenmc.so.0.16', lib / 'libopenmc.so')
    (lib / 'libhdf5.so.200').write_bytes(b'hdf5 stand-in')
    (lib / 'ld-linux-x86-64.so.2').write_bytes(b'loader stand-in')
    return {'openmc': lib / 'libopenmc.so', 'openmc_real': lib / 'libopenmc.so.0.16',
            'hdf5': lib / 'libhdf5.so.200', 'loader': lib / 'ld-linux-x86-64.so.2'}


def _ldd_text(L: dict, extra: str = '') -> str:
    return ('\tlinux-vdso.so.1 (0x00007ffd5a9e7000)\n'
            f'\tlibopenmc.so => {L["openmc"]} (0x00007f2b4c000000)\n'
            f'\tlibhdf5.so.200 => {L["hdf5"]} (0x00007f2b4b800000)\n'
            f'{extra}'
            f'\t{L["loader"]} (0x00007f2b4d200000)\n')


def _hash(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_runtime_libraries_on_a_stand_in_ldd(tmp_path, monkeypatch):
    """PA3: every library ldd resolves, in ldd's order, by name, path,
    resolved path and sha256 of the resolved file (a symlinked libopenmc
    hashed at its target; the dynamic loader's absolute-path line is a
    library); linux-vdso without a path is listed apart; ok (MC1)."""
    L = _libs_tree(tmp_path)
    _fake_ldd(tmp_path, monkeypatch, _ldd_text(L))
    exe = tmp_path / 'bin' / 'openmc'
    exe.parent.mkdir()
    exe.write_text('#!/bin/sh\n')
    got = TM.runtime_libraries(exe)
    assert got['libraries'] == [
        {'name': 'libopenmc.so', 'path': str(L['openmc']), 'resolved': str(L['openmc_real']),
         'sha256': _hash(L['openmc_real'])},
        {'name': 'libhdf5.so.200', 'path': str(L['hdf5']), 'resolved': str(L['hdf5']),
         'sha256': _hash(L['hdf5'])},
        {'name': str(L['loader']), 'path': str(L['loader']), 'resolved': str(L['loader']),
         'sha256': _hash(L['loader'])}]
    assert got['n_libraries'] == 3 and got['without_path'] == ['linux-vdso.so.1']
    assert got['not_found'] == [] and got['returncode'] == 0 and got['ok'] is True
    assert got['executable'] == str(exe.resolve())


@pytest.mark.parametrize('case', ['a library not found', 'a path that is no file',
                                  'ldd fails', 'no libopenmc', 'no library'])
def test_runtime_libraries_refusals(tmp_path, monkeypatch, case):
    """PA3: an unresolved library ('=> not found', or a path that is no
    file), an ldd failure, no libopenmc or no library at all: ok False
    (MC3)."""
    L = _libs_tree(tmp_path)
    text, rc = {
        'a library not found': (_ldd_text(L, '\tlibgfortran.so.5 => not found\n'), 0),
        'a path that is no file': (_ldd_text(L, f'\tlibz.so.1 => {tmp_path / "gone.so"} '
                                                '(0x00007f0000000000)\n'), 0),
        'ldd fails': (_ldd_text(L), 1),
        'no libopenmc': (f'\tlibhdf5.so.200 => {L["hdf5"]} (0x00007f2b4b800000)\n', 0),
        'no library': ('\tstatically linked\n', 0)}[case]
    _fake_ldd(tmp_path, monkeypatch, text, rc)
    got = TM.runtime_libraries(tmp_path / 'openmc')
    assert got['ok'] is False, got
    if case == 'a library not found':
        assert got['not_found'] == ['libgfortran.so.5'] and got['n_libraries'] == 3
    if case == 'a path that is no file':
        assert got['not_found'] == ['libz.so.1']


@pytest.mark.parametrize('site', ['tnas', 'necluster'])
def test_run_records_the_runtime_libraries_on_both_sites(tmp_path, monkeypatch, fake, site,
                                                         capsys):
    """PA3: the run record lists the runtime libraries on both sites (the
    real function on the stand-in ldd; necluster paths under the home
    written with '~'); an unresolved library refuses the run (exit 2, no
    preflight, no run, no record) (MC2, MC3)."""
    L = _libs_tree(fake.home)
    _fake_ldd(tmp_path, monkeypatch, _ldd_text(L))
    kw = dict(site='tnas', worker=None, env=None, build='p7b2') if site == 'tnas' else {}
    r = Run(tmp_path, monkeypatch, fake, real_ldd=True, **kw)
    assert r.rc == 0
    libs = r.rec['runtime_libraries']
    assert [x['name'] for x in libs['libraries']] == ['libopenmc.so', 'libhdf5.so.200',
                                                      str(L['loader']).replace(
                                                          str(fake.home), '~')
                                                      if site == 'necluster' else str(L['loader'])]
    assert [x['sha256'] for x in libs['libraries']] == [_hash(L['openmc_real']), _hash(L['hdf5']),
                                                        _hash(L['loader'])]
    assert libs['ok'] is True
    _fake_ldd(tmp_path, monkeypatch, _ldd_text(L, '\tlibgfortran.so.5 => not found\n'))
    r = Run(tmp_path, monkeypatch, fake, real_ldd=True, name='run2', **kw)
    assert r.rc == 2 and r.calls['run'] == 0 and r.calls['tnas_preflight'] == 0
    assert r.rec is None and r.refused == []
    capsys.readouterr()


# ------------------------------------------------------------------ PA4 cluster preflight

def _poll(load=1.0, openmc=0, cpu=CPU_MODEL) -> dict:
    return {'checked': 't', 'openmc_processes': openmc, 'loadavg': [load, 1.0, 1.0],
            'cpu_model': cpu, 'host': LABEL}


@pytest.mark.parametrize('poll,ok', [
    (_poll(LOAD_MAX), True), (_poll(0.0), True), (_poll(32.01), False),
    (_poll(math.nextafter(LOAD_MAX, math.inf)), False), (_poll(openmc=1), False),
    (_poll(cpu='AMD EPYC 7763 64-Core Processor'), False),
    (_poll(cpu=CPU_MODEL + ' (stepping 1)'), False), (_poll(cpu='EPYC 7543P'), False),
    (_poll(cpu=None), False)])
def test_cluster_poll_pass_boundaries(poll, ok):
    """PA4: one poll passes at a 1-minute load <= 32.0 exactly (32.0 passes;
    32.01 and the next double above 32 are refused), no openmc process and
    the E1 CPU model exactly (no substring either way) (MD1, MD2, MD3,
    MD4)."""
    assert TM.cluster_poll_pass(poll) is ok


def test_cluster_poll_reads_the_process_names_load_and_cpu(monkeypatch):
    """PA4: a poll counts the processes whose name contains 'openmc', reads
    the 1-minute load and the CPU model (MD3)."""
    monkeypatch.setattr(TM, '_ps_comms', lambda: ['bash', 'openmc', 'mpirun', 'openmc-run',
                                                   'python3'])
    monkeypatch.setattr(TM, '_cpu_model', lambda: CPU_MODEL)
    monkeypatch.setattr(os, 'getloadavg', lambda: (7.5, 1.0, 2.0))
    p = TM.cluster_poll()
    assert (p['openmc_processes'], p['loadavg'], p['cpu_model']) == (2, [7.5, 1.0, 2.0],
                                                                    CPU_MODEL)
    assert TM.cluster_poll_pass(p) is False


def test_cluster_preflight_waits_and_polls(monkeypatch):
    """PA4: the preflight polls (every poll_s, up to wait_s) until one poll
    passes; another CPU model is refused at once (waiting cannot change
    it); the record names the rule (MD6, MD7)."""
    seq = [_poll(40.0), _poll(5.0, openmc=1), _poll(31.0)]
    it = iter(seq)
    monkeypatch.setattr(TM, 'cluster_poll', lambda: next(it))
    pf = TM.preflight_cluster(wait_s=30.0, poll_s=0.01)
    assert pf['pass'] is True and pf['n_polls'] == 3 and pf['load1'] == 31.0
    assert pf['rule'] == TM.CLUSTER_PREFLIGHT_RULE and pf['site'] == 'necluster'
    assert (pf['load_max'], pf['cpu_model_expected']) == (LOAD_MAX, CPU_MODEL)
    seq = [_poll(cpu='Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz')] * 5
    it = iter(seq)
    monkeypatch.setattr(TM, 'cluster_poll', lambda: next(it))
    pf = TM.preflight_cluster(wait_s=30.0, poll_s=0.01)
    assert pf['pass'] is False and pf['n_polls'] == 1
    it = iter([_poll(50.0)] * 1000)
    monkeypatch.setattr(TM, 'cluster_poll', lambda: next(it))
    pf = TM.preflight_cluster(wait_s=0.2, poll_s=0.05)
    assert pf['pass'] is False and 2 <= pf['n_polls'] <= 1000 and pf['waited_s'] >= 0.2


@pytest.mark.parametrize('case,ok', [('load 32.0', True), ('load 32.01', False),
                                     ('an openmc process', False), ('another CPU model', False)])
def test_run_cluster_preflight_through_the_cli(tmp_path, monkeypatch, fake, capsys, case, ok):
    """PA4, PA10: through eigen run (one poll at --preflight-wait-s 0): a
    load of 32.0 runs; 32.01, an openmc process or another CPU model is not
    started: exit 3, refused-<UTC>.json with the preflight and its rule,
    no run record; no record holds the host name or the home path (MD5,
    MD7, MH4)."""
    kw = {'load 32.0': dict(load=32.0), 'load 32.01': dict(load=32.01),
          'an openmc process': dict(comms=('bash', 'openmc')),
          'another CPU model': dict(cpu='AMD EPYC 7763 64-Core Processor')}[case]
    r = Run(tmp_path, monkeypatch, fake, **kw)
    if ok:
        assert r.rc == 0 and r.calls['run'] == 1 and r.refused == []
        assert r.rec['preflight']['pass'] is True and r.rec['preflight']['load1'] == 32.0
    else:
        assert r.rc == 3 and r.calls['run'] == 0 and r.rec is None and len(r.refused) == 1
        assert re.fullmatch(r'refused-\d{8}T\d{6}Z\.json', r.refused[0].name)
        ref = json.loads(r.refused[0].read_text())
        assert ref['refused'] == 'preflight' and ref['preflight']['pass'] is False
        assert ref['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_RULE
        assert ref['host']['hostname'] == LABEL and ref['site_label'] == LABEL
        assert 'cluster preflight not clear' in capsys.readouterr().err
    assert fake.scan(r.d) == {}
    assert r.node_after == FAKE_HOST and TM._REAL_NODE[0] is None


# ------------------------------------------------------------------ the cap gate (PA2)

@pytest.mark.parametrize('site', ['tnas', 'necluster'])
def test_run_cap_gate_at_equality(tmp_path, monkeypatch, fake, capsys, site):
    """PA2: the cap gate keeps its arithmetic, prior + projection <= cap
    (equal passes, one ulp below refuses: exit 3, a scrubbed refusal
    record); its rule names the site's worker time, not 'the tnas wall'
    (MB8)."""
    earlier = P2T._rates_dir(tmp_path, rates=(12000.0, 3500.0))
    b = NEUT_BUDGET
    proj = (b['particles'] * b['inactive'] / 12000.0
            + b['particles'] * (b['batches'] - b['inactive']) / 3500.0)
    kw = dict(site='tnas', worker=None, env=None, build='p7b2') if site == 'tnas' else {}
    for i, (prior, cap, ok) in enumerate(((0.0, proj, True), (100.0, 100.0 + proj, True),
                                          (100.0, math.nextafter(100.0 + proj, 0.0), False))):
        r = Run(tmp_path, monkeypatch, fake, name=f'cap{i}', extra=[
            '--cap-s', repr(cap), '--prior-wall-s', repr(prior), '--project-from',
            str(earlier)], **kw)
        if ok:
            assert r.rc == 0, capsys.readouterr().err
            g = r.rec['cap_gate']
        else:
            assert r.rc == 3 and r.calls['run'] == 0 and len(r.refused) == 1
            ref = json.loads(r.refused[0].read_text())
            assert ref['refused'] == 'cap gate'
            g = ref['cap_gate']
            if site == 'necluster':
                assert fake.scan(r.d) == {}
        assert g['projection_s'] == proj and g['pass'] is ok and g['site'] == site
        assert f'the {site} worker time of the phase so far' in g['rule']
        assert 'tnas wall' not in g['rule']
    capsys.readouterr()


@pytest.mark.parametrize('site', ['tnas', 'necluster'])
@pytest.mark.parametrize('cap,prior', [('100', '0'), ('1e+9', '0'), ('0', '0'), ('1e+9', '50')])
def test_run_cap_s_without_project_from_is_refused(tmp_path, monkeypatch, fake, capsys, site,
                                                   cap, prior):
    """REV-fea24a7-01: ``eigen run --cap-s C`` without ``--project-from`` is
    exit 2 whatever C (a cap that would pass the gate on a zero projection
    included): nothing starts (no run, no run record, no refusal record), and
    the message names the missing option. With --project-from the same
    command starts (the gate tests above)."""
    kw = dict(site='tnas', worker=None, env=None, build='p7b2') if site == 'tnas' else {}
    r = Run(tmp_path, monkeypatch, fake, name='nocap', extra=['--cap-s', cap, '--prior-wall-s',
                                                              prior], **kw)
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0, err
    assert r.rec is None and r.refused == []
    assert '--cap-s needs --project-from' in err
    assert r.node_after == FAKE_HOST
    if site == 'necluster':
        assert fake.scan(r.d) == {}
    earlier = P2T._rates_dir(tmp_path, rates=(12000.0, 3500.0))
    r2 = Run(tmp_path, monkeypatch, fake, name='withcap', extra=[
        '--cap-s', '1e+9', '--prior-wall-s', '0', '--project-from', str(earlier)], **kw)
    assert r2.rc == 0 and r2.calls['run'] == 1, capsys.readouterr().err
    capsys.readouterr()


# ------------------------------------------------------------------ the OpenMC log scrub

def test_log_scrub_waits_for_a_late_pmix_line(tmp_path, monkeypatch, fake):
    """7be43c3: the MPI runtime can append '[<host>:<pid>] PMIX ERROR' lines
    after openmc exits, through a file it still holds open; the log is
    scrubbed only after it has been quiet for LOG_QUIET_S (2 s), so the
    late line is in the scrubbed log with the label (MH3: no quiet wait)."""
    def late(log):
        time.sleep(0.2)
        log.write(f'[{FAKE_HOST}:09999] PMIX ERROR: late line\n'.encode())
        log.flush()
        log.close()
    assert TM.LOG_QUIET_S == 2.0 and TM.LOG_WAIT_MAX_S == 30.0
    r = Run(tmp_path, monkeypatch, fake, quiet=2.0, writer=late)
    assert r.rc == 0
    log = (r.d / TM.B.RUN_LOG).read_text()
    assert f'[{LABEL}:09999] PMIX ERROR: late line\n' in log
    assert r.rec['log_host_names_replaced'] == 3
    assert r.rec['log_host_scrub']['waited_s'] >= 2.0
    assert fake.scan(r.d) == {}


def test_log_scrub_always_renames_the_log(tmp_path, monkeypatch, fake):
    """7be43c3: the log is rewritten by an atomic rename even when nothing
    was replaced, so a process still holding the old file writes to the
    unlinked inode only: a host name written after the scrub never reaches
    the log (MH3: no rewrite when nothing was found)."""
    def after(log):
        time.sleep(1.5)
        log.write(f'[{FAKE_HOST}:07777] PMIX ERROR: after the scrub\n'.encode())
        log.flush()
        log.close()
    r = Run(tmp_path, monkeypatch, fake, quiet=0.2, writer=after, log_lines=[RATES_LOG])
    assert r.rc == 0 and r.rec['log_host_names_replaced'] == 0
    log = (r.d / TM.B.RUN_LOG).read_text()
    assert log == RATES_LOG and fake.scan(r.d) == {}


def test_log_scrub_is_alnum_bounded_and_keeps_other_bytes(tmp_path, monkeypatch, fake):
    """7be43c3, 7f893c4: the host name is replaced where no letter or digit
    touches it (inside '[...:pid]', before '.local'), not inside a longer
    token; the account home and name become '~' likewise; the other bytes
    of the log, not UTF-8 ones included, are kept (MH3: substring)."""
    lines = [f'[{FAKE_HOST}:1] a\n', f'{FAKE_HOST}.local b\n', f'x{FAKE_HOST} c\n',
             f'{FAKE_HOST}9 d\n', f'{fake.home}/gw e\n', f'{fake.home}2/gw f\n',
             f'user {FAKE_USER.upper()}; {FAKE_USER}_tmp; x{FAKE_USER}\n']
    r = Run(tmp_path, monkeypatch, fake, log_lines=lines, tail_bytes=b'\xe9\xff tail\n')
    assert r.rc == 0
    got = (r.d / TM.B.RUN_LOG).read_bytes()
    want = (f'[{LABEL}:1] a\n{LABEL}.local b\nx{FAKE_HOST} c\n{FAKE_HOST}9 d\n~/gw e\n'
            f'{fake.home}2/gw f\nuser ~; ~_tmp; x{FAKE_USER}\n').encode() + b'\xe9\xff tail\n'
    assert got == want
    assert r.rec['log_host_scrub']['replaced'] == 2
    assert r.rec['log_host_scrub']['home_paths_replaced'] == 1


# ================================================================ 4. eigen export (PA5)

def _nec_toolrun(tmp, mp, *, seed=901, name=None, binary=None, spec_name='necluster',
                 spec_expected=None, spec_br=None, bor=None, site='necluster',
                 label='necluster worker 2') -> P2T.ToolRun:
    """A synthetic eigen run directory of a necluster run (test_tfm_msre_p2's
    ToolRun with the spec, run_info and run record of the named build)."""
    r = P2T.ToolRun(tmp, mp, seed=seed, binary=NB if binary is None else binary, name=name)

    def spec(s):
        s.update(expected_build=dict(spec_expected or NB), build_record=spec_br)
        if spec_name is None:
            s.pop('build_name', None)
        else:
            s['build_name'] = spec_name

    def run(rr):
        rr['prerun_check']['build_of_record'] = bor or {'name': 'necluster',
                                                        'expected': dict(NB), 'equal': True}
        rr.update(site=site, site_label=label, host={'hostname': label})
    _edit(r.run / TM.EIGEN_SPEC_JSON, spec)
    _edit(r.run / TM.EIGEN_RUN_JSON, run)
    return r


def test_export_of_a_necluster_run(tmp_path, monkeypatch, capsys, fake):
    """PA5: a run whose binary is its spec's named build (necluster)
    exports; the manifest records build_name, the run's site and label,
    build_record null and the E3 identities (passing); the validator opens
    it with no refusal and no warning, the chain verified (E2), the h5 copy
    equal to the npz (E4, with h5py) (ME2, ME3). The account is the fake
    one (REV-f76e7c5-01: under the runner's account its name in tmp_path,
    ``pytest-of-<account>``, was written as '~' and the chain warned)."""
    r = _nec_toolrun(tmp_path, monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    assert (m['build_name'], m['run_site'], m['run_site_label']) == (
        'necluster', 'necluster', 'necluster worker 2')
    assert 'build_record' in m and m['build_record'] is None
    assert TM.C.binary_values(m['openmc_run_binary']) == NB
    assert m['identities']['pass'] == {'a': True, 'b': True, 'c': True, 'd': True, 'all': True}
    ds = tfm.open_artifact(r.out, compare_h5=HAVE_H5PY)
    assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True
    assert ds.build == (NB['libopenmc_sha256'], NB['commit_hash_printed'])
    v = ds.checks.checks['provenance_chain']['values']
    assert v['build_name'] == 'necluster' and v['build_record'] is None
    if HAVE_H5PY:
        assert ds.checks.status('npz_equals_h5') == 'pass'


RUNNER_USER = 'qzxrunner'   # a stand-in runner account, not one of the module's fake ones


def test_guard_sees_an_export_without_a_fake_account(tmp_path, tmp_path_factory, monkeypatch,
                                                     capsys, _scrubs_on_a_fake_account):
    """REV-f76e7c5-01: the guard _scrubs_on_a_fake_account records the
    export of a necluster run made as a runner account whose name is in the
    run directory's path (CI's /tmp/pytest-of-<account>/ shape) as reads of
    an account that is not pinned; the same layout exported as the fake
    account reads only the fake account, and its chain verifies with no
    warning."""
    seen, base = _scrubs_on_a_fake_account, tmp_path_factory.getbasetemp().resolve()
    home = tmp_path / 'runner' / RUNNER_USER
    home.mkdir(parents=True)
    for k, v in (('HOME', str(home)), ('USER', RUNNER_USER), ('LOGNAME', RUNNER_USER)):
        monkeypatch.setenv(k, v)
    _nec_toolrun(tmp_path / f'pytest-of-{RUNNER_USER}' / 'a', monkeypatch).export()
    capsys.readouterr()
    assert seen and {u for _h, u in seen} == {RUNNER_USER}
    assert not any(_pinned_account(h, u, base) for h, u in seen)
    seen.clear()                # the unpinned reads were this test's probe
    Fake(tmp_path, monkeypatch)
    r = _nec_toolrun(tmp_path / f'pytest-of-{RUNNER_USER}' / 'b', monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    assert seen and all(_pinned_account(h, u, base) for h, u in seen)
    ds = tfm.open_artifact(r.out)
    assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True


def test_export_outside_home_holding_the_account_name_fails_closed(tmp_path, monkeypatch,
                                                                   capsys, fake):
    """REV-f76e7c5-01, MSRE_OPENMC_TFM (c4e2a38): a necluster run directory
    outside $HOME whose path holds the account name (CI's pytest-of-<account>
    shape, here on the fake account) is recorded with the name as '~',
    unresolvable: the export exits 0 with no trace of the fake identity, and
    its check warns provenance_chain, chain not verified, nothing refused."""
    r = _nec_toolrun(tmp_path / f'pytest-of-{FAKE_USER}', monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    want = str(tmp_path.resolve() / 'pytest-of-~' / 'tool_seed901' / 'run' / TM.B.RUN_INFO)
    assert m['run_info']['path'] == want and not Path(want).expanduser().exists()
    assert fake.scan(r.out) == {}
    ds = tfm.open_artifact(r.out)
    assert not ds.checks.refused and ds.checks.warnings == ['provenance_chain']
    assert ds.provenance['chain_verified'] is False


def test_pinned_account_needs_the_fake_home_below_the_basetemp(tmp_path, tmp_path_factory):
    """REV-c9b58f5-01 (mutant V5): the guard's judge _pinned_account takes a
    fake name only with its own home ``.../home/<name>`` below the pytest
    base temporary directory, judged where the home resolves: not with a
    home in another directory, another name's home, a home outside the base,
    or a home symlinked out of ``.../home/<name>``."""
    base, t = tmp_path_factory.getbasetemp().resolve(), tmp_path.resolve()
    assert _pinned_account(str(t / 'home' / FAKE_USER), FAKE_USER, base)
    assert _pinned_account(str(t / 'home' / OTHER_USER), OTHER_USER, base)
    link = t / 'lnk' / 'home' / FAKE_USER
    link.parent.mkdir(parents=True)
    (t / 'vol7').mkdir()
    link.symlink_to(t / 'vol7', target_is_directory=True)
    for home in (t / 'gw' / FAKE_USER, t / 'home' / OTHER_USER,
                 base.parent / 'home' / FAKE_USER, link):
        assert not _pinned_account(str(home), FAKE_USER, base), home


def _symlinked_home(tmp: Path, mp, target: str) -> tuple:
    """The fake account FAKE_USER (USER, LOGNAME; host FAKE_HOST, as Fake)
    with $HOME the symlink ``tmp/home/FAKE_USER`` to the directory
    ``tmp/<target>``; returns (link, resolved target)."""
    real = Path(tmp).resolve() / target
    real.mkdir(parents=True)
    link = Path(tmp) / 'home' / FAKE_USER
    link.parent.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    for k, v in (('HOME', str(link)), ('USER', FAKE_USER), ('LOGNAME', FAKE_USER)):
        mp.setenv(k, v)
    mp.setattr(platform, 'node', lambda: FAKE_HOST)
    return link, real


def _fake_identity_files(d: Path) -> list:
    """Files below d holding FAKE_HOST, or FAKE_USER in any case (either
    spelling of a symlinked fake home holds the name or is pinned by the
    test itself)."""
    return [str(p) for p in sorted(Path(d).rglob('*')) if p.is_file()
            and (FAKE_HOST in (s := p.read_bytes().decode('latin-1')) or FAKE_USER in s.lower())]


def test_export_under_a_symlinked_home_records_the_real_home_path_known_gap(
        tmp_path, monkeypatch, capsys, _scrubs_on_a_fake_account):
    """KNOWN GAP, pinned as current behaviour and not a guarantee (backlog
    2026-10-20, TASK-20261012-04 P3a identity policy; REV-f06c3e0-01;
    MSRE_OPENMC_TFM, f06c3e0): the export records the resolved run
    directory, while the scrub matches $HOME as spelled, so under a
    symlinked $HOME whose target holds no account name the real home path
    is recorded unscrubbed, and the chain verifies with no warning. The
    account name and the host are still absent. Retarget this test when the
    gap is closed (the resolved home scrubbed too, or such a worker
    refused). Its scrubs read the fake account with this symlinked home,
    which resolves outside ``.../home/<name>``: checked and cleared here
    (REV-c9b58f5-01, mutant V7)."""
    seen = _scrubs_on_a_fake_account
    link, real = _symlinked_home(tmp_path, monkeypatch, 'vol7')
    r = _nec_toolrun(link / 'gw', monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    assert m['run_info']['path'] == str(real / 'gw' / 'tool_seed901' / 'run' / TM.B.RUN_INFO)
    assert _fake_identity_files(r.out) == []
    ds = tfm.open_artifact(r.out)
    assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True
    assert seen and set(seen) == {(str(link), FAKE_USER)}
    seen.clear()                # the fake account's reads, judged above


def test_export_under_a_symlinked_home_holding_the_account_name_fails_closed(
        tmp_path, monkeypatch, capsys):
    """REV-c9b58f5-01 (mutant V7), MSRE_OPENMC_TFM (f06c3e0): under a
    symlinked $HOME whose target holds the account name, the export records
    the resolved run directory with the name as '~', unresolvable: it exits
    0 with no trace of the fake identity, and its check warns
    provenance_chain, chain not verified, nothing refused (as for a run
    directory outside $HOME holding the name). Current behaviour: a scrub of
    the resolved home (the known gap's fix) would change this record too."""
    link, real = _symlinked_home(tmp_path, monkeypatch, f'store/home/{FAKE_USER}')
    r = _nec_toolrun(link / 'gw', monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    want = str(real.parent / '~' / 'gw' / 'tool_seed901' / 'run' / TM.B.RUN_INFO)
    assert m['run_info']['path'] == want and not Path(want).expanduser().exists()
    assert _fake_identity_files(r.out) == []
    ds = tfm.open_artifact(r.out)
    assert not ds.checks.refused and ds.checks.warnings == ['provenance_chain']
    assert ds.provenance['chain_verified'] is False


def test_export_of_a_p2_and_a_tnas_run(tmp_path, monkeypatch, capsys):
    """PA5: a P2 run (no build_name, no site) exports as p7b2 with run_site
    null; a P3a tnas run records run_site tnas; both validate as before."""
    r = P2T.ToolRun(tmp_path, monkeypatch, seed=901)
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    assert (m['build_name'], m['run_site'], m['run_site_label']) == ('p7b2', None, None)
    assert m['build_record']['sha256'] == O1_BUILD_RECORD
    r2 = P2T.ToolRun(tmp_path, monkeypatch, seed=902)
    _edit(r2.run / TM.EIGEN_RUN_JSON, lambda rr: (rr.update(site='tnas', site_label='tnas'),
                                                  rr['prerun_check'].update(build_of_record={
                                                      'name': 'p7b2', 'expected': dict(O1),
                                                      'equal': True})))
    assert r2.export() == 0, capsys.readouterr().err
    m2 = json.loads((r2.out / 'manifest.json').read_text())
    assert (m2['build_name'], m2['run_site'], m2['run_site_label']) == ('p7b2', 'tnas', 'tnas')
    for out in (r.out, r2.out):
        ds = tfm.open_artifact(out)
        assert not ds.checks.refused and not ds.checks.warnings


@pytest.mark.parametrize('case,why', [
    ('necluster spec, O1 binary', "is not the build of record 'necluster'"),
    ('necluster spec with a build record', 'has the build record'),
    ('necluster spec, run record on p7b2', "pre-run check"),
    ('necluster spec, run record not equal', "pre-run check"),
    ('necluster spec expecting O1', "not the named build 'necluster'"),
    ('p7b2 spec, necluster binary', "is not the build of record 'p7b2'"),
    ('spec of an unknown build', "not one of")])
def test_export_refusals(tmp_path, monkeypatch, capsys, case, why, fake):
    """PA5, PA10: eigen export refuses (exit 2, no manifest) a run whose
    binary is not its spec's named build (a necluster spec with O1's
    binary, and the reverse), a necluster spec with a build record, a run
    record whose pre-run check is on another build or not equal, a spec
    expecting another build than its name (ME1, ME3)."""
    kw = {'necluster spec, O1 binary': dict(binary=O1),
          'necluster spec with a build record': dict(spec_br={'path': '/x.json',
                                                               'sha256': O1_BUILD_RECORD}),
          'necluster spec, run record on p7b2': dict(bor={'name': 'p7b2', 'expected': dict(O1),
                                                          'equal': True}),
          'necluster spec, run record not equal': dict(bor={'name': 'necluster',
                                                            'expected': dict(NB),
                                                            'equal': False}),
          'necluster spec expecting O1': dict(spec_expected=O1),
          'p7b2 spec, necluster binary': dict(spec_name=None, spec_expected=O1,
                                              spec_br={'path': '/x.json',
                                                       'sha256': O1_BUILD_RECORD},
                                              bor={'equal': True}),
          'spec of an unknown build': dict(spec_name='xbuild')}[case]
    r = _nec_toolrun(tmp_path, monkeypatch, **kw)
    assert r.export() == 2
    assert why in capsys.readouterr().err
    assert not (r.out / 'manifest.json').exists()


def test_export_necluster_manifest_is_scrubbed_and_verifies(tmp_path, monkeypatch, capsys):
    """7f893c4: the export of a necluster run writes the account home and
    name as '~' in its manifest and printed path; the validator expands
    '~', so on the machine that wrote it the chain still verifies; a tnas
    export under the same home keeps its absolute paths."""
    fk = Fake(tmp_path, monkeypatch)
    r = _nec_toolrun(fk.home / 'gw', monkeypatch)
    assert r.export() == 0
    out = json.loads(capsys.readouterr().out)
    assert out['export'] == '~/gw/tool_seed901/export'
    text = (r.out / 'manifest.json').read_text()
    assert fk.leaks(text) == [] and '"~/gw/tool_seed901/run/run_info.json"' in text
    ds = tfm.open_artifact(r.out)
    assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True
    t = P2T.ToolRun(fk.home / 'gw', monkeypatch, seed=902)
    _edit(t.run / TM.EIGEN_RUN_JSON, lambda rr: rr.update(site='tnas', site_label='tnas'))
    assert t.export() == 0
    assert str(fk.home) in (t.out / 'manifest.json').read_text()
    capsys.readouterr()


# ================================================================ 5. analyze (PA6)

LIBS_A = [{'name': 'libopenmc.so', 'path': '~/p/lib/libopenmc.so',
           'resolved': '~/p/lib/libopenmc.so', 'sha256': 'c' * 64},
          {'name': 'libhdf5.so.200', 'path': '/usr/lib64/libhdf5.so.200',
           'resolved': '/usr/lib64/libhdf5.so.200.1.0', 'sha256': 'd' * 64}]


def _host_run(site='necluster', label='necluster worker 1', env_sha='e' * 64, host_equal=True,
              libs='A', hostname=None, env=True) -> dict:
    r = {'site': site, 'site_label': label,
         'host': {'hostname': label if hostname is None else hostname}}
    if libs is not None:
        r['runtime_libraries'] = {'libraries': copy.deepcopy(LIBS_A) if libs == 'A' else libs}
    if site == 'necluster' and env:
        r['env_record'] = {'path': '~/gw/env.json', 'sha256': env_sha, 'host_equal': host_equal}
    return r


def _libs_other(i, k, v):
    x = copy.deepcopy(LIBS_A)
    x[i][k] = v
    return x


SAME_HOST_CASES = {   # case -> (run a, run b, pass)
    'necluster, one worker': ({}, {}, True),
    'necluster, other workers': ({}, dict(label='necluster worker 2'), False),
    'necluster, other env records': ({}, dict(env_sha='f' * 64), False),
    'necluster, env record not of the host (a)': (dict(host_equal=False), {}, False),
    'necluster, env record not of the host (b)': ({}, dict(host_equal=False), False),
    'necluster, no env record (b)': ({}, dict(env=False), False),
    'necluster, a library sha256 differs': ({}, dict(libs=_libs_other(1, 'sha256', 'e' * 64)),
                                            False),
    'necluster, a library path differs': ({}, dict(libs=_libs_other(1, 'resolved', '/x.so')),
                                          False),
    'necluster, no runtime libraries': (dict(libs=None), dict(libs=None), False),
    'necluster, empty runtime libraries': (dict(libs=[]), dict(libs=[]), False),
    'tnas, one host': (dict(site='tnas', label='tnas', hostname=FAKE_HOST),
                       dict(site='tnas', label='tnas', hostname=FAKE_HOST), True),
    'tnas, other hosts': (dict(site='tnas', label='tnas', hostname=FAKE_HOST),
                          dict(site='tnas', label='tnas', hostname='otherhost-k2q'), False),
    'tnas, empty host names': (dict(site='tnas', label='tnas', hostname=''),
                               dict(site='tnas', label='tnas', hostname=''), False),
    'tnas, libraries differ': (dict(site='tnas', label='tnas', hostname=FAKE_HOST),
                               dict(site='tnas', label='tnas', hostname=FAKE_HOST,
                                    libs=_libs_other(0, 'sha256', 'e' * 64)), False),
    'tnas and pre-P3a': (dict(site='tnas', label='tnas', hostname=FAKE_HOST),
                         dict(site=None, label=None, hostname=FAKE_HOST), False),
    'pre-P3a records (no libraries)': (dict(site=None, label=None, hostname=FAKE_HOST,
                                            libs=None),
                                       dict(site=None, label=None, hostname=FAKE_HOST,
                                            libs=None), False),
    'necluster and tnas': ({}, dict(site='tnas', label='tnas',
                                    hostname='necluster worker 1'), False),
}


@pytest.mark.parametrize('case', list(SAME_HOST_CASES))
def test_same_host(case):
    """PA6: R2's same host: equal non-empty runtime libraries (every name,
    path, resolved path and sha256) and one host: for necluster equal
    worker labels, one env record (sha256) and each run's env-record host
    check true; for tnas (and pre-P3a records) equal sites and equal
    non-empty host names. The result names no host (MF3, MF4, MH5)."""
    ka, kb, ok = SAME_HOST_CASES[case]
    got = TM._same_host(_host_run(**ka), _host_run(**kb))
    assert got['pass'] is ok, got
    assert FAKE_HOST not in json.dumps(got) and 'otherhost' not in json.dumps(got)
    if case == 'necluster, other env records':
        assert got['runtime_libraries_equal'] is True and got['host_equal'] is False
    if case == 'pre-P3a records (no libraries)':
        assert got['host_equal'] is True and got['runtime_libraries_equal'] is False


def _nec_pair(tmp: Path, *, b=None, rep=('necluster', NB), a_name='necluster',
              b_name='necluster', b_binary=None):
    """A neutrality pair of necluster runs (test_tfm_msre_p2's fake
    statepoints) with the run records of P3a: (a) full, (b) IFP only."""
    b = b or {}
    out = []
    for lab, tally_set, name, binary, kw in (('a', 'full', a_name, NB, {}),
                                             ('b', 'ifp', b_name, b_binary or NB, b)):
        d = P2T._neutrality_run(tmp / lab, tally_set, P2T._bank(), build=binary)
        _edit(d / TM.EIGEN_SPEC_JSON, lambda s, n=name: s.update(build_name=n) if n else None)
        _edit(d / TM.EIGEN_RUN_JSON, lambda rr, kw=kw: rr.update(_host_run(**kw)))
        out.append(d)
    reps = [{'binary': P2T.binary_record(rep[1]), 'export': 'replica', 'build_name': rep[0]}]
    return out[0], out[1], reps


NEC_PAIR_CASES = {   # case -> (_nec_pair kwargs, passes)
    'one worker': ({}, True),
    'other workers': (dict(b=dict(label='necluster worker 4')), False),
    'other env records': (dict(b=dict(env_sha='f' * 64)), False),
    'runtime libraries differ': (dict(b=dict(libs=_libs_other(0, 'sha256', 'e' * 64))), False),
    'a replica of p7b2': (dict(rep=('p7b2', O1)), False),
    'a replica named p7b2 with the necluster values': (dict(rep=('p7b2', NB)), False),
    'run b of p7b2': (dict(b_name=None, b_binary=O1), False),
    'run b named p7b2 with the necluster binary': (dict(b_name=None), False),
}


@needs_h5py
@pytest.mark.parametrize('case', list(NEC_PAIR_CASES))
def test_neutrality_gate_on_necluster_runs(tmp_path, case):
    """PA6, card P3 R2 as amended: the pair (and every replica) of one named
    build, both runs on one worker (same label, same env record, equal
    runtime libraries); the gate records the build name, the replica
    builds' names and the same-host components (MF1-MF3, MH5)."""
    kw, ok = NEC_PAIR_CASES[case]
    a, b, reps = _nec_pair(tmp_path, **kw)
    g = TM.neutrality_gate(a, b, reps)
    assert g['pass'] is ok, g
    if ok:
        assert g['same_host'] is True and g['build_name'] == 'necluster'
        assert g['same_host_detail']['site_labels'] == ['necluster worker 1'] * 2
        assert [x['name'] for x in g['replica_builds']] == ['necluster'] * 3
        assert g['builds_of_record'] is True
    if case in ('other workers', 'other env records', 'runtime libraries differ'):
        assert g['same_host'] is False and g['builds_of_record'] is True


# ---------------------------------------------------------------- analyze on synthetic exports

def _arrays(seed):
    """test_tfm_msre_p2's model arrays; a production seed (1-5) takes the
    arrays of seed 900 + seed (the model's replica spread is defined above
    900)."""
    return None if seed > 900 else P2T.model(900 + seed)[2]


def nec_export(tmp, *, seed=901, name=None, label='necluster worker 1', h5=False,
               budget_name='pilot', of_record=True) -> P2T.Export:
    """A synthetic TFM-MSRE export of a necluster run (test_tfm_msre_p2's
    make_export with the build, spec, run record and manifest of P3a)."""
    e = P2T.make_export(tmp, seed=seed, name=name, build=NB, h5=h5, arrays=_arrays(seed))
    e.edit_run_file('msre_eigen_spec.json', lambda s: s.update(build_name='necluster',
                                                               build_record=None), 'spec')
    e.edit_run_file('msre_eigen_run.json', lambda r: (
        r['prerun_check'].update(build_of_record={'name': 'necluster', 'expected': dict(NB),
                                                  'equal': True}),
        r.update(site='necluster', site_label=label)), 'run_record')
    e.edit(lambda m: m.update(build_name='necluster', build_record=None, run_site='necluster',
                              run_site_label=label, budget_name=budget_name,
                              of_record=of_record))
    return e


def p7b2_export(tmp, *, seed=901, name=None, budget_name='pilot', of_record=True):
    e = P2T.make_export(tmp, seed=seed, name=name, arrays=_arrays(seed))
    e.edit(lambda m: m.update(budget_name=budget_name, of_record=of_record))
    return e


def _vals(seeds, ks) -> dict:
    """Replica values: R3 and R4 at z = 0 (TFM = IFP per replica, with a
    spread), Lambda C2/C1 = 1.004, prompt k spread, k_combined ks."""
    out = {}
    for i, (s, k) in enumerate(zip(seeds, ks)):
        b, lam = 0.00650 + 2e-6 * i, 3.20e-4 + 1e-7 * i
        out[s] = {'beta_IFP': b, 'lambda_IFP': lam, 'beta_C2': b, 'beta_C1': b,
                  'lambda_C2': lam, 'lambda_C1': lam / 1.004, 'k_p': 0.9846 + 1e-4 * i, 'k': k}
    return out


class Analyze:
    """``eigen analyze`` on synthetic exports with controlled replica values
    (replica_record stubbed; k_combined per seed), an optional stand-in
    neutrality gate (pass, of_record, both runs of the replicas' build
    unless runs_build is given) or a real pair, and an optional stand-in P1
    baseline record (BASELINE_SHA256 patched)."""

    def __init__(self, tmp, mp, *, seeds=(901, 902), ks=(0.9912, 0.9914), build='necluster',
                 baseline='card', i5=None, neutrality='stub', neut_of_record=False,
                 runs_build=None, budget_name='pilot', of_record=True, base=None, extra=(),
                 exports=None, out='gates'):
        tmp = Path(tmp)
        base = Path(base or tmp)
        if exports is None:
            mk = nec_export if build == 'necluster' else p7b2_export
            exports = [mk(base, seed=s, budget_name=budget_name, of_record=of_record)
                       for s in seeds]
        self.exports = exports
        self.values = _vals([e.m()['budget']['seed'] for e in exports], ks)

        def rr(ds, n):
            r = P2T._stub_record(ds, self.values)
            r['k_combined'] = self.values[ds.seed]['k']
            return r
        mp.setattr(TM, 'replica_record', rr)
        mp.setattr(TM.C, 'build_record_pins', lambda p: dict(
            O1, build_record={'path': str(tmp / 'no_build_record.json'),
                              'sha256': O1_BUILD_RECORD}))
        argv = ['eigen', 'analyze', *[str(e.root) for e in exports], '--out-dir',
                str(tmp / out)]
        if neutrality == 'stub':
            rb_name, rb_vals = runs_build or (build, NAMED[build])

            def neut(a, b, replica_builds):
                rb = [{'name': rb_name, 'executable_sha256': rb_vals['executable_sha256'],
                       'libopenmc_sha256': rb_vals['libopenmc_sha256'],
                       'commit_printed': rb_vals['commit_hash_printed'], 'what': w}
                      for w in ('a', 'b')]
                rb += [{'name': x['build_name'],
                        **{k if k != 'commit_hash_printed' else 'commit_printed': v
                           for k, v in TM.C.binary_values(x['binary']).items()},
                        'what': x['export']} for x in replica_builds]
                return {'pass': True, 'replica_builds': rb, 'same_host': True,
                        'reference_statepoint_sha256': 'r' * 64,
                        'relative_differences': {'k_combined': 0.0},
                        'of_record': neut_of_record,
                        'runs': {lab: {'run_dir': lab, 'build_name': rb_name,
                                       'build': dict(rb_vals)} for lab in 'ab'}}
            mp.setattr(TM, 'neutrality_gate', neut)
            argv += ['--neutrality', str(tmp / 'run_a'), str(tmp / 'run_b')]
        elif neutrality is not None:
            argv += ['--neutrality', str(neutrality[0]), str(neutrality[1])]
        if baseline is not None:
            p = tmp / 'baseline_record.json'
            brec = (P2T.stub_baseline_record((0.98463880, 0.00022002), i5=i5)
                    if baseline == 'card' else baseline)
            sha = write_json(p, brec)
            mp.setattr(TM, 'BASELINE_SHA256', sha)
            argv += ['--baseline-record', str(p)]
        self.rc = TM.main(argv + list(extra))
        self.d = tmp / out
        ok = self.rc == 0
        self.gates = json.loads((self.d / 'analysis' / 'gates.json').read_text()) if ok else None
        self.analysis = (json.loads((self.d / 'analysis' / 'analysis.json').read_text())
                         if ok else None)
        self.man = json.loads((self.d / 'manifest.json').read_text()) if ok else None


def test_analyze_necluster_gate_record(tmp_path, monkeypatch, capsys, fake):
    """PA6, PA7: necluster replicas, a passing neutrality pair of that build
    and the baseline record: the gate record's build is {name necluster,
    Z1's values}, build_record null, gate_summary carries XB1_k_vs_I5 true;
    load_gate_record accepts it with only the of_record warning (no build
    record is checked for necluster), pins both exports and covers the
    necluster build (MF5, MF7, MV12)."""
    a = Analyze(tmp_path, monkeypatch)
    assert a.rc == 0, capsys.readouterr().err
    m = a.man
    assert m['build'] == {'name': 'necluster', 'executable_sha256': NB['executable_sha256'],
                          'libopenmc_sha256': NB['libopenmc_sha256'],
                          'commit_printed': NB['commit_hash_printed']}
    assert 'build_record' in m and m['build_record'] is None
    assert m['gate_summary'] == {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                                 'R4_refinement': True, 'R5_k': None, 'R6_prompt_k': None,
                                 'XB1_k_vs_I5': True}
    assert a.analysis['build_name'] == 'necluster'
    gr = V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    assert gr.record.refusals == [] and gr.record.warnings == ['gate_record_of_record']
    chk = gr.record.checks['gate_record_build_record']
    assert chk['status'] == 'pass' and chk['values'] == {'recorded': None,
                                                         'build_name': 'necluster'}
    assert gr.record.checks['gate_record_pass']['values']['required'] == list(
        V.GATES_MSRE_REQUIRED_NECLUSTER)
    assert gr.covers_build((NB['libopenmc_sha256'], NB['commit_hash_printed']))
    assert not gr.covers_build((O1['libopenmc_sha256'], O1['commit_hash_printed']))
    assert all(gr.pins(e.open()) for e in a.exports)
    assert '| XB1_k_vs_I5 | z = ' in (a.d / 'analysis' / 'analysis.md').read_text()
    capsys.readouterr()


@pytest.mark.parametrize('case', ['p7b2 and necluster replicas', 'necluster neutrality runs '
                                  'for p7b2 replicas', 'p7b2 neutrality runs for necluster '
                                  'replicas', 'a build record beside necluster replicas'])
def test_analyze_refuses_more_than_one_build(tmp_path, monkeypatch, capsys, case, fake):
    """PA6, PA10: every replica and both neutrality runs of one named build,
    and no --build-record beside necluster replicas: exit 2, no gate record
    (MF1, MF2)."""
    if case == 'p7b2 and necluster replicas':
        ex = [p7b2_export(tmp_path, seed=901), nec_export(tmp_path, seed=902)]
        a = Analyze(tmp_path, monkeypatch, exports=ex)
    elif case.startswith('necluster neutrality'):
        a = Analyze(tmp_path, monkeypatch, build='p7b2', runs_build=('necluster', NB))
    elif case.startswith('p7b2 neutrality'):
        a = Analyze(tmp_path, monkeypatch, runs_build=('p7b2', O1))
    else:
        br = tmp_path / 'br.json'
        br.write_text('{}\n')
        a = Analyze(tmp_path, monkeypatch, extra=['--build-record', str(br)])
    assert a.rc == 2
    assert not (tmp_path / 'gates' / 'manifest.json').exists()
    capsys.readouterr()


class _RS:
    def to_dict(self):
        return {'stub': True}


def test_analyze_own_one_build_check(tmp_path, monkeypatch, capsys, fake):
    """PA6: the tool's own one-build rule (the validator's replica-set check
    stubbed to accept): replicas of two builds, or of a build name whose
    values are another build's, exit 2 (MF1)."""
    monkeypatch.setattr(tfm, 'check_replicas', lambda dss, **k: _RS())
    ex = [p7b2_export(tmp_path, seed=901), nec_export(tmp_path, seed=902)]
    a = Analyze(tmp_path, monkeypatch, exports=ex)
    assert a.rc == 2 and 'more than one build' in capsys.readouterr().err
    # exports named p7b2 with the necluster values (opened without refusing:
    # the validator's chain would refuse them first)
    e1, e2 = nec_export(tmp_path, seed=903), nec_export(tmp_path, seed=904)
    for e in (e1, e2):
        e.edit(lambda m: m.update(build_name='p7b2'))
    real_open = tfm.open_artifact
    monkeypatch.setattr(tfm, 'open_artifact',
                        lambda root, **k: real_open(root, **dict(k, strict=False)))
    a = Analyze(tmp_path, monkeypatch, exports=[e1, e2], out='gates2')
    assert a.rc == 2 and 'not a named build' in capsys.readouterr().err


@pytest.mark.parametrize('case', ['necluster', 'p7b2'])
def test_analyze_r6_names_both_sides(tmp_path, monkeypatch, capsys, case, fake):
    """PA6, card R6 as amended: R6 records both sides' builds and sites (the
    TFM's named build and the replicas' site labels; I6's build from the
    baseline record, named p7b2, tnas) and whether it is cross-build; XB1
    records the same sides (MF8)."""
    a = Analyze(tmp_path, monkeypatch, build=case)
    assert a.rc == 0, capsys.readouterr().err
    r6 = a.gates['R6_prompt_k']
    sites = ['necluster worker 1'] if case == 'necluster' else [None]
    tfm_side = {'build': dict(NAMED[case], name=case), 'sites': sites}
    i6 = {'build': dict(O1, name='p7b2'), 'sites': ['tnas']}
    assert r6['sides'] == {'TFM': tfm_side, 'I6': i6}
    assert r6['cross_build'] is (case == 'necluster')
    assert a.gates['XB1_k_vs_I5']['sides'] == {'P3': tfm_side, 'I5': i6}


def _xb1_hand(ks, k5, sd5) -> float:
    m = statistics.fmean(ks)
    se = statistics.stdev(ks) / math.sqrt(len(ks))
    return abs(m - k5) / math.sqrt(se * se + sd5 * sd5)


SPREAD = (-2e-4, -1e-4, 0.0, 1e-4, 2e-4)
K5, SD5 = P2T.I5_CARD['k_combined']


def _ks_at(z) -> tuple:
    """Five replica k values whose XB1 z against the card's I5 is about z."""
    se = statistics.stdev(SPREAD) / math.sqrt(5)
    sig = math.hypot(se, SD5)
    return tuple(K5 + z * sig + s for s in SPREAD)


@pytest.mark.parametrize('z,ok,reading', [(1.0, True, 'consistent'),
                                          (2.5, True, 'recorded (2 < z <= 3)'),
                                          (4.0, False, 'not consistent (z > 3)'),
                                          (-4.0, False, 'not consistent (z > 3)')])
def test_analyze_xb1_against_a_hand_computation(tmp_path, monkeypatch, capsys, z, ok, reading,
                                               fake):
    """PA6, 4.3 XB1: z = |kbar_P3 - k_I5| / sqrt(se_P3^2 + sd_I5^2), se_P3 the
    replica sd (ddof 1) / sqrt(5), against this module's computation; z <=
    2 consistent, 2 < z <= 3 recorded with its cause hypotheses, z > 3 false
    in the gate summary, a replica mean below I5 as above it (|.|; test
    author's mutant OM2); far from both thresholds (MF6)."""
    ks = _ks_at(z)
    want = _xb1_hand(ks, K5, SD5)
    assert abs(want - abs(z)) < 1e-6
    a = Analyze(tmp_path, monkeypatch, seeds=(1, 2, 3, 4, 5), ks=ks)
    assert a.rc == 0, capsys.readouterr().err
    x = a.gates['XB1_k_vs_I5']
    assert math.isclose(x['z'], want, rel_tol=1e-12)
    assert math.isclose(x['se_P3'], statistics.stdev(ks) / math.sqrt(5), rel_tol=1e-12)
    assert (x['k_I5'], x['sd_I5'], x['n_replicas']) == (K5, SD5, 5)
    assert math.isclose(x['k_P3_mean'], statistics.fmean(ks), rel_tol=1e-15)
    assert x['evaluated'] is True and x['pass'] is ok and x['reading'].startswith(reading)
    assert (x['limit'], x['consistent_at']) == (XB1_STOP, XB1_CONSISTENT)
    if z == 2.5:
        assert '4 degrees of freedom' in x['reading'] and 'build' in x['reading']
    assert a.man['gate_summary']['XB1_k_vs_I5'] is ok
    if not ok:
        with pytest.raises(tfm.TFMDataError) as exc:
            V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
        assert 'gate_record_pass' in exc.value.record.refusals
    capsys.readouterr()


def _agg(mean, se, n=4) -> dict:
    return {'mean': mean, 'se': se, 'sd': se * math.sqrt(n), 'n': n}


def _xb_brec(k5, sd5) -> dict:
    return {'I5': {'values': {'k_combined': [k5, sd5], 'beta_eff': 0.0068,
                              'lambda_eff_s': 3.2e-4,
                              'ifp_sd_first_order': {'beta_eff': 6e-5, 'lambda_eff_s': 2e-7},
                              'pins': {'build': {'got': dict(O1)}}}}}


U = 2.0 ** -12


@pytest.mark.parametrize('diff,ok,reading', [
    (15 * U, True, 'recorded'), (math.nextafter(0.75 + 15 * U, 1.0) - 0.75, False, 'not'),
    (10 * U, True, 'consistent'), (math.nextafter(0.75 + 10 * U, 1.0) - 0.75, True,
                                   'recorded'), (0.0, True, 'consistent')])
def test_xb1_thresholds_exactly(diff, ok, reading):
    """4.3 XB1 at its thresholds, on dyadic numbers where every step is
    exact (se = 3 u, sd_I5 = 4 u, sigma = 5 u, u = 2^-12): z = 3 is true
    ('recorded'), the next double above false; z = 2 'consistent', the next
    double above 'recorded'; se is the aggregate's standard error, not its
    sd (MF6: z < 3, se = sd, sd_I5 = se, the reading thresholds)."""
    k5 = 0.75
    agg = {'k_combined': _agg(k5 + diff, 3 * U), 'beta_IFP': _agg(0.0068, 1e-5),
           'lambda_IFP_s': _agg(3.2e-4, 1e-7)}
    x1, x2 = TM.cross_build_checks(agg, _xb_brec(k5, 4 * U), 4, {'build': {}, 'sites': []})
    assert x1['sigma'] == 5 * U and x1['difference'] == diff
    z = diff / (5 * U)
    assert x1['z'] == z and x1['pass'] is ok and x1['reading'].startswith(reading)
    assert x1['evaluated'] is True and x2['pass'] is None and x2['reported'] is True


def test_xb1_not_evaluated_without_a_spread():
    """4.3 XB1: fewer than two replicas (no standard error): not evaluated,
    pass null (MF7)."""
    agg = {'k_combined': {'mean': 0.99, 'se': None, 'sd': None, 'n': 1},
           'beta_IFP': {'mean': 0.0068, 'se': None}, 'lambda_IFP_s': {'mean': 3.2e-4, 'se': None}}
    x1, _ = TM.cross_build_checks(agg, _xb_brec(0.99, 1e-4), 1, {})
    assert x1['evaluated'] is False and x1['pass'] is None and x1['z'] is None


def test_xb2_reported_values(tmp_path, monkeypatch, capsys, fake):
    """4.3 XB2 (reported, pass null): the same z for IFP beta_eff and
    Lambda_eff against I5's first-order sd, and k against X6 and each P2
    pilot replica, against this module's computation."""
    a = Analyze(tmp_path, monkeypatch, seeds=(1, 2, 3, 4, 5), ks=_ks_at(1.0))
    assert a.rc == 0, capsys.readouterr().err
    x2 = a.gates['XB2_reported']
    assert x2['reported'] is True and x2['pass'] is None
    vals = [a.values[s] for s in sorted(a.values)]
    i5 = P2T.I5_CARD
    for key, q, ref, sd in (('beta_IFP_vs_I5', 'beta_IFP', i5['beta_eff'],
                             i5['ifp_sd_first_order']['beta_eff']),
                            ('lambda_IFP_vs_I5', 'lambda_IFP', i5['lambda_eff_s'],
                             i5['ifp_sd_first_order']['lambda_eff_s'])):
        xs = [v[q] for v in vals]
        assert math.isclose(x2[key]['z'], _xb1_hand(xs, ref, sd), rel_tol=1e-12), key
        assert (x2[key]['ref'], x2[key]['sd_ref']) == (ref, sd)
    ks = [v['k'] for v in vals]
    assert math.isclose(x2['k_vs_X6']['z'], _xb1_hand(ks, *X6), rel_tol=1e-12)
    assert (x2['k_vs_X6']['ref'], x2['k_vs_X6']['sd_ref']) == X6
    assert set(x2['k_vs_P2_pilot']) == {'901', '902'}
    for s, v in TM.P2_PILOT_K.items():
        assert math.isclose(x2['k_vs_P2_pilot'][str(s)]['z'], _xb1_hand(ks, *v['k_combined']),
                            rel_tol=1e-12)


def test_analyze_without_baseline_xb1_is_not_evaluated(tmp_path, monkeypatch, capsys, fake):
    """PA6: without --baseline-record XB1 is not evaluated (summary null),
    so the gate record is not of record even when the replicas and the pair
    are; a necluster record then fails load_gate_record (XB1 required);
    with the baseline the same set is of record (MF7, MV12)."""
    kw = dict(seeds=(1, 2, 3, 4, 5), ks=_ks_at(0.5), budget_name='production',
              neut_of_record=True)
    a = Analyze(tmp_path, monkeypatch, baseline=None, **kw)
    assert a.rc == 0, capsys.readouterr().err
    assert a.gates['XB1_k_vs_I5'] == {'evaluated': False, 'pass': None, 'summary': None,
                                      'reading': 'not evaluated (no --baseline-record)'}
    assert a.man['gate_summary']['XB1_k_vs_I5'] is None and a.man['of_record'] is False
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    assert exc.value.record.refusals == ['gate_record_pass']
    assert "['XB1_k_vs_I5']" in exc.value.record.checks['gate_record_pass']['detail']
    b = Analyze(tmp_path / 'b', monkeypatch, **kw)
    assert b.rc == 0 and b.man['of_record'] is True and b.analysis['of_record'] is True
    gr = V.load_gate_record(b.d, sha256(b.d / 'manifest.json'))
    assert gr.record.refusals == [] and gr.record.warnings == []
    capsys.readouterr()


@needs_h5py
def test_analyze_with_a_real_necluster_pair(tmp_path, monkeypatch, capsys, fake):
    """PA6 end to end: the real neutrality gate on a fake necluster pair (one
    worker) passes and the record loads; the pair on two workers fails R2
    (same_host) and the record is refused; a p7b2 pair beside necluster
    replicas is refused at analyze (exit 2) (MF2, MF3)."""
    a_run, b_run, _ = _nec_pair(tmp_path / 'pair')
    a = Analyze(tmp_path, monkeypatch, neutrality=(a_run, b_run))
    assert a.rc == 0, capsys.readouterr().err
    g = a.gates['R2_neutrality']
    assert g['pass'] is True and g['same_host'] is True and g['build_name'] == 'necluster'
    V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    a2, b2, _ = _nec_pair(tmp_path / 'pair2', b=dict(label='necluster worker 5'))
    a = Analyze(tmp_path / 'x', monkeypatch, neutrality=(a2, b2), base=tmp_path / 'x')
    assert a.rc == 0 and a.gates['R2_neutrality']['pass'] is False
    assert a.gates['R2_neutrality']['same_host'] is False
    with pytest.raises(tfm.TFMDataError, match='gate_record_pass'):
        V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    a3, b3, _ = _nec_pair(tmp_path / 'pair3', a_name=None, b_name=None, b_binary=O1)
    _edit(a3 / 'run_info.json', lambda ri: ri.update(openmc_binary=P2T.binary_record(O1)))
    a = Analyze(tmp_path / 'y', monkeypatch, neutrality=(a3, b3), base=tmp_path / 'y')
    assert a.rc == 2 and 'neutrality run (a)' in capsys.readouterr().err


def test_analyze_necluster_outputs_are_scrubbed(tmp_path, monkeypatch, capsys):
    """7f893c4: analyze of necluster replicas writes the account home and
    name as '~' in analysis/ and the gate record (which still loads); a
    p7b2 analyze keeps its paths."""
    fk = Fake(tmp_path, monkeypatch)
    a = Analyze(fk.home / 'g', monkeypatch, base=fk.home / 'g')
    assert a.rc == 0
    assert json.loads(capsys.readouterr().out)['gate_record'] == '~/g/gates/manifest.json'
    assert fk.scan(a.d) == {}
    assert all(k.startswith('~/g/') for k in a.man['inputs']['exports'])
    V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    b = Analyze(fk.home / 'h', monkeypatch, base=fk.home / 'h', build='p7b2')
    assert b.rc == 0
    assert str(fk.home) in (b.d / 'manifest.json').read_text()
    capsys.readouterr()


# ================================================================ 6. validate (PA7, PA10)

def _drop(e, name):
    (e.run_dir / name).unlink()


NEC_CHAIN_MUTANTS = {
    # the manifest's binary alone (run_info and spec absent: warnings only) (MV7)
    'manifest names necluster, O1 binary': lambda e: (
        _drop(e, 'run_info.json'), _drop(e, 'msre_eigen_spec.json'),
        e.edit(lambda m: m.update(openmc_run_binary=P2T.binary_record(O1)))),
    'build record not null': lambda e: e.edit(lambda m: m.update(build_record={
        'path': '/x/build_record.json', 'sha256': O1_BUILD_RECORD})),                 # MV5
    'build record key absent': lambda e: e.edit(lambda m: m.pop('build_record')),
    'build name absent': lambda e: e.edit(lambda m: m.pop('build_name')),             # MV3
    'build name p7b2': lambda e: e.edit(lambda m: m.update(build_name='p7b2')),
    'build name unknown': lambda e: e.edit(lambda m: m.update(build_name='xbuild')),     # MV4
    'build name not a string': lambda e: e.edit(lambda m: m.update(build_name=1)),
    'spec expects O1': lambda e: e.edit_run_file(                                     # MV8
        'msre_eigen_spec.json', lambda s: s.update(expected_build=dict(O1)), 'spec'),
    'spec build name absent': lambda e: e.edit_run_file(                              # MV8b
        'msre_eigen_spec.json', lambda s: s.pop('build_name'), 'spec'),
    'spec build name p7b2': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(build_name='p7b2'), 'spec'),
    # run_info's executable alone (the generic check compares libopenmc and commit) (MV9)
    'run_info executable O1': lambda e: e.edit_run_file(
        'run_info.json', lambda ri: ri['openmc_binary'].update(sha256=O1['executable_sha256']),
        'run_info'),
    'run record on p7b2': lambda e: e.edit_run_file(                                  # MV10
        'msre_eigen_run.json', lambda r: r['prerun_check'].update(build_of_record={
            'name': 'p7b2', 'expected': dict(O1), 'equal': True}), 'run_record'),
    'run record without a name': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['prerun_check']['build_of_record'].pop('name'),
        'run_record'),
    'run record expects O1': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['prerun_check']['build_of_record'].update(
            expected=dict(O1)), 'run_record'),
    'run record not equal': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['prerun_check']['build_of_record'].update(
            equal=False), 'run_record'),
}


def test_necluster_export_opens_clean(tmp_path):
    """PA7: a necluster export (manifest, spec, run_info and run record of
    the necluster build, build_record null) opens with no refusal and no
    warning, the chain verified; a P2-style export too."""
    for e in (nec_export(tmp_path, seed=901), P2T.make_export(tmp_path, seed=902)):
        ds = e.open()
        assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
        assert ds.provenance['chain_verified'] is True


@pytest.mark.parametrize('name', list(NEC_CHAIN_MUTANTS))
def test_necluster_chain_refusals(tmp_path, name):
    """PA7, PA10: each one-at-a-time mutant of a necluster export is refused
    by provenance_chain alone: the build selected by the manifest's
    build_name (absent: p7b2), its run binary, the null build record, the
    spec's build name and expected build, run_info's binary, the run
    record's pre-run check on that build (MV3-MV10)."""
    e = nec_export(tmp_path)
    NEC_CHAIN_MUTANTS[name](e)
    rec = e.record()
    assert rec.refusals == ['provenance_chain'], (rec.refusals, rec.to_dict()['checks'][
        'provenance_chain']['detail'])


P7B2_CHAIN_MUTANTS = {
    'p7b2 manifest without its build record': lambda e: e.edit(lambda m: m.pop('build_record')),
    'p7b2 manifest with a null build record': lambda e: e.edit(
        lambda m: m.update(build_record=None)),
    # an unknown name is refused, not read as the default (MV4)
    'p7b2 manifest with an unknown build name': lambda e: e.edit(
        lambda m: m.update(build_name='xbuild')),
    'necluster everywhere but no build name': lambda e: (
        e.edit(lambda m: m.update(openmc_run_binary=P2T.binary_record(NB), build_record=None)),
        e.edit_run_file('run_info.json', lambda ri: ri.update(
            openmc_binary=P2T.binary_record(NB)), 'run_info'),
        e.edit_run_file('msre_eigen_spec.json', lambda s: s.update(expected_build=dict(NB)),
                        'spec')),
}


@pytest.mark.parametrize('name', list(P7B2_CHAIN_MUTANTS))
def test_p7b2_chain_refusals(tmp_path, name):
    """PA7, PA10: a p7b2 (or unnamed) manifest without its build record is
    refused as today; a manifest without build_name is p7b2, so necluster
    values without the name are refused; an unknown name is refused (MV3,
    MV4, MV6)."""
    e = P2T.make_export(tmp_path)
    P7B2_CHAIN_MUTANTS[name](e)
    assert e.record().refusals == ['provenance_chain']


def test_p7b2_named_explicitly_opens_clean(tmp_path):
    """PA7: build_name 'p7b2' written out is the default's selection."""
    e = P2T.make_export(tmp_path)
    e.edit(lambda m: m.update(build_name='p7b2'))
    e.edit_run_file('msre_eigen_spec.json', lambda s: s.update(build_name='p7b2'), 'spec')
    e.edit_run_file('msre_eigen_run.json', lambda r: r['prerun_check']['build_of_record'].update(
        name='p7b2', expected=dict(O1)), 'run_record')
    rec = e.record()
    assert rec.refusals == [] and rec.warnings == []


def _gate(path, ds, phase='TFM-MSRE P3'):
    return V.GateRecord(Path(path), 'a' * 64, phase, 'msre_gates_v1', {'R2_neutrality': True},
                        {ds.manifest_sha256: str(ds.root)}, [tuple(ds.build)],
                        V.CheckRecord({'kind': 'stub'}), neutrality_reference='r' * 64)


def test_replica_set_mixing_builds_is_refused(tmp_path):
    """PA7: a replica set of one p7b2 and one necluster export is refused by
    compatibility_build (mode msre_one_build), also when passing gate
    records pin each export, cover its build and share one neutrality
    reference (the link that joins other producers' builds); two necluster
    replicas form a set (MV16)."""
    a = P2T.make_export(tmp_path, seed=901).open()
    b = nec_export(tmp_path, seed=902).open()
    for grs in ((), (_gate('ga', a), _gate('gb', b))):
        with pytest.raises(tfm.TFMDataError) as exc:
            V.check_replicas([a, b], gate_records=grs)
        rec = exc.value.record
        assert rec.refusals == ['compatibility_build'], rec.refusals
        assert rec.checks['compatibility_build']['values']['mode'] == 'msre_one_build'
    c = nec_export(tmp_path, seed=903).open()
    rec = V.check_replicas([b, c])
    assert rec.refusals == [] and rec.checks['compatibility_build']['values']['mode'] == 'equal'


# ---------------------------------------------------------------- load_msre_gate_record

def _rb_named(name):
    def f(g):
        for x in g['R2_neutrality']['replica_builds']:
            x['name'] = name
    return f


def _rb_values(build):
    def f(g):
        x = g['R2_neutrality']['replica_builds'][-1]
        x.update(executable_sha256=build['executable_sha256'],
                 libopenmc_sha256=build['libopenmc_sha256'],
                 commit_printed=build['commit_hash_printed'])
    return f


NEC_GATE_MUTANTS = {   # mutant -> (edit, the check that refuses it)
    'XB1 absent': (dict(man=lambda m: m['gate_summary'].pop('XB1_k_vs_I5')),
                   'gate_record_pass'),                                               # MV12
    'XB1 false': (dict(man=lambda m: m['gate_summary'].update(XB1_k_vs_I5=False)),
                  'gate_record_pass'),                                                # MV13
    'XB1 null': (dict(man=lambda m: m['gate_summary'].update(XB1_k_vs_I5=None)),
                 'gate_record_pass'),
    'build name absent': (dict(man=lambda m: m['build'].pop('name')),
                          'gate_record_neutrality'),                                  # MV11
    'build name unknown': (dict(man=lambda m: m['build'].update(name='xbuild')),
                           'gate_record_neutrality'),
    'build record not null': (dict(man=lambda m: m.update(build_record={
        'path': '/x/build_record.json', 'sha256': O1_BUILD_RECORD})),
        'gate_record_build_record'),                                                  # MF5
    'build record key absent': (dict(man=lambda m: m.pop('build_record')),
                                'gate_record_build_record'),
    'a replica build of p7b2': (dict(gates=lambda g: (_rb_values(O1)(g), g['R2_neutrality'][
        'replica_builds'][-1].update(name='p7b2'))), 'gate_record_neutrality'),       # MV16
    'replica builds named p7b2': (dict(gates=_rb_named('p7b2')),
                                  'gate_record_neutrality'),                          # MV17
    'a replica build with O1 values named necluster': (dict(gates=_rb_values(O1)),
                                                       'gate_record_neutrality'),     # MV15
    'the record build other': (dict(man=lambda m: m['build'].update(
        executable_sha256=O1['executable_sha256'])), 'gate_record_neutrality'),
}


@pytest.mark.parametrize('name', list(NEC_GATE_MUTANTS))
def test_necluster_gate_record_refusals(tmp_path, monkeypatch, capsys, name, fake):
    """PA7, PA10: load_msre_gate_record selects the build by build.name
    (absent: p7b2); every replica build (and the record build) must be it,
    a replica build's name too; a necluster record needs XB1_k_vs_I5 true
    and a null build record. Each mutant is refused by its check."""
    a = Analyze(tmp_path, monkeypatch)
    assert a.rc == 0
    kw, check = NEC_GATE_MUTANTS[name]
    sha = P2T._edit_gate_record(a.d, **kw)
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(a.d, sha)
    assert check in exc.value.record.refusals, exc.value.record.refusals
    capsys.readouterr()


@pytest.mark.parametrize('case', ['as written', 'XB1 absent', 'build named p7b2'])
def test_p7b2_gate_record_needs_no_xb1(tmp_path, monkeypatch, capsys, case):
    """PA7: GATES_MSRE_REQUIRED stays as it is for p7b2 records: a p7b2
    record with XB1 null, without it, or with its build named p7b2 is
    accepted (MV14)."""
    a = Analyze(tmp_path, monkeypatch, build='p7b2', baseline=None)
    assert a.rc == 0
    assert a.man['gate_summary']['XB1_k_vs_I5'] is None and a.man['build']['name'] == 'p7b2'
    edit = {'as written': lambda m: None,
            'XB1 absent': lambda m: m['gate_summary'].pop('XB1_k_vs_I5'),
            'build named p7b2': lambda m: m['build'].update(name='p7b2')}[case]
    sha = P2T._edit_gate_record(a.d, man=edit)
    gr = V.load_gate_record(a.d, sha)
    assert gr.record.refusals == []
    assert gr.record.checks['gate_record_pass']['values']['required'] == list(
        V.GATES_MSRE_REQUIRED)
    capsys.readouterr()


def test_p7b2_gate_record_with_an_unknown_build_name_is_refused(tmp_path, monkeypatch, capsys):
    """PA7: a record's build.name that is not a named build is refused (not
    read as p7b2), here on an otherwise valid p7b2 record (MV11)."""
    a = Analyze(tmp_path, monkeypatch, build='p7b2', baseline=None)
    assert a.rc == 0
    sha = P2T._edit_gate_record(a.d, man=lambda m: m['build'].update(name='xbuild'))
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(a.d, sha)
    assert 'gate_record_neutrality' in exc.value.record.refusals
    assert 'not a named build' in exc.value.record.checks['gate_record_neutrality']['detail']
    capsys.readouterr()


# ---------------------------------------------------------------- the identity scrub

def test_scrub_necluster_identity():
    """7f893c4: the account home (an absolute path other than '/', where no
    letter or digit follows it) and the account name (case-insensitive,
    where no letter or digit touches it, at least 3 characters) become '~';
    a second pass replaces nothing; the counts are the replacements."""
    home, user = '/a/b/qzxacct', 'qzxacct'
    text = (f'{home}/gw/x "{home}" {home}2/y QZXACCT {user}_tmp x{user} {user}9 '
            f'https://example.org/{user}/repo.git')
    got, n = V.scrub_necluster_identity(text, home=home, user=user)
    assert got == ('~/gw/x "~" /a/b/qzxacct2/y ~ ~_tmp xqzxacct qzxacct9 '
                   'https://example.org/~/repo.git')
    assert n == {'home_paths_replaced': 2, 'user_names_replaced': 3}
    again, n2 = V.scrub_necluster_identity(got, home=home, user=user)
    assert again == got and n2 == {'home_paths_replaced': 0, 'user_names_replaced': 0}
    assert V.scrub_necluster_identity(text, home=home + '/', user=user)[0] == got
    for h in ('/', '', 'a/b/qzxacct'):
        assert V.scrub_necluster_identity(f'{h}/x', home=h, user='zz')[1][
            'home_paths_replaced'] == 0
    assert V.scrub_necluster_identity('ab x ab', home='/h', user='ab')[0] == 'ab x ab'
    with pytest.raises(TypeError):
        V.scrub_necluster_identity(b'bytes', home=home, user=user)


def test_scrub_defaults_to_this_process(tmp_path, monkeypatch):
    """7f893c4: home and user default to this process (HOME, USER)."""
    fk = Fake(tmp_path, monkeypatch)
    got, n = V.scrub_necluster_identity(f'{fk.home}/x {FAKE_USER}')
    assert got == '~/x ~' and n == {'home_paths_replaced': 1, 'user_names_replaced': 1}


def test_check_cli_scrubs_a_necluster_subject(tmp_path, monkeypatch, capsys):
    """7f893c4: python -m msrnoise.tfm writes the account home and name as
    '~' in the check record of a necluster export (run_site necluster); a
    p7b2 export's check record keeps its paths."""
    fk = Fake(tmp_path, monkeypatch)
    e = nec_export(fk.home / 'x', seed=901)
    assert V.main([str(e.root), '--output-dir', str(tmp_path / 'c1')]) == 0
    assert fk.leaks((tmp_path / 'c1' / 'check_record.json').read_text()) == []
    p = P2T.make_export(fk.home / 'y', seed=902)
    assert V.main([str(p.root), '--output-dir', str(tmp_path / 'c2')]) == 0
    assert str(fk.home) in (tmp_path / 'c2' / 'check_record.json').read_text()
    capsys.readouterr()


# ================================================================ 6b. the round-1 fixes (dce6412)
#
# REV-7f893c4-01: the check CLI decides the scrub from its arguments too (a
# refused necluster subject included), and _verify_file records a path as
# written. REV-7f893c4-02: the tool's printed 'tfm_msre refused:' and
# 'tfm_msre failed:' lines of necluster commands. REV-7f893c4-03: the
# run-record identity scrub inside _host_label, whatever the host's own name.
#
# References: the identity rule by hand (_tilde), and the unscrubbed text of
# the same invocation made under a second fake account whose home and name
# occur in no path of the test (OTHER_USER), so a non-necluster record or
# line is compared byte for byte.

OTHER_USER = 'zzwother'
SHA0 = '0' * 64


def _tilde(text: str, home) -> str:
    """The identity rule by hand (7f893c4, MSRE_OPENMC_TFM): the account home
    where no letter or digit follows it, then the account name in any case
    where no letter or digit touches it, become '~'."""
    text = re.sub(re.escape(str(home)) + r'(?![A-Za-z0-9])', '~', text)
    return re.sub(r'(?<![A-Za-z0-9])' + re.escape(FAKE_USER) + r'(?![A-Za-z0-9])', '~', text,
                  flags=re.IGNORECASE)


def _labelled(text: str, home, label=LABEL) -> str:
    """eigen run --site necluster's printed line by hand: the host's own name
    (where no letter or digit touches it) becomes the site label, then
    _tilde."""
    text = re.sub(r'(?<![A-Za-z0-9])' + re.escape(FAKE_HOST) + r'(?![A-Za-z0-9])', label, text)
    return _tilde(text, home)


class _FixedClock:
    """validate's ``time`` with a fixed time() (the check record's wall time)."""

    def time(self):
        return 1.0e9

    def __getattr__(self, name):
        return getattr(time, name)


def _as_account(mp, tmp: Path, who: str) -> Path:
    home = Path(tmp) / 'home' / who
    home.mkdir(parents=True, exist_ok=True)
    home = home.resolve()
    for k, v in (('HOME', str(home)), ('USER', who), ('LOGNAME', who)):
        mp.setenv(k, v)
    return home


def _check(mp, capsys, tmp: Path, args, *, who=FAKE_USER, out='c') -> tuple:
    """python -m msrnoise.tfm ARGS --output-dir OUT as the account ``who``, from
    a fresh working directory under tmp (a relative OUT and argv are then
    the same for every call), validate's clock and peak RSS fixed:
    (exit code, check_record.json text or None, stderr)."""
    _as_account(mp, tmp, who)
    cwd = Path(tmp) / f'cwd{len(list(Path(tmp).glob("cwd*")))}'
    cwd.mkdir()
    mp.chdir(cwd)
    mp.setattr(V, 'time', _FixedClock())
    mp.setattr(V, '_rss_bytes', lambda: 0)
    capsys.readouterr()
    rc = V.main([*map(str, args), '--output-dir', str(out)])
    err = capsys.readouterr().err
    rec = cwd / out / 'check_record.json'      # an absolute OUT: a record exists already
    text = rec.read_text() if not Path(out).is_absolute() and rec.is_file() else None
    return rc, text, err


def _check_pair(mp, capsys, tmp, args, **kw) -> tuple:
    """The same invocation as the fake account (a) and as OTHER_USER (b: the
    unscrubbed reference); the fake account is the process account after."""
    b = _check(mp, capsys, tmp, args, who=OTHER_USER, **kw)
    a = _check(mp, capsys, tmp, args, who=FAKE_USER, **kw)
    return a, b


def _refused_nec(fk: Fake, sub='x', seed=901, edit=None) -> P2T.Export:
    """A necluster export under the fake home that the validator refuses
    (provenance_chain: a build record beside the necluster build, the
    reviewer's probe), or refused by ``edit``."""
    e = nec_export(fk.home / sub, seed=seed)
    e.edit(edit or (lambda m: m.update(build_record={'path': str(fk.home / 'br.json'),
                                                     'sha256': O1_BUILD_RECORD})))
    return e


def _tnas_export(fk: Fake, sub='t', seed=902) -> P2T.Export:
    e = P2T.make_export(fk.home / sub, seed=seed)
    e.edit(lambda m: m.update(run_site='tnas', run_site_label='tnas'))
    return e


def _assert_scrubbed(fk, a, b):
    (rc, rec, err), (rc_b, rec_b, err_b) = a, b
    assert rc == rc_b and rec is not None and rec_b is not None
    assert str(fk.home) in rec_b                      # the reference holds the home ...
    assert fk.leaks(rec) == [] and fk.leaks(err) == []
    assert rec == _tilde(rec_b, fk.home)              # ... the record is it, scrubbed
    assert err == _tilde(err_b, fk.home)


def _assert_unchanged(fk, a, b):
    assert a[1] is not None and str(fk.home) in a[1]
    assert a == b                                     # byte for byte, stderr included


@pytest.mark.parametrize('spelling', ['directory', 'manifest file'])
def test_check_cli_scrubs_a_refused_necluster_export(tmp_path, monkeypatch, capsys, spelling):
    """REV-7f893c4-01: a necluster export the check CLI refuses (exit 2)
    gets a check record with neither the fake home nor the account name:
    exactly the unscrubbed record with the identity written as '~'; named by
    its directory or by its manifest file (MR1, MR3)."""
    fk = Fake(tmp_path, monkeypatch)
    e = _refused_nec(fk)
    a, b = _check_pair(monkeypatch, capsys, tmp_path,
                       [e.root if spelling == 'directory' else e.manifest])
    assert a[0] == 2 and json.loads(a[1])['refused'] is True
    assert json.loads(a[1])['artifacts'][0]['refusals'] == ['provenance_chain']
    _assert_scrubbed(fk, a, b)


@pytest.mark.parametrize('case', ['build name absent', 'build name p7b2'])
def test_check_cli_finds_a_necluster_subject_by_its_run_site(tmp_path, monkeypatch, capsys,
                                                              case):
    """REV-7f893c4-01: an artifact is a necluster subject by its manifest's
    run_site whatever its build_name: a refused export run on necluster
    whose manifest names no build, or p7b2, is scrubbed (MR2, RD2, RD3)."""
    fk = Fake(tmp_path, monkeypatch)
    e = _refused_nec(fk, edit=(lambda m: m.pop('build_name')) if case == 'build name absent'
                     else (lambda m: m.update(build_name='p7b2')))
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [e.root])
    assert a[0] == 2
    _assert_scrubbed(fk, a, b)


def _pop_run_site(m):
    m.pop('run_site')


def _run_site_tnas(m):
    m.update(run_site='tnas', run_site_label='tnas')


BUILD_NAME_CASES = {   # case -> (manifest edit, refused?, spelled as the manifest file?)
    'run site removed': (_pop_run_site, False, False),
    'run site removed, refused': (_pop_run_site, True, False),
    'run site removed, refused, manifest file': (_pop_run_site, True, True),
    # 6e742ad retargets this case: until then the rule was the run site alone (MR6)
    'run site tnas': (_run_site_tnas, False, False),
    'run site tnas, refused': (_run_site_tnas, True, False),
}


@pytest.mark.parametrize('case', list(BUILD_NAME_CASES))
def test_check_cli_finds_a_necluster_subject_by_its_build_name(tmp_path, monkeypatch, capsys,
                                                                case):
    """REV-dce6412-01 (6e742ad): an artifact is a necluster subject by its
    manifest's build_name too, the rule of tools/tfm_msre.py's
    _necluster_export_dir: an export of the necluster build whose manifest
    has no run_site, or run_site tnas, is scrubbed, accepted (exit 0) or
    refused (exit 2; a refused one is found by the argument read alone),
    named by its directory or its manifest file (RD1, RD3, RD5, RD6)."""
    fk = Fake(tmp_path, monkeypatch)
    edit, refused, as_file = BUILD_NAME_CASES[case]
    e = _refused_nec(fk) if refused else nec_export(fk.home / 'n', seed=903)
    e.edit(edit)
    assert e.m()['build_name'] == 'necluster' and e.m().get('run_site') != 'necluster'
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [e.manifest if as_file else e.root])
    rec = json.loads(a[1])
    assert a[0] == (2 if refused else 0) and rec['refused'] is refused
    assert rec['artifacts'][0].get('refusals', []) == (['provenance_chain'] if refused else [])
    _assert_scrubbed(fk, a, b)


def _neither_key(m):
    m.pop('run_site')
    m.pop('build_name')


def _no_site_build(name):
    def f(m):
        m.pop('run_site')
        m.update(build_name=name)
    return f


OTHER_CASES = {   # case -> (export maker, manifest edit or None, exit)
    'P2 export': ('P2', None, 0),                     # neither run_site nor build_name
    'tnas export': ('tnas', None, 0),
    'P2 export refused': ('P2', lambda m: m.pop('build_record'), 2),
    'tnas export refused': ('tnas', lambda m: m.pop('build_record'), 2),
    # a tnas export as the tool writes it: build_name p7b2, run_site tnas (RD6)
    'tnas export named p7b2': ('tnas', lambda m: m.update(build_name='p7b2'), 0),
    'tnas export named p7b2 refused': ('tnas', lambda m: (m.update(build_name='p7b2'),
                                                          m.pop('build_record')), 2),
    # a necluster export with both keys removed names no site: refused (p7b2 selected), plain
    'necluster export, neither key': ('necluster', _neither_key, 2),
    # the rule is the tool's exact name (RD7): another spelling is an unknown build, refused
    'run site removed, build NECLUSTER': ('necluster', _no_site_build('NECLUSTER'), 2),
    'run site removed, build necluster2': ('necluster', _no_site_build('necluster2'), 2),
}


@pytest.mark.parametrize('case', list(OTHER_CASES))
def test_check_cli_leaves_other_records_unchanged(tmp_path, monkeypatch, capsys, case):
    """REV-7f893c4-01, REV-dce6412-01: a P2 (neither run_site nor build_name)
    or tnas export (run_site tnas, build_name p7b2 or absent), accepted or
    refused, a necluster export with both keys removed, and one whose
    build_name is another spelling of necluster: the check record and stderr
    are byte for byte those under another account (MR2, RD6, RD7). The
    necluster build with run site tnas, here until 6e742ad, is now scrubbed
    (test_check_cli_finds_a_necluster_subject_by_its_build_name)."""
    fk = Fake(tmp_path, monkeypatch)
    maker, edit, rc = OTHER_CASES[case]
    e = {'P2': lambda: P2T.make_export(fk.home / 'p', seed=902), 'tnas': lambda: _tnas_export(fk),
         'necluster': lambda: nec_export(fk.home / 'n', seed=903)}[maker]()
    if edit is not None:
        e.edit(edit)
    assert not V._necluster_manifest(e.m())
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [e.root])
    assert a[0] == rc
    _assert_unchanged(fk, a, b)


# the rule of an export manifest, by hand: run_site or build_name exactly 'necluster'
RULE_CASES = [
    ({'run_site': 'necluster'}, True),
    ({'build_name': 'necluster'}, True),
    ({'run_site': 'necluster', 'build_name': 'necluster'}, True),
    ({'run_site': 'necluster', 'build_name': 'p7b2'}, True),
    ({'run_site': 'tnas', 'build_name': 'necluster'}, True),
    ({'run_site': None, 'build_name': 'necluster'}, True),
    ({}, False),
    ({'run_site': 'tnas'}, False),
    ({'build_name': 'p7b2'}, False),
    ({'run_site': 'tnas', 'build_name': 'p7b2'}, False),
    ({'run_site': 'Necluster'}, False),
    ({'build_name': 'NECLUSTER'}, False),
    ({'build_name': 'necluster2'}, False),
    ({'run_site': 'xnecluster'}, False),
    ({'build_name': ' necluster'}, False),
    ({'run_site_label': 'necluster worker 1'}, False),
    ({'build': {'name': 'necluster'}}, False),        # a gate record's rule, not an export's
    ({'build_name': ['necluster']}, False),
    ({'run_site': {'name': 'necluster'}}, False),
]


def _rule_id(case) -> str:
    return ','.join(f'{k}={v}' for k, v in case.items()) or 'no key'


@pytest.mark.parametrize('man,expected', RULE_CASES,
                         ids=[_rule_id(m) for m, _ in RULE_CASES])
def test_necluster_manifest_rule_is_the_tools(tmp_path, man, expected):
    """REV-dce6412-01: validate's export-manifest rule equals the tool's
    _necluster_export_dir on the same manifest (run_site or build_name
    exactly 'necluster'; no other key, spelling or case), and an opened
    artifact counts by it (_necluster_subjects) (RD1-RD4, RD6, RD7)."""
    write_json(tmp_path / 'manifest.json', man)
    assert TM._necluster_export_dir(tmp_path) is expected
    assert V._necluster_manifest(man) is expected
    assert V._necluster_subjects([type('DS', (), {'manifest': man})()]) is expected
    assert V._necluster_subjects([type('DS', (), {'manifest': {}})(),
                                  type('DS', (), {'manifest': man})()]) is expected


@pytest.mark.parametrize('obj', [None, [], ['run_site', 'necluster'], 'necluster',
                                 '{"run_site": "necluster"}', 1], ids=repr)
def test_necluster_manifest_of_no_object_names_none(obj):
    """REV-dce6412-01: anything but a dict names no site and never raises,
    in the rule and for an opened artifact without a manifest."""
    assert V._necluster_manifest(obj) is False
    assert V._necluster_subjects([type('DS', (), {'manifest': obj})()]) is False
    assert V._necluster_subjects([object(), type('DS', (), {})()]) is False
    assert V._necluster_subjects([]) is False


OPENED_CASES = {   # case -> (export maker, manifest edit or None, scrubbed)
    'necluster export': ('necluster', None, True),
    'build name only': ('necluster', _pop_run_site, True),
    'run site only': ('P2', lambda m: m.update(run_site='necluster'), True),
    'tnas export': ('tnas', lambda m: m.update(build_name='p7b2'), False),
}


@pytest.mark.parametrize('case', list(OPENED_CASES))
def test_check_cli_scrubs_by_an_opened_artifact_alone(tmp_path, monkeypatch, capsys, case):
    """The check CLI scrubs when an opened artifact names necluster by run
    site or build name, also when the argument read names none (here
    _necluster_arguments stubbed False): an accepted necluster export, one
    of build name only, a p7b2 export run on necluster; a tnas export stays
    unchanged (RD4)."""
    fk = Fake(tmp_path, monkeypatch)
    maker, edit, scrubbed = OPENED_CASES[case]
    e = {'P2': lambda: P2T.make_export(fk.home / 'p', seed=902), 'tnas': lambda: _tnas_export(fk),
         'necluster': lambda: nec_export(fk.home / 'n', seed=903)}[maker]()
    if edit is not None:
        e.edit(edit)
    monkeypatch.setattr(V, '_necluster_arguments', lambda args: False)
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [e.root])
    assert a[0] == 0 and json.loads(a[1])['refused'] is False
    (_assert_scrubbed if scrubbed else _assert_unchanged)(fk, a, b)


def _write_bad(d: Path, case: str) -> Path:
    d.mkdir(parents=True)
    m = d / 'manifest.json'
    if case == 'truncated JSON':
        m.write_text('{"run_site": "necluster", "build_name": ')
    elif case == 'a JSON list':
        m.write_text('["run_site", "necluster"]\n')
    elif case == 'not UTF-8':
        m.write_bytes(b'\xff\xfe{"run_site": "necluster"}')
    elif case == 'unreadable':
        m.write_text('{"run_site": "necluster"}\n')
        m.chmod(0)
        if os.access(m, os.R_OK):
            pytest.skip('this account reads a mode-000 file')
    elif case == 'no manifest':
        m.with_name('notes.txt').write_text('run_site necluster\n')
    elif case == 'no such path':
        d.rmdir()
    return d


BAD_MANIFESTS = ['truncated JSON', 'a JSON list', 'not UTF-8', 'unreadable', 'no manifest',
                 'no such path']


@pytest.mark.parametrize('case', BAD_MANIFESTS)
def test_check_cli_bad_manifest_is_no_necluster_subject(tmp_path, monkeypatch, capsys, case):
    """REV-7f893c4-01: an argument whose manifest cannot be read, is not a JSON
    object or does not exist names no site: the CLI refuses it (exit 2) with
    a check record, not scrubbed; before a refused necluster export it does
    not stop that one's detection (MR7)."""
    fk = Fake(tmp_path, monkeypatch)
    bad = _write_bad(fk.home / 'bad', case)
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [bad])
    assert a[0] == 2 and json.loads(a[1])['refused'] is True
    _assert_unchanged(fk, a, b)
    e = _refused_nec(fk)
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [bad, e.root])
    assert a[0] == 2 and len(json.loads(a[1])['artifacts']) == 2
    _assert_scrubbed(fk, a, b)


GATE_CASES = {   # case -> (gate record manifest, spelled as the directory?, scrubbed)
    'necluster, directory': ({'kind': 'msre gate record', 'build': {'name': 'necluster'}}, True,
                             True),
    'necluster, manifest file': ({'kind': 'msre gate record', 'build': {'name': 'necluster'}},
                                 False, True),
    'p7b2': ({'kind': 'msre gate record', 'build': {'name': 'p7b2'}}, True, False),
    'build not an object': ({'kind': 'msre gate record', 'build': 'necluster'}, True, False),
    'run site necluster only': ({'kind': 'msre gate record', 'run_site': 'necluster'}, True,
                                False),
    'not JSON': ('{"build": {"name": "necluster"', True, False),
}


@pytest.mark.parametrize('case', list(GATE_CASES))
def test_check_cli_counts_a_necluster_gate_record(tmp_path, monkeypatch, capsys, case):
    """REV-7f893c4-01: a --gate-record whose manifest's build.name is
    necluster (its directory or its manifest file; refused here, a wrong
    sha256) makes the check record of a P2 export scrubbed; another build
    name, a build that is no object, or an unreadable record does not
    (MR4, MR7)."""
    fk = Fake(tmp_path, monkeypatch)
    man, as_dir, scrubbed = GATE_CASES[case]
    g = fk.home / 'gr'
    g.mkdir()
    if isinstance(man, str):
        (g / 'manifest.json').write_text(man)
    else:
        write_json(g / 'manifest.json', man)
    p = P2T.make_export(fk.home / 'p', seed=902)
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [
        p.root, '--gate-record', f'{g if as_dir else g / "manifest.json"}={SHA0}'])
    assert a[0] == 2 and json.loads(a[1])['gate_records'][0]
    (_assert_scrubbed if scrubbed else _assert_unchanged)(fk, a, b)


@pytest.mark.parametrize('kernel', ['necluster', 'necluster build only', 'P2'])
def test_check_cli_counts_the_fixed_source_argument(tmp_path, monkeypatch, capsys, kernel):
    """REV-7f893c4-01: a --fixed-source manifest with run site necluster (here
    an MSRE export, which binds as no kernel) makes the check record of a P2
    export scrubbed, and so does one with build_name necluster and no
    run_site (REV-dce6412-01); a P2 one does not (MR5, RD1, RD5)."""
    fk = Fake(tmp_path, monkeypatch)
    p = P2T.make_export(fk.home / 'p', seed=902)
    k = (nec_export(fk.home / 'k', seed=903) if kernel.startswith('necluster')
         else P2T.make_export(fk.home / 'k', seed=903))
    if kernel == 'necluster build only':
        k.edit(_pop_run_site)
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [p.root, '--fixed-source', k.root])
    assert a[0] == 2 and a[1] is not None
    (_assert_scrubbed if kernel.startswith('necluster') else _assert_unchanged)(fk, a, b)


@pytest.mark.parametrize('build', ['necluster', 'p7b2'])
def test_check_cli_counts_an_accepted_gate_record(tmp_path, monkeypatch, capsys, build):
    """REV-6f5ac70-01: an accepted --gate-record of the necluster build (eigen
    analyze's, the only writer of such records) beside a tnas export, which
    opens no necluster dataset, makes the check record scrubbed although
    nothing is refused (exit 0); an accepted p7b2 record leaves it byte for
    byte unchanged (VR18)."""
    fk = Fake(tmp_path, monkeypatch)
    g = Analyze(tmp_path / 'ga', monkeypatch, build=build,
                **({} if build == 'necluster' else {'baseline': None}))
    assert g.rc == 0 and g.man['build']['name'] == build
    sha = sha256(g.d / 'manifest.json')
    t = _tnas_export(fk)
    t.edit(lambda m: m.update(build_name='p7b2'))
    a, b = _check_pair(monkeypatch, capsys, tmp_path, [t.root, '--gate-record', f'{g.d}={sha}'])
    rec = json.loads(a[1])
    assert a[0] == 0 and rec['refused'] is False
    assert rec['gate_records'][0]['refusals'] == [] and rec['artifacts'][0]['refusals'] == []
    (_assert_scrubbed if build == 'necluster' else _assert_unchanged)(fk, a, b)


def test_verify_file_records_the_path_as_written(tmp_path, monkeypatch):
    """REV-7f893c4-01: _verify_file records a chain path as written ('~/...'
    stays '~/...'; an absolute path stays absolute) and opens it with '~'
    expanded; a missing one is noted as written (MR8)."""
    fk = Fake(tmp_path, monkeypatch)
    f = fk.home / 'gw' / 'run_info.json'
    f.parent.mkdir()
    sha = write_json(f, {'tool': 'x'})
    for written in ('~/gw/run_info.json', str(f)):
        acc = V._Acc()
        assert V._verify_file(acc, 'run_info', written, sha) == {'tool': 'x'}
        assert acc.values['run_info'] == {'path': written, 'sha256_recorded': sha,
                                          'present': True, 'sha256': sha}
    acc = V._Acc()
    assert V._verify_file(acc, 'spec', '~/gw/none.json', sha) is None
    assert acc.values['spec'] == {'path': '~/gw/none.json', 'sha256_recorded': sha,
                                  'present': False}
    assert acc.notes == ['spec: ~/gw/none.json missing (chain not verified)'] and acc.warn


def test_check_cli_keeps_a_tilde_chain_path_as_written(tmp_path, monkeypatch, capsys):
    """REV-7f893c4-01, MR8 end to end: a P2 export (not scrubbed) whose
    manifest names its run_info as '~/...' verifies its chain, and its check
    record holds the path as written, not the expanded home."""
    fk = Fake(tmp_path, monkeypatch)
    e = P2T.make_export(fk.home / 'p', seed=902)
    rel = '~/' + str((e.run_dir / 'run_info.json').relative_to(fk.home))
    e.edit(lambda m: m['run_info'].update(path=rel))
    rc, rec, err = _check(monkeypatch, capsys, tmp_path, [e.root])
    assert rc == 0, err
    v = json.loads(rec)['artifacts'][0]['checks']['provenance_chain']['values']
    assert v['run_info']['path'] == rel and v['run_info']['present'] is True
    assert str(e.run_dir / 'run_info.json') not in rec and str(fk.home) in rec


STDERR_CASES = ['outputs exist', 'usage error', 'compare-h5 without h5py', 'an exception']


@pytest.mark.parametrize('subject', ['necluster', 'tnas'])
@pytest.mark.parametrize('case', STDERR_CASES)
def test_check_cli_stderr_lines(tmp_path, monkeypatch, capsys, case, subject):
    """REV-7f893c4-01: the check CLI's stderr lines (outputs exist, a usage
    error, --compare-h5 without h5py, an unexpected exception) carry the
    identity as '~' for a necluster subject (refused, found by its
    argument) and are byte for byte unchanged for a tnas one; exit 2, no
    check record (MR9)."""
    fk = Fake(tmp_path, monkeypatch)
    e = _refused_nec(fk) if subject == 'necluster' else _tnas_export(fk)
    args, out = [e.root], 'c'
    if case == 'outputs exist':
        out = fk.home / 'checks'
        out.mkdir()
        (out / 'check_record.json').write_text('{}\n')
    elif case == 'usage error':
        args += ['--pin', f'{fk.home}/nowhere={SHA0}']
    elif case == 'compare-h5 without h5py':
        def no_h5py():
            raise ImportError(f'no module named h5py under {fk.home}/lib')
        monkeypatch.setattr(readers, '_h5py', no_h5py)
        args += ['--compare-h5']
    else:
        def boom(root, **k):
            raise RuntimeError(f'cannot open {root} as {FAKE_USER}')
        monkeypatch.setattr(V, 'open_artifact', boom)
    (rc, rec, err), (rc_b, rec_b, err_b) = _check_pair(monkeypatch, capsys, tmp_path, args,
                                                       out=out)
    assert rc == rc_b == 2 and rec is None and rec_b is None
    lead = {'outputs exist': f'{out}: outputs exist (append-only)\n',
            'usage error': f"python -m msrnoise.tfm: error: --pin '{fk.home}/nowhere={SHA0}': ",
            'compare-h5 without h5py': 'python -m msrnoise.tfm: error: --compare-h5: no module '
                                       f'named h5py under {fk.home}/lib\n',
            'an exception': f'python -m msrnoise.tfm: error: RuntimeError: cannot open '
                            f'{e.root} as {FAKE_USER}\n'}[case]
    assert err_b.startswith(lead) and err_b.count('\n') == 1 and str(fk.home) in err_b
    if subject == 'necluster':
        assert err == _tilde(err_b, fk.home) and fk.leaks(err) == []
    else:
        assert err == err_b


# ---------------------------------------------------------------- the tool's printed lines (-02)

def _spy_prerun(mp) -> dict:
    seen = {}
    real = TM.C.prerun_check

    def spy(*a, **k):
        b, chk = real(*a, **k)
        seen['chk'] = chk
        return b, chk
    mp.setattr(TM.C, 'prerun_check', spy)
    return seen


@pytest.mark.parametrize('site', ['tnas', 'necluster'])
def test_run_cap_gate_refusal_line(tmp_path, monkeypatch, fake, capsys, site):
    """REV-7f893c4-02: the cap gate's 'tfm_msre refused:' line (exit 3) prints
    the gate, whose projected_from is a path under the fake home in a
    directory named like the host: for --site necluster the host name is
    the site label and the identity '~' (the line equals the scrubbed
    refusal record's gate); for tnas it is byte for byte the gate as
    recorded (MM1, MM5, MM6, MM8)."""
    earlier = P2T._rates_dir(fake.home / 'gw' / FAKE_HOST)
    kw = dict(site='tnas', worker=None, env=None, build='p7b2') if site == 'tnas' else {}
    r = Run(tmp_path, monkeypatch, fake, extra=['--cap-s', '1.0', '--prior-wall-s', '0',
                                                '--project-from', str(earlier)], **kw)
    err = capsys.readouterr().err
    assert r.rc == 3 and r.calls['run'] == 0 and len(r.refused) == 1
    gate = json.loads(r.refused[0].read_text())['cap_gate']
    lead = 'tfm_msre refused: not started: '
    assert err.startswith(lead) and err.endswith('}\n')
    shown = json.loads(err[len(lead):])           # the printed gate, in its own key order
    assert err == f'{lead}{json.dumps(shown)}\n' and shown == gate
    if site == 'tnas':
        assert gate['projected_from'] == str(earlier) and FAKE_HOST in err
    else:
        assert gate['projected_from'] == f'~/gw/{LABEL}/earlier' and fake.leaks(err) == []


def test_run_cluster_preflight_refusal_line(tmp_path, monkeypatch, fake, capsys):
    """REV-7f893c4-02: the cluster preflight's 'tfm_msre refused:' line (exit
    3) carries no host name, home or account name, here put into the
    printed record through a stand-in CPU model string (another model:
    refused at once) (MM1, MM6, MM8)."""
    r = Run(tmp_path, monkeypatch, fake, cpu=f'{FAKE_HOST} {FAKE_USER.upper()} {fake.home}/cpu')
    err = capsys.readouterr().err
    assert r.rc == 3 and r.calls['run'] == 0 and len(r.refused) == 1
    assert err.startswith('tfm_msre refused: cluster preflight not clear: {')
    assert f'"cpu_model": "{LABEL} ~ ~/cpu"' in err and fake.leaks(err) == []


@pytest.mark.parametrize('site', ['tnas', 'necluster'])
def test_run_prerun_check_failure_line(tmp_path, monkeypatch, fake, capsys, site):
    """REV-7f893c4-02: a pre-run check failure's 'tfm_msre failed:' line (exit
    2) prints the check with the cross-section paths: for
    --site necluster scrubbed by the rule, for tnas byte for byte the
    message of the check (the host name included) (MM2, MM5, MM6, MM8)."""
    seen = _spy_prerun(monkeypatch)
    kw = (dict(site='tnas', worker=None, env=None, build='p7b2', binary=NB) if site == 'tnas'
          else dict(binary=O1))
    r = Run(tmp_path, monkeypatch, fake, **kw)
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.rec is None
    name = 'p7b2' if site == 'tnas' else 'necluster'
    raw = (f'tfm_msre failed: ValueError: pre-run check fails (the build {name!r}, threads or '
           f"cross sections): {seen['chk']}\n")
    assert str(r.xs_path) in raw
    if site == 'tnas':
        assert err == raw and FAKE_HOST in err
    else:
        assert err == _labelled(raw, fake.home) and fake.leaks(err) == []
        assert "'path': '~/openmc-data/cross_sections.xml'" in err


@pytest.mark.parametrize('case', ['missing', 'not JSON', 'another host'])
def test_run_env_record_failure_line(tmp_path, monkeypatch, fake, capsys, case):
    """REV-7f893c4-02: an --env-record error's 'tfm_msre failed:' line (exit 2)
    prints the resolved path, here under the fake home in a directory named
    like the host: written '~/gw/necluster worker 3/env.json' (MM2, MM6,
    MM8)."""
    d = fake.home / 'gw' / FAKE_HOST
    d.mkdir(parents=True)
    p = d / 'env.json'
    if case == 'not JSON':
        p.write_text('host: x\n')
    elif case == 'another host':
        write_json(p, {'host': 'otherhost-k2q'})
    r = Run(tmp_path, monkeypatch, fake, env=None, extra=['--env-record', str(p)])
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.rec is None
    shown = f'tfm_msre failed: ValueError: --env-record ~/gw/{LABEL}/env.json'
    want = {'missing': f'{shown} not found\n',
            'another host': f'{shown} was not measured on this host (its host differs from the '
                            'one running this command)\n'}.get(case)
    if want is None:
        assert err.startswith(f'{shown}: unreadable JSON (') and err.count('\n') == 1
    else:
        assert err == want
    assert fake.leaks(err) == []


EXPORT_LINE_CASES = ['necluster run record', 'necluster spec, no run record', 'P2 run',
                     'tnas run', 'run record not JSON, necluster spec',
                     'run record not JSON, no build name']


@pytest.mark.parametrize('case', EXPORT_LINE_CASES)
def test_export_failure_line(tmp_path, monkeypatch, fake, capsys, case):
    """REV-7f893c4-02: eigen export's 'tfm_msre failed:' line (exit 2, here the
    output directory exists) is scrubbed for a run of necluster (its run
    record's site, or its spec's build when no run record can be read),
    with the host name kept (no label outside eigen run); for a P2 or tnas
    run it is byte for byte the message (MM3, MM5, MM6, MM7, MM8)."""
    base = fake.home / 'gw' / FAKE_HOST
    nec = case.startswith('necluster') or case.endswith('necluster spec')
    if case.startswith('necluster') or case.startswith('run record'):
        r = _nec_toolrun(base, monkeypatch)
        if case == 'necluster run record':        # found by the run record alone
            _edit(r.run / TM.EIGEN_SPEC_JSON, lambda s: s.pop('build_name'))
        elif case == 'necluster spec, no run record':
            (r.run / TM.EIGEN_RUN_JSON).unlink()
        else:
            (r.run / TM.EIGEN_RUN_JSON).write_text('{"site": "necluster", ')
            if case.endswith('no build name'):
                _edit(r.run / TM.EIGEN_SPEC_JSON, lambda s: s.pop('build_name'))
    else:
        r = P2T.ToolRun(base, monkeypatch, seed=902)
        if case == 'tnas run':
            _edit(r.run / TM.EIGEN_RUN_JSON, lambda rr: rr.update(site='tnas', site_label='tnas'))
    r.out.mkdir()
    (r.out / 'manifest.json').write_text('{}\n')
    capsys.readouterr()
    assert r.export() == 2
    err = capsys.readouterr().err
    raw = (f'tfm_msre failed: FileExistsError: {r.out} already holds manifest.json; outputs are '
           'append-only, choose a fresh directory\n')
    if nec:
        assert err == _tilde(raw, fake.home) and fake.leaks(err) == ['host']
    else:
        assert err == raw


def test_export_of_no_run_directory_fails_as_before(tmp_path, monkeypatch, fake, capsys):
    """REV-7f893c4-02: the necluster decision reads nothing it cannot: an
    export of a missing run directory still exits 2 with its one
    'tfm_msre failed:' line, unscrubbed (MM7)."""
    d = fake.home / 'gw' / 'nowhere'
    assert TM.main(['eigen', 'export', '--run-dir', str(d), '--out-dir',
                    str(fake.home / 'gw' / 'x')]) == 2
    err = capsys.readouterr().err
    assert err.startswith('tfm_msre failed: ') and err.count('\n') == 1
    assert str(d) in err


ANALYZE_LINE_CASES = {   # case -> necluster?
    'necluster export': True, 'necluster export, run site only': True,
    'necluster export, build name only': True, 'necluster manifest file': True,
    'necluster neutrality run (run record)': True, 'necluster neutrality run (spec)': True,
    'p7b2 export': False, 'p7b2 export, P2 neutrality runs': False,
    'an export without a manifest': False, 'a manifest not JSON': False,
    'an export in a directory that cannot be searched': False}


@pytest.mark.parametrize('case', list(ANALYZE_LINE_CASES))
def test_analyze_failure_line(tmp_path, monkeypatch, fake, capsys, case):
    """REV-7f893c4-02: eigen analyze's 'tfm_msre failed:' line (exit 2, here
    the output directory is not empty) is scrubbed when an export's
    manifest (directory or file) names the run site or the build
    necluster, or a neutrality run is of necluster; otherwise, an
    unreadable export included, byte for byte the message (MM4, MM5, MM6,
    MM7, MM8)."""
    base = fake.home / 'gw' / FAKE_HOST
    neut = None
    if case.startswith('necluster export') or case == 'necluster manifest file':
        e = nec_export(base, seed=901)
        if case.endswith('run site only'):
            e.edit(lambda m: m.pop('build_name'))
        elif case.endswith('build name only'):
            e.edit(lambda m: m.update(run_site=None, run_site_label=None))
        exports = [e.manifest if case == 'necluster manifest file' else e.root]
    elif case in ('an export without a manifest', 'a manifest not JSON'):
        d = base / 'bad'
        d.mkdir(parents=True)
        if case == 'a manifest not JSON':
            (d / 'manifest.json').write_text('{"run_site": "necluster"')
        exports = [d]
    elif case == 'an export in a directory that cannot be searched':
        locked = base / 'locked'                  # Path.is_dir() inside it raises EACCES
        (locked / 'export').mkdir(parents=True)
        locked.chmod(0)
        if os.access(locked, os.X_OK):
            locked.chmod(0o755)
            pytest.skip('this account searches a mode-000 directory')
        exports = [locked / 'export']
    else:
        exports = [p7b2_export(base, seed=901).root]
        if 'neutrality' in case:
            neut = [base / 'run_a', base / 'run_b']
            for n in neut:
                n.mkdir()
            write_json(neut[1] / TM.EIGEN_SPEC_JSON, {'build_name': 'p7b2'})
            if case.endswith('(run record)'):
                write_json(neut[0] / TM.EIGEN_RUN_JSON, {'site': 'necluster'})
            elif case.endswith('(spec)'):
                write_json(neut[0] / TM.EIGEN_SPEC_JSON, {'build_name': 'necluster'})
            else:
                write_json(neut[0] / TM.EIGEN_RUN_JSON, {'site': None})
    out = base / 'gates'
    out.mkdir(parents=True)
    (out / 'notes.txt').write_text('x\n')
    argv = ['eigen', 'analyze', *map(str, exports), '--out-dir', str(out)]
    if neut:
        argv += ['--neutrality', *map(str, neut)]
    capsys.readouterr()
    try:
        assert TM.main(argv) == 2
    finally:
        if (base / 'locked').exists():
            (base / 'locked').chmod(0o755)
    err = capsys.readouterr().err
    raw = (f'tfm_msre failed: ValueError: {out} exists and is not empty; outputs are append-only, '
           'choose a fresh directory\n')
    if ANALYZE_LINE_CASES[case]:
        assert err == _tilde(raw, fake.home) and fake.leaks(err) == ['host']
    else:
        assert err == raw


def test_main_message_rule_by_command(tmp_path, monkeypatch):
    """REV-7f893c4-02: _shown_message changes only necluster commands: eigen
    run --site necluster (host name -> 'necluster worker K', or 'necluster
    worker' without a valid index, only where no letter or digit touches
    it; identity '~'), and leaves eigen run --site tnas, generate, an
    export of no run directory and another command byte for byte (MM5,
    MM6)."""
    import argparse
    fk = Fake(tmp_path, monkeypatch)
    text = f'x {FAKE_HOST} {fk.home}/y {FAKE_USER} x{FAKE_HOST} {FAKE_HOST}9'
    for ns in (argparse.Namespace(cmd='eigen', ecmd='run', site='tnas', worker_index=None),
               argparse.Namespace(cmd='eigen', ecmd='generate', site='necluster'),
               argparse.Namespace(cmd='eigen', ecmd='export', run_dir=str(fk.home / 'none')),
               argparse.Namespace(cmd='baseline', bcmd='run', site='necluster')):
        assert TM._shown_message(text, ns) == text
    for wi, label in ((3, LABEL), (None, 'necluster worker'), (-1, 'necluster worker')):
        ns = argparse.Namespace(cmd='eigen', ecmd='run', site='necluster', worker_index=wi)
        assert TM._shown_message(text, ns) == f'x {label} ~/y ~ x{FAKE_HOST} {FAKE_HOST}9'


# ---------------------------------------------------------------- the run-record scrub (-03)

def _obj(fk: Fake) -> dict:
    return {'run_dir': str(fk.home / 'gw' / 'run'), 'host': FAKE_HOST,
            'note': f'account {FAKE_USER}'}


def test_run_record_scrubbed_inside_the_label_with_an_empty_host_name(tmp_path, monkeypatch):
    """REV-7f893c4-03: with platform.node() '' a record written by
    _write_json_run inside _host_label holds neither the fake home nor the
    account (the identity scrub does not depend on the host's own name);
    the state is restored after the block (MN1)."""
    fk = Fake(tmp_path, monkeypatch)
    monkeypatch.setattr(platform, 'node', lambda: '')
    p = tmp_path / 'rec.json'
    with TM._host_label(LABEL):
        TM._write_json_run(p, {'run_dir': str(fk.home / 'gw' / 'run'),
                               'note': f'account {FAKE_USER.upper()}'})
    assert p.read_text() == TM._dumps({'run_dir': '~/gw/run', 'note': 'account ~'})
    assert platform.node() == '' and TM._IN_LABEL[0] is False and TM._REAL_NODE[0] is None


def test_run_record_unscrubbed_outside_the_label(tmp_path, monkeypatch):
    """REV-7f893c4-03: outside _host_label _write_json_run writes the object
    byte for byte (tnas run records), before any block, after one, after an
    exception inside one; a nested block restores the outer state, so a
    write in the outer block is still scrubbed (MN2, MN3)."""
    fk = Fake(tmp_path, monkeypatch)
    obj = _obj(fk)
    raw = TM._dumps(obj)
    assert str(fk.home) in raw and FAKE_HOST in raw and FAKE_USER in raw
    scrubbed = TM._dumps({'run_dir': '~/gw/run', 'host': LABEL, 'note': 'account ~'})
    TM._write_json_run(tmp_path / 'before.json', obj)
    with TM._host_label(LABEL):
        TM._write_json_run(tmp_path / 'inside.json', obj)
    TM._write_json_run(tmp_path / 'after.json', obj)
    with pytest.raises(RuntimeError):
        with TM._host_label(LABEL):
            raise RuntimeError('inside the label')
    assert platform.node() == FAKE_HOST and TM._IN_LABEL[0] is False
    TM._write_json_run(tmp_path / 'after_exc.json', obj)
    with TM._host_label(LABEL):
        with TM._host_label('necluster worker 9'):
            pass
        assert platform.node() == LABEL and TM._REAL_NODE[0] == FAKE_HOST
        TM._write_json_run(tmp_path / 'outer.json', obj)
    got = {n: (tmp_path / f'{n}.json').read_text()
           for n in ('before', 'inside', 'after', 'after_exc', 'outer')}
    assert got == {'before': raw, 'inside': scrubbed, 'after': raw, 'after_exc': raw,
                   'outer': scrubbed}


def test_tnas_run_after_a_failed_necluster_run_is_unscrubbed(tmp_path, monkeypatch, fake,
                                                              capsys):
    """REV-7f893c4-03 end to end: a necluster run that fails inside the label
    (its pre-run check) restores the state, so a tnas run in the same
    process records its run directory and host as they are (MN3)."""
    r = Run(tmp_path, monkeypatch, fake, binary=O1)
    assert r.rc == 2 and r.node_after == FAKE_HOST
    assert TM._IN_LABEL[0] is False and TM._REAL_NODE[0] is None
    t = Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None, build='p7b2',
            name='tnas_run')
    assert t.rc == 0 and t.rec['run_dir'] == str(t.d) and t.rec['host']['hostname'] == FAKE_HOST
    assert str(fake.home) in (t.d / TM.EIGEN_RUN_JSON).read_text()
    capsys.readouterr()


def test_run_necluster_with_an_empty_host_name_is_scrubbed(tmp_path, monkeypatch, fake, capsys):
    """REV-7f893c4-03 end to end: a --site necluster run on a host whose
    platform.node() is '' (env record measured there) writes no fake home
    or account name in any file of its run directory (MN1)."""
    monkeypatch.setattr(platform, 'node', lambda: '')
    r = Run(tmp_path, monkeypatch, fake, log_lines=[f'{fake.home}/x\n', RATES_LOG],
            env=json.dumps({'host': '', 'gate': 'E1',
                            'measured_utc': '2026-10-18T01:02:03+00:00'}))
    assert r.rc == 0, capsys.readouterr().err
    assert r.rec['run_dir'] == '~/gw/run' and r.rec['host']['hostname'] == LABEL
    assert fake.scan(r.d) == {}
    capsys.readouterr()


# ================================================================ 7. real data (opt-in)

def _git_main_runs() -> Path | None:
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    common = Path(p.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent / '00runs'


_SMOKE_MARKER = Path('msre-p3a-smoke-r2-exports') / 'a' / 'manifest.json'


@lru_cache(maxsize=None)
def _smoke_root() -> Path | None:
    """The 00runs directory holding the PA9 smoke of record
    (msre-p3a-smoke-r2-{runs,meta,exports}): MSRNOISE_MSRE_P3A_SMOKE if
    set, else 00runs of this checkout or of the main worktree of a linked
    one."""
    if os.environ.get(SMOKE_ENV):
        cands = [Path(os.environ[SMOKE_ENV])]
    else:
        cands = [ROOT / '00runs', _git_main_runs()]
    for c in cands:
        if c is not None and readable_file(c / _SMOKE_MARKER):
            return c
    return None


@pytest.fixture(scope='module')
def smoke():
    base = _smoke_root()
    if base is None:
        pytest.skip('the PA9 smoke of record (00runs/msre-p3a-smoke-r2-*) is absent or '
                    'unreadable')
    d = {'runs': base / 'msre-p3a-smoke-r2-runs', 'meta': base / 'msre-p3a-smoke-r2-meta',
         'exports': base / 'msre-p3a-smoke-r2-exports', 'base': base}
    for k in ('runs', 'meta', 'exports'):
        if not readable_dir(d[k]):
            pytest.skip(f'the smoke {k} directory is absent or unreadable')
    for lab in ('a', 'b'):
        for n in (TM.EIGEN_RUN_JSON, TM.EIGEN_SPEC_JSON, 'run_info.json'):
            if not readable_file(d['runs'] / lab / n):
                pytest.skip(f'the smoke run ({lab}) record {n} is absent or unreadable')
    yield d


def _j(p):
    return json.loads(Path(p).read_text())


def test_pa9_run_records(smoke):
    """PA9: both runs of the pair on one necluster worker under its label
    (every host field the label, the spec's named build at the pre-run
    check, the neutrality budget at seed 999, full and ifp tally sets, not
    of record), the cluster preflight clear (load <= 32, the E1 CPU model,
    no openmc process), equal runtime libraries with libopenmc, R2's same
    host true, and DX1: the 80 data files of deck c2 and the library index
    (2789cb61...) as I5's record holds them (when the P1 baseline is
    readable)."""
    recs = {lab: _j(smoke['runs'] / lab / TM.EIGEN_RUN_JSON) for lab in 'ab'}
    specs = {lab: _j(smoke['runs'] / lab / TM.EIGEN_SPEC_JSON) for lab in 'ab'}
    infos = {lab: _j(smoke['runs'] / lab / 'run_info.json') for lab in 'ab'}
    labels = {r['site_label'] for r in recs.values()}
    assert len(labels) == 1
    label = labels.pop()
    k = int(re.fullmatch(r'necluster worker (\d+)', label).group(1))
    for lab, rec in recs.items():
        assert (rec['site'], rec['worker_index'], rec['build_name']) == ('necluster', k,
                                                                         'necluster')
        assert rec['host']['hostname'] == label == rec['prerun_check']['host']
        assert infos[lab]['host'] == label
        assert all(p['host'] == label for p in rec['preflight']['polls'])
        assert rec['prerun_check']['build_of_record'] == {'name': 'necluster', 'expected': NB,
                                                         'equal': True}
        assert rec['prerun_check']['pass'] is True and rec['error'] is None
        assert TM.C.binary_values(infos[lab]['openmc_binary']) == NB
        pf = rec['preflight']
        assert pf['pass'] is True and pf['load1'] <= LOAD_MAX and pf['cpu_model'] == CPU_MODEL
        assert pf['openmc_processes'] == 0 and pf['rule'] == TM.CLUSTER_PREFLIGHT_RULE
        libs = rec['runtime_libraries']
        assert libs['ok'] is True and any('libopenmc' in x['name'] for x in libs['libraries'])
        assert rec['env_record']['host_equal'] is True
        assert rec['host_name_policy'] == TM.HOST_NAME_POLICY
        assert rec['data_files']['library_sha256'] == XS and rec['data_files']['complete']
        assert len(rec['data_files']['files_sha256']) == 80
        s = specs[lab]
        assert (s['build_name'], s['build_record'], s['expected_build']) == ('necluster', None, NB)
        assert (s['budget_name'], s['budget'], s['settings']['seed'], s['of_record']) == (
            'neutrality', NEUT_BUDGET, 999, False)
    assert [specs[x]['tally_set'] for x in 'ab'] == ['full', 'ifp']
    assert recs['a']['runtime_libraries']['libraries'] == recs['b']['runtime_libraries'][
        'libraries']
    assert TM._same_host(recs['a'], recs['b'])['pass'] is True
    assert recs['a']['data_files']['files_sha256'] == recs['b']['data_files']['files_sha256']
    bl = smoke['base'] / 'tfm_msre' / '2026-10-14' / 'p1-r1' / 'baseline' / 'baseline_record.json'
    if readable_file(bl):
        i5 = _j(bl)['I5']['values']['data_files']
        assert recs['a']['data_files']['files_sha256'] == i5['files_sha256']
        assert i5['library_sha256'] == XS


def _relinked_export(smoke, tmp: Path) -> Path:
    """A copy of the smoke export whose manifest names the owl copies of its
    run_info, spec and run record (sha256 unchanged)."""
    src = smoke['exports'] / 'a'
    out = tmp / 'export'
    out.mkdir()
    m = _j(src / 'manifest.json')
    for n in m['artifacts_sha256']:
        if not readable_file(src / n):
            pytest.skip(f'the smoke export {n} is absent or unreadable')
        os.symlink(src / n, out / n)            # read only: the record is never written
    for key, n in (('run_info', 'run_info.json'), ('spec', TM.EIGEN_SPEC_JSON),
                   ('run_record', TM.EIGEN_RUN_JSON)):
        p = smoke['runs'] / 'a' / n
        assert sha256(p) == m[key]['sha256'], key
        m[key]['path'] = str(p)
    write_json(out / 'manifest.json', m)
    return out


def test_pa9_export_validates_on_owl(smoke, tmp_path):
    """PA9, R1 as amended: the full run's export opens on owl with no
    refusal; as synced, the chain files (recorded with '~' on the worker)
    read missing, a warning and nothing else; with its manifest relinked to
    the owl copies of the run records the chain verifies (no warning);
    build necluster, site necluster, build record null, E3 passing."""
    root = smoke['exports'] / 'a'
    if not readable_file(root / 'tfm_msre_matrices.npz'):
        pytest.skip('the smoke export npz is absent or unreadable')
    m = _j(root / 'manifest.json')
    assert (m['build_name'], m['run_site'], m['build_record']) == ('necluster', 'necluster', None)
    assert m['identities']['pass']['all'] is True
    ds = tfm.open_artifact(root, strict=False)
    assert ds.checks.refusals == [] and set(ds.checks.warnings) <= {'provenance_chain'}
    rel = _relinked_export(smoke, tmp_path)
    ds = tfm.open_artifact(rel, strict=False)
    assert ds.checks.refusals == [] and ds.checks.warnings == [], ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True
    assert ds.build == (NB['libopenmc_sha256'], NB['commit_hash_printed'])


def test_pa9_e3_with_own_code(smoke):
    """PA9 (E3 at export): on the smoke export's npz, with this module's code
    (test_tfm_msre_p2's nesting by bin centres and aggregation by slices):
    (a) the global collision nu-fission equals each mesh's born-type sum,
    (b) every tallied C2 array aggregates to C1, both <= 1e-12 relative;
    (d) births and born columns of the bins without salt exactly 0, the
    track-length rows there <= 1e-12 of max|array|."""
    root = smoke['exports'] / 'a'
    if not readable_file(root / 'tfm_msre_matrices.npz'):
        pytest.skip('the smoke export npz is absent or unreadable')
    m = _j(root / 'manifest.json')
    a = P2T.load_npz(root / 'tfm_msre_matrices.npz')
    F, Cc = P2T._own_mesh(m['meshes']['C2']), P2T._own_mesh(m['meshes']['C1'])
    glob = float(a['nu_fission_global_mean'])
    for k in ('C2', 'C1'):
        assert abs(float(a[f'{k}_bt_nu_fission_mean'].sum()) - glob) <= 1e-12 * abs(glob)
    nm = P2T.own_nesting(F, Cc)
    for stem, ax in P2T.STEMS.items():
        agg = P2T.aggregate(a[f'C2_{stem}_mean'], [i for i, x in enumerate(ax) if x in 'db'],
                            nm, Cc.n)
        c1 = a[f'C1_{stem}_mean']
        assert float(np.max(np.abs(agg - c1))) <= 1e-12 * float(np.max(np.abs(c1))), stem
    for k in ('C2', 'C1'):
        vol, salt = a[f'{k}_bin_volume_cm3'], a[f'{k}_salt_volume_cm3']
        off = np.flatnonzero(~(salt > P2T.FUELED_TAU * vol))
        assert off.size > 0
        assert not np.any(a[f'{k}_birth_fraction'][off])
        for stem, ax in P2T.STEMS.items():
            x = a[f'{k}_{stem}_mean']
            if 'b' in ax:
                assert not np.any(np.take(x, off, axis=ax.index('b'))), (k, stem)
            if stem == 'nu_fission_tl':
                rows = np.take(x, off, axis=ax.index('d'))
                assert float(np.max(np.abs(rows))) <= 1e-12 * float(np.max(np.abs(x)))


@needs_h5py
def test_pa9_r2_relative_differences_rederived(smoke):
    """PA9 (R2's values): k_combined, IFP beta_eff and Lambda_eff of run (a)
    (from its export: the statepoint k_combined and the IFP tally means)
    and run (b) (its state point, read here: the unfiltered IFP tally's
    sums / realizations) agree within 1e-12 relative (card P3 R2); run (a)'s
    state point stays on the cluster, so its bank bytes are not compared
    here."""
    import h5py
    root = smoke['exports'] / 'a'
    spb = smoke['runs'] / 'b' / 'statepoint.20.h5'
    if not (readable_file(root / 'tfm_msre_matrices.npz') and readable_file(spb)):
        pytest.skip('the smoke export npz or run (b) state point is absent or unreadable')
    a = P2T.load_npz(root / 'tfm_msre_matrices.npz')
    ka = float(a['k_combined_mean'])
    va = {'k': ka, 'beta': float(a['ifp_beta_num_mean']) / float(a['ifp_denom_mean']),
          'lambda': float(a['ifp_time_num_mean']) / (float(a['ifp_denom_mean']) * ka)}
    with h5py.File(spb, 'r') as f:
        kb = float(f['k_combined'][()][0])
        ifp = None
        for name in f['tallies']:
            g = f['tallies'][name]
            if not name.startswith('tally ') or int(g['n_filters'][()]) != 0:
                continue
            scores = [s.decode() for s in g['score_bins'][()]]
            n = int(g['n_realizations'][()])
            res = g['results'][()]
            ifp = {s: float(res[0, j, 0]) / n for j, s in enumerate(scores)}
    vb = {'k': kb, 'beta': ifp['ifp-beta-numerator'] / ifp['ifp-denominator'],
          'lambda': ifp['ifp-time-numerator'] / (ifp['ifp-denominator'] * kb)}
    for q in va:
        assert abs(va[q] / vb[q] - 1.0) <= 1e-12, (q, va[q], vb[q])
    assert ka == _j(root / 'manifest.json')['statepoint_metadata']['k_combined'][0]


def test_pa9_sha256sums_verify_on_owl(smoke):
    """PA9 (SB1-SB2 caps): every file the cluster's SHA256SUMS lists and the
    capped sync-back brought to owl has its sha256; the files absent here
    are state points and summary files only."""
    sums = smoke['meta'] / 'checks' / 'SHA256SUMS'
    if not readable_file(sums):
        pytest.skip('the smoke SHA256SUMS is absent or unreadable')
    present, absent = 0, []
    for line in sums.read_text().splitlines():
        want, rel = line.split(maxsplit=1)
        top, rest = rel.split('/', 1)
        top = {'pair': 'runs'}.get(top, top)       # the pair's run root synced as runs/
        p = smoke['base'] / f'msre-p3a-smoke-r2-{top}' / rest
        if readable_file(p):
            assert sha256(p) == want, rel
            present += 1
        else:
            absent.append(rel)
    assert present > 0
    assert all(re.search(r'(statepoint\.\d+|summary)\.h5$', x) for x in absent), absent


# ---------------------------------------------------------------- PA8 on the P2 records

@lru_cache(maxsize=None)
def _p2_root() -> Path | None:
    return P2T._runs_root()


@pytest.fixture(scope='module')
def p2_records():
    base = _p2_root()
    if base is None:
        pytest.skip('the P2 records (00runs/tfm_msre/2026-10-15/p2-r1) are absent or unreadable')
    p2 = base / 'tfm_msre' / '2026-10-15' / 'p2-r1'
    d = {'p2': p2, 'exports': {s: p2 / 'exports' / f'seed{s}' for s in (901, 902)},
         'checks': p2 / 'checks', 'base': base}
    for s, e in d['exports'].items():
        if not readable_file(e / 'manifest.json') or not readable_file(
                e / 'tfm_msre_matrices.npz'):
            pytest.skip(f'the pilot export of seed {s} is absent or unreadable')
    if not readable_dir(d['checks']):
        pytest.skip('the P2 check records are absent or unreadable')
    yield d


#: the check outcomes of the P2 pilot exports (python -m msrnoise.tfm with
#: --compare-h5) and the P2 trial gate records under master f6d041d's
#: validator, measured by the test author (PA8: the same outcomes after P3a)
PA8_EXPORT_STATUSES = {
    'born_type_consistency': 'pass', 'cylindrical_mesh': 'pass', 'derived_consistency': 'pass',
    'exporter_self_checks': 'pass', 'fixed_strings': 'pass', 'integrity': 'pass',
    'kernel_containment': 'skip', 'kinetics_eligibility': 'info', 'layout': 'pass',
    'manifest_present': 'pass', 'msre_identities': 'pass', 'npz_equals_h5': 'pass',
    'producer_registered': 'pass', 'provenance_chain': 'pass', 'stationarity': 'pass',
    'transposition': 'pass', 'values': 'pass'}
PA8_GATE_D2_STATUSES = {
    'gate_record_build_record': 'pass', 'gate_record_exports': 'pass', 'gate_record_kind': 'pass',
    'gate_record_neutrality': 'pass', 'gate_record_of_record': 'warn', 'gate_record_pass': 'pass',
    'gate_record_pinned': 'pass', 'gate_record_results': 'pass'}
PA8_GATE_D2_SUMMARY = {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                       'R4_refinement': True, 'R5_k': None, 'R6_prompt_k': None}
PA8_GATE_D2_REFERENCE = 'fa9c607bf0cbaf502d34994f88b7d8e780ab22aa188ca4cdae987e7435df1123'


@needs_h5py
def test_pa8_pilot_exports_check_outcomes_unchanged(p2_records):
    """PA8: the P2 pilot exports give the check outcomes they gave under
    master f6d041d's validator: every check's status, no refusal and no
    warning, the chain verified on the build O1 with no build name recorded
    (a P2 export has none)."""
    for s, root in p2_records['exports'].items():
        if not readable_file(root / 'tfm_msre_matrices.h5'):
            pytest.skip('the pilot h5 copy is absent or unreadable')
        ds = tfm.open_artifact(root, strict=False, compare_h5=True)
        st = {k: v['status'] for k, v in ds.checks.to_dict()['checks'].items()}
        assert st == PA8_EXPORT_STATUSES, (s, st)
        assert ds.checks.refusals == [] and ds.checks.warnings == []
        v = ds.checks.checks['provenance_chain']['values']
        assert 'build_name' not in v and v['build'] == O1 and v['chain_verified'] is True
        assert v['build_record']['sha256'] == O1_BUILD_RECORD
        assert ds.build == (O1['libopenmc_sha256'], O1['commit_hash_printed'])


def test_pa8_p2_trial_gate_records_load_as_before(p2_records):
    """PA8: the P2 trial gate records load with the outcome they had under
    master f6d041d: analyze_owner_d (no manifest) refused by
    gate_record_present; analyze_owner_d2 accepted with the of_record
    warning, its summary (no XB1), its O1 build, two pins and its
    neutrality reference."""
    d1 = p2_records['checks'] / 'analyze_owner_d'
    d2 = p2_records['checks'] / 'analyze_owner_d2'
    if not (readable_dir(d1) and readable_file(d2 / 'manifest.json')):
        pytest.skip('the P2 trial gate records are absent or unreadable')
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(d1, '0' * 64)
    assert exc.value.record.refusals == ['gate_record_present']
    gr = V.load_gate_record(d2, sha256(d2 / 'manifest.json'))
    st = {k: v['status'] for k, v in gr.record.to_dict()['checks'].items()}
    assert st == PA8_GATE_D2_STATUSES
    assert gr.gate_summary == PA8_GATE_D2_SUMMARY
    assert gr.builds == [(O1['libopenmc_sha256'], O1['commit_hash_printed'])]
    assert gr.neutrality_reference == PA8_GATE_D2_REFERENCE and len(gr.pinned_artifacts) == 2


def test_pa8_tool_p2_pilot_k_are_the_pilot_manifests(p2_records):
    """XB2's P2 pilot values in the tool are the pilot exports' statepoint
    k_combined (mean, sd), by manifest sha256."""
    for s, root in p2_records['exports'].items():
        m = _j(root / 'manifest.json')
        assert TM.P2_PILOT_K[s]['k_combined'] == tuple(m['statepoint_metadata']['k_combined'])
        assert TM.P2_PILOT_K[s]['manifest_sha256'] == sha256(root / 'manifest.json')


def test_xb1_and_r6_on_the_p1_baseline_record(p2_records, tmp_path, monkeypatch, capsys, fake):
    """With the P1 baseline record of record (sha256 5b9002c6..., Z8): XB1
    reads I5's k_combined (0.99136147 +- 1.5363e-4) and R6 I6's k_p and
    build (O1, tnas); the analyze needs no stand-in pin."""
    bl = p2_records['base'] / 'tfm_msre' / '2026-10-14' / 'p1-r1' / 'baseline' / \
        'baseline_record.json'
    if not readable_file(bl):
        pytest.skip('the P1 baseline record is absent or unreadable')
    assert sha256(bl) == TM.BASELINE_SHA256
    brec = _j(bl)
    a = Analyze(tmp_path, monkeypatch, baseline=None, seeds=(1, 2, 3, 4, 5), ks=_ks_at(1.0),
                extra=['--baseline-record', str(bl)])
    assert a.rc == 0, capsys.readouterr().err
    x = a.gates['XB1_k_vs_I5']
    k5, sd5 = brec['I5']['values']['k_combined']
    assert (x['k_I5'], x['sd_I5']) == (k5, sd5)
    assert abs(k5 - 0.99136147) < 5e-9 and abs(sd5 - 1.5363e-4) < 5e-9
    assert math.isclose(x['z'], _xb1_hand([a.values[s]['k'] for s in sorted(a.values)], k5,
                                          sd5), rel_tol=1e-12)
    r6 = a.gates['R6_prompt_k']
    assert (r6['k_p_I6'], r6['k_p_I6_sd']) == tuple(brec['I6']['k_p'])
    assert r6['sides']['I6'] == {'build': dict(O1, name='p7b2'), 'sites': ['tnas']}
    capsys.readouterr()
