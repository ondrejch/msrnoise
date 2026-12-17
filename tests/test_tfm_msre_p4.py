"""TASK-20261012-04 P4 (card section "P4 -- Static MSRE kernels (cases of
record)"; the names of the addendum of 2026-10-13, section 2 (k); the
execution record of 2026-10-20 and 2026-10-21: owner decisions B2, regional
additivity totals, B3, the ``two_moment_own`` variant, and the post-results
C1 register entry): the static MSRE cases ``configs/tfm/msre_c2_C2.yaml``
and ``msre_c2_C1.yaml``, their register ``configs/tfm/registers/msre_c2.yaml``,
the producer label of def. D9 and the regional-total partition rule.

References are the test author's own:

* **Layout (def. D2).** The region cell sets written here from D2 alone
  (flat index ``d = ir + nr iz``; C2: 12 r x 28 z, lower head ``iz`` 0-3,
  core ``iz`` 4-23 with rings ``ir`` 0-9, the can ``ir`` 10 and the
  downcomer ``ir`` 11, upper head ``iz`` 24-27; C1: 7 x 14, heads 2 + 2
  layers, 5 rings, can 5, downcomer 6). The core region is rings plus can
  (so the four regions partition the mesh), the halves split the core
  layers in two. On the real data the exports' production per bin shows
  the same layout: the can column carries no production in exactly the
  core layers.
* **Case content and thresholds.** The card's P4 text and S1 values
  (written here), the TRIGA R1 case's values (``triga_p3_R1.yaml``,
  raw YAML) for the shared keys, and the C1 case as the C2 case on the
  exchange mesh (every resolved key equal but the mesh-bound ones).
* **Loader digests.** The case sha256 and physics_sha256 of both cases,
  pinned here, equal to the runs of record (real data); the register pin
  enters sha256 only (physics unchanged by 65d238b).
* **Register.** Its sha256 equals both pins; entries and patterns as
  written here from S2 and the 2026-10-21 decision; an own ``fnmatchcase``
  reading (a candidate is registered by an entry whose present keys all
  match; a missing key matches everything) over the decade bands of the
  grid gives exactly the bands above beta/Lambda; the C1 entries mirror the
  C2 ones; 2408112's register (git) is the current one without the C1 pair.
* **Partition rule (B2).** Loader refusals on the shipped C2 case changed
  in one item each (a part set short of the total's region, a superset, a
  swapped bin at equal count, overlap, an unknown total, a part of another
  kind or without a region: a source total with absorption parts and an
  absorption total with a source part, where the types agree and the kind
  alone refuses); each total in one partition (a repeated total, uniform or
  regional, with other parts, is refused, while two totals with the same
  parts load); a regional total of one part (the total itself, a mode on
  an alias of its region, or a part short of it) is refused at load, after
  each part's own checks; a uniform total of one part loads (the bin count
  is known at run time only); the run-time ``_check_partition`` on stand-in
  modes (both branches, duplicates, one part: the whole mesh or the
  total's region refused as vacuous, a short one part with the coverage
  message first); runs on the synthetic TFM-MSRE P2
  exports of ``test_tfm_flow_cases`` (static and flowing, with a regional
  total) whose additivity values are recomputed here from the npz, per
  operator, replica and total; a uniform partition short of the mesh and a
  one-part uniform partition of the whole mesh load and are refused at run
  time (``TFMDataError``, exit 2, no manifest), each with its own message.
* **Labels (D9, S5).** ``applicability`` on stand-in replica sets of every
  registered producer; every ``applicability`` value in the manifests of
  the synthetic static (MSRE), flowing (MSRE) and TRIGA (``test_tfm_c_p5``
  synthetic TFM-B P3 exports) runs, the npz included; the uniform-only
  additivity definition is the pre-P4 text, character for character.
* **Real data** (``00runs/``; every test skips when a file is absent or
  unreadable, ``path_probe``): the runs of record ``tfm_msre/2026-10-21/
  p4-r2/{C2,C1}``, the history ``p4-r1``, the P3 gate record and the
  exports. From the npz: the additivity (both partitions, every operator
  and replica), TFM against its own PK, k and k/sum M - 1 against the gate
  record, the backward error, the S3 claim spreads from the replica means,
  the cross mesh against the C1 case; from the records: the parameter and
  Lambda-convention identities against the gate record; the register
  reading; r2 against r1 (bitwise but case_sha256), and with 2408112's
  register p4-r1/C1's 8 unregistered pk_ifp candidates (S4).

Opt-in: ``MSRNOISE_MSRE_P4_FULL=1`` reruns C1 (about 85 s with 12 threads)
and the TRIGA case A (about 70 s) from this tree and compares them with
their references (A: bitwise but case_sha256 and source_sha256, the
Every-phase rule), and opens the exports through
``run_tfm._open_exports``; ``MSRNOISE_MSRE_P4_C2=1`` reruns C2 (about 12 min).
Since TASK-20261012-04 P8a (Q40: the P8a reruns are the new bitwise
references; P8a refines the Perron vector, which moves every x0-, k- and
solve-derived array at the roundoff level) the references are
``tfm_msre/2026-11-05/p8a-r2/{C1,C2}`` and ``tfm_c/2026-11-05/p8a-r2/A``;
p4-r2 and ``tfm_c/2026-10-11/p8-r1/A`` stay the records the stored-data
tests read.

Mutants (implementer MA1-MA8, MB1-MB8, MC1-MC8, MD1-MD10; test author
TA1-TA13, TB1-TB8; verifier V2): the kill matrix is in the test author's
report; every one is killed by a default-suite test that needs no
``00runs/``.
"""
from __future__ import annotations

import contextlib
import copy
import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config
from msrnoise.tfm import compare, readers
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm, tfm_exports

import test_tfm_c_p5 as P5
import test_tfm_flow_cases as FC
from path_probe import readable_dir, readable_file
from support_history import canon_sha256
from test_tfm_c_p5 import p5x  # noqa: F401  (module fixture: synthetic TFM-B P3 exports)
from test_tfm_flow_cases import xp  # noqa: F401  (module fixture: synthetic TFM-MSRE exports)

ROOT = Path(__file__).resolve().parents[1]
PKG_PARENT = str(Path(msrnoise.__file__).resolve().parent.parent)
TFM_CFG = ROOT / 'configs' / 'tfm'
CASES = {'C2': TFM_CFG / 'msre_c2_C2.yaml', 'C1': TFM_CFG / 'msre_c2_C1.yaml'}
REGISTER = TFM_CFG / 'registers' / 'msre_c2.yaml'
TRIGA = {'A': TFM_CFG / 'triga_p3_A.yaml', 'R1': TFM_CFG / 'triga_p3_R1.yaml'}
FULL = os.environ.get('MSRNOISE_MSRE_P4_FULL') == '1'
FULL_C2 = os.environ.get('MSRNOISE_MSRE_P4_C2') == '1'
RECORDS_ENV = 'MSRNOISE_MSRE_P4_RECORDS'

# ------------------------------------------------------------------ card values

MSR_STATIC = 'msr_static_fuel_workflow_verification'      # def. D9 (P4 cases)
SOLID = 'solid_fuel_workflow_verification'                # def. D9 (TRIGA keeps it)
FLOW = 'msr_flowing_fuel_model'                           # def. D9 (flowing)
#: the additivity definition of a uniform-only partition before P4 (2ee6378's
#: tfm_exports, static and flowing): TRIGA manifests keep it character for character
BASE_ADD_DEF = ('pointwise |sum of the regional modes - uniform mode| / |uniform mode|, '
                'every detector, omega, operator and replica')
BASE_FLOW_ADD_DEF = 'flowing kernels: ' + BASE_ADD_DEF

#: loader digests (case sha256, physics_sha256) of the cases at 65d238b: those of the runs
#: of record p4-r2 .. p8a-r2 (the cases carried no reporting.wp5 block then)
DIGESTS_P4 = {'C2': ('d5ac76bd2b8c69bf3e96431c315f3c272f4408137a8738e20b266e880e603b9e',
                     'd6e2c362700631893542e1cef7459cb0f0899dbb1a27b5ac540977859d837a39'),
              'C1': ('8d5584ce429b5cf218e474a4ada8f5272837992b431fa0c8baad65f87f9f8277',
                     'd2115e97aa3275318d5019574cd70e7d9b050d7a47fa9848766fb6a4e492ee01')}
#: loader digests of the committed cases since TASK-20261012-04 P9 (ace95e4: the reporting.wp5
#: block moves the case sha256; the physics digest is the P4 one: the block is reporting only)
#: (retargeted from the P4 pin, tests/test_tfm_msre_p9.py has the file-byte checks)
DIGESTS = {'C2': ('305aac9d77b5bbc9b29921bc52ec786e2b36f26ab0fcfb6ffe970af881424e43',
                  DIGESTS_P4['C2'][1]),
           'C1': ('5821f3c7cd0909952d7804f00839436e0791119886bb221e0b8ae17d5fe07937',
                  DIGESTS_P4['C1'][1])}
REGISTER_SHA = '72f1e54794c925e322bd099950aa3802b43ea5696bb02a948fad9392382bc183'
CODE_SHA = '2408112'            # configs and register committed before the run of record (S2)
REGISTER_SHA_2408112 = '4e6b1ac5b4ac4e41a01fb7a1c4e00478f64847fb27b7470e4d09ded75767a21c'
BASE_SHA = '2ee6378'            # master at the P4 dispatch

#: def. D2: (nr, nz, core rings, lower-head layers, upper-head layers)
D2 = {'C2': (12, 28, 10, 4, 4), 'C1': (7, 14, 5, 2, 2)}
N_BINS = {'C2': 336, 'C1': 98}
SEEDS = (1, 2, 3, 4, 5)
EXPORTS_REL = 'msre-p3-r1-exports-full'
GATE_REL = Path('tfm_msre') / '2026-10-20' / 'p3-r1' / 'gate_record' / 'manifest.json'
P4R2 = Path('tfm_msre') / '2026-10-21' / 'p4-r2'
P4R1 = Path('tfm_msre') / '2026-10-21' / 'p4-r1'
P8R1_A = Path('tfm_c') / '2026-10-11' / 'p8-r1' / 'A'
#: the P8a reruns, the bitwise references of the opt-in reruns (TASK-20261012-04 P8a, Q40)
P8AR2 = Path('tfm_msre') / '2026-11-05' / 'p8a-r2'
#: the P9 runs of record (reporting.wp5 on the MSRE cases): the references of the wp5_ arrays
P9R1 = Path('tfm_msre') / '2026-11-12' / 'p9-r1'
P8AR2_A = Path('tfm_c') / '2026-11-05' / 'p8a-r2' / 'A'

REGION_IDS = ['core', 'downcomer', 'lower_head', 'upper_head', 'core_lower', 'core_upper']
PARTITIONS = [{'total': 'nu', 'parts': ['nu_core', 'nu_downcomer', 'nu_lower_head',
                                        'nu_upper_head']},
              {'total': 'nu_core', 'parts': ['nu_core_lower', 'nu_core_upper']}]
#: card P4 S1 (the TRIGA thresholds), as YAML writes them in both cases
VERIFICATION = {
    'max_backward_error': 1e-12,
    'identity': {'gate_record': 'msre_gates_p3', 'parameters_rtol': 1e-10, 'k_rtol': 1e-12,
                 'k_over_sum_M_atol': 1e-12,
                 'residue': {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10},
                 'lambda_conventions': {'rtol': 1e-4, 'eigen_variant': 'primary'},
                 'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                        'omega_max': 10.0, 'rtol': 2e-3},
                 'additivity': {'rtol': 1e-13, 'partitions': PARTITIONS}}}
GATE_LIMITS = {'identity_parameters': 1e-10, 'identity_k': 1e-12, 'residue_delay': 1e-12,
               'residue_flight': 1e-10, 'lambda_conventions': 1e-4, 'pk_tfm_own': 2e-3,
               'additivity': 1e-13, 'backward_error': 1e-12, 'discrepancy_register': 0.0}
PRIMARY_OP = {'grouping': 'pooled', 'normalization': 'critical', 'kernel_policy': 'two_moment',
              'delayed_kernel': 'element', 'shape_source': 'pooled'}
#: the variants of card P4 and B3, as (id, keys that differ from the primary)
VARIANTS = [('exponential', {'kernel_policy': 'exponential', 'shape_source': 'own'}),
            ('gamma', {'kernel_policy': 'gamma', 'shape_source': 'own'}),
            ('two_moment_own', {'shape_source': 'own'}),
            ('family', {'grouping': 'family'}),
            ('blind', {'grouping': 'blind'})]
LABELS = ['primary'] + [v for v, _ in VARIANTS]
#: groupings of the gate record's resolved parameters per operator label
GROUPING = {'primary': 'pooled', 'exponential': 'pooled', 'gamma': 'pooled',
            'two_moment_own': 'pooled', 'family': 'family', 'blind': 'blind'}
#: the register of S2 and of the owner's decision of 2026-10-21 (C1 pair)
ABOVE = '1e[123]..1e[234]'
REGISTER_MATCH = {
    'born-type-independence': {'comparison': 'none'},
    'C2-lambda-vs-ifp': {'comparison': 'C2:pk_ifp', 'band': ABOVE},
    'C2-lambda-vs-ifp-scalar': {'comparison': 'C2:pk_ifp', 'observable': 'Lambda_c',
                                'band': 'scalar'},
    'C1-lambda-vs-ifp': {'comparison': 'C1:pk_ifp', 'band': ABOVE},
    'C1-lambda-vs-ifp-scalar': {'comparison': 'C1:pk_ifp', 'observable': 'Lambda_c',
                                'band': 'scalar'},
    'cross-mesh-C1': {'comparison': 'C2:cross_mesh_C1', 'band': ABOVE},
    'kernel-form': {'comparison': '*:pk_tfm_own', 'band': ABOVE}}
C1_PAIR = ('C1-lambda-vs-ifp', 'C1-lambda-vs-ifp-scalar')
#: the decade bands of the 1e-2..1e4 rad/s grid, as the comparison names them
DECADES = [f'1e{a}..1e{a + 1}' for a in range(-2, 4)]


# ------------------------------------------------------------------ helpers

def _clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """run_tfm records the repository state through git: no inherited GIT_*
    variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


@lru_cache(maxsize=None)
def loaded(mesh: str) -> dict:
    return config.load_tfm_case(CASES[mesh])


def cells(mesh: str, rid: str) -> list:
    """The loader's resolved cell list of a region."""
    return loaded(mesh)['regions'][rid]['cells']


def d2_regions(mesh: str) -> dict:
    """The six regions of def. D2 as sorted cell lists (flat d = ir + nr iz)."""
    nr, nz, rings, lo, up = D2[mesh]
    core_layers = list(range(lo, nz - up))
    half = len(core_layers) // 2

    def block(layers, columns):
        return sorted(ir + nr * iz for iz in layers for ir in columns)
    return {'core': block(core_layers, range(rings + 1)),            # rings and the can
            'downcomer': block(core_layers, [rings + 1]),
            'lower_head': block(range(lo), range(nr)),
            'upper_head': block(range(nz - up, nz), range(nr)),
            'core_lower': block(core_layers[:half], range(rings + 1)),
            'core_upper': block(core_layers[half:], range(rings + 1))}


def labels_in(obj, path='') -> list:
    """Every (path, value) of an ``applicability`` key in a JSON tree."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'applicability':
                out.append((f'{path}/{k}', v))
            out += labels_in(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += labels_in(v, f'{path}[{i}]')
    return out


def _strip(cands) -> list:
    """Candidates without the register's verdict keys."""
    return [{k: v for k, v in c.items() if k not in ('registered_by', 'recurrence_of')}
            for c in cands]


def registered_by(cand: dict, entries) -> list:
    """The own register reading: the ids of the entries whose present match
    keys all match the candidate (fnmatchcase; a missing key matches)."""
    return [e['id'] for e in entries
            if all(fnmatch.fnmatchcase(str(cand[key]), pat)
                   for key, pat in e['match'].items())]


def own_additivity(k: np.ndarray, modes: list, total: str, parts: list) -> np.ndarray:
    """|sum of the parts - total| / |total| per replica (max over omega,
    detector) of K[replica, omega, detector, mode]."""
    s = 0
    for p in parts:
        s = s + k[..., modes.index(p)]
    t = k[..., modes.index(total)]
    return (np.abs(s - t) / np.abs(t)).max(axis=(1, 2))


def k_of(z: dict, label: str, prefix: str = 'K') -> np.ndarray:
    return z[prefix] if label == 'primary' else z[f'{prefix}_variant_{label}']


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _git(*args, timeout=120, **kw):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True,
                          timeout=timeout, env=_clean_env(), **kw)


@lru_cache(maxsize=None)
def _git_has(rev: str) -> bool:
    """True when this tree is the top level of a git checkout holding rev (an
    exported tree inside another repository's directory is not)."""
    if shutil.which('git') is None:
        return False
    try:
        top = _git('rev-parse', '--show-toplevel', timeout=60, text=True)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != ROOT.resolve():
            return False
        return _git('cat-file', '-e', f'{rev}^{{commit}}', timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _git_show(rev: str, path: str) -> bytes:
    p = _git('show', f'{rev}:{path}')
    assert p.returncode == 0, p.stderr
    return p.stdout


def _git_src(rev: str, dest: Path) -> Path:
    """``git archive <rev> src`` extracted under dest; returns its src."""
    tar = dest / f'{rev}.tar'
    with open(tar, 'wb') as fh:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', rev, 'src'], stdout=fh,
                           timeout=120, env=_clean_env())
    assert p.returncode == 0
    with tarfile.open(tar) as t:
        t.extractall(dest / rev, filter='data')
    return dest / rev / 'src'


def _copy_case(tmp: Path, mesh: str, edit=None) -> Path:
    """The committed case (raw YAML) with ``edit(case)`` applied, written to
    tmp/configs/tfm with the register beside it (paths as committed)."""
    d = tmp / 'configs' / 'tfm'
    (d / 'registers').mkdir(parents=True, exist_ok=True)
    shutil.copy(REGISTER, d / 'registers' / REGISTER.name)
    case = raw(CASES[mesh])
    if edit is not None:
        edit(case)
    p = d / CASES[mesh].name
    p.write_text(yaml.safe_dump(case, sort_keys=False))
    return p


# ================================================================ config layout

@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_regions_are_the_d2_bin_classes(mesh):
    """Every region of the case is D2's cell set: the core holds the core
    rings and the salt-free can column (iz of the core layers), the
    downcomer the outer column, the heads whole layers, the halves the
    lower and upper half of the core layers (C2 iz 4-13 and 14-23); the
    four regions partition the mesh and the halves partition the core."""
    case = loaded(mesh)
    own = d2_regions(mesh)
    assert list(case['regions']) == REGION_IDS
    for rid in REGION_IDS:
        assert sorted(cells(mesh, rid)) == own[rid], rid
    four = [b for rid in REGION_IDS[:4] for b in own[rid]]
    assert sorted(four) == list(range(N_BINS[mesh]))
    halves = own['core_lower'] + own['core_upper']
    assert sorted(halves) == own['core'] and len(set(halves)) == len(halves)
    assert len(own['core_lower']) == len(own['core_upper'])
    nr, nz, rings, lo, up = D2[mesh]
    if mesh == 'C2':        # the card's text: core lower half iz 4-13, upper iz 14-23
        assert {b // nr for b in own['core_lower']} == set(range(4, 14))
        assert {b // nr for b in own['core_upper']} == set(range(14, 24))
    assert case['source']['mesh'] == mesh and nr * nz == N_BINS[mesh]


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_operator_variants_modes_detectors_and_grid(mesh):
    """Card P4 'Case content': the pooled, critical, two_moment, element,
    pooled-shape primary; the variants exponential and gamma (own shapes),
    two_moment_own (B3: the primary with own shapes and nothing else),
    family and blind (the primary with another grouping); the uniform nu,
    one nu per region and the uniform source; births, production and
    production per region; no absorption mode (TRIGA OD-2); 61 log points
    1e-2 to 1e4 rad/s; 12 threads; five replicas, seeds 1-5 of the P3
    exports, and the P3 gate record."""
    case = loaded(mesh)
    op = case['operator']
    assert {k: op[k] for k in PRIMARY_OP} == PRIMARY_OP
    assert [v['id'] for v in case['variants']] == [v for v, _ in VARIANTS]
    for v, diff in VARIANTS:
        got = next(x for x in case['variants'] if x['id'] == v)
        changed = {k: got[k] for k in op if got[k] != op[k]}
        assert changed == diff, v
    modes = case['modes']
    assert [(m['id'], m['kind'], m.get('region')) for m in modes] == (
        [('nu', 'production_scaling', None)]
        + [(f'nu_{r}', 'production_scaling', r) for r in REGION_IDS]
        + [('src', 'source', None)])
    assert all(m.get('types', 'all') == 'all' for m in modes if m['kind'] != 'source')
    assert not any(m['kind'] == 'absorption' for m in modes)
    dets = case['detectors']
    assert [(d['id'], d['kind'], d.get('region')) for d in dets] == (
        [('births', 'births', None), ('production', 'production', None)]
        + [(f'production_{r}', 'production', r) for r in REGION_IDS])
    assert case['frequency'] == {'unit': 'rad/s', 'min': 1e-2, 'max': 1e4, 'n_points': 61,
                                 'spacing': 'log'}
    assert case['threads'] == 12
    src = raw(CASES[mesh])['source']
    assert [(r['id'], r['path']) for r in src['replicas']] == [
        (f'seed{s}', f'../../00runs/{EXPORTS_REL}/seed{s}') for s in SEEDS]
    assert [(g['id'], g['path']) for g in src['gate_records']] == [
        ('msre_gates_p3', f'../../00runs/{GATE_REL.as_posix()}')]
    assert 'fixed_source' not in src


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_thresholds_are_the_card_s1_values(mesh):
    """S1: the verification block is the card's (written here), the
    thresholds shared with the TRIGA R1 case equal its values, the eigen
    variant of the Lambda conventions is the two_moment primary, and the
    additivity partitions are nu = the four regions and nu_core = the two
    halves (B2)."""
    ver = raw(CASES[mesh])['verification']
    assert ver == VERIFICATION
    r1 = raw(TRIGA['R1'])['verification']
    assert ver['max_backward_error'] == r1['max_backward_error']
    for key in ('parameters_rtol', 'k_rtol', 'k_over_sum_M_atol', 'residue', 'pk'):
        assert ver['identity'][key] == r1['identity'][key], key
    assert ver['identity']['lambda_conventions']['rtol'] == \
        r1['identity']['lambda_conventions']['rtol']
    assert ver['identity']['additivity']['rtol'] == r1['identity']['additivity']['rtol']
    case = loaded(mesh)
    assert case['operator']['kernel_policy'] == 'two_moment'      # the eigen variant
    assert case['verification']['identity']['additivity']['partitions'] == PARTITIONS


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_reporting_as_the_triga_r1_case_and_the_register_pin(mesh):
    """Reporting as TRIGA R1: statistics with the D4 band (pooled and
    leave-one-out), PK with TFM-own and IFP parameters (floor 2e-3), the
    systematics kernel_form (exponential, gamma), shape_source
    (two_moment_own) and grouping (family, blind) against the primary; the
    cross mesh C1 (the primary's operator, floor 2e-2) and the OD-3 claim
    rule in the C2 case only; the register pinned with require_registered."""
    rep = loaded(mesh)['reporting']
    r1 = raw(TRIGA['R1'])['reporting']
    assert rep['statistics'] == {'pooled_estimate': True, 'loo': True,
                                 'band': {'k_stat': 2.0, 'pooled_bias_above_rad_s': 100.0}}
    assert rep['statistics']['band'] == r1['statistics']['band']
    assert rep['pk'] == {'ifp': True, 'floor': {'eps_rel': 2e-3}, 'modes': ['nu', 'src'],
                         'detectors': ['births', 'production']}
    assert rep['pk']['floor'] == r1['pk']['floor']
    assert rep['systematics'] == [
        {'reference': 'primary', 'id': 'kernel_form', 'variants': ['exponential', 'gamma']},
        {'reference': 'primary', 'id': 'shape_source', 'variants': ['two_moment_own']},
        {'reference': 'primary', 'id': 'grouping', 'variants': ['family', 'blind']}]
    assert rep['spatial'] == {'modes': ['nu', 'src']} and rep['static_products'] is True
    reg = rep['register']
    assert reg['path'] == 'registers/msre_c2.yaml' and reg['require_registered'] is True
    assert reg['sha256'] == REGISTER_SHA == sha256_file(REGISTER)
    assert Path(reg['resolved_path']) == REGISTER.resolve()
    if mesh == 'C2':
        cm = rep['cross_mesh']
        assert cm['id'] == 'C1' and cm['mesh'] == 'C1'
        assert {k: cm['operator'][k] for k in PRIMARY_OP} == PRIMARY_OP
        assert cm['operator'] == loaded('C2')['operator']
        assert cm['modes'] == ['nu', 'src'] and cm['detectors'] == ['births', 'production']
        assert cm['floor'] == {'eps_rel': 2e-2} == r1['cross_mesh']['floor']
        assert rep['claim_rule'] == {'gain_max': 2e-2, 'phase_max_rad': 2e-2} == \
            r1['claim_rule']
    else:
        assert 'cross_mesh' not in rep and 'claim_rule' not in rep


def test_c1_case_is_the_c2_case_on_the_exchange_mesh():
    """The C1 case resolves as the C2 case but for the mesh-bound keys: name,
    description, source mesh, region cells, outputs dir, and C2's cross mesh
    and claim rule."""
    a = copy.deepcopy(loaded('C2')['resolved_config'])
    b = copy.deepcopy(loaded('C1')['resolved_config'])
    for c in (a, b):
        for key in ('name', 'description', 'regions', 'outputs'):
            c.pop(key)
        c['source'].pop('mesh')
        c['reporting'].pop('cross_mesh', None)
        c['reporting'].pop('claim_rule', None)
    assert a == b


# ================================================================ loader digests

@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_loader_digests_are_pinned(mesh):
    """The loader digests of the committed cases: case sha256 (moved by the
    P9 reporting.wp5 block) and physics_sha256 (not moved: it is the one of
    the runs of record p4-r2 .. p8a-r2)."""
    case = loaded(mesh)
    assert (case['sha256'], case['physics_sha256']) == DIGESTS[mesh]
    assert case['physics_sha256'] == DIGESTS_P4[mesh][1]
    assert case['sha256'] != DIGESTS_P4[mesh][0]


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_digests_are_location_free_and_the_register_pin_is_not_physics(tmp_path, mesh):
    """A copy elsewhere loads with the same digests (paths as written); a
    changed register pin changes sha256 only; a moved core-half boundary
    changes physics_sha256."""
    c = config.load_tfm_case(_copy_case(tmp_path / 'same', mesh))
    assert (c['sha256'], c['physics_sha256']) == DIGESTS[mesh]

    def pin(case):
        case['reporting']['register']['sha256'] = '0' * 64
    c = config.load_tfm_case(_copy_case(tmp_path / 'pin', mesh, pin))
    assert c['sha256'] != DIGESTS[mesh][0] and c['physics_sha256'] == DIGESTS[mesh][1]

    nr = D2[mesh][0]

    def shift(case):          # one core layer moves from the upper to the lower half
        reg = {r['id']: r for r in case['regions']}
        first = min(reg['core_upper']['bins']) // nr
        moved = [b for b in reg['core_upper']['bins'] if b // nr == first]
        reg['core_lower']['bins'] = reg['core_lower']['bins'] + moved
        reg['core_upper']['bins'] = [b for b in reg['core_upper']['bins'] if b not in moved]
    c = config.load_tfm_case(_copy_case(tmp_path / 'shift', mesh, shift))
    assert c['physics_sha256'] != DIGESTS[mesh][1]


_LOAD_CHILD = r'''
import json, sys
from msrnoise import config
out = {}
for p in sys.argv[1:]:
    c = config.load_tfm_case(p)
    out[p] = {'sha256': c['sha256'], 'physics_sha256': c['physics_sha256'],
              'resolved_config': c['resolved_config']}
print(json.dumps(out, sort_keys=True))
'''


def _load_with(src: Path, paths) -> dict:
    p = subprocess.run([sys.executable, '-c', _LOAD_CHILD, *map(str, paths)], cwd=str(ROOT),
                       env=_clean_env(PYTHONPATH=str(src)), capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


@pytest.mark.skipif(not _git_has(BASE_SHA), reason=f'commit {BASE_SHA} not in this '
                    'repository (shallow CI checkout)')
def test_triga_v5_v9_load_as_with_the_base_loader(tmp_path):
    """Every-phase 'unchanged elsewhere': the TRIGA cases A and R1, V5 and
    V9 load with this loader exactly as with the base loader (git archive
    2ee6378 src): resolved config, case sha256 and physics_sha256."""
    paths = [TRIGA['A'], TRIGA['R1'], TFM_CFG / 'v5_fv_manufactured_1g.yaml',
             TFM_CFG / 'v9_fv_manufactured_flow_1g.yaml']
    old = _load_with(_git_src(BASE_SHA, tmp_path), paths)
    new = _load_with(Path(PKG_PARENT), paths)
    assert new == old


@pytest.mark.skipif(not _git_has(CODE_SHA), reason=f'commit {CODE_SHA} not in this '
                    'repository (shallow CI checkout)')
@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_cases_of_2408112_differ_in_the_register_pin_only(tmp_path, mesh):
    """2408112's cases (the p4-r1 run) pin 2408112's register and differ from
    the committed ones in that pin and, since P9, the reporting.wp5 block
    only: this loader gives them the same physics_sha256 and another sha256
    (retargeted from 'that pin only': the P9 block is the second difference)."""
    rel = f'configs/tfm/{CASES[mesh].name}'
    old = yaml.safe_load(_git_show(CODE_SHA, rel))
    assert old['reporting']['register']['sha256'] == REGISTER_SHA_2408112
    new = raw(CASES[mesh])
    assert 'wp5' not in old['reporting'] and 'wp5' in new['reporting']
    new['reporting'].pop('wp5')
    old['reporting']['register']['sha256'] = new['reporting']['register']['sha256']
    assert old == new
    d = tmp_path / 'configs' / 'tfm'
    d.mkdir(parents=True)
    (d / CASES[mesh].name).write_bytes(_git_show(CODE_SHA, rel))
    c = config.load_tfm_case(d / CASES[mesh].name)
    assert c['physics_sha256'] == DIGESTS[mesh][1]
    assert c['sha256'] not in (DIGESTS[mesh][0], DIGESTS_P4[mesh][0])


# ================================================================ the register

def test_register_entries_patterns_and_schema():
    """S2 and the 2026-10-21 decision: the entries and their match patterns
    as written here, each with a cause hypothesis, an owner and a next
    experiment; the C1 pair mirrors the C2 pair on mesh C1; the product
    loads it with its pin and refuses another pin."""
    reg = raw(REGISTER)
    assert reg['name'] == 'msre_c2'
    entries = reg['entries']
    assert {e['id']: e['match'] for e in entries} == REGISTER_MATCH
    assert [e['id'] for e in entries] == list(REGISTER_MATCH)
    for e in entries:
        for key in ('cause_hypothesis', 'owner', 'next_experiment'):
            assert isinstance(e[key], str) and e[key].strip(), (e['id'], key)
    by = {e['id']: e for e in entries}
    for c2, c1 in (('C2-lambda-vs-ifp', 'C1-lambda-vs-ifp'),
                   ('C2-lambda-vs-ifp-scalar', 'C1-lambda-vs-ifp-scalar')):
        m2 = dict(by[c2]['match'], comparison=by[c2]['match']['comparison'].replace('C2:', 'C1:'))
        assert by[c1]['match'] == m2
        assert by[c1]['next_experiment'] == by[c2]['next_experiment'].replace('C2', 'C1')
    compare.load_register(REGISTER, REGISTER_SHA)
    with pytest.raises(TFMDataError, match='differs from the pin'):
        compare.load_register(REGISTER, REGISTER_SHA_2408112)


def test_register_band_patterns_read_the_bands_above_beta_over_lambda():
    """Own reading over the decade bands of the 1e-2..1e4 grid: the field
    entries register exactly 1e1..1e2, 1e2..1e3, 1e3..1e4 (beta/Lambda,
    about 21 rad/s, lies in the first); the scalar halves only 'scalar' and
    Lambda_c; born-type-independence no comparison; kernel-form every
    mesh's pk_tfm_own and no other comparison."""
    entries = raw(REGISTER)['entries']
    comps = ['C2:pk_tfm_own', 'C1:pk_tfm_own', 'C2:pk_ifp', 'C1:pk_ifp', 'C2:cross_mesh_C1']
    obs = ['births/nu', 'births/src', 'production/nu', 'production/src']
    got = {}
    for comp in comps:
        for o in obs + ['beta', 'Lambda_c', 'k']:
            for band in DECADES + ['scalar']:
                cand = {'comparison': comp, 'observable': o, 'band': band}
                for rid in registered_by(cand, entries):
                    got.setdefault(rid, set()).add((comp, o, band))
    above = DECADES[3:]
    assert above == ['1e1..1e2', '1e2..1e3', '1e3..1e4']
    field = {(c, o, b) for c in comps for o in obs + ['beta', 'Lambda_c', 'k'] for b in above}
    want = {'C2-lambda-vs-ifp': {x for x in field if x[0] == 'C2:pk_ifp'},
            'C1-lambda-vs-ifp': {x for x in field if x[0] == 'C1:pk_ifp'},
            'cross-mesh-C1': {x for x in field if x[0] == 'C2:cross_mesh_C1'},
            'kernel-form': {x for x in field if x[0].endswith(':pk_tfm_own')},
            'C2-lambda-vs-ifp-scalar': {('C2:pk_ifp', 'Lambda_c', 'scalar')},
            'C1-lambda-vs-ifp-scalar': {('C1:pk_ifp', 'Lambda_c', 'scalar')}}
    assert got == want
    assert not registered_by({'comparison': 'C2:pk_ifp', 'observable': 'beta',
                              'band': 'scalar'}, entries)


# The entries of 2408112's register (git show 2408112:configs/tfm/registers/msre_c2.yaml,
# sha256 REGISTER_SHA_2408112), as support_history.canon_sha256 of the parsed list
# (TASK-20261130-01 P5: the stored digest stands in for the git blob; owl, 668235b0).
REGISTER_2408112_ENTRIES_SHA = '35a918f8e4a59a31906eae101c5a3b3475be95ecafdd4886c67a51c9017daa4a'


def test_register_of_2408112_is_the_current_one_without_the_c1_pair():
    """The register committed before the run of record (S2; 2408112, sha256
    4e6b1ac5...) holds the current entries but the C1 pair, unchanged and in
    order: the post-results change only adds the C1 mirror (2408112's entries
    as a stored digest)."""
    new = [e for e in raw(REGISTER)['entries'] if e['id'] not in C1_PAIR]
    assert canon_sha256(new) == REGISTER_2408112_ENTRIES_SHA


# ================================================================ the partition rule (B2)

def _regions(case) -> dict:
    return {r['id']: r for r in case['regions']}


def _add_region_mode(case, rid, bins, kind='production_scaling'):
    case['regions'].append({'id': rid, 'bins': sorted(bins)})
    mode = {'id': f'nu_{rid}' if kind == 'production_scaling' else f'src_{rid}', 'kind': kind,
            'region': rid}
    case['modes'].append(mode)
    return mode['id']


def _set_second(case, parts, total='nu_core'):
    case['verification']['identity']['additivity']['partitions'][1] = {'total': total,
                                                                       'parts': parts}


def _short(case):            # the halves miss the last core bin
    up = sorted(cells('C2', 'core_upper'))
    _set_second(case, ['nu_core_lower', _add_region_mode(case, 'up_short', up[:-1])])


def _superset(case):         # the halves plus one downcomer bin
    up = sorted(cells('C2', 'core_upper'))
    dc = cells('C2', 'downcomer')[0]
    _set_second(case, ['nu_core_lower', _add_region_mode(case, 'up_plus', up + [dc])])


def _swapped(case):          # as many bins as the core, one outside it
    up = sorted(cells('C2', 'core_upper'))
    dc = cells('C2', 'downcomer')[0]
    _set_second(case, ['nu_core_lower', _add_region_mode(case, 'up_swap', up[:-1] + [dc])])


def _overlap(case):
    _set_second(case, ['nu_core_lower', 'nu_core_upper', 'nu_core'])


def _unknown_total(case):
    _set_second(case, ['nu_core_lower', 'nu_core_upper'], total='nu_nowhere')


def _other_kind(case):
    _set_second(case, ['nu_core_lower', _add_region_mode(
        case, 'core_upper2', cells('C2', 'core_upper'), kind='source')])


def _no_region(case):
    _set_second(case, ['nu_core_lower', 'nu'])


def _partitions(case) -> list:
    return case['verification']['identity']['additivity']['partitions']


def _add_mode(case, mid, kind, region):
    """A mode of the given kind on an existing region (no region added)."""
    case['modes'].append({'id': mid, 'kind': kind, 'region': region})


def _halves_of_nu(case):     # the uniform total of the core halves, in place of the four regions
    _partitions(case)[0] = {'total': 'nu', 'parts': ['nu_core_lower', 'nu_core_upper']}


def _repeated_total(case):   # a second, valid partition of nu: the core by halves
    _partitions(case).append({'total': 'nu', 'parts': ['nu_core_lower', 'nu_core_upper',
                                                       'nu_downcomer', 'nu_lower_head',
                                                       'nu_upper_head']})


def _repeated_regional(case):  # a second, valid two-part partition of the core
    core = sorted(cells('C2', 'core'))
    _partitions(case).append({'total': 'nu_core', 'parts': [
        _add_region_mode(case, 'core_a', core[:100]),
        _add_region_mode(case, 'core_b', core[100:])]})


def _self_partition(case):   # the regional total as its own one part
    _set_second(case, ['nu_core'])


def _alias_partition(case):  # one part on a region of the core's bins under another id
    _set_second(case, [_add_region_mode(case, 'core_alias', cells('C2', 'core'))])


def _one_part_short(case):   # one part short of the core: the one-part refusal first
    _set_second(case, ['nu_core_lower'])


def _one_part_no_region(case):  # one part without a region: the part's own refusal first
    _set_second(case, ['nu'])


def _source_total_absorption_parts(case):  # V2: no types on either kind
    _add_mode(case, 'abs_core_lower', 'absorption', 'core_lower')
    _add_mode(case, 'abs_core_upper', 'absorption', 'core_upper')
    _partitions(case).append({'total': 'src', 'parts': ['abs_core_lower', 'abs_core_upper']})


def _absorption_total_source_part(case):   # V2, the reverse
    _add_mode(case, 'abs_core', 'absorption', 'core')
    _add_mode(case, 'abs_core_lower', 'absorption', 'core_lower')
    _add_mode(case, 'src_core_upper', 'source', 'core_upper')
    _partitions(case).append({'total': 'abs_core', 'parts': ['abs_core_lower',
                                                             'src_core_upper']})


ONE_PART = (r"the partition of the regional total 'nu_core' has one part \({}\); one part "
            r"partitions its region only as that region itself, a vacuous identity: give at "
            r"least two parts$")

REFUSALS = [
    ('short', _short, r"must be a mode without a region or a regional mode whose parts "
                      r"partition its region \(the parts cover 219 bins, the region 'core' has "
                      r"220\)"),
    ('superset', _superset, r"\(the parts cover 221 bins, the region 'core' has 220\)"),
    ('swapped', _swapped, r"\(the parts cover 220 bins, the region 'core' has 220\)"),
    ('overlap', _overlap, r'the regions of the parts of nu_core overlap'),
    ('unknown_total', _unknown_total, r"total 'nu_nowhere' must be a mode without a region or "
                                      r"a regional mode whose parts partition its region$"),
    ('other_kind', _other_kind, r"part 'src_core_upper2' must be a regional mode of the kind"),
    ('no_region', _no_region, r"part 'nu' must be a regional mode of the kind"),
    ('source_total_absorption_parts', _source_total_absorption_parts,
     r"part 'abs_core_lower' must be a regional mode of the kind and types of src$"),
    ('absorption_total_source_part', _absorption_total_source_part,
     r"part 'src_core_upper' must be a regional mode of the kind and types of abs_core$"),
    ('repeated_total', _repeated_total,
     r"total 'nu' is given by more than one partition; give each total once$"),
    ('repeated_regional', _repeated_regional,
     r"total 'nu_core' is given by more than one partition; give each total once$"),
    ('self', _self_partition, ONE_PART.format("'nu_core'")),
    ('alias', _alias_partition, ONE_PART.format("'nu_core_alias'")),
    ('one_part_short', _one_part_short, ONE_PART.format("'nu_core_lower'")),
    ('one_part_no_region', _one_part_no_region,
     r"part 'nu' must be a regional mode of the kind and types of nu_core$"),
]


@pytest.mark.parametrize('cid,edit,match', REFUSALS, ids=[r[0] for r in REFUSALS])
def test_loader_refuses_a_regional_total_its_parts_do_not_partition(tmp_path, cid, edit, match):
    """B2 at load time (ConfigError, exit 2): the parts of a regional total
    must partition its region exactly: short of it, beyond it, or with a
    bin swapped at the same count is refused with the counts; overlap, an
    unknown total, a part of another kind (equal types: the kind alone
    refuses) or without a region keep their own refusals. A total given by
    two partitions is refused (REV-2408112-01), uniform or regional, with
    other parts than the first; so is a regional total of one part, be it
    the total itself, a mode on an alias of its region or a part short of
    it (the one-part refusal before the coverage counts), while a one-part
    partition with a part that fails its own check gets that check's
    refusal. Each fixture is the committed C2 case changed in that item
    only."""
    with pytest.raises(config.ConfigError, match=match):
        config.load_tfm_case(_copy_case(tmp_path, 'C2', edit))
    assert run_tfm.main([str(_copy_case(tmp_path / 'cli', 'C2', edit)), '--output-dir',
                         str(tmp_path / 'out')]) == 2
    assert not (tmp_path / 'out' / 'manifest.json').exists()


def test_loader_accepts_the_regional_total_and_a_uniform_total_of_any_parts(tmp_path):
    """The committed partitions load; a regional total whose parts are given
    with other spellings (bin_range) loads alike; a uniform total whose
    parts cover only the core loads (its coverage of the mesh is a run-time
    check, where the bin count is known), here beside the regional total
    of the same two parts: two totals, each once (the fixture replaces the
    uniform total's four regions, since a second partition of nu is a
    repeated total, refused since REV-2408112-01)."""
    config.load_tfm_case(CASES['C2'])

    def spelled(case):
        reg = _regions(case)
        lo = reg['lower_head']['bin_range']
        reg['lower_head'] = {'id': 'lower_head', 'bins': list(range(*lo))}
    c = config.load_tfm_case(_copy_case(tmp_path / 'sp', 'C2', spelled))
    assert c['physics_sha256'] == DIGESTS['C2'][1]
    c = config.load_tfm_case(_copy_case(tmp_path / 'u', 'C2', _halves_of_nu))
    halves = ['nu_core_lower', 'nu_core_upper']
    assert c['verification']['identity']['additivity']['partitions'] == [
        {'total': 'nu', 'parts': halves}, {'total': 'nu_core', 'parts': halves}]


def test_loader_accepts_a_one_part_uniform_total_and_parts_of_the_totals_kind(tmp_path):
    """A uniform total of one part loads, short of the mesh (the core) or
    covering it (a region of every bin): the loader cannot tell them apart,
    so both are run-time refusals (REV-2408112-01). A source total of source
    parts and an absorption total of absorption parts load: the kind check
    asks for the total's kind, not for production_scaling."""
    n = N_BINS['C2']

    def one_core(case):
        _partitions(case)[0] = {'total': 'nu', 'parts': ['nu_core']}

    def one_mesh(case):
        _partitions(case)[0] = {'total': 'nu', 'parts': [
            _add_region_mode(case, 'everywhere', range(n))]}

    def same_kind(case):
        for kind, pre in (('source', 'src'), ('absorption', 'abs')):
            for rid in ('core', 'core_lower', 'core_upper'):
                _add_mode(case, f'{pre}_{rid}', kind, rid)
        _partitions(case).extend([
            {'total': 'src', 'parts': ['src_core', 'src_downcomer_x']},
            {'total': 'abs_core', 'parts': ['abs_core_lower', 'abs_core_upper']}])
        _add_mode(case, 'src_downcomer_x', 'source', 'downcomer')
    for name, edit, want in (
            ('one_core', one_core, [{'total': 'nu', 'parts': ['nu_core']}]),
            ('one_mesh', one_mesh, [{'total': 'nu', 'parts': ['nu_everywhere']}])):
        c = config.load_tfm_case(_copy_case(tmp_path / name, 'C2', edit))
        assert c['verification']['identity']['additivity']['partitions'] == \
            want + PARTITIONS[1:], name
    assert c['regions']['everywhere']['cells'] == list(range(n))
    c = config.load_tfm_case(_copy_case(tmp_path / 'kind', 'C2', same_kind))
    assert c['verification']['identity']['additivity']['partitions'][2:] == [
        {'total': 'src', 'parts': ['src_core', 'src_downcomer_x']},
        {'total': 'abs_core', 'parts': ['abs_core_lower', 'abs_core_upper']}]
    modes = {m['id']: m for m in c['modes']}
    assert modes['src']['kind'] == modes['src_core']['kind'] == 'source'
    assert modes['abs_core']['kind'] == modes['abs_core_upper']['kind'] == 'absorption'
    assert 'types' not in modes['src'] and 'types' not in modes['abs_core']


def _modes(**regions) -> dict:
    return {k: SimpleNamespace(region=None if v is None else list(v)) for k, v in regions.items()}


PARTITION_CASES = [
    # (id, modes, total, parts, n_bins, refused?)
    ('uniform', dict(t=None, a=range(0, 4), b=range(4, 10)), 't', 'ab', 10, False),
    ('uniform_short', dict(t=None, a=range(0, 4), b=range(4, 9)), 't', 'ab', 10, True),
    ('uniform_duplicate', dict(t=None, a=range(0, 6), b=range(5, 10)), 't', 'ab', 10, True),
    ('uniform_outside', dict(t=None, a=range(0, 4), b=range(4, 11)), 't', 'ab', 10, True),
    ('regional', dict(t=range(2, 8), a=[2, 3, 4], b=[5, 6, 7]), 't', 'ab', 10, False),
    ('regional_unsorted', dict(t=[7, 6, 5, 4, 3, 2], a=[4, 2, 3], b=[7, 5, 6]), 't', 'ab', 10,
     False),
    ('regional_short', dict(t=range(2, 8), a=[2, 3], b=[5, 6, 7]), 't', 'ab', 10, True),
    ('regional_duplicate', dict(t=range(2, 8), a=[2, 3, 4, 5], b=[5, 6, 7]), 't', 'ab', 10, True),
    ('regional_swapped', dict(t=range(2, 8), a=[2, 3, 4], b=[5, 6, 8]), 't', 'ab', 10, True),
    ('regional_mesh', dict(t=range(2, 8), a=range(0, 5), b=range(5, 10)), 't', 'ab', 10, True),
    # one part (REV-2408112-01): vacuous where it covers, else the coverage message first
    ('uniform_one_part', dict(t=None, a=range(0, 10)), 't', 'a', 10, 'one'),
    ('uniform_one_part_unsorted', dict(t=None, a=[9, 0, 8, 1, 7, 2, 6, 3, 5, 4]), 't', 'a', 10,
     'one'),
    ('uniform_one_part_short', dict(t=None, a=range(0, 9)), 't', 'a', 10, True),
    ('uniform_one_part_duplicate', dict(t=None, a=[0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), 't', 'a',
     10, True),
    ('regional_one_part', dict(t=range(2, 8), a=range(2, 8)), 't', 'a', 10, 'one'),
    ('regional_self', dict(t=range(2, 8)), 't', 't', 10, 'one'),
    ('regional_one_part_short', dict(t=range(2, 8), a=[2, 3, 4]), 't', 'a', 10, True),
    ('regional_one_part_mesh', dict(t=range(2, 8), a=range(0, 10)), 't', 'a', 10, True),
]


@pytest.mark.parametrize('cid,regions,total,parts,n_bins,refused', PARTITION_CASES,
                         ids=[c[0] for c in PARTITION_CASES])
def test_run_time_partition_check(cid, regions, total, parts, n_bins, refused):
    """tfm_exports._check_partition: a uniform total's parts partition the
    n-bin mesh, a regional total's parts its region (order free), each bin
    once (duplicates refused even where the union is right); the regional
    branch never asks for the whole mesh. One part that partitions the
    total's region (the whole mesh, or the regional total's bins, the total
    itself included) is refused as a vacuous identity, on either branch,
    naming what it covers; one part that does not cover keeps the coverage
    message (REV-2408112-01)."""
    part = {'total': total, 'parts': list(parts)}
    modes = _modes(**regions)
    uniform = regions[total] is None
    if refused == 'one':
        msg = (f'^additivity: the partition of {total} has one part \\({parts}\\), which covers '
               f'{"the whole mesh" if uniform else "its region"}: a vacuous identity; give at '
               'least two parts$')
    elif refused:
        msg = (f'do not partition the {n_bins}-bin mesh$' if uniform
               else f'do not partition its region \\({len(set(regions[total]))} bins\\)$')
    else:
        assert tfm_exports._check_partition(part, modes, n_bins) is None
        return
    with pytest.raises(TFMDataError, match=msg):
        tfm_exports._check_partition(part, modes, n_bins)


# ================================================================ the label of D9

def test_applicability_by_producer():
    """D9: msr_static_fuel_workflow_verification when every replica is a
    TFM-MSRE export, the solid-fuel label for every other registered
    producer (TRIGA's TFM-B P3 and P2, TFM-A, MG, CE), a mixed set refused
    in either order, an empty set refused."""
    def ds(p):
        return SimpleNamespace(producer=p)
    msre = readers.TFM_MSRE_EIGEN
    assert readers.CYL_PRODUCERS == (msre,)
    assert tfm_exports.applicability([ds(msre)] * 5) == MSR_STATIC
    assert tfm_exports.applicability([ds(msre)]) == MSR_STATIC
    others = [p for p in readers.PRODUCERS.values() if p != msre]
    assert readers.TFM_B_P3_EIGEN in others and len(others) == len(readers.PRODUCERS) - 1
    for p in others:
        assert tfm_exports.applicability([ds(p)] * 3) == SOLID, p.key
    for mixed in ([ds(msre), ds(readers.TFM_B_P3_EIGEN)], [ds(readers.TFM_B_P3_EIGEN), ds(msre)],
                  [ds(msre), ds(msre), ds(readers.TFM_C_MG_EIGEN)]):
        with pytest.raises(TFMDataError, match='mixes TFM-MSRE'):
            tfm_exports.applicability(mixed)
    with pytest.raises(TFMDataError, match='no replica'):
        tfm_exports.applicability([])
    assert tfm_exports.MSR_STATIC_APPLICABILITY == MSR_STATIC
    assert tfm_exports.APPLICABILITY == SOLID == run_tfm.APPLICABILITY['exports']


# ------------------------------------------------ synthetic runs (TFM-MSRE P2 exports)

def _regional_total(case):
    """xcase's regions low (layer 0) and high (layers 1-2) of the synthetic
    C2 (24 bins), plus high_a and high_b and the regional total
    nu_high = nu_high_a + nu_high_b beside nu = nu_low + nu_high."""
    case['regions'] += [{'id': 'high_a', 'bin_range': [8, 16]},
                        {'id': 'high_b', 'bins': list(range(16, 24))}]
    case['modes'] += [{'id': 'nu_high_a', 'kind': 'production_scaling', 'region': 'high_a'},
                      {'id': 'nu_high_b', 'kind': 'production_scaling', 'region': 'high_b'}]
    case['verification']['identity']['additivity']['partitions'].append(
        {'total': 'nu_high', 'parts': ['nu_high_a', 'nu_high_b']})


SYN_PARTS = [('nu', ['nu_low', 'nu_high']), ('nu_high', ['nu_high_a', 'nu_high_b'])]


def _check_additivity(gate, z, labels, parts, prefix='K', margin=10.0):
    """The gate's per-operator, per-replica, per-total values against the
    own recomputation from the npz kernels; its max and partitions."""
    modes = [str(m) for m in z['mode_ids']]
    reps = [str(r) for r in z['replica_labels']]
    mine_max = 0.0
    assert set(gate['per_operator']) == set(labels)
    for lab in labels:
        k = k_of(z, lab, prefix)
        assert set(gate['per_operator'][lab]) == set(reps)
        for total, ps in parts:
            mine = own_additivity(k, modes, total, ps)
            for i, r in enumerate(reps):
                rec = gate['per_operator'][lab][r][total]
                assert rec == pytest.approx(float(mine[i]), rel=1e-9, abs=1e-15), (lab, r, total)
            mine_max = max(mine_max, float(mine.max()))
        assert set(gate['per_operator'][lab][reps[0]]) == {t for t, _ in parts}
    assert gate['max'] == pytest.approx(mine_max, rel=1e-9, abs=1e-15)
    assert gate['partitions'] == [{'total': t, 'parts': ps} for t, ps in parts]
    assert gate['pass'] is True and gate['max'] <= gate['limit'] / margin


@pytest.fixture(scope='module')
def syn(xp, tmp_path_factory):  # noqa: F811
    """Runs on the synthetic TFM-MSRE P2 exports: U, the static case with the
    uniform partition only (xcase's default); R, with the regional total;
    F, network A with the regional total (flowing; the static twin's
    identity gates beside the flow gates); S, the uniform partition short
    of the mesh (nu = nu_low only); W, the uniform total of one part on a
    region of all 24 bins (REV-2408112-01). The refused runs keep their
    stderr."""
    tmp = tmp_path_factory.mktemp('p4syn')
    fa = {'volume_record': FC.vrec(xp['vr']), 'network': FC.net_a(xp['meshes']['C2'])}

    def short(case):
        case['verification']['identity']['additivity']['partitions'] = [
            {'total': 'nu', 'parts': ['nu_low']}]

    def whole(case):
        case['regions'].append({'id': 'all', 'bin_range': [0, 24]})
        case['modes'].append({'id': 'nu_all', 'kind': 'production_scaling', 'region': 'all'})
        case['verification']['identity']['additivity']['partitions'] = [
            {'total': 'nu', 'parts': ['nu_all']}]

    def refused(case, d):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            res = FC._run_to(case, d)
        return dict(res, err=err.getvalue())
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['U'] = FC._run_to(FC.xcase(xp, name='p4_uniform'), tmp / 'U')
        out['R'] = FC._run_to(FC.xcase(xp, name='p4_regional', edits=[_regional_total]),
                              tmp / 'R')
        out['F'] = FC._run_to(FC.xcase(xp, name='p4_flow', flow_spec=fa,
                                       variants=FC._flow_variants(xp),
                                       edits=[_regional_total]), tmp / 'F')
        out['S'] = refused(FC.xcase(xp, name='p4_short', edits=[short]), tmp / 'S')
        out['W'] = refused(FC.xcase(xp, name='p4_whole', edits=[whole]), tmp / 'W')
    return out


def test_synthetic_static_case_labels_every_record_by_producer(syn):
    """S5 on TFM-MSRE exports: the npz, the manifest, the reporting records
    and every operator record of every label and replica carry
    msr_static_fuel_workflow_verification, and nothing else in the manifest
    carries a label."""
    for key in ('U', 'R'):
        r = syn[key]
        assert r['rc'] == 0 and r['m']['verification_passed'] is True, key
        m, z = r['m'], r['z']
        assert str(z['applicability']) == MSR_STATIC and m['applicability'] == MSR_STATIC
        assert m['reporting']['applicability'] == MSR_STATIC
        found = labels_in(m)
        assert {v for _, v in found} == {MSR_STATIC}, key
        ops = m['operators']
        assert set(ops) == set(FC.LABELS)
        n_rep = len(z['replica_labels'])
        for lab in FC.LABELS:
            recs = ops[lab]['per_replica']
            assert len(recs) == n_rep
            assert all(x['record']['applicability'] == MSR_STATIC for x in recs), lab
        assert len(found) == 2 + len(FC.LABELS) * n_rep


def test_synthetic_regional_total_additivity_recomputed(syn):
    """B2 through run_tfm: the additivity gate holds nu = nu_low + nu_high
    and nu_high = nu_high_a + nu_high_b, every operator and replica, each
    value the own recomputation from the npz kernels against its own
    total; the definition names regional totals. The uniform-only case
    keeps the pre-P4 definition, character for character."""
    r, u = syn['R'], syn['U']
    g = r['m']['verification']['gates']['additivity']
    _check_additivity(g, r['z'], FC.LABELS, SYN_PARTS)
    assert g['definition'] == tfm_exports.ADDITIVITY_DEFINITION_REGIONAL != BASE_ADD_DEF
    assert 'the total is the uniform mode (the parts partition the mesh) or a regional mode ' \
           '(the parts partition its region)' in g['definition']
    gu = u['m']['verification']['gates']['additivity']
    _check_additivity(gu, u['z'], FC.LABELS, SYN_PARTS[:1])
    assert gu['definition'] == BASE_ADD_DEF == tfm_exports.ADDITIVITY_DEFINITION
    # the regional total changes no kernel of the shared modes
    zu, zr = u['z'], r['z']
    mu, mr = [str(m) for m in zu['mode_ids']], [str(m) for m in zr['mode_ids']]
    for lab in FC.LABELS:
        ku, kr = k_of(zu, lab), k_of(zr, lab)
        assert np.abs(ku - kr[..., [mr.index(m) for m in mu]]).max() <= \
            1e-12 * np.abs(ku).max(), lab


def test_synthetic_uniform_partition_short_of_the_mesh_is_refused_at_run_time(syn):
    """A uniform total whose parts miss bins loads (the bin count is known at
    run time only) and is refused there: exit 2, no manifest, the coverage
    message (one part, short: not the vacuous-identity refusal)."""
    s = syn['S']
    assert s['rc'] == 2 and 'm' not in s
    assert not (s['out'] / 'manifest.json').exists()
    assert 'tfm case failed: additivity: the regions of the parts of nu do not partition ' \
           'the 24-bin mesh\n' in s['err']
    assert 'one part' not in s['err']
    config.load_tfm_case(s['case_path'])


def test_synthetic_one_part_uniform_partition_is_refused_at_run_time(syn):
    """REV-2408112-01: a uniform total of one part covering the whole mesh
    (a vacuous identity, error 0) loads and is refused at run time, by
    ``TFMDataError`` from ``run_tfm.run`` (exit 2 through the CLI), with no
    manifest and the one-part message."""
    w = syn['W']
    msg = ('additivity: the partition of nu has one part (nu_all), which covers the whole '
           'mesh: a vacuous identity; give at least two parts')
    assert w['rc'] == 2 and 'm' not in w
    assert not (w['out'] / 'manifest.json').exists()
    assert f'tfm case failed: {msg}\n' in w['err']
    c = config.load_tfm_case(w['case_path'])
    assert c['verification']['identity']['additivity']['partitions'] == [
        {'total': 'nu', 'parts': ['nu_all']}]
    assert c['regions']['all']['cells'] == list(range(24))
    with pytest.raises(TFMDataError, match=f'^{re.escape(msg)}$'):
        run_tfm.run(w['case_path'])


def test_synthetic_flowing_case_labels_and_regional_totals(syn):
    """A flowing case with the regional total: the flow additivity on the
    flowing kernels and the static twin's additivity on static_fuel_K, both
    recomputed per total; the flowing records carry msr_flowing_fuel_model
    and the static twin's records the producer's static label (D9); the
    definitions name regional totals, the flowing one prefixed."""
    f = syn['F']
    assert f['rc'] == 0 and f['m']['verification_passed'] is True
    m, z = f['m'], f['z']
    gates = m['verification']['gates']
    _check_additivity(gates['flow_additivity'], z, FC.LABELS, SYN_PARTS)
    _check_additivity(gates['additivity'], z, FC.LABELS, SYN_PARTS, prefix='static_fuel_K')
    assert gates['flow_additivity']['definition'] == \
        'flowing kernels: ' + tfm_exports.ADDITIVITY_DEFINITION_REGIONAL
    assert gates['additivity']['definition'] == tfm_exports.ADDITIVITY_DEFINITION_REGIONAL
    assert m['applicability'] == FLOW and str(z['applicability']) == FLOW
    assert m['flow']['applicability'] == FLOW and m['reporting']['applicability'] == FLOW
    for path, v in labels_in(m):
        want = MSR_STATIC if path.startswith('/reporting/static_fuel/') else FLOW
        assert v == want, path
    assert m['reporting']['static_fuel']['applicability'] == MSR_STATIC


# ------------------------------------------------ TRIGA (synthetic TFM-B P3 exports)

@pytest.fixture(scope='module')
def triga_run(p5x, tmp_path_factory):  # noqa: F811
    """A static case on the synthetic TFM-B P3 exports of test_tfm_c_p5 (four
    replicas, mesh A, the gates_v2 record): identity gates with the uniform
    partition nu = nu_lo + nu_hi, a family variant, PK reporting."""
    tmp = tmp_path_factory.mktemp('p4triga')
    sha = p5x['sha']
    g3p, g3s = p5x['g3']
    case = {'name': 'p4_triga',
            'source': {'kind': 'exports', 'mesh': 'A',
                       'replicas': [{'id': f'r{i + 1}', 'path': str(r.root), 'sha256': sha(r.npz)}
                                    for i, r in enumerate(p5x['reps'])],
                       'gate_records': [{'id': 'g3', 'path': str(g3p), 'sha256': g3s}]},
            'frequency': {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+3, 'n_points': 6,
                          'spacing': 'log'},
            'operator': {'grouping': 'pooled', 'kernel_policy': 'two_moment'},
            'variants': [{'id': 'fam', 'grouping': 'family'}],
            'regions': [{'id': 'lo', 'bin_range': [0, 6]}, {'id': 'hi', 'bin_range': [6, 12]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                      {'id': 'nu_lo', 'kind': 'production_scaling', 'region': 'lo'},
                      {'id': 'nu_hi', 'kind': 'production_scaling', 'region': 'hi'},
                      {'id': 'src', 'kind': 'source'}],
            'detectors': [{'id': 'births', 'kind': 'births'},
                          {'id': 'production', 'kind': 'production'}],
            'verification': {'identity': {'gate_record': 'g3', 'additivity': {
                'partitions': [{'total': 'nu', 'parts': ['nu_lo', 'nu_hi']}]}}},
            'reporting': {'statistics': {'pooled_estimate': True, 'loo': True},
                          'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production']}},
            'outputs': {'format': 'npz', 'dir': 'unused'}}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        return FC._run_to(case, tmp)


def test_triga_records_keep_the_solid_fuel_label(triga_run):
    """S5 'TRIGA outputs unchanged': on TFM-B P3 exports every label of the
    manifest (top level, reporting, every operator record of both labels
    and the four replicas) and the npz read solid_fuel_workflow_verification,
    and the additivity definition is the pre-P4 text."""
    r = triga_run
    assert r['rc'] == 0, r
    m, z = r['m'], r['z']
    assert str(z['applicability']) == SOLID and m['applicability'] == SOLID
    found = labels_in(m)
    assert {v for _, v in found} == {SOLID}
    assert len(found) == 2 + 2 * 4
    for lab in ('primary', 'fam'):
        recs = m['operators'][lab]['per_replica']
        assert len(recs) == 4 and all(x['record']['applicability'] == SOLID for x in recs)
    g = m['verification']['gates']['additivity']
    assert g['definition'] == BASE_ADD_DEF
    _check_additivity(g, z, ['primary', 'fam'], [('nu', ['nu_lo', 'nu_hi'])])


# ================================================================ real data

def _git_main_runs() -> Path | None:
    if shutil.which('git') is None:
        return None
    try:
        p = _git('rev-parse', '--git-common-dir', timeout=30, text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    common = Path(p.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent / '00runs'


@lru_cache(maxsize=None)
def runs_root() -> Path | None:
    """The 00runs directory holding the P4 runs of record: MSRNOISE_MSRE_P4_RECORDS
    if set, else 00runs of this checkout or of the main worktree of a linked one."""
    cands = ([Path(os.environ[RECORDS_ENV])] if os.environ.get(RECORDS_ENV)
             else [ROOT / '00runs', _git_main_runs()])
    for c in cands:
        if c is not None and readable_file(c / P4R2 / 'C2' / 'manifest.json'):
            return c
    return None


def _need(*rels) -> Path:
    """The records root, or skip when any of the files is absent or unreadable."""
    root = runs_root()
    if root is None:
        pytest.skip('the P4 runs of record (00runs/tfm_msre/2026-10-21/p4-r2) are absent')
    for rel in rels:
        if not readable_file(root / rel):
            pytest.skip(f'{rel} is absent or unreadable')
    return root


def _run_files(run: Path, mesh: str) -> list:
    return [run / mesh / n for n in ('manifest.json', 'tfm_kernel.npz', 'resolved_config.json')]


@lru_cache(maxsize=None)
def record(run: str, mesh: str):
    root = runs_root()
    d = root / {'r2': P4R2, 'r1': P4R1, 'p8a': P8AR2, 'p9': P9R1}[run] / mesh
    return (json.loads((d / 'manifest.json').read_text()), load_npz(d / 'tfm_kernel.npz'),
            json.loads((d / 'resolved_config.json').read_text()))


@lru_cache(maxsize=None)
def gate_analysis() -> dict:
    p = runs_root() / GATE_REL.parent / 'analysis' / 'analysis.json'
    return json.loads(p.read_text())


GATE_FILES = (GATE_REL, GATE_REL.parent / 'analysis' / 'analysis.json')


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_records_digests_labels_and_gates(mesh):
    """The runs of record p4-r2: the loader digests (those of the cases at
    65d238b: DIGESTS_P4) and the resolved config of the committed case less
    the reporting.wp5 block P9 added, at 65d238b on a clean tree; every label of the manifest
    (top level, reporting, 6 labels x 5 replicas of operator records) and
    the npz read msr_static_fuel_workflow_verification; the gate set of S1
    with the card's limits, every gate passing."""
    _need(*_run_files(P4R2, mesh))
    m, z, rc = record('r2', mesh)
    assert (m['case_sha256'], m['physics_sha256']) == DIGESTS_P4[mesh]
    assert (str(z['case_sha256']), str(z['physics_sha256'])) == DIGESTS_P4[mesh]
    want = copy.deepcopy(loaded(mesh)['resolved_config'])
    assert want['reporting'].pop('wp5')
    assert rc == want
    assert m['physics_sha256'] == DIGESTS[mesh][1]          # P9 did not move the physics
    assert m['repo']['head'].startswith('65d238b') and m['repo']['dirty'] is False
    assert m['threads']['required'] == 12 and m['threads']['match'] is True
    found = labels_in(m)
    assert {v for _, v in found} == {MSR_STATIC} and len(found) == 2 + 6 * 5
    assert str(z['applicability']) == MSR_STATIC
    gates = m['verification']['gates']
    assert {g: gates[g]['limit'] for g in gates} == GATE_LIMITS
    assert all(gates[g]['pass'] is True for g in gates) and m['verification_passed'] is True
    assert gates['identity_k']['k_over_sum_M_minus_1_limit'] == 1e-12
    assert gates['residue_delay']['h_rad_s'] == 1e-8 == gates['residue_flight']['h_rad_s']
    assert gates['pk_tfm_own']['omega_max_rad_s'] == 10.0
    assert gates['lambda_conventions']['eigenvalue_moment_operators'] == LABELS
    assert list(m['operators']) and set(m['operators']) == set(LABELS)


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_records_v6_values_rederived_from_the_npz(mesh):
    """S1 from the npz with numpy: the additivity of both partitions (every
    operator, replica and total; the gate's max, below 1e-13), TFM against
    its own PK (modes nu, src; detectors births, production; omega <= 10
    rad/s; per observable and the max, below 2e-3), k against the gate
    record's Perron root and k/sum M - 1 against its recorded value (per
    replica, the pooled grouping), and the backward error (the gate's max
    is the npz arrays' max, below 1e-12)."""
    root = _need(*_run_files(P4R2, mesh), *GATE_FILES)
    m, z, _ = record('r2', mesh)
    gates = m['verification']['gates']
    modes = [str(x) for x in z['mode_ids']]
    dets = [str(x) for x in z['detector_ids']]
    reps = [str(r) for r in z['replica_labels']]
    assert modes == ['nu'] + [f'nu_{r}' for r in REGION_IDS] + ['src']
    assert dets == ['births', 'production'] + [f'production_{r}' for r in REGION_IDS]
    assert [r.split(':')[1] for r in reps] == [f'seed{s}' for s in SEEDS]
    # additivity
    _check_additivity(gates['additivity'], z, LABELS,
                      [(p['total'], p['parts']) for p in PARTITIONS], margin=2.0)
    # TFM against its own PK
    om = z['omega']
    assert om.size == 61 and om[0] == pytest.approx(1e-2) and om[-1] == pytest.approx(1e4)
    sel = om <= 10.0
    di, mi = [dets.index('births'), dets.index('production')], [modes.index('nu'),
                                                                modes.index('src')]
    rel = np.abs(z['K'][:, :, di][:, :, :, mi] / z['pk_own_K'] - 1.0)[:, sel]
    for i, r in enumerate(reps):
        rec = gates['pk_tfm_own']['per_operator']['primary'][r]['per_observable_max_rel']
        for a, d in enumerate(['births', 'production']):
            for b, mo in enumerate(['nu', 'src']):
                assert rec[f'{d}/{mo}'] == pytest.approx(float(rel[i, :, a, b].max()), rel=1e-9)
    assert gates['pk_tfm_own']['max'] == pytest.approx(float(rel.max()), rel=1e-9)
    assert rel.max() <= 0.5 * 2e-3
    # k and k/sum M - 1 against the gate record (P3)
    an = gate_analysis()['replicas']
    assert [a['seed'] for a in an] == list(SEEDS)
    for i, r in enumerate(reps):
        rec = an[i]['resolved'][mesh]['pooled']
        po = gates['identity_k']['per_operator']['primary'][r]
        k_rel = abs(z['k'][i] / rec['k'] - 1.0)
        ksm = z['k'][i] / z['sum_M'][i] - 1.0
        assert po['k_rel'] == pytest.approx(k_rel, rel=1e-6, abs=1e-18)
        assert po['k_over_sum_M_minus_1'] == pytest.approx(ksm, rel=1e-6, abs=1e-18)
        assert po['k_over_sum_M_minus_1_abs_diff'] == pytest.approx(
            abs(ksm - rec['k_over_sum_production_minus_1']), rel=1e-6, abs=1e-18)
        assert k_rel <= 1e-13 and abs(ksm) <= 1e-13
    assert m['replicas'] == [{'k': float(z['k'][i]), 'sum_M': float(z['sum_M'][i]),
                              'k_over_sum_M_minus_1': m['replicas'][i]['k_over_sum_M_minus_1'],
                              'label': r} for i, r in enumerate(reps)]
    # backward error
    be = max(float(z[k].max()) for k in z if k.startswith('backward_error'))
    assert gates['backward_error']['max'] == be <= 1e-12
    assert sha256_file(root / GATE_REL) == raw(CASES[mesh])['source']['gate_records'][0]['sha256']


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_records_parameter_and_lambda_identities_against_the_gate_record(mesh):
    """S1 from the records: every operator's P3-convention beta, beta_f and
    Lambda_TFM against the gate record's resolved values of its grouping
    (the gate's per-operator entries and max), and |Lambda_c^op / (k
    Lambda_TFM) - 1| (the Lambda conventions), every label and replica."""
    _need(*_run_files(P4R2, mesh), *GATE_FILES)
    m, _, _ = record('r2', mesh)
    gates = m['verification']['gates']
    an = gate_analysis()['replicas']
    wpar = wlam = 0.0
    for lab in LABELS:
        for i, pr in enumerate(m['operators'][lab]['per_replica']):
            assert pr['replica'].split(':')[1] == f'seed{i + 1}'
            rec = an[i]['resolved'][mesh][GROUPING[lab]]
            p3, op = pr['parameters']['p3'], pr['parameters']['operator']
            beta = abs(p3['beta'] / rec['beta'] - 1.0)
            lam = abs(p3['Lambda_TFM_s'] / rec['lambda_s'] - 1.0)
            fam = max(abs(a / b - 1.0) for a, b in zip(p3['beta_by_family'],
                                                       rec['beta_by_family'], strict=True))
            gp = gates['identity_parameters']['per_operator'][lab][pr['replica']]
            assert gp['beta_rel'] == pytest.approx(beta, rel=1e-6, abs=1e-18)
            assert gp['Lambda_TFM_rel'] == pytest.approx(lam, rel=1e-6, abs=1e-18)
            assert gp['beta_by_family_rel_max'] == pytest.approx(fam, rel=1e-6, abs=1e-18)
            conv = abs(op['Lambda_c_s'] / (p3['k'] * p3['Lambda_TFM_s']) - 1.0)
            gl = gates['lambda_conventions']['per_operator'][lab][pr['replica']]
            assert gl['Lambda_c_op_over_k_Lambda_TFM_minus_1'] == pytest.approx(conv, rel=1e-6)
            wpar, wlam = max(wpar, beta, lam, fam), max(wlam, conv)
    assert gates['identity_parameters']['max'] == pytest.approx(wpar, rel=1e-6, abs=1e-18)
    assert gates['lambda_conventions']['max'] == pytest.approx(wlam, rel=1e-6)
    assert wpar <= 1e-13 and wlam <= 1e-6


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_records_register_reading_rederived(mesh):
    """S2 and S4: every candidate of the run of record is registered, and by
    exactly the entries the own reading of the committed register names
    (the manifest's registered_by); C2: kernel-form and C2-lambda-vs-ifp,
    C1: kernel-form and C1-lambda-vs-ifp; the gate counts no unregistered
    candidate; the register record pins the committed register."""
    _need(*_run_files(P4R2, mesh))
    m, _, _ = record('r2', mesh)
    entries = raw(REGISTER)['entries']
    cands = m['reporting']['register']['candidates']
    assert _strip(cands) == _strip(m['reporting']['candidates'])
    ids = {}
    for c in cands:
        own = registered_by(c, entries)
        assert own and c['registered_by'] == own, c
        for rid in own:
            ids[rid] = ids.get(rid, 0) + 1
    g = m['verification']['gates']['discrepancy_register']
    assert g['n_candidates'] == len(cands) and g['unregistered'] == [] and g['max'] == 0.0
    mine = {'kernel-form', f'{mesh}-lambda-vs-ifp'}
    assert set(ids) == mine and all(c['comparison'].startswith(f'{mesh}:') for c in cands)
    reg = m['reporting']['register']
    assert reg['register']['sha256'] == sha256_file(REGISTER) == REGISTER_SHA
    assert reg['register']['n_entries'] == len(entries) and reg['passed'] is True
    assert reg['require_registered'] is True and reg['unregistered'] == []


def test_records_c1_of_p4_r1_left_the_eight_pk_ifp_candidates_unregistered():
    """S4 (post-results): with the register of 2408112 (the current entries
    but the C1 pair) the own reading leaves exactly C1:pk_ifp x {births,
    production} x {nu, src} x {1e2..1e3, 1e3..1e4} unregistered on p4-r1/C1,
    as that run's gate records; p4-r2/C1 holds the same candidates, now
    registered by C1-lambda-vs-ifp; no C2 candidate changes its entries."""
    _need(*_run_files(P4R1, 'C1'), *_run_files(P4R2, 'C1'), *_run_files(P4R1, 'C2'),
          *_run_files(P4R2, 'C2'))
    old_entries = [e for e in raw(REGISTER)['entries'] if e['id'] not in C1_PAIR]
    m1, _, _ = record('r1', 'C1')
    assert m1['reporting']['register']['register']['sha256'] == REGISTER_SHA_2408112
    left = sorted((c['comparison'], c['observable'], c['band'])
                  for c in m1['reporting']['register']['candidates']
                  if not registered_by(c, old_entries))
    want = sorted(('C1:pk_ifp', f'{d}/{mo}', b) for d in ('births', 'production')
                  for mo in ('nu', 'src') for b in ('1e2..1e3', '1e3..1e4'))
    assert left == want
    g = m1['verification']['gates']['discrepancy_register']
    assert g['pass'] is False and g['max'] == 8.0
    assert sorted((u['comparison'], u['observable'], u['band']) for u in g['unregistered']) == want
    m2, _, _ = record('r2', 'C1')
    c1, c2 = m1['reporting']['register']['candidates'], m2['reporting']['register']['candidates']
    assert _strip(c2) == _strip(c1)
    for c in c2:
        if (c['comparison'], c['observable'], c['band']) in want:
            assert c['registered_by'] == ['C1-lambda-vs-ifp']
        else:
            assert c['registered_by'] == next(
                o['registered_by'] for o in c1 if _strip([o]) == _strip([c]))
    assert record('r1', 'C2')[0]['reporting']['register']['candidates'] == \
        record('r2', 'C2')[0]['reporting']['register']['candidates']


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_records_r2_reproduces_r1(mesh):
    """p4-r2 (65d238b) against the history p4-r1 (2408112): every npz array
    equal bit for bit (NaN where NaN) except case_sha256; the same
    physics_sha256; every gate record but the register's equal."""
    _need(*_run_files(P4R1, mesh), *_run_files(P4R2, mesh))
    m1, z1, _ = record('r1', mesh)
    m2, z2, _ = record('r2', mesh)
    assert set(z1) == set(z2)
    diff = [k for k in z1 if not (z1[k].dtype == z2[k].dtype and z1[k].shape == z2[k].shape
                                  and z1[k].tobytes() == z2[k].tobytes())]
    assert diff == ['case_sha256']
    assert m1['physics_sha256'] == m2['physics_sha256'] == DIGESTS[mesh][1]
    assert m1['case_sha256'] != m2['case_sha256']
    g1, g2 = m1['verification']['gates'], m2['verification']['gates']
    assert set(g1) == set(g2)
    for g in g1:
        if g != 'discrepancy_register':
            assert g1[g] == g2[g], g


def test_records_claim_band_rederived():
    """S3 (reported, OD-3): the gain spread ||mean C1 / mean C2| - 1| and the
    phase spread |arg(mean C1 / mean C2)| of the replica means, per omega and
    observable (births, production x nu, src), are the npz's; claimed are
    exactly the frequencies where every observable is below 2 % and 0.02
    rad, here all 61 (largest gain spread under a tenth of the rule, phase
    spread under 3e-3 rad)."""
    _need(*_run_files(P4R2, 'C2'))
    m, z, _ = record('r2', 'C2')
    modes = [str(x) for x in z['mode_ids']]
    dets = [str(x) for x in z['detector_ids']]
    di, mi = [dets.index('births'), dets.index('production')], [modes.index('nu'),
                                                                modes.index('src')]
    q = z['cross_mesh_K'].mean(axis=0) / z['K'][:, :, di][:, :, :, mi].mean(axis=0)
    gain, phase = np.abs(np.abs(q) - 1.0), np.abs(np.angle(q))
    assert np.allclose(gain, z['claim_gain_spread'], rtol=1e-12, atol=1e-15)
    assert np.allclose(phase, z['claim_phase_spread'], rtol=1e-12, atol=1e-15)
    claimed = ((gain < 2e-2) & (phase < 2e-2)).all(axis=(1, 2))
    assert np.array_equal(claimed, z['claim_claimed']) and claimed.all()
    assert gain.max() < 2e-3 and phase.max() < 3e-3
    cb = m['reporting']['cross_mesh']['claim_band']
    assert cb['claimed_intervals_rad_s'] == [[0.01, 10000.0]]


def test_records_cross_mesh_of_c2_is_the_c1_case():
    """The C2 case's cross mesh C1 (the primary's operator on C1) equals the
    C1 case's primary at its observables within 1e-12 of max|K|."""
    _need(*_run_files(P4R2, 'C2'), *_run_files(P4R2, 'C1'))
    _, z2, _ = record('r2', 'C2')
    _, z1, _ = record('r2', 'C1')
    modes = [str(x) for x in z1['mode_ids']]
    dets = [str(x) for x in z1['detector_ids']]
    k1 = z1['K'][:, :, [dets.index('births'), dets.index('production')]][
        :, :, :, [modes.index('nu'), modes.index('src')]]
    assert np.array_equal(z1['omega'], z2['omega'])
    assert list(z1['replica_labels']) == list(z2['replica_labels'])
    assert np.abs(k1 - z2['cross_mesh_K']).max() <= 1e-12 * np.abs(k1).max()


def _export_files():
    return [Path(EXPORTS_REL) / f'seed{s}' / n for s in SEEDS
            for n in ('manifest.json', 'tfm_msre_matrices.npz')]


def test_records_pins_producers_and_layout_against_the_exports():
    """The exports of record: each npz's sha256 is the cases' pin and its
    manifest names the TFM-MSRE P2 producer (applicability: the static MSR
    label); the mesh dims are D2's (C2 12 x 1 x 28, C1 7 x 1 x 14); the
    production per bin of the run of record is positive in every core ring
    and the downcomer and zero in the can column in exactly the core layers
    of D2, and the can column carries production in the head layers next to
    them: the core region holds rings and the salt-free can."""
    root = _need(*_export_files(), *_run_files(P4R2, 'C2'), *_run_files(P4R2, 'C1'))
    pins = {r['id']: r['sha256'] for r in raw(CASES['C2'])['source']['replicas']}
    assert pins == {r['id']: r['sha256'] for r in raw(CASES['C1'])['source']['replicas']}
    dss = []
    for s in SEEDS:
        d = root / EXPORTS_REL / f'seed{s}'
        assert sha256_file(d / 'tfm_msre_matrices.npz') == pins[f'seed{s}']
        man = json.loads((d / 'manifest.json').read_text())
        dss.append(SimpleNamespace(producer=readers.lookup_producer(man)))
        with np.load(d / 'tfm_msre_matrices.npz') as e:
            assert list(e['C2_mesh_dims']) == [12, 1, 28] and list(e['C1_mesh_dims']) == [7, 1, 14]
    assert all(x.producer == readers.TFM_MSRE_EIGEN for x in dss)
    assert tfm_exports.applicability(dss) == MSR_STATIC
    for mesh in ('C2', 'C1'):
        nr, nz, rings, lo, up = D2[mesh]
        _, z, _ = record('r2', mesh)
        p = z['static_production_per_bin'].reshape(len(SEEDS), nz, nr)
        core_layers = [iz for iz in range(nz) if (p[:, iz, rings] == 0).all()
                       and (p[:, iz, :rings] > 0).all() and (p[:, iz, rings + 1] > 0).all()]
        assert core_layers == list(range(lo, nz - up)), mesh
        assert (p[:, lo - 1, rings] > 0).all() and (p[:, nz - up, rings] > 0).all(), mesh


def test_records_triga_exports_keep_the_solid_label():
    """The TRIGA case A's exports of record name the TFM-B P3 producer: the
    solid-fuel label; the p8-r1 manifest of A (before P4) holds the pre-P4
    additivity definition and only the solid label."""
    case = raw(TRIGA['A'])
    rels = [Path(r['path'].removeprefix('../../00runs/')) / 'manifest.json'
            for r in case['source']['replicas']]
    root = _need(*rels, P8R1_A / 'manifest.json')
    dss = [SimpleNamespace(producer=readers.lookup_producer(json.loads((root / r).read_text())))
           for r in rels]
    assert {x.producer for x in dss} == {readers.TFM_B_P3_EIGEN}
    assert tfm_exports.applicability(dss) == SOLID
    m = json.loads((root / P8R1_A / 'manifest.json').read_text())
    assert {v for _, v in labels_in(m)} == {SOLID}
    assert m['verification']['gates']['additivity']['definition'] == BASE_ADD_DEF


# ================================================================ opt-in reruns

def _thread_env(n=12) -> dict:
    return _clean_env(PYTHONPATH=PKG_PARENT, OMP_NUM_THREADS=str(n),
                      OPENBLAS_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n))


def _rerun(case: Path, out: Path, timeout: int):
    p = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm', str(case),
                        '--output-dir', str(out)], cwd=str(ROOT), env=_thread_env(),
                       capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads((out / 'manifest.json').read_text()), load_npz(out / 'tfm_kernel.npz')


def _same_arrays(z_new, z_ref, allowed) -> list:
    assert set(z_new) == set(z_ref)
    return sorted(k for k in z_new if k not in allowed and not (
        z_new[k].dtype == z_ref[k].dtype and z_new[k].shape == z_ref[k].shape
        and z_new[k].tobytes() == z_ref[k].tobytes()))


def _msre_rerun_diff(z, zr, zp9) -> list:
    """The arrays of an MSRE rerun that differ from its references, by the P9
    rule (card A2, R9.1): the arrays without wp5_ against p8a-r2 (zr), bitwise
    but case_sha256 (moved by the P9 reporting.wp5 block) and source_sha256
    (the tree's own); the wp5_ arrays against the P9 run of record (zp9) and
    no other new array name."""
    wp = lambda d: {k: v for k, v in d.items() if k.startswith('wp5_')}   # noqa: E731
    rest = {k: v for k, v in z.items() if not k.startswith('wp5_')}
    assert set(wp(z)) == set(wp(zp9)) and wp(z), 'the wp5_ array names are the P9 run\'s'
    assert str(z['case_sha256']) != str(zr['case_sha256'])
    return (_same_arrays(rest, zr, {'case_sha256', 'source_sha256'})
            + _same_arrays(wp(z), wp(zp9), set()))


def _need_tree_runs():
    if not readable_dir(ROOT / '00runs' / EXPORTS_REL):
        pytest.skip('the cases read ../../00runs of this tree: 00runs/ is absent here')


@pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P4_FULL=1: rerun C1 (about 85 s)')
def test_full_rerun_c1_reproduces_the_run_of_record(tmp_path):
    """C1 from this tree with 12 threads: every gate decision, value and
    candidate of its reference; the npz bit for bit on the native kernel
    (source_sha256 and, since P9, case_sha256 aside), within 1e-10 of each
    array's max otherwise. The reference of the arrays without wp5_ is the
    P8a rerun p8a-r2/C1 (Q40; p4-r2/C1 until P8a), that of the wp5_ arrays
    the P9 run of record p9-r1/C1 (retargeted by P9: the case carries the
    reporting.wp5 block)."""
    _need(*_run_files(P8AR2, 'C1'), *_run_files(P9R1, 'C1'))
    _need_tree_runs()
    m, z = _rerun(CASES['C1'], tmp_path / 'C1', 1800)
    mr, zr, _ = record('p8a', 'C1')
    zp9 = record('p9', 'C1')[1]
    assert m['case_sha256'] == DIGESTS['C1'][0] and m['physics_sha256'] == DIGESTS['C1'][1]
    assert m['verification_passed'] is True
    assert {g: v['pass'] for g, v in m['verification']['gates'].items()} == \
        {g: v['pass'] for g, v in mr['verification']['gates'].items()}
    assert [(c['comparison'], c['observable'], c['band'], c['registered_by'])
            for c in m['reporting']['register']['candidates']] == \
        [(c['comparison'], c['observable'], c['band'], c['registered_by'])
         for c in mr['reporting']['register']['candidates']]
    diff = _msre_rerun_diff(z, zr, zp9)
    if os.environ.get('OPENBLAS_CORETYPE'):
        for k in diff:
            ref = zp9 if k.startswith('wp5_') else zr
            a, b = np.asarray(z[k]), np.asarray(ref[k])
            if a.dtype.kind in 'fc':
                fin = np.isfinite(b)
                assert np.array_equal(np.isfinite(a), fin), k
                assert np.abs(a[fin] - b[fin]).max() <= 1e-10 * max(np.abs(b[fin]).max(), 1e-300)
            else:
                assert np.array_equal(a, b), k
    else:
        assert diff == []


@pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P4_FULL=1: rerun the TRIGA case A')
def test_full_rerun_triga_a_bitwise_against_p8a_r2(tmp_path):
    """Every-phase: the TRIGA case A from this tree (12 threads) reproduces
    its reference, every npz array bit for bit but case_sha256 and
    source_sha256, the solid-fuel label everywhere. The reference is the
    P8a rerun 00runs/tfm_c/2026-11-05/p8a-r2/A (Q40; p8-r1/A until P8a)."""
    _need(P8AR2_A / 'manifest.json', P8AR2_A / 'tfm_kernel.npz')
    _need_tree_runs()
    m, z = _rerun(TRIGA['A'], tmp_path / 'A', 1800)
    zr = load_npz(runs_root() / P8AR2_A / 'tfm_kernel.npz')
    assert _same_arrays(z, zr, {'case_sha256', 'source_sha256'}) == []
    assert {v for _, v in labels_in(m)} == {SOLID}


@pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P4_FULL=1: open the exports (about 45 s)')
def test_full_open_exports_label_by_producer():
    """The datasets run_tfm opens for C1 carry the static MSR label, those of
    the TRIGA case A the solid-fuel label."""
    _need(*_export_files())
    _need_tree_runs()
    for path, want in ((CASES['C1'], MSR_STATIC), (TRIGA['A'], SOLID)):
        ds, _, _, _ = run_tfm._open_exports(config.load_tfm_case(path))
        assert tfm_exports.applicability(ds) == want, path


@pytest.mark.skipif(not FULL_C2, reason='MSRNOISE_MSRE_P4_C2=1: rerun C2 (about 12 min)')
def test_full_rerun_c2_reproduces_the_run_of_record(tmp_path):
    """C2 from this tree with 12 threads: every gate decision and candidate
    of its reference and the npz bit for bit (source_sha256 and, since P9,
    case_sha256 aside). The reference of the arrays without wp5_ is the P8a
    rerun p8a-r2/C2 (Q40; p4-r2/C2 until P8a), that of the wp5_ arrays the
    P9 run of record p9-r1/C2 (retargeted by P9)."""
    _need(*_run_files(P8AR2, 'C2'), *_run_files(P9R1, 'C2'))
    _need_tree_runs()
    m, z = _rerun(CASES['C2'], tmp_path / 'C2', 7200)
    mr, zr, _ = record('p8a', 'C2')
    zp9 = record('p9', 'C2')[1]
    assert m['case_sha256'] == DIGESTS['C2'][0] and m['physics_sha256'] == DIGESTS['C2'][1]
    assert {g: v['pass'] for g, v in m['verification']['gates'].items()} == \
        {g: v['pass'] for g, v in mr['verification']['gates'].items()}
    assert [(c['comparison'], c['observable'], c['band'], c['registered_by'])
            for c in m['reporting']['register']['candidates']] == \
        [(c['comparison'], c['observable'], c['band'], c['registered_by'])
         for c in mr['reporting']['register']['candidates']]
    assert _msre_rerun_diff(z, zr, zp9) == []
