"""TASK-20261121-03 P5t (paper-H): fixed-source kernel sets on independent
sources (``sources: independent``, ``source_sha256``; owner OQ-55) and the
pinned identity analysis (``verification.identity.analysis``; owner OQ-54).

Card A1.9.14.3, tests TT-1..TT-6. Every expected value is derived here from
the card and from fixtures written here, never read from the code under
test:

* **TT-1 (PT5-2).** Four synthetic CE kernels on mesh A (the P7b3 producer
  triple), each on its own source.h5 and statepoint, bind as a set with
  ``sources='independent'`` and their four pins; the check record of
  ``kernel_set_source`` is {mode independent, per_kernel, pins}; the four
  leave-one-out and six half pools bind with their subset pins. A
  ``run_tfm`` case (``kernel_term: jackknife``, the R1 cross mesh the same
  four runs) completes, writes the KT-2 record (three splits) and records
  mode independent for both bindings and the cross binding's
  ``kernel_set_same_runs``.
* **TT-2 refusals, each with its corrected twin.** Flag absent and sources
  differ (today's text); the flag with ``spread`` or no kernel term; the flag
  without pins (loader and library); a missing, an extra and a wrong pin; two
  kernels on one source; a kernel with an unknown source; ``source_sha256``
  without the flag; the keys on a single-kernel binding (schema); a
  cross-mesh ``independent`` without the primary's (shared primary, other
  kernel count, no pins); a cross-mesh kernel from another run (statepoint)
  or on another source.
* **TT-3.** Every jackknife pool of the run is bound with exactly its own
  kernels' pins (a spy on ``bind_fixed_source_set``).
* **TT-4.** ``physics_sha256`` of cases without the flag equals the
  pre-P5t loader's (pinned digests derived at the base ``65b5765a``; a
  git-backed test re-derives them, and every committed ``configs/tfm`` case,
  from the base); the flag and the pins change it, an identity analysis
  enters it.
* **TT-5 (PT5-4).** The identity rows from an ``analysis`` equal bitwise
  those from the same analysis inside a passing gates_v2 record (npz arrays
  and the manifest's identity record, the reference string aside, which
  names the analysis path and sha256); the manifest's
  ``inputs.identity_analysis`` record; each refusal of Design B is its own
  error (sha at load and at run, kind, phase, no replica list, not JSON,
  missing, extra and duplicated replicas; both or neither key).
* **TT-6.** The ``kernel_set_source`` record of a shared set is the
  pre-P5t record ({'per_kernel': ...} only), pinned here and, git-backed,
  equal byte for byte to the base's binding record.
* **Real data** (skips when absent): the four P4 kernels (FS_1..FS_4, A and
  R1) carry the card's V2 source pins, four pairwise different sources, and
  A and R1 of one run share statepoint and source (so the cross-mesh rule
  holds for them).

No OpenMC, no h5py, no committed real artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

import msrnoise
from msrnoise import config, tfm
from msrnoise.config import ConfigError
from msrnoise.tfm import validate
from msrnoise.tfm import verification as vf
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
BASE = '65b5765a'                       # P5t's base (master before the P5t commit)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P7B3 = _load('_tfm_c_p7b3_helpers_for_h_p5t', ROOT / 'tests' / 'test_tfm_c_p7b3.py')
P5 = P7B3.P5
P1 = P7B3.P1
_DEL = P5._DEL
write_case = P5.write_case


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# today's (pre-P5t) refusal text of a set whose kernels' sources differ
TODAY = 'source.h5 sha256 differs across the kernels'
RUNS = (1, 2, 3, 4)
SRC = {j: _sha(f'P5t union bank of fixed-source run {j}') for j in RUNS}
SP = {j: _sha(f'P5t statepoint of fixed-source run {j}') for j in RUNS}
TILT = {1: (0.0, 0.0, ()), 2: (0.3, 0.0, ((10, 10),)), 3: (-0.2, 1.1, ()),
        4: (-0.1, 0.3, ((10, 10),))}
IND = tuple(f'i{j}' for j in RUNS)      # the A kernels of runs 1..4
XR1 = tuple(f'x{j}' for j in RUNS)      # the same runs on R1
SHARED = ('s1', 's2', 's3')             # three kernels on one source (P7b3's)
GATES_SUMMARY = {'G2': True, 'G6': True, 'lambda_resolved_vs_IFP_2sigma': False,
                 'neutrality': False}
TOOL_SHA = _sha('tools/tfm_b_p3.py of the synthetic analysis')


def full_analysis(reps):
    """A tools/tfm_b_p3.py analyze analysis.json: the P5 helpers' replica
    records (tools/tfm_b_p3.resolved_mesh on the raw arrays) with the tool's
    top-level keys; its two false gates are recorded, as AR's."""
    a = P5.tool_analysis(reps)
    return {'artifact_schema_version': 1, 'phase': 'TFM-B P3', 'task': 'synthetic',
            'kind': 'analysis', 'generation_date': '2026-11-25T00:00:00Z',
            'gate_mesh': a['gate_mesh'], 'replicas': a['replicas'],
            'gates_summary': dict(GATES_SUMMARY),
            'tool': {'path': '/synthetic/tools/tfm_b_p3.py', 'sha256_at_import': TOOL_SHA}}


@pytest.fixture(scope='module')
def px(tmp_path_factory):
    """The P5/P7b3 synthetic replicas (four TFM-B P3 exports, build 2, time
    scales 1.0-1.3, replica 4 heavier in mesh-A bin 10), their gates_v2
    record whose analysis.json is a full tool analysis, the P2 kernel and its
    record, and CE kernels of the replicas' build: i1..i4 on A (runs 1..4,
    each its own source.h5 and statepoint, tilted as P7b3's a1..a4, i2 and i4
    without a tally in element (10, 10)); x1..x4 the same runs on R1; s1..s3
    three kernels on one source; ``dup`` another run on run 1's source;
    ``unk`` a kernel whose source is unknown; ``xo`` another run on R1 (its
    own statepoint) on run 2's source; ``xs`` run 2's statepoint on R1 on
    another source."""
    tmp = tmp_path_factory.mktemp('p5t')
    heavy = dict(P1.MESHES, A=dict(P1.MESHES['A'], u={**P1.MESHES['A']['u'], 10: 0.35}))
    reps = [P1.make(tmp, 'p3', seed=s, build=P1.BUILD_2, meshes=heavy if s == 4 else None)
            for s in range(1, 5)]
    for r, f in zip(reps, P5.TIME_SCALES):
        r.rewrite(P1._physical_m2())
        if f != 1.0:
            r.rewrite(P5._time_scaled(f))
    analysis = full_analysis(reps)
    g3 = P5.gate_record_with(tmp, 'g3', reps, analysis)
    fs = P1.make_fs(tmp, name='fs', build=P1.BUILD_1, drop=[(10, 10)])
    g2 = P1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(P1.BUILD_1,))
    mk = P7B3.make_ce
    ce = {}
    for j in RUNS:
        w, ph, drop = TILT[j]
        ce[f'i{j}'] = mk(tmp, key='A', name=f'iA{j}', seed=710 + j, source_sha=SRC[j],
                         statepoint=SP[j], wiggle=w, phase=ph, drop=list(drop))
        ce[f'x{j}'] = mk(tmp, key='R1', name=f'iR{j}', seed=710 + j, source_sha=SRC[j],
                         statepoint=SP[j], wiggle=w, phase=ph + 0.5)
    ce['s1'] = mk(tmp, key='A', name='s1', seed=701)
    ce['s2'] = mk(tmp, key='A', name='s2', seed=702, wiggle=0.3, drop=[(10, 10)])
    ce['s3'] = mk(tmp, key='A', name='s3', seed=703, wiggle=-0.2, phase=1.1)
    ce['dup'] = mk(tmp, key='A', name='dup', seed=720, source_sha=SRC[1],
                   statepoint=_sha('P5t another run on run 1 source'), wiggle=0.05)
    ce['unk'] = mk(tmp, key='A', name='unk', seed=721, inputs=dict(P1.INPUTS), wiggle=0.07)
    ce['xo'] = mk(tmp, key='R1', name='xo', seed=722, source_sha=SRC[2],
                  statepoint=_sha('P5t another run on R1'), wiggle=0.3, phase=0.5)
    ce['xs'] = mk(tmp, key='R1', name='xs', seed=712, source_sha=_sha('P5t another bank'),
                  statepoint=SP[2], wiggle=0.3, phase=0.5)
    return {'tmp': tmp, 'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': P1.sha256,
            'ce': ce, 'analysis': analysis,
            'analysis_path': Path(g3[0]).parent / 'analysis' / 'analysis.json', 'runs': {}}


@pytest.fixture(scope='module')
def op(px):
    """The validated replicas, CE kernels and gate records."""
    return {'reps': [tfm.open_artifact(r.root) for r in px['reps']],
            'ce': {k: P7B3._open(v) for k, v in px['ce'].items()},
            'gates': [validate.load_gate_record(*px['g2']),
                      validate.load_gate_record(*px['g3'])]}


def _bind(op, keys, mesh='A', **kw):
    return validate.bind_fixed_source_set([op['ce'][k] for k in keys], op['reps'],
                                          gate_records=op['gates'], mesh=mesh,
                                          ids=list(keys), **kw)


def _pins(keys, edit=None):
    src = {f'i{j}': SRC[j] for j in RUNS} | {f'x{j}': SRC[j] for j in RUNS} | {
        'dup': SRC[1], 'xo': SRC[2], 'xs': _sha('P5t another bank')}
    out = {k: src[k] for k in keys}
    if edit is not None:
        edit(out)
    return out


def _refusal(exc):
    return exc.value.record.refusals, exc.value.record.checks


# ============================================================ TT-1 library binding

def test_tt1_independent_set_binds_with_its_pins(px, op):
    """Four kernels on four sources with ``independent`` and correct pins
    bind; every check passes (or is info); the ``kernel_set_source`` record
    is {mode independent, per_kernel (each kernel's source sha256 as written
    here), pins}, empty detail; the pooled kernel is the four kernels'."""
    b = _bind(op, IND, sources='independent', source_pins=_pins(IND))
    rec = b.record.checks['kernel_set_source']
    assert rec['status'] == 'pass' and rec['refusal'] is False and rec['detail'] == ''
    assert rec['values'] == {'mode': 'independent',
                             'per_kernel': {f'i{j}': SRC[j] for j in RUNS},
                             'pins': {f'i{j}': SRC[j] for j in RUNS}}
    assert b.record.refusals == []
    assert 'kernel_set_same_runs' not in b.record.checks
    assert b.member_ids == list(IND)
    # the other independence checks still ran and passed
    for name in ('kernel_set_distinct', 'kernel_set_histories', 'kernel_set_build',
                 'kernel_set_mesh', 'kernel_set_time_edges', 'kernel_set_tally_layout',
                 'no_kernel_share', 'pooled_kernel_containment'):
        assert b.record.checks[name]['status'] == 'pass', name
    # pins are compared case-insensitively (the loader lower-cases them too)
    up = _bind(op, IND, sources='independent',
               source_pins={k: v.upper() for k, v in _pins(IND).items()})
    assert up.record.checks['kernel_set_source']['values']['pins'] == _pins(IND)


def test_tt1_pools_bind_with_their_subset_pins(op):
    """The four leave-one-out and six half pools of the set bind (no-kernel
    share recorded, not refused) with exactly their kernels' pins; each pool
    given the full pin map is refused on kernel_set_source (pins naming
    kernels not in the set)."""
    import itertools
    pools = [tuple(k for k in IND if k != x) for x in IND] + [
        tuple(c) for c in itertools.combinations(IND, 2)]
    assert len(pools) == 10
    for sub in pools:
        b = _bind(op, sub, sources='independent', source_pins=_pins(sub), share_refusal=False)
        rec = b.record.checks['kernel_set_source']
        assert rec['status'] == 'pass', sub
        assert rec['values']['pins'] == _pins(sub)
        with pytest.raises(TFMDataError) as e:
            _bind(op, sub, sources='independent', source_pins=_pins(IND), share_refusal=False)
        refused, checks = _refusal(e)
        assert refused == ['kernel_set_source'], sub
        assert 'source pins name kernels not in the set' in checks['kernel_set_source']['detail']


# ============================================================ TT-2 library refusals

LIB_REFUSALS = [
    # (id, kernels, pins edit, detail fragment)
    ('missing_pin', IND, lambda p: p.pop('i3'), "source pins missing for ['i3']"),
    ('extra_pin', IND, lambda p: p.__setitem__('i9', _sha('P5t a fifth bank')),
     "source pins name kernels not in the set: ['i9']"),
    ('wrong_pin', IND, lambda p: p.__setitem__('i2', _sha('P5t not run 2 bank')),
     'source.h5 sha256 differs from its pin'),
    ('two_on_one_source', ('i1', 'i2', 'dup'), None, 'source pins not pairwise different'),
    ('unknown_source', ('i1', 'i2', 'unk'), lambda p: p.__setitem__('unk', _sha('P5t unk')),
     "source.h5 sha256 unknown for ['unk']"),
]


@pytest.mark.parametrize('cid,keys,edit,frag', LIB_REFUSALS, ids=[c[0] for c in LIB_REFUSALS])
def test_tt2_independent_refusals_and_their_twins(op, cid, keys, edit, frag):
    """Each A1/A2 breach is refused at kernel_set_source alone, with its own
    detail (no other breach named); its corrected twin binds."""
    pins = _pins([k for k in keys if k != 'unk'], edit) if cid == 'unknown_source' else \
        _pins(keys, edit)
    with pytest.raises(TFMDataError) as e:
        _bind(op, keys, sources='independent', source_pins=pins)
    refused, checks = _refusal(e)
    assert refused == ['kernel_set_source']
    detail = checks['kernel_set_source']['detail']
    assert frag in detail
    assert detail.count('; ') == 0, detail                 # one breach, one note
    assert checks['kernel_set_source']['values']['mode'] == 'independent'
    assert 'kernel_set_source' in str(e.value)
    # the twins
    if cid == 'two_on_one_source':
        twin = ('i1', 'i2', 'i3')
    elif cid == 'unknown_source':
        twin = ('i1', 'i2', 'i4')
    else:
        twin = keys
    b = _bind(op, twin, sources='independent', source_pins=_pins(twin))
    assert b.record.checks['kernel_set_source']['status'] == 'pass'


def test_tt2_unknown_source_kernel_has_no_source_anywhere(op):
    """The fixture's unknown-source kernel opens clean with neither a
    source_file sha256 nor a source.h5 run input (what makes it unknown)."""
    k = op['ce']['unk']
    assert not k.checks.refused
    assert (k.manifest.get('source_file') or {}).get('sha256') is None
    assert 'source.h5' not in k.manifest['run_inputs_sha256']


def test_tt2_flag_absent_sources_differ_keeps_todays_refusal(op):
    """Without the flag a set on four sources is refused at
    kernel_set_source with today's text and today's record ({'per_kernel'}
    only); with the flag and its pins (the twin) it binds."""
    with pytest.raises(TFMDataError) as e:
        _bind(op, IND)
    refused, checks = _refusal(e)
    assert refused == ['kernel_set_source']
    rec = checks['kernel_set_source']
    assert rec['detail'] == f'{TODAY}: ' + str({f'i{j}': SRC[j] for j in RUNS})
    assert rec['values'] == {'per_kernel': {f'i{j}': SRC[j] for j in RUNS}}
    _bind(op, IND, sources='independent', source_pins=_pins(IND))


def test_tt2_library_keyword_rules(op):
    """``independent`` without pins and shared with pins or same_runs are
    TFMDataError before any check; an unknown mode is a ValueError."""
    with pytest.raises(TFMDataError, match='needs source_pins'):
        _bind(op, IND, sources='independent')
    with pytest.raises(TFMDataError, match='independent only'):
        _bind(op, SHARED, source_pins=_pins(IND))
    with pytest.raises(TFMDataError, match='independent only'):
        _bind(op, SHARED, same_runs=[op['ce'][k] for k in SHARED])
    with pytest.raises(ValueError, match="'shared' or 'independent'"):
        _bind(op, SHARED, sources='separate')
    # the explicit shared default binds as today
    assert _bind(op, SHARED, sources='shared').record.checks['kernel_set_source'][
        'status'] == 'pass'


def test_tt2_cross_mesh_same_runs(op):
    """A cross-mesh set on independent sources given the primary's kernels
    passes kernel_set_same_runs when kernel i is primary kernel i's run on
    the other mesh (statepoint and source), and is refused (that check alone)
    for a kernel of another run, a kernel on another source, the primary in
    another order, or another kernel count."""
    prim = [op['ce'][k] for k in IND]
    b = _bind(op, XR1, mesh='R1', sources='independent', source_pins=_pins(XR1),
              same_runs=prim)
    rec = b.record.checks['kernel_set_same_runs']
    assert rec['status'] == 'pass' and b.record.refusals == []
    assert rec['values']['per_kernel']['x2'] == {
        'statepoint_sha256': SP[2], 'primary_statepoint_sha256': SP[2],
        'source_sha256': SRC[2], 'primary_source_sha256': SRC[2]}
    cases = [('another_run', ('x1', 'xo', 'x3', 'x4'), prim, 'xo', 'statepoint sha256'),
             ('another_source', ('x1', 'xs', 'x3', 'x4'), prim, 'xs', 'source sha256'),
             ('order', XR1, [prim[1], prim[0], prim[2], prim[3]], 'x1', 'statepoint sha256'),
             ('count', XR1[:3], prim, None, '3 kernels, the primary set has 4')]
    for cid, keys, pr, who, frag in cases:
        with pytest.raises(TFMDataError) as e:
            _bind(op, keys, mesh='R1', sources='independent', source_pins=_pins(keys),
                  same_runs=pr)
        refused, checks = _refusal(e)
        assert refused == ['kernel_set_same_runs'], cid
        assert frag in checks['kernel_set_same_runs']['detail'], cid
        if who is not None:
            assert checks['kernel_set_same_runs']['detail'].startswith(f'{who}: '), cid


# ============================================================ TT-2 loader and schema

def _kpins(prefix, n, sha0):
    return {f'{prefix}{i + 1}': _sha(f'P5t loader source {prefix}{sha0 + i}') for i in range(n)}


def ind_dict(tmp, n=4, *, cross_n=4, cross=True, primary=True):
    """The P7b3 loader case (dummy pins; the loader opens no export) with an
    n-kernel source set ksA (k1.., jackknife, ``independent`` with pins when
    ``primary``) and, when ``cross``, a cross_n-kernel cross set ksR1 (x..,
    ``independent`` with pins)."""
    d = P7B3.p7_dict(tmp)
    fs = P7B3._ks('ksA', n=n, sha0=4)
    fs['kernel_term'] = 'jackknife'
    if primary:
        fs.update(sources='independent', source_sha256=_kpins('k', n, 4))
    d['source']['fixed_source'] = fs
    cx = P7B3._ks('ksR1', n=cross_n, sha0=12, prefix='x')
    if cross:
        cx.update(sources='independent', source_sha256=_kpins('x', cross_n, 12))
    d['reporting']['cross_mesh']['fixed_source'] = cx
    return d


def _load_case(tmp_path, d, name='case.yaml'):
    return config.load_tfm_case(write_case(tmp_path / name, d))


def _fs(d):
    return d['source']['fixed_source']


def _cx(d):
    return d['reporting']['cross_mesh']['fixed_source']


def _edit(fn):
    def make(t):
        d = ind_dict(t)
        fn(d)
        return d
    return make


LOADER_REFUSALS = [
    ('flag_with_spread', _edit(lambda d: _fs(d).update(kernel_term='spread')),
     r'source.fixed_source ksA: sources independent needs kernel_term jackknife'),
    ('flag_without_kernel_term', _edit(lambda d: _fs(d).pop('kernel_term')),
     r'source.fixed_source ksA: sources independent needs kernel_term jackknife'),
    ('flag_without_pins', _edit(lambda d: _fs(d).pop('source_sha256')),
     r'source.fixed_source ksA: sources independent needs source_sha256'),
    ('pins_without_flag', _edit(lambda d: _fs(d).pop('sources')),
     r'source.fixed_source ksA: source_sha256 applies to sources independent only'),
    ('pins_with_shared', _edit(lambda d: _fs(d).update(sources='shared')),
     r'source.fixed_source ksA: source_sha256 applies to sources independent only'),
    ('cross_flag_without_pins', _edit(lambda d: _cx(d).pop('source_sha256')),
     r'reporting.cross_mesh.fixed_source ksR1: sources independent needs source_sha256'),
    ('cross_pins_without_flag', _edit(lambda d: _cx(d).pop('sources')),
     r'reporting.cross_mesh.fixed_source ksR1: source_sha256 applies to sources independent'),
    ('cross_independent_primary_shared',
     lambda t: ind_dict(t, primary=False),
     r'reporting.cross_mesh.fixed_source: sources independent is accepted only when'),
    ('cross_independent_other_count', lambda t: ind_dict(t, cross_n=3),
     r'reporting.cross_mesh.fixed_source: sources independent is accepted only when'),
    ('cross_independent_primary_single',
     lambda t: (lambda d: (d['source'].__setitem__('fixed_source', {
         'id': 'fs', 'path': str(Path(t) / 'fs'), 'sha256': _sha('P5t single kernel')}), d)[1])(
         ind_dict(t)),
     r'reporting.cross_mesh.fixed_source: sources independent is accepted only when'),
]


@pytest.mark.parametrize('cid,make,match', LOADER_REFUSALS, ids=[c[0] for c in LOADER_REFUSALS])
def test_tt2_loader_refusals(tmp_path, cid, make, match):
    """Every A3/A4 rule and the schema's own: a ConfigError naming its
    rule (one message per rule)."""
    with pytest.raises(ConfigError, match=match):
        _load_case(tmp_path, make(tmp_path))


def _single(t, **keys):
    d = P5.p5_dict(t)
    _fs(d).update(keys)
    return d


def _cross_single(t, **keys):
    d = P7B3.p7_dict(t, cross_set=False)
    _cx(d).update(keys)
    return d


def _ind_pins(t, pins):
    d = ind_dict(t)
    _fs(d)['source_sha256'] = pins
    return d


SCHEMA_REFUSALS = [
    # (id, the refused case, its twin: the same case without the offending value)
    ('single_with_sources', lambda t: _single(t, sources='independent'), lambda t: _single(t)),
    ('single_with_shared', lambda t: _single(t, sources='shared'), lambda t: _single(t)),
    ('single_with_pins', lambda t: _single(t, source_sha256={'fs': 'f' * 64}),
     lambda t: _single(t)),
    ('cross_single_with_sources', lambda t: _cross_single(t, sources='independent'),
     lambda t: _cross_single(t)),
    ('sources_value', _edit(lambda d: _fs(d).update(sources='separate')), ind_dict),
    ('pin_value', lambda t: _ind_pins(t, dict(_kpins('k', 4, 4), k1='xyz')), ind_dict),
    ('pins_empty', lambda t: _ind_pins(t, {}), ind_dict),
]


@pytest.mark.parametrize('cid,make,twin', SCHEMA_REFUSALS, ids=[c[0] for c in SCHEMA_REFUSALS])
def test_tt2_schema_refusals_and_twins(tmp_path, cid, make, twin):
    """The P5t keys exist on kernel sets only (a single-kernel binding with
    either key, either place, fails the schema), with their enum and sha256
    forms and at least one pin; each twin loads."""
    with pytest.raises(ConfigError, match='tfm_case validation failed'):
        _load_case(tmp_path, make(tmp_path), 'bad.yaml')
    _load_case(tmp_path, twin(tmp_path), 'twin.yaml')


def test_tt2_loader_twins_accept_the_declared_forms(tmp_path):
    """The corrected twins load: the independent set with jackknife and pins,
    with and without the cross-mesh independent set; a shared cross set
    beside an independent primary; an explicit ``sources: shared`` without
    pins. The keys reach the resolved fixed-source blocks, pins lower-cased."""
    d = ind_dict(tmp_path)
    _fs(d)['source_sha256']['k2'] = _fs(d)['source_sha256']['k2'].upper()
    c = _load_case(tmp_path, d, 'a.yaml')
    fs = c['source']['fixed_source']
    assert fs['sources'] == 'independent' and fs['kernel_term'] == 'jackknife'
    assert fs['source_sha256'] == _kpins('k', 4, 4)
    cx = c['reporting']['cross_mesh']['fixed_source']
    assert cx['sources'] == 'independent' and cx['source_sha256'] == _kpins('x', 4, 12)
    _load_case(tmp_path, ind_dict(tmp_path, cross=False), 'b.yaml')
    _load_case(tmp_path, ind_dict(tmp_path, cross=False, cross_n=2), 'c.yaml')
    d = ind_dict(tmp_path, primary=False, cross=False)
    _fs(d)['sources'] = 'shared'
    c = _load_case(tmp_path, d, 'd.yaml')
    assert c['source']['fixed_source']['sources'] == 'shared'
    assert 'source_sha256' not in c['source']['fixed_source']
    # three kernels is enough for the jackknife, and for an independent set
    _load_case(tmp_path, ind_dict(tmp_path, n=3, cross_n=3), 'e.yaml')


def test_tt2_loader_refusal_exits_2_and_writes_nothing(tmp_path, capsys):
    """A P5t loader refusal through run_tfm is exit 2 with nothing written."""
    d = ind_dict(tmp_path)
    _fs(d)['kernel_term'] = 'spread'
    case = write_case(tmp_path / 'bad.yaml', d)
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    assert not out.exists() or not any(out.iterdir())
    assert 'needs kernel_term jackknife' in capsys.readouterr().err


# ============================================================ TT-4 physics digest

# physics_sha256 of the dummy-pinned loader cases under the pre-P5t loader (git archive
# 65b5765a; path-independent): P5's single binding with an identity gate record, P7b3's
# two-kernel set, and a four-kernel jackknife set (sha0 4)
PRE_P5T_PHYSICS = {
    'single': '4fa8fb893a06a442df53d8f641aa657f61e10b3f7697da32b0ac1374f58c8b04',
    'set2': '0ef5f567aff31faf76f5b9e4c70a188d96ba086a935317e8e893f9287425de0d',
    'set4jk': '43c9dd3ffd400ab52f899a8abf0e6b3e4cc65ab1c4d3dde5bed54ae717a72ecd',
}


def pre_p5t_dicts(tmp):
    d = P7B3.p7_dict(tmp)
    d['source']['fixed_source'] = dict(P7B3._ks('ksA', n=4, sha0=4), kernel_term='jackknife')
    return {'single': P5.p5_dict(tmp), 'set2': P7B3.p7_dict(tmp), 'set4jk': d}


def test_tt4_physics_digest_without_the_flag_is_the_pre_p5t_digest(tmp_path):
    """Cases without the P5t keys hash as before P5t (pinned digests of the
    base loader), wherever the case file lives; an explicit ``sources:
    shared`` hashes as no key."""
    for where in ('one', 'two'):
        for name, d in pre_p5t_dicts(tmp_path / where).items():
            c = _load_case(tmp_path / where, d, f'{name}.yaml')
            assert c['physics_sha256'] == PRE_P5T_PHYSICS[name], (where, name)
            if name != 'single':
                d['source']['fixed_source']['sources'] = 'shared'
                d['reporting']['cross_mesh']['fixed_source']['sources'] = 'shared'
                c2 = _load_case(tmp_path / where, d, f'{name}_shared.yaml')
                assert c2['physics_sha256'] == PRE_P5T_PHYSICS[name], (where, name)
                assert c2['sha256'] != c['sha256']


def test_tt4_physics_digest_with_the_flag(tmp_path):
    """The flag with its pins changes physics_sha256 (against the same set
    without them, the pre-P5t digest); another pin changes it again; the
    cross set's keys (reporting) change only the case sha256."""
    d = ind_dict(tmp_path, cross=False)
    c = _load_case(tmp_path, d, 'ind.yaml')
    assert c['physics_sha256'] != PRE_P5T_PHYSICS['set4jk']
    d2 = copy.deepcopy(d)
    _fs(d2)['source_sha256']['k3'] = _sha('P5t another pin')
    c2 = _load_case(tmp_path, d2, 'ind2.yaml')
    assert c2['physics_sha256'] not in (c['physics_sha256'], PRE_P5T_PHYSICS['set4jk'])
    # upper-case pins hash as their lower-case spelling
    d3 = copy.deepcopy(d)
    _fs(d3)['source_sha256'] = {k: v.upper() for k, v in _fs(d3)['source_sha256'].items()}
    assert _load_case(tmp_path, d3, 'ind3.yaml')['physics_sha256'] == c['physics_sha256']
    dx = ind_dict(tmp_path, cross=True)
    cx = _load_case(tmp_path, dx, 'indx.yaml')
    assert cx['physics_sha256'] == c['physics_sha256'] and cx['sha256'] != c['sha256']
    # the set's kernels without the keys: the base digest
    d4 = copy.deepcopy(d)
    for key in ('sources', 'source_sha256'):
        _fs(d4).pop(key)
    assert _load_case(tmp_path, d4, 'plain.yaml')['physics_sha256'] == \
        PRE_P5T_PHYSICS['set4jk']


# ============================================================ TT-5 loader of Design B

def write_analysis(path, doc=None, raw=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        path.write_bytes(raw)
    else:
        path.write_text(json.dumps(doc, indent=1))
    return P1.sha256(path)


def _an_doc(**edits):
    doc = {'kind': 'analysis', 'phase': 'TFM-B P3', 'gate_mesh': 'R1',
           'replicas': [{'export_manifest_sha256': str(i) * 64} for i in (1, 2, 3)],
           'gates_summary': dict(GATES_SUMMARY), 'tool': {'sha256_at_import': TOOL_SHA}}
    for k, v in edits.items():
        if v is _DEL:
            doc.pop(k)
        else:
            doc[k] = v
    return doc


def an_dict(tmp, doc=None, *, raw=None, sha=None, gate_record=False, path=None):
    """P5's loader case whose identity names an analysis file written here
    (``gate_record``: the gate-record key kept beside it)."""
    tmp = Path(tmp)
    d = P5.p5_dict(tmp)
    p = tmp / 'an' / 'analysis.json'
    got = write_analysis(p, _an_doc() if doc is None and raw is None else doc, raw)
    ident = d['verification']['identity']
    if not gate_record:
        ident.pop('gate_record')
    ident['analysis'] = {'path': str(path or p), 'sha256': sha or got}
    return d


ANALYSIS_LOADER_REFUSALS = [
    ('sha_mismatch', lambda t: an_dict(t, sha='0' * 64), r'has sha256 [0-9a-f]{64}, not the '
     r'pinned 0{64}'),
    ('kind', lambda t: an_dict(t, _an_doc(kind='gates')), r"kind 'gates', not 'analysis'"),
    ('kind_missing', lambda t: an_dict(t, _an_doc(kind=_DEL)), r"kind None, not 'analysis'"),
    ('phase', lambda t: an_dict(t, _an_doc(phase='TFM-B P2')),
     r"phase 'TFM-B P2', not 'TFM-B P3'"),
    ('phase_missing', lambda t: an_dict(t, _an_doc(phase=_DEL)), r"phase None, not 'TFM-B P3'"),
    ('no_replicas', lambda t: an_dict(t, _an_doc(replicas=_DEL)), r'no replicas list'),
    ('replicas_not_a_list', lambda t: an_dict(t, _an_doc(replicas={'r1': {}})),
     r'no replicas list'),
    ('not_json', lambda t: an_dict(t, raw=b'{not json'), r'is not JSON'),
    ('not_an_object', lambda t: an_dict(t, raw=b'[1, 2]'), r"kind None, not 'analysis'"),
    ('missing_file', lambda t: an_dict(t, path=Path(t) / 'nowhere' / 'analysis.json',
                                       sha='0' * 64), r'cannot read'),
    ('both_keys', lambda t: an_dict(t, gate_record=True),
     r'should not be valid under|is valid under each of'),
    ('neither_key', lambda t: (lambda d: (d['verification']['identity'].pop('gate_record'), d)[1])(
        P5.p5_dict(t)), r"'gate_record' is a required property"),
    ('analysis_without_sha', lambda t: (lambda d: (d['verification']['identity']['analysis']
                                                   .pop('sha256'), d)[1])(an_dict(t)),
     r"'sha256' is a required property"),
    ('analysis_extra_key', lambda t: (lambda d: (d['verification']['identity']['analysis']
                                                 .update(kind='analysis'), d)[1])(an_dict(t)),
     r'kind'),
]


@pytest.mark.parametrize('cid,make,match', ANALYSIS_LOADER_REFUSALS,
                         ids=[c[0] for c in ANALYSIS_LOADER_REFUSALS])
def test_tt5_analysis_loader_refusals(tmp_path, cid, make, match):
    """Each Design B load rule is its own ConfigError (sha, kind, phase,
    replica list, JSON, file; exactly one of the two keys; the analysis
    block's own schema)."""
    with pytest.raises(ConfigError, match=match):
        _load_case(tmp_path, make(tmp_path))


def test_tt5_analysis_loader_twin_and_both_keys_message_differs(tmp_path):
    """The valid analysis loads: identity.analysis {path as given, sha256
    lower-cased}, no gate_record key; the case's identity_analysis carries the
    resolved path; a relative path resolves against the case directory. Both
    keys and neither key give different messages."""
    d = an_dict(tmp_path / 'a')
    sha = d['verification']['identity']['analysis']['sha256']
    d['verification']['identity']['analysis']['sha256'] = sha.upper()
    c = _load_case(tmp_path / 'a', d)
    ia = c['verification']['identity']['analysis']
    assert ia == {'path': str(tmp_path / 'a' / 'an' / 'analysis.json'), 'sha256': sha}
    assert 'gate_record' not in c['verification']['identity']
    assert c['identity_analysis']['resolved_path'] == str(
        (tmp_path / 'a' / 'an' / 'analysis.json').resolve())
    assert c['identity_analysis']['sha256'] == sha
    d = an_dict(tmp_path / 'b')
    d['verification']['identity']['analysis']['path'] = 'an/analysis.json'
    c = _load_case(tmp_path / 'b', d)
    assert c['identity_analysis']['resolved_path'] == str(
        (tmp_path / 'b' / 'an' / 'analysis.json').resolve())
    msgs = []
    for make in (lambda t: an_dict(t, gate_record=True),
                 lambda t: (lambda x: (x['verification']['identity'].pop('gate_record'), x)[1])(
                     P5.p5_dict(t))):
        with pytest.raises(ConfigError) as e:
            _load_case(tmp_path / 'c', make(tmp_path / 'c'))
        msgs.append(str(e.value))
    assert msgs[0] != msgs[1]
    # a case without identity analysis has no identity_analysis key
    assert 'identity_analysis' not in _load_case(tmp_path / 'd', P5.p5_dict(tmp_path / 'd'))


def test_tt4_identity_analysis_enters_physics_only_when_given(tmp_path):
    """The analysis sha256 enters physics_sha256 (two analyses, two digests,
    both unlike the gate-record case's pre-P5t digest); the gate-record case
    keeps the pre-P5t digest (TT-4 above)."""
    c1 = _load_case(tmp_path / 'a', an_dict(tmp_path / 'a'))
    c2 = _load_case(tmp_path / 'b', an_dict(tmp_path / 'b', _an_doc(task='another')))
    assert c1['physics_sha256'] != c2['physics_sha256']
    assert PRE_P5T_PHYSICS['single'] not in (c1['physics_sha256'], c2['physics_sha256'])
    # the same analysis bytes at another path: the same digest (sha256, not the path)
    c3 = _load_case(tmp_path / 'c', an_dict(tmp_path / 'c'))
    assert c3['physics_sha256'] == c1['physics_sha256']


# ============================================================ TT-5 verification helpers

class _DS:
    def __init__(self, label, sha):
        self.label, self.manifest_sha256 = label, sha


def test_tt5_check_analysis_replicas_rules():
    """Every case replica exactly once and no other: missing, duplicated and
    extra replicas are each a TFMDataError with its own message; the twin
    (the same replicas in another order) passes."""
    ds = [_DS(f'r{i}', str(i) * 64) for i in (1, 2, 3)]
    ok = {'replicas': [{'export_manifest_sha256': str(i) * 64} for i in (3, 1, 2)]}
    vf.check_analysis_replicas(ok, ds)
    miss = {'replicas': ok['replicas'][:2]}
    with pytest.raises(TFMDataError, match=r"other than once \(replica: count\) \{'r2': 0\}"):
        vf.check_analysis_replicas(miss, ds)
    dup = {'replicas': ok['replicas'] + [ok['replicas'][0]]}
    with pytest.raises(TFMDataError, match=r"other than once \(replica: count\) \{'r3': 2\}"):
        vf.check_analysis_replicas(dup, ds)
    extra = {'replicas': ok['replicas'] + [{'export_manifest_sha256': '9' * 64}]}
    with pytest.raises(TFMDataError, match=r'1 replicas not in the case'):
        vf.check_analysis_replicas(extra, ds)
    with pytest.raises(TFMDataError):
        vf.check_analysis_replicas({'replicas': []}, ds)


def test_tt5_identity_analysis_is_hashed_again(tmp_path):
    """identity_analysis returns the parsed file when its sha256 is the pin
    (any case), and refuses a changed or missing file."""
    p = tmp_path / 'analysis.json'
    sha = write_analysis(p, _an_doc())
    assert vf.identity_analysis(p, sha) == _an_doc()
    assert vf.identity_analysis(str(p), sha.upper()) == _an_doc()
    p.write_text(p.read_text() + '\n')
    with pytest.raises(TFMDataError, match='changed since the case was loaded'):
        vf.identity_analysis(p, sha)
    with pytest.raises(TFMDataError, match='cannot read'):
        vf.identity_analysis(tmp_path / 'absent.json', sha)


# ============================================================ run_tfm (TT-1, TT-2, TT-3)

def _ipin(px, key):
    k = px['ce'][key]
    return {'id': key, 'path': str(k.root), 'sha256': P1.sha256(k.npz)}


def kset(px, sid, keys, *, pins=None, flag=True, jackknife=True):
    """A kernel-set block of the fixture kernels ``keys`` (ids = keys), with
    the jackknife kernel term and, when ``flag``, ``independent`` with
    ``pins`` (default: the kernels' own sources)."""
    blk = {'id': sid, 'replicas': [_ipin(px, k) for k in keys]}
    if jackknife:
        blk['kernel_term'] = 'jackknife'
    if flag:
        blk.update(sources='independent', source_sha256=_pins(keys) if pins is None else pins)
    return blk


def run_case(px, tmp, name, *, fs=None, cross=None, identity=True, edits=None):
    """P5's synthetic mesh-A case with source.fixed_source ``fs`` (default the
    P2 kernel) and, when ``cross``, that set on the R1 cross mesh (binned
    default policy); without it R1 is two_moment."""
    e = {}
    if fs is not None:
        e[('source', 'fixed_source')] = fs
    if cross is None:
        e[('reporting', 'cross_mesh', 'operator')] = {'kernel_policy': 'two_moment',
                                                      'shape_source': 'pooled'}
    else:
        e[('reporting', 'cross_mesh', 'operator')] = {'shape_source': 'pooled'}
        e[('reporting', 'cross_mesh', 'fixed_source')] = cross
    e.update(edits or {})
    return P5.p5x_case(px, tmp, name=name, edits=e, identity=identity)


def _run(case, out):
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    man = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() \
        else None
    z = dict(np.load(out / 'tfm_kernel.npz')) if (out / 'tfm_kernel.npz').exists() else None
    return rc, man, z


class _Spy:
    """Records every bind_fixed_source_set call (set id, ids, sources, pins,
    same_runs statepoints) and passes it on."""

    def __init__(self, real):
        self.real, self.calls = real, []

    def __call__(self, kernels, replicas, **kw):
        sr = kw.get('same_runs')
        self.calls.append({'set_id': kw.get('set_id'), 'ids': list(kw.get('ids') or []),
                           'mesh': kw.get('mesh'), 'sources': kw.get('sources', 'shared'),
                           'pins': kw.get('source_pins'),
                           'same_runs': None if sr is None else [k.statepoint_sha256
                                                                 for k in sr]})
        return self.real(kernels, replicas, **kw)


@pytest.fixture(scope='module')
def run_ind(px):
    """The independent-source case: the A set {i1..i4} (jackknife,
    ``independent``, pins) and the R1 cross set {x1..x4} (the same runs,
    ``independent``), identity against the gates_v2 record; every
    bind_fixed_source_set call spied."""
    tmp = px['tmp'] / 'run_ind'
    tmp.mkdir()
    case = run_case(px, tmp, 'ind', fs=kset(px, 'ksI', IND),
                    cross=kset(px, 'ksX', XR1, jackknife=False))
    spy = _Spy(validate.bind_fixed_source_set)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(validate, 'bind_fixed_source_set', spy)
        res = _run(case, tmp / 'out')
    return res + (spy.calls, case)


def test_tt1_run_tfm_independent_set_completes_with_kt2(run_ind):
    """PT5-2 in run_tfm: exit 0; the primary binding record carries mode
    independent with the case's pins; the set, its options and its 10 pools
    are recorded; the KT-2 record has the three splits of four kernels."""
    rc, man, z, calls, case = run_ind
    assert rc == 0, (man or {}).get('verification')
    fsr = man['inputs']['fixed_source']
    assert fsr['sources'] == 'independent'
    assert fsr['source_sha256'] == _pins(IND)
    assert fsr['kernel_term'] == 'jackknife'
    rec = fsr['binding']['checks']['kernel_set_source']
    assert rec['status'] == 'pass'
    assert rec['values'] == {'mode': 'independent', 'per_kernel': _pins(IND), 'pins': _pins(IND)}
    assert fsr['binding']['refusals'] == []
    assert set(fsr['jackknife_pools']) == {f'without_{k}' for k in IND} | {
        'half_i1+i2', 'half_i3+i4', 'half_i1+i3', 'half_i2+i4', 'half_i1+i4', 'half_i2+i3'}
    assert fsr['jackknife_splits'] == [['half_i1+i2', 'half_i3+i4'], ['half_i1+i3', 'half_i2+i4'],
                                       ['half_i1+i4', 'half_i2+i3']]
    kt = man['reporting']['kernel_set']['kt2_halves']
    assert [s_['halves'] for s_ in kt['splits']] == fsr['jackknife_splits']
    assert z['kt2_fraction'].shape[0] == 3
    assert z['kernel_set_half_K'].shape[0] == 6 and z['kernel_set_loo_K'].shape[0] == 4


def _find(obj, key, path=()):
    """Every (path, value) of a key anywhere in a JSON object."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                out.append((path + (k,), v))
            out += _find(v, key, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _find(v, key, path + (i,))
    return out


def test_tt1_run_tfm_cross_binding_is_the_same_runs(run_ind):
    """The cross binding (R1) is recorded with mode independent, its pins and
    a passing kernel_set_same_runs whose per-kernel statepoints and sources
    are the primary kernels' (runs 1..4 in order)."""
    rc, man, z, calls, case = run_ind
    hits = [v for p, v in _find(man, 'kernel_set_same_runs')]
    assert len(hits) == 1
    sr = hits[0]
    assert sr['status'] == 'pass'
    assert sr['values']['per_kernel'] == {
        f'x{j}': {'statepoint_sha256': SP[j], 'primary_statepoint_sha256': SP[j],
                  'source_sha256': SRC[j], 'primary_source_sha256': SRC[j]} for j in RUNS}
    srcs = [v for p, v in _find(man, 'kernel_set_source')]
    modes = sorted(json.dumps(v['values'].get('pins'), sort_keys=True) for v in srcs)
    assert modes == sorted(json.dumps(x, sort_keys=True) for x in (_pins(IND), _pins(XR1)))
    assert all(v['values']['mode'] == 'independent' for v in srcs)


def test_tt3_pools_get_their_subset_pins_and_the_cross_set_the_primary_runs(run_ind):
    """TT-3 (spy on bind_fixed_source_set): the set is bound once with all
    four pins; each of the 10 jackknife pools with exactly its own kernels'
    pins (never the full map); the cross set with its own pins and the
    primary set's kernels, in order, as same_runs; nothing else is bound
    with the flag."""
    rc, man, z, calls, case = run_ind
    prim = [c for c in calls if c['set_id'] == 'ksI']
    pools = [c for c in calls if (c['set_id'] or '').startswith('ksI:')]
    cross = [c for c in calls if c['set_id'] == 'ksX']
    assert len(prim) == 1 and len(pools) == 10 and len(cross) == 1
    assert prim[0]['sources'] == 'independent' and prim[0]['pins'] == _pins(IND)
    assert prim[0]['same_runs'] is None
    for c in pools:
        assert c['sources'] == 'independent', c['set_id']
        assert c['pins'] == _pins(c['ids']), c['set_id']
        assert len(c['ids']) in (2, 3) and c['same_runs'] is None
    assert cross[0]['sources'] == 'independent' and cross[0]['pins'] == _pins(XR1)
    assert cross[0]['mesh'] == 'R1'
    assert cross[0]['same_runs'] == [SP[j] for j in RUNS]
    assert len(calls) == 12


RUN_REFUSALS = [
    # (id, fs, cross, stderr fragments)
    ('flag_absent', lambda px: kset(px, 'ksI', IND, flag=False), None,
     ('kernel_set_source', TODAY)),
    ('missing_pin', lambda px: kset(px, 'ksI', IND, pins=_pins(IND, lambda p: p.pop('i3'))),
     None, ('kernel_set_source', "source pins missing for ['i3']")),
    ('extra_pin', lambda px: kset(px, 'ksI', IND, pins=_pins(
        IND, lambda p: p.__setitem__('i9', _sha('P5t a fifth bank')))), None,
     ('kernel_set_source', "source pins name kernels not in the set: ['i9']")),
    ('wrong_pin', lambda px: kset(px, 'ksI', IND, pins=_pins(
        IND, lambda p: p.__setitem__('i2', _sha('P5t not run 2 bank')))), None,
     ('kernel_set_source', 'differs from its pin')),
    ('cross_another_run', lambda px: kset(px, 'ksI', IND),
     lambda px: kset(px, 'ksX', ('x1', 'xo', 'x3', 'x4'), jackknife=False),
     ('kernel_set_same_runs', 'xo: statepoint sha256')),
    ('cross_another_source', lambda px: kset(px, 'ksI', IND),
     lambda px: kset(px, 'ksX', ('x1', 'xs', 'x3', 'x4'), jackknife=False),
     ('kernel_set_same_runs', 'xs: source sha256')),
]


@pytest.mark.parametrize('cid,fs,cross,frags', RUN_REFUSALS, ids=[c[0] for c in RUN_REFUSALS])
def test_tt2_run_tfm_binding_refusals_exit_2(px, tmp_path, capsys, cid, fs, cross, frags):
    """Each binding refusal through run_tfm is exit 2 naming its check and
    reason (the flag-off one with today's text), no manifest written; the
    twin is the TT-1 run."""
    case = run_case(px, tmp_path, cid, fs=fs(px), cross=None if cross is None else cross(px),
                    identity=False)
    rc, man, z = _run(case, tmp_path / 'out')
    err = capsys.readouterr().err
    assert rc == 2 and man is None, err
    for f in frags:
        assert f in err, (cid, err[-2000:])


# ============================================================ TT-5 run_tfm (PT5-4)

def _analysis_identity(path, sha):
    return {('verification', 'identity'): dict(copy.deepcopy(P5.SYN_IDENTITY),
                                                analysis={'path': str(path), 'sha256': sha})}


def _cached(px, key, make):
    if key not in px['runs']:
        tmp = px['tmp'] / f'run_{key}'
        tmp.mkdir()
        px['runs'][key] = _run(make(tmp), tmp / 'out')
    return px['runs'][key]


@pytest.fixture(scope='module')
def run_gr(px):
    """P5's synthetic case (the P2 kernel), identity from the gates_v2 record
    g3 (its analysis.json the full tool analysis): exit 0."""
    return _cached(px, 'gr', lambda t: run_case(px, t, 'gr'))


@pytest.fixture(scope='module')
def run_an(px):
    """The same case with identity.analysis = g3's own analysis.json file
    (the same bytes): exit 0."""
    p = px['analysis_path']
    return _cached(px, 'an', lambda t: run_case(px, t, 'an',
                                                edits=_analysis_identity(p, P1.sha256(p))))


SHA_KEYS = ('case_sha256', 'physics_sha256', 'source_sha256')


def _bitwise(a, b):
    """Equal dtype and shape, and equal bytes for numeric arrays (NaN where
    NaN), equal elements otherwise."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in 'biufc':
        return a.tobytes() == b.tobytes()
    return bool(np.array_equal(a, b))


def test_tt5_identity_rows_from_the_analysis_equal_the_gate_records(px, run_gr, run_an):
    """PT5-4: both runs pass; every npz array but the case, physics and source
    sha256 is bitwise equal; the manifest's identity rows (reporting.identity,
    parameters) and every verification gate are equal, the identity
    parameters' reference aside, which names the analysis path and sha256 (the
    gate record's path, ' analysis.json' and the record's sha256 on the other
    route)."""
    (rc1, m1, z1), (rc2, m2, z2) = run_gr, run_an
    assert rc1 == 0 and rc2 == 0
    assert m1['verification_passed'] is True and m2['verification_passed'] is True
    assert set(z1) == set(z2)
    for k in z1:
        if k in SHA_KEYS:
            continue
        assert _bitwise(z1[k], z2[k]), k
    assert m1['reporting']['identity'] == m2['reporting']['identity']
    assert m1['parameters'] == m2['parameters']
    g1, g2 = copy.deepcopy(m1['verification']['gates']), copy.deepcopy(m2['verification']['gates'])
    r1 = g1['identity_parameters'].pop('reference')
    r2 = g2['identity_parameters'].pop('reference')
    assert g1 == g2
    gpath, gsha = px['g3']
    asha = P1.sha256(px['analysis_path'])
    assert r1 == f'{gpath} analysis.json replicas[].resolved[A][grouping] (sha256 {gsha})'
    assert r2 == (f'{px["analysis_path"]} replicas[].resolved[A][grouping] (sha256 {asha})')
    assert set(m1['verification']['gates']) == set(m2['verification']['gates'])
    assert 'identity_parameters' in m2['verification']['gates']


def test_tt5_manifest_records_the_identity_analysis(px, run_gr, run_an):
    """inputs.identity_analysis: path as given, sha256, kind, phase, the tool
    sha256, gates_summary verbatim (its false gates kept false) and the role;
    absent on the gate-record route."""
    m1, m2 = run_gr[1], run_an[1]
    assert 'identity_analysis' not in m1['inputs']
    asha = P1.sha256(px['analysis_path'])
    assert m2['inputs']['identity_analysis'] == {
        'path': str(px['analysis_path']), 'sha256': asha, 'kind': 'analysis',
        'phase': 'TFM-B P3', 'tool_sha256': TOOL_SHA, 'gates_summary': GATES_SUMMARY,
        'role': 'identity reference only: no gate is judged from it and it links no build'}


def _edited_analysis(px, tmp, fn):
    doc = copy.deepcopy(px['analysis'])
    fn(doc)
    p = Path(tmp) / 'analysis' / 'analysis.json'
    return p, write_analysis(p, doc)


def _extra(doc):
    r = copy.deepcopy(doc['replicas'][0])
    r['export_manifest_sha256'] = _sha('P5t a replica not in the case')
    doc['replicas'].append(r)


ANALYSIS_RUN_REFUSALS = [
    ('extra_replica', _extra, r'1 replicas not in the case'),
    ('duplicated_replica', lambda d: d['replicas'].append(copy.deepcopy(d['replicas'][1])),
     "case replicas found other than once (replica: count) "
     "{'tfm_b_p3_eigen_v1:seed2:p3_seed2/export': 2}"),
    ('missing_replica', lambda d: d['replicas'].pop(2),
     "case replicas found other than once (replica: count) "
     "{'tfm_b_p3_eigen_v1:seed3:p3_seed3/export': 0}"),
]


@pytest.mark.parametrize('cid,fn,frag', ANALYSIS_RUN_REFUSALS,
                         ids=[c[0] for c in ANALYSIS_RUN_REFUSALS])
def test_tt5_analysis_replica_refusals_exit_2(px, tmp_path, capsys, cid, fn, frag):
    """Each replica rule of Design B is exit 2 at run time with its own
    message (the case loads: the replicas are checked against the opened
    exports), nothing written; the twin is run_an."""
    p, sha = _edited_analysis(px, tmp_path, fn)
    case = run_case(px, tmp_path, cid, edits=_analysis_identity(p, sha))
    config.load_tfm_case(case)                  # a valid case at load
    rc, man, z = _run(case, tmp_path / 'out')
    err = capsys.readouterr().err
    assert rc == 2 and man is None
    assert frag in err, err[-2000:]


def test_tt5_analysis_changed_after_load_exits_2(px, tmp_path, capsys, monkeypatch):
    """The analysis is hashed again at run time: a file changed after the
    case was loaded is exit 2 ('changed since the case was loaded'), nothing
    written."""
    p, sha = _edited_analysis(px, tmp_path, lambda d: None)
    case = run_case(px, tmp_path, 'changed', edits=_analysis_identity(p, sha))
    real = config.load_tfm_case

    def load_then_change(path):
        c = real(path)
        p.write_text(p.read_text() + '\n')
        return c
    monkeypatch.setattr(run_tfm.config, 'load_tfm_case', load_then_change)
    rc, man, z = _run(case, tmp_path / 'out')
    err = capsys.readouterr().err
    assert rc == 2 and man is None
    assert 'changed since the case was loaded' in err, err[-2000:]


# ============================================================ TT-6 shared sets as before

def test_tt6_shared_set_record_is_the_pre_p5t_record(op):
    """A shared set (s1..s3 on one source) binds with the pre-P5t
    kernel_set_source record: {'per_kernel'} only (no mode, no pins), status
    pass, empty detail, no same-runs check; the explicit default
    ``sources='shared'`` gives the same record."""
    want = {'status': 'pass', 'refusal': False, 'detail': '',
            'values': {'per_kernel': {k: P7B3.SOURCE_H5 for k in SHARED}}, 'limits': {}}
    for kw in ({}, {'sources': 'shared'}):
        b = _bind(op, SHARED, **kw)
        assert b.record.checks['kernel_set_source'] == want, kw
        assert 'kernel_set_same_runs' not in b.record.checks
        assert b.record.refusals == []


# ============================================================ git-backed: the base tree

def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(scope='module')
def base_src(tmp_path_factory):
    """The package source of the base 65b5765a (git archive into tmp); skips
    without git or the commit (CI's depth-1 checkout)."""
    try:
        ok = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE}^{{commit}}'],
                            capture_output=True, timeout=60, env=_git_env()).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        pytest.skip(f'the base commit {BASE} is not in this repository')
    data = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', BASE, 'src'],
                          capture_output=True, check=True, timeout=120, env=_git_env()).stdout
    dst = tmp_path_factory.mktemp('base_src')
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dst, filter='data')
    return dst / 'src'


_BIND_SCRIPT = r'''
import json, sys
from msrnoise import tfm
from msrnoise.tfm import validate
from msrnoise.tfm.layout import TFMDataError
spec = json.load(open(sys.argv[1]))
reps = [tfm.open_artifact(p) for p in spec['reps']]
gates = [validate.load_gate_record(p, s) for p, s in spec['gates']]
out = {}
def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ('wall_time_s', 'peak_rss_bytes')}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x
for name, kernels in spec['sets'].items():
    ks = [tfm.open_artifact(p, pin=s) for p, s in kernels['kernels']]
    try:
        b = validate.bind_fixed_source_set(ks, reps, gate_records=gates, mesh=kernels['mesh'],
                                           ids=kernels['ids'], set_id=name)
        out[name] = {'record': strip(b.record.to_dict()),
                     'members': [strip(m.record.to_dict()) for m in b.members]}
    except TFMDataError as exc:
        out[name] = {'refused': str(exc), 'record': strip(exc.record.to_dict())}
sys.stdout.write(json.dumps(out, sort_keys=True))
'''


def _run_tree(src, script, *args, cwd):
    env = dict(_git_env(), PYTHONPATH=str(src))
    p = subprocess.run([sys.executable, '-c', script, *map(str, args)], capture_output=True,
                       text=True, env=env, cwd=str(cwd), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def test_tt6_shared_set_binding_records_equal_the_base_trees(px, base_src, tmp_path):
    """TT-6 and PT5-1(b) in small (git-backed): the shared sets {s1, s2, s3}
    {s1, s3} bound by the base tree and by this tree give byte-equal
    binding and member records (wall time and RSS removed); so does the
    refusal of the four-source set without the flag (today's record and
    text)."""
    def ks(keys):
        return [[str(px['ce'][k].root), P1.sha256(px['ce'][k].npz)] for k in keys]
    spec = {'reps': [str(r.root) for r in px['reps']],
            'gates': [[str(px['g2'][0]), px['g2'][1]], [str(px['g3'][0]), px['g3'][1]]],
            'sets': {'shared3': {'kernels': ks(SHARED), 'ids': list(SHARED), 'mesh': 'A'},
                     'shared2': {'kernels': ks(('s1', 's3')), 'ids': ['a', 'b'], 'mesh': 'A'},
                     'four_sources': {'kernels': ks(IND), 'ids': list(IND), 'mesh': 'A'}}}
    sp = tmp_path / 'spec.json'
    sp.write_text(json.dumps(spec))
    base = _run_tree(base_src, _BIND_SCRIPT, sp, cwd=tmp_path)
    head = _run_tree(PKG.parent, _BIND_SCRIPT, sp, cwd=tmp_path)
    assert head == base
    got = json.loads(head)
    assert 'refused' in got['four_sources'] and TODAY in got['four_sources']['refused']
    assert got['shared3']['record']['refusals'] == []


_DIGEST_SCRIPT = r'''
import json, sys
from msrnoise import config
out = {}
for p in sys.argv[1:]:
    try:
        c = config.load_tfm_case(p)
        out[p] = {'sha256': c['sha256'], 'physics_sha256': c['physics_sha256'],
                  'resolved': json.dumps(c['resolved_config'], sort_keys=True, default=str)}
    except Exception as exc:
        out[p] = {'error': type(exc).__name__ + ': ' + str(exc)}
sys.stdout.write(json.dumps(out, sort_keys=True))
'''


def _uses_p5t_keys(node, parent=None) -> list:
    """The P5t options a parsed case uses: ``sources`` or ``source_sha256``
    under a ``fixed_source`` block, ``analysis`` under ``identity`` (the keys
    P5t added to the tfm_case schema), at any depth (variants included)."""
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            if parent == 'fixed_source' and k in ('sources', 'source_sha256'):
                found.append(f'{parent}.{k}')
            if parent == 'identity' and k == 'analysis':
                found.append(f'{parent}.{k}')
            found += _uses_p5t_keys(v, k)
    elif isinstance(node, list):
        for v in node:
            found += _uses_p5t_keys(v, parent)
    return found


def _base_config_names():
    """The configs/tfm/*.yaml names (mg_* excluded) committed at the base."""
    p = subprocess.run(['git', '-C', str(ROOT), 'ls-tree', '--name-only', BASE, 'configs/tfm/'],
                       capture_output=True, text=True, check=True, timeout=60, env=_git_env())
    names = [Path(n).name for n in p.stdout.split()]
    return sorted(n for n in names if n.endswith('.yaml') and not n.startswith('mg_'))


def test_tt4_committed_configs_and_synthetic_cases_hash_as_at_the_base(base_src, tmp_path):
    """TT-4 and PT5-1(d) (git-backed): every committed configs/tfm case
    except the mg_* campaign configs that does not use a P5t option, and the
    three synthetic cases of the pinned digests, load to the same resolved
    config, case sha256 and physics sha256 (or the same error) under the base
    loader and this one; the synthetic digests are the pins. Every case
    committed at the base is in that set (none uses a P5t option). A case
    that uses one (P5c's triga_h_*) is out of scope of the equality and must
    be refused by the base loader's schema, naming the key
    (REV-7ba1f99-04)."""
    import yaml
    import re as _re
    paths = sorted(p for p in (ROOT / 'configs' / 'tfm').glob('*.yaml')
                   if not p.name.startswith('mg_'))
    uses = {p.name: _uses_p5t_keys(yaml.safe_load(p.read_text())) for p in paths}
    cfgs = [str(p) for p in paths if not uses[p.name]]
    new_keys = [str(p) for p in paths if uses[p.name]]
    base_names = _base_config_names()
    assert len(base_names) >= 20
    assert set(base_names) <= {Path(c).name for c in cfgs}, \
        sorted(n for n in base_names if uses.get(n) or not (ROOT / 'configs' / 'tfm' / n).exists())
    syn = []
    for name, d in pre_p5t_dicts(tmp_path).items():
        syn.append(str(write_case(tmp_path / f'{name}.yaml', d)))
    base = json.loads(_run_tree(base_src, _DIGEST_SCRIPT, *cfgs, *syn, *new_keys, cwd=ROOT))
    head = json.loads(_run_tree(PKG.parent, _DIGEST_SCRIPT, *cfgs, *syn, cwd=ROOT))
    assert head == {k: v for k, v in base.items() if k not in new_keys}
    for name, p in zip(pre_p5t_dicts(tmp_path), syn):
        assert head[p]['physics_sha256'] == PRE_P5T_PHYSICS[name]
    assert sum('error' not in v for v in head.values()) >= 3
    for p in new_keys:
        err = base[p].get('error', '')
        assert err.startswith('ConfigError: '), (p, base[p])
        leaves = {k.rsplit('.', 1)[1] for k in uses[Path(p).name]}
        assert any(_re.search(rf"'{k}' was unexpected", err) for k in leaves), (p, err)


# ============================================================ real data (00runs)

P4_EXPORT = '00runs/TASK-20261121-03-P4-fs{j}-export-2026-11-24/exp_{m}'
# card A1.9.14.1 V2: source.h5 sha256 per run and the kernel npz sha256 per mesh (prefixes)
V2_SOURCE = {1: 'e3606651', 2: '76938d4b', 3: '61d02b0d', 4: 'b5e61e79'}
V2_NPZ = {'A': {1: '7331df33', 2: '2c1d2e8c', 3: '202b0d26', 4: '8621293c'},
          'R1': {1: 'df724c4a', 2: 'd77f107d', 3: '48768442', 4: '96bcd978'}}


def _real_roots():
    """This checkout and the main worktree of a linked one (git without any GIT_*
    variable); called inside the fixture only (no probe at import)."""
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    return cands


def _p4_root():
    env = os.environ.get('MSRNOISE_P5T_RECORDS_ROOT')
    roots = [Path(env)] if env else _real_roots()
    for r in roots:
        if all(readable_file(r / P4_EXPORT.format(j=j, m=m) / 'manifest.json')
               for j in RUNS for m in ('A', 'R1')):
            return r
    return None


@pytest.fixture(scope='module')
def p4_root():
    r = _p4_root()
    if r is None:
        pytest.skip('the P4 fixed-source exports (the four TASK-20261121-03 P4 fs export '
                    'record directories) are absent')
    return r


def test_real_p4_kernels_have_four_independent_sources_and_the_same_runs_on_both_meshes(
        p4_root):
    """The four P4 kernels (real records; skips when absent): each manifest's
    source_file sha256 equals its run's source.h5 input and the card's V2 pin;
    the four sources are pairwise different (so the flag-off set is refused
    and the independent one has distinct pins); A and R1 of one run share the
    statepoint and the source (the cross-mesh same-runs rule holds); the npz
    files hash to V2's pins; histories 2e7 each."""
    src, sp = {}, {}
    for m in ('A', 'R1'):
        for j in RUNS:
            d = p4_root / P4_EXPORT.format(j=j, m=m)
            man = json.loads((d / 'manifest.json').read_text())
            s = man['source_file']['sha256']
            assert s == man['run_inputs_sha256']['source.h5'], (j, m)
            assert s.startswith(V2_SOURCE[j]), (j, m)
            assert P1.sha256(d / man['kernel_export']['file']).startswith(V2_NPZ[m][j]), (j, m)
            assert man['histories'] == 20_000_000
            src[(j, m)], sp[(j, m)] = s, man['statepoint_sha256']
    assert len({src[(j, 'A')] for j in RUNS}) == 4
    assert len({sp[(j, 'A')] for j in RUNS}) == 4
    for j in RUNS:
        assert src[(j, 'A')] == src[(j, 'R1')] and sp[(j, 'A')] == sp[(j, 'R1')], j


def test_without_records_the_real_data_test_skips(monkeypatch, tmp_path):
    """The real-record lookup reads an absent root as absent (the real-data
    test skips, never fails, without 00runs)."""
    monkeypatch.setenv('MSRNOISE_P5T_RECORDS_ROOT', str(tmp_path / 'absent'))
    assert _p4_root() is None
