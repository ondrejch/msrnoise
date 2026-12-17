"""TASK-20261124-02 P2 (OCR-20261123-01 S2-15, S3-03): the TFM export checks
and the replica-chunk merge, items E1, E2 and E4 of the card.

* E1 (owner OQ-2): each born type's moment 0 of a born-type moment tally
  (``bt_nu_fission_mom``, ``bt_prompt_nu_fission_mom``,
  ``bt_delayed_nu_fission_mom``) is judged against the plain per-type array
  of the same quantity, per type t, ``max|mom[t, 0] - plain[t]| /
  max|plain[t]| <= 1e-9`` (``BORN_TYPE_SUM_RTOL``). A permutation of the
  born-type axis keeps every sum over born type, so only this check sees it;
  a shape mismatch and a missing plain array fail; ``bt_absorption_mom`` is
  recorded as having no per-type reference; exports without the moment
  arrays are unchanged. Decisions are pinned 10x from the limit on both
  sides (1e-10 accepted, 1e-8 refused), on the small delayed-born types (a
  max of about 1e-4 of type 0's), where an all-type denominator would accept.
* E2 (owner OQ-3 (a), refined 2026-11-24 "Per field"): a libopenmc sha256, a
  printed commit, a cross-section sha256 (and on both the eigenvalue and the
  fixed-source paths the deck sha256) recorded on neither side is a warning
  that clears ``chain_verified`` (each field by itself), never a refusal; a
  field recorded on one side only stays a failure; equal blocks unchanged.
* E4 (owner OQ-5 (a), 2026-11-24 "ctypes fallback"): ``chunk_numerics``
  records ``threadpools``: route ``threadpoolctl`` (the sorted pairs
  ``[internal_api, num_threads]``) when it reports a pool, else route
  ``ctypes`` (the sorted ``[library base name, num_threads, corename]`` of
  every OpenBLAS loaded in the process, here judged against
  ``/proc/self/maps`` and against ``OPENBLAS_NUM_THREADS`` and
  ``OPENBLAS_CORETYPE`` set in a child), None when neither reads a pool; the
  merge refuses chunks whose pools differ (exit 2, nothing written) and
  merges equal ones. ``threadpoolctl`` is not installed: its route is
  exercised with a fake module in ``sys.modules``.

Synthetic exports come from the helpers of ``tests/test_tfm_c_p1.py`` and
``tests/test_tfm_h_p1c.py`` (``add_bt_moments``); no OpenMC, no h5py, no
``00runs/`` data.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, tfm
from msrnoise.tfm import readers, validate
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load('_tfm_h_p1c_helpers_for_ocr01_s23_checks', ROOT / 'tests' / 'test_tfm_h_p1c.py')
P1 = H.P1
N_TYPES = len(P1.W_T)                              # 7: prompt-born + 6 families
LIMIT = 1e-9
FIELDS = {'nu': 'bt_nu_fission_mom', 'prompt': 'bt_prompt_nu_fission_mom',
          'delayed': 'bt_delayed_nu_fission_mom'}
MESH_FIELDS = {'A': list(FIELDS.values()), 'R1': [FIELDS['nu'], FIELDS['prompt']]}


def _prefix(mesh):
    return '' if mesh == 'A' else 'r1_'


def _key(mesh, field, t):
    return f'{mesh}.{field}_M0_vs_{field.removesuffix("_mom")}_type{t}_rel'


def _bt(tmp, name='x'):
    return H._fresh_bt(tmp, name)


def _born(ds):
    return ds.checks.checks['born_type_consistency']


# ============================================================== E1: per-type M0

def test_e1_clean_p3bt_records_every_type_of_every_field_and_mesh(tmp_path):
    """The synthetic p3bt export (moment 0 built from the plain per-type
    arrays) opens clean: one value per mesh, field and born type, each 0.0,
    the limit 1e-9 (the existing BORN_TYPE_SUM_RTOL), and on mesh A (the only
    mesh with bt_absorption_mom) the absorption array recorded as having no
    per-type reference."""
    ds = tfm.open_artifact(_bt(tmp_path).root)
    c = _born(ds)
    assert c['status'] == 'pass', c['detail']
    assert c['limits']['bt_moment_m0_per_type_rel_absmax'] == LIMIT == validate.BORN_TYPE_SUM_RTOL
    keys = sorted(k for k in c['values'] if '_M0_vs_' in k)
    want = sorted(_key(m, f, t) for m, fs in MESH_FIELDS.items() for f in fs
                  for t in range(N_TYPES))
    assert keys == want
    assert all(c['values'][k] == 0.0 for k in keys)
    assert c['values']['A.bt_absorption_mom_per_type_reference'] == \
        'none (no plain per-type absorption array)'
    assert 'R1.bt_absorption_mom_per_type_reference' not in c['values']


def test_e1_exports_without_the_moment_arrays_are_unchanged(tmp_path):
    """A P3 export without the born-type moment tallies records no per-type
    moment-0 value, no limit and no absorption note."""
    src = _bt(tmp_path / 'src')
    plain = H.strip_bt_moments(src, tmp_path / 'plain')
    c = _born(tfm.open_artifact(plain.root))
    assert c['status'] == 'pass', c['detail']
    assert 'bt_moment_m0_per_type_rel_absmax' not in c['limits']
    assert not any('_M0_vs_' in k or 'per_type_reference' in k for k in c['values'])


def _permute(perm, fields):
    def fn(arr):
        for mesh, fs in MESH_FIELDS.items():
            for f in fs:
                if f not in fields:
                    continue
                for s in ('mean', 'std'):
                    k = f'{_prefix(mesh)}{f}_{s}'
                    arr[k] = arr[k][perm].copy()
    return fn


REVERSED = list(range(N_TYPES))[::-1]
SWAP_2_5 = [0, 1, 5, 3, 4, 2, 6]


@pytest.mark.parametrize('which,perm', [
    ('nu', REVERSED), ('prompt', REVERSED), ('delayed', REVERSED),
    ('prompt', SWAP_2_5), ('delayed', SWAP_2_5), ('nu', SWAP_2_5),
])
def test_e1_a_permuted_born_type_axis_is_refused_by_this_check_only(tmp_path, which, perm):
    """Axis 0 (born type) of one moment array permuted: the sums over born
    type are unchanged (every value <= 1e-15, limit 1e-12), so only the
    per-type check refuses; it names every moved type and none other. The
    swap of types 2 and 5 leaves type 0 in place."""
    e = _bt(tmp_path)
    field = FIELDS[which]
    e.rewrite(_permute(perm, {field}))
    ds = tfm.open_artifact(e.root, strict=False)
    c = _born(ds)
    sums = {k: v for k, v in c['values'].items() if '_sum_over_born_type_M' in k}
    assert sums and max(sums.values()) <= 1e-15
    assert c['status'] == 'fail' and ds.checks.refused
    moved = [t for t in range(N_TYPES) if perm[t] != t]
    for mesh, fs in MESH_FIELDS.items():
        for f in fs:
            for t in range(N_TYPES):
                v = c['values'][_key(mesh, f, t)]
                if f == field and t in moved:
                    assert v > 10 * LIMIT, (mesh, f, t, v)
                    assert (f'{mesh}: {f} at moment 0 differs from {f.removesuffix("_mom")} '
                            f'for born type {t} by') in c['detail']
                else:
                    assert v == 0.0, (mesh, f, t, v)
    with pytest.raises(TFMDataError):
        tfm.open_artifact(e.root)


def _move(arr, key, src_t, dst_t, rel):
    """Move delta = rel x max|plain[dst_t]| of moment 0 from born type src_t
    to dst_t at dst_t's abs-max element: every sum over born type is kept."""
    a = arr[key].copy()
    plain = arr[key.replace('_mom_mean', '_mean')]
    idx = np.unravel_index(int(np.argmax(np.abs(plain[dst_t]))), plain[dst_t].shape)
    delta = rel * float(np.abs(plain[dst_t]).max())
    a[(dst_t, 0) + idx] += delta
    a[(src_t, 0) + idx] -= delta
    arr[key] = a


@pytest.mark.parametrize('key,dst_t,rel,refused', [
    ('bt_prompt_nu_fission_mom_mean', 3, 1e-10, False),
    ('bt_prompt_nu_fission_mom_mean', 3, 1e-8, True),
    ('bt_prompt_nu_fission_mom_mean', 6, -1e-8, True),
    ('r1_bt_nu_fission_mom_mean', 1, 1e-10, False),
    ('r1_bt_nu_fission_mom_mean', 1, 1e-8, True),
    ('bt_delayed_nu_fission_mom_mean', 4, 1e-8, True),
    ('bt_delayed_nu_fission_mom_mean', 4, 1e-10, False),
])
def test_e1_per_type_limit_and_denominator(tmp_path, key, dst_t, rel, refused):
    """Moment 0 moved between type 0 and a delayed-born type (sums kept): the
    recorded value of the receiving type is |rel| (within 1e-3 relative), of
    type 0 its share of type 0's max (< 1e-10); 1e-10 accepted, 1e-8 refused.
    An all-type denominator would read the 1e-8 move as below 1e-10; a 1e-12
    limit would refuse the 1e-10 move."""
    e = _bt(tmp_path)
    e.rewrite(lambda arr: _move(arr, key, 0, dst_t, rel))
    ds = tfm.open_artifact(e.root, strict=False)
    c = _born(ds)
    mesh = 'R1' if key.startswith('r1_') else 'A'
    field = key.removeprefix('r1_').removesuffix('_mean')
    v = c['values'][_key(mesh, field, dst_t)]
    assert v == pytest.approx(abs(rel), rel=1e-3)
    assert c['values'][_key(mesh, field, 0)] < 1e-10
    sums = [x for k, x in c['values'].items() if '_sum_over_born_type_M' in k]
    assert max(sums) <= 1e-12
    assert (c['status'] == 'fail') is refused, c['detail']
    assert bool(ds.checks.refused) is refused
    if refused:
        assert f'for born type {dst_t} by' in c['detail']
        with pytest.raises(TFMDataError):
            tfm.open_artifact(e.root)
    else:
        tfm.open_artifact(e.root)


# ----------------------------------------------- E1 on the check itself (no export)

class _Field:
    def __init__(self, name, mesh):
        self.name, self.mesh = name, mesh


class _FakeCtx:
    """Just what _check_bt_moment0_per_type reads: fields (name, mesh) and
    load(name, mesh)."""

    def __init__(self, arrays, mesh='A'):
        self.arrays = arrays
        self.fields = [_Field(n, mesh) for n in arrays]

    def load(self, name, mesh, stat='mean'):
        return self.arrays[name]


def _arrays(rng, n_types=3, shape=(4, 5), scales=(1.0, 1e-4, 1e-3)):
    plain = np.stack([s * rng.uniform(0.5, 1.5, shape) for s in scales[:n_types]])
    mom = np.stack([np.stack([p, 2.0 * p, 5.0 * p]) for p in plain])
    return plain, mom


def _run_check(arrays, present):
    acc = validate._Acc()
    validate._check_bt_moment0_per_type(_FakeCtx(arrays), acc, 'A', present)
    return acc


def test_e1_check_shape_mismatch_and_missing_plain_array_fail():
    """A moment array whose moment 0 differs in shape from its plain array
    fails with the shape named; a moment array without its plain array
    fails; both record no per-type value for that field."""
    rng = np.random.default_rng(11)
    plain, mom = _arrays(rng)
    acc = _run_check({'bt_nu_fission_mom': mom, 'bt_nu_fission': plain[:, :, :4]},
                     ['bt_nu_fission_mom'])
    assert not acc.ok
    assert any('bt_nu_fission_mom at moment 0 has shape (3, 4, 5), bt_nu_fission (3, 4, 4)'
               in n for n in acc.notes), acc.notes
    assert not any('_M0_vs_' in k for k in acc.values)
    acc = _run_check({'bt_prompt_nu_fission_mom': mom}, ['bt_prompt_nu_fission_mom'])
    assert not acc.ok
    assert any('bt_prompt_nu_fission_mom without bt_prompt_nu_fission' in n for n in acc.notes)
    assert acc.limits['bt_moment_m0_per_type_rel_absmax'] == LIMIT


def test_e1_check_per_type_values_against_numpy():
    """Per-type values recomputed here (numpy, abs-max of the same type):
    every type judged, the small types by their own max; a zero plain type
    with a nonzero moment reads inf and fails; 0.1 x the limit passes, 10 x
    fails (only that type is named)."""
    rng = np.random.default_rng(12)
    plain, mom = _arrays(rng)
    mom = mom.copy()
    mom[1, 0, 2, 3] += 0.1 * LIMIT * np.abs(plain[1]).max()
    mom[2, 0, 0, 0] += 10.0 * LIMIT * np.abs(plain[2]).max()
    acc = _run_check({'bt_delayed_nu_fission_mom': mom, 'bt_delayed_nu_fission': plain},
                     ['bt_delayed_nu_fission_mom'])
    for t in range(3):
        want = float(np.abs(mom[t, 0] - plain[t]).max() / np.abs(plain[t]).max())
        got = acc.values[f'A.bt_delayed_nu_fission_mom_M0_vs_bt_delayed_nu_fission_type{t}_rel']
        assert got == pytest.approx(want, rel=1e-12, abs=0.0)
    assert not acc.ok
    assert [n for n in acc.notes if 'for born type' in n] == [
        n for n in acc.notes if 'for born type 2 by' in n]
    plain0 = plain.copy()
    plain0[1] = 0.0
    acc = _run_check({'bt_nu_fission_mom': mom, 'bt_nu_fission': plain0}, ['bt_nu_fission_mom'])
    assert acc.values['A.bt_nu_fission_mom_M0_vs_bt_nu_fission_type1_rel'] == np.inf
    assert not acc.ok


def test_e1_check_absorption_note_only_where_the_array_exists():
    rng = np.random.default_rng(13)
    plain, mom = _arrays(rng)
    base = {'bt_nu_fission_mom': mom, 'bt_nu_fission': plain}
    acc = _run_check(dict(base, bt_absorption_mom=mom), ['bt_nu_fission_mom'])
    assert acc.ok, acc.notes
    assert acc.values['A.bt_absorption_mom_per_type_reference'] == \
        'none (no plain per-type absorption array)'
    acc = _run_check(base, ['bt_nu_fission_mom'])
    assert acc.ok and 'A.bt_absorption_mom_per_type_reference' not in acc.values


# ===================================================== E2: unrecorded provenance

def _pop_both(field):
    """Remove one provenance field from both sides of its comparison."""
    def fn(e):
        if field == 'libopenmc_sha256':
            e.edit_linked('run_info', lambda r: r['openmc_binary'].pop('libopenmc'))
            e.edit(lambda m: m['openmc_run_binary'].pop('libopenmc'))
        elif field == 'commit_hash_printed':
            e.edit_linked('run_info', lambda r: r['openmc_binary'].pop('commit_hash_printed'))
            e.edit(lambda m: m['openmc_run_binary'].pop('commit_hash_printed'))
        elif field == 'cross_sections':
            e.edit_linked('run_info', lambda r: r.pop('cross_sections'))
            e.edit(lambda m: m.pop('cross_sections', None))
        elif field == 'deck':
            e.edit_linked('spec', lambda r: r.pop('deck_sha256'))
            e.edit(lambda m: m.pop('deck_sha256', None))
        else:
            raise AssertionError(field)
    return fn


NOTES = {
    'libopenmc_sha256': 'run_info: libopenmc sha256 recorded by neither the manifest nor the '
                        'run_info (build unknown)',
    'commit_hash_printed': 'run_info: printed OpenMC commit recorded by neither the manifest '
                           'nor the run_info (build unknown)',
    'cross_sections': 'run_info: cross-section sha256 recorded by neither the manifest nor '
                      'the run_info',
    'deck': 'spec: deck sha256 recorded by neither the spec nor the manifest',
}
E2_CASES = ([(p, f) for p in ('p3', 'p2', 'fs', 'tfm_a')
             for f in ('libopenmc_sha256', 'commit_hash_printed', 'cross_sections')]
            + [(p, 'deck') for p in ('p3', 'p2', 'fs')])


def _chain(ds):
    return ds.checks.checks['provenance_chain']


@pytest.mark.parametrize('producer,field', E2_CASES)
def test_e2_a_field_recorded_on_neither_side_warns_and_clears_chain_verified(
        tmp_path, producer, field):
    """Each field alone, on the eigenvalue (p2, p3), TFM-A and fixed-source
    paths: provenance_chain warns, lists the field under 'unrecorded' with its
    note, chain_verified is false in the check and the record subject, and
    nothing is refused (the strict open succeeds)."""
    e = P1.make(tmp_path, producer, name=f'{producer}_{field}')
    _pop_both(field)(e)
    ds = tfm.open_artifact(e.root)                  # strict: no refusal
    pc = _chain(ds)
    assert pc['status'] == 'warn', pc
    assert not ds.checks.refused and 'provenance_chain' in ds.checks.warnings
    assert pc['values']['unrecorded'] == [field]
    assert NOTES[field] in pc['detail']
    assert pc['values']['chain_verified'] is False
    assert ds.checks.subject['chain_verified'] is False


@pytest.mark.parametrize('producer', ['p3', 'fs'])
def test_e2_both_build_halves_unrecorded_are_listed_each(tmp_path, producer):
    """libopenmc sha256 and printed commit both unrecorded on both sides: two
    entries, two notes, still a warning only."""
    e = P1.make(tmp_path, producer)
    _pop_both('libopenmc_sha256')(e)
    _pop_both('commit_hash_printed')(e)
    ds = tfm.open_artifact(e.root)
    pc = _chain(ds)
    assert pc['status'] == 'warn' and not ds.checks.refused
    assert pc['values']['unrecorded'] == ['libopenmc_sha256', 'commit_hash_printed']
    assert NOTES['libopenmc_sha256'] in pc['detail']
    assert NOTES['commit_hash_printed'] in pc['detail']


ONE_SIDE = {
    'lib_run_info': lambda e: e.edit_linked(
        'run_info', lambda r: r['openmc_binary'].pop('libopenmc')),
    'lib_manifest': lambda e: e.edit(lambda m: m['openmc_run_binary'].pop('libopenmc')),
    'commit_run_info': lambda e: e.edit_linked(
        'run_info', lambda r: r['openmc_binary'].pop('commit_hash_printed')),
    'commit_manifest': lambda e: e.edit(
        lambda m: m['openmc_run_binary'].pop('commit_hash_printed')),
    'xs_run_info': lambda e: e.edit_linked('run_info', lambda r: r.pop('cross_sections')),
    'deck_spec': lambda e: e.edit_linked('spec', lambda r: r.pop('deck_sha256')),
}


@pytest.mark.parametrize('producer,case', [('p3', k) for k in ONE_SIDE]
                         + [('fs', k) for k in ONE_SIDE if k not in ('deck_spec', 'xs_run_info')])
def test_e2_a_field_recorded_on_one_side_only_stays_a_failure(tmp_path, producer, case):
    """One side only: provenance_chain fails (refused), nothing listed as
    unrecorded. (The fixed-source manifest records neither the deck nor the
    cross sections, so those run_info and spec fields are not compared there:
    removing them leaves them unrecorded on both sides, the E2 case.)"""
    e = P1.make(tmp_path, producer, name=f'{producer}_{case}')
    ONE_SIDE[case](e)
    ds = tfm.open_artifact(e.root, strict=False)
    pc = _chain(ds)
    assert pc['status'] == 'fail' and ds.checks.refused, pc
    assert 'unrecorded' not in pc['values']
    with pytest.raises(TFMDataError):
        tfm.open_artifact(e.root)


@pytest.mark.parametrize('producer', ['p3', 'p2', 'fs', 'tfm_a'])
def test_e2_equal_recorded_blocks_are_unchanged(tmp_path, producer):
    """Both sides recording every field (equal): pass, chain_verified true,
    no 'unrecorded' list."""
    ds = tfm.open_artifact(P1.make(tmp_path, producer).root)
    pc = _chain(ds)
    assert pc['status'] == 'pass' and pc['detail'] == ''
    assert 'unrecorded' not in pc['values']
    assert pc['values']['chain_verified'] is True and ds.checks.subject['chain_verified'] is True


def test_e2_fixed_source_spec_deck_without_a_manifest_deck_is_not_unrecorded(tmp_path):
    """The fixed-source spec records the deck and its manifest does not (the
    shipped layout): not unrecorded, chain verified."""
    e = P1.make(tmp_path, 'fs')
    assert 'deck_sha256' not in e.m()
    pc = _chain(tfm.open_artifact(e.root))
    assert pc['status'] == 'pass' and 'unrecorded' not in pc['values']


# ======================================================== E4: effective pools

def _fake_threadpoolctl(monkeypatch, info):
    mod = types.ModuleType('threadpoolctl')

    def threadpool_info():
        if isinstance(info, Exception):
            raise info
        return [dict(p) for p in info]
    mod.threadpool_info = threadpool_info
    monkeypatch.setitem(sys.modules, 'threadpoolctl', mod)


def _no_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, 'threadpoolctl', None)     # import raises ImportError


POOLS_12 = [{'user_api': 'openmp', 'internal_api': 'openmp', 'num_threads': 12,
             'prefix': 'libgomp'},
            {'user_api': 'blas', 'internal_api': 'openblas', 'num_threads': 12,
             'prefix': 'libscipy_openblas', 'version': '0.3.30'}]
POOLS_64 = [dict(p, num_threads=64) for p in POOLS_12]


def test_e4_threadpoolctl_route_sorted_pairs(monkeypatch):
    """A threadpoolctl that reports pools: route 'threadpoolctl', the pairs
    [internal_api, num_threads] sorted (openblas before openmp), nothing
    else of the pool kept; chunk_numerics carries it."""
    _fake_threadpoolctl(monkeypatch, POOLS_12)
    want = {'route': 'threadpoolctl', 'pools': [['openblas', 12], ['openmp', 12]]}
    assert run_tfm._effective_threadpools() == want
    assert run_tfm.chunk_numerics()['threadpools'] == want
    _fake_threadpoolctl(monkeypatch, [POOLS_64[1], POOLS_12[0]])
    assert run_tfm._effective_threadpools() == {
        'route': 'threadpoolctl', 'pools': [['openblas', 64], ['openmp', 12]]}


def _maps_openblas():
    p = Path('/proc/self/maps')
    if not p.is_file():
        pytest.skip('no /proc/self/maps')
    names = set()
    for line in p.read_text().splitlines():
        f = line.split()
        if len(f) >= 6 and 'openblas' in f[-1].lower() and '.so' in f[-1]:
            names.add(f[-1].rsplit('/', 1)[-1])
    return names


def _check_ctypes_pools(tp):
    import scipy.linalg  # noqa: F401  (scipy's OpenBLAS loaded, as in a run)
    names = _maps_openblas()
    assert tp['route'] == 'ctypes'
    pools = tp['pools']
    assert pools == sorted(pools, key=lambda p: [str(x) for x in p])
    assert {p[0] for p in pools} == names and len(pools) == len(names) >= 1
    for name, nt, core in pools:
        assert isinstance(nt, int) and nt >= 1
        assert isinstance(core, str) and core
    return pools


@pytest.mark.parametrize('how', ['absent', 'no_pools', 'raises'])
def test_e4_ctypes_route_without_a_usable_threadpoolctl(monkeypatch, how):
    """threadpoolctl absent, reporting no pool, or raising: route 'ctypes',
    one [library, num_threads, corename] per OpenBLAS mapped into the process
    (numpy's and scipy's here), sorted; numpy's own corename is the kernel
    msrnoise.synthesis._blas_kernel reads."""
    import scipy.linalg  # noqa: F401
    if how == 'absent':
        _no_threadpoolctl(monkeypatch)
    else:
        _fake_threadpoolctl(monkeypatch, [] if how == 'no_pools' else RuntimeError('x'))
    pools = _check_ctypes_pools(run_tfm._effective_threadpools())
    from msrnoise import synthesis
    kernel, _why = synthesis._blas_kernel()
    if kernel is not None:
        assert kernel in {p[2] for p in pools}


def test_e4_ctypes_pools_are_sorted_and_none_means_no_pool(monkeypatch):
    """The ctypes route sorts what it reads; when neither route reads a pool
    the record is None, not an empty list."""
    _no_threadpoolctl(monkeypatch)
    monkeypatch.setattr(run_tfm, '_openblas_pools',
                        lambda: [['libz.so', 2, 'Zen'], ['liba.so', 4, 'Haswell']])
    assert run_tfm._effective_threadpools() == {
        'route': 'ctypes', 'pools': [['liba.so', 4, 'Haswell'], ['libz.so', 2, 'Zen']]}
    monkeypatch.setattr(run_tfm, '_openblas_pools', lambda: None)
    assert run_tfm._effective_threadpools() is None
    assert run_tfm.chunk_numerics()['threadpools'] is None
    _fake_threadpoolctl(monkeypatch, [])
    assert run_tfm._effective_threadpools() is None


def test_e4_ctypes_leaves_out_a_library_without_the_symbols(monkeypatch):
    """No OpenBLAS symbol under the searched names: every library is left out,
    so the ctypes reading is None (never an empty list), and so is the
    record without threadpoolctl."""
    import scipy.linalg  # noqa: F401
    _no_threadpoolctl(monkeypatch)
    monkeypatch.setattr(run_tfm, '_OPENBLAS_PREFIXES', ('no_such_prefix_',))
    assert run_tfm._openblas_pools() is None
    assert run_tfm._effective_threadpools() is None


_CHILD = r'''
import json, sys
sys.modules['threadpoolctl'] = None
import numpy, scipy.linalg
from msrnoise.workflows import run_tfm
names = sorted({l.split()[-1].rsplit('/', 1)[-1] for l in open('/proc/self/maps')
                if len(l.split()) >= 6 and 'openblas' in l.split()[-1].lower()
                and '.so' in l.split()[-1]})
print(json.dumps({'tp': run_tfm.chunk_numerics()['threadpools'], 'maps': names}))
'''


def _child(threads, coretype):
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith('OPENBLAS_') or k.endswith('_NUM_THREADS'))}
    env.update(OPENBLAS_NUM_THREADS=str(threads), OPENBLAS_CORETYPE=coretype)
    out = subprocess.run([sys.executable, '-c', _CHILD], env=env, capture_output=True,
                         text=True, timeout=120, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(platform.machine() != 'x86_64',
                    reason='forced OpenBLAS core type needs x86_64 Linux')
def test_e4_ctypes_reads_the_thread_count_and_core_of_every_openblas_in_a_child():
    """In a child with OPENBLAS_NUM_THREADS 3 (then 5) and OPENBLAS_CORETYPE
    Haswell: route 'ctypes', one pool per mapped OpenBLAS, each [name, 3,
    'Haswell'] (then 5); the records differ only in the counts, so two chunks
    run with different effective pools differ in numerics. (The /proc probe
    runs inside the test, never at import: tests/test_path_probe.py P6.)"""
    if not Path('/proc/self/maps').is_file():
        pytest.skip('no /proc/self/maps (forced OpenBLAS core type needs x86_64 Linux)')
    a, b = _child(3, 'Haswell'), _child(5, 'Haswell')
    for rec, n in ((a, 3), (b, 5)):
        tp = rec['tp']
        assert tp['route'] == 'ctypes'
        assert [p[0] for p in tp['pools']] == rec['maps'] and len(rec['maps']) >= 1
        assert all(p[1] == n and p[2].lower() == 'haswell' for p in tp['pools']), tp
    assert a['tp'] != b['tp']
    assert [[p[0], p[2]] for p in a['tp']['pools']] == [[p[0], p[2]] for p in b['tp']['pools']]


V9 = ROOT / 'configs' / 'tfm' / 'v9_fv_manufactured_flow_1g.yaml'
FULL_MERGE = os.environ.get('MSRNOISE_P2_FULL_MERGE') == '1'


def _chunk(tmp, i, n, monkeypatch, pools, tag=''):
    _fake_threadpoolctl(monkeypatch, pools)
    d = tmp / f'c{i}of{n}_{pools[0]["num_threads"]}{tag}'
    assert run_tfm.main([str(V9), '--chunk', f'{i}/{n}', '--output-dir', str(d)]) == 0
    num = json.loads((d / run_tfm.CHUNK_MANIFEST).read_text())['numerics']
    assert num['threadpools'] == {'route': 'threadpoolctl',
                                  'pools': [['openblas', pools[1]['num_threads']],
                                            ['openmp', pools[0]['num_threads']]]}
    return d


def test_e4_merge_refuses_chunks_with_different_pools(tmp_path, monkeypatch):
    """V9 chunk 1 of 2 (no computation, about 1 s) written twice with every
    other numerics field equal: pools at 12 and 64 threads are refused as
    different numerics (TFMDataError; exit 2, no manifest written); two
    chunks at 12 pass the numerics comparison and are refused only later, as
    a repeated index. (A full merge of equal pools is the opt-in test below
    and the L-5 tests of test_tfm_h_p1c.)"""
    a = _chunk(tmp_path, 1, 2, monkeypatch, POOLS_12)
    b = _chunk(tmp_path, 1, 2, monkeypatch, POOLS_64)
    c = _chunk(tmp_path, 1, 2, monkeypatch, POOLS_12, tag='b')
    with pytest.raises(TFMDataError, match='different numerics'):
        run_tfm.load_chunks(config.load_tfm_case(V9), [a, b])
    out = tmp_path / 'm_mixed'
    assert run_tfm.main([str(V9), '--merge', str(a), str(b), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()
    with pytest.raises(TFMDataError, match=r'chunk indices \[1, 1\]'):
        run_tfm.load_chunks(config.load_tfm_case(V9), [a, c])


@pytest.mark.skipif(not FULL_MERGE, reason='opt-in: MSRNOISE_P2_FULL_MERGE=1 (V9 chunk 0 '
                    'takes about 30 s on owl)')
def test_e4_full_merge_of_equal_pools_and_refusal_of_different_ones(tmp_path, monkeypatch):
    """V9 in two chunks: both at 12 threads merge (exit 0, manifest written);
    chunk 1 at 64 threads is refused (exit 2, nothing written)."""
    c0 = _chunk(tmp_path, 0, 2, monkeypatch, POOLS_12)
    c1 = _chunk(tmp_path, 1, 2, monkeypatch, POOLS_12)
    c1x = _chunk(tmp_path, 1, 2, monkeypatch, POOLS_64)
    out = tmp_path / 'm_equal'
    assert run_tfm.main([str(V9), '--merge', str(c0), str(c1), '--output-dir', str(out)]) == 0
    assert (out / 'manifest.json').is_file()
    out = tmp_path / 'm_mixed'
    assert run_tfm.main([str(V9), '--merge', str(c0), str(c1x), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()
