"""TFM-C P7b3: the ``run_tfm`` cross-mesh fixed-source binding
(``reporting.cross_mesh.fixed_source``), fixed-source kernel replica sets
(``fixed_source.replicas``, :func:`msrnoise.tfm.validate.bind_fixed_source_set`,
:class:`msrnoise.tfm.validate.PooledKernel`) and the kernel term in the band
(:func:`msrnoise.tfm.uncertainty.kernel_set_se`).

Card TASK-20261002-02, section P7b3 (C1-C6) with the owner decisions of
2026-10-06 ((2) the cross-mesh binding, (4) the kernel spread in the band)
and owner question Q4 (the pooled kernel is the point kernel; se_ker is the
half-difference of the per-kernel replica means, added in quadrature to
se_rep; the claim band stays on replica means). Every expected value is
derived here, never read from the code under test:

* **Synthetic CE kernels.** The TFM-C P7 continuous-energy fixed-source
  kernel (``('TFM-C P7', 'ce fixed-source kernel', 1)``, ``tools/tfm_c.py
  fixed-source export``) is written here as that exporter writes it (run
  spec ``tfm_c_ce_spec.json`` and ``run_info.json`` sha256-linked, the
  ``run_inputs_sha256`` with ``source.h5`` and ``tallies.xml``, the union
  bank ``source_file``), on mesh A or R1 of the P1 synthetic models, with
  a time histogram whose per-element weights can be tilted (``wiggle``) so
  that kernels of one set differ, and elements without a tally (``drop``).
  Moments are the histogram's bin-midpoint moments, so the P1 containment
  holds by construction.
* **Loader (C1/C2).** Each refusal is a ConfigError (CLI exit 2, nothing
  written): the cross binding's mesh against ``cross_mesh.mesh``; a binned
  cross-mesh policy with no binding on that mesh; two bindings on one mesh;
  a kernel set of one kernel (either place); a repeated sha256 (a member
  against a replica, two members, a cross kernel against a source kernel);
  duplicate ids across replicas, set ids, member ids, cross ids and gate
  records. The cross binding is reporting: it enters the case sha256 (as
  given, never by absolute path) and not physics_sha256; a source kernel set
  enters physics_sha256 as its kernels' sha256 in set order. Loading the P5
  configs and a P5-style synthetic case with this loader and with the
  loader before P7b3 (git archive c57c81b) gives the same resolved config
  and hashes.
* **Pooled kernel.** The histories-weighted mean of the kernels' tally means
  (a plain mean for equal histories) to <= 4 eps, its std sqrt(sum_k w_k^2
  std_k^2), its meta fields the first kernel's; computed here from the raw
  npz arrays.
* **Bind refusals (TFMDataError, exit 2 in run_tfm).** One fixture per
  independence rule, each named by its check: seed, statepoint, histories,
  source.h5, build (also when gate records link the two builds), mesh, time
  edges (the element edges, and the global histogram's edges alone),
  tally layout (tallies.xml), a kernel that fails its own P1 checks, fewer
  than two kernels; the pooled kernel's containment is checked on the
  pooled arrays, to max(1e-12, the kernels' own limits) (a set of two MG
  kernels whose sum A = M0 is off by more than 1e-12 and within their own
  limit binds); the no-kernel share is gated on the pooled support (an
  element tallied by any kernel) and each kernel's own share is recorded,
  never refused.
* **Kernel term (C3).** se_ker = sqrt(sum_k |Kbar_k - mean Kbar|^2 / (n
  (n - 1))) in the complex plane (n = 2: |Kbar_1 - Kbar_2| / 2); the band
  half-width k_stat sqrt(se_rep^2 + se_ker^2) + |pooled - mean| (omega above
  ``pooled_bias_above_rad_s``), se_rep the replica se with the pooled kernel;
  Kbar_k recomputed here as the replica mean of the primary with kernel k
  alone (library calls with that kernel bound alone). Synthetic numbers
  first, then from a run's npz to <= 1e-14.
* **run_tfm (C5).** A mesh-A primary with a 3-kernel CE set and an R1 cross
  mesh with a 2-kernel CE set: the cross binding reaches only the cross-mesh
  operator (every other array bitwise equal to the run without it; the
  cross-mesh K equal to the library cross mesh with the pooled R1 set); the
  V6 gates use the pooled kernel (the per-kernel rows are reported only);
  the backward-error gate covers the per-kernel solves; the claim band
  compares replica means of the pooled kernel. A cross binding given in
  ``reporting.cross_mesh.fixed_source`` equals the P5 form
  ``source.fixed_source.mesh = <cross mesh>`` bitwise. The no-kernel share
  gate is the maximum over both bindings: with ``no_kernel_share_max``
  below the bind's fixed 1e-3, a share between the two fails the gate
  (exit 1) whether the cross binding, the source binding or a cross
  binding alone carries it.
* **Backward compatibility (C4/C5).** The single-binding P5 synthetic cases
  (A primary; R1 primary with the binding on A; one CE kernel) and V5, run
  by this tree and by the tree before P7b3 (git archive c57c81b): every npz
  array bitwise equal except ``source_sha256``, the manifests equal except
  the run record. That comparison needs c57c81b in the repository, so CI's
  depth-1 checkout skips it; there the CI variant runs instead: the same
  cases write the layout of c57c81b's output (npz keys, dtypes and shapes,
  manifest key paths; pinned digests that the git-backed test re-derives
  from c57c81b), and the P5 module recomputes the P5 path's values.
* **Real data** (skipped when 00runs is absent): the P7 mesh-A CE kernels
  of seeds 701 and 702 bind as a set to the P3 reprov replicas (pooled
  share and per-kernel shares recomputed here); the R1 kernels are refused
  (their own P1 bounds); the runs of record p7b3-r1/{A,R1} equal p5-r6/A and
  p5-r5/R1 array for array. With the real-data roots set to None (CI), every
  real-data test and its fixture skip before building a path; that is
  tested where the data are present too.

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
from msrnoise.tfm import readers
from msrnoise.tfm import validate
from msrnoise.tfm import verification as vf
from msrnoise.tfm.layout import TFMDataError
from msrnoise.tfm.uncertainty import EXCLUDED_TERMS, KERNEL_TERM, kernel_set_se
from msrnoise.workflows import run_tfm

from p8a_refine import (REFINE_KEYS, gate_verdicts, refine_records, run_tfm_argv,
                        strip_refine, u2_arrays)
from path_probe import readable

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
PYPATH = str(PKG.parent)
EPS = float(np.finfo(float).eps)
PRE_P7B3 = 'c57c81b'                   # tfm-c before P7b3 (master 8da6402 merged in)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# the P5 synthetic-exports helpers (module object only: no test names imported)
P5 = _load('_tfm_c_p5_helpers_for_p7b3', ROOT / 'tests' / 'test_tfm_c_p5.py')
P1, _TOOL = P5._helpers()
_DEL = P5._DEL
_set = P5._set
write_case = P5.write_case


# ================================================== synthetic CE fixed-source kernels

CE_KEY = ('TFM-C P7', 'ce fixed-source kernel', 1)
CE_NPZ = 'tfm_c_ce_fixed_source_kernel.npz'
CE_SPEC = 'tfm_c_ce_spec.json'
CE_RUN_TOOL = 'tfm_c fixed-source run'
# literal copies of the tools/tfm_c.py (P7) strings
CE_NORM = ('per source particle of the fixed-source run (t = 0 sites: the union of the final '
           'source banks of the source eigenvalue exports, each site with its banked weight, '
           'sampled uniformly by the file source): M[d, b] = s_b G[d, b] as in eigenvalue '
           'mode, s the union-bank birth distribution')
CE_ENERGY = 'continuous-energy'
SOURCE_H5 = hashlib.sha256(b'synthetic union bank source.h5').hexdigest()
CE_INPUTS = dict(P1.INPUTS, **{'source.h5': SOURCE_H5})
EDGES_A2 = np.array([0.0, 2e-6, 1e-5, 1e-4, 1e-3, 1e-2])         # another first edge
EDGES_B2 = np.array([0.0, 2e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])   # another global edge


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class CEKernel:
    """A written synthetic CE kernel: export directory, run directory and the
    arrays written (producer keys)."""

    def __init__(self, root, run, arrays):
        self.root = Path(root)
        self.run = Path(run)
        self.arrays = arrays
        self.manifest = self.root / 'manifest.json'
        self.npz = self.root / CE_NPZ

    def m(self):
        return P1.read_json(self.manifest)

    @property
    def manifest_sha(self):
        return P1.sha256(self.manifest)

    def edit(self, fn):
        m = self.m()
        fn(m)
        P1.write_json(self.manifest, m)

    def edit_run(self, fn, what='run_info'):
        """Edit run_info.json or the run spec and re-link it (content checks
        then fire, not the sha)."""
        m = self.m()
        path = Path(m['run_info']['path']) if what == 'run_info' else \
            Path(m['spec']['path'])
        rec = P1.read_json(path)
        fn(rec)
        sha = P1.write_json(path, rec)
        if what == 'run_info':
            m['run_info']['sha256'] = sha
        else:
            m['spec']['sha256'] = m['spec_sha256'] = sha
        P1.write_json(self.manifest, m)


def ce_model(key):
    return P1.Model(key, P1.MESHES[key], v=P1.FS_V if key == 'A' else None)


def ce_arrays(key, *, edges_a=P1.EDGES_A, edges_b=P1.EDGES_B, drop=(), wiggle=0.0, phase=0.0):
    """Producer-key arrays of a CE kernel on mesh ``key``: M0 the model's
    production (zero on ``drop``), the P1 kernel time weights tilted by (1 +
    wiggle cos(1.7 j + 0.9 d + 0.4 b + phase)) per element, A = M0 x the
    normalized weights, the moments the histogram's bin-midpoint moments, the
    global histogram as P1 on the global edges ``edges_b`` (its moments the
    bin-midpoint moments of those edges)."""
    M = ce_model(key)
    d_ = np.arange(M.n)
    j_ = np.arange(len(edges_a) - 1)
    m0 = P1.evaluate(M.nu, d_, d_)
    for d, b in drop:
        m0[d, b] = 0.0
    dd, bb, jj = P1.grid(d_, d_, j_)
    w = P1.evaluate(P1.fs_weights, d_, d_, j_) * (1.0 + wiggle * np.cos(1.7 * jj + 0.9 * dd
                                                                        + 0.4 * bb + phase))
    w = w / w.sum(axis=2, keepdims=True)
    kern = m0[:, :, None] * w
    mid = 0.5 * (edges_a[:-1] + edges_a[1:])
    mom = np.stack([m0, (kern * mid).sum(axis=2), (kern * mid ** 2).sum(axis=2)])
    eb = np.array(edges_b, dtype=float)
    jb = np.arange(len(eb) - 1)
    hist = m0.sum() * (1.0 + jb) / (1.0 + jb).sum()
    midb = 0.5 * (eb[:-1] + eb[1:])
    tbm = np.stack([hist * midb ** m for m in range(3)])
    gm = tbm.sum(axis=1)
    return {'A_mean': kern, 'A_std': P1.std_of(kern), 'edges_A_s': np.array(edges_a, dtype=float),
            'M_mean': mom, 'M_std': P1.std_of(mom),
            'hist_B_mean': hist, 'hist_B_std': P1.std_of(hist), 'edges_B_s': eb.copy(),
            'global_moments_mean': gm, 'global_moments_std': P1.std_of(gm),
            'time_bin_moments_B_mean': tbm, 'time_bin_moments_B_std': P1.std_of(tbm),
            'mesh_dims': np.array(M.dims, dtype=np.int64),
            'mesh_lower_left': np.array(M.ll, dtype=float),
            'mesh_upper_right': np.array(M.ur, dtype=float)}


def make_ce(tmp, *, key='A', name=None, seed=701, build=P1.BUILD_2, deck=P1.DECK, xs=P1.XS,
            inputs=None, source_sha=None, n_particles=2000, n_batches=20, statepoint=None,
            edges_a=P1.EDGES_A, edges_b=P1.EDGES_B, drop=(), wiggle=0.0, phase=0.0,
            mesh_spec=None) -> CEKernel:
    """Synthetic TFM-C P7 CE fixed-source kernel on mesh ``key`` (A or R1),
    as tools/tfm_c.py fixed-source export writes it. inputs: the run inputs
    sha256 (default CE_INPUTS, with source.h5 = source_sha when given);
    mesh_spec: another mesh descriptor (dims, ll, ur) for the manifest, spec
    and npz."""
    base = Path(tmp) / (name or f'ce_{key}_seed{seed}')
    run, out = base / 'run', base / f'export_{key}'
    run.mkdir(parents=True)
    out.mkdir(parents=True)
    arrays = ce_arrays(key, edges_a=edges_a, edges_b=edges_b, drop=drop, wiggle=wiggle,
                       phase=phase)
    M = ce_model(key)
    rec = P1.mesh_record(M)
    if mesh_spec is not None:
        rec.update(dims=list(mesh_spec['dims']), lower_left=list(mesh_spec['ll']),
                   upper_right=list(mesh_spec['ur']))
        arrays['mesh_lower_left'] = np.array(mesh_spec['ll'], dtype=float)
        arrays['mesh_upper_right'] = np.array(mesh_spec['ur'], dtype=float)
    np.savez(out / CE_NPZ, **arrays)
    inputs = dict(CE_INPUTS if inputs is None else inputs)
    if source_sha is not None:
        inputs['source.h5'] = source_sha
    sp = statepoint or _sha(f'ce-fs-{key}-statepoint-seed{seed}')
    ri = {'tool': CE_RUN_TOOL, 'returncode': 0, 'statepoints_sha256': {'statepoint.20.h5': sp},
          'openmc_binary': P1.binary_record(build), 'cross_sections': {'sha256': xs},
          'inputs_sha256': dict(inputs), 'openmc_clone_at_run': {'head': 'f' * 40},
          'run_dir': str(run), 'histories_total': n_particles * n_batches}
    ri_sha = P1.write_json(run / 'run_info.json', ri)
    src_file = {'path': str(run / 'source.h5'), 'sha256': inputs.get('source.h5'),
                'statepoint_sha256': [P1.statepoint_sha('p3', s) for s in range(1, 5)],
                'time': 'all 0.0'}
    spec_sha = P1.write_json(run / CE_SPEC, {'kind': 'fixed source', 'phase': CE_KEY[0],
                                              'deck_sha256': deck, 'meshes': {key: rec},
                                              'source_file': src_file})
    man = {
        'artifact_schema_version': 1, 'phase': CE_KEY[0], 'kind': CE_KEY[1], 'mesh_key': key,
        'meshes': {key: rec}, 'mesh_bin_order': P1.FLAT, 'energy_mode': CE_ENERGY,
        'normalization_basis': CE_NORM, 'convention': P1.FS_CONVENTION,
        'kernel_export': {'file': CE_NPZ, 'flat_mesh_index': P1.FLAT, 'layout': P1.FS_LAYOUT,
                          'round_trip': {'npz_max_abs_diff': 0.0},
                          'mapping_check': {'A_mean': 0.0, 'M_mean': 0.0},
                          'sha256': P1.sha256(out / CE_NPZ)},
        'openmc_run_binary': P1.binary_record(build),
        'reader_cross_check_max_abs_diff': {'fs_mom_elem': 0.0, 'fs_time_elem': 0.0},
        'run_info': {'path': str(run / 'run_info.json'), 'sha256': ri_sha},
        'run_inputs_sha256': dict(inputs),
        'spec_sha256': spec_sha, 'spec': {'path': str(run / CE_SPEC), 'sha256': spec_sha},
        'statepoint_sha256': sp,
        'statepoint_metadata': {'n_particles': n_particles, 'n_batches': n_batches,
                                'n_realizations': n_batches, 'seed': seed,
                                'run_mode': 'fixed source', 'energy_mode': CE_ENERGY},
        'cross_sections': {'sha256': xs}, 'deck_sha256': deck, 'source_file': src_file,
        'histories': n_particles * n_batches}
    P1.write_json(out / 'manifest.json', man)
    return CEKernel(out, run, arrays)


def _open(k, strict=True):
    return tfm.open_artifact(k.root, pin=P1.sha256(k.npz), strict=strict)


def _rewrite_ce(k: CEKernel, fn):
    """Mutate a CE kernel's npz arrays and re-pin kernel_export.sha256 (only
    the content checks then fire)."""
    arr = P1.load_npz(k.npz)
    fn(arr)
    np.savez(k.npz, **arr)
    k.arrays = arr
    k.edit(lambda m: m['kernel_export'].__setitem__('sha256', P1.sha256(k.npz)))


def test_synthetic_ce_kernel_opens_clean_on_both_meshes(tmp_path):
    """The synthetic CE kernel (the P7 producer triple) opens on A and R1
    with no refusal or warning and a verified chain; its canonical fields
    read the producer arrays unprefixed on the manifest's mesh key; the
    histories are particles x batches."""
    for key in ('A', 'R1'):
        k = make_ce(tmp_path, key=key, name=f'k{key}')
        ds = _open(k)
        assert ds.key == CE_KEY and ds.producer is readers.TFM_C_CE_FIXED_SOURCE
        assert not ds.checks.refused and not ds.checks.warnings
        assert ds.provenance['chain_verified'] is True
        assert list(ds.meshes) == [key]
        assert np.array_equal(ds.load('nu_fission_time', key), k.arrays['A_mean'])
        assert np.array_equal(ds.load('nu_fission_mom', key), k.arrays['M_mean'])
        assert validate._kernel_histories(ds) == 2000 * 20


# ================================================================ loader (C1, C2)

def _ks(kid, n=2, sha0=7, mesh=None, prefix='k'):
    """A kernel-set block {id, replicas: n pinned kernels} with dummy pins."""
    out = {'id': kid, 'replicas': [{'id': f'{prefix}{i + 1}', 'path': f'kernels/{prefix}{i + 1}',
                                    'sha256': f'{sha0 + i:x}' * 64} for i in range(n)]}
    if mesh is not None:
        out['mesh'] = mesh
    return out


def p7_dict(tmp, *, source_set=True, cross=True, cross_set=True):
    """The P5 loader case (dummy pins; the loader opens no export) with a
    source-mesh kernel set ksA = {k1, k2} (sha256 7..., 8...) and a
    cross-mesh binding on R1: the set ksR1 = {x1, x2} (c..., d...; p5_dict
    pins the replicas 1-3, the gate records a and b) or one kernel xk
    (c...)."""
    d = P5.p5_dict(tmp)
    if source_set:
        d['source']['fixed_source'] = _ks('ksA')
    if cross:
        d['reporting']['cross_mesh']['fixed_source'] = (
            _ks('ksR1', sha0=12, prefix='x') if cross_set else
            {'id': 'xk', 'path': 'kernels/xk', 'sha256': 'c' * 64})
    return d


def _load_case(tmp_path, d, name='case.yaml'):
    return config.load_tfm_case(write_case(tmp_path / name, d))


def _walk_keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk_keys(v)


def test_kernel_set_and_cross_binding_resolve(tmp_path):
    """A source kernel set and a cross-mesh kernel set resolve: kernels'
    paths relative to the case file, sha256 lower case, the binding's mesh
    written in (source: source.mesh; cross: cross_mesh.mesh); the default
    policies are binned on both meshes; the resolved config keeps the paths
    as given (no resolved_path anywhere)."""
    d = p7_dict(tmp_path)
    d['source']['fixed_source']['replicas'][0]['sha256'] = '7' * 63 + 'A'
    for path in (('operator', 'kernel_policy'),):
        _set(d, path, _DEL)
    case = _load_case(tmp_path, d)
    fs = case['source']['fixed_source']
    assert fs['id'] == 'ksA' and fs['mesh'] == 'A'
    assert [k['id'] for k in fs['replicas']] == ['k1', 'k2']
    assert fs['replicas'][0]['sha256'] == '7' * 63 + 'a'
    assert fs['replicas'][1]['resolved_path'] == str((tmp_path / 'kernels' / 'k2').resolve())
    assert case['operator']['kernel_policy'] == 'binned_moment>two_moment'
    cm = case['reporting']['cross_mesh']
    assert cm['fixed_source']['mesh'] == 'R1' and cm['fixed_source']['id'] == 'ksR1'
    assert [k['sha256'] for k in cm['fixed_source']['replicas']] == ['c' * 64, 'd' * 64]
    assert cm['fixed_source']['replicas'][0]['resolved_path'] == \
        str((tmp_path / 'kernels' / 'x1').resolve())
    assert cm['operator']['kernel_policy'] == 'binned_moment>two_moment'
    rc = case['resolved_config']
    assert 'resolved_path' not in set(_walk_keys(rc))
    assert rc['reporting']['cross_mesh']['fixed_source']['replicas'][1] == {
        'id': 'x2', 'path': 'kernels/x2', 'sha256': 'd' * 64}
    assert rc['source']['fixed_source']['replicas'][0]['path'] == 'kernels/k1'
    # a single cross kernel resolves the same way, and its default policy is binned
    c2 = _load_case(tmp_path, p7_dict(tmp_path, cross_set=False), 'single.yaml')
    x = c2['reporting']['cross_mesh']['fixed_source']
    assert x['mesh'] == 'R1' and x['sha256'] == 'c' * 64 and 'replicas' not in x
    assert c2['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    # an explicit binned cross policy is accepted with the cross binding alone
    d3 = p7_dict(tmp_path, source_set=False)
    d3['source']['fixed_source']['mesh'] = 'A'
    d3['reporting']['cross_mesh']['operator'] = {'kernel_policy': 'binned_moment>two_moment'}
    c3 = _load_case(tmp_path, d3, 'explicit.yaml')
    assert c3['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    # a cross mesh without a binding defaults to two_moment (P5)
    d4 = p7_dict(tmp_path, cross=False)
    c4 = _load_case(tmp_path, d4, 'nocross.yaml')
    assert c4['reporting']['cross_mesh']['operator']['kernel_policy'] == 'two_moment'
    assert 'fixed_source' not in c4['reporting']['cross_mesh']


def _hashes(tmp_path, d, name):
    c = _load_case(tmp_path, d, name)
    return c['physics_sha256'], c['sha256']


def test_hashes_cross_binding_is_reporting_and_a_set_is_its_kernels_in_order(tmp_path):
    """The cross binding enters the case sha256 and not physics_sha256 (any
    change of it, or removing it, keeps physics); an explicit cross mesh
    equal to the default hashes as the default; a source kernel set is
    hashed as its kernels' sha256 in set order with its mesh: a member pin
    or the order changes physics, ids, paths and the set id do not, and a
    set differs from either kernel alone; the case sha256 does not depend on
    where the case file lives (paths as given)."""
    base = p7_dict(tmp_path)
    ph0, sh0 = _hashes(tmp_path, base, 'base.yaml')
    seen = {sh0}
    for name, path, value in (
            ('no_cross', ('reporting', 'cross_mesh', 'fixed_source'), _DEL),
            ('cross_single', ('reporting', 'cross_mesh', 'fixed_source'),
             {'id': 'xk', 'path': 'kernels/xk', 'sha256': 'c' * 64}),
            ('cross_pin', ('reporting', 'cross_mesh', 'fixed_source', 'replicas', 1, 'sha256'),
             'e' * 64),
            ('cross_path', ('reporting', 'cross_mesh', 'fixed_source', 'replicas', 0, 'path'),
             'elsewhere/x1')):
        d = copy.deepcopy(base)
        _set(d, path, value)
        ph, sh = _hashes(tmp_path, d, f'{name}.yaml')
        assert ph == ph0, name
        assert sh not in seen, name
        seen.add(sh)
    d = copy.deepcopy(base)
    d['reporting']['cross_mesh']['fixed_source']['mesh'] = 'R1'          # = the default
    assert _hashes(tmp_path, d, 'explicit.yaml') == (ph0, sh0)
    # the source set: kernels' sha256 in set order, with the mesh
    for name, edit, same in (
            ('ids', lambda x: x['source']['fixed_source']['replicas'][0].update(id='kk1'), True),
            ('set_id', lambda x: x['source']['fixed_source'].update(id='other'), True),
            ('paths', lambda x: x['source']['fixed_source']['replicas'][1].update(
                path='other/k2'), True),
            ('upper', lambda x: x['source']['fixed_source']['replicas'][1].update(
                sha256='8' * 64), True),
            ('mesh_explicit', lambda x: x['source']['fixed_source'].update(mesh='A'), True),
            ('pin', lambda x: x['source']['fixed_source']['replicas'][1].update(
                sha256='e' * 64), False),
            ('order', lambda x: x['source']['fixed_source']['replicas'].reverse(), False)):
        d = copy.deepcopy(base)
        edit(d)
        assert (_hashes(tmp_path, d, f's_{name}.yaml')[0] == ph0) is same, name
    singles = set()
    for i in (0, 1):
        d = copy.deepcopy(base)
        d['source']['fixed_source'] = dict(base['source']['fixed_source']['replicas'][i])
        singles.add(_hashes(tmp_path, d, f'single{i}.yaml')[0])
    assert ph0 not in singles and len(singles) == 2
    # location independence: the same file content in another directory
    other = tmp_path / 'deeper' / 'dir'
    other.mkdir(parents=True)
    assert _hashes(other, base, 'base.yaml') == (ph0, sh0)


_SRC_FS = ('source', 'fixed_source')
_CX = ('reporting', 'cross_mesh')
_CXFS = _CX + ('fixed_source',)


def _two_on_r1(d):
    d['source']['fixed_source'] = {'id': 'fs', 'path': 'fs', 'sha256': 'f' * 64, 'mesh': 'R1'}
    del d['verification']['identity']['kernel_check']


def _binned_cross_no_binding(d):
    del d['reporting']['cross_mesh']['fixed_source']
    d['reporting']['cross_mesh']['operator'] = {'kernel_policy': 'binned_moment>two_moment'}


LOADER_REFUSALS = [
    ('cross_mesh_mismatch', lambda d: _set(d, _CXFS + ('mesh',), 'A'),
     'differs from cross_mesh.mesh'),
    ('cross_mesh_mismatch_single', lambda d: _set(d, _CXFS, {'id': 'xk', 'path': 'kernels/xk',
                                                            'sha256': 'c' * 64, 'mesh': 'A'}),
     'differs from cross_mesh.mesh'),
    ('binned_cross_without_binding', _binned_cross_no_binding,
     'binned kernel policy needs the fixed-source binding'),
    ('binned_cross_shift_without_binding',
     lambda d: (_binned_cross_no_binding(d),
                _set(d, _CX + ('operator',), {'kernel_policy': 'binned_shift>two_moment'})),
     'binned kernel policy needs the fixed-source binding'),
    ('two_bindings_on_the_cross_mesh', _two_on_r1, 'two fixed-source bindings on mesh'),
    ('source_set_of_one', lambda d: d['source']['fixed_source']['replicas'].pop(),
     'at least 2 kernels'),
    ('cross_set_of_one', lambda d: d['reporting']['cross_mesh']['fixed_source'][
        'replicas'].pop(), 'at least 2 kernels'),
    ('member_sha_is_a_replica', lambda d: _set(d, _SRC_FS + ('replicas', 0, 'sha256'), '1' * 64),
     'pin the same sha256'),
    ('two_members_one_sha', lambda d: _set(d, _SRC_FS + ('replicas', 1, 'sha256'), '7' * 64),
     'pin the same sha256'),
    ('two_members_one_sha_letter_case',
     lambda d: _set(d, _SRC_FS + ('replicas', 1, 'sha256'), '7' * 64),
     'pin the same sha256'),
    ('cross_kernel_is_a_source_kernel',
     lambda d: _set(d, _CXFS + ('replicas', 0, 'sha256'), '8' * 64), 'pin the same sha256'),
    ('cross_kernel_is_a_gate_record',
     lambda d: _set(d, _CXFS + ('replicas', 1, 'sha256'), 'B' * 64), 'pin the same sha256'),
    ('cross_single_is_a_replica',
     lambda d: _set(d, _CXFS, {'id': 'xk', 'path': 'kernels/xk', 'sha256': '2' * 64}),
     'pin the same sha256'),
    ('set_id_is_a_replica_id', lambda d: _set(d, _SRC_FS + ('id',), 'r1'), 'duplicate input id'),
    ('member_id_is_a_gate_id', lambda d: _set(d, _SRC_FS + ('replicas', 0, 'id'), 'g2'),
     'duplicate input id'),
    ('member_id_is_its_set_id', lambda d: _set(d, _SRC_FS + ('replicas', 1, 'id'), 'ksA'),
     'duplicate input id'),
    ('two_members_one_id', lambda d: _set(d, _SRC_FS + ('replicas', 1, 'id'), 'k1'),
     'duplicate input id'),
    ('cross_member_id_is_a_source_member_id',
     lambda d: _set(d, _CXFS + ('replicas', 0, 'id'), 'k2'), 'duplicate input id'),
    ('cross_set_id_is_the_source_set_id', lambda d: _set(d, _CXFS + ('id',), 'ksA'),
     'duplicate input id'),
    ('cross_member_id_is_a_replica_id', lambda d: _set(d, _CXFS + ('replicas', 1, 'id'), 'r3'),
     'duplicate input id'),
    ('cross_single_id_is_a_gate_id',
     lambda d: _set(d, _CXFS, {'id': 'g3', 'path': 'kernels/xk', 'sha256': 'c' * 64}),
     'duplicate input id'),
    ('empty_set', lambda d: _set(d, _SRC_FS + ('replicas',), []), None),
    ('set_without_kernels_key', lambda d: _set(d, _SRC_FS, {'id': 'ksA', 'mesh': 'A'}), None),
]


@pytest.mark.parametrize('cid,edit,match', LOADER_REFUSALS, ids=[c[0] for c in LOADER_REFUSALS])
def test_loader_refusals_are_config_errors(tmp_path, cid, edit, match):
    """Each C1/C2 loader rule refuses its fixture with a ConfigError naming
    it (schema errors for an empty set or a set without kernels); the
    unedited case loads."""
    _load_case(tmp_path, p7_dict(tmp_path), 'ok.yaml')
    d = p7_dict(tmp_path)
    if cid == 'two_members_one_sha_letter_case':
        d['source']['fixed_source']['replicas'][0]['sha256'] = 'E' * 64
        d['source']['fixed_source']['replicas'][1]['sha256'] = 'e' * 64
    else:
        edit(d)
    with pytest.raises(ConfigError, match=match):
        _load_case(tmp_path, d)


def test_loader_refusal_exits_2_and_writes_nothing(tmp_path, capsys):
    """run_tfm on a refused case (cross binding off its mesh): exit 2 before
    any output (the output directory is not created)."""
    d = p7_dict(tmp_path)
    d['reporting']['cross_mesh']['fixed_source']['mesh'] = 'A'
    case = write_case(tmp_path / 'bad.yaml', d)
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    assert not out.exists()
    assert 'differs from cross_mesh.mesh' in capsys.readouterr().err


def _git_env():
    """os.environ without any GIT_* key, for every git process and every
    child process started here (the run_tfm children run git in
    run_tfm.repo_state): an inherited GIT_DIR or GIT_WORK_TREE must not
    make a git-backed test read, or record the provenance of, another
    repository (TASK-20261007-03 item 1, P2)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _old_tree(tmp_path, rev):
    """src of commit ``rev`` (git archive) under tmp_path."""
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', rev, 'src'],
                         capture_output=True, timeout=120, check=True, env=_git_env()).stdout
    old = tmp_path / f'tree_{rev}'
    old.mkdir()
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(old, filter='data')
    return old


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


def _load_with(src_root, paths, cwd):
    env = dict(_git_env(), PYTHONPATH=str(src_root))
    p = subprocess.run([sys.executable, '-c', _LOAD_CHILD, *map(str, paths)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


# the P5 cases as P5 and P7b3 ran them: configs/tfm/triga_p3_{A,R1}.yaml at P5_ERA
# (the commit before TFM-C P7c2, unchanged since 502693c), case sha256 and
# physics_sha256 of that config (the loader digests of the P5 runs of record)
P5_ERA = '7d3d6f3'
P5_ERA_DIGESTS = {
    'A': ('e0b6f032fc302deae47381a171d70fcd2983125a4e41fc5cbd47f07c14191cf3',
          '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'R1': ('cdbea285d73395d8a1e335520e52c0591670b8786f982e90decd7ae7d8ba0f60',
           'fc1a3233c88260970d1b6375312ecc526b1656f6e092ad7d7396adcfba115d2a')}


# the TRIGA configs before TFM-C P8b (c76c05d: the configs of the P7c2 runs of record)
P8B = _load('_tfm_p8b_configs_for_p7b3', ROOT / 'tests' / 'tfm_p8b_configs.py')


def _p5_era_config(tmp_path, case):
    """configs/tfm/triga_p3_<case>.yaml at P5_ERA (git show, no GIT_*
    variable), written under tmp_path/p5era/configs/tfm (the case hashes are
    path-independent), or None without that commit."""
    if not P5._git_has(P5_ERA):
        return None
    p = subprocess.run(['git', '-C', str(ROOT), 'show',
                        f'{P5_ERA}:configs/tfm/triga_p3_{case}.yaml'],
                       capture_output=True, timeout=60, env=_git_env())
    if p.returncode != 0:
        return None
    dest = tmp_path / 'p5era' / 'configs' / 'tfm' / f'triga_p3_{case}.yaml'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(p.stdout)
    return dest


_LOAD_OR_REFUSE_CHILD = r'''
import json, sys
from msrnoise import config
out = {}
for p in sys.argv[1:]:
    try:
        c = config.load_tfm_case(p)
        out[p] = {'sha256': c['sha256'], 'physics_sha256': c['physics_sha256']}
    except config.ConfigError as exc:
        out[p] = {'refused': str(exc)}
print(json.dumps(out, sort_keys=True))
'''


@pytest.mark.skipif(not (P5._git_has(PRE_P7B3) and P5._git_has(P5_ERA)),
                    reason=f'commits {PRE_P7B3} and {P5_ERA} not in this repository '
                           '(shallow CI checkout)')
def test_loader_hashes_of_p5_cases_equal_the_pre_p7b3_loader(tmp_path):
    """The P5 cases (configs/tfm/triga_p3_{A,R1}.yaml as P5 ran them, read
    from P5_ERA; the V5 case) and the P5 synthetic loader case (single
    binding; with the binding on the cross mesh) load with this loader
    exactly as with the loader before P7b3 (git archive c57c81b): resolved
    config, case sha256 and physics_sha256, the P5 digests. Since P7c2 the
    A case (register pin only; read at c76c05d, the runs of record's config,
    since P8b adds reporting.wp5) still loads alike under both, and the
    committed R1 case of record (a kernel set, a cross-mesh binding) is
    refused by c57c81b's schema and loads with this loader; so is the
    committed A case since P8b (reporting.wp5), with the P5 physics_sha256."""
    old = _old_tree(tmp_path, PRE_P7B3)
    d = P5.p5_dict(tmp_path)
    e = P5.p5_dict(tmp_path)                    # the R1 layout: binding on the cross mesh
    e['source']['mesh'], e['source']['fixed_source']['mesh'] = 'R1', 'A'
    e['reporting']['cross_mesh']['mesh'] = 'A'
    del e['operator']['kernel_policy']
    del e['verification']['identity']['kernel_check']
    era = {c: _p5_era_config(tmp_path, c) for c in ('A', 'R1')}
    a_record = P8B.write_pre_p8b(ROOT, tmp_path, 'A', P8B.RUNS_OF_RECORD)    # c76c05d
    paths = [era['A'], era['R1'], a_record,
             ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml',
             write_case(tmp_path / 'p5.yaml', d), write_case(tmp_path / 'p5_r1.yaml', e)]
    want = _load_with(old / 'src', paths, ROOT)
    got = _load_with(PYPATH, paths, ROOT)
    assert got == want
    for p in paths:                            # and in process (this tree)
        c = config.load_tfm_case(p)
        assert (c['sha256'], c['physics_sha256']) == (want[str(p)]['sha256'],
                                                      want[str(p)]['physics_sha256'])
    for c in ('A', 'R1'):                      # the P5 runs' digests
        assert (want[str(era[c])]['sha256'], want[str(era[c])]['physics_sha256']) == \
            P5_ERA_DIGESTS[c]
    head_a = config.load_tfm_case(paths[2])
    assert head_a['physics_sha256'] == P5_ERA_DIGESTS['A'][1] != head_a['sha256']
    r1 = ROOT / 'configs' / 'tfm' / 'triga_p3_R1.yaml'
    a8 = ROOT / 'configs' / 'tfm' / 'triga_p3_A.yaml'
    env = dict(_git_env(), PYTHONPATH=str(old / 'src'))
    p = subprocess.run([sys.executable, '-c', _LOAD_OR_REFUSE_CHILD, str(r1), str(a8)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    refused = json.loads(p.stdout)
    assert refused[str(r1)]['refused'].startswith('tfm_case validation failed: ')
    assert refused[str(a8)]['refused'] == ("tfm_case validation failed: $.reporting: Additional "
                                           "properties are not allowed ('wp5' was unexpected)")
    assert config.load_tfm_case(r1)['source']['fixed_source']['id'] == 'p7c_ce_R1'
    assert config.load_tfm_case(a8)['physics_sha256'] == P5_ERA_DIGESTS['A'][1]


# ======================================================== kernel term (unit, C3)

def test_kernel_set_se_formula_on_synthetic_numbers():
    """se_ker = sqrt(sum_k |Kbar_k - mean|^2 / (n (n - 1))) per point in the
    complex plane: n = 2 gives |Kbar_1 - Kbar_2| / 2 (Q4); n = 3 and n = 4
    written out here; real input, extra axes; fewer than 2 kernels refused."""
    k1 = np.array([[1.0 + 2.0j, -3.0 + 0.5j], [0.25 - 1.0j, 4.0 + 0.0j]])
    k2 = np.array([[1.5 + 1.0j, -2.0 + 0.5j], [0.25 + 1.0j, 1.0 + 4.0j]])
    two = kernel_set_se(np.stack([k1, k2]))
    want2 = np.abs(k1 - k2) / 2
    assert two.shape == k1.shape
    assert np.allclose(two, want2, rtol=1e-15, atol=0)
    assert two[0, 0] == pytest.approx(np.sqrt(0.5 ** 2 + 1.0) / 2, rel=1e-15)
    k3 = np.array([[2.0 - 1.0j, 0.0 + 0.0j], [1.0 + 1.0j, -1.0 - 1.0j]])
    m = (k1 + k2 + k3) / 3
    want3 = np.sqrt((np.abs(k1 - m) ** 2 + np.abs(k2 - m) ** 2 + np.abs(k3 - m) ** 2) / 6)
    assert np.allclose(kernel_set_se(np.stack([k1, k2, k3])), want3, rtol=1e-14, atol=0)
    # n = 3 discriminates n (n - 1) = 6 from n = 3: the two differ by sqrt(2)
    assert not np.allclose(want3, want3 * np.sqrt(2))
    k4 = k1 * (1 + 0.1j)
    m4 = (k1 + k2 + k3 + k4) / 4
    want4 = np.sqrt(sum(np.abs(k - m4) ** 2 for k in (k1, k2, k3, k4)) / 12)
    assert np.allclose(kernel_set_se(np.stack([k1, k2, k3, k4])), want4, rtol=1e-14, atol=0)
    # the complex plane: a pure phase difference counts, real input works
    assert kernel_set_se(np.array([1.0 + 0j, 1.0j]))[()] == pytest.approx(np.sqrt(2) / 2,
                                                                          rel=1e-15)
    assert kernel_set_se(np.array([[1.0, 3.0], [2.0, 2.0]])).tolist() == [0.5, 0.5]
    # extra axes (omega, detector, mode) ride along
    rng = np.random.default_rng(3)
    kb = rng.normal(size=(2, 5, 2, 3)) + 1j * rng.normal(size=(2, 5, 2, 3))
    assert np.allclose(kernel_set_se(kb), np.abs(kb[0] - kb[1]) / 2, rtol=1e-14, atol=0)
    for bad in (np.ones((1, 3)), np.ones(1), np.float64(1.0)):
        with pytest.raises(ValueError):
            kernel_set_se(bad)


def test_kernel_term_record_states_the_owner_decision():
    """KERNEL_TERM records the band treatment and the owner decision (4)
    (Q4): quadrature with se_rep, the claim band on replica means, the P4
    exclusion superseded for the band only; the P4 EXCLUDED list keeps the
    one-run binned kernel."""
    assert 'sqrt(se_rep^2 + se_ker^2)' in KERNEL_TERM['treatment']
    assert '|Kbar_1 - Kbar_2| / 2' in KERNEL_TERM['treatment']
    assert 'owner decision (4)' in KERNEL_TERM['decision']
    assert 'claim band stays on replica means' in KERNEL_TERM['decision']
    assert 'band only' in KERNEL_TERM['supersedes']
    assert any(t.startswith('binned_kernel') for t in EXCLUDED_TERMS)


# ============================================== synthetic exports with kernel sets

@pytest.fixture(scope='module')
def p7x(tmp_path_factory):
    """The P5 synthetic replicas (four TFM-B P3 exports, build 2, physical
    M2, time moments x 1.0-1.3, replica 4 with a heavier mesh-A bin 10),
    their gates_v2 record with the TFM-B tool's analysis, the P2
    fixed-source kernel (build 1, element (10, 10) without a tally) with its
    record, and CE kernels of the replicas' build: on mesh A a1 (seed 701),
    a2 (702, tilted 0.3, element (10, 10) without a tally), a3 (703, tilted
    -0.2) and a4 (704, tilted -0.1, element (10, 10) without a tally, so
    that the set {a2, a4} has a no-kernel share); on R1 r1 (701) and r2
    (702, tilted 0.3)."""
    tmp = tmp_path_factory.mktemp('p7x')
    heavy = dict(P1.MESHES, A=dict(P1.MESHES['A'], u={**P1.MESHES['A']['u'], 10: 0.35}))
    reps = [P1.make(tmp, 'p3', seed=s, build=P1.BUILD_2, meshes=heavy if s == 4 else None)
            for s in range(1, 5)]
    for r, f in zip(reps, P5.TIME_SCALES):
        r.rewrite(P1._physical_m2())
        if f != 1.0:
            r.rewrite(P5._time_scaled(f))
    g3 = P5.gate_record_with(tmp, 'g3', reps, P5.tool_analysis(reps))
    fs = P1.make_fs(tmp, name='fs', build=P1.BUILD_1, drop=[(10, 10)])
    g2 = P1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(P1.BUILD_1,))
    ce = {'a1': make_ce(tmp, key='A', seed=701),
          'a2': make_ce(tmp, key='A', seed=702, wiggle=0.3, drop=[(10, 10)]),
          'a3': make_ce(tmp, key='A', seed=703, wiggle=-0.2, phase=1.1),
          'a4': make_ce(tmp, key='A', seed=704, wiggle=-0.1, phase=0.3, drop=[(10, 10)]),
          'r1': make_ce(tmp, key='R1', seed=701),
          'r2': make_ce(tmp, key='R1', seed=702, wiggle=0.3, phase=0.5)}
    return {'tmp': tmp, 'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': P1.sha256, 'ce': ce,
            'runs': {}}


@pytest.fixture(scope='module')
def opened(p7x):
    """The validated replicas, CE kernels and gate records."""
    return {'reps': [tfm.open_artifact(r.root) for r in p7x['reps']],
            'ce': {k: _open(v) for k, v in p7x['ce'].items()},
            'gates': [validate.load_gate_record(*p7x['g2']),
                      validate.load_gate_record(*p7x['g3'])]}


def _bind(opened, kernels, mesh='A', **kw):
    return validate.bind_fixed_source_set(kernels, opened['reps'], gate_records=opened['gates'],
                                          mesh=mesh, **kw)


def _refused_by(exc_info):
    return exc_info.value.record.refusals


def _support_share(m0_rep, support):
    miss = (m0_rep > 0) & ~support
    return float(m0_rep[miss].sum() / m0_rep.sum()), miss


def test_pooled_kernel_is_the_mean_of_the_kernels(p7x, opened):
    """The pooled kernel of {a1, a2, a3} (equal histories): every tally
    field's mean is the plain mean of the three npz arrays (to <= 4 eps
    elementwise), its std sqrt(sum_k (std_k / 3)^2), the time edges and
    mesh descriptors the first kernel's; it has no file of its own."""
    ids = ['a1', 'a2', 'a3']
    b = _bind(opened, [opened['ce'][k] for k in ids], ids=ids, set_id='ksA')
    pk = b.kernel
    assert isinstance(pk, validate.PooledKernel) and b.is_kernel_set
    assert pk.weights == [1 / 3] * 3 and pk.equal_histories
    raw = [P1.load_npz(p7x['ce'][k].npz) for k in ids]
    for name, mesh, key in (('nu_fission_time', 'A', 'A'), ('nu_fission_mom', 'A', 'M'),
                            ('nu_fission_time_global', None, 'hist_B'),
                            ('nu_fission_mom_global', None, 'global_moments'),
                            ('nu_fission_time_mom_global', None, 'time_bin_moments_B')):
        mean = sum(r[f'{key}_mean'] for r in raw) / 3
        got = pk.load(name, mesh)
        assert got.shape == mean.shape
        assert np.all(np.abs(got - mean) <= 4 * EPS * np.abs(mean)), name
        assert np.any(np.abs(raw[0][f'{key}_mean'] - mean) > 1e3 * EPS * np.abs(mean)) or \
            key.startswith(('hist', 'global', 'time_bin')), name     # the kernels differ
        std = np.sqrt(sum((r[f'{key}_std'] / 3) ** 2 for r in raw))
        assert np.allclose(pk.load(name, mesh, 'std'), std, rtol=8 * EPS, atol=0), name
    assert np.array_equal(pk.time_edges['time'], raw[0]['edges_A_s'])
    assert np.array_equal(pk.load('time_edges', 'A'), raw[0]['edges_A_s'])
    assert pk.meshes['A'].sha256 == opened['ce']['a1'].meshes['A'].sha256
    assert pk.files == {}
    assert [m.kernel for m in b.members] == [opened['ce'][k] for k in ids]
    assert b.member_ids == ids


def test_pooled_kernel_weights_by_histories(opened):
    """With unequal histories (the class itself; a set binding refuses
    them) the pooled mean is sum_k (h_k / sum h) m_k and the std sqrt(sum_k
    (h_k / sum h)^2 std_k^2)."""
    k1, k2 = opened['ce']['a1'], opened['ce']['a2']
    pk = validate.PooledKernel([k1, k2], 'A', [1000, 3000])
    assert pk.weights == [0.25, 0.75] and not pk.equal_histories
    for stat in ('mean', 'std'):
        a, b = (np.asarray(k.load('nu_fission_time', 'A', stat)) for k in (k1, k2))
        want = 0.25 * a + 0.75 * b if stat == 'mean' else np.sqrt((0.25 * a) ** 2
                                                                  + (0.75 * b) ** 2)
        assert np.allclose(pk.load('nu_fission_time', 'A', stat), want, rtol=4 * EPS, atol=0)
    for bad in ([k1], []):
        with pytest.raises(TFMDataError):
            validate.PooledKernel(bad, 'A', [1000] * len(bad))
    with pytest.raises(TFMDataError):
        validate.PooledKernel([k1, k2], 'A', [1000])


def test_set_binding_no_kernel_share_on_the_pooled_support(p7x, opened):
    """The no-kernel share is gated on the pooled support (an element
    tallied by any kernel of the set): a kernel missing a large element
    (0, 0) beside one that tallies it binds (pooled share as computed here,
    each kernel's own share recorded, never refused, whichever kernel comes
    first); two kernels both missing it are refused on no_kernel_share. The
    member bindings carry each kernel's own masks and shares."""
    tmp = p7x['tmp']
    big = _open(make_ce(tmp, name='big_hole1', seed=751, drop=[(0, 0)]))
    big2 = _open(make_ce(tmp, name='big_hole2', seed=752, drop=[(0, 0)], wiggle=0.1))
    a1 = opened['ce']['a1']
    for order in ((big, a1), (a1, big)):
        b = _bind(opened, list(order), ids=['first', 'second'])
        rec = b.record.checks['no_kernel_share']
        assert rec['status'] == 'pass'
        sup = np.zeros_like(np.asarray(a1.load('nu_fission_mom', 'A')[0]), dtype=bool)
        for k in order:
            sup |= np.asarray(k.load('nu_fission_mom', 'A')[0]) > 0
        for r in opened['reps']:
            m0 = np.asarray(r.load('nu_fission_mom', 'A')[0])
            share, miss = _support_share(m0, sup)
            assert b.no_kernel_share[r.label] == pytest.approx(share, rel=1e-15, abs=0)
            assert np.array_equal(b.no_kernel_mask[r.label], miss)
            for kid, k, mb in zip(['first', 'second'], order, b.members):
                own, own_miss = _support_share(m0, np.asarray(k.load('nu_fission_mom', 'A')[0])
                                               > 0)
                assert rec['values']['per_kernel'][kid]['share'][r.label] == pytest.approx(
                    own, rel=1e-15, abs=0)
                assert mb.no_kernel_share[r.label] == pytest.approx(own, rel=1e-15, abs=0)
                assert np.array_equal(mb.no_kernel_mask[r.label], own_miss)
        shares_big = rec['values']['per_kernel']['first' if order[0] is big else 'second'][
            'share']
        assert min(shares_big.values()) > 10 * validate.NO_KERNEL_SHARE_MAX    # recorded only
        assert max(b.no_kernel_share.values()) < validate.NO_KERNEL_SHARE_MAX
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [big, big2], ids=['h1', 'h2'])
    assert _refused_by(e) == ['no_kernel_share']


def test_set_binding_checks_containment_of_the_pooled_arrays(p7x, opened, monkeypatch):
    """pooled_kernel_containment is evaluated on the pooled arrays, not
    taken from the kernels' own (passed) records: a member whose loaded M1
    leaves the histogram bounds after validation makes the pooled kernel
    refused there, and only there."""
    k = _open(make_ce(p7x['tmp'], name='late_bad', seed=761))
    orig = k.load

    def bad_load(name, mesh=None, stat=None, source='npz'):
        a = orig(name, mesh, stat, source)
        if name == 'nu_fission_mom' and stat in (None, 'mean'):
            a = np.array(a)
            a[1, 0, 0] *= 100.0
        return a
    monkeypatch.setattr(k, 'load', bad_load)
    assert k.checks.status('kernel_containment') == 'pass'
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [opened['ce']['a1'], k], ids=['ok', 'late'])
    assert _refused_by(e) == ['pooled_kernel_containment']
    # the clean set passes the same check
    b = _bind(opened, [opened['ce']['a1'], opened['ce']['a3']], ids=['x', 'y'])
    assert b.record.checks['pooled_kernel_containment']['status'] == 'pass'


def _shadow(tmp, name, **kw):
    return _open(make_ce(tmp, name=name, **kw))


BIND_REFUSALS = [
    # (id, make_ce kwargs of the second kernel, the one refused check, its reason)
    ('same_seed', {'seed': 701}, 'kernel_set_distinct', 'seeds not distinct'),
    ('same_statepoint', {'seed': 802, 'statepoint': _sha('ce-fs-A-statepoint-seed701')},
     'kernel_set_distinct', 'statepoint sha256 not distinct'),
    ('other_histories', {'seed': 803, 'n_batches': 40}, 'kernel_set_histories',
     'histories differ'),
    ('equal_histories_other_budget', {'seed': 804, 'n_particles': 4000, 'n_batches': 10},
     'kernel_set_histories', 'budgets differ'),
    ('other_source', {'seed': 805, 'source_sha': _sha('another union bank')},
     'kernel_set_source', 'source.h5 sha256 differs'),
    ('other_mesh', {'seed': 806, 'mesh_spec': {'dims': (3, 2, 2), 'll': (-31.0, -20.0, -10.0),
                                               'ur': (30.0, 20.0, 10.0)}},
     'kernel_set_mesh', 'mesh A differs'),
    ('other_time_edges', {'seed': 807, 'edges_a': EDGES_A2}, 'kernel_set_time_edges',
     'time edges differ'),
    # only the global histogram's edges (time_global, edges_B_s) differ (REV-ad7cb72-03)
    ('other_global_time_edges', {'seed': 809, 'edges_b': EDGES_B2}, 'kernel_set_time_edges',
     'time edges differ'),
    ('other_tallies', {'seed': 808, 'inputs': dict(CE_INPUTS, **{'tallies.xml': _sha('t2')})},
     'kernel_set_tally_layout', 'tally layout'),
]


@pytest.mark.parametrize('cid,kw,check,reason', BIND_REFUSALS,
                         ids=[c[0] for c in BIND_REFUSALS])
def test_set_binding_independence_refusals(p7x, opened, cid, kw, check, reason):
    """Each independence rule refuses a two-kernel set {a1, X} whose X
    breaks only that rule (TFMDataError; exactly that check refused, for
    that reason); X alone binds as a single kernel (it is a valid kernel;
    the set rule is what refuses), except where the replicas' compatibility
    refuses it too (another mesh)."""
    x = _shadow(p7x['tmp'], f'x_{cid}', **kw)
    assert not x.checks.refused
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [opened['ce']['a1'], x], ids=['a1', 'x'])
    assert _refused_by(e) == [check]
    assert reason in e.value.record.checks[check]['detail']
    assert check in str(e.value)
    if check == 'kernel_set_time_edges':          # which axis differs, here and nowhere else
        a1e, xe = opened['ce']['a1'].time_edges, x.time_edges
        assert sorted(xe) == sorted(a1e) == ['time', 'time_global']
        assert [n for n in sorted(xe) if not np.array_equal(xe[n], a1e[n])] == (
            ['time_global'] if cid == 'other_global_time_edges' else ['time'])
        assert e.value.record.checks[check]['values']['differing'] == ['x']
    if cid != 'other_mesh':
        validate.bind_fixed_source(x, opened['reps'], gate_records=opened['gates'], mesh='A')


def test_set_binding_refuses_two_producers(p7x, opened):
    """A TFM-B P2 fixed-source kernel and a CE kernel that agree on seed
    independence, histories, source.h5, build, mesh, time edges and
    tallies.xml are refused as one set: one tally layout means one producer
    (and its field layout)."""
    tmp = p7x['tmp']
    p2 = P1.make_fs(tmp, name='p2_same_build', seed=1, build=P1.BUILD_2)
    p2.edit_linked('run_info', lambda r: r.update(extra_inputs_sha256={'source.h5': SOURCE_H5}))
    ce = make_ce(tmp, name='ce_p2_budget', seed=931, n_particles=5000, n_batches=10)
    ce.edit(lambda m: m['statepoint_metadata'].update(n_realizations=10))
    k2, kc = tfm.open_artifact(p2.root), _open(ce)
    assert validate._kernel_inputs_sha256(k2)['source.h5'] == SOURCE_H5
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [kc, k2], ids=['ce', 'p2'])
    assert _refused_by(e) == ['kernel_set_tally_layout']


def test_set_binding_refuses_two_builds_even_when_gate_records_link_them(p7x, opened):
    """Kernels of two builds are refused on kernel_set_build although a
    passing gate record pins both kernels and the replicas and covers both
    builds with one neutrality reference (so each kernel alone binds,
    linked); the set needs one build."""
    tmp = p7x['tmp']
    kb_e = make_ce(tmp, name='other_build', seed=901, build=P1.BUILD_1)
    ka_e = p7x['ce']['a1']
    link = P1.write_gate_record(tmp, 'TFM-B P3', name='glink', exports=p7x['reps'] + [ka_e, kb_e],
                                builds=(P1.BUILD_1, P1.BUILD_2))
    gates = [validate.load_gate_record(*link)]
    kb = _open(kb_e)
    single = validate.bind_fixed_source(kb, opened['reps'], gate_records=gates, mesh='A')
    assert single.record.checks['compatibility_build']['values']['mode'] == 'gate_records'
    with pytest.raises(TFMDataError) as e:
        validate.bind_fixed_source_set([opened['ce']['a1'], kb], opened['reps'],
                                       gate_records=gates, mesh='A', ids=['a1', 'b1'])
    assert _refused_by(e) == ['kernel_set_build']


def test_set_binding_refuses_unknown_independence_values(p7x, opened):
    """An independence value that is not recorded is a refusal (independence
    must be shown): a kernel without a seed, without a tallies.xml input
    sha256, without a source sha256."""
    tmp = p7x['tmp']
    cases = []
    k = make_ce(tmp, name='no_seed', seed=911)
    k.edit(lambda m: m['statepoint_metadata'].pop('seed'))
    cases.append((k, 'kernel_set_distinct'))
    inp = {n: s for n, s in CE_INPUTS.items() if n != 'tallies.xml'}
    k = make_ce(tmp, name='no_tallies', seed=912, inputs=inp)
    cases.append((k, 'kernel_set_tally_layout'))
    k = make_ce(tmp, name='no_source', seed=913,
                inputs={n: s for n, s in CE_INPUTS.items() if n != 'source.h5'},
                source_sha=None)
    cases.append((k, 'kernel_set_source'))
    for k, check in cases:
        if check == 'kernel_set_source':        # the exporter writes source_file.sha256 too
            k.edit(lambda m: m['source_file'].pop('sha256'))
        ds = _open(k)
        with pytest.raises(TFMDataError) as e:
            _bind(opened, [opened['ce']['a1'], ds], ids=['a1', 'x'])
        assert check in _refused_by(e), (k.root, _refused_by(e))


def test_set_binding_refuses_a_kernel_that_fails_its_own_checks(p7x, opened):
    """A kernel refused by its own P1 checks (moment containment violated;
    opened non-strict) is refused on kernels_validated, alone."""
    k = make_ce(p7x['tmp'], name='bad_bounds', seed=921)
    _rewrite_ce(k, lambda a: a['M_mean'].__setitem__((1, 0, 0), a['M_mean'][1, 0, 0] * 50.0))
    ds = _open(k, strict=False)
    assert ds.checks.status('kernel_containment') != 'pass'
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [opened['ce']['a1'], ds], ids=['a1', 'bad'])
    assert _refused_by(e) == ['kernels_validated']
    rec = e.value.record
    assert rec.checks['kernels_validated']['values']['per_kernel']['bad']['validated'] is False
    assert rec.checks['kernels_validated']['values']['per_kernel']['a1']['validated'] is True


def test_set_binding_input_refusals(p7x, opened):
    """kernel_set_inputs: fewer than two kernels, ids not one per kernel or
    repeated, an eigenvalue export given as a kernel, a kernel on another
    mesh than the binding's, the same kernel twice (labels)."""
    a1, a2 = opened['ce']['a1'], opened['ce']['a2']
    for kernels, kw in (([a1], {}), ([a1, a2], {'ids': ['x', 'x']}),
                        ([a1, a2], {'ids': ['x']}), ([a1, opened['reps'][0]], {}),
                        ([a1, a1], {})):
        with pytest.raises(TFMDataError) as e:
            _bind(opened, kernels, **kw)
        assert _refused_by(e) == ['kernel_set_inputs'], kw
    with pytest.raises(TFMDataError) as e:
        _bind(opened, [opened['ce']['r1'], opened['ce']['r2']], mesh='A')
    assert _refused_by(e) == ['kernel_set_inputs']


def test_set_binding_records(p7x, opened):
    """A passing set binding records every check passed, the kernels' ids,
    seeds, statepoints, histories, the one source, build, mesh, time edges
    and tally layout, and the pooled kernel's definition; R1 kernels bind on
    R1."""
    ids = ['a1', 'a2', 'a3']
    b = _bind(opened, [opened['ce'][k] for k in ids], ids=ids, set_id='ksA')
    rec = b.record
    assert rec.subject['kind'] == 'fixed_source_kernel_set_binding'
    assert rec.subject['set_id'] == 'ksA' and rec.subject['kernel_ids'] == ids
    for name in ('kernel_set_inputs', 'kernels_validated', 'kernel_set_distinct',
                 'kernel_set_histories', 'kernel_set_source', 'kernel_set_build',
                 'kernel_set_mesh', 'kernel_set_time_edges', 'kernel_set_tally_layout',
                 'pooled_kernel_containment', 'no_kernel_share'):
        assert rec.checks[name]['status'] == 'pass', name
    v = rec.checks['kernel_set_distinct']['values']
    assert v['seeds'] == {'a1': 701, 'a2': 702, 'a3': 703}
    assert rec.checks['kernel_set_histories']['values']['histories'] == {k: 40000 for k in ids}
    assert rec.checks['kernel_set_source']['values']['per_kernel'] == {k: SOURCE_H5 for k in ids}
    assert rec.checks['kernel_set_build']['values']['per_kernel'] == {
        k: list(P1.BUILD_2) for k in ids}
    pk = rec.checks['pooled_kernel_containment']['values']['pooled_kernel']
    assert pk['members'] == [opened['ce'][k].label for k in ids]
    # CE kernels carry the P1 limit sum A = M0 to 1e-12, so does the pooled check
    assert rec.checks['pooled_kernel_containment']['limits'] == {'sum_A_vs_M0_rel': 1e-12,
                                                                 'bounds_rel': 1e-10}
    assert pk['weights'] == [1 / 3] * 3
    # element (10, 10) is missing in a2 only: pooled share 0, a2's own share > 0
    nks = rec.checks['no_kernel_share']['values']
    assert max(nks['share'].values()) == 0.0
    assert min(nks['per_kernel']['a2']['share'].values()) > 0.0
    assert max(nks['per_kernel']['a1']['share'].values()) == 0.0
    br = _bind(opened, [opened['ce']['r1'], opened['ce']['r2']], mesh='R1', ids=['r1', 'r2'])
    assert br.record.subject['mesh'] == 'R1' and not br.record.refused


_P6 = []


def _p6():
    """The TFM-C P6 synthetic MG helpers (tests/test_tfm_c_p6.py as a module
    object, loaded on first use: no test names imported)."""
    if not _P6:
        _P6.append(_load('_tfm_c_p6_helpers_for_p7b3', ROOT / 'tests' / 'test_tfm_c_p6.py'))
    return _P6[0]


def test_set_binding_pooled_containment_within_the_kernels_own_limit(tmp_path):
    """REV-ad7cb72-03 (V3): pooled_kernel_containment holds sum_j A_j = M0
    to max(1e-12, the kernels' own limits). Two TFM-C P6 MG fixed-source
    kernels on X3 (seeds 101 and 102, one source.h5; own limit 4 n 2^-53, n
    = 1e4 particles per batch x Sigma_t/Sigma_a, 1.48e-10, computed here)
    whose sum_j A_j exceeds M0 at element (0, 0) by 6e-11 and 2e-11 (each
    passes its own check) bind as a set to two MG replicas. The pooled
    kernel's excess there, recomputed here from the npz arrays, is their
    mean 4e-11: 40 x the CE limit 1e-12, 0.27 x the MG limit. The
    pooled check records the MG limit."""
    P6 = _p6()
    reps = [tfm.open_artifact(P6.make_mg_eigen(tmp_path, C=1, seed=s).root) for s in (1, 2)]
    limit = 4.0 * (1.0e4 * (1.0 / 3.0) / 1.0e-2) * 2.0 ** -53
    src = _sha('synthetic MG union bank source.h5')
    excess = {101: 6.0e-11, 102: 2.0e-11}
    ks, raw = [], []
    for seed, r in excess.items():
        e = P6.make_fs(tmp_path, key='X3', C=1, seed=seed, name=f'mg_fs_{seed}')
        e.rewrite(lambda a, r=r: a['A_mean'].__setitem__((0, 0), a['A_mean'][0, 0] * (1.0 + r)))
        e.edit(lambda m: m['source_file'].__setitem__('sha256', src))
        k = tfm.open_artifact(e.root)
        kc = k.checks.checks['kernel_containment']
        assert kc['status'] == 'pass' and not k.checks.refused
        assert kc['limits']['sum_A_vs_M0_rel'] == pytest.approx(limit, rel=1e-12)
        assert kc['values']['per_element_edges_A']['sum_A_vs_M0_max_rel'] == pytest.approx(
            r, rel=1e-4)
        ks.append(k)
        raw.append(P1.load_npz(e.npz))
    assert limit / 3 > 4.0e-11 > 10 * 1.0e-12
    b = validate.bind_fixed_source_set(ks, reps, mesh='X3', ids=['m101', 'm102'], set_id='mg')
    pc = b.record.checks['pooled_kernel_containment']
    assert pc['status'] == 'pass' and not b.record.refused
    assert pc['limits']['sum_A_vs_M0_rel'] == pytest.approx(limit, rel=1e-12)
    a = (raw[0]['A_mean'] + raw[1]['A_mean']) / 2
    m0 = (raw[0]['M_mean'][0] + raw[1]['M_mean'][0]) / 2
    here = float(np.max(np.abs(a.sum(axis=-1) - m0) / m0))
    assert here == pytest.approx(4.0e-11, rel=1e-4)
    assert pc['values']['per_element_edges_A']['sum_A_vs_M0_max_rel'] == pytest.approx(
        here, rel=1e-9)
    assert pc['values']['per_element_edges_A']['sum_A_vs_M0_max_rel'] > 10 * 1e-12


# ========================================================= run_tfm (C4, C5)

def _pin(p7x, key, kid=None, mesh=None):
    k = p7x['ce'][key]
    out = {'id': kid or f'k{key}', 'path': str(k.root), 'sha256': P1.sha256(k.npz)}
    if mesh is not None:
        out['mesh'] = mesh
    return out


def _set_block(p7x, set_id, keys, mesh=None):
    out = {'id': set_id, 'replicas': [_pin(p7x, k) for k in keys]}
    if mesh is not None:
        out['mesh'] = mesh
    return out


A_SET = ('a1', 'a2', 'a3')
R1_SET = ('r1', 'r2')


def ks_case(p7x, tmp, name, *, cross='set', source='set', edits=None, identity=True):
    """The P5 synthetic mesh-A case (every P5 block) with source.fixed_source
    the CE kernel set {a1, a2, a3} (source='set'), the single CE kernel a1
    ('single') or the P2 kernel ('p2'), and the R1 cross mesh with the CE
    set {r1, r2} as reporting.cross_mesh.fixed_source (cross='set'; the
    default cross policy, binned), the single CE kernel r1 ('single'), or no
    cross binding and two_moment (None)."""
    e = {}
    if source == 'set':
        e[('source', 'fixed_source')] = _set_block(p7x, 'ksA', A_SET)
    elif source == 'single':
        e[('source', 'fixed_source')] = _pin(p7x, 'a1')
    if cross is None:
        e[('reporting', 'cross_mesh', 'operator')] = {'kernel_policy': 'two_moment',
                                                      'shape_source': 'pooled'}
    else:
        e[('reporting', 'cross_mesh', 'operator')] = {'shape_source': 'pooled'}
        e[('reporting', 'cross_mesh', 'fixed_source')] = (
            _set_block(p7x, 'ksR1', R1_SET) if cross == 'set' else _pin(p7x, 'r1'))
    e.update(edits or {})
    return P5.p5x_case(p7x, tmp, name=name, edits=e, identity=identity)


def _run(case, out):
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    man = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() \
        else None
    z = dict(np.load(out / 'tfm_kernel.npz')) if (out / 'tfm_kernel.npz').exists() else None
    return rc, man, z


def _cached(p7x, key, make):
    if key not in p7x['runs']:
        tmp = p7x['tmp'] / f'run_{key}'
        tmp.mkdir()
        p7x['runs'][key] = _run(make(tmp), tmp / 'out')
    return p7x['runs'][key]



@pytest.fixture(scope='module')
def run_ks(p7x):
    """The kernel-set case: source set {a1, a2, a3} on A, cross set {r1,
    r2} on R1 (exit 0)."""
    return _cached(p7x, 'ks', lambda t: ks_case(p7x, t, 'ks'))


@pytest.fixture(scope='module')
def run_ks_nocross(p7x):
    """The same case without the cross binding (R1 two_moment)."""
    return _cached(p7x, 'ks_nocross', lambda t: ks_case(p7x, t, 'ks_nocross', cross=None))


def _case_of(p7x, key):
    return config.load_tfm_case(p7x['tmp'] / f'run_{key}' / f'{key}.yaml')


def _modes_dets(case, mode_ids, det_ids):
    m, d = dict(run_tfm.build_modes(case)), dict(run_tfm.build_detectors(case))
    return [m[i] for i in mode_ids], [d[i] for i in det_ids]


def _lib_K(opened, mesh, binding, op, omega, modes, dets):
    """K (replica, omega, det, mode) of the replica operators on ``mesh``
    with ``binding`` and operator config ``op`` (library calls)."""
    rk = tfm.replica_kernels(opened['reps'], mesh, omega, modes, dets, grouping=op['grouping'],
                             normalization=op['normalization'],
                             kernel_policy=op['kernel_policy'],
                             delayed_kernel=op['delayed_kernel'], binding=binding,
                             shape_source=op['shape_source'],
                             absorption_kernel=op['absorption_kernel'],
                             pooled_estimate=False, loo=False)
    return np.asarray(rk.K)


def _relmax(a, b):
    """max |a - b| / max |b| (abs-max denominator)."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(b)))


def test_kernel_set_run_records_its_bindings(p7x, opened, run_ks):
    """Exit 0. The manifest inputs record the source set (each kernel's id,
    npz sha256 and P1 checks, the pooled kernel's definition, the set and
    member binding records) and the cross binding on R1 (its own set, its
    fallback sensitivity); the cross-mesh record says the cross binding is
    used by the cross-mesh operator only; the default cross policy is
    binned with the cross binding."""
    rc, man, z = run_ks
    assert rc == 0, man and {k: v['pass'] for k, v in man['verification']['gates'].items()}
    fs = man['inputs']['fixed_source']
    assert fs['id'] == 'ksA' and fs['mesh'] == 'A'
    assert [k['id'] for k in fs['kernel_set']] == ['ka1', 'ka2', 'ka3']
    assert [k['npz_sha256'] for k in fs['kernel_set']] == [
        P1.sha256(p7x['ce'][k].npz) for k in A_SET]
    assert fs['pooled_kernel']['weights'] == [1 / 3] * 3
    assert fs['binding']['subject']['kind'] == 'fixed_source_kernel_set_binding'
    assert fs['binding']['refused'] is False and fs['binding']['subject']['set_id'] == 'ksA'
    assert sorted(fs['members']) == ['ka1', 'ka2', 'ka3']
    assert {k: m['subject']['kernel_id'] for k, m in fs['members'].items()} == {
        k: k for k in ('ka1', 'ka2', 'ka3')}
    assert all(m['subject']['kind'] == 'fixed_source_binding' for m in fs['members'].values())
    cx = man['inputs']['cross_mesh_fixed_source']
    assert cx['id'] == 'ksR1' and cx['mesh'] == 'R1'
    assert [k['id'] for k in cx['kernel_set']] == ['kr1', 'kr2']
    assert cx['binding']['subject']['mesh'] == 'R1' and cx['binding']['refused'] is False
    assert 'fallback_sensitivity' in cx
    rcm = man['reporting']['cross_mesh']
    assert rcm['fixed_source']['kernel_set'] == ['kr1', 'kr2']
    assert rcm['fixed_source']['mesh'] == 'R1'
    assert 'cross-mesh operator only' in rcm['fixed_source']['used_by']
    assert rcm['operator']['kernel_policy'] == 'binned_moment>two_moment'
    assert list(z['kernel_set_ids']) == ['ka1', 'ka2', 'ka3']
    assert z['kernel_set_K'].shape == (3,) + z['K'].shape
    # the no-kernel share gate: the pooled support gated, each kernel's own
    # share and the cross binding's recorded (recomputed here)
    nk = man['verification']['gates']['no_kernel_share']
    sup = {key: np.asarray(opened['ce'][key].load('nu_fission_mom', mesh)[0]) > 0
           for key, mesh in (('a1', 'A'), ('a2', 'A'), ('a3', 'A'), ('r1', 'R1'), ('r2', 'R1'))}
    for r in opened['reps']:
        m0a = np.asarray(r.load('nu_fission_mom', 'A')[0])
        m0r = np.asarray(r.load('nu_fission_mom', 'R1')[0])
        assert nk['per_replica'][r.label] == _support_share(
            m0a, sup['a1'] | sup['a2'] | sup['a3'])[0] == 0.0
        for kid, key in (('ka1', 'a1'), ('ka2', 'a2'), ('ka3', 'a3')):
            assert nk['per_kernel'][kid][r.label] == pytest.approx(
                _support_share(m0a, sup[key])[0], rel=1e-15, abs=0)
        assert nk['cross_mesh']['per_replica'][r.label] == _support_share(
            m0r, sup['r1'] | sup['r2'])[0]
        for kid, key in (('kr1', 'r1'), ('kr2', 'r2')):
            assert nk['cross_mesh']['per_kernel'][kid][r.label] == pytest.approx(
                _support_share(m0r, sup[key])[0], rel=1e-15, abs=0)
    assert min(nk['per_kernel']['ka2'].values()) > 0          # a2 lacks element (10, 10)
    assert nk['pass'] is True and nk['cross_mesh']['binding_mesh'] == 'R1'


def test_cross_binding_reaches_only_the_cross_mesh_operator(p7x, opened, run_ks, run_ks_nocross):
    """With and without the cross binding (R1 two_moment) every npz array is
    bitwise equal except the cross-mesh kernel and the claim band; the
    physics hash is equal (the cross binding is reporting); every V6 gate
    but the backward error (the cross-mesh operators are in it) and the
    no-kernel share (which adds the cross binding) is equal, and so are the
    identity rows, the kernel-set record, the statistics, PK, systematics,
    spatial and static records. The cross-mesh K is the library cross mesh
    on R1 with the pooled {r1, r2} binding (binned), not the two_moment one."""
    (rc, man, z), (rc0, man0, z0) = run_ks, run_ks_nocross
    assert rc == rc0 == 0
    assert set(z) == set(z0)
    differ = sorted(k for k in z if not (z[k].dtype == z0[k].dtype and z[k].shape == z0[k].shape
                                         and z[k].tobytes() == z0[k].tobytes()))
    assert 'cross_mesh_K' in differ
    assert set(differ) <= {'cross_mesh_K', 'claim_claimed', 'claim_gain_spread',
                           'claim_phase_spread', 'case_sha256'}, differ
    assert man['physics_sha256'] == man0['physics_sha256']
    assert man['case_sha256'] != man0['case_sha256']
    g, g0 = man['verification']['gates'], man0['verification']['gates']
    assert set(g) == set(g0)
    for name in g:
        if name not in ('backward_error', 'no_kernel_share'):
            assert g[name] == g0[name], name
    nk, nk0 = g['no_kernel_share'], g0['no_kernel_share']
    assert {k: v for k, v in nk.items() if k not in ('cross_mesh', 'definition')} == \
        {k: v for k, v in nk0.items() if k != 'definition'}
    rep, rep0 = man['reporting'], man0['reporting']
    for key in ('identity', 'kernel_set', 'statistics', 'pk', 'systematics', 'spatial',
                'static_products'):
        assert rep[key] == rep0[key], key
    for key in ('fixed_source', 'replicas', 'replica_set', 'gate_records'):
        assert man['inputs'][key] == man0['inputs'][key], key
    assert 'cross_mesh_fixed_source' not in man0['inputs']
    # the cross-mesh K from the library with the pooled R1 set
    case = _case_of(p7x, 'ks')
    cm = case['reporting']['cross_mesh']
    modes, dets = _modes_dets(case, cm['modes'], cm['detectors'])
    b = _bind(opened, [opened['ce'][k] for k in R1_SET], mesh='R1', ids=['kr1', 'kr2'],
              set_id='ksR1')
    want = _lib_K(opened, 'R1', b, cm['operator'], z['omega'], modes, dets)
    assert _relmax(z['cross_mesh_K'], want) <= 1e-14
    assert _relmax(z0['cross_mesh_K'], want) > 1e-6           # two_moment differs
    # and not the pooled A set nor any one kernel of the R1 set
    for k in R1_SET:
        one = validate.bind_fixed_source(opened['ce'][k], opened['reps'],
                                         gate_records=opened['gates'], mesh='R1')
        assert _relmax(_lib_K(opened, 'R1', one, cm['operator'], z['omega'], modes, dets),
                       want) > 1e-9


def _kbar_lib(p7x, opened, z, key='ks'):
    """Kbar_kappa (kernel, omega, det, mode) from library calls: the primary
    operator configuration with each kernel of the A set bound alone, mean
    over the replicas; and the per-replica K."""
    case = _case_of(p7x, key)
    modes, dets = _modes_dets(case, list(z['mode_ids']), list(z['detector_ids']))
    per = []
    for k in A_SET:
        one = validate.bind_fixed_source(opened['ce'][k], opened['reps'],
                                         gate_records=opened['gates'], mesh='A')
        per.append(_lib_K(opened, 'A', one, case['operator'], z['omega'], modes, dets))
    per = np.array(per)
    return per.mean(axis=1), per


def test_per_kernel_primary_and_the_kernel_term_of_the_band(p7x, opened, run_ks):
    """kernel_set_K[kappa] is the primary with kernel kappa bound alone
    (library, every replica); Kbar_kappa its replica mean (npz
    stats_band_kernel_K_mean); se_ker = sqrt(sum_kappa |Kbar_kappa - mean
    Kbar|^2 / (3 x 2)) per point; the band's statistical half-width 2
    sqrt(se_rep^2 + se_ker^2), se_rep the complex se of the pooled-kernel
    replica mean (recomputed from the npz replicas), plus |pooled - mean|
    strictly above 100 rad/s; all to <= 1e-14. The terms are large enough
    here that adding se_ker linearly, dropping it, centring it on the
    pooled-kernel mean or dividing by n instead of n (n - 1) would be seen.
    The point estimate stays the pooled-kernel replica mean."""
    rc, man, z = run_ks
    assert rc == 0
    kbar, per = _kbar_lib(p7x, opened, z)
    assert _relmax(z['kernel_set_K'], per) <= 1e-14
    assert min(_relmax(per[i], per[j]) for i in range(3) for j in range(i)) > 1e-6
    assert np.max(np.abs(z['stats_band_kernel_K_mean'] - kbar)) <= 1e-15 * np.max(np.abs(kbar))
    assert list(z['stats_band_kernel_ids']) == ['ka1', 'ka2', 'ka3']
    mbar = kbar.mean(axis=0)
    se_ker = np.sqrt((np.abs(kbar - mbar) ** 2).sum(axis=0) / (3 * 2))
    assert np.all(se_ker > 0)
    assert np.all(np.abs(z['stats_band_se_ker'] - se_ker) <= 1e-14 * se_ker)
    K = z['K']
    R = K.shape[0]
    mean = K.mean(axis=0)
    se = np.sqrt((np.abs(K - mean) ** 2).sum(axis=0) / (R - 1)) / np.sqrt(R)
    assert np.allclose(z['stats_K_mean'], mean, rtol=1e-15, atol=0)    # the pooled kernel
    assert np.allclose(z['stats_K_se'], se, rtol=1e-12, atol=0)
    se_rep = z['stats_K_se']
    w = z['omega']
    on = w > 100.0
    stat = 2.0 * np.sqrt(se_rep ** 2 + se_ker ** 2)
    sys_ = np.where(on[:, None, None], np.abs(z['stats_K_pooled'] - z['stats_K_mean']), 0.0)
    half = stat + sys_
    assert np.all(np.abs(z['stats_band_stat_half_width'] - stat) <= 1e-14 * stat)
    assert np.all(np.abs(z['stats_band_sys_half_width'] - sys_) <= 1e-14 * np.maximum(sys_, 0))
    assert np.all(np.abs(z['stats_band_half_width'] - half) <= 1e-14 * half)
    assert np.allclose(z['stats_band_rel_half_width'], half / np.abs(mean), rtol=1e-14, atol=0)
    assert np.allclose(z['stats_band_se_ker_over_se_rep'], se_ker / se_rep, rtol=1e-14, atol=0)
    # power: each wrong form departs by far more than the tolerance
    linear = 2.0 * (se_rep + se_ker) + sys_
    assert np.max(np.abs(linear - half) / half) > 1e-2
    assert np.max(np.abs(2.0 * se_rep + sys_ - half) / half) > 1e-2
    ker_n = np.sqrt((np.abs(kbar - mbar) ** 2).sum(axis=0) / 3)
    assert np.max(np.abs(ker_n - se_ker) / se_ker) > 0.4                # sqrt(2) - 1
    ker_pooled = np.sqrt((np.abs(kbar - z['stats_K_mean']) ** 2).sum(axis=0) / 6)
    assert np.max(np.abs(ker_pooled - se_ker) / se_ker) > 1e-10
    assert np.max(se_ker / se_rep) > 0.1 and np.min(se_ker / se_rep) < 10
    # the record
    b = man['reporting']['statistics']['band']
    kt = b['kernel_term']
    assert kt['n_kernels'] == 3 and kt['kernel_ids'] == ['ka1', 'ka2', 'ka3']
    assert kt['set_id'] == 'ksA' and kt['kernel_combination'] == 'quadrature'
    assert kt['decision'] == KERNEL_TERM['decision']
    assert 'sqrt(se_rep^2 + se_ker^2)' in b['definition']
    bands = (('1e-2..1e-1', 1e-2, 1e-1), ('1e-1..1e0', 0.1, 1.0), ('1e0..1e1', 1.0, 10.0),
             ('1e1..1e2', 10.0, 100.0), ('1e2..1e3', 100.0, 1e3), ('1e3..1e4', 1e3, 1e4))
    ratio = se_ker / se_rep
    for lab, lo, hi in bands:
        assert kt['per_band_max_over_observables']['se_ker_over_se_rep'][lab] == pytest.approx(
            P5._band_max(ratio, w, lo, hi), rel=1e-13)
    assert 'replica mean' in b['point_estimate']


def test_single_binding_band_has_no_kernel_term(p7x, run_ks):
    """A single source kernel (with the cross set on R1, which never enters
    the primary's band) or a source set with a non-binned primary: no
    per-kernel evaluation, no kernel term; the band is the P5 band, 2 se +
    |pooled - mean|."""
    for key, src, edits in (('single_src', 'single', None),
                            ('set_tm', 'set', {('operator', 'kernel_policy'): 'two_moment',
                                               ('verification', 'identity', 'kernel_check'):
                                               _DEL})):
        rc, man, z = _cached(p7x, key, lambda t, s=src, e=edits: ks_case(p7x, t, key, source=s,
                                                                        edits=e))
        assert rc == 0, key
        assert not {k for k in z if k.startswith('kernel_set') or 'se_ker' in k
                    or k.startswith('stats_band_kernel')}, key
        b = man['reporting']['statistics']['band']
        assert 'kernel_term' not in b and 'se_ker' not in b['definition'], key
        assert 'kernel_set' not in man['reporting'], key
        assert np.array_equal(z['stats_band_stat_half_width'], 2.0 * z['stats_K_se']), key


def test_v6_gates_use_the_pooled_kernel_per_kernel_rows_reported(p7x, run_ks):
    """The kernel check and the TFM-vs-PK gate are the maxima over the
    pooled-kernel rows (manifest reporting.identity); the per-kernel rows
    (kernel_set.identity_per_kernel), the per-kernel kernel checks (npz
    kernel_set_kernel_check_K, record kernel_check_per_kernel) and
    Lambda_c^op per kernel are reported, and some per-kernel value exceeds
    the gate's maximum (so a gate fed by them would read differently)."""
    rc, man, z = run_ks
    g = man['verification']['gates']
    rows = man['reporting']['identity']['primary']
    ks = man['reporting']['kernel_set']
    per = ks['identity_per_kernel']
    assert sorted(per) == ['ka1', 'ka2', 'ka3']
    assert all(sorted(per[k]['primary']) == sorted(rows) for k in per)
    for i, band in enumerate(g['kernel_check']['bands']):
        pooled = max(r['kernel_check']['bands'][i]['max_rel'] for r in rows.values())
        assert band['max_rel'] == pooled
        kmax = {k: max(r['kernel_check']['bands'][i]['max_rel'] for r in per[k]['primary']
                       .values()) for k in per}
        assert {k: v[i]['max_rel'] for k, v in ks['kernel_check_per_kernel'].items()} == kmax
    pk_pooled = max(r['pk_tfm_own']['max_rel'] for r in rows.values())
    assert g['pk_tfm_own']['max'] == pk_pooled
    pk_kernel = max(r['pk_tfm_own']['max_rel'] for k in per for r in per[k]['primary'].values())
    assert pk_kernel > pk_pooled
    for i, band in enumerate(g['kernel_check']['bands']):
        assert max(r['kernel_check']['bands'][i]['max_rel'] for k in per
                   for r in per[k]['primary'].values()) > band['max_rel'], i
    # the gates see the pooled operators only: the operator labels of the case
    labels = ['expo', 'fam', 'primary', 'tm']
    assert sorted(man['reporting']['identity']) == labels
    for name in ('identity_parameters', 'identity_k', 'residue_delay', 'residue_flight',
                 'lambda_conventions'):
        assert sorted(g[name]['per_operator']) == labels, name
    assert z['kernel_set_kernel_check_K'].shape == (3,) + z['kernel_check_K'].shape
    assert _relmax(z['kernel_set_kernel_check_K'][1], z['kernel_set_kernel_check_K'][0]) > 1e-9
    assert sorted(ks['Lambda_c_op_s_per_kernel']) == ['ka1', 'ka2', 'ka3']
    lam = {k: [r['lambda_conventions']['Lambda_c_op_s'] for r in per[k]['primary'].values()]
           for k in per}
    assert lam == ks['Lambda_c_op_s_per_kernel']
    # the gate per_replica rows are the pooled rows
    assert g['kernel_check']['per_replica'] == {r: row['kernel_check'] for r, row in rows.items()}


def test_claim_band_compares_the_pooled_kernel_replica_means(p7x, opened, run_ks):
    """The OD-3 claim band (claim_gain_spread, claim_phase_spread,
    claim_claimed) recomputed from the npz: the cross-mesh replica mean
    against the primary's replica mean (the pooled kernel), not the mean of
    the per-kernel means (which would differ here by far more than the
    tolerance)."""
    rc, man, z = run_ks
    case = _case_of(p7x, 'ks')
    cm = case['reporting']['cross_mesh']
    di = [list(z['detector_ids']).index(d) for d in cm['detectors']]
    mi = [list(z['mode_ids']).index(m) for m in cm['modes']]
    prim = z['K'][:, :, di][:, :, :, mi].mean(axis=0)
    q = z['cross_mesh_K'].mean(axis=0) / prim
    gain, phase = np.abs(np.abs(q) - 1.0), np.abs(np.angle(q))
    assert np.max(np.abs(z['claim_gain_spread'] - gain)) <= 1e-14 * max(1.0, np.max(gain))
    assert np.max(np.abs(z['claim_phase_spread'] - phase)) <= 1e-14 * max(1.0, np.max(phase))
    cr = case['reporting']['claim_rule']
    ok = ((gain < cr['gain_max']) & (phase < cr['phase_max_rad'])).reshape(len(z['omega']), -1)
    assert np.array_equal(z['claim_claimed'], ok.all(axis=1))
    kmean = z['kernel_set_K'][:, :, :, di][:, :, :, :, mi].mean(axis=(0, 1))
    qk = z['cross_mesh_K'].mean(axis=0) / kmean
    assert np.max(np.abs(np.abs(np.abs(qk) - 1.0) - gain)) > 1e-12


def _tagged_solves(monkeypatch, *, kernel_check=False, primary=False, value=1.0e-3):
    """Inflate the backward error of the per-kernel solves only: the
    per-kernel kernel-check operators (kernel_check_operator called with a
    member binding: a kernel, not the pooled one) and/or the per-kernel
    primary operators (binned with a member kernel)."""
    from msrnoise.tfm import frequency
    orig_kc = vf.kernel_check_operator
    orig_solve = frequency.solve

    def kc(ds, mesh, binding, **kw):
        op, rec = orig_kc(ds, mesh, binding, **kw)
        if not isinstance(binding.kernel, validate.PooledKernel):
            op._p7b3_member = True
        return op, rec

    def solve(op, *a, **kw):
        r = orig_solve(op, *a, **kw)
        info = getattr(op, 'fixed_source_info', None) or {}
        member_primary = str(info.get('kernel', '')).startswith('tfm_c_ce_fixed_source_v1')
        if (kernel_check and getattr(op, '_p7b3_member', False)) or (primary and member_primary):
            r.backward_error = np.full_like(r.backward_error, value)
        return r
    monkeypatch.setattr(vf, 'kernel_check_operator', kc)
    monkeypatch.setattr(frequency, 'solve', solve)
    monkeypatch.setattr(tfm, 'solve', solve)


@pytest.mark.parametrize('which', ['kernel_check', 'primary'])
def test_backward_error_gate_covers_the_per_kernel_solves(p7x, run_ks, monkeypatch, which):
    """The backward-error gate covers the per-kernel operators of the set
    (the per-kernel primaries and their kernel checks): with only those
    solves' backward errors raised to 1e-3 (2e-3), the gate reads exactly
    that value and fails; nothing else changes (the pooled run's gate
    passes)."""
    case = p7x['tmp'] / 'run_ks' / 'ks.yaml'
    value = 1.0e-3 if which == 'kernel_check' else 2.0e-3
    _tagged_solves(monkeypatch, value=value, **{which: True})
    res = run_tfm.run(case)
    be = res['gates']['backward_error']
    assert be['max'] == value and be['pass'] is False
    assert run_ks[1]['verification']['gates']['backward_error']['max'] < 1e-12


# manifest keys of the run record (not of the computation)
RUN_RECORD = {'artifacts_sha256', 'peak_rss_bytes', 'timestamp_utc', 'wall_time_s'}
R1_EDITS = {('operator',): {'grouping': 'pooled', 'shape_source': 'pooled'},
            ('regions',): [{'id': 'lo', 'bin_range': [0, 3]}, {'id': 'hi', 'bin_range': [3, 6]}],
            ('verification', 'identity', 'kernel_check'): _DEL,
            ('verification', 'identity', 'lambda_conventions'): {'rtol': 1.0e-2},
            ('variants',): [{'id': 'tm_own', 'shape_source': 'own'}],
            ('reporting', 'systematics'): [{'id': 'shape', 'variants': ['tm_own']}]}


def r1_case(p7x, tmp, name, *, cross_fs=None, source_fs=None, fs_mesh=None, edits=None):
    """The TRIGA R1 layout on the synthetic exports (P5): an R1 primary and
    the cross mesh A (pooled shapes, the default cross policy)."""
    e = dict(R1_EDITS)
    e[('reporting', 'cross_mesh')] = {'id': 'A', 'mesh': 'A', 'modes': ['nu', 'src'],
                                      'detectors': ['births', 'production'],
                                      'operator': {'shape_source': 'pooled'},
                                      'floor': {'eps_rel': 2.0e-2}}
    if cross_fs is not None:
        e[('reporting', 'cross_mesh')]['fixed_source'] = cross_fs
    e[('source', 'fixed_source')] = _DEL if source_fs is None else source_fs
    e.update(edits or {})
    return P5.p5x_case(p7x, tmp, name=name, mesh='R1', fs_mesh=None, edits=e)


@pytest.mark.parametrize('form', ['single', 'set'])
def test_cross_binding_equals_the_p5_binding_on_the_cross_mesh(p7x, form):
    """An R1 primary with the CE kernel a1 (or the set {a1, a2, a3}) bound on
    the cross mesh A through reporting.cross_mesh.fixed_source equals the P5
    form (source.fixed_source with mesh A) bitwise: every npz array but the
    hashes, every gate (the no-kernel share is the cross binding's), the
    cross-mesh record but the binding note. The primary is two_moment in
    both (no per-kernel evaluation: the set is not on the primary's mesh);
    physics_sha256 differs (the P5 form's binding is a source input)."""
    if form == 'single':
        cfs, sfs = _pin(p7x, 'a1'), _pin(p7x, 'a1', mesh='A')
    else:
        cfs, sfs = _set_block(p7x, 'ksA', A_SET), _set_block(p7x, 'ksA', A_SET, mesh='A')
    rc, man, z = _cached(p7x, f'r1_cross_{form}', lambda t: r1_case(
        p7x, t, f'r1_cross_{form}', cross_fs=cfs))
    rc0, man0, z0 = _cached(p7x, f'r1_p5form_{form}', lambda t: r1_case(
        p7x, t, f'r1_p5form_{form}', source_fs=sfs))
    assert rc == rc0 == 0, (man and man['verification']['gates'],
                            man0 and man0['verification']['gates'])
    assert set(z) == set(z0)
    differ = sorted(k for k in z if z[k].tobytes() != z0[k].tobytes() or z[k].shape != z0[k].shape)
    assert set(differ) <= {'case_sha256', 'physics_sha256'}, differ
    assert {r['kernel_policy'] for r in man['kernel_policy']['primary']} == {'two_moment'}
    assert man['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    g, g0 = man['verification']['gates'], man0['verification']['gates']
    for name in g0:
        if name != 'no_kernel_share':
            assert g[name] == g0[name], name
    assert g['no_kernel_share']['per_replica'] == g0['no_kernel_share']['per_replica']
    assert g['no_kernel_share']['binding_mesh'] == g0['no_kernel_share']['binding_mesh'] == 'A'
    assert g['no_kernel_share']['max'] == g0['no_kernel_share']['max']
    cm, cm0 = man['reporting']['cross_mesh'], man0['reporting']['cross_mesh']
    assert {k: v for k, v in cm.items() if k != 'fixed_source'} == cm0
    assert cm['fixed_source']['kernel_set'] == (None if form == 'single'
                                                else ['ka1', 'ka2', 'ka3'])
    assert not {k for k in z if k.startswith('kernel_set')}
    assert man['inputs']['cross_mesh_fixed_source']['binding'] == \
        man0['inputs']['fixed_source']['binding']
    assert man['inputs']['fixed_source'] is None
    assert man['inputs']['cross_mesh_fixed_source']['fallback_sensitivity'] == \
        man0['fallback_sensitivity']
    # the top level points at it (the only binding is the cross binding; 0726b2a)
    assert isinstance(man['fallback_sensitivity'], str) and \
        'inputs.cross_mesh_fixed_source.fallback_sensitivity' in man['fallback_sensitivity']
    assert g['no_kernel_share']['binding'].startswith('reporting.cross_mesh.fixed_source')
    assert man['physics_sha256'] != man0['physics_sha256']
    # the rest of the manifest: equal but for the run record and the binding's place
    assert set(man) == set(man0)
    assert {k for k in man if man[k] != man0[k]} <= RUN_RECORD | {
        'case_name', 'case_sha256', 'physics_sha256', 'fallback_sensitivity', 'inputs',
        'reporting', 'verification'}
    assert {k: v for k, v in man['reporting'].items() if k != 'cross_mesh'} == \
        {k: v for k, v in man0['reporting'].items() if k != 'cross_mesh'}


# the R1 primary of the P7c layout: binned with an R1 binding (the kernel check back)
P7C_EDITS = {('operator',): {'grouping': 'pooled', 'shape_source': 'pooled'},
             ('verification', 'identity', 'kernel_check'): copy.deepcopy(
                 P5.SYN_IDENTITY['kernel_check']),
             ('variants',): [{'id': 'tm_own', 'kernel_policy': 'two_moment',
                              'shape_source': 'own'}]}


def test_p7c_layout_r1_set_on_the_source_mesh_and_an_a_set_on_the_cross_mesh(p7x, opened):
    """The P7c layout: an R1 primary with the CE set {r1, r2} on R1 (binned,
    per-kernel evaluation and the kernel term on R1) and the CE set {a1,
    a2, a3} on the cross mesh A: exit 0; the cross-mesh K is the library A
    cross mesh with the pooled A set; kernel_set_K the R1 primary with each
    R1 kernel alone; the band carries se_ker of the two R1 kernels,
    |Kbar_1 - Kbar_2| / 2; the cross set's no-kernel share is its pooled
    support's (0), with a2's own share (> 0) reported per kernel."""
    rc, man, z = _cached(p7x, 'p7c', lambda t: r1_case(
        p7x, t, 'p7c', source_fs=_set_block(p7x, 'ksR1', R1_SET),
        cross_fs=_set_block(p7x, 'ksA', A_SET), edits=P7C_EDITS))
    assert rc == 0, man and {k: (v['pass'], v.get('max')) for k, v in
                             man['verification']['gates'].items()}
    case = _case_of(p7x, 'p7c')
    assert case['operator']['kernel_policy'] == 'binned_moment>two_moment'
    cm = case['reporting']['cross_mesh']
    modes, dets = _modes_dets(case, cm['modes'], cm['detectors'])
    b = _bind(opened, [opened['ce'][k] for k in A_SET], mesh='A', ids=['ka1', 'ka2', 'ka3'])
    assert _relmax(z['cross_mesh_K'], _lib_K(opened, 'A', b, cm['operator'], z['omega'],
                                             modes, dets)) <= 1e-14
    pm, pd = _modes_dets(case, list(z['mode_ids']), list(z['detector_ids']))
    per = np.array([_lib_K(opened, 'R1', validate.bind_fixed_source(
        opened['ce'][k], opened['reps'], gate_records=opened['gates'], mesh='R1'),
        case['operator'], z['omega'], pm, pd) for k in R1_SET])
    assert list(z['kernel_set_ids']) == ['kr1', 'kr2']
    assert _relmax(z['kernel_set_K'], per) <= 1e-14
    kbar = per.mean(axis=1)
    want = np.abs(kbar[0] - kbar[1]) / 2
    assert np.all(np.abs(z['stats_band_se_ker'] - want) <= 1e-14 * want)
    nkx = man['verification']['gates']['no_kernel_share']['cross_mesh']
    assert nkx['binding_mesh'] == 'A'
    # REV-6d79609-01: the cross set is judged on its pooled support (a1 | a2 | a3
    # tallies every element: share 0, recomputed here), never on one member's own
    # share (a2 lacks element (10, 10): its own share > 0 is reported per kernel)
    want_x = _shares_here(p7x, opened, 'A', A_SET)
    assert max(want_x.values()) == 0.0
    assert nkx['max'] == 0.0 and set(nkx['per_replica'].values()) == {0.0}
    own = {k: _shares_here(p7x, opened, 'A', (k[1:],)) for k in ('ka1', 'ka2', 'ka3')}
    assert min(own['ka2'].values()) > 0.0
    for kid, shares in own.items():
        assert nkx['per_kernel'][kid] == pytest.approx(shares, rel=1e-12, abs=1e-300), kid


def test_p7c_layout_cross_share_is_pooled_whichever_member_comes_first(p7x, opened):
    """REV-6d79609-01 (mutant V22b: the cross set's share read from one
    member): the P7c layout with the cross set ordered (a2, a1, a3), so its
    first member is the one without element (10, 10). The gated cross share
    is the pooled support's, 0 per replica (recomputed here), while a2's own
    share (> 0, reported per kernel) and a1's, a3's (0) are each kernel's;
    the gate's max is the source set's (0 on R1)."""
    rc, man, z = _cached(p7x, 'p7c_a2_first', lambda t: r1_case(
        p7x, t, 'p7c_a2_first', source_fs=_set_block(p7x, 'ksR1', R1_SET),
        cross_fs=_set_block(p7x, 'ksA', ('a2', 'a1', 'a3')), edits=P7C_EDITS))
    assert rc == 0
    nk = man['verification']['gates']['no_kernel_share']
    nkx = nk['cross_mesh']
    assert [k['id'] for k in man['inputs']['cross_mesh_fixed_source']['kernel_set']] == [
        'ka2', 'ka1', 'ka3']                       # the set order: a2 first
    assert set(nkx['per_kernel']) == {'ka1', 'ka2', 'ka3'}
    assert max(_shares_here(p7x, opened, 'A', ('a2', 'a1', 'a3')).values()) == 0.0
    assert nkx['max'] == 0.0 and set(nkx['per_replica'].values()) == {0.0}
    own = _shares_here(p7x, opened, 'A', ('a2',))
    assert min(own.values()) > 0.0
    assert nkx['per_kernel']['ka2'] == pytest.approx(own, rel=1e-12, abs=1e-300)
    assert nk['max'] == max(max(nk['per_replica'].values()), 0.0)


def test_source_set_share_is_pooled_whichever_member_comes_first(p7x, opened):
    """The source-side twin of V22b (my mutant S3: the source set's share
    read from its first member): the mesh-A case with the source set ordered
    (a2, a1, a3). The gated share is the pooled support's, 0 per replica
    (recomputed here); a2's own share (> 0) is reported per kernel."""
    rc, man, z = _cached(p7x, 'ks_a2_first', lambda t: ks_case(
        p7x, t, 'ks_a2_first',
        edits={('source', 'fixed_source'): _set_block(p7x, 'ksA', ('a2', 'a1', 'a3'))}))
    assert rc == 0
    assert [k['id'] for k in man['inputs']['fixed_source']['kernel_set']] == [
        'ka2', 'ka1', 'ka3']
    nk = man['verification']['gates']['no_kernel_share']
    assert nk['binding_mesh'] == 'A'
    assert max(_shares_here(p7x, opened, 'A', ('a2', 'a1', 'a3')).values()) == 0.0
    assert set(nk['per_replica'].values()) == {0.0}
    own = _shares_here(p7x, opened, 'A', ('a2',))
    assert min(own.values()) > 0.0
    assert nk['per_kernel']['ka2'] == pytest.approx(own, rel=1e-12, abs=1e-300)


# ======================== the no-kernel share gate: the maximum over both bindings

# verification.identity.no_kernel_share_max below the bind's fixed 1e-3: a share
# between the two limits passes the bind and fails the gate (exit 1, not 2)
NKS_MAX = 2.0e-4
_NKS = ('verification', 'identity', 'no_kernel_share_max')
# id: (the source binding (mesh, CE kernels) or None, the cross binding, the part
# whose share is positive; the other part's share is 0)
NKS_CASES = {
    'cross_set_decides': (('R1', R1_SET), ('A', ('a2', 'a4')), 'cross'),
    'source_decides': (('A', ('a2',)), ('R1', R1_SET), 'source'),
    'cross_only': (None, ('A', ('a2',)), 'cross'),
}


def _nks_case(p7x, tmp, cid):
    """cross_set_decides: the P7c layout (R1 primary with the set {r1, r2})
    with the cross set {a2, a4} on A (both without element (10, 10));
    source_decides: the A primary with the single kernel a2 and the cross
    set {r1, r2} on R1; cross_only: the R1 primary (two_moment, no source
    binding) with the single cross kernel a2 on A. no_kernel_share_max =
    NKS_MAX in each."""
    lim = {_NKS: NKS_MAX}
    if cid == 'cross_set_decides':
        return r1_case(p7x, tmp, cid, source_fs=_set_block(p7x, 'ksR1', R1_SET),
                       cross_fs=_set_block(p7x, 'kxA', ('a2', 'a4')), edits={**P7C_EDITS, **lim})
    if cid == 'source_decides':
        return ks_case(p7x, tmp, cid, source='single',
                       edits={('source', 'fixed_source'): _pin(p7x, 'a2'), **lim})
    return r1_case(p7x, tmp, cid, cross_fs=_pin(p7x, 'a2'), edits=lim)


def _shares_here(p7x, opened, mesh, keys):
    """Per replica: the share of replica production (M0 on ``mesh``) in
    elements that no kernel of ``keys`` tallies (pooled support from the
    kernels' raw npz M0), computed here."""
    sup = None
    for k in keys:
        s_k = P1.load_npz(p7x['ce'][k].npz)['M_mean'][0] > 0
        sup = s_k if sup is None else (sup | s_k)
    return {r.label: _support_share(np.asarray(r.load('nu_fission_mom', mesh)[0]), sup)[0]
            for r in opened['reps']}


@pytest.mark.parametrize('cid', sorted(NKS_CASES))
def test_no_kernel_share_gate_is_the_maximum_over_both_bindings(p7x, opened, cid):
    """REV-ad7cb72-02. With a gate limit (no_kernel_share_max = 2e-4) below
    the bind's fixed 1e-3, a binding whose share lies between the two (a2's
    element (10, 10): 4.5e-4 to 8.7e-4 of the replicas' production) is
    bound and fails the gate: exit 1, no_kernel_share the only failing gate.
    The gate's max is the maximum over both bindings, whichever decides:
    the cross binding (a set, beside a source set with share 0), the source
    binding (beside a cross set with share 0), or the cross binding alone
    (no source binding). Every share is recomputed here from the replicas'
    M0 and the kernels' npz; each binding record passed its own 1e-3. The
    top-level fallback_sensitivity is the source binding's record, or with
    the cross binding alone a pointer at inputs.cross_mesh_fixed_source."""
    src, cx, decides = NKS_CASES[cid]
    rc, man, z = _cached(p7x, f'nks_{cid}', lambda t: _nks_case(p7x, t, cid))
    g = man['verification']['gates']
    assert rc == 1 and man['verification_passed'] is False, {k: v['pass'] for k, v in g.items()}
    assert [n for n, v in g.items() if not v['pass']] == ['no_kernel_share']
    nk = g['no_kernel_share']
    want_cx = _shares_here(p7x, opened, *cx)
    want_src = _shares_here(p7x, opened, *src) if src else None
    part = {'cross': want_cx, 'source': want_src}
    assert max(part[decides].values()) > 2 * NKS_MAX
    assert max(part[decides].values()) < 0.9 * validate.NO_KERNEL_SHARE_MAX
    if src is not None:
        other = part['source' if decides == 'cross' else 'cross']
        assert max(other.values()) == 0.0
    main = want_src if src is not None else want_cx
    assert set(nk['per_replica']) == set(main)
    for lab, v in main.items():
        assert nk['per_replica'][lab] == pytest.approx(v, rel=1e-15, abs=0)
    if src is not None:
        assert nk['binding_mesh'] == src[0] and nk['cross_mesh']['binding_mesh'] == cx[0]
        for lab, v in want_cx.items():
            assert nk['cross_mesh']['per_replica'][lab] == pytest.approx(v, rel=1e-15, abs=0)
        assert nk['cross_mesh']['max'] == pytest.approx(max(want_cx.values()), rel=1e-15, abs=0)
        want = max(max(want_src.values()), max(want_cx.values()))
    else:
        assert 'cross_mesh' not in nk and nk['binding_mesh'] == cx[0]
        assert nk['binding'].startswith('reporting.cross_mesh.fixed_source')
        want = max(want_cx.values())
    # the top-level fallback record: the source binding's; with the cross binding
    # alone, a pointer at that binding's record (REV-79aca6a-01, 0726b2a)
    top = man['fallback_sensitivity']
    assert isinstance(man['inputs']['cross_mesh_fixed_source']['fallback_sensitivity'], dict)
    if src is not None:
        assert isinstance(top, dict) and 'omega_grid' in top
    else:
        assert isinstance(top, str) and \
            'inputs.cross_mesh_fixed_source.fallback_sensitivity' in top
    assert nk['max'] == pytest.approx(want, rel=1e-15, abs=0)
    assert nk['max'] == pytest.approx(max(part[decides].values()), rel=1e-15, abs=0)
    assert nk['limit'] == NKS_MAX and nk['pass'] is False
    # the bind accepted both bindings (its own fixed limit)
    bound = [k for k in ('fixed_source', 'cross_mesh_fixed_source') if man['inputs'].get(k)]
    assert bound == (['fixed_source', 'cross_mesh_fixed_source'] if src is not None
                     else ['cross_mesh_fixed_source'])
    for key in bound:
        rec = man['inputs'][key]['binding']
        assert rec['refused'] is False
        assert rec['checks']['no_kernel_share']['status'] == 'pass'
        assert rec['checks']['no_kernel_share']['limits']['max'] == validate.NO_KERNEL_SHARE_MAX


def test_set_binding_refusal_in_run_tfm_exits_2(p7x, tmp_path, capsys):
    """A kernel set that breaks an independence rule (two kernels of one
    seed) is refused when bound: run_tfm exits 2 and writes no manifest; so
    does a cross set that does (refused on the cross mesh)."""
    p7x['ce']['dup'] = make_ce(p7x['tmp'], name='dup_seed_run', seed=701, wiggle=0.05,
                               statepoint=_sha('another statepoint of seed 701'))
    p7x['ce']['dupr'] = make_ce(p7x['tmp'], key='R1', name='dup_seed_run_r1', seed=701,
                                wiggle=0.05, statepoint=_sha('another R1 statepoint of 701'))
    try:
        for name, edit in (
                ('src', {('source', 'fixed_source'): _set_block(p7x, 'ksA', ('a1', 'dup'))}),
                ('cross', {('reporting', 'cross_mesh', 'fixed_source'):
                           _set_block(p7x, 'ksR1', ('r1', 'dupr'))})):
            case = ks_case(p7x, tmp_path, f'bad_{name}', edits=edit)
            out = tmp_path / f'out_{name}'
            assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2, name
            assert not (out / 'manifest.json').exists()
            err = capsys.readouterr().err
            assert 'kernel_set_distinct' in err and 'seeds not distinct' in err, (name, err)
    finally:
        p7x['ce'].pop('dup')
        p7x['ce'].pop('dupr')


# ================================================ backward compatibility (C4, C5)

def _run_tree(src_root, case, out, refine=True):
    """run_tfm by the package at src_root in a child; refine=False: this
    tree with the P8a Perron refinement switched off (p8a_refine)."""
    env = dict(_git_env(), PYTHONPATH=str(src_root))
    p = subprocess.run(run_tfm_argv(refine) + [str(case), '--output-dir', str(out)],
                       cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900)
    man = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() \
        else None
    z = dict(np.load(out / 'tfm_kernel.npz')) if (out / 'tfm_kernel.npz').exists() else None
    return p.returncode, man, z, p.stderr


def _same_arrays(z_old, z_new):
    """The npz keys whose arrays are not bitwise equal (dtype, shape, bytes)."""
    assert set(z_old) == set(z_new)
    return sorted(k for k in z_old if not (z_old[k].dtype == z_new[k].dtype
                                           and z_old[k].shape == z_new[k].shape
                                           and z_old[k].tobytes() == z_new[k].tobytes()))


def _single_binding_cases(p7x, tmp):
    """The single-binding cases of C5 under ``tmp``: the P5 synthetic A case
    (the P2 kernel on A, R1 two_moment), the R1 layout (the P2 kernel on
    the cross mesh A), the A case with one CE kernel, and the V5 case."""
    return {
        'p5_a': P5.p5x_case(p7x, tmp, name='p5_a'),
        'p5_r1': r1_case(p7x, tmp, 'p5_r1', source_fs=dict(
            _pin(p7x, 'a1'), id='fs', path=str(p7x['fs'].root),
            sha256=P1.sha256(p7x['fs'].npz), mesh='A')),
        'ce_single': ks_case(p7x, tmp, 'ce_single', source='single', cross=None),
        'v5': ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'}


# manifest records of the environment (git context, threads, versions, host),
# not of the computation
_ENV_RECORDS = ('repo', 'threads', 'dependency_versions', 'platform', 'python_version')


def _layout(man, z, p7x, tmp):
    """sha256 of a run's layout: every npz key with its dtype and shape, and
    every manifest key path (dict keys, recursively; the environment records
    left out; the absolute paths of the synthetic exports, the case
    directory and the checkout written as placeholders, longest first)."""
    roots = set()
    for tag, base in (('<p7x>', p7x['tmp']), ('<case>', tmp), ('<root>', ROOT)):
        roots |= {(str(Path(base)), tag), (str(Path(base).resolve()), tag)}
    roots = sorted(roots, key=lambda x: -len(x[0]))

    def norm(k):
        k = str(k)
        for r, tag in roots:
            k = k.replace(r, tag)
        return k

    def paths(x, pre):
        if isinstance(x, dict):
            for k, v in x.items():
                kp = pre + (norm(k),)
                yield kp
                yield from paths(v, kp)
    keys = sorted(paths({k: v for k, v in man.items() if k not in _ENV_RECORDS}, ()))
    arrays = sorted((k, str(v.dtype), list(v.shape)) for k, v in z.items())
    return hashlib.sha256(json.dumps([keys, arrays]).encode()).hexdigest()


# TASK-20261121-03 P3-Mf (owner 2026-11-24, 'Check ignores noisy bins'): the
# transposition check records its judged-column rule ('relative_error_max',
# 'judged_column_rule' under limits) and, per mesh, the judged and excluded
# columns of each ratio ('judged'); run_tfm embeds the check records of every
# export in its manifest, so these are the only manifest keys P3-Mf adds.
P3MF_LIMIT_KEYS = ('relative_error_max', 'judged_column_rule')


def _is_transposition(x) -> bool:
    return (isinstance(x, dict) and isinstance(x.get('limits'), dict)
            and 'production_per_birth_limit' in x['limits'] and 'values' in x)


def strip_p3mf(obj, whole=False):
    """A copy of a manifest without the P3-Mf keys of its transposition
    check records (P3MF_LIMIT_KEYS and every mesh's 'judged'); whole=True:
    without those records (compared on their own by _same_transposition)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == 'transposition' and _is_transposition(v):
                if whole:
                    continue
                v = dict(v, limits={a: b for a, b in v['limits'].items()
                                    if a not in P3MF_LIMIT_KEYS},
                         values={m: ({a: b for a, b in mv.items() if a != 'judged'}
                                     if isinstance(mv, dict) else mv)
                                 for m, mv in v['values'].items()})
            out[k] = strip_p3mf(v, whole)
        return out
    if isinstance(obj, list):
        return [strip_p3mf(v, whole) for v in obj]
    return obj


def transposition_records(obj, path=()):
    """Every transposition check record of a manifest, with its key path."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'transposition' and _is_transposition(v):
                out.append((path + (k,), v))
            else:
                out += transposition_records(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += transposition_records(v, path + (i,))
    return out


def _p3mf_records_hold(man):
    """The P3-Mf keys of each transposition record: the 0.2 limit, a judged
    record per mesh and ratio, and (in these well-resolved synthetic cases)
    every active column judged."""
    recs = transposition_records(man)
    for path, r in recs:
        assert r['limits']['relative_error_max'] == 0.2, path
        assert 'quadrature' in r['limits']['judged_column_rule'], path
        for m, v in r['values'].items():
            for ratio, j in v['judged'].items():
                assert j['excluded']['columns'] == [], (path, m, ratio)
                assert j['n_judged_columns'] == v['n_active_columns'], (path, m, ratio)
    return recs


def _same_transposition(old, new):
    """The pre-P3-Mf tree's transposition records against this tree's, P3-Mf
    keys stripped: same status and values, absorption_collision bitwise like
    every other value since b80d46a4 (P3-Mf sums the born-type absorption over
    (born type, dest) in one call, born type first, REV-0e6f8bd-01)."""
    ro, rn = transposition_records(old), transposition_records(strip_p3mf(new))
    assert [p for p, _ in ro] == [p for p, _ in rn]
    for (path, a), (_, b) in zip(ro, rn):
        assert (a['status'], a['refusal'], a['limits']) == (b['status'], b['refusal'],
                                                           b['limits']), path
        assert set(a['values']) == set(b['values']), path
        assert a['values'] == b['values'], path
    return len(ro)


# the layouts written by the tree before P7b3 (git archive c57c81b), derived
# by running it on these cases; re-derived by the git-backed test below
LAYOUT_PRE_P7B3 = {
    'p5_a': 'c6b4085e067c9a3814cbb11a9bd21092ea7ad45f8d00e85b1c7ab4c3b411df6f',
    'p5_r1': '4725767d13c8133d9fed2b03d70d27cc9e7cd80461dd824e66d43eb382ff6d9e',
    'ce_single': '8e7f30158e4d8134fc3e280f955448f72602fb8ea2cff879234e75e567549337',
    'v5': 'd83ad4299f0c8106e9b9c1d0ec7ed97b256305b0d4d8854f815e9d078c911897'}


def test_single_binding_runs_keep_the_pre_p7b3_layout(p7x, tmp_path):
    """C5, the CI variant (REV-ad7cb72-03): CI's depth-1 checkout has no
    c57c81b, so the bitwise comparison below skips there. Without git, the
    single-binding cases run by this tree write exactly the layout that the
    tree before P7b3 writes: the same npz keys, dtypes and shapes, and the
    same manifest key paths (pinned digests, derived from c57c81b's output
    and checked against it by the git-backed test whenever that commit is
    present). Values are not compared here: the P5 module recomputes the P5
    path's values in CI; the bitwise claim needs the old tree (git).

    Retargeted at TASK-20261012-04 P8a (Q40): P8a adds a 'refine' record
    to every TFMOperator Perron info dict (DB3); the layout is taken
    without those records, which hold exactly the card's keys, one per
    Perron info of an operator, and are the only addition.

    Retargeted at TASK-20261121-03 P3-Mf (owner 2026-11-24): the
    transposition check records of the embedded export checks gain the
    judged-column keys (P3MF_LIMIT_KEYS, 'judged'); the layout is taken
    without them (strip_p3mf), and they are checked on their own: limit
    0.2 and every active column judged in these well-resolved cases."""
    cases = _single_binding_cases(p7x, tmp_path)
    n_tr = 0
    for name, case in cases.items():
        rc, man, z = _run(case, tmp_path / f'{name}_out')
        assert rc == 0, name
        assert _layout(strip_p3mf(strip_refine(man)), z, p7x, tmp_path) == \
            LAYOUT_PRE_P7B3[name], name
        n_tr += len(_p3mf_records_hold(man))
        recs = refine_records(man)
        assert recs and all(set(r) == REFINE_KEYS and r['steps'] == 1 for _, r in recs), name
        assert not {k for k in z if k.startswith(('kernel_set', 'stats_band_kernel'))
                    or 'se_ker' in k}, name
        assert 'cross_mesh_fixed_source' not in (man.get('inputs') or {}), name
    assert n_tr > 0         # the export cases embed transposition records


@pytest.mark.skipif(not P5._git_has(PRE_P7B3), reason=f'commit {PRE_P7B3} not in this '
                                                      'repository (shallow CI checkout)')
def test_single_binding_runs_are_bitwise_those_of_the_pre_p7b3_tree(p7x, tmp_path):
    """The single-binding form is the P5 path: the P5 synthetic A case (the
    P2 kernel on A, R1 two_moment), the R1 layout (the P2 kernel on the
    cross mesh A), the A case with one CE kernel and the V5 case, run by
    this tree and by the tree before P7b3 (git archive c57c81b; one
    environment): every npz array bitwise equal except source_sha256 (the
    package source hash), the manifests equal except that hash, the run
    record and the git context (the archived tree is not a checkout), and
    msrnoise_version (the package version; owner 2026-12-04, "Mask
    msrnoise_version").

    Retargeted at TASK-20261012-04 P8a (Q40): the claim is checked on this
    tree with P8a's Perron refinement switched off (p8a_refine), bit for
    bit as before; this tree as shipped is held to the card's U2 bounds
    against that run, with the gate verdicts unchanged and the manifests
    equal but P8a's 'refine' records and the values they move.

    Retargeted at TASK-20261121-03 P3-Mf (owner 2026-11-24): the arrays
    stay bitwise; the manifests are compared without the P3-Mf keys of the
    transposition records (strip_p3mf), and those records are compared on
    their own (_same_transposition: same status and values,
    absorption_collision bitwise since b80d46a4 (born type first, then dest),
    every active column judged)."""
    old = _old_tree(tmp_path, PRE_P7B3)
    cases = _single_binding_cases(p7x, tmp_path)
    n_tr = 0
    for name, case in cases.items():
        rc_o, man_o, z_o, err_o = _run_tree(old / 'src', case, tmp_path / f'{name}_old')
        rc_n, man_n, z_n, err_n = _run_tree(PYPATH, case, tmp_path / f'{name}_new',
                                            refine=False)
        rc_r, man_r, z_r, err_r = _run_tree(PYPATH, case, tmp_path / f'{name}_refined')
        assert rc_r == 0, (name, err_r)
        u2_arrays(z_r, z_n, n_omega=z_n['omega'].size)
        assert gate_verdicts(man_r) == gate_verdicts(man_n), name
        assert set(man_r) == set(man_n) and \
            _layout(strip_p3mf(strip_refine(man_r)), z_r, p7x, tmp_path) == \
            LAYOUT_PRE_P7B3[name], name
        assert rc_o == rc_n == 0, (name, err_o, err_n)
        # the pinned layout of the CI (no git) variant is that of the old tree
        assert _layout(man_o, z_o, p7x, tmp_path) == LAYOUT_PRE_P7B3[name], name
        assert _same_arrays(z_o, z_n) == ['source_sha256'], name
        assert set(man_o) == set(man_n), name
        _p3mf_records_hold(man_n)
        n_tr += _same_transposition(man_o, man_n)
        man_o, man_n = strip_p3mf(man_o, whole=True), strip_p3mf(man_n, whole=True)
        differ = {k for k in man_o if man_o[k] != man_n[k]}
        # repo: the archived tree is not this checkout (its git context is not recorded);
        # msrnoise_version: the package version, masked (owner 2026-12-04, "Mask msrnoise_version")
        assert differ <= RUN_RECORD | {'source_sha256', 'repo', 'msrnoise_version'}, (name, differ)
        assert 'source_sha256' in differ
        assert man_o['case_sha256'] == man_n['case_sha256']
        assert man_o['physics_sha256'] == man_n['physics_sha256']
    assert n_tr > 0


# ================================ the TFM-C P7 CE producer (registered at 702cac3)

def _tool(name):
    return _load(f'{name}_for_tfm_c_p7b3', ROOT / 'tools' / f'{name}.py')


def test_ce_producer_registry_entry_matches_the_tool():
    """('TFM-C P7', 'ce fixed-source kernel', 1) is registered as a
    fixed-source kernel (time moments, no born types) with the file names,
    std suffix, run tool and run spec that tools/tfm_c.py fixed-source
    writes; the package's copies of the tool's strings (normalization basis,
    energy mode, mesh keys) equal the tool's and the literal copies here;
    the neighbouring triples stay unknown. Version 2 (TFM-C P7b4 D1, the
    kernel of the build of record) is registered as a producer of its own
    with the version-1 layout (tests/test_tfm_c_p7b4.py); version 1 is still
    looked up as the P7 producer."""
    tc = _tool('tfm_c')
    p = tfm.lookup_producer({'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                             'artifact_schema_version': 1})
    assert p is readers.TFM_C_CE_FIXED_SOURCE and p.key == CE_KEY
    assert (tc.CE_PHASE, tc.KIND_CE_FS, tc.ARTIFACT_SCHEMA_VERSION) == CE_KEY
    assert (p.manifest_name, p.npz_name, p.h5_name, p.std_suffix) == (
        tc.MANIFEST, tc.CE_FS_NPZ, None, '_std') == ('manifest.json', CE_NPZ, None, '_std')
    assert (p.role, p.time_moments, p.born_type) == ('fixed_source', True, False)
    assert p.run_tool == tc.CE_RUN_TOOL == CE_RUN_TOOL
    assert p.spec_name == tc.CE_SPEC == CE_SPEC
    assert p not in readers.MG_PRODUCERS
    assert readers.TFM_C_CE_FS_NORMALIZATION == tc.CE_FS_NORMALIZATION == CE_NORM
    assert readers.TFM_C_CE_ENERGY_MODE == CE_ENERGY
    assert readers.TFM_C_CE_MESH_KEYS == tc.CE_MESH_KEYS == ('A', 'R1')
    assert readers.FS_LAYOUT == tc.FS_LAYOUT == P1.FS_LAYOUT
    assert readers.FS_CONVENTION == tc.FS_CONVENTION == P1.FS_CONVENTION
    assert 'source.h5' in tc.CE_RUN_INPUTS and 'tallies.xml' in tc.CE_RUN_INPUTS
    p2 = tfm.lookup_producer({'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                              'artifact_schema_version': 2})
    assert p2 is readers.TFM_C_CE_FIXED_SOURCE_V2 and p2 is not p
    assert p2.key == (CE_KEY[0], CE_KEY[1], 2) and tc.CE_SPEC_VERSION == 2
    assert (p2.manifest_name, p2.npz_name, p2.h5_name, p2.std_suffix, p2.role, p2.time_moments,
            p2.born_type, p2.run_tool, p2.spec_name) == (
        p.manifest_name, p.npz_name, p.h5_name, p.std_suffix, p.role, p.time_moments,
        p.born_type, p.run_tool, p.spec_name)
    for bad in ({'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 3},
                {'phase': 'TFM-C P7', 'kind': 'ce eigenvalue export', 'artifact_schema_version': 1},
                {'phase': 'TFM-C P6', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 1}):
        with pytest.raises(TFMDataError, match='unknown producer'):
            tfm.lookup_producer(bad)


def test_ce_kernel_fields_mesh_key_and_refusals(tmp_path):
    """The CE kernel's fields are the P2 kernel's unprefixed keys plus the
    mesh corners, on its mesh_key; a mesh_key that is not one declared mesh,
    or not A or R1, is refused; so are a changed normalization basis or
    energy mode (fixed strings), a run_info of another tool (provenance
    chain), npz corners that differ from the manifest mesh (layout); the
    kernel is not a kinetics source; a missing run spec leaves the chain
    unverified (a warning)."""
    k = make_ce(tmp_path, key='R1', name='fields')
    ds = _open(k)
    assert readers.fixed_source_mesh(ds.producer, k.m()) == 'R1'
    got = {(f.name, f.mesh): f.key(f.stats[0]) for f in ds.field_list()}
    assert got == {('nu_fission_time', 'R1'): 'A_mean', ('nu_fission_mom', 'R1'): 'M_mean',
                   ('nu_fission_time_global', None): 'hist_B_mean',
                   ('nu_fission_mom_global', None): 'global_moments_mean',
                   ('nu_fission_time_mom_global', None): 'time_bin_moments_B_mean',
                   ('time_edges', 'R1'): 'edges_A_s', ('time_global_edges', None): 'edges_B_s',
                   ('mesh_dims', 'R1'): 'mesh_dims', ('mesh_lower_left', 'R1'): 'mesh_lower_left',
                   ('mesh_upper_right', 'R1'): 'mesh_upper_right'}
    with pytest.raises(TFMDataError):
        tfm.require_kinetics(ds)
    for name, edit in (('key_r2', lambda m: m.update(mesh_key='R2')),
                       ('key_b1', lambda m: (m.update(mesh_key='B1'),
                                             m.__setitem__('meshes', {'B1': m['meshes']['R1']}))),
                       ('two_meshes', lambda m: m['meshes'].__setitem__('A', m['meshes']['R1']))):
        e = make_ce(tmp_path, key='R1', name=f'mk_{name}')
        e.edit(edit)
        with pytest.raises(TFMDataError):
            _open(e)
    for name, edit, check in (
            ('norm', lambda e: e.edit(lambda m: m.update(normalization_basis='per watt')),
             'fixed_strings'),
            ('energy', lambda e: e.edit(lambda m: m.update(energy_mode='multi-group')),
             'fixed_strings'),
            ('tool', lambda e: e.edit_run(lambda r: r.update(tool='tfm_c mg-run')),
             'provenance_chain'),
            ('corners', lambda e: _rewrite_ce(e, lambda a: a.__setitem__(
                'mesh_lower_left', a['mesh_lower_left'] - 1.0)), 'layout')):
        e = make_ce(tmp_path, key='A', name=f'bad_{name}')
        edit(e)
        ds = _open(e, strict=False)
        assert check in ds.checks.refusals, (name, ds.checks.refusals)
    e = make_ce(tmp_path, key='A', name='no_spec')
    (e.run / CE_SPEC).unlink()
    ds = _open(e)
    assert not ds.checks.refused and 'provenance_chain' in ds.checks.warnings
    assert ds.provenance['chain_verified'] is False


# ================================================ real data (skip if absent)

REAL = P5.REAL
P7_RUNS = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-06' / 'p7-r1'
P7B3_RUNS = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-06' / 'p7b3-r1'
REPROV = None if REAL is None else REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'reprov'
COMMIT_P7B3 = '79aca6a'


def _real_paths(*paths):
    if REAL is None or not all(p is not None and readable(p) for p in paths):
        pytest.skip('real TFM exports / runs not present or unreadable (00runs)')


def _real_kernel(seed, key):
    """The P7 CE kernel export of ``seed`` on mesh ``key`` (None without
    00runs: _real_paths then skips)."""
    return None if P7_RUNS is None else P7_RUNS / f'fs_seed{seed}' / f'export_{key}'


def _open_real_reps():
    _real_paths(REPROV, P7_RUNS)
    paths = [REPROV / f'eig_seed{s}' / 'export' for s in range(1, 6)]
    _real_paths(*paths)
    return [tfm.open_artifact(p) for p in paths]


@pytest.fixture(scope='module')
def real_reps():
    return _open_real_reps()


def test_real_p7_mesh_a_kernels_bind_as_a_set_to_the_reprov_replicas(real_reps):
    """The P7 mesh-A CE kernels of seeds 701 and 702 (same build, source,
    histories and tallies; distinct seeds and statepoints) bind as a set to
    the P3 reprov replicas of seeds 1-5 with no gate record (one build).
    Recomputed here: the pooled kernel is the mean of the two npz arrays (<=
    4 eps), the no-kernel share on the pooled support (0: every element
    with replica production is tallied by 701 or 702), each kernel's own
    share (701: 4.5e-7 at most, 702: 0, the implementer's record)."""
    _real_paths(*(_real_kernel(s, 'A') for s in (701, 702)))
    ks = [tfm.open_artifact(_real_kernel(s, 'A')) for s in (701, 702)]
    assert all(k.key == CE_KEY and not k.checks.refused for k in ks)
    b = validate.bind_fixed_source_set(ks, real_reps, mesh='A', ids=['s701', 's702'],
                                       set_id='p7_A')
    rec = b.record.checks
    assert rec['kernel_set_build']['values']['per_kernel']['s701'] == list(ks[0].build)
    assert rec['kernel_set_distinct']['values']['seeds'] == {'s701': 701, 's702': 702}
    assert rec['kernel_set_histories']['values']['histories'] == {'s701': 43600000,
                                                                  's702': 43600000}
    raw = [P1.load_npz(_real_kernel(s, 'A') / CE_NPZ) for s in (701, 702)]
    for name, key in (('nu_fission_time', 'A'), ('nu_fission_mom', 'M')):
        mean = (raw[0][f'{key}_mean'] + raw[1][f'{key}_mean']) / 2
        assert np.all(np.abs(b.kernel.load(name, 'A') - mean) <= 4 * EPS * np.abs(mean))
    m0k = [np.asarray(r['M_mean'][0]) > 0 for r in raw]
    own = {}
    for r in real_reps:
        m0 = np.asarray(r.load('nu_fission_mom', 'A')[0])
        share, _ = _support_share(m0, m0k[0] | m0k[1])
        assert b.no_kernel_share[r.label] == pytest.approx(share, rel=1e-15, abs=0)
        for i, kid in enumerate(('s701', 's702')):
            own.setdefault(kid, []).append(_support_share(m0, m0k[i])[0])
            assert rec['no_kernel_share']['values']['per_kernel'][kid]['share'][r.label] == \
                pytest.approx(own[kid][-1], rel=1e-15, abs=0)
    assert max(b.no_kernel_share.values()) == 0.0
    assert 0 < max(own['s701']) < 5e-7 and max(own['s702']) == 0.0


def test_real_p7_r1_kernels_are_refused_by_their_own_bounds(real_reps):
    """The P7 R1 CE kernels fail their own P1 moment bounds ((n,xn)
    secondaries whose lifetime clock restarts: card P7 record, worst 0.176
    and 0.578), so a set of them is refused on kernels_validated."""
    _real_paths(_real_kernel(701, 'R1'), _real_kernel(702, 'R1'))
    ks = [tfm.open_artifact(_real_kernel(s, 'R1'), strict=False) for s in (701, 702)]
    worst = [k.checks.checks['kernel_containment']['values']['per_element_edges_A'][
        'worst_violation_rel'] for k in ks]
    assert all(k.checks.status('kernel_containment') != 'pass' for k in ks)
    assert worst[0] == pytest.approx(0.176, abs=5e-4) and worst[1] == pytest.approx(0.578,
                                                                                    abs=5e-4)
    with pytest.raises(TFMDataError) as e:
        validate.bind_fixed_source_set(ks, real_reps, mesh='R1', ids=['s701', 's702'])
    assert _refused_by(e) == ['kernels_validated']


def _tree_hash(root: Path) -> str:
    """The package source hash as run manifests record it (sha256 over the
    sorted .py and .json files of the package: relative path, NUL, bytes,
    NUL), written here."""
    h = hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            h.update(p.relative_to(root).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


REAL_RUNS_OF_RECORD = [('A', ('2026-10-05', 'p5-r6'), ['source_sha256']),
                       ('R1', ('2026-10-04', 'p5-r5'), ['case_sha256', 'source_sha256'])]


@pytest.mark.parametrize('case,old,diff', REAL_RUNS_OF_RECORD)
def test_real_p7b3_runs_of_record_equal_the_p5_runs(case, old, diff, tmp_path):
    """C4 (claims of the runs of record): p7b3-r1/A equals p5-r6/A and
    p7b3-r1/R1 equals p5-r5/R1 array for array except the package source
    hash and, for R1, the case hash (p5-r5 predates the register re-pin;
    the new case hash is that of the P5-era R1 config, P5_ERA_DIGESTS: the
    committed configs changed in P7c2); physics_sha256 and
    every verification record equal; the reporting differs only in the
    register's path (and, R1, its re-pinned sha256); the candidate list is
    equal and nothing is unregistered. The runs carry the source hash of
    the committed P7b3 tree (git archive 79aca6a, when available)."""
    _real_paths(P7B3_RUNS)            # no 00runs (CI): skip before any path is built
    new = P7B3_RUNS / case
    ref = REAL / '00runs' / 'tfm_c' / old[0] / old[1] / case
    _real_paths(new / 'manifest.json', ref / 'manifest.json')
    zn, zo = (dict(np.load(p / 'tfm_kernel.npz')) for p in (new, ref))
    assert _same_arrays(zo, zn) == diff
    mn, mo = (json.loads((p / 'manifest.json').read_text()) for p in (new, ref))
    assert mn['physics_sha256'] == mo['physics_sha256']
    assert mn['verification'] == mo['verification']
    # the case these runs ran: the P5-era config (P5_ERA_DIGESTS; re-derived from
    # P5_ERA when git has it); P7c2 changed both committed TRIGA configs
    assert (mn['case_sha256'], mn['physics_sha256']) == P5_ERA_DIGESTS[case]
    era = _p5_era_config(tmp_path, case)
    if era is not None:
        cfg = config.load_tfm_case(era)
        assert (cfg['sha256'], cfg['physics_sha256']) == P5_ERA_DIGESTS[case]
    if case == 'A':
        assert mn['case_sha256'] == mo['case_sha256']
    rn, ro = mn['reporting'], mo['reporting']
    assert {k: v for k, v in rn.items() if k != 'register'} == \
        {k: v for k, v in ro.items() if k != 'register'}
    regn, rego = rn['register'], ro['register']
    assert {k: v for k, v in regn.items() if k != 'register'} == \
        {k: v for k, v in rego.items() if k != 'register'}
    changed = {k for k in set(regn['register']) | set(rego['register'])
               if regn['register'].get(k) != rego['register'].get(k)}
    assert changed <= {'path', 'sha256'} and ('sha256' in changed) == (case == 'R1')
    assert regn['unregistered'] == [] and regn['n_candidates'] == len(regn['candidates'])
    assert regn['n_candidates'] == {'A': 33, 'R1': 41}[case]
    if P5._git_has(COMMIT_P7B3):
        tree = _old_tree(tmp_path, COMMIT_P7B3)
        assert mn['source_sha256'] == _tree_hash(tree / 'src' / 'msrnoise')


def test_without_00runs_every_real_data_test_skips(monkeypatch, tmp_path):
    """REV-ad7cb72-01: CI's checkout has no 00runs, so the real-data root is
    None there. With this module's real-data roots set to None as in CI,
    the real-data fixture and every real-data test (each parametrization)
    skip before any path is built: pytest.skip, never another exception.
    This runs where the data are present too (a linked worktree, or a clone
    with 00runs), so a guard placed after a path built from a None root
    fails here and not only in CI. Every test_real_* of the module is
    covered (a new one must be added here)."""
    for name in ('REAL', 'P7_RUNS', 'P7B3_RUNS', 'REPROV'):
        monkeypatch.setitem(globals(), name, None)
    calls = {
        'test_real_p7_mesh_a_kernels_bind_as_a_set_to_the_reprov_replicas':
            [lambda: test_real_p7_mesh_a_kernels_bind_as_a_set_to_the_reprov_replicas(None)],
        'test_real_p7_r1_kernels_are_refused_by_their_own_bounds':
            [lambda: test_real_p7_r1_kernels_are_refused_by_their_own_bounds(None)],
        'test_real_p7b3_runs_of_record_equal_the_p5_runs':
            [lambda c=c: test_real_p7b3_runs_of_record_equal_the_p5_runs(*c, tmp_path)
             for c in REAL_RUNS_OF_RECORD]}
    assert sorted(calls) == sorted(n for n in globals() if n.startswith('test_real_'))
    for fn in [_open_real_reps] + [f for fs in calls.values() for f in fs]:
        with pytest.raises(pytest.skip.Exception, match='not present'):
            fn()
