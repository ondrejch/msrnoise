"""``python -m msrnoise.workflows.run_tfm <case.yaml> --output-dir <fresh>``: a
transient-fission-matrix (TFM) kernel case.

The case (``schemas/tfm_case.schema.json``, :func:`msrnoise.config.
load_tfm_case`) names a source, a frequency grid, an operator configuration
(plus diagnostic ``variants``), modes and detectors, and the verification
checks. The run writes ``K[omega, detector, mode]`` (rad/s,
``exp(+i omega t)``) and its records:

* ``source.kind: manufactured`` -- the exact TFM of the stagnant 1-G FV slab
  (:mod:`msrnoise.tfm.manufactured`). Checks (exit 1 on failure): every
  exact-kernel operator (``kernel_policy: exact``, ``delayed_kernel:
  element``, critical normalization; primary and variants) equals the FV
  noise block (:func:`msrnoise.operators.noise_block` with the stacked
  ``[b_n; b_C]`` of ``perturbations.fission_forcing`` / ``absorption_source``)
  to ``verification.fv_reference.rtol`` (pointwise ``|d|/|ref|`` over the
  grid, every detector and mode; the abs-max form is recorded beside it);
  the kernel-form report's assertions (``verification.kernel_forms``,
  :func:`msrnoise.tfm.manufactured.kernel_form_report`); every TFM and FV
  solve's componentwise backward error <= ``max_backward_error``.
* ``source.kind: exports`` -- pinned eigenvalue exports (checked when opened,
  replica set, optional fixed-source binding with its fallback sensitivity
  and gate records; the binding's mesh is ``fixed_source.mesh``, default the
  source mesh), one operator per replica (a replica set through
  :func:`msrnoise.tfm.replica_kernels`): ``K[replica, omega, detector,
  mode]``. Check: the backward error. With ``verification.identity`` the
  identity checks and with ``reporting`` the reported
  diagnostics (replica statistics, PK, systematics, cross mesh and the
  claim band, spatial kernels, static products, the discrepancy register;
  :mod:`msrnoise.workflows.tfm_exports`). A binding may be a
  kernel replica set (``fixed_source.replicas``; the pooled kernel is the
  point kernel; with a binned primary on the source mesh the primary is
  also evaluated with each kernel alone, npz ``kernel_set_K``, and the band
  carries the kernel term), and ``reporting.cross_mesh.fixed_source`` binds
  a kernel (or set) on the cross mesh for the cross-mesh operator only.
  With ``reporting.wp5`` (scalars comparable to the RAPID code, reported only) the
  primary of every replica is also evaluated by :mod:`msrnoise.tfm.wp5`
  (RAPID-comparable scalars, the RAPID-slow flavors on the wp5 modes and
  detectors, identities W1-W5, the informative band, the overflow-bin
  sensitivity), and the primary's pooled-matrix operator is forwarded to the
  evaluator for the pooled scalars; npz ``wp5_*``, manifest
  ``reporting.wp5``. A broken identity of these exits 2; their solves stay out
  of the ``backward_error`` check, and every other output is unchanged.
* ``operator.flow`` (optional) -- flowing fuel: the precursors are carried by a flow network
  (:mod:`msrnoise.tfm.flow`, ``E_f(s)`` instead of ``H_f(s)``). On a
  manufactured source the flowing 1-G FV slab
  (:class:`msrnoise.tfm.manufactured.ManufacturedFlowTFM`, mixed_cells) is
  checked against ``flowing.coupled_block``. On an exports
  source (fuel-salt exports, e.g. those of
  tools/tfm_openmc.py) the network (``msre``, ``stagnant`` or ``explicit``)
  is built on the mesh bins from the pinned volume record (V_salt_eq, the
  1e-9 fueled-bin threshold), or, without
  ``volume_record``, from the volumes that the exports of
  tools/tfm_openmc.py carry (:func:`_export_volumes`); with
  ``verification.identity`` the identity checks are computed on the
  case's static operators (:func:`_flow_static_twin`; npz ``static_fuel_*``,
  manifest ``reporting.static_fuel``), and the flowing operators (npz ``K``,
  every replica, the pooled and leave-one-out estimates, the flowing cross
  mesh) carry ``flow_residue_delay``, ``flow_residue_flight``,
  ``flow_additivity`` and the ``backward_error`` check over every solve; the
  flow records (k_static, k_flow, drho_circ, beta^op flowing and static, the
  precursor conservation, the no-column share) go to the manifest ``flow`` block
  and npz ``flow_*``; applicability ``msr_flowing_fuel_model``.
* ``operator.delayed_columns`` (optional) -- replaced delayed-born columns
  on fuel-salt (MSRE) exports: the pinned delayed-column kernels
  are opened once per set and bound per mesh
  (:func:`msrnoise.tfm.validate.bind_delayed_columns`: the pooled per-birth
  columns on C2, their salt-volume-weighted aggregation on C1), and every
  operator with a set takes them (grouping pooled; a variant with ``null``
  has eigen columns). With ``verification.identity`` the identity checks
  are computed on the eigen-column operators (:func:`_flow_static_twin`;
  npz ``eigen_columns_*``, manifest ``reporting.eigen_columns``; a flowing
  case: ``static_fuel_*`` as above), and the operators with replaced columns
  carry ``delayed_columns_residue_delay``, ``delayed_columns_residue_flight``,
  ``delayed_columns_additivity`` (a flowing case: the flow checks) and the
  ``backward_error`` check over every solve. A set of two or more kernels
  also evaluates the primary with each kernel alone (npz ``kernel_set_K``;
  the band's kernel term). Records: manifest ``delayed_columns`` (sets,
  bindings, born histories, per operator the replaced-state and new-state
  birth shares) and npz ``delayed_columns_*``.
* applicability: a static exports case is
  labeled by its replicas' producer (:func:`msrnoise.workflows.tfm_exports.
  applicability`): ``msr_static_fuel_workflow_verification`` on fuel-salt (MSRE)
  exports, ``solid_fuel_workflow_verification`` on every other producer
  (TRIGA included), on the npz, the manifest, the reporting
  records and every operator record.

* further optional keys: ``operator.born_kernels`` (and on variants and the
  cross-mesh operator) ``independent`` | ``resolved`` (born-group element
  kernels from the born-type moment tallies of the exports;
  :data:`msrnoise.tfm.BORN_KERNELS_DEFINITION`); the
  fixed-source binding's ``born: prompt`` (required under ``resolved``),
  ``support: own | common`` (a kernel set restricted to the elements every
  kernel samples, a diagnostic) and ``kernel_term: spread | jackknife``
  (the band's kernel term; jackknife over the leave-one-kernel-out pooled
  kernels, n >= 3, npz ``kernel_set_loo_K``, with the comparison of half
  pools, a reported value with its ceiling and no test, npz
  ``kernel_set_half_K``, ``kt2_fraction``, ``kt2_meets``, manifest
  ``reporting.kernel_set.kt2_halves``). Replica chunking: ``--chunk i/N``
  writes chunk i's partial state (``tfm_chunk.pkl``, ``chunk_manifest.json``;
  the replicas ``numpy.array_split(range(R), N)[i]``, chunk 0 also the
  pooled-matrix estimate) and ``--merge DIR...`` writes the normal outputs
  from chunks 0..N-1 of the same case and code, every array equal to the
  unchunked run's (manifest ``chunks``); static exports cases and
  manufactured cases (chunk 0 holds the whole case) only.

Behaviour copied from :mod:`msrnoise.workflows.run_case`: a ``.writing``
lock, an existing output is refused, ``resolved_config.json`` and
``tfm_kernel.npz`` (case, physics and source sha256 embedded), and
``manifest.json`` written last and atomically (the completion marker).
Exit codes: 0 pass, 1 verification failure (outputs written,
``verification_passed: false``), 2 invalid execution (configuration, input
refusal, numerical or I/O error, or any other error, an unexpected exception
type included; nothing is published). A failure while printing the summary
after the outputs are written is reported on stderr (``tfm case summary
failed: <Type>: <message>``) and leaves the code 0 or 1.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import __version__, config, noise
from .. import tfm
from ..tfm import manufactured as mf
from ..tfm.layout import TFMDataError
from ..tfm.uncertainty import _worse, _worst_of
from ..tfm.validate import _jsonable
from .run_case import _source_hash

ARTIFACT = 'tfm_kernel.npz'
OUTPUT_NAMES = (ARTIFACT, 'resolved_config.json', 'manifest.json')
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
APPLICABILITY = {'manufactured': mf.APPLICABILITY,
                 'exports': 'solid_fuel_workflow_verification'}
PRIMARY = config.TFM_PRIMARY_LABEL       # the operator block's label; variants by their id
CROSS_MESH = config.TFM_CROSS_MESH_LABEL  # the cross-mesh operator's flow-network label


# ------------------------------------------------------------- environment

def thread_record(required=None) -> dict:
    """Thread-count environment (OMP, OpenBLAS, MKL) and, when the case
    requires a count, the check: at least one of OMP_NUM_THREADS /
    OPENBLAS_NUM_THREADS set and every set variable equal to it (a running
    BLAS cannot be re-threaded, so a mismatch refuses the run)."""
    env = {k: os.environ.get(k) for k in THREAD_VARS}
    out = {'environment': env, 'required': required, 'cpu_count': os.cpu_count()}
    try:                                   # optional; not a dependency
        from threadpoolctl import threadpool_info
        out['threadpools'] = [{k: p.get(k) for k in ('internal_api', 'num_threads', 'version')}
                              for p in threadpool_info()]
    except Exception:                      # noqa: BLE001 - informational only
        out['threadpools'] = None
    if required is not None:
        set_vals = {k: v for k, v in env.items() if v is not None}
        ok = (env['OMP_NUM_THREADS'] is not None or env['OPENBLAS_NUM_THREADS'] is not None) \
            and all(v.strip() == str(required) for v in set_vals.values())
        out['match'] = bool(ok)
        if not ok:
            raise config.ConfigError(
                f'the case requires {required} threads: set OMP_NUM_THREADS and '
                f'OPENBLAS_NUM_THREADS to {required} before running (environment: {env})')
    return out


def _git_env() -> dict:
    """The environment of :func:`repo_state`'s read-only git queries:
    os.environ without its GIT_* variables (an exported GIT_DIR,
    GIT_WORK_TREE, GIT_INDEX_FILE or GIT_COMMON_DIR would override ``-C``
    and misrecord the checkout), except GIT_CEILING_DIRECTORIES, which can
    only stop the repository search, never redirect it."""
    return {k: v for k, v in os.environ.items()
            if not k.startswith('GIT_') or k == 'GIT_CEILING_DIRECTORIES'}


def repo_state() -> dict:
    """HEAD and dirty flag of the source checkout this module runs from
    (``None`` for an installed package: the checkout must contain this very
    file). git runs read-only: ``--no-optional-locks`` (``git status`` takes
    no index lock) and :func:`_git_env`. ``head`` is ``None``, with a
    ``note``, when ``git rev-parse HEAD`` fails, e.g. in a repository
    without commits (git then echoes ``HEAD`` with
    exit 128). ``dirty`` is ``None``, also with a ``note``, when its
    ``git status`` call fails: a failed status must not read as a
    clean checkout. The counts that call feeds are ``None`` too."""
    here = Path(__file__).resolve()
    root = here.parents[3]

    def git(*args):
        return subprocess.run(['git', '--no-optional-locks', '-C', str(root), *args],
                              capture_output=True, text=True, timeout=30, env=_git_env())

    def status(kind):
        """(stdout, failure note) of one read-only status query."""
        args = ('status', '--porcelain', f'--untracked-files={kind}')
        try:
            p = git(*args)
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f'git {" ".join(args)} unavailable: {exc}'
        if p.returncode == 0:
            return p.stdout, None
        err = p.stderr.strip().splitlines()
        return None, (f'git {" ".join(args)} exited {p.returncode} '
                      f'({err[0] if err else "no message"})')

    try:
        top = git('rev-parse', '--show-toplevel')
    except (OSError, subprocess.SubprocessError) as exc:
        return {'head': None, 'dirty': None, 'note': f'git unavailable: {exc}'}
    if top.returncode != 0:
        return {'head': None, 'dirty': None, 'note': 'not a git checkout (installed package)'}
    toplevel = Path(top.stdout.strip()).resolve()
    if (toplevel / 'src' / 'msrnoise' / 'workflows' / here.name).resolve() != here:
        return {'head': None, 'dirty': None, 'toplevel': str(toplevel),
                'note': 'the package does not run from this checkout (installed package)'}
    rev = git('rev-parse', 'HEAD')
    head = (rev.stdout.strip() or None) if rev.returncode == 0 else None
    status_out, status_note = status('no')
    untracked_out, untracked_note = status('normal')
    state = {'head': head, 'dirty': None if status_out is None else bool(status_out.strip()),
             'toplevel': str(toplevel),
             'n_modified_tracked': None if status_out is None else len(status_out.splitlines()),
             'n_untracked': (None if untracked_out is None
                             else sum(1 for line in untracked_out.splitlines()
                                      if line.startswith('??'))),
             'dirty_definition': 'tracked files modified (git status --untracked-files=no)'}
    notes = []
    if head is None:
        err = rev.stderr.strip().splitlines()
        notes.append(f'no HEAD commit: git rev-parse HEAD exited {rev.returncode} '
                     f'({err[0] if err else "no message"})')
    notes.extend(n for n in (status_note, untracked_note) if n is not None)
    if notes:
        state['note'] = '; '.join(notes)
    return state


# --------------------------------------------------------- modes, detectors

def _region(case, item):
    rid = item.get('region')
    return (None, None) if rid is None else (case['regions'][rid]['cells'], rid)


def build_modes(case) -> list:
    """(id, Mode) per configured mode."""
    out = []
    for m in case['modes']:
        cells, rid = _region(case, m)
        if m['kind'] == 'source':
            obj = tfm.SourceMode(region=cells, label=rid)
        elif m['kind'] == 'production_scaling':
            types = m['types'] if isinstance(m['types'], str) else list(m['types'])
            obj = tfm.ProductionScalingMode(types=types, region=cells, label=rid)
        else:
            obj = tfm.AbsorptionMode(closure=m['closure'], region=cells, label=rid,
                                     one_group=bool(m.get('one_group', False)))
        out.append((m['id'], obj))
    return out


def build_detectors(case, model=None) -> list:
    """(id, Detector) per configured detector (flux: manufactured only)."""
    out = []
    for d in case['detectors']:
        cells, rid = _region(case, d)
        el = d.get('electronics')
        if d['kind'] == 'flux':
            if model is None:
                raise config.ConfigError(f'detector {d["id"]}: flux needs a manufactured source')
            obj = mf.FluxDetector(model, region=cells, normalize=d['normalize'], label=rid,
                                  electronics=el)
        else:
            obj = tfm.Detector(d['kind'], region=cells, normalize=d['normalize'], label=rid,
                               electronics=el, delayed_production=d.get('delayed_production'))
        out.append((d['id'], obj))
    return out


def _operator_configs(case) -> list:
    """[(label, operator config)]: 'primary' and the variants by id. The
    labels key the npz arrays (``K`` / ``K_variant_<id>``) and the manifest's
    per-operator records, so a repeated label (a variant id 'primary', which
    the loader refuses, or two equal variant ids) is refused here (ConfigError,
    exit 2) before anything is computed."""
    out = [(PRIMARY, dict(case['operator']))] + [
        (v['id'], {k: x for k, x in v.items() if k != 'id'}) for v in case['variants']]
    labels = [label for label, _ in out]
    dup = sorted({label for label in labels if labels.count(label) > 1})
    if dup:
        raise config.ConfigError(f'operator labels not unique: {dup} (the operator block is '
                                 f'{PRIMARY!r}; variant ids must differ from it and from '
                                 'each other)')
    return out


def _bk(oc) -> dict:
    """The born_kernels keyword of an operator configuration: empty
    for the default 'independent', so every default call is the call it was."""
    v = oc.get('born_kernels', 'independent')
    return {} if v == 'independent' else {'born_kernels': v}


def _array_key(stem, label):
    return stem if label == PRIMARY else f'{stem}_variant_{label}'


def _store(arrays, key, value):
    """arrays[key] = value; RuntimeError (exit 2, nothing published) rather
    than a silent overwrite."""
    if key in arrays:
        raise RuntimeError(f'npz array {key!r} written twice (label collision)')
    arrays[key] = value


def _solve_record(resp, mode_pairs, det_pairs) -> dict:
    """resp.record() with the configured ids beside the names: mode and
    detector names need not be unique (one kind and region with another
    normalize or id), so the units are keyed by id here."""
    rec = resp.record()
    rec['mode_ids'] = [i for i, _ in mode_pairs]
    rec['detector_ids'] = [i for i, _ in det_pairs]
    rec['units'] = dict(rec['units'], modes={i: m.unit for i, m in mode_pairs},
                        detectors={i: d.unit for i, d in det_pairs})
    return rec


def _axes_record(mode_pairs, det_pairs) -> dict:
    return {'K': ['omega', 'detector', 'mode'], 'convention': tfm.CONVENTION,
            'harmonic_convention': 'exp(+i*omega*t)', 'frequency_unit': 'rad/s',
            'modes': [dict(m.describe(), id=i, name=m.name) for i, m in mode_pairs],
            'detectors': [dict(d.describe(), id=i, name=d.name) for i, d in det_pairs]}


def _op_summary(op) -> dict:
    rec = op.record()
    return {'k': op.k, 'sum_M': op.sum_M, 'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1,
            'grouping': op.grouping, 'normalization': op.normalization,
            'kernel_policy': op.kernel_policy, 'form_shares': rec['form_shares'],
            'delayed_kernel': op.delayed_kernel, 'shape_source': op.shape_source,
            'born_type_independence_assumption': rec['born_type_independence_assumption'],
            'parameters': rec['parameters'], 'residue': op.residue(), 'record': rec}


# ----------------------------------------------------------------- sources

def _run_manufactured(case, omega) -> dict:
    src = case['source']
    flow = case['operator'].get('flow')              # the flowing slab
    if flow is None:
        model = mf.from_config(src['material']['config'], src['geometry']['config'])
    else:
        model = mf.flow_from_config(src['material']['config'], src['geometry']['config'],
                                    loop_time_s=flow['loop_time_s'],
                                    return_fraction=flow.get('return_fraction', 1.0),
                                    transport='mixed_cells')
    mode_pairs, det_pairs = build_modes(case), build_detectors(case, model)
    modes = [m for _, m in mode_pairs]
    dets = [d for _, d in det_pairs]
    ver = case['verification']
    if flow is None:
        fv = model.fv_response(omega, modes, dets)
    else:      # the shapeless source mode's cells follow the grouping (pooled = family)
        fv = model.fv_response(omega, modes, dets, grouping=case['operator']['grouping'])
    arrays = {'K_fv': fv['K'], 'fv_backward_error': fv['backward_error']}
    ops, gated, be_max = {}, {}, float(fv['backward_error'].max())
    flow_rows = {}
    for label, oc in _operator_configs(case):
        op = model.operator(oc['grouping'], oc['kernel_policy'],
                            delayed_kernel=oc['delayed_kernel'],
                            normalization=oc['normalization'],
                            absorption_kernel=oc['absorption_kernel'])
        resp = tfm.solve(op, omega, modes, dets)
        _store(arrays, _array_key('K', label), resp.K)
        _store(arrays, _array_key('backward_error', label), resp.backward_error)
        summ = _op_summary(op)
        summ['record']['applicability'] = mf.APPLICABILITY
        if 'flow' in summ['record']:              # code verification, not the MSR model
            summ['record']['flow']['applicability'] = mf.APPLICABILITY
            flow_rows[label] = [_flow_row('manufactured', summ)]
        summ.update(config=oc, solve=_solve_record(resp, mode_pairs, det_pairs))
        cmp_ = mf.compare(resp.K, fv['K'])
        exact = (oc['kernel_policy'] == 'exact' and oc['delayed_kernel'] == 'element'
                 and oc['normalization'] == 'critical')
        summ['fv_comparison'] = {
            'gated': exact, 'max_rel_pointwise': cmp_['max_rel'],
            'max_rel_absmax': cmp_['max_rel_absmax'],
            'pointwise_max': {f'{di}/{mi}': float(cmp_['pointwise_max'][a, b])
                              for a, (di, _) in enumerate(det_pairs)
                              for b, (mi, _) in enumerate(mode_pairs)},
            'pointwise_max_keys': 'detector id/mode id'}
        if exact:
            gated[label] = cmp_['max_rel']
            _store(arrays, _array_key('rel_err_fv', label), cmp_['pointwise'])
        be_max = _worse(be_max, resp.backward_error.max())
        ops[label] = summ
    gates = {}
    rtol = ver['fv_reference']['rtol']
    worst = _worst_of(gated.values()) if gated else None
    # the FV reference the case solves: the stagnant block,
    # or the flowing block with the loop or open inlet (operator.flow)
    fv_block = ('operators.noise_block (nu_sigma_f/k' if flow is None else
                'flowing.coupled_block (nu_sigma_f/k_flow; the upwind precursor scheme with '
                'the loop or open inlet')
    gates['fv_reference'] = {
        'pass': bool(gated) and worst <= rtol, 'rtol': rtol, 'max_rel': worst,
        'per_operator': gated,
        'definition': f'exact-kernel TFM against {fv_block}; RHS '
                      '[b_n; b_C] from perturbations.fission_forcing / absorption_source): '
                      'pointwise |K_tfm - K_fv| / |K_fv| (abs denominators) over the grid, '
                      'every detector and mode; every operator with kernel_policy exact, '
                      'delayed_kernel element and critical normalization'}
    if not gated:
        gates['fv_reference']['detail'] = 'no exact-kernel operator to check'
    report = None
    kf = ver.get('kernel_forms')
    if kf is not None:
        mobj = dict(mode_pairs)[kf['mode']]
        dobj = dict(det_pairs)[kf['detector']]
        rule = kf.get('closed_loop_rule', {})
        rep = mf.kernel_form_report(
            model, omega, forms=kf['forms'], grouping=case['operator']['grouping'], mode=mobj,
            detector=dobj, rule_omega_t_max=rule.get('omega_T_max', 0.1),
            rule_ratio=(rule.get('ratio_min', 0.5), rule.get('ratio_max', 2.0)),
            two_moment_omega_t_max=kf.get('two_moment_gamma_below_exponential',
                                          {}).get('omega_T_max', 1.0),
            binned_omega_t_max=kf.get('binned_moment_at_or_below_binned',
                                      {}).get('omega_T_max', 0.5))
        report = mf.report_record(rep)
        asserted = [k for k in ('closed_loop_rule', 'two_moment_gamma_below_exponential',
                                'binned_moment_at_or_below_binned') if k in kf]
        report['asserted'] = asserted
        report['reported_only'] = [k for k in rep['assertions'] if k not in asserted]
        gates['kernel_forms'] = {'pass': all(rep['assertions'][k]['pass'] for k in asserted),
                                 'asserted': asserted,
                                 'results': {k: rep['assertions'][k] for k in asserted}}
        forms = list(rep['error'])
        arrays.update({'kf_forms': np.array(forms), 'kf_K_exact': rep['K_exact'],
                       'kf_K': np.array([rep['K'][f] for f in forms]),
                       'kf_error': np.array([rep['error'][f] for f in forms]),
                       'kf_rule': rep['rule'], 'kf_mu': rep['mu'], 'kf_N': rep['N'],
                       'kf_omega_T': rep['omega_T']})
        if 'rule_ratio' in rep:
            arrays['kf_rule_ratio'] = rep['rule_ratio']
    mbe = ver['max_backward_error']
    gates['backward_error'] = {'pass': be_max <= mbe, 'max': be_max, 'limit': mbe,
                               'definition': 'componentwise backward error of every TFM solve '
                                             '(primary and variants) and every FV block solve'}
    inputs = {'material': {k: src['material'][k] for k in ('path', 'sha256', 'file_sha256')},
              'geometry': {k: src['geometry'][k] for k in ('path', 'sha256', 'file_sha256')},
              'p1_checks': 'not applicable: a manufactured TFM reads no exports'}
    prim = ops[PRIMARY]
    out = dict(case=case, omega=omega, arrays=arrays, mode_pairs=mode_pairs,
               det_pairs=det_pairs, gates=gates, operators=ops, kernel_form_report=report,
               inputs=inputs, model=model.record(),
               replicas=[{'label': 'manufactured', 'k': prim['k'], 'sum_M': prim['sum_M'],
                          'k_over_sum_M_minus_1': prim['k_over_sum_M_minus_1'],
                          'k_exact': model.k}],
               fallback_sensitivity='not applicable: no fixed-source binding (manufactured)')
    if flow is not None:                          # the flow records
        inputs['flow'] = dict(flow, transport='mixed_cells', u_cm_s=model.u,
                              network_fingerprint=model.network.fingerprint())
        _flow_arrays(arrays, flow_rows)
        out['flow'] = {'applicability': mf.APPLICABILITY,
                       'network': model.network.record(),
                       'per_operator': flow_rows,
                       'definition': FLOW_RECORD_DEFINITION,
                       'fv_reference': 'flowing.coupled_block (nu_sigma_f/k_flow; the upwind '
                                       'precursor scheme with the loop or open inlet): the TFM '
                                       'with mixed_cells precursor transport is the same '
                                       'discrete system'}
    return out


def _cluster_build_record(case, inputs) -> str | None:
    """The resolved path of ``source.cluster_build_record`` (None when
    absent; then nothing is recorded). Given, it is recorded as
    ``inputs['cluster_build_record']`` {path, sha256}, and refused (ConfigError, exit 2)
    unless a kernel of ``source.fixed_source`` or ``reporting.cross_mesh.fixed_source`` needs
    it (:func:`msrnoise.tfm.validate.takes_cluster_path`), checked before any
    kernel is bound."""
    from ..tfm import validate
    cbr = case['source'].get('cluster_build_record')
    if cbr is None:
        return None
    bindings = [case['source'].get('fixed_source'),
                ((case.get('reporting') or {}).get('cross_mesh') or {}).get('fixed_source')]
    paths = [k['resolved_path'] for b in bindings if b is not None
             for k in (b['replicas'] if 'replicas' in b else [b])]
    if not any(validate.takes_cluster_path(p) for p in paths):
        raise config.ConfigError('source.cluster_build_record is given, but no kernel of '
                                 'source.fixed_source or reporting.cross_mesh.fixed_source '
                                 'needs it (only a kernel from a cluster whose manifest has a '
                                 'null build_record does, and an optional module reads it)')
    inputs['cluster_build_record'] = {'path': cbr['path'], 'sha256': cbr['sha256']}
    return cbr['resolved_path']


def _set_sources(fs, ids, sub=None) -> dict:
    """The ``sources`` keywords of
    :func:`msrnoise.tfm.validate.bind_fixed_source_set` for a resolved kernel set (``sub``:
    the kernel indices of a jackknife pool, which gets the subset of the pins); empty for a
    shared-source set (the call as before)."""
    if fs.get('sources') != 'independent':
        return {}
    pins = dict(fs['source_sha256'])
    if sub is None:                       # the set: the pins as given (checked at binding)
        return {'sources': 'independent', 'source_pins': pins}
    keep = [ids[j] for j in sub]
    return {'sources': 'independent',
            'source_pins': {kid: pins[kid] for kid in keep if kid in pins}}


def _open_binding(fs, datasets, gates_in, mesh, *, pools: bool = False, cbr=None,
                  same_runs=None):
    """Open and bind a resolved fixed-source binding on ``mesh``: one pinned
    kernel (:func:`msrnoise.tfm.validate.bind_fixed_source`) or a kernel
    replica set (``replicas``; :func:`msrnoise.tfm.validate.
    bind_fixed_source_set`). Returns (binding, record): record()
    gives the manifest ``inputs`` entry, called after the fallback
    sensitivity is recorded in the binding.

    The binding's options (``born``; ``support``
    'common', the elements every kernel of the set samples) are set on the
    binding and its members. With ``pools`` and ``kernel_term`` jackknife,
    ``binding.jackknife_pools`` = {'loo': [(id, binding)], 'halves': [(id,
    binding)], 'splits': [(H1 id, H2 id)], 'records'}: the pooled kernels of
    the set without one kernel and of every half (even n), bound to the same
    replicas with the same options (their no-kernel share recorded, not
    refused, as the members'). ``cbr``: the resolved
    ``source.cluster_build_record`` path, passed to every kernel opened here
    (``open_artifact(..., cluster_build_record=)``; read by a cluster kernel only).
    A set with ``sources`` independent is bound with its source
    pins (each jackknife pool with its kernels' pins); ``same_runs`` (the primary set's
    kernels; a cross-mesh set on independent sources) requires kernel i to be primary
    kernel i's run."""
    from ..tfm import validate
    from ..tfm.uncertainty import half_splits
    if 'replicas' not in fs:
        kern = validate.open_artifact(fs['resolved_path'], pin=fs['sha256'],
                                      cluster_build_record=cbr)
        binding = validate.bind_fixed_source(kern, datasets, gate_records=gates_in, mesh=mesh)
        if fs.get('born') is not None:
            binding.set_options(born=fs['born'])

        def record():
            out = {'id': fs['id'], 'path': fs['path'], 'npz_sha256': fs['sha256'],
                   'mesh': mesh, 'p1_checks': kern.checks.to_dict(),
                   'binding': binding.record.to_dict()}
            if fs.get('born') is not None:
                out['born'] = fs['born']
            return out
        return binding, record
    kerns = [validate.open_artifact(k['resolved_path'], pin=k['sha256'],
                                    cluster_build_record=cbr)
             for k in fs['replicas']]
    ids = [k['id'] for k in fs['replicas']]
    src_kw = _set_sources(fs, ids)
    if same_runs is not None and src_kw:
        src_kw['same_runs'] = list(same_runs)
    binding = validate.bind_fixed_source_set(kerns, datasets, gate_records=gates_in, mesh=mesh,
                                             ids=ids, set_id=fs['id'], **src_kw)
    support = None
    if fs.get('support', 'own') == 'common':
        support = validate.common_support(kerns, mesh)
    if fs.get('born') is not None or support is not None:
        binding.set_options(born=fs.get('born'), support_mask=support)
    binding.jackknife_pools = None
    if pools and fs.get('kernel_term') == 'jackknife':
        def pool(sub, pid):
            b = validate.bind_fixed_source_set(
                [kerns[j] for j in sub], datasets, gate_records=gates_in, mesh=mesh,
                ids=[ids[j] for j in sub], set_id=f"{fs['id']}:{pid}", share_refusal=False,
                **_set_sources(fs, ids, sub))
            if fs.get('born') is not None or support is not None:
                b.set_options(born=fs.get('born'), support_mask=support)
            return b
        n = len(kerns)
        loo = [(f'without_{ids[j]}', pool([i for i in range(n) if i != j], f'without_{ids[j]}'))
               for j in range(n)]
        halves, splits, seen = [], [], {}
        if n % 2 == 0:
            for h1, h2 in half_splits(n):
                pair = []
                for h in (h1, h2):
                    pid = 'half_' + '+'.join(ids[j] for j in h)
                    if pid not in seen:
                        seen[pid] = pool(list(h), pid)
                        halves.append((pid, seen[pid]))
                    pair.append(pid)
                splits.append(tuple(pair))
        recs = {pid: {'kernels': list(b.member_ids), 'pooled_kernel': b.kernel.describe(),
                      'no_kernel_share_max': _worst_of(b.no_kernel_share.values())
                      if b.no_kernel_share else None}
                for pid, b in loo + halves}
        binding.jackknife_pools = {'loo': loo, 'halves': halves, 'splits': splits,
                                   'records': recs}

    def record():
        out = {'id': fs['id'], 'mesh': mesh,
               'kernel_set': [{'id': k['id'], 'path': k['path'], 'npz_sha256': k['sha256'],
                               'label': kern.label, 'p1_checks': kern.checks.to_dict()}
                              for k, kern in zip(fs['replicas'], kerns)],
               'pooled_kernel': binding.kernel.describe(),
               'binding': binding.record.to_dict(),
               'members': {kid: m.record.to_dict()
                           for kid, m in zip(binding.member_ids, binding.members)}}
        for key in ('born', 'support', 'kernel_term'):
            if key in fs:
                out[key] = fs[key]
        for key in ('sources', 'source_sha256'):
            if key in fs:
                out[key] = fs[key]
        if support is not None:
            out['common_support'] = {
                'n_elements': int(support.sum()),
                'per_kernel_elements': {kid: int(validate.kernel_support(k, mesh).sum())
                                        for kid, k in zip(ids, kerns)},
                'definition': 'elements (dest, born) sampled (histogram mass, M0 > 0, M1 > 0) '
                              'by every kernel of the set; every kernel, the pooled one and the '
                              'jackknife pools use the binned forms there only'}
        if binding.jackknife_pools is not None:
            out['jackknife_pools'] = binding.jackknife_pools['records']
            out['jackknife_splits'] = [list(x) for x in binding.jackknife_pools['splits']]
        return out
    return binding, record


def _has_binned_form(policy: str) -> bool:
    """Whether a kernel policy uses a binned (fixed-source) kernel form."""
    from ..tfm.kernels import BINNED_FORMS
    return any(f in BINNED_FORMS for f in policy.split('>'))


def _kernel_set_kernels(case, omega, datasets, mesh, modes, dets, binding, p5, *,
                        select=None, extra=None) -> dict:
    """The primary with each kernel of a source-mesh kernel set alone:
    the operator configuration of the primary, every replica (as the
    primary: shape_source and pooled shapes from the eigenvalue moments),
    the kernel's own per-kernel binding. Each operator is fed to
    ``p5.on_replica(..., kernel=id)`` (reported per-kernel identity rows, never
    judged). Returns {'ids', 'set_id', 'K' (kernel, replica, omega, det, mode),
    'records', 'backward_error_max'}.

    ``select`` (replica chunking) evaluates the
    replicas of those indices only; ``extra`` = {'loo': [(id, binding)],
    'halves': [(id, binding)]}, the pooled kernels without one kernel and of
    each half (kernel_term jackknife), evaluated the same way without the
    per-kernel rows: 'loo_K' and 'half_K' (pool, replica, omega, det, mode)
    with 'loo_ids', 'half_ids'."""
    from ..tfm.operator import build_operator
    src = case['source']
    oc = dict(case['operator'])

    def sweep(b, kid, rows):
        ks, bes = [], []

        def on_op(kind, rlabel, op, resp, ds):
            if kind != 'replica':
                return
            ks.append(resp.K)
            bes.append(float(resp.backward_error.max()))
            if rows and p5 is not None:
                p5.on_replica(PRIMARY, oc, op, resp, ds, kernel=kid)
        if len(datasets) >= 2:
            tfm.replica_kernels(
                datasets, mesh, omega, modes, dets, grouping=oc['grouping'],
                normalization=oc['normalization'], kernel_policy=oc['kernel_policy'],
                delayed_kernel=oc['delayed_kernel'], binding=b,
                shape_source=oc['shape_source'], allow_typeblind=src['allow_typeblind'],
                absorption_kernel=oc['absorption_kernel'], **_bk(oc), pooled_estimate=False,
                loo=False, on_operator=on_op, select=select)
        elif select is None or 0 in select:
            ds = datasets[0]
            op = build_operator(ds, mesh, grouping=oc['grouping'],
                                normalization=oc['normalization'],
                                kernel_policy=oc['kernel_policy'],
                                delayed_kernel=oc['delayed_kernel'], binding=b,
                                shape_moments=None, allow_typeblind=src['allow_typeblind'],
                                absorption_kernel=oc['absorption_kernel'], **_bk(oc))
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
        return ks, bes

    ks_all, be_all, recs = [], 0.0, {}
    for kid, member in zip(binding.member_ids, binding.members):
        ks, bes = sweep(member, kid, True)
        ks_all.append(np.array(ks))
        be_all = _worst_of([be_all] + bes)
        recs[kid] = {'kernel': member.kernel.label,
                     'npz_sha256': (member.kernel.files.get('npz') or {}).get('sha256'),
                     'no_kernel_share': dict(member.no_kernel_share),
                     'backward_error_max': _worst_of(bes) if bes else None}
    out = {'ids': list(binding.member_ids), 'set_id': binding.record.subject.get('set_id'),
           'K': np.array(ks_all), 'records': recs, 'backward_error_max': be_all}
    for key in ('loo', 'halves'):
        pools = (extra or {}).get(key)
        if not pools:
            continue
        kk = []
        for pid, b in pools:
            ks, bes = sweep(b, pid, False)
            kk.append(np.array(ks))
            be_all = _worst_of([be_all] + bes)
        name = 'loo' if key == 'loo' else 'half'
        out[f'{name}_K'] = np.array(kk)
        out[f'{name}_ids'] = [pid for pid, _ in pools]
    out['backward_error_max'] = be_all
    return out


def _open_exports(case) -> tuple:
    """(datasets, gate records, inputs record, replica labels) of an
    exports case: the pinned replicas opened and checked, the gate records
    verified, the replica set checked."""
    from ..tfm import validate
    src = case['source']
    datasets = [validate.open_artifact(r['resolved_path'], pin=r['sha256'],
                                       compare_h5=src['compare_h5']) for r in src['replicas']]
    gates_in = [validate.load_gate_record(g['resolved_path'], g['sha256'])
                if 'waiver' not in g else      # one failed check of the record is accepted
                validate.load_gate_record(g['resolved_path'], g['sha256'], waiver=g['waiver'])
                for g in src['gate_records']]
    inputs = {'replicas': [], 'gate_records': [], 'fixed_source': None}
    labels = [ds.label for ds in datasets]
    dup = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dup:                 # the per-replica rows are keyed by label (check_replicas: seeds)
        raise TFMDataError(f'replica labels not unique: {dup}')
    for r, ds in zip(src['replicas'], datasets):
        inputs['replicas'].append({'id': r['id'], 'path': r['path'], 'npz_sha256': r['sha256'],
                                   'manifest_sha256': ds.manifest_sha256, 'label': ds.label,
                                   'p1_checks': ds.checks.to_dict()})
    for g, gr in zip(src['gate_records'], gates_in):
        inputs['gate_records'].append({'id': g['id'], 'path': g['path'], 'sha256': g['sha256'],
                                       'record': gr.record.to_dict()})
        if getattr(gr, 'waiver', None) is not None:     # caveated only when applied
            inputs['gate_records'][-1].update(waiver=gr.waiver, caveated=True)
    inputs['replica_set'] = (validate.check_replicas(datasets, gate_records=gates_in).to_dict()
                             if len(datasets) > 1 else 'single replica')
    ia = case.get('identity_analysis')
    if ia is not None:                    # the caller's own analysis of the identities
        from ..tfm import verification as vf
        doc = vf.identity_analysis(ia['resolved_path'], ia['sha256'])
        vf.check_analysis_replicas(doc, datasets)
        inputs['identity_analysis'] = {
            'path': ia['path'], 'sha256': ia['sha256'], 'kind': doc.get('kind'),
            'phase': doc.get('phase'),
            'tool_sha256': (doc.get('tool') or {}).get('sha256_at_import'),
            'gates_summary': doc.get('gates_summary'), 'role': vf.IDENTITY_ANALYSIS_ROLE}
    return datasets, gates_in, inputs, labels


def chunk_indices(n_replicas: int, chunk) -> list | None:
    """The replica indices of chunk ``(i, N)``: contiguous blocks
    in replica order, ``numpy.array_split(range(R), N)[i]``; None (every replica) without a
    chunk."""
    if chunk is None:
        return None
    i, n = chunk
    return [int(j) for j in np.array_split(np.arange(int(n_replicas)), int(n))[int(i)]]


def _merge_fallback(parts) -> dict:
    """The fallback-sensitivity record of a replica set from its chunks' partial records
    (:func:`msrnoise.tfm.frequency.fallback_sensitivity` with ``select``): the per-replica
    rows in chunk (= replica) order and the worst value over them."""
    out = dict(parts[0])
    per = {}
    for part in parts:
        per.update(part['per_replica'])
    worst = 0.0
    for row in per.values():
        worst = _worse(worst, row['max_rel'])
    out['per_replica'] = per
    out['k_omega_sensitivity_to_exponential'] = worst
    return out


def _merge_rk(parts):
    """A :class:`msrnoise.tfm.uncertainty.ReplicaKernels` of the whole set from its chunks'
    partial ones (``select``): replicas and leave-one-out estimates concatenated in chunk
    order, the pooled estimate of the chunk that holds it (chunk 0), records merged, the
    largest backward error."""
    from ..tfm.uncertainty import ReplicaKernels
    parts = [r for r in parts if r is not None]
    full = [r for r in parts if r.K.size]
    first = full[0]
    pooled = [r for r in parts if r.K_pooled is not None]
    k_pool = pooled[0].K_pooled if pooled else None
    loo = first.K_loo is not None
    scalars = {}
    for name, v in first.scalars.items():
        scalars[name] = {
            'replicas': np.concatenate([r.scalars[name]['replicas'] for r in full]),
            'pooled': (pooled[0].scalars[name]['pooled'] if pooled and pooled[0].scalars
                       else v['pooled']),
            'loo': (np.concatenate([r.scalars[name]['loo'] for r in full]) if loo else None)}
    recs = {'replicas': {}, 'loo': {}}
    for r in full:
        recs['replicas'].update(r.records['replicas'])
        recs['loo'].update(r.records['loo'])
    if pooled and 'pooled' in pooled[0].records:
        recs['pooled'] = pooled[0].records['pooled']
    return ReplicaKernels(first.omega, [lab for r in full for lab in r.labels], first.detectors,
                          first.modes, np.concatenate([r.K for r in full]), k_pool,
                          np.concatenate([r.K_loo for r in full]) if loo else None, scalars,
                          dict(first.config), recs,
                          _worst_of(r.backward_error_max for r in parts))


def _pooled_only(datasets, mesh, omega, modes, dets, oc, src, binding, on_op):
    """The pooled-matrix estimate of a replica set alone (the pooled chunk of a chunked
    run): :func:`msrnoise.tfm.replica_kernels` with no replica selected, so the pool, the
    shapes and the pooled operator are those of the unchunked run."""
    return tfm.replica_kernels(
        datasets, mesh, omega, modes, dets, grouping=oc['grouping'],
        normalization=oc['normalization'], kernel_policy=oc['kernel_policy'],
        delayed_kernel=oc['delayed_kernel'], binding=binding,
        shape_source=oc['shape_source'], allow_typeblind=src['allow_typeblind'],
        absorption_kernel=oc['absorption_kernel'], **_bk(oc), pooled_estimate=True,
        loo=False, on_operator=on_op, select=[])


def _merge_kset(parts) -> dict:
    """The per-kernel (and jackknife pool) evaluations of a kernel set from its chunks:
    K arrays concatenated on the replica axis, records merged (largest backward error)."""
    parts = [k for k in parts if k is not None]
    out = dict(parts[0])
    for key in ('K', 'loo_K', 'half_K'):
        if key in out:
            arrs = [k[key] for k in parts if k[key].ndim >= 2 and k[key].shape[1]]
            out[key] = np.concatenate(arrs, axis=1)
    recs = {}
    for kid in out['ids']:
        rows = [k['records'][kid] for k in parts]
        bes = [r['backward_error_max'] for r in rows if r['backward_error_max'] is not None]
        recs[kid] = dict(rows[0], backward_error_max=_worst_of(bes))
    out['records'] = recs
    out['backward_error_max'] = _worst_of(k['backward_error_max'] for k in parts)
    return out


def _run_exports(case, omega, chunk=None, partials=None) -> dict:
    """An exports case. Replica chunking: ``chunk`` = (i, N) runs the
    replica work of chunk i only (:func:`chunk_indices`; chunk 0 also the pooled-matrix
    estimate) and returns the chunk's partial state (``{'chunk_state': ...}``) instead of
    a result; ``partials`` (the states of chunks 0..N-1, in order) merges them into the
    result of the unchunked run, computing nothing per replica."""
    from ..tfm.frequency import fallback_sensitivity, record_fallback_sensitivity
    from ..tfm.operator import build_operator
    from .tfm_exports import ExportsEvaluation, applicability
    if 'flow' in case['operator'] or 'delayed_columns' in case['operator']:
        if chunk is not None or partials is not None:
            raise config.ConfigError('replica chunking (--chunk, --merge) supports static '
                                     'exports cases without operator.flow and '
                                     'operator.delayed_columns')
    if 'flow' in case['operator']:        # flowing fuel
        return _run_exports_flow(case, omega)
    if 'delayed_columns' in case['operator']:     # replaced columns
        return _run_exports_dc(case, omega)
    src = case['source']
    mesh = src['mesh']
    datasets, gates_in, inputs, labels = _open_exports(case)
    cbr_path = _cluster_build_record(case, inputs)
    sel = chunk_indices(len(datasets), chunk)
    merging = partials is not None
    pooled_here = chunk is None or int(chunk[0]) == 0      # the pooled chunk is chunk 0
    state = {'labels': list(labels), 'select': sel, 'per_label': {}}
    # the static label by producer (fuel-salt MSRE exports:
    # msr_static_fuel_workflow_verification; every other producer, TRIGA included:
    # solid_fuel_workflow_verification), on the npz, the manifest and every
    # operator record (the operator's own record names the solid-fuel label)
    appl = applicability(datasets)
    binding, fallback = None, 'not applicable: no fixed-source binding'
    bmesh = None
    fb_kw = dict(grouping=case['operator']['grouping'],
                 delayed_kernel=case['operator']['delayed_kernel'],
                 allow_typeblind=src['allow_typeblind'])
    if src['fixed_source'] is not None:
        fs = src['fixed_source']
        bmesh = fs.get('mesh', mesh)            # the binding's mesh (default: the source mesh)
        binding, fs_record = _open_binding(fs, datasets, gates_in, bmesh, pools=True,
                                           cbr=cbr_path)
        if merging:
            fallback = _merge_fallback([pt['fallback'] for pt in partials])
            binding.record.info('no_kernel_fallback', fallback,
                                'measured: K(omega) change when the two_moment fallback of '
                                'elements without a fixed-source tally is swapped for '
                                'exponential')
        elif chunk is not None:
            state['fallback'] = fallback_sensitivity(binding, omega, select=sel, **fb_kw)
        else:
            fallback = record_fallback_sensitivity(binding, omega, **fb_kw)
        inputs['fixed_source'] = fs_record()
    rep = case.get('reporting') or {}
    cross_binding = None
    cm = rep.get('cross_mesh')
    if cm is not None and cm.get('fixed_source') is not None:
        # the cross binding, on the cross mesh, for the cross-mesh
        # operator only (never the primary, the variants or the kernel check)
        cop = cm['operator']
        same = None                       # the primary set's runs
        if cm['fixed_source'].get('sources') == 'independent':
            same = [m.kernel for m in binding.members]
        cross_binding, cx_record = _open_binding(cm['fixed_source'], datasets, gates_in,
                                                 cm['mesh'], cbr=cbr_path, same_runs=same)
        cx_kw = dict(grouping=cop['grouping'], delayed_kernel=cop['delayed_kernel'],
                     allow_typeblind=src['allow_typeblind'])
        if merging:
            cx_fallback = _merge_fallback([pt['cx_fallback'] for pt in partials])
            cross_binding.record.info('no_kernel_fallback', cx_fallback,
                                      'measured: K(omega) change when the two_moment fallback '
                                      'of elements without a fixed-source tally is swapped for '
                                      'exponential')
        elif chunk is not None:
            state['cx_fallback'] = fallback_sensitivity(cross_binding, omega, select=sel,
                                                        **cx_kw)
            cx_fallback = None
        else:
            cx_fallback = record_fallback_sensitivity(cross_binding, omega, **cx_kw)
        inputs['cross_mesh_fixed_source'] = dict(cx_record(), fallback_sensitivity=cx_fallback)
        if binding is None:
            # the top-level entry is the source.fixed_source binding's record;
            # with the cross binding alone it points at that binding's record
            fallback = ('see inputs.cross_mesh_fixed_source.fallback_sensitivity: the only '
                        'fixed-source binding is reporting.cross_mesh.fixed_source (used by '
                        'the cross-mesh operator only)')
    mode_pairs, det_pairs = build_modes(case), build_detectors(case)
    modes = [m for _, m in mode_pairs]
    dets = [d for _, d in det_pairs]
    p5 = None
    if case['verification'].get('identity') is not None or case.get('reporting') is not None:
        p5 = ExportsEvaluation(case, omega, mode_pairs, det_pairs, datasets, gates_in, binding,
                               cross_binding=cross_binding)
    stats_cfg = rep.get('statistics')
    wp5_on = p5 is not None and rep.get('wp5') is not None
    arrays, ops, be_max = {}, {}, 0.0
    replicas, k_by_label, stats_rk = [], {}, None
    for label, oc in _operator_configs(case):
        bind = binding if bmesh == mesh else None     # binned forms on the binding's mesh only
        ks, bes, per = [], [], []

        def on_op(kind, rlabel, op, resp, ds, label=label, oc=oc, ks=ks, bes=bes, per=per):
            if kind != 'replica':
                if wp5_on and kind == 'pooled' and label == PRIMARY:
                    p5.on_pooled(op)          # the pooled scalars of reporting.wp5
                return
            ks.append(resp.K)
            bes.append(resp.backward_error)
            summ = _op_summary(op)
            summ['record']['applicability'] = appl
            summ.update(replica=ds.label, solve=_solve_record(resp, mode_pairs, det_pairs))
            per.append(summ)
            if label == PRIMARY:
                replicas.append({'label': ds.label, 'k': op.k, 'sum_M': op.sum_M,
                                 'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1})
            if p5 is not None:
                p5.on_replica(label, oc, op, resp, ds)
        want_stats = label == PRIMARY and stats_cfg is not None
        rk = None
        if merging:
            for pt in partials:
                row = pt['per_label'][label]
                ks.extend(row['ks'])
                bes.extend(row['bes'])
                per.extend(row['per'])
            if want_stats and len(datasets) >= 2:
                stats_rk = _merge_rk([pt['per_label'][label]['rk'] for pt in partials])
        elif len(datasets) >= 2:
            # every replica from its own operator (own k, Perron vectors, element means;
            # pooled shapes = the pooled replica moments), one operator alive at a time
            want_pool = bool(want_stats and stats_cfg['pooled_estimate'])
            if sel is not None and not sel:
                rk = _pooled_only(datasets, mesh, omega, modes, dets, oc, src, bind, on_op) \
                    if (want_pool and pooled_here) else None
            else:
                rk = tfm.replica_kernels(
                    datasets, mesh, omega, modes, dets, grouping=oc['grouping'],
                    normalization=oc['normalization'], kernel_policy=oc['kernel_policy'],
                    delayed_kernel=oc['delayed_kernel'], binding=bind,
                    shape_source=oc['shape_source'], allow_typeblind=src['allow_typeblind'],
                    absorption_kernel=oc['absorption_kernel'], **_bk(oc),
                    pooled_estimate=bool(want_pool and pooled_here),
                    loo=bool(want_stats and stats_cfg['loo']), on_operator=on_op, select=sel)
            if rk is not None:
                be_max = _worse(be_max, rk.backward_error_max)
            if want_stats:
                stats_rk = rk
        elif sel is None or 0 in sel:
            ds = datasets[0]
            op = build_operator(ds, mesh, grouping=oc['grouping'],
                                normalization=oc['normalization'],
                                kernel_policy=oc['kernel_policy'],
                                delayed_kernel=oc['delayed_kernel'], binding=bind,
                                shape_moments=None, allow_typeblind=src['allow_typeblind'],
                                absorption_kernel=oc['absorption_kernel'], **_bk(oc))
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
        be_max = _worst_of([be_max] + [float(b.max()) for b in bes])
        if chunk is not None:
            state['per_label'][label] = {'ks': ks, 'bes': bes, 'per': per,
                                         'rk': rk if want_stats else None}
            continue
        k_by_label[label] = np.array(ks)
        _store(arrays, _array_key('K', label), np.array(ks))      # [replica, omega, det, mode]
        _store(arrays, _array_key('backward_error', label), np.array(bes))
        ops[label] = {'config': oc, 'per_replica': per}
    if merging:
        for pt in partials:
            replicas.extend(pt['replicas'])
        be_max = _worst_of([be_max] + [pt['be_max'] for pt in partials])
    if chunk is None:
        arrays['replica_labels'] = np.array([ds.label for ds in datasets])
        arrays['k'] = np.array([r['k'] for r in replicas])
        arrays['sum_M'] = np.array([r['sum_M'] for r in replicas])
    mbe = case['verification']['max_backward_error']
    kset = None
    if binding is not None and binding.is_kernel_set and bmesh == mesh \
            and _has_binned_form(case['operator']['kernel_policy']):
        # the primary with each kernel of the set alone (the band's
        # kernel term, the per-kernel identity values), and with the jackknife pools
        jp = getattr(binding, 'jackknife_pools', None)
        extra = None if jp is None else {'loo': jp['loo'], 'halves': jp['halves']}
        if merging:
            kset = _merge_kset([pt['kset'] for pt in partials])
        else:
            kset = _kernel_set_kernels(case, omega, datasets, mesh, modes, dets, binding, p5,
                                       select=sel, extra=extra)
        if jp is not None:
            kset['splits'] = list(jp['splits'])
            kset['term_record_name'] = 'jackknife'
        be_max = _worse(be_max, kset['backward_error_max'])
        if chunk is None:
            _store(arrays, 'kernel_set_K', kset['K'])
            _store(arrays, 'kernel_set_ids', np.array(kset['ids']))
            if jp is not None:
                _store(arrays, 'kernel_set_loo_K', kset['loo_K'])
                _store(arrays, 'kernel_set_loo_ids', np.array(kset['loo_ids']))
                if kset.get('half_ids'):
                    _store(arrays, 'kernel_set_half_K', kset['half_K'])
                    _store(arrays, 'kernel_set_half_ids', np.array(kset['half_ids']))
    cross = None
    if cm is not None:
        cop = cm['operator']
        mp, dp = dict(mode_pairs), dict(det_pairs)
        if merging:
            cross = _merge_rk([pt['cross'] for pt in partials])
        elif sel is None or sel:
            cross = tfm.replica_kernels(
                datasets, cm['mesh'], omega, [mp[m] for m in cm['modes']],
                [dp[d] for d in cm['detectors']], grouping=cop['grouping'],
                normalization=cop['normalization'], kernel_policy=cop['kernel_policy'],
                delayed_kernel=cop['delayed_kernel'],
                binding=(cross_binding if cross_binding is not None
                         else binding if bmesh == cm['mesh'] else None),
                shape_source=cop['shape_source'], allow_typeblind=src['allow_typeblind'],
                absorption_kernel=cop['absorption_kernel'], pooled_estimate=False, loo=False,
                **_bk(cop), select=sel)
        if cross is not None:
            be_max = _worse(be_max, cross.backward_error_max)
    if chunk is not None:          # a chunk: its partial state, nothing finished
        state.update(replicas=replicas, be_max=be_max, kset=kset, cross=cross,
                     p5=None if p5 is None else p5.state())
        return {'chunk_state': state}
    if merging and p5 is not None:
        p5.load_states([pt['p5'] for pt in partials])
    gates = {'backward_error': {'pass': be_max <= mbe, 'max': be_max, 'limit': mbe,
                                'definition': 'componentwise backward error of every solve '
                                              '(every replica, primary and variants, and the '
                                              'pooled, leave-one-out and cross-mesh operators '
                                              'when computed)'}}
    if kset is not None:
        gates['backward_error']['definition'] += ('; the per-kernel operators of the kernel '
                                                  'set included')
    reporting = None
    if p5 is not None:
        fin = p5.finish(k_by_label, stats_rk=stats_rk, cross=cross, labels=labels,
                        kernel_set=kset)
        kc_be = p5.prim['kc_records'] + p5.prim.get('spatial_be', []) + p5.kernel_kc_be
        if kc_be:
            gates['backward_error']['max'] = _worst_of([be_max] + kc_be)
            gates['backward_error']['pass'] = gates['backward_error']['max'] <= mbe
            gates['backward_error']['definition'] += ('; the kernel-check and spatial solves '
                                                      'included')
        gates.update(fin['gates'])
        for key, val in fin['arrays'].items():
            _store(arrays, key, val)
        reporting = fin['records']
    return dict(case=case, omega=omega, arrays=arrays, mode_pairs=mode_pairs,
                det_pairs=det_pairs, gates=gates, operators=ops, kernel_form_report=None,
                inputs=inputs, model=None, replicas=replicas, fallback_sensitivity=fallback,
                reporting=reporting, applicability=appl)


# ------------------------------------------- flowing fuel

FLOW_RECORD_DEFINITION = (
    "per operator label and replica: k_static and k_flow (the Perron roots of the static K0 and "
    "of K_flow(0) of the same columns), drho_circ_pcm = (1/k_flow - 1/k_static) x 1e5 "
    "(positive is a loss), beta^op flowing psi^T E_f(0) G_f x0 / k and static psi^T G_f x0 / k "
    "on their own Perron pairs, the precursor conservation defect max |sum_d' E_f(0)[d', d] "
    "+ L_f(d) - 1| over the families and network bins with min E_f(0), the no-column share "
    "(steady delayed emission into bins without a delayed-born state over the in-model steady "
    "delayed emission; refused above no_column_share_max) and the out-of-model share")
FLOW_ARRAY_KEYS = ('k_static', 'k_flow', 'drho_circ_pcm', 'beta_op_flow', 'beta_op_static',
                   'no_column_share', 'out_of_model_share', 'conservation_max_abs_defect',
                   'min_E0')
VOLUME_RECORD_KIND = 'msre volume record'        # the kind stored in a volume record
NEAR_THRESHOLD_MAX = 1e-6     # bins with threshold < V_f/V_bin <= 1e-6 are listed
VOLUME_RULE = ('salt volume per bin V_f = V_salt_eq = V_11 + phi_32 V_32 of the volume record '
               '(the salt in the sample basket counts); a bin is fueled when '
               'V_f > 1e-9 x its geometric volume; the network volumes are V_f on the fueled '
               'bins and 0 elsewhere')
EXPORT_VOLUME_RULE = (
    'salt volume per bin V_f = salt_eq_volume_cm3 of the exports (fuel salt, with the sample '
    'basket counted at its salt fraction), the same in every replica; a bin is fueled when '
    'V_f > 1e-9 x its bin_volume_cm3, and these bins must be the fueled_bins of the exports; '
    'the network volumes are V_f on the fueled bins and 0 elsewhere')


def _flow_row(replica, summ) -> dict:
    """The flow scalars of one operator (its summary's record and
    parameters; :data:`FLOW_RECORD_DEFINITION`)."""
    fr = summ['record']['flow']
    par = summ['parameters']
    return {'replica': replica, 'k_static': fr['k_static'], 'k_flow': fr['k_flow'],
            'drho_circ_pcm': fr['drho_circ_pcm'],
            'beta_op_flow': par['operator']['beta'], 'beta_op_static': par['static']['beta'],
            'beta_op_by_family_flow': par['operator']['beta_by_family'],
            'beta_op_by_family_static': par['static']['beta_by_family'],
            'beta_flow_over_static_minus_1': par['flow']['beta_flow_over_static_minus_1'],
            'conservation_max_abs_defect': fr['conservation_max_abs_defect'],
            'min_E0': fr['min_E0'], 'no_column_share': fr['no_column_share'],
            'no_column_share_max': fr['no_column_share_max'],
            'out_of_model_share': fr['out_of_model_share'],
            'network_fingerprint': fr['network']['fingerprint']}


def _flow_arrays(arrays, flow_rows) -> None:
    """npz ``flow_<key>[_variant_<id>]`` (replica,) of the flow rows."""
    for label, rows in flow_rows.items():
        for key in FLOW_ARRAY_KEYS:
            _store(arrays, _array_key(f'flow_{key}', label), np.array([r[key] for r in rows]))


def _require_fuel_salt(datasets) -> None:
    """A flow network moves precursors with the fuel salt: refused
    (ConfigError) unless every replica is a fuel-salt MSRE (cylindrical-mesh)
    export, e.g. on a solid-fuel TRIGA export."""
    from ..tfm import readers
    bad = [f'{ds.label} ({ds.producer.label})' for ds in datasets
           if not readers.rules_of(ds.producer).fuel_salt(ds)]
    if bad:
        raise config.ConfigError(f'operator.flow needs fuel-salt (MSRE) exports; refused on '
                                 f'{bad}: precursors of a solid fuel do not move')


def _load_volume_record(path, pin) -> dict:
    """The pinned MSRE volume record (``volume_record.json`` or its
    directory) and its ``volumes.npz``: refused (ConfigError) unless the
    file's sha256 is the pin, its kind and phase are those of a volume record
    (:data:`VOLUME_RECORD_KIND`, :data:`msrnoise.tfm.readers.VOLUME_RECORD_PHASE`),
    it passed, and the npz's sha256 is the one it records. Without an optional
    module every volume record is refused."""
    from ..tfm import readers
    if readers.VOLUME_RECORD_PHASE is None:
        raise config.ConfigError(f'volume record {path}: this package reads no volume record. '
                                 'Remove the key volume_record from the case: the salt volumes '
                                 'then come from the exports of tools/tfm_openmc.py')
    p = Path(path)
    f = p / 'volume_record.json' if p.is_dir() else p
    raw = f.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != pin:
        raise config.ConfigError(f'volume record {f}: sha256 {got} differs from the pin {pin}')
    rec = json.loads(raw)
    if rec.get('kind') != VOLUME_RECORD_KIND or \
            rec.get('phase') != readers.VOLUME_RECORD_PHASE:
        raise config.ConfigError(f'volume record {f}: kind {rec.get("kind")!r}, phase '
                                 f'{rec.get("phase")!r}; expected {VOLUME_RECORD_KIND!r}, '
                                 f'{readers.VOLUME_RECORD_PHASE!r}')
    if rec.get('pass') is not True:
        raise config.ConfigError(f'volume record {f}: its checks did not pass')
    npz = rec.get('volumes_npz') or {}
    npz_path = f.parent / npz.get('name', 'volumes.npz')
    nsha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if nsha != npz.get('sha256'):
        raise config.ConfigError(f'volume record {f}: {npz_path.name} sha256 {nsha} differs from '
                                 f'the recorded {npz.get("sha256")}')
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    return {'path': str(f), 'sha256': got, 'npz_path': str(npz_path), 'npz_sha256': nsha,
            'record': rec, 'arrays': arrays}


def _check_volume_pins(datasets, vr) -> None:
    """Every replica export records the case's volume record (its json and
    npz sha256; an export of tools/tfm_openmc.py names the npz only); a
    mismatched pin is refused (ConfigError)."""
    from ..tfm import openmc_export, readers
    for ds in datasets:
        got = readers.rules_of(ds.producer).volume_pins(ds)
        want = (None if openmc_export.is_export(ds.manifest) else vr['sha256'], vr['npz_sha256'])
        if got != want:
            raise config.ConfigError(f'{ds.label}: the export records volume record {got[0]} '
                                     f'(npz {got[1]}), the case pins {vr["sha256"]} (npz '
                                     f'{vr["npz_sha256"]}): mismatched volume pin')


def _require_volumes(case) -> None:
    """A flow block without a volume record needs exports that carry the
    volumes (:attr:`msrnoise.tfm.readers.Rules.carries_flow_volumes`), told by
    their manifests before any export is opened; other exports are refused
    with the words of the schema, which asks for the record."""
    from ..tfm import readers
    paths = case.get('flow_without_volume_record')
    if paths and not all(
            readers.rules_of(readers.lookup_producer(readers.read_manifest(
                r['resolved_path'])[1])).carries_flow_volumes for r in case['source']['replicas']):
        raise config.ConfigError('tfm_case validation failed: ' + '; '.join(
            f"{p}: 'volume_record' is a required property" for p in paths[:5]))


def _export_volumes(datasets, mesh) -> dict:
    """The volumes per bin of ``mesh`` from the exports (:meth:`msrnoise.tfm.
    readers.Rules.flow_volumes`): refused (ConfigError) unless every replica
    holds the same, bit for bit."""
    from ..tfm import readers
    got = [readers.rules_of(ds.producer).flow_volumes(ds, mesh) for ds in datasets]
    for ds, g in zip(datasets[1:], got[1:]):
        odd = [n for n, a in got[0]['arrays'].items() if not np.array_equal(a, g['arrays'][n])]
        if odd:
            raise config.ConfigError(f'{ds.label}: {", ".join(odd)} on mesh {mesh} differ from '
                                     f'those of {datasets[0].label}: replicas of one set hold '
                                     f'the same volumes')
    return got[0]


def _network_volumes(v_f, v_bin, v_salt, what) -> tuple:
    """(network volumes, fueled mask, bins near the threshold). A volume that is
    not finite is refused (ConfigError; ``what`` names the source): NaN is above
    no threshold, so the bin would count as one without salt."""
    from ..tfm import readers
    bad = np.flatnonzero(~(np.isfinite(v_f) & np.isfinite(v_bin) & np.isfinite(v_salt))).tolist()
    if bad:
        raise config.ConfigError(f'{what}: salt or bin volumes that are not finite in the '
                                 f'bins {bad}')
    fueled = v_f > readers.FUELED_TAU * v_bin
    return (np.where(fueled, v_f, 0.0), fueled,
            np.flatnonzero(fueled & (v_f <= NEAR_THRESHOLD_MAX * v_bin)))


def _flow_volumes_of_exports(ev, ds, mesh) -> tuple:
    """:func:`_flow_volumes` with the volumes ``ev`` of the exports
    (:data:`EXPORT_VOLUME_RULE`)."""
    from ..tfm import readers
    a = ev['arrays']
    vol, fueled, near = _network_volumes(a['salt_eq_volume'], a['bin_volume'], a['salt_volume'],
                                         f'{ds.label}: mesh {mesh}')
    differ = np.flatnonzero(fueled != (a['fueled_bins'] != 0)).tolist()
    if differ:
        raise config.ConfigError(f'{ds.label}: mesh {mesh}: the bins with salt_eq_volume_cm3 > '
                                 f'{readers.FUELED_TAU:g} x bin_volume_cm3 are not the '
                                 f'fueled_bins of the export: they differ in the bins {differ}')
    salt = float(a['salt_volume'][fueled].sum())
    return vol, fueled, {
        'rule': EXPORT_VOLUME_RULE, 'fueled_tau': readers.FUELED_TAU,
        'n_fueled': int(fueled.sum()), 'n_bins': int(fueled.size),
        'near_threshold_bins': near.tolist(), 'near_threshold_max': NEAR_THRESHOLD_MAX,
        'fueled_equals_export_fueled_bins': True,
        'salt_eq_total_cm3': float(vol.sum()), 'salt_total_cm3': salt,
        'basket_salt_share': float((vol.sum() - salt) / vol.sum())}


def _flow_volumes(vr, ds, mesh) -> tuple:
    """(network volumes, fueled mask, record) on ``mesh`` (:data:`VOLUME_RULE`;
    the record's mesh edges must equal the export's)."""
    from ..tfm import readers
    a = vr['arrays']
    keys = {k: f'{mesh}_{k}' for k in ('V_salt_eq', 'V11', 'bin_volume', 'r_edges', 'z_edges')}
    missing = [v for v in keys.values() if v not in a]
    if missing:
        raise config.ConfigError(f'volume record {vr["path"]}: no {missing} (mesh {mesh})')
    lay = ds.meshes[mesh]
    if getattr(lay, 'kind', None) != 'cylindrical' or not (
            np.array_equal(a[keys['r_edges']], np.asarray(lay.r_edges, dtype=float))
            and np.array_equal(a[keys['z_edges']], np.asarray(lay.z_edges, dtype=float))):
        raise config.ConfigError(f'volume record {vr["path"]}: mesh {mesh} edges differ from '
                                 f'the export\'s')
    v_f = np.asarray(a[keys['V_salt_eq']], dtype=float)
    v_bin = np.asarray(a[keys['bin_volume']], dtype=float)
    if v_f.shape != (lay.n_bins,) or v_bin.shape != (lay.n_bins,):
        raise config.ConfigError(f'volume record {vr["path"]}: mesh {mesh} volumes are not '
                                 f'({lay.n_bins},)')
    tau = readers.FUELED_TAU
    v11 = np.asarray(a[keys['V11']], dtype=float)
    vol, fueled, near = _network_volumes(v_f, v_bin, v11,
                                         f'volume record {vr["path"]}: mesh {mesh}')
    rec_fueled = sorted((vr['record'].get('fueled_bins') or {}).get(mesh, []))
    exp_fueled = (np.flatnonzero(np.asarray(ds.load('fueled_bins', mesh))).tolist()
                  if ds.has('fueled_bins', mesh) else None)
    fl = np.flatnonzero(fueled).tolist()
    return vol, fueled, {
        'rule': VOLUME_RULE, 'fueled_tau': tau, 'n_fueled': int(fueled.sum()),
        'n_bins': int(lay.n_bins), 'near_threshold_bins': near.tolist(),
        'near_threshold_max': NEAR_THRESHOLD_MAX,
        'fueled_equals_volume_record_fueled_bins_V11': fl == rec_fueled,
        'fueled_equals_export_fueled_bins': None if exp_fueled is None else fl == exp_fueled,
        'salt_eq_total_cm3': float(vol.sum()), 'V11_total_cm3': float(v11[fueled].sum()),
        'basket_salt_share': float((vol.sum() - v11[fueled].sum()) / vol.sum())}


def _check_msre_layout(vr, mesh, lay) -> None:
    """The msre builder's layout (:data:`msrnoise.tfm.flow.MSRE_LAYOUTS`)
    against the volume record's bin classes of ``mesh`` (ConfigError)."""
    m = (vr['record'].get('meshes') or {}).get(mesh) or {}
    nr, nz = lay['nr'], lay['nz']
    nc, nl, nu = lay['n_core_rings'], lay['n_lower_layers'], lay['n_upper_layers']
    core = range(nl, nz - nu)
    want = {'lower_head': [ir + nr * iz for iz in range(nl) for ir in range(nr)],
            'upper_head': [ir + nr * iz for iz in range(nz - nu, nz) for ir in range(nr)],
            'core_rings': sorted(ir + nr * iz for iz in core for ir in range(nc)),
            'can': [nc + nr * iz for iz in core], 'downcomer': [nr - 1 + nr * iz for iz in core]}
    got = {k: sorted(v) for k, v in (m.get('bin_classes') or {}).items()}
    if m.get('nr') != nr or m.get('nz') != nz or any(got.get(k) != sorted(v)
                                                      for k, v in want.items()):
        raise config.ConfigError(f'volume record {vr["path"]}: mesh {mesh} bin classes differ '
                                 f'from the msre network layout {dict(lay)}')


def _check_exports_msre_layout(ev, ds, mesh, lay) -> None:
    """The msre builder's layout against a mesh whose volumes come from the
    exports (ConfigError): its numbers of bins, and the mark of the exporter
    that it is the mesh of this key. The builder itself refuses salt in the
    can and core or downcomer bins without salt."""
    dims, want = tuple(ds.meshes[mesh].dims), (lay['nr'], 1, lay['nz'])
    if dims != want or not ev['mesh_as_defined']:
        raise config.ConfigError(f'{ds.label}: mesh {mesh} with (nr, nphi, nz) = {dims}, '
                                 f'as_defined {ev["mesh_as_defined"]}, is not the mesh of the '
                                 f'msre network layout {dict(lay)}')


def _flow_network(spec, vr, ds, mesh, label) -> tuple:
    """(FlowNetwork, record) of a resolved exports flow spec on ``mesh``:
    ``msre`` (:func:`msrnoise.tfm.flow.msre_network` on the layout of the
    mesh key; a flow rate Q gives tau_core = V_core/Q), ``stagnant`` (every
    fueled bin) or ``explicit`` (every region bin fueled, else ConfigError);
    volumes by :func:`_flow_volumes`. ``vr``: the volume record of
    :func:`_load_volume_record`, or the volumes of :func:`_export_volumes`."""
    from ..tfm import flow as tflow
    pinned = 'record' in vr
    vol, fueled, vinfo = (_flow_volumes if pinned else _flow_volumes_of_exports)(vr, ds, mesh)
    net = spec['network']
    n = vol.size
    info = {'kind': net['kind'], 'mesh': mesh, 'spec': dict(net), 'volumes': vinfo}
    info.update({'volume_record': {'sha256': vr['sha256'], 'npz_sha256': vr['npz_sha256']}}
                if pinned else {'volumes_from': 'exports'})
    if net['kind'] == 'msre':
        if mesh not in tflow.MSRE_LAYOUTS:
            raise config.ConfigError(f'{label}: the msre network knows the meshes '
                                     f'{sorted(tflow.MSRE_LAYOUTS)}, not {mesh!r}')
        lay = tflow.MSRE_LAYOUTS[mesh]
        if pinned:
            _check_msre_layout(vr, mesh, lay)
        else:
            _check_exports_msre_layout(vr, ds, mesh, lay)
        tau_core = net.get('tau_core_s')
        if tau_core is None:            # Q given: tau_core = V_core/Q (msre_network's V_core)
            nr, nz = lay['nr'], lay['nz']
            nc, nl, nu = lay['n_core_rings'], lay['n_lower_layers'], lay['n_upper_layers']
            rings = [[int(i + nr * iz) for iz in range(nl, nz - nu)] for i in range(nc)]
            v_core = float(np.array([vol[b].sum() for b in rings]).sum())
            tau_core = v_core / float(net['flow_rate_cm3_s'])
            info['tau_core_from_flow_rate_s'] = tau_core
        network = tflow.msre_network(
            vol, mesh, heads=net['heads'], tau_core_s=float(tau_core),
            tau_circuit_s=float(net['tau_circuit_s']), return_fraction=float(net['return_fraction']),
            label=f'{label}: MSRE ' + ('N0' if net['heads'] == 'mixed' else 'N1'))
    elif net['kind'] == 'stagnant':
        network = tflow.stagnant_network(n, np.flatnonzero(fueled), volumes=vol,
                                         label=f'{label}: stagnant (every fueled bin)')
    else:
        for r in net['regions']:
            b = np.asarray(r['bins'], dtype=np.int64)
            if b.max() >= n:
                raise config.ConfigError(f'{label}: flow region {r["id"]}: bin {int(b.max())} '
                                         f'outside the {n}-bin mesh {mesh}')
            dry = [int(x) for x in b if not fueled[x]]
            if dry:
                raise config.ConfigError(f'{label}: flow region {r["id"]}: bins without salt '
                                         f'{dry} (V_salt_eq <= 1e-9 x bin volume)')
        try:
            network = tflow.FlowNetwork(n, net['regions'], net.get('connections', []),
                                        net.get('loop'), volumes=vol,
                                        label=f'{label}: explicit network')
        except ValueError as exc:
            raise config.ConfigError(f'{label}: flow network: {exc}') from None
    info['network'] = network.record()
    return network, info


def _flow_replica_kernels(datasets, mesh, omega, modes, detectors, network, *, grouping,
                          normalization, kernel_policy, delayed_kernel, shape_source,
                          allow_typeblind, absorption_kernel, pooled_estimate, loo,
                          on_operator=None, delayed_columns=None,
                          born_kernels: str = 'independent'):
    """:func:`msrnoise.tfm.uncertainty.replica_kernels` with the flow
    network passed to every operator (replica, leave-one-out and pooled;
    no fixed-source binding): the same pool, shape moments, build order and
    records, plus the network fingerprint in ``config['flow']``. Used for
    flowing operators only (the static cases keep ``tfm.replica_kernels``);
    ``replica_kernels`` has no ``flow`` argument. ``delayed_columns`` (a
    :class:`msrnoise.tfm.operator.DelayedColumns`, the same for every
    operator) replaces the delayed-born columns of every operator, with
    ``config['delayed_columns']`` its label; ``network`` None is a static
    operator with replaced columns (``config['flow']`` None)."""
    from ..tfm.frequency import check_omega, solve
    from ..tfm.operator import (DATA_INPUTS, SHAPE_SOURCES, TFMOperator, born_input_kw,
                                born_inputs, operator_inputs)
    from ..tfm.uncertainty import ReplicaKernels, ReplicaPool, _op_record, operator_scalars
    datasets = list(datasets)
    if len(datasets) < 2:
        raise ValueError('a replica set needs at least 2 replicas')
    if shape_source not in SHAPE_SOURCES:
        raise ValueError(f'shape_source {shape_source!r} not in {SHAPE_SOURCES}')
    labels = [ds.label for ds in datasets]
    if len(set(labels)) != len(labels):
        raise TFMDataError(f'replica labels not unique: {labels}')
    w = check_omega(omega)
    op_kw = dict(grouping=grouping, normalization=normalization, kernel_policy=kernel_policy,
                 delayed_kernel=delayed_kernel, absorption_kernel=absorption_kernel)
    if born_kernels != 'independent':
        op_kw['born_kernels'] = born_kernels
    bk_in = born_inputs(born_kernels, grouping)

    def load(ds):
        return operator_inputs(ds, mesh, binding=None, allow_typeblind=allow_typeblind,
                               **born_input_kw(bk_in))

    need_pool = pooled_estimate or shape_source == 'pooled'
    pool = ReplicaPool()
    if need_pool:
        for ds in datasets:
            pool.add(load(ds), ds.label)
    shapes = None
    if shape_source == 'pooled':
        shapes = pool.inputs()['moments']
        shapes.label = f'pooled({len(datasets)})'

    dc_kw = {} if delayed_columns is None else {'delayed_columns': delayed_columns}

    def build(inp, shape_moments):
        return TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS},
                                       shape_moments=shape_moments, flow=network, **op_kw,
                                       **dc_kw)

    k_rep, k_loo, recs = [], [], {'replicas': {}, 'loo': {}}
    sc_rep, sc_loo = [], []
    det_names = mode_names = None
    be = 0.0
    for j, ds in enumerate(datasets):
        op = build(load(ds), shapes)
        resp = solve(op, w, modes, detectors)
        det_names, mode_names = resp.detectors, resp.modes
        k_rep.append(resp.K)
        sc_rep.append(operator_scalars(op))
        recs['replicas'][ds.label] = _op_record(op, resp)
        be = _worse(be, resp.backward_error.max())
        if on_operator is not None:
            on_operator('replica', ds.label, op, resp, ds)
        del op
        if loo:
            lp = ReplicaPool()
            for i, other in enumerate(datasets):
                if i != j:
                    lp.add(load(other), other.label)
            inp = lp.inputs()
            inp['provenance']['left_out'] = ds.label
            op_l = build(inp, None)
            del lp, inp
            resp_l = solve(op_l, w, modes, detectors)
            k_loo.append(resp_l.K)
            sc_loo.append(operator_scalars(op_l))
            recs['loo'][ds.label] = _op_record(op_l, resp_l)
            be = _worse(be, resp_l.backward_error.max())
            if on_operator is not None:
                on_operator('loo', ds.label, op_l, resp_l, None)
            del op_l
    k_pool, sc_pool = None, None
    if pooled_estimate:
        op_p = build(pool.inputs(), None)
        resp_p = solve(op_p, w, modes, detectors)
        k_pool = resp_p.K
        sc_pool = operator_scalars(op_p)
        recs['pooled'] = _op_record(op_p, resp_p)
        be = _worse(be, resp_p.backward_error.max())
        if on_operator is not None:
            on_operator('pooled', None, op_p, resp_p, None)
    names = list(sc_rep[0])
    scalars = {n: {'replicas': np.array([s.get(n, np.nan) for s in sc_rep]),
                   'pooled': None if sc_pool is None else sc_pool.get(n),
                   'loo': (np.array([s.get(n, np.nan) for s in sc_loo]) if loo else None)}
               for n in names}
    cfg = dict(op_kw, mesh=mesh, shape_source=shape_source, binding=None,
               pooled_estimate=pooled_estimate, loo=loo,
               flow=None if network is None else network.fingerprint(),
               pooled_definition='replica-mean matrices and moments (own moments as shapes = '
                                 'the pooled shapes); decay constants sum decay_rate / sum '
                                 'delayed production; the same flow network',
               loo_definition='pooled-matrix estimate without replica j (leave-one-out pooled '
                              'shapes); the same flow network')
    if delayed_columns is not None:          # the same replaced columns everywhere
        cfg['delayed_columns'] = delayed_columns.label
        for key in ('pooled_definition', 'loo_definition'):
            cfg[key] = cfg[key].replace('the same flow network',
                                        'the same flow network (none: static fuel) and the '
                                        'same replaced delayed-born columns')
    return ReplicaKernels(w, labels, det_names, mode_names, np.array(k_rep), k_pool,
                          np.array(k_loo) if loo else None, scalars, cfg, recs, be)


def _flow_static_twin(case, omega, datasets, gates_in, mesh, labels, *,
                      prefix: str = 'static_fuel') -> dict:
    """The identity checks of a flowing exports case on its static
    operators: every operator label's configuration without
    its flow, built and solved exactly as the case without the flow keys
    builds its replica operators (``tfm.replica_kernels`` / ``build_operator``,
    own mode and detector objects), fed to an identity-only
    :class:`~msrnoise.workflows.tfm_exports.ExportsEvaluation` (no
    reporting), so its identity rows are those of the flow-free case bit
    for bit. Labels whose configurations without the flow are equal (a
    variant that changes only ``flow``) share one static operator and solve
    per replica: each replica's operator is evaluated for
    every label of its group in label order, and the evaluation's rows keep
    the label order of the case. Returns {'arrays' (npz ``static_fuel_*``),
    'gates', 'records', 'backward_error_max'}. The
    configurations lose ``delayed_columns`` too (eigen columns), so a case
    with replaced delayed-born columns gets the identity rows of the case
    without the key; ``prefix`` names its npz arrays (``eigen_columns`` for
    a static case with the key)."""
    from ..tfm.operator import build_operator
    from .tfm_exports import ExportsEvaluation
    src = case['source']
    mode_pairs, det_pairs = build_modes(case), build_detectors(case)
    modes = [m for _, m in mode_pairs]
    dets = [d for _, d in det_pairs]
    p5 = ExportsEvaluation(dict(case, reporting=None), omega, mode_pairs, det_pairs, datasets,
                           gates_in, None)
    configs = [(label, {k: v for k, v in oc.items() if k not in ('flow', 'delayed_columns')})
               for label, oc in _operator_configs(case)]
    groups = []                  # [(static configuration, [labels])], by first label
    for label, oc in configs:
        for g_oc, g_labels in groups:
            if g_oc == oc:
                g_labels.append(label)
                break
        else:
            groups.append((oc, [label]))
    for label, _ in configs:     # the identity rows in the case's label order
        p5.rows.setdefault(label, {})
    arrays, k_by_label, be, k_static = {}, {}, 0.0, []
    ks = {label: [] for label, _ in configs}
    bes = {label: [] for label, _ in configs}
    for oc, g_labels in groups:

        def on_op(kind, rlabel, op, resp, ds, oc=oc, g_labels=g_labels):
            if kind != 'replica':
                return
            for label in g_labels:
                ks[label].append(resp.K)
                bes[label].append(resp.backward_error)
                if label == PRIMARY:
                    k_static.append(op.k)
                p5.on_replica(label, oc, op, resp, ds)
        if len(datasets) >= 2:
            rk = tfm.replica_kernels(
                datasets, mesh, omega, modes, dets, grouping=oc['grouping'],
                normalization=oc['normalization'], kernel_policy=oc['kernel_policy'],
                delayed_kernel=oc['delayed_kernel'], binding=None,
                shape_source=oc['shape_source'], allow_typeblind=src['allow_typeblind'],
                absorption_kernel=oc['absorption_kernel'],
                **_bk(oc), pooled_estimate=False, loo=False,
                on_operator=on_op)
            be = _worse(be, rk.backward_error_max)
        else:
            ds = datasets[0]
            op = build_operator(ds, mesh, grouping=oc['grouping'],
                                normalization=oc['normalization'],
                                kernel_policy=oc['kernel_policy'],
                                delayed_kernel=oc['delayed_kernel'], binding=None,
                                shape_moments=None, allow_typeblind=src['allow_typeblind'],
                                absorption_kernel=oc['absorption_kernel'], **_bk(oc))
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
    for label, _ in configs:
        be = _worst_of([be] + [float(b.max()) for b in bes[label]])
        k_by_label[label] = np.array(ks[label])
        _store(arrays, _array_key(f'{prefix}_K', label), np.array(ks[label]))
        _store(arrays, _array_key(f'{prefix}_backward_error', label), np.array(bes[label]))
    arrays[f'{prefix}_k'] = np.array(k_static)
    fin = p5.finish(k_by_label, labels=labels)
    if 'delayed_columns' not in case['operator']:
        definition = (
            'the identity checks of the case\'s static operators (every operator label without '
            'its flow; eigenvalue columns): built and solved as the case without the flow keys '
            'builds its replica operators, so these identity rows equal that case\'s bit for bit; '
            'labels whose configurations without the flow are equal share one static operator per '
            'replica; npz static_fuel_K[_variant_<id>] [replica, omega, detector, mode] and '
            'static_fuel_k (the primary\'s Perron roots, equal to the flowing operators\' '
            'k_static)')
    else:                                  # the eigen-column twin
        definition = (
            f'the identity checks of the case\'s eigen-column operators (every operator label '
            f'without its delayed-column set{" and its flow" if "flow" in case["operator"] else ""}'
            f'; eigenvalue columns, static fuel): built and solved as the case without these keys '
            f'builds its replica operators, so these identity rows equal that case\'s bit for bit; '
            f'labels whose configurations without them are equal share one operator per replica; '
            f'npz {prefix}_K[_variant_<id>] [replica, omega, detector, mode] and {prefix}_k (the '
            f'primary\'s Perron roots)')
    records = dict(fin['records'], gates=sorted(fin['gates']), definition=definition)
    return {'arrays': arrays, 'gates': fin['gates'], 'records': records,
            'backward_error_max': be}


def _run_exports_flow(case, omega) -> dict:
    """An exports case with ``operator.flow`` (module docstring):
    the networks from the pinned volume record or from the volumes in the
    exports, the static operators'
    identity checks (:func:`_flow_static_twin`, with verification.identity),
    then the flowing operators (primary, variants, the pooled and
    leave-one-out estimates for the statistics, the flowing cross mesh) with
    the flow checks and the reporting. With
    ``operator.delayed_columns`` every operator with a set takes its
    replaced delayed-born columns (the twin loses them), the primary of a set
    of two or more is evaluated with each kernel alone (the kernel term), and
    the manifest gets the ``delayed_columns`` block."""
    from ..tfm.operator import FLOW_APPLICABILITY, build_operator
    from ..tfm.flow import FLOW_APPROXIMATIONS
    from .tfm_exports import ExportsEvaluation
    src = case['source']
    mesh = src['mesh']
    _require_volumes(case)
    datasets, gates_in, inputs, labels = _open_exports(case)
    _require_fuel_salt(datasets)
    rep = case.get('reporting') or {}
    cm = rep.get('cross_mesh')
    configs = _operator_configs(case)
    specs = [(label, oc['flow'], mesh) for label, oc in configs]
    if cm is not None:
        if any(label == CROSS_MESH for label, _ in configs):     # the loader refuses it
            raise RuntimeError(f'variant id {CROSS_MESH!r} collides with the cross-mesh '
                               'operator\'s flow-network label')
        specs.append((CROSS_MESH, cm['operator']['flow'], cm['mesh']))
    vrs, evs, nets, net_recs, cache = {}, {}, {}, {}, {}
    from_exports = []                     # labels whose flow names no volume record
    for label, spec, m in specs:
        pin = spec['volume_record']['sha256'] if 'volume_record' in spec else None
        if pin is None:
            from_exports.append(label)
            if m not in evs:
                evs[m] = _export_volumes(datasets, m)
        elif pin not in vrs:
            vrs[pin] = _load_volume_record(case['flow_volume_records'][label], pin)
            _check_volume_pins(datasets, vrs[pin])
        key = (json.dumps(spec['network'], sort_keys=True), pin, m)
        if key not in cache:
            cache[key] = _flow_network(spec, evs[m] if pin is None else vrs[pin], datasets[0],
                                       m, label)
        nets[label], net_recs[label] = cache[key]
    volume_rule = VOLUME_RULE if vrs else EXPORT_VOLUME_RULE
    dcols = 'delayed_columns' in case['operator']        # replaced columns
    bindings = {}
    if dcols:
        bindings, inputs['delayed_columns'] = _bind_dc_sets(case, datasets)
    inputs['flow'] = {
        'volume_records': {pin: {k: v[k] for k in ('path', 'sha256', 'npz_path', 'npz_sha256')}
                           for pin, v in vrs.items()},
        'networks': {label: {'kind': r['kind'], 'mesh': r['mesh'],
                             'fingerprint': r['network']['fingerprint']}
                     for label, r in net_recs.items()},
        'network_records': 'manifest flow.networks', 'volume_rule': volume_rule}
    if from_exports:
        inputs['flow']['volumes_from_exports'] = {
            'operators': from_exports, 'rule': EXPORT_VOLUME_RULE,
            'meshes': {m: {'arrays': list(ev['arrays']), 'volumes_file': ev['source']}
                       for m, ev in evs.items()},
            'replicas': {ds.label: r['sha256'] for ds, r in zip(datasets, src['replicas'])}}
    mode_pairs, det_pairs = build_modes(case), build_detectors(case)
    modes = [m for _, m in mode_pairs]
    dets = [d for _, d in det_pairs]
    arrays, be_max = {}, 0.0
    static = None
    if case['verification'].get('identity') is not None:
        static = _flow_static_twin(case, omega, datasets, gates_in, mesh, labels)
        for key, val in static['arrays'].items():
            _store(arrays, key, val)
        be_max = _worse(be_max, static['backward_error_max'])
    p5 = ExportsEvaluation(case, omega, mode_pairs, det_pairs, datasets, gates_in, None,
                           flow=True)
    stats_cfg = rep.get('statistics')
    ops, replicas, k_by_label, flow_rows, stats_rk = {}, [], {}, {}, None
    dc_rows = {}
    for label, oc in configs:
        ks, bes, per, rows = [], [], [], []
        cols = _dc_columns_of(oc, bindings, mesh) if dcols else None
        dc_kw = {} if cols is None else {'delayed_columns': cols}
        drows = []

        def on_op(kind, rlabel, op, resp, ds, label=label, oc=oc, ks=ks, bes=bes, per=per,
                  rows=rows, drows=drows, cols=cols):
            if kind != 'replica':
                return
            ks.append(resp.K)
            bes.append(resp.backward_error)
            summ = _op_summary(op)
            summ.update(replica=ds.label, solve=_solve_record(resp, mode_pairs, det_pairs))
            per.append(summ)
            rows.append(_flow_row(ds.label, summ))
            if cols is not None:
                drows.append(_dc_row(ds.label, summ))
            if label == PRIMARY:
                replicas.append({'label': ds.label, 'k': op.k, 'sum_M': op.sum_M,
                                 'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1,
                                 'k_static': op.k_static,
                                 'drho_circ_pcm': summ['record']['flow']['drho_circ_pcm']})
            p5.on_replica(label, oc, op, resp, ds)
        want_stats = label == PRIMARY and stats_cfg is not None
        kw = dict(grouping=oc['grouping'], normalization=oc['normalization'],
                  kernel_policy=oc['kernel_policy'], delayed_kernel=oc['delayed_kernel'],
                  allow_typeblind=src['allow_typeblind'], absorption_kernel=oc['absorption_kernel'],
                  **_bk(oc))
        if len(datasets) >= 2:
            rk = _flow_replica_kernels(
                datasets, mesh, omega, modes, dets, nets[label], shape_source=oc['shape_source'],
                pooled_estimate=bool(want_stats and stats_cfg['pooled_estimate']),
                loo=bool(want_stats and stats_cfg['loo']), on_operator=on_op, **dc_kw, **kw)
            be_max = _worse(be_max, rk.backward_error_max)
            if want_stats:
                stats_rk = rk
        else:
            ds = datasets[0]
            op = build_operator(ds, mesh, binding=None, shape_moments=None, flow=nets[label],
                                **dc_kw, **kw)
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
        be_max = _worst_of([be_max] + [float(b.max()) for b in bes])
        k_by_label[label] = np.array(ks)
        _store(arrays, _array_key('K', label), np.array(ks))      # [replica, omega, det, mode]
        _store(arrays, _array_key('backward_error', label), np.array(bes))
        ops[label] = {'config': oc, 'per_replica': per}
        flow_rows[label] = rows
        if cols is not None:
            dc_rows[label] = drows
    arrays['replica_labels'] = np.array([ds.label for ds in datasets])
    arrays['k'] = np.array([r['k'] for r in replicas])
    arrays['sum_M'] = np.array([r['sum_M'] for r in replicas])
    _flow_arrays(arrays, flow_rows)
    kset = None
    if dcols:
        _dc_arrays(arrays, dc_rows)
        pb = bindings[(case['operator']['delayed_columns']['id'], mesh)]
        _store(arrays, 'delayed_columns_born_histories', pb.histories)
        if pb.is_kernel_set:
            kset = _dc_kernel_set(case, omega, datasets, mesh, modes, dets, pb,
                                  network=nets[PRIMARY])
            be_max = _worse(be_max, kset['backward_error_max'])
            _store(arrays, 'kernel_set_K', kset['K'])
            _store(arrays, 'kernel_set_ids', np.array(kset['ids']))
    cross = None
    if cm is not None:
        cop = cm['operator']
        mp, dp = dict(mode_pairs), dict(det_pairs)
        cross = _flow_replica_kernels(
            datasets, cm['mesh'], omega, [mp[m] for m in cm['modes']],
            [dp[d] for d in cm['detectors']], nets[CROSS_MESH], grouping=cop['grouping'],
            normalization=cop['normalization'], kernel_policy=cop['kernel_policy'],
            delayed_kernel=cop['delayed_kernel'], shape_source=cop['shape_source'],
            allow_typeblind=src['allow_typeblind'], absorption_kernel=cop['absorption_kernel'],
            **_bk(cop),
            pooled_estimate=False, loo=False,
            **({'delayed_columns': _dc_columns_of(cop, bindings, cm['mesh'])} if dcols else {}))
        be_max = _worse(be_max, cross.backward_error_max)
    mbe = case['verification']['max_backward_error']
    gates = {'backward_error': {
        'pass': be_max <= mbe, 'max': be_max, 'limit': mbe,
        'definition': 'componentwise backward error of every solve: the static operators of '
                      'the identity checks (every replica, primary and variants, when '
                      'verification.identity is given) and the flowing operators (every '
                      'replica, primary and variants, and the pooled, leave-one-out and '
                      'cross-mesh operators when computed)'}}
    if kset is not None:
        gates['backward_error']['definition'] += '; the per-kernel flowing primaries included'
    fin = p5.finish(k_by_label, stats_rk=stats_rk, cross=cross, labels=labels, kernel_set=kset)
    sp_be = p5.prim.get('spatial_be', [])
    if sp_be:
        gates['backward_error']['max'] = _worst_of([be_max] + sp_be)
        gates['backward_error']['pass'] = gates['backward_error']['max'] <= mbe
        gates['backward_error']['definition'] += '; the spatial solves included'
    if static is not None:
        gates.update(static['gates'])
    gates.update(fin['gates'])
    for key, val in fin['arrays'].items():
        _store(arrays, key, val)
    reporting = fin['records']
    if static is not None:
        reporting['static_fuel'] = static['records']
    flow_rec = {'applicability': FLOW_APPLICABILITY, 'networks': net_recs,
                'per_operator': flow_rows, 'definition': FLOW_RECORD_DEFINITION,
                'approximations': [dict(a) for a in FLOW_APPROXIMATIONS],
                'volume_rule': volume_rule,
                'static_operators': ('the identity checks on the static operators (reporting.'
                                     'static_fuel; npz static_fuel_*)' if static is not None else
                                     'not computed (no verification.identity)'),
                'arrays': {f'flow_{k}': '(replica,) per operator label (_variant_<id>)'
                           for k in FLOW_ARRAY_KEYS}}
    out = dict(case=case, omega=omega, arrays=arrays, mode_pairs=mode_pairs,
               det_pairs=det_pairs, gates=gates, operators=ops, kernel_form_report=None,
               inputs=inputs, model=None, replicas=replicas,
               fallback_sensitivity='not applicable: no fixed-source binding (refused with '
                                    'operator.flow)',
               reporting=reporting, flow=flow_rec, applicability=FLOW_APPLICABILITY)
    if dcols:
        out['delayed_columns'] = _dc_record(case, inputs['delayed_columns'], dc_rows, kset,
                                            FLOW_APPLICABILITY)
    return out


# --------------------------- replaced delayed-born columns

DC_RECORD_DEFINITION = (
    'replaced delayed-born columns: per binding (set id and mesh) the kernels, their '
    'checks (msrnoise.tfm.validate.bind_delayed_columns) and the pooled born histories per bin; '
    'per operator label with a set and replica: the share of steady births in the replaced '
    '(delayed-born) states (sum x0 = 1), the share in states the eigen operator lacks, the eigen '
    'production the columns replace (over sum M) and the share of the replaced columns\' steady '
    'production landing in bins without a state of its receiving group')
DC_ARRAY_KEYS = ('replaced_state_birth_share', 'new_state_birth_share',
                 'replaced_eigen_production_share', 'dropped_replaced_production_share')


def _require_dc_salt(datasets) -> None:
    """Delayed-column kernels replace the delayed-born columns of
    fuel-salt (MSRE) exports: refused (ConfigError) on any other producer, e.g. a
    solid-fuel TRIGA export."""
    from ..tfm import readers
    bad = [f'{ds.label} ({ds.producer.label})' for ds in datasets
           if not readers.rules_of(ds.producer).fuel_salt(ds)]
    if bad:
        raise config.ConfigError(f'operator.delayed_columns needs fuel-salt (MSRE) exports; '
                                 f'refused on {bad}')


def _dc_needs(case) -> list:
    """[(set id, mesh)] of every operator with a delayed-column set: the
    primary and the variants on the source mesh, the cross-mesh operator on
    its mesh (first appearance order)."""
    out = []
    for _, oc in _operator_configs(case):
        dc = oc.get('delayed_columns')
        if dc is not None and (dc['id'], dc['mesh']) not in out:
            out.append((dc['id'], dc['mesh']))
    cm = (case.get('reporting') or {}).get('cross_mesh')
    if cm is not None and cm['operator'].get('delayed_columns') is not None:
        dc = cm['operator']['delayed_columns']
        if (dc['id'], dc['mesh']) not in out:
            out.append((dc['id'], dc['mesh']))
    return out


def _bind_dc_sets(case, datasets) -> tuple:
    """Open every pinned delayed-column set once (checked against its pins) and bind
    it on each mesh that uses it (:func:`msrnoise.tfm.validate.
    bind_delayed_columns`). Returns ({(set id, mesh): binding}, the manifest
    ``inputs.delayed_columns`` record)."""
    from ..tfm import validate
    sets = case['delayed_columns_sets']
    opened, bindings = {}, {}
    for sid, mesh in _dc_needs(case):
        if sid not in opened:
            opened[sid] = [validate.open_artifact(k['resolved_path'], pin=k['sha256'])
                           for k in sets[sid]['kernels']]
        bindings[(sid, mesh)] = validate.bind_delayed_columns(
            opened[sid], datasets, mesh=mesh, ids=[k['id'] for k in sets[sid]['kernels']],
            set_id=sid)
    rec = {}
    for sid, kerns in opened.items():
        rec[sid] = {'id': sid, 'kernels': [
            {'id': k['id'], 'path': k['path'], 'npz_sha256': k['sha256'],
             'manifest_sha256': kern.manifest_sha256, 'label': kern.label,
             'p1_checks': kern.checks.to_dict()}
            for k, kern in zip(sets[sid]['kernels'], kerns)],
            'bindings': {mesh: dict(b.describe(), binding=b.record.to_dict(),
                                    born_histories=b.histories,
                                    pooled_column_rel_se=b.pooled_column_rel_se)
                         for (s, mesh), b in bindings.items() if s == sid}}
    return bindings, rec


def _dc_columns_of(oc, bindings, mesh):
    """The pooled :class:`~msrnoise.tfm.operator.DelayedColumns` of an
    operator configuration on ``mesh`` (None: eigen columns)."""
    dc = oc.get('delayed_columns')
    return None if dc is None else bindings[(dc['id'], mesh)].columns


def _dc_row(replica, summ) -> dict:
    """The delayed-column scalars of one operator (its summary's record;
    :data:`DC_RECORD_DEFINITION`)."""
    r = summ['record']['delayed_columns']
    par = summ['parameters']['operator']
    return dict({'replica': replica, 'k': summ['k'], 'beta_op': par['beta'],
                 'Lambda_c_op_s': par['Lambda_c_s']},
                **{k: r[k] for k in DC_ARRAY_KEYS + ('n_replaced_states', 'n_new_states')})


def _dc_arrays(arrays, dc_rows) -> None:
    """npz ``delayed_columns_<key>[_variant_<id>]`` (replica,) of the rows of
    the operator labels with replaced columns."""
    for label, rows in dc_rows.items():
        for key in DC_ARRAY_KEYS:
            _store(arrays, _array_key(f'delayed_columns_{key}', label),
                   np.array([r[key] for r in rows]))


def _dc_kernel_set(case, omega, datasets, mesh, modes, dets, binding, network=None) -> dict:
    """The primary with each kernel of its delayed-column set alone
    (the kernel term): the primary's configuration (pooled shapes from the
    eigenvalue moments as the primary, its flow network when it flows),
    every replica, the kernel's own columns. Returns {'ids', 'set_id', 'K'
    (kernel, replica, omega, det, mode), 'records' (per kernel: per replica
    k, beta^op, Lambda_c^op and the shares), 'backward_error_max',
    'term_record'}."""
    from ..tfm.operator import build_operator
    from .tfm_exports import dc_kernel_term
    src = case['source']
    oc = dict(case['operator'])
    kw = dict(grouping=oc['grouping'], normalization=oc['normalization'],
              kernel_policy=oc['kernel_policy'], delayed_kernel=oc['delayed_kernel'],
              allow_typeblind=src['allow_typeblind'], absorption_kernel=oc['absorption_kernel'],
              **_bk(oc))
    ks_all, be_all, recs = [], 0.0, {}
    for kid, cols, kern in zip(binding.ids, binding.member_columns, binding.kernels):
        ks, bes, rows = [], [], []

        def on_op(kind, rlabel, op, resp, ds, ks=ks, bes=bes, rows=rows):
            if kind != 'replica':
                return
            ks.append(resp.K)
            bes.append(float(resp.backward_error.max()))
            summ = {'k': op.k, 'parameters': op.parameters(),
                    'record': {'delayed_columns': op.record()['delayed_columns']}}
            rows.append(_dc_row(ds.label, summ))
        if len(datasets) >= 2:
            _flow_replica_kernels(datasets, mesh, omega, modes, dets, network,
                                  shape_source=oc['shape_source'], pooled_estimate=False,
                                  loo=False, on_operator=on_op, delayed_columns=cols, **kw)
        else:
            ds = datasets[0]
            op = build_operator(ds, mesh, binding=None, shape_moments=None, flow=network,
                                delayed_columns=cols, **kw)
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
        ks_all.append(np.array(ks))
        be_all = _worst_of([be_all] + bes)
        recs[kid] = {'kernel': kern.label, 'npz_sha256': (kern.files.get('npz') or {}).get('sha256'),
                     'columns': cols.label, 'per_replica': rows,
                     'backward_error_max': _worst_of(bes)}
    return {'ids': list(binding.ids), 'set_id': binding.set_id, 'K': np.array(ks_all),
            'records': recs, 'backward_error_max': be_all, 'term_record': dc_kernel_term(datasets),
            'kind': 'delayed-column kernel set'}


def _dc_record(case, bind_rec, dc_rows, kset, applicability) -> dict:
    """The manifest ``delayed_columns`` block."""
    out = {'definition': DC_RECORD_DEFINITION, 'applicability': applicability,
           'sets': bind_rec, 'per_operator': dc_rows,
           'operators': {label: (None if oc.get('delayed_columns') is None
                                 else {'set_id': oc['delayed_columns']['id'],
                                       'mesh': oc['delayed_columns']['mesh']})
                         for label, oc in _operator_configs(case)},
           'grouping': 'pooled only; a variant with delayed_columns null has eigen '
                       'columns',
           'kernels': 'replaced elements: the operator\'s eigenvalue-moment form from the '
                      'columns\' own moments, the same for every replica',
           'arrays': {f'delayed_columns_{k}': '(replica,) per operator label with a set '
                                              '(_variant_<id>)' for k in DC_ARRAY_KEYS}}
    cm = (case.get('reporting') or {}).get('cross_mesh')
    if cm is not None:
        out['operators'][f'cross_mesh:{cm["id"]}'] = {
            'set_id': cm['operator']['delayed_columns']['id'],
            'mesh': cm['operator']['delayed_columns']['mesh']}
    if kset is not None:
        out['kernel_set'] = {'set_id': kset['set_id'], 'kernel_ids': kset['ids'],
                             'per_kernel': kset['records'],
                             'definition': 'the primary with each kernel of its set alone '
                                           '(npz kernel_set_K [kernel, replica, omega, detector, '
                                           'mode]); reporting.statistics.band carries the kernel '
                                           'term se_ker'}
    return out


def _run_exports_dc(case, omega) -> dict:
    """A static exports case with ``operator.delayed_columns``
    (module docstring): the sets bound per mesh, the identity checks on the
    eigen-column operators (:func:`_flow_static_twin`, prefix
    ``eigen_columns``, with verification.identity), then the operators
    (primary with its set, variants with theirs or eigen columns, the pooled
    and leave-one-out estimates, the per-kernel primaries of a set of two or
    more, the cross mesh with its set) with the replaced-column checks and the
    reporting."""
    from ..tfm.operator import build_operator
    from .tfm_exports import ExportsEvaluation, applicability
    src = case['source']
    mesh = src['mesh']
    datasets, gates_in, inputs, labels = _open_exports(case)
    _require_dc_salt(datasets)
    appl = applicability(datasets)
    rep = case.get('reporting') or {}
    cm = rep.get('cross_mesh')
    bindings, inputs['delayed_columns'] = _bind_dc_sets(case, datasets)
    mode_pairs, det_pairs = build_modes(case), build_detectors(case)
    modes = [m for _, m in mode_pairs]
    dets = [d for _, d in det_pairs]
    arrays, be_max = {}, 0.0
    twin = None
    if case['verification'].get('identity') is not None:
        twin = _flow_static_twin(case, omega, datasets, gates_in, mesh, labels,
                                 prefix='eigen_columns')
        for key, val in twin['arrays'].items():
            _store(arrays, key, val)
        be_max = _worse(be_max, twin['backward_error_max'])
    p5 = ExportsEvaluation(case, omega, mode_pairs, det_pairs, datasets, gates_in, None,
                           delayed_columns=True)
    stats_cfg = rep.get('statistics')
    ops, replicas, k_by_label, dc_rows, stats_rk = {}, [], {}, {}, None
    for label, oc in _operator_configs(case):
        cols = _dc_columns_of(oc, bindings, mesh)
        ks, bes, per, rows = [], [], [], []

        def on_op(kind, rlabel, op, resp, ds, label=label, oc=oc, ks=ks, bes=bes, per=per,
                  rows=rows, cols=cols):
            if kind != 'replica':
                return
            ks.append(resp.K)
            bes.append(resp.backward_error)
            summ = _op_summary(op)
            summ['record']['applicability'] = appl
            summ.update(replica=ds.label, solve=_solve_record(resp, mode_pairs, det_pairs))
            per.append(summ)
            if cols is not None:
                rows.append(_dc_row(ds.label, summ))
            if label == PRIMARY:
                replicas.append({'label': ds.label, 'k': op.k, 'sum_M': op.sum_M,
                                 'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1})
            p5.on_replica(label, oc, op, resp, ds)
        want_stats = label == PRIMARY and stats_cfg is not None
        kw = dict(grouping=oc['grouping'], normalization=oc['normalization'],
                  kernel_policy=oc['kernel_policy'], delayed_kernel=oc['delayed_kernel'],
                  allow_typeblind=src['allow_typeblind'], absorption_kernel=oc['absorption_kernel'],
                  **_bk(oc))
        pooled = bool(want_stats and stats_cfg['pooled_estimate'])
        loo = bool(want_stats and stats_cfg['loo'])
        if len(datasets) >= 2:
            if cols is None:              # eigen columns: as the case without the key
                rk = tfm.replica_kernels(datasets, mesh, omega, modes, dets, binding=None,
                                         shape_source=oc['shape_source'], pooled_estimate=pooled,
                                         loo=loo, on_operator=on_op, **kw)
            else:
                rk = _flow_replica_kernels(datasets, mesh, omega, modes, dets, None,
                                           shape_source=oc['shape_source'],
                                           pooled_estimate=pooled, loo=loo, on_operator=on_op,
                                           delayed_columns=cols, **kw)
            be_max = _worse(be_max, rk.backward_error_max)
            if want_stats:
                stats_rk = rk
        else:
            ds = datasets[0]
            op = build_operator(ds, mesh, binding=None, shape_moments=None, delayed_columns=cols,
                                **kw)
            on_op('replica', ds.label, op, tfm.solve(op, omega, modes, dets), ds)
            del op
        be_max = _worst_of([be_max] + [float(b.max()) for b in bes])
        k_by_label[label] = np.array(ks)
        _store(arrays, _array_key('K', label), np.array(ks))      # [replica, omega, det, mode]
        _store(arrays, _array_key('backward_error', label), np.array(bes))
        ops[label] = {'config': oc, 'per_replica': per}
        if cols is not None:
            dc_rows[label] = rows
    arrays['replica_labels'] = np.array([ds.label for ds in datasets])
    arrays['k'] = np.array([r['k'] for r in replicas])
    arrays['sum_M'] = np.array([r['sum_M'] for r in replicas])
    _dc_arrays(arrays, dc_rows)
    pdc = case['operator']['delayed_columns']
    pb = bindings[(pdc['id'], mesh)]
    _store(arrays, 'delayed_columns_born_histories', pb.histories)
    kset = None
    if pb.is_kernel_set:
        kset = _dc_kernel_set(case, omega, datasets, mesh, modes, dets, pb)
        be_max = _worse(be_max, kset['backward_error_max'])
        _store(arrays, 'kernel_set_K', kset['K'])
        _store(arrays, 'kernel_set_ids', np.array(kset['ids']))
    cross = None
    if cm is not None:
        cop = cm['operator']
        mp, dp = dict(mode_pairs), dict(det_pairs)
        cross = _flow_replica_kernels(
            datasets, cm['mesh'], omega, [mp[m] for m in cm['modes']],
            [dp[d] for d in cm['detectors']], None, grouping=cop['grouping'],
            normalization=cop['normalization'], kernel_policy=cop['kernel_policy'],
            delayed_kernel=cop['delayed_kernel'], shape_source=cop['shape_source'],
            allow_typeblind=src['allow_typeblind'], absorption_kernel=cop['absorption_kernel'],
            **_bk(cop),
            pooled_estimate=False, loo=False,
            delayed_columns=_dc_columns_of(cop, bindings, cm['mesh']))
        be_max = _worse(be_max, cross.backward_error_max)
    mbe = case['verification']['max_backward_error']
    gates = {'backward_error': {
        'pass': be_max <= mbe, 'max': be_max, 'limit': mbe,
        'definition': 'componentwise backward error of every solve: the eigen-column operators '
                      'of the identity checks (every replica, primary and variants, when '
                      'verification.identity is given) and the operators of the case (every '
                      'replica, primary and variants, the pooled, leave-one-out, per-kernel and '
                      'cross-mesh operators when computed)'}}
    fin = p5.finish(k_by_label, stats_rk=stats_rk, cross=cross, labels=labels, kernel_set=kset)
    sp_be = p5.prim.get('spatial_be', [])
    if sp_be:
        gates['backward_error']['max'] = _worst_of([be_max] + sp_be)
        gates['backward_error']['pass'] = gates['backward_error']['max'] <= mbe
        gates['backward_error']['definition'] += '; the spatial solves included'
    if twin is not None:
        gates.update(twin['gates'])
    gates.update(fin['gates'])
    for key, val in fin['arrays'].items():
        _store(arrays, key, val)
    reporting = fin['records']
    if twin is not None:
        reporting['eigen_columns'] = twin['records']
    return dict(case=case, omega=omega, arrays=arrays, mode_pairs=mode_pairs,
                det_pairs=det_pairs, gates=gates, operators=ops, kernel_form_report=None,
                inputs=inputs, model=None, replicas=replicas,
                fallback_sensitivity='not applicable: no fixed-source binding (refused with '
                                     'operator.delayed_columns)',
                reporting=reporting,
                delayed_columns=_dc_record(case, inputs['delayed_columns'], dc_rows, kset, appl),
                applicability=appl)


def _check_register(case) -> None:
    """Verify a pinned discrepancy register (``reporting.register``: file
    sha256 equal to the pin, schema, unique ids) at the start of the run, so
    a wrong pin is refused (TFMDataError / ConfigError, exit 2) before any
    export is opened; the reconciliation re-reads and re-verifies it."""
    reg = (case.get('reporting') or {}).get('register')
    if reg is not None:
        from ..tfm.compare import load_register
        load_register(reg['resolved_path'], reg['sha256'])


def run(case_path, *, chunk=None, merge=None) -> dict:
    """Load, validate and run a TFM case; returns the result for
    :func:`write_outputs`. ``chunk`` = (i, N) returns a
    chunk's partial result (``result['chunk_state']``, :func:`write_chunk`);
    ``merge`` = the chunk output directories (:func:`load_chunks`) returns the
    result of the unchunked run from them."""
    t0 = time.time()
    case = config.load_tfm_case(case_path)
    _operator_configs(case)                # unique operator labels, before any computation
    _check_register(case)                  # a pinned register is verified before any solve
    threads = thread_record(case['threads'])
    omega = noise.frequency_grid(case['frequency'])
    partials = chunk_meta = None
    if (chunk is not None or merge is not None) and case['source_kind'] == 'exports' and (
            'flow' in case['operator'] or 'delayed_columns' in case['operator']):
        raise config.ConfigError('replica chunking (--chunk, --merge) supports static '
                                 'exports cases without operator.flow and '
                                 'operator.delayed_columns')
    if merge is not None:
        partials, chunk_meta = load_chunks(case, merge)
    if case['source_kind'] == 'manufactured':
        if chunk is not None:          # one unit of work: chunk 0 holds the whole case
            res = _manufactured_chunk(case, omega, chunk)
        elif partials is not None:
            res = _manufactured_merge(case, partials)
        else:
            res = _run_manufactured(case, omega)
    else:
        res = _run_exports(case, omega, chunk=chunk, partials=partials)
    if chunk is not None:
        res.update(case=case, chunk=tuple(int(x) for x in chunk), threads=threads,
                   wall_time_s=time.time() - t0,
                   peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024)
        return res
    if chunk_meta is not None:
        res['chunks'] = chunk_meta
    res['threads'] = threads
    res['passed'] = bool(all(g['pass'] for g in res['gates'].values()))
    res['wall_time_s'] = time.time() - t0
    res['peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return res


def gate_passed(result: dict) -> bool:
    return bool(result['passed'])


# ----------------------------------------------------------------- outputs

def _per_operator(operators: dict, keys) -> dict:
    """Per operator label, the given summary keys of every replica (one row,
    'manufactured', for a manufactured source)."""
    out = {}
    for label, r in operators.items():
        rows = r['per_replica'] if 'per_replica' in r else [r]
        out[label] = [dict({'replica': x.get('replica', 'manufactured')},
                           **{k: x[k] for k in keys}) for x in rows]
    return out


def write_outputs(result: dict, output_dir=None) -> Path:
    """Write resolved_config.json, tfm_kernel.npz and (last, atomically)
    manifest.json into a fresh directory (run_case behaviour)."""
    case = result['case']
    out_dir = Path(output_dir or case['outputs']['dir']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'manifest.json'
    lock_path = out_dir / '.writing'
    with lock_path.open('x'):
        pass
    try:
        if any((out_dir / name).exists() for name in OUTPUT_NAMES):
            raise FileExistsError(f'{out_dir}: output exists; choose a fresh --output-dir')
        source_sha = _source_hash()
        config_path = out_dir / 'resolved_config.json'
        config_path.write_text(json.dumps(case['resolved_config'], indent=2, sort_keys=True,
                                          allow_nan=False) + '\n')
        npz_path = out_dir / ARTIFACT
        mp, dp = result['mode_pairs'], result['det_pairs']
        np.savez(npz_path, omega=result['omega'], **result['arrays'],
                 mode_ids=np.array([i for i, _ in mp]), mode_names=np.array([m.name for _, m in mp]),
                 detector_ids=np.array([i for i, _ in dp]),
                 detector_names=np.array([d.name for _, d in dp]),
                 axes=np.array(['omega', 'detector', 'mode'] if case['source_kind'] == 'manufactured'
                               else ['replica', 'omega', 'detector', 'mode']),
                 applicability=np.array(result.get('applicability',
                                                   APPLICABILITY[case['source_kind']])),
                 case_sha256=np.array(case['sha256']),
                 physics_sha256=np.array(case['physics_sha256']),
                 source_sha256=np.array(source_sha))
        versions = {name: importlib.metadata.version(name)
                    for name in ('numpy', 'scipy', 'PyYAML', 'jsonschema', 'referencing')}
        kind = case['source_kind']
        modes_info = [dict(m.describe(), id=i, name=m.name) for i, m in mp]
        manifest = dict(
            artifact_schema_version=1, kind='tfm-c kernel case', case_name=case['name'],
            case_sha256=case['sha256'], physics_sha256=case['physics_sha256'],
            source_sha256=source_sha, source_kind=kind,
            applicability=result.get('applicability', APPLICABILITY[kind]),
            msrnoise_version=__version__, python_version=platform.python_version(),
            dependency_versions=versions, platform=platform.platform(),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            frequency_unit='rad/s', harmonic_convention='exp(+i*omega*t)',
            axes=dict(_axes_record(mp, dp), npz_K=(['omega', 'detector', 'mode']
                                                   if kind == 'manufactured' else
                                                   ['replica', 'omega', 'detector', 'mode'])),
            frequency=case['frequency'], n_omega=int(result['omega'].size),
            inputs=result['inputs'], replicas=result['replicas'],
            model=result['model'],
            operator=case['operator'], variants=case['variants'],
            grouping=case['operator']['grouping'],
            kernel_policy=_per_operator(result['operators'], ('kernel_policy', 'form_shares')),
            parameters=_per_operator(result['operators'], ('parameters', 'residue')),
            fallback_sensitivity=result['fallback_sensitivity'],
            delayed_kernel=case['operator']['delayed_kernel'],
            shape_source=case['operator']['shape_source'],
            closures=[{'id': d['id'], 'closure': d.get('closure'),
                       'closure_status': d.get('closure_status')}
                      for d in modes_info if d['kind'] == 'absorption'],
            born_type_independence_assumption=tfm.BORN_TYPE_ASSUMPTION,
            operators=result['operators'], kernel_form_report=result['kernel_form_report'],
            reporting=result.get('reporting'),
            verification=dict(case['verification'], gates=result['gates']),
            verification_passed=gate_passed(result),
            threads=result['threads'], repo=repo_state(),
            wall_time_s=result['wall_time_s'], peak_rss_bytes=result['peak_rss_bytes'],
            output_path_convention='relative to invocation CWD unless --output-dir supplied',
            artifact=npz_path.name,
            artifacts_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (npz_path, config_path)})
        waivers = [dict(g['waiver'], gate_record_id=g['id'])
                   for g in ((result.get('inputs') or {}).get('gate_records') or [])
                   if isinstance(g, dict) and 'waiver' in g]
        if waivers:           # a waiver of a gate record makes the run caveated
            manifest['gate_record_waivers'] = waivers
            manifest['caveated'] = True
        if result.get('flow') is not None:        # flowing fuel
            manifest['flow'] = result['flow']
        if result.get('delayed_columns') is not None:     # replaced delayed-born columns
            manifest['delayed_columns'] = result['delayed_columns']
        if result.get('chunks') is not None:     # merged from chunks
            manifest['chunks'] = result['chunks']
        bk = case['operator'].get('born_kernels', 'independent')
        if bk != 'independent':                   # as the primary's operators record it
            blind = case['operator']['grouping'] == 'blind'
            if not blind:                         # the assumption is not made
                manifest['born_type_independence_assumption'] = None
            manifest['born_kernels'] = {
                'primary': bk,
                'definition': ("grouping blind: one born group, identical to 'independent' "
                               '(the assumption stands)' if blind
                               else tfm.BORN_KERNELS_DEFINITION)}
        temporary = out_dir / 'manifest.json.tmp'
        temporary.write_text(json.dumps(_jsonable(manifest), indent=1, sort_keys=True,
                                        allow_nan=False) + '\n')
        temporary.replace(manifest_path)          # the manifest is the completion marker
    finally:
        lock_path.unlink(missing_ok=True)
    return manifest_path


# ------------------------------------------- replica chunking

CHUNK_STATE = 'tfm_chunk.pkl'
CHUNK_MANIFEST = 'chunk_manifest.json'
CHUNK_KIND = 'tfm-c kernel case chunk'


def parse_chunk(text: str) -> tuple:
    """'i/N' -> (i, N) with 0 <= i < N (ValueError otherwise)."""
    try:
        i, n = (int(x) for x in str(text).split('/'))
    except ValueError:
        raise ValueError(f'--chunk {text!r}: expected i/N (integers)') from None
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f'--chunk {text!r}: need N >= 1 and 0 <= i < N')
    return i, n


def _manufactured_chunk(case, omega, chunk) -> dict:
    """A manufactured case has no replicas: chunk 0 computes the whole case (its result
    without the case and the mode and detector objects, which the merge rebuilds as
    descriptions), every other chunk nothing."""
    if int(chunk[0]) != 0:
        return {'chunk_state': None}
    res = _run_manufactured(case, omega)
    mp, dp = res['mode_pairs'], res['det_pairs']
    keep = {k: v for k, v in res.items() if k not in ('case', 'mode_pairs', 'det_pairs')}
    keep['mode_info'] = [(i, m.describe(), m.name, m.unit) for i, m in mp]
    keep['det_info'] = [(i, d.describe(), d.name, d.unit) for i, d in dp]
    return {'chunk_state': keep}


class _Described:
    """A mode or detector by its description (the merge of a manufactured case)."""

    def __init__(self, describe, name, unit):
        self._d, self.name, self.unit = describe, name, unit

    def describe(self):
        return dict(self._d)


def _manufactured_merge(case, partials) -> dict:
    full = [pt for pt in partials if pt is not None]
    if len(full) != 1:
        raise TFMDataError(f'a manufactured case merges exactly one computed chunk (chunk 0), '
                           f'got {len(full)}')
    res = dict(full[0])
    res['mode_pairs'] = [(i, _Described(d, n, u)) for i, d, n, u in res.pop('mode_info')]
    res['det_pairs'] = [(i, _Described(d, n, u)) for i, d, n, u in res.pop('det_info')]
    res['case'] = case
    return res


def chunk_numerics() -> dict:
    """The numerics a chunk ran on: numpy's OpenBLAS runtime kernel
    (:func:`msrnoise.synthesis._blas_kernel`), the thread variables, the effective thread
    pools (:func:`_effective_threadpools`), the machine and the
    numpy and scipy versions. A merge refuses chunks that differ in any of them: the
    merged arrays equal an unchunked run's only on one kernel."""
    import scipy
    from ..synthesis import _blas_kernel
    kernel, why = _blas_kernel()
    return {'blas_kernel': kernel, 'blas_kernel_unreadable': why,
            'thread_environment': {k: os.environ.get(k) for k in THREAD_VARS
                                   + ('OPENBLAS_CORETYPE',)},
            'threadpools': _effective_threadpools(),
            'machine': platform.machine(), 'numpy': np.__version__, 'scipy': scipy.__version__}


def _effective_threadpools():
    """The effective thread pools of the process (unset thread
    variables leave the count to the machine) as ``{'route': ..., 'pools': [...]}``, the
    pools sorted:

    - ``'threadpoolctl'``: ``[internal_api, num_threads]`` of every pool of
      ``threadpoolctl.threadpool_info()`` (optional, not a dependency);
    - ``'ctypes'`` (threadpoolctl absent or failing): ``[library, num_threads, corename]`` of
      every OpenBLAS library already loaded in the process (numpy's and scipy's), read by
      its own ``[scipy_]openblas_get_num_threads[64_]`` and ``..._get_corename..`` symbols
      (:func:`_openblas_pools`); ``library`` is the file's base name.

    None when neither route reads a pool."""
    try:
        from threadpoolctl import threadpool_info
        pools = [[p.get('internal_api'), p.get('num_threads')] for p in threadpool_info()]
        route = 'threadpoolctl'
    except Exception:                      # noqa: BLE001 - optional; try ctypes
        pools = None
    if not pools:
        pools, route = _openblas_pools(), 'ctypes'
    if not pools:
        return None
    return {'route': route, 'pools': sorted(pools, key=lambda p: [str(x) for x in p])}


_OPENBLAS_PREFIXES = ('scipy_openblas_', 'openblas_')
_OPENBLAS_SUFFIXES = ('64_', '')


def _openblas_pools() -> list | None:
    """``[library base name, num_threads, corename]`` of every OpenBLAS library already
    loaded (libc ``dl_iterate_phdr``; each opened by its loaded name, which dlopen matches
    among the loaded objects, so no second copy is loaded, as
    :func:`msrnoise.synthesis._blas_kernel`). A library whose thread count cannot be read is
    left out; None when none can be read or the search fails."""
    try:
        import ctypes

        class _PhdrInfo(ctypes.Structure):     # the leading fields of struct dl_phdr_info
            _fields_ = [('dlpi_addr', ctypes.c_void_p), ('dlpi_name', ctypes.c_char_p)]

        names = []

        def visit(info, size, data):
            name = info.contents.dlpi_name
            if name and b'openblas' in name.lower():
                names.append(name)
            return 0

        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_PhdrInfo), ctypes.c_size_t,
                                    ctypes.c_void_p)
        iterate = ctypes.CDLL(None).dl_iterate_phdr
        iterate.argtypes = [callback, ctypes.c_void_p]
        iterate.restype = ctypes.c_int
        iterate(callback(visit), None)
        pools = []
        for name in names:
            lib = ctypes.CDLL(os.fsdecode(name))

            def sym(stem):
                for pre in _OPENBLAS_PREFIXES:
                    for suf in _OPENBLAS_SUFFIXES:
                        f = getattr(lib, f'{pre}{stem}{suf}', None)
                        if f is not None:
                            return f
                return None

            nt, core = sym('get_num_threads'), sym('get_corename')
            if nt is None:
                continue
            nt.restype = ctypes.c_int
            corename = None
            if core is not None:
                core.restype = ctypes.c_char_p
                raw = core()
                corename = None if raw is None else raw.decode('ascii', 'backslashreplace')
            pools.append([name.rsplit(b'/', 1)[-1].decode(errors='backslashreplace'),
                          int(nt()), corename])
    except Exception:                      # noqa: BLE001 - provenance only
        return None
    return pools or None


def write_chunk(result: dict, output_dir) -> Path:
    """Write a chunk's partial state (pickle) and its manifest (written last, the
    completion marker) into a fresh directory."""
    import pickle
    case = result['case']
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / '.writing'
    with lock_path.open('x'):
        pass
    try:
        for name in (CHUNK_STATE, CHUNK_MANIFEST) + OUTPUT_NAMES:
            if (out_dir / name).exists():
                raise FileExistsError(f'{out_dir}: output exists; choose a fresh --output-dir')
        state_path = out_dir / CHUNK_STATE
        with state_path.open('xb') as fh:
            pickle.dump(result['chunk_state'], fh, protocol=pickle.HIGHEST_PROTOCOL)
        st = result['chunk_state']
        i, n = result['chunk']
        man = dict(
            artifact_schema_version=1, kind=CHUNK_KIND, case_name=case['name'],
            case_sha256=case['sha256'], physics_sha256=case['physics_sha256'],
            source_sha256=_source_hash(), source_kind=case['source_kind'],
            chunk={'index': i, 'n_chunks': n},
            replica_indices=(st or {}).get('select') if case['source_kind'] == 'exports'
            else None,
            replica_labels=(st or {}).get('labels') if case['source_kind'] == 'exports'
            else None,
            pooled_chunk=i == 0, msrnoise_version=__version__,
            python_version=platform.python_version(), platform=platform.platform(),
            timestamp_utc=datetime.now(timezone.utc).isoformat(), threads=result['threads'],
            repo=repo_state(), wall_time_s=result['wall_time_s'],
            peak_rss_bytes=result['peak_rss_bytes'], numerics=chunk_numerics(),
            state_file=CHUNK_STATE,
            state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
            definition='replica chunk i of N: the per-replica work of the replicas '
                       'numpy.array_split(range(R), N)[i] (every operator label, the '
                       'per-kernel and jackknife-pool sweeps, the cross mesh, the fallback '
                       'sensitivity, the leave-one-out estimates); chunk 0 also the '
                       'pooled-matrix estimate. Merge: python -m msrnoise.workflows.run_tfm '
                       '<case> --merge <chunk dirs> --output-dir <fresh>')
        tmp = out_dir / (CHUNK_MANIFEST + '.tmp')
        tmp.write_text(json.dumps(_jsonable(man), indent=1, sort_keys=True,
                                  allow_nan=False) + '\n')
        tmp.replace(out_dir / CHUNK_MANIFEST)
    finally:
        lock_path.unlink(missing_ok=True)
    return out_dir / CHUNK_MANIFEST


def load_chunks(case, dirs) -> tuple:
    """(partial states in chunk order, merge record) of a chunked run: refused
    (TFMDataError) unless every directory holds a chunk manifest of this case (case,
    physics and source sha256 equal to this run's), one N, every index 0..N-1 exactly
    once, the state file's sha256 as recorded and (exports) the replica indices of
    :func:`chunk_indices` with one replica label list."""
    import pickle
    src_sha = _source_hash()
    rows = []
    for d in dirs:
        d = Path(d).resolve()
        mpath = d / CHUNK_MANIFEST
        if not mpath.is_file():
            raise TFMDataError(f'{d}: no {CHUNK_MANIFEST} (not a finished chunk)')
        m = json.loads(mpath.read_text())
        if m.get('kind') != CHUNK_KIND:
            raise TFMDataError(f'{mpath}: kind {m.get("kind")!r} is not {CHUNK_KIND!r}')
        for key, want in (('case_sha256', case['sha256']),
                          ('physics_sha256', case['physics_sha256']),
                          ('source_sha256', src_sha)):
            if m.get(key) != want:
                raise TFMDataError(f'{mpath}: {key} {m.get(key)} differs from this run\'s '
                                   f'{want} (a chunk of another case or code)')
        spath = d / m['state_file']
        got = hashlib.sha256(spath.read_bytes()).hexdigest()
        if got != m['state_sha256']:
            raise TFMDataError(f'{spath}: sha256 {got} differs from the chunk manifest\'s '
                               f'{m["state_sha256"]}')
        rows.append((m, spath, got, d))
    nums = [json.dumps(m.get('numerics'), sort_keys=True) for m, *_ in rows]
    if any(m.get('numerics') is None for m, *_ in rows) or len(set(nums)) != 1:
        raise TFMDataError('chunks ran on different numerics (BLAS kernel, thread variables, '
                           'thread pools, machine or numpy/scipy versions): '
                           f'{[m.get("numerics") for m, *_ in rows]}; the merge equals an '
                           'unchunked run only on one kernel')
    ns = {m['chunk']['n_chunks'] for m, *_ in rows}
    if len(ns) != 1:
        raise TFMDataError(f'chunks of different N: {sorted(ns)}')
    n = ns.pop()
    idx = sorted(m['chunk']['index'] for m, *_ in rows)
    if idx != list(range(n)):
        raise TFMDataError(f'chunk indices {idx} are not 0..{n - 1}, each once')
    rows.sort(key=lambda r: r[0]['chunk']['index'])
    if case['source_kind'] == 'exports':
        labels = [m['replica_labels'] for m, *_ in rows]
        if any(lab != labels[0] for lab in labels):
            raise TFMDataError('chunks hold different replica sets')
        for m, *_ in rows:
            want = chunk_indices(len(labels[0]), (m['chunk']['index'], n))
            if m['replica_indices'] != want:
                raise TFMDataError(f'chunk {m["chunk"]["index"]}: replica indices '
                                   f'{m["replica_indices"]} are not {want}')
    states = []
    for m, spath, got, d in rows:
        with spath.open('rb') as fh:
            states.append(pickle.load(fh))
    record = {'n_chunks': n, 'definition': 'merged from replica chunks: '
                                          'every array equals the unchunked run\'s on '
                                          'the chunks\' kernel',
              'chunk_numerics': rows[0][0]['numerics'], 'merge_numerics': chunk_numerics(),
              'trust': 'the chunk states are pickles, unpickled by the merge: merge only '
                       'chunks this user produced (their sha256 checks integrity, not origin)',
              'chunks': [{'index': m['chunk']['index'], 'dir': str(d),
                          'state_sha256': got, 'replica_indices': m.get('replica_indices'),
                          'wall_time_s': m.get('wall_time_s'), 'repo_head':
                          (m.get('repo') or {}).get('head'), 'threads': m.get('threads')}
                         for m, spath, got, d in rows]}
    return states, record


def _print_summary(result: dict, manifest) -> None:
    """The CLI's stdout summary: case, every check, the manifest path."""
    print(f"tfm case: {result['case']['name']} ({result['case']['source_kind']})")
    for name, g in result['gates'].items():
        val = g.get('max_rel', g.get('max'))
        print(f"  check {name}: {'pass' if g['pass'] else 'FAIL'}"
              + (f' (max {val:.3e})' if isinstance(val, float) else ''))
    print(f'manifest: {manifest}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m msrnoise.workflows.run_tfm',
        description='Transient fission matrix (TFM) kernel case: the noise kernel '
                    'K[omega, detector, mode] with its verification checks '
                    '(exit 0 pass, 1 verification failure, 2 invalid execution)')
    parser.add_argument('case_yaml')
    parser.add_argument('--output-dir', help='fresh output directory (existing artifacts are '
                                             'never overwritten)')
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument('--chunk', metavar='i/N',
                     help='replica chunk i of N: write the chunk\'s '
                          'partial state (tfm_chunk.pkl, chunk_manifest.json) into the fresh '
                          '--output-dir (required); chunk 0 also holds the pooled-matrix '
                          'estimate; exit 0 written, 2 invalid')
    grp.add_argument('--merge', nargs='+', metavar='CHUNK_DIR',
                     help='merge the chunk directories 0..N-1 of this case (same case, physics '
                          'and source sha256, and one BLAS kernel, thread setting, effective '
                          'thread pools (threadpoolctl, else ctypes), machine and '
                          'numpy/scipy) into the normal outputs, equal to an unchunked run on '
                          'that kernel; the chunk states are pickles: merge only chunks you '
                          'produced; exit codes as a run')
    args = parser.parse_args(argv)
    try:
        if args.chunk is not None:
            if not args.output_dir:
                raise ValueError('--chunk needs --output-dir')
            res = run(args.case_yaml, chunk=parse_chunk(args.chunk))
            path = write_chunk(res, args.output_dir)
            print(f'tfm case chunk: {res["case"]["name"]} {args.chunk}')
            print(f'chunk manifest: {path}')
            return 0
        # without --merge the call is the one it was (stubs of run(path) keep working)
        result = run(args.case_yaml) if args.merge is None else run(args.case_yaml,
                                                                     merge=args.merge)
        manifest = write_outputs(result, args.output_dir)
        code = 0 if gate_passed(result) else 1
    except (config.ConfigError, TFMDataError, ValueError, ArithmeticError, OSError,
            RuntimeError, KeyError) as exc:
        print(f'tfm case failed: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:              # noqa: BLE001 - exit 1 is reserved for gate failures
        print(f'tfm case failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    try:                                  # the outputs are written: the code stays the gate's
        _print_summary(result, manifest)
    except Exception as exc:              # noqa: BLE001
        sys.stderr.write(f'tfm case summary failed: {type(exc).__name__}: {exc}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
