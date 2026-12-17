"""TFM-C P5: the attribution evidence of the TRIGA discrepancy register
(configs/tfm/registers/triga_p3.yaml) from committed code.

Subcommands:
  decompose  one TRIGA case run (run_tfm output of configs/tfm/triga_p3_<mesh>.yaml):
             rebuild, from the case's pinned exports, the decomposition operators
             of the TFM-vs-PK departure and write their replica means
             (attribution_arrays_<mesh>.npz) and the summary in the candidates'
             metric (attribution_<mesh>.json)
  table      both runs (RUN_ROOT/A, RUN_ROOT/R1) + the decompose arrays of both
             meshes + a register: the exact additive decomposition of every
             discrepancy candidate's own discrepancy and the register's
             attribution rule (attribution_table.json)
  born-type  the closed-loop born-type estimate and bound through the matched
             PK forms (born_type_closed_loop.json), quoted in the register notes

Decomposition (replica means; operators built with the msrnoise.tfm API from the
case's pinned exports; each against its own PK, pk_parameters_tfm_own and the
matched V0 form):
  K_exp   pooled-grouping operator with exponential element kernels
          (eigenvalue moments): the primary's means without its kernel shape
  K_uni   the same with one common mean per replica, M1 = Lambda_c^op M0 and
          M2 = 2 (Lambda_c^op)^2 M0 (every element T = Lambda_c^op)
  K_pm    exponential kernels on the pooled replica moments (per replica G)
  K_pmx   the pooled-matrix exponential operator
  K_delayed_instantaneous (R1) the primary with the delayed flight kernel removed
  E = K - PK = KF + DISP + U with KF = E - E_exp (element kernel form), DISP =
  E_exp - E_uni (spread of the element mean times), U = E_uni (one-time-scale
  structure; on the regional modes the higher spatial modes); PK_IFP and the
  cross mesh add the Lambda and beta parts of the PK difference, per replica
  (exact by telescoping), and the cross mesh the mesh representation (E_A -
  E_R1); a scalar candidate (Lambda_c, beta) has its own difference as its
  component, carried by the entries of that quantity (LAMBDA, BETA). The
  attribution rule is the register header's (component and
  residual): every registering entry carries a component of the candidate's
  own discrepancy D; the residual D - sum of the registered components lies
  within the candidate's floor at every grid point of its band; the largest
  registered component is at least half of the size beyond the floor.

Inputs are verified: the case's exports by their npz pins (msrnoise.tfm.
open_artifact), the run's physics_sha256 against the case's (the run is of
this case's physics; the register pin may differ), the register by its file
sha256 (recorded with the run's own pin). Every output records the tool and
code (sha256, git HEAD and dirtiness), the inputs' sha256, the host and the
thread environment. Bitwise reproducibility holds at a fixed BLAS thread
count (the TRIGA runs use 12). Outputs are append-only (existing outputs are
refused); the per-subcommand manifest is written last, atomically. Exit codes:
0 done (table: every candidate passes the rule), 1 (table) some candidate
fails the rule, 2 any invalid execution. msrnoise.tfm never imports tools/.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import tfm_provenance as P  # noqa: E402  (shared provenance / I/O helpers)

PHASE = 'TFM-C P5'
TASK = 'TASK-20261002-02'
ARTIFACT_SCHEMA_VERSION = 1
BANDS = (('1e-2..1e-1', 1e-2, 1e-1), ('1e-1..1e0', 1e-1, 1.0), ('1e0..1e1', 1.0, 10.0),
         ('1e1..1e2', 10.0, 100.0), ('1e2..1e3', 100.0, 1e3), ('1e3..1e4', 1e3, 1e4))
# the open-loop born-type bound of the register notes (delayed-born share 0.0065 x
# importance 1.08 x the 6e-5 s spread of the born-type absorption mean times)
BT_BOUND_S = 0.0065 * 1.08 * 6e-5
COMPONENT_OF = {   # register entry id prefix -> component key (absent: no component)
    'kernel-form': 'KF', 'element-mean-time-dispersion': 'DISP', 'regional-higher-modes': 'U',
    'one-time-scale-structure': 'U', 'A-lambda-bias-ifp': 'LAMBDA', 'r1-lambda-vs-ifp': 'LAMBDA',
    'beta-tfm-vs-ifp': 'BETA', 'A-lambda-bias-cross-mesh': 'LAMBDA',
    'mesh-representation-of-flight-times': 'MESHREP', 'mesh-beta': 'BETA'}
# a scalar candidate's component is its own difference (register header): the scalar
# observable -> the component key an entry must carry to register it
SCALAR_COMPONENT = {'Lambda_c': 'LAMBDA', 'beta': 'BETA'}
TOOL_SHA256 = None   # set at the bottom: sha256 of this file as imported (the code that ran)


# ------------------------------------------------------------------ helpers

def _dumps(obj) -> str:
    def default(x):
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(f'not JSON serializable: {type(x).__name__}')
    return json.dumps(obj, indent=1, default=default) + '\n'


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _provenance(inputs: dict, argv) -> dict:
    """Tool, code, inputs and host of one subcommand."""
    root = _TOOLS.parent
    files = {}
    for pattern in ('tools/tfm_c_attribution.py', 'tools/tfm_provenance.py',
                    'src/msrnoise/**/*.py', 'src/msrnoise/schemas/*.json',
                    'configs/tfm/*.yaml', 'configs/tfm/registers/*.yaml'):
        for p in sorted(root.glob(pattern)):
            if p.is_file() and '__pycache__' not in p.parts:
                files[p.relative_to(root).as_posix()] = P.sha256(p)
    import msrnoise
    import os
    import platform
    return {'phase': PHASE, 'task': TASK, 'artifact_schema_version': ARTIFACT_SCHEMA_VERSION,
            'tool': {'path': str(Path(__file__).resolve()), 'sha256_at_import': TOOL_SHA256,
                     'tfm_provenance_sha256': P.sha256(_TOOLS / 'tfm_provenance.py')},
            'code': {'repo': P.exporter_identity(__file__), 'files_sha256': files,
                     'msrnoise_imported_from': str(Path(msrnoise.__file__).resolve()),
                     'msrnoise_version': getattr(msrnoise, '__version__', None),
                     'numpy': np.__version__},
            'inputs': inputs, 'argv': list(argv),
            'host': {'hostname': platform.node(), 'cpu_count': os.cpu_count(),
                     'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                     'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
                     'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS'),
                     'OPENBLAS_CORETYPE': os.environ.get('OPENBLAS_CORETYPE')},
            'generated_utc': P.now()}


def _out_dir(path, names) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    P.refuse_existing(out, names)
    return out


def _run_files(run_dir: Path) -> dict:
    return {n: {'path': str((run_dir / n).resolve()), 'sha256': P.sha256(run_dir / n)}
            for n in ('tfm_kernel.npz', 'manifest.json', 'resolved_config.json')}


def metric(w, x, ref) -> dict:
    """{band: max over observables of max_band |x - ref| / max_band |ref|}; x, ref
    (omega, detector, mode)."""
    out = {}
    for lab, lo, hi in BANDS:
        m = (w >= lo) & (w <= hi)
        d = np.abs(x[m] - ref[m]).max(axis=0)
        r = np.abs(ref[m]).max(axis=0)
        out[lab] = float((d / r).max())
    return out


def uniform_moments(mom, T: float):
    """The moment set with one common element mean T: M1 = T M0, M2 = 2 T^2 M0."""
    from msrnoise.tfm.operator import MomentSet

    def u(a):
        a = np.asarray(a, dtype=float)
        b = np.empty_like(a)
        b[0] = a[0]
        b[1] = T * a[0]
        b[2] = 2.0 * T * T * a[0]
        return b
    return MomentSet(u(mom.prompt), u(mom.delayed), None if mom.total is None else u(mom.total),
                     mom.delayed_origin, mom.delayed_kappa, label=f'uniform_T({T:.6e})')


# ---------------------------------------------------------------- decompose

def decompose(case_path, run_dir, out_dir, argv=()) -> Path:
    """The decomposition operators of one TRIGA case run (module docstring)."""
    from msrnoise import config, tfm
    from msrnoise.tfm import validate
    from msrnoise.tfm.compare import PKParameters, pk_reference
    from msrnoise.tfm.operator import DATA_INPUTS, TFMOperator, operator_inputs
    from msrnoise.tfm.uncertainty import ReplicaPool   # the replica-mean pool of replica_kernels
    from msrnoise.workflows.run_tfm import build_detectors, build_modes
    t0 = time.time()
    run_dir = Path(run_dir)
    case = config.load_tfm_case(case_path)
    _require(case['source_kind'] == 'exports', 'decompose needs an exports (TRIGA) case')
    mesh = case['source']['mesh']
    names = (f'attribution_arrays_{mesh}.npz', f'attribution_{mesh}.json',
             f'decompose_{mesh}_manifest.json')
    out = _out_dir(out_dir, names)
    z = np.load(run_dir / 'tfm_kernel.npz')
    man = json.loads((run_dir / 'manifest.json').read_text())
    _require(man.get('physics_sha256') == case['physics_sha256'],
             f'the run ({man.get("physics_sha256")}) is not of this case\'s physics '
             f'({case["physics_sha256"]})')
    pkc = (case.get('reporting') or {}).get('pk')
    _require(pkc is not None and pkc.get('regional_modes'),
             'the case needs reporting.pk with regional_modes')
    w = np.asarray(z['omega'], dtype=float)
    mode_pairs, det_pairs = build_modes(case), dict(build_detectors(case))
    keep = set(pkc['modes']) | set(pkc['regional_modes'])
    sel_ids = [i for i, _ in mode_pairs if i in keep]                  # case order
    modes = [m for i, m in mode_pairs if i in keep]
    dets = [det_pairs[d] for d in pkc['detectors']]
    PKM = [sel_ids.index(i) for i in pkc['modes']]
    REG = [sel_ids.index(i) for i in pkc['regional_modes']]
    z_det, z_mode = list(z['detector_ids']), list(z['mode_ids'])
    di = [z_det.index(d) for d in pkc['detectors']]
    mi = [z_mode.index(m) for m in sel_ids]
    zsel = lambda k: np.asarray(k)[..., di, :][..., mi]
    dsets = [validate.open_artifact(r['resolved_path'], pin=r['sha256'])
             for r in case['source']['replicas']]

    def pk_of(op, md, weights='unit'):
        p = tfm.pk_parameters_tfm_own(op)
        return pk_reference(p, w, [modes[i] for i in md], dets, op=op, weights=weights).K

    res = {k: [] for k in ('K_exp', 'PK_exp', 'K_uni', 'PK_uni', 'K_pm', 'PK_pm', 'PKw_exp',
                           'PKw_uni')}
    pool = ReplicaPool()
    for ds in dsets:
        pool.add(operator_inputs(ds, mesh), ds.label)
    pooled_mom = pool.inputs()['moments']
    for ds in dsets:
        inp = operator_inputs(ds, mesh)
        base = {k: inp[k] for k in DATA_INPUTS}
        op = TFMOperator.from_arrays(**base, kernel_policy='exponential')
        res['K_exp'].append(tfm.solve(op, w, modes, dets).K)
        res['PK_exp'].append(pk_of(op, PKM))
        res['PKw_exp'].append(pk_of(op, REG, 'worth'))
        T = op.parameters()['operator']['Lambda_c_s']
        del op
        opu = TFMOperator.from_arrays(**dict(base, moments=uniform_moments(inp['moments'], T)),
                                      kernel_policy='exponential')
        res['K_uni'].append(tfm.solve(opu, w, modes, dets).K)
        res['PK_uni'].append(pk_of(opu, PKM))
        res['PKw_uni'].append(pk_of(opu, REG, 'worth'))
        del opu
        opm = TFMOperator.from_arrays(**dict(base, moments=pooled_mom), kernel_policy='exponential')
        res['K_pm'].append(tfm.solve(opm, w, modes, dets).K)
        res['PK_pm'].append(pk_of(opm, PKM))
        del opm, inp, base
        print(f'  {ds.label}: {time.time() - t0:.0f} s', flush=True)
    opx = TFMOperator.from_arrays(**{k: pool.inputs()[k] for k in DATA_INPUTS},
                                  kernel_policy='exponential')
    K_pmx = tfm.solve(opx, w, modes, dets).K
    PK_pmx = pk_of(opx, PKM)
    del opx
    mean = {k: np.mean(v, axis=0) for k, v in res.items()}
    sel = lambda k, md: k[:, :, md]
    Kp = zsel(z['K'].mean(axis=0))
    PKp = z['pk_own_K'].mean(axis=0)
    PKifp = z['pk_ifp_K'].mean(axis=0)
    PKw = z['pk_worth_K'].mean(axis=0)
    rec = {'mesh': mesh, 'metric': 'per decade, max over observables of max_band |X - ref| / '
                                   'max_band |ref| (replica means)'}
    if 'K_variant_exponential' in z.files:
        exp_npz = zsel(z['K_variant_exponential'].mean(axis=0))
        rec['check_exponential_equals_npz_variant'] = float(
            np.abs(mean['K_exp'] - exp_npz).max() / np.abs(exp_npz).max())
    Kexp, Kuni, Kpm = mean['K_exp'], mean['K_uni'], mean['K_pm']
    rec['tfm_vs_pk_own'] = {
        'primary': metric(w, sel(Kp, PKM), PKp),
        'exponential': metric(w, sel(Kexp, PKM), mean['PK_exp']),
        'uniform_T_exponential': metric(w, sel(Kuni, PKM), mean['PK_uni']),
        'pooled_moment_exponential_per_replica_G': metric(w, sel(Kpm, PKM), mean['PK_pm']),
        'pooled_matrix_exponential': metric(w, sel(K_pmx, PKM), PK_pmx)}
    rec['decomposition_pk_own'] = {
        'kernel_form': metric(w, PKp + (sel(Kp, PKM) - PKp) - (sel(Kexp, PKM) - mean['PK_exp']),
                              PKp),
        'dispersion_of_element_mean_times': metric(
            w, PKp + (sel(Kexp, PKM) - mean['PK_exp']) - (sel(Kuni, PKM) - mean['PK_uni']), PKp),
        'noise_part_of_dispersion': metric(
            w, PKp + (sel(Kexp, PKM) - mean['PK_exp']) - (sel(Kpm, PKM) - mean['PK_pm']), PKp),
        'residual_uniform_T': metric(w, PKp + (sel(Kuni, PKM) - mean['PK_uni']), PKp)}
    rec['decomposition_pk_ifp'] = {
        'primary_vs_ifp': metric(w, sel(Kp, PKM), PKifp),
        'kernel_form': metric(w, PKifp + (sel(Kp, PKM) - PKp) - (sel(Kexp, PKM) - mean['PK_exp']),
                              PKifp),
        'dispersion_of_element_mean_times': metric(
            w, PKifp + (sel(Kexp, PKM) - mean['PK_exp']) - (sel(Kuni, PKM) - mean['PK_uni']),
            PKifp)}
    rec['decomposition_pk_worth'] = {
        'primary_vs_worth': metric(w, sel(Kp, REG), PKw),
        'kernel_form': metric(w, PKw + (sel(Kp, REG) - PKw) - (sel(Kexp, REG) - mean['PKw_exp']),
                              PKw),
        'dispersion_of_element_mean_times': metric(
            w, PKw + (sel(Kexp, REG) - mean['PKw_exp']) - (sel(Kuni, REG) - mean['PKw_uni']), PKw),
        'residual_uniform_T_higher_modes': metric(w, PKw + (sel(Kuni, REG) - mean['PKw_uni']),
                                                  PKw)}
    par = [o['parameters']['operator'] for o in man['operators']['primary']['per_replica']]
    lam = np.array(dsets[0].load('decay_constant', None, 'value'), dtype=float)
    bf = np.mean([p['beta_by_family'] for p in par], axis=0)
    Lc = float(np.mean([p['Lambda_c_s'] for p in par]))
    pkm = [modes[i] for i in PKM]

    def pk(beta_f, L):
        return pk_reference(PKParameters(beta_f, lam, L, 'decompose'), w, pkm, dets).K
    base_pk = pk(bf, Lc)
    ifp = man['reporting']['pk']['parameters']
    bf_ifp = np.mean([q['ifp']['beta_by_family'] for q in ifp], axis=0)
    L_ifp = float(np.mean([q['ifp']['Lambda_s'] for q in ifp]))
    rec['lambda_effects'] = {
        'Lambda_c_op_mean_s': Lc, 'Lambda_c_ifp_mean_s': L_ifp,
        'own_Lambda_vs_ifp_Lambda_at_ifp_beta': metric(w, pk(bf_ifp, Lc), pk(bf_ifp, L_ifp)),
        'own_beta_vs_ifp_beta_at_own_Lambda': metric(w, pk(bf, Lc), pk(bf_ifp, Lc))}
    rec['born_type_closed_loop_bound'] = {
        'delta_Lambda_s': BT_BOUND_S,
        'definition': 'PK(Lambda + delta) vs PK(Lambda), delta = 0.0065 x 1.08 x 6e-5 s (the '
                      'open-loop bound of the register notes; the estimate: subcommand born-type)',
        'effect': metric(w, pk(bf, Lc + BT_BOUND_S), base_pk)}
    rec['pooled_shapes'] = {}
    if 'K_variant_two_moment_own' in z.files:
        rec['pooled_shapes']['own_vs_pooled'] = metric(
            w, sel(zsel(z['K_variant_two_moment_own'].mean(axis=0)), PKM), sel(Kp, PKM))
    rec['pooled_shapes']['pooled_matrix_vs_mean'] = metric(w, sel(zsel(z['stats_K_pooled']), PKM),
                                                           sel(Kp, PKM))
    save = dict(mean)
    save.update(K_pmx=K_pmx, PK_pmx=PK_pmx, omega=w,
                PKswap_lambda_ifp_own=pk(bf_ifp, Lc), PKswap_lambda_ifp_ifp=pk(bf_ifp, L_ifp),
                PKswap_beta_own=pk(bf, Lc), PKswap_beta_ifp=pk(bf_ifp, Lc),
                PK_born_type_plus=pk(bf, Lc + BT_BOUND_S), PK_base=base_pk)
    cm = (man.get('reporting') or {}).get('cross_mesh')
    if cm is not None:
        LA = float(np.mean(cm['scalars']['Lambda_c']['values_cross']))
        rec['lambda_effects']['cross_mesh_A_Lambda_vs_R1_Lambda'] = metric(w, pk(bf, LA), base_pk)
        rec['lambda_effects']['Lambda_c_A_mean_s'] = LA
        save['PKswap_lambda_A'] = pk(bf, LA)
    if case['operator']['kernel_policy'] == 'two_moment':
        # the delayed flight kernel removed entirely: an upper bound of any shape error of
        # the delayed kernel (R1: one family-summed delayed kernel for every family)
        oc = case['operator']
        rk = tfm.replica_kernels(dsets, mesh, w, modes, dets, kernel_policy='two_moment',
                                 shape_source=oc['shape_source'], delayed_kernel='instantaneous',
                                 pooled_estimate=False, loo=False)
        rec['r1_delayed_kernel_removed_closed_loop'] = metric(w, sel(rk.K.mean(axis=0), PKM),
                                                              sel(Kp, PKM))
        save['K_delayed_instantaneous'] = rk.K.mean(axis=0)
    rec['mode_ids'] = sel_ids
    rec['detector_ids'] = list(pkc['detectors'])
    rec['wall_s'] = time.time() - t0
    np.savez(out / names[0], **save)
    (out / names[1]).write_text(_dumps(rec))
    inputs = {'case': {'path': str(Path(case_path).resolve()), 'sha256': P.sha256(case_path),
                       'case_sha256': case['sha256'], 'physics_sha256': case['physics_sha256']},
              'run': {'dir': str(run_dir.resolve()), 'files': _run_files(run_dir),
                      'case_sha256': man.get('case_sha256')},
              'exports': [{'path': r['resolved_path'], 'npz_sha256_pin': r['sha256'],
                           'verified': True} for r in case['source']['replicas']]}
    m = _provenance(inputs, argv)
    m.update(kind='attribution decompose', mesh=mesh,
             outputs={n: P.sha256(out / n) for n in names[:2]},
             array_axes='(omega, detector, mode): detectors ' + str(list(pkc['detectors'])) +
                        ', modes ' + str(sel_ids) + ' (PK arrays: the PK modes or the regional '
                        'modes only)')
    P.write_atomic(out / names[2], _dumps(m))
    return out / names[2]


# -------------------------------------------------------------------- table

def _pk(w, beta, L, lam):
    from msrnoise import tfm
    from msrnoise.tfm.compare import PKParameters, pk_reference
    return pk_reference(PKParameters(beta, lam, L, 'table'), w,
                        [tfm.ProductionScalingMode(), tfm.SourceMode()],
                        [tfm.Detector('births'), tfm.Detector('production')]).K


def _component_key(eid):
    best = None
    for k, v in COMPONENT_OF.items():
        if eid.startswith(k) and (best is None or len(k) > len(best[0])):
            best = (k, v)
    return None if best is None else best[1]


def table(run_root, arrays_dir, register_path, out_dir, argv=()) -> tuple[Path, bool]:
    """The attribution table of both TRIGA runs under a register (module
    docstring); returns (manifest path, every candidate passes)."""
    import yaml
    run_root, arrays_dir = Path(run_root), Path(arrays_dir)
    names = ('attribution_table.json', 'table_manifest.json')
    out = _out_dir(out_dir, names)
    reg = yaml.safe_load(Path(register_path).read_text())
    reg_sha = P.sha256(register_path)
    KM = {}
    data = {}
    for m in ('A', 'R1'):
        z = np.load(run_root / m / 'tfm_kernel.npz')
        A = np.load(arrays_dir / f'attribution_arrays_{m}.npz')
        man = json.loads((run_root / m / 'manifest.json').read_text())
        summ = json.loads((arrays_dir / f'attribution_{m}.json').read_text())
        w = np.asarray(z['omega'], dtype=float)
        _require(np.array_equal(w, A['omega']), f'{m}: the arrays are on another omega grid')
        par = [r['parameters']['operator'] for r in man['operators']['primary']['per_replica']]
        pkp = man['reporting']['pk']['parameters']
        own = [(np.array(p['beta_by_family']), float(p['Lambda_c_s']),
                np.array(q['tfm_own']['decay_constants_per_s'])) for p, q in zip(par, pkp)]
        ifp = [(np.array(q['ifp']['beta_by_family']), float(q['ifp']['Lambda_s']),
                np.array(q['ifp']['decay_constants_per_s'])) for q in pkp]
        ids = summ['mode_ids']
        KM[m] = {i: k for k, i in enumerate(ids)}
        pkm = man['reporting']['pk']['modes']
        rgm = [i for i in ids if i not in pkm]
        z_det, z_mode = list(z['detector_ids']), list(z['mode_ids'])
        di = [z_det.index(d) for d in summ['detector_ids']]
        K = z['K'].mean(axis=0)[:, di][:, :, [z_mode.index(i) for i in ids]]
        pick = lambda k, sub: k[:, :, [KM[m][i] for i in sub]]
        data[m] = dict(w=w, z=z, A=A, man=man, own=own, ifp=ifp, pkm=pkm, rgm=rgm,
                       det=summ['detector_ids'], Kpk=pick(K, pkm), Kreg=pick(K, rgm),
                       PK=z['pk_own_K'].mean(axis=0), PKifp=z['pk_ifp_K'].mean(axis=0),
                       PKw=z['pk_worth_K'].mean(axis=0),
                       Kexp_pk=pick(A['K_exp'], pkm), Kuni_pk=pick(A['K_uni'], pkm),
                       Kexp_reg=pick(A['K_exp'], rgm), Kuni_reg=pick(A['K_uni'], rgm))
    checks = {}
    for m, d in data.items():
        po = np.array([_pk(d['w'], b, L, lam) for b, L, lam in d['own']])
        pi = np.array([_pk(d['w'], b, L, lam) for b, L, lam in d['ifp']])
        checks[m] = {'pk_own_rel': float(np.abs(po - d['z']['pk_own_K']).max()
                                         / np.abs(d['z']['pk_own_K']).max()),
                     'pk_ifp_rel': float(np.abs(pi - d['z']['pk_ifp_K']).max()
                                         / np.abs(d['z']['pk_ifp_K']).max())}

    def decomposition(m, comp):
        d = data[m]
        w, A = d['w'], d['A']
        if comp in ('pk_tfm_own', 'pk_ifp'):
            E = d['Kpk'] - d['PK']
            Eexp = d['Kexp_pk'] - A['PK_exp']
            Euni = d['Kuni_pk'] - A['PK_uni']
            X = {'KF': E - Eexp, 'DISP': Eexp - Euni, 'U': Euni}
            if comp == 'pk_tfm_own':
                return E, d['PK'], X
            pairs = list(zip(d['own'], d['ifp']))
            X['LAMBDA'] = np.mean([_pk(w, bi, Lo, li) - _pk(w, bi, Li, li)
                                   for (bo, Lo, lo), (bi, Li, li) in pairs], axis=0)
            X['BETA'] = np.mean([_pk(w, bo, Lo, lo) - _pk(w, bi, Lo, li)
                                 for (bo, Lo, lo), (bi, Li, li) in pairs], axis=0)
            return d['Kpk'] - d['PKifp'], d['PKifp'], X
        if comp == 'pk_worth':
            E = d['Kreg'] - d['PKw']
            Eexp = d['Kexp_reg'] - A['PKw_exp']
            Euni = d['Kuni_reg'] - A['PKw_uni']
            return E, d['PKw'], {'KF': E - Eexp, 'DISP': Eexp - Euni, 'U': Euni}
        if comp == 'cross_mesh_A':
            dA = data['A']
            KA = d['z']['cross_mesh_K'].mean(axis=0)
            PKA = dA['z']['pk_own_K'].mean(axis=0)
            pairs = list(zip(dA['own'], d['own']))
            X = {'MESHREP': (KA - PKA) - (d['Kpk'] - d['PK']),
                 'LAMBDA': np.mean([_pk(w, bR, LA, lR) - _pk(w, bR, LR, lR)
                                    for (bA, LA, lA), (bR, LR, lR) in pairs], axis=0),
                 'BETA': np.mean([_pk(w, bA, LA, lA) - _pk(w, bR, LA, lR)
                                  for (bA, LA, lA), (bR, LR, lR) in pairs], axis=0)}
            return KA - d['Kpk'], d['Kpk'], X
        raise ValueError(f'no decomposition for comparison {comp!r}')

    def matches(e, c):
        mt = e.get('match') or {}
        return all(fnmatch.fnmatchcase(str(c.get(k, '')), str(mt.get(k, '*')))
                   for k in ('comparison', 'observable', 'band')) and \
            e.get('status', 'open') != 'resolved'
    bands = {b[0]: b[1:] for b in BANDS}
    rows, ok_all, exact = [], True, 0.0
    run_reg = {}
    for m in ('A', 'R1'):
        d = data[m]
        man = d['man']
        rc = json.loads((run_root / m / 'resolved_config.json').read_text())
        run_reg[m] = man['reporting']['register']['register']['sha256']
        fl = rc['reporting']['pk']['floor']
        eps = {k: fl.get('eps_rel', 0.0) for k in ('pk_tfm_own', 'pk_ifp', 'pk_worth')}
        eps_abs = fl.get('eps_abs', 0.0)
        if 'cross_mesh' in rc['reporting']:
            eps['cross_mesh_A'] = rc['reporting']['cross_mesh']['floor'].get('eps_rel', 0.0)
        obs_d = {n: k for k, n in enumerate(d['det'])}
        for c in man['reporting']['register']['candidates']:
            mesh, comp = c['comparison'].split(':')
            cand = {k: c[k] for k in ('comparison', 'observable', 'band')}
            reg_by = [e['id'] for e in reg['entries'] if matches(e, cand)]
            comp_of = {eid: _component_key(eid) for eid in reg_by}
            row = dict(cand, eps_rel=eps[comp], registered_by=reg_by, component_of=comp_of)
            if c['band'] == 'scalar':
                blk = man['reporting']['pk' if comp == 'pk_ifp' else 'cross_mesh']['scalars']
                size = abs(blk[c['observable']]['relative_difference'])
                beyond = size - eps[comp]
                want = SCALAR_COMPONENT.get(c['observable'])     # its difference is the component
                carried = {eid: (size if want is not None and k == want else None)
                           for eid, k in comp_of.items()}
                a = bool(reg_by) and all(v is not None for v in carried.values())
                cc = max((v for v in carried.values() if v is not None), default=0.0) >= 0.5 * beyond
                row.update(size=size, size_beyond_floor=beyond, component_effects=carried,
                           residual_metric=0.0 if a else size,
                           residual_pointwise_over_floor=0.0 if a else None,
                           rule_a=a, rule_b=a, rule_c=cc, ok=a and cc)
            else:
                det, mode = c['observable'].split('/')
                sub = d['pkm'] if comp in ('pk_tfm_own', 'pk_ifp', 'cross_mesh_A') else d['rgm']
                j, i = obs_d[det], sub.index(mode)
                D, ref, X = decomposition(mesh, comp)
                lo, hi = bands[c['band']]
                msk = (d['w'] >= lo) & (d['w'] <= hi)
                Db, rb = D[msk, j, i], ref[msk, j, i]
                den = np.abs(rb).max()
                beyond = c['max_rel_absmax'] - eps[comp]
                exact = max(exact, float(np.abs(D - sum(X.values())).max() / np.abs(ref).max()))
                used = sorted({k for k in comp_of.values() if k is not None})
                a = bool(reg_by) and all(k is not None and k in X for k in comp_of.values())
                R = Db - sum((X[k][msk, j, i] for k in used if k in X), np.zeros_like(Db))
                floor = eps_abs + eps[comp] * np.abs(rb)
                b = bool(np.all(np.abs(R) <= floor))
                eff = {k: float(np.abs(X[k][msk, j, i]).max() / den) for k in X}
                carried = {eid: (eff.get(k) if k is not None else None) for eid, k in comp_of.items()}
                cc = max((v for v in carried.values() if v is not None), default=0.0) >= 0.5 * beyond
                resid = float(np.abs(R).max() / den)
                row.update(size=c['max_rel_absmax'], size_recomputed=float(np.abs(Db).max() / den),
                           size_beyond_floor=beyond, component_effects=carried, all_components=eff,
                           residual_metric=resid, residual_share_of_beyond=resid / beyond,
                           residual_pointwise_over_floor=float((np.abs(R) / floor).max()),
                           unregistered_components={k: v for k, v in eff.items() if k not in used},
                           rule_a=a, rule_b=b, rule_c=cc, ok=a and b and cc)
            ok_all &= row['ok']
            rows.append(row)
    res = {'rule': 'register header (component and residual): (a) every registering entry '
                   'carries a quantified component of the candidate\'s own discrepancy D; (b) '
                   'the residual D - sum of the registered components lies within the floor at '
                   'every grid point of the band; (c) the largest registered component is at '
                   'least half of the size beyond the floor (max_rel_absmax - eps_rel)',
           'register': str(Path(register_path).resolve()), 'register_sha256': reg_sha,
           'register_pinned_by_the_runs': run_reg,
           'register_matches_the_runs_pin': all(v == reg_sha for v in run_reg.values()),
           'run': str(run_root.resolve()), 'pk_form_checks': checks,
           'decomposition_exactness_max_rel': exact, 'all_ok': ok_all,
           'n_candidates': len(rows), 'n_ok': sum(r['ok'] for r in rows), 'rows': rows}
    (out / names[0]).write_text(_dumps(res))
    inputs = {'run_root': str(run_root.resolve()),
              'runs': {m: _run_files(run_root / m) for m in ('A', 'R1')},
              'arrays': {f.name: P.sha256(f) for f in sorted(arrays_dir.glob('attribution_*'))},
              'register': {'path': str(Path(register_path).resolve()), 'sha256': reg_sha}}
    m = _provenance(inputs, argv)
    m.update(kind='attribution table', outputs={names[0]: P.sha256(out / names[0])},
             all_ok=ok_all, n_candidates=len(rows), n_ok=res['n_ok'])
    P.write_atomic(out / names[1], _dumps(m))
    return out / names[1], ok_all


# ---------------------------------------------------------------- born-type

def born_type(case_a, run_root, out_dir, argv=()) -> Path:
    """Closed-loop born-type estimate and bound through the matched PK forms of
    each case's replica-mean TFM-own parameters: delta = (delayed-born birth
    share) x (importance ratio delayed/prompt-born) x (prompt-born minus the
    family-weighted delayed-born mean absorption time), from the mesh-A case's
    exports (born_type.A, quick_values) and its identity gate record (pooled
    family fractions and importance ratio); the bound uses 6e-5 s, 0.0065 and
    1.08 (the register notes)."""
    from msrnoise import config
    from msrnoise.tfm import validate
    from msrnoise.tfm.verification import gate_record_analysis
    run_root = Path(run_root)
    names = ('born_type_closed_loop.json', 'born_type_manifest.json')
    out = _out_dir(out_dir, names)
    case = config.load_tfm_case(case_a)
    _require(case['source']['mesh'] == 'A', 'born-type reads the mesh-A case (born-type tallies)')
    gid = case['verification']['identity']['gate_record']
    g = next(x for x in case['source']['gate_records'] if x['id'] == gid)
    analysis = gate_record_analysis(validate.load_gate_record(g['resolved_path'], g['sha256']))
    T, share, fam, imp = [], [], [], []
    for r in case['source']['replicas']:
        ds = validate.open_artifact(r['resolved_path'], pin=r['sha256'])
        mm = ds.manifest
        T.append(mm['born_type']['A']['absorption']['mean_time_to_absorption_by_type_s'])
        share.append(mm['quick_values']['delayed_born_birth_share']['A'])
        rr = next(x for x in analysis['replicas'] if x['export_manifest_sha256'] == ds.manifest_sha256)
        fam.append(rr['resolved']['A']['pooled']['beta_family_fractions'])
        imp.append(rr['resolved']['A']['pooled']['importance_ratio_delayed_over_prompt'])
    T, fam = np.mean(T, axis=0), np.mean(fam, axis=0)
    dt = float(T[0] - np.sum(fam * T[1:]))
    s_, i_ = float(np.mean(share)), float(np.mean(imp))
    est = s_ * i_ * dt
    res = {'delta_estimate_s': est, 'delta_bound_s': BT_BOUND_S,
           'constants': {'delayed_born_birth_share': s_, 'importance_ratio': i_,
                         'prompt_minus_delayed_born_absorption_time_s': dt,
                         'absorption_time_by_type_s': T.tolist(), 'family_fractions': fam.tolist()},
           'definition': 'per decade, max over births/production x nu/src of max_band |PK(Lambda '
                         '+ delta) - PK(Lambda)| / max_band |PK(Lambda)|, replica-mean TFM-own '
                         'parameters of each case'}
    w = np.logspace(-2, 4, 61)
    files = {}
    for m in ('A', 'R1'):
        man = json.loads((run_root / m / 'manifest.json').read_text())
        files[m] = _run_files(run_root / m)
        par = [r['parameters']['operator'] for r in man['operators']['primary']['per_replica']]
        bf = np.mean([p['beta_by_family'] for p in par], axis=0)
        L = float(np.mean([p['Lambda_c_s'] for p in par]))
        lam = np.array(man['reporting']['pk']['parameters'][0]['tfm_own']['decay_constants_per_s'])
        base = _pk(w, bf, L, lam)
        for name, d in (('estimate', est), ('bound', BT_BOUND_S)):
            res[f'{m}_{name}'] = metric(w, _pk(w, bf, L + d, lam), base)
    (out / names[0]).write_text(_dumps(res))
    mfest = _provenance({'case_A': {'path': str(Path(case_a).resolve()),
                                    'sha256': P.sha256(case_a)},
                         'runs': files, 'gate_record': {'path': g['resolved_path'],
                                                        'sha256': g['sha256']}}, argv)
    mfest.update(kind='attribution born-type', outputs={names[0]: P.sha256(out / names[0])})
    P.write_atomic(out / names[1], _dumps(mfest))
    return out / names[1]


# --------------------------------------------------------------------- main

def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(
        prog='tfm_c_attribution',
        description='TFM-C P5 attribution evidence of the TRIGA discrepancy register: '
                    'decompose (one case run), table (both runs + arrays + register), '
                    'born-type (closed-loop estimate and bound). Outputs are append-only; '
                    'exit 0 done, 1 (table) some candidate fails the rule, 2 invalid execution.')
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('decompose', help='decomposition operators of one TRIGA case run -> '
                                         'attribution_arrays_<mesh>.npz, attribution_<mesh>.json')
    d.add_argument('--case', required=True, help='the case YAML (configs/tfm/triga_p3_<mesh>.yaml)')
    d.add_argument('--run', required=True, help='its run_tfm output directory (RUN_ROOT/<mesh>)')
    d.add_argument('--out-dir', required=True)
    t = sub.add_parser('table', help='attribution table of both runs under a register -> '
                                     'attribution_table.json')
    t.add_argument('--run-root', required=True, help='directory holding the A/ and R1/ runs')
    t.add_argument('--arrays', required=True, help='directory with the decompose outputs of A and R1')
    t.add_argument('--register', required=True, help='register YAML (configs/tfm/registers/...)')
    t.add_argument('--out-dir', required=True)
    b = sub.add_parser('born-type', help='closed-loop born-type estimate and bound -> '
                                         'born_type_closed_loop.json')
    b.add_argument('--case-a', required=True, help='the mesh-A case YAML (born-type tallies)')
    b.add_argument('--run-root', required=True, help='directory holding the A/ and R1/ runs')
    b.add_argument('--out-dir', required=True)
    args = p.parse_args(argv)
    code = 0
    try:
        if args.cmd == 'decompose':
            out = decompose(args.case, args.run, args.out_dir, argv)
        elif args.cmd == 'table':
            out, ok = table(args.run_root, args.arrays, args.register, args.out_dir, argv)
            code = 0 if ok else 1
        else:
            out = born_type(args.case_a, args.run_root, args.out_dir, argv)
    except Exception as exc:  # any invalid execution exits 2 (argparse errors do too)
        print(f'tfm_c_attribution failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(f'wrote {out}' + ('' if code == 0 else ' (some candidate fails the rule)'))
    return code


TOOL_SHA256 = P.sha256(__file__)

if __name__ == '__main__':
    sys.exit(main())
