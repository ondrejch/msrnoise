"""TASK-20261012-04 P6: flowing fuel in the TFM case workflow
(``operator.flow`` of ``msrnoise.workflows.run_tfm``) and the V9 CI case
``configs/tfm/v9_fv_manufactured_flow_1g.yaml``, criteria W1, W2, W4 and W5
of the card. W3 (the delayed-born column set) moved to P7 by the owner
(2026-10-18) and is TASK-20261012-04 P7b's ``operator.delayed_columns``
(``tests/test_tfm_msre_p7b.py``); the W4 rows that pinned P6's unknown-key
refusal now pin P7b's rules on the same items: the key on V9 (operator and
variant) is refused as a manufactured source, on a flowing exports case its
form is checked by the schema, and a variant may not add it to a primary
without it.

References are the test author's own:

* **V9 and the flowing manufactured slab (W1).** The own dense FV of
  ``tests/test_tfm_flow.py`` (``FlowFV``: own reflecting Laplacian, own
  upwind precursor rows and loop entry, own ``k_flow``, steady births and
  flux) and its card right-hand sides and observables (``fl3_reference``).
  The case's K and its FV reference K_fv are compared with it pointwise
  (FL3's 1e-9). The flow records: ``k_static`` the Perron root of the own
  static births operator ``[(1 - beta) I + sum_f beta_f I] P`` (= P: in one
  group with flat precursors the delayed births are emitted in place),
  ``k_flow`` FlowFV's, drho_circ (card D7) ``(1/k_flow - 1/k_static) x
  1e5``, beta^op (card D8) ``psi^T (sum_f beta_f E_f(0)) P x0 / (k psi^T
  x0)`` with the left Perron vector psi of the own flowing births operator,
  the static one ``beta`` (1-G), the out-of-model share ``sum_d L(d) c_d /
  sum_d c_d`` with ``L(d) = 1 - sum_d' E(0)[d', d]`` and the creation
  ``c = beta P x0 / k`` of the flowing steady state. A second case (D =
  1.3 cm, two families, k_static 1.3, a 3 s loop with r = 0.6, 24 cells;
  and the open inlet) is written here, so a missing D or return fraction
  shows. The fv_reference gate's definition (REV-6be94b0-01) names
  flowing.coupled_block in V9 and both cases, as the manifest's
  flow.fv_reference does, and V5's is the base commit's string (f6d041d)
  character for character.
* **Exports (W2).** Three synthetic TFM-MSRE P2 exports
  (``test_tfm_msre_p2.make_export``, seeds 901-903: C2 4 x 2 x 3 bins with
  two azimuthal bins, C1 3 x 1 x 2, the can ring without salt; the time
  moments of replicas 2 and 3 scaled by 1.3 and 0.85, so own and pooled
  shapes and the leave-one-out pools differ), an own P1-style volume
  record (V_11 the exports' salt volumes, V_salt_eq = V_11 plus 30 % basket
  salt in the top layer of ring 1, and a can bin at 0.5e-9 x its volume:
  salt, but not fueled), and an
  ``msre_gates_v1`` record written by the tool's ``eigen analyze`` with
  the replicas' own resolved parameters (the IFP values set to the TFM
  values, so R3 and R4 pass). Networks are written here from the spec
  (own fueled set ``V_salt_eq > 1e-9 V_bin``, own volumes). Checks:
  1. the static operators' identity rows (``static_fuel_*``, the identity
     gates, ``reporting.static_fuel``) equal those of the case without the
     flow keys bit for bit;
  2. a stagnant network gives the static case (FL0) within 1e-13 of
     max|K|: every operator label, the pooled-shape variant, the pooled and
     leave-one-out estimates;
  3. the flowing kernels (every label, the cross mesh) equal
     ``tfm.build_operator`` + ``tfm.solve`` (P5-verified library) with the
     own network and volumes within 1e-12 of max|K|;
  4. records: D7 from the rows' own k, k_static the static case's root bit
     for bit, the fueled set and volumes from the own record, fingerprints
     consistent across manifest blocks, applicability
     ``msr_flowing_fuel_model`` (card D9), the static twin's records and the
     static case labeled by the exports' producer
     (``msr_static_fuel_workflow_verification`` on TFM-MSRE exports since
     TASK-20261012-04 P4; ``solid_fuel_workflow_verification`` before);
  5. gates: the split residue (delay 1e-12, flight 1e-10 as S1) over every
     label (normalization ``none`` included), the additivity recomputed on
     the flowing kernels, and the backward-error gate over the static and
     the flowing solves (each side's backward error inflated in turn);
  6. the residue values (REV-439df79-02): per replica the step is the
     configured ``verification.identity.residue.h``, the complex-step and
     assembled totals equal an own single complex step of the assembled
     flowing ``K(s)`` (``TFMOperator.K`` with the own network; own numpy
     Perron vectors of ``K(0)``, ``psi^T x0 = 1``) at that step within
     1e-12, and the analytic total its Richardson-extrapolated derivative
     within 1e-12; at h = 1e-6 rad/s a step of 2h or the default step moves
     the complex step by more than 3e-11 (measured 9.4e-10 and 3.1e-10);
  7. the flow_additivity gate decides at its limit (REV-439df79-04): the
     flowing kernels' uniform mode scaled by 1 + 3e-13 fails it (exit 1),
     by 1 + 3e-14 passes it, with ``pass == (max <= limit)``;
  8. pooled shapes on the primary (``shape_source: pooled`` with the pooled
     and leave-one-out estimates, P4's and P8's configuration;
     REV-439df79-01): the stagnant network gives the static case
     (``tfm.replica_kernels``) within 1e-13, and network A's replica,
     pooled and leave-one-out kernels equal the library's pieces
     (``operator_inputs``, ``ReplicaPool``, ``TFMOperator.from_arrays`` with
     the own network; each leave-one-out pool with its own moments as
     shapes) within 1e-12; the full pool's shapes on the leave-one-out
     operators move them by more than 1e-8 (measured 5.0e-6);
  9. the shared static twin (REV-6be94b0-03): a case with one variant per
     static operator key (grouping, normalization, kernel_policy,
     delayed_kernel, shape_source, absorption_kernel) and two flow-only
     variants (``cross_mesh``, the primary's static configuration with the
     stagnant network; ``kpx_b``, kpx's with network B), with
     lambda_conventions: ``tfm.replica_kernels`` (called only by the
     twin in a flowing case) is called once per configuration without the
     flow, in first-label order (7 calls for 9 labels), with each
     configuration; every label's static_fuel_* arrays and every identity
     gate equal the flow-free case's bit for bit, and
     eigenvalue_moment_operators runs in the case's label order.
* **The cross-mesh flow block (REV-439df79-03)** resolves at load time as
  the operator's: an ``msre`` network's defaults (``heads`` mixed,
  ``return_fraction`` 1), an explicit network's ``bin_range`` as ``bins``
  and its loop's return fraction 1, the pin in lower case (in the loaded
  case and in ``resolved_config``), and an explicit network's structure is
  checked there (an overlap refused, naming
  ``reporting.cross_mesh.operator.flow``).
* **Refusals (W4, ConfigError, exit 2).** The card's list at load time and
  at run time (a TFM-B solid-fuel export, a region bin without salt, a
  bin at 0 < V <= 1e-9 V_bin, the volume pin, the npz pin, the exports'
  pins, the record's kind/phase/pass, the mesh edges), each by its own
  message, on a fixture that differs from an accepted one in that item
  only; accepted neighbours at the tolerances (fractions off 1 by 4e-13).
  The variant id ``cross_mesh`` is refused in a flowing case with
  ``reporting.cross_mesh`` by its own message (REV-6be94b0-02), and
  accepted in a flowing case without a cross mesh (at load time and through
  a run: the label keys the variant's own network) and in a static case
  with one.
* **The msre network builder on the card's C2 layout (D2, D6)**: an own
  synthetic volume set on C2's doubles (``run_tfm._flow_network`` with a
  stand-in dataset): Q = V_core/tau_core, tau_dc = V_dc/Q, the heads' kinds
  (N0, N1), the flow-rate spelling (tau_core = V_core/Q), V_salt_eq rather
  than V_11, and the fueled threshold at exactly 1e-9 V_bin (not fueled)
  and the next double (fueled).
* **W5.** The static synthetic exports case and V5 against the P6 base
  commit f6d041d (``git archive`` of its ``src/``, each tree in a
  subprocess): npz arrays bit for bit except ``source_sha256`` and, on the
  static exports case, ``applicability`` (TASK-20261012-04 P4, card D9: the
  base labels it ``solid_fuel_workflow_verification``, this tree, by the
  TFM-MSRE producer, ``msr_static_fuel_workflow_verification``; V5's label
  unchanged); skipped where f6d041d is absent, e.g. a depth-1 CI checkout;
  the V5 loader digests pinned.

Real data (skip without the P1 volume record of record,
``00runs/tfm_msre/2026-10-14/p1-r2/volumes`` of this checkout or of the
main worktree of a linked one, probed with ``path_probe.readable_file``):
N0 and N1 on C2 and C1 from the record, against the own volume sums.
Nothing else needs ``00runs/`` or ``/opt/OpenMC_DATA``.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.tfm import flow, layout
from msrnoise.tfm import validate as V
from msrnoise.tfm import verification as vf
from msrnoise.tfm.operator import DATA_INPUTS, TFMOperator, operator_inputs
from msrnoise.tfm.uncertainty import ReplicaPool
from msrnoise.workflows import run_tfm

import test_tfm_c_p1 as TB
import test_tfm_flow as TF
import test_tfm_msre_p2 as P2
from p8a_refine import gate_verdicts, run_tfm_argv, u2_arrays
from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
PYPATH = str(PKG.parent)
CASE_V9 = ROOT / 'configs' / 'tfm' / 'v9_fv_manufactured_flow_1g.yaml'
CASE_V5 = ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'
FLOW_MATERIAL = ROOT / 'configs' / 'materials' / 'msr_1g_flowing.yaml'
GEOMETRY = ROOT / 'configs' / 'geometries' / 'slab_1d_uniform.yaml'
BASE_COMMIT = 'f6d041d'                 # P6's base (master at the P6 dispatch)
P1_REL = Path('tfm_msre') / '2026-10-14' / 'p1-r2' / 'volumes'    # the P1 record of record

# ------------------------------------------------------------------ the card's values
FUELED_TAU = 1e-9                       # def. D2 as amended: V_f > 1e-9 V_bin
NEAR_MAX = 1e-6                         # addendum 2026-10-14 sec. 4: near-threshold list
RESIDUE = {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}     # W2 (as S1)
FV_RTOL = 1e-9                          # W1 (FL3's V5 rtol)
MAX_BE = 1e-12
FLOW_LABEL = 'msr_flowing_fuel_model'   # def. D9
MSR_STATIC_LABEL = 'msr_static_fuel_workflow_verification'   # def. D9, static (P4)
MF_LABEL = 'manufactured_code_verification'
V5_DIGESTS = ('2e910deed7bb21af43a4015db9e59f4a5a45a2feee87a8b45060ae698e10cf62',
              'dcee11b9d18e49baf31c5e74f0d4d011770c1eb6249e93054ef308ea2e64d74d')
CI_V5 = ('.venv/bin/python -m msrnoise.workflows.run_tfm '
         'configs/tfm/v5_fv_manufactured_1g.yaml --output-dir 00runs/ci_tfm_v5')
CI_V9 = ('.venv/bin/python -m msrnoise.workflows.run_tfm '
         'configs/tfm/v9_fv_manufactured_flow_1g.yaml --output-dir 00runs/ci_tfm_v9')
# def. D2: C2's doubles (C1 takes C2's at every shared position)
C2_R = [0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.485, 71.12, 73.66]
C2_Z = ([-25.0, -18.75, -12.5, -6.25, 0.0] + [170.027 * j / 20 for j in range(1, 20)]
        + [170.027, 176.27025, 182.5135, 188.75675, 195.0])
C1_R = [0.0, 14.0, 28.0, 42.0, 56.0, 70.485, 71.12, 73.66]
C1_Z = ([-25.0, -12.5, 0.0] + [170.027 * j / 20 for j in range(2, 20, 2)]
        + [170.027, 182.5135, 195.0])
# def. D2 bin classes: (nr, nz, core rings, lower layers, upper layers)
D2 = {'C2': (12, 28, 10, 4, 4), 'C1': (7, 14, 5, 2, 2)}


def _clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """run_tfm records the repository state (git) and the tool's analyze
    runs git: no inherited GIT_* variable may reach them."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_case(path: Path, case: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(case, sort_keys=False))
    return path


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def manifest(out) -> dict:
    return json.loads((Path(out) / 'manifest.json').read_text())


def _rel_absmax(got, ref) -> float:
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def _cli(case_path, out) -> int:
    return run_tfm.main([str(case_path), '--output-dir', str(out)])


# ================================================================ W1: the CI step

def test_ci_runs_the_v9_case_after_v5_before_the_wheel():
    """W1 'in CI': .github/workflows/test.yml runs the V9 case with the
    card's command once, after the V5 step and before the installed-wheel
    rerun; these two are the only run_tfm steps."""
    if not (ROOT / '.github' / 'workflows' / 'test.yml').is_file():          # the release tree ships no .github/
        pytest.skip('not part of this release')
    wf = (ROOT / '.github' / 'workflows' / 'test.yml').read_text()
    runs = [ln.split('run:', 1)[1].strip() for ln in wf.splitlines()
            if 'run:' in ln and 'msrnoise.workflows.run_tfm' in ln]
    assert runs == [CI_V5, CI_V9]
    assert wf.count(CI_V9) == 1
    assert wf.index(CI_V5) < wf.index(CI_V9) < wf.index('Installed wheel')


# ================================================================ W1: V9 through the CLI

def _births_operator(ref, flowing: bool) -> np.ndarray:
    """The own births operator of FlowFV: b -> [(1 - beta) I + sum_f beta_f
    E_f] P b with E_f(0) = lambda_f vol U_f(0)^-1 vol^-1 (flowing) or I
    (static fuel: flat precursors emit where made)."""
    n = ref.n
    p = ref.nsf * ref.w[:, None] * np.linalg.inv(ref.A) / ref.w[None, :]
    b = (1.0 - ref.bt) * np.eye(n)
    for bf, lf in zip(ref.beta, ref.lam):
        e = (lf * ref.w[:, None] * np.linalg.inv(ref.U(lf, 0.0).real) / ref.w[None, :]
             if flowing else np.eye(n))
        b = b + bf * e
    return b @ p, p


def _perron(m):
    ev, vec = np.linalg.eig(m)
    i = int(np.argmax(ev.real))
    evl, vecl = np.linalg.eig(m.T)
    j = int(np.argmax(evl.real))
    x = np.abs(vec[:, i].real)
    y = np.abs(vecl[:, j].real)
    return float(ev[i].real), x / x.sum(), y


def own_flow_records(ref) -> dict:
    """k_static, k_flow, drho (D7), beta^op flowing and static (D8), the
    out-of-model share, from the own FlowFV (module docstring)."""
    kf_mat, p = _births_operator(ref, True)
    ks_mat, _ = _births_operator(ref, False)
    k_flow, x0, psi = _perron(kf_mat)
    k_static, xs, psis = _perron(ks_mat)
    n = ref.n
    ed = np.zeros((n, n))
    out_num, made = 0.0, 0.0
    for bf, lf in zip(ref.beta, ref.lam):
        e = lf * ref.w[:, None] * np.linalg.inv(ref.U(lf, 0.0).real) / ref.w[None, :]
        ed += bf * e
        c = bf * (p @ x0) / k_flow                  # creation per cell at the flowing pair
        out_num += float((1.0 - e.sum(axis=0)) @ c)
        made += float(c.sum())
    beta_flow = float(psi @ ed @ p @ x0 / (k_flow * (psi @ x0)))
    beta_static = float(psis @ (ref.bt * p) @ xs / (k_static * (psis @ xs)))
    return {'k_flow': k_flow, 'k_static': k_static,
            'drho_circ_pcm': (1.0 / k_flow - 1.0 / k_static) * 1e5,
            'beta_op_flow': beta_flow, 'beta_op_static': beta_static,
            'out_of_model_share': out_num / made}


def _v9_specs(case) -> tuple:
    """The V9 case's modes and detectors in fl3_reference's spelling."""
    n = 64
    cells = {'left_quarter': list(range(n // 4)), 'right_half': list(range(n // 2, n))}
    regs = {r['id']: r for r in case['regions']}
    for rid, r in regs.items():          # the case's regions are the own cell sets
        lo, hi = r['x_range_cm']
        assert cells[rid] == [i for i in range(n) if lo <= (i + 0.5) * 100.0 / n < hi]
    ms = []
    for m in case['modes']:
        reg = cells[m['region']] if 'region' in m else None
        if m['kind'] == 'production_scaling':
            ms.append(('nu', reg, m.get('types', 'all')))
        elif m['kind'] == 'absorption':
            ms.append(('abs', reg, None))
        else:
            ms.append(('src', reg, None))
    ds = [(d['kind'], cells[d['region']] if 'region' in d else None,
           d.get('normalize', 'absolute')) for d in case['detectors']]
    return ms, ds


@pytest.fixture(scope='module')
def v9_cli(tmp_path_factory):
    """The V9 case through the CLI exactly as the CI step runs it (repository
    root, ``python -m msrnoise.workflows.run_tfm``), into a fresh tmp dir."""
    out = tmp_path_factory.mktemp('v9') / 'ci_tfm_v9'
    proc = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm',
                           'configs/tfm/v9_fv_manufactured_flow_1g.yaml', '--output-dir',
                           str(out)], cwd=ROOT, env=_clean_env(PYTHONPATH=PYPATH),
                          capture_output=True, text=True, timeout=900)
    case = yaml.safe_load(CASE_V9.read_text())
    mat = yaml.safe_load(FLOW_MATERIAL.read_text())
    geo = yaml.safe_load(GEOMETRY.read_text())
    widths = np.full(int(geo['n_cells']), float(geo['length_cm']) / int(geo['n_cells']))
    fl = case['operator']['flow']
    ref = TF.FlowFV(widths, mat['medium'], mat['precursors'], fl['loop_time_s'],
                    fl.get('return_fraction', 1.0))
    ms, ds = _v9_specs(case)
    z = load_npz(out / 'tfm_kernel.npz') if proc.returncode in (0, 1) else None
    want = TF.fl3_reference(ref, z['omega'], ms, ds) if z is not None else None
    return {'proc': proc, 'out': out, 'case': case, 'ref': ref, 'z': z, 'want': want}


def test_w1_v9_exits_0_with_the_fv_gate_at_1e_9(v9_cli):
    """W1: exit 0; the FV reference gate (rtol 1e-9, FL3's) and the
    backward-error gate (1e-12) pass, on the primary and the family
    variant; the 51 omega are 1e-2..1e3 rad/s; the three outputs only."""
    proc, out = v9_cli['proc'], v9_cli['out']
    assert proc.returncode == 0, proc.stderr
    assert {p.name for p in out.iterdir()} == {'manifest.json', 'resolved_config.json',
                                               'tfm_kernel.npz'}
    m = manifest(out)
    assert m['verification_passed'] is True
    g = m['verification']['gates']
    assert set(g) == {'fv_reference', 'backward_error'}
    assert g['fv_reference']['pass'] and g['fv_reference']['rtol'] == FV_RTOL
    assert g['fv_reference']['max_rel'] <= FV_RTOL
    assert set(g['fv_reference']['per_operator']) == {'primary', 'family'}
    assert g['backward_error']['pass'] and g['backward_error']['limit'] == MAX_BE
    assert g['backward_error']['max'] <= MAX_BE
    om = v9_cli['z']['omega']
    assert om.size == 51 and om[0] == pytest.approx(1e-2, rel=1e-15)
    assert om[-1] == pytest.approx(1e3, rel=1e-15)


def test_w1_v9_kernels_equal_the_own_flowing_fv(v9_cli):
    """The case's K (primary and family) and its FV reference K_fv equal
    the own dense flowing FV (FlowFV, loop 40 s, r = 1) pointwise within
    1e-9 at all 51 omega; rel_err_fv is |K - K_fv|/|K_fv|."""
    z, want = v9_cli['z'], v9_cli['want']
    for key in ('K', 'K_variant_family', 'K_fv'):
        assert z[key].shape == want.shape
        assert np.max(np.abs(z[key] - want) / np.abs(want)) <= FV_RTOL, key
    for key, rk in (('K', 'rel_err_fv'), ('K_variant_family', 'rel_err_fv_variant_family')):
        own = np.abs(z[key] - z['K_fv']) / np.abs(z['K_fv'])
        assert np.allclose(z[rk], own, rtol=1e-6, atol=1e-18)


def test_w1_v9_flow_records_against_the_own_fv(v9_cli):
    """The flow records of both labels: k_static (1 for the critical
    material) and k_flow within 1e-12 of the own births operators, drho_circ
    = (1/k_flow - 1/k_static) x 1e5 (D7, a loss: > 0), beta^op flowing and
    static (D8) within 1e-10, the out-of-model share (the 40 s loop) within
    1e-10, FL1 conservation within 1e-13; applicability
    manufactured_code_verification (code verification, not the MSR label)."""
    z, own = v9_cli['z'], own_flow_records(v9_cli['ref'])
    m = manifest(v9_cli['out'])
    assert m['applicability'] == MF_LABEL and str(z['applicability']) == MF_LABEL
    assert m['flow']['applicability'] == MF_LABEL
    for sfx in ('', '_variant_family'):
        assert z[f'flow_k_static{sfx}'][0] == pytest.approx(own['k_static'], rel=1e-12)
        assert z[f'flow_k_flow{sfx}'][0] == pytest.approx(own['k_flow'], rel=1e-12)
        d = z[f'flow_drho_circ_pcm{sfx}'][0]
        assert d == pytest.approx((1 / z[f'flow_k_flow{sfx}'][0]
                                   - 1 / z[f'flow_k_static{sfx}'][0]) * 1e5, rel=1e-12)
        assert d == pytest.approx(own['drho_circ_pcm'], rel=1e-8) and d > 0
        assert z[f'flow_beta_op_flow{sfx}'][0] == pytest.approx(own['beta_op_flow'], rel=1e-10)
        assert z[f'flow_beta_op_static{sfx}'][0] == pytest.approx(own['beta_op_static'],
                                                                   rel=1e-10)
        assert z[f'flow_out_of_model_share{sfx}'][0] == pytest.approx(
            own['out_of_model_share'], rel=1e-10)
        assert z[f'flow_conservation_max_abs_defect{sfx}'][0] <= 1e-13
        assert z[f'flow_no_column_share{sfx}'][0] == 0.0
    assert own['beta_op_static'] == pytest.approx(0.0064, rel=1e-12)    # the material's beta
    rc = json.loads((v9_cli['out'] / 'resolved_config.json').read_text())
    assert rc['operator']['flow'] == {'loop_time_s': 40.0, 'return_fraction': 1.0}
    inp = m['inputs']['flow']
    assert inp['transport'] == 'mixed_cells' and inp['u_cm_s'] == 20.0
    assert inp['network_fingerprint'] == m['flow']['network']['fingerprint']


# ------------------------------------------- the FV reference each case names (REV-6be94b0-01)

# The fv_reference gate's definition at the P6 base f6d041d (run_tfm._run_manufactured), the
# stagnant block of V5: V5 keeps it unchanged.
V5_FV_DEFINITION = ('exact-kernel TFM against operators.noise_block (nu_sigma_f/k; RHS '
                    '[b_n; b_C] from perturbations.fission_forcing / absorption_source): '
                    'pointwise |K_tfm - K_fv| / |K_fv| (abs denominators) over the grid, '
                    'every detector and mode; every operator with kernel_policy exact, '
                    'delayed_kernel element and critical normalization')
V5_FV_TAIL = V5_FV_DEFINITION.split('(nu_sigma_f/k; ', 1)[1]        # 'RHS [b_n; b_C] ...'
FLOW_FV_BLOCK = 'flowing.coupled_block (nu_sigma_f/k_flow'


def _check_flowing_fv_definition(m) -> None:
    """A flowing manufactured case's fv_reference definition names the
    flowing block (flowing.coupled_block with k_flow), never the stagnant
    operators.noise_block, keeps the rest of the base definition (the RHS,
    the metric, the gated operators), and names the block that the
    manifest's flow.fv_reference names."""
    d = m['verification']['gates']['fv_reference']['definition']
    assert d.startswith(f'exact-kernel TFM against {FLOW_FV_BLOCK}'), d
    assert 'operators.noise_block' not in d and 'nu_sigma_f/k;' not in d, d
    assert d.endswith('; ' + V5_FV_TAIL), d
    assert m['flow']['fv_reference'].startswith(FLOW_FV_BLOCK)


def test_w1_v9_fv_reference_definition_names_the_flowing_block(v9_cli):
    """REV-6be94b0-01: V9's fv_reference gate record names its FV reference,
    flowing.coupled_block (nu_sigma_f/k_flow, the upwind precursor scheme
    with the loop), which is what the gate compares against (the own
    flowing FV above), and not V5's stagnant operators.noise_block."""
    assert v9_cli['proc'].returncode == 0, v9_cli['proc'].stderr
    _check_flowing_fv_definition(manifest(v9_cli['out']))


def test_w5_v5_fv_reference_definition_is_the_base_one(tmp_path):
    """REV-6be94b0-01, W5: V5 (no flow) still names operators.noise_block,
    with the base commit's definition string character for character, and
    carries no flow block."""
    out = tmp_path / 'v5'
    assert _cli(CASE_V5, out) == 0
    m = manifest(out)
    assert m['verification']['gates']['fv_reference']['definition'] == V5_FV_DEFINITION
    assert FLOW_FV_BLOCK.split(' ')[0] not in json.dumps(m['verification'])
    assert 'flow' not in m


# ------------------------------------------------- flowing manufactured cases (own material)

MED13 = {'D': 1.3, 'v': 2.2e5, 'sigma_a': 1.2e-2, 'nu_sigma_f': 1.56e-2, 'u': 15.0}
PREC2 = [{'beta': 0.0021, 'lambda': 0.0124}, {'beta': 0.0043, 'lambda': 0.305}]


def _mf_case(tmp, loop, r=None, *, n=24, length=60.0, variants=(), grouping='pooled',
             verification=None, extra=None) -> Path:
    tmp = Path(tmp)
    mat = {'name': 'own_flow_1g', 'groups': 1,
           'units': {'D': 'cm', 'v': 'cm/s', 'sigma_a': '1/cm', 'nu_sigma_f': '1/cm',
                     'u': 'cm/s', 'beta': 'dimensionless', 'lambda': '1/s'},
           'medium': dict(MED13), 'precursors': [dict(p) for p in PREC2]}
    geo = {'name': 'own_slab', 'type': 'slab_1d', 'units': {'length_cm': 'cm'},
           'length_cm': length, 'n_cells': n, 'bc': 'reflecting'}
    write_case(tmp / 'mat.yaml', mat)
    write_case(tmp / 'geo.yaml', geo)
    fl = {'loop_time_s': loop}
    if r is not None:
        fl['return_fraction'] = r
    case = {'name': 'own_flow_mf', 'source': {'kind': 'manufactured', 'material': 'mat.yaml',
                                              'geometry': 'geo.yaml'},
            'frequency': {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+3, 'n_points': 11,
                          'spacing': 'log'},
            'operator': {'grouping': grouping, 'kernel_policy': 'exact', 'flow': fl},
            'variants': list(variants),
            'regions': [{'id': 'left', 'x_range_cm': [0.0, 15.0]},
                        {'id': 'right', 'x_range_cm': [30.0, 60.0]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                      {'id': 'nu_d', 'kind': 'production_scaling', 'types': 'delayed',
                       'region': 'right'},
                      {'id': 'ab', 'kind': 'absorption', 'closure': 'B', 'region': 'left'},
                      {'id': 'src', 'kind': 'source'}],
            'detectors': [{'id': 'b', 'kind': 'births'},
                          {'id': 'p_r', 'kind': 'production', 'region': 'right',
                           'normalize': 'own'},
                          {'id': 'f_l', 'kind': 'flux', 'region': 'left'}],
            'verification': verification or {'fv_reference': {'rtol': 1.0e-9}},
            'outputs': {'format': 'npz', 'dir': 'unused'}}
    if variants == ():
        case.pop('variants')
    for k, v in (extra or {}).items():
        case[k] = v
    return write_case(tmp / 'case.yaml', case)


MF_MODES = [('nu', None, 'all'), ('nu', list(range(12, 24)), 'delayed'),
            ('abs', list(range(6)), None), ('src', None, None)]
MF_DETS = [('births', None, 'absolute'), ('production', list(range(12, 24)), 'own'),
           ('flux', list(range(6)), 'absolute')]


@pytest.mark.parametrize('loop, r', [(3.0, 0.6), (None, None)], ids=['loop3_r06', 'open'])
def test_w1_flowing_manufactured_case_against_the_own_fv(tmp_path, loop, r):
    """A flowing manufactured case written here (D = 1.3 cm, u = 15 cm/s,
    two families, k_static = 1.3, 60 cm in 24 cells; a 3 s loop with return
    fraction 0.6, and the open inlet with loop_time_s null): exit 0, the FV
    gate passes, and K (primary and the family variant), K_fv and the flow
    records equal the own flowing FV with that loop and return fraction
    (pointwise 1e-9; records as V9). A return fraction taken as 1, a loop
    taken as open or the stagnant FV would miss by far more. The
    fv_reference definition names flowing.coupled_block (REV-6be94b0-01)."""
    case = _mf_case(tmp_path, loop, r, variants=[{'id': 'fam', 'grouping': 'family'}])
    out = tmp_path / 'out'
    assert _cli(case, out) == 0
    z = load_npz(out / 'tfm_kernel.npz')
    ref = TF.FlowFV(np.full(24, 2.5), MED13, PREC2, loop, 1.0 if r is None else r)
    want = TF.fl3_reference(ref, z['omega'], MF_MODES, MF_DETS)
    for key in ('K', 'K_variant_fam', 'K_fv'):
        assert np.max(np.abs(z[key] - want) / np.abs(want)) <= FV_RTOL, key
    own = own_flow_records(ref)
    assert own['k_static'] == pytest.approx(1.3, rel=1e-12)
    for key in ('k_static', 'k_flow', 'beta_op_flow', 'beta_op_static', 'out_of_model_share'):
        assert z[f'flow_{key}'][0] == pytest.approx(own[key], rel=1e-10), key
    assert z['flow_drho_circ_pcm'][0] == pytest.approx(own['drho_circ_pcm'], rel=1e-8)
    m = manifest(out)
    want_flow = {'loop_time_s': None} if loop is None else {'loop_time_s': loop,
                                                             'return_fraction': r}
    assert json.loads((out / 'resolved_config.json').read_text())['operator']['flow'] == \
        want_flow
    lp = m['flow']['network']['loop']
    assert (lp is None) if loop is None else (lp == {'time_s': loop, 'return_fraction': r})
    assert m['applicability'] == MF_LABEL
    _check_flowing_fv_definition(m)          # REV-6be94b0-01: the loop and the open inlet


def test_w1_manufactured_return_fraction_defaults_to_1(tmp_path):
    """loop_time_s without return_fraction resolves to return_fraction 1 and
    runs the r = 1 loop (the own FV with r = 1)."""
    case = _mf_case(tmp_path, 3.0, None)
    c = config.load_tfm_case(case)
    assert c['operator']['flow'] == {'loop_time_s': 3.0, 'return_fraction': 1.0}
    out = tmp_path / 'out'
    assert _cli(case, out) == 0
    z = load_npz(out / 'tfm_kernel.npz')
    ref = TF.FlowFV(np.full(24, 2.5), MED13, PREC2, 3.0, 1.0)
    want = TF.fl3_reference(ref, z['omega'], MF_MODES, MF_DETS)
    assert np.max(np.abs(z['K'] - want) / np.abs(want)) <= FV_RTOL


# ================================================================ W2: synthetic TFM-MSRE exports

TIME_SCALES = (1.0, 1.3, 0.85)          # per replica: time moments M1 x f, M2 x f^2


def _scale_times(f):
    def fn(a):
        for mk in ('C2', 'C1'):
            for stem in ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom'):
                for s in ('mean', 'std'):
                    k = f'{mk}_{stem}_{s}'
                    m = a[k].copy()
                    m[1] = m[1] * f
                    m[2] = m[2] * f * f
                    a[k] = m
    return fn


def own_volumes(e) -> dict:
    """Per mesh (V_bin, V_11, V_salt_eq) of the synthetic set: V_11 the
    export's salt volume; V_salt_eq adds 30 % basket salt in ring 1's top
    layer (both azimuthal bins on C2; the coarse bin holding it on C1) and
    gives can bin (ir 2, iphi 0, iz 0) of C2 0.5e-9 x its volume (salt, not
    fueled)."""
    out = {}
    for k, M in e.meshes.items():
        vb = np.asarray(e.arrays[f'{k}_bin_volume_cm3'], dtype=float)
        v11 = np.asarray(e.arrays[f'{k}_salt_volume_cm3'], dtype=float)
        ir, ip, iz = M.indices().T
        top = (ir == 1) & (iz == M.nz - 1) if k == 'C2' else np.zeros(M.n, dtype=bool)
        vse = v11 + np.where(top, 0.3 * v11, 0.0)
        if k == 'C2':
            d = M.flat(2, 0, 0)
            vse[d] = 0.5e-9 * vb[d]
        out[k] = (vb, v11, vse)
    return out


def write_volume_record(d: Path, e, vols=None, *, json_edit=None, npz_edit=None,
                        recorded_npz_sha=None) -> dict:
    """A P1-style volume record (volume_record.json + volumes.npz) of the
    synthetic meshes, as tools/tfm_msre.py volumes writes the keys run_tfm
    reads: {mesh}_r/phi/z_edges, _bin_volume, _V11, _V_salt_eq, _fueled
    (V_11-based), and the json's kind, phase, pass, volumes_npz {name,
    sha256}, fueled_bins (V_11-based) and per-mesh nr, nz."""
    d = Path(d)
    d.mkdir(parents=True)
    vols = vols or own_volumes(e)
    z, fueled = {}, {}
    for k, M in e.meshes.items():
        vb, v11, vse = vols[k]
        z.update({f'{k}_r_edges': np.array(M.r), f'{k}_phi_edges': np.array(M.phi),
                  f'{k}_z_edges': np.array(M.z), f'{k}_bin_volume': vb, f'{k}_V11': v11,
                  f'{k}_V_salt_eq': vse, f'{k}_fueled': v11 > FUELED_TAU * vb})
        fueled[k] = np.flatnonzero(v11 > FUELED_TAU * vb).tolist()
    if npz_edit is not None:
        npz_edit(z)
    np.savez(d / 'volumes.npz', **z)
    nsha = sha256(d / 'volumes.npz')
    rec = {'kind': 'msre volume record', 'phase': 'TFM-MSRE P1', 'pass': True,
           'volumes_npz': {'name': 'volumes.npz', 'sha256': recorded_npz_sha or nsha},
           'fueled_bins': fueled,
           'meshes': {k: {'nr': M.nr, 'nz': M.nz} for k, M in e.meshes.items()}}
    if json_edit is not None:
        json_edit(rec)
    (d / 'volume_record.json').write_text(json.dumps(rec, indent=1))
    return {'dir': d, 'json': d / 'volume_record.json', 'sha256': sha256(d / 'volume_record.json'),
            'npz_sha256': nsha, 'vols': vols}


def pin_volume_record(e, vr, *, sha=None, npz_sha=None, drop=False) -> None:
    """Record the volume record in the export's manifest as the tool does
    (volume_record: path, sha256, npz {path, sha256}, fueled_tau)."""
    def fn(m):
        if drop:                    # no pins (fueled_tau stays: a fixed string of the export)
            m['volume_record'] = {'fueled_tau': FUELED_TAU}
            return
        m['volume_record'] = {'path': str(vr['json']), 'sha256': sha or vr['sha256'],
                              'npz': {'path': str(vr['dir'] / 'volumes.npz'),
                                      'sha256': npz_sha or vr['npz_sha256']},
                              'fueled_tau': FUELED_TAU}
    e.edit(fn)


def _stub_ifp_record(real):
    """replica_record with the IFP values set to the TFM's own (C2, pooled)
    and C1's Lambda set to C2's, so the R3, R4 gates of the synthetic
    replicas pass; the resolved parameters stay the replicas' own."""
    def rr(ds, n):
        r = real(ds, n)
        p = r['resolved']['C2']['pooled']
        r['beta_IFP'], r['lambda_IFP_s'] = p['beta'], p['lambda_s']
        r['beta_IFP_by_family'] = list(p['beta_by_family'])
        for g in ('pooled', 'family', 'blind'):
            r['resolved']['C1'][g]['lambda_s'] = r['resolved']['C2'][g]['lambda_s']
        return r
    return rr


def write_gate_record(tmp: Path, exps, mp) -> dict:
    """An msre_gates_v1 record of the replicas written by the tool's eigen
    analyze (build pins, neutrality and the IFP values stubbed), accepted by
    validate.load_gate_record."""
    TM = P2.TM
    mp.setattr(TM, 'replica_record', _stub_ifp_record(TM.replica_record))
    mp.setattr(TM.C, 'build_record_pins', lambda p: dict(
        P2.BUILD, build_record={'path': str(tmp / 'no_build_record.json'),
                                'sha256': P2.BUILD_RECORD_SHA}))

    def neut(a, b, replica_builds):
        rb = [{'executable_sha256': P2.BUILD['executable_sha256'],
               'libopenmc_sha256': P2.BUILD['libopenmc_sha256'],
               'commit_printed': P2.BUILD['commit_hash_printed'], 'what': w}
              for w in ('a', 'b', *[x['export'] for x in replica_builds])]
        return {'pass': True, 'replica_builds': rb, 'reference_statepoint_sha256': 'r' * 64,
                'relative_differences': {'k_combined': 0.0}, 'of_record': False}
    mp.setattr(TM, 'neutrality_gate', neut)
    d = tmp / 'gates'
    rc = TM.main(['eigen', 'analyze', *[str(e.root) for e in exps], '--out-dir', str(d),
                  '--neutrality', str(tmp / 'run_a'), str(tmp / 'run_b')])
    assert rc == 0
    s = sha256(d / 'manifest.json')
    assert V.load_gate_record(d, s).record.refusals == []
    return {'path': d, 'sha256': s}


@pytest.fixture(scope='module')
def xp(tmp_path_factory):
    """Three synthetic replicas (seeds 901-903; the statistics need R >= 3),
    replicas 2 and 3 time-scaled (TIME_SCALES), the own volume record pinned
    in every manifest, and the gate record."""
    tmp = tmp_path_factory.mktemp('p6x')
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        exps = [P2.make_export(tmp, seed=s) for s in (901, 902, 903)]
        for e, f in zip(exps, TIME_SCALES):
            if f != 1.0:
                e.rewrite(_scale_times(f))
        vr = write_volume_record(tmp / 'volumes', exps[0])
        for e in exps:
            pin_volume_record(e, vr)
        gate = write_gate_record(tmp, exps, mp)
    return {'tmp': tmp, 'exps': exps, 'vr': vr, 'gate': gate, 'meshes': exps[0].meshes}


def fresh_exports(tmp: Path, xp, vr=None, **pin_kw) -> list:
    """Copies of the export directories (manifests re-pinned to vr)."""
    out = []
    for e in xp['exps']:
        root = Path(tmp) / f'copy_{e.root.parent.name}' / 'export'
        shutil.copytree(e.root, root)
        c = P2.Export(root, e.run_dir, e.arrays, e.meshes)
        if vr is not None or pin_kw:
            pin_volume_record(c, vr or xp['vr'], **pin_kw)
        out.append(c)
    return out


def fueled(xp, mesh='C2') -> np.ndarray:
    vb, _, vse = xp['vr']['vols'][mesh]
    return vse > FUELED_TAU * vb


def own_net_volumes(xp, mesh='C2', which='V_salt_eq') -> np.ndarray:
    vb, v11, vse = xp['vr']['vols'][mesh]
    v = vse if which == 'V_salt_eq' else v11
    return np.where(fueled(xp, mesh), v, 0.0)


def net_a(M) -> dict:
    """Network A on the synthetic C2 (every fueled bin; flow along z): plug
    channels in (ir 0, both iphi), a plug compartment (ir 1, iphi 0) and a
    mixed region (ir 1, iphi 1), a mixed_cells downcomer (ir 3, -z), the
    loop (3 s, r = 0.9); the downcomer splits 0.1/0.2/0.3/0.4."""
    def d(ir, ip, iz):
        return M.flat(ir, ip, iz)
    regions = [{'id': 'c00', 'kind': 'plug', 'bins': [d(0, 0, iz) for iz in range(3)],
                'times_s': [0.4, 0.5, 0.6]},
               {'id': 'c01', 'kind': 'plug', 'bin_range': [d(0, 1, 0), d(0, 1, 0) + 1],
                'times_s': [0.9]},
               {'id': 'c01b', 'kind': 'plug', 'bins': [d(0, 1, 1), d(0, 1, 2)],
                'times_s': [0.45, 0.55]},
               {'id': 'c10', 'kind': 'plug_compartment', 'bins': [d(1, 0, iz) for iz in range(3)],
                'residence_s': 1.4},
               {'id': 'c11', 'kind': 'mixed', 'bins': [d(1, 1, iz) for iz in range(3)],
                'residence_s': 1.7},
               {'id': 'dc', 'kind': 'mixed_cells',
                'bins': [d(3, ip, iz) for iz in (2, 1, 0) for ip in (0, 1)],
                'times_s': [0.3, 0.25, 0.3, 0.35, 0.3, 0.2]}]
    conns = [{'from': 'dc', 'to': 'c00', 'fraction': 0.1},
             {'from': 'dc', 'to': 'c01', 'fraction': 0.2},
             {'from': 'dc', 'to': 'c10', 'fraction': 0.3},
             {'from': 'dc', 'to': 'c11', 'fraction': 0.4},
             {'from': 'c01', 'to': 'c01b', 'fraction': 1.0}]
    conns += [{'from': c, 'to': 'loop', 'fraction': 1.0} for c in ('c00', 'c01b', 'c10', 'c11')]
    conns.append({'from': 'loop', 'to': 'dc', 'fraction': 1.0})
    return {'kind': 'explicit', 'regions': regions, 'connections': conns,
            'loop': {'time_s': 3.0, 'return_fraction': 0.9}}


def net_b(M) -> dict:
    """Network B: one mixed core (rings 0 and 1), a plug downcomer, the
    loop 5 s with the default return fraction (1); 0.2 of the core outflow
    leaves the model."""
    core = [M.flat(ir, ip, iz) for iz in range(3) for ip in (0, 1) for ir in (0, 1)]
    dc = [M.flat(3, ip, iz) for iz in (2, 1, 0) for ip in (0, 1)]
    return {'kind': 'explicit',
            'regions': [{'id': 'core', 'kind': 'mixed', 'bins': core, 'residence_s': 2.2},
                        {'id': 'dc', 'kind': 'plug', 'bins': dc, 'times_s': [0.4] * 6}],
            'connections': [{'from': 'core', 'to': 'loop', 'fraction': 0.8},
                            {'from': 'core', 'to': 'exit', 'fraction': 0.2},
                            {'from': 'dc', 'to': 'core', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'dc', 'fraction': 1.0}],
            'loop': {'time_s': 5.0}}


def net_c1(M) -> dict:
    """A network on the synthetic C1 (fueled: rings 0 and 2, two layers):
    a plug core up ring 0, a plug downcomer down ring 2, the loop 2 s."""
    return {'kind': 'explicit',
            'regions': [{'id': 'core', 'kind': 'plug', 'bins': [M.flat(0, 0, 0), M.flat(0, 0, 1)],
                         'times_s': [1.1, 1.3]},
                        {'id': 'dc', 'kind': 'plug', 'bins': [M.flat(2, 0, 1), M.flat(2, 0, 0)],
                         'times_s': [0.7, 0.8]}],
            'connections': [{'from': 'core', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'dc', 'fraction': 1.0},
                            {'from': 'dc', 'to': 'core', 'fraction': 1.0}],
            'loop': {'time_s': 2.0, 'return_fraction': 0.95}}


def resolved_regions(net: dict) -> list:
    """The explicit network's regions with bin_range written as bins."""
    out = []
    for r in net['regions']:
        r = dict(r)
        if 'bin_range' in r:
            lo, hi = r.pop('bin_range')
            r['bins'] = list(range(lo, hi))
        out.append(r)
    return out


def own_network(xp, net: dict, mesh='C2', which='V_salt_eq'):
    """FlowNetwork of an explicit spec on the own volumes (default loop
    return fraction 1); kind stagnant: one stagnant region over the own
    fueled bins."""
    vol = own_net_volumes(xp, mesh, which)
    if net['kind'] == 'stagnant':
        return flow.FlowNetwork(vol.size, [{'id': 's', 'kind': 'stagnant',
                                            'bins': np.flatnonzero(fueled(xp, mesh)).tolist()}],
                                volumes=vol)
    loop = None if 'loop' in net and net['loop'] is None else dict(
        {'return_fraction': 1.0}, **net['loop']) if 'loop' in net else None
    return flow.FlowNetwork(vol.size, resolved_regions(net), net['connections'], loop,
                            volumes=vol)


MODES_X = [{'id': 'nu', 'kind': 'production_scaling'},
           {'id': 'src', 'kind': 'source'},
           {'id': 'nu_low', 'kind': 'production_scaling', 'region': 'low'},
           {'id': 'nu_high', 'kind': 'production_scaling', 'region': 'high'},
           {'id': 'src_low', 'kind': 'source', 'region': 'low'}]
DETS_X = [{'id': 'b', 'kind': 'births'}, {'id': 'p', 'kind': 'production'},
          {'id': 'b_low', 'kind': 'births', 'region': 'low'}]
REGIONS_X = {'low': list(range(0, 8)), 'high': list(range(8, 24))}
OMEGA_X = {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+3, 'n_points': 6, 'spacing': 'log'}
STATIC_VARIANTS = [{'id': 'fam', 'grouping': 'family'}, {'id': 'nn', 'normalization': 'none'},
                   {'id': 'psh', 'shape_source': 'pooled'}, {'id': 'off', 'grouping': 'pooled'},
                   {'id': 'alt', 'grouping': 'pooled'}]
LABELS = ['primary', 'fam', 'nn', 'psh', 'off', 'alt']


def xcase(xp, *, flow_spec=None, variants=None, identity=True, reporting=None, exps=None,
          vr=None, name='p6_flow', mesh='C2', edits=None) -> dict:
    exps = exps or xp['exps']
    src = {'kind': 'exports', 'mesh': mesh,
           'replicas': [{'id': f'r{i + 1}', 'path': str(e.root), 'sha256': sha256(e.npz)}
                        for i, e in enumerate(exps)]}
    if identity:
        src['gate_records'] = [{'id': 'g', 'path': str(xp['gate']['path']),
                                'sha256': xp['gate']['sha256']}]
    case = {'name': name, 'source': src, 'frequency': dict(OMEGA_X),
            'operator': {'grouping': 'pooled'},
            'variants': copy.deepcopy(STATIC_VARIANTS if variants is None else variants),
            'regions': [{'id': 'low', 'bin_range': [0, 8]}, {'id': 'high', 'bin_range': [8, 24]}],
            'modes': copy.deepcopy(MODES_X), 'detectors': copy.deepcopy(DETS_X),
            'outputs': {'format': 'npz', 'dir': 'unused'}}
    if not case['variants']:
        case.pop('variants')
    if identity:
        case['verification'] = {'identity': {
            'gate_record': 'g',
            'additivity': {'partitions': [{'total': 'nu', 'parts': ['nu_low', 'nu_high']}]}}}
    if flow_spec is not None:
        case['operator']['flow'] = flow_spec
    if reporting is not None:
        case['reporting'] = reporting
    for fn in edits or ():
        fn(case)
    return case


def vrec(vr) -> dict:
    return {'path': str(vr['json']), 'sha256': vr['sha256']}


REPORTING = {'statistics': {'pooled_estimate': True, 'loo': True},
             'pk': {'modes': ['nu', 'src'], 'detectors': ['b', 'p']}}


def _flow_variants(xp) -> list:
    M = xp['meshes']['C2']
    v = copy.deepcopy(STATIC_VARIANTS[:3])
    v.append({'id': 'off', 'flow': {'volume_record': vrec(xp['vr']),
                                    'network': {'kind': 'stagnant'}}})
    v.append({'id': 'alt', 'flow': {'volume_record': vrec(xp['vr']), 'network': net_b(M)}})
    return v


def _run_to(case: dict, d: Path) -> dict:
    p = write_case(d / 'case.yaml', case)
    out = d / 'out'
    rc = _cli(p, out)
    res = {'rc': rc, 'out': out, 'case_path': p}
    if (out / 'manifest.json').is_file():
        res.update(m=manifest(out), z=load_npz(out / 'tfm_kernel.npz'),
                   rc_json=json.loads((out / 'resolved_config.json').read_text()))
    return res


@pytest.fixture(scope='module')
def xruns(xp, tmp_path_factory):
    """S0: the static case with the identity gates (no reporting); S: the
    static case with statistics and PK reporting; F: network A, variants
    (family, normalization none, pooled shapes, a stagnant 'off', network
    B 'alt'), identity, statistics, PK and the cross mesh C1 (its own
    network); FST: the stagnant network with S's variants and reporting."""
    tmp = tmp_path_factory.mktemp('p6runs')
    M = xp['meshes']['C2']
    fa = {'volume_record': vrec(xp['vr']), 'network': net_a(M)}
    fs = {'volume_record': vrec(xp['vr']), 'network': {'kind': 'stagnant'}}
    cm = {'id': 'cm', 'mesh': 'C1', 'modes': ['nu', 'src'], 'detectors': ['b', 'p'],
          'operator': {'flow': {'volume_record': vrec(xp['vr']),
                                'network': net_c1(xp['meshes']['C1'])}}}
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['S0'] = _run_to(xcase(xp, name='p6_static0'), tmp / 'S0')
        out['S'] = _run_to(xcase(xp, name='p6_static', reporting=copy.deepcopy(REPORTING)),
                           tmp / 'S')
        out['F'] = _run_to(xcase(xp, flow_spec=fa, variants=_flow_variants(xp),
                                 reporting=dict(copy.deepcopy(REPORTING), cross_mesh=cm)),
                           tmp / 'F')
        out['FST'] = _run_to(xcase(xp, name='p6_static', flow_spec=fs,
                                   reporting=copy.deepcopy(REPORTING)), tmp / 'FST')
    return out


def test_w2_the_four_cases_exit_0(xruns):
    """Every case passes every gate (exit 0); the flowing cases carry the
    flow gates beside the static operators' identity gates."""
    for key, r in xruns.items():
        assert r['rc'] == 0, key
        assert r['m']['verification_passed'] is True, key
    gs, gf = set(xruns['S0']['m']['verification']['gates']), set(
        xruns['F']['m']['verification']['gates'])
    assert {'flow_residue_delay', 'flow_residue_flight', 'flow_additivity'} <= gf
    assert gs - {'backward_error'} <= gf and any(g.startswith('identity') for g in gs)


def _sfx(label: str) -> str:
    return '' if label == 'primary' else f'_variant_{label}'


def test_w2_static_twin_equals_the_case_without_flow_bit_for_bit(xruns):
    """W2: with verification.identity, the identity gates of a flowing case
    are computed on its static operators (every label without its flow):
    npz static_fuel_K[_variant_<id>] and static_fuel_backward_error equal
    K and backward_error of the case without the flow keys (S0) bit for bit,
    static_fuel_k its k; every identity gate (additivity, identity_k,
    identity_parameters, residue_delay, residue_flight) equals S0's record;
    reporting.static_fuel is S0's identity-only reporting plus its gate list
    and definition (no PK, statistics or cross-mesh records: the twin
    carries no reporting). The stagnant case's twin too."""
    s0 = xruns['S0']
    gs = {k: v for k, v in s0['m']['verification']['gates'].items() if k != 'backward_error'}
    assert set(gs) == {'additivity', 'identity_k', 'identity_parameters', 'residue_delay',
                       'residue_flight'}
    for key in ('F', 'FST'):
        r = xruns[key]
        for lab in LABELS:
            assert np.array_equal(r['z'][f'static_fuel_K{_sfx(lab)}'], s0['z'][f'K{_sfx(lab)}'])
            assert np.array_equal(r['z'][f'static_fuel_backward_error{_sfx(lab)}'],
                                  s0['z'][f'backward_error{_sfx(lab)}'])
        assert np.array_equal(r['z']['static_fuel_k'], s0['z']['k'])
        g = r['m']['verification']['gates']
        for name, rec in gs.items():
            assert g[name] == rec, (key, name)
        sf = dict(r['m']['reporting']['static_fuel'])
        assert sf.pop('gates') == sorted(gs)
        assert isinstance(sf.pop('definition'), str)
        assert sf == s0['m']['reporting']


def test_w2_stagnant_network_gives_the_static_case(xruns, xp):
    """FL0 through the workflow: the case with the stagnant network (one
    stagnant region over every fueled bin) equals the static case S with
    the same variants and reporting within 1e-13 of max|K| (measured <= 1.5e-15):
    K of every label (the pooled-shape variant included), the pooled and
    leave-one-out estimates, the replica mean and the PK kernels; k_flow =
    k_static, drho = 0, no out-of-model share. The pooled shapes and the
    leave-one-out pools differ from the own shapes and the full pool by
    2e-5 and 5e-3 here, so a wrong shape source or pool shows."""
    s, f = xruns['S']['z'], xruns['FST']['z']
    for lab in LABELS:
        k = f'K{_sfx(lab)}'
        assert _rel_absmax(f[k], s[k]) <= 1e-13, lab
        assert f'flow_k_flow{_sfx(lab)}' in f
        assert np.allclose(f[f'flow_k_flow{_sfx(lab)}'], f[f'flow_k_static{_sfx(lab)}'],
                           rtol=1e-14, atol=0)
        assert np.all(np.abs(f[f'flow_drho_circ_pcm{_sfx(lab)}']) <= 1e-9)
        assert np.all(f[f'flow_out_of_model_share{_sfx(lab)}'] == 0.0)
    for k in ('stats_K_pooled', 'stats_K_loo', 'stats_K_mean', 'pk_own_K', 'pk_ifp_K'):
        assert f[k].shape == s[k].shape and _rel_absmax(f[k], s[k]) <= 1e-13, k
    assert _rel_absmax(s['K_variant_psh'], s['K']) > 1e-6
    assert _rel_absmax(s['stats_K_loo'], np.broadcast_to(s['stats_K_pooled'],
                                                         s['stats_K_loo'].shape)) > 1e-4
    assert np.allclose(f['k'], s['k'], rtol=1e-14, atol=0)
    net = xruns['FST']['m']['flow']['networks']['primary']['network']
    own_bins = np.flatnonzero(fueled(xp)).tolist()
    assert net['n_network_bins'] == len(own_bins) == 18
    assert [r['kind'] for r in net['regions']] == ['stagnant']
    assert sorted(net['regions'][0]['bins']) == own_bins


# ------------------------------------------- the static twin's shared operators (REV-6be94b0-03)

# A variant per static operator key, each differing from the primary in that key alone, then
# two flow-only variants: 'cross_mesh' (the primary's static configuration, the stagnant network;
# the reserved id is free without a cross mesh) and 'kpx_b' (kpx's, network B).
OP_KEYS = ('grouping', 'normalization', 'kernel_policy', 'delayed_kernel', 'shape_source',
           'absorption_kernel')
TWIN_ONE_KEY = {'fam': ('grouping', 'family'), 'nn': ('normalization', 'none'),
                'kpx': ('kernel_policy', 'exponential'), 'dki': ('delayed_kernel', 'instantaneous'),
                'psh': ('shape_source', 'pooled'), 'akx': ('absorption_kernel', 'exponential')}
TWIN_VARIANTS = ([{'id': i, k: v} for i, (k, v) in TWIN_ONE_KEY.items()]
                 + [{'id': 'cross_mesh', 'grouping': 'pooled'},
                    {'id': 'kpx_b', 'kernel_policy': 'exponential'}])
TWIN_LABELS = ['primary'] + [v['id'] for v in TWIN_VARIANTS]
TWIN_SAME = {'cross_mesh': 'primary', 'kpx_b': 'kpx'}       # equal without the flow
# eigenvalue-moment operators (every kernel form two_moment, gamma or exponential, delayed
# element; the exports default policy is two_moment) in the case's label order: dki is not one.
# Grouped by static configuration the rows would run primary, cross_mesh, fam, ..., kpx, kpx_b.
TWIN_EIGEN = ['primary', 'fam', 'nn', 'kpx', 'psh', 'akx', 'cross_mesh', 'kpx_b']
TWIN_LC = {'rtol': 1.0e-1, 'eigen_variant': 'kpx_b'}     # measured max 2.0e-3
# absorption_kernel acts only on an absorption detector's time kernel, and on the synthetic
# moments only the exponential form is accepted there (two_moment and gamma refuse 864 entries,
# c2 min -6.2e-8): akx's K is the primary's, so its own static operator shows in the call record.
OUTPUT_SAME = {'akx': 'primary'}


def _twin_edits(case: dict) -> None:
    case['verification']['identity']['lambda_conventions'] = dict(TWIN_LC)


@pytest.fixture(scope='module')
def truns(xp, tmp_path_factory):
    """TS: the static case with TWIN_VARIANTS and the identity gates with
    lambda_conventions; TF: the same case flowing (network A on the primary
    and the one-key variants; cross_mesh the stagnant network, kpx_b
    network B), run with tfm.replica_kernels wrapped: each call's static
    configuration (the OP_KEYS values) is recorded. Only the static twin
    calls tfm.replica_kernels in a flowing exports case (the flowing
    operators use run_tfm's own copy), so the record counts its builds."""
    tmp = tmp_path_factory.mktemp('p6twin')
    M = xp['meshes']['C2']
    fa = {'volume_record': vrec(xp['vr']), 'network': net_a(M)}
    fv = copy.deepcopy(TWIN_VARIANTS)
    fv[-2]['flow'] = {'volume_record': vrec(xp['vr']), 'network': {'kind': 'stagnant'}}
    fv[-1]['flow'] = {'volume_record': vrec(xp['vr']), 'network': net_b(M)}
    calls = []
    real = tfm.replica_kernels

    def recorder(*args, **kw):
        calls.append(tuple(kw[k] for k in OP_KEYS))
        return real(*args, **kw)
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['TS'] = _run_to(xcase(xp, name='p6_twin', variants=TWIN_VARIANTS,
                                  edits=[_twin_edits]), tmp / 'TS')
        mp.setattr(tfm, 'replica_kernels', recorder)
        out['TF'] = _run_to(xcase(xp, name='p6_twin', flow_spec=fa, variants=fv,
                                  edits=[_twin_edits]), tmp / 'TF')
    out['calls'] = calls
    return out


def test_w2_one_key_variants_differ_and_flow_only_variants_do_not(truns):
    """The twin fixture's premise, on the static case (exit 0): the K of
    fam, nn, kpx, dki and psh differs from the primary's by more than 1e-8
    of max|K| (measured 1.2e-2, 9.8e-1, 4.2e-7, 4.4e-5, 2.3e-5), so a twin
    that gave one of them the primary's static operator would show in its
    static_fuel_K; akx's K is the primary's bit for bit (OUTPUT_SAME: no
    absorption detector), and cross_mesh and kpx_b, without their flow,
    are the primary and kpx bit for bit."""
    ts = truns['TS']
    assert ts['rc'] == 0, ts['rc']
    z = ts['z']
    for lab in TWIN_ONE_KEY:
        if lab in OUTPUT_SAME:
            continue
        assert _rel_absmax(z[f'K{_sfx(lab)}'], z['K']) > 1e-8, lab
    for lab, same in dict(TWIN_SAME, **OUTPUT_SAME).items():
        assert np.array_equal(z[f'K{_sfx(lab)}'], z[f'K{_sfx(same)}']), lab


def test_w2_static_twin_shares_one_operator_per_static_configuration(truns):
    """REV-6be94b0-03: the flowing case builds one static operator set (one
    tfm.replica_kernels call) per configuration without the flow, in the
    order of the first label of each: the primary, the six one-key
    variants; cross_mesh shares the primary's and kpx_b kpx's (7 calls for
    9 labels, not 9), and each call's configuration is the resolved
    configuration of its labels."""
    tf = truns['TF']
    assert tf['rc'] == 0, tf['rc']
    ops = {'primary': tf['rc_json']['operator'],
           **{v['id']: v for v in tf['rc_json']['variants']}}
    assert list(ops) == TWIN_LABELS
    want = []
    for lab in TWIN_LABELS:
        cfg = tuple(ops[lab][k] for k in OP_KEYS)
        if cfg not in want:
            want.append(cfg)
    assert len(want) == 7
    assert truns['calls'] == want
    for lab, same in TWIN_SAME.items():
        assert tuple(ops[lab][k] for k in OP_KEYS) == tuple(ops[same][k] for k in OP_KEYS)
        assert ops[lab]['flow'] != ops[same]['flow'], lab


def test_w2_shared_static_twin_equals_the_case_without_flow_bit_for_bit(truns):
    """REV-6be94b0-03 with every static operator key varied: the flowing
    case's static_fuel_K[_variant_<id>] and static_fuel_backward_error of
    every label (the flow-only variants included) equal K and
    backward_error of the case without the flow keys bit for bit,
    static_fuel_k its k (the primary's roots once per replica), and every
    identity gate equals that case's record, lambda_conventions included:
    its eigenvalue_moment_operators list runs in the case's label order
    (TWIN_EIGEN; grouped by static configuration it would not), and its
    eigen_variant kpx_b (a flow-only variant sharing kpx's operator) has its
    Lambda_c^op per replica. Every label has its rows in each identity gate.
    reporting.static_fuel is the static case's reporting with its gate list
    and a definition stating the sharing."""
    ts, tf = truns['TS'], truns['TF']
    assert ts['rc'] == 0 and tf['rc'] == 0, (ts['rc'], tf['rc'])
    zs, zf = ts['z'], tf['z']
    for lab in TWIN_LABELS:
        assert np.array_equal(zf[f'static_fuel_K{_sfx(lab)}'], zs[f'K{_sfx(lab)}']), lab
        assert np.array_equal(zf[f'static_fuel_backward_error{_sfx(lab)}'],
                              zs[f'backward_error{_sfx(lab)}']), lab
    assert zf['static_fuel_k'].shape == zs['k'].shape == (3,)
    assert np.array_equal(zf['static_fuel_k'], zs['k'])
    assert sorted(k for k in zf if k.startswith('static_fuel_')) == sorted(
        ['static_fuel_k'] + [f'static_fuel_{a}{_sfx(lab)}' for lab in TWIN_LABELS
                             for a in ('K', 'backward_error')])
    gs = {k: v for k, v in ts['m']['verification']['gates'].items() if k != 'backward_error'}
    assert set(gs) == {'additivity', 'identity_k', 'identity_parameters', 'residue_delay',
                       'residue_flight', 'lambda_conventions'}
    g = tf['m']['verification']['gates']
    for name, rec in gs.items():
        assert g[name] == rec, name
    lc = g['lambda_conventions']
    assert lc['eigenvalue_moment_operators'] == TWIN_EIGEN
    pe = lc['primary_over_eigen_variant_minus_1']
    assert pe['eigen_variant'] == 'kpx_b' and len(pe['values']) == 3
    for gate in ('identity_k', 'identity_parameters', 'residue_delay', 'residue_flight'):
        assert set(g[gate]['per_operator']) == set(TWIN_LABELS), gate
    sf = dict(tf['m']['reporting']['static_fuel'])
    assert sf.pop('gates') == sorted(gs)
    d = sf.pop('definition')
    assert ('labels whose configurations without the flow are equal share one static operator '
            'per replica') in d
    assert sf == ts['m']['reporting']


def test_w2_variant_id_cross_mesh_runs_without_a_cross_mesh(truns, xp):
    """REV-6be94b0-02, the accepted neighbour at run time: a flowing case
    without reporting.cross_mesh runs a variant cross_mesh; the label keys
    that variant's own network (the stagnant network over the own fueled
    bins, its fingerprint in inputs.flow.networks and flow.networks), whose
    flowing kernels equal the static case's within 1e-13 of max|K| (FL0;
    measured 3.9e-16)."""
    tf, ts = truns['TF'], truns['TS']
    assert tf['rc'] == 0, tf['rc']
    m = tf['m']
    assert 'cross_mesh' not in (m.get('reporting') or {})
    net = flow.FlowNetwork(24, [{'id': 'stagnant', 'kind': 'stagnant',
                                 'bins': np.flatnonzero(fueled(xp)).tolist()}],
                           volumes=own_net_volumes(xp))
    fp = net.fingerprint()
    assert m['flow']['networks']['cross_mesh']['network']['fingerprint'] == fp
    assert m['flow']['networks']['cross_mesh']['mesh'] == 'C2'
    assert m['inputs']['flow']['networks']['cross_mesh']['fingerprint'] == fp
    assert _rel_absmax(tf['z']['K_variant_cross_mesh'], ts['z']['K']) <= 1e-13


# ------------------------------------------------- pooled shapes on the primary (REV-439df79-01)

POOLED_STATS = {'statistics': {'pooled_estimate': True, 'loo': True}}


def _pooled_shapes(case: dict) -> None:
    case['operator']['shape_source'] = 'pooled'


def _pool_parts(xp, mesh='C2') -> tuple:
    """The pinned replicas' datasets and operator inputs (library reader)."""
    dss = [e.open() for e in xp['exps']]
    return dss, [operator_inputs(ds, mesh, binding=None, allow_typeblind=False) for ds in dss]


def _pool(dss, inps, skip=None) -> dict:
    """The library's pooled inputs (ReplicaPool: replica-mean matrices and
    moments) of every replica, or of every replica but ``skip``."""
    pool = ReplicaPool()
    for j, (ds, inp) in enumerate(zip(dss, inps)):
        if j != skip:
            pool.add(inp, ds.label)
    return pool.inputs()


def _own_build(inp, oc: dict, network, shapes=None):
    """A flowing operator from the library's pieces: TFMOperator.from_arrays
    on the inputs with the own network and the configuration's operator
    keys; shapes None = the inputs' own moments as kernel shapes."""
    return TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, shape_moments=shapes,
                                   flow=network, grouping=oc['grouping'],
                                   normalization=oc['normalization'],
                                   kernel_policy=oc['kernel_policy'],
                                   delayed_kernel=oc['delayed_kernel'],
                                   absorption_kernel=oc['absorption_kernel'])


@pytest.fixture(scope='module')
def pruns(xp, tmp_path_factory):
    """shape_source pooled on the primary with the pooled and leave-one-out
    estimates (P4's and P8's configuration), no variants, no identity: Sp
    the static case, FSTp the stagnant network, Fp network A."""
    tmp = tmp_path_factory.mktemp('p6pooled')
    nets = {'Sp': None, 'FSTp': {'kind': 'stagnant'}, 'Fp': net_a(xp['meshes']['C2'])}
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        for key, net in nets.items():
            fs = None if net is None else {'volume_record': vrec(xp['vr']), 'network': net}
            out[key] = _run_to(xcase(xp, name='p6_pooled_shapes', flow_spec=fs, variants=[],
                                     identity=False, reporting=copy.deepcopy(POOLED_STATS),
                                     edits=[_pooled_shapes]), tmp / key)
    return out


def test_w2_pooled_shapes_stagnant_network_gives_the_static_case(pruns, xp):
    """REV-439df79-01, FL0 with shape_source pooled on the primary: the
    stagnant network's replica kernels and its pooled, leave-one-out and
    replica-mean estimates equal the static case's (tfm.replica_kernels)
    within 1e-13 of max|K| (measured <= 6.0e-16). The static leave-one-out
    estimates are the library's pieces with each leave-one-out pool's own
    moments as shapes (within 1e-12, measured 0); with the full pool's
    shapes instead they move by more than 1e-8 (measured 1.8e-5), so a
    leave-one-out operator built with the full pool's shapes fails here."""
    for key, r in pruns.items():
        assert r['rc'] == 0, key
        assert r['rc_json']['operator']['shape_source'] == 'pooled', key
    s, f = pruns['Sp']['z'], pruns['FSTp']['z']
    for k in ('K', 'stats_K_pooled', 'stats_K_loo', 'stats_K_mean'):
        assert f[k].shape == s[k].shape and _rel_absmax(f[k], s[k]) <= 1e-13, k
    oc = pruns['Sp']['rc_json']['operator']
    modes, dets = _own_modes_dets(xcase(xp), dict(REGIONS_X))
    omega = s['omega']
    dss, inps = _pool_parts(xp)
    shapes = _pool(dss, inps)['moments']
    loo, loo_full = [], []
    for j in range(len(dss)):
        li = _pool(dss, inps, skip=j)
        loo.append(tfm.solve(_own_build(li, oc, None), omega, modes, dets).K)
        loo_full.append(tfm.solve(_own_build(li, oc, None, shapes), omega, modes, dets).K)
    assert _rel_absmax(s['stats_K_loo'], np.array(loo)) <= 1e-12
    assert _rel_absmax(np.array(loo_full), np.array(loo)) > 1e-8


def test_w2_pooled_shapes_flowing_estimates_equal_the_library(pruns, xp):
    """REV-439df79-01 on network A with shape_source pooled on the primary:
    the replica kernels (the full pool's moments as shapes), the pooled
    estimate (the pool's own moments) and the leave-one-out estimates (each
    leave-one-out pool's own moments as shapes, the same network) equal the
    library's pieces with the own network within 1e-12 of max|K| (measured
    0). Discrimination: the full pool's shapes on the leave-one-out
    operators (> 1e-8, measured 5.0e-6), leave-one-out operators without
    the network (> 1e-3, measured 0.73), the replicas' own shapes (> 1e-8,
    measured 6.3e-6) and the pooled estimate in place of the leave-one-out
    ones (> 1e-4, measured 3.5e-3)."""
    r = pruns['Fp']
    assert r['rc'] == 0
    z, oc = r['z'], r['rc_json']['operator']
    net = own_network(xp, net_a(xp['meshes']['C2']))
    modes, dets = _own_modes_dets(xcase(xp), dict(REGIONS_X))
    omega = z['omega']
    dss, inps = _pool_parts(xp)
    shapes = _pool(dss, inps)['moments']

    def k_of(op):
        return tfm.solve(op, omega, modes, dets).K
    krep = np.array([k_of(_own_build(inp, oc, net, shapes)) for inp in inps])
    kpool = k_of(_own_build(_pool(dss, inps), oc, net))
    loo = np.array([k_of(_own_build(_pool(dss, inps, skip=j), oc, net))
                    for j in range(len(dss))])
    assert z['K'].shape == krep.shape and _rel_absmax(z['K'], krep) <= 1e-12
    assert _rel_absmax(z['stats_K_pooled'], kpool) <= 1e-12
    assert z['stats_K_loo'].shape == loo.shape and _rel_absmax(z['stats_K_loo'], loo) <= 1e-12
    loo_full = np.array([k_of(_own_build(_pool(dss, inps, skip=j), oc, net, shapes))
                         for j in range(len(dss))])
    loo_static = np.array([k_of(_own_build(_pool(dss, inps, skip=j), oc, None))
                           for j in range(len(dss))])
    own_shapes = np.array([k_of(_own_build(inp, oc, net)) for inp in inps])
    assert _rel_absmax(loo_full, loo) > 1e-8
    assert _rel_absmax(loo_static, loo) > 1e-3
    assert _rel_absmax(own_shapes, krep) > 1e-8
    assert _rel_absmax(np.broadcast_to(kpool, loo.shape), loo) > 1e-4


def _own_modes_dets(case: dict, mesh_cells: dict, mode_ids=None, det_ids=None):
    """Mode and detector objects of the case written here (not run_tfm's)."""
    modes, dets = [], []
    for m in case['modes']:
        if mode_ids is not None and m['id'] not in mode_ids:
            continue
        cells = mesh_cells.get(m.get('region'))
        if m['kind'] == 'source':
            modes.append(tfm.SourceMode(region=cells))
        else:
            modes.append(tfm.ProductionScalingMode(types=m.get('types', 'all'), region=cells))
    for d in case['detectors']:
        if det_ids is not None and d['id'] not in det_ids:
            continue
        dets.append(tfm.Detector(d['kind'], region=mesh_cells.get(d.get('region')),
                                 normalize=d.get('normalize', 'absolute')))
    return modes, dets


def _library_K(xp, oc: dict, network, mesh, modes, dets, omega) -> list:
    out, ks = [], []
    for e in xp['exps']:
        op = tfm.build_operator(e.open(), mesh, grouping=oc['grouping'],
                                normalization=oc['normalization'],
                                kernel_policy=oc['kernel_policy'],
                                delayed_kernel=oc['delayed_kernel'], binding=None,
                                shape_moments=None, allow_typeblind=False,
                                absorption_kernel=oc['absorption_kernel'], flow=network)
        out.append(tfm.solve(op, omega, modes, dets).K)
        ks.append(op)
    return out, ks


def _label_specs(xp) -> dict:
    """label -> the explicit/stagnant network spec of case F (own)."""
    M = xp['meshes']['C2']
    a = net_a(M)
    return {'primary': a, 'fam': a, 'nn': a, 'off': {'kind': 'stagnant'}, 'alt': net_b(M)}


def test_w2_flowing_kernels_equal_the_library_on_the_own_networks(xruns, xp):
    """The flowing kernels of case F, per label and replica (primary,
    family, normalization none, the stagnant 'off', network B 'alt') and the
    cross-mesh kernels on C1, equal tfm.build_operator(..., flow=) and
    tfm.solve on each pinned replica with the network built here from the
    spec on the own volumes (V_salt_eq on the bins with V > 1e-9 V_bin)
    within 1e-12 of max|K|. Discrimination: the network on V_11 (no basket
    salt), the static operator and the primary's network in place of B
    each move K by more than 1e-6."""
    r = xruns['F']
    z, rc = r['z'], r['rc_json']
    omega = z['omega']
    cells = {k: v for k, v in REGIONS_X.items()}
    modes, dets = _own_modes_dets(xcase(xp), cells)
    ops = {'primary': rc['operator'], **{v['id']: v for v in rc['variants']}}
    specs = _label_specs(xp)
    for lab, spec in specs.items():
        want, _ = _library_K(xp, ops[lab], own_network(xp, spec), 'C2', modes, dets, omega)
        assert _rel_absmax(z[f'K{_sfx(lab)}'], np.array(want)) <= 1e-12, lab
    prim = z['K']
    v11, _ = _library_K(xp, ops['primary'], own_network(xp, specs['primary'], which='V11'),
                        'C2', modes, dets, omega)
    assert _rel_absmax(np.array(v11), prim) > 1e-6
    assert _rel_absmax(xruns['S0']['z']['K'], prim) > 1e-6
    assert _rel_absmax(z['K_variant_alt'], prim) > 1e-6
    cmo = rc['reporting']['cross_mesh']['operator']
    cm_modes, cm_dets = _own_modes_dets(xcase(xp), {}, ['nu', 'src'], ['b', 'p'])
    want, _ = _library_K(xp, cmo, own_network(xp, net_c1(xp['meshes']['C1']), mesh='C1'), 'C1',
                         cm_modes, cm_dets, omega)
    assert z['cross_mesh_K'].shape == (3, omega.size, 2, 2)
    assert _rel_absmax(z['cross_mesh_K'], np.array(want)) <= 1e-12
    static_cm, _ = _library_K(xp, cmo, None, 'C1', cm_modes, cm_dets, omega)
    assert _rel_absmax(np.array(static_cm), z['cross_mesh_K']) > 1e-6


def test_w2_flow_records_volumes_fingerprints_and_label(xruns, xp):
    """Case F's records (card W2): per label and replica k_static (the
    static case's root, bit for bit), k_flow (the library operator's),
    drho_circ = (1/k_flow - 1/k_static) x 1e5 (D7), beta^op flowing and
    static (D8, the library operator's parameters); the npz flow_* arrays
    equal the manifest rows; the network fingerprint of every label (cross
    mesh included) is the own network's in inputs.flow, flow.networks and
    every row; the volumes block from the own record (18 fueled bins of 24,
    the sub-threshold can bin excluded, the basket salt share); the label
    msr_flowing_fuel_model (D9) on the manifest, the npz and the reporting,
    while the static twin's records, like the static case S0, carry the
    exports' producer label, msr_static_fuel_workflow_verification on these
    TFM-MSRE exports (TASK-20261012-04 P4, D9; the solid-fuel label before)."""
    r = xruns['F']
    m, z, rc = r['m'], r['z'], r['rc_json']
    assert m['applicability'] == FLOW_LABEL and str(z['applicability']) == FLOW_LABEL
    assert m['flow']['applicability'] == FLOW_LABEL
    assert m['reporting']['applicability'] == FLOW_LABEL
    assert m['reporting']['static_fuel']['applicability'] == MSR_STATIC_LABEL
    assert xruns['S0']['m']['applicability'] == MSR_STATIC_LABEL
    assert str(xruns['S0']['z']['applicability']) == MSR_STATIC_LABEL
    ops = {'primary': rc['operator'], **{v['id']: v for v in rc['variants']}}
    specs = _label_specs(xp)
    cells = dict(REGIONS_X)
    modes, dets = _own_modes_dets(xcase(xp), cells)
    s0k = xruns['S0']['z']['k']
    for lab, spec in list(specs.items()) + [('psh', specs['primary'])]:
        net = own_network(xp, spec)
        if spec['kind'] == 'stagnant':      # the builder's region id (fingerprint input)
            net = flow.FlowNetwork(net.n_bins, [{'id': 'stagnant', 'kind': 'stagnant',
                                                 'bins': np.flatnonzero(fueled(xp)).tolist()}],
                                   volumes=own_net_volumes(xp))
        fp = net.fingerprint()
        assert m['inputs']['flow']['networks'][lab]['fingerprint'] == fp, lab
        assert m['flow']['networks'][lab]['network']['fingerprint'] == fp, lab
        rows = m['flow']['per_operator'][lab]
        assert [x['network_fingerprint'] for x in rows] == [fp] * 3
        for key in ('k_static', 'k_flow', 'drho_circ_pcm', 'beta_op_flow', 'beta_op_static',
                    'no_column_share', 'out_of_model_share'):
            assert np.array_equal(z[f'flow_{key}{_sfx(lab)}'], [x[key] for x in rows]), (lab, key)
        if lab == 'psh':
            continue
        _, lib = _library_K(xp, ops[lab], net, 'C2', modes[:1], dets[:1], z['omega'][:1])
        for x, op in zip(rows, lib):
            assert x['drho_circ_pcm'] == pytest.approx(
                (1.0 / x['k_flow'] - 1.0 / x['k_static']) * 1e5, rel=1e-12, abs=1e-12)
            assert x['k_flow'] == pytest.approx(op.k, rel=1e-13)
            par = op.parameters()
            assert x['beta_op_flow'] == pytest.approx(par['operator']['beta'], rel=1e-12)
            assert x['beta_op_static'] == pytest.approx(par['static']['beta'], rel=1e-12)
        if ops[lab]['grouping'] == 'pooled' and ops[lab]['normalization'] == 'critical':
            assert np.array_equal([x['k_static'] for x in rows], s0k), lab
    assert all(x['drho_circ_pcm'] > 0 for x in m['flow']['per_operator']['primary'])
    vb, v11, vse = xp['vr']['vols']['C2']
    fu = fueled(xp)
    vol = m['flow']['networks']['primary']['volumes']
    assert vol['n_fueled'] == int(fu.sum()) == 18 and vol['n_bins'] == 24
    assert vol['near_threshold_bins'] == [] and vol['fueled_tau'] == FUELED_TAU
    assert vol['fueled_equals_volume_record_fueled_bins_V11'] is True
    assert vol['fueled_equals_export_fueled_bins'] is True
    assert vol['salt_eq_total_cm3'] == pytest.approx(float(vse[fu].sum()), rel=1e-14)
    assert vol['V11_total_cm3'] == pytest.approx(float(v11[fu].sum()), rel=1e-14)
    assert vol['basket_salt_share'] == pytest.approx(
        float((vse[fu].sum() - v11[fu].sum()) / vse[fu].sum()), rel=1e-12)
    cm = m['flow']['networks']['cross_mesh']
    assert cm['mesh'] == 'C1' and cm['volumes']['n_fueled'] == 4
    fp = own_network(xp, net_c1(xp['meshes']['C1']), mesh='C1').fingerprint()
    assert cm['network']['fingerprint'] == fp
    assert m['inputs']['flow']['networks']['cross_mesh']['fingerprint'] == fp
    assert m['inputs']['flow']['volume_records'] == {xp['vr']['sha256']: {
        'path': str(xp['vr']['json']), 'sha256': xp['vr']['sha256'],
        'npz_path': str(xp['vr']['dir'] / 'volumes.npz'), 'npz_sha256': xp['vr']['npz_sha256']}}


def test_w2_flow_gates_cover_every_label_and_replica(xruns):
    """The split residue gates of case F: delay limit 1e-12 and flight 1e-10
    (S1's), h = 1e-8 rad/s, over every label (normalization none included)
    and replica; both pass. flow_additivity (limit 1e-13) is the additivity
    of the flowing kernels: its value per label and replica equals
    verification.additivity recomputed here on the npz K, and its maximum
    the gate's (the static operators' additivity is the 'additivity' gate)."""
    r = xruns['F']
    g, z = r['m']['verification']['gates'], r['z']
    labels = set(LABELS)
    reps = list(r['m']['flow']['per_operator']['primary'][i]['replica'] for i in range(3))
    for name, limit in (('flow_residue_delay', RESIDUE['delay_rtol']),
                        ('flow_residue_flight', RESIDUE['flight_rtol'])):
        assert g[name]['pass'] is True and g[name]['limit'] == limit, name
        assert g[name]['h_rad_s'] == RESIDUE['h'] and abs(g[name]['max']) <= limit
        assert set(g[name]['per_operator']) == labels
        assert all(sorted(v) == sorted(reps) for v in g[name]['per_operator'].values())
    fa = g['flow_additivity']
    assert fa['pass'] is True and fa['limit'] == 1e-13
    ids = list(z['mode_ids'])
    best = 0.0
    for lab in LABELS:
        for j, rep in enumerate(reps):
            a = vf.additivity(z[f'K{_sfx(lab)}'][j], ids.index('nu'),
                              [ids.index('nu_low'), ids.index('nu_high')])['max_rel']
            assert fa['per_operator'][lab][rep]['nu'] == a, (lab, rep)
            best = max(best, a)
    assert fa['max'] == best


def _flow_only_case(xp, identity, residue=None) -> dict:
    fa = {'volume_record': vrec(xp['vr']), 'network': net_a(xp['meshes']['C2'])}
    c = xcase(xp, name='p6_flow_only', flow_spec=fa, variants=[], identity=identity)
    if residue is not None:
        c['verification']['identity']['residue'] = residue
    return c


def test_w2_residue_limits_follow_the_identity_settings(tmp_path, xp):
    """With verification.identity.residue {delay_rtol 5e-12, flight_rtol
    3e-10} the flow residue gates take those limits (delay and flight
    apart), beside the static residue gates."""
    res = {'delay_rtol': 5.0e-12, 'flight_rtol': 3.0e-10}
    r = _run_to(_flow_only_case(xp, True, res), tmp_path)
    assert r['rc'] == 0
    g = r['m']['verification']['gates']
    assert g['flow_residue_delay']['limit'] == 5e-12
    assert g['flow_residue_flight']['limit'] == 3e-10
    assert g['residue_delay']['limit'] == 5e-12 and g['residue_flight']['limit'] == 3e-10


RICHARDSON_H = 1e-7                     # own derivative: complex steps at 1e-7 and 2e-7 rad/s


def _dense(m) -> np.ndarray:
    return m.toarray() if hasattr(m, 'toarray') else np.asarray(m)


def own_flow_residue(op, steps) -> dict:
    """Own low-frequency residue of a flowing operator from its assembled
    K(s) (TFMOperator.K: the network's E_f(s) inside): own numpy Perron
    vectors of K(0) (x0 sum 1, psi^T x0 = 1), the single complex step
    -Im psi^T K(i h) x0 / h at each step h, and the derivative -d/ds psi^T
    K(s) x0 at 0 by Richardson's extrapolation (4 cs(h) - cs(2h))/3 at h =
    1e-7 rad/s (the h^2 term removed)."""
    _, x0, psi = _perron(_dense(op.K(0.0)).real)
    psi = psi / float(psi @ x0)

    def cs(h):
        return float(-np.imag(psi @ (_dense(op.K(1j * h)) @ x0)) / h)
    return {'cs': {h: cs(h) for h in steps},
            'derivative': (4.0 * cs(RICHARDSON_H) - cs(2.0 * RICHARDSON_H)) / 3.0}


def _check_residue_record(rec, own, h) -> None:
    """One replica's flow_residue record against the own residue at step h:
    the recorded step, total = flight + delay (the split parts), the
    complex-step and assembled totals within 1e-12 of the own complex step
    at h, the analytic total within 1e-12 of the own derivative."""
    assert rec['h_rad_s'] == h
    cs = rec['complex_step']
    assert cs['total_s'] == cs['flight_part_s'] + cs['delay_part_s']
    for key in ('total_s', 'assembled_total_s'):
        assert abs(cs[key] / own['cs'][h] - 1.0) <= 1e-12, key
    assert abs(rec['analytic']['psi_K1_x0_s'] / own['derivative'] - 1.0) <= 1e-12


def test_w2_flow_residue_values_at_the_configured_step(tmp_path, xp):
    """REV-439df79-02: with verification.identity.residue h = 1e-6 rad/s
    (delay_rtol 1e-7, so the h^2 truncation, 3.2e-10 here, passes; the
    static residue's is 1.8e-9) the flowing residue of every replica is
    evaluated at that step: the per-replica h_rad_s is 1e-6, the
    complex-step total (flight + delay) and the assembled total equal the
    own single complex step of the assembled K at 1e-6 within 1e-12
    (measured <= 7.4e-15), and the analytic total the own derivative within
    1e-12 (measured <= 2.3e-16). The delay part's recorded relative
    difference is its h^2 truncation (the recorded -(cs(h) - cs(2h))/3
    estimate within 1e-3 of it, measured 1.2e-6). Discrimination: the own
    complex step at 2h and at the default 1e-8 differ from the one at h by
    more than 1e-10 and 3e-11 (measured 9.4e-10 and 3.1e-10), so a delay
    part at 2h or a step taken from the defaults fails the 1e-12."""
    h = 1e-6
    r = _run_to(_flow_only_case(xp, True, {'h': 1.0e-6, 'delay_rtol': 1.0e-7}), tmp_path)
    assert r['rc'] == 0
    m, oc = r['m'], r['rc_json']['operator']
    g = m['verification']['gates']
    assert g['flow_residue_delay']['limit'] == 1e-7 and g['residue_delay']['limit'] == 1e-7
    for name in ('flow_residue_delay', 'flow_residue_flight', 'residue_delay', 'residue_flight'):
        assert g[name]['pass'] is True, name
    assert g['flow_residue_delay']['h_rad_s'] == h == g['flow_residue_flight']['h_rad_s']
    fc = m['reporting']['flow_checks']['primary']
    rows = m['flow']['per_operator']['primary']
    _, inps = _pool_parts(xp)
    net = own_network(xp, net_a(xp['meshes']['C2']))
    assert len(rows) == len(inps) == 3
    for row, inp in zip(rows, inps):
        rec = fc[row['replica']]['flow_residue']
        own = own_flow_residue(_own_build(inp, oc, net), (h, 2.0 * h, RESIDUE['h']))
        _check_residue_record(rec, own, h)
        assert rec['delay_rel'] < 0 and rec['delay_rel'] == pytest.approx(
            rec['delay_truncation_rel_estimate'], rel=1e-3)
        assert abs(own['cs'][2.0 * h] / own['cs'][h] - 1.0) > 1e-10
        assert abs(own['cs'][RESIDUE['h']] / own['cs'][h] - 1.0) > 3e-11


def test_w2_flow_residue_values_of_every_label_at_the_default_step(xruns, xp):
    """REV-439df79-02 on case F at the default step 1e-8 rad/s: for every
    operator label (family, normalization none, pooled shapes, the
    stagnant 'off', network B 'alt') and replica the recorded step is 1e-8
    and the residue record equals the own residue of the library operator
    with the own network (_check_residue_record: 1e-12)."""
    r = xruns['F']
    m, rc = r['m'], r['rc_json']
    ops = {'primary': rc['operator'], **{v['id']: v for v in rc['variants']}}
    specs = dict(_label_specs(xp), psh=net_a(xp['meshes']['C2']))
    fc = m['reporting']['flow_checks']
    assert set(fc) == set(LABELS)
    dss, inps = _pool_parts(xp)
    shapes = _pool(dss, inps)['moments']
    for lab in LABELS:
        oc = ops[lab]
        net = own_network(xp, specs[lab])
        sh = shapes if oc['shape_source'] == 'pooled' else None
        assert (sh is not None) == (lab == 'psh'), lab
        rows = m['flow']['per_operator'][lab]
        assert len(rows) == len(inps)
        for row, inp in zip(rows, inps):
            own = own_flow_residue(_own_build(inp, oc, net, sh), (RESIDUE['h'],))
            _check_residue_record(fc[lab][row['replica']]['flow_residue'], own, RESIDUE['h'])


def test_w2_without_identity_no_static_twin_and_default_residue_limits(tmp_path, xp):
    """Without verification.identity: no static twin (no static_fuel_*
    arrays, no identity or additivity gates), the flow residue gates at the
    defaults (1e-12, 1e-10) and the backward-error gate; exit 0."""
    r = _run_to(_flow_only_case(xp, False), tmp_path)
    assert r['rc'] == 0
    g = r['m']['verification']['gates']
    assert set(g) == {'backward_error', 'flow_residue_delay', 'flow_residue_flight'}
    assert g['flow_residue_delay']['limit'] == 1e-12 and g['flow_residue_flight']['limit'] == 1e-10
    assert not [k for k in r['z'] if k.startswith('static_fuel')]
    assert 'static_fuel' not in (r['m'].get('reporting') or {})


@pytest.mark.parametrize('which', ['static', 'flowing'])
def test_w2_backward_error_gate_covers_static_and_flowing_solves(tmp_path, xp, monkeypatch,
                                                                 which):
    """The backward_error gate of a flowing case with verification.identity
    covers the static operators' solves and the flowing ones: with the
    backward errors of one side's solves set to 1e-6 (tfm.solve wrapped),
    the gate fails with max 1e-6 (exit 1), whichever side it is."""
    from msrnoise.tfm import frequency
    real = frequency.solve

    def wrapped(op, *a, **kw):
        resp = real(op, *a, **kw)
        flowing = getattr(op, '_flow', None) is not None
        if flowing == (which == 'flowing'):
            resp.backward_error = np.full_like(np.asarray(resp.backward_error), 1e-6)
        return resp
    monkeypatch.setattr(frequency, 'solve', wrapped)
    monkeypatch.setattr(tfm, 'solve', wrapped)
    r = _run_to(_flow_only_case(xp, True), tmp_path)
    assert r['rc'] == 1
    be = r['m']['verification']['gates']['backward_error']
    assert be['pass'] is False and be['max'] == 1e-6


@pytest.mark.parametrize('n_replicas', [1, 3], ids=['one_replica', 'three_replicas'])
@pytest.mark.parametrize('inflated', ['fam', 'primary'])
def test_w2_backward_error_gate_covers_every_static_configuration(tmp_path, xp, monkeypatch,
                                                                  inflated, n_replicas):
    """REV-dd968ce-01: the backward_error gate covers the static solves of
    every configuration group, not only one. A flowing case with the
    variant 'fam' (grouping family: a static operator of its own beside the
    primary's, grouping pooled) and the identity gates; only one group's
    static solves have their backward errors set to 1e-6 (tfm.solve
    wrapped: no flow and that grouping). The gate then fails with max 1e-6
    (exit 1); the other group's static and every flowing backward error
    stay below 1e-12 (unperturbed about 4e-15), the recorded
    static_fuel_backward_error[_variant_fam] of the inflated group is 1e-6
    throughout, and every other gate passes. With one replica the static
    twin solves outside tfm.replica_kernels, so only its per-label maximum
    carries the solves (the three-replica leg also goes through
    replica_kernels' own maximum)."""
    from msrnoise.tfm import frequency
    real = frequency.solve
    grouping = {'fam': 'family', 'primary': 'pooled'}[inflated]
    seen = []

    def wrapped(op, *a, **kw):
        resp = real(op, *a, **kw)
        static = getattr(op, '_flow', None) is None
        seen.append((static, op.grouping))
        if static and op.grouping == grouping:
            resp.backward_error = np.full_like(np.asarray(resp.backward_error), 1e-6)
        return resp
    monkeypatch.setattr(frequency, 'solve', wrapped)
    monkeypatch.setattr(tfm, 'solve', wrapped)
    fa = {'volume_record': vrec(xp['vr']), 'network': net_a(xp['meshes']['C2'])}
    case = xcase(xp, name='p6_flow_be_groups', flow_spec=fa, exps=xp['exps'][:n_replicas],
                 variants=[{'id': 'fam', 'grouping': 'family'}], identity=True)
    r = _run_to(case, tmp_path)
    assert {s for s in seen} == {(True, 'family'), (True, 'pooled'),       # both static groups
                                  (False, 'family'), (False, 'pooled')}    # both flowing labels
    assert r['rc'] == 1
    be = r['m']['verification']['gates']['backward_error']
    assert be['pass'] is False and be['max'] == 1e-6 and be['limit'] < 1e-6
    z = r['z']
    key = {'fam': 'static_fuel_backward_error_variant_fam',
           'primary': 'static_fuel_backward_error'}
    hit, other = key[inflated], key['primary' if inflated == 'fam' else 'fam']
    assert z[hit].shape[0] == z[other].shape[0] == n_replicas
    assert np.all(z[hit] == 1e-6)
    assert z[other].max() < 1e-12
    for k in ('backward_error', 'backward_error_variant_fam'):
        assert z[k].max() < 1e-12
    others = {k: g for k, g in r['m']['verification']['gates'].items() if k != 'backward_error'}
    assert others and all(g['pass'] is True for g in others.values()), \
        {k: g['pass'] for k, g in others.items()}


@pytest.mark.parametrize('eps, passes', [(3e-13, False), (3e-14, True)],
                         ids=['3x_above_the_limit', '3x_below_the_limit'])
def test_w2_flow_additivity_gate_decides_at_its_limit(tmp_path, xp, monkeypatch, eps, passes):
    """REV-439df79-04: the flowing kernels' uniform mode 'nu' (the
    partition's total) scaled by 1 + eps (tfm.solve wrapped, flowing
    operators only) makes flow_additivity's maximum eps (within 5 %; the
    unperturbed one is 6.5e-16): at eps = 3e-13 the gate fails (exit 1), at
    3e-14 it passes (exit 0), with pass == (max <= limit) at the limit 1e-13;
    the static operators' additivity gate stays below 1e-14 and passes."""
    from msrnoise.tfm import frequency
    real = frequency.solve
    assert MODES_X[0]['id'] == 'nu'

    def wrapped(op, *a, **kw):
        resp = real(op, *a, **kw)
        if getattr(op, '_flow', None) is not None:
            k = np.array(resp.K, copy=True)
            k[..., 0] = k[..., 0] * (1.0 + eps)
            resp.K = k
        return resp
    monkeypatch.setattr(frequency, 'solve', wrapped)
    monkeypatch.setattr(tfm, 'solve', wrapped)
    r = _run_to(_flow_only_case(xp, True), tmp_path)
    assert r['rc'] == (0 if passes else 1)
    g = r['m']['verification']['gates']
    fa = g['flow_additivity']
    assert fa['limit'] == 1e-13
    assert fa['max'] == pytest.approx(eps, rel=0.05)
    assert fa['pass'] is passes and fa['pass'] == (fa['max'] <= fa['limit'])
    assert g['additivity']['pass'] is True and g['additivity']['max'] < 1e-14
    assert r['m']['verification_passed'] is passes


# ================================================================ W4: loader refusals

def _v9_dict() -> dict:
    c = yaml.safe_load(CASE_V9.read_text())
    c['source']['material'] = str(FLOW_MATERIAL)
    c['source']['geometry'] = str(GEOMETRY)
    return c


EXPL = {'kind': 'explicit',
        'regions': [{'id': 'a', 'kind': 'plug', 'bins': [0, 1, 2], 'times_s': [1.0, 1.5, 0.5]},
                    {'id': 'b', 'kind': 'mixed', 'bin_range': [3, 6], 'residence_s': 2.0},
                    {'id': 'still', 'kind': 'stagnant', 'bins': [7]}],
        'connections': [{'from': 'a', 'to': 'b', 'fraction': 1.0},
                        {'from': 'b', 'to': 'loop', 'fraction': 0.6},
                        {'from': 'b', 'to': 'exit', 'fraction': 0.4},
                        {'from': 'loop', 'to': 'a', 'fraction': 1.0}],
        'loop': {'time_s': 3.0}}
VOLREC = {'path': 'vol/volume_record.json', 'sha256': 'a' * 64}
MSRE_NET = {'kind': 'msre', 'tau_core_s': 8.4, 'tau_circuit_s': 25.2}


def _x_dict(network=None, *, flow_on=True) -> dict:
    """An exports case for the loader (the loader reads no replica file)."""
    c = {'name': 'p6_load', 'source': {'kind': 'exports', 'mesh': 'C2', 'replicas': [
        {'id': 'r1', 'path': 'r1', 'sha256': '0' * 64},
        {'id': 'r2', 'path': 'r2', 'sha256': '1' * 64}]},
        'frequency': dict(OMEGA_X), 'operator': {'grouping': 'pooled'},
        'regions': [{'id': 'low', 'bin_range': [0, 8]}],
        'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
        'detectors': [{'id': 'b', 'kind': 'births'}, {'id': 'p', 'kind': 'production'}],
        'outputs': {'format': 'npz', 'dir': 'unused'}}
    if flow_on:
        c['operator']['flow'] = {'volume_record': dict(VOLREC),
                                 'network': copy.deepcopy(network or EXPL)}
    return c


def _set(path):
    def fn(c, v):
        x = c
        for k in path[:-1]:
            x = x[int(k)] if isinstance(x, list) else x[k]
        last = path[-1]
        if isinstance(x, list):
            x[int(last)] = v
        else:
            x[last] = v
    return fn


def _netset(*path):
    return lambda c, v: _set(('operator', 'flow', 'network') + path)(c, v)


def _drop(*path):
    def fn(c, _):
        x = c
        for k in path[:-1]:
            x = x[k]
        x.pop(path[-1])
    return fn


CM_FLOW = {'id': 'cm', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['b'],
           'operator': {'flow': {'volume_record': dict(VOLREC), 'network': {'kind': 'stagnant'}}}}
FS_PIN = {'id': 'fs', 'path': 'fs', 'sha256': '2' * 64}
WP5 = {'modes': ['nu', 'src'], 'detectors': ['b', 'p'],
       'informative_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2},
       'overflow_bin_s': [1.0e-3, 1.0e+0]}
KERNEL_FORMS = {'mode': 'nu_uniform', 'detector': 'births', 'forms': ['exponential', 'gamma'],
                'closed_loop_rule': {'omega_T_max': 1.0e-1, 'ratio_min': 5.0e-1, 'ratio_max': 2.0}}

DC_SET = {'id': 'dc', 'replicas': [{'id': 'k1', 'path': 'k1', 'sha256': '3' * 64}]}
# (id, base, edit, value, message regex); base 'mf' = V9, 'x' = _x_dict()
LOAD_REFUSALS = [
    # ---- manufactured (V9)
    ('mf_blind', 'mf', _set(('operator', 'grouping')), 'blind', 'blind'),
    ('mf_variant_blind', 'mf', _set(('variants', 0, 'grouping')), 'blind', 'blind'),
    ('mf_variant_sets_flow', 'mf', _set(('variants', 0, 'flow')), {'loop_time_s': 10.0},
     'variant family'),
    ('mf_loop_zero', 'mf', _set(('operator', 'flow', 'loop_time_s')), 0.0,
     r'loop_time_s: 0\.0 is less than or equal to the minimum of 0'),
    ('mf_loop_negative', 'mf', _set(('operator', 'flow', 'loop_time_s')), -1.0,
     r'loop_time_s: -1\.0 is less than or equal'),
    ('mf_return_fraction_open_inlet', 'mf', _set(('operator', 'flow')),
     {'loop_time_s': None, 'return_fraction': 1.0}, 'return_fraction needs a loop'),
    ('mf_return_fraction_above_1', 'mf', _set(('operator', 'flow', 'return_fraction')), 1.5,
     r'return_fraction: 1\.5 is greater than the maximum of 1'),
    ('mf_return_fraction_negative', 'mf', _set(('operator', 'flow', 'return_fraction')), -0.1,
     r'return_fraction: -0\.1 is less than the minimum of 0'),
    ('mf_kernel_forms', 'mf', _set(('verification', 'kernel_forms')), KERNEL_FORMS,
     'kernel_forms'),
    ('mf_stagnant_material', 'mf', _set(('source', 'material')),
     str(ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml'), r'moving salt|u > 0'),
    ('mf_exports_flow_keys', 'mf', _set(('operator', 'flow')),
     {'volume_record': dict(VOLREC), 'network': {'kind': 'stagnant'}},
     'loop_time_s and return_fraction'),
    ('mf_unknown_flow_key', 'mf', _set(('operator', 'flow', 'transport')), 'plug',
     "'transport' was unexpected"),
    # TASK-20261012-04 P7b: the delayed-column key is refused on a manufactured source
    ('mf_delayed_columns', 'mf', _set(('operator', 'delayed_columns')), DC_SET,
     'delayed_columns applies to exports sources only'),
    ('mf_variant_delayed_columns', 'mf', _set(('variants', 0, 'delayed_columns')), DC_SET,
     'delayed_columns applies to exports sources only'),
    # ---- exports
    ('x_blind', 'x', _set(('operator', 'grouping')), 'blind', 'blind'),
    ('x_variant_blind', 'x', _set(('variants',)), [{'id': 'v', 'grouping': 'blind'}], 'blind'),
    ('x_cross_mesh_blind', 'x', _set(('reporting',)), {'cross_mesh': dict(
        copy.deepcopy(CM_FLOW), operator=dict(CM_FLOW['operator'], grouping='blind'))}, 'blind'),
    ('x_overlap', 'x', _netset('regions', 1, 'bin_range'), [2, 6],
     r"regions 'a' and 'b' overlap \(bins \[2\]\)"),
    ('x_repeated_bin', 'x', _netset('regions', 0, 'bins'), [0, 1, 1], 'non-unique'),
    ('x_bin_range_reversed', 'x', _netset('regions', 1, 'bin_range'), [6, 3], 'reversed'),
    ('x_bin_range_and_bins', 'x', _netset('regions', 1, 'bins'), [3, 4, 5], 'valid under each of'),
    ('x_fractions_above_1_by_1e-9', 'x', _netset('connections', 2, 'fraction'), 0.4 + 1e-9,
     r'sum to .*1\.000000001.*not 1 \(within 1e-12\)'),
    ('x_fractions_below_1', 'x', _netset('connections', 2, 'fraction'), 0.3,
     r'sum to .*not 1 \(within 1e-12\)'),
    ('x_region_time_zero', 'x', _netset('regions', 0, 'times_s'), [1.0, 0.0, 0.5],
     r'times_s\[1\]: 0\.0 is less than or equal'),
    ('x_region_time_negative', 'x', _netset('regions', 0, 'times_s'), [1.0, -1.0, 0.5],
     r'times_s\[1\]: -1\.0 is less than or equal'),
    ('x_residence_zero', 'x', _netset('regions', 1, 'residence_s'), 0.0,
     r'residence_s: 0\.0 is less than or equal'),
    ('x_loop_time_zero', 'x', _netset('loop', 'time_s'), 0.0,
     r'loop\.time_s: 0\.0 is less than or equal'),
    ('x_loop_return_fraction_above_1', 'x', _netset('loop', 'return_fraction'), 1.2,
     r'return_fraction: 1\.2 is greater'),
    ('x_times_count', 'x', _netset('regions', 0, 'times_s'), [1.0, 1.0], 'one time per bin'),
    ('x_plug_with_residence', 'x', _netset('regions', 0), {'id': 'a', 'kind': 'plug',
                                                           'bins': [0, 1, 2],
                                                           'residence_s': 1.0}, 'times_s'),
    ('x_mixed_with_times', 'x', _netset('regions', 1), {'id': 'b', 'kind': 'mixed',
                                                        'bins': [3, 4, 5],
                                                        'times_s': [1.0, 1.0, 1.0]},
     'residence_s'),
    ('x_stagnant_with_times', 'x', _netset('regions', 2, 'times_s'), [1.0],
     'stagnant region takes no times'),
    ('x_connection_of_a_stagnant_region', 'x', _netset('connections', 0, 'to'), 'still',
     'stagnant region'),
    ('x_connection_to_unknown_node', 'x', _netset('connections', 0, 'to'), 'zz', 'unknown node'),
    ('x_loop_without_inflow', 'x', _netset('connections'),
     [{'from': 'a', 'to': 'b', 'fraction': 1.0}, {'from': 'b', 'to': 'exit', 'fraction': 1.0},
      {'from': 'loop', 'to': 'a', 'fraction': 1.0}], 'receives no flow'),
    ('x_region_id_loop', 'x', _netset('regions', 2, 'id'), 'loop',
     r"other than \('loop', 'exit'\)"),
    ('x_variant_adds_flow_to_static', 'x', None, None, 'variant v'),
    ('x_fixed_source', 'x', _set(('source', 'fixed_source')), dict(FS_PIN),
     'fixed-source binding is not supported'),
    ('x_cross_mesh_fixed_source', 'x', _set(('reporting',)),
     {'cross_mesh': dict(copy.deepcopy(CM_FLOW), fixed_source=dict(FS_PIN))},
     'fixed-source binding is not supported'),
    ('x_wp5', 'x', _set(('reporting',)), {'wp5': copy.deepcopy(WP5)},
     'reporting.wp5 is refused with operator.flow'),
    ('x_tau_core_and_flow_rate', 'x', _set(('operator', 'flow', 'network')),
     dict(MSRE_NET, flow_rate_cm3_s=7.0e+4), 'valid under each of'),
    ('x_neither_tau_core_nor_flow_rate', 'x', _set(('operator', 'flow', 'network')),
     {'kind': 'msre', 'tau_circuit_s': 25.2}, 'not valid under any of'),
    ('x_msre_without_circuit', 'x', _set(('operator', 'flow', 'network')),
     {'kind': 'msre', 'tau_core_s': 8.4}, "'tau_circuit_s' is a required"),
    ('x_msre_heads_unknown', 'x', _set(('operator', 'flow', 'network')),
     dict(MSRE_NET, heads='plug'), "'plug' is not one of"),
    ('x_msre_tau_core_zero', 'x', _set(('operator', 'flow', 'network')),
     dict(MSRE_NET, tau_core_s=0.0), r'tau_core_s: 0\.0 is less'),
    ('x_no_volume_record', 'x', _drop('operator', 'flow', 'volume_record'), None,
     "'volume_record' is a required"),
    ('x_volume_record_without_sha256', 'x', _drop('operator', 'flow', 'volume_record', 'sha256'),
     None, "'sha256' is a required"),
    ('x_volume_record_sha256_not_hex', 'x', _set(('operator', 'flow', 'volume_record', 'sha256')),
     'z' * 64, 'does not match'),
    ('x_no_network', 'x', _drop('operator', 'flow', 'network'), None, "'network' is a required"),
    ('x_network_without_kind', 'x', _set(('operator', 'flow', 'network')), {},
     "'kind' is a required"),
    ('x_network_kind_unknown', 'x', _set(('operator', 'flow', 'network')), {'kind': 'pipe'},
     "'pipe' is not one of"),
    ('x_stagnant_network_extra_key', 'x', _set(('operator', 'flow', 'network')),
     {'kind': 'stagnant', 'bins': [0]}, "'bins' was unexpected"),
    ('x_manufactured_flow_keys', 'x', _set(('operator', 'flow')), {'loop_time_s': 10.0},
     'volume_record and network'),
    ('x_cross_mesh_static_beside_flowing_primary', 'x', _set(('reporting',)),
     {'cross_mesh': {'id': 'cm', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['b']}},
     'flows exactly when'),
    ('x_cross_mesh_flowing_beside_static_primary', 'x', None, None, 'flows exactly when'),
    # P7b: the key's form on a flowing exports case (schema), and no variant adds it
    ('x_delayed_columns', 'x', _set(('operator', 'delayed_columns')), {'path': 'dc'},
     "'path' was unexpected"),
    ('x_variant_delayed_columns', 'x', _set(('variants',)),
     [{'id': 'v', 'delayed_columns': DC_SET}],
     'a variant may replace it or set it to null'),
]


def _refusal_case(base, edit, value, rid) -> dict:
    if rid == 'x_variant_adds_flow_to_static':
        c = _x_dict(flow_on=False)
        c['variants'] = [{'id': 'v', 'flow': {'volume_record': dict(VOLREC),
                                              'network': {'kind': 'stagnant'}}}]
        return c
    if rid == 'x_cross_mesh_flowing_beside_static_primary':
        c = _x_dict(flow_on=False)
        c['reporting'] = {'cross_mesh': copy.deepcopy(CM_FLOW)}
        return c
    c = _v9_dict() if base == 'mf' else _x_dict()
    edit(c, value)
    return c


@pytest.mark.parametrize('rid, base, edit, value, match', LOAD_REFUSALS,
                         ids=[r[0] for r in LOAD_REFUSALS])
def test_w4_loader_refusals(tmp_path, rid, base, edit, value, match):
    """W4 at load time (config.load_tfm_case, ConfigError; the CLI exits 2,
    checked once below): the card's list (grouping blind with flow,
    overlapping regions, non-positive times, split fractions off 1 by more
    than 1e-12, a missing volume pin, unknown keys) and what P6 states
    beside it: a flowing manufactured case is one FV reference (no variant
    flow, no kernel_forms, a moving 1-G material, return_fraction only with
    a loop); the exports block shape on each source kind; the msre network's
    one-of (tau_core_s or flow_rate_cm3_s); a variant may not add flow to a
    static primary; the cross mesh flows exactly when the primary does;
    no fixed-source binding and no reporting.wp5 with flow; W3's
    delayed_columns (TASK-20261012-04 P7b): refused on a manufactured
    source, its form checked on an exports case, not added by a variant."""
    c = _refusal_case(base, edit, value, rid)
    p = write_case(tmp_path / 'case.yaml', c)
    with pytest.raises(config.ConfigError, match=match):
        config.load_tfm_case(p)


def test_w4_loader_refusal_exits_2_through_the_cli(tmp_path, capsys):
    """A loader refusal (flow with grouping blind) exits 2 with the message
    and writes nothing."""
    c = _v9_dict()
    c['operator']['grouping'] = 'blind'
    out = tmp_path / 'out'
    assert _cli(write_case(tmp_path / 'case.yaml', c), out) == 2
    assert 'blind' in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize('delta', [0.0, 4e-13, -4e-13])
def test_w4_fractions_within_1e_12_are_accepted(tmp_path, delta):
    """Split fractions summing to 1 within 1e-12 are accepted (exactly 1 and
    1 -+ 4e-13; 1e-9 off is refused above)."""
    c = _x_dict()
    c['operator']['flow']['network']['connections'][2]['fraction'] = 0.4 + delta
    case = config.load_tfm_case(write_case(tmp_path / 'case.yaml', c))
    got = case['operator']['flow']['network']['connections'][2]['fraction']
    assert got == 0.4 + delta


def test_w2_v9_and_an_exports_flow_block_resolve(tmp_path):
    """The two flow shapes resolve (schema if/then by loop_time_s): V9's
    manufactured block with the default return fraction, and an exports
    block whose explicit regions' bin_range is written as bins, the loop's
    return fraction defaulted to 1, the msre network's heads to mixed and
    its return fraction to 1; flow_volume_records maps every label to the
    record's absolute path, resolved from the case file's directory."""
    v9 = config.load_tfm_case(CASE_V9)
    assert v9['operator']['flow'] == {'loop_time_s': 40.0, 'return_fraction': 1.0}
    assert [v.get('flow') for v in v9['variants']] == [{'loop_time_s': 40.0,
                                                        'return_fraction': 1.0}]
    c = _x_dict()
    c['variants'] = [{'id': 'n0', 'flow': {'volume_record': dict(VOLREC),
                                           'network': dict(MSRE_NET)}},
                     {'id': 'fam', 'grouping': 'family'}]
    case = config.load_tfm_case(write_case(tmp_path / 'sub' / 'case.yaml', c))
    net = case['operator']['flow']['network']
    assert net['regions'][1]['bins'] == [3, 4, 5] and 'bin_range' not in net['regions'][1]
    assert net['loop'] == {'return_fraction': 1.0, 'time_s': 3.0}
    assert case['operator']['flow']['volume_record'] == VOLREC
    n0 = case['variants'][0]['flow']['network']
    assert n0 == dict(MSRE_NET, heads='mixed', return_fraction=1.0)
    assert case['variants'][1]['flow'] == case['operator']['flow']
    want = str((tmp_path / 'sub' / 'vol' / 'volume_record.json').resolve())
    assert case['flow_volume_records'] == {'primary': want, 'n0': want, 'fam': want}


def _x_cross(network, sha=None) -> dict:
    c = _x_dict()
    vr = dict(VOLREC, sha256=sha or VOLREC['sha256'])
    c['reporting'] = {'cross_mesh': {'id': 'cm', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['b'],
                                     'operator': {'flow': {'volume_record': vr,
                                                           'network': copy.deepcopy(network)}}}}
    return c


def test_w2_cross_mesh_flow_block_resolves_as_the_operator_one(tmp_path):
    """REV-439df79-03: the cross-mesh flow block
    (reporting.cross_mesh.operator.flow) resolves at load time as the
    operator's: an msre network relying on the defaults gets heads mixed and
    return_fraction 1, an explicit one its bin_range written as bins and
    its loop's return fraction 1, and the pin in lower case, in the loaded
    case and in resolved_config (resolved_config.json); the explicit
    network's structure is checked at load time (an overlap is refused,
    naming the block); flow_volume_records holds the cross mesh's record."""
    msre = {'kind': 'msre', 'tau_core_s': 8.4, 'tau_circuit_s': 25.2}
    case = config.load_tfm_case(write_case(tmp_path / 'm' / 'case.yaml',
                                           _x_cross(msre, sha='A' * 64)))
    want = {'volume_record': dict(VOLREC, sha256='a' * 64),
            'network': dict(msre, heads='mixed', return_fraction=1.0)}
    assert case['reporting']['cross_mesh']['operator']['flow'] == want
    assert case['resolved_config']['reporting']['cross_mesh']['operator']['flow'] == want
    assert case['flow_volume_records']['cross_mesh'] == str(
        (tmp_path / 'm' / 'vol' / 'volume_record.json').resolve())
    case = config.load_tfm_case(write_case(tmp_path / 'e' / 'case.yaml', _x_cross(EXPL)))
    for got in (case['reporting']['cross_mesh']['operator']['flow']['network'],
                case['resolved_config']['reporting']['cross_mesh']['operator']['flow']['network']):
        assert got == case['operator']['flow']['network']
        assert got['regions'][1]['bins'] == [3, 4, 5] and 'bin_range' not in got['regions'][1]
        assert got['loop'] == {'return_fraction': 1.0, 'time_s': 3.0}
    bad = copy.deepcopy(EXPL)
    bad['regions'][1]['bin_range'] = [2, 6]
    with pytest.raises(config.ConfigError, match=r"reporting\.cross_mesh\.operator\.flow: .*"
                                                 r"regions 'a' and 'b' overlap"):
        config.load_tfm_case(write_case(tmp_path / 'b' / 'case.yaml', _x_cross(bad)))


# ------------------------------------------- the reserved variant id cross_mesh (REV-6be94b0-02)

RESERVED_CM = (r"^variant id 'cross_mesh' is reserved in a flowing case with "
               r"reporting\.cross_mesh: .*choose another variant id$")
VOLREC2 = {'path': 'vol2/volume_record.json', 'sha256': 'c' * 64}


@pytest.mark.parametrize('variant', [
    {'id': 'cross_mesh', 'grouping': 'family'},
    {'id': 'cross_mesh', 'flow': {'volume_record': dict(VOLREC2), 'network': {'kind': 'stagnant'}}},
], ids=['family', 'own_flow'])
def test_w4_variant_id_cross_mesh_is_reserved_beside_a_flowing_cross_mesh(tmp_path, variant):
    """REV-6be94b0-02: in a flowing exports case with reporting.cross_mesh
    the label cross_mesh (config.TFM_CROSS_MESH_LABEL) keys the cross-mesh
    operator's flow network, so a variant may not take it: ConfigError at
    load time with its own message (not the run-time network size clash),
    whether the variant inherits the primary's flow or sets its own, and
    beside another variant."""
    assert config.TFM_CROSS_MESH_LABEL == 'cross_mesh'
    c = _x_cross({'kind': 'stagnant'})
    c['variants'] = [{'id': 'fam', 'grouping': 'family'}, copy.deepcopy(variant)]
    with pytest.raises(config.ConfigError, match=RESERVED_CM):
        config.load_tfm_case(write_case(tmp_path / 'case.yaml', c))


def test_w4_reserved_variant_id_exits_2_through_the_cli(tmp_path, capsys):
    """The reserved id through the CLI: exit 2 with the loader's message,
    nothing written."""
    c = _x_cross({'kind': 'stagnant'})
    c['variants'] = [{'id': 'cross_mesh', 'grouping': 'family'}]
    out = tmp_path / 'out'
    assert _cli(write_case(tmp_path / 'case.yaml', c), out) == 2
    err = capsys.readouterr().err
    assert "variant id 'cross_mesh' is reserved in a flowing case with reporting.cross_mesh" \
        in err
    assert not out.exists()


def test_w4_variant_id_cross_mesh_is_accepted_without_a_flowing_cross_mesh(tmp_path):
    """The reservation holds only where the label is taken: a flowing case
    without reporting.cross_mesh loads a variant cross_mesh (its own volume
    record under that label in flow_volume_records), a static case with a
    (static) cross mesh loads it (no flow records), and a flowing case with
    a flowing cross mesh loads a variant whose id merely starts with
    cross_mesh (beside the cross mesh's own record)."""
    c = _x_dict()
    c['variants'] = [{'id': 'cross_mesh', 'flow': {'volume_record': dict(VOLREC2),
                                                   'network': {'kind': 'stagnant'}}}]
    case = config.load_tfm_case(write_case(tmp_path / 'a' / 'case.yaml', c))
    assert [v['id'] for v in case['variants']] == ['cross_mesh']
    assert case['flow_volume_records'] == {
        'primary': str((tmp_path / 'a' / 'vol' / 'volume_record.json').resolve()),
        'cross_mesh': str((tmp_path / 'a' / 'vol2' / 'volume_record.json').resolve())}
    c = _x_dict(flow_on=False)
    c['reporting'] = {'cross_mesh': {'id': 'cm', 'mesh': 'C1', 'modes': ['nu'],
                                     'detectors': ['b']}}
    c['variants'] = [{'id': 'cross_mesh', 'grouping': 'family'}]
    case = config.load_tfm_case(write_case(tmp_path / 'b' / 'case.yaml', c))
    assert [v['id'] for v in case['variants']] == ['cross_mesh']
    assert case['reporting']['cross_mesh']['mesh'] == 'C1'
    assert 'flow_volume_records' not in case and 'flow' not in case['operator']
    c = _x_cross({'kind': 'stagnant'})
    c['variants'] = [{'id': 'cross_mesh_b', 'grouping': 'family'}]
    case = config.load_tfm_case(write_case(tmp_path / 'c' / 'case.yaml', c))
    want = str((tmp_path / 'c' / 'vol' / 'volume_record.json').resolve())
    assert case['flow_volume_records'] == {'primary': want, 'cross_mesh_b': want,
                                           'cross_mesh': want}


def test_w2_physics_hash_holds_the_volume_record_by_sha256_only(tmp_path):
    """physics_sha256 of a flowing exports case holds the volume record by
    its sha256 (paths are not physics): moving the record changes
    case_sha256, not physics_sha256; another sha256, another network or
    another split changes physics_sha256; the bins and bin_range spellings
    of one network hash alike."""
    def load(c, name):
        return config.load_tfm_case(write_case(tmp_path / name / 'case.yaml', c))
    a = load(_x_dict(), 'a')
    c = _x_dict()
    c['operator']['flow']['volume_record']['path'] = '../elsewhere/volume_record.json'
    b = load(c, 'b')
    assert a['physics_sha256'] == b['physics_sha256'] and a['sha256'] != b['sha256']
    c = _x_dict()
    c['operator']['flow']['network']['regions'][1] = {'id': 'b', 'kind': 'mixed',
                                                      'bins': [3, 4, 5], 'residence_s': 2.0}
    assert load(c, 'c')['physics_sha256'] == a['physics_sha256']
    for name, fn in (('d', lambda c: c['operator']['flow']['volume_record'].update(
                          sha256='b' * 64)),
                     ('e', lambda c: c['operator']['flow']['network']['loop'].update(
                          time_s=3.5)),
                     ('f', lambda c: [c['operator']['flow']['network']['connections'][i].update(
                          fraction=f) for i, f in ((1, 0.5), (2, 0.5))])):
        c = _x_dict()
        fn(c)
        assert load(c, name)['physics_sha256'] != a['physics_sha256'], name


def test_w5_cases_without_flow_resolve_as_before():
    """A case without operator.flow resolves with no flow key anywhere (no
    operator['flow'] = None, no flow_volume_records): V5's loader digests
    are the pinned values (tests/test_tfm_c_p8.py, the 1437e08 loader)."""
    c = config.load_tfm_case(CASE_V5)
    assert (c['sha256'], c['physics_sha256']) == V5_DIGESTS
    assert 'flow' not in c['operator'] and 'flow_volume_records' not in c
    assert all('flow' not in v for v in c['variants'])


# ================================================================ W4: run-time refusals

def _stag(vr) -> dict:
    return {'volume_record': vrec(vr), 'network': {'kind': 'stagnant'}}


def _run_refused(tmp, case, match):
    """run_tfm.run raises ConfigError (not another error type) with the
    message; returns the message."""
    p = write_case(Path(tmp) / 'case.yaml', case)
    with pytest.raises(config.ConfigError, match=match) as ei:
        run_tfm.run(p)
    return str(ei.value)


def test_w4_run_time_guard_refuses_a_cross_mesh_variant_past_the_loader(tmp_path, xp,
                                                                        monkeypatch):
    """REV-6be94b0-02 behind the loader: a loaded flowing case with a
    flowing cross mesh into which a variant cross_mesh is put after the
    loader's refusal (config.load_tfm_case wrapped) is refused by run_tfm
    with a RuntimeError naming the collision (CLI exit 2), not with the
    network size clash of the variant taking the cross mesh's network."""
    cm = {'id': 'cm', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['b'],
          'operator': {'flow': {'volume_record': vrec(xp['vr']),
                                'network': net_c1(xp['meshes']['C1'])}}}
    case = xcase(xp, name='p6_guard', flow_spec=_stag(xp['vr']),
                 variants=[{'id': 'fam', 'grouping': 'family'}], identity=False,
                 reporting={'cross_mesh': cm})
    p = write_case(tmp_path / 'case.yaml', case)
    real = config.load_tfm_case
    assert [v['id'] for v in real(p)['variants']] == ['fam']       # it loads as written

    def load(path):
        c = real(path)
        v = copy.deepcopy(c['variants'][0])
        v['id'] = config.TFM_CROSS_MESH_LABEL
        c['variants'].append(v)
        return c
    monkeypatch.setattr(config, 'load_tfm_case', load)
    with pytest.raises(RuntimeError, match=r"^variant id 'cross_mesh' collides with the "
                                           r"cross-mesh operator's flow-network label$"):
        run_tfm.run(p)


def test_w4_flow_on_a_solid_fuel_export_is_refused(tmp_path, xp):
    """A TFM-B P3 (TRIGA, solid fuel) export with operator.flow: ConfigError
    naming the fuel-salt requirement (the export carries no volume record
    either: the producer refusal comes first)."""
    e = TB.make(tmp_path, 'p3', seed=1, build=TB.BUILD_2)
    c = xcase(xp, flow_spec=_stag(xp['vr']), variants=[], identity=False)
    c['source'] = {'kind': 'exports', 'mesh': 'A',
                   'replicas': [{'id': 'r1', 'path': str(e.root), 'sha256': sha256(e.npz)}]}
    c['modes'] = [m for m in c['modes'] if 'region' not in m]
    c['detectors'] = [d for d in c['detectors'] if 'region' not in d]
    c.pop('regions')
    msg = _run_refused(tmp_path, c, 'fuel-salt')
    assert 'solid fuel' in msg


def _with_region(xp, region) -> dict:
    net = net_a(xp['meshes']['C2'])
    net['regions'].append(region)
    return {'volume_record': vrec(xp['vr']), 'network': net}


def test_w4_region_bins_without_salt_are_refused(tmp_path, xp):
    """A region bin without salt is refused (ConfigError, before the network
    is built), both a bin with V_salt_eq = 0 and the can bin at 0.5e-9 x
    its volume (salt below the fueled threshold)."""
    M = xp['meshes']['C2']
    for name, d in (('dry', M.flat(2, 1, 0)), ('sub_threshold', M.flat(2, 0, 0))):
        vb, _, vse = xp['vr']['vols']['C2']
        assert (vse[d] == 0) if name == 'dry' else (0 < vse[d] <= FUELED_TAU * vb[d])
        c = xcase(xp, flow_spec=_with_region(xp, {'id': 'can', 'kind': 'stagnant',
                                                  'bins': [d]}), variants=[], identity=False)
        msg = _run_refused(tmp_path / name, c, r'bins without salt \[' + str(d) + r'\]')
        assert 'V_salt_eq <= 1e-9' in msg


def test_w4_region_bin_outside_the_mesh_is_refused(tmp_path, xp):
    c = xcase(xp, flow_spec=_with_region(xp, {'id': 'far', 'kind': 'stagnant', 'bins': [24]}),
              variants=[], identity=False)
    _run_refused(tmp_path, c, 'outside the 24-bin mesh C2')


def test_w4_volume_record_pin_and_npz_pin(tmp_path, xp):
    """The case's volume-record pin must be the file's sha256, and the
    volumes.npz sha256 the one the record lists (the exports re-pinned to
    that record, so only the npz item differs)."""
    c = xcase(xp, flow_spec={'volume_record': dict(vrec(xp['vr']), sha256='c' * 64),
                             'network': {'kind': 'stagnant'}}, variants=[], identity=False)
    _run_refused(tmp_path / 'pin', c, 'differs from the pin')
    vr = write_volume_record(tmp_path / 'vol', xp['exps'][0], recorded_npz_sha='d' * 64)
    exps = fresh_exports(tmp_path / 'x', xp, vr)
    c = xcase(xp, flow_spec=_stag(vr), variants=[], identity=False, exps=exps)
    _run_refused(tmp_path / 'npz', c, f'volumes.npz sha256 {vr["npz_sha256"]} differs from '
                                      f'the recorded {"d" * 64}')


@pytest.mark.parametrize('kw', [{'sha': 'e' * 64}, {'npz_sha': 'f' * 64}, {'drop': True}],
                         ids=['json_sha', 'npz_sha', 'missing'])
def test_w4_exports_must_record_the_case_volume_record(tmp_path, xp, kw):
    """Every replica export must record the case's volume record (json and
    npz sha256): another json sha256, another npz sha256 or no record in
    one replica's manifest is refused (mismatched volume pin)."""
    exps = fresh_exports(tmp_path / 'x', xp)
    pin_volume_record(exps[1], xp['vr'], **kw)
    c = xcase(xp, flow_spec=_stag(xp['vr']), variants=[], identity=False, exps=exps)
    _run_refused(tmp_path, c, 'mismatched volume pin')


@pytest.mark.parametrize('edit, match', [
    (lambda r: r.update(kind='msre volume'), "kind 'msre volume'"),
    (lambda r: r.update(phase='TFM-MSRE P2'), "phase 'TFM-MSRE P2'"),
    (lambda r: r.update(**{'pass': False}), 'did not pass'),
], ids=['kind', 'phase', 'pass'])
def test_w4_volume_record_kind_phase_and_pass(tmp_path, xp, edit, match):
    vr = write_volume_record(tmp_path / 'vol', xp['exps'][0], json_edit=edit)
    exps = fresh_exports(tmp_path / 'x', xp, vr)
    c = xcase(xp, flow_spec=_stag(vr), variants=[], identity=False, exps=exps)
    _run_refused(tmp_path, c, match)


def _next_up(x):
    return float(np.nextafter(x, np.inf))


@pytest.mark.parametrize('edit, match', [
    (lambda z: z.__setitem__('C2_r_edges', np.array([0.0, _next_up(1.0), 2.0, 2.5, 3.0])),
     'mesh C2 edges differ'),
    (lambda z: z.__setitem__('C2_z_edges', np.array([-1.0, 0.0, 1.0, _next_up(2.0)])),
     'mesh C2 edges differ'),
    (lambda z: z.pop('C2_V_salt_eq'), r"no \['C2_V_salt_eq'\]"),
], ids=['r_edge_one_ulp', 'z_edge_one_ulp', 'no_V_salt_eq'])
def test_w4_volume_record_must_be_the_export_mesh(tmp_path, xp, edit, match):
    """The record's mesh edges must equal the export's exactly (one ulp off
    is refused) and it must hold V_salt_eq."""
    vr = write_volume_record(tmp_path / 'vol', xp['exps'][0], npz_edit=edit)
    exps = fresh_exports(tmp_path / 'x', xp, vr)
    c = xcase(xp, flow_spec=_stag(vr), variants=[], identity=False, exps=exps)
    _run_refused(tmp_path, c, match)


def test_w4_msre_network_needs_the_card_layout(tmp_path, xp):
    """The msre network on a mesh keyed C2 whose bin classes are not the
    card's C2 layout (the synthetic 4 x 2 x 3 mesh) is refused."""
    c = xcase(xp, flow_spec={'volume_record': vrec(xp['vr']), 'network': dict(MSRE_NET)},
              variants=[], identity=False)
    _run_refused(tmp_path, c, 'bin classes differ from the msre network layout')


def test_w4_run_time_refusal_exits_2(tmp_path, xp, capsys):
    """Through the CLI a run-time refusal exits 2 with its message and
    publishes no manifest."""
    c = xcase(xp, flow_spec=_with_region(xp, {'id': 'far', 'kind': 'stagnant', 'bins': [24]}),
              variants=[], identity=False)
    out = tmp_path / 'out'
    assert _cli(write_case(tmp_path / 'case.yaml', c), out) == 2
    assert 'outside the 24-bin mesh' in capsys.readouterr().err
    assert not (out / 'manifest.json').exists()


# ================================================================ msre network on the card's C2

def _d2_classes(mesh) -> dict:
    """def. D2 bin classes on mesh C2 or C1 (flat d = ir + nr*iz)."""
    nr, nz, nc, nl, nu = D2[mesh]
    core = range(nl, nz - nu)
    return {'lower_head': [ir + nr * iz for iz in range(nl) for ir in range(nr)],
            'upper_head': [ir + nr * iz for iz in range(nz - nu, nz) for ir in range(nr)],
            'core_rings': sorted(ir + nr * iz for iz in core for ir in range(nc)),
            'can': [nc + nr * iz for iz in core],
            'downcomer': [nr - 1 + nr * iz for iz in core]}


def _d2_volumes(mesh, seed=7) -> tuple:
    """(edges r, z, V_bin, V_11, V_salt_eq) of an own synthetic volume set
    on the card's mesh: core rings 60-90 % salt, the can none in the core
    layers, the downcomer 95 %, the heads 70 % except the outer two rings of
    the lowest and topmost layers (dry); basket salt (V_salt_eq - V_11) of
    5 % in the lowest core layer of rings 0-3."""
    r = np.array(C2_R if mesh == 'C2' else C1_R)
    zz = np.array(C2_Z if mesh == 'C2' else C1_Z)
    nr, nz, nc, nl, nu = D2[mesh]
    rng = np.random.default_rng(seed)
    vb = np.array([np.pi * (r[ir + 1] ** 2 - r[ir] ** 2) * (zz[iz + 1] - zz[iz])
                   for iz in range(nz) for ir in range(nr)])
    frac = np.zeros(nr * nz)
    for iz in range(nz):
        for ir in range(nr):
            d = ir + nr * iz
            if nl <= iz < nz - nu:
                frac[d] = 0.95 if ir == nr - 1 else (0.0 if ir == nc else 0.6 + 0.3 * rng.random())
            else:
                frac[d] = 0.0 if (iz in (0, nz - 1) and ir >= nr - 2) else 0.7
    v11 = frac * vb
    vse = v11.copy()
    for ir in range(min(4, nc)):
        vse[ir + nr * nl] *= 1.05
    return r, zz, vb, v11, vse


def _d2_record(tmp: Path, mesh, vb, v11, vse, r, zz, classes=None):
    d = Path(tmp)
    d.mkdir(parents=True, exist_ok=True)
    nr, nz = D2[mesh][:2]
    np.savez(d / 'volumes.npz', **{f'{mesh}_r_edges': r, f'{mesh}_z_edges': zz,
                                   f'{mesh}_phi_edges': np.array([0.0, 2 * np.pi]),
                                   f'{mesh}_bin_volume': vb, f'{mesh}_V11': v11,
                                   f'{mesh}_V_salt_eq': vse})
    rec = {'kind': 'msre volume record', 'phase': 'TFM-MSRE P1', 'pass': True,
           'volumes_npz': {'name': 'volumes.npz', 'sha256': sha256(d / 'volumes.npz')},
           'fueled_bins': {mesh: np.flatnonzero(v11 > FUELED_TAU * vb).tolist()},
           'meshes': {mesh: {'nr': nr, 'nz': nz, 'bin_classes': classes or _d2_classes(mesh)}}}
    (d / 'volume_record.json').write_text(json.dumps(rec))
    return run_tfm._load_volume_record(d / 'volume_record.json',
                                       sha256(d / 'volume_record.json'))


def _stand_in(mesh, r, zz):
    """A dataset stand-in with the mesh layout run_tfm's network builder
    reads (kind, edges, bin count) and no fueled_bins array."""
    lay = layout.CylindricalMesh(key=mesh, r_edges=tuple(r), phi_edges=(0.0, 2 * np.pi),
                                 z_edges=tuple(zz), origin=(0.0, 0.0, 0.0))
    return SimpleNamespace(meshes={mesh: lay}, has=lambda key, m: False,
                           load=lambda key, m: None)


def _own_d6(vol, mesh, tau_core, tau_circuit=25.2):
    """Own def. D6 quantities from the network volumes (V on fueled bins)."""
    nr, nz, nc, nl, nu = D2[mesh]
    core = range(nl, nz - nu)
    rings = [[i + nr * iz for iz in core] for i in range(nc)]
    v_ring = np.array([sum(vol[b] for b in ring) for ring in rings])
    v_core = float(v_ring.sum())
    q = v_core / tau_core
    dc = [nr - 1 + nr * iz for iz in core]
    lh = [d for d in range(nl * nr) if vol[d] > 0]
    uh = [d for d in range((nz - nu) * nr, nz * nr) if vol[d] > 0]
    t_dc, t_lh, t_uh = (sum(vol[b] for b in x) / q for x in (dc, lh, uh))
    return {'Q': q, 'v_core': v_core, 'tau_dc': t_dc, 'tau_lh': t_lh, 'tau_uh': t_uh,
            'tau_loop': tau_circuit - (t_dc + t_lh + tau_core + t_uh), 'lower': lh, 'upper': uh,
            'ring_fraction': v_ring / v_core}


@pytest.fixture(scope='module')
def d2c2(tmp_path_factory):
    r, zz, vb, v11, vse = _d2_volumes('C2')
    vr = _d2_record(tmp_path_factory.mktemp('d2c2'), 'C2', vb, v11, vse, r, zz)
    return {'vr': vr, 'ds': _stand_in('C2', r, zz), 'vb': vb, 'v11': v11, 'vse': vse}


@pytest.mark.parametrize('heads, kind', [('mixed', 'mixed'), ('plug_compartment',
                                                              'plug_compartment')])
def test_msre_network_d6_on_the_card_c2_layout(d2c2, heads, kind):
    """def. D6 on the card's C2 (own volume set): Q = V_core/8.4 s, the
    downcomer V_dc/Q, the heads V_head/Q as one compartment each of the
    requested kind (N0 mixed, N1 plug_compartment) over the head bins with
    salt, the ring split V_ring/V_core, the loop 25.2 s minus the in-model
    times, every ring 8.4 s; all from V_salt_eq on the fueled bins (V_11
    gives another Q)."""
    spec = {'network': {'kind': 'msre', 'tau_core_s': 8.4, 'tau_circuit_s': 25.2,
                        'heads': heads, 'return_fraction': 1.0}}
    net, info = run_tfm._flow_network(spec, d2c2['vr'], d2c2['ds'], 'C2', 'primary')
    vol = np.where(d2c2['vse'] > FUELED_TAU * d2c2['vb'], d2c2['vse'], 0.0)
    own = _own_d6(vol, 'C2', 8.4)
    meta = info['network']['meta']
    assert meta['flow_rate_cm3_s'] == pytest.approx(own['Q'], rel=1e-14)
    for key, mk in (('tau_dc', 'tau_downcomer_s'), ('tau_lh', 'tau_lower_head_s'),
                    ('tau_uh', 'tau_upper_head_s'), ('tau_loop', 'tau_loop_s')):
        assert meta[mk] == pytest.approx(own[key], rel=1e-13), key
    regs = {g['id']: g for g in info['network']['regions']}
    assert regs['lower_head']['kind'] == kind and regs['upper_head']['kind'] == kind
    assert sorted(regs['lower_head']['bins']) == own['lower']
    assert sorted(regs['upper_head']['bins']) == own['upper']
    times = info['network']['times_s']
    for i in range(10):
        assert times[f'ring_{i}'] == pytest.approx(8.4, rel=1e-14)
    split = {c['to']: c['fraction'] for c in info['network']['connections']
             if c['from'] == 'lower_head'}
    assert np.allclose([split[f'ring_{i}'] for i in range(10)], own['ring_fraction'],
                       rtol=1e-14, atol=0)
    v11 = np.where(d2c2['v11'] > FUELED_TAU * d2c2['vb'], d2c2['v11'], 0.0)
    assert abs(_own_d6(v11, 'C2', 8.4)['Q'] / own['Q'] - 1) > 1e-4
    assert info['volumes']['n_fueled'] == int((vol > 0).sum())


def test_msre_network_flow_rate_spelling_is_tau_core_v_core_over_q(d2c2):
    """flow_rate_cm3_s Q gives tau_core = V_core/Q (V_core of the network
    volumes) and the same network as tau_core_s = V_core/Q (region times
    within 1e-14); recorded as tau_core_from_flow_rate_s."""
    vol = np.where(d2c2['vse'] > FUELED_TAU * d2c2['vb'], d2c2['vse'], 0.0)
    v_core = _own_d6(vol, 'C2', 8.4)['v_core']
    q = v_core / 7.7
    base = {'kind': 'msre', 'tau_circuit_s': 25.2, 'heads': 'mixed', 'return_fraction': 1.0}
    net_q, info_q = run_tfm._flow_network({'network': dict(base, flow_rate_cm3_s=q)},
                                          d2c2['vr'], d2c2['ds'], 'C2', 'primary')
    assert info_q['tau_core_from_flow_rate_s'] == pytest.approx(v_core / q, rel=1e-14)
    net_t, info_t = run_tfm._flow_network({'network': dict(base, tau_core_s=v_core / q)},
                                          d2c2['vr'], d2c2['ds'], 'C2', 'primary')
    assert info_q['network']['meta']['flow_rate_cm3_s'] == pytest.approx(q, rel=1e-14)
    tq, tt = info_q['network']['times_s'], info_t['network']['times_s']
    assert set(tq) == set(tt) and all(tq[k] == pytest.approx(tt[k], rel=1e-14) for k in tq)


def test_fueled_threshold_is_strict_at_1e_9_v_bin(tmp_path, d2c2):
    """A bin is fueled when V_salt_eq > 1e-9 V_bin: exactly 1e-9 V_bin is
    not fueled (volume 0 in the network), the next double is; bins with
    1e-9 < V/V_bin <= 1e-6 are listed near the threshold (5e-7 listed,
    1e-4 fueled and not listed)."""
    vb, v11, vse = d2c2['vb'].copy(), d2c2['v11'].copy(), d2c2['vse'].copy()
    nr = 12
    at, up = 10 + nr * 0, 11 + nr * 27                     # dry head bins of the own set
    near, mid = 11 + nr * 0, 10 + nr * 27
    assert vse[at] == vse[up] == vse[near] == vse[mid] == 0.0
    vse[at] = FUELED_TAU * vb[at]
    vse[up] = _next_up(FUELED_TAU * vb[up])
    vse[near] = 5e-7 * vb[near]
    vse[mid] = 1e-4 * vb[mid]
    vr = _d2_record(tmp_path, 'C2', vb, v11, vse, np.array(C2_R), np.array(C2_Z))
    vol, fu, info = run_tfm._flow_volumes(vr, d2c2['ds'], 'C2')
    assert not fu[at] and vol[at] == 0.0
    assert fu[up] and vol[up] == vse[up]
    assert fu[near] and fu[mid] and vol[mid] == vse[mid]
    assert info['near_threshold_bins'] == sorted([up, near])
    assert info['near_threshold_max'] == NEAR_MAX
    assert info['n_fueled'] == int((vse > FUELED_TAU * vb).sum())
    assert info['fueled_equals_volume_record_fueled_bins_V11'] is False


def test_msre_layout_check_against_the_record_bin_classes(tmp_path, d2c2):
    """The msre network is refused when the record's bin classes of C2 are
    not the card's (one downcomer bin moved to the can)."""
    cl = _d2_classes('C2')
    cl['can'] = sorted(cl['can'] + [cl['downcomer'][0]])
    cl['downcomer'] = cl['downcomer'][1:]
    vr = _d2_record(tmp_path, 'C2', d2c2['vb'], d2c2['v11'], d2c2['vse'], np.array(C2_R),
                    np.array(C2_Z), classes=cl)
    with pytest.raises(config.ConfigError, match='bin classes differ'):
        run_tfm._flow_network({'network': dict(MSRE_NET, heads='mixed', return_fraction=1.0)},
                              vr, d2c2['ds'], 'C2', 'primary')


# ================================================================ real data (P1 volume record)

@functools.lru_cache(maxsize=None)
def _p1_volumes():
    """The P1 volume record directory of record in 00runs of this checkout
    or of the main worktree of a linked one (git rev-parse --git-common-dir,
    without any GIT_* variable), or None."""
    cands = [ROOT / '00runs']
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent
                         / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / P1_REL / 'volume_record.json') and \
                readable_file(c / P1_REL / 'volumes.npz'):
            return c / P1_REL
    return None


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_real_n0_and_n1_from_the_p1_volume_record(mesh):
    """N0 and N1 from the P1 volume record of record on its own mesh edges
    (stand-in dataset): the fueled set (V_salt_eq > 1e-9 V_bin) equals the
    record's V_11 fueled list, the record's bin classes are the card's D2
    layout, and Q, tau_dc, the heads and the loop are the own D6 sums from
    the record's V_salt_eq (Q20: the basket salt counts)."""
    vdir = _p1_volumes()
    if vdir is None:
        pytest.skip('the P1 volume record of record (00runs/tfm_msre/2026-10-14/p1-r2) is '
                    'absent or unreadable (CI)')
    rec_path = vdir / 'volume_record.json'
    vr = run_tfm._load_volume_record(rec_path, sha256(rec_path))
    a = vr['arrays']
    vb, vse = a[f'{mesh}_bin_volume'], a[f'{mesh}_V_salt_eq']
    ds = _stand_in(mesh, a[f'{mesh}_r_edges'], a[f'{mesh}_z_edges'])
    fu = vse > FUELED_TAU * vb
    assert np.flatnonzero(fu).tolist() == sorted(vr['record']['fueled_bins'][mesh])
    vol = np.where(fu, vse, 0.0)
    own = _own_d6(vol, mesh, 8.4)
    for heads in ('mixed', 'plug_compartment'):
        spec = {'network': dict(MSRE_NET, heads=heads, return_fraction=1.0)}
        net, info = run_tfm._flow_network(spec, vr, ds, mesh, 'primary')
        meta = info['network']['meta']
        assert meta['flow_rate_cm3_s'] == pytest.approx(own['Q'], rel=1e-13)
        assert meta['tau_downcomer_s'] == pytest.approx(own['tau_dc'], rel=1e-13)
        assert meta['tau_loop_s'] == pytest.approx(own['tau_loop'], rel=1e-12)
        assert meta['tau_loop_s'] > 0
        assert info['volumes']['n_fueled'] == int(fu.sum())
        assert info['volumes']['fueled_equals_volume_record_fueled_bins_V11'] is True
        v11 = a[f'{mesh}_V11']
        assert info['volumes']['basket_salt_share'] == pytest.approx(
            float((vse[fu].sum() - v11[fu].sum()) / vse[fu].sum()), rel=1e-12)
        c = net.conservation(0.0124)
        assert c['max_abs_defect'] <= 1e-13


# ================================================================ W5: the P6 base commit

def _base_src(dest: Path):
    """BASE_COMMIT's src/ exported into dest, or None when git or the commit
    is unavailable."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=_clean_env())
        if p.returncode != 0:
            return None
        tar = dest / 'base.tar'
        with open(tar, 'wb') as fh:
            p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE_COMMIT, 'src'],
                               stdout=fh, timeout=120, env=_clean_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as t:
        t.extractall(dest / 'base', filter='data')
    return dest / 'base' / 'src'


def _run_in(src: Path, case: Path, out: Path, refine: bool = True):
    """run_tfm by the package at src in a child; refine=False: this tree
    with the P8a Perron refinement switched off (p8a_refine)."""
    return subprocess.run(run_tfm_argv(refine) + [str(case), '--output-dir', str(out)],
                          cwd=str(out.parent),
                          env=_clean_env(PYTHONPATH=str(src)), capture_output=True, text=True,
                          timeout=900)


def test_w5_static_exports_case_and_v5_bitwise_against_the_base(tmp_path, xp):
    """W5: the static synthetic exports case (identity gates, statistics and
    PK reporting, five variants) and V5 run with P6's src and with the base
    commit's (f6d041d) give npz arrays equal bit for bit except
    source_sha256, and the same gate records. Since TASK-20261012-04 P4 the
    static case's applicability is the producer's (card D9): the base wrote
    the solid-fuel label, this tree the static MSR label; V5 keeps its own.

    Retargeted at TASK-20261012-04 P8a (Q40): 'tip' is this tree with P8a's
    Perron refinement switched off (p8a_refine), held to the claim above
    bit for bit; this tree as shipped ('refined') is held to the card's U2
    bounds against it (K-relative <= 5e-12, backward errors <= 1e-12, k
    and the parameters within 1e-12, non-float arrays bitwise), with the
    same gate verdicts and hashes."""
    base = _base_src(tmp_path)
    if base is None:
        pytest.skip(f'{BASE_COMMIT} is not in this checkout (e.g. a depth-1 clone)')
    case = write_case(tmp_path / 'static' / 'case.yaml',
                      xcase(xp, name='p6_static', reporting=copy.deepcopy(REPORTING)))
    for name, path in (('static', case), ('v5', CASE_V5)):
        res = {}
        for tree, src, refine in (('tip', PKG.parent, False), ('base', base, True),
                                  ('refined', PKG.parent, True)):
            out = tmp_path / f'{name}_{tree}'
            p = _run_in(src, path, out, refine)
            assert p.returncode == 0, (name, tree, p.stderr[-2000:])
            res[tree] = (load_npz(out / 'tfm_kernel.npz'), manifest(out))
        (zt, mt), (zb, mb) = res['tip'], res['base']
        zr, mr = res['refined']
        u2_arrays(zr, zt, n_omega=zt['omega'].size)
        assert gate_verdicts(mr) == gate_verdicts(mt) and \
            (mr['case_sha256'], mr['physics_sha256']) == (mt['case_sha256'], mt['physics_sha256'])
        assert set(zt) == set(zb), name
        relabeled = {'applicability'} if name == 'static' else set()
        for k in zt:
            if k != 'source_sha256' and k not in relabeled:
                assert np.array_equal(zt[k], zb[k]), (name, k)
        if name == 'static':
            assert str(zb['applicability']) == mb['applicability'] == \
                'solid_fuel_workflow_verification'
            assert str(zt['applicability']) == mt['applicability'] == MSR_STATIC_LABEL
        else:
            assert str(zt['applicability']) == str(zb['applicability']) == MF_LABEL
        assert mt['verification']['gates'] == mb['verification']['gates'], name
        assert mt['case_sha256'] == mb['case_sha256'] and \
            mt['physics_sha256'] == mb['physics_sha256']
