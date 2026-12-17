"""Helpers for the tests retargeted at TASK-20261012-04 P8a (Q40).

P8a (``49ce91c``) refines the TFM operator's Perron vector by one bordered
Newton step (``operator.perron(refine=1)`` at the two ``TFMOperator``
calls). Every array that depends on x0, k or a solve therefore moves at the
roundoff level (planner FB7: K by <= 3.4e-15 on V5, V9 and TRIGA A), and the
tests that pinned a TFM workflow bit for bit to an older commit no longer
hold by design. Each keeps its intent in two parts:

1. **The test's own claim, bit for bit.** This tree run with the refinement
   switched off (``UNREFINED_SHIM``: ``operator.perron`` called as before
   P8a, ``refine`` dropped) equals the older commit exactly as the test
   stated before P8a. The switch touches nothing but ``perron``'s
   ``refine`` keyword (with ``refine=0`` P8a's ``perron`` is the base one,
   ``tests/test_tfm_msre_p8a.py``), so the old claim is checked unchanged.
2. **P8a's own effect, within the card's U2 bounds** (P8a revision,
   criteria U2 (b), (c), (d), (g)): this tree as shipped against the
   unrefined run (equal to the older commit by part 1): non-float arrays
   bit for bit; every K array within K-relative 5e-12 (per detector and
   mode, maximized over the omega axis where the array has one); every
   ``backward_error*`` array <= 1e-12; k, the PK and operator parameters
   and the residues within 1e-12 relative per array; ``drho_circ`` within
   1e-9 pcm; other floats (the derived statistics ``stats_*`` and
   ``systematic_*``, which move by more where they are small differences,
   planner FB7, and error measures such as ``rel_err_fv``) reported only
   (U2 (e)); gate verdicts equal. A float array that no name rule classes
   and that ``REPORT_NAMES`` does not list raises (TASK-20261114-01 H3).

``UNREFINED_SHIM`` is plain Python source run before the workflow in a
child interpreter (``python -c``), so the child imports the tree's own
package exactly as ``-m msrnoise.workflows.run_tfm`` does.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np

UNREFINED_SHIM = (
    'import msrnoise.tfm.operator as _p8a_op\n'
    '_p8a_real = _p8a_op.perron\n'
    'def _p8a_unrefined(k0, v0=None, *, refine=0):\n'
    '    return _p8a_real(k0, v0)\n'
    '_p8a_op.perron = _p8a_unrefined\n')

RUN_TFM_UNREFINED = UNREFINED_SHIM + (
    'import runpy, sys\n'
    'sys.argv = ["run_tfm"] + sys.argv[1:]\n'
    'runpy.run_module("msrnoise.workflows.run_tfm", run_name="__main__", alter_sys=True)\n')

REFINE_KEYS = frozenset({'steps', 'form', 'dx0_max_rel', 'dk_rel',
                         'null_residual_componentwise_before',
                         'null_residual_componentwise_after',
                         'left_null_residual_componentwise_before',
                         'left_null_residual_componentwise_after'})

K_REL_MAX = 5e-12           # U2 (b)
BE_MAX = 1e-12              # U2 (c)
PARAM_REL_MAX = 1e-12       # U2 (g)
DRHO_ABS_MAX_PCM = 1e-9     # U2 (g)

_DERIVED = ('stats_', 'systematic_')     # replica statistics and spreads (U2 (e))
_K_NAME = re.compile(r'(^|[_:])K($|[_:])')
_PARAM = re.compile(r'(^|_)(k|k_static|k_flow)$|^flow_k_|residue|param|beta_op')
#: Float arrays that no name rule above classes, reported only (U2 (e)):
#: the base names that the run_tfm npz of the U2 callers hold (V5, V9, and
#: the TRIGA and MSRE runs under 00runs/tfm_c and 00runs/tfm_msre, scanned
#: 2026-11-14), each also with a ``_variant_<id>`` suffix. Any other float
#: array raises in ``_kind`` (TASK-20261114-01 H3 item 10, REV-1fe9767-03:
#: it was classed 'report' silently): give it a class with ``kind=`` or add
#: it here.
REPORT_NAMES = frozenset({
    'claim_gain_spread',
    'claim_phase_spread',
    'delayed_columns_born_histories',
    'delayed_columns_dropped_replaced_production_share',
    'delayed_columns_new_state_birth_share',
    'delayed_columns_replaced_eigen_production_share',
    'delayed_columns_replaced_state_birth_share',
    'flow_conservation_max_abs_defect',
    'flow_min_E0',
    'flow_no_column_share',
    'flow_out_of_model_share',
    'kf_error',
    'kf_mu',
    'kf_N',
    'kf_omega_T',
    'kf_rule',
    'kf_rule_ratio',
    'omega',
    'rel_err_fv',
    'spatial_cov_mean',
    'spatial_gain_sd',
    'spatial_mean',
    'spatial_phase_sd_rad',
    'spatial_sd',
    'spatial_se',
    'static_births_per_bin',
    'static_births_per_group_and_bin',
    'static_delayed_born_births_per_bin',
    'static_fission_source',
    'static_precursors_per_bin',
    'static_production_per_bin',
    'sum_M',
    'wp5_gain_spread',
    'wp5_l_eff_s',
    'wp5_phase_spread',
})


def run_tfm_argv(refine: bool = True) -> list:
    """argv of a child run_tfm: as shipped, or with the refinement off."""
    if refine:
        return [sys.executable, '-m', 'msrnoise.workflows.run_tfm']
    return [sys.executable, '-c', RUN_TFM_UNREFINED]


def _omega_axis(a: np.ndarray, n_omega):
    if n_omega is None:
        return None
    for ax, n in enumerate(a.shape):
        if n == n_omega:
            return ax
    return None


def k_relative(new, ref, n_omega=None) -> float:
    """max |new - ref| / max |ref| along the omega axis (per every other
    index: replica, detector, mode), maximized; over the whole array when
    there is no omega axis. 0/0 counts as 0."""
    new, ref = np.asarray(new), np.asarray(ref)
    fin = np.isfinite(ref)
    d = np.where(fin, np.abs(new - ref), 0.0)
    r = np.where(fin, np.abs(ref), 0.0)
    ax = _omega_axis(ref, n_omega)
    if ax is None or ref.ndim == 1:
        num, den = d.max(initial=0.0), r.max(initial=0.0)
        return float(num / den) if den > 0 else float(num)
    num, den = d.max(axis=ax), r.max(axis=ax)
    q = np.where(den > 0, num / np.where(den > 0, den, 1.0), num)
    return float(q.max(initial=0.0))


def _json_like(a, b, path=()):
    """Two parsed JSON values with P8a's refine records stripped: the same
    structure, strings and booleans (verdicts); numbers, and numpy array
    reprs (``json.dumps(default=repr)``), may move (they are the values U2
    bounds on the arrays, reported here)."""
    if isinstance(b, dict):
        assert isinstance(a, dict) and set(a) == set(b), (path, sorted(set(a) ^ set(b)))
        for k in b:
            _json_like(a[k], b[k], path + (k,))
    elif isinstance(b, list):
        assert isinstance(a, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _json_like(x, y, path + (i,))
    elif isinstance(b, str) and isinstance(a, str) and b.startswith('array(') \
            and a.startswith('array('):
        pass                       # a numpy array's repr (json default=repr): numbers
    elif isinstance(b, bool) or b is None or isinstance(b, str):
        assert a == b, (path, a, b)
    else:
        assert isinstance(a, (int, float)) and not isinstance(a, bool), (path, a, b)


def _kind(key):
    if key.startswith(_DERIVED):
        return 'report'
    if _K_NAME.search(key):
        return 'K'
    if 'backward_error' in key:
        return 'be'
    if 'drho' in key:
        return 'drho'
    if _PARAM.search(key):
        return 'param'
    if key.split('_variant_', 1)[0] in REPORT_NAMES:
        return 'report'
    raise ValueError(f'p8a_refine._kind: the float array {key!r} has no class; name it with '
                     "kind= ('K', 'be', 'param', 'drho', 'report') or add its base name to "
                     'REPORT_NAMES')


def u2_arrays(z_new: dict, z_ref: dict, *, n_omega=None, ignore=('source_sha256',),
              kind=None) -> dict:
    """U2 (b), (c), (g) on two npz dicts with the same keys; returns
    {key: measure} of every array that differs (reported). ``kind(key)``
    may name an array's class ('K', 'be', 'param', 'drho', 'report') where
    the name rules do not; a string array holding JSON is compared by
    structure, strings and booleans (its numbers reported)."""
    assert set(z_new) == set(z_ref), sorted(set(z_new) ^ set(z_ref))
    moved = {}
    for key in sorted(z_ref):
        if key in ignore:
            continue
        a, b = np.asarray(z_new[key]), np.asarray(z_ref[key])
        assert a.dtype.kind == b.dtype.kind and a.shape == b.shape, key
        if a.dtype == b.dtype and a.tobytes() == b.tobytes():
            continue
        if b.dtype.kind == 'U' and b.ndim == 0:
            _json_like(strip_refine(json.loads(str(a))), strip_refine(json.loads(str(b))),
                       (key,))
            moved[key] = 'json'
            continue
        assert a.dtype == b.dtype and a.dtype.kind in 'fc', (key, 'a non-float array moved')
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), key
        fin = np.isfinite(b)
        den = float(np.max(np.abs(b[fin]), initial=0.0))
        diff = float(np.max(np.abs(a[fin] - b[fin]), initial=0.0))
        cls = (kind(key) if kind is not None else None) or _kind(key)
        if cls == 'K':
            m = k_relative(a, b, n_omega)
            assert m <= K_REL_MAX, (key, m)
        elif cls == 'be':
            m = float(np.max(np.abs(a[fin]), initial=0.0))
            assert m <= BE_MAX, (key, m)
        elif cls == 'drho':
            m = diff
            assert m <= DRHO_ABS_MAX_PCM, (key, m)
        elif cls == 'param':
            m = diff / (den if den > 0 else 1.0)
            assert m <= PARAM_REL_MAX, (key, m)
        else:
            m = diff / (den if den > 0 else 1.0)
        moved[key] = m
    return moved


def gate_verdicts(manifest: dict) -> dict:
    """{gate: pass} of a run_tfm manifest (U2 (d))."""
    gates = (manifest.get('verification') or {}).get('gates') or {}
    return {g: v.get('pass') for g, v in gates.items() if isinstance(v, dict)}


def strip_refine(obj):
    """A copy of a manifest without P8a's 'refine' records (the key
    'refine' of every Perron info dict: one that holds 'k_eigensolver')."""
    if isinstance(obj, dict):
        return {k: strip_refine(v) for k, v in obj.items()
                if not (k == 'refine' and 'k_eigensolver' in obj)}
    if isinstance(obj, list):
        return [strip_refine(v) for v in obj]
    return obj


def refine_records(obj, path=()):
    """Every P8a 'refine' record of a manifest, with its key path."""
    out = []
    if isinstance(obj, dict):
        if 'k_eigensolver' in obj and 'refine' in obj:
            out.append((path, obj['refine']))
        for k, v in obj.items():
            out += refine_records(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += refine_records(v, path + (i,))
    return out
