"""Helpers for comparing TFM outputs across the refined Perron vector.

The TFM code refines the TFM operator's Perron vector by one bordered
Newton step (``operator.perron(refine=1)`` at the two ``TFMOperator``
calls), which moves every array that depends on x0, k or a solve at the
roundoff level. This module holds a source shim that switches the refinement
off in a child interpreter, the comparison bounds, the comparison of two
sets of outputs under them, and ``texts_moved``. The comparisons of the TFM
workflows with the code before the refinement are not part of this release.
"""
from __future__ import annotations

import copy
import json
import re
import sys

import numpy as np

UNREFINED_SHIM = (
    'import msrnoise.tfm.operator as _perron_op\n'
    '_perron_real = _perron_op.perron\n'
    'def _perron_unrefined(k0, v0=None, *, refine=0):\n'
    '    return _perron_real(k0, v0)\n'
    '_perron_op.perron = _perron_unrefined\n')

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
#: the names that the run_tfm npz files of the V5, V9, TRIGA, and MSRE cases
#: hold, each also with a ``_variant_<id>`` suffix. Any other float array raises
#: in ``_kind`` (an unnamed float array is never classed silently): give it a
#: class with ``kind=`` or add it here.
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
    """Two parsed JSON values with the refine records stripped: the same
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
    raise ValueError(f'perron_refine._kind: the float array {key!r} has no class; name it with '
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


def leave_out_texts(old, new, names):
    """``(new', used)``: ``new'`` is ``new`` with each text that differs from
    ``old``'s set back to it where the key path ends in one of ``names``
    ('a/b'; list positions are not part of the path), and ``used`` the sorted
    names that did so. Only strings are set back, so every number, and every
    text under another name, is left for the caller's comparison; the caller
    asserts that ``used`` is exactly the list it expects."""
    used = set()

    def walk(o, n, path):
        if isinstance(o, dict) and isinstance(n, dict):
            return {k: walk(o[k], v, path + (str(k),)) if k in o else v for k, v in n.items()}
        if isinstance(o, list) and isinstance(n, list) and len(o) == len(n):
            return [walk(a, b, path) for a, b in zip(o, n)]
        if isinstance(o, str) and isinstance(n, str) and o != n:
            joined = '/'.join(path)
            for name in names:
                if joined == name or joined.endswith('/' + name):
                    used.add(name)
                    return o
        return n

    out = walk(old, new, ())
    return out, sorted(used)


def texts_moved(a, b, path=()):
    """The key paths at which the plain records a and b differ in a string; a
    difference of keys, length, type or anything but a string is '!' and the path."""
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return set().union(*(texts_moved(a[k], b[k], path+(k,)) for k in a)) if a else set()
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return set().union(*(texts_moved(x, y, path) for x, y in zip(a, b))) if a else set()
    if type(a) is type(b) and (a == b or repr(a) == repr(b)):
        return set()
    text = isinstance(a, str) and isinstance(b, str)
    return {('' if text else '!')+'/'.join(path)}


def strip_answer_error(man: dict) -> dict:
    """The manifest without the estimated error of the answers, which came after the earlier trees:
    exactly one entry in each place that documents it, and the clause it adds to the rule of the
    backward-error check. Every other byte stays and is compared."""
    m = copy.deepcopy(man)
    gate = m['verification']['gates']['backward_error']
    for node in (m['arrays'], m['orientation']['axes'], m['feedback']['outputs'],
                 m['feedback']['kernel_record'], gate):
        node.pop('answer_error')
    head, clause = gate['rule'].split('; or, where one of the two is larger, ')
    assert 'answer_error' in clause and 'answer_error' not in head
    gate['rule'] = head
    assert 'answer_error' not in json.dumps(m)
    return m


def without_answer_error(obj):
    """A copy of a kernel result or record without the estimated error of the answers
    ('answer_error', 'answer_errors'), which came after the earlier trees; every other key stays."""
    if isinstance(obj, dict):
        return {k: without_answer_error(v) for k, v in obj.items()
                if k not in ('answer_error', 'answer_errors')}
    if isinstance(obj, list):
        return [without_answer_error(v) for v in obj]
    return obj


def strip_refine(obj):
    """A copy of a manifest without the 'refine' records (the key
    'refine' of every Perron info dict: one that holds 'k_eigensolver')."""
    if isinstance(obj, dict):
        return {k: strip_refine(v) for k, v in obj.items()
                if not (k == 'refine' and 'k_eigensolver' in obj)}
    if isinstance(obj, list):
        return [strip_refine(v) for v in obj]
    return obj


def refine_records(obj, path=()):
    """Every 'refine' record of a manifest, with its key path."""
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
