"""TASK-20261012-04 P8a (revised 2026-11-05, attempt 2): the refined Perron
vector of :func:`msrnoise.tfm.operator.perron` (``refine=1``, one bordered
Newton step) and where it is used.

Card criteria judged here (P8a revision, DB1-DB3 and SF2; Q44-Q47):

* **SF2 forward accuracy, synthetic** (no ``00runs/``). On the tiny-delayed
  family system of ``tests/test_tfm_c_p2a.py``
  (``test_v2_backward_error_with_tiny_delayed_components``: ``random_system
  (seed, n=8, k_target=1.37)``, delayed production scaled by
  ``[1, 1e-3, 1, 1e-4, 1, 1e-2]``, grouping 'family', 49 states, x0
  min/max down to 2.3e-10), seeds 0-2, on the dense path, the sparse path
  (``DENSE_MAX_STATES`` and ``K0_DENSE_MAX`` lowered: a sparse K0, the
  bordered step by ``splu``) and the ARPACK path (``PERRON_DENSE_MAX``
  lowered too), the operator's x0 has a componentwise relative error <=
  1e-14 against an extended-precision reference and its componentwise null
  residual rho0 (FA6: ``max_i |(I - K0/k) x0|_i / (|I - K0/k| |x0|)_i``,
  double precision) <= 1e-14. The plain inverse-iteration form
  ``((1 + 1e-10) k I - K0)^-1 x0`` fails that bound on every seed (measured
  on owl: 5.1e-10, 4.4e-12, 1.3e-12; refined 2.4e-16 to 4.1e-16). An
  exactly singular closed form (one bin, k = 1: ``K0 - k I`` is the zero
  matrix; rank-one systems) is refined without a non-finite value, to its
  closed-form vector; the plain unshifted form is singular there.
* **The reference** is written here: the bordered Newton iteration on
  ``(K0 - k I) x = 0, 1^T x = 1`` for x and k together, in ``mpmath`` at 40
  digits from the stored double matrix, iterated to convergence and
  certified by its own residual (``max|K0 x - k x| / max|K0 x| < 1e-30``).
  The double-precision x0 is compared with it componentwise.
* **A perturbed start** (``scipy.linalg.eig`` or ARPACK's right vector
  multiplied by ``1 + delta (+-1)``, delta 1e-10 and 1e-7) is refined back to
  the same bound: the step corrects x0, and the pair it returns is
  normalized (``sum x0 = 1``, ``psi^T x0 = 1`` to rounding) and judged by the
  existing residual checks after the step (an unrefined 1e-7 start is
  refused by them).
* **DB1 contracts**: the refined x0 is clipped by ``_positive`` (a
  block-triangular system whose Perron vector has an exactly zero block:
  the raw step leaves negative roundoff there in about half of the seeds)
  and normalized to sum 1 whatever the step's scale; a step with a
  negative component beyond ``_positive``'s tolerance and a non-finite step
  raise ``TFMDataError``; k is the two-sided Rayleigh quotient of the
  returned pair, bit for bit.
* **refine refusals**: ``True``, ``False``, negative, float, string and
  None raise ``ValueError``.
* **DB3 record**: ``info['refine']`` only when refine > 0, with exactly the
  keys steps, form, dx0_max_rel, dk_rel and the right and left
  componentwise null residuals before and after, each equal to this
  module's own computation from the unrefined and refined pairs; with
  refine = 0 (the default) the info has the base keys only, and with
  ``b14d0c2`` in the repository the default ``perron`` returns bitwise what
  the base commit's returns.
* **DB2 callers** (Q45): ``perron`` is called with ``refine=1`` exactly at
  ``TFMOperator.from_arrays`` and ``TFMOperator._bind_flow`` (x0 and
  x0_static, one step each); ``msrnoise.tfm.wp5`` and
  ``msrnoise.tfm.manufactured`` call it without refinement and get the base
  info. The flowing operator's ``perron_static`` carries the record.

Records of record (``00runs/``; every test skips when a file is absent or
unreadable): ``tfm_msre/2026-11-05/p8a-r2``, ``tfm_c/2026-11-05/p8a-r2``
and ``tfm_c_mg/2026-11-05/p8a-r2``. Since TASK-20261130-01 P6 they are checked
by the record pins (the sha256 of every file read), the verdict pins (the
words and values of record of ``eval/eval_p8a.json``, the U2 and U3
evaluations) and one reader smoke per format (JSON manifests and npz arrays
through ``msrnoise.tfm.readers``). The re-derivations of RF1/RF2, SB, PC1,
F-F0, F-ADD, F-PH, U2 and U3 from the manifests and arrays are at
``refs/test-trim/pre-p6``.

Mutants (implementer N1-N14, ``P8a/implementer/2/mutants-a2.md``; test
author T1-T8): the kill matrix is in the test author's report; N10a (the
border row x0^T instead of 1^T: the same inverse-iteration direction, another
normalization), T6 (the step shifted by the eigensolver root instead of the
Rayleigh quotient, 1e-15 apart) and T8 (rho0 after against the unrefined k)
are equivalent at roundoff.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import mpmath
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg
from scipy import sparse

from msrnoise import tfm
from msrnoise.tfm import flow
from msrnoise.tfm import manufactured as mf
from msrnoise.tfm import operator as tfm_op
from msrnoise.tfm import readers
from msrnoise.tfm import wp5
from msrnoise.tfm.layout import TFMDataError

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)
BASE_COMMIT = 'b14d0c2'              # master at the P8a dispatch (the solver before P8a)
TINY_SCALE = np.array([1.0, 1e-3, 1.0, 1e-4, 1.0, 1e-2])
SEEDS = (0, 1, 2)
PATHS = ('dense', 'sparse', 'arpack')
REFINE_KEYS = {'steps', 'form', 'dx0_max_rel', 'dk_rel', 'null_residual_componentwise_before',
               'null_residual_componentwise_after', 'left_null_residual_componentwise_before',
               'left_null_residual_componentwise_after'}
BASE_INFO_KEYS = {'method', 'residual_right', 'residual_left', 'k_eigensolver',
                  'rayleigh_vs_eigensolver_rel', 'n_states'}
FORM = 'bordered Newton: one inverse-iteration step, residual correction'
SF2_BOUND = 1e-14                    # card SF2 (componentwise relative error and rho0)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# the P2a system builders (inputs only; every reference below is this module's own)
P2A = _load('_tfm_c_p2a_for_p8a', ROOT / 'tests' / 'test_tfm_c_p2a.py')


def _clean_env(**extra) -> dict:
    """os.environ without any GIT_* key (every child that runs git)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


def _dense(a) -> np.ndarray:
    return np.asarray(a.toarray() if sparse.issparse(a) else a, dtype=float)


# ============================================================ own references

def _rho(k0, k, v, left=False) -> float:
    """FA6: componentwise null residual of v against I - K0/k (double),
    max_i |r_i| / (|a| |v|)_i, r = a v (a^T v for the left vector);
    0/0 counts as 0."""
    a = np.eye(v.size) - _dense(k0) / k
    if left:
        a = a.T
    num = np.abs(a @ v)
    den = np.abs(a) @ np.abs(v)
    q = np.zeros_like(num)
    pos = den > 0
    q[pos] = num[pos] / den[pos]
    q[~pos & (num > 0)] = np.inf
    return float(q.max())


_MP_CACHE: dict = {}


def _mp_perron(k0, x_start, dps=40):
    """Extended-precision Perron pair of the stored double matrix k0:
    Newton on (k0 - k I) x = 0, 1^T x = 1 for (x, k) together (the bordered
    Jacobian [[k0 - k I, -x], [1^T, 0]]), mpmath at ``dps`` digits from
    x_start, to convergence; certified by max|k0 x - k x| / max|k0 x|.
    Cached per matrix (bytes of the dense array)."""
    k0 = _dense(k0)
    key = hashlib.sha256(k0.tobytes()).hexdigest()
    if key in _MP_CACHE:
        return _MP_CACHE[key]
    n = k0.shape[0]
    with mpmath.workdps(dps):
        a = mpmath.matrix(n, n)
        for i in range(n):
            for j in range(n):
                a[i, j] = mpmath.mpf(float(k0[i, j]))
        x = mpmath.matrix([mpmath.mpf(float(v)) for v in x_start])
        x = x / sum(x)
        k = sum(a * x)
        tiny = mpmath.mpf(10) ** (-(dps - 5))
        for _ in range(12):
            r = a * x - k * x
            jac = mpmath.matrix(n + 1, n + 1)
            for i in range(n):
                for j in range(n):
                    jac[i, j] = a[i, j]
                jac[i, i] -= k
                jac[i, n] = -x[i]
                jac[n, i] = 1
            rhs = mpmath.matrix([-v for v in r] + [-(sum(x) - 1)])
            z = mpmath.lu_solve(jac, rhs)
            for i in range(n):
                x[i] += z[i]
            k += z[n]
            if max(abs(z[i]) for i in range(n)) <= tiny * max(abs(v) for v in x):
                break
        ax = a * x
        res = max(abs(ax[i] - k * x[i]) for i in range(n)) / max(abs(v) for v in ax)
        assert res < mpmath.mpf(10) ** -30, f'reference not converged ({res})'
        assert min(x) > 0
        out = ([x[i] for i in range(n)], k)
    _MP_CACHE[key] = out
    return out


def _comp_err(x, ref) -> float:
    """max_i |x_i - ref_i| / |ref_i| in extended precision."""
    with mpmath.workdps(40):
        return float(max(abs(mpmath.mpf(float(a)) - b) / abs(b) for a, b in zip(x, ref)))


def _plain_inverse_iteration(k0, k, x0, shift=1e-10) -> np.ndarray:
    """RC3's plain form ((1 + shift) k I - K0)^-1 x0, normalized to sum 1."""
    k0 = _dense(k0)
    y = np.linalg.solve((1.0 + shift) * k * np.eye(k0.shape[0]) - k0, x0)
    return y / y.sum()


# ================================================================ systems

def _tiny_arrays(seed):
    nu, de, lam, mom = P2A.random_system(seed, n=8, k_target=1.37)
    return nu, de * TINY_SCALE, lam, mom


class _Spy:
    """Wraps operator.perron (and wp5's bound name): records the caller
    (module, function), the keywords, a copy of the matrix and the return."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = tfm_op.perron

        def perron(k0, v0=None, **kw):
            f = sys._getframe(1)
            call = {'module': f.f_globals.get('__name__'), 'func': f.f_code.co_name,
                    'kw': dict(kw), 'k0': k0.copy(),
                    'v0': None if v0 is None else np.array(v0, dtype=float)}
            out = real(k0, v0, **kw)
            call['out'] = out
            self.calls.append(call)
            return out

        monkeypatch.setattr(tfm_op, 'perron', perron)
        monkeypatch.setattr(wp5, 'perron', perron)


def _path_patches(m, path):
    """The size limits that put the tiny system (49 states) on ``path``."""
    if path in ('sparse', 'arpack'):
        m.setattr(tfm_op, 'DENSE_MAX_STATES', 3)
        m.setattr(tfm_op, 'K0_DENSE_MAX', 3)
    if path == 'arpack':
        m.setattr(tfm_op, 'PERRON_DENSE_MAX', 3)


def _perron_on(path, k0, v0=None, *, monkeypatch, delta=None, seed=0, **kw):
    """tfm_op.perron on ``path``'s eigensolver, the start optionally
    perturbed by delta (see _perturbing_eig / _perturbing_eigs)."""
    with monkeypatch.context() as m:
        _path_patches(m, path)
        if delta is not None:
            (_perturbing_eigs if path == 'arpack' else _perturbing_eig)(m, delta, seed)
        return tfm_op.perron(k0, v0, **kw)


def _tiny_operator(seed, path, monkeypatch):
    """The tiny-delayed family operator on ``path`` with the perron call it
    made (the main one, in TFMOperator.from_arrays)."""
    nu, de, lam, mom = _tiny_arrays(seed)
    with monkeypatch.context() as m:
        _path_patches(m, path)
        spy = _Spy(m)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family')
    assert op.dense is (path == 'dense')
    want = {'dense': 'dense', 'sparse': 'dense', 'arpack': 'arpack'}[path]
    assert op.perron['method'] == want, op.perron['method']
    (call,) = [c for c in spy.calls if c['func'] == 'from_arrays']
    assert sparse.issparse(call['k0']) is (path != 'dense')
    return op, call


# ================================================================ SF2

@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('seed', SEEDS)
def test_sf2_refined_x0_against_the_extended_precision_reference(seed, path, monkeypatch):
    """SF2: the operator's x0 (refine=1) on the tiny-delayed family system,
    componentwise relative error <= 1e-14 against the mpmath reference of
    the stored matrix, rho0 <= 1e-14, k within 1e-15 relative; the operator
    keeps perron's refined pair bit for bit."""
    op, call = _tiny_operator(seed, path, monkeypatch)
    assert call['kw'] == {'refine': 1}
    k, x0, psi, info = call['out']
    assert op.k == k and op.x0.tobytes() == x0.tobytes() and op.psi.tobytes() == psi.tobytes()
    assert op.perron is info and info['refine']['steps'] == 1
    xr, kr = _mp_perron(call['k0'], x0)
    err = _comp_err(x0, xr)
    rho = _rho(call['k0'], k, x0)
    assert err <= SF2_BOUND, (seed, path, err)
    assert rho <= SF2_BOUND, (seed, path, rho)
    assert abs(k / float(kr) - 1.0) <= 1e-15
    assert float(x0.min() / x0.max()) < 1e-7          # tiny components present
    assert info['refine']['null_residual_componentwise_after'] <= SF2_BOUND


@pytest.mark.parametrize('seed', SEEDS)
def test_sf2_plain_inverse_iteration_fails_the_bound(seed, monkeypatch):
    """SF2: one plain inverse-iteration step ((1 + 1e-10) k I - K0)^-1 x0 from
    the eigensolver's vector loses the tiny components' relative accuracy
    (FB4: 7.1e-10 on seed 0; > 1e-14 on every seed here), where the bordered
    step meets the bound by a factor >= 100 below the plain error."""
    op, call = _tiny_operator(seed, 'dense', monkeypatch)
    k_e, x_e, _, info_e = tfm_op.perron(call['k0'], call['v0'])
    assert 'refine' not in info_e
    xr, _ = _mp_perron(call['k0'], op.x0)
    x_plain = _plain_inverse_iteration(call['k0'], k_e, x_e)
    e_plain, e_ref = _comp_err(x_plain, xr), _comp_err(op.x0, xr)
    assert e_plain > SF2_BOUND, (seed, e_plain)
    assert e_ref * 100 < e_plain, (seed, e_ref, e_plain)


def _rank_one_systems():
    out = []
    for c in (1, 6):
        bf, lam = P2A.FAMILIES[c]
        for grouping in ('blind', 'pooled', 'family'):
            out.append((f'one_bin_C{c}_{grouping}', P2A.one_bin(bf), lam, grouping))
            out.append((f'rank_one_C{c}_{grouping}',
                        P2A.rank_one(bf, P2A.RANK1_A, P2A.RANK1_C), lam, grouping))
    return out


@pytest.mark.parametrize('name,arrays,lam,grouping', _rank_one_systems(),
                         ids=[s[0] for s in _rank_one_systems()])
def test_sf2_exactly_singular_closed_forms_refine_to_finite_closed_form_vectors(
        name, arrays, lam, grouping, monkeypatch):
    """SF2: rank-one systems (K0 = u v^T, the V0a closed forms; one bin with
    k = 1 under the blind grouping makes K0 - k I the zero matrix) are
    refined without a non-finite value; x0 is u / sum u (any nonzero column
    of K0, normalized) componentwise to 1e-14 and k = v^T u to 1e-14; every
    record value is finite and rho0 after <= 1e-14."""
    nu, de, mom = arrays
    with monkeypatch.context() as m:
        spy = _Spy(m)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
    (call,) = [c for c in spy.calls if c['func'] == 'from_arrays']
    k0 = _dense(call['k0'])
    assert np.linalg.matrix_rank(k0) == 1
    j = int(np.argmax(k0.sum(axis=0)))
    u = k0[:, j] / k0[:, j].sum()
    nz = u > 0
    assert np.array_equal(op.x0 > 0, nz)
    assert np.max(np.abs(op.x0[nz] / u[nz] - 1.0)) <= 1e-14
    assert abs(op.k / float(np.trace(k0)) - 1.0) <= 1e-14        # rank one: k = trace
    rec = op.perron['refine']
    assert rec['steps'] == 1
    assert all(np.isfinite(v) for kk, v in rec.items() if kk not in ('steps', 'form'))
    assert rec['null_residual_componentwise_after'] <= SF2_BOUND
    if name.startswith('one_bin') and grouping == 'blind':
        assert k0.shape == (1, 1) and k0[0, 0] == op.k            # K0 - k I == 0 exactly
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.solve(k0 - op.k * np.eye(1), op.x0)        # the plain unshifted form


SMALL = {'one': (np.array([[1.0]]), 1.0, [1.0]),
         'scalar': (np.array([[2.5]]), 2.5, [1.0]),
         'ones2': (np.array([[1.0, 1.0], [1.0, 1.0]]), 2.0, [0.5, 0.5]),
         'triangular2': (np.array([[3.0, 1.0], [0.0, 1.0]]), 3.0, [1.0, 0.0])}


@pytest.mark.parametrize('name', list(SMALL))
def test_perron_refine_on_exactly_singular_small_matrices(name):
    """perron(refine=1) directly on matrices whose K0 - k I is exactly
    singular (k exact in binary): finite pair and record, the exact vector
    and root within 4 eps, rho0 after <= 1e-15, psi^T x0 = 1; dense and
    sparse. The 1x1 case moves nothing (dx0 = 0)."""
    k0, k_exact, x_exact = SMALL[name]
    for m in (k0, sparse.csr_matrix(k0)):
        k, x0, psi, info = tfm_op.perron(m, refine=1)
        rec = info['refine']
        assert np.all(np.isfinite(x0)) and np.isfinite(k)
        assert all(np.isfinite(v) for kk, v in rec.items() if kk not in ('steps', 'form'))
        assert abs(k / k_exact - 1.0) <= 4 * EPS
        assert np.max(np.abs(x0 - np.array(x_exact))) <= 4 * EPS and x0.min() >= 0
        assert rec['null_residual_componentwise_after'] <= 1e-15
        assert abs(float(psi @ x0) - 1.0) <= 4 * EPS
        if k0.shape[0] == 1:
            assert x0.tolist() == [1.0] and k == k_exact and rec['dx0_max_rel'] == 0.0


# ====================================================== perturbed starting vector

def _perturbing_eig(monkeypatch, delta, seed):
    """scipy.linalg.eig with the Perron right vector multiplied by
    1 + delta * (+-1) (signs from ``seed``); returns nothing."""
    real = scipy.linalg.eig

    def eig(a, *args, **kw):
        w, vl, vr = real(a, *args, **kw)
        i = int(np.argmax(w.real))
        sgn = np.random.default_rng(seed).choice([-1.0, 1.0], vr.shape[0])
        vr = vr.copy()
        vr[:, i] = vr[:, i] * (1.0 + delta * sgn)
        return w, vl, vr

    monkeypatch.setattr(scipy.linalg, 'eig', eig)


def _perturbing_eigs(monkeypatch, delta, seed):
    """ARPACK eigs with the right vector (the call on K0, not K0^T: the
    first call) multiplied by 1 + delta * (+-1)."""
    real = scipy.sparse.linalg.eigs
    seen = []

    def eigs(a, *args, **kw):
        w, v = real(a, *args, **kw)
        if not seen:
            sgn = np.random.default_rng(seed).choice([-1.0, 1.0], v.shape[0])
            v = v.copy()
            v[:, 0] = v[:, 0] * (1.0 + delta * sgn)
        seen.append(1)
        return w, v

    monkeypatch.setattr(scipy.sparse.linalg, 'eigs', eigs)


@pytest.mark.parametrize('delta', [1e-10, 1e-7])
@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('seed', SEEDS)
def test_perturbed_start_is_refined_to_the_reference(seed, path, delta, monkeypatch):
    """A starting vector off by delta componentwise (every component, the
    tiny ones included) is refined in one step to the SF2 bound against the
    reference; the returned pair is normalized (sum x0 = 1 within n eps,
    psi^T x0 = 1 within 4 eps: psi is renormalized to the new x0); the record
    holds the start's rho0 (>= delta/4, equal to this module's own
    computation from the perturbed start) and dx0_max_rel ~ delta (bitwise
    max|x1 - x_start| / max x_start); rho0 after <= 1e-14. A 1e-7 start
    alone fails the converged-pair check (it is judged after the step)."""
    _, call = _tiny_operator(seed, path, monkeypatch)
    k0, v0 = call['k0'], call['v0']
    xr, kr = _mp_perron(k0, call['out'][1])
    pk = dict(monkeypatch=monkeypatch, delta=delta, seed=50 + seed)
    k, x0, psi, info = _perron_on(path, k0, v0, refine=1, **pk)
    if delta >= 1e-7:
        with pytest.raises(TFMDataError, match='not converged'):
            _perron_on(path, k0, v0, **pk)
        start = None
    else:
        start = _perron_on(path, k0, v0, **pk)
    n = x0.size
    err = _comp_err(x0, xr)
    assert err <= SF2_BOUND, (seed, path, delta, err)
    assert _rho(k0, k, x0) <= SF2_BOUND
    assert abs(k / float(kr) - 1.0) <= 1e-15
    assert abs(x0.sum() - 1.0) <= n * EPS
    assert abs(float(psi @ x0) - 1.0) <= 4 * EPS
    assert np.all(x0 >= 0)
    rec = info['refine']
    assert rec['steps'] == 1
    assert rec['null_residual_componentwise_before'] >= delta / 4
    assert rec['null_residual_componentwise_after'] <= SF2_BOUND
    assert delta / 4 <= rec['dx0_max_rel'] <= 4 * delta
    if start is not None:
        ks, xs, psis, _ = start
        assert rec['null_residual_componentwise_before'] == pytest.approx(_rho(k0, ks, xs),
                                                                           rel=1e-6)
        assert rec['dx0_max_rel'] == float(np.max(np.abs(x0 - xs)) / np.max(xs))
        assert abs(float(psis @ x0) - 1.0) >= delta / 100      # the old psi is not normalized


# ============================================================ DB1 contracts

def _block_triangular(seed, as_sparse):
    """K0 = [[A, B], [0, C]] with rho(A) > rho(C): the Perron vector is
    (x_A, 0) exactly."""
    rng = np.random.default_rng(seed)
    na, nc = 6, 5
    a = rng.uniform(0.1, 1.0, (na, na))
    b = rng.uniform(0.0, 1.0, (na, nc))
    c = rng.uniform(0.0, 0.2, (nc, nc))
    k0 = np.block([[a, b], [np.zeros((nc, na)), c]])
    return (sparse.csr_matrix(k0) if as_sparse else k0), na


@pytest.mark.parametrize('as_sparse', [False, True], ids=['dense', 'sparse'])
def test_refined_vector_is_clipped_nonnegative(as_sparse):
    """DB1: x0 = _positive(x0 + d). On block-triangular systems whose Perron
    vector has an exactly zero block, the raw bordered step leaves negative
    roundoff in that block on about half of the seeds; the refined x0 is
    nonnegative on every seed, its zero block below 1e-15, and on at least
    one seed the raw step was negative there."""
    raw_negative = 0
    for seed in range(12):
        k0, na = _block_triangular(seed, as_sparse)
        k_e, x_e, _, _ = tfm_op.perron(k0)
        raw_negative += bool(tfm_op._newton_step(k0, k_e, x_e)[na:].min() < 0)
        k, x0, psi, info = tfm_op.perron(k0, refine=1)
        assert x0.min() >= 0.0, seed
        assert x0[na:].max() <= 1e-15, seed
        assert abs(x0.sum() - 1.0) <= x0.size * EPS
    assert raw_negative >= 1


def test_refined_vector_is_normalized_whatever_the_step_scale(monkeypatch):
    """DB1: sum x0 = 1 and psi^T x0 = 1 after the step even when the step's
    vector is scaled (a step returning 3 (x0 + d)): the same x0 within 4 eps
    relative and the same k."""
    k0 = _dense(_tiny_operator(0, 'dense', monkeypatch)[1]['k0'])
    k1, x1, psi1, _ = tfm_op.perron(k0, refine=1)
    real = tfm_op._newton_step
    monkeypatch.setattr(tfm_op, '_newton_step', lambda *a: 3.0 * real(*a))
    k3, x3, psi3, _ = tfm_op.perron(k0, refine=1)
    assert abs(x3.sum() - 1.0) <= x3.size * EPS
    assert abs(float(psi3 @ x3) - 1.0) <= 4 * EPS
    assert np.max(np.abs(x3 / x1 - 1.0)) <= 4 * EPS
    assert abs(k3 / k1 - 1.0) <= 4 * EPS


def test_a_step_that_changes_sign_or_is_not_finite_is_refused(monkeypatch):
    """DB1: a refined vector with a component below -1e-9 of its maximum is
    refused by _positive (TFMDataError, 'changes sign'), and a non-finite
    bordered solve raises TFMDataError ('not finite'), dense and sparse."""
    k0, na = _block_triangular(3, False)
    real = tfm_op._newton_step

    def bad(*a):
        y = real(*a)
        y[na] = -1e-6 * y.max()
        return y

    with monkeypatch.context() as m:
        m.setattr(tfm_op, '_newton_step', bad)
        with pytest.raises(TFMDataError, match='changes sign'):
            tfm_op.perron(k0, refine=1)
    with monkeypatch.context() as m:
        m.setattr(scipy.linalg, 'lu_solve', lambda lu, b, *a, **kw: np.full(b.shape, np.nan))
        with pytest.raises(TFMDataError, match='not finite'):
            tfm_op.perron(k0, refine=1)
    import scipy.sparse.linalg as spla

    class _NaNLU:
        def __init__(self, *a, **kw):
            pass

        def solve(self, b, *a, **kw):
            return np.full(np.shape(b), np.nan)

    with monkeypatch.context() as m:
        m.setattr(spla, 'splu', _NaNLU)
        with pytest.raises(TFMDataError, match='not finite'):
            tfm_op.perron(sparse.csr_matrix(k0), refine=1)


def _rq(k0, x0, psi) -> float:
    """The two-sided Rayleigh quotient as perron forms it."""
    return float(psi @ (k0 @ x0)) / float(psi @ x0)


@pytest.mark.parametrize('path', PATHS)
def test_k_is_the_rayleigh_quotient_of_the_returned_pair(path, monkeypatch):
    """DB1: k is recomputed as the two-sided Rayleigh quotient of the
    refined pair: bit for bit on every seed (unperturbed and perturbed by
    1e-10), and dk_rel = k / k_unrefined - 1 bit for bit."""
    for seed in SEEDS:
        _, call = _tiny_operator(seed, path, monkeypatch)
        k0, v0 = call['k0'], call['v0']
        for delta in (None, 1e-10):
            pk = dict(monkeypatch=monkeypatch, delta=delta, seed=7)
            k, x0, psi, info = _perron_on(path, k0, v0, refine=1, **pk)
            ku = _perron_on(path, k0, v0, **pk)[0]
            assert k == _rq(k0, x0, psi), (seed, delta)
            assert info['refine']['dk_rel'] == float(k / ku - 1.0), (seed, delta)


# ============================================================ refusals and record

@pytest.mark.parametrize('bad', [True, False, -1, 1.0, 0.0, '1', None, 2.5, np.float64(1.0)],
                         ids=['True', 'False', 'neg', 'float1', 'float0', 'str', 'None',
                              'float', 'np_float'])
def test_refine_refusals(bad):
    """perron(refine=) takes an integer >= 0: bools, negatives, floats,
    strings and None raise ValueError (not a data error), dense and
    sparse."""
    k0 = np.array([[0.5, 0.2], [0.3, 0.6]])
    for m in (k0, sparse.csr_matrix(k0)):
        with pytest.raises(ValueError, match='refine must be an integer') as e:
            tfm_op.perron(m, refine=bad)
        assert type(e.value) is ValueError


def test_refine_is_keyword_only_and_numpy_integers_count():
    """refine is keyword-only (a third positional argument is a TypeError);
    np.int64(1) is an integer and gives refine=1's result bit for bit."""
    k0 = np.array([[0.5, 0.2], [0.3, 0.6]])
    with pytest.raises(TypeError):
        tfm_op.perron(k0, None, 1)
    a, b = tfm_op.perron(k0, refine=1), tfm_op.perron(k0, refine=np.int64(1))
    assert a[0] == b[0] and a[1].tobytes() == b[1].tobytes() and a[3] == b[3]


@pytest.mark.parametrize('path', PATHS)
def test_refine_record_is_this_modules_computation(path, monkeypatch):
    """DB3: info['refine'] has exactly the card's keys; steps 1, the form;
    dx0_max_rel = max|x1 - x0| / max x0 and dk_rel = k1/k0 - 1 against the
    unrefined pair (perron with refine=0, the same eigensolver result), bit
    for bit; the right and left componentwise null residuals against
    I - K0/k before (unrefined pair) and after (refined pair) equal this
    module's own computation (relative 1e-6 where it is >= 1e-13; at the
    roundoff level, where the sparse product rounds otherwise, within a
    factor 3 and <= 1e-13). With refine=0 the info has the base keys
    only."""
    for seed in SEEDS:
        _, call = _tiny_operator(seed, path, monkeypatch)
        k0, v0 = call['k0'], call['v0']
        k1, x1, psi1, info1 = _perron_on(path, k0, v0, refine=1, monkeypatch=monkeypatch)
        k0u, x0u, psi0u, info0 = _perron_on(path, k0, v0, refine=0, monkeypatch=monkeypatch)
        assert set(info0) == BASE_INFO_KEYS
        assert set(info1) == BASE_INFO_KEYS | {'refine'}
        rec = info1['refine']
        assert set(rec) == REFINE_KEYS
        assert rec['steps'] == 1 and type(rec['steps']) is int and rec['form'] == FORM
        assert rec['dx0_max_rel'] == float(np.max(np.abs(x1 - x0u)) / np.max(x0u))
        assert rec['dk_rel'] == float(k1 / k0u - 1.0)
        mine = {'null_residual_componentwise_before': _rho(k0, k0u, x0u),
                'null_residual_componentwise_after': _rho(k0, k1, x1),
                'left_null_residual_componentwise_before': _rho(k0, k0u, psi0u, left=True),
                'left_null_residual_componentwise_after': _rho(k0, k1, psi1, left=True)}
        for key, v in mine.items():
            if v >= 1e-13:
                assert rec[key] == pytest.approx(v, rel=1e-6), (seed, key)
            else:                                     # roundoff level: the same size
                assert rec[key] <= 1e-13 and v / 3 <= rec[key] <= 3 * v, (seed, key, v)
        assert rec['null_residual_componentwise_after'] <= SF2_BOUND
        # psi is renormalized, not refined (Q47): the same direction as the unrefined psi
        assert np.max(np.abs(psi1 * float(psi0u @ x1) - psi0u)) <= 4 * EPS * np.max(psi0u)


def test_refine_zero_and_default_are_identical():
    """refine=0 (explicit) and the default return the same pair and info,
    bit for bit, with no 'refine' key, dense and sparse."""
    nu, de, lam, mom = _tiny_arrays(1)
    for k0 in (np.array([[0.5, 0.2], [0.3, 0.6]]),
               _block_triangular(2, False)[0], _block_triangular(2, True)[0]):
        a, b = tfm_op.perron(k0), tfm_op.perron(k0, refine=0)
        assert a[0] == b[0] and a[1].tobytes() == b[1].tobytes()
        assert a[2].tobytes() == b[2].tobytes() and a[3] == b[3]
        assert set(a[3]) == BASE_INFO_KEYS


# ============================================================ DB2 callers

def _wp5_system():
    """A pooled critical primary with exponential kernels: P2a's rank-one
    system on five bins (six families)."""
    bf, lam = P2A.FAMILIES[6]
    nu, de, mom = P2A.rank_one(bf, P2A.RANK1_A, P2A.RANK1_C)
    return nu, de, lam, mom


def test_refine_one_exactly_at_the_two_operator_calls(monkeypatch):
    """DB2 / Q45: TFMOperator.from_arrays and _bind_flow call perron with
    refine=1 (one step, the record present: x0 and x0_static); the WP5
    report (evaluate_replica: the prompt-block, Schur and delayed Perron
    pairs) and the flowing manufactured TFM's own pair call it unrefined and
    get the base info. Every operator call is one of those two."""
    spy = _Spy(monkeypatch)
    nu, de, lam, mom = _wp5_system()
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='exponential')
    om = np.logspace(-2, 2, 5)
    wp5.evaluate_replica(op, om, [tfm.SourceMode(), tfm.ProductionScalingMode()],
                         [tfm.Detector('births'), tfm.Detector('production')])
    n = nu.shape[1]
    fop = tfm.TFMOperator.from_arrays(nu, de, lam, mom,
                                      flow=flow.stagnant_network(n, volumes=np.ones(n)))
    from msrnoise.mesh import slab_1d
    model = mf.ManufacturedFlowTFM(slab_1d(100.0, 8), {'D': 1.3, 'v': 2.2e5, 'sigma_a': 1.2e-2,
                                                       'nu_sigma_f': 1.56e-2, 'u': 15.0},
                                   [{'beta': 0.0021, 'lambda': 0.0124},
                                    {'beta': 0.0043, 'lambda': 0.305}],
                                   loop_time_s=3.0, return_fraction=0.6)
    model.operator()
    by = {}
    for c in spy.calls:
        by.setdefault((c['module'], c['func']), []).append(c)
    op_calls = {k: v for k, v in by.items() if k[0] == 'msrnoise.tfm.operator'}
    assert set(op_calls) == {('msrnoise.tfm.operator', 'from_arrays'),
                             ('msrnoise.tfm.operator', '_bind_flow')}, set(by)
    for calls in op_calls.values():
        for c in calls:
            assert c['kw'] == {'refine': 1}
            assert c['out'][3]['refine']['steps'] == 1
    assert len(op_calls[('msrnoise.tfm.operator', '_bind_flow')]) == 2     # fop, model
    others = [c for k, v in by.items() if k[0] != 'msrnoise.tfm.operator' for c in v]
    mods = {c['module'] for c in others}
    assert mods == {'msrnoise.tfm.wp5', 'msrnoise.tfm.manufactured'}, mods
    assert sum(c['module'] == 'msrnoise.tfm.wp5' for c in others) >= 3
    for c in others:
        assert c['kw'].get('refine', 0) == 0, (c['module'], c['func'])
        assert set(c['out'][3]) == BASE_INFO_KEYS, (c['module'], c['func'])
    assert 'refine' not in model.perron_flow
    assert op.perron['refine']['steps'] == 1


def test_flowing_operator_refines_both_pairs():
    """DB2: x0 (the flowing pair) and x0_static (_bind_flow) both carry the
    record, one step each, rho0 after <= 1e-14 by this module's own
    computation, and equal perron(K, refine=1) of their matrices bit for
    bit."""
    nu, de, lam, mom = _tiny_arrays(0)
    n = nu.shape[1]
    st = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family')
    fl = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family',
                                     flow=flow.stagnant_network(n, volumes=np.ones(n)))
    for info in (fl.perron, fl.perron_static, st.perron):
        assert info['refine']['steps'] == 1
        assert info['refine']['null_residual_componentwise_after'] <= SF2_BOUND
    k0s = _dense(st.K0()) * st.k_norm
    assert _rho(k0s, fl.k_static, fl.x0_static) <= SF2_BOUND
    assert fl.k_static == st.k and fl.x0_static.tobytes() == st.x0.tobytes()
    assert fl.perron_static == st.perron


# ============================================================ base commit

def _git_has(rev) -> bool:
    try:
        top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=30, env=_clean_env())
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != ROOT.resolve():
            return False
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{rev}^{{commit}}'],
                           capture_output=True, timeout=30, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def _export_src(rev, dest: Path) -> Path:
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', rev, 'src'],
                         capture_output=True, timeout=120, check=True, env=_clean_env()).stdout
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(dest, filter='data')
    return dest / 'src'


_BASE_PERRON = (
    'import json, sys\n'
    'import numpy as np\n'
    'from scipy import sparse\n'
    'import msrnoise.tfm.operator as o\n'
    'assert o.__file__.startswith(sys.argv[1]), o.__file__\n'
    'z = np.load(sys.argv[2])\n'
    'out, infos = {}, {}\n'
    'for name in sorted({k.split(":")[0] for k in z.files}):\n'
    '    k0 = z[name + ":k0"]\n'
    '    if name.endswith("_sparse"):\n'
    '        k0 = sparse.csr_matrix(k0)\n'
    '    v0 = z[name + ":v0"] if (name + ":v0") in z.files else None\n'
    '    k, x0, psi, info = o.perron(k0, v0)\n'
    '    out[name + ":k"], out[name + ":x0"], out[name + ":psi"] = np.array(k), x0, psi\n'
    '    infos[name] = info\n'
    'np.savez(sys.argv[3], **out)\n'
    'open(sys.argv[4], "w").write(json.dumps(infos, sort_keys=True))\n')


@pytest.mark.skipif(not _git_has(BASE_COMMIT), reason=f'commit {BASE_COMMIT} not in this '
                                                      'repository (shallow CI checkout)')
def test_default_perron_is_bitwise_the_base_commits(tmp_path, monkeypatch):
    """Q45: the default (refine=0) perron, which wp5 and manufactured call,
    returns bitwise what b14d0c2's returns (k, x0, psi and the info) on the
    tiny-delayed system (dense and sparse matrix), a block-triangular system
    and the 2x2 example; run by b14d0c2's src in a child python."""
    mats = {}
    _, call = _tiny_operator(0, 'dense', monkeypatch)
    mats['tiny'] = (_dense(call['k0']), call['v0'])
    mats['tiny_sparse'] = (_dense(call['k0']), call['v0'])
    mats['triangular'] = (_block_triangular(4, False)[0], None)
    mats['triangular_sparse'] = (_block_triangular(4, False)[0], None)
    mats['two'] = (np.array([[0.5, 0.2], [0.3, 0.6]]), None)
    arrs = {}
    for name, (k0, v0) in mats.items():
        arrs[f'{name}:k0'] = k0
        if v0 is not None:
            arrs[f'{name}:v0'] = v0
    np.savez(tmp_path / 'in.npz', **arrs)
    base = _export_src(BASE_COMMIT, tmp_path / 'base')
    p = subprocess.run([sys.executable, '-c', _BASE_PERRON, str(base), str(tmp_path / 'in.npz'),
                        str(tmp_path / 'base.npz'), str(tmp_path / 'base.json')],
                       cwd=tmp_path, env=_clean_env(PYTHONPATH=str(base)), capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    zb = np.load(tmp_path / 'base.npz')
    ib = json.loads((tmp_path / 'base.json').read_text())
    for name, (k0, v0) in mats.items():
        m = sparse.csr_matrix(k0) if name.endswith('_sparse') else k0
        k, x0, psi, info = tfm_op.perron(m, v0)
        assert np.array(k).tobytes() == zb[f'{name}:k'].tobytes(), name
        assert x0.tobytes() == zb[f'{name}:x0'].tobytes(), name
        assert psi.tobytes() == zb[f'{name}:psi'].tobytes(), name
        assert json.loads(json.dumps(info, sort_keys=True)) == ib[name], name


# ================================================ records of record (skip if absent)

P8A_TREE_HASH = '73882f4d26fc68f4a8c7804bdcab7d36d4741498c05780fb87153a8f3a3d1c40'
P8A_OPERATOR_SHA = '451ceed3bb49d6aba995a637a082cc9feceb6d0b51104be32f07aae044c2641b'
MSRE = Path('tfm_msre') / '2026-11-05' / 'p8a-r2'
TRIGA = Path('tfm_c') / '2026-11-05' / 'p8a-r2'
MG = Path('tfm_c_mg') / '2026-11-05' / 'p8a-r2'
SETTINGS = ('p8_t12', 'p8_t6', 'p8_t1', 'p8_haswell12')

# The record tests were collapsed by TASK-20261130-01 P6 into the record pins, the verdict
# pins and one reader smoke per record format; the element-by-element re-derivations (RF1/RF2,
# SB, PC1, F-F0, F-ADD, F-PH, U2 and U3 from the manifests and arrays) are at
# refs/test-trim/pre-p6.

#: every file the verdict pins and the reader smokes read, at its digest (the records have no
#: hash list of their own; each run's manifest lists its npz in ``artifacts_sha256``)
P6_PINS = {
    MSRE / 'eval' / 'eval_p8a.json':
        '529ea77223b6e75ac3363737e9fe20cdc660df106d5a9ad80b3900ad1d7c87e0',
    MSRE / 'eval' / 'u2_p4_C1.json':
        '4d2e32464fd9fd3a338fa7e297bc7bdfc777926adac0642ad0ffcb36f519adf3',
    MSRE / 'eval' / 'u2_p4_C2.json':
        '29b4c14625831349f3b35e26a75e0126b3ef759a231ccab43f33d19abdc7bc6f',
    MSRE / 'C2' / 'manifest.json':
        'a6968d5e6d5d00d30799bfb3e9dadc884c82ebc9c6225f9a8d2ff49ab0d5ebd2',
    MSRE / 'C2' / 'tfm_kernel.npz':
        'c6b832ecb818a8077f1898cb8f760c36e3547061a87d5c7a0f896039496e3892',
    MSRE / 'p8_t12' / 'C2' / 'manifest.json':
        '870be33a39439d4a6afd9d724f0ec18cc24009323492a4a29a6b8b2b57717b06',
    MSRE / 'p8_t12' / 'C2' / 'tfm_kernel.npz':
        '447917790937aa819cced57fee5dff1c8894531b64520cc5d8c6746009710230',
    MG / 'v7' / 'manifest.json':
        '8e7cae0f5b1233391492927f2206c9c91a17d39a08849324f87c6ddaf6643aca',
    MG / 'v7' / 'gates.json':
        '9640aade4a40db50449d5dc3a6f852f8e40fc62e4a40524bc89b4da773c478ab',
    MG / 'v7' / 'gates_arrays.npz':
        'a2cd137839486db1d125056a38aacfe6e15d636b411bc5d33f9d1d44e3b30908',
}
#: the TRIGA and multigroup evaluations (not in the shipped records of TASK-20261130-01 P0c R3)
P6_PINS_U = {
    TRIGA / 'eval' / 'u2_A.json': '51c9c56b9245ce458cb32fde9f98f334e7d1ee874413e0002138c75c335e3644',
    TRIGA / 'eval' / 'u2_R1.json': 'b3368bf11719ecca7a6f68ed26ff9be114472ba72c3cfbf7fefdd07f51c77e21',
    MG / 'eval' / 'u3_v7.json': '35ac940c05626c56041d0950ba3554b0c881f2d86a9b7b57bcfe296b4973ab5c',
    MG / 'eval' / 'u3_v8.json': '43710049effd925d140cd11fa6dd5a78eb079e5010347ee53fab6f78e8c1742b',
}
#: the readings of record (eval_p8a.json): F-F0 per setting and the primary's drho
F_F0_REC = {'p8_t12': (1.6811923137577953e-15, 2.242416224411554e-16),
            'p8_t6': (1.1040853391897876e-15, 2.239256962145052e-16),
            'p8_t1': (1.1406229849311029e-15, 1.1210573893984373e-16),
            'p8_haswell12': (1.2409855646244755e-15, 1.121208112205777e-16)}
DRHO_REC = {'p8_t12': 216.08950800830138, 'p8_t6': 216.0895080083147,
            'p8_t1': 216.08950800829697, 'p8_haswell12': 216.08950800830144}


def _runs_root():
    """The directory holding 00runs/: this checkout's, or the main
    worktree's of a linked one (git rev-parse --git-common-dir)."""
    cands = [ROOT / '00runs']
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            common = common if common.is_absolute() else ROOT / common
            cands.append(common.resolve().parent / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_dir(c / MSRE) or readable_dir(c / TRIGA) or readable_dir(c / MG):
            return c
    return None


RUNS = _runs_root()


def _need(*rels) -> Path:
    if RUNS is None or not all(readable_file(RUNS / r) for r in rels):
        pytest.skip('P8a records of record not present or unreadable (00runs)')
    return RUNS


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pinned(pins):
    root = _need(*pins)
    for rel, sha in pins.items():
        assert _sha(root / rel) == sha, rel
    return root


def test_records_p6_record_pin():
    """The record pin: every file that the verdict pins and the reader smokes read has its
    pinned sha256, and each run manifest names its npz by that digest."""
    root = _pinned(P6_PINS)
    for run in (MSRE / 'C2', MSRE / 'p8_t12' / 'C2'):
        m = json.loads((root / run / 'manifest.json').read_text())
        assert m['artifacts_sha256']['tfm_kernel.npz'] == P6_PINS[run / 'tfm_kernel.npz'], run


def test_records_p6_record_pin_triga_and_mg_evaluations():
    """The record pin of the U2 (TRIGA) and U3 (multigroup) evaluations."""
    _pinned(P6_PINS_U)


def test_records_p6_verdict_pin():
    """The verdict pin, MSRE: eval/eval_p8a.json at its digest holds the judged words of
    record at every setting (F-BE, F-ADD, F-F0 and PC1 pass; F-PH judged at 12, 6 and 1
    threads, reported on Haswell; W2 bitwise at 12 threads only, reported elsewhere), the F-F0
    values and the primary's drho; its inputs are the pinned runs; the U2 evaluations of the
    P4 reruns pass with no stop."""
    root = _pinned(P6_PINS)
    ev = json.loads((root / MSRE / 'eval' / 'eval_p8a.json').read_text())
    assert set(ev['legs']) == set(SETTINGS)
    for leg, v in ev['legs'].items():
        assert v['F_BE_pass'] is True and v['F_ADD_pass'] is True, leg
        assert v['F_F0']['pass'] is True, leg
        assert (v['F_F0']['K_rel'], v['F_F0']['k_rel']) == F_F0_REC[leg], leg
        assert max(F_F0_REC[leg]) <= 1e-13 / 50, leg            # far from the 1e-13 limit
        assert v['PC1']['pass_judged'] is True, leg
        assert v['F_PH_judged'] is (leg != 'p8_haswell12'), leg
        assert all(r['pass'] is True and r['failing'] == [] for r in v['F_PH'].values()), leg
        assert {c: r['pass'] for c, r in v['F_F0_W2'].items()} == (
            {'C2': True, 'C1': True} if leg == 'p8_t12' else {'C2': False}), leg
        assert v['drho_primary_mean_pcm'] == DRHO_REC[leg], leg
    t12 = ev['legs']['p8_t12']['inputs']['C2']
    assert t12['manifest_sha256'] == P6_PINS[MSRE / 'p8_t12' / 'C2' / 'manifest.json']
    assert t12['npz_sha256'] == P6_PINS[MSRE / 'p8_t12' / 'C2' / 'tfm_kernel.npz']
    for mesh in ('C1', 'C2'):
        u2 = json.loads((root / MSRE / 'eval' / f'u2_p4_{mesh}.json').read_text())
        assert u2['pass'] is True and u2['stop'] == [], mesh
        assert u2['summary']['IND_all_bitwise'] is True and u2['summary']['DRHO_max_pcm'] == 0.0


def test_records_p6_verdict_pin_triga_and_mg():
    """The verdict pin, U2 (TRIGA A, R1 against p8-r1) and U3 (V7, V8 against p6b-r3): every
    evaluation passes with no stop; U3 has no verdict difference and an equal gate summary."""
    root = _pinned(P6_PINS_U)
    for case in ('A', 'R1'):
        u2 = json.loads((root / TRIGA / 'eval' / f'u2_{case}.json').read_text())
        assert u2['pass'] is True and u2['stop'] == [], case
        assert u2['summary']['IND_all_bitwise'] is True and u2['summary']['DRHO_max_pcm'] == 0.0
    for case, n in (('v7', 34), ('v8', 72)):
        u3 = json.loads((root / MG / 'eval' / f'u3_{case}.json').read_text())
        assert u3['pass'] is True and u3['stop'] == [] and u3['verdict_diffs'] == [], case
        assert u3['gate_summary_equal'] is True and u3['n_verdicts'] == n, case


def test_records_p6_reader_smoke_json():
    """Reader smoke, JSON (run manifest and mg-gates manifest): ``msrnoise.tfm.readers``
    reads them; the run carries the P8a package hash and its C2 x0 Perron record one bordered
    Newton step of this module's keys and form; the mg-gates run names the P8a operator.py and
    its gates.json passed."""
    root = _pinned(P6_PINS)
    _, m = readers.read_manifest(root / MSRE / 'C2')
    assert m['source_sha256'] == P8A_TREE_HASH and m['verification_passed'] is True
    refined = [info['refine'] for info in _perron_infos(m)]
    assert refined and all(set(r) == REFINE_KEYS and r['steps'] == 1 and r['form'] == FORM
                           for r in refined)
    _, mg = readers.read_manifest(root / MG / 'v7')
    assert mg['code_snapshot']['files']['src/msrnoise/tfm/operator.py'] == P8A_OPERATOR_SHA
    assert json.loads((root / MG / 'v7' / 'gates.json').read_text())['passed'] is True


def test_records_p6_reader_smoke_npz():
    """Reader smoke, npz (kernel and mg-gates arrays): ``readers.read_npz`` reads the 12-thread
    C2 kernel's drho, whose mean is the evaluation's bit for bit and whose elements are numpy's
    read of the member, and the V7 gate arrays."""
    root = _pinned(P6_PINS)
    npz = root / MSRE / 'p8_t12' / 'C2' / 'tfm_kernel.npz'
    d = readers.read_npz(npz, 'flow_drho_circ_pcm')
    assert float(d.mean()) == DRHO_REC['p8_t12']
    with np.load(npz, allow_pickle=False) as z:          # numpy as the independent reader
        assert d.dtype == z['flow_drho_circ_pcm'].dtype
        assert d.tobytes() == z['flow_drho_circ_pcm'].tobytes()
    with np.load(root / MG / 'v7' / 'gates_arrays.npz', allow_pickle=False) as z:
        keys = [k for k in z.files if k.endswith('_K')]
    assert keys and readers.read_npz(root / MG / 'v7' / 'gates_arrays.npz', keys[0]).size > 0


def _perron_infos(obj):
    """Every Perron info dict (one holding 'k_eigensolver') of a manifest."""
    out = []
    if isinstance(obj, dict):
        if 'k_eigensolver' in obj:
            out.append(obj)
        for v in obj.values():
            out += _perron_infos(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _perron_infos(v)
    return out
