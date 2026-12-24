"""TASK-20261124-02 P1 (OCR-20261123-01 S2/S3, TFM numerics): refusals and
readings of msrnoise.tfm, items T1-T9 of the card.

* T1 ``tfm.solve(deflate=True)`` on a ``normalization='none'`` operator is
  refused (owner OQ-1 (a)) before any factorization; ``False`` and ``None``
  solve plainly, against a dense solve of the same operator; a critical
  operator is unchanged bit for bit.
* T2 ``realize`` refuses a detector kind outside ``DETECTOR_KINDS``.
* T3 the default ``SourceMode`` refuses an operator whose prompt-born x0 sums
  to zero (TFMDataError, no RuntimeWarning, before the first factorization).
* T4 ``bin_mask`` refuses non-integral (and non-finite) float indices.
* T5 ``per_bin_modes`` with a ``shape`` keeps only the bins where the shape is
  nonzero (production scaling and absorption).
* T6 a return fraction on a loopless emitter network is refused.
* T7 ``kt2_halves`` takes 0/0 as 0 and x/0 as inf.
* F9 (TASK-20261223-01) the five error ratios of ``msrnoise.tfm``: the same rule
  for a scale that is zero or NaN, and no NaN read as 0.
* T8 ``kernel_form_report`` refuses any model that is not a stagnant
  ``ManufacturedTFM``.
* T9 the Dulla branch of ``_msre_source`` names only the core and circuit
  times; the network fingerprint is unchanged.

"Unchanged" is judged bit for bit against the module of the base commit
163fc77c (``git show``, GIT_* stripped; skips outside a clone holding it),
loaded beside this tree's package in the same process, so both sides run on
the same BLAS kernel and threads.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from msrnoise import config, tfm
from msrnoise.mesh import slab_1d
from msrnoise.tfm import flow, frequency, manufactured as mf, modes as md, realization
from msrnoise.tfm import operator, uncertainty, verification
from msrnoise.tfm.layout import TFMDataError

ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = '163fc77c'
V5_MATERIAL = ROOT/'configs'/'materials'/'msr_1g_baseline.yaml'
V5_GEOMETRY = ROOT/'configs'/'geometries'/'slab_1d_uniform.yaml'

BETA6 = 0.0065 * np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])
LAM6 = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])
RANK1_A = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
RANK1_C = 0.8 * np.array([0.3, 1.0, 2.0, 0.7, 1.2])
T_GEN = 4.545e-4
OMEGA_T1 = np.array([1e-3, 0.1, 1.0, 10.0])
T1_RTOL = 1e-12                 # the card's bound; the review measured <= 4.6e-16


# ------------------------------------------------------------------ helpers

_BASE_CACHE: dict = {}


def base_module(name: str, tmp_dir: Path):
    """msrnoise/tfm/<name>.py of BASE_SHA, loaded as a sibling module of this
    tree's msrnoise.tfm (its relative imports resolve to this tree)."""
    if name in _BASE_CACHE:
        return _BASE_CACHE[name]
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        r = subprocess.run(['git', '-C', str(ROOT), 'show',
                            f'{BASE_SHA}:src/msrnoise/tfm/{name}.py'], env=env,
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip('git is not available')
    if r.returncode != 0:
        pytest.skip(f'commit {BASE_SHA} is not in this clone')
    f = tmp_dir/f'{name}_{BASE_SHA}.py'
    f.write_text(r.stdout)
    modname = f'msrnoise.tfm._base_{BASE_SHA}_{name}'
    spec = importlib.util.spec_from_file_location(modname, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod              # dataclasses look the module up
    spec.loader.exec_module(mod)
    _BASE_CACHE[name] = mod
    return mod


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp('base_modules')
    return lambda name: base_module(name, d)


def _dense(a):
    return a.toarray() if hasattr(a, 'toarray') else np.asarray(a)


def _same(a, b):
    """Bitwise equality of arrays (dtype, shape and bytes)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _equal_tree(a, b, path='') -> None:
    """Recursive bitwise equality of nested dict/list/array records."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            _equal_tree(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _equal_tree(x, y, f'{path}[{i}]')
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert _same(a, b), path
    elif isinstance(a, float) and isinstance(b, float):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), path
    else:
        assert a == b, path


def rank_one_operator(normalization: str, c_scale: float = 1.0):
    """Separable production w_i a_d w_j c_b on five bins (k = sum a sum c /
    c_scale), one two-moment kernel (mean T_GEN, c2 = 1) on every element,
    six families; built independently of the code under test."""
    w = np.concatenate([[1.0 - BETA6.sum()], BETA6])
    ac = np.outer(RANK1_A, RANK1_C / c_scale)
    nu = w[:, None, None] * ac[None]
    de = nu[..., None] * BETA6
    pm0 = (1.0 - BETA6.sum()) * ac
    pm = np.stack([pm0, pm0 * T_GEN, pm0 * T_GEN * T_GEN * 2.0])
    dm0 = ac[..., None] * BETA6
    dm = np.stack([dm0, dm0 * T_GEN, dm0 * T_GEN * T_GEN * 2.0])
    mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
    return tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, grouping='pooled',
                                       normalization=normalization)


def zero_prompt_operator():
    """Two bins, every born type delayed (nu = sum of the delayed production,
    so the prompt part is 0 and no state holds born type 0): the operator of
    OCR S2-11 probe 6."""
    c = LAM6.size
    n = 2
    rng = np.random.default_rng(0)
    de = rng.uniform(0.1, 1.0, (c + 1, n, n, c)) * 0.01
    nu = de.sum(axis=3)
    dm0 = np.full((n, n, c), 1e-3)
    dm = np.stack([dm0, dm0 * 1e-4, dm0 * (1e-4) ** 2 * 2.0])
    pm = np.zeros((3, n, n))
    mom = tfm.MomentSet(pm, dm, np.zeros((3, n, n)) + dm.sum(axis=3))
    return tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, grouping='pooled')


@pytest.fixture(scope='module')
def v5():
    m = mf.from_config(config.load_yaml(V5_MATERIAL), config.load_yaml(V5_GEOMETRY))
    return m, m.operator('pooled', 'exact')


@pytest.fixture(scope='module')
def v5_8():
    """V5's material on 8 cells, exponential kernels (a realizable operator)."""
    m = mf.from_config(config.load_yaml(V5_MATERIAL), config.load_yaml(V5_GEOMETRY))
    m8 = mf.ManufacturedTFM(slab_1d(100.0, 8), m.medium, m.precursors)
    return m8, m8.operator('pooled', 'exponential', absorption_kernel='exponential')


def _boom(*a, **k):
    raise AssertionError('reached a factorization or assembly')


# ======================================================================= T1

@pytest.mark.parametrize('flag', [True, 1, np.True_])
def test_t1_deflate_true_refused_on_none_normalization(monkeypatch, flag):
    """T1 (OQ-1 a): deflate=True on normalization='none' raises TFMDataError
    naming both, before any factorization (the solve kernel is replaced by
    an assertion)."""
    op = rank_one_operator('none', c_scale=40.0)
    assert op.normalization == 'none' and abs(op.k - 0.832) <= 1e-12
    monkeypatch.setattr(frequency, '_solve_one', _boom)
    with pytest.raises(TFMDataError, match=r"deflate=True needs normalization='critical'") as e:
        tfm.solve(op, OMEGA_T1, deflate=flag)
    assert "'none'" in str(e.value)


@pytest.mark.parametrize('deflate', [False, None])
def test_t1_plain_solve_on_none_normalization_against_dense(deflate):
    """T1: deflate=False and None on normalization='none' solve plainly
    (``deflated`` all False, ``plain_lu_defect_error`` 0) and give K within
    1e-12 of a dense solve of I - K(s), relative to its max-abs, at each
    omega (births and production detectors, the default source mode)."""
    op = rank_one_operator('none', c_scale=40.0)
    r = tfm.solve(op, OMEGA_T1, deflate=deflate)
    assert not np.any(r.extra['deflated']) and not np.any(r.extra['fallback'])
    assert np.all(np.asarray(r.extra['plain_lu_defect_error']) == 0.0)
    for i, om in enumerate(OMEGA_T1):
        s = 1j * om
        a = _dense(op.I_minus_K(s))
        q = tfm.SourceMode().vector(op, s)
        x = np.linalg.solve(a, q)
        ref = np.array([tfm.Detector('births').row(op, s) @ x,
                        tfm.Detector('production').row(op, s) @ x])
        err = np.abs(r.K[i, :, 0] - ref).max() / np.abs(ref).max()
        assert err <= T1_RTOL, (om, err)


def test_t1_none_and_false_agree_bitwise_on_none_normalization():
    op = rank_one_operator('none', c_scale=40.0)
    a = tfm.solve(op, OMEGA_T1, deflate=None)
    b = tfm.solve(op, OMEGA_T1, deflate=False)
    assert _same(a.K, b.K) and _same(a.backward_error, b.backward_error)


@pytest.mark.parametrize('deflate', [True, False, None])
def test_t1_critical_operator_bitwise_base(base, deflate):
    """T1: on a critical operator every deflate setting gives the base's K,
    backward error and record arrays bit for bit."""
    old = base('frequency')
    op = rank_one_operator('critical')
    w = np.concatenate([OMEGA_T1, [1e3]])
    a = tfm.solve(op, w, deflate=deflate)
    b = old.solve(op, w, deflate=deflate)
    assert _same(a.K, b.K) and _same(a.backward_error, b.backward_error)
    for key in ('sigma', 'deflated', 'fallback', 'plain_lu_defect_error'):
        assert _same(a.extra[key], b.extra[key]), key
    if deflate:
        assert np.all(a.extra['deflated'])


# ======================================================================= T2

def test_t2_realize_refuses_flux_detector(v5_8, monkeypatch):
    """T2: a manufactured FluxDetector (kind 'flux') is refused by realize
    with TFMDataError naming the kind and tfm.solve, before assembly."""
    m, op = v5_8
    dets = [tfm.Detector('births'), tfm.Detector('production'), mf.FluxDetector(m)]
    monkeypatch.setattr(realization, '_phases', _boom)
    with pytest.raises(TFMDataError, match=r"kind 'flux'") as e:
        tfm.realize(op, [tfm.SourceMode()], dets)
    assert 'tfm.solve' in str(e.value)


def test_t2_realize_refuses_any_kind_outside_detector_kinds(v5_8):
    """T2: the refusal is by DETECTOR_KINDS, not by the name 'flux' (a
    gamma-kind stand-in is refused too)."""
    _, op = v5_8
    stand_in = types.SimpleNamespace(kind='gamma', name='g', check=lambda op: None)
    with pytest.raises(TFMDataError, match=r"kind 'gamma'"):
        tfm.realize(op, [tfm.SourceMode()], [tfm.Detector('births'), stand_in])


def test_t2_realize_births_production_absorption_bitwise_base(v5_8, base):
    """T2: births, production and absorption realizations equal the base's
    bit for bit (A, B, C, D, the null vectors and K on a grid)."""
    old = base('realization')
    _, op = v5_8
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.AbsorptionMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production'), tfm.Detector('absorption')]
    a = tfm.realize(op, modes, dets)
    b = old.realize(op, modes, dets)
    assert _same(_dense(a.A), _dense(b.A))
    for key in ('B', 'C', 'D', 'x_null', 'psi_null'):
        assert _same(getattr(a, key), getattr(b, key)), key
    w = np.array([1e-2, 1.0, 1e3])
    assert _same(a.evaluate(w)['K'], b.evaluate(w)['K'])


# ======================================================================= T3

def test_t3_default_source_refused_without_prompt_births(monkeypatch):
    """T3: the default source mode on an operator with no prompt-born birth
    state raises TFMDataError (not scipy's ValueError), with no
    RuntimeWarning, from solve before its first factorization."""
    op = zero_prompt_operator()
    monkeypatch.setattr(frequency, '_solve_one', _boom)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(TFMDataError, match='no prompt-born birth state') as e:
            tfm.solve(op, np.array([0.1, 1.0]))
        assert 'shape= or state_vector=' in str(e.value)
        with pytest.raises(TFMDataError, match='no prompt-born birth state'):
            tfm.SourceMode().vector(op, 1j)
        with pytest.raises(TFMDataError, match='no prompt-born birth state'):
            tfm.SourceMode().check(op)


def test_t3_state_vector_source_still_solves_without_prompt_births():
    op = zero_prompt_operator()
    r = tfm.solve(op, np.array([0.1, 1.0]),
                  [tfm.SourceMode(state_vector=np.ones(op.n_states))])
    assert np.all(np.isfinite(r.K))


def test_t3_default_source_bitwise_base(v5, base):
    old = base('modes')
    _, op = v5
    for s in (0.0, 1j, 1e3j):
        assert _same(tfm.SourceMode().vector(op, s), old.SourceMode().vector(op, s))
    assert _same(tfm.SourceMode(region=[3, 4]).vector(op, 1j),
                 old.SourceMode(region=[3, 4]).vector(op, 1j))


# ======================================================================= T4

@pytest.mark.parametrize('region', [[1.5], 1.9, [-0.5], np.array([2.0, 3.25]), [np.nan],
                                    [np.inf]])
def test_t4_bin_mask_refuses_non_integral_indices(v5, region):
    _, op = v5
    with pytest.raises(ValueError, match='region bin indices must be integers'):
        md.bin_mask(op, region)


def test_t4_bin_mask_refusal_reaches_the_modes(v5):
    _, op = v5
    with pytest.raises(ValueError, match='region bin indices must be integers'):
        tfm.ProductionScalingMode(region=[1.5]).weights(op)


def test_t4_bin_mask_integral_floats_and_integers_unchanged(v5, base):
    _, op = v5
    old = base('modes')
    assert _same(md.bin_mask(op, [1.0]), md.bin_mask(op, [1]))
    assert np.flatnonzero(md.bin_mask(op, [1.0])).tolist() == [1]
    assert np.flatnonzero(md.bin_mask(op, np.array([2.0, 5.0]))).tolist() == [2, 5]
    assert np.flatnonzero(md.bin_mask(op, 7.0)).tolist() == [7]
    for reg in ([1], [0, 63], np.arange(10, 20), [1.0], 7, [], None,
                np.arange(64) % 2 == 0):
        assert _same(md.bin_mask(op, reg), old.bin_mask(op, reg)), reg
    with pytest.raises(ValueError, match='out of range'):
        md.bin_mask(op, [64])
    with pytest.raises(ValueError, match='out of range'):
        md.bin_mask(op, [-1.0])


# ======================================================================= T5

@pytest.mark.parametrize('kind', ['production_scaling', 'absorption'])
def test_t5_per_bin_modes_keep_the_shape_support(v5, kind):
    """T5: a shape nonzero in one bin gives one regional mode (that bin);
    three bins give three, and their weights sum to the uniform shaped
    mode's exactly."""
    _, op = v5
    sh = np.zeros(op.n_bins)
    sh[3] = 1.0
    one = tfm.per_bin_modes(op, kind, shape=sh)
    assert len(one) == 1 and one[0].label == '3'
    sh3 = np.zeros(op.n_bins)
    sh3[[5, 20, 41]] = [0.5, -1.0, 2.0]
    three = tfm.per_bin_modes(op, kind, shape=sh3)
    assert [x.label for x in three] == ['5', '20', '41']
    whole = md.MODES[kind](shape=sh3).weights(op)
    assert _same(np.sum([x.weights(op) for x in three], axis=0), whole)


@pytest.mark.parametrize('kind', ['production_scaling', 'absorption'])
def test_t5_per_bin_modes_without_shape_bitwise_base(v5, base, kind):
    _, op = v5
    old = base('modes')
    a = tfm.per_bin_modes(op, kind)
    b = old.per_bin_modes(op, kind)
    assert len(a) == len(b) == 64
    assert [x.name for x in a] == [x.name for x in b]
    for x, y in zip(a, b):
        assert _same(x.weights(op), y.weights(op))


# ======================================================================= T7

W_KT2 = np.array([10.0, 50.0, 200.0, 500.0, 1000.0, 5000.0])      # 4 points above 100


def test_t7_kt2_zero_over_zero_is_zero():
    k = np.zeros((W_KT2.size, 2, 1))
    st = uncertainty.kt2_halves(k, k, np.zeros_like(k), W_KT2)
    assert np.all(st['max_ratio_above'] == 0.0)
    assert np.all(st['fraction'] == 1.0) and np.all(st['meets'])


def test_t7_kt2_x_over_zero_is_inf_and_mixed_grid():
    """d > 0 with se = 0 gives inf; a grid mixing 0/0 points with se > 0
    points gives the largest finite ratio (0/0 does not dominate); points at
    or below omega_min never count."""
    k1 = np.zeros((W_KT2.size, 2, 1))
    k2 = np.zeros_like(k1)
    se = np.zeros_like(k1)
    k1[3, 0, 0] = 1e-3                              # observable 0: x/0
    k1[[2, 4], 1, 0] = [3.0, 1.0]                   # observable 1: 0/0 elsewhere
    se[[2, 4], 1, 0] = [2.0, 4.0]
    k1[0, 1, 0] = 1e6                               # below omega_min: ignored
    st = uncertainty.kt2_halves(k1, k2, se, W_KT2)
    assert st['n_points'] == 4
    assert np.isinf(st['max_ratio_above'][0, 0])
    assert st['max_ratio_above'][1, 0] == 1.5
    on = W_KT2 > uncertainty.KT2_OMEGA_MIN_RAD_S
    d = np.abs(k1 - k2)
    for j in range(2):
        assert st['max_ratio_above'][j, 0] == uncertainty._safe_max_ratio(d[on, j, 0],
                                                                           se[on, j, 0])


def test_t7_kt2_positive_se_bitwise_base(base):
    old = base('uncertainty')
    rng = np.random.default_rng(1124)
    shape = (W_KT2.size, 3, 2)
    k1 = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    k2 = k1 + 1e-3 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    se = rng.uniform(1e-4, 2e-3, size=shape)
    a = uncertainty.kt2_halves(k1, k2, se, W_KT2)
    b = old.kt2_halves(k1, k2, se, W_KT2)
    _equal_tree(a, b)
    on = W_KT2 > 100.0
    assert _same(a['max_ratio_above'], (np.abs(k1 - k2) / se)[on].max(axis=0))


# ============================================ ratios over a zero or NaN scale
#
# TASK-20261223-01 F9: where the scale is not > 0, the ratio is 0 only for an
# exactly zero error, else inf; a NaN error over a positive scale stays NaN; no
# input with a NaN reads as 0.0 (REV-dccc277-400, REV-a0853c3-401).

NAN, INF = float('nan'), float('inf')


@pytest.mark.parametrize('num, den, want', [
    ([0.0], [0.0], 0.0), ([1e-300], [0.0], INF), ([0.0, 3.0], [0.0, 2.0], 1.5),
    ([3.0, 1e-9], [2.0, 0.0], INF), ([NAN], [0.0], INF), ([NAN], [NAN], INF),
    ([0.0], [NAN], INF), ([1.0], [NAN], INF), ([NAN], [2.0], NAN), ([0.0, 1.0], [NAN, 4.0], INF),
    ([], [], 0.0), ([0.0], [3.0], 0.0)])
def test_f9_safe_max_ratio(num, den, want):
    assert np.array_equal(uncertainty._safe_max_ratio(num, den), want, equal_nan=True)


#: K and ref over four omegas, two trailing entries: both zero; a finite
#: error over a zero and over a nonzero reference; a plain row
F9_REF = np.array([[0.0, 0.0], [0.0, 2.0], [4.0, 8.0], [1.0, 2.0j]], dtype=complex)
F9_K = np.array([[0.0, 0.0], [0.0, 3.0], [5.0, 8.0], [1.0, 4.0j]], dtype=complex)


def test_f9_relative_error_zero_rows():
    """K = ref = 0 at one omega: that row reads 0 in both forms and the
    maxima are those of the other rows. An error over an all-zero row is inf in
    both; one over a single zero entry is inf pointwise only."""
    r = verification.relative_error(F9_K, F9_REF)
    assert np.array_equal(r['pointwise'], [[0, 0], [0, 0.5], [0.25, 0], [0, 1.0]])
    assert np.array_equal(r['per_omega_rel_absmax'], [0, 0.5, 0.125, 1.0])
    assert (r['max_rel'], r['max_rel_absmax']) == (1.0, 1.0)
    k = F9_K.copy()
    k[0, 1] = 1e-30
    r = verification.relative_error(k, F9_REF)
    assert np.array_equal(r['per_omega_rel_absmax'], [INF, 0.5, 0.125, 1.0])
    assert np.array_equal(r['pointwise'][0], [0, INF])
    assert (r['max_rel'], r['max_rel_absmax'], r['argmax_index']) == (INF, INF, [0, 1])
    k = F9_K.copy()
    k[1, 0] = 0.5
    r = verification.relative_error(k, F9_REF)
    assert (r['max_rel'], r['argmax_index']) == (INF, [1, 0])
    assert np.array_equal(r['per_omega_rel_absmax'], [0, 0.5, 0.125, 1.0])


def _f9_compare(k, ref):
    """``compare`` on [omega, detector, mode], one mode, without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        return mf.compare(np.asarray(k)[:, :, None], np.asarray(ref)[:, :, None])


def test_f9_compare_zero_columns():
    """The same rule with the abs-max form over omega, per detector: a
    detector that both sides leave at zero reads 0, not NaN; an error on it
    reads inf."""
    c = _f9_compare(F9_K.T, F9_REF.T)                 # detectors are F9's rows
    assert np.array_equal(c['pointwise'][:, :, 0], [[0, 0, 0.25, 0], [0, 0.5, 0, 1.0]])
    assert np.array_equal(c['pointwise_max'][:, 0], [0, 0.5, 0.25, 1.0])
    assert np.array_equal(c['absmax'][:, 0], [0, 0.5, 0.125, 1.0])
    assert (c['max_rel'], c['max_rel_absmax']) == (1.0, 1.0)
    k = F9_K.T.copy()
    k[1, 0] = 1e-30
    c = _f9_compare(k, F9_REF.T)
    assert np.array_equal(c['absmax'][:, 0], [INF, 0.5, 0.125, 1.0])
    assert (c['max_rel'], c['max_rel_absmax']) == (INF, INF)


@pytest.mark.parametrize('k, ref, want', [
    ([NAN, 1.0], [0.0, 1.0], INF),          # an undefined K over a zero reference
    ([1.0, 1.0], [NAN, 1.0], INF),          # an undefined reference
    ([NAN, 1.0], [2.0, 1.0], NAN)])         # over a positive one the error stays NaN
def test_f9_no_nan_reads_as_agreement(k, ref, want):
    k, ref = np.array(k)[:, None], np.array(ref)[:, None]
    r = verification.relative_error(k, ref)
    assert np.array_equal(r['pointwise'][:, 0], [want, 0], equal_nan=True)
    assert np.array_equal(r['per_omega_rel_absmax'], [want, 0], equal_nan=True)
    assert not np.isfinite(r['max_rel']) and not np.isfinite(r['max_rel_absmax'])
    c = _f9_compare(k.T, ref.T)                       # one omega, two detectors
    assert np.array_equal(c['pointwise'][0, :, 0], [want, 0], equal_nan=True)
    assert np.array_equal(c['absmax'][:, 0], [want, 0], equal_nan=True)
    assert not np.isfinite(c['max_rel']) and not np.isfinite(c['max_rel_absmax'])


F9_FORMS = [np.asarray, sparse.csr_matrix, sparse.csc_matrix]


@pytest.mark.parametrize('form', F9_FORMS)
def test_f9_backward_error(form):
    """|b - A x|/(|A||x| + |b|) by hand, one vector and two columns; a zero
    row is 0; a NaN in x, b or A is never a small error, also where a sparse
    A has no entry in the column of the NaN."""
    a = form(np.array([[2.0, 0.0], [0.0, 0.0]]))
    err = frequency.backward_error
    assert err(a, np.array([1.0, 1.0]), np.array([2.0, 0.0])) == 0.0
    assert err(a, np.array([1.0, 1.0]), np.array([4.0, 0.0])) == 2.0/6.0
    assert err(a, np.array([1.0, 1.0]), np.array([2.0, 1e-9])) == 1.0
    two = np.array([[1.0, 1.0], [5.0, 7.0]])
    assert err(a, two, np.array([[2.0, 3.0], [0.0, 0.0]])) == 1.0/5.0
    eye = form(np.eye(2))
    assert err(eye, np.array([NAN, 1.0]), np.array([1.0, 1.0])) == INF
    assert err(eye, np.array([1.0, 1.0]), np.array([NAN, 1.0])) == INF
    assert err(form(np.diag([NAN, 1.0])), np.ones(2), np.ones(2)) == INF
    assert err(a, np.array([1.0, NAN]), np.array([2.0, 0.0])) == INF      # empty column
    assert err(a, np.array([1.0, complex(0, NAN)]), np.array([2.0, 0.0])) == INF
    two[1, 1] = NAN
    assert err(a, two, np.array([[2.0, 2.0], [0.0, 0.0]])) == INF
    assert err(a, np.zeros((2, 0)), np.zeros((2, 0))) == 0.0


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('form', F9_FORMS)
def test_f9_null_residual(form, left):
    """max |r|/(|I - K/k||v|) by hand for K = [[1, 1], [0, 1]], k = 2:
    I - K/2 = [[1/2, -1/2], [0, 1/2]]; K = I, k = 1 leaves zero rows (0); a
    NaN in v or K is never a small residual."""
    res = operator._null_residual
    k0 = form(np.array([[1.0, 1.0], [0.0, 1.0]]))
    v = np.array([3.0, 1.0])                          # right 1/2, 1; left 1, 1/2
    assert res(k0, 2.0, v, left=left) == 1.0
    k1 = form(np.array([[1.0, 1.0], [1.0, 1.0]]))     # rows (1, -1)/2: |3 - 1|/(3 + 1)
    assert res(k1, 2.0, v, left=left) == 0.5
    assert res(k1, 2.0, np.ones(2), left=left) == 0.0
    eye = form(np.eye(2))
    assert res(eye, 1.0, v, left=left) == 0.0
    assert res(eye, 1.0, np.array([NAN, 1.0]), left=left) == INF
    assert res(k1, 2.0, np.array([1.0, NAN]), left=left) == INF
    assert res(form(np.diag([NAN, 1.0])), 1.0, np.ones(2), left=left) == INF


F9_NONFINITE = [INF, -INF, NAN] + [complex(*p) for x in (INF, -INF, NAN)
                                   for p in ((x, 0.0), (0.0, x))]


@pytest.mark.parametrize('bad', F9_NONFINITE, ids=str)
@pytest.mark.parametrize('form', F9_FORMS)
def test_f9_a_non_finite_entry_is_never_a_zero_error(form, bad):
    """An infinite or NaN entry (real, or in one part of a complex one) gives
    inf, also where it meets only an empty column of a sparse matrix, so that
    neither the residual nor the scale sees it. The finite entry in its place
    gives 0, and so does the other column alone."""
    a, b = form(np.array([[2.0, 0.0], [0.0, 0.0]])), np.array([2.0, 0.0])
    eye = form(np.eye(2))                             # I - K/k = 0: every column empty
    err, res = frequency.backward_error, operator._null_residual
    assert err(a, np.array([1.0, 7.0]), b) == 0.0
    assert err(a, np.array([1.0, bad]), b) == INF
    two = np.array([[1.0, 1.0], [7.0, bad]])
    assert err(a, two[:, :1], b[:, None]) == 0.0
    assert err(a, two, np.column_stack([b, b])) == INF
    for left in (False, True):
        assert res(eye, 1.0, np.array([7.0, 1.0]), left=left) == 0.0
        assert res(eye, 1.0, np.array([bad, 1.0]), left=left) == INF
        assert res(eye, 1.0, np.array([1.0, bad]), left=left) == INF


def test_f9_a_scale_that_overflows_is_not_a_zero_error():
    """0 * |v| with |v| past the largest double is NaN while the residual is
    exactly 0: the row's scale is undefined, so it does not read 0."""
    v = np.array([complex(1.5e308, 1.5e308)])
    with np.errstate(over='ignore', invalid='ignore'):
        assert frequency.backward_error(np.zeros((1, 1)), v, np.zeros(1)) == INF
        assert operator._null_residual(np.eye(1), 1.0, v) == INF


# ======================================================================= T8

def test_t8_kernel_form_report_refuses_a_series_model():
    s = mf.SlabSeriesTFM(np.linspace(0.0, 100.0, 5), sigma_t=0.5, sigma_a=0.012,
                         nu_sigma_f=0.0156, v=2.2e5,
                         precursors=[{'beta': 0.0065, 'lambda': 0.08}])
    with pytest.raises(ValueError, match='stagnant manufactured TFM only') as e:
        mf.kernel_form_report(s, [1.0])
    assert 'SlabSeriesTFM' in str(e.value)
    with pytest.raises(ValueError, match='stagnant manufactured TFM only'):
        mf.kernel_form_report(types.SimpleNamespace(), [1.0])


def test_t8_kernel_form_report_refuses_a_flowing_model():
    mat = config.load_yaml(V5_MATERIAL)
    plug = mf.ManufacturedFlowTFM(slab_1d(100.0, 8), dict(mat['medium'], u=50.0),
                                  mat['precursors'], loop_time_s=2.0, transport='plug')
    with pytest.raises(ValueError, match='with a flow network'):
        mf.kernel_form_report(plug, [1.0])


def test_t8_v5_report_bitwise_base(v5, base):
    old = base('manufactured')
    m, _ = v5
    w = [0.1, 10.0]
    _equal_tree(mf.kernel_form_report(m, w, forms=('exponential',)),
                old.kernel_form_report(m, w, forms=('exponential',)))


# ======================================================================= T9

def msre_volumes_c2():
    """Synthetic salt volumes on the C2 layout (nr 12, nz 28; flat d = ir +
    nr iz): one unit per bin, the can ring (ir 10) dry in the core layers
    4..23."""
    nr, nz = 12, 28
    vol = np.ones((nz, nr))
    vol[4:nz - 4, nr - 2] = 0.0
    return vol.ravel()


def test_t9_dulla_source_names_core_and_circuit_only():
    net = flow.msre_network(msre_volumes_c2(), 'C2')
    src = net.meta['source']
    assert 'core 8.4 s' in src and 'circuit 25.2 s' in src
    assert 'Dulla' in src and 'salt volumes' in src
    assert 'plenum' not in src and '3.4 s' not in src and 'loop 10.0 s' not in src
    assert net.record()['meta']['source'] == src


def test_t9_fingerprint_and_other_branch_unchanged(base):
    old = base('flow')
    vol = msre_volumes_c2()
    for kw in ({}, {'tau_core_s': 9.4}, {'tau_core_s': 7.0, 'tau_circuit_s': 30.0},
               {'heads': 'plug_compartment'}):
        a = flow.msre_network(vol, 'C2', **kw)
        b = old.msre_network(vol, 'C2', **kw)
        assert a.fingerprint() == b.fingerprint(), kw
        if kw.get('tau_core_s') is not None:
            assert a.meta['source'] == b.meta['source'], kw
