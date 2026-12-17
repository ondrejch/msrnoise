"""TFM-C P4 (msrnoise.tfm.uncertainty, msrnoise.tfm.compare): replica
statistics, uncertainty and comparison.

Card TASK-20261002-02, phase P4, and its "Settled by this card" rules: the
replica mean is the point estimate, with the pooled-matrix estimate and the
leave-one-out (LOO) jackknife reported beside it and a bias flag where
``|pooled - mean| > se``; the K(omega) gate statistic is Hotelling T2 on (Re,
Im) at a Sidak family-wise 1 % over the 13 preregistered points; scalars use
the unpaired 2 sigma rule (MC against MC) or a Sidak t (MC against exact).

Expected values are derived here, independently of the package:

* Critical values from the closed form of the F(2, m) tail, P(F > x) = (1 +
  2x/m)^(-m/2). The one-sample Hotelling T2 on (Re, Im) of R replicas, T2 ~
  (2(R-1)/(R-2)) F(2, R-2), so P(T2 > t) = (1 + t/(R-1))^(-(R-2)/2) and the
  critical T2 at a per-point alpha is (R-1)(alpha^(-2/(R-2)) - 1): 44.979 at
  R = 10 and 470.986 at R = 5 for the 13-point Sidak family. The Sidak t
  (4.2941 for 5 scalars at R = 10) comes from scipy's t quantile at
  1 - alpha/2 with alpha = 1 - 0.99^(1/n).
* T2 by a direct 2 x 2 inverse of the sample covariance (against the
  package's QR form); the two-sample and Welch forms likewise.
* Monte Carlo coverage from fixed seeds (the counts are deterministic: no
  test can flake), 2000 trials x R = 5 and 10, isotropic and phase noise.
  The phase noise is Gaussian along the tangent of the truth with a radial
  part 1e-3 of it (a linearized phase jitter; it also makes the covariance
  ill-conditioned, cond ~ 1e6). Exact ``exp(i phi)`` noise is NOT a valid
  fixture: it is not Gaussian on (Re, Im) (the radial deficit 1 - cos phi is
  chi-square-like and moves the mean off the truth), so a correct Gaussian
  statistic fails coverage on it. Bands: binomial 3 sigma, 160-240 misses at
  90 % and 7-33 at 99 %; a KS test against the closed-form T2 CDF gives p >=
  1e-3. The bands fail in both directions: a covariance mis-scaled by R (S
  instead of S/R) gives far too few misses, one mis-scaled by 1/R far too
  many.
* Known-truth estimator bias: the ratio estimator E[a]/E[b] of gamma
  histories (a ~ Gamma(2, 1), b ~ Gamma(1/2, 2), independent), whose
  expectations are exact inverse-gamma means: replica-mean bias 2/9, pooled
  2/99 (about R times smaller), jackknife 2(10 x 100/99 - 9 x 90/89) - 2 =
  -2.27e-4.
* Point kinetics: the six V0 forms coded here from D(s) = s Lambda + sum_f
  beta_f s/(lambda_f + s) and N(s) = 1 - sum_f beta_f s/(lambda_f + s), on
  one-bin systems whose kernel is 1/(1 + sT) (k = 1 and 1.37, C = 1 and 6).
  The worth-weighted forms of a mode without external births (nu, closure
  B) follow from the birth balance: its real births are the prompt and
  decayed-delayed returns of its production, births = N x production
  (closure B's fictitious births are not births). A multi-bin TFM obeys this
  identity to roundoff, which anchors the PK forms independently.
* Field-gate family (REV-498b3c6-01): Sidak over the 13 gate points of one
  observable (critical T2 44.979 at R = 10; the gate over m observables then
  false-fails at 1 - 0.99^m) or over all 13 m gate points (67.33 at m = 4,
  75.47 at m = 6), from the same closed form. The gate points are the 13
  preregistered omegas ``REPORTING_OMEGA[::5]`` located by value
  (REV-498b3c6-02).
* Floor-disk candidate rule (REV-498b3c6-03): the smallest T2 over the
  differences a floor allows, min over |e| <= b of (d - e)^T S^-1 (d - e),
  found here by a scan of the circle |e| = b refined by bounded Brent (the
  objective is convex and its unconstrained minimum e = d lies outside the
  disk, so the minimum lies on the circle); isotropic S = s I gives (|d| -
  b)^2/s in closed form.
* The same rule on the band's QR factor U (``cov_factor``, cov_mean = U^T
  U; REV-3572feb-01), at cross-axis sd ratios down to 1e-11 where the 2 x 2
  covariance itself is unresolvable: floor 0 against the exact rational
  d^T (U^T U)^-1 d on the doubles (Fractions, forward substitution); a
  floor against a 90-digit Decimal reference on the exactly formed U^T U
  (the KKT multiplier by bisection, no eigendecomposition); the band's
  degeneracy rule re-coded from its documented form (DEGENERATE_RTOL 1e-12
  on the factor's diagonal). The explicit ``cov_mean`` path's 64 eps limit
  is pinned as documented, not as a goal. An exactly isotropic factor (U =
  s diag(+-1, +-1); the replica pattern (+1, -1, +i, -i) x 2, whose sample
  covariance is (4/7) I) against the isotropic closed form, and floors
  between 1e-30 |d| and 1e-8 |d| against closed forms and the Decimal
  reference (REV-02c9ff8-01).
* The pooled-matrix and LOO operators of a replica set, rebuilt here from
  the replicas' operator inputs (means re-summed in replica order; decay
  constants sum decay_rate / sum delayed production). One prompt element is
  dominated by one replica (M0 = 1 there against 1e-9 elsewhere): forming
  its LOO pool by subtracting that replica from the full sum gives c2 =
  -5e-7, below -64 eps (a refused element), while the re-summed pool is a
  pure delay (asserted here as a precondition).

Synthetic exports and gate records come from the P1 test helpers
(``tests/test_tfm_c_p1.py``, imported by path); the transfer-function
adapter reads a ``run_case`` artifact written into tmp_path. No OpenMC, no
h5py, no real-artifact fixtures.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import msrnoise
from msrnoise import tfm
from msrnoise.config import ConfigError
from msrnoise.tfm import compare as C
from msrnoise.tfm import operator as tfm_op
from msrnoise.tfm import uncertainty as U
from msrnoise.tfm.layout import TFMDataError

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)
W61 = np.logspace(-2.0, 4.0, 61)              # the 61-point reporting grid (10 per decade)
BETA_F6 = 0.0065 * np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])
LAM6 = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])
FAMILIES = {1: (np.array([0.0065]), np.array([0.08])), 6: (BETA_F6, LAM6)}
T_GEN = 4.545e-4                              # msr_1g_baseline 1/(v Sigma_a) [s]
CASE_1G = ROOT / 'configs' / 'cases' / 't1_infinite_medium_1g.yaml'
BAND_90 = (160, 240)                          # binomial 3 sigma of 2000 x 0.10
BAND_99 = (7, 33)                             # binomial 3 sigma of 2000 x 0.01


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# P1 synthetic-export helpers (the module object only: no test names imported)
P1 = _load('_tfm_c_p1_helpers_for_p4', ROOT / 'tests' / 'test_tfm_c_p1.py')


# ===================================================== independent references

def sidak(n, family=0.99):
    return 1.0 - family ** (1.0 / n)


def t2_crit_closed(R, alpha):
    """Critical one-sample T2 on (Re, Im): (R-1)(alpha^(-2/(R-2)) - 1)."""
    return (R - 1) * (alpha ** (-2.0 / (R - 2)) - 1.0)


def t2_sf_closed(t, R):
    """P(T2 > t) = (1 + t/(R-1))^(-(R-2)/2)."""
    return (1.0 + np.asarray(t, dtype=float) / (R - 1)) ** (-(R - 2) / 2.0)


def f2_sf_closed(x, m):
    """P(F(2, m) > x) = (1 + 2x/m)^(-m/2)."""
    return (1.0 + 2.0 * np.asarray(x, dtype=float) / m) ** (-m / 2.0)


def cov2(x):
    """Sample covariance (ddof 1) of complex replicas on (Re, Im): s11, s12,
    s22 arrays over the field."""
    m = x.mean(axis=0)
    xr, xi = (x - m).real, (x - m).imag
    r = x.shape[0]
    return (xr * xr).sum(0) / (r - 1), (xr * xi).sum(0) / (r - 1), (xi * xi).sum(0) / (r - 1)


def quad_inv(s11, s12, s22, d):
    """d^T S^-1 d by the explicit 2 x 2 inverse (d complex = (Re, Im))."""
    dr, di = d.real, d.imag
    return (s22 * dr * dr - 2.0 * s12 * dr * di + s11 * di * di) / (s11 * s22 - s12 * s12)


def t2_direct(x, ref):
    """One-sample Hotelling T2 = d^T (S/R)^-1 d by the direct inverse."""
    s11, s12, s22 = cov2(x)
    return x.shape[0] * quad_inv(s11, s12, s22, x.mean(axis=0) - ref)


def se_complex(x):
    r = x.shape[0]
    return np.sqrt((np.abs(x - x.mean(0)) ** 2).sum(0) / (r - 1)) / np.sqrt(r)


def t2_floor_min_scan(d, s11, s12, s22, b, n_scan=4096):
    """min over complex e, |e| <= b, of (d - e)^T S^-1 (d - e) on (Re, Im),
    S = [[s11, s12], [s12, s22]]: 0 inside the disk; otherwise on the circle
    |e| = b (convex objective, unconstrained minimum e = d outside the disk),
    by a scan of n_scan angles refined by bounded Brent around the three
    best scan points. S^-1 by the explicit 2 x 2 inverse (quad_inv)."""
    from scipy.optimize import minimize_scalar
    if abs(d) <= b:
        return 0.0

    def f(phi):
        return quad_inv(s11, s12, s22, d - b * np.exp(1j * np.asarray(phi)))
    phi = np.linspace(0.0, 2.0 * np.pi, n_scan, endpoint=False)
    vals = f(phi)
    h = 2.0 * np.pi / n_scan
    best = float(vals.min())
    for i in np.argsort(vals)[:3]:
        r = minimize_scalar(lambda p: float(f(p)), bounds=(phi[i] - h, phi[i] + h),
                            method='bounded', options={'xatol': 1e-14, 'maxiter': 500})
        best = min(best, float(r.fun))
    return best


def pk_closed(beta_f, lam, Lambda, omega):
    """{(mode, observable): K} of the six V0 forms, coded from D and N."""
    s = 1j * np.asarray(omega, dtype=float)
    h = beta_f[None, :] * s[:, None] / (lam[None, :] + s[:, None])
    D = s * Lambda + h.sum(axis=1)
    N = 1.0 - h.sum(axis=1)
    return {('source', 'births'): (1 + s * Lambda) / D, ('source', 'production'): 1 / D,
            ('production_scaling', 'births'): N * (1 + s * Lambda) / D,
            ('production_scaling', 'production'): (1 + s * Lambda) / D,
            ('absorption', 'births'): -N / D, ('absorption', 'production'): -1 / D}


def one_bin(beta_f, T=T_GEN, scale=1.0, Ta=2.7e-4):
    """One bin, production per birth w_i w_j x scale (k = scale), w = (1 -
    beta, beta_f); every kernel moment set exponential with mean T (F = 1/(1
    + sT)); one absorption per birth (mean Ta)."""
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = scale * w[:, None, None] * np.ones((1, 1, 1))
    de = nu[..., None] * beta_f
    pm0 = scale * (1.0 - beta_f.sum()) * np.ones((1, 1))
    pm = np.stack([pm0, pm0 * T, 2.0 * pm0 * T * T])
    dm0 = scale * np.ones((1, 1, 1)) * beta_f
    dm = np.stack([dm0, dm0 * T, 2.0 * dm0 * T * T])
    ab = np.zeros((w.size, 3, 1, 1))
    ab[:, 0, 0, 0] = w
    ab[:, 1, 0, 0] = w * Ta
    ab[:, 2, 0, 0] = 2.0 * w * Ta * Ta
    return nu, de, tfm.MomentSet(pm, dm, pm + dm.sum(axis=3)), ab


def random_operator(seed=3, n=4, grouping='pooled', normalization='critical'):
    """A random stationary born-type operator (C = 6, consistent moments)."""
    rng = np.random.default_rng(seed)
    w = np.concatenate([[1.0 - BETA_F6.sum()], BETA_F6])
    nu = w[:, None, None] * rng.uniform(0.2, 1.0, (7, n, n))
    de = nu[..., None] * BETA_F6 * rng.uniform(0.5, 1.5, (7, n, n, 6))
    pr = np.clip(nu - de.sum(axis=3), 0.0, None).sum(axis=0)
    t1 = rng.uniform(2e-4, 8e-4, (n, n))
    pm = np.stack([pr, pr * t1, pr * t1 ** 2 * 2.2])
    dl = de.sum(axis=0)
    dm = np.stack([dl, dl * t1[..., None], dl * t1[..., None] ** 2 * 2.2])
    return tfm.TFMOperator.from_arrays(nu, de, LAM6, tfm.MomentSet(pm, dm, pm + dm.sum(axis=3)),
                                       grouping=grouping, normalization=normalization)


# Coverage fixtures -----------------------------------------------------------

TRUTH = 2.0 - 1.5j
SIG = 0.05


def noisy(kind, R, n, rng):
    """n independent replica sets (R, n) around TRUTH. 'isotropic': complex
    Gaussian; 'phase': Gaussian along the tangent of TRUTH plus a radial
    part 1e-3 of it (linearized phase jitter, ill-conditioned covariance)."""
    if kind == 'isotropic':
        return TRUTH + SIG * (rng.standard_normal((R, n)) + 1j * rng.standard_normal((R, n)))
    u = TRUTH / abs(TRUTH)
    e = 1j * u * rng.standard_normal((R, n)) + 1e-3 * u * rng.standard_normal((R, n))
    return TRUTH + SIG * abs(TRUTH) * e


COVERAGE_SEEDS = {('isotropic', 5): 106, ('isotropic', 10): 111,
                  ('phase', 5): 207, ('phase', 10): 212}


def coverage_set(kind, R):
    rng = np.random.default_rng(COVERAGE_SEEDS[(kind, R)])
    return noisy(kind, R, 2000, rng)


def misses(t2, R):
    return (int((t2 > t2_crit_closed(R, 0.10)).sum()),
            int((t2 > t2_crit_closed(R, 0.01)).sum()))


def within_bands(m90, m99):
    return BAND_90[0] <= m90 <= BAND_90[1] and BAND_99[0] <= m99 <= BAND_99[1]


# ====================================================== critical values, Sidak

def test_sidak_alpha_and_t_against_independent_values():
    for n in (1, 2, 5, 13):
        a = C.sidak_alpha(n)
        assert a == pytest.approx(sidak(n), rel=1e-13)
        assert (1.0 - a) ** n == pytest.approx(0.99, rel=1e-14)       # family-wise 1 %
    assert C.sidak_alpha(1) == pytest.approx(0.01, rel=1e-13)
    # 5 scalars at R = 10: t_{1 - alpha/2, 9} = 4.2941 (card: 4.29)
    a5 = sidak(5)
    assert C.sidak_t(10, 5) == pytest.approx(stats.t.ppf(1.0 - a5 / 2.0, 9), rel=1e-12)
    assert round(C.sidak_t(10, 5), 4) == 4.2941
    assert C.sidak_t(5, 1) == pytest.approx(stats.t.ppf(0.995, 4), rel=1e-12)
    assert C.sidak_t(10, 5, family=0.95) == pytest.approx(
        stats.t.ppf(1.0 - sidak(5, 0.95) / 2.0, 9), rel=1e-12)
    with pytest.raises(ValueError):
        C.sidak_alpha(0)
    with pytest.raises(ValueError):
        C.sidak_t(1, 5)


def test_hotelling_critical_values_from_the_closed_form():
    a13 = sidak(13)
    assert C.hotelling_critical(10, 13) == pytest.approx(t2_crit_closed(10, a13), rel=1e-11)
    assert C.hotelling_critical(5, 13) == pytest.approx(t2_crit_closed(5, a13), rel=1e-11)
    assert round(C.hotelling_critical(10, 13), 3) == 44.979          # card: 45.0
    assert round(C.hotelling_critical(5, 13), 3) == 470.986          # card: 471
    for R in (3, 4, 7, 20, 50):
        for n, fam in ((1, 0.90), (1, 0.99), (13, 0.99), (61, 0.95)):
            assert C.hotelling_critical(R, n, fam) == pytest.approx(
                t2_crit_closed(R, sidak(n, fam)), rel=1e-10)
    # the reference distribution: (2(R-1)/(R-2)) F(2, R-2) (scipy cross-check)
    assert C.hotelling_critical(10, 13) == pytest.approx(
        2 * 9 / 8 * stats.f.isf(a13, 2, 8), rel=1e-12)
    assert C.gate_indices(61).tolist() == list(range(0, 61, 5))
    assert C.gate_indices(61).size == 13
    with pytest.raises(ValueError):
        C.hotelling_critical(2, 13)


# ================================================================ Hotelling T2

def test_hotelling_t2_qr_equals_the_direct_inverse_and_scales_with_cov_scale():
    rng = np.random.default_rng(41)
    R = 10
    # well conditioned, anisotropic and correlated, and the linearized phase case
    x = (rng.normal(size=(R, 400)) + 1j * rng.normal(size=(R, 400)) * 3.0
         + 0.7 * rng.normal(size=(R, 400)))
    ref = 0.1 - 0.2j
    h = C.hotelling_t2(x, ref)
    direct = t2_direct(x, ref)
    assert np.max(np.abs(h['T2'] / direct - 1)) <= 1e-12
    assert np.array_equal(h['d'], x.mean(0) - ref)
    assert h['R'] == R and not h['degenerate'].any()
    # p-value of the F reference = the closed-form tail of T2
    assert np.max(np.abs(h['p_value'] - t2_sf_closed(h['T2'], R))) <= 1e-12
    xp = coverage_set('phase', R)[:, :400]            # cond(S) ~ 1e6
    hp = C.hotelling_t2(xp, TRUTH)
    assert np.max(np.abs(hp['T2'] / t2_direct(xp, TRUTH) - 1)) <= 1e-8
    # cov_scale multiplies S_mean: T2 / cov_scale
    for sc in (R, 1.0 / R, 2.5):
        hs = C.hotelling_t2(x, ref, cov_scale=sc)
        assert np.max(np.abs(hs['T2'] * sc / h['T2'] - 1)) <= 1e-13
        assert hs['cov_scale'] == sc
    # a field of shape (R, 3, 2): per point, reference broadcast
    xf = x[:, :6].reshape(R, 3, 2)
    hf = C.hotelling_t2(xf, np.full((3, 2), ref))
    assert hf['T2'].shape == (3, 2)
    assert np.allclose(hf['T2'].ravel(), direct[:6], rtol=1e-12, atol=0)


def test_hotelling_t2_degenerate_covariance_gives_inf():
    rng = np.random.default_rng(5)
    R = 10
    real_only = (1.0 + 0.01 * rng.normal(size=(R, 2))).astype(complex)    # rank 1 on (Re, Im)
    line = (1 + 1j) * rng.normal(size=(R, 2))                              # collinear Re = Im
    same = np.full((R, 2), 0.3 + 0.4j)                                     # zero covariance
    for x, ref in ((real_only, 0.0), (real_only, 1.0), (line, 0.0), (same, 0.3 + 0.4j),
                   (same, 1.0)):
        h = C.hotelling_t2(x, ref)
        assert np.all(np.isinf(h['T2'])) and np.all(h['degenerate'])
        assert np.all(h['p_value'] == 0.0)
    # a degenerate point fails the band rule and is counted
    x = rng.normal(size=(R, 61, 1, 1)) + 1j * rng.normal(size=(R, 61, 1, 1))
    x[:, 10, 0, 0] = x[:, 10, 0, 0].real
    hb = C.hotelling_band(x, np.zeros((61, 1, 1)), W61, shape_source='own')
    assert hb['n_degenerate'] == 1 and not hb['pass']
    with pytest.raises(ValueError):
        C.hotelling_t2(x[:2], 0.0)                     # R >= 3
    bad = x.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(TFMDataError):
        C.hotelling_t2(bad, 0.0)


# ========================================================= coverage and KS

@pytest.mark.parametrize('kind', ['isotropic', 'phase'])
@pytest.mark.parametrize('R', [5, 10])
def test_hotelling_coverage_90_99_within_binomial_bands_and_ks(kind, R):
    x = coverage_set(kind, R)
    t2 = C.hotelling_t2(x, TRUTH)['T2']
    m90, m99 = misses(t2, R)
    assert BAND_90[0] <= m90 <= BAND_90[1], (m90, m99)
    assert BAND_99[0] <= m99 <= BAND_99[1], (m90, m99)
    # the package's critical values give the same counts
    assert int((t2 > C.hotelling_critical(R, 1, 0.90)).sum()) == m90
    assert int((t2 > C.hotelling_critical(R, 1, 0.99)).sum()) == m99
    # KS of T2 against its reference distribution (closed-form CDF)
    p = stats.kstest(t2, lambda t: 1.0 - t2_sf_closed(t, R)).pvalue
    assert p >= 1e-3
    # and the package's p-values are uniform under the null (same KS)
    pv = C.hotelling_t2(x, TRUTH)['p_value']
    assert stats.kstest(pv, 'uniform').pvalue >= 1e-3


@pytest.mark.parametrize('kind', ['isotropic', 'phase'])
@pytest.mark.parametrize('R', [5, 10])
def test_misscaled_covariance_fails_the_coverage_test_in_both_directions(kind, R):
    x = coverage_set(kind, R)
    # S instead of S/R (cov_scale = R): far too few misses
    m90, m99 = misses(C.hotelling_t2(x, TRUTH, cov_scale=R)['T2'], R)
    assert not within_bands(m90, m99) and m90 < BAND_90[0], (m90, m99)
    # S/R^2 (cov_scale = 1/R): far too many misses
    m90, m99 = misses(C.hotelling_t2(x, TRUTH, cov_scale=1.0 / R)['T2'], R)
    assert not within_bands(m90, m99) and m90 > BAND_90[1], (m90, m99)
    # a mean shifted by one replica sd also fails (too many misses)
    m90, m99 = misses(C.hotelling_t2(x, TRUTH + SIG * abs(TRUTH) * 1j * TRUTH / abs(TRUTH)
                                     )['T2'], R)
    assert m90 > BAND_90[1], (m90, m99)


def test_scalar_sidak_family_coverage_and_the_unadjusted_t_fails():
    """5 scalars at R = 10 against their exact values, 2000 families: the
    family-wise failure count of the Sidak t lies in the binomial 3-sigma
    band of 1 % (7-33); the per-scalar 1 % t (no Sidak adjustment) gives
    about 4.9 % and leaves the band."""
    rng = np.random.default_rng(8)
    nfam, R = 2000, 10
    sd = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    vals = 10.0 + sd[None, :, None] * rng.standard_normal((nfam, 5, R))
    t_unadj = stats.t.ppf(0.995, R - 1)
    fail_sidak = fail_unadj = 0
    for fam in vals:
        res = [C.scalar_mc_vs_exact(v, 10.0, n_scalars=5) for v in fam]
        fail_sidak += not all(r['pass'] for r in res)
        fail_unadj += any(abs(r['t']) > t_unadj for r in res)
    assert BAND_99[0] <= fail_sidak <= BAND_99[1], fail_sidak
    assert fail_unadj > BAND_99[1], fail_unadj


# =================================================================== scalars

def _centered(R, rng):
    z = rng.normal(size=R)
    z = z - z.mean()
    return z / z.std(ddof=1)                      # mean 0, sd 1 (ddof 1)


def test_scalar_mc_vs_exact_rule_and_record():
    rng = np.random.default_rng(2)
    R, exact = 10, 3.0
    z = _centered(R, rng)
    tc = stats.t.ppf(1.0 - sidak(5) / 2.0, R - 1)
    for f, ok in ((1.0 - 1e-7, True), (1.0 + 1e-7, False)):
        for sgn in (1.0, -1.0):
            v = exact + 0.2 * z + sgn * f * tc * 0.2 / np.sqrt(R)
            r = C.scalar_mc_vs_exact(v, exact, n_scalars=5, name='beta')
            assert r['pass'] is ok
            assert r['t'] == pytest.approx(sgn * f * tc, rel=1e-9)
            assert r['t_critical'] == pytest.approx(tc, rel=1e-12)
            assert r['se'] == pytest.approx(0.2 / np.sqrt(R), rel=1e-12)
            assert r['sd'] == pytest.approx(0.2, rel=1e-12)
            assert r['R'] == R and r['dof'] == R - 1 and r['n_scalars'] == 5
            assert r['alpha_per_scalar'] == pytest.approx(sidak(5), rel=1e-13)
            assert r['value'] == pytest.approx(v.mean(), rel=1e-15)
            assert r['difference'] == pytest.approx(v.mean() - exact, rel=1e-12)
    # zero spread: an exact match passes (t = 0), any difference fails (t = inf)
    assert C.scalar_mc_vs_exact(np.full(4, 2.0), 2.0, n_scalars=1)['pass']
    r = C.scalar_mc_vs_exact(np.full(4, 2.0), 2.5, n_scalars=1)
    assert not r['pass'] and np.isinf(r['t'])
    with pytest.raises(TFMDataError):
        C.scalar_mc_vs_exact([1.0, np.nan, 2.0], 1.0, n_scalars=1)


def test_scalar_mc_vs_mc_unpaired_two_sigma_with_paired_reported():
    rng = np.random.default_rng(3)
    R = 10
    za, zb = _centered(R, rng), _centered(R, rng)
    sa, sb = 0.3 / np.sqrt(R), 0.4 / np.sqrt(R)           # se of each side
    sig = np.hypot(sa, sb)
    for f, ok in ((1.0 - 1e-7, True), (1.0 + 1e-7, False)):
        a = 5.0 + 0.3 * za + 2.0 * f * sig
        b = 5.0 + 0.4 * zb
        r = C.scalar_mc_vs_mc(a, b)
        assert r['pass'] is ok
        assert r['sigma'] == pytest.approx(sig, rel=1e-12)
        assert r['z'] == pytest.approx(2.0 * f, rel=1e-9)
        assert r['k'] == 2.0
        p = r['paired']
        assert p['defined']
        dif = a - b
        assert p['mean'] == pytest.approx(dif.mean(), rel=1e-12)
        assert p['se'] == pytest.approx(dif.std(ddof=1) / np.sqrt(R), rel=1e-12)
        assert p['z'] == pytest.approx(dif.mean() / (dif.std(ddof=1) / np.sqrt(R)), rel=1e-12)
    # correlated replicas: the unpaired gate passes, the paired z is reported large
    x = rng.normal(size=R)
    y = x + 0.01 * rng.normal(size=R) + 0.05
    r = C.scalar_mc_vs_mc(x, y)
    assert r['pass'] and abs(r['paired']['z']) > 5
    # the paired statistic is undefined (with the reason) unless the replicas pair
    assert C.scalar_mc_vs_mc(x, y[:-1])['paired'] == {'defined': False,
                                                      'reason': 'replica counts differ (10 vs 9)'}
    lab = [f's{i}' for i in range(R)]
    assert not C.scalar_mc_vs_mc(x, y, labels_a=lab)['paired']['defined']
    assert not C.scalar_mc_vs_mc(x, y, labels_a=lab, labels_b=lab[::-1])['paired']['defined']
    assert C.scalar_mc_vs_mc(x, y, labels_a=lab, labels_b=list(lab))['paired']['defined']
    with pytest.raises(ValueError):
        C.scalar_mc_vs_mc([1.0], [1.0, 2.0])


# ============================================================ field statistics

def test_field_stats_definitions():
    rng = np.random.default_rng(13)
    R = 7
    k = (1.0 + 0.1 * rng.normal(size=(R, 5, 2, 3))) * np.exp(1j * 0.05 * rng.normal(
        size=(R, 5, 2, 3))) * (-1.0 + 0.2j)
    fs = U.field_stats(k)
    m = k.mean(axis=0)
    sd = np.sqrt((np.abs(k - m) ** 2).sum(0) / (R - 1))
    assert fs.R == R and fs.dof == R - 1
    assert np.allclose(fs.mean, m, rtol=1e-15, atol=0)
    assert np.allclose(fs.sd, sd, rtol=1e-13, atol=0)
    assert np.allclose(fs.se, sd / np.sqrt(R), rtol=1e-13, atol=0)
    # cov_mean: numpy's sample covariance of (Re, Im) / R; se = sqrt(trace)
    for idx in [(0, 0, 0), (3, 1, 2), (4, 0, 1)]:
        c = np.cov(np.stack([k[(slice(None),) + idx].real, k[(slice(None),) + idx].imag]))
        assert np.allclose(fs.cov_mean[idx], c / R, rtol=1e-12, atol=0)
        assert np.allclose(fs.cov[idx], c, rtol=1e-12, atol=0)
    assert np.allclose(np.sqrt(np.trace(fs.cov_mean, axis1=-2, axis2=-1)), fs.se, rtol=1e-12)
    # gain sd = sd(ln|K_r|), phase sd = sd(arg(K_r / mean)) (the ratio: the
    # reference at -1 + 0.2j sits near the branch cut, no wrapped differences)
    assert np.allclose(fs.gain_sd, np.log(np.abs(k)).std(axis=0, ddof=1), rtol=1e-12)
    ph = np.angle(k / m)
    assert np.allclose(fs.phase_sd, ph.std(axis=0, ddof=1), rtol=1e-12)
    assert np.all(fs.phase_sd < 0.2)
    assert np.allclose(fs.gain_se, fs.gain_sd / np.sqrt(R), rtol=1e-15)
    assert np.allclose(fs.phase_se, fs.phase_sd / np.sqrt(R), rtol=1e-15)
    assert np.allclose(fs.rel_se, fs.se / np.abs(m), rtol=1e-15)
    # a branch-cut field: replicas on both sides of -1
    kc = -1.0 + 1e-3j * np.array([1.0, -1.0, 2.0, -2.0])
    assert U.field_stats(kc).phase_sd == pytest.approx(
        np.angle(kc / kc.mean()).std(ddof=1), rel=1e-12)
    assert U.field_stats(kc).phase_sd < 3e-3
    # zero replicas: gain and phase undefined (NaN), the rest defined
    kz = k.copy()
    kz[2, 1, 0, 0] = 0.0
    fz = U.field_stats(kz)
    assert np.isnan(fz.gain_sd[1, 0, 0]) and np.isnan(fz.phase_sd[1, 0, 0])
    assert np.isfinite(fz.se[1, 0, 0])
    assert fz.record()['n_gain_phase_undefined'] == 1
    with pytest.raises(ValueError):
        U.field_stats(k[:1])
    kn = k.copy()
    kn[0, 0, 0, 0] = np.inf
    with pytest.raises(TFMDataError):
        U.field_stats(kn)


def test_scalar_stats():
    v = np.array([1.0, 2.0, 4.0, 7.0])
    s = U.scalar_stats(v)
    assert s['R'] == 4 and s['dof'] == 3
    assert s['mean'] == pytest.approx(3.5, rel=1e-15)
    assert s['sd'] == pytest.approx(np.sqrt(((v - 3.5) ** 2).sum() / 3), rel=1e-14)
    assert s['se'] == pytest.approx(s['sd'] / 2.0, rel=1e-15)
    assert s['values'] == v.tolist()
    with pytest.raises(TFMDataError):
        U.scalar_stats([])
    with pytest.raises(TFMDataError):
        U.scalar_stats([1.0, np.nan])


# ======================================================= jackknife and bias

def test_jackknife_of_a_linear_estimator_is_exact():
    """theta = the mean: no bias, the jackknife estimate is the mean, and
    its covariance is the sample covariance / R (complex: 2 x 2 on (Re,
    Im))."""
    rng = np.random.default_rng(17)
    R = 6
    z = rng.normal(size=(R, 4)) + 1j * rng.normal(size=(R, 4))
    full = z.mean(axis=0)
    loo = np.stack([(z.sum(axis=0) - z[j]) / (R - 1) for j in range(R)])
    jk = U.jackknife(full, loo)
    assert jk['R'] == R
    assert np.max(np.abs(jk['bias'])) <= 1e-14
    assert np.allclose(jk['estimate'], full, rtol=0, atol=1e-14)
    for i in range(4):
        c = np.cov(np.stack([z[:, i].real, z[:, i].imag])) / R
        assert np.allclose(jk['cov'][i], c, rtol=1e-12, atol=1e-16)
    assert np.allclose(jk['se'], se_complex(z), rtol=1e-12)
    # real estimator: the variance and se of the mean
    xr = rng.normal(size=R)
    jr = U.jackknife(xr.mean(), np.array([(xr.sum() - xr[j]) / (R - 1) for j in range(R)]))
    assert jr['cov'] == pytest.approx(xr.var(ddof=1) / R, rel=1e-12)
    assert jr['se'] == pytest.approx(xr.std(ddof=1) / np.sqrt(R), rel=1e-12)
    # the definitions on a nonlinear case: bias = (R-1)(mean_loo - full)
    loo2 = rng.normal(size=(R, 3))
    j2 = U.jackknife(np.array([0.1, 0.2, 0.3]), loo2)
    lm = loo2.mean(axis=0)
    assert np.allclose(j2['bias'], (R - 1) * (lm - [0.1, 0.2, 0.3]), rtol=1e-14)
    assert np.allclose(j2['estimate'], np.array([0.1, 0.2, 0.3]) - j2['bias'], rtol=1e-14)
    assert np.allclose(j2['cov'], (R - 1) / R * ((loo2 - lm) ** 2).sum(axis=0), rtol=1e-14)
    with pytest.raises(ValueError):
        U.jackknife(np.zeros(2), loo2)


def test_pooled_bias_is_about_R_times_smaller_and_the_jackknife_removes_it():
    """Known truth theta = E[a]/E[b] = 2, R = 10 replicas of n = 20 histories
    each, 40000 independent replica sets. The expectations are exact
    (inverse-gamma means): replica mean 2 + 2/9, pooled-matrix (ratio of
    the pooled means) 2 + 2/99, jackknife of the pooled estimate over its
    LOO pools 2 - 2.27e-4. Each assertion holds within 4 Monte Carlo
    standard errors."""
    rng = np.random.default_rng(11)
    trials, R, n = 40000, 10, 20
    a = rng.gamma(2.0, 1.0, size=(R, trials, n)).mean(axis=2)
    b = rng.gamma(0.5, 2.0, size=(R, trials, n)).mean(axis=2)
    mean_est = (a / b).mean(axis=0)
    pooled = a.mean(axis=0) / b.mean(axis=0)
    loo = np.stack([(a.sum(0) - a[j]) / (b.sum(0) - b[j]) for j in range(R)])
    jk = U.jackknife(pooled, loo)
    e_mean, e_pool = 2.0 / 9.0, 2.0 / 99.0
    e_jk = 2.0 * (10 * 100 / 99 - 9 * 90 / 89) - 2.0
    for est, want in ((mean_est, e_mean), (pooled, e_pool), (jk['estimate'], e_jk)):
        se = est.std() / np.sqrt(trials)
        assert abs(est.mean() - 2.0 - want) <= 4 * se, (est.mean() - 2.0, want, se)
    assert e_mean / e_pool == pytest.approx(11.0)            # "about R times smaller"
    # the jackknife bias estimate is the pooled bias (low-noise: paired)
    assert np.mean(jk['bias']) == pytest.approx(e_pool - e_jk, rel=0.05)
    # the jackknife se estimates the spread of the pooled estimate
    assert np.mean(jk['se']) == pytest.approx(pooled.std(), rel=0.1)
    # bias flag: |pooled - mean| > se of the replica mean, elementwise and strict
    se_mean = (a / b).std(axis=0, ddof=1) / np.sqrt(R)
    flag = U.bias_flag(pooled, mean_est, se_mean)
    assert np.array_equal(flag, np.abs(pooled - mean_est) > se_mean)
    assert not U.bias_flag(1.0, 0.5, 0.5) and U.bias_flag(1.0, 0.5, 0.4999)
    assert U.bias_flag(1.0 + 1j, 1.0, 0.99) and not U.bias_flag(1.0 + 1j, 1.0, 1.0)


# ===================================================== kernel_uncertainty

def _replica_kernels(K, K_pooled, K_loo, shape_source='own', scalars=None):
    R = K.shape[0]
    return U.ReplicaKernels(np.logspace(-2, 4, K.shape[1]), [f'r{i}' for i in range(R)],
                            ['births', 'production'], ['source', 'nu'], K, K_pooled, K_loo,
                            scalars or {}, {'shape_source': shape_source, 'mesh': 'A'}, {}, 3e-15)


def test_kernel_uncertainty_record_bias_flag_jackknife_and_excluded():
    rng = np.random.default_rng(23)
    R, nw = 5, 7
    K = (1.0 + 0.02 * (rng.normal(size=(R, nw, 2, 2)) + 1j * rng.normal(size=(R, nw, 2, 2)))) \
        * (-2.0 + 1.0j)
    m = K.mean(axis=0)
    se = se_complex(K)
    # pooled: mean + 1.5 se at two points (flagged), + 0.5 se elsewhere (not flagged)
    Kp = m + 0.5 * se
    Kp[2, 0, 1] = m[2, 0, 1] + 1.5j * se[2, 0, 1]
    Kp[5, 1, 0] = m[5, 1, 0] - 1.5 * se[5, 1, 0]
    Kl = Kp[None] + 0.01 * rng.normal(size=(R, nw, 2, 2))
    sc = {'k': {'replicas': np.array([1.0, 1.1, 0.9, 1.05, 0.95]), 'pooled': 1.2,
                'loo': np.array([1.0, 1.01, 0.99, 1.0, 1.0])},
          'beta': {'replicas': np.array([0.007, 0.0071, 0.0069, 0.007, 0.007]), 'pooled': 0.007,
                   'loo': None},
          'skipped': {'replicas': np.array([1.0, np.nan, 1.0, 1.0, 1.0]), 'pooled': None,
                      'loo': None}}
    out = U.kernel_uncertainty(_replica_kernels(K, Kp, Kl, 'own', sc))
    rec, arr = out['record'], out['arrays']
    # the point estimate is the replica mean; sigma is the replica scatter only
    assert np.array_equal(arr['K_mean'], U.field_stats(K).mean)
    assert np.allclose(arr['K_mean'], m, rtol=1e-15, atol=0)
    assert np.allclose(arr['K_se'], se, rtol=1e-13)
    assert rec['R'] == R and rec['dof'] == R - 1
    assert 'replica mean' in rec['point_estimate']
    flag = arr['K_bias_flag']
    assert flag.sum() == 2 and flag[2, 0, 1] and flag[5, 1, 0]
    assert rec['pooled']['n_flagged'] == 2 and rec['pooled']['n_points'] == K[0].size
    assert np.allclose(arr['K_pooled_minus_mean_over_se'], np.abs(Kp - m) / se, rtol=1e-12)
    assert rec['pooled']['max_pooled_minus_mean_over_se'] == pytest.approx(1.5, rel=1e-9)
    jk = U.jackknife(Kp, Kl)
    assert np.array_equal(arr['K_jackknife'], jk['estimate'])
    assert np.array_equal(arr['K_jackknife_se'], jk['se'])
    assert np.array_equal(arr['K_loo'], Kl)
    ratio = jk['se'] / se
    jr = rec['jackknife']['se_ratio_jackknife_over_replica']
    assert jr['min'] == pytest.approx(ratio.min(), rel=1e-12)
    assert jr['median'] == pytest.approx(np.median(ratio), rel=1e-12)
    assert jr['max'] == pytest.approx(ratio.max(), rel=1e-12)
    assert rec['jackknife']['max_abs_bias_over_se'] == pytest.approx(
        np.max(np.abs(jk['bias']) / se), rel=1e-12)
    # the jackknife and pooled spreads are reported, never folded into the se
    assert np.allclose(arr['K_se'], se, rtol=1e-13)
    # scalars: replica stats, bias flag, jackknife; non-finite replicas skipped
    k = rec['scalars']['k']
    st = U.scalar_stats(sc['k']['replicas'])
    assert k['replicas']['mean'] == st['mean'] and k['pooled'] == 1.2
    assert k['bias_flag'] is (abs(1.2 - st['mean']) > st['se'])
    assert k['bias_flag'] is True
    jks = U.jackknife(np.float64(1.2), sc['k']['loo'])
    assert k['jackknife']['estimate'] == pytest.approx(float(jks['estimate']), rel=1e-15)
    assert rec['scalars']['beta']['bias_flag'] is False and 'jackknife' not in \
        rec['scalars']['beta']
    assert 'skipped' not in rec['scalars']
    # EXCLUDED: the six systematic terms, never propagated
    terms = {e['term'] for e in rec['excluded']}
    assert terms == {'per_element_std', 'binned_kernel', 'mesh', 'kernel_form',
                     'kernel_shape_source', 'nuclear_data'}
    assert terms == set(U.EXCLUDED_TERMS)
    assert rec['per_element_std_propagated'] is False
    binned = next(e for e in rec['excluded'] if e['term'] == 'binned_kernel')
    assert 'tilt' in binned['treatment'] and 'shift' in binned['treatment']
    assert 'own' in rec['shape_noise']
    # pooled shapes: the replica covariance leaves out shape noise (stated)
    outp = U.kernel_uncertainty(_replica_kernels(K, Kp, Kl, 'pooled'))
    assert 'jackknife' in outp['record']['shape_noise']
    assert np.array_equal(outp['arrays']['K_se'], out['arrays']['K_se'])
    # without pooled / LOO estimates: neither section
    out0 = U.kernel_uncertainty(_replica_kernels(K, None, None))
    assert 'pooled' not in out0['record'] and 'jackknife' not in out0['record']
    assert np.array_equal(out0['arrays']['K_se'], out['arrays']['K_se'])


def test_systematic_spread_abs_max_denominators_and_never_in_sigma():
    rng = np.random.default_rng(29)
    nw = 13
    w = np.logspace(-2, 4, nw)
    ref = -(1.0 + w)[:, None, None] * np.arange(1.0, 7.0).reshape(1, 2, 3)   # all negative
    v1 = ref * (1.0 + 0.01 * rng.normal(size=ref.shape))
    v2 = ref.copy()
    v2[7, 1, 2] *= 1.05                                 # the abs-max element of that omega
    out = U.systematic_spread({'two_moment': ref, 'gamma': v1, 'binned': v2}, omega=w,
                              bands=C.DEFAULT_BANDS)
    assert out['reference'] == 'two_moment' and out['folded_into_sigma'] is False
    den = np.abs(ref).reshape(nw, -1).max(axis=1)
    d1 = np.abs(v1 - ref).reshape(nw, -1).max(axis=1) / den
    d2 = np.abs(v2 - ref).reshape(nw, -1).max(axis=1) / den
    assert np.allclose(out['variants']['gamma']['per_omega_rel_absmax'], d1, rtol=1e-14)
    assert out['variants']['binned']['max_rel_absmax'] == pytest.approx(0.05, rel=1e-12)
    assert out['variants']['binned']['argmax_omega_index'] == 7
    assert out['variants']['two_moment']['max_rel_absmax'] == 0.0
    spread = np.max([d1, d2, np.zeros(nw)], axis=0) - np.min([d1, d2, np.zeros(nw)], axis=0)
    assert np.allclose(out['spread_per_omega'], spread, rtol=1e-14)
    assert out['spread_max'] == pytest.approx(spread.max(), rel=1e-14)
    for lab, lo, hi in C.DEFAULT_BANDS:
        mk = (w >= lo) & (w <= hi)
        assert out['variants']['gamma']['bands'][lab] == pytest.approx(d1[mk].max(), rel=1e-14)
    # an explicit reference variant
    o2 = U.systematic_spread({'a': v1, 'b': ref}, reference='b')
    assert o2['reference'] == 'b' and np.allclose(
        o2['variants']['a']['per_omega_rel_absmax'], d1, rtol=1e-14)
    zero = ref.copy()
    zero[3] = 0.0
    with pytest.raises(TFMDataError):
        U.systematic_spread({'z': zero, 'v': v1})
    with pytest.raises(ValueError):
        U.systematic_spread({'a': ref, 'b': ref[:-1]})
    with pytest.raises(ValueError):
        U.systematic_spread({})


# ============================================ replica_kernels: pooling and LOO

NB, NC = 3, 2                            # bins, families of the injected replica inputs
SPARSE = (1, 2)                          # (dest, born) prompt element dominated by replica 0
SPARSE_A = (1e-9, 1.1e-9, 1.3e-9)        # its M0 in replicas 1..3 (replica 0: 1.0)
SPARSE_T = (3e-4, 1e-4)                  # mean time: replica 0 (c2 = 1), others (c2 = 0)


class _FakeDS:
    def __init__(self, label):
        self.label = label


def _replica_input(j, rng, mesh='A'):
    """Operator data inputs of one synthetic replica (heterogeneous
    production, moments and decay constants)."""
    nt = NC + 1
    beta_f = np.array([0.0025, 0.004]) * rng.uniform(0.9, 1.1, NC)
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = w[:, None, None] * rng.uniform(0.3, 1.0, (nt, NB, NB))
    de = nu[..., None] * beta_f * rng.uniform(0.8, 1.2, (nt, NB, NB, NC))
    pr = np.clip(nu - de.sum(axis=3), 0.0, None).sum(axis=0)
    dl = de.sum(axis=0)
    t = rng.uniform(2e-4, 6e-4, (NB, NB))
    c2 = rng.uniform(0.3, 2.0, (NB, NB))
    pm = np.stack([pr, pr * t, pr * t * t * (1.0 + c2)])
    td = rng.uniform(2e-4, 6e-4, (NB, NB, NC))
    dm = np.stack([dl, dl * td, dl * td * td * 2.0])
    d, b = SPARSE
    if j == 0:
        pm[:, d, b] = [1.0, SPARSE_T[0], 2.0 * SPARSE_T[0] ** 2]
    else:
        a = SPARSE_A[j - 1]
        pm[:, d, b] = [a, a * SPARSE_T[1], a * SPARSE_T[1] ** 2]
    total = pm + dm.sum(axis=3)
    lam = np.array([0.08, 1.2]) * rng.uniform(0.95, 1.05, NC)
    dg = rng.uniform(0.5, 1.5, NC) * beta_f
    return {'nu_bt': nu, 'de_bt': de, 'lam': lam,
            'moments': tfm.MomentSet(pm, dm, total, 'tallied', None),
            'rows': tfm.moment_rows(total, dm.sum(axis=2)), 'fixed_source': None,
            'typeblind': False, 'absorption': None, 'mesh_key': mesh,
            'provenance': {'replica': j}, 'decay_rate': lam * dg, 'delayed_global': dg}


def _pool(inps):
    """The pooled-matrix inputs of a set of replicas, re-summed in order."""
    def mean(get):
        s = None
        for i in inps:
            s = np.array(get(i), dtype=float) if s is None else s + get(i)
        return s / len(inps)

    def ssum(get):
        s = None
        for i in inps:
            s = np.array(get(i), dtype=float) if s is None else s + get(i)
        return s
    mom = tfm.MomentSet(mean(lambda i: i['moments'].prompt), mean(lambda i: i['moments'].delayed),
                        mean(lambda i: i['moments'].total), 'tallied', None)
    return {'nu_bt': mean(lambda i: i['nu_bt']), 'de_bt': mean(lambda i: i['de_bt']),
            'lam': ssum(lambda i: i['decay_rate']) / ssum(lambda i: i['delayed_global']),
            'moments': mom, 'rows': mean(lambda i: i['rows'])}


def _solve_inputs(inp, omega, modes, dets, shape_moments=None):
    op = tfm.TFMOperator.from_arrays(inp['nu_bt'], inp['de_bt'], inp['lam'], inp['moments'],
                                     rows=inp['rows'], shape_moments=shape_moments,
                                     grouping='pooled')
    return op, tfm.solve(op, omega, modes, dets)


@pytest.fixture
def injected_replicas(monkeypatch):
    """Four heterogeneous replicas injected through operator_inputs (the
    export reading is covered by the synthetic-export tests below)."""
    rng = np.random.default_rng(31)
    inps = [_replica_input(j, rng) for j in range(4)]
    labels = [f'seed{j + 1}' for j in range(4)]
    table = dict(zip(labels, inps))
    calls = []

    def fake(ds, mesh='A', *, binding=None, allow_typeblind=False):
        calls.append(ds.label)
        return table[ds.label]
    monkeypatch.setattr(tfm_op, 'operator_inputs', fake)
    monkeypatch.setattr(U, 'operator_inputs', fake, raising=False)
    return [_FakeDS(lab) for lab in labels], inps, calls


def test_sparse_element_precondition_subtraction_would_give_negative_c2():
    """The LOO pool without replica 0 by subtraction from the full sum: c2 <
    -64 eps on the sparse element (a refused element); re-summed: a pure
    delay (|c2| <= 64 eps)."""
    rng = np.random.default_rng(31)
    inps = [_replica_input(j, rng) for j in range(4)]
    d, b = SPARSE
    x = [i['moments'].prompt[:, d, b] for i in inps]
    full = x[0].copy()
    for v in x[1:]:
        full = full + v
    sub = (full - x[0]) / 3
    res = (x[1] + x[2] + x[3]) / 3

    def c2(m):
        return m[0] * m[2] / m[1] ** 2 - 1.0
    assert c2(sub) < -64 * EPS
    assert abs(c2(res)) <= 64 * EPS


@pytest.mark.parametrize('shape_source', ['own', 'pooled'])
def test_replica_kernels_pooled_and_loo_operators_are_resummed_pools(injected_replicas,
                                                                     shape_source):
    dss, inps, calls = injected_replicas
    w = np.logspace(-2, 4, 7)
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    rk = U.replica_kernels(dss, 'A', w, modes, dets, shape_source=shape_source)
    assert rk.R == 4 and rk.labels == [ds.label for ds in dss]
    assert rk.K.shape == (4, 7, 2, 2) and rk.K_loo.shape == (4, 7, 2, 2)
    assert rk.config['shape_source'] == shape_source
    pooled = _pool(inps)
    shapes = pooled['moments'] if shape_source == 'pooled' else None
    # each replica: its own operator (own k, Perron vectors, element means)
    ks = []
    for j, inp in enumerate(inps):
        op, resp = _solve_inputs(inp, w, modes, dets, shape_moments=shapes)
        assert np.max(np.abs(rk.K[j] - resp.K)) <= 1e-12 * np.abs(resp.K).max()
        ks.append(op.k)
        assert op.shape_source == shape_source
    assert np.allclose(rk.scalars['k']['replicas'], ks, rtol=1e-13)
    # the pooled-matrix estimate: replica-mean matrices, own (= pooled) shapes,
    # decay constants sum decay_rate / sum delayed production
    opp, rp = _solve_inputs(pooled, w, modes, dets)
    assert np.max(np.abs(rk.K_pooled - rp.K)) <= 1e-12 * np.abs(rp.K).max()
    assert rk.scalars['k']['pooled'] == pytest.approx(opp.k, rel=1e-13)
    # the mean of the replica decay constants is a different (wrong) pool
    lam_mean = np.mean([i['lam'] for i in inps], axis=0)
    assert np.max(np.abs(pooled['lam'] / lam_mean - 1)) > 1e-3
    _, rw = _solve_inputs(dict(pooled, lam=lam_mean), w, modes, dets)
    assert np.max(np.abs(rk.K_pooled - rw.K)) > 1e-6 * np.abs(rw.K).max()
    # the leave-one-out pools: the other replicas re-summed in order
    for j in range(4):
        opl, rl = _solve_inputs(_pool([inps[i] for i in range(4) if i != j]), w, modes, dets)
        assert np.max(np.abs(rk.K_loo[j] - rl.K)) <= 1e-12 * np.abs(rl.K).max()
        assert rk.scalars['k']['loo'][j] == pytest.approx(opl.k, rel=1e-13)
    assert rk.records['loo']['seed1']['provenance']['left_out'] == 'seed1'
    assert rk.records['pooled']['provenance']['pooled_replicas'] == rk.labels
    # shape noise: own and pooled shapes give different replica kernels
    # (pooled shapes are common to every replica)
    if shape_source == 'pooled':
        _, own0 = _solve_inputs(inps[0], w, modes, dets)
        assert np.max(np.abs(rk.K[0] - own0.K)) > 1e-8 * np.abs(own0.K).max()
    # the uncertainty record of a real driver result
    u = U.kernel_uncertainty(rk)
    assert np.allclose(u['arrays']['K_mean'], rk.K.mean(axis=0), rtol=1e-14, atol=0)
    assert np.array_equal(u['arrays']['K_jackknife'], U.jackknife(rk.K_pooled, rk.K_loo)[
        'estimate'])


def test_replica_kernels_without_pooled_and_loo_and_refusals(injected_replicas, monkeypatch):
    dss, inps, calls = injected_replicas
    w = np.array([1.0, 100.0])
    rk = U.replica_kernels(dss, 'A', w, shape_source='own', pooled_estimate=False, loo=False)
    assert rk.K_pooled is None and rk.K_loo is None
    assert rk.scalars['k']['pooled'] is None and rk.scalars['k']['loo'] is None
    with pytest.raises(ValueError):
        U.replica_kernels(dss[:1], 'A', w)
    with pytest.raises(ValueError):
        U.replica_kernels(dss, 'A', w, shape_source='mixed')
    with pytest.raises(TFMDataError):
        U.replica_kernels([dss[0], dss[1], _FakeDS('seed1')], 'A', w)
    with pytest.raises(ValueError):
        U.replica_kernels(dss, 'A', np.array([0.0, 1.0]))          # omega > 0 only
    # replicas of different kinds do not pool
    odd = dict(inps[2], mesh_key='R1')
    table = dict(zip([d.label for d in dss], [inps[0], inps[1], odd, inps[3]]))
    fake = lambda ds, mesh='A', **kw: table[ds.label]                       # noqa: E731
    monkeypatch.setattr(tfm_op, 'operator_inputs', fake)
    monkeypatch.setattr(U, 'operator_inputs', fake, raising=False)
    with pytest.raises(TFMDataError, match='cannot pool'):
        U.replica_kernels(dss, 'A', w)


# R1-like replicas: delayed moments derived as total - prompt (shared by the
# families). One element's delayed part is a near-pure delay buried under its
# prompt part: its cancellation factor kappa ~ 1.5e4 sets the pure-delay
# threshold tau = 64 eps kappa = 2.1e-10, and its c2 ~ -2e-11 lies inside it
# but below the threshold of directly tallied moments (64 eps = 1.4e-14)
DK = (0, 1)                              # (dest, born) of the near-cancelling element
DK_PROMPT, DK_DELAYED, DK_T, DK_C2 = 1.0, 1e-4, 4e-4, -2.0e-11


def _derive(total, prompt):
    """Derived delayed moments clip(total - prompt, 0) and their per-element
    cancellation factor kappa = max over the moments of total / derived
    (>= 1; 1 where nothing is derived), as the kernels module defines tau."""
    d = np.clip(total - prompt, 0.0, None)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(d > 0, total / np.where(d > 0, d, 1.0), 1.0)
    return d, np.maximum(ratio.max(axis=0), 1.0)


def _derived_replica_input(j, rng):
    inp = _replica_input(j, rng)
    m = inp['moments']
    pm, dm = m.prompt.copy(), m.delayed.sum(axis=3)
    d, b = DK
    pm[:, d, b] = [DK_PROMPT, DK_PROMPT * DK_T, 1.5 * DK_PROMPT * DK_T ** 2]
    dm[:, d, b] = [DK_DELAYED, DK_DELAYED * DK_T, DK_DELAYED * DK_T ** 2 * (1.0 + DK_C2)]
    total = pm + dm
    dl, kap = _derive(total, pm)
    return dict(inp, moments=tfm.MomentSet(pm, dl, total, 'derived', kap),
                rows=tfm.moment_rows(total, m.delayed.sum(axis=2)))


def _c2(m):
    return m[0] * m[2] / m[1] ** 2 - 1.0


@pytest.mark.parametrize('shape_source', ['own', 'pooled'])
def test_replica_kernels_pool_derived_delayed_moments_with_their_kappa(monkeypatch,
                                                                       shape_source):
    """REV-d7b01d8-01. The pooled (and leave-one-out) operators of derived
    delayed moments re-derive them from the pooled total and prompt, with
    the pooled cancellation factor kappa. The near-cancelling element is a
    pure delay only with that kappa; with tau = 64 eps (no kappa) the same
    pooled moments are refused."""
    rng = np.random.default_rng(37)
    inps = [_derived_replica_input(j, rng) for j in range(4)]
    labels = [f'seed{j + 1}' for j in range(4)]
    table = dict(zip(labels, inps))
    fake = lambda ds, mesh='A', **kw: table[ds.label]                       # noqa: E731
    monkeypatch.setattr(tfm_op, 'operator_inputs', fake)
    monkeypatch.setattr(U, 'operator_inputs', fake, raising=False)
    dss = [_FakeDS(lab) for lab in labels]

    def pooled_inputs(sub):
        base = _pool(sub)
        prompt, total = base['moments'].prompt, base['moments'].total
        dl, kap = _derive(total, prompt)
        return dict(base, moments=tfm.MomentSet(prompt, dl, total, 'derived', kap))
    pooled = pooled_inputs(inps)
    pm = pooled['moments']
    # precondition: the pooled element is a pure delay with its kappa, refused without
    c2 = _c2(pm.delayed[:, DK[0], DK[1]])
    tau = 64.0 * EPS * pm.delayed_kappa[DK]
    assert pm.delayed_kappa[DK] > 1e4
    assert -tau < c2 < -64.0 * EPS
    with pytest.raises(TFMDataError, match='refused'):
        _solve_inputs(dict(pooled, moments=tfm.MomentSet(pm.prompt, pm.delayed, pm.total,
                                                         'derived', None)),
                      np.array([1.0]), [tfm.SourceMode()], [tfm.Detector('births')])
    w = np.logspace(-2, 4, 7)
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    rk = U.replica_kernels(dss, 'A', w, modes, dets, shape_source=shape_source)
    shapes = pm if shape_source == 'pooled' else None
    for j, inp in enumerate(inps):
        _, resp = _solve_inputs(inp, w, modes, dets, shape_moments=shapes)
        assert np.max(np.abs(rk.K[j] - resp.K)) <= 1e-12 * np.abs(resp.K).max()
    opp, rp = _solve_inputs(pooled, w, modes, dets)
    assert np.max(np.abs(rk.K_pooled - rp.K)) <= 1e-12 * np.abs(rp.K).max()
    assert rk.scalars['k']['pooled'] == pytest.approx(opp.k, rel=1e-13)
    for j in range(4):
        _, rl = _solve_inputs(pooled_inputs([inps[i] for i in range(4) if i != j]), w, modes,
                              dets)
        assert np.max(np.abs(rk.K_loo[j] - rl.K)) <= 1e-12 * np.abs(rl.K).max()


# ============================================ synthetic exports: end to end

@pytest.fixture(scope='module')
def p3_replicas(tmp_path_factory):
    """Three synthetic P3 exports (identical arrays, seeds 1-3) and a bound
    fixed-source kernel on mesh A."""
    tmp = tmp_path_factory.mktemp('p4_replicas')
    reps = [P1.make_eigen(tmp, 'p3', seed=s) for s in (1, 2, 3)]
    dss = [tfm.open_artifact(r.root) for r in reps]
    fs = P1.make_fs(tmp)
    binding = tfm.bind_fixed_source(tfm.open_artifact(fs.root), dss)
    return reps, dss, binding


# the TFMOperator.from_arrays data inputs that operator_inputs reads (its docstring)
OPERATOR_DATA_INPUTS = ('nu_bt', 'de_bt', 'lam', 'moments', 'rows', 'fixed_source', 'typeblind',
                        'absorption', 'mesh_key', 'provenance')


def _same(a, b):
    """Recursive equality of nested records (arrays and floats bitwise)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b)
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (list, tuple, np.ndarray)):
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind
                              in 'fc')
    else:
        assert a == b or (a != a and b != b)


@pytest.mark.parametrize('mesh', ['A', 'R1'])
def test_build_operator_equals_from_arrays_of_operator_inputs(p3_replicas, mesh):
    reps, dss, binding = p3_replicas
    ds = dss[0]
    bnd = binding if mesh == 'A' else None
    inp = tfm.operator_inputs(ds, mesh, binding=bnd)
    assert set(inp) == set(OPERATOR_DATA_INPUTS) | {'decay_rate', 'delayed_global'}
    assert set(tfm_op.DATA_INPUTS) == set(OPERATOR_DATA_INPUTS)
    assert inp['mesh_key'] == mesh
    # pooling tallies: the export's global decay rates and delayed production
    raw = P1.load_npz(reps[0].npz)
    assert np.array_equal(inp['decay_rate'], raw['decay_rate_mean'])
    assert np.array_equal(inp['delayed_global'], raw['delayed_nu_fission_global_mean'])
    # (the synthetic R1 moments are not two-moment feasible: exponential there)
    base = {} if mesh == 'A' else {'kernel_policy': 'exponential'}
    for kw in (dict(base), {'grouping': 'family', 'kernel_policy': 'exponential'},
               dict(base, normalization='none', delayed_kernel='instantaneous'),
               dict(base, absorption_kernel='exponential')):
        a = tfm.build_operator(ds, mesh, binding=bnd, **kw)
        b = tfm.TFMOperator.from_arrays(**{k: inp[k] for k in OPERATOR_DATA_INPUTS}, **kw)
        assert a.k == b.k and a.kernel_policy == b.kernel_policy
        assert np.array_equal(a.x0, b.x0) and np.array_equal(a.psi, b.psi)
        _same(a.parameters(), b.parameters())          # P3 rows and conventions included
        assert a.provenance == b.provenance and a.mesh_key == b.mesh_key
        assert (a.absorption is None) == (b.absorption is None)
        assert (a.absorption is not None) is (mesh == 'A')         # bt_absorption_mom: A
        if a.absorption is not None and kw.get('absorption_kernel') == 'exponential':
            # (the synthetic absorption moments are two-moment infeasible)
            assert np.array_equal(a.absorption.F(1j * 30.0), b.absorption.F(1j * 30.0))
        for s in (1j * 0.3, 1j * 300.0, 0.7):
            ka, kb = a.K(s), b.K(s)
            ka = ka if isinstance(ka, np.ndarray) else ka.toarray()
            kb = kb if isinstance(kb, np.ndarray) else kb.toarray()
            assert np.array_equal(ka, kb)
        ra = tfm.solve(a, W61[::10])
        rb = tfm.solve(b, W61[::10])
        assert np.array_equal(ra.K, rb.K)
    with pytest.raises(TFMDataError):
        tfm.operator_inputs(ds, 'R2')
    with pytest.raises(TFMDataError):
        tfm.build_operator(ds, 'R2')


@pytest.mark.parametrize('mesh', ['A', 'R1'])
def test_replica_kernels_on_exports_identity_and_per_element_std_not_propagated(p3_replicas,
                                                                               mesh):
    """Identical replicas: every replica, the pooled-matrix and each LOO
    operator are the export's own operator (pooling is an identity), so the
    replica se vanishes to roundoff although every tally of the exports
    carries a nonzero per-element std: that std is never propagated."""
    reps, dss, binding = p3_replicas
    raw = P1.load_npz(reps[0].npz)
    assert all(np.any(raw[k] > 0) for k in raw if k.endswith('_std'))
    w = W61[::5]
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    bnd, pol = (binding, None) if mesh == 'A' else (None, 'exponential')
    ref = tfm.solve(tfm.build_operator(dss[0], mesh, binding=bnd, kernel_policy=pol), w, modes,
                    dets).K
    den = np.abs(ref).max()
    for ss in ('own', 'pooled'):
        rk = U.replica_kernels(dss, mesh, w, modes, dets, binding=bnd, kernel_policy=pol,
                               shape_source=ss)
        assert rk.detectors == ['births', 'production']
        assert rk.modes == ['source', 'production_scaling']
        assert np.max(np.abs(rk.K - ref)) <= 1e-14 * den
        assert np.max(np.abs(rk.K_pooled - ref)) <= 1e-14 * den
        assert np.max(np.abs(rk.K_loo - ref)) <= 1e-14 * den
        u = U.kernel_uncertainty(rk)
        assert u['record']['field']['rel_se_max'] <= 1e-14
        assert u['record']['per_element_std_propagated'] is False
        assert rk.records['pooled']['kernel_policy'] == rk.records['replicas'][rk.labels[0]][
            'kernel_policy']
        assert rk.scalars['k']['pooled'] == pytest.approx(rk.scalars['k']['replicas'][0],
                                                          rel=1e-13)


# ================================================== compare: error, floors

def test_complex_error_definitions_and_zero_reference():
    th = np.array([1.1 + 0.2j, -2.0, 0.5j, 0.3, 0.0])
    rf = np.array([1.0 + 0.0j, -1.0, 1.0j, 0.0, 2.0])
    ce = C.complex_error(th, rf)
    q = th[:3] / rf[:3]
    assert np.allclose(ce['e'][:3], q - 1, rtol=1e-15, atol=0)
    assert np.allclose(ce['magnitude_ratio'][:3], np.abs(q), rtol=1e-15)
    assert np.allclose(ce['phase_rad'][:3], np.angle(q), rtol=1e-15)
    assert np.allclose(ce['log_gain'][:3], np.log(np.abs(q)), rtol=1e-15)
    assert np.allclose(ce['abs_diff'], np.abs(th - rf), rtol=1e-15)
    assert ce['ref_zero'].tolist() == [False, False, False, True, False]
    assert np.isnan(ce['e'][3]) and np.isnan(ce['magnitude_ratio'][3])
    assert np.isnan(ce['log_gain'][4])                    # theta = 0: log-gain undefined
    assert ce['e'][4] == -1.0


def test_wrapped_phase_is_the_angle_of_the_ratio():
    rf = -1.0 + 1e-3j
    th = -1.0 - 1e-3j
    want = 2.0 * np.arctan(1e-3)                          # angle(th/rf), no 2 pi jump
    assert C.complex_error(th, rf)['phase_rad'] == pytest.approx(want, rel=1e-12)
    assert abs(np.angle(th) - np.angle(rf)) > 6.0         # the naive wrapped difference
    k_ref = np.full((61, 1, 1), rf)
    k_th = np.full((61, 1, 1), th)
    s = C.band_summary(k_th, k_ref, W61)
    assert s['all']['max_abs_phase_rad'] == pytest.approx(want, rel=1e-12)
    # per-point phase t: replicas straddling the branch cut, mean phase ~ 0
    rng = np.random.default_rng(4)
    reps = rf * np.exp(1j * 1e-3 * rng.normal(size=(10, 61, 1, 1)))
    hb = C.hotelling_band(reps, k_ref, W61, shape_source='own')
    ph = np.angle(reps / rf)
    t_ph = ph.mean(0) / (ph.std(0, ddof=1) / np.sqrt(10))
    assert np.allclose(hb['t_phase'], t_ph, rtol=1e-10)
    assert hb['t_phase_max_abs'] < 6


def test_zero_crossing_is_judged_by_the_absolute_floor():
    ref = (W61 - 10.0).astype(complex)[:, None, None]
    assert ref[30, 0, 0] == 0.0                            # omega = 10 exactly
    th = ref + 1e-6
    rel_only = C.Floor(0.0, 1e-3)
    assert not rel_only.within(th, ref).all()
    assert rel_only.within(th, ref).sum() == 60            # fails only at the zero
    m = rel_only.margin(th, ref)
    assert np.isinf(m[30, 0, 0]) and np.all(m[np.arange(61) != 30] < 1)
    fl = C.Floor(1e-5, 1e-3)
    assert fl.within(th, ref).all()
    assert np.allclose(fl.bound(ref), 1e-5 + 1e-3 * np.abs(ref), rtol=1e-15)
    assert C.Floor(0.0, 0.0).margin(ref, ref).max() == 0.0          # 0/0 = 0
    assert C.Floor().within(ref, ref).all()                        # the bound is inclusive
    r3 = np.array([0.0, -3.0, 4.0])
    assert C.Floor(0.5, 0.0).within(r3 + 0.5, r3).all()            # |d| = bound exactly
    assert C.Floor(0.0, 0.125).within(r3 * 1.125, r3).all()
    s = C.band_summary(th, ref, W61, floor=rel_only)
    assert s['all']['n_ref_zero'] == 1 and not s['all']['floor']['pass']
    assert s['all']['floor']['n_exceed'] == 1
    assert s['all']['max_rel_pointwise'] == pytest.approx(
        np.max(np.abs(1e-6 / np.delete(ref.ravel(), 30))), rel=1e-12)
    assert C.band_summary(th, ref, W61, floor=fl)['all']['floor']['pass']
    # both bands that hold the zero (shared edge) see it
    assert not s['bands']['1e0..1e1']['floor']['pass']
    assert not s['bands']['1e1..1e2']['floor']['pass']
    assert s['bands']['1e2..1e3']['floor']['pass']
    for bad in ((-1e-9, 0.0), (0.0, -1.0), (np.nan, 0.0), (0.0, np.inf)):
        with pytest.raises(ValueError):
            C.Floor(*bad)


def test_abs_max_denominator_an_all_negative_reference_cannot_pass():
    ref = -(1.0 + W61)[:, None, None] * np.ones((61, 2, 3))
    th = 2.0 * ref                                          # 100 % off everywhere
    s = C.band_summary(th, ref, W61)
    assert s['all']['max_rel_absmax'] == pytest.approx(1.0, rel=1e-14)
    signed = float(np.abs(th - ref).max() / ref.max())     # the regression: signed max
    assert signed < 0                                       # would pass any tolerance
    for lab, lo, hi in C.DEFAULT_BANDS:
        mk = (W61 >= lo) & (W61 <= hi)
        b = s['bands'][lab]
        assert b['n_points'] == 6 * mk.sum()
        assert b['max_rel_absmax'] == pytest.approx(
            np.abs(th[mk] - ref[mk]).max() / np.abs(ref[mk]).max(), rel=1e-14)
    assert not C.band_summary(th, ref, W61, floor=C.Floor(0, 1e-3))['all']['floor']['pass']
    # a region of observables (detector 1, mode 2): its own abs-max denominator
    th2 = ref.copy()
    th2[40:, 1, 2] *= 1.01
    sel = C.band_summary(th2, ref, W61, select={'detector': [1], 'mode': [2]})
    assert sel['all']['n_points'] == 61
    assert sel['all']['max_rel_absmax'] == pytest.approx(0.01, rel=1e-12)
    assert sel['bands']['1e-2..1e-1']['max_abs_diff'] == 0.0
    # the discrepancy candidates use abs-max too
    c = C.discrepancy_candidates('x', th, ref, W61, detectors=['b', 'p'],
                                 modes=['s', 'n', 'a'], floor=C.Floor(0.0, 0.5))
    assert c and all(x['max_rel_absmax'] == pytest.approx(1.0, rel=1e-14) for x in c)


def test_band_edges_are_closed_and_shared():
    assert [lab for lab, _, _ in C.DEFAULT_BANDS] == ['1e-2..1e-1', '1e-1..1e0', '1e0..1e1',
                                                      '1e1..1e2', '1e2..1e3', '1e3..1e4']
    for lab, lo, hi in C.DEFAULT_BANDS:
        mk = C.band_mask(W61, lo, hi)
        assert mk.sum() == 11 and W61[mk][0] == lo and W61[mk][-1] == hi
    ref = np.ones((61, 1, 1), dtype=complex)
    th = ref.copy()
    th[30] = 2.0                                            # omega = 10: both edges
    c = C.discrepancy_candidates('edge', th, ref, W61, detectors=['births'], modes=['nu'])
    assert sorted(x['band'] for x in c) == ['1e0..1e1', '1e1..1e2']
    assert all(x['omega_flagged'] == [10.0] for x in c)
    s = C.band_summary(th, ref, W61)
    assert s['bands']['1e0..1e1']['max_abs_diff'] == 1.0
    assert s['bands']['1e1..1e2']['max_abs_diff'] == 1.0
    assert s['bands']['1e2..1e3']['max_abs_diff'] == 0.0
    # a band without points is None
    s2 = C.band_summary(th[:5], ref[:5], W61[:5])
    assert s2['bands']['1e3..1e4'] is None


def test_omega_grid_mismatch_is_a_refusal_never_an_interpolation():
    assert issubclass(C.OmegaGridMismatch, TFMDataError)
    assert issubclass(C.OmegaGridMismatch, ValueError)
    rec = C.check_grids(W61, np.geomspace(1e-2, 1e4, 61))           # ulp-level: accepted
    assert rec['interpolated'] is False and rec['max_rel_difference'] <= 1e-14
    for other in (W61[:-1], W61 * (1 + 1e-9), np.append(W61[:-1], np.nan), W61[::-1]):
        with pytest.raises(C.OmegaGridMismatch, match='never interpolated|finite'):
            C.check_grids(W61, other)
    shifted = W61 * (1 + 1e-9)
    k = np.ones((61, 1, 1), dtype=complex)
    reps = 1.0 + 0.01 * np.random.default_rng(1).normal(size=(10, 61, 1, 1)) + 0j
    reps = reps + 0.01j * np.random.default_rng(2).normal(size=(10, 61, 1, 1))
    with pytest.raises(C.OmegaGridMismatch):
        C.band_summary(k, k, W61, omega_ref=shifted)
    with pytest.raises(C.OmegaGridMismatch):
        C.hotelling_band(reps, k, W61, omega_ref=shifted, shape_source='own')
    with pytest.raises(C.OmegaGridMismatch):
        C.compare_mc_fields(reps, reps, W61, shifted)
    with pytest.raises(C.OmegaGridMismatch):
        C.discrepancy_candidates('x', k, k, W61, detectors=['b'], modes=['m'], omega_ref=shifted)
    ref = C.Reference(shifted, k, ['b'], ['m'], 'test')
    with pytest.raises(C.OmegaGridMismatch):
        ref.check_grid(W61)
    # a reference on a sub-grid is refused, not interpolated
    with pytest.raises(C.OmegaGridMismatch):
        C.band_summary(k, k, W61, omega_ref=W61[::2])


# ================================================================ field gates

def _band_replicas(R, seed=7, nw=61):
    rng = np.random.default_rng(seed)
    ref = (1.0 / (1.0 + 1j * W61[:nw] * 1e-3))[:, None, None] * np.ones((1, 2, 1))
    reps = ref[None] * (1.0 + 0.01 * (rng.normal(size=(R, nw, 2, 1))
                                      + 1j * rng.normal(size=(R, nw, 2, 1))))
    return reps, ref


def test_hotelling_band_gate_points_family_and_reporting():
    R = 10
    reps, ref = _band_replicas(R)
    hb = C.hotelling_band(reps, ref, W61, shape_source='own', detectors=['births', 'production'],
                          modes=['nu'])
    assert hb['n_gate_points'] == 13 and hb['gate_indices'] == list(range(0, 61, 5))
    assert hb['gate_omega'] == W61[::5].tolist()
    assert hb['alpha_per_point'] == pytest.approx(sidak(13), rel=1e-13)
    assert hb['T2_critical'] == pytest.approx(t2_crit_closed(R, sidak(13)), rel=1e-11)
    assert hb['gated'] and hb['reported_only_reasons'] == []
    t2 = t2_direct(reps, ref)
    assert np.allclose(hb['T2'], t2, rtol=1e-11)
    assert hb['gate_T2_max'] == pytest.approx(t2[::5].max(), rel=1e-11)
    assert hb['T2_max_all'] == pytest.approx(t2.max(), rel=1e-11)
    assert hb['pass'] is bool(np.all(t2[::5] <= hb['T2_critical']))
    assert hb['pass']
    assert set(hb['per_observable']) == {'births/nu', 'production/nu'}
    # per-point t on log-gain and phase (the phase of the ratio)
    lg = np.log(np.abs(reps / ref))
    ph = np.angle(reps / ref)
    assert np.allclose(hb['t_gain'], lg.mean(0) / (lg.std(0, ddof=1) / np.sqrt(R)), rtol=1e-10)
    assert np.allclose(hb['t_phase'], ph.mean(0) / (ph.std(0, ddof=1) / np.sqrt(R)),
                       rtol=1e-10)
    # a discrepancy off the gate points is reported, not gated
    off = reps.copy()
    off[:, 3, 0, 0] *= 1.2
    h3 = C.hotelling_band(off, ref, W61, shape_source='own', detectors=['births', 'production'],
                          modes=['nu'])
    assert h3['pass'] and h3['T2_max_all'] > h3['T2_critical']
    assert h3['omega_at_T2_max_all'] == W61[3]
    assert h3['per_observable']['births/nu']['pass']
    assert h3['per_observable']['births/nu']['omega_at_T2_max_all'] == W61[3]
    # on a gate point it fails, in its observable only
    on = reps.copy()
    on[:, 5, 0, 0] *= 1.2
    h5 = C.hotelling_band(on, ref, W61, shape_source='own', detectors=['births', 'production'],
                          modes=['nu'])
    assert not h5['pass']
    assert not h5['per_observable']['births/nu']['pass']
    assert h5['per_observable']['production/nu']['pass']
    # custom gate points; refusals
    hc = C.hotelling_band(on, ref, W61, gate=[3, 7], shape_source='own')
    assert hc['pass'] and hc['n_gate_points'] == 2
    assert hc['T2_critical'] == pytest.approx(t2_crit_closed(R, sidak(2)), rel=1e-11)
    assert set(hc['per_observable']) == {'0/0', '1/0'}
    for bad in ([], [0, 0], [61], [-1]):
        with pytest.raises(ValueError):
            C.hotelling_band(reps, ref, W61, gate=bad, shape_source='own')
    with pytest.raises(ValueError):
        C.hotelling_band(reps, ref[:, :1], W61, shape_source='own')


def test_hotelling_band_is_gated_only_with_own_shapes_and_R_at_least_10():
    reps10, ref = _band_replicas(10)
    reps5, _ = _band_replicas(5)
    assert C.GATE_MIN_REPLICAS == 10
    g = C.hotelling_band(reps10, ref, W61, shape_source='own')
    assert g['gated']
    p = C.hotelling_band(reps10, ref, W61, shape_source='pooled')
    assert not p['gated'] and any('shape_source' in r for r in p['reported_only_reasons'])
    assert p['pass'] == g['pass']                       # computed, reported only
    n = C.hotelling_band(reps10, ref, W61)
    assert not n['gated']
    r5 = C.hotelling_band(reps5, ref, W61, shape_source='own')
    assert not r5['gated'] and any('R = 5' in r for r in r5['reported_only_reasons'])
    assert r5['T2_critical'] == pytest.approx(t2_crit_closed(5, sidak(13)), rel=1e-11)
    req = C.hotelling_band(reps5, ref, W61, shape_source='own', gated=True)
    assert not req['gated'] and 'gating requested but not allowed' in \
        req['reported_only_reasons']
    assert not C.hotelling_band(reps10, ref, W61, shape_source='own', gated=False)['gated']
    assert C.hotelling_band(reps10, ref, W61, shape_source='own', gated=True)['gated']


# REV-498b3c6-01: the Sidak family of a field gate -------------------------------

def _null_field(R, nw, n_det, n_mode, seed):
    rng = np.random.default_rng(seed)
    shape = (R, nw, n_det, n_mode)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize('n_det,n_mode', [(1, 1), (2, 2), (3, 2)])
def test_hotelling_band_family_scope_observable_default_and_gate(n_det, n_mode):
    """'observable' (default, the card's literal family): Sidak over the 13
    gate points of one observable, critical T2 44.979 at R = 10, and a gate
    over m observables false-fails at 1 - 0.99^m. 'gate' (explicit): Sidak
    over all 13 m gate points, 1 % for the whole gate (67.33 at m = 4, 75.47
    at m = 6). Both record the family and the overall false-fail rate."""
    R, m = 10, n_det * n_mode
    x = _null_field(R, 61, n_det, n_mode, seed=50 + m)
    ref = np.zeros((61, n_det, n_mode), dtype=complex)
    a13, a13m = sidak(13), sidak(13 * m)
    crit13, crit13m = t2_crit_closed(R, a13), t2_crit_closed(R, a13m)
    assert C.FAMILY_SCOPES == ('observable', 'gate')
    ho = C.hotelling_band(x, ref, W61, shape_source='own')
    hx = C.hotelling_band(x, ref, W61, shape_source='own', family_scope='observable')
    hg = C.hotelling_band(x, ref, W61, shape_source='own', family_scope='gate')
    assert ho['family_scope'] == hx['family_scope'] == 'observable'
    assert hg['family_scope'] == 'gate'
    # the default is the per-observable family: equal to the explicit one
    assert ho['T2_critical'] == hx['T2_critical'] and ho['family'] == hx['family']
    assert ho['T2_critical'] == pytest.approx(crit13, rel=1e-11)
    assert round(ho['T2_critical'], 3) == 44.979
    assert ho['alpha_per_point'] == pytest.approx(a13, rel=1e-13)
    assert hg['T2_critical'] == pytest.approx(crit13m, rel=1e-11)
    assert hg['alpha_per_point'] == pytest.approx(a13m, rel=1e-13)
    assert hg['T2_critical'] == pytest.approx(
        2 * (R - 1) / (R - 2) * stats.f.isf(a13m, 2, R - 2), rel=1e-11)
    if m == 1:
        assert hg['T2_critical'] == pytest.approx(ho['T2_critical'], rel=1e-14)
    if m == 4:
        assert round(hg['T2_critical'], 2) == 67.33
    if m == 6:
        assert round(hg['T2_critical'], 2) == 75.47
    # both scopes evaluate the same statistic on the same 13 gate points
    assert np.array_equal(ho['T2'], hg['T2'])
    assert ho['n_gate_points'] == hg['n_gate_points'] == 13
    assert ho['gated'] and hg['gated']
    # the family records: definition, sizes and the gate's overall false-fail rate
    fo, fg = ho['family'], hg['family']
    for f, scope, n_fam, a in ((fo, 'observable', 13, a13), (fg, 'gate', 13 * m, a13m)):
        assert f['scope'] == scope and f['level'] == 0.99
        assert f['n_observables'] == m and f['n_points_per_observable'] == 13
        assert f['n_points_family'] == n_fam and f['n_points_gate'] == 13 * m
        assert f['alpha_per_point'] == pytest.approx(a, rel=1e-13)
        assert f['overall_false_fail_sidak'] == pytest.approx(1.0 - (1.0 - a) ** (13 * m),
                                                              rel=1e-11)
        assert f['overall_false_fail_union_bound'] == pytest.approx(min(1.0, 13 * m * a),
                                                                    rel=1e-12)
        assert f['overall_false_fail_union_bound'] >= f['overall_false_fail_sidak']
        assert isinstance(f['definition'], str) and f['definition']
    # per observable: 1 % each, so the gate over m observables: 1 - 0.99^m
    assert fo['overall_false_fail_sidak'] == pytest.approx(1.0 - 0.99 ** m, rel=1e-11)
    assert fg['overall_false_fail_sidak'] == pytest.approx(0.01, rel=1e-11)
    if m == 6:
        assert round(fo['overall_false_fail_sidak'], 4) == 0.0585
    for bad in ('bogus', 'Observable', 'gates', '', None):
        with pytest.raises(ValueError):
            C.hotelling_band(x, ref, W61, shape_source='own', family_scope=bad)


def test_hotelling_band_gate_T2_between_the_two_family_critical_values():
    """m = 4 observables, R = 10: a gate point with T2 = 55 (between 44.979
    and 67.33) fails the per-observable family and passes the gate family;
    T2 = 70 fails both."""
    R, i = 10, 25                                         # W61[25] = 3.16 rad/s: a gate omega
    x = _null_field(R, 61, 2, 2, seed=61)
    ref = np.zeros((61, 2, 2), dtype=complex)
    base = C.hotelling_band(x, ref, W61, shape_source='own')
    assert base['pass'] and base['gate_T2_max'] < 40.0           # (fixture precondition)
    mean = x[:, i, 1, 0].mean()
    unit = float(t2_direct(x[:, i, 1, 0], mean - 1.0))          # T2 of a unit real offset
    for t2, obs_pass, gate_pass in ((55.0, False, True), (70.0, False, False)):
        r = ref.copy()
        r[i, 1, 0] = mean - np.sqrt(t2 / unit)
        ho = C.hotelling_band(x, r, W61, shape_source='own', detectors=['a', 'b'],
                              modes=['u', 'v'])
        hg = C.hotelling_band(x, r, W61, shape_source='own', family_scope='gate',
                              detectors=['a', 'b'], modes=['u', 'v'])
        assert ho['T2'][i, 1, 0] == pytest.approx(t2, rel=1e-10)
        assert ho['gated'] and hg['gated']
        assert ho['pass'] is obs_pass and hg['pass'] is gate_pass
        assert ho['per_observable']['b/u']['pass'] is obs_pass
        assert hg['per_observable']['b/u']['pass'] is gate_pass
        for key in ('a/u', 'a/v', 'b/v'):
            assert ho['per_observable'][key]['pass'] and hg['per_observable'][key]['pass']


def test_gate_scope_false_fail_rate_is_one_percent_for_the_whole_gate():
    """Null Monte Carlo from a fixed seed (deterministic counts): 2000 gates
    of m = 6 independent observables on the 13 gate omegas, R = 10. The
    'gate' family false-fails 2000 x 1 % = 20 times (binomial 3 sigma:
    7-33); the default 'observable' family 2000 x (1 - 0.99^6) = 117 times
    (86-148), as each family record states."""
    R, m, trials = 10, 6, 2000
    rng = np.random.default_rng(1)
    ref = np.zeros((13, 1, m), dtype=complex)
    fails = {'observable': 0, 'gate': 0}
    rec = {}
    for _ in range(trials):
        z = rng.standard_normal((R, 13, 1, m)) + 1j * rng.standard_normal((R, 13, 1, m))
        for scope in fails:
            h = C.hotelling_band(z, ref, W61[::5], shape_source='own', family_scope=scope)
            assert h['gated']
            fails[scope] += not h['pass']
            rec[scope] = h['family']
    assert BAND_99[0] <= fails['gate'] <= BAND_99[1], fails
    assert 86 <= fails['observable'] <= 148, fails
    assert rec['gate']['overall_false_fail_sidak'] == pytest.approx(0.01, rel=1e-11)
    assert rec['observable']['overall_false_fail_sidak'] == pytest.approx(1 - 0.99 ** 6,
                                                                          rel=1e-11)


# REV-498b3c6-02: gate points are the preregistered omegas, located by value -----

def test_gate_omega_are_the_13_preregistered_reporting_omegas_located_by_value():
    g = C.GATE_OMEGA
    assert g.shape == (13,) and np.array_equal(g, tfm.REPORTING_OMEGA[::5])
    assert np.allclose(g, 10.0 ** np.arange(-2.0, 4.01, 0.5), rtol=1e-14, atol=0)
    assert not g.flags.writeable
    for w, idx in ((W61, range(0, 61, 5)), (W61[::5], range(13)),
                   (np.logspace(-2.0, 4.0, 121), range(0, 121, 10))):
        loc = C.locate_gate_omega(w)
        assert loc['indices'].tolist() == list(idx)
        assert loc['missing'] == [] and loc['complete'] is True
        assert np.allclose(w[loc['indices']], g, rtol=1e-12, atol=0)
    # by value: a grid with the gate omegas in another order or position
    w = np.concatenate([[5e-3], W61[::5][::-1]])
    assert C.locate_gate_omega(w)['indices'].tolist() == list(range(13, 0, -1))
    # a gate omega off by more than the grid tolerance is missing, never matched
    w = W61.copy()
    w[10] *= 1.0 + 1e-9
    loc = C.locate_gate_omega(w)
    assert loc['missing'] == [g[2]] and not loc['complete'] and loc['indices'].size == 12
    w[10] = W61[10] * (1.0 + 1e-13)                              # within 1e-12: located
    assert C.locate_gate_omega(w)['complete']
    # a grid holding a gate omega twice is refused
    for w in (np.sort(np.concatenate([W61, [W61[10]]])),
              np.sort(np.concatenate([W61, [W61[10] * (1 + 1e-13)]]))):
        with pytest.raises(ValueError, match='more than once'):
            C.locate_gate_omega(w)


def _band_on(w, R=10, seed=3, **kw):
    rng = np.random.default_rng(seed)
    x = 1.0 + 0.01 * (rng.normal(size=(R, w.size, 1, 1)) + 1j * rng.normal(size=(R, w.size, 1, 1)))
    return C.hotelling_band(x, np.ones((w.size, 1, 1), dtype=complex), w, shape_source='own', **kw)


def test_hotelling_band_gates_on_the_preregistered_omegas_by_value(tf_case):
    """The 13-omega grid itself and a 121-point grid holding them are gated
    on 13 points (critical 44.979); a 61-point grid over 1e-3..1e3 and the
    t1_infinite_medium_1g grid (1e-4..1e3) lack gate omegas: reported only,
    the missing omegas named, never "every fifth point"."""
    R = 10
    crit13 = t2_crit_closed(R, sidak(13))
    g = W61[::5]
    for w, idx in ((g, list(range(13))), (np.logspace(-2.0, 4.0, 121), list(range(0, 121, 10))),
                   (W61, list(range(0, 61, 5)))):
        hb = _band_on(w)
        assert hb['n_gate_points'] == 13 and hb['gate_indices'] == idx
        assert np.allclose(hb['gate_omega'], g, rtol=1e-12, atol=0)
        assert hb['gated'] and hb['reported_only_reasons'] == []
        assert hb['gate_source'] == 'preregistered' and hb['gate_omega_missing'] == []
        assert np.allclose(hb['gate_omega_preregistered'], g, rtol=1e-14, atol=0)
        assert hb['T2_critical'] == pytest.approx(crit13, rel=1e-11)
        assert hb['gate_T2_max'] == pytest.approx(float(hb['T2'][idx].max()), rel=1e-14)
        assert hb['family']['n_points_per_observable'] == 13
    with np.load(tf_case / 'transfer_function.npz') as z:
        wt1 = z['omega']
    assert wt1.size == 61 and wt1[0] == pytest.approx(1e-4) and wt1[-1] == pytest.approx(1e3)
    for w, n_missing in ((np.logspace(-3.0, 3.0, 61), 2), (wt1, 11)):
        on = np.array([np.any(np.abs(w - v) <= 1e-12 * v) for v in g])
        assert int((~on).sum()) == n_missing
        for req in (None, True):
            hb = _band_on(w, gated=req)
            assert hb['gated'] is False
            assert hb['gate_source'] == 'preregistered'
            assert np.allclose(hb['gate_omega_missing'], g[~on], rtol=1e-14, atol=0)
            assert len(hb['gate_omega_missing']) == n_missing
            assert hb['n_gate_points'] == int(on.sum())
            assert np.allclose(hb['gate_omega'], g[on], rtol=1e-12, atol=0)
            reason = next(r for r in hb['reported_only_reasons'] if 'lacks' in r)
            assert all(f'{v:.6g}' in reason for v in g[~on])
            # the gate omegas present are judged against the 13-point family
            assert hb['T2_critical'] == pytest.approx(crit13, rel=1e-11)
            assert hb['pass'] is bool(np.all(hb['T2'][hb['gate_indices']] <= crit13))
    assert np.allclose(_band_on(np.logspace(-3.0, 3.0, 61))['gate_omega_missing'], g[-2:],
                       rtol=1e-14, atol=0)                        # 3162.28 and 1e4 rad/s
    assert np.allclose(_band_on(wt1)['gate_omega'], [g[3], g[10]], rtol=1e-12, atol=0)


def test_hotelling_band_custom_gate_indices_are_reported_only():
    R = 10
    g13 = list(range(0, 61, 5))
    # the preregistered indices by index (in any order): gated
    for gate in (g13, g13[::-1]):
        hp = _band_on(W61, gate=gate, gated=True)
        assert hp['gated'] and hp['gate_source'] == 'preregistered'
        assert hp['reported_only_reasons'] == []
        assert hp['T2_critical'] == pytest.approx(t2_crit_closed(R, sidak(13)), rel=1e-11)
    # any other subsample, even of 13 points, is a custom family: reported only
    # (gated=True requested or not)
    for gate in ([3, 7], list(range(0, 55, 5)) + [56, 57], g13[:-1]):
        for req in (None, True):
            hc = _band_on(W61, gate=gate, gated=req)
            assert hc['gated'] is False and hc['gate_source'] == 'custom'
            assert any('custom' in r for r in hc['reported_only_reasons'])
            if req:
                assert 'gating requested but not allowed' in hc['reported_only_reasons']
            assert hc['n_gate_points'] == len(gate)
            assert hc['T2_critical'] == pytest.approx(t2_crit_closed(R, sidak(len(gate))),
                                                      rel=1e-11)
            assert hc['pass'] is bool(np.all(hc['T2'][gate] <= hc['T2_critical']))


def test_hotelling_band_grid_with_a_duplicated_or_without_any_gate_omega():
    # a duplicated gate omega (exact, or within the grid tolerance) is refused
    for extra in (W61[10], W61[10] * (1.0 + 1e-13)):
        with pytest.raises(ValueError, match='more than once'):
            _band_on(np.sort(np.concatenate([W61, [extra]])))
    # no gate omega on the grid: nothing gated, pass None (not True)
    w = W61 * 1.01
    hb = _band_on(w, gated=True)
    assert hb['pass'] is None and hb['gated'] is False
    assert hb['n_gate_points'] == 0 and hb['gate_indices'] == [] and hb['gate_omega'] == []
    assert hb['gate_T2_max'] is None
    assert len(hb['gate_omega_missing']) == 13
    assert hb['per_observable']['0/0']['pass'] is None
    assert hb['per_observable']['0/0']['gate_T2_max'] is None
    assert hb['T2_max_all'] == pytest.approx(float(hb['T2'].max()), rel=1e-14)
    assert hb['family']['n_points_gate'] == 0


def test_compare_mc_fields_unpaired_and_paired_always_reported():
    rng = np.random.default_rng(19)
    nw = 5
    a = 1.0 + 0.1 * (rng.normal(size=(10, nw, 1, 2)) + 1j * rng.normal(size=(10, nw, 1, 2)))
    b = 1.02 + 0.1 * (rng.normal(size=(8, nw, 1, 2)) + 1j * rng.normal(size=(8, nw, 1, 2)))
    w = W61[:nw]
    out = C.compare_mc_fields(a, b, w)
    u = out['unpaired']
    d = a.mean(0) - b.mean(0)
    assert np.allclose(u['difference'], d, rtol=1e-14)
    z = np.abs(d) / np.hypot(se_complex(a), se_complex(b))
    assert np.allclose(u['z'], z, rtol=1e-12)
    assert u['n_beyond_k_sigma'] == int((z > 2.0).sum())
    sa, sb = cov2(a), cov2(b)
    welch = quad_inv(sa[0] / 10 + sb[0] / 8, sa[1] / 10 + sb[1] / 8, sa[2] / 10 + sb[2] / 8, d)
    assert np.allclose(u['T2_welch'], welch, rtol=1e-11)
    sp = [(9 * x + 7 * y) / 16 for x, y in zip(sa, sb)]
    two = 10 * 8 / 18 * quad_inv(*sp, d)
    assert np.allclose(u['T2_two_sample'], two, rtol=1e-11)
    assert np.allclose(u['p_value_two_sample'], f2_sf_closed(two * 15 / (2 * 16), 15),
                       rtol=1e-10)
    assert out['paired'] == {'defined': False, 'reason': 'replica counts differ (10 vs 8)'}
    # paired: one-sample T2 of the per-replica differences against 0
    b10 = a + 0.01 * (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)) - 0.005
    out2 = C.compare_mc_fields(a, b10, w)
    p = out2['paired']
    dif = a - b10
    assert p['defined']
    assert np.allclose(p['T2'], t2_direct(dif, 0.0), rtol=1e-11)
    assert np.allclose(p['p_value'], t2_sf_closed(p['T2'], 10), rtol=1e-10)
    assert np.allclose(p['z'], np.abs(dif.mean(0)) / se_complex(dif), rtol=1e-12)
    assert 'T2_two_sample' in out2['unpaired']               # both always reported
    lab = [f'r{i}' for i in range(10)]
    assert not C.compare_mc_fields(a, b10, w, labels_a=lab, labels_b=lab[::-1])['paired'][
        'defined']
    with pytest.raises(ValueError):
        C.compare_mc_fields(a, b10[:, :, :, :1], w)


# ============================================================ point kinetics

@pytest.mark.parametrize('C_', [1, 6])
def test_pk_transfer_six_forms_against_independent_closed_forms(C_):
    bf, lam = FAMILIES[C_]
    par = C.PKParameters(bf, lam, T_GEN, 'test')
    w = np.logspace(-3, 4, 71)
    ref = pk_closed(bf, lam, T_GEN, w)
    assert set(C.PK_FORMS) == set(ref)
    for (mode, obs), want in ref.items():
        got = C.pk_transfer(mode, obs, w, par)
        assert np.max(np.abs(got / want - 1)) <= 1e-13
        # worth = share = w: w times the V0 form
        assert np.max(np.abs(C.pk_transfer(mode, obs, w, par, worth=0.37, share=0.37)
                             / (0.37 * want) - 1)) <= 1e-13
    # worth != share: the first-order forms with a direct share p and the
    # fundamental-mode amplitude w N/D. Production: the source mode's births
    # (external plus returns) fly through F = 1/(1 + s Lambda); the nu mode's
    # extra production is direct; closure B's production is F x (real plus
    # fictitious births). Births of a mode without external births (nu,
    # closure B) are the prompt and decayed-delayed returns of its
    # production: births = N x production (REV-498b3c6-04; until 3572feb the
    # closure-B births were -w N/D, off by N (p - w)/(1 + s Lambda))
    s = 1j * w
    h = (bf * s[:, None] / (lam + s[:, None])).sum(axis=1)
    D, N = s * T_GEN + h, 1.0 - h
    F = 1.0 / (1.0 + s * T_GEN)
    wt, p = 0.4, 0.3
    amp = p + wt * N / D
    prod = {'source': F * amp, 'production_scaling': amp, 'absorption': -F * amp}
    gen = {('source', 'births'): amp, ('source', 'production'): prod['source'],
           ('production_scaling', 'births'): N * prod['production_scaling'],
           ('production_scaling', 'production'): prod['production_scaling'],
           ('absorption', 'births'): N * prod['absorption'],
           ('absorption', 'production'): prod['absorption']}
    for key, want in gen.items():
        got = C.pk_transfer(*key, w, par, worth=wt, share=p)
        assert np.max(np.abs(got / want - 1)) <= 1e-12, key
    # the balance: births = N x production without external births, not with
    for mode in ('production_scaling', 'absorption'):
        b = C.pk_transfer(mode, 'births', w, par, worth=wt, share=p)
        pr = C.pk_transfer(mode, 'production', w, par, worth=wt, share=p)
        assert np.max(np.abs(b / (N * pr) - 1)) <= 1e-13, mode
    b = C.pk_transfer('source', 'births', w, par, worth=wt, share=p)
    pr = C.pk_transfer('source', 'production', w, par, worth=wt, share=p)
    assert np.max(np.abs(b / (N * pr) - 1)) > 0.1
    # the superseded closure-B births form is not the balance when p != w
    assert np.max(np.abs(C.pk_transfer('absorption', 'births', w, par, worth=wt, share=p)
                         / (-wt * N / D) - 1)) > 1e-2
    with pytest.raises(TFMDataError):
        C.pk_transfer('kernel_scaled', 'births', w, par)
    with pytest.raises(TFMDataError):
        C.pk_transfer('source', 'absorption', w, par)


def test_pk_parameters_validation():
    with pytest.raises(ValueError):
        C.PKParameters([0.1, 0.2], [1.0], 1e-4, 'x')
    with pytest.raises(ValueError):
        C.PKParameters([], [], 1e-4, 'x')
    for bf, lam, L in (([0.6, 0.5], [1.0, 2.0], 1e-4), ([-1e-3], [1.0], 1e-4),
                       ([1e-3], [0.0], 1e-4), ([1e-3], [1.0], 0.0), ([1e-3], [1.0], np.nan)):
        with pytest.raises(TFMDataError):
            C.PKParameters(bf, lam, L, 'x')
    p = C.PKParameters(np.array([[1e-3, 2e-3]]), [0.1, 1.0], 5e-5, 'x', {'a': 1})
    assert p.beta == pytest.approx(3e-3) and p.beta_f.shape == (2,)
    d = p.describe()
    assert d['source'] == 'x' and d['a'] == 1 and d['Lambda_s'] == 5e-5


@pytest.mark.parametrize('C_', [1, 6])
@pytest.mark.parametrize('k', [1.0, 1.37])
def test_pk_reference_tfm_own_matches_the_tfm_on_one_bin_systems(C_, k):
    bf, lam = FAMILIES[C_]
    nu, de, mom, ab = one_bin(bf, T_GEN, scale=k)
    w = np.logspace(-3, 4, 36)
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.AbsorptionMode(one_group=True)]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    want = pk_closed(bf, lam, T_GEN, w)
    for grouping in ('blind', 'pooled', 'family'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         kernel_policy='exponential', absorption=ab)
        par = C.pk_parameters_tfm_own(op)
        assert par.source == 'tfm_own'
        assert par.Lambda == pytest.approx(T_GEN, rel=1e-12)
        assert np.allclose(par.beta_f, bf, rtol=1e-12, atol=0)
        assert np.array_equal(par.lam, lam)
        ref = C.pk_reference(par, w, modes, dets)
        assert ref.detectors == ['births', 'production']
        assert ref.modes == ['source', 'production_scaling', 'absorption']
        for j, d in enumerate(dets):
            for i, m in enumerate(modes):
                assert np.max(np.abs(ref.K[:, j, i] / want[(m.kind, d.kind)] - 1)) <= 1e-12
        resp = tfm.solve(op, w, modes, dets)
        assert np.max(np.abs(resp.K / ref.K - 1)) <= 1e-12
        # one bin: every first-order worth and share is 1 (worth-weighted = unit)
        refw = C.pk_reference(par, w, modes, dets, op=op, weights='worth')
        assert np.max(np.abs(refw.K / ref.K - 1)) <= 1e-12
        for m in modes:
            mw = C.mode_weights(op, m)
            assert mw['worth'] == pytest.approx(1.0, rel=1e-12)
            assert mw['share'] == pytest.approx(1.0, rel=1e-12)


def test_pk_worth_weights_on_a_multibin_operator():
    op = random_operator()
    w = np.logspace(-2, 2, 9)
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    uni = tfm.ProductionScalingMode()
    regs = [tfm.ProductionScalingMode(region=[0, 1]), tfm.ProductionScalingMode(region=[2, 3])]
    wu = C.mode_weights(op, uni)
    assert wu['worth'] == pytest.approx(1.0, rel=1e-12)
    assert wu['share'] == pytest.approx(1.0, rel=1e-12)
    wr = [C.mode_weights(op, m) for m in regs]
    assert wr[0]['worth'] + wr[1]['worth'] == pytest.approx(1.0, rel=1e-12)
    assert wr[0]['share'] + wr[1]['share'] == pytest.approx(1.0, rel=1e-12)
    assert all(0.05 < x['worth'] < 0.95 for x in wr)
    # first order on the critical operator (K0 x0 = k x0, psi^T x0 = 1): a
    # relative nu perturbation of the bins in a region adds the steady
    # production there, i.e. the births x0 of its states (share), worth psi
    # o x0 summed over them; regions [0, 1], [2, 3] and [1], three groupings
    for grouping in ('pooled', 'family', 'blind'):
        og = random_operator(grouping=grouping)
        for reg in ([0, 1], [2, 3], [1]):
            mw = C.mode_weights(og, tfm.ProductionScalingMode(region=reg))
            st = np.isin(og.state_bin, reg)
            assert mw['share'] == pytest.approx(og.x0[st].sum(), rel=1e-12)
            assert mw['worth'] == pytest.approx((og.psi * og.x0)[st].sum(), rel=1e-12)
            assert abs(mw['worth'] - mw['share']) > 1e-3        # worth != share here
    par = C.pk_parameters_tfm_own(op)
    unit = C.pk_reference(par, w, [uni] + regs, dets)
    worth = C.pk_reference(par, w, [uni] + regs, dets, op=op, weights='worth')
    assert worth.record['weights'] == 'worth'
    assert worth.record['mode_weights'][regs[0].name]['worth'] == pytest.approx(wr[0]['worth'])
    assert np.max(np.abs(worth.K[:, :, 0] / unit.K[:, :, 0] - 1)) <= 1e-12
    resp = tfm.solve(op, w, [uni] + regs, dets)
    # low frequency: the worth-weighted first-order PK follows the regional TFM
    err_w = np.abs(resp.K[0, :, 1:] / worth.K[0, :, 1:] - 1)
    err_u = np.abs(resp.K[0, :, 1:] / unit.K[0, :, 1:] - 1)
    assert err_w.max() < 1e-3 and err_u.min() > 0.05
    with pytest.raises(ValueError):
        C.pk_reference(par, w, [uni], dets, weights='worth')
    with pytest.raises(ValueError):
        C.pk_reference(par, w, [uni], dets, weights='other')
    with pytest.raises(TFMDataError, match='critical'):
        C.mode_weights(random_operator(normalization='none'), uni)
    fam = random_operator(grouping='family')
    assert C.mode_weights(fam, uni)['worth'] == pytest.approx(1.0, rel=1e-12)


def operator_with_absorption(beta_f, lam, n=5, seed=13):
    """A random n-bin born-type operator with born-type absorption tallies
    (closure B) and the same delayed fractions beta_f in every production
    element (so births = N x production holds in the TFM itself, N from
    beta_f and lam)."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.05, 0.3, (n, n)) + np.diag(rng.uniform(0.3, 0.8, n))
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = w[:, None, None] * g[None]
    de = nu[..., None] * beta_f
    pr = (nu - de.sum(axis=3)).sum(axis=0)
    t = rng.uniform(2e-4, 8e-4, (n, n))
    pm = np.stack([pr, pr * t, 2.2 * pr * t * t])
    dl = de.sum(axis=0)
    dm = np.stack([dl, dl * t[..., None], 2.2 * dl * t[..., None] ** 2])
    ta = rng.uniform(1e-4, 4e-4, (n, n))
    a = rng.uniform(0.05, 0.3, (n, n)) + np.diag(rng.uniform(0.3, 0.8, n))
    ab = np.zeros((w.size, 3, n, n))
    ab[:, 0] = a * w[:, None, None]
    ab[:, 1] = ab[:, 0] * ta
    ab[:, 2] = 2.0 * ab[:, 0] * ta * ta
    return tfm.TFMOperator.from_arrays(nu, de, lam, tfm.MomentSet(pm, dm, pm + dm.sum(axis=3)),
                                       kernel_policy='two_moment', absorption=ab)


@pytest.mark.parametrize('C_', [1, 6])
def test_pk_worth_forms_births_are_N_times_production_on_a_multibin_operator(C_):
    """REV-498b3c6-04. A mode without external births (nu, closure B) has
    births = N x production in the TFM (its real births are the returns of
    its production; closure B's fictitious births are not counted); the
    worth-weighted PK forms keep that identity, for regional modes with
    worth != share too. The source mode has external births: no identity."""
    bf, lam = FAMILIES[C_]
    op = operator_with_absorption(bf, lam)
    par = C.pk_parameters_tfm_own(op)
    assert np.allclose(par.beta_f, bf, rtol=1e-12, atol=0)
    w = np.logspace(-3, 4, 29)
    s = 1j * w
    h = (par.beta_f * s[:, None] / (par.lam + s[:, None])).sum(axis=1)
    N, D = 1.0 - h, s * par.Lambda + h
    modes = [tfm.ProductionScalingMode(region=[0, 1]), tfm.AbsorptionMode(region=[0, 1]),
             tfm.AbsorptionMode(region=[2, 3, 4]), tfm.ProductionScalingMode(),
             tfm.AbsorptionMode(), tfm.SourceMode(region=[0, 1])]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    resp = tfm.solve(op, w, modes, dets)
    ref = C.pk_reference(par, w, modes, dets, op=op, weights='worth')
    assert ref.detectors == ['births', 'production']
    for i, m in enumerate(modes):
        tb, tp = resp.K[:, 0, i], resp.K[:, 1, i]
        pb, pp = ref.K[:, 0, i], ref.K[:, 1, i]
        if m.kind == 'source':
            assert np.max(np.abs(tb / (N * tp) - 1)) > 0.1
            continue
        # the identity of the TFM itself (independent of the PK forms)
        assert np.max(np.abs(tb / (N * tp) - 1)) <= 1e-12, m.name
        # and of the worth-weighted PK forms
        assert np.max(np.abs(pb / (N * pp) - 1)) <= 1e-13, m.name
        mw = C.mode_weights(op, m)
        if m.kind == 'absorption':
            assert abs(mw['worth'] - mw['share']) > 1e-3 * mw['share']     # p != w here
            assert np.max(np.abs(pb / (-mw['worth'] * N / D) - 1)) > 1e-3   # superseded form
            # first order at low frequency: the closure-B births follow the TFM
            assert abs(pb[0] / tb[0] - 1) <= 1e-4


def test_pk_reference_refusals_and_electronics():
    bf, lam = FAMILIES[6]
    nu, de, mom, ab = one_bin(bf)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='exponential',
                                     absorption=ab)
    par = C.pk_parameters_tfm_own(op)
    w = np.logspace(-2, 3, 11)
    for m in (tfm.BirthsScalingTFMBStep(), tfm.KernelScaledMode(),
              tfm.ProductionScalingMode(types='prompt'),
              tfm.ProductionScalingMode(types='delayed')):
        with pytest.raises(TFMDataError):
            C.pk_reference(par, w, [m], [tfm.Detector('births')])
    for d in (tfm.Detector('absorption'), tfm.Detector('births', region=[0])):
        with pytest.raises(TFMDataError):
            C.pk_reference(par, w, [tfm.SourceMode()], [d])

    class FlaggedSource(tfm.SourceMode):          # a flagged variant is never a PK mode
        flagged = True
    with pytest.raises(TFMDataError):
        C.pk_reference(par, w, [FlaggedSource()], [tfm.Detector('births')])
    with pytest.raises(TFMDataError):
        C.mode_weights(op, FlaggedSource())
    # detector electronics multiply the matched form
    el = {'gain': 2.0, 'time_constant_s': 1e-3, 'delay_s': 1e-4}
    ref = C.pk_reference(par, w, [tfm.SourceMode()],
                         [tfm.Detector('births', electronics=el), tfm.Detector('births')])
    e = 2.0 * np.exp(-1j * w * 1e-4) / (1.0 + 1j * w * 1e-3)
    assert np.max(np.abs(ref.K[:, 0, 0] / (e * ref.K[:, 1, 0]) - 1)) <= 1e-13
    assert ref.record['forms']['births/source'] == C.PK_FORMS[('source', 'births')]


def test_pk_parameters_ifp_from_an_export(tmp_path):
    e = P1.make_eigen(tmp_path, 'p3', seed=1)
    # make the IFP fields non-degenerate: denominator 2, family tallies that
    # do not sum to the total (the fractions, not the tallies, carry beta)
    fam = 0.98 * P1.BETA_F * np.linspace(1.3, 0.7, 6)
    e.rewrite(lambda a: a.update(ifp_denom_mean=np.float64(2.0),
                                 ifp_beta_num_by_family_mean=fam))
    ds = tfm.open_artifact(e.root)
    raw = P1.load_npz(e.npz)
    tn, bn, dn = float(raw['ifp_time_num_mean']), float(raw['ifp_beta_num_mean']), 2.0
    k = float(raw['k_combined_mean'])
    par = C.pk_parameters_ifp(ds)
    assert par.source == 'ifp'
    lam_ifp = tn / (dn * k)
    assert par.Lambda == pytest.approx(k * lam_ifp, rel=1e-14)           # = tn / dn
    assert par.record['Lambda_IFP_s'] == pytest.approx(lam_ifp, rel=1e-14)
    assert par.Lambda != pytest.approx(lam_ifp, rel=1e-4)                 # k matters
    assert np.allclose(par.beta_f, (bn / dn) * fam / fam.sum(), rtol=1e-14)
    assert par.beta == pytest.approx(bn / dn, rel=1e-14)
    assert np.allclose(par.lam, raw['decay_rate_mean'] / raw['delayed_nu_fission_global_mean'],
                       rtol=1e-14)

    class NoIFP:
        label = 'mg'

        def has(self, name, mesh):
            return name in ('k_combined',)
    with pytest.raises(TFMDataError, match='no IFP'):
        C.pk_parameters_ifp(NoIFP())


def _gate_record_with_analysis(tmp, analysis):
    path, _ = P1.write_gate_record(tmp, 'TFM-B P3')
    sha_a = P1.write_json(path.parent / 'analysis' / 'analysis.json', analysis)
    man = P1.read_json(path)
    man['results']['analysis.json'] = sha_a
    sha = P1.write_json(path, man)
    return tfm.load_gate_record(path, sha)


def test_pk_parameters_gate_record(tmp_path):
    lam = [0.0133, 0.0327, 0.121, 0.303, 0.850, 2.855]
    bif = [3.4e-4, 1.12e-3, 1.04e-3, 2.78e-3, 1.18e-3, 3.0e-4]
    bres = [2.2e-4, 1.17e-3, 1.11e-3, 2.50e-3, 1.03e-3, 4.3e-4]
    sha_ds = 'ab' * 32
    analysis = {'gate_mesh': 'R1', 'replicas': [
        {'seed': 1, 'export_manifest_sha256': sha_ds, 'decay_constants_per_s': lam,
         'k_combined': 0.9947, 'lambda_IFP_s': 5.12e-5, 'beta_IFP_by_family': bif,
         'resolved': {'R1': {'pooled': {'k': 0.99495, 'lambda_s': 5.18e-5,
                                        'beta_by_family': bres}},
                      'A': {'pooled': {'k': 0.99490, 'lambda_s': 5.50e-5,
                                       'beta_by_family': bres}}}},
        {'seed': 2, 'export_manifest_sha256': 'cd' * 32, 'decay_constants_per_s': lam,
         'k_combined': 0.995, 'lambda_IFP_s': 5.2e-5, 'beta_IFP_by_family': bif}]}
    gr = _gate_record_with_analysis(tmp_path, analysis)
    p = C.pk_parameters_gate_record(gr, 1)
    assert p.Lambda == pytest.approx(0.9947 * 5.12e-5, rel=1e-14)
    assert np.allclose(p.beta_f, bif, rtol=1e-15) and np.allclose(p.lam, lam, rtol=1e-15)
    assert p.record['gate_record_sha256'] == gr.sha256 and p.record['seed'] == 1
    t = C.pk_parameters_gate_record(gr, 1, which='tfm')                    # gate mesh R1
    assert t.Lambda == pytest.approx(0.99495 * 5.18e-5, rel=1e-14)
    assert np.allclose(t.beta_f, bres, rtol=1e-15) and t.record['mesh'] == 'R1'
    ta = C.pk_parameters_gate_record(gr, 1, which='tfm', mesh='A')
    assert ta.Lambda == pytest.approx(0.99490 * 5.50e-5, rel=1e-14)

    class DS:
        manifest_sha256 = sha_ds
    assert C.pk_parameters_gate_record(gr, DS()).record['seed'] == 1
    with pytest.raises(TFMDataError, match='not found once'):
        C.pk_parameters_gate_record(gr, 3)
    with pytest.raises(TFMDataError, match='no resolved'):
        C.pk_parameters_gate_record(gr, 2, which='tfm')
    with pytest.raises(ValueError):
        C.pk_parameters_gate_record(gr, 1, which='other')
    # analysis.json changed after the record was verified
    ap = Path(gr.path).parent / 'analysis' / 'analysis.json'
    ap.write_text(json.dumps(dict(analysis, gate_mesh='A')))
    with pytest.raises(TFMDataError, match='analysis.json'):
        C.pk_parameters_gate_record(gr, 1)
    # the record itself changed
    gr2 = _gate_record_with_analysis(tmp_path / 'second', analysis)
    Path(gr2.path).write_text(Path(gr2.path).read_text() + '\n')
    with pytest.raises(TFMDataError, match='changed'):
        C.pk_parameters_gate_record(gr2, 1)


# ========================================================= reference adapters

def test_reference_from_response_and_mpact_layout_explicit_transpose():
    op = random_operator()
    w = np.logspace(-2, 3, 6)
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production'),
            tfm.Detector('births', region=[0])]
    resp = tfm.solve(op, w, modes, dets)
    assert resp.K.shape == (6, 3, 2)
    rr = C.reference_from_response(resp)
    assert np.array_equal(rr.K, resp.K) and np.array_equal(rr.omega, w)
    assert rr.detectors == resp.detectors and rr.modes == resp.modes
    assert rr.axes == ('omega', 'detector', 'mode') and rr.source == 'tfm_response'
    assert rr.check_grid(w)['max_rel_difference'] == 0.0
    mp = tfm.to_mpact_layout(resp)
    assert mp['kernel'].shape == (6, 2, 3)                       # [omega, j, r]
    back = C.reference_from_mpact_layout(mp)
    assert back.K.shape == (6, 3, 2) and np.array_equal(back.K, resp.K)
    for j in range(2):
        for r in range(3):
            assert np.array_equal(back.K[:, r, j], mp['kernel'][:, j, r])
    assert back.detectors == resp.detectors and back.modes == resp.modes
    # a raw [omega, j, r] array with its grid: default axis names
    raw = C.reference_from_mpact_layout(mp['kernel'], omega=w)
    assert np.array_equal(raw.K, resp.K)
    assert raw.detectors == ['r0', 'r1', 'r2'] and raw.modes == ['j0', 'j1']
    with pytest.raises(ValueError):
        C.reference_from_mpact_layout(mp['kernel'])             # no omega
    with pytest.raises(ValueError):
        C.reference_from_mpact_layout(dict(mp, axes=('omega', 'r', 'j')))
    with pytest.raises(ValueError):
        C.reference_from_mpact_layout(mp['kernel'][:, 0], omega=w)
    with pytest.raises(ValueError):
        C.reference_from_mpact_layout(mp['kernel'], omega=w[:-1])


@pytest.fixture(scope='module')
def tf_case(tmp_path_factory):
    from msrnoise.workflows import run_case
    out = tmp_path_factory.mktemp('tf') / 'case'
    run_case.write_outputs(run_case.run(CASE_1G), out)
    return out


def test_reference_from_transfer_function_npz(tf_case, tmp_path):
    npz = tf_case / 'transfer_function.npz'
    sha = P1.sha256(npz)
    with np.load(npz) as z:
        g, wz = z['g_exact'], z['omega']
        gn = z['g_num']
    ref = C.reference_from_transfer_function(tf_case, sha256=sha, scale=2.5 - 1j)
    assert ref.K.shape == (wz.size, 1, 1) and np.array_equal(ref.omega, wz)
    assert np.array_equal(ref.K[:, 0, 0], g * (2.5 - 1j))
    assert ref.detectors == ['flux'] and ref.modes == ['sigma_a_modulation']
    assert ref.record['sha256'] == sha
    assert ref.record['manifest_sha256'] == P1.sha256(tf_case / 'manifest.json')
    assert ref.record['case_name'] == 't1_infinite_medium_1g'
    assert ref.record['harmonic_convention'] == 'exp(+i*omega*t)'
    assert np.array_equal(C.reference_from_transfer_function(npz, key='g_num').K[:, 0, 0], gn)
    with pytest.raises(TFMDataError, match='pin'):
        C.reference_from_transfer_function(tf_case, sha256='0' * 64)
    with pytest.raises(ValueError):
        C.reference_from_transfer_function(tf_case, key='transfer_phi')
    with pytest.raises(TFMDataError, match='g_exact_by_group'):
        C.reference_from_transfer_function(tf_case, by_group=True)
    # an npz that no longer matches its manifest
    bad = tmp_path / 'tampered'
    shutil.copytree(tf_case, bad)
    with np.load(bad / 'transfer_function.npz') as z:
        arrs = {k: z[k] for k in z.files}
    arrs['g_exact'] = arrs['g_exact'] * 1.001
    np.savez(bad / 'transfer_function.npz', **arrs)
    with pytest.raises(TFMDataError, match='manifest'):
        C.reference_from_transfer_function(bad)
    # a manifest declaring another convention
    conv = tmp_path / 'convention'
    shutil.copytree(tf_case, conv)
    m = json.loads((conv / 'manifest.json').read_text())
    m['harmonic_convention'] = 'exp(-i*omega*t)'
    (conv / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(TFMDataError, match='convention'):
        C.reference_from_transfer_function(conv)
    # per-group arrays without a manifest: one detector per group
    grp = tmp_path / 'groups'
    grp.mkdir()
    wg = np.logspace(-1, 2, 4)
    gg = np.arange(8).reshape(4, 2) + 1j
    np.savez(grp / 'transfer_function.npz', omega=wg, g_exact=gg[:, 0], g_exact_by_group=gg)
    rg = C.reference_from_transfer_function(grp, by_group=True)
    assert rg.K.shape == (4, 2, 1) and np.array_equal(rg.K[:, :, 0], gg)
    assert rg.detectors == ['flux[g0]', 'flux[g1]'] and rg.record['manifest_sha256'] is None


# ======================================================= discrepancy register

REGISTER = """name: p4-test
description: synthetic register
entries:
  - id: lambda_bias
    match: {comparison: tfm_vs_pk, observable: 'births/*'}
    cause_hypothesis: mesh A Lambda bias
    owner: TFM-C
    next_experiment: R1 kernel
    status: open
  - id: hf.kernel-1
    match: {band: '1e3..1e4'}
    cause_hypothesis: kernel form
    owner: TFM-C
    next_experiment: binned kernel on R1
"""

_ENTRY = ('{id: a, match: {band: b}, cause_hypothesis: c, owner: o, next_experiment: d}')
BAD_REGISTERS = {
    'duplicate_key': 'name: x\nname: y\nentries: []\n',
    'missing_name': f'entries:\n  - {_ENTRY}\n',
    'unknown_top_key': f'name: x\nversion: 1\nentries:\n  - {_ENTRY}\n',
    'missing_owner': 'name: x\nentries:\n  - {id: a, match: {band: b}, cause_hypothesis: c, '
                     'next_experiment: d}\n',
    'missing_cause': 'name: x\nentries:\n  - {id: a, match: {band: b}, owner: o, '
                     'next_experiment: d}\n',
    'missing_next': 'name: x\nentries:\n  - {id: a, match: {band: b}, cause_hypothesis: c, '
                    'owner: o}\n',
    'empty_match': 'name: x\nentries:\n  - {id: a, match: {}, cause_hypothesis: c, owner: o, '
                   'next_experiment: d}\n',
    'unknown_match_key': 'name: x\nentries:\n  - {id: a, match: {mode: b}, cause_hypothesis: '
                         'c, owner: o, next_experiment: d}\n',
    'blank_owner': 'name: x\nentries:\n  - {id: a, match: {band: b}, cause_hypothesis: c, '
                   'owner: "  ", next_experiment: d}\n',
    'bad_id': 'name: x\nentries:\n  - {id: -a, match: {band: b}, cause_hypothesis: c, '
              'owner: o, next_experiment: d}\n',
    'bad_status': 'name: x\nentries:\n  - {id: a, match: {band: b}, cause_hypothesis: c, '
                  'owner: o, next_experiment: d, status: closed}\n',
    'unknown_entry_key': 'name: x\nentries:\n  - {id: a, match: {band: b}, cause_hypothesis: '
                         'c, owner: o, next_experiment: d, severity: high}\n',
    'duplicate_id': f'name: x\nentries:\n  - {_ENTRY}\n  - {_ENTRY}\n',
}


def _write(path, text):
    path.write_text(text)
    return path, P1.sha256(path)


def test_register_schema_and_pin(tmp_path):
    p, sha = _write(tmp_path / 'reg.yaml', REGISTER)
    reg = C.load_register(p, sha)
    assert reg.name == 'p4-test' and len(reg.entries) == 2
    assert reg.record() == {'name': 'p4-test', 'sha256': sha, 'path': str(p), 'n_entries': 2}
    # the packaged schema requires the WP5 fields on every entry
    schema = json.loads((Path(msrnoise.__file__).parent / 'schemas'
                         / 'tfm_register.schema.json').read_text())
    assert set(schema['$defs']['entry']['required']) == {'id', 'match', 'cause_hypothesis',
                                                         'owner', 'next_experiment'}
    # an unpinned or wrongly pinned register is refused
    for pin in (None, ''):
        with pytest.raises(TFMDataError, match='pinned'):
            C.load_register(p, pin)
    with pytest.raises(TFMDataError, match='differs from the pin'):
        C.load_register(p, '0' * 64)
    with pytest.raises(TypeError):
        C.load_register(p)                                      # the pin is required
    for name, text in BAD_REGISTERS.items():
        q, s = _write(tmp_path / f'{name}.yaml', text)
        with pytest.raises(ConfigError):
            C.load_register(q, s)
    # register_from_dict validates the same way
    with pytest.raises(ConfigError):
        C.register_from_dict({'name': 'x', 'entries': [{'id': 'a', 'match': {'band': 'b'}}]})
    ok = C.register_from_dict({'name': 'x', 'entries': []})
    assert ok.entries == [] and ok.sha256 is None


def test_register_matching_and_reconcile_exit_codes(tmp_path):
    p, sha = _write(tmp_path / 'reg.yaml', REGISTER)
    reg = C.load_register(p, sha)
    assert reg.match({'comparison': 'tfm_vs_pk', 'observable': 'births/nu', 'band': '1e0..1e1'}
                     ) == ['lambda_bias']
    assert reg.match({'comparison': 'tfm_vs_pk', 'observable': 'births/nu', 'band': '1e3..1e4'}
                     ) == ['lambda_bias', 'hf.kernel-1']
    assert reg.match({'comparison': 'TFM_vs_pk', 'observable': 'births/nu', 'band': 'x'}) == []
    assert reg.match({'comparison': 'tfm_vs_pk', 'observable': 'Births/nu', 'band': 'x'}) == []
    assert reg.match({'comparison': 'other', 'observable': 'production/nu',
                      'band': '1e3..1e4'}) == ['hf.kernel-1']
    cands = [{'comparison': 'tfm_vs_pk', 'observable': 'births/nu', 'band': '1e1..1e2'},
             {'comparison': 'tfm_vs_fv', 'observable': 'production/nu', 'band': '1e2..1e3'}]
    r = C.reconcile(cands, reg, require_registered=True)
    assert r['exit_code'] == 1 and not r['passed'] and r['n_candidates'] == 2
    assert r['unregistered'] == [{'comparison': 'tfm_vs_fv', 'observable': 'production/nu',
                                  'band': '1e2..1e3'}]
    assert r['candidates'][0]['registered_by'] == ['lambda_bias']
    assert r['unused_entries'] == ['hf.kernel-1']
    assert C.reconcile(cands, reg)['exit_code'] == 0                  # not required
    assert C.reconcile(cands[:1], reg, require_registered=True)['exit_code'] == 0
    assert C.reconcile([], reg, require_registered=True)['exit_code'] == 0
    none = C.reconcile(cands, None, require_registered=True)
    assert none['exit_code'] == 1 and len(none['unregistered']) == 2
    assert none['register'] is None


def test_candidate_rule_is_additive_floor_plus_statistic():
    """A point is a candidate when its difference exceeds its floor plus the
    gate statistic: the difference is shrunk toward 0 by the floor before
    the statistic, T2 (1 - floor/|d|)_+^2 > critical. With isotropic se
    sigma (T2 = |d|^2/sigma^2) that is |d| > floor + sqrt(crit) sigma."""
    nw = 61
    ref = np.ones((nw, 1, 1), dtype=complex) * 2.0
    crit = 45.0
    fl = C.Floor(0.0, 0.25)                                     # bound 0.5 on |ref| = 2
    d = np.zeros(nw)
    t2 = np.zeros(nw)
    d[2], t2[2] = 1.0, 100.0        # T2 > crit and |d| > floor, shrunk 100/4 = 25: no
    d[13], t2[13] = 1.0, 400.0      # shrunk 100 > 45: yes
    d[24], t2[24] = 0.4, 1e6        # within the floor: no
    sig = 0.01                      # isotropic: |d| vs floor + sqrt(crit) sigma
    lim = 0.5 + np.sqrt(crit) * sig
    d[35], t2[35] = lim * (1 - 1e-6), (lim * (1 - 1e-6) / sig) ** 2
    d[46], t2[46] = lim * (1 + 1e-6), (lim * (1 + 1e-6) / sig) ** 2
    th = ref + d[:, None, None]
    c = C.discrepancy_candidates('mc_vs_det', th, ref, W61, detectors=['births'], modes=['nu'],
                                 floor=fl, T2=t2[:, None, None], T2_critical=crit)
    flagged = sorted(x for cand in c for x in cand['omega_flagged'])
    assert flagged == [W61[13], W61[46]]
    by_band = {cand['band']: cand for cand in c}
    assert sorted(by_band) == ['1e-1..1e0', '1e2..1e3']
    assert by_band['1e-1..1e0']['observable'] == 'births/nu'
    assert by_band['1e-1..1e0']['max_T2_excess_over_critical'] == pytest.approx(
        400.0 * (1 - 0.5) ** 2 / crit, rel=1e-12)
    assert all(cand['comparison'] == 'mc_vs_det' for cand in c)
    # without a statistic (deterministic comparisons): |d| > floor
    c0 = C.discrepancy_candidates('det', th, ref, W61, detectors=['births'], modes=['nu'],
                                  floor=fl)
    assert sorted(x for cand in c0 for x in cand['omega_flagged']) == [W61[2], W61[13], W61[35],
                                                                      W61[46]]
    with pytest.raises(ValueError):
        C.discrepancy_candidates('x', th, ref, W61, detectors=['births'], modes=['nu'],
                                 T2=t2[:, None, None])
    with pytest.raises(ValueError):
        C.discrepancy_candidates('x', th, ref, W61, detectors=['a', 'b'], modes=['nu'])
    # scalars: |d| > floor + critical se
    assert C.scalar_candidate('s', 'beta', 1.0 + 0.1 + 2 * 0.05 * (1 - 1e-9), 1.0, se=0.05,
                              critical=2.0, floor=C.Floor(0.1, 0.0)) == []
    sc = C.scalar_candidate('s', 'beta', 1.0 + 0.1 + 2 * 0.05 * (1 + 1e-9), 1.0, se=0.05,
                            critical=2.0, floor=C.Floor(0.1, 0.0))
    assert len(sc) == 1 and sc[0]['band'] == 'scalar' and sc[0]['observable'] == 'beta'
    assert sc[0]['limit'] == pytest.approx(0.2, rel=1e-14)
    assert C.scalar_candidate('s', 'k', 1.3, 1.0, floor=C.Floor(0.0, 0.25))[0]['limit'] == \
        pytest.approx(0.25)


# REV-498b3c6-03: the exact floor-disk candidate rule ----------------------------

def _random_covs(n, rng, cond_max=1e6):
    """n random symmetric positive definite 2 x 2 covariances, condition
    number 1 to cond_max, random orientation and scale."""
    ang = rng.uniform(0.0, np.pi, n)
    lo = 10.0 ** rng.uniform(-np.log10(cond_max), 0.0, n)
    c, sn = np.cos(ang), np.sin(ang)
    sc = 10.0 ** rng.uniform(-8.0, 2.0, n)
    s11 = sc * (c * c + lo * sn * sn)
    s22 = sc * (sn * sn + lo * c * c)
    s12 = sc * (1.0 - lo) * c * sn
    return s11, s12, s22, np.stack([np.stack([s11, s12], -1), np.stack([s12, s22], -1)], -2)


def test_t2_beyond_floor_isotropic_closed_form_and_the_review_case():
    # isotropic S = s I: (|d| - b)_+^2 / s, equal to the radial shrink T2 (1 - b/|d|)_+^2
    s = 0.3
    d = np.array([1.0 + 2.0j, -3.0 + 0.5j, 0.2 - 0.1j, 0.0, 4.0j])
    b = np.array([0.5, 1.0, 0.5, 0.0, 4.0])
    got = C.t2_beyond_floor(d, 0.0, np.eye(2) * s, b)
    want = np.clip(np.abs(d) - b, 0.0, None) ** 2 / s
    assert np.allclose(got, want, rtol=1e-13, atol=0)
    assert got[2] == 0.0 and got[3] == 0.0 and got[4] == 0.0       # inside or on the disk
    radial = np.abs(d) ** 2 / s * np.clip(1.0 - b / np.where(d != 0, np.abs(d), 1.0), 0.0,
                                          None) ** 2
    assert np.allclose(got, radial, rtol=1e-13, atol=0)
    # the reference broadcasts: theta - ref is the difference
    assert C.t2_beyond_floor(d + 5.0, 5.0, np.eye(2) * s, b) == pytest.approx(got, rel=1e-12)
    # the review's anisotropic case: S = diag(1, 1e-6)/10, d = 2.5 + 0.012i,
    # floor 2. The radially shrunk T2 is 60.1 (a candidate against 44.979),
    # the exact minimum over the floor disk 2.50036 (not a candidate)
    S = np.diag([1.0, 1e-6]) / 10.0
    dd = 2.5 + 0.012j
    t2 = float(quad_inv(S[0, 0], S[0, 1], S[1, 1], dd))
    assert t2 == pytest.approx(1502.5, rel=1e-12)
    radial = t2 * (1.0 - 2.0 / abs(dd)) ** 2
    assert round(radial, 1) == 60.1
    exact = float(C.t2_beyond_floor(dd, 0.0, S, 2.0))
    assert round(exact, 5) == 2.50036
    assert exact == pytest.approx(t2_floor_min_scan(dd, S[0, 0], S[0, 1], S[1, 1], 2.0),
                                  rel=1e-9)
    crit = t2_crit_closed(10, sidak(13))
    assert radial > crit > exact
    # without a floor: the plain Hotelling T2
    assert float(C.t2_beyond_floor(dd, 0.0, S, 0.0)) == pytest.approx(t2, rel=1e-12)


def test_t2_beyond_floor_against_an_independent_circle_scan():
    """Random anisotropic covariances (condition number up to 1e6, any
    orientation and scale), differences and floors (inside and outside the
    disk): the package's secular-equation minimum equals the scan of the
    floor circle, is monotone in the floor, never exceeds the radial shrink,
    and vectorizes over the field."""
    rng = np.random.default_rng(17)
    n = 160
    s11, s12, s22, cov = _random_covs(n, rng)
    sc = np.sqrt(s11 + s22)
    d = (rng.normal(size=n) + 1j * rng.normal(size=n)) * sc * 10.0 ** rng.uniform(-1, 2, n)
    b = np.abs(d) * rng.uniform(0.0, 1.2, n)
    got = C.t2_beyond_floor(d, 0.0, cov, b)
    assert got.shape == (n,)
    want = np.array([t2_floor_min_scan(d[i], s11[i], s12[i], s22[i], b[i]) for i in range(n)])
    inside = np.abs(d) <= b
    assert inside.any() and (~inside).sum() > 100
    assert np.all(got[inside] == 0.0)
    assert np.all(got[~inside] > 0.0)
    assert np.max(np.abs(got[~inside] / want[~inside] - 1)) <= 1e-7
    # element by element equals the vectorized call
    for i in range(0, n, 23):
        assert float(C.t2_beyond_floor(d[i], 0.0, cov[i], b[i])) == pytest.approx(got[i],
                                                                                 rel=1e-14)
    # the plain T2 at floor 0; never above it; never above the radial shrink
    plain = quad_inv(s11, s12, s22, d)
    assert np.allclose(C.t2_beyond_floor(d, 0.0, cov, 0.0), plain, rtol=1e-8, atol=0)
    radial = plain * np.clip(1.0 - b / np.abs(d), 0.0, None) ** 2
    assert np.all(got <= plain * (1 + 1e-9))
    assert np.all(got <= radial * (1 + 1e-9))
    assert np.max(radial[~inside] / got[~inside]) > 10.0       # anisotropic: radial over-flags
    # monotone (non-increasing) in the floor, 0 from the floor |d| on (just
    # above |d|: on the circle itself the two |d| roundings decide)
    fracs = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0 + 1e-12, 1.5])
    tab = np.stack([C.t2_beyond_floor(d, 0.0, cov, f * np.abs(d)) for f in fracs])
    assert np.all(np.diff(tab, axis=0) <= 1e-9 * tab[:-1])
    assert np.all(tab[-2:] == 0.0) and np.all(tab[-3] > 0.0)


def test_t2_beyond_floor_singular_covariances_and_refusals():
    rank1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    u = np.array([0.6, 0.8])
    for S in (rank1, np.outer(u, u) * 3.0, np.zeros((2, 2))):
        out = C.t2_beyond_floor(np.array([2.0 + 1.0j, 0.5 + 0.5j, 1.0]), 0.0, S,
                                np.array([1.0, 1.0, 1.0]))
        assert np.isinf(out[0]) and out[0] > 0       # outside the disk: inf
        assert out[1] == 0.0 and out[2] == 0.0       # inside / on the disk: 0
    good = np.eye(2)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, np.ones(2), 0.5)                   # not (..., 2, 2)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, np.ones((2, 3)), 0.5)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(np.nan + 1j, 0.0, good, 0.5)                       # non-finite
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, np.array([[np.inf, 0.0], [0.0, 1.0]]), 0.5)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, good, np.nan)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, good, -0.1)                         # negative floor
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, np.array([[1.0, 0.5], [0.0, 1.0]]), 0.5)   # asymmetric
    with pytest.raises(ValueError):
        C.t2_beyond_floor(1.0 + 1j, 0.0, np.diag([1.0, -0.5]), 0.5)           # not PSD


def test_hotelling_band_cov_mean_is_the_statistic_covariance():
    """cov_mean = cov_scale x S/R on (Re, Im): T2 = d^T cov_mean^-1 d, so the
    floor-disk minimum at floor 0 is the T2 of the band rule."""
    R = 10
    reps, ref = _band_replicas(R)
    hb = C.hotelling_band(reps, ref, W61, shape_source='own')
    s11, s12, s22 = cov2(reps)
    cm = hb['cov_mean']
    assert cm.shape == ref.shape + (2, 2)
    assert np.allclose(cm[..., 0, 0], s11 / R, rtol=1e-12, atol=0)
    assert np.allclose(cm[..., 0, 1], s12 / R, rtol=1e-10, atol=1e-14 * np.abs(s11).max())
    assert np.array_equal(cm[..., 0, 1], cm[..., 1, 0])
    assert np.allclose(cm[..., 1, 1], s22 / R, rtol=1e-12, atol=0)
    assert np.allclose(hb['mean'], reps.mean(axis=0), rtol=1e-14, atol=0)
    assert np.allclose(C.t2_beyond_floor(hb['mean'], ref, cm, 0.0), hb['T2'], rtol=1e-10, atol=0)
    h2 = C.hotelling_t2(reps, ref, cov_scale=2.5)
    assert np.allclose(h2['cov_mean'], 2.5 * cm, rtol=1e-14, atol=0)


def test_candidates_exact_rule_records_and_never_over_flags():
    """With cov_mean (and T2_critical) the candidates follow the exact
    floor-disk minimum ('exact_floor_disk'); with T2 only, the conservative
    radial shrink ('radial_shrink'); with neither, |d| > floor ('floor')."""
    nw = 61
    crit = t2_crit_closed(10, sidak(13))
    ref = np.zeros((nw, 1, 1), dtype=complex)
    th = ref.copy()
    cov = np.broadcast_to(np.eye(2) * 1e-2, (nw, 1, 1, 2, 2)).copy()
    S = np.diag([1.0, 1e-6]) / 10.0
    # (points 12 and 42 lie inside one band each: band edges are shared)
    th[12, 0, 0], cov[12, 0, 0] = 2.5 + 0.012j, S       # radial 60.1, exact 2.50036
    th[42, 0, 0], cov[42, 0, 0] = 5.0 + 0.0j, S         # exact (5 - 2)^2 x 10 = 90 > crit
    fl = C.Floor(2.0, 0.0)
    T2 = np.einsum('...i,...ij,...j->...', np.stack([th.real, th.imag], -1),
                   np.linalg.inv(cov), np.stack([th.real, th.imag], -1))
    kw = dict(detectors=['births'], modes=['nu'], floor=fl)
    ce = C.discrepancy_candidates('mc_vs_det', th, ref, W61, cov_mean=cov, T2_critical=crit, **kw)
    cr = C.discrepancy_candidates('mc_vs_det', th, ref, W61, T2=T2, T2_critical=crit, **kw)
    cf = C.discrepancy_candidates('mc_vs_det', th, ref, W61, **kw)
    assert sorted(x for c in ce for x in c['omega_flagged']) == [W61[42]]
    assert sorted(x for c in cr for x in c['omega_flagged']) == [W61[12], W61[42]]
    assert sorted(x for c in cf for x in c['omega_flagged']) == [W61[12], W61[42]]
    assert {c['candidate_rule'] for c in ce} == {'exact_floor_disk'}
    assert {c['candidate_rule'] for c in cr} == {'radial_shrink'}
    assert {c['candidate_rule'] for c in cf} == {'floor'}
    assert ce[0]['max_T2_excess_over_critical'] == pytest.approx(90.0 / crit, rel=1e-10)
    # random anisotropic points, floor 1: the exact rule flags exactly the
    # points whose floor-disk minimum (circle scan) exceeds the critical T2,
    # a strict subset of the radial shrink's
    rng = np.random.default_rng(23)
    s11, s12, s22, cv = _random_covs(nw, rng, cond_max=1e4)
    cv *= (10.0 ** rng.uniform(-3.0, -1.0, nw) / (s11 + s22))[:, None, None]
    s11, s12, s22 = cv[:, 0, 0], cv[:, 0, 1], cv[:, 1, 1]
    d2 = np.exp(2j * np.pi * rng.uniform(size=nw)) * rng.uniform(0.5, 3.0, nw)
    th2, ref2 = d2[:, None, None], np.zeros((nw, 1, 1), dtype=complex)
    kw2 = dict(floor=C.Floor(1.0, 0.0), detectors=['b'], modes=['m'], T2_critical=crit)
    e2 = C.discrepancy_candidates('x', th2, ref2, W61, cov_mean=cv[:, None, None], **kw2)
    r2 = C.discrepancy_candidates('x', th2, ref2, W61,
                                  T2=quad_inv(s11, s12, s22, d2)[:, None, None], **kw2)
    fe = sorted({x for c in e2 for x in c['omega_flagged']})
    fr = sorted({x for c in r2 for x in c['omega_flagged']})
    scan = np.array([t2_floor_min_scan(d2[i], s11[i], s12[i], s22[i], 1.0) for i in range(nw)])
    assert np.all(np.abs(scan / crit - 1) > 1e-6)                  # no point at the edge
    assert fe == W61[scan > crit].tolist()
    assert set(fe) < set(fr) and len(fe) > 0


# REV-498b3c6-05: candidate inputs and resolved register entries -----------------

def test_candidate_T2_and_cov_mean_inputs_are_checked_never_broadcast():
    rng = np.random.default_rng(2)
    th = 1.0 + 0.1 * rng.normal(size=(61, 3, 2)) + 0j
    ref = np.ones((61, 3, 2), dtype=complex)
    kw = dict(detectors=['a', 'b', 'c'], modes=['m', 'n'], T2_critical=45.0)
    good = np.full((61, 3, 2), 1e6)
    assert len(C.discrepancy_candidates('x', th, ref, W61, T2=good, **kw)) > 0
    nan, neg = good.copy(), good.copy()
    nan[7, 1, 0] = np.nan
    neg[7, 1, 0] = -1.0
    # a (61, 1, 1) T2 against a (61, 3, 2) field broadcast silently until 3572feb
    for bad in (np.full((61, 1, 1), 1e6), np.full((61, 3), 1e6), good[:-1], good[None],
                nan, neg):
        with pytest.raises(ValueError):
            C.discrepancy_candidates('x', th, ref, W61, T2=bad, **kw)
    # inf (a degenerate covariance) is a valid T2: a candidate outside the floor
    inf = np.zeros((61, 3, 2))
    inf[7, 1, 0] = np.inf
    c = C.discrepancy_candidates('x', th, ref, W61, T2=inf, **kw)
    assert [(x['observable'], x['omega_flagged']) for x in c] == [('b/m', [W61[7]])]
    cov = np.broadcast_to(np.eye(2), (61, 3, 2, 2, 2)).copy()
    with pytest.raises(ValueError):                              # alternatives, not both
        C.discrepancy_candidates('x', th, ref, W61, T2=good, cov_mean=cov, **kw)
    for bad in (cov[:, :1], cov[..., 0], np.eye(2)):
        with pytest.raises(ValueError):                          # the field shape + (2, 2)
            C.discrepancy_candidates('x', th, ref, W61, cov_mean=bad, **kw)
    with pytest.raises(ValueError):                              # T2_critical required
        C.discrepancy_candidates('x', th, ref, W61, detectors=['a', 'b', 'c'], modes=['m', 'n'],
                                 cov_mean=cov)


# REV-3572feb-01: the exact rule on the band's QR factor -------------------------

def aniso(rng, R, ratio, ang, n, center=TRUTH, sig=0.1):
    """n replica sets (R, n) around center: Gaussian along exp(i ang) with sd
    sig and across it with sd ratio x sig (the linearized phase jitter of the
    coverage fixture at any anisotropy; ratio and ang scalars or (n,))."""
    z = rng.standard_normal((R, n, 2))
    u = np.exp(1j * np.asarray(ang))
    return center + sig * u * (z[..., 0] + 1j * np.asarray(ratio) * z[..., 1])


def regime_replicas(ratio, R=10, seed=0, ang=0.7, center=TRUTH, sig=0.1):
    """The verifier's REV-3572feb-01 regime: R replicas (centred draws) along
    exp(i ang) with sd sig and a cross-axis sd ratio x sig, the reference 0.3
    se from the mean along the long axis, so the band's T2 is ~0.1 (passing)
    while the explicit covariance's eigenvalue ratio (~ratio^2) is below 64
    eps for ratio <= 1e-7."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((R, 2))
    z -= z.mean(axis=0)
    u = np.exp(1j * ang)
    x = center + sig * u * (z[:, 0] + 1j * ratio * z[:, 1])
    return x, center - 0.3 * sig * u * z[:, 0].std(ddof=1) / np.sqrt(R)


def factor_t2_exact(d, U):
    """d^T (U^T U)^-1 d EXACTLY: rational arithmetic (Fractions) on the
    doubles d = (Re, Im) and the upper-triangular U, |y|^2 with U^T y = d by
    forward substitution; inf for a zero diagonal. Rounded once, to a float."""
    from fractions import Fraction as Fr
    u11, u12, u22 = Fr(float(U[0, 0])), Fr(float(U[0, 1])), Fr(float(U[1, 1]))
    if u11 == 0 or u22 == 0:
        return np.inf
    y1 = Fr(float(np.real(d))) / u11
    y2 = (Fr(float(np.imag(d))) - u12 * y1) / u22
    return float(y1 * y1 + y2 * y2)


def factor_floor_min_dec(d, U, b, prec=90):
    """min over |e| <= b of (d - e)^T C^-1 (d - e) with C = U^T U formed
    exactly from the doubles (Decimal, prec digits): 0 inside the disk;
    outside, the KKT point e(mu) = (I + mu C)^-1 d = adj(I + mu C) d / det(I +
    mu C) at the multiplier mu >= 0 where |e(mu)| = b (|e(mu)| falls strictly
    from |d| > b to 0), found by bisection (no eigendecomposition, no
    Newton); then T2 = mu^2 e^T C e (d - e = mu C e). Returns a Decimal."""
    from decimal import Decimal as Dc, localcontext
    with localcontext() as ctx:
        ctx.prec = prec
        u11, u12, u22 = Dc(float(U[0, 0])), Dc(float(U[0, 1])), Dc(float(U[1, 1]))
        c11, c12, c22 = u11 * u11, u11 * u12, u12 * u12 + u22 * u22
        d1, d2, bb = Dc(float(np.real(d))), Dc(float(np.imag(d))), Dc(float(b))
        if d1 * d1 + d2 * d2 <= bb * bb:
            return Dc(0)

        def e_of(mu):
            a11, a12, a22 = 1 + mu * c11, mu * c12, 1 + mu * c22
            det = a11 * a22 - a12 * a12
            return (a22 * d1 - a12 * d2) / det, (a11 * d2 - a12 * d1) / det

        def outside(mu):
            e1, e2 = e_of(mu)
            return e1 * e1 + e2 * e2 > bb * bb
        lo, hi = Dc(0), 1 / (c11 + c22)
        while outside(hi):
            lo, hi = hi, 4 * hi
        tol = Dc(10) ** (10 - prec)
        while hi - lo > tol * hi:
            mid = (lo + hi) / 2
            if outside(mid):
                lo = mid
            else:
                hi = mid
        mu = (lo + hi) / 2
        e1, e2 = e_of(mu)
        return mu * mu * (c11 * e1 * e1 + 2 * c12 * e1 * e2 + c22 * e2 * e2)


def degenerate_rule(U):
    """hotelling_t2's documented degeneracy rule on an upper-triangular factor
    (DEGENERATE_RTOL = 1e-12 on the QR diagonal): the smaller diagonal entry
    at most 1e-12 x the largest entry, or all zero."""
    a = np.abs(np.asarray(U, dtype=float))
    big = np.maximum(np.maximum(a[..., 0, 0], a[..., 0, 1]), a[..., 1, 1])
    return (np.minimum(a[..., 0, 0], a[..., 1, 1]) <= 1e-12 * big) | (big == 0)


def t2_rounding(d, U):
    """The accuracy a double difference d allows in sqrt(T2) on the factor U:
    eps |d| / sigma_min(U) (a rounding of d along the short axis), with
    sigma_min = |u11 u22| / sigma_max."""
    U = np.asarray(U, dtype=float)
    smax = np.linalg.norm(U, ord=2, axis=(-2, -1))
    return EPS * np.abs(d) * smax / np.abs(U[..., 0, 0] * U[..., 1, 1])


def test_hotelling_cov_factor_is_the_upper_triangular_qr_factor_of_cov_mean():
    """cov_factor U (REV-3572feb-01) is upper triangular (lower-left exactly
    0) with U^T U = cov_mean = cov_scale x S/R (S by cov2, independent of the
    package) to ~1e-15 of the largest entry at any anisotropy (cross-axis sd
    ratio 1 to 1e-11), T2 = |U^-T d|^2, and U scales with sqrt(cov_scale).
    hotelling_band returns hotelling_t2's U."""
    rng = np.random.default_rng(61)
    R, n = 10, 60
    for ratio in (1.0, 1e-2, 1e-5, 1e-8, 1e-11):
        x = aniso(rng, R, ratio, rng.uniform(0.0, np.pi, n), n)
        h = C.hotelling_t2(x, TRUTH)
        U = h['cov_factor']
        assert U.shape == (n, 2, 2) and np.all(U[:, 1, 0] == 0.0)
        assert np.all(U[:, 0, 0] != 0.0) and np.all(U[:, 1, 1] != 0.0)
        s11, s12, s22 = cov2(x)
        S = np.stack([np.stack([s11, s12], -1), np.stack([s12, s22], -1)], -2) / R
        top = np.abs(S).max(axis=(-2, -1))[:, None, None]
        utu = np.einsum('nki,nkj->nij', U, U)
        assert np.max(np.abs(utu - S) / top) <= 2e-15
        assert np.max(np.abs(utu - h['cov_mean']) / top) <= 2e-15
        # T2 = d^T (U^T U)^-1 d = |y|^2 with U^T y = d (forward substitution),
        # both against the exact rational value, to the accuracy the doubles
        # allow (eps |d| / sigma_min(U) in sqrt(T2): the replica mean's
        # cross-axis part is rounding at small ratios)
        y1 = h['d'].real / U[:, 0, 0]
        y2 = (h['d'].imag - U[:, 0, 1] * y1) / U[:, 1, 1]
        ex = np.array([factor_t2_exact(h['d'][i], U[i]) for i in range(n)])
        tol = 4.0 * (t2_rounding(h['d'], U) + EPS * np.sqrt(ex))
        for t2 in (y1 * y1 + y2 * y2, h['T2']):
            assert np.all(np.abs(np.sqrt(t2) - np.sqrt(ex)) <= tol), ratio
            if ratio >= 1e-2:
                assert np.max(np.abs(t2 / ex - 1)) <= 1e-13
        for sc in (R, 1.0 / R, 2.5):
            hs = C.hotelling_t2(x, TRUTH, cov_scale=sc)
            assert np.all(hs['cov_factor'][:, 1, 0] == 0.0)
            assert np.allclose(hs['cov_factor'], np.sqrt(sc) * U, rtol=1e-15, atol=0)
            utu_s = np.einsum('nki,nkj->nij', hs['cov_factor'], hs['cov_factor'])
            assert np.max(np.abs(utu_s - sc * S) / (sc * top)) <= 2e-15
    reps, ref = _band_replicas(R)
    for sc in (1.0, 2.5):
        hb = C.hotelling_band(reps, ref, W61, shape_source='own', cov_scale=sc)
        assert hb['cov_factor'].shape == ref.shape + (2, 2)
        ht = C.hotelling_t2(reps, ref, cov_scale=sc)
        assert np.array_equal(hb['cov_factor'], ht['cov_factor'])
        utu = np.einsum('...ki,...kj->...ij', hb['cov_factor'], hb['cov_factor'])
        assert np.allclose(utu, hb['cov_mean'], rtol=0,
                           atol=2e-15 * np.abs(hb['cov_mean']).max())


def test_t2_beyond_floor_cov_factor_at_floor_zero_is_the_band_T2_to_sd_ratio_1e_11():
    """At floor 0 the exact rule on the band's cov_factor is the band's T2.
    For a generic difference: to 1e-13 relative at cross-axis sd ratios 1 to
    1e-11 (covariance eigenvalue ratios to 1e-22), and both equal the exact
    rational d^T (U^T U)^-1 d on the doubles to 1e-13. A difference along the
    long axis (the verifier's regime) has a T2 determined only to eps |d| /
    sigma_min(U) in sqrt(T2) (its cross-axis part is rounding): the rule and
    the band both hold that. The explicit cov_mean resolves these ratios only
    above 64 eps: inf from ratio 1e-8 down (the documented limit, pinned)."""
    rng = np.random.default_rng(71)
    R, n = 10, 40
    se = 0.1 / np.sqrt(R)
    for k in range(12):
        ang = rng.uniform(0.0, np.pi, n)
        x = aniso(rng, R, 10.0 ** -k, ang, n)
        ref = x.mean(axis=0) - 0.3 * se * np.exp(2j * np.pi * rng.uniform(size=n))
        h = C.hotelling_t2(x, ref)
        assert not h['degenerate'].any()
        U = h['cov_factor']
        f0 = C.t2_beyond_floor(h['mean'], ref, None, 0.0, cov_factor=U)
        ex = np.array([factor_t2_exact(h['d'][i], U[i]) for i in range(n)])
        assert np.max(np.abs(f0 / h['T2'] - 1)) <= 1e-13, k
        assert np.max(np.abs(f0 / ex - 1)) <= 1e-13, k
        assert np.max(np.abs(h['T2'] / ex - 1)) <= 1e-13, k
        m0 = C.t2_beyond_floor(h['mean'], ref, h['cov_mean'], 0.0)
        if k <= 6:
            assert np.all(np.isfinite(m0))
        if k >= 8:
            assert np.all(np.isinf(m0))                  # cov_mean's limit, not a goal
        ref_l = x.mean(axis=0) - 0.3 * se * np.exp(1j * ang)       # along the long axis
        hl = C.hotelling_t2(x, ref_l)
        fl = C.t2_beyond_floor(hl['mean'], ref_l, None, 0.0, cov_factor=hl['cov_factor'])
        exl = np.array([factor_t2_exact(hl['d'][i], hl['cov_factor'][i]) for i in range(n)])
        tol = 4.0 * t2_rounding(hl['d'], hl['cov_factor'])
        assert np.all(np.abs(np.sqrt(fl) - np.sqrt(exl)) <= tol), k
        assert np.all(np.abs(np.sqrt(hl['T2']) - np.sqrt(exl)) <= tol), k
        assert np.all(hl['T2'] < 1.0)                    # the regime: a passing point


def test_t2_beyond_floor_cov_factor_with_a_floor_against_a_high_precision_reference():
    """With a floor, the exact rule on cov_factor against an independent
    90-digit reference on the exactly formed U^T U (KKT multiplier by
    bisection, factor_floor_min_dec), at cross-axis sd ratios 1 to 1e-11 and
    four kinds of difference: a random direction; the short-axis coordinate
    near the floor; along the long axis; a generic far point. sqrt(T2) to
    2e-15 of sqrt(plain T2) (the problem's own scale; minima down to 1e-31 x
    plain T2 occur) and T2 to 1e-13 relative where it is at least 1e-4 x
    plain T2; never above the plain T2 or its radial shrink."""
    from decimal import Decimal as Dc
    rng = np.random.default_rng(7)
    R = 10
    worst_sq, worst_rel, n_out, n_posed = 0.0, 0.0, 0, 0
    for k in (0, 2, 4, 6, 8, 10, 11):
        for t in range(12):
            ang = rng.uniform(0.0, np.pi)
            x = aniso(rng, R, 10.0 ** -k, ang, 1)
            U = C.hotelling_t2(x, 0.0)['cov_factor'][0]
            assert not degenerate_rule(U)
            s_long = np.linalg.norm(U, ord=2)
            b = s_long * 10.0 ** rng.uniform(-1.0, 1.0)
            u = np.exp(1j * ang)
            kind = t % 4
            if kind == 0:
                d = b * (1 + 10.0 ** rng.uniform(-3, 1)) * np.exp(2j * np.pi * rng.uniform())
            elif kind == 1:
                d = u * b * (10.0 ** rng.uniform(-3, -0.1)
                             + 1j * (1 + rng.choice([-1, 1]) * 10.0 ** rng.uniform(-6, -1)))
            elif kind == 2:
                d = u * b * ((1 + 10.0 ** rng.uniform(-3, 1)) + 1e-6j)
            else:
                d = u * b * (0.3 + 1.5j)
            got = float(C.t2_beyond_floor(d, 0.0, None, b, cov_factor=U))
            plain = float(C.t2_beyond_floor(d, 0.0, None, 0.0, cov_factor=U))
            want = factor_floor_min_dec(d, U, b)
            if abs(d) <= b:
                assert got == 0.0 and want == 0
                continue
            n_out += 1
            assert got > 0.0
            worst_sq = max(worst_sq, float(abs(Dc(got).sqrt() - want.sqrt()) / Dc(plain).sqrt()))
            if want >= Dc('1e-4') * Dc(plain):
                n_posed += 1
                worst_rel = max(worst_rel, float(abs(Dc(got) - want) / want))
            assert got <= plain * (1 + 1e-13)
            assert got <= plain * (1.0 - b / abs(d)) ** 2 * (1 + 1e-12)
    assert n_out >= 70 and n_posed >= 30
    assert worst_sq <= 2e-15 and worst_rel <= 1e-13


def test_exact_rule_from_cov_factor_never_above_the_band_T2_or_its_radial_shrink():
    """On 400 replica sets (40 statistically isotropic, the rest cross-axis
    sd ratios down to 10^-11.5; differences in a random direction, along the
    long axis and along the short one), the exact rule on the band's
    cov_factor is never above the band's T2 or its radial shrink T2 (1 -
    b/|d|)_+^2: to 1e-12 (16 eps |d|/(|d| - b) near the circle) with a floor;
    at floor 0 the two equal to eps |d|/sigma_min(U) in sqrt(T2). Inside the
    floor disk it is 0. Hence discrepancy_candidates from cov_factor flags a
    subset of the radial shrink's points, and at floor 0 exactly the band's
    failing points."""
    rng = np.random.default_rng(29)
    R, n = 10, 400
    ratio = np.concatenate([np.ones(40), 10.0 ** -rng.uniform(0.0, 11.5, n - 40)])
    ang = rng.uniform(0.0, np.pi, n)
    x = aniso(rng, R, ratio, ang, n)
    kind = np.arange(n) % 3
    u = np.exp(1j * ang)
    dirs = np.where(kind == 0, np.exp(2j * np.pi * rng.uniform(size=n)),
                    np.where(kind == 1, u, 1j * u * ratio))
    ref = x.mean(axis=0) - dirs * (0.1 / np.sqrt(R)) * 10.0 ** rng.uniform(-1.0, 1.0, n)
    h = C.hotelling_t2(x, ref)
    assert not h['degenerate'].any()
    T2, U, dn = h['T2'], h['cov_factor'], np.abs(h['d'])
    f0 = C.t2_beyond_floor(h['mean'], ref, None, 0.0, cov_factor=U)
    assert np.all(np.abs(np.sqrt(f0) - np.sqrt(T2)) <= 8.0 * t2_rounding(h['d'], U))
    generic = kind == 0
    assert np.all(f0[generic] <= T2[generic] * (1 + 1e-13))
    for frac in (0.1, 0.5, 0.9, 0.99, 0.999):
        got = C.t2_beyond_floor(h['mean'], ref, None, frac * dn, cov_factor=U)
        radial = T2 * (1.0 - frac) ** 2
        tol = max(1e-12, 16.0 * EPS / (1.0 - frac))
        assert np.all(got > 0.0)
        assert np.all(got <= T2 * (1 + 1e-12)), frac
        assert np.all(got <= radial * (1 + tol)), frac
    assert np.all(C.t2_beyond_floor(h['mean'], ref, None, 1.2 * dn, cov_factor=U) == 0.0)
    # the candidates: a (50, 4, 2) field on 50 omegas, floors relative to |ref| ~ 2.5
    w = np.logspace(-2.0, 4.0, 50)
    shp = (50, 4, 2)
    th, rf = h['mean'].reshape(shp), ref.reshape(shp)
    kw = dict(detectors=['a', 'b', 'c', 'd'], modes=['m', 'n'], T2_critical=2.0)
    assert np.all(np.abs(T2 / 2.0 - 1) > 1e-4)          # no point at the edge
    flagged = lambda cs: {(c['observable'], c['band'], x) for c in cs for x in c['omega_flagged']}
    ex0 = flagged(C.discrepancy_candidates('x', th, rf, w, cov_factor=U.reshape(shp + (2, 2)),
                                           **kw))
    rad0 = flagged(C.discrepancy_candidates('x', th, rf, w, T2=T2.reshape(shp), **kw))
    assert ex0 == rad0 and len(ex0) > 50
    n_strict = 0
    for er in (1e-3, 1e-2, 3e-2):
        fl = C.Floor(0.0, er)
        ex = flagged(C.discrepancy_candidates('x', th, rf, w, floor=fl,
                                              cov_factor=U.reshape(shp + (2, 2)), **kw))
        rad = flagged(C.discrepancy_candidates('x', th, rf, w, floor=fl, T2=T2.reshape(shp),
                                               **kw))
        assert ex <= rad and len(ex) > 0
        n_strict += len(rad - ex)
    assert n_strict > 0                                  # anisotropic: radial over-flags


@pytest.mark.parametrize('ratio', [1e-7, 1e-8, 1e-9, 1e-10, 1e-11])
def test_verifier_regime_cov_factor_no_candidate_and_the_pinned_cov_mean_limit(ratio):
    """REV-3572feb-01, the verifier's regime (R = 10, cross/long-axis sd ratio
    1e-7 to 1e-11, the difference along the long axis): the band's QR T2 is
    finite, not degenerate and passing (~0.1 against 44.98). The exact rule
    on the band's cov_factor stays below it: no candidate, at floor 0 and with
    a floor, as the radial shrink of the band's T2. The explicit cov_mean
    cannot resolve this covariance (eigenvalue ratio below 64 eps: singular,
    inf outside the floor) and makes 1 candidate. That is PINNED as the
    documented limit of the cov_mean input (a band's caller passes
    cov_factor), not as a desired behaviour."""
    R = 10
    x, ref = regime_replicas(ratio)
    h = C.hotelling_t2(x[:, None, None, None], np.full((1, 1, 1), ref))
    crit = t2_crit_closed(R, sidak(13))
    t2 = float(h['T2'].item())
    assert not h['degenerate'].any() and 0.0 < t2 < 1.0 < crit
    ev = np.linalg.eigvalsh(h['cov_mean'][0, 0, 0])
    assert ev[0] <= 64.0 * EPS * ev[1]                   # (precondition: unresolvable 2 x 2)
    th, rf = h['mean'], np.full((1, 1, 1), ref, dtype=complex)
    for fl in (C.Floor(), C.Floor(0.0, 1e-6)):
        b = fl.bound(rf)
        got = C.t2_beyond_floor(th, rf, None, b, cov_factor=h['cov_factor'])
        assert np.isfinite(got).all()
        tol = 4.0 * t2_rounding(h['d'], h['cov_factor']).item()
        assert np.sqrt(got.item()) <= np.sqrt(t2) + tol
        assert np.isinf(C.t2_beyond_floor(th, rf, h['cov_mean'], b)).all()
        kw = dict(detectors=['births'], modes=['nu'], bands=(('all', 0.1, 10.0),), floor=fl,
                  T2_critical=crit)
        assert C.discrepancy_candidates('mc_vs_det', th, rf, [1.0], cov_factor=h['cov_factor'],
                                        **kw) == []
        assert C.discrepancy_candidates('mc_vs_det', th, rf, [1.0], T2=h['T2'], **kw) == []
        cm = C.discrepancy_candidates('mc_vs_det', th, rf, [1.0], cov_mean=h['cov_mean'], **kw)
        assert len(cm) == 1 and cm[0]['max_T2_excess_over_critical'] == np.inf


def test_exact_rule_from_cov_factor_is_inf_exactly_where_hotelling_t2_is_degenerate():
    """Outside the floor disk the exact rule on cov_factor is inf exactly
    where hotelling_t2's degeneracy rule holds on the factor (all zero, u22 =
    0, u11 = 0, a diagonal ratio <= 1e-12, an off-diagonal 1e12 x the
    diagonal), and 0 inside or on the disk (d = 0 at floor 0 included); a
    diagonal ratio just above 1e-12 is finite. Replica sets that make
    hotelling_t2 degenerate give the same, and on 2000 sets with cross-axis
    sd ratios across the threshold (10^-14.5 to 10^-10.5) the rule's inf
    points are exactly hotelling_t2's degenerate ones (inf T2), with and
    without a floor."""
    assert C.DEGENERATE_RTOL == 1e-12
    th = np.array([3.0 + 1e-3j, 0.1 + 0.1j, 0.0, 0.5 + 0.0j])     # outside, inside, 0, on
    b = np.array([0.5, 0.5, 0.0, 0.5])
    singular = {'zeros': np.zeros((2, 2)), 'u22 = 0': [[1.0, 2.0], [0.0, 0.0]],
                'u11 = 0': [[0.0, 2.0], [0.0, 1.0]], 'diag(1, 1e-13)': np.diag([1.0, 1e-13]),
                'diag(1e-13, 1)': np.diag([1e-13, 1.0]), 'diag(1, 1e-12)': np.diag([1.0, 1e-12]),
                'off-diagonal 1e12': [[1.0, 1e12], [0.0, 1.0]],
                'QR signs': [[-1.0, 0.3], [0.0, -1e-13]]}
    for name, Uf in singular.items():
        Uf = np.asarray(Uf, dtype=float)
        assert degenerate_rule(Uf), name
        out = C.t2_beyond_floor(th, 0.0, None, b, cov_factor=Uf)
        assert np.isinf(out[0]) and out[0] > 0, name
        assert np.all(out[1:] == 0.0), name
    regular = {'diag(1, 1e-12+)': np.diag([1.0, np.nextafter(1e-12, 1.0)]),
               'off-diagonal 1e12-': [[1.0, 1e12 * (1 - 4 * EPS)], [0.0, 1.0]],
               'diag(1, 1e-11)': np.diag([1.0, 1e-11])}
    for name, Uf in regular.items():
        Uf = np.asarray(Uf, dtype=float)
        assert not degenerate_rule(Uf), name
        out = C.t2_beyond_floor(th, 0.0, None, b, cov_factor=Uf)
        assert np.isfinite(out[0]) and out[0] > 0 and np.all(out[1:] == 0.0), name
        want = float(factor_floor_min_dec(th[0], Uf, b[0]))
        assert out[0] == pytest.approx(want, rel=1e-9), name
    # replica sets that hotelling_t2 calls degenerate
    rng = np.random.default_rng(5)
    R = 10
    sets = {'same': np.full(R, 0.3 + 0.4j),
            'real only': (1.0 + 0.01 * rng.normal(size=R)).astype(complex),
            'imag only': 1.0 + 1j * (0.5 + 0.01 * rng.normal(size=R)),
            'line': (1 + 1j) * rng.normal(size=R),
            'tiny imag': 1.0 + 0.01 * rng.normal(size=R) + 1e-15j * rng.normal(size=R)}
    for name, xs in sets.items():
        h = C.hotelling_t2(xs[:, None], np.array([xs.mean() + 0.5]))
        assert h['degenerate'].all() and np.isinf(h['T2']).all(), name
        Uf = h['cov_factor'][0]
        assert Uf[1, 0] == 0.0 and degenerate_rule(Uf), name
        out = C.t2_beyond_floor(xs.mean() + np.array([0.5, 0.1, 0.0]), xs.mean(), None,
                                np.array([0.2, 0.2, 0.0]), cov_factor=Uf)
        assert np.isinf(out[0]) and np.all(out[1:] == 0.0), name
    assert np.all(C.hotelling_t2(sets['same'], 0.0)['cov_factor'] == 0.0)
    hr = C.hotelling_t2(sets['real only'], 0.0)['cov_factor']
    assert hr[0, 0] != 0.0 and hr[0, 1] == 0.0 and hr[1, 1] == 0.0           # u22 = 0
    assert C.hotelling_t2(sets['imag only'], 0.0)['cov_factor'][0, 0] == 0.0  # u11 = 0
    # across the threshold
    rng = np.random.default_rng(83)
    n = 2000
    xs = aniso(rng, R, 10.0 ** rng.uniform(-14.5, -10.5, n), rng.uniform(0.0, np.pi, n), n)
    ref = xs.mean(axis=0) + 0.05 * np.exp(2j * np.pi * rng.uniform(size=n))
    h = C.hotelling_t2(xs, ref)
    deg = h['degenerate']
    assert 200 < deg.sum() < n - 200
    assert np.array_equal(deg, degenerate_rule(h['cov_factor']))
    assert np.array_equal(deg, np.isinf(h['T2']))
    dn = np.abs(h['d'])
    for frac in (0.0, 0.5):
        out = C.t2_beyond_floor(h['mean'], ref, None, frac * dn, cov_factor=h['cov_factor'])
        assert np.array_equal(np.isinf(out), deg), frac
        assert np.all(out[~deg] > 0.0), frac
    assert np.all(C.t2_beyond_floor(h['mean'], ref, None, 1.5 * dn,
                                    cov_factor=h['cov_factor']) == 0.0)


def test_exact_rule_from_an_exactly_isotropic_cov_factor_any_basis():
    """REV-02c9ff8-01 (a): an exactly isotropic factor U = s diag(+-1, +-1)
    (cov = s^2 I; every direction is an eigenvector, so the rule must pick
    some basis) gives the isotropic closed form (|d| - b)_+^2 / s^2: d = 3 +
    4i, s = 2: 25/4 = 6.25 at floor 0, 16/4 = 4 at floor 1, 1/16 at 4.5, 0 on
    and inside the circle; the same values at s = 2^-330 with d and the floor
    scaled by 2^-331 (exact; the extreme-magnitude path), and (5 - b)_+^2 /
    0.09 at s = 0.3; for all four sign patterns (the QR's free row signs).

    The replica set (+1, -1, +i, -i) x 2 (R = 8) is exactly isotropic: its
    centred replicas are (+-1, 0) and (0, +-1) twice, so X^T X = 4 I, the
    sample covariance S = (4/7) I and cov_mean = S/8 = I/14; T2 = 14 |d|^2,
    3.5 at d = -(0.3 + 0.4i) and 87.5 at d = -(1.5 + 2i); with a floor b,
    14 (|d| - b)^2. Through hotelling_band its QR factor is exactly isotropic
    (precondition) and the exact rule on it reproduces these values; with
    the band's critical T2 (R = 8, 13-point Sidak: 69.28, the closed form)
    discrepancy_candidates flags exactly the 87.5 points at floor 0 and at
    floor 0.1 (80.64), none at floor 0.3 (67.76), as the radial shrink does
    (equal for an isotropic covariance). A rule that dropped the isotropic
    basis would return 0 here: a silent non-candidate."""
    d = 3.0 + 4.0j                                                     # |d| = 5
    quarter = {0.0: 6.25, 1.0: 4.0, 4.5: 0.0625, 5.0: 0.0, 6.0: 0.0}  # (5 - b)_+^2 / 4
    for s, a in ((2.0, 1.0), (2.0 ** -330, 2.0 ** -331), (0.3, 1.0)):  # U = s ..., d, b x a
        for sg in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
            U = np.diag([sg[0] * s, sg[1] * s])
            for b, w4 in quarter.items():
                want = w4 if s != 0.3 else max(5.0 - b, 0.0) ** 2 / 0.09
                got = float(C.t2_beyond_floor(a * d, 0.0, None, a * b, cov_factor=U))
                if want == 0.0:
                    assert got == 0.0, (s, sg, b)
                else:
                    assert got == pytest.approx(want, rel=1e-14, abs=0), (s, sg, b)
    # the exactly isotropic replica set through hotelling_band
    R = 8
    pattern = np.array([1, -1, 1j, -1j, 1, -1, 1j, -1j])
    reps = pattern[:, None, None, None] * np.ones((1, 61, 1, 1))       # mean exactly 0
    big = [7, 25, 47]                                                  # off the band edges
    ref = np.full((61, 1, 1), 0.3 + 0.4j)
    ref[big] = 1.5 + 2.0j
    hb = C.hotelling_band(reps, ref, W61, shape_source='own', detectors=['births'],
                          modes=['nu'])
    U = hb['cov_factor']
    assert np.all(U[..., 0, 1] == 0.0) and np.all(U[..., 1, 0] == 0.0)
    assert np.all(np.abs(U[..., 0, 0]) == np.abs(U[..., 1, 1]))        # exactly isotropic
    assert np.allclose(np.abs(U[..., 0, 0]), np.sqrt(1.0 / 14.0), rtol=1e-15, atol=0)
    crit = hb['T2_critical']
    assert crit == pytest.approx(t2_crit_closed(R, sidak(13)), rel=1e-11)
    assert 67.76 < crit < 80.64
    small = np.ones(61, dtype=bool)
    small[big] = False
    t2 = hb['T2'][:, 0, 0]
    assert np.allclose(t2[small], 3.5, rtol=1e-14, atol=0)
    assert np.allclose(t2[big], 87.5, rtol=1e-14, atol=0)
    flagged = lambda cs: sorted(x for c in cs for x in c['omega_flagged'])
    kw = dict(detectors=['births'], modes=['nu'], T2_critical=crit)
    for b, w_small, w_big in ((0.0, 3.5, 87.5), (0.1, 2.24, 80.64), (0.3, 0.56, 67.76)):
        got = C.t2_beyond_floor(hb['mean'], ref, None, b, cov_factor=U)[:, 0, 0]
        assert np.allclose(got[small], w_small, rtol=1e-13, atol=0), b
        assert np.allclose(got[big], w_big, rtol=1e-13, atol=0), b
        fl = C.Floor(b)
        cf = C.discrepancy_candidates('mc_vs_det', hb['mean'], ref, W61, floor=fl,
                                      cov_factor=U, **kw)
        rad = C.discrepancy_candidates('mc_vs_det', hb['mean'], ref, W61, floor=fl,
                                       T2=hb['T2'], **kw)
        want = sorted(W61[big].tolist()) if w_big > crit else []
        assert flagged(cf) == want == flagged(rad), b
        for c in cf:
            assert c['candidate_rule'] == 'exact_floor_disk'
            assert c['max_T2_excess_over_critical'] == pytest.approx(w_big / crit, rel=1e-13)


def test_t2_beyond_floor_a_floor_above_1e_30_d_is_a_floor():
    """REV-02c9ff8-01 (b): only a floor at or below 1e-30 |d| counts as no
    floor (the plain T2, as documented); one between 1e-30 |d| and 1e-8 |d|
    on an anisotropic factor still moves T2. U = diag(1, 1e-10) (cov =
    diag(1, 1e-20)), d = 1 + 1e-9i: the plain T2 is 1 + 100 = 101. A floor b
    = 2e-9 absorbs the whole cross-axis part (e ~ (sqrt(b^2 - 1e-18),
    1e-9)): T2 = (1 - sqrt(3) 1e-9)^2 = 0.99999999653589838. b = 1e-12
    shortens the cross-axis difference by 1e-3: 1 + (1e-9 - 1e-12)^2 / 1e-20
    = 100.8001. U = diag(1, 1e-11), d = 1 + 1e-11i: the plain T2 is 2; b =
    1e-14 gives 1 + (1 - 1e-3)^2 = 1.998001 and b = 1e-20 (1e-20 |d|) 1 + (1
    - 1e-9)^2 = 1.999999998. These closed forms neglect terms of at most
    1e-18 relative (the small leftover components of the minimizer e); each
    value is checked against them and against the 90-digit Decimal
    reference (factor_floor_min_dec), both to 1e-13, and the plain T2
    against the exact rational value. A floor of 1e-31 |d| gives the plain
    T2 itself."""
    cases = ((np.diag([1.0, 1e-10]), 1.0 + 1e-9j, 101.0,
              ((2e-9, (1.0 - np.sqrt(3.0) * 1e-9) ** 2), (1e-12, 100.8001))),
             (np.diag([1.0, 1e-11]), 1.0 + 1e-11j, 2.0,
              ((1e-14, 1.998001), (1e-20, 1.999999998))))
    for U, d, plain_want, floors in cases:
        assert not degenerate_rule(U)
        plain = float(C.t2_beyond_floor(d, 0.0, None, 0.0, cov_factor=U))
        assert plain == pytest.approx(factor_t2_exact(d, U), rel=1e-15)
        assert plain == pytest.approx(plain_want, rel=1e-15)
        for b, closed in floors:
            assert 1e-30 * abs(d) < b < 1e-8 * abs(d)
            got = float(C.t2_beyond_floor(d, 0.0, None, b, cov_factor=U))
            want = float(factor_floor_min_dec(d, U, b))
            assert want == pytest.approx(closed, rel=1e-13, abs=0), (d, b)
            assert got == pytest.approx(want, rel=1e-13, abs=0), (d, b)
            assert want < plain * (1.0 - 1e-10), (d, b)               # the floor matters
        assert float(C.t2_beyond_floor(d, 0.0, None, 1e-31 * abs(d), cov_factor=U)) == plain


def test_t2_beyond_floor_is_scale_invariant_at_extreme_magnitudes():
    """T2 is invariant under d, floor -> a d, a floor with cov -> a^2 cov (U
    -> a U). The cov_factor path holds it from a = 2^-1000 to 1e300, with no
    warning. For a power of two the rescaling is exact, and at floor 0 the
    value (sum c_i^2 / s_i, no pow) is bitwise the unscaled one. With a
    floor the Newton iteration evaluates h^-1/2 and h^-3/2, and numpy's SIMD
    float64 power is not scale-equivariant (a power-of-two-scaled argument
    can round differently, REV-02c9ff8-01: about 2e-5 to 7e-4 of arguments
    by CPU dispatch), so there it holds to 16 eps (3.6e-15) relative: on
    this case a pow result off by up to k ulps at every Newton step moves T2
    by at most 2k eps (test-author probe, k = 1, 2, 4, 4000 random draws
    each; T2's conditioning |d|/(|d| - b) is 1.7 at b = 0.4 |d|), so 16 eps
    allows 8 ulps. The cov_mean path's a = 1e-150 (cov ~1e-300) and 1e150
    cases, which gave 0 after an overflow warning and NaN until 2c1e48a, are
    finite and equal to the unscaled value. A T2 beyond the double range is
    inf above it and 0 below it, never NaN; within it, the exponent is
    carried exactly."""
    import warnings
    rng = np.random.default_rng(97)
    x = aniso(rng, 10, 0.01, 0.4, 1)[:, 0]
    h = C.hotelling_t2(x, x.mean() - 0.05 - 0.02j)
    U, d = h['cov_factor'], complex(h['d'])
    x2 = aniso(rng, 10, 0.3, 1.1, 1)[:, 0]            # cond(cov) ~ 10 for the cov_mean path
    h2 = C.hotelling_t2(x2, x2.mean() - 0.04 + 0.03j)
    cm, d2 = h2['cov_mean'], complex(h2['d'])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for frac in (0.0, 0.4):
            b = frac * abs(d)
            base = float(C.t2_beyond_floor(d, 0.0, None, b, cov_factor=U))
            assert 0.0 < base < np.inf
            for a in (2.0 ** -1000, 2.0 ** -600, 2.0 ** -130, 2.0 ** 130, 2.0 ** 600, 2.0 ** 996):
                v = float(C.t2_beyond_floor(a * d, 0.0, None, a * b, cov_factor=a * U))
                if frac == 0.0:
                    assert v == base, a                  # no pow at floor 0: bitwise
                else:
                    assert v == pytest.approx(base, rel=16.0 * EPS, abs=0), a
            for a in (1e-300, 1e-200, 1e-150, 1e-100, 1e-40, 1e40, 1e100, 1e150, 1e200, 1e300):
                v = float(C.t2_beyond_floor(a * d, 0.0, None, a * b, cov_factor=a * U))
                assert v == pytest.approx(base, rel=3e-14, abs=0), (frac, a)
            b2 = frac * abs(d2)
            base2 = float(C.t2_beyond_floor(d2, 0.0, cm, b2))
            assert 0.0 < base2 < np.inf
            for a in (1e-150, 1e150, 2.0 ** -500, 2.0 ** 500):
                v = float(C.t2_beyond_floor(a * d2, 0.0, a * a * cm, a * b2))
                assert v == pytest.approx(base2, rel=1e-13, abs=0), (frac, a)
        base0 = float(C.t2_beyond_floor(d, 0.0, None, 0.0, cov_factor=U))
        # d and U on independent scales: T2 x 1e300 / 1e-300 exactly carried, beyond: inf / 0
        assert float(C.t2_beyond_floor(d, 0.0, None, 0.0, cov_factor=1e-150 * U)) == \
            pytest.approx(base0 * 1e300, rel=3e-14)
        assert float(C.t2_beyond_floor(1e-150 * d, 0.0, None, 0.0, cov_factor=U)) == \
            pytest.approx(base0 * 1e-300, rel=3e-14)
        assert float(C.t2_beyond_floor(1e100 * d, 0.0, None, 0.0, cov_factor=1e-200 * U)) == np.inf
        assert float(C.t2_beyond_floor(1e-200 * d, 0.0, None, 0.0, cov_factor=1e100 * U)) == 0.0


def test_t2_beyond_floor_cov_factor_refusals_and_a_nan_result_raises(monkeypatch):
    """cov_factor must be upper triangular (a non-zero lower-left entry, the
    transposed factor included, is refused), (..., 2, 2) and finite; exactly
    one of cov_mean and cov_factor; the bound is required. The QR's row signs
    do not matter (U^T U is the covariance). A NaN result is a RuntimeError,
    never a silent non-candidate (NaN > critical is False): injected here
    through the variances, on both paths and through discrepancy_candidates."""
    U = np.array([[-0.8, 0.3], [0.0, 0.2]])
    cov = U.T @ U
    d = 1.0 + 1.0j
    base = float(C.t2_beyond_floor(d, 0.0, None, 0.3, cov_factor=U))
    assert base == pytest.approx(float(factor_floor_min_dec(d, U, 0.3)), rel=1e-12)
    assert base == pytest.approx(float(C.t2_beyond_floor(d, 0.0, cov, 0.3)), rel=1e-12)
    for flip in (np.diag([-1.0, 1.0]), np.diag([1.0, -1.0]), -np.eye(2)):
        assert float(C.t2_beyond_floor(d, 0.0, None, 0.3, cov_factor=flip @ U)) == \
            pytest.approx(base, rel=1e-15)
    for bad in ([[1.0, 0.0], [0.2, 1.0]], [[1.0, 0.3], [1e-300, 1.0]], U.T):
        with pytest.raises(ValueError, match='upper triangular'):
            C.t2_beyond_floor(d, 0.0, None, 0.3, cov_factor=np.asarray(bad, dtype=float))
    with pytest.raises(ValueError, match='exactly one'):
        C.t2_beyond_floor(d, 0.0, cov, 0.3, cov_factor=U)
    for call in (lambda: C.t2_beyond_floor(d, 0.0, None, 0.3),
                 lambda: C.t2_beyond_floor(d, 0.0, bound=0.3)):
        with pytest.raises(ValueError, match='exactly one'):
            call()
    for kw in (dict(cov_factor=U), dict(cov_mean=cov)):
        with pytest.raises(ValueError, match='bound'):
            C.t2_beyond_floor(d, 0.0, **kw)
    with pytest.raises(ValueError, match='bound'):
        C.t2_beyond_floor(d, 0.0, cov)
    for bad in (np.eye(3), np.ones(2), np.ones((2, 3)), np.ones((3, 2)), np.float64(1.0)):
        with pytest.raises(ValueError):
            C.t2_beyond_floor(d, 0.0, None, 0.3, cov_factor=bad)
    with pytest.raises(ValueError):                             # shapes that do not broadcast
        C.t2_beyond_floor(np.full(3, d), 0.0, None, 0.3, cov_factor=np.broadcast_to(U, (4, 2, 2)))
    for bad in (np.nan, np.inf):
        Ub = U.copy()
        Ub[0, 1] = bad
        with pytest.raises(ValueError, match='non-finite'):
            C.t2_beyond_floor(d, 0.0, None, 0.3, cov_factor=Ub)
    with pytest.raises(ValueError):
        C.t2_beyond_floor(d, 0.0, None, -0.1, cov_factor=U)
    # broadcasting over a field equals the element-wise calls
    rng = np.random.default_rng(3)
    th = rng.normal(size=(61, 3, 2)) + 1j * rng.normal(size=(61, 3, 2))
    Uf = np.triu(rng.normal(size=(61, 3, 2, 2, 2)))
    bf = rng.uniform(0.0, 1.5, (61, 3, 2))
    got = C.t2_beyond_floor(th, 0.0, None, bf, cov_factor=Uf)
    assert got.shape == (61, 3, 2)
    for i in ((0, 0, 0), (17, 1, 1), (60, 2, 0)):
        assert float(C.t2_beyond_floor(th[i], 0.0, None, bf[i], cov_factor=Uf[i])) == \
            pytest.approx(got[i], rel=1e-15)
    # a NaN result raises
    real_factor_eigh, real_eigh = C._factor_eigh, np.linalg.eigh

    def nan_factor_eigh(u):
        s, q, e = real_factor_eigh(u)
        s = s.copy()
        s[:, 0] = np.nan
        return s, q, e

    def nan_eigh(a):
        s, q = real_eigh(a)
        s = s.copy()
        s[..., 0] = np.nan
        return s, q
    monkeypatch.setattr(C, '_factor_eigh', nan_factor_eigh)
    for b in (0.0, 0.3):
        with pytest.raises(RuntimeError, match='NaN'):
            C.t2_beyond_floor(d, 0.0, None, b, cov_factor=U)
    field = np.full((61, 1, 1), d)
    with pytest.raises(RuntimeError, match='NaN'):
        C.discrepancy_candidates('x', field, np.zeros((61, 1, 1), dtype=complex), W61,
                                 detectors=['b'], modes=['m'], T2_critical=45.0,
                                 cov_factor=np.broadcast_to(U, (61, 1, 1, 2, 2)))
    monkeypatch.undo()
    monkeypatch.setattr(np.linalg, 'eigh', nan_eigh)
    for b in (0.0, 0.3):
        with pytest.raises(RuntimeError, match='NaN'):
            C.t2_beyond_floor(d, 0.0, cov, b)


def test_candidates_from_cov_factor_record_rule_and_input_checks():
    """discrepancy_candidates(cov_factor=...) (REV-3572feb-01) applies the
    exact rule to the band's QR factor: recorded as 'exact_floor_disk' with
    the cov_mean statistic plus '; covariance from its QR factor', the excess
    the floor-disk minimum over the critical T2. On a resolvable covariance it
    flags the same points as cov_mean; at floor 0 the band's failing points.
    T2, cov_mean and cov_factor are alternatives (any two, or all three:
    ValueError); cov_factor needs T2_critical and the field shape + (2, 2)
    (never broadcast), upper triangular."""
    R = 10
    reps, ref = _band_replicas(R)                                # (R, 61, 2, 1), 1 % noise
    shift = np.ones((61, 2, 1), dtype=complex)
    shift[[3, 18, 33, 52], 0, 0] = 1.0 + 0.04j                   # ~13 se: T2 well above crit
    shift[[8, 40], 1, 0] = 1.04
    ref = ref * shift
    hb = C.hotelling_band(reps, ref, W61, shape_source='own', detectors=['births', 'production'],
                          modes=['nu'])
    crit = hb['T2_critical']
    assert np.all(np.abs(hb['T2'] / crit - 1) > 1e-6)
    kw = dict(detectors=['births', 'production'], modes=['nu'], T2_critical=crit)
    keys = lambda cs: [(c['observable'], c['band'], c['omega_flagged']) for c in cs]
    for fl in (C.Floor(), C.Floor(0.0, 3e-3)):
        cf = C.discrepancy_candidates('mc_vs_det', hb['mean'], ref, W61, floor=fl,
                                      cov_factor=hb['cov_factor'], **kw)
        cm = C.discrepancy_candidates('mc_vs_det', hb['mean'], ref, W61, floor=fl,
                                      cov_mean=hb['cov_mean'], **kw)
        assert len(cf) > 0 and keys(cf) == keys(cm)
        excess = C.t2_beyond_floor(hb['mean'], ref, None, fl.bound(ref),
                                   cov_factor=hb['cov_factor'])
        for c, c2 in zip(cf, cm):
            assert c['candidate_rule'] == 'exact_floor_disk' == c2['candidate_rule']
            assert c['statistic'].endswith('; covariance from its QR factor')
            assert not c2['statistic'].endswith('; covariance from its QR factor')
            assert c['statistic'] == c2['statistic'] + '; covariance from its QR factor'
            assert c['floor'] == fl.record()
            j = ['births/nu', 'production/nu'].index(c['observable'])
            pts = np.isin(W61, c['omega_flagged'])
            assert np.all(excess[pts, j, 0] > crit)
            assert c['max_T2_excess_over_critical'] == pytest.approx(
                c2['max_T2_excess_over_critical'], rel=1e-10)
        if fl.eps_rel == 0.0:
            fails = {(o, float(w)) for j, o in enumerate(['births/nu', 'production/nu'])
                     for w in W61[hb['T2'][:, j, 0] > crit]}
            assert {(c['observable'], w) for c in cf for w in c['omega_flagged']} == fails
            assert len(fails) >= 6
    good = hb['cov_factor']
    th = hb['mean']
    for extra in (dict(T2=hb['T2']), dict(cov_mean=hb['cov_mean']),
                  dict(T2=hb['T2'], cov_mean=hb['cov_mean'])):
        with pytest.raises(ValueError, match='cov_factor'):
            C.discrepancy_candidates('x', th, ref, W61, cov_factor=good, **extra, **kw)
    with pytest.raises(ValueError, match='cov_mean'):
        C.discrepancy_candidates('x', th, ref, W61, cov_mean=hb['cov_mean'], T2=hb['T2'], **kw)
    with pytest.raises(ValueError, match='cov_factor needs T2_critical'):
        C.discrepancy_candidates('x', th, ref, W61, detectors=['births', 'production'],
                                 modes=['nu'], cov_factor=good)
    for bad in (good[:, :1], good[..., 0], good[:-1], good[None], np.eye(2),
                np.broadcast_to(good[:, :, :1], (61, 2, 2, 2, 2))):
        with pytest.raises(ValueError):
            C.discrepancy_candidates('x', th, ref, W61, cov_factor=bad, **kw)
    with pytest.raises(ValueError, match='upper triangular'):
        C.discrepancy_candidates('x', th, ref, W61, cov_factor=np.swapaxes(good, -1, -2), **kw)


def _entry(eid, match, status=None):
    e = {'id': eid, 'match': match, 'cause_hypothesis': 'c', 'owner': 'o',
         'next_experiment': 'n'}
    if status is not None:
        e['status'] = status
    return e


def test_resolved_register_entries_register_nothing_and_recurrences_are_listed(tmp_path):
    reg = C.register_from_dict({'name': 'r', 'entries': [
        _entry('old', {'band': '1e3..1e4'}, 'resolved'),
        _entry('live', {'band': '1e2..1e3'}, 'explained'),
        _entry('dflt', {'observable': 'p/*'}),                  # status omitted: open
        _entry('opn', {'comparison': 'y'}, 'open')]})
    only_resolved = {'comparison': 'x', 'observable': 'b/m', 'band': '1e3..1e4'}
    live = {'comparison': 'x', 'observable': 'b/m', 'band': '1e2..1e3'}
    both = {'comparison': 'x', 'observable': 'p/m', 'band': '1e3..1e4'}
    opened = {'comparison': 'y', 'observable': 'b/m', 'band': '1e1..1e2'}
    assert reg.match(only_resolved) == [] and reg.recurrences(only_resolved) == ['old']
    assert reg.match(live) == ['live'] and reg.recurrences(live) == []
    assert reg.match(both) == ['dflt'] and reg.recurrences(both) == ['old']
    assert reg.match(opened) == ['opn'] and reg.recurrences(opened) == []
    # a candidate only a resolved entry matches has come back: unregistered,
    # exit 1 under require_registered, listed as a recurrence
    r = C.reconcile([only_resolved], reg, require_registered=True)
    assert r['exit_code'] == 1 and not r['passed']
    assert r['unregistered'] == [only_resolved]
    assert r['recurrences'] == [dict(only_resolved, resolved_entries=['old'], registered=False)]
    assert r['candidates'][0]['registered_by'] == []
    assert r['candidates'][0]['recurrence_of'] == ['old']
    assert 'old' not in r['unused_entries']
    nr = C.reconcile([only_resolved], reg)                       # not required: exit 0
    assert nr['exit_code'] == 0 and len(nr['recurrences']) == 1
    # resolved plus a live entry: registered (exit 0), still a recurrence
    r2 = C.reconcile([live, both, opened], reg, require_registered=True)
    assert r2['exit_code'] == 0 and r2['unregistered'] == []
    assert r2['recurrences'] == [dict(both, resolved_entries=['old'], registered=True)]
    assert [x['registered_by'] for x in r2['candidates']] == [['live'], ['dflt'], ['opn']]
    assert [x['recurrence_of'] for x in r2['candidates']] == [[], ['old'], []]
    assert r2['unused_entries'] == []
    # the same through a pinned YAML register (the schema accepts the status)
    p, sha = _write(tmp_path / 'reg.yaml', 'name: r\nentries:\n'
                    '  - {id: old, match: {band: 1e3..1e4}, cause_hypothesis: c, owner: o, '
                    'next_experiment: n, status: resolved}\n')
    ry = C.load_register(p, sha)
    assert ry.match(only_resolved) == [] and ry.recurrences(only_resolved) == ['old']
    assert C.reconcile([only_resolved], ry, require_registered=True)['exit_code'] == 1


# ============================================================== moment z

def test_moment_z_needs_an_explicit_se_source_and_applies_no_verdict():
    sig = inspect.signature(U.moment_z)
    par = sig.parameters['se_source']
    assert par.kind is inspect.Parameter.KEYWORD_ONLY and par.default is inspect.Parameter.empty
    rng = np.random.default_rng(9)
    R, n = 10, 400
    truth = rng.uniform(1.0, 2.0, n)
    truth[:3] = 0.0                                    # reference zero: never an element
    small = slice(3, 8)
    truth[small] = 0.01                                # relative se >= 0.10: never an element
    sd = 0.02 * np.maximum(truth, 1.0)
    x = truth + sd * rng.normal(size=(R, n))
    batch = np.broadcast_to(sd / 3.0, (R, n))          # understated batch std
    with pytest.raises(TypeError):
        U.moment_z(x, truth)
    for bad in (None, 'Replica', 'mean'):
        with pytest.raises(ValueError):
            U.moment_z(x, truth, se_source=bad)
    with pytest.raises(ValueError):
        U.moment_z(x, truth, se_source='batch')        # batch std required
    with pytest.raises(ValueError):
        U.moment_z(x, truth, se_source='max', batch_std=batch[:, :-1])
    se_rep = x.std(axis=0, ddof=1) / np.sqrt(R)
    se_b = np.sqrt((batch ** 2).sum(axis=0)) / R
    for src, se in (('replica', se_rep), ('batch', se_b), ('max', np.maximum(se_rep, se_b))):
        out = U.moment_z(x, truth, se_source=src, batch_std=batch)
        z = (x.mean(axis=0) - truth) / se
        mask = (truth != 0) & (se / np.where(truth != 0, np.abs(truth), 1.0) < 0.10)
        assert np.all(se[small] / truth[small] >= 0.10)          # (fixture precondition)
        assert np.array_equal(out['mask'], mask) and out['n_elements'] == int(mask.sum())
        assert not mask[:3].any() and not out['mask'][small].any()
        assert out['n_elements'] == n - 8 and out['rel_se_max'] == 0.10
        # a larger rel_se_max admits them (the reference zeros never)
        wide = U.moment_z(x, truth, se_source=src, batch_std=batch, rel_se_max=10.0)
        assert wide['mask'][small].all() and not wide['mask'][:3].any()
        assert wide['n_elements'] == n - 3
        assert np.allclose(out['z'][mask], z[mask], rtol=1e-12)
        assert out['se_source'] == src and out['R'] == R
        for th in (3.3, 5.0):
            rec = out['thresholds'][str(th)]
            assert rec['count'] == int((np.abs(z[mask]) > th).sum())
            assert rec['expected_count_normal'] == pytest.approx(
                mask.sum() * 2 * stats.norm.sf(th), rel=1e-12)
            assert rec['expected_count_t'] == pytest.approx(
                mask.sum() * 2 * stats.t.sf(th, R - 1), rel=1e-12)
        # reported only: no pass/fail verdict anywhere in the record
        assert not any('pass' in k or 'fail' in k for k in _keys(out))
    # understated batch std: z by 'batch' exceeds 3.3 far more often
    rb = U.moment_z(x, truth, se_source='batch', batch_std=batch)
    rr = U.moment_z(x, truth, se_source='replica')
    assert rb['thresholds']['3.3']['count'] > 10 * max(rr['thresholds']['3.3']['count'], 1)
    assert rb['replica_over_batch_se']['median'] == pytest.approx(3.0, rel=0.3)


def _keys(d):
    for k, v in d.items():
        yield k
        if isinstance(v, dict):
            yield from _keys(v)


# ============================================================ public surface

def test_p4_public_api_is_exported():
    names = ('EXCLUDED', 'FieldStats', 'ReplicaKernels', 'field_stats', 'scalar_stats',
             'jackknife', 'replica_kernels', 'kernel_uncertainty', 'systematic_spread',
             'moment_z', 'FAMILY_LEVEL', 'GATE_MIN_REPLICAS', 'DEFAULT_BANDS', 'PK_FORMS',
             'OmegaGridMismatch', 'Floor', 'Reference', 'PKParameters', 'Register',
             'check_grids', 'complex_error', 'band_summary', 'gate_indices', 'sidak_alpha',
             'sidak_t', 'scalar_mc_vs_exact', 'scalar_mc_vs_mc', 'hotelling_critical',
             'hotelling_t2', 'hotelling_band', 'compare_mc_fields', 'pk_parameters_tfm_own',
             'pk_parameters_ifp', 'pk_parameters_gate_record', 'pk_transfer', 'pk_reference',
             'mode_weights', 'reference_from_response', 'reference_from_mpact_layout',
             'reference_from_transfer_function', 'load_register', 'register_from_dict',
             'discrepancy_candidates', 'scalar_candidate', 'reconcile', 'operator_inputs',
             'FAMILY_SCOPES', 'GATE_OMEGA', 'locate_gate_omega', 't2_beyond_floor')
    for n in names:
        assert n in tfm.__all__ and hasattr(tfm, n), n
    assert tfm.FAMILY_LEVEL == 0.99
    assert tfm.GATE_OMEGA is C.GATE_OMEGA and tfm.FAMILY_SCOPES == ('observable', 'gate')
