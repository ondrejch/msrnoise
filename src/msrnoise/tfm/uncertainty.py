"""Replica statistics and Monte Carlo uncertainty of TFM kernels.

Every replica is one independent eigenvalue run (continuous-energy or MG). Its kernel
``K_r[omega, detector, mode]`` comes from its own operator: its own k, Perron
vectors x0 and psi, and element means. The kernel shapes (the two-moment
``c2``) follow ``shape_source``: ``'own'`` (each run's moments) or
``'pooled'`` (the pooled replica moments). The replica scatter is the only
sigma.

Statistics of a field (:func:`field_stats`), per point over R replicas
(dof = R - 1, ddof = 1 throughout):

* ``mean``: the replica mean, the **point estimate**;
* ``sd``: the complex sample standard deviation ``sqrt(sum |K_r - mean|^2 /
  (R - 1))`` (single-run sigma); ``se = sd / sqrt(R)``;
* ``cov_mean`` (..., 2, 2): the sample covariance of (Re K_r, Im K_r) divided
  by R, the covariance of the mean (Hotelling's ``S_mean``,
  :mod:`msrnoise.tfm.compare`); ``se = sqrt(trace(cov_mean))``;
* ``gain_sd = sd(ln|K_r|)`` and ``phase_sd = sd(arg(K_r / mean))`` [rad]
  (the phase never by subtracting wrapped angles), with their ``se``.

Scalars (:func:`scalar_stats`) carry mean, sd, se, R and dof.

The pooled-matrix estimate and the jackknife (:func:`jackknife`,
:func:`replica_kernels`): the **pooled-matrix** operator is built from the
replica-mean matrices (every export is per source neutron, equal budgets),
with its own moments as kernel shapes (= the pooled shapes), and decay
constants ``sum decay_rate / sum delayed production``. The leave-one-out
(LOO) pooled operators omit one replica each, so their shapes are the
leave-one-out pooled shapes. The jackknife over the LOO estimates
``theta_(-j)`` gives

    bias      = (R - 1) (mean_j theta_(-j) - theta_pooled)
    estimate  = theta_pooled - bias
    cov       = (R - 1)/R sum_j (theta_(-j) - mean)(theta_(-j) - mean)^T   (2 x 2 on (Re, Im))

which, unlike the replica covariance under ``shape_source='pooled'``, carries
the shape noise (the shapes change with every LOO pool). The **bias flag** is
raised where ``|pooled - mean| > se`` (se of the replica mean): the
per-replica estimator is nonlinear in the tallies, and its bias is about R
times that of the pooled-matrix estimate.

Never folded into sigma (:data:`EXCLUDED`, recorded under
``uncertainty.excluded``): per-element tally std is never propagated; the
binned kernel (one fixed-source run, no replicas, including the
tilt-vs-shift spread), the mesh, the kernel form and the kernel shape source,
and nuclear data are reported as systematic diagnostics only
(:func:`systematic_spread`). Exception: with a fixed-source kernel replica
set the kernel spread (:func:`kernel_set_se`, :data:`KERNEL_TERM`) enters the band of the replica
mean in quadrature; the replica statistics here still exclude it.
``kernel_term: jackknife`` replaces the spread
by the jackknife over the leave-one-kernel-out pooled kernels
(:func:`kernel_jackknife_se`, :data:`KERNEL_TERM_JACKKNIFE`, n >= 3), with
the comparison of its half pools (:func:`half_splits`,
:func:`kt2_halves`), a reported value with a ceiling
(:func:`kt2_ratio_ceiling`) and no test. :func:`replica_kernels` takes ``born_kernels`` and,
for replica chunking, ``select``.

Element-moment z statistics (:func:`moment_z`): no definition of z is
right for every use, so the standard error
source is a required argument (``'replica'``: replica scatter, z ~ t(R-1);
``'batch'``: the exported per-run batch std, z ~ N(0, 1) only if those std
are right; ``'max'``: the larger of the two); the expected exceedance counts
under each reference distribution are reported beside the observed ones.

Pure numpy/scipy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import TFMDataError

EXCLUDED = (
    {'term': 'per_element_std',
     'treatment': 'never propagated: the replica scatter of the full nonlinear estimate is the '
                  'only sigma (per-element tally std ignores correlations between elements and '
                  'generations)'},
    {'term': 'binned_kernel',
     'treatment': 'systematic diagnostic: one fixed-source run, no replicas; includes the '
                  'tilt-vs-shift spread (binned_moment vs binned_shift), the binning-shape '
                  'systematic'},
    {'term': 'mesh',
     'treatment': 'systematic diagnostic: the TFM on one mesh against another (e.g. A vs R1)'},
    {'term': 'kernel_form',
     'treatment': 'systematic diagnostic: the spread over kernel representations (e.g. '
                  'two_moment, gamma, exponential, binned_moment)'},
    {'term': 'kernel_shape_source',
     'treatment': "systematic diagnostic: shape_source 'pooled' against 'own'; with pooled "
                  'shapes the replica covariance leaves out shape noise, the jackknife '
                  'covariance (leave-one-out pooled shapes) carries it'},
    {'term': 'nuclear_data',
     'treatment': 'not estimated: one cross-section library; agreement verifies the solver '
                  'chain, not nuclear data'},
)
EXCLUDED_TERMS = tuple(e['term'] for e in EXCLUDED)
# With a fixed-source kernel replica set (>= 2 kernels of independent runs) the binned kernel's
# spread enters the band of the replica mean (run_tfm reporting.statistics.
# band), in quadrature with the replica se; the replica statistics above
# (field_stats, kernel_uncertainty) still exclude it.
KERNEL_TERM = {
    'term': 'binned_kernel (kernel replica set)',
    'treatment': 'folded into the band half-width, not into the replica statistics: '
                 'k_stat sqrt(se_rep^2 + se_ker^2) (+ the systematic term), '
                 'se_ker = sqrt(sum_kappa |Kbar_kappa - mean_kappa Kbar|^2 / '
                 '(n_kappa (n_kappa - 1))), Kbar_kappa the replica mean of K with kernel '
                 'kappa alone, in the complex plane (n_kappa = 2: |Kbar_1 - Kbar_2| / 2)',
    'decision': 'the pooled kernel is the point kernel; se_ker in quadrature with se_rep; the '
                'claim band stays on replica means; changes the rule "never folded into '
                'sigma" for the binned kernel when >= 2 kernel replicas exist',
    'supersedes': 'EXCLUDED binned_kernel (one fixed-source run) for the band only'}


def kernel_set_se(kbar) -> np.ndarray:
    """The kernel term of the band (:data:`KERNEL_TERM`): the
    complex standard error over a kernel replica set, per point,
    ``se_ker = sqrt(sum_kappa |Kbar_kappa - mean Kbar|^2 / (n_kappa (n_kappa
    - 1)))``. kbar: (n_kappa, ...) complex, Kbar_kappa the replica mean of K
    with kernel kappa alone (n_kappa >= 2). For two kernels it is
    ``|Kbar_1 - Kbar_2| / 2``."""
    k = np.asarray(kbar)
    if k.ndim < 1 or k.shape[0] < 2:
        raise ValueError(f'the kernel term needs at least 2 kernels (axis 0), got shape '
                         f'{k.shape}')
    n = k.shape[0]
    d = k - k.mean(axis=0)
    return np.sqrt((np.abs(d) ** 2).sum(axis=0) / (n * (n - 1)))
KERNEL_TERMS = ('spread', 'jackknife')
# The jackknife kernel term over the leave-one-kernel-out pooled kernels, with the comparison
# of half pools
KERNEL_TERM_JACKKNIFE = {
    'term': 'binned_kernel (kernel replica set), jackknife',
    'treatment': 'folded into the band half-width, not into the replica statistics: '
                 'k_stat sqrt(se_rep^2 + se_ker^2) (+ the systematic term), '
                 'se_ker = sqrt((n - 1)/n sum_j |K_(-j) - mean_j K_(-j)|^2), K_(-j) the replica '
                 'mean of K with the pooled kernel of the set without kernel j, in the complex '
                 'plane (n >= 3)',
    'decision': 'band defined as the jackknife over the independent fixed-source kernels; '
                'kernel_term spread stays the default. The comparison of half pools is a reported '
                'value, not a test',
    'supersedes': 'the spread kernel term (KERNEL_TERM) where kernel_term is jackknife'}
JACKKNIFE_MIN_KERNELS = 3
# Comparison of half pools: a reported value, no test. It was first planned as a test (at
# least KT2_FRACTION of the points within KT2_K se_ker) and became a reported value after the
# results, when its ceiling was derived; KT2_K and KT2_FRACTION are those of the planned test.
# |K_H1 - K_H2| / se_ker has the ceiling 2 sqrt(n - 1) (kt2_ratio_ceiling), 3.46 for
# n = 4 kernels, below KT2_K: with four kernels it cannot fail unless K is far from linear in
# them.
KT2_OMEGA_MIN_RAD_S = 100.0      # grid points strictly above
KT2_K = 4.0                      # |K_H1 - K_H2| <= KT2_K se_ker (2 sd of the half difference)
KT2_FRACTION = 0.9               # 'meets': at least this fraction of an observable's points


def kernel_jackknife_se(k_loo) -> np.ndarray:
    """The jackknife kernel term (:data:`KERNEL_TERM_JACKKNIFE`): per point,
    ``se_ker = sqrt((n - 1)/n sum_j |K_(-j) - mean_j K_(-j)|^2)``. k_loo: (n, ...)
    complex, K_(-j) the replica mean of K with the pooled kernel of the set without
    kernel j (n >= :data:`JACKKNIFE_MIN_KERNELS`)."""
    k = np.asarray(k_loo)
    if k.ndim < 1 or k.shape[0] < JACKKNIFE_MIN_KERNELS:
        raise ValueError(f'the jackknife kernel term needs at least {JACKKNIFE_MIN_KERNELS} '
                         f'kernels (axis 0), got shape {k.shape}')
    n = k.shape[0]
    d = k - k.mean(axis=0)
    return np.sqrt((n - 1) / n * (np.abs(d) ** 2).sum(axis=0))


def half_splits(n: int) -> list:
    """Every split of kernels 0..n-1 into two halves of n/2 (n even, >= 2), each once:
    ``[(H1, H2), ...]`` with kernel 0 in H1, H1 and H2 sorted; n = 4 gives
    ``[((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]``."""
    from itertools import combinations
    n = int(n)
    if n < 2 or n % 2:
        raise ValueError(f'halves need an even number of kernels >= 2, got {n}')
    out = []
    for rest in combinations(range(1, n), n // 2 - 1):
        h1 = (0,) + rest
        out.append((h1, tuple(j for j in range(n) if j not in h1)))
    return out


def kt2_ratio_ceiling(n: int) -> float:
    """The ceiling ``2 sqrt(n - 1)`` of ``|K_H1 - K_H2| / se_ker`` over the splits of n
    kernels into halves (n even, >= 4), se_ker the jackknife term of the same n kernels
    (:func:`kernel_jackknife_se`): 3.464 for n = 4, 4.472 for 6, 5.292 for 8.

    Proof, with the K of a pool of m kernels in the form b_m + mean of a_j over the pool
    (b_m common to the pools of one size; the plain mean of the kernels' K is b_m = 0):
    let d_j = a_j - mean a, so sum_j d_j = 0. Then K_(-j) - mean_j K_(-j) = -d_j / (n - 1),
    hence se_ker^2 = sum_j |d_j|^2 / (n (n - 1)), and K_H1 - K_H2 = (2/n) sum_j e_j d_j,
    e_j = +1 in H1 and -1 in H2, hence |K_H1 - K_H2|^2 <= (4/n) sum_j |d_j|^2 =
    4 (n - 1) se_ker^2 (Cauchy-Schwarz), with equality only for d_j = c e_j.

    In a run the tallies of a pool are the plain mean of its kernels' tallies (equal
    histories), but K is not linear in them, so the form holds approximately and the
    ceiling is not a strict bound on a run's ratio. On the four stored TRIGA kernel sets
    (n = 4) the half difference departs from the form by at most 0.02 se_ker (mesh A) and
    0.39 se_ker (mesh R1) above 100 rad/s, and the largest ratio is 3.18. With four
    kernels the comparison at 4 se_ker therefore cannot fail, unless K is much further
    from linear than on those sets."""
    m = int(n)
    if m != n or m < 4 or m % 2:
        raise ValueError(f'the ceiling needs an even number of kernels >= 4, got {n}')
    return float(2.0 * np.sqrt(m - 1.0))


def kt2_halves(k_h1, k_h2, se_ker, omega, *, omega_min=KT2_OMEGA_MIN_RAD_S, k=KT2_K,
               fraction=KT2_FRACTION) -> dict:
    """The comparison of the two half pools of one split, a reported value and no
    test (first planned as one; changed after the results): the ratio
    ``|K_H1 - K_H2| / se_ker`` has a ceiling (:func:`kt2_ratio_ceiling`), and with four
    kernels that ceiling, 3.46, is below ``k`` = 4, so ``meets`` says nothing there. Per
    observable (detector, mode): the fraction of the grid points with omega strictly above
    ``omega_min`` where ``|K_H1 - K_H2| <= k se_ker``, and whether it is at least
    ``fraction`` (``meets``).
    k_h1, k_h2, se_ker: (omega, detector, mode). ``max_ratio_above`` is the largest
    ``|K_H1 - K_H2| / se_ker`` above ``omega_min``, with 0/0 = 0, x/0 = inf for x > 0 (the
    rule of the record's ``_safe_max_ratio``), and NaN for a NaN in either."""
    w = np.asarray(omega, dtype=float)
    on = w > omega_min
    d = np.abs(np.asarray(k_h1) - np.asarray(k_h2))
    ok = d <= k * np.asarray(se_ker)
    n_on = int(on.sum())
    frac = ok[on].mean(axis=0) if n_on else np.full(d.shape[1:], np.nan)
    ratio = _ratio(d, se_ker)
    return {'fraction': frac, 'meets': frac >= fraction if n_on else np.zeros(d.shape[1:], bool),
            'n_points': n_on, 'max_ratio_above': (ratio[on].max(axis=0) if n_on
                                                  else np.full(d.shape[1:], np.nan)),
            'omega_min_rad_s': float(omega_min), 'k': float(k), 'fraction_min': float(fraction)}


POINT_ESTIMATE = ('replica mean; the pooled-matrix estimate and the '
                  'leave-one-out jackknife are reported beside it, with a bias flag where '
                  '|pooled - mean| > se')
BIAS_FLAG_RULE = '|pooled - mean| > se, se = standard error of the replica mean'


# ------------------------------------------------------------------ helpers

def _as_replicas(values, what='values') -> np.ndarray:
    v = np.asarray(values)
    if v.ndim < 1 or v.shape[0] < 2:
        raise ValueError(f'{what}: need at least 2 replicas on axis 0, got shape {v.shape}')
    if not np.all(np.isfinite(v)):
        raise TFMDataError(f'{what}: non-finite replica values')
    return v


def reim(z) -> np.ndarray:
    """(..., 2) real view of a complex array: (Re, Im)."""
    z = np.asarray(z)
    return np.stack([z.real, z.imag], axis=-1).astype(float)


def sample_cov2(x) -> np.ndarray:
    """Sample covariance (ddof = 1) of complex replicas x (R, ...) on (Re,
    Im): (..., 2, 2)."""
    x = np.asarray(x)
    d = reim(x - x.mean(axis=0))                               # (R, ..., 2)
    return np.einsum('r...i,r...j->...ij', d, d) / (x.shape[0] - 1)


# ----------------------------------------------------------- field statistics

def _ratio(num, den) -> np.ndarray:
    """num/den for den > 0; where den is not > 0: inf for num > 0, else 0. A
    NaN in either gives NaN, never 0."""
    num, den = np.asarray(num), np.asarray(den)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                     np.where(num > 0, np.inf, 0.0))
    return np.where(np.isnan(num) | np.isnan(den), np.nan, r)


def _is_worse(worst, x) -> bool:
    """Whether x replaces ``worst`` in a running maximum: x is larger, or x is
    the first NaN. A NaN once seen stays (``max`` drops it)."""
    return bool(x > worst or (x != x and worst == worst))


def _worse(worst: float, x) -> float:
    """max(worst, x), except that a NaN once seen stays."""
    x = float(x)
    return x if _is_worse(worst, x) else worst


def _worst_of(values) -> float:
    """The list form of :func:`_worse`; ValueError for no value, as ``max``."""
    values = [float(v) for v in values]
    if not values:
        raise ValueError('no value to take the worst of')
    worst = values[0]
    for x in values[1:]:
        worst = _worse(worst, x)
    return worst


def _least_of(values) -> float:
    """The smallest value, except that a NaN stays (``min`` drops one that is
    not first); ValueError for no value, as ``min``."""
    return float(min(values, key=lambda v: (v == v, v)))


def _nanmax(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmax(x)) if np.any(~np.isnan(x)) else None


@dataclass
class FieldStats:
    """Replica statistics of a complex field (module docstring); every array
    has the field's shape (``cov_mean`` has two more axes)."""
    R: int
    mean: np.ndarray
    sd: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    cov_mean: np.ndarray
    gain_sd: np.ndarray
    gain_se: np.ndarray
    phase_sd: np.ndarray
    phase_se: np.ndarray

    @property
    def dof(self) -> int:
        return self.R - 1

    @property
    def rel_se(self) -> np.ndarray:
        """se / |mean| (inf where the mean is 0 and se is not; NaN where either is)."""
        return _ratio(self.se, np.abs(self.mean))

    def arrays(self, prefix: str = '') -> dict:
        """npz-ready arrays."""
        return {f'{prefix}mean': self.mean, f'{prefix}sd': self.sd, f'{prefix}se': self.se,
                f'{prefix}cov_mean': self.cov_mean, f'{prefix}gain_sd': self.gain_sd,
                f'{prefix}phase_sd_rad': self.phase_sd}

    def record(self) -> dict:
        """JSON-ready summary (maxima; the arrays go to the npz)."""
        return {'R': self.R, 'dof': self.dof,
                'se_max': float(np.max(self.se)), 'rel_se_max': float(np.max(self.rel_se)),
                'gain_sd_max': _nanmax(self.gain_sd),
                'phase_sd_max_rad': _nanmax(self.phase_sd),
                'n_gain_phase_undefined': int(np.isnan(self.gain_sd).sum()),
                'definition': {'mean': 'replica mean (point estimate)',
                               'sd': 'complex sample std sqrt(sum |K_r - mean|^2/(R - 1))',
                               'se': 'sd / sqrt(R) = sqrt(trace(cov_mean))',
                               'cov_mean': '2 x 2 sample covariance of (Re, Im), ddof 1, / R',
                               'gain_sd': 'sd(ln|K_r|), ddof 1',
                               'phase_sd': 'sd(arg(K_r / mean)), ddof 1 [rad]'}}


def field_stats(k_replicas) -> FieldStats:
    """Replica statistics of a complex field K_r (R, ...) (module
    docstring). R >= 2. The gain and phase sd are NaN where a replica or
    the mean is 0 (e.g. a regional detector without births)."""
    k = _as_replicas(k_replicas, 'field replicas').astype(complex)
    r = k.shape[0]
    mean = k.mean(axis=0)
    dev = k - mean
    sd = np.sqrt((np.abs(dev) ** 2).sum(axis=0) / (r - 1))
    cov = sample_cov2(k)
    ok = np.all(k != 0, axis=0) & (mean != 0)
    safe = np.where(ok, k, 1.0)
    lg = np.log(np.abs(safe))
    ph = np.angle(safe / np.where(ok, mean, 1.0))
    gsd = np.where(ok, lg.std(axis=0, ddof=1), np.nan)
    psd = np.where(ok, ph.std(axis=0, ddof=1), np.nan)
    sq = np.sqrt(r)
    return FieldStats(r, mean, sd, sd / sq, cov, cov / r, gsd, gsd / sq, psd, psd / sq)


# ---------------------------------------------------------- scalar statistics

def scalar_stats(values) -> dict:
    """Replica statistics of a real scalar: mean, sd (ddof 1, single-run
    sigma), se = sd/sqrt(R), R, dof and the values
    (non-finite values refuse)."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0 or not np.all(np.isfinite(v)):
        raise TFMDataError('scalar replicas: empty or non-finite values')
    r = int(v.size)
    sd = float(v.std(ddof=1)) if r > 1 else None
    return {'R': r, 'dof': r - 1, 'mean': float(v.mean()), 'sd': sd,
            'se': None if sd is None else sd / float(np.sqrt(r)), 'values': v.tolist()}


# ------------------------------------------------------------------ jackknife

def jackknife(theta_full, theta_loo) -> dict:
    """Leave-one-out jackknife of an estimator theta (real or complex, any
    shape): theta_full the estimate from all R replicas, theta_loo (R, ...)
    the estimates without replica j. Returns ``loo_mean``, ``bias`` =
    (R - 1)(loo_mean - full), ``estimate`` = full - bias, ``cov`` = (R -
    1)/R sum_j (theta_(-j) - loo_mean)(...)^T ((..., 2, 2) on (Re, Im) for
    complex theta, the variance for real theta) and ``se`` (sqrt of its
    trace)."""
    loo = _as_replicas(theta_loo, 'jackknife estimates')
    full = np.asarray(theta_full)
    if full.shape != loo.shape[1:]:
        raise ValueError(f'theta_full shape {full.shape} != theta_loo shape {loo.shape[1:]}')
    r = loo.shape[0]
    lm = loo.mean(axis=0)
    bias = (r - 1) * (lm - full)
    cplx = np.iscomplexobj(loo) or np.iscomplexobj(full)
    if cplx:
        d = reim(loo - lm)
        cov = (r - 1) / r * np.einsum('r...i,r...j->...ij', d, d)
        se = np.sqrt(np.trace(cov, axis1=-2, axis2=-1))
    else:
        cov = (r - 1) / r * ((loo - lm) ** 2).sum(axis=0)
        se = np.sqrt(cov)
    return {'R': r, 'loo_mean': lm, 'bias': bias, 'estimate': full - bias, 'cov': cov,
            'se': se}


def bias_flag(pooled, mean, se) -> np.ndarray:
    """``|pooled - mean| > se`` elementwise (the bias flag). Raised also
    where a value is NaN: agreement within se is then not shown."""
    return ~(np.abs(np.asarray(pooled) - np.asarray(mean)) <= np.asarray(se))


# -------------------------------------------------------------- systematics

def systematic_spread(variants: dict, reference: str | None = None, *, omega=None,
                      bands=None) -> dict:
    """Systematic diagnostic of named variant kernels K[omega, detector,
    mode] (one estimate each: kernel forms, shape sources, meshes, the
    tilt-vs-shift pair): per variant against the reference variant (default
    the first), the complex relative difference with abs-max denominators,
    per omega (max over detectors and modes, ``|dK| / max|K_ref|`` at that
    omega) and its maximum, per band when omega and bands are given, and
    the spread (max - min over the variants of the per-omega abs-max
    relative difference to the reference). Never folded into sigma."""
    if not variants:
        raise ValueError('no variants')
    names = list(variants)
    ref_name = names[0] if reference is None else reference
    ref = np.asarray(variants[ref_name])
    den = np.abs(ref).reshape(ref.shape[0], -1).max(axis=1)
    if np.isnan(den).any():
        raise TFMDataError('systematic_spread: reference is NaN at some omega')
    if not np.all(den > 0):
        raise TFMDataError('systematic_spread: reference is zero at some omega')
    per = {}
    rels = []
    for name in names:
        k = np.asarray(variants[name])
        if k.shape != ref.shape:
            raise ValueError(f'variant {name!r} shape {k.shape} != reference {ref.shape}')
        d = np.abs(k - ref).reshape(k.shape[0], -1).max(axis=1) / den
        rels.append(d)
        rec = {'max_rel_absmax': float(d.max()), 'argmax_omega_index': int(np.argmax(d)),
               'per_omega_rel_absmax': d}
        if omega is not None and bands is not None:
            from .compare import band_mask
            rec['bands'] = {}
            for lab, lo, hi in bands:
                m = band_mask(omega, lo, hi)
                rec['bands'][lab] = float(d[m].max()) if m.any() else None
        per[name] = rec
    rels = np.array(rels)
    return {'reference': ref_name, 'variants': per,
            'spread_per_omega': rels.max(axis=0) - rels.min(axis=0),
            'spread_max': float((rels.max(axis=0) - rels.min(axis=0)).max()),
            'definition': 'per omega: max over detectors and modes of |K_v - K_ref| / max|K_ref| '
                          '(abs-max denominator at that omega); spread = max - min over the '
                          'variants; a systematic diagnostic, never folded into sigma',
            'folded_into_sigma': False}


# ------------------------------------------------------- element-moment z

SE_SOURCES = ('replica', 'batch', 'max')


def moment_z(replicas, reference, *, se_source: str, batch_std=None, rel_se_max=0.10,
             thresholds=(3.3, 5.0)) -> dict:
    """z statistics of replica-mean element quantities (e.g. moments M0..M2)
    against a deterministic reference; no definition of z is right for every
    use, so ``se_source`` has no default:

    * ``'replica'``: se = replica sd / sqrt(R); z ~ t(R - 1) under the
      reference;
    * ``'batch'``: se = sqrt(sum_r batch_std_r^2) / R from the exported
      per-run std (``batch_std``, shape of ``replicas``); z ~ N(0, 1) only
      if the batch std are right (generation correlation makes OpenMC's
      batch std understate);
    * ``'max'``: the larger of the two se; z is then conservative.

    Elements enter where the reference is nonzero and the relative se (se /
    |reference|) is below ``rel_se_max``. Reported: z, the mask, the counts
    and shares with |z| above each threshold, and the expected exceedance
    counts under N(0, 1) and t(R - 1) (two-sided). No pass/fail rule is
    applied here. ``replica_over_batch_se`` holds the median and the largest
    ratio of the two se over the same elements, inf where the batch se is 0;
    ``n_not_finite`` counts those, written only when there are any."""
    from scipy import stats
    if se_source not in SE_SOURCES:
        raise ValueError(f'se_source must be one of {SE_SOURCES} (a required choice; no default)')
    x = _as_replicas(np.asarray(replicas, dtype=float), 'moment replicas')
    ref = np.asarray(reference, dtype=float)
    if ref.shape != x.shape[1:]:
        raise ValueError(f'reference shape {ref.shape} != replica shape {x.shape[1:]}')
    r = x.shape[0]
    mean = x.mean(axis=0)
    se_rep = x.std(axis=0, ddof=1) / np.sqrt(r)
    se_b = None
    if se_source in ('batch', 'max'):
        if batch_std is None:
            raise ValueError(f"se_source '{se_source}' needs batch_std")
        b = np.asarray(batch_std, dtype=float)
        if b.shape != x.shape:
            raise ValueError(f'batch_std shape {b.shape} != replicas shape {x.shape}')
        se_b = np.sqrt((b ** 2).sum(axis=0)) / r
    se = {'replica': se_rep, 'batch': se_b,
          'max': None if se_b is None else np.maximum(se_rep, se_b)}[se_source]
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(ref != 0, se / np.abs(ref), np.inf)
        z = np.where(se > 0, (mean - ref) / se, np.where(mean == ref, 0.0, np.inf))
    mask = (ref != 0) & (rel < rel_se_max) & (se > 0)
    n = int(mask.sum())
    out = {'se_source': se_source, 'R': r, 'n_elements': n, 'rel_se_max': rel_se_max,
           'z': z, 'mask': mask, 'max_abs_z': float(np.max(np.abs(z[mask]))) if n else None,
           'thresholds': {}}
    for th in thresholds:
        cnt = int((np.abs(z[mask]) > th).sum())
        out['thresholds'][str(th)] = {
            'count': cnt, 'share': cnt / n if n else None,
            'expected_count_normal': float(n * 2 * stats.norm.sf(th)),
            'expected_count_t': float(n * 2 * stats.t.sf(th, r - 1))}
    if se_b is not None:
        ratio = _ratio(se_rep, se_b)[mask]
        out['replica_over_batch_se'] = {'median': float(np.median(ratio)) if n else None,
                                        'max': float(np.max(ratio)) if n else None}
        n_inf = int(np.count_nonzero(~np.isfinite(ratio)))
        if n_inf:
            out['replica_over_batch_se']['n_not_finite'] = n_inf
    out['definition'] = ('z = (replica mean - reference)/se on elements with reference != 0 and '
                         f'se/|reference| < {rel_se_max:g}; se from {se_source!r} (the '
                         'choice of the caller); no pass/fail rule applied')
    return out


# ------------------------------------------------- replica-set kernel driver

def operator_scalars(op) -> dict:
    """Per-operator scalars for the replica statistics: k, sum M, k/sum M -
    1, the operator-convention beta (total and per family), Lambda_c^op,
    the residue and its parts, and beta and Lambda_TFM of the moment-row
    convention (:meth:`~msrnoise.tfm.operator.TFMOperator.moment_row_parameters`).

    With flow the two conventions are on different Perron pairs: ``k`` and the
    operator-convention scalars (``beta_op*``, ``Lambda_c_op_s``,
    ``delay_part_s``, ``residue_s``) on that of the flowing operator,
    ``beta_p3`` and ``Lambda_TFM_p3_s`` on that of the static operator. Do not
    read a difference between them as one of convention;
    ``op.parameters()['static']`` has the static operator's own scalars."""
    p = op.parameters()
    o, p3 = p['operator'], p['p3']
    out = {'k': op.k, 'sum_M': op.sum_M, 'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1,
           'beta_op': o['beta'], 'Lambda_c_op_s': o['Lambda_c_s'],
           'delay_part_s': o['delay_part_s'], 'residue_s': o['residue_s'],
           'beta_p3': p3['beta']}
    for f, b in enumerate(o['beta_by_family'], start=1):
        out[f'beta_op_family_{f}'] = b
    if p3['Lambda_TFM_s'] is not None:
        out['Lambda_TFM_p3_s'] = p3['Lambda_TFM_s']
    return out


class ReplicaPool:
    """The pooled-matrix estimate of a replica set: running sums of the
    operator data inputs (:func:`~msrnoise.tfm.operator.operator_inputs`) of
    the replicas added, whose means (:meth:`inputs`) are the data inputs of
    :meth:`TFMOperator.from_arrays <msrnoise.tfm.operator.TFMOperator.
    from_arrays>` (every export is per source neutron with equal budgets, so
    the replica-mean matrices and moments are the pooled tallies; decay
    constants ``sum decay_rate / sum delayed production`` when every replica
    carries those tallies, else the mean of the replica decay constants).

    Use::

        pool = ReplicaPool()
        for ds in datasets:
            pool.add(operator_inputs(ds, mesh), ds.label)
        inp = pool.inputs()          # DATA_INPUTS of the pooled mean (+ provenance)

    The pool used by :func:`replica_kernels` (the pooled-matrix and
    leave-one-out operators and the pooled shape moments);
    ``_Pool`` is an alias. Replicas of
    different kinds (born types, mesh, delayed-moment origin, absorption
    tallies, delayed born-type moments, fixed-source kernel) refuse
    (TFMDataError). A leave-one-out pool is a fresh pool of
    the other replicas, summed again in replica order: a subtraction from the
    full sum would lose the relative accuracy of sparse elements that one
    replica dominates (measured on the real mesh-A absorption moments: c2 =
    -4.2e-4 instead of >= 0)."""

    ARRAYS = ('nu_bt', 'de_bt', 'rows', 'absorption')

    def __init__(self):
        self.n = 0
        self.sums = {}
        self.labels = []
        self.first = None

    @staticmethod
    def _moment_arrays(m):
        out = {'prompt': m.prompt, 'total': m.total}
        if m.delayed_origin == 'tallied':
            out['delayed'] = m.delayed
        if m.born_type is not None:         # resolved born kernels
            out['bt_prompt'] = m.born_type['prompt']
            out['bt_total'] = m.born_type['total']
            if m.born_type.get('delayed') is not None:
                out['bt_delayed'] = m.born_type['delayed']
        return out

    @staticmethod
    def _kind(inp):
        """(the fixed-source kernel and how it is bound, its common support included, None
        without one; whether the born-type moments hold delayed ones)."""
        fs, bt = inp['fixed_source'], inp['moments'].born_type
        keys = ('kernel', 'kernel_npz_sha256', 'born', 'support')
        mask = None if fs is None else fs.get('support_mask')
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            mask = (mask.shape, mask.tobytes())
        return (None if fs is None else (*(fs.get(k) for k in keys), mask),
                bt is not None and bt.get('delayed') is not None)

    def add(self, inp, label):
        if self.first is None:
            self.first = {k: inp[k] for k in ('typeblind', 'mesh_key', 'fixed_source')}
            self.first['origin'] = inp['moments'].delayed_origin
            self.first['decay'] = inp['decay_rate'] is not None
            self.first['absorption'] = inp['absorption'] is not None
            self.first['born_type'] = inp['moments'].born_type is not None
            self.first['parts'] = self._kind(inp)
        elif inp['typeblind'] != self.first['typeblind'] or \
                inp['mesh_key'] != self.first['mesh_key'] or \
                inp['moments'].delayed_origin != self.first['origin'] or \
                (inp['absorption'] is not None) != self.first['absorption'] or \
                (inp['moments'].born_type is not None) != self.first['born_type']:
            raise TFMDataError('replicas differ in kind (born types, mesh, delayed moment '
                               'origin or absorption tallies): cannot pool')
        elif self._kind(inp) != self.first['parts']:
            raise TFMDataError('replicas differ in kind (fixed-source kernel or delayed born-type '
                               'moments): cannot pool')
        if inp['moments'].total is None:
            raise TFMDataError('pooling needs the total element moments')
        parts = {k: inp[k] for k in self.ARRAYS if inp[k] is not None}
        parts.update({f'mom_{k}': v for k, v in self._moment_arrays(inp['moments']).items()})
        parts['lam'] = inp['lam']
        if inp['decay_rate'] is not None and inp['delayed_global'] is not None:
            parts['decay_rate'] = inp['decay_rate']
            parts['delayed_global'] = inp['delayed_global']
        else:
            self.first['decay'] = False
        for k, v in parts.items():
            v = np.asarray(v, dtype=float)
            self.sums[k] = v.copy() if k not in self.sums else self.sums[k] + v
        self.n += 1
        self.labels.append(label)

    def inputs(self) -> dict:
        """The :meth:`TFMOperator.from_arrays` data inputs of the pooled
        mean."""
        from .operator import MomentSet, derive_delayed_moments
        m = self.n
        if m < 1:
            raise ValueError('nothing pooled')

        def mean(k):
            return self.sums[k] / m
        prompt, total = mean('mom_prompt'), mean('mom_total')
        if self.first['origin'] == 'derived':
            delayed, kappa = derive_delayed_moments(total, prompt)
            moments = MomentSet(prompt, delayed, total, 'derived', kappa)
        else:
            moments = MomentSet(prompt, mean('mom_delayed'), total, 'tallied', None)
        moments.label = f'pooled({",".join(self.labels)})'
        if self.first.get('born_type'):        # resolved born kernels
            moments.born_type = {'prompt': mean('mom_bt_prompt'), 'total': mean('mom_bt_total'),
                                 'delayed': (mean('mom_bt_delayed')
                                             if 'mom_bt_delayed' in self.sums else None)}
        if self.first['decay']:
            lam = self.sums['decay_rate'] / self.sums['delayed_global']
            lam_def = 'sum decay_rate / sum delayed_nu_fission_global over the pooled replicas'
        else:
            lam = mean('lam')
            lam_def = 'mean of the replica decay constants'
        fs = self.first['fixed_source']
        if fs is not None:
            fs = dict(fs, no_kernel_share=None)
        return {'nu_bt': mean('nu_bt'), 'de_bt': mean('de_bt'), 'lam': lam,
                'moments': moments, 'rows': mean('rows'), 'fixed_source': fs,
                'typeblind': self.first['typeblind'],
                'absorption': mean('absorption') if 'absorption' in self.sums else None,
                'mesh_key': self.first['mesh_key'],
                'provenance': {'pooled_replicas': list(self.labels), 'n_pooled': m,
                               'mesh': self.first['mesh_key'], 'decay_constants': lam_def,
                               'matrices': 'replica means (per source neutron, equal budgets)'}}


_Pool = ReplicaPool          # the earlier private name, kept for its callers


@dataclass
class ReplicaKernels:
    """The kernels of a replica set (:func:`replica_kernels`):
    ``K`` (R, omega, detector, mode) per replica, ``K_pooled`` (omega,
    detector, mode) of the pooled-matrix operator, ``K_loo`` (R, omega,
    detector, mode) of the leave-one-out pooled operators (None when not
    computed), the per-operator scalars (:func:`operator_scalars`) and
    records."""
    omega: np.ndarray
    labels: list
    detectors: list
    modes: list
    K: np.ndarray
    K_pooled: np.ndarray | None
    K_loo: np.ndarray | None
    scalars: dict
    config: dict
    records: dict = field(default_factory=dict)
    backward_error_max: float = 0.0

    @property
    def R(self) -> int:
        return int(self.K.shape[0])


def _op_record(op, resp) -> dict:
    return {'k': op.k, 'sum_M': op.sum_M, 'n_states': op.n_states,
            'kernel_policy': op.kernel_policy, 'shape_source': op.shape_source,
            'shape_moments': op.shape_label, 'form_shares': op.form_shares()['share'],
            'backward_error_max': float(resp.backward_error.max()),
            'provenance': op.provenance}


def replica_kernels(datasets, mesh: str = 'A', omega=None, modes=None, detectors=None, *,
                    grouping: str = 'pooled', normalization: str = 'critical',
                    kernel_policy=None, delayed_kernel: str = 'element', binding=None,
                    shape_source: str = 'pooled', allow_typeblind: bool = False,
                    absorption_kernel: str = 'two_moment', pooled_estimate: bool = True,
                    loo: bool = True, on_operator=None, born_kernels: str = 'independent',
                    select=None) -> ReplicaKernels:
    """K[omega, detector, mode] of every replica of a validated replica set
    (each from its own operator: own k, Perron vectors and element means;
    kernel shapes per ``shape_source``, 'pooled' = the pooled replica
    moments, as ``run_tfm``), plus the pooled-matrix estimate and the
    leave-one-out pooled estimates (module docstring). Arguments as
    :func:`~msrnoise.tfm.operator.build_operator` and
    :func:`~msrnoise.tfm.frequency.solve`; omega default the reporting grid.

    ``on_operator`` (optional): a callable ``on_operator(kind, label, op,
    resp, ds)`` called once for every operator while it is alive, right
    after its solve: kind ``'replica'`` (label and ds the replica's),
    ``'loo'`` (label: the left-out replica; ds None) and ``'pooled'``
    (label None, ds None). It lets a caller evaluate further checks on the
    operators without building them twice (``run_tfm``); its
    return value is ignored and it must not modify the operator.

    Memory and reads: only one running sum and one replica are held at a
    time; the replica data are read once for the pooled sums, once for the
    replica operators and R - 1 times for the leave-one-out pools (each
    re-summed in replica order, never subtracted from the full sum).

    born_kernels: as :func:`~msrnoise.tfm.operator.build_operator`
    (the pooled shapes then carry the pooled born-type moments). select (for runs split in
    replica chunks): the indices of the replicas whose replica (and leave-one-out) operators are
    built (default all, in replica order); ``K``, ``K_loo``, the scalars and the records hold
    those replicas only, ``labels`` too. The pooled shapes and pools are those of the whole
    set, so a selected replica's numbers equal the unselected run's bit for bit."""
    from .frequency import REPORTING_OMEGA, check_omega, solve
    from .operator import (DATA_INPUTS, SHAPE_SOURCES, TFMOperator, born_input_kw, born_inputs,
                           operator_inputs)
    datasets = list(datasets)
    if len(datasets) < 2:
        raise ValueError('a replica set needs at least 2 replicas')
    if select is None:
        chosen = list(range(len(datasets)))
    else:
        chosen = sorted({int(j) for j in select})
        if any(not 0 <= j < len(datasets) for j in chosen):
            raise ValueError(f'select {list(select)} outside 0..{len(datasets) - 1}')
    if shape_source not in SHAPE_SOURCES:
        raise ValueError(f'shape_source {shape_source!r} not in {SHAPE_SOURCES}')
    labels = [ds.label for ds in datasets]
    if len(set(labels)) != len(labels):
        raise TFMDataError(f'replica labels not unique: {labels}')
    w = REPORTING_OMEGA if omega is None else check_omega(omega)
    op_kw = dict(grouping=grouping, normalization=normalization, kernel_policy=kernel_policy,
                 delayed_kernel=delayed_kernel, absorption_kernel=absorption_kernel)
    if born_kernels != 'independent':
        op_kw['born_kernels'] = born_kernels
    bk_in = born_inputs(born_kernels, grouping)

    def load(ds):
        return operator_inputs(ds, mesh, binding=binding, allow_typeblind=allow_typeblind,
                               **born_input_kw(bk_in))

    need_pool = pooled_estimate or shape_source == 'pooled'
    pool = ReplicaPool()
    if need_pool:
        for ds in datasets:
            pool.add(load(ds), ds.label)
    shapes = None
    if shape_source == 'pooled':
        # the pooled shape moments: c2 is scale invariant, so the pooled mean
        # gives the shapes of run_tfm's pool_moment_sets (sums)
        shapes = pool.inputs()['moments']
        shapes.label = f'pooled({len(datasets)})'

    def build(inp, shape_moments):
        return TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS},
                                       shape_moments=shape_moments, **op_kw)

    k_rep, k_loo, recs = [], [], {'replicas': {}, 'loo': {}}
    sc_rep, sc_loo = [], []
    det_names = mode_names = None
    be = 0.0
    for j, ds in enumerate(datasets):
        if j not in chosen:
            continue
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
    names = list(sc_rep[0]) if sc_rep else []
    scalars = {n: {'replicas': np.array([s.get(n, np.nan) for s in sc_rep]),
                   'pooled': None if sc_pool is None else sc_pool.get(n),
                   'loo': (np.array([s.get(n, np.nan) for s in sc_loo]) if loo else None)}
               for n in names}
    labels = [labels[j] for j in chosen]
    config = dict(op_kw, mesh=mesh, shape_source=shape_source,
                  binding=None if binding is None else binding.record.subject.get('kernel'),
                  pooled_estimate=pooled_estimate, loo=loo,
                  pooled_definition='replica-mean matrices and moments (own moments as shapes '
                                    '= the pooled shapes); decay constants sum decay_rate / sum '
                                    'delayed production',
                  loo_definition='pooled-matrix estimate without replica j (leave-one-out '
                                 'pooled shapes)')
    return ReplicaKernels(w, labels, det_names, mode_names, np.array(k_rep), k_pool,
                          np.array(k_loo) if loo else None, scalars, config, recs, be)


# ------------------------------------------------------------ the record

def _safe_max_ratio(num, den) -> float:
    """max(num/den) with 0/0 = 0 and x/0 = inf (a NaN never reads as 0)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                     np.where((num == 0) & (den <= 0), 0.0, np.inf))
    return float(r.max()) if r.size else 0.0


def kernel_uncertainty(rk: ReplicaKernels) -> dict:
    """The uncertainty record of a replica set: field statistics of K
    (replica mean = point estimate; sd, se, 2 x 2 covariance of the mean,
    gain and phase sd), the pooled-matrix estimate with the bias flag, the
    jackknife over the leave-one-out pooled estimates, the same for every
    operator scalar, and ``excluded`` (:data:`EXCLUDED`). Arrays (for the
    npz) under ``arrays``; the rest is JSON-ready after
    ``validate._jsonable``."""
    fs = field_stats(rk.K)
    arrays = fs.arrays('K_')
    rec = {'R': rk.R, 'dof': rk.R - 1, 'labels': list(rk.labels),
           'point_estimate': POINT_ESTIMATE, 'shape_source': rk.config['shape_source'],
           'field': fs.record(), 'excluded': [dict(e) for e in EXCLUDED],
           'per_element_std_propagated': False, 'config': rk.config}
    if rk.config['shape_source'] == 'pooled':
        rec['shape_noise'] = ('replica covariance leaves out the shape noise (pooled shapes are '
                              'common to every replica); the jackknife covariance '
                              '(leave-one-out pooled shapes) carries it')
    else:
        rec['shape_noise'] = "own shapes: the replica covariance carries the shape noise"
    if rk.K_pooled is not None:
        flag = bias_flag(rk.K_pooled, fs.mean, fs.se)
        num = np.abs(rk.K_pooled - fs.mean)
        ratio = _ratio(num, fs.se)
        arrays.update(K_pooled=rk.K_pooled, K_bias_flag=flag, K_pooled_minus_mean_over_se=ratio)
        rec['pooled'] = {'bias_flag_rule': BIAS_FLAG_RULE, 'n_flagged': int(flag.sum()),
                         'n_points': int(flag.size),
                         'max_pooled_minus_mean_over_se': float(np.max(ratio))}
    if rk.K_loo is not None and rk.K_pooled is not None:
        jk = jackknife(rk.K_pooled, rk.K_loo)
        arrays.update(K_jackknife=jk['estimate'], K_jackknife_bias=jk['bias'],
                      K_jackknife_cov=jk['cov'], K_jackknife_se=jk['se'], K_loo=rk.K_loo)
        # 0/0 is undefined and left out; x/0 is inf and reaches the maximum. Each count is
        # written only when it is not zero.
        se_ratio = _ratio(jk['se'], fs.se)[(fs.se > 0) | (jk['se'] != 0)]
        counts = {'n_undefined_left_out': int(fs.se.size - se_ratio.size),
                  'n_not_finite': int(np.count_nonzero(~np.isfinite(se_ratio)))}
        if not se_ratio.size:
            se_ratio = np.array([np.nan])
        rec['jackknife'] = {'definition': 'leave-one-out pooled-matrix estimates (leave-one-out '
                                          'pooled shapes): bias = (R-1)(mean_loo - pooled), '
                                          'cov = (R-1)/R sum (loo - mean_loo)(...)^T on (Re, Im)',
                            'se_ratio_jackknife_over_replica': {
                                'min': float(np.min(se_ratio)),
                                'median': float(np.median(se_ratio)),
                                'max': float(np.max(se_ratio)),
                                **{k: v for k, v in counts.items() if v}},
                            'max_abs_bias_over_se': _safe_max_ratio(np.abs(jk['bias']), fs.se)}
    sc = {}
    for name, v in rk.scalars.items():
        reps = v['replicas']
        if not np.all(np.isfinite(reps)):
            continue
        st = scalar_stats(reps)
        entry = {'replicas': st}
        if v['pooled'] is not None:
            entry['pooled'] = v['pooled']
            entry['bias_flag'] = bool(st['se'] is not None
                                      and bias_flag(v['pooled'], st['mean'], st['se']))
        if v['loo'] is not None and v['pooled'] is not None:
            jk = jackknife(np.float64(v['pooled']), v['loo'])
            entry['jackknife'] = {'estimate': float(jk['estimate']), 'bias': float(jk['bias']),
                                  'se': float(jk['se'])}
        sc[name] = entry
    rec['scalars'] = sc
    rec['backward_error_max'] = rk.backward_error_max
    return {'record': rec, 'arrays': arrays}
