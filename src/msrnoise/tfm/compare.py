"""Comparison of TFM kernels with references: complex error, floors, band
summaries, gate statistics, reference adapters and the discrepancy register.

Complex error (:func:`complex_error`): ``e = theta/theta_ref - 1``, the magnitude ratio
``|theta/theta_ref|`` and the phase ``angle(theta/theta_ref)`` (never a
difference of wrapped angles). Declared floors (:class:`Floor`): a point
agrees when ``|theta - theta_ref| <= eps_abs + eps_rel |theta_ref|``, so a
reference zero crossing is judged by ``eps_abs``. Band and region summaries
(:func:`band_summary`) use ``np.abs(ref).max()`` denominators, never a
signed maximum (an all-negative reference would pass vacuously).

Gate rules (the statistic of a pass or fail test):

* Scalars, MC against MC (:func:`scalar_mc_vs_mc`): the unpaired
  2-sigma rule, ``|mean_a - mean_b| <= 2 sqrt(se_a^2 + se_b^2)``; the
  paired statistic (same replicas) is always reported beside it.
* Scalars, MC against an exact value (:func:`scalar_mc_vs_exact`):
  ``|mean - exact| <= t_{1-alpha/2, R-1} se`` with ``alpha = 1 -
  0.99^(1/n)`` (Sidak over the gate's n scalars; t = 4.29 for n = 5, R =
  10).
* K(omega) fields, MC against a deterministic reference
  (:func:`hotelling_band`): Hotelling ``T2 = d^T S_mean^-1 d`` on (Re, Im),
  d = replica mean - reference, ``S_mean`` = the sample covariance / R,
  referred to ``(2(R-1)/(R-2)) F_{2,R-2}`` at a family-wise 1 %, Sidak over
  the preregistered gate points: the 13 gate omegas :data:`GATE_OMEGA` (every
  fifth point of the 61-point reporting grid), located on the comparison grid
  BY VALUE (:func:`locate_gate_omega`), never "every fifth point of whatever
  grid is passed". A grid that lacks any of them, or gate points given by
  index that are not they, is reported only (``gated`` False, with the
  reason). Critical T2 = 45.0 at R = 10 and 471 at R = 5 (13 points). The
  Sidak family (``family_scope``, :data:`FAMILY_SCOPES`) is ``'observable'``
  by default (the 13 points of one detector/mode pair; a gate
  over m observables then false-fails at up to about ``1 - 0.99^m``) or,
  selected explicitly, ``'gate'`` (every gate point of every gated
  observable, 13 m points: 1 % for the whole gate; critical T2 67.3 at m = 4
  and 75.5 at m = 6, R = 10). Which one a field gate uses is preregistered by the
  caller; every result records the family definition and the gate's overall
  false-fail rate as run (``family``: the Sidak value ``1 - (1 -
  alpha)^(n m)``, exact for independent gate points, and the union bound ``n
  m alpha``, valid under any dependence). The multiple-testing procedure
  (``procedure``, :data:`PROCEDURES`) is the single-step Sidak test
  (``'sidak'``, the default) or, selected explicitly, the Holm-Sidak step-down
  (``'holm_sidak'``, :func:`holm_sidak`; meant for the comparisons with
  one-speed exact solutions, with ``family_scope='gate'``): the family's gate
  points are ordered by T2 (largest first) and the k-th of n is rejected
  while its T2 exceeds the critical T2 at per-point alpha ``1 -
  level^(1/(n - k + 1))``. Its first step is the single-step test, so the
  gate verdict (pass = no point rejected) and the gate-level false-fail rate
  are those of the single-step Sidak family; the step-down rejects at least
  the points the single-step test rejects (power to locate discrepancies).
  The maximum T2 over all points and
  the per-point t on log-gain and on phase are reported. Gated only with
  ``shape_source='own'`` (independent replicas, exact replica covariance)
  and R >= :data:`GATE_MIN_REPLICAS` (R = 5 has little power: reported only).
* K(omega) fields, MC against MC (:func:`compare_mc_fields`): unpaired
  (two-sample) and paired (one-sample on per-replica differences) Hotelling
  statistics, both always reported (reported only; no pass or fail).
* Mismatched omega grids raise :class:`OmegaGridMismatch` (a
  ``TFMDataError``: exit 2 in the CLIs); grids are never interpolated.

Point-kinetics (PK) reference adapters (:func:`pk_reference`): the six V0
forms, matched to (mode kind, detector kind), with ``D(s) = s Lambda +
sum_f beta_f s/(lambda_f + s)`` and ``N(s) = 1 - sum_f beta_f s/(lambda_f +
s)``:

    ============================  ===================  ==================
    mode                          births               production
    ============================  ===================  ==================
    source                        (1 + s Lambda)/D     1/D
    production_scaling (nu)       N (1 + s Lambda)/D   (1 + s Lambda)/D
    absorption (closure B)        -N/D                 -1/D
    ============================  ===================  ==================

Parameters (:class:`PKParameters`): ``tfm_own`` (beta_f^op and the
Lambda_c^op of the kernel actually used, :func:`pk_parameters_tfm_own`),
``ifp`` (``Lambda_c,IFP = k_combined Lambda_IFP``, family fractions from
``ifp_beta_num_by_family``, :func:`pk_parameters_ifp`) and the gate record
of a set of eigenvalue exports (:func:`pk_parameters_gate_record`). With an operator, a mode's
first-order worth ``w = psi^T q(0)`` and direct share p (:func:`mode_weights`;
1 and 1 for the uniform nu and x0-shaped source modes up to the psi
weighting) give the worth-weighted forms of regional modes (reported, not
gated): births ``p + w N/D`` (source), ``N (p + w N/D)`` (nu), ``-N (p + w
N/D)/(1 + s Lambda)`` (closure B); production ``p + w N/D`` (nu), ``(p + w
N/D)/(1 + s Lambda)`` (source) and ``-(p + w N/D)/(1 + s Lambda)`` (closure
B). For the nu and closure-B modes (no external births) births = N x
production, as in every TFM (the real births of a mode without a source
are the prompt and decayed-delayed returns of its production; closure B's
fictitious births are not counted). With ``p = w`` they are w times the V0
forms (``D + N = 1 + s Lambda``). Other references
(:class:`Reference`): an msrnoise ``transfer_function.npz``
(:func:`reference_from_transfer_function`), an mpact-layout kernel
``[omega, j, r]`` (:func:`reference_from_mpact_layout`, explicit transpose)
and a solver :class:`~msrnoise.tfm.frequency.Response`.

Discrepancy register (:func:`discrepancy_candidates`, :func:`load_register`,
:func:`reconcile`): every (comparison, observable, band) whose difference
exceeds its floor plus the gate statistic becomes a candidate. "Plus" is
additive (the Minkowski sum of the floor disk and the confidence ellipse):
a field point is a candidate when no difference inside its floor disk passes
the statistic, i.e. when the smallest Hotelling T2 over the differences the
floor allows (:func:`t2_beyond_floor`; a band's ``cov_factor``, else ``cov_mean``)
exceeds the critical T2. Given only T2 (no covariance), the radially shrunk
``T2 (1 - floor/|d|)_+^2`` is used: never below the exact minimum (equal for
an isotropic covariance), so to rounding it flags a superset (conservative).
Scalars ``|d| > floor + crit se``; deterministic comparisons ``|d| > floor``.
Candidates are reconciled against a pinned register YAML
(``schemas/tfm_register.schema.json``) whose entries carry a cause
hypothesis, the person in charge and the next discriminating experiment.
An entry with ``status: resolved`` registers nothing: a
candidate it matches is reported as a recurrence and, unless a live entry
(open or explained) registers it, counts as unregistered. With
``require_registered`` an unregistered candidate gives exit code 1.

Pure numpy/scipy (the register YAML is read through
:func:`msrnoise.config.load_yaml`); no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .frequency import REPORTING_OMEGA
from .layout import TFMDataError
from .uncertainty import field_stats, reim, sample_cov2, scalar_stats

FAMILY_LEVEL = 0.99            # family-wise confidence of every gate (1 % family-wise error)
GATE_STRIDE = 5                # gate points: every fifth point of the 61-point reporting grid
# The 13 preregistered gate omegas [rad/s]: matched on any grid BY VALUE
GATE_OMEGA = REPORTING_OMEGA[::GATE_STRIDE].copy()
GATE_OMEGA.flags.writeable = False
# Sidak family of a field gate: 'observable' (the gate points of one detector/mode
# pair: 13, the default) or 'gate' (every gate point of every
# gated observable, 13 m points), selected explicitly
FAMILY_SCOPES = ('observable', 'gate')
# multiple-testing procedure within a family: the single-step Sidak test (the default)
# or the Holm-Sidak step-down (same verdict and false-fail rate, more power to locate
# the rejected points), selected explicitly
PROCEDURES = ('sidak', 'holm_sidak')
GATE_MIN_REPLICAS = 10         # Hotelling field gates need R >= 10 (R = 5: reported only)
TWO_SIGMA = 2.0                # factor of the unpaired MC-vs-MC rule
OMEGA_RTOL = 1e-12             # omega grids must agree to this relative tolerance
DEGENERATE_RTOL = 1e-12        # 2 x 2 replica covariance treated as singular below this
EXIT_PASS, EXIT_FAIL, EXIT_INVALID = 0, 1, 2
HOTELLING_REFERENCE = '(2(R-1)/(R-2)) F(2, R-2)'
# Decade bands over the reporting grid (closed intervals; edges belong to both)
DEFAULT_BANDS = (('1e-2..1e-1', 1e-2, 1e-1), ('1e-1..1e0', 1e-1, 1.0),
                 ('1e0..1e1', 1.0, 10.0), ('1e1..1e2', 10.0, 100.0),
                 ('1e2..1e3', 100.0, 1e3), ('1e3..1e4', 1e3, 1e4))


class OmegaGridMismatch(TFMDataError):
    """Two omega grids differ (exit 2: grids are never interpolated)."""


# ------------------------------------------------------------- grids, bands

def check_grids(omega, omega_ref, rtol: float = OMEGA_RTOL) -> dict:
    """Refuse (:class:`OmegaGridMismatch`) unless the two grids have the
    same length and agree pointwise to ``rtol`` (relative); never
    interpolated. Returns the record."""
    a = np.atleast_1d(np.asarray(omega, dtype=float))
    b = np.atleast_1d(np.asarray(omega_ref, dtype=float))
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise OmegaGridMismatch(f'omega grids differ in length ({a.size} vs {b.size}); '
                                'grids are never interpolated')
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise OmegaGridMismatch('omega grids must be finite')
    rel = np.abs(a - b) / np.maximum(np.abs(b), np.finfo(float).tiny)
    worst = float(rel.max()) if rel.size else 0.0
    if worst > rtol:
        i = int(np.argmax(rel))
        raise OmegaGridMismatch(f'omega grids differ at index {i} ({a[i]!r} vs {b[i]!r}, '
                                f'relative {worst:.3e} > {rtol:g}); grids are never '
                                'interpolated')
    return {'n': int(a.size), 'max_rel_difference': worst, 'rtol': rtol,
            'interpolated': False}


def band_mask(omega, lo, hi) -> np.ndarray:
    """Points of the closed band lo <= omega <= hi."""
    w = np.asarray(omega, dtype=float)
    return (w >= lo) & (w <= hi)


def gate_indices(n_omega: int, stride: int = GATE_STRIDE) -> np.ndarray:
    """Every ``stride``-th index from the first (an index helper: on the
    61-point reporting grid these are the 13 preregistered gate omegas
    :data:`GATE_OMEGA`; on any other grid they are not, so
    :func:`hotelling_band` locates the gate omegas by value,
    :func:`locate_gate_omega`)."""
    return np.arange(0, int(n_omega), int(stride))


def locate_gate_omega(omega, gate_omega=GATE_OMEGA, rtol: float = OMEGA_RTOL) -> dict:
    """Locate the preregistered gate omegas on a grid BY VALUE (relative
    ``rtol``; never by position, never resampled). Returns the indices of
    the gate omegas found (in gate order), the omegas missing from the grid
    and ``complete`` (all found). A grid that holds a gate omega twice is
    refused (ValueError)."""
    w = np.atleast_1d(np.asarray(omega, dtype=float))
    g = np.atleast_1d(np.asarray(gate_omega, dtype=float))
    if w.ndim != 1 or g.ndim != 1:
        raise ValueError('omega and gate_omega must be 1-D')
    idx, missing = [], []
    for v in g:
        hit = np.flatnonzero(np.abs(w - v) <= rtol * abs(v))
        if hit.size > 1:
            raise ValueError(f'the omega grid holds the gate omega {v!r} more than once')
        if hit.size:
            idx.append(int(hit[0]))
        else:
            missing.append(float(v))
    return {'indices': np.asarray(idx, dtype=int), 'missing': missing,
            'complete': not missing, 'rtol': rtol}


def _is_gate_omega_set(values, gate_omega=GATE_OMEGA, rtol: float = OMEGA_RTOL) -> bool:
    """True when ``values`` are exactly the gate omegas (as a set, by value)."""
    v = np.sort(np.atleast_1d(np.asarray(values, dtype=float)))
    g = np.sort(np.atleast_1d(np.asarray(gate_omega, dtype=float)))
    return v.size == g.size and bool(np.all(np.abs(v - g) <= rtol * np.abs(g)))


def _omega_axis(x, omega, what):
    x = np.asarray(x)
    if x.ndim < 1 or x.shape[0] != np.asarray(omega).size:
        raise ValueError(f'{what}: axis 0 must be omega ({np.asarray(omega).size}), '
                         f'got shape {x.shape}')
    return x


# ------------------------------------------------------------ complex error

def complex_error(theta, ref) -> dict:
    """Complex relative error ``e = theta/ref - 1``, magnitude ratio
    ``|theta/ref|``, phase ``angle(theta/ref)`` [rad], log-gain
    ``ln|theta/ref|`` and the absolute difference. Where ref = 0 the ratio
    quantities are NaN (judge those points by a floor)."""
    t = np.asarray(theta, dtype=complex)
    r = np.asarray(ref, dtype=complex)
    nz = r != 0
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(nz, t / np.where(nz, r, 1.0), np.nan + 0j)
        mag = np.abs(q)
        lg = np.where(nz & (t != 0), np.log(np.where(mag > 0, mag, 1.0)), np.nan)
    return {'e': q - 1.0, 'magnitude_ratio': mag, 'phase_rad': np.angle(q),
            'log_gain': lg, 'abs_diff': np.abs(t - r), 'ref_zero': ~nz}


@dataclass(frozen=True)
class Floor:
    """A declared comparison floor: a point agrees when ``|d| <= eps_abs +
    eps_rel |ref|``."""
    eps_abs: float = 0.0
    eps_rel: float = 0.0

    def __post_init__(self):
        if not (np.isfinite(self.eps_abs) and np.isfinite(self.eps_rel)) \
                or self.eps_abs < 0 or self.eps_rel < 0:
            raise ValueError('floor eps_abs and eps_rel must be finite and >= 0')

    def bound(self, ref) -> np.ndarray:
        return self.eps_abs + self.eps_rel * np.abs(np.asarray(ref))

    def within(self, theta, ref) -> np.ndarray:
        return np.abs(np.asarray(theta) - np.asarray(ref)) <= self.bound(ref)

    def margin(self, theta, ref) -> np.ndarray:
        """|d| / (eps_abs + eps_rel |ref|) (inf where the bound is 0 and d is
        not; NaN where d or the bound is)."""
        d = np.abs(np.asarray(theta) - np.asarray(ref))
        b = self.bound(ref)
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where(b > 0, d / np.where(b > 0, b, 1.0), np.where(d > 0, np.inf, 0.0))
        return np.where(np.isnan(d) | np.isnan(b), np.nan, r)

    def record(self) -> dict:
        return {'eps_abs': self.eps_abs, 'eps_rel': self.eps_rel,
                'rule': '|theta - ref| <= eps_abs + eps_rel |ref|'}


def _select(x, select):
    """x[omega, detector, mode, ...] restricted to the selected detector and
    mode indices (select: {'detector': [...], 'mode': [...]})."""
    if not select:
        return x
    if 'detector' in select and select['detector'] is not None:
        x = np.take(x, np.atleast_1d(select['detector']), axis=1)
    if 'mode' in select and select['mode'] is not None:
        x = np.take(x, np.atleast_1d(select['mode']), axis=2)
    return x


def _summary(t, r, floor) -> dict:
    d = np.abs(t - r)
    ref_absmax = float(np.abs(r).max()) if r.size else 0.0
    ce = complex_error(t, r)
    ok = ~ce['ref_zero']
    out = {'n_points': int(d.size), 'max_abs_diff': float(d.max()) if d.size else 0.0,
           'ref_absmax': ref_absmax,
           'max_rel_absmax': (float(d.max()) / ref_absmax) if ref_absmax > 0 else
           (0.0 if not d.size or d.max() == 0 else float('inf')),
           'max_rel_pointwise': float(np.abs(ce['e'][ok]).max()) if ok.any() else None,
           'max_abs_log_gain': _nanmax_abs(ce['log_gain'][ok]),
           'max_abs_phase_rad': float(np.abs(ce['phase_rad'][ok]).max()) if ok.any() else None,
           'n_ref_zero': int((~ok).sum())}
    if floor is not None:
        m = floor.margin(t, r)
        out['floor'] = {'n_exceed': int((~(m <= 1)).sum()), 'max_margin': float(m.max())
                        if m.size else 0.0, 'pass': bool(np.all(m <= 1))}
    return out


def band_summary(theta, ref, omega, *, bands=DEFAULT_BANDS, floor: Floor | None = None,
                 select=None, omega_ref=None) -> dict:
    """Per band (closed omega intervals) and over all points: the maximum
    absolute difference, ``max|d| / max|ref|`` (abs-max denominator, never a
    signed maximum), the maximum pointwise ``|e|``, log-gain and phase
    error, and the floor result. theta and ref share the layout ``[omega,
    ...]`` (``[omega, detector, mode]`` for ``select`` = {'detector': idx,
    'mode': idx}, a region of observables). ``omega_ref``: the reference's
    own grid, checked against omega (OmegaGridMismatch; never
    interpolated)."""
    grid = check_grids(omega, omega if omega_ref is None else omega_ref)
    t = _omega_axis(np.asarray(theta, dtype=complex), omega, 'theta')
    r = np.asarray(ref, dtype=complex)
    if r.shape != t.shape:
        raise ValueError(f'theta shape {t.shape} != ref shape {r.shape}')
    t, r = _select(t, select), _select(r, select)
    out = {'all': _summary(t, r, floor), 'bands': {}, 'grid': grid,
           'denominator': 'np.abs(ref).max() over the band (and selection)',
           'floor': None if floor is None else floor.record()}
    for lab, lo, hi in bands:
        m = band_mask(omega, lo, hi)
        out['bands'][lab] = dict(_summary(t[m], r[m], floor), omega_min=lo, omega_max=hi) \
            if m.any() else None
    return out


# ------------------------------------------------------------------ scalars

def sidak_alpha(n: int, family: float = FAMILY_LEVEL) -> float:
    """Per-test alpha of a Sidak family of n tests at family-wise
    confidence ``family``: 1 - family^(1/n)."""
    if int(n) < 1:
        raise ValueError('n must be >= 1')
    return float(-np.expm1(np.log(family) / int(n)))


def sidak_t(R: int, n: int, family: float = FAMILY_LEVEL) -> float:
    """t_{1 - alpha/2, R-1}, alpha = 1 - family^(1/n) (4.29 for n = 5, R = 10)."""
    from scipy import stats
    if int(R) < 2:
        raise ValueError('R must be >= 2')
    return float(stats.t.isf(sidak_alpha(n, family) / 2.0, int(R) - 1))


HOLM_SIDAK_DEFINITION = (
    'Holm-Sidak step-down over a family of n tests: order the tests by p-value (smallest '
    'first; for Hotelling T2, largest T2 first) and reject the k-th (k = 1..n) while p_(k) <= '
    '1 - level^(1/(n - k + 1)), stopping at the first test not rejected. Step 1 is the '
    'single-step Sidak test (per-test alpha 1 - level^(1/n)), so "nothing rejected" -- the '
    'gate verdict -- is the single-step verdict and the family-wise false-fail rate is the '
    "single-step Sidak family's (1 - level, exact for independent tests; the step-down "
    'controls it under the same conditions as the single-step test); every test the '
    'single-step test rejects is rejected, and possibly more (power to locate discrepancies). '
    'Adjusted p-values: p~_(k) = max_{j <= k} 1 - (1 - p_(j))^(n - j + 1), capped at 1; a test '
    'is rejected iff p~ <= 1 - level.')


def holm_sidak(p_values, family: float = FAMILY_LEVEL, n_family: int | None = None) -> dict:
    """Holm-Sidak step-down over a family of tests given by their p-values
    (:data:`HOLM_SIDAK_DEFINITION`). ``n_family``: the family size (default:
    the number of p-values; larger when some preregistered tests are not
    evaluated, which keeps the procedure conservative: the untested members
    count as unrejected). Returns ``rejected`` (bool, the input shape),
    ``n_rejected``, the ``order`` (flat indices, smallest p first), the
    per-step ``alpha_step``, the Holm-Sidak ``adjusted`` p-values (input
    shape) and the record fields. NaN p-values refuse (ValueError)."""
    p = np.asarray(p_values, dtype=float)
    flat = p.ravel()
    if np.any(np.isnan(flat)) or np.any(flat < 0) or np.any(flat > 1):
        raise ValueError('holm_sidak: p-values must lie in [0, 1] (no NaN)')
    n = flat.size if n_family is None else int(n_family)
    if n < flat.size or n < 1:
        raise ValueError(f'holm_sidak: family size {n} < number of tests {flat.size}')
    order = np.argsort(flat, kind='stable')
    steps = n - np.arange(flat.size)                              # n, n - 1, ...
    alpha_step = -np.expm1(np.log(family) / steps)                # 1 - level^(1/(n - k + 1))
    rej = np.zeros(flat.size, dtype=bool)
    for k, i in enumerate(order):
        if flat[i] <= alpha_step[k]:
            rej[i] = True
        else:
            break
    with np.errstate(divide='ignore'):
        raw = -np.expm1(steps * np.log1p(-np.minimum(flat[order], 1.0)))  # 1 - (1 - p)^(n-k+1)
    adj_sorted = np.minimum(np.maximum.accumulate(raw), 1.0)
    adj = np.empty_like(flat)
    adj[order] = adj_sorted
    return {'rejected': rej.reshape(p.shape), 'n_rejected': int(rej.sum()),
            'n_tests': int(flat.size), 'n_family': n, 'order': order,
            'alpha_step': alpha_step, 'adjusted': adj.reshape(p.shape), 'level': family,
            'definition': HOLM_SIDAK_DEFINITION}


def _holm_sidak_t2(t2, R: int, n_family: int, family: float) -> dict:
    """The Holm-Sidak step-down on Hotelling T2 values (flat), each step
    against :func:`hotelling_critical` at the step's family size (so step 1
    is the single-step critical value exactly): rejected flags, the step
    critical values (in step order) and the order (largest T2 first)."""
    t = np.asarray(t2, dtype=float).ravel()
    if np.any(np.isnan(t)):
        raise ValueError('Holm-Sidak: NaN T2')
    n = int(n_family)
    if n < t.size:
        raise ValueError(f'Holm-Sidak: family size {n} < number of tests {t.size}')
    order = np.argsort(-t, kind='stable')                         # largest T2 (smallest p) first
    crit = np.array([hotelling_critical(R, n - k, family) for k in range(t.size)])
    rej = np.zeros(t.size, dtype=bool)
    for k, i in enumerate(order):
        if t[i] > crit[k]:
            rej[i] = True
        else:
            break
    return {'rejected': rej, 'order': order, 'critical_steps': crit,
            'n_rejected': int(rej.sum()), 'n_tests': int(t.size), 'n_family': n}


def scalar_mc_vs_exact(values, exact: float, *, n_scalars: int, family: float = FAMILY_LEVEL,
                       name: str = '') -> dict:
    """MC replicas of a scalar against an exact value:
    ``|mean - exact| <= t_{1-alpha/2, R-1} se``, alpha Sidak over the gate's
    ``n_scalars`` scalars (family-wise ``family``)."""
    st = scalar_stats(values)
    if st['R'] < 2:
        raise ValueError('need at least 2 replicas')
    tc = sidak_t(st['R'], n_scalars, family)
    d = st['mean'] - float(exact)
    se = st['se']
    t = d / se if se > 0 else (0.0 if d == 0 else float('inf'))
    return {'name': name, 'value': st['mean'], 'reference': float(exact), 'difference': d,
            'relative_difference': d / float(exact) if exact != 0 else None,
            'se': se, 'sd': st['sd'], 'R': st['R'], 'dof': st['dof'], 't': t,
            't_critical': tc, 'alpha_per_scalar': sidak_alpha(n_scalars, family),
            'n_scalars': int(n_scalars), 'family_level': family,
            'pass': bool(abs(d) <= tc * se),
            'criterion': f'|mean - exact| <= t_(1-alpha/2, R-1) se, alpha = 1 - {family:g}^(1/'
                         f'{int(n_scalars)}) (Sidak)'}


def scalar_mc_vs_mc(a, b, *, k: float = TWO_SIGMA, labels_a=None, labels_b=None,
                    name: str = '') -> dict:
    """MC against MC scalars: the unpaired gate ``|mean_a - mean_b| <= k
    sqrt(se_a^2 + se_b^2)`` (default k = 2) and the paired
    statistic (per-replica differences of the same runs: R equal, labels
    equal when given), always reported (None with the reason when not
    defined)."""
    sa, sb = scalar_stats(a), scalar_stats(b)
    if sa['se'] is None or sb['se'] is None:
        raise ValueError('need at least 2 replicas on each side')
    sig = float(np.hypot(sa['se'], sb['se']))
    d = sa['mean'] - sb['mean']
    out = {'name': name, 'value': sa['mean'], 'reference': sb['mean'], 'difference': d,
           'relative_difference': d / sb['mean'] if sb['mean'] != 0 else None,
           'se': sa['se'], 'reference_se': sb['se'], 'sigma': sig,
           'z': d / sig if sig > 0 else (0.0 if d == 0 else float('inf')),
           'pass': bool(abs(d) <= k * sig), 'k': k,
           'criterion': f'|mean_a - mean_b| <= {k:g} sqrt(se_a^2 + se_b^2) (unpaired)'}
    out['paired'] = _paired_scalars(a, b, labels_a, labels_b)
    return out


def _pairing(ra, rb, labels_a, labels_b):
    """None if the replicas pair (same count; equal label lists when given),
    else the reason."""
    if ra != rb:
        return f'replica counts differ ({ra} vs {rb})'
    if (labels_a is None) != (labels_b is None):
        return 'labels given on one side only'
    if labels_a is not None and list(labels_a) != list(labels_b):
        return 'replica labels differ'
    return None


def _paired_scalars(a, b, labels_a, labels_b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    why = _pairing(a.size, b.size, labels_a, labels_b)
    if why is not None:
        return {'defined': False, 'reason': why}
    st = scalar_stats(a - b)
    se = st['se']
    return {'defined': True, 'mean': st['mean'], 'se': se, 'sd': st['sd'], 'R': st['R'],
            'z': st['mean'] / se if se else (0.0 if st['mean'] == 0 else float('inf')),
            'definition': 'per-replica differences a_r - b_r (same runs)'}


# ------------------------------------------------------------------- fields

def hotelling_critical(R: int, n_points: int, family: float = FAMILY_LEVEL) -> float:
    """Critical one-sample Hotelling T2 (p = 2) at per-point alpha = 1 -
    family^(1/n_points): (2(R-1)/(R-2)) F_{2,R-2}^-1(1 - alpha) (45.0 at R =
    10 and 471 at R = 5, n = 13)."""
    from scipy import stats
    if int(R) < 3:
        raise ValueError('Hotelling T2 on (Re, Im) needs R >= 3')
    r = int(R)
    return float(2.0 * (r - 1) / (r - 2) * stats.f.isf(sidak_alpha(n_points, family), 2, r - 2))


def hotelling_t2(replicas, ref, *, cov_scale: float = 1.0) -> dict:
    """Per-point one-sample Hotelling T2 of complex replicas (R, ...) against
    ref (...): ``T2 = d^T S_mean^-1 d``, d = mean - ref on (Re, Im), S_mean
    = sample covariance (ddof 1) / R, from a QR of the centred replicas
    (no squared condition number). ``cov_scale`` multiplies S_mean (1 = the
    rule; R gives S instead of S/R, the mis-scaled negative test). A
    covariance that is singular to DEGENERATE_RTOL gives T2 = inf (flagged
    ``degenerate``). Also the F-reference p-value, ``cov_mean`` (..., 2,
    2), the covariance the statistic uses (``cov_scale`` x S_mean), and
    ``cov_factor`` (..., 2, 2), its upper-triangular factor U from the same
    QR (``cov_mean = U^T U``, ``T2 = |U^-T d|^2``): the input of the exact
    floor-disk candidate rule (:func:`t2_beyond_floor`) that keeps this
    statistic's conditioning and degeneracy rule."""
    from scipy import stats
    x = np.asarray(replicas, dtype=complex)
    if x.ndim < 1 or x.shape[0] < 3:
        raise ValueError('Hotelling T2 on (Re, Im) needs R >= 3 replicas on axis 0')
    r = x.shape[0]
    ref = np.broadcast_to(np.asarray(ref, dtype=complex), x.shape[1:])
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(ref))):
        raise TFMDataError('Hotelling T2: non-finite values')
    mean = x.mean(axis=0)
    xc = np.moveaxis(reim(x - mean), 0, -2)                    # (..., R, 2)
    rr = np.linalg.qr(xc, mode='r')                             # (..., 2, 2), R^T R = X^T X
    r11, r12, r22 = rr[..., 0, 0], rr[..., 0, 1], rr[..., 1, 1]
    d = reim(mean - ref)
    degenerate = _degenerate_factor(r11, r12, r22)
    with np.errstate(divide='ignore', invalid='ignore'):
        y1 = d[..., 0] / r11
        y2 = (d[..., 1] - r12 * y1) / r22
        t2 = r * (r - 1) * (y1 ** 2 + y2 ** 2) / float(cov_scale)
    t2 = np.where(degenerate, np.inf, t2)
    fstat = t2 * (r - 2) / (2.0 * (r - 1))
    p = np.where(np.isfinite(fstat), stats.f.sf(np.where(np.isfinite(fstat), fstat, 0.0), 2,
                                                r - 2), 0.0)
    return {'T2': t2, 'p_value': p, 'd': mean - ref, 'mean': mean, 'R': r,
            'degenerate': degenerate, 'cov_scale': float(cov_scale),
            'cov_mean': sample_cov2(x) * (float(cov_scale) / r),
            'cov_factor': rr * np.sqrt(float(cov_scale) / (r * (r - 1)))}


def _degenerate_factor(r11, r12, r22):
    """The degeneracy rule of :func:`hotelling_t2` on an upper-triangular
    factor (r11, r12; 0, r22) of the covariance: singular to DEGENERATE_RTOL
    (smaller diagonal over the largest entry), or all zero."""
    big = np.maximum(np.maximum(np.abs(r11), np.abs(r12)), np.abs(r22))
    return (np.minimum(np.abs(r11), np.abs(r22)) <= DEGENERATE_RTOL * big) | (big == 0)


def per_point_t(replicas, ref) -> dict:
    """Per-point t on log-gain and on phase against ref:
    ``t_gain = mean(ln|K_r/ref|) / se``, ``t_phase = mean(angle(K_r/ref)) /
    se`` (se = sd/sqrt(R), ddof 1; the phase of the ratio, never a
    difference of wrapped angles). NaN where the reference or a replica is
    0 (log-gain and phase undefined there; judge such points by T2 and a
    floor)."""
    x = np.asarray(replicas, dtype=complex)
    ref = np.broadcast_to(np.asarray(ref, dtype=complex), x.shape[1:])
    ok = (ref != 0) & np.all(x != 0, axis=0)
    q = np.where(ok, x / np.where(ok, ref, 1.0), 1.0)
    r = x.shape[0]
    out = {}
    for key, v in (('gain', np.log(np.abs(q))), ('phase', np.angle(q))):
        m = v.mean(axis=0)
        se = v.std(axis=0, ddof=1) / np.sqrt(r)
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = np.where(se > 0, m / np.where(se > 0, se, 1.0),
                          np.where(m == 0, 0.0, np.inf))
        out[f't_{key}'] = np.where(ok, tt, np.nan)
        out[f'mean_{key}'] = np.where(ok, m, np.nan)
    out['defined'] = ok
    return out


def _nanmax_abs(x):
    x = np.abs(np.asarray(x, dtype=float))
    return float(np.nanmax(x)) if np.any(np.isfinite(x) | np.isinf(x)) else None


def _family_record(scope: str, family: float, n_obs: int, n_pts: int, n_family: int,
                   alpha: float, procedure: str = 'sidak') -> dict:
    """The Sidak family of a field gate and its overall false-fail rate as
    run (n_pts gate points evaluated per observable, n_obs observables)."""
    n_run = int(n_pts) * int(n_obs)
    if scope == 'observable':
        definition = ('Sidak over the gate points of ONE observable (one detector/mode pair): '
                      f'{n_family} points per family, family-wise {1 - family:g} per '
                      'observable; the gate passes only when every observable passes, so its '
                      f'overall false-fail rate is up to about 1 - {family:g}^m '
                      f'(m = {n_obs} observables)')
    else:
        definition = ('Sidak over every gate point of every gated observable (gate points x '
                      f'm = {n_family} points): family-wise {1 - family:g} for the whole gate')
    extra = {}
    if procedure == 'holm_sidak':          # the default single-step record is unchanged
        definition += ('; Holm-Sidak step-down within each family (the first step is the '
                       'single-step test above, so the verdict and the false-fail rate are '
                       "the single-step family's; later steps locate further rejected points)")
        extra['procedure'] = procedure
    return {'scope': scope, **extra, 'definition': definition, 'level': family,
            'n_observables': int(n_obs), 'n_points_per_observable': int(n_pts),
            'n_points_family': int(n_family), 'n_points_gate': n_run,
            'alpha_per_point': alpha,
            'overall_false_fail_sidak': float(-np.expm1(n_run * np.log1p(-alpha)))
            if n_run else 0.0,
            'overall_false_fail_union_bound': float(min(1.0, n_run * alpha)),
            'overall_false_fail_note': 'the Sidak value 1 - (1 - alpha)^(n m) is exact for '
                                       'independent gate points (Hotelling T2 per point); the '
                                       'union bound n m alpha holds under any dependence'}


def _observable_name(oj: int, obs_shape, detectors, modes):
    """'detector/mode' of a flat observable index of a K[omega, detector,
    mode] field (the flat index itself for other field shapes)."""
    if len(obs_shape) == 2:
        j, m = np.unravel_index(int(oj), obs_shape)
        return f'{detectors[j] if detectors else j}/{modes[m] if modes else m}'
    return str(int(oj))


def _step_down(gflat, pflat, gate_w, R, n_family, family, scope, obs_shape, detectors,
               modes) -> dict:
    """The Holm-Sidak step-down of :func:`hotelling_band` on the gate-point
    T2 ``gflat`` (gate point, observable) and their F-reference p-values:
    one family over every gate point of every observable (scope 'gate') or
    one per observable ('observable'), each of nominal size ``n_family``.
    Rejection compares T2 with the step critical T2 (step 1 = the
    single-step critical value exactly); the adjusted p-values are
    reported."""
    n_pts, n_obs = gflat.shape
    if scope == 'gate':
        fams = [np.arange(n_pts * n_obs)]
    else:
        fams = [np.arange(n_pts) * n_obs + oj for oj in range(n_obs)]
    tflat, pf = gflat.ravel(), pflat.ravel()
    rej = np.zeros(tflat.size, dtype=bool)
    recs = []
    for fam in fams:
        res = _holm_sidak_t2(tflat[fam], R, n_family, family)
        adj = holm_sidak(pf[fam], family, n_family)['adjusted']
        rej[fam[res['rejected']]] = True

        def row(k):
            pos = int(fam[res['order'][k]])
            gi, oj = divmod(pos, n_obs)
            return {'step': k + 1, 'omega': float(gate_w[gi]),
                    'observable': _observable_name(oj, obs_shape, detectors, modes),
                    'T2': float(tflat[pos]), 'T2_critical_step': float(res['critical_steps'][k]),
                    'p_value': float(pf[pos]), 'adjusted_p_value': float(adj[res['order'][k]])}
        nr = res['n_rejected']
        recs.append({'n_family': res['n_family'], 'n_tested': res['n_tests'],
                     'n_rejected': nr, 'rejected': [row(k) for k in range(nr)],
                     'first_not_rejected': row(nr) if nr < res['n_tests'] else None,
                     'T2_critical_first_step': float(res['critical_steps'][0]),
                     'adjusted_p_value_min': float(adj.min())})
    return {'definition': HOLM_SIDAK_DEFINITION, 'scope': scope, 'level': family,
            'n_families': len(fams), 'n_rejected': int(rej.sum()),
            'families': recs if scope == 'observable' else None,
            'family': recs[0] if scope == 'gate' else None, 'rejected': rej}


def hotelling_band(replicas, ref, omega, omega_ref=None, *, gate=None,
                   family: float = FAMILY_LEVEL, family_scope: str = 'observable',
                   procedure: str = 'sidak',
                   shape_source: str | None = None, gated: bool | None = None,
                   cov_scale: float = 1.0, detectors=None, modes=None) -> dict:
    """The K(omega) band rule, MC replicas against a deterministic
    reference. replicas (R, omega, ...) complex, ref (omega, ...) on
    ``omega_ref`` (default: the same grid; a mismatch raises
    OmegaGridMismatch). Observables: every index of the axes after omega
    (detector x mode for a K[omega, detector, mode] field; one for (R,
    omega)).

    Gate points: by default the 13 preregistered gate omegas
    :data:`GATE_OMEGA`, located on the grid by value
    (:func:`locate_gate_omega`). A grid that lacks any of them is reported
    only (``gated`` False, the missing omegas named; the gate omegas it does
    hold are evaluated against the preregistered 13-point family's critical
    value; none held: ``pass`` None). ``gate``: explicit gate point indices
    (distinct grid points); unless they are the preregistered gate omegas
    (by value), they are a custom subsample, reported only, with a Sidak
    family of their own size.

    Family (``family_scope``, :data:`FAMILY_SCOPES`): ``'observable'``
    (default: the gate points of one observable,
    critical T2 45.0 at R = 10) or ``'gate'`` (selected explicitly: every gate
    point of every observable, n m points). ``family`` (the record) gives
    the definition and the gate's overall false-fail rate as run (Sidak
    value and union bound); for the per-observable family that is ``1 -
    0.99^m``, not 1 %.

    Procedure (``procedure``, :data:`PROCEDURES`): ``'sidak'`` (default;
    the single-step test, every gate point against the family's critical T2)
    or ``'holm_sidak'`` (the step-down within each family,
    :data:`HOLM_SIDAK_DEFINITION`: the k-th largest T2 of a family of n
    points against the critical T2 of a family of n - k + 1 points, until
    the first point not rejected). The verdict is the same either way (the
    step-down's first step is the single-step test); with ``'holm_sidak'``
    the record adds ``step_down`` (the rejected points with their step
    critical values, the first point not rejected, the Holm-Sidak adjusted
    p-values' minimum), ``rejected`` (omega, ...) and per-observable
    rejection counts; an observable's ``pass`` is then "the step-down
    rejects none of its gate points" (``pass_single_step``: all of them at
    or below the single-step critical value). Without the step-down,
    ``rejected`` marks the gate points above the single-step critical value
    and ``pass`` is the single-step verdict. The gate's ``pass`` is the same
    under both procedures.

    The rule passes when T2 <= the critical value at every gate point of
    every observable (degenerate covariances fail). ``gated`` (None =
    automatic): True only with the preregistered gate omegas all on the
    grid, ``shape_source='own'`` (independent replicas: exact replica
    covariance) and R >= GATE_MIN_REPLICAS; otherwise the result is reported
    only (``pass`` still computed) with the reasons. Reported: T2 on every
    point, its maximum over all points, the per-point t on log-gain and
    phase, the p-values, the replica mean, ``cov_mean`` and its QR factor
    ``cov_factor`` (:func:`hotelling_t2`; ``cov_factor`` is the input of the
    exact candidate rule consistent with this T2,
    :func:`discrepancy_candidates`)."""
    if family_scope not in FAMILY_SCOPES:
        raise ValueError(f'family_scope must be one of {FAMILY_SCOPES}, got {family_scope!r}')
    if procedure not in PROCEDURES:
        raise ValueError(f'procedure must be one of {PROCEDURES}, got {procedure!r}')
    x = np.asarray(replicas, dtype=complex)
    w = np.asarray(omega, dtype=float)
    if x.ndim < 2 or x.shape[1] != w.size:
        raise ValueError(f'replicas must be (R, omega, ...) with {w.size} omega, got {x.shape}')
    grid = check_grids(w, w if omega_ref is None else omega_ref)
    ref = np.asarray(ref, dtype=complex)
    if ref.shape != x.shape[1:]:
        raise ValueError(f'reference shape {ref.shape} != replica field shape {x.shape[1:]}')
    r = x.shape[0]
    n_obs = int(np.prod(x.shape[2:], dtype=int))
    reasons = []
    if gate is None:
        loc = locate_gate_omega(w)
        g, missing = loc['indices'], loc['missing']
        gate_source = 'preregistered'
        n_per_family = int(GATE_OMEGA.size)            # the preregistered family, always 13
        if missing:
            reasons.append(f'the omega grid lacks {len(missing)} of the {GATE_OMEGA.size} '
                           'preregistered gate omegas (located by value, never resampled): '
                           + ', '.join(f'{v:.6g}' for v in missing) + ' rad/s')
    else:
        g = np.atleast_1d(np.asarray(gate, dtype=int))
        if g.size == 0 or g.min() < 0 or g.max() >= w.size or np.unique(g).size != g.size:
            raise ValueError('gate indices must be distinct points of the grid')
        missing = None
        n_per_family = int(g.size)
        if _is_gate_omega_set(w[g]):
            gate_source = 'preregistered'
        else:
            gate_source = 'custom'
            reasons.append('the gate points given by index are not the preregistered gate '
                           'omegas (REPORTING_OMEGA[::5], by value): a custom subsample is '
                           'reported only')
    n_family = n_per_family * (n_obs if family_scope == 'gate' else 1)
    alpha = sidak_alpha(n_family, family)
    crit = hotelling_critical(r, n_family, family)
    h = hotelling_t2(x, ref, cov_scale=cov_scale)
    pt = per_point_t(x, ref)
    t2 = h['T2']
    gate_t2 = t2[g]
    has_gate = g.size > 0
    passed = bool(np.all(gate_t2 <= crit)) if has_gate else None
    rejected = np.zeros(t2.shape, dtype=bool)
    step_down = None
    if has_gate:
        gflat = gate_t2.reshape(g.size, -1)                       # (gate point, observable)
        if procedure == 'holm_sidak':
            step_down = _step_down(gflat, h['p_value'][g].reshape(gflat.shape), w[g], r,
                                   n_family, family, family_scope, x.shape[2:], detectors,
                                   modes)
            rejected[g] = step_down.pop('rejected').reshape(gate_t2.shape)
            if bool(rejected.any()) != (not passed):            # the first step is single-step
                raise RuntimeError('Holm-Sidak verdict differs from the single-step verdict')
        else:
            rejected[g] = gate_t2 > crit
    if shape_source != 'own':
        reasons.append(f"shape_source is {shape_source!r}, not 'own' (replicas not "
                       'independent: the replica covariance leaves out shape noise)')
    if r < GATE_MIN_REPLICAS:
        reasons.append(f'R = {r} < {GATE_MIN_REPLICAS}: little power (critical T2 '
                       f'{crit:.4g}); reported only')
    auto = not reasons
    is_gated = auto if gated is None else (bool(gated) and auto)
    if gated and not auto:
        reasons.append('gating requested but not allowed')
    obs = None
    if x.ndim == 4:
        obs = {}
        for j in range(x.shape[2]):
            for m in range(x.shape[3]):
                key = f'{detectors[j] if detectors else j}/{modes[m] if modes else m}'
                gt = gate_t2[:, j, m]
                single = bool(np.all(gt <= crit)) if has_gate else None
                nrej = int(rejected[:, j, m].sum())
                obs[key] = {'gate_T2_max': float(gt.max()) if has_gate else None,
                            'pass': single, 'n_rejected': nrej,
                            'T2_max_all': float(t2[:, j, m].max()),
                            'omega_at_T2_max_all': float(w[int(np.argmax(t2[:, j, m]))])}
                if procedure == 'holm_sidak':
                    # an observable passes when the step-down rejects none of its gate
                    # points; the single-step verdict is kept beside it
                    obs[key]['pass'] = (nrej == 0) if has_gate else None
                    obs[key]['pass_single_step'] = single
    i_all = np.unravel_index(int(np.argmax(np.where(np.isfinite(t2), t2, np.inf))), t2.shape)
    return {'rule': 'Hotelling T2 = d^T S_mean^-1 d on (Re, Im), d = replica mean - reference, '
                    'S_mean = sample covariance / R', 'reference_distribution':
            HOTELLING_REFERENCE, 'R': r, 'dof': r - 1, 'family_level': family,
            'family_scope': family_scope, 'procedure': procedure, 'step_down': step_down,
            'rejected': rejected, 'n_rejected': int(rejected.sum()),
            'family': _family_record(family_scope, family, n_obs, g.size, n_family, alpha,
                                     procedure),
            'gate_source': gate_source, 'gate_omega_preregistered': GATE_OMEGA.tolist(),
            'gate_omega_missing': missing,
            'n_gate_points': int(g.size), 'gate_indices': g.tolist(),
            'gate_omega': w[g].tolist(), 'alpha_per_point': alpha,
            'T2_critical': crit, 'pass': passed, 'gated': is_gated,
            'reported_only_reasons': reasons, 'shape_source': shape_source,
            'cov_scale': h['cov_scale'],
            'gate_T2_max': float(gate_t2.max()) if has_gate else None,
            'T2_max_all': float(t2.max()),
            'omega_at_T2_max_all': float(w[i_all[0]]),
            'n_degenerate': int(h['degenerate'].sum()), 'grid': grid,
            'per_observable': obs, 'T2': t2, 'p_value': h['p_value'],
            't_gain': pt['t_gain'], 't_phase': pt['t_phase'],
            't_gain_max_abs': _nanmax_abs(pt['t_gain']),
            't_phase_max_abs': _nanmax_abs(pt['t_phase']),
            'n_t_undefined': int((~pt['defined']).sum()),
            'd': h['d'], 'mean': h['mean'], 'cov_mean': h['cov_mean'],
            'cov_factor': h['cov_factor']}


def _welch_t2(a, b):
    """Unpaired per-point T2 with S_u = S_a/R_a + S_b/R_b (Welch form; an
    approximate reference distribution) and the two-sample Hotelling T2 with
    the pooled covariance (exact F(2, R_a + R_b - 3) under equal
    covariances), with its p-value and the degeneracy flags.

    Both quadratic forms come from QR factors of stacked, weighted, centred
    (Re, Im) replica rows, never from an explicit 2 x 2 covariance (no
    squared condition number): X_a, X_b
    the centred rows of each sample, U_u from QR of [X_a/sqrt(R_a (R_a -
    1)); X_b/sqrt(R_b (R_b - 1))] (U_u^T U_u = S_u) and U_p from QR of
    [X_a; X_b]/sqrt(R_a + R_b - 2) (U_p^T U_p = S_p, the pooled
    covariance); T2_welch = |U_u^-T d|^2 and T2_two_sample = R_a R_b/(R_a +
    R_b) |U_p^-T d|^2, d = mean_a - mean_b on (Re, Im), by the triangular
    solve of :func:`hotelling_t2`. A factor singular to DEGENERATE_RTOL
    (:func:`_degenerate_factor`, the one-sample rule) gives T2 = inf, flagged
    per factor. Returns (T2_welch, T2_two_sample, p_value_two_sample,
    degenerate_welch, degenerate_two_sample)."""
    from scipy import stats
    ra, rb = a.shape[0], b.shape[0]
    d = reim(a.mean(axis=0) - b.mean(axis=0))
    xa = np.moveaxis(reim(a - a.mean(axis=0)), 0, -2)          # (..., R_a, 2)
    xb = np.moveaxis(reim(b - b.mean(axis=0)), 0, -2)          # (..., R_b, 2)

    def quad(rows):
        rr = np.linalg.qr(rows, mode='r')                       # (..., 2, 2), R^T R = W^T W
        r11, r12, r22 = rr[..., 0, 0], rr[..., 0, 1], rr[..., 1, 1]
        degenerate = _degenerate_factor(r11, r12, r22)
        with np.errstate(divide='ignore', invalid='ignore'):
            y1 = d[..., 0] / r11
            y2 = (d[..., 1] - r12 * y1) / r22
            t2 = y1 ** 2 + y2 ** 2
        return np.where(degenerate, np.inf, t2), degenerate
    t2u, deg_u = quad(np.concatenate([xa / np.sqrt(float(ra * (ra - 1))),
                                      xb / np.sqrt(float(rb * (rb - 1)))], axis=-2))
    t2p, deg_p = quad(np.concatenate([xa, xb], axis=-2) / np.sqrt(float(ra + rb - 2)))
    t2p = ra * rb / (ra + rb) * t2p
    nu = ra + rb - 3
    fst = t2p * nu / (2.0 * (ra + rb - 2))
    p = np.where(np.isfinite(fst), stats.f.sf(np.where(np.isfinite(fst), fst, 0.0), 2, nu), 0.0)
    return t2u, t2p, p, deg_u, deg_p


def compare_mc_fields(a, b, omega_a, omega_b=None, *, labels_a=None, labels_b=None,
                      k: float = TWO_SIGMA) -> dict:
    """MC replicas a (Ra, omega, ...) against MC replicas b (Rb, omega,
    ...), unpaired and paired, both always reported (paired: None with the
    reason when the replicas do not pair). Unpaired: the difference of the
    replica means, ``z = |d| / sqrt(se_a^2 + se_b^2)`` (complex modulus; the
    2-sigma analog), the Welch-form T2 (S_a/R_a + S_b/R_b) and the
    two-sample Hotelling T2 with its F(2, Ra + Rb - 3) p-value, both from QR
    factors of the stacked centred replica rows (:func:`_welch_t2`; inf where
    a factor is singular to DEGENERATE_RTOL, flagged in ``degenerate_welch``
    and ``degenerate_two_sample``, bool arrays of the field shape). Paired:
    one-sample Hotelling T2 of the per-replica differences against 0 (F(2,
    R - 2) p-value) and z of the mean difference."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    wa = np.asarray(omega_a, dtype=float)
    grid = check_grids(wa, wa if omega_b is None else omega_b)
    if a.ndim < 2 or b.ndim < 2 or a.shape[1:] != b.shape[1:] or a.shape[1] != wa.size:
        raise ValueError(f'a {a.shape} and b {b.shape} must be (R, omega, ...) with the same '
                         'field shape')
    fa, fb = field_stats(a), field_stats(b)
    d = fa.mean - fb.mean
    sig = np.hypot(fa.se, fb.se)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(sig > 0, np.abs(d) / sig, np.where(d == 0, 0.0, np.inf))
    t2u, t2p, pu, deg_u, deg_p = _welch_t2(a, b)
    out = {'grid': grid, 'unpaired': {
        'difference': d, 'z': z, 'z_max': float(z.max()), 'k': k,
        'n_beyond_k_sigma': int((z > k).sum()), 'T2_welch': t2u, 'T2_two_sample': t2p,
        'p_value_two_sample': pu, 'degenerate_welch': deg_u,
        'degenerate_two_sample': deg_p, 'R_a': fa.R, 'R_b': fb.R,
        'definition': 'd = mean_a - mean_b; z = |d|/sqrt(se_a^2 + se_b^2); T2_welch = d^T '
                      '(S_a/R_a + S_b/R_b)^-1 d; two-sample Hotelling (pooled covariance), '
                      'F(2, R_a + R_b - 3)'}}
    why = _pairing(fa.R, fb.R, labels_a, labels_b)
    if why is not None:
        out['paired'] = {'defined': False, 'reason': why}
    else:
        dif = a - b
        fd = field_stats_safe(dif)
        h = hotelling_t2(dif, 0.0) if fa.R >= 3 else None
        with np.errstate(divide='ignore', invalid='ignore'):
            zp = np.where(fd['se'] > 0, np.abs(fd['mean']) / fd['se'],
                          np.where(fd['mean'] == 0, 0.0, np.inf))
        out['paired'] = {'defined': True, 'mean_difference': fd['mean'], 'se': fd['se'], 'z': zp,
                         'z_max': float(zp.max()),
                         'T2': None if h is None else h['T2'],
                         'p_value': None if h is None else h['p_value'],
                         'definition': 'per-replica differences a_r - b_r (same runs): '
                                       'one-sample Hotelling T2 against 0, F(2, R - 2)'}
    return out


def field_stats_safe(x) -> dict:
    """Mean and se (complex modulus sd / sqrt(R)) of complex replicas,
    without the gain statistics (differences can be 0)."""
    x = np.asarray(x, dtype=complex)
    r = x.shape[0]
    m = x.mean(axis=0)
    sd = np.sqrt((np.abs(x - m) ** 2).sum(axis=0) / (r - 1))
    return {'mean': m, 'se': sd / np.sqrt(r), 'R': r}


# ---------------------------------------------------------------- references

@dataclass
class Reference:
    """A reference K[omega, detector, mode] with its axes, units and
    provenance."""
    omega: np.ndarray
    K: np.ndarray
    detectors: list
    modes: list
    source: str
    units: dict = field(default_factory=dict)
    record: dict = field(default_factory=dict)
    axes: tuple = ('omega', 'detector', 'mode')

    def check_grid(self, omega) -> dict:
        return check_grids(omega, self.omega)


def reference_from_response(resp) -> Reference:
    """A solver :class:`~msrnoise.tfm.frequency.Response` as a reference."""
    return Reference(np.asarray(resp.omega), np.asarray(resp.K), list(resp.detectors),
                     list(resp.modes), 'tfm_response', dict(resp.units),
                     {'method': resp.method})


def reference_from_mpact_layout(obj, *, omega=None) -> Reference:
    """An mpact-layout kernel ``[omega, j, r]`` (``mpact.noise_kernel`` or
    :func:`~msrnoise.tfm.frequency.to_mpact_layout`: j = perturbation/mode,
    r = response/detector) as ``K[omega, detector, mode]`` by an explicit
    transpose (0, 2, 1). obj: a dict with 'kernel' (and 'omega', optional
    'j'/'r' names) or the array itself (then omega is required)."""
    if isinstance(obj, dict):
        ker = np.asarray(obj['kernel'])
        w = obj.get('omega') if omega is None else omega
        jn, rn = obj.get('j'), obj.get('r')
        axes = obj.get('axes')
        if axes is not None and tuple(axes) != ('omega', 'j', 'r'):
            raise ValueError(f"mpact layout must be ('omega', 'j', 'r'), got {tuple(axes)}")
    else:
        ker, w, jn, rn = np.asarray(obj), omega, None, None
    if w is None:
        raise ValueError('the mpact-layout kernel needs its omega grid')
    w = np.asarray(w, dtype=float)
    if ker.ndim != 3 or ker.shape[0] != w.size:
        raise ValueError(f'mpact-layout kernel must be [omega, j, r] with {w.size} omega, got '
                         f'{ker.shape}')
    k = np.ascontiguousarray(ker.transpose(0, 2, 1))
    det = list(rn) if rn is not None else [f'r{i}' for i in range(k.shape[1])]
    mod = list(jn) if jn is not None else [f'j{i}' for i in range(k.shape[2])]
    return Reference(w, k, det, mod, 'mpact_layout',
                     dict(obj.get('units', {})) if isinstance(obj, dict) else {},
                     {'transpose': '[omega, j, r] -> [omega, r, j] = [omega, detector, mode] '
                                   '(axes 0, 2, 1)'})


def reference_from_transfer_function(path, *, key: str = 'g_exact', by_group: bool = False,
                                     scale: complex = 1.0, sha256: str | None = None,
                                     detector: str = 'flux',
                                     mode: str = 'sigma_a_modulation') -> Reference:
    """An msrnoise case artifact ``transfer_function.npz`` (``run_case``) as
    K[omega, detector, mode]: ``key`` 'g_exact' or 'g_num' (``by_group``:
    the ``*_by_group`` arrays, one detector per group), times ``scale``
    (e.g. ``Sigma_a/phi0`` to express a flux transfer function per unit
    relative absorption). The npz sha256 must equal the pin when given
    and the sibling manifest's ``artifacts_sha256`` when a manifest
    exists."""
    if key not in ('g_exact', 'g_num'):
        raise ValueError("key must be 'g_exact' or 'g_num'")
    p = Path(path)
    if p.is_dir():
        p = p / 'transfer_function.npz'
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha256 is not None and got != sha256:
        raise TFMDataError(f'{p}: sha256 {got} differs from the pin {sha256}')
    man = p.parent / 'manifest.json'
    rec = {'path': str(p), 'sha256': got, 'key': key, 'by_group': by_group,
           'scale': [float(np.real(scale)), float(np.imag(scale))]}
    if man.is_file():
        m = json.loads(man.read_text())
        want = (m.get('artifacts_sha256') or {}).get(p.name)
        if want is not None and want != got:
            raise TFMDataError(f'{p}: sha256 differs from its manifest ({want})')
        rec.update(manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest(),
                   case_name=m.get('case_name'), harmonic_convention=m.get(
                       'harmonic_convention'), frequency_unit=m.get('frequency_unit'))
        if m.get('harmonic_convention') not in (None, 'exp(+i*omega*t)') or \
                m.get('frequency_unit') not in (None, 'rad/s'):
            raise TFMDataError(f'{p}: convention {m.get("harmonic_convention")} / unit '
                               f'{m.get("frequency_unit")} is not exp(+i*omega*t) / rad/s')
    else:
        rec['manifest_sha256'] = None
    with np.load(p) as z:
        w = np.asarray(z['omega'], dtype=float)
        name = f'{key}_by_group' if by_group else key
        if name not in z.files:
            raise TFMDataError(f'{p}: no array {name!r}')
        g = np.asarray(z[name], dtype=complex)
    if by_group:
        k = (g * scale)[:, :, None]
        dets = [f'{detector}[g{i}]' for i in range(g.shape[1])]
    else:
        k = (g * scale)[:, None, None]
        dets = [detector]
    return Reference(w, k, dets, [mode], 'msrnoise_transfer_function',
                     {'K': 'transfer_function.npz units x scale'}, rec)


# ----------------------------------------------------------- point kinetics

PK_FORMS = {('source', 'births'): '(1 + s Lambda)/D',
            ('source', 'production'): '1/D',
            ('production_scaling', 'births'): 'N (1 + s Lambda)/D',
            ('production_scaling', 'production'): '(1 + s Lambda)/D',
            ('absorption', 'births'): '-N/D',
            ('absorption', 'production'): '-1/D'}
PK_DEFINITION = ('D(s) = s Lambda + sum_f beta_f s/(lambda_f + s), N(s) = 1 - sum_f beta_f '
                 's/(lambda_f + s) = (1 - beta) + sum_f beta_f lambda_f/(lambda_f + s); '
                 's = i omega, exp(+i omega t)')


@dataclass
class PKParameters:
    """Point-kinetics parameters: beta_f (C,), lambda_f (C,) [1/s] and
    Lambda [s] (the generation time of the kernel in the TFM's own
    normalization, Lambda_c)."""
    beta_f: np.ndarray
    lam: np.ndarray
    Lambda: float
    source: str
    record: dict = field(default_factory=dict)

    def __post_init__(self):
        self.beta_f = np.asarray(self.beta_f, dtype=float).ravel()
        self.lam = np.asarray(self.lam, dtype=float).ravel()
        if self.beta_f.size != self.lam.size or self.beta_f.size == 0:
            raise ValueError('beta_f and lambda_f must have one value per family')
        if not (np.all(np.isfinite(self.beta_f)) and np.all(self.beta_f >= 0)
                and self.beta_f.sum() < 1 and np.all(np.isfinite(self.lam))
                and np.all(self.lam > 0) and np.isfinite(self.Lambda) and self.Lambda > 0):
            raise TFMDataError(f'{self.source}: PK parameters out of range (beta_f >= 0, sum < '
                               '1; lambda_f > 0; Lambda > 0)')
        self.Lambda = float(self.Lambda)

    @property
    def beta(self) -> float:
        return float(self.beta_f.sum())

    def describe(self) -> dict:
        return dict(self.record, source=self.source, beta_by_family=self.beta_f.tolist(),
                    beta=self.beta, decay_constants_per_s=self.lam.tolist(),
                    Lambda_s=self.Lambda)


def pk_parameters_tfm_own(op) -> PKParameters:
    """``parameters: tfm_own``: beta_f^op = psi^T G_f x0 / k and Lambda_c^op
    = psi^T (sum_i G_i o T_i) x0 / k with T_i the declared means of the
    kernel actually used (the operator's convention), the operator's decay
    constants."""
    p = op.parameters()['operator']
    return PKParameters(p['beta_by_family'], op.lam, p['Lambda_c_s'], 'tfm_own',
                        {'kernel_policy': op.kernel_policy, 'delayed_kernel': op.delayed_kernel,
                         'shape_source': op.shape_source, 'k': op.k,
                         'definition': p['definition']})


def pk_parameters_ifp(ds) -> PKParameters:
    """``parameters: ifp`` from an eigenvalue export: Lambda_IFP =
    time_num/(denom k_combined), beta_IFP = beta_num/denom (OpenMC's IFP
    definitions), Lambda_c,IFP = k_combined
    Lambda_IFP, beta_f = beta_IFP x ifp_beta_num_by_family_f / sum (family
    fractions), the export's decay constants. Refused when the export has
    no IFP tallies (OpenMC MG)."""
    need = ('ifp_time_num', 'ifp_beta_num', 'ifp_denom', 'ifp_beta_num_by_family', 'k_combined')
    missing = [n for n in need if not ds.has(n, None)]
    if missing:
        raise TFMDataError(f'{ds.label}: no IFP tallies ({missing}); parameters: ifp refused')
    tn = float(ds.load('ifp_time_num', None))
    bn = float(ds.load('ifp_beta_num', None))
    dn = float(ds.load('ifp_denom', None))
    fam = np.asarray(ds.load('ifp_beta_num_by_family', None), dtype=float)
    k = float(ds.load('k_combined', None))
    if not (dn > 0 and k > 0 and fam.sum() > 0):
        raise TFMDataError(f'{ds.label}: IFP denominator, k_combined and family sum must be > 0')
    lam_ifp = tn / (dn * k)
    beta = bn / dn
    lam = np.asarray(ds.load('decay_constant', None, 'value'), dtype=float)
    return PKParameters(beta * fam / fam.sum(), lam, k * lam_ifp, 'ifp',
                        {'dataset': ds.label, 'Lambda_IFP_s': lam_ifp, 'k_combined': k,
                         'beta_IFP': beta,
                         'family_fractions': (fam / fam.sum()).tolist(),
                         'family_sum_over_total_minus_1': float(fam.sum() / bn - 1.0)
                         if bn > 0 else None,
                         'definition': 'Lambda_c,IFP = k_combined Lambda_IFP, Lambda_IFP = '
                                       'time_num/(denom k_combined); beta_f = beta_IFP x '
                                       'ifp_beta_num_by_family_f / sum_f'})


def _gate_analysis(gate_record) -> dict:
    """The gate record's analysis.json, re-verified against the record's
    manifest (whose sha256 is the record's pin)."""
    mpath = Path(gate_record.path)
    if hashlib.sha256(mpath.read_bytes()).hexdigest() != gate_record.sha256:
        raise TFMDataError(f'{mpath}: gate record changed since it was verified')
    m = json.loads(mpath.read_text())
    ap = mpath.parent / 'analysis' / 'analysis.json'
    want = (m.get('results') or {}).get('analysis.json')
    got = hashlib.sha256(ap.read_bytes()).hexdigest() if ap.is_file() else None
    if want is None or got != want:
        raise TFMDataError(f'{ap}: analysis.json missing or differs from the gate record')
    return json.loads(ap.read_text())


def pk_parameters_gate_record(gate_record, replica, *, which: str = 'ifp',
                              mesh: str | None = None, variant: str = 'pooled') -> PKParameters:
    """PK parameters of one replica from a verified gate record
    (:func:`~msrnoise.tfm.validate.load_gate_record`; its
    ``analysis/analysis.json``, sha256-checked). replica: the seed (int) or
    a dataset (matched by its manifest sha256). which 'ifp': beta_IFP by
    family and Lambda_c = k_combined lambda_IFP; 'tfm': the matrix
    parameters of ``mesh`` (default the record's gate mesh) and
    ``variant`` (moment-row convention,
    :meth:`~msrnoise.tfm.operator.TFMOperator.moment_row_parameters`),
    Lambda_c = k Lambda_TFM."""
    if which not in ('ifp', 'tfm'):
        raise ValueError("which must be 'ifp' or 'tfm'")
    a = _gate_analysis(gate_record)
    reps = a.get('replicas') or []
    if isinstance(replica, (int, np.integer)):
        hit = [r for r in reps if r.get('seed') == int(replica)]
    else:
        sha = getattr(replica, 'manifest_sha256', replica)
        hit = [r for r in reps if r.get('export_manifest_sha256') == sha]
    if len(hit) != 1:
        raise TFMDataError(f'gate record: replica {replica!r} not found once (found {len(hit)})')
    r = hit[0]
    lam = r['decay_constants_per_s']
    rec = {'gate_record': str(gate_record.path), 'gate_record_sha256': gate_record.sha256,
           'seed': r.get('seed'), 'export_manifest_sha256': r.get('export_manifest_sha256')}
    if which == 'ifp':
        k = float(r['k_combined'])
        return PKParameters(r['beta_IFP_by_family'], lam, k * float(r['lambda_IFP_s']),
                            'gate_record:ifp', dict(rec, Lambda_IFP_s=r['lambda_IFP_s'],
                                                    k_combined=k))
    mk = mesh or a.get('gate_mesh')
    res = ((r.get('resolved') or {}).get(mk) or {}).get(variant)
    if not isinstance(res, dict):
        raise TFMDataError(f'gate record: no resolved parameters for mesh {mk} / {variant}')
    k = float(res['k'])
    return PKParameters(res['beta_by_family'], lam, k * float(res['lambda_s']),
                        f'gate_record:tfm:{mk}:{variant}',
                        dict(rec, mesh=mk, variant=variant, Lambda_TFM_s=res['lambda_s'], k=k))


def pk_transfer(mode_kind: str, observable: str, omega, params: PKParameters, *,
                worth: float = 1.0, share: float = 1.0) -> np.ndarray:
    """The matched PK form (module docstring) on omega [rad/s]; worth and
    share default to 1 (the V0 forms)."""
    key = (mode_kind, observable)
    if key not in PK_FORMS:
        raise TFMDataError(f'no PK form for mode {mode_kind!r} on {observable!r} (the six V0 '
                           f'forms: {sorted(PK_FORMS)})')
    s = 1j * np.asarray(omega, dtype=float)
    b, lam, L = params.beta_f, params.lam, params.Lambda
    frac = s[:, None] / (lam[None, :] + s[:, None])                 # s/(lambda_f + s)
    dsum = (b[None, :] * frac).sum(axis=1)
    D = s * L + dsum
    N = (1.0 - b.sum()) + (b[None, :] * (lam[None, :] / (lam[None, :] + s[:, None]))).sum(axis=1)
    if worth == share:
        base = {('source', 'births'): (1 + s * L) / D, ('source', 'production'): 1 / D,
                ('production_scaling', 'births'): N * (1 + s * L) / D,
                ('production_scaling', 'production'): (1 + s * L) / D,
                ('absorption', 'births'): -N / D, ('absorption', 'production'): -1 / D}[key]
        return worth * base
    amp = share + worth * N / D
    # nu and closure B (no external births): births = N x production, as in the TFM
    return {('source', 'births'): amp, ('source', 'production'): amp / (1 + s * L),
            ('production_scaling', 'births'): N * amp,
            ('production_scaling', 'production'): amp,
            ('absorption', 'births'): -N * amp / (1 + s * L),
            ('absorption', 'production'): -amp / (1 + s * L)}[key]


def mode_weights(op, mode) -> dict:
    """First-order PK weights of a mode on a critical operator (psi^T x0 =
    1, K(0) x0 = x0): ``worth`` w = psi^T q(0) of the mode's real-birth
    source at s = 0 (closure B: -psi^T q_B of its fictitious births) and the
    direct ``share`` p (nu: its total extra production; source: its total
    source births; closure B: minus its total fictitious births). Uniform nu
    mode: w = p = 1."""
    if op.normalization != 'critical':
        raise TFMDataError('PK weights need the critical normalization')
    kind = getattr(mode, 'kind', None)
    if getattr(mode, 'flagged', False) or kind not in ('source', 'production_scaling',
                                                         'absorption'):
        raise TFMDataError(f'no PK form for mode {getattr(mode, "name", mode)!r}')
    if kind == 'production_scaling' and mode.types != 'all':
        raise TFMDataError(f'mode {mode.name}: PK forms scale every production type '
                           "(types 'all' only)")
    if kind == 'absorption':
        f = np.asarray(mode.fictitious(op))
        w, p = -float(np.real(op.psi @ f)), -float(np.real(f.sum()))
    elif kind == 'production_scaling':
        q = np.asarray(mode.vector(op, 0.0))
        w, p = float(np.real(op.psi @ q)), float(np.real(mode.extra_production(op).sum()))
    else:
        q = np.asarray(mode.vector(op, 0.0))
        w, p = float(np.real(op.psi @ q)), float(np.real(q.sum()))
    return {'worth': w, 'share': p}


def pk_reference(params: PKParameters, omega, modes, detectors, *, op=None,
                 weights: str = 'unit') -> Reference:
    """PK reference K[omega, detector, mode] for solver modes and detectors,
    each pair matched to one of the six V0 forms by (mode kind, detector
    kind). Only total births and production detectors (no region) and
    physical modes are matched; others are refused (TFMDataError).
    Detector electronics, when present, multiply the form. weights 'unit'
    (default: w = p = 1, the V0 forms) or 'worth' (first-order worth and
    direct share from ``op``, :func:`mode_weights`: the worth-weighted PK of
    regional modes, reported only)."""
    w = np.asarray(omega, dtype=float)
    if weights not in ('unit', 'worth'):
        raise ValueError("weights must be 'unit' or 'worth'")
    if weights == 'worth' and op is None:
        raise ValueError("weights='worth' needs the operator")
    modes, detectors = list(modes), list(detectors)
    k = np.empty((w.size, len(detectors), len(modes)), dtype=complex)
    wts, forms = [], {}
    for m in modes:
        kind = getattr(m, 'kind', None)
        if getattr(m, 'flagged', False) or kind not in ('source', 'production_scaling',
                                                         'absorption'):
            raise TFMDataError(f'no PK form for mode {getattr(m, "name", m)!r}')
        if kind == 'production_scaling' and getattr(m, 'types', 'all') != 'all':
            raise TFMDataError(f'mode {m.name}: PK forms scale every production type')
        wts.append(mode_weights(op, m) if weights == 'worth' else {'worth': 1.0, 'share': 1.0})
    for j, d in enumerate(detectors):
        if d.kind not in ('births', 'production') or d.region is not None:
            raise TFMDataError(f'no PK form for detector {d.name!r} (total births and '
                               'production only)')
        ef = np.array([d.electronics_factor(1j * x) for x in w]) \
            if getattr(d, 'electronics', None) is not None else 1.0
        for i, m in enumerate(modes):
            k[:, j, i] = ef * pk_transfer(m.kind, d.kind, w, params, **wts[i])
            forms[f'{d.name}/{m.name}'] = PK_FORMS[(m.kind, d.kind)]
    return Reference(w, k, [d.name for d in detectors], [m.name for m in modes],
                     f'pk:{params.source}', {'K': 'as the matched TFM mode and detector'},
                     {'parameters': params.describe(), 'forms': forms, 'weights': weights,
                      'mode_weights': {m.name: x for m, x in zip(modes, wts)},
                      'definition': PK_DEFINITION})


# ------------------------------------------------------- discrepancy register

REGISTER_SCHEMA = 'tfm_register'
REGISTER_MATCH_KEYS = ('comparison', 'observable', 'band')
REGISTER_RESOLVED = 'resolved'      # an entry with this status registers nothing (recurrence)


@dataclass
class Register:
    """A pinned discrepancy register (``schemas/tfm_register.schema.json``).
    An entry's ``status`` is 'open' (the default), 'explained' or
    'resolved'; open and explained entries register the candidates they
    match, a resolved one registers none: a candidate it matches has come
    back (a recurrence, :meth:`recurrences`)."""
    name: str
    entries: list
    sha256: str | None = None
    path: str | None = None

    def _matching(self, cand: dict) -> list:
        """Entries whose ``match`` patterns (fnmatch, case-sensitive; a
        missing key matches everything) all match the candidate."""
        return [e for e in self.entries
                if all(fnmatch.fnmatchcase(str(cand.get(key, '')),
                                           str((e.get('match') or {}).get(key, '*')))
                       for key in REGISTER_MATCH_KEYS)]

    def match(self, cand: dict) -> list:
        """Ids of the entries that register the candidate: their ``match``
        patterns all match it and their status is not 'resolved'."""
        return [e['id'] for e in self._matching(cand)
                if e.get('status', 'open') != REGISTER_RESOLVED]

    def recurrences(self, cand: dict) -> list:
        """Ids of the 'resolved' entries that match the candidate (it has
        come back; they do not register it)."""
        return [e['id'] for e in self._matching(cand)
                if e.get('status', 'open') == REGISTER_RESOLVED]

    def record(self) -> dict:
        return {'name': self.name, 'sha256': self.sha256, 'path': self.path,
                'n_entries': len(self.entries)}


def register_from_dict(data: dict, *, sha256: str | None = None, path=None) -> Register:
    """A register from its parsed YAML/JSON content, validated against
    ``schemas/tfm_register.schema.json`` (ConfigError) and for unique entry
    ids."""
    from ..config import ConfigError, validate
    validate(data, REGISTER_SCHEMA)
    ids = [e['id'] for e in data['entries']]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ConfigError(f'register entry ids not unique: {dup}')
    return Register(data['name'], [dict(e) for e in data['entries']], sha256,
                    None if path is None else str(path))


def load_register(path, sha256: str) -> Register:
    """Load a pinned register YAML: its sha256 must equal ``sha256``
    (TFMDataError otherwise; an unpinned register is refused), the YAML is
    read with duplicate keys refused (:func:`msrnoise.config.load_yaml`)
    and validated (:func:`register_from_dict`)."""
    from ..config import load_yaml
    p = Path(path)
    if not sha256:
        raise TFMDataError(f'{p}: the discrepancy register must be pinned by sha256')
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != sha256:
        raise TFMDataError(f'{p}: register sha256 {got} differs from the pin {sha256}')
    return register_from_dict(load_yaml(p), sha256=got, path=p)


_EIG_DEGENERATE = 64.0 * np.finfo(float).eps   # 2 x 2 covariance eigenvalue ratio: singular
_FLOOR_NEWTON_MAXIT = 400
_FLOOR_ZERO = 1e-30                            # a floor below 1e-30 |d| is no floor
_FLOOR_SAFE = 2.0 ** 128                       # max(|Re d|, |Im d|) beyond [1/SAFE, SAFE]: scaled


def _factor_eigh(u):
    """Ascending variances s (n, 2) and eigenvectors q (n, 2, 2; columns) of
    ``cov = U^T U`` from its upper-triangular factor U (n, 2, 2), without
    the squared condition number of an explicit cov: U is first scaled by a
    power of two (exact; the variances of cov are ``4^e`` times the returned
    s), s_max comes from the trace and the off-diagonal (no cancellation),
    ``s_min = det(U)^2 / s_max`` (relative accuracy whatever the ratio) and
    the s_max eigenvector from whichever of its two exact forms has no
    cancellation. All-zero factors give NaN variances (singular: mask)."""
    big = np.abs(u).max(axis=(-2, -1))
    e = np.frexp(np.where(big > 0, big, 1.0))[1]
    v = np.ldexp(u, -e[:, None, None])                            # max |u| in [1/2, 1)
    u11, u12, u22 = v[:, 0, 0], v[:, 0, 1], v[:, 1, 1]
    c11, c12, c22 = u11 * u11, u11 * u12, u12 * u12 + u22 * u22
    half = 0.5 * (c11 - c22)
    rad = np.hypot(half, c12)
    s1 = 0.5 * (c11 + c22) + rad
    with np.errstate(divide='ignore', invalid='ignore'):
        s0 = (u11 * u22) ** 2 / s1
    first = c11 >= c22
    vx = np.where(first, half + rad, c12)                         # (s1 - c22, c12) or
    vy = np.where(first, c12, rad - half)                         # (c12, s1 - c11)
    nv = np.hypot(vx, vy)
    ok = nv > 0                                                   # isotropic: any basis
    vx = np.where(ok, vx / np.where(ok, nv, 1.0), 1.0)
    vy = np.where(ok, vy / np.where(ok, nv, 1.0), 0.0)
    q = np.stack([np.stack([-vy, vx], -1), np.stack([vx, vy], -1)], -1)
    return np.stack([s0, s1], -1), q, e


def t2_beyond_floor(theta, ref, cov_mean=None, bound=None, *, cov_factor=None) -> np.ndarray:
    """The smallest Hotelling T2 over the differences a floor allows: ``min
    over complex e, |e| <= bound, of (d - e)^T cov_mean^-1 (d - e)`` on (Re,
    Im), d = theta - ref; 0 when ``|d| <= bound``. It exceeds the critical
    T2 exactly when no point of the floor disk around the reference passes
    the statistic (the floor plus the gate statistic: the Minkowski sum of
    the floor disk and the confidence ellipse). Shapes broadcast; bound is
    required. The covariance the statistic uses is given either as cov_mean
    (..., 2, 2) or (keyword ``cov_factor``, cov_mean None) as its
    upper-triangular factor U, ``cov_mean = U^T U`` (``cov_factor`` of
    :func:`hotelling_t2` / :func:`hotelling_band`, from the QR of the
    centred replicas); exactly one of the two.

    Method: in the eigenbasis of the covariance (variances s_i, coordinates
    c_i of d) the minimizer is on the circle ``|e| = bound``, ``e(mu) = (I
    + mu cov)^-1 d`` with one Lagrange multiplier mu >= 0, the root of the
    secular equation ``1/|e(mu)| = 1/bound``; ``1/|e(mu)|`` is concave and
    increasing in mu (Cauchy-Schwarz), so Newton from mu = 0 rises
    monotonically to the root (Moré-Sorensen form). Then ``T2 = sum_i c_i^2
    mu^2 s_i/(1 + mu s_i)^2``. An isotropic covariance s gives ``(|d| -
    bound)^2/s``, the radial shrink ``T2 (1 - bound/|d|)^2``; otherwise the
    radial shrink is larger. A singular covariance gives inf outside the
    disk.

    * ``cov_factor``: the variances come from U without squaring its
      condition number (:func:`_factor_eigh`) and U is singular by
      :func:`hotelling_t2`'s own rule (DEGENERATE_RTOL on its diagonal), so
      the rule agrees with the band statistic to rounding: at floor 0 it is
      the band's T2 outside the disk, inf there exactly where the band's T2
      is (``degenerate``), and never above the band's T2 or its radial
      shrink; inside or on the disk, d = 0 at floor 0 included, it is 0
      (also on a degenerate factor, where the band's T2 is inf).
    * ``cov_mean``: an explicit 2 x 2 covariance carries its eigenvalue
      ratio only to about eps (rounded entries): below 64 eps it is
      singular (inf outside the disk) even where :func:`hotelling_t2`'s QR
      T2 is finite, and above, the floor-0 value differs from the QR T2 by
      about eps x the condition number. Use ``cov_factor`` with a band.

    Scale: a difference whose larger component lies outside [2^-128, 2^128]
    is scaled, with the floor, by a power of two (exact) before the
    iteration and the variance carried as mantissa and exponent, so the
    result does not overflow or vanish at extreme magnitudes (T2 is
    invariant under d, bound -> a d, a bound, cov -> a^2 cov); inside that
    range nothing is rescaled."""
    d = reim(np.asarray(theta, dtype=complex) - np.asarray(ref, dtype=complex))
    factor = cov_factor is not None
    if factor == (cov_mean is not None):
        raise ValueError('t2_beyond_floor: pass cov_mean or cov_factor (exactly one)')
    if bound is None:
        raise ValueError('t2_beyond_floor: the floor bound is required (0: no floor)')
    name = 'cov_factor' if factor else 'cov_mean'
    cov = np.asarray(cov_factor if factor else cov_mean, dtype=float)
    b = np.asarray(bound, dtype=float)
    if cov.ndim < 2 or cov.shape[-2:] != (2, 2):
        raise ValueError(f'{name} must be (..., 2, 2), got {cov.shape}')
    shape = np.broadcast_shapes(d.shape[:-1], cov.shape[:-2], b.shape)
    d = np.broadcast_to(d, shape + (2,)).reshape(-1, 2)
    cov = np.broadcast_to(cov, shape + (2, 2)).reshape(-1, 2, 2)
    b = np.broadcast_to(b, shape).reshape(-1)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(cov)) and np.all(np.isfinite(b))):
        raise ValueError(f't2_beyond_floor: non-finite theta, ref, {name} or bound')
    if np.any(b < 0):
        raise ValueError('t2_beyond_floor: the floor bound must be >= 0')
    if factor:
        if np.any(cov[:, 1, 0] != 0):
            raise ValueError('cov_factor must be upper triangular (cov_mean = U^T U)')
        singular = _degenerate_factor(cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1])
        s, q, eu = _factor_eigh(cov)
        smax = s[:, 1]
        sm_m, sm_e = np.frexp(np.where(singular, 1.0, smax))
        sm_e = sm_e + 2 * eu                                     # s_max = sm_m 2^sm_e
    else:
        big = np.abs(cov).max(axis=(-2, -1))
        if np.any(np.abs(cov[:, 0, 1] - cov[:, 1, 0]) > _EIG_DEGENERATE * big):
            raise ValueError('cov_mean must be symmetric')
        s, q = np.linalg.eigh(cov)                               # ascending variances
        smax = s[:, 1]
        if np.any(s[:, 0] < -_EIG_DEGENERATE * np.abs(smax)):
            raise ValueError('cov_mean must be positive semidefinite')
        singular = (smax <= 0) | (s[:, 0] <= _EIG_DEGENERATE * smax)
        sm_m, sm_e = np.frexp(smax)
    # extreme magnitudes: d and the floor scaled by 2^k (exact; k = 0 in range)
    dmax = np.abs(d).max(axis=1)
    k = np.where((dmax == 0) | ((dmax >= 1.0 / _FLOOR_SAFE) & (dmax <= _FLOOR_SAFE)), 0,
                 -np.frexp(dmax)[1])
    with np.errstate(over='ignore', under='ignore'):
        d = np.ldexp(d, k[:, None])
        b = np.ldexp(b, k)
    c = np.einsum('nji,nj->ni', q, d)                            # eigen-coordinates q^T d
    a = c * c
    dn = np.hypot(d[:, 0], d[:, 1])
    inside = dn <= b
    out = np.zeros(d.shape[0])
    out[~inside & singular] = np.inf
    work = np.flatnonzero(~inside & ~singular)
    if work.size:
        sm = smax[work]
        sp = s[work] / sm[:, None]                               # s_i / s_max in (0, 1]
        aw, bw = a[work], b[work]
        t2 = np.empty(work.size)                                 # T2 x s_max 2^(2k)
        nofloor = bw <= _FLOOR_ZERO * dn[work]
        t2[nofloor] = (aw[nofloor] / sp[nofloor]).sum(axis=1)
        j = np.flatnonzero(~nofloor)
        if j.size:
            A, S, inv_b = aw[j], sp[j], 1.0 / bw[j]
            x = np.zeros(j.size)                                 # x = mu s_max
            active = np.ones(j.size, dtype=bool)
            eps = np.finfo(float).eps
            for _ in range(_FLOOR_NEWTON_MAXIT):
                den = 1.0 + x[:, None] * S
                h = (A / den ** 2).sum(axis=1)                   # |e|^2
                dpsi = (A * S / den ** 3).sum(axis=1) * h ** -1.5   # d(1/|e|)/dx > 0
                step = (inv_b - h ** -0.5) / dpsi
                active &= step > 4.0 * eps * x
                if not active.any():
                    break
                x = np.where(active, x + step, x)
            else:
                raise RuntimeError('t2_beyond_floor: the secular equation did not converge')
            den = 1.0 + x[:, None] * S
            t2[j] = (A * x[:, None] ** 2 * S / den ** 2).sum(axis=1)
        with np.errstate(over='ignore', under='ignore'):         # / s_max 2^(2k): exact scaling
            out[work] = np.ldexp(t2 / sm_m[work], -sm_e[work] - 2 * k[work])
    if np.any(np.isnan(out)):
        raise RuntimeError('t2_beyond_floor: NaN result')
    return out.reshape(shape)


def discrepancy_candidates(comparison: str, theta, ref, omega, *, detectors, modes,
                           bands=DEFAULT_BANDS, floor: Floor | None = None, T2=None,
                           T2_critical: float | None = None, cov_mean=None,
                           cov_factor=None, omega_ref=None) -> list:
    """Candidates of one field comparison K[omega, detector, mode]: every
    (observable = 'detector/mode', band) with a point whose difference
    exceeds its floor plus the gate statistic.

    * ``cov_factor`` (omega, detector, mode, 2, 2; :func:`hotelling_band`'s
      QR factor, ``cov_mean = U^T U``) and ``T2_critical``: the exact rule,
      the smallest T2 over the differences within the floor disk
      (:func:`t2_beyond_floor`) above the critical value, consistent with
      the band's T2 to rounding: never above it (a point the band passes is
      no candidate) and, outside the floor disk, inf (a candidate) exactly
      at the band's degenerate points; inside or on the disk the result is
      0, d = 0 at floor 0 included, so such a point is no candidate even
      where the band's T2 is inf. The input for a band;
    * ``cov_mean`` (the same shape; any covariance) and ``T2_critical``: the
      same exact rule from an explicit covariance, which resolves an
      eigenvalue ratio only down to 64 eps (below: singular, inf outside the
      floor, even where the band's QR T2 is finite);
    * ``T2`` only (per point, the field's shape) and ``T2_critical``: the
      radially floor-shrunk ``T2 (1 - floor/|d|)_+^2`` above the critical
      value. Conservative: never below the exact minimum (equal for an
      isotropic covariance), so with the band's T2 it flags, to rounding, a
      superset of the exact rule's candidates from the band's ``cov_factor``
      (the radial direction is not the cheapest one for an anisotropic
      covariance); from ``cov_mean`` too wherever that resolves the
      covariance;
    * none: ``|d| > floor`` (deterministic comparisons).

    A NaN difference is a candidate under the floor rule and the T2 rule;
    the exact rule refuses it (ValueError).

    T2, cov_mean and cov_factor are alternatives (more than one:
    ValueError); each must have the field's shape (never broadcast).
    ``omega_ref``: the reference grid, checked against omega
    (OmegaGridMismatch). Each candidate records the rule
    (``candidate_rule``)."""
    check_grids(omega, omega if omega_ref is None else omega_ref)
    t = np.asarray(theta, dtype=complex)
    r = np.asarray(ref, dtype=complex)
    w = np.asarray(omega, dtype=float)
    if t.shape != r.shape or t.ndim != 3 or t.shape[0] != w.size:
        raise ValueError('theta and ref must be [omega, detector, mode] on omega')
    if len(detectors) != t.shape[1] or len(modes) != t.shape[2]:
        raise ValueError('detector and mode names do not match the field')
    given = [n for n, v in (('T2', T2), ('cov_mean', cov_mean), ('cov_factor', cov_factor))
             if v is not None]
    if len(given) > 1:
        raise ValueError('pass cov_factor or cov_mean (the exact floor-disk rule) or T2 (the '
                         f'radial shrink), not {" and ".join(given)}')
    if given and T2_critical is None:
        raise ValueError(f'{given[0]} needs T2_critical')
    fl = floor or Floor()
    d = np.abs(t - r)
    fb = fl.bound(r)
    if cov_mean is not None or cov_factor is not None:
        name = 'cov_mean' if cov_mean is not None else 'cov_factor'
        cm = np.asarray(cov_mean if cov_mean is not None else cov_factor, dtype=float)
        if cm.shape != t.shape + (2, 2):
            raise ValueError(f'{name} shape {cm.shape} != field shape {t.shape} + (2, 2)')
        stat = 'min over |e| <= floor of Hotelling T2(d - e) > critical (exact floor disk)'
        if cov_mean is not None:
            excess = t2_beyond_floor(t, r, cm, fb)
        else:
            excess = t2_beyond_floor(t, r, None, fb, cov_factor=cm)
            stat += '; covariance from its QR factor'
        hit = ~(excess <= T2_critical)                            # a NaN is a candidate
        rule = 'exact_floor_disk'
    elif T2 is not None:
        tt = np.asarray(T2, dtype=float)
        if tt.shape != t.shape:
            raise ValueError(f'T2 shape {tt.shape} != field shape {t.shape} (never broadcast)')
        if np.any(np.isnan(tt)) or np.any(tt < 0):
            raise ValueError('T2 must be >= 0 (inf allowed: a degenerate covariance), not NaN')
        with np.errstate(divide='ignore', invalid='ignore'):
            shrink = np.where(d > 0, np.clip(1.0 - fb / np.where(d > 0, d, 1.0), 0.0, None), 0.0)
            excess = np.where(shrink > 0, tt * shrink ** 2, np.where(np.isnan(d), np.nan, 0.0))
        hit = ~(excess <= T2_critical)                            # a NaN is a candidate
        rule = 'radial_shrink'
        stat = ('radially floor-shrunk Hotelling T2 (1 - floor/|d|)_+^2 > critical '
                '(conservative: >= the exact floor-disk minimum)')
    else:
        excess = None
        hit = ~(d <= fb)                                          # a NaN is a candidate
        rule = 'floor'
        stat = '|d| > floor'
    out = []
    for j, dn in enumerate(detectors):
        for m, mn in enumerate(modes):
            for lab, lo, hi in bands:
                bm = band_mask(w, lo, hi)
                hb = hit[bm, j, m]
                if not hb.any():
                    continue
                ra = float(np.abs(r[bm, j, m]).max())
                c = {'comparison': comparison, 'observable': f'{dn}/{mn}', 'band': lab,
                     'n_points': int(hb.sum()),
                     'omega_flagged': w[bm][hb].tolist(),
                     'max_rel_absmax': float(d[bm, j, m].max() / ra) if ra > 0 else None,
                     'statistic': stat, 'candidate_rule': rule, 'floor': fl.record()}
                if excess is not None:
                    c['max_T2_excess_over_critical'] = float(excess[bm, j, m].max()
                                                             / T2_critical)
                out.append(c)
    return out


def scalar_candidate(comparison: str, name: str, value: float, ref: float, *, se: float = 0.0,
                     critical: float = 0.0, floor: Floor | None = None) -> list:
    """A scalar candidate (list of 0 or 1) when ``|value - ref| > floor +
    critical se``."""
    fl = floor or Floor()
    d = abs(float(value) - float(ref))
    lim = float(fl.bound(ref)) + float(critical) * float(se)
    if d <= lim:
        return []
    return [{'comparison': comparison, 'observable': name, 'band': 'scalar', 'difference': d,
             'limit': lim, 'statistic': '|d| > floor + critical se', 'floor': fl.record()}]


def reconcile(candidates: list, register: Register | None, *,
              require_registered: bool = False) -> dict:
    """Reconcile candidates with a register: each candidate is registered
    (``registered_by``: the ids of the open or explained entries that match
    it) or unregistered. A 'resolved' entry registers nothing: a candidate it
    matches has come back and is listed under ``recurrences`` (with
    ``recurrence_of`` on its row); unless a live entry also registers it, it
    is unregistered. Entries matching no candidate are listed
    (``unused_entries``). ``exit_code`` is 1 when ``require_registered`` and
    a candidate is unregistered, else 0."""
    rows, unreg, recur = [], [], []
    for c in candidates:
        ids = [] if register is None else register.match(c)
        rids = [] if register is None else register.recurrences(c)
        rows.append(dict(c, registered_by=ids, recurrence_of=rids))
        key = {k: c.get(k) for k in REGISTER_MATCH_KEYS}
        if not ids:
            unreg.append(key)
        if rids:
            recur.append(dict(key, resolved_entries=rids, registered=bool(ids)))
    used = {i for r in rows for i in r['registered_by'] + r['recurrence_of']}
    unused = [] if register is None else [e['id'] for e in register.entries
                                          if e['id'] not in used]
    failed = bool(require_registered and unreg)
    return {'register': None if register is None else register.record(),
            'n_candidates': len(rows), 'candidates': rows, 'unregistered': unreg,
            'recurrences': recur, 'unused_entries': unused,
            'require_registered': bool(require_registered),
            'passed': not failed, 'exit_code': EXIT_FAIL if failed else EXIT_PASS,
            'rule': 'a candidate exceeds its floor plus the gate statistic; open and explained '
                    "entries register it, a 'resolved' entry does not (a recurrence); with "
                    'require_registered an unregistered candidate exits 1'}
