"""Element time kernels of the TFM kinetics operator (TFM-C P2a).

A kernel gives, for a set of mesh elements ``(dest, born)``, the Laplace
transform ``F(s) = E[exp(-s tau)]`` of the normalized time distribution
from a birth to the production it causes (convention ``exp(+i omega t)``,
``s = i omega``; a delay ``tau`` multiplies an amplitude by
``exp(-s tau)``). Every kernel object provides, per element:

* ``F(s)`` and ``one_minus_F(s)``. The second is evaluated
  cancellation-free (``s T/(1 + s T)``, ``-expm1(...)`` and series forms),
  so the near-DC assembly ``I - K(s)`` keeps full relative accuracy. Both
  accept any complex ``s`` (the public solver rejects ``omega <= 0``; the
  operator-level checks evaluate ``s = -i omega``, real ``s`` and
  ``s = i h``). ``F(0)`` is 1 exactly.
* ``moments()``: the declared normalized moments ``(1, mean, E[tau^2])``,
  computed from the fitted parameters (not echoed from the input), and
  ``declared_moments()`` = the element weight ``M0`` times them.
* ``mean``: ``-F'(0)``, the declared mean time [s].
* ``valid`` (bool per element) and ``flags`` (named bool arrays).

Forms (``FORMS``):

``exponential``    ``1/(1 + s T)``, ``T = M1/M0``. Diagnostic only.
``gamma``          ``(1 + s T c2)^(-1/c2)``, evaluated as
                   ``exp(-log1p(s T c2)/c2)`` with an accurate complex
                   ``log1p`` (numpy's loses the real part for small
                   arguments), so it stays stable as ``c2 -> 0``;
                   ``c2 = M0 M2/M1^2 - 1``.
``two_moment``     balanced-means H2 where ``c2 >= 1``; gamma for
                   ``tau < c2 < 1``; the pure delay ``exp(-s T)`` for
                   ``|c2| <= tau``; refused (``valid = False``) for
                   ``c2 < -tau``. ``F = 1`` is never used.
                   ``tau = 64 eps`` for directly tallied moments and
                   ``64 eps kappa`` for difference-derived moments, with
                   ``kappa`` the element's largest ratio of the total
                   moment to the derived moment.
``binned``         the fixed-source histogram with uniform density in each
                   time bin, ``sum_j w_j exp(-s t_mid,j) sinh(x_j)/x_j``,
                   ``x_j = s dt_j/2``.
``binned_moment``  the histogram with one linear in-bin tilt ``a`` per
                   element (density ``(1 + a u)/2`` on ``u in [-1, 1]`` in
                   every bin, ``|a| <= 1``), chosen so the mean equals the
                   fixed-source run's tallied ``M1/M0``. Elements that need
                   ``|a| > 1`` are clipped and flagged (``clipped``); their
                   declared mean is the clipped kernel's own mean. M2 is not
                   matched.
``binned_shift``   diagnostic: the histogram shifted in time to the tallied
                   mean.
``instantaneous``  ``F = 1`` (no flight time); only as the delayed kernel
                   switch or for parity tests.
``exact``          a callable over the mesh (manufactured cases).

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import math

import numpy as np

from .layout import TFMDataError

EPS = float(np.finfo(float).eps)
TAU_FACTOR = 64.0             # tau = 64 eps (tallied) / 64 eps kappa (derived)
FORMS = ('exponential', 'gamma', 'two_moment', 'binned', 'binned_moment', 'binned_shift',
         'instantaneous', 'exact')
BINNED_FORMS = ('binned', 'binned_moment', 'binned_shift')
# two_moment branch codes
BRANCHES = {0: 'h2', 1: 'gamma', 2: 'delay', 3: 'refused'}
H2, GAMMA, DELAY, REFUSED = 0, 1, 2, 3
_SERIES_MAX = 1.0             # |x| below which the bin functions use their series
_HUGE_RE = 300.0              # |Re x| above which the bin functions avoid sinh/cosh


# ------------------------------------------------------- elementary functions

def log1p_c(z):
    """log(1 + z) for complex z, accurate for small |z|: real part
    0.5*log1p(x (2 + x) + y^2), imaginary part atan2(y, 1 + x). (numpy's
    complex log1p takes log(hypot(1 + x, y)) and loses the real part for
    small arguments: 1e-12(1 + i) gives a 9e-5 relative error.)"""
    z = np.asarray(z, dtype=complex)
    x, y = z.real, z.imag
    return 0.5 * np.log1p(x * (2.0 + x) + y * y) + 1j * np.arctan2(y, 1.0 + x)


def _series(x, coeffs, odd=False):
    """sum_k c_k x^(2k) (or x^(2k+1) when odd) by Horner in x^2."""
    x2 = x * x
    acc = np.zeros_like(x) + coeffs[-1]
    for c in coeffs[-2::-1]:
        acc = acc * x2 + c
    return acc * x if odd else acc


# sinh(x)/x - 1 = sum_{k>=1} x^(2k)/(2k+1)!  (coefficients of x^2, x^4, ...)
_SINHC_M1 = [1.0 / math.factorial(2 * k + 1) for k in range(1, 11)]
# (x cosh x - sinh x)/x^2 = sum_{n>=1} 2n/(2n+1)! x^(2n-1)
_ODD = [2.0 * n / math.factorial(2 * n + 1) for n in range(1, 12)]


def sinhc_m1(x):
    """sinh(x)/x - 1 for complex x, cancellation-free (series for |x| < 1)."""
    x = np.asarray(x, dtype=complex)
    small = np.abs(x) < _SERIES_MAX
    out = np.empty_like(x)
    xs = x[small]
    out[small] = _series(xs, _SINHC_M1) * (xs * xs)
    xl = x[~small]
    with np.errstate(over='ignore', invalid='ignore'):
        out[~small] = np.sinh(xl) / xl - 1.0
    return out


def sinhc(x):
    """sinh(x)/x for complex x (1 at x = 0): 1 + series for |x| < 1, the
    direct quotient sinh(x)/x for |x| >= 1. (Forming 1 + (sinh(x)/x - 1)
    there would keep only absolute accuracy eps, i.e. relative error
    eps/|sinh(x)/x|, which grows like |x| for imaginary x.)"""
    x = np.asarray(x, dtype=complex)
    small = np.abs(x) < _SERIES_MAX
    out = np.empty_like(x)
    xs = x[small]
    out[small] = 1.0 + _series(xs, _SINHC_M1) * (xs * xs)
    xl = x[~small]
    with np.errstate(over='ignore', invalid='ignore'):
        out[~small] = np.sinh(xl) / xl
    return out


def odd_c(x):
    """(x cosh x - sinh x)/x^2 for complex x, cancellation-free (series for
    |x| < 1; 0 at x = 0). Equals x/3 + x^3/30 + ...; i j1(y) at x = i y."""
    x = np.asarray(x, dtype=complex)
    small = np.abs(x) < _SERIES_MAX
    out = np.empty_like(x)
    out[small] = _series(x[small], _ODD, odd=True)
    xl = x[~small]
    with np.errstate(over='ignore', invalid='ignore'):
        out[~small] = (xl * np.cosh(xl) - np.sinh(xl)) / (xl * xl)
    return out


def bin_factors(s, lo, hi):
    """Per time bin [lo, hi): the uniform-density transform
    e_j = exp(-s t_mid) sinh(x)/x, its complement 1 - e_j and the tilt term
    o_j = exp(-s t_mid) (x cosh x - sinh x)/x^2 (x = s dt/2), all
    cancellation-free (sinh(x)/x is the direct quotient for |x| >= 1, so
    e_j keeps relative accuracy also where omega dt >> 1). A bin with
    |Re x| > 300 (large real s) uses only the overflow-free forms
    exp(-s lo)(1 - exp(-s dt))/(s dt) and
    [exp(-s lo)(x - 1) + exp(-s hi)(x + 1)]/(2 x^2); the sinh/cosh forms
    are not evaluated there."""
    s = complex(s)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    mid, dt = 0.5 * (lo + hi), hi - lo
    x = s * dt / 2.0
    e = np.empty_like(x)
    one_minus = np.empty_like(x)
    o = np.empty_like(x)
    huge = np.abs(x.real) > _HUGE_RE
    keep = ~huge
    if keep.any():
        xk, sm = x[keep], -s * mid[keep]
        em = np.exp(sm)
        e[keep] = em * sinhc(xk)
        one_minus[keep] = -np.expm1(sm) - em * sinhc_m1(xk)
        o[keep] = em * odd_c(xk)
    if huge.any():
        xh, loh, hih = x[huge], lo[huge], hi[huge]
        elo, ehi = np.exp(-s * loh), np.exp(-s * hih)
        eh = elo * (-np.expm1(-2.0 * xh)) / (2.0 * xh)
        e[huge] = eh
        one_minus[huge] = 1.0 - eh
        o[huge] = (elo * (xh - 1.0) + ehi * (xh + 1.0)) / (2.0 * xh * xh)
    return e, one_minus, o


# ------------------------------------------------------------------- kernels

class ElementKernel:
    """Base class: a kernel over ``n`` elements (see the module docstring).
    Subclasses implement ``_F``, ``_one_minus_F`` and ``_moments``."""

    form = 'kernel'

    def __init__(self, n: int, weight=None):
        self.n = int(n)
        self.weight = None if weight is None else np.asarray(weight, dtype=float).copy()
        self.valid = np.ones(self.n, dtype=bool)
        self.flags: dict = {}
        self._mom = None

    # -- evaluation ---------------------------------------------------------
    def F(self, s) -> np.ndarray:
        """F(s) per element (complex); exactly 1 at s = 0."""
        s = complex(s)
        if s == 0:
            return np.ones(self.n, dtype=complex)
        return np.asarray(self._F(s), dtype=complex)

    def one_minus_F(self, s) -> np.ndarray:
        """1 - F(s) per element, cancellation-free; exactly 0 at s = 0."""
        s = complex(s)
        if s == 0:
            return np.zeros(self.n, dtype=complex)
        return np.asarray(self._one_minus_F(s), dtype=complex)

    # -- declared moments ---------------------------------------------------
    def moments(self) -> np.ndarray:
        """(3, n) declared normalized moments (1, mean, E[tau^2]) [1, s, s^2]."""
        if self._mom is None:
            m1, m2 = self._moments()
            self._mom = np.vstack([np.ones(self.n), np.broadcast_to(m1, (self.n,)),
                                   np.broadcast_to(m2, (self.n,))]).astype(float)
        return self._mom

    @property
    def mean(self) -> np.ndarray:
        """-F'(0): the declared mean time per element [s]."""
        return self.moments()[1]

    def declared_moments(self) -> np.ndarray:
        """(3, n): the element weight M0 times moments() (needs a weight)."""
        if self.weight is None:
            raise ValueError(f'{self.form} kernel carries no element weight')
        return self.weight[None, :] * self.moments()

    def info(self) -> dict:
        out = {'form': self.form, 'n_elements': self.n,
               'n_invalid': int(np.count_nonzero(~self.valid))}
        for k, v in self.flags.items():
            out[f'n_{k}'] = int(np.count_nonzero(v))
        return out

    # -- subclass hooks -----------------------------------------------------
    def _F(self, s):
        raise NotImplementedError

    def _one_minus_F(self, s):
        raise NotImplementedError

    def _moments(self):
        raise NotImplementedError


def _positive_means(m0, m1, what):
    m0 = np.asarray(m0, dtype=float).ravel()
    m1 = np.asarray(m1, dtype=float).ravel()
    bad = ~((m0 > 0) & (m1 > 0) & np.isfinite(m0) & np.isfinite(m1))
    if bad.any():
        raise TFMDataError(f'{what}: {int(bad.sum())} elements without positive M0 and M1 '
                           '(no defined mean time)')
    return m0, m1, m1 / m0


class Exponential(ElementKernel):
    """``1/(1 + s T)``, ``T = M1/M0`` (diagnostic form)."""
    form = 'exponential'

    def __init__(self, m0, m1, m2=None):
        m0, m1, t = _positive_means(m0, m1, 'exponential kernel')
        super().__init__(m0.size, weight=m0)
        self.T = t

    def _F(self, s):
        return 1.0 / (1.0 + s * self.T)

    def _one_minus_F(self, s):
        st = s * self.T
        return st / (1.0 + st)

    def _moments(self):
        return self.T, 2.0 * self.T * self.T


class Instantaneous(ElementKernel):
    """``F = 1``: production at the birth instant (no flight time)."""
    form = 'instantaneous'

    def __init__(self, n, weight=None):
        super().__init__(n, weight)

    def _F(self, s):
        return np.ones(self.n, dtype=complex)

    def _one_minus_F(self, s):
        return np.zeros(self.n, dtype=complex)

    def _moments(self):
        return np.zeros(self.n), np.zeros(self.n)


def scv(m0, m1, m2):
    """c2 = M0 M2/M1^2 - 1, the squared coefficient of variation."""
    m0, m1, m2 = (np.asarray(x, dtype=float).ravel() for x in (m0, m1, m2))
    return m0 * m2 / (m1 * m1) - 1.0


def tau_threshold(kappa=None, n=None) -> np.ndarray:
    """tau = 64 eps (directly tallied moments) or 64 eps kappa
    (difference-derived moments; kappa per element, >= 1)."""
    if kappa is None:
        return np.full(int(n), TAU_FACTOR * EPS)
    k = np.maximum(np.asarray(kappa, dtype=float).ravel(), 1.0)
    return TAU_FACTOR * EPS * k


class TwoMoment(ElementKernel):
    """The ``two_moment`` (and, with ``gamma_only``, the ``gamma``) kernel.

    m0, m1, m2: the element's own moments (T = M1/M0 and the weight always
    come from them). shape: optional (M0, M1, M2) of the shape source
    (e.g. pooled replica moments): c2 is taken from it. kappa: per-element
    cancellation factor of difference-derived shape moments (None =
    directly tallied). Elements with ``c2 < -tau`` are refused
    (``valid = False``); the operator refuses to use them."""

    def __init__(self, m0, m1, m2, *, shape=None, kappa=None, gamma_only=False):
        m0, m1, t = _positive_means(m0, m1, 'two-moment kernel')
        super().__init__(m0.size, weight=m0)
        self.form = 'gamma' if gamma_only else 'two_moment'
        self.T = t
        if shape is None:
            c2 = scv(m0, m1, m2)
        else:
            sm0, sm1, sm2 = (np.asarray(x, dtype=float).ravel() for x in shape)
            if sm0.size != self.n:
                raise ValueError('shape moments do not match the elements')
            _positive_means(sm0, sm1, 'two-moment kernel shape moments')
            c2 = scv(sm0, sm1, sm2)
        if not np.all(np.isfinite(c2)):
            raise TFMDataError('two-moment kernel: non-finite c2 (M2 not finite)')
        self.c2 = c2
        self.tau = tau_threshold(kappa, self.n)
        branch = np.full(self.n, GAMMA, dtype=np.int8)
        if not gamma_only:
            branch[c2 >= 1.0] = H2
        branch[np.abs(c2) <= self.tau] = DELAY
        branch[c2 < -self.tau] = REFUSED
        self.branch = branch
        self.valid = branch != REFUSED
        self.flags = {'refused': branch == REFUSED, 'delay': branch == DELAY,
                      'gamma': branch == GAMMA, 'h2': branch == H2}
        self._h = np.flatnonzero(branch == H2)
        self._g = np.flatnonzero(branch == GAMMA)
        self._d = np.flatnonzero(branch == DELAY)
        # balanced-means H2: p1 = (1 + sqrt(r))/2, p2 = 1/((c2 + 1)(1 + sqrt(r))),
        # r = (c2 - 1)/(c2 + 1) (p2 written without the 1 - sqrt(r) cancellation)
        ch = c2[self._h]
        sr = np.sqrt((ch - 1.0) / (ch + 1.0))
        self.p1 = 0.5 * (1.0 + sr)
        self.p2 = 1.0 / ((ch + 1.0) * (1.0 + sr))
        th = t[self._h]
        self.T1 = th / (2.0 * self.p1)
        self.T2 = th / (2.0 * self.p2)
        cg = c2[self._g]
        self.kappa_g = 1.0 / cg                 # gamma shape
        self.theta = t[self._g] * cg            # gamma scale

    def _parts(self, s, which):
        out = np.empty(self.n, dtype=complex)
        if self._h.size:
            a1, a2 = s * self.T1, s * self.T2
            if which == 'F':
                out[self._h] = self.p1 / (1.0 + a1) + self.p2 / (1.0 + a2)
            else:
                out[self._h] = self.p1 * a1 / (1.0 + a1) + self.p2 * a2 / (1.0 + a2)
        if self._g.size:
            w = -log1p_c(s * self.theta) * self.kappa_g
            out[self._g] = np.exp(w) if which == 'F' else -np.expm1(w)
        if self._d.size:
            w = -s * self.T[self._d]
            out[self._d] = np.exp(w) if which == 'F' else -np.expm1(w)
        r = self.branch == REFUSED
        if r.any():
            out[r] = np.nan
        return out

    def _F(self, s):
        return self._parts(s, 'F')

    def _one_minus_F(self, s):
        return self._parts(s, '1-F')

    def _moments(self):
        m1 = np.full(self.n, np.nan)
        m2 = np.full(self.n, np.nan)
        h, g, d = self._h, self._g, self._d
        m1[h] = self.p1 * self.T1 + self.p2 * self.T2
        m2[h] = 2.0 * (self.p1 * self.T1 ** 2 + self.p2 * self.T2 ** 2)
        m1[g] = self.kappa_g * self.theta
        m2[g] = self.kappa_g * (self.kappa_g + 1.0) * self.theta ** 2
        m1[d] = self.T[d]
        m2[d] = self.T[d] ** 2
        return m1, m2

    def info(self) -> dict:
        out = super().info()
        out['branches'] = {name: int(np.count_nonzero(self.branch == code))
                           for code, name in BRANCHES.items()}
        out['c2_min'] = float(self.c2.min()) if self.n else None
        out['tau_max'] = float(self.tau.max()) if self.n else None
        return out


def two_moment(m0, m1, m2, *, shape=None, kappa=None) -> TwoMoment:
    """The ``two_moment`` kernel (H2 / gamma / pure delay / refused)."""
    return TwoMoment(m0, m1, m2, shape=shape, kappa=kappa)


def gamma(m0, m1, m2, *, shape=None, kappa=None) -> TwoMoment:
    """The ``gamma`` kernel everywhere c2 > tau (pure delay for |c2| <= tau,
    refused below -tau): the 'gamma everywhere' diagnostic form."""
    return TwoMoment(m0, m1, m2, shape=shape, kappa=kappa, gamma_only=True)


def exponential(m0, m1, m2=None) -> Exponential:
    return Exponential(m0, m1)


class Binned(ElementKernel):
    """Histogram kernels of a fixed-source time-binned tally.

    a: (n, n_bins) production per time bin per element (the fixed-source
    ``nu_fission_time`` of each element), edges: (n_bins + 1,) [s].
    mode 'binned' (raw uniform-in-bin), 'binned_moment' (M1 tilt) or
    'binned_shift' (time shift); the last two need the target mean
    ``m1/m0`` (the fixed-source run's own tallied moments). 'binned_moment'
    reaches that mean exactly unless the required tilt exceeds 1 in
    magnitude; such an element is clipped to tilt -1 or 1 and keeps the
    clipped kernel's own mean (``flags['clipped']``; ``info()``'s
    ``clipped_weight`` is the sum of their histogram totals, not a
    production share). The tallied M2 is not a target."""

    def __init__(self, a, edges, mode='binned', m0=None, m1=None):
        if mode not in BINNED_FORMS:
            raise ValueError(f'unknown binned mode {mode!r}')
        a = np.asarray(a, dtype=float)
        e = np.asarray(edges, dtype=float)
        if a.ndim != 2 or e.ndim != 1 or a.shape[1] != e.size - 1:
            raise ValueError('binned kernel: a must be (n, n_bins) with n_bins + 1 edges')
        if not (np.all(np.isfinite(e)) and e[0] >= 0 and np.all(np.diff(e) > 0)):
            raise ValueError('binned kernel: edges must be finite, increasing, from >= 0')
        tot = a.sum(axis=1)
        if np.any(a < 0) or not np.all(tot > 0):
            raise TFMDataError('binned kernel: every element needs a nonnegative histogram '
                               'with positive total')
        super().__init__(a.shape[0], weight=tot)
        self.form = mode
        self.lo, self.hi = e[:-1], e[1:]
        self.mid, self.dt = 0.5 * (self.lo + self.hi), self.hi - self.lo
        self.W = a / tot[:, None]
        self.hist_mean = self.W @ self.mid
        self.hist_m2 = self.W @ (self.mid ** 2 + self.dt ** 2 / 12.0)
        self.tilt = np.zeros(self.n)
        self.shift = np.zeros(self.n)
        if mode != 'binned':
            if m0 is None or m1 is None:
                raise ValueError(f'{mode} needs the target moments m0, m1')
            _, _, target = _positive_means(m0, m1, f'{mode} target')
            if target.size != self.n:
                raise ValueError(f'{mode}: target moments do not match the elements')
            self.target_mean = target
            if mode == 'binned_moment':
                half = self.W @ (self.dt / 6.0)           # mean shift per unit tilt
                a_req = (target - self.hist_mean) / half
                clipped = np.abs(a_req) > 1.0
                self.tilt_required = a_req
                self.tilt = np.clip(a_req, -1.0, 1.0)
                self.flags = {'clipped': clipped}
                self._half = half
            else:
                self.shift = target - self.hist_mean
        else:
            self.target_mean = None

    def _eval(self, s):
        e, om, o = bin_factors(s, self.lo, self.hi)
        return e, om, o

    def _F(self, s):
        e, om, o = self._eval(s)
        f = self.W @ e
        if self.form == 'binned_moment':
            f = f - self.tilt * (self.W @ o)
        elif self.form == 'binned_shift':
            f = f * np.exp(-s * self.shift)
        return f

    def _one_minus_F(self, s):
        e, om, o = self._eval(s)
        g = self.W @ om
        if self.form == 'binned_moment':
            g = g + self.tilt * (self.W @ o)
        elif self.form == 'binned_shift':
            g = g - (self.W @ e) * np.expm1(-s * self.shift)
        return g

    def _moments(self):
        if self.form == 'binned_moment':
            m1 = self.hist_mean + self.tilt * self._half
            m2 = self.hist_m2 + self.tilt * (self.W @ (self.mid * self.dt / 3.0))
        elif self.form == 'binned_shift':
            d = self.shift
            m1 = self.hist_mean + d
            m2 = self.hist_m2 + 2.0 * d * self.hist_mean + d * d
        else:
            m1, m2 = self.hist_mean, self.hist_m2
        return m1, m2

    def info(self) -> dict:
        out = super().info()
        if self.form == 'binned_moment':
            out['tilt_min'] = float(self.tilt.min()) if self.n else None
            out['tilt_max'] = float(self.tilt.max()) if self.n else None
            out['clipped_weight'] = float(self.weight[self.flags['clipped']].sum())
        if self.form == 'binned_shift':
            out['shift_abs_max_s'] = float(np.abs(self.shift).max()) if self.n else None
        return out


def binned(a, edges) -> Binned:
    return Binned(a, edges, 'binned')


def binned_moment(a, edges, m0, m1) -> Binned:
    return Binned(a, edges, 'binned_moment', m0, m1)


def binned_shift(a, edges, m0, m1) -> Binned:
    return Binned(a, edges, 'binned_shift', m0, m1)


class ExactField:
    """A matrix-valued exact kernel over the mesh (manufactured cases).

    fn(s) -> F[d, b](s) as an (n, n) (dest, born) array; one_minus(s):
    optional cancellation-free ``1 - F`` (otherwise ``1 - fn(s)``, which
    loses relative accuracy near DC); mean, second: optional (n, n)
    declared moments [s, s^2]. Without ``mean`` the declared mean is taken
    by a complex step, ``-Im F(i h)/h`` with ``h = step`` (exact to
    O(h^2) for an analytic fn written in complex arithmetic)."""

    def __init__(self, fn, *, one_minus=None, mean=None, second=None, step=1e-20):
        self.fn, self.one_minus = fn, one_minus
        self.mean = None if mean is None else np.asarray(mean, dtype=float)
        self.second = None if second is None else np.asarray(second, dtype=float)
        self.step = float(step)

    def restrict(self, d, b) -> 'Exact':
        """The kernel on the elements (d[k], b[k])."""
        idx = (np.asarray(d), np.asarray(b))
        return Exact(self.fn, idx, one_minus=self.one_minus,
                     mean=None if self.mean is None else self.mean[idx],
                     second=None if self.second is None else self.second[idx], step=self.step)


class Exact(ElementKernel):
    """An exact kernel on selected mesh elements (see :class:`ExactField`):
    fn(s)[index] are the elements' F(s)."""
    form = 'exact'

    def __init__(self, fn, index, *, one_minus=None, mean=None, second=None, step=1e-20,
                 weight=None):
        self.index = index
        n = int(np.broadcast(*index).size) if isinstance(index, tuple) else \
            int(np.asarray(fn(1j), dtype=complex)[index].size)
        super().__init__(n, weight)
        self.fn, self.one_minus = fn, one_minus
        if mean is None:
            mean = -np.asarray(fn(1j * step), dtype=complex)[index].imag / step
        self._m1 = np.asarray(mean, dtype=float).ravel()
        self._m2 = None if second is None else np.asarray(second, dtype=float).ravel()

    def _F(self, s):
        return np.asarray(self.fn(s), dtype=complex)[self.index].ravel()

    def _one_minus_F(self, s):
        if self.one_minus is not None:
            return np.asarray(self.one_minus(s), dtype=complex)[self.index].ravel()
        return 1.0 - self._F(s)

    def _moments(self):
        m2 = np.full(self.n, np.nan) if self._m2 is None else self._m2
        return self._m1, m2


class Composite(ElementKernel):
    """Disjoint parts: ``parts = [(kernel, positions), ...]`` covering every
    element once. ``form_of`` gives the form name per element."""
    form = 'composite'

    def __init__(self, n, parts):
        super().__init__(n)
        seen = np.zeros(self.n, dtype=int)
        weight = np.full(self.n, np.nan)
        self.parts = []
        for k, pos in parts:
            pos = np.asarray(pos, dtype=int).ravel()
            if k.n != pos.size:
                raise ValueError('composite part size mismatch')
            seen[pos] += 1
            self.parts.append((k, pos))
            if k.weight is not None:
                weight[pos] = k.weight
            self.valid[pos] = k.valid
        if np.any(seen != 1):
            raise ValueError('composite parts must cover every element exactly once')
        self.weight = weight
        self.form_of = np.empty(self.n, dtype=object)
        for k, pos in self.parts:
            self.form_of[pos] = k.form
        names = sorted({k.form for k, _ in self.parts})
        self.form = names[0] if len(names) == 1 else '+'.join(names)
        flags = {}
        for k, pos in self.parts:
            for name, arr in k.flags.items():
                flags.setdefault(name, np.zeros(self.n, dtype=bool))[pos] = arr
        self.flags = flags

    def _gather(self, s, attr):
        out = np.empty(self.n, dtype=complex)
        for k, pos in self.parts:
            out[pos] = getattr(k, attr)(s)
        return out

    def _F(self, s):
        return self._gather(s, 'F')

    def _one_minus_F(self, s):
        return self._gather(s, 'one_minus_F')

    def _moments(self):
        m1 = np.empty(self.n)
        m2 = np.empty(self.n)
        for k, pos in self.parts:
            mom = k.moments()
            m1[pos], m2[pos] = mom[1], mom[2]
        return m1, m2

    def info(self) -> dict:
        out = super().info()
        out['parts'] = [dict(k.info(), n_positions=int(pos.size)) for k, pos in self.parts]
        return out
