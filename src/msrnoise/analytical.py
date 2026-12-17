from __future__ import annotations
import numpy as np
from .operators import check_precursors, _one_group_betas


def g_uniform_1g(omega: np.ndarray, phi0: float, v: float, nu_sigma_f: float,
                 precursors: list[dict]) -> np.ndarray:
    """Critical, uniform, stagnant absorption derivative; rejects singular DC."""
    omega = np.asarray(omega, dtype=float)
    if np.any(~np.isfinite(omega)) or np.any(omega == 0):
        raise ValueError('critical transfer requires finite, nonzero omega')
    if (not np.isfinite(phi0) or not np.isfinite(v) or v <= 0
            or not np.isfinite(nu_sigma_f) or nu_sigma_f <= 0):
        raise ValueError('finite phi0 and positive v, nu_sigma_f required')
    check_precursors(precursors)
    betas = _one_group_betas(precursors)
    s = 1j*omega
    effective_time = 1/v+nu_sigma_f*sum(b/(p['lambda']+s) for b, p in zip(betas, precursors))
    return -phi0/(s*effective_time)


def g_zero_precursor(omega: np.ndarray, phi0: float, v: float) -> np.ndarray:
    return g_uniform_1g(omega, phi0, v, 1., [])


# ---------------------------------------------------------------------------
# One-speed reflecting-slab cosine series (TFM-C P6, the V7/V8 references)
# ---------------------------------------------------------------------------
#
# A homogeneous slab 0 <= x <= L with reflecting faces (and infinite, or
# reflecting, in y and z) is the periodic medium of period 2L built from its
# mirror images, so a plane-wave expansion is exact. A neutron born at x0
# isotropically at t = 0 is the Laplace-domain source delta(x - x0)
# (one neutron), whose images expand as
#     (1/L) [1 + 2 sum_{n>=1} cos(B_n x) cos(B_n x0)],   B_n = n pi / L.
# The scalar-flux response of the plane wave cos(B x) (Laplace variable s,
# harmonic convention exp(+i omega t), s = i omega) is
#     transport: G(B, s) = Lambda / (1 - Sigma_s Lambda),
#                Lambda = arctan(B/Sigma)/B,  Sigma = Sigma_t + s/v,
#                Sigma_s = Sigma_t - Sigma_a   (isotropic scattering)
#     diffusion: G(B, s) = 1 / (D B^2 + Sigma_a + s/v),  D = 1/(3 Sigma_t)
# (one-speed, isotropic source and scattering; the plane-wave kernel
# (1/2) int dmu / (Sigma + i B mu) = arctan(B/Sigma)/B is exact for
# Re Sigma > 0). At B = 0 both give the infinite medium 1/(Sigma_a + s/v).
# The transport form is evaluated cancellation-free as
#     G = a / (Sigma_a + s/v + Sigma_s (1 - a)),  a = arctan(z)/z, z = B/Sigma,
# with 1 - a from its Taylor series for |z| < 0.5. slab_mode_green then forms
# a = 1 - (1 - a), which has an absolute error of about eps, so a relative
# error of about eps z/(pi/2) at large z (a ~ pi/(2 z)); slab_series_tail_bound
# therefore takes its constant from _transport_green_direct, which computes
# a = arctan(z)/z directly for |z| >= 0.5.
#
# Bin-integrated quantities use C_n(j) = int_{bin j} cos(B_n x) dx
# (C_0(j) = h_j). Per neutron born uniformly in bin b, the production
# (nu Sigma_f times the flux, all times) in bin d is
#     P[d, b](s) = (nu Sigma_f / (L h_b)) [h_d h_b G_0 + 2 sum_n G_n C_n(d) C_n(b)]
# (the TFM element transfer: M_n[d, b] = (-1)^n d^n P/ds^n at s = 0 per birth
# in b; the exported joint matrices are s_b P[d, b] with the flat birth
# fraction s_b = h_b / L), so h_b P[d, b] = h_d P[b, d] (reciprocity). The
# n-th term decays like 1/B_n^3 (G_n ~ pi/(2 B_n) for transport), so the
# omitted tail after N terms is O(1/N^2): slab_series_tail_bound gives a
# bound to compare with the Monte Carlo standard error (the card asks for a
# tail <= 1e-3 x se, with N recorded); for diffusion, G_n ~ 1/(D B_n^2), the
# terms fall like 1/B_n^4 and the tail is O(1/N^3). Those orders hold for the
# production detectors of the continuous response below too, but not for its
# births of a regional weight, which converge only like 1/N in both models
# (see there).
#
# The continuous TFM response of a reflecting slab (no mesh) follows from
# the same modes: births z(x) solve z = (N(s)/k) P z + q with the prompt and
# delayed emission factor N(s) = 1 - sum_f beta_f s/(lambda_f + s) and the
# Perron root k = nu Sigma_f / Sigma_a (the flat fundamental; N(0) = 1), so
#     z_n = q_n / (1 - N(s) nu Sigma_f G_n(s) / k)
# for the cosine coefficients q_n = int q(x) cos(B_n x) dx. The modes follow
# msrnoise.tfm (TFM-C P2a/P2b) for a perturbation weight w(x), piecewise
# constant on the bins and per unit steady total birth rate (flat steady
# births 1/L):
#     'production_scaling' (the nu mode, all types): q = N(s) w / L, plus the
#         direct term w/L (the extra neutrons produced at the fission instant)
#         on the production detector;
#     'source' (an external prompt-born birth source of density w/L): q = w/L.
# Detectors per bin: births int_d z dx, and production
# int_d (nu Sigma_f / k) (G * z) dx plus the direct term. The births series
# carries the cosine series of the weight's indicator (z_n ~ q_n ~ 1/B_n,
# times C_n(d) ~ 1/B_n: terms ~ 1/B_n^2), so for a regional weight its bin
# integrals converge only like 1/N (both models); the production terms carry
# one more factor G_n, ~ 1/B_n for transport (~ 1/B_n^3: a 1/N^2 tail) and
# ~ 1/(D B_n^2) for diffusion (a 1/N^3 tail). msrnoise.tfm.manufactured
# (SlabSeriesTFM.continuous_response) therefore forms births = N(s) x
# production + q per bin (q the external source births, exact on the bins;
# none for the nu mode), the identity of the continuous equations.

SLAB_SERIES_TERMS = 2 ** 17       # default N (bin-integrated tail ~ 1/N^2)
_SMALL_Z = 0.5


def _one_minus_atan_ratio(z: np.ndarray) -> np.ndarray:
    """1 - arctan(z)/z, cancellation-free (Taylor series for |z| < 0.5)."""
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    small = np.abs(z) < _SMALL_Z
    z2 = z[small] ** 2
    # 1 - arctan(z)/z = z^2/3 - z^4/5 + z^6/7 - ... (|z| < 0.5: 40 terms reach eps)
    acc = np.zeros_like(z2)
    for k in range(40, 0, -1):                 # Horner in z^2
        acc = z2 * ((-1) ** (k + 1) / (2 * k + 1) + acc)
    out[small] = acc
    zb = z[~small]
    out[~small] = 1.0 - np.arctan(zb) / zb
    return out


def _check_one_speed(sigma_t, sigma_a, v, nu_sigma_f=None, D=None):
    vals = {'sigma_t': sigma_t, 'sigma_a': sigma_a, 'v': v}
    if nu_sigma_f is not None:
        vals['nu_sigma_f'] = nu_sigma_f
    if D is not None:
        vals['D'] = D
    for k, x in vals.items():
        if not (np.isscalar(x) and np.isfinite(x)):
            raise ValueError(f'{k} must be a finite scalar')
    if not (sigma_t > 0 and v > 0 and sigma_a > 0 and sigma_a <= sigma_t):
        raise ValueError('0 < sigma_a <= sigma_t and v > 0 required (one-speed slab series)')
    if nu_sigma_f is not None and nu_sigma_f < 0:
        raise ValueError('nu_sigma_f must be nonnegative')
    if D is not None and D <= 0:
        raise ValueError('D must be positive')


def slab_mode_green(B, s, *, sigma_t: float, sigma_a: float, v: float,
                    model: str = 'transport', D: float | None = None,
                    derivative: int = 0) -> np.ndarray:
    """Scalar-flux response G(B, s) of the plane wave cos(B x) per unit
    isotropic source (one-speed, isotropic scattering; see the section
    comment), or its s-derivative of order 1 or 2. model: 'transport'
    (exact plane-wave kernel arctan(B/Sigma)/B) or 'diffusion'
    (1/(D B^2 + Sigma_a + s/v), D = 1/(3 Sigma_t) unless given). B >= 0
    (array), s scalar or array broadcastable with B, Re s > -v Sigma_a."""
    _check_one_speed(sigma_t, sigma_a, v, D=D)
    if derivative not in (0, 1, 2):
        raise ValueError('derivative must be 0, 1 or 2')
    B = np.asarray(B, dtype=float)
    if np.any(~np.isfinite(B)) or np.any(B < 0):
        raise ValueError('B must be finite and nonnegative')
    s = np.asarray(s, dtype=complex)
    if np.any(~np.isfinite(s)):
        raise ValueError('s must be finite')
    sa_eff = sigma_a + s / v
    if model == 'diffusion':
        d = 1.0 / (3.0 * sigma_t) if D is None else float(D)
        g = 1.0 / (d * B ** 2 + sa_eff)
        if derivative == 0:
            return g
        if derivative == 1:
            return -g ** 2 / v
        return 2.0 * g ** 3 / v ** 2
    if model != 'transport':
        raise ValueError("model must be 'transport' or 'diffusion'")
    if D is not None:
        raise ValueError('D applies to the diffusion model only')
    sig = sigma_t + s / v
    sigma_s = sigma_t - sigma_a
    z = B / sig
    oma = _one_minus_atan_ratio(z)              # 1 - arctan(z)/z
    a = 1.0 - oma
    den = sa_eff + sigma_s * oma                # = Sigma (1 - Sigma_s Lambda)
    g = a / den
    if derivative == 0:
        return g
    # Lambda = a/Sigma; dLambda/dSigma = -1/(Sigma^2 + B^2);
    # d2Lambda/dSigma2 = 2 Sigma/(Sigma^2 + B^2)^2; G = Lambda/(1 - c Lambda)
    omc = den / sig                             # 1 - Sigma_s Lambda
    q = sig ** 2 + B ** 2
    l1 = -1.0 / q
    if derivative == 1:
        return l1 / omc ** 2 / v
    l2 = 2.0 * sig / q ** 2
    return (l2 / omc ** 2 + 2.0 * sigma_s * l1 ** 2 / omc ** 3) / v ** 2


def _check_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=float)
    if e.ndim != 1 or e.size < 2 or e[0] != 0.0 or np.any(~np.isfinite(e)) \
            or np.any(np.diff(e) <= 0):
        raise ValueError('edges must be finite, strictly increasing and start at 0 '
                         '(the slab is [0, edges[-1]])')
    return e


def _check_terms(n_terms) -> int:
    if not (isinstance(n_terms, (int, np.integer)) and not isinstance(n_terms, bool)
            and n_terms >= 1):
        raise ValueError('n_terms must be a positive integer')
    return int(n_terms)


def slab_bin_cosines(edges, n_terms: int = SLAB_SERIES_TERMS) -> tuple[np.ndarray, np.ndarray]:
    """(B, C): bucklings B_n = n pi / L (n = 0..n_terms) and the bin integrals
    C[n, j] = int_{edges[j]}^{edges[j+1]} cos(B_n x) dx (C[0, j] = h_j)."""
    e = _check_edges(edges)
    n = _check_terms(n_terms)
    L = e[-1]
    B = np.arange(n + 1, dtype=float) * (np.pi / L)
    C = np.empty((n + 1, e.size - 1))
    C[0] = np.diff(e)
    sn = np.sin(np.outer(B[1:], e))             # (n, n_edges)
    C[1:] = np.diff(sn, axis=1) / B[1:, None]
    return B, C


def slab_element_transfer(s, edges, *, sigma_t: float, sigma_a: float, nu_sigma_f: float,
                          v: float, model: str = 'transport', D: float | None = None,
                          n_terms: int = SLAB_SERIES_TERMS, derivative: int = 0,
                          _cos=None) -> np.ndarray:
    """Element production transfer P[d, b](s) (dest, born) of a reflecting
    slab with bins ``edges``: production in bin d per neutron born uniformly
    and isotropically in bin b at t = 0 (or its s-derivative of order 1 or
    2). s: a scalar (complex allowed). The truncated series of n_terms modes
    (see slab_series_tail_bound for the omitted tail)."""
    _check_one_speed(sigma_t, sigma_a, v, nu_sigma_f, D)
    e = _check_edges(edges)
    B, C = slab_bin_cosines(e, n_terms) if _cos is None else _cos
    if np.ndim(s) != 0:
        raise ValueError('s must be a scalar')
    g = slab_mode_green(B, s, sigma_t=sigma_t, sigma_a=sigma_a, v=v, model=model, D=D,
                        derivative=derivative)
    h = np.diff(e)
    L = e[-1]
    body = (C[1:].T * g[1:]) @ C[1:]            # sum_n G_n C_n(d) C_n(b)
    sym = np.outer(h, h) * g[0] + 2.0 * body    # symmetric in (d, b)
    return (nu_sigma_f / L) * sym / h[None, :]


def slab_element_moments(edges, *, sigma_t: float, sigma_a: float, nu_sigma_f: float,
                         v: float, model: str = 'transport', D: float | None = None,
                         n_terms: int = SLAB_SERIES_TERMS) -> np.ndarray:
    """Element production moments M[n, d, b] (n = 0, 1, 2; LifetimeMoment
    convention: M_n = E[production x tau^n] = (-1)^n d^n P/ds^n at s = 0) per
    neutron born uniformly in bin b. Real (moment, dest, born)."""
    cos = slab_bin_cosines(edges, n_terms)
    kw = dict(sigma_t=sigma_t, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f, v=v, model=model, D=D,
              n_terms=n_terms, _cos=cos)
    return np.array([((-1) ** k * slab_element_transfer(0.0, edges, derivative=k, **kw)).real
                     for k in range(3)])


def _transport_green_direct(B: np.ndarray, s, *, sigma_t: float, sigma_a: float,
                            v: float) -> np.ndarray:
    """Transport G(B, s) of slab_mode_green (derivative 0, the same algebra)
    with a = arctan(z)/z computed directly for |z| >= 0.5 and 1 - a formed
    from it; for |z| < 0.5, 1 - a from its Taylor series and a = 1 - (1 - a),
    as there. Its |G| B agrees with a 50-digit reference to 2.7e-15 relative
    on the TASK-20261011-01 H1b sets, where slab_mode_green's a = 1 - (1 - a)
    is good only to about eps z/(pi/2) relative. For slab_series_tail_bound
    only: inputs as validated there."""
    s = np.asarray(s, dtype=complex)
    sa_eff = sigma_a + s / v
    sig = sigma_t + s / v
    sigma_s = sigma_t - sigma_a
    z = np.asarray(B / sig, dtype=complex)
    small = np.abs(z) < _SMALL_Z
    a = np.empty_like(z)
    oma = np.empty_like(z)
    oma[small] = _one_minus_atan_ratio(z[small])
    a[small] = 1.0 - oma[small]
    zb = z[~small]
    a[~small] = np.arctan(zb) / zb
    oma[~small] = 1.0 - a[~small]
    return a / (sa_eff + sigma_s * oma)


def slab_series_tail_bound(s, edges, *, sigma_t: float, sigma_a: float, nu_sigma_f: float,
                           v: float, model: str = 'transport', D: float | None = None,
                           n_terms: int = SLAB_SERIES_TERMS) -> np.ndarray:
    """Upper bound of |omitted tail| of slab_element_transfer after n_terms
    modes, per element (dest, born):
        (nu Sigma_f / (L h_b)) 2 sum_{n>N} |G_n| (2/B_n)^2
        <= (nu Sigma_f / (L h_b)) 8 g (L/pi)^3 / (2 N^2),
    with |C_n(j)| <= 2/B_n and g >= sup_{n>N} |G_n| B_n, taken over a
    geometric grid of n from N + 1 to 2^60.75 (N + 1) in quarter octaves.

    Transport: g = 1.01 x the larger of the grid maximum of the accurately
    computed |G_n| B_n (_transport_green_direct) and its limit pi/2 (B_n ->
    infinity, Re Sigma > 0). slab_mode_green's values are not used: its
    a = 1 - (1 - a) has an absolute error of about eps (relative about
    eps z/(pi/2), z = B/Sigma). On the TASK-20261011-01 H1b sets its
    |G_n| B_n is first off by more than 1e-3 at z of 3e13 to 1.5e14 (by
    set), and near the grid's top (z up to about 1e24) it is garbage or 0,
    which made the bound up to 1.98x loose (REV-ab2cb97-01; still an upper
    bound).

    Diffusion: g = 1.01 x the grid maximum of slab_mode_green's |G_n| B_n
    (no cancellation; it falls like 1/B_n, limit 0).

    The 1.01 covers the grid's gaps (on the TASK-20261011-01 H1b sets the
    grid misses an interior maximum by at most 0.8 %). The CI check
    (tests/test_tfm_c_p6.py) compares the bound with the difference to the
    2^17-term series for N = 2^9..2^11 (the P6a self-check used a 16x
    longer series)."""
    _check_one_speed(sigma_t, sigma_a, v, nu_sigma_f, D)
    e = _check_edges(edges)
    n = _check_terms(n_terms)
    L = e[-1]
    grid = np.unique(np.round((n + 1) * 2.0 ** np.arange(0, 61, 0.25)))
    B = grid * np.pi / L
    # slab_mode_green also validates s, model and D (the refusals of the bound)
    gb = np.abs(slab_mode_green(B, s, sigma_t=sigma_t, sigma_a=sigma_a, v=v,
                                model=model, D=D)) * B
    if model == 'transport':
        gb_direct = np.abs(_transport_green_direct(B, s, sigma_t=sigma_t, sigma_a=sigma_a,
                                                   v=v)) * B
        g = max(float(np.max(gb_direct)), np.pi / 2) * 1.01
    else:
        g = float(np.max(gb)) * 1.01
    h = np.diff(e)
    tail = 8.0 * g * (L / np.pi) ** 3 / (2.0 * n ** 2)
    return np.broadcast_to((nu_sigma_f / L) * tail / h[None, :], (h.size, h.size)).copy()


def emission_factor(s, precursors: list[dict]) -> np.ndarray:
    """N(s) = 1 - sum_f beta_f s/(lambda_f + s): births per neutron produced
    (prompt plus delayed emission through the precursors)."""
    check_precursors(precursors)
    s = np.asarray(s, dtype=complex)
    return 1.0 - sum(p['beta'] * s / (p['lambda'] + s) for p in precursors)


SLAB_MODES = ('production_scaling', 'source')


def slab_series_response(omega, edges, weights, *, sigma_t: float, sigma_a: float,
                         nu_sigma_f: float, v: float, precursors: list[dict],
                         model: str = 'transport', D: float | None = None,
                         mode: str = 'production_scaling',
                         n_terms: int = SLAB_SERIES_TERMS) -> dict:
    """Continuous (mesh-free) TFM response of a critical reflecting slab to a
    perturbation weight piecewise constant on ``edges`` (one real or complex
    value per bin), per unit steady total birth rate (see the section
    comment). Returns {'births', 'production'}: (omega, bin) complex arrays
    of the bin integrals, plus 'k' (the Perron root nu Sigma_f/Sigma_a used to
    normalize), 'n_terms', 'model', 'mode'. omega > 0 [rad/s].

    Convergence in N = n_terms: 'production' converges at least like 1/N^2
    (transport: its terms fall like 1/B_n^3; diffusion: like 1/B_n^4, a
    1/N^3 tail), the tail order of the element transfer that
    slab_series_tail_bound bounds, but the 'births' of a regional weight
    (one not uniform over the slab) converge only like 1/N, in both models:
    their terms carry the cosine series of the region's indicator itself
    (q_n ~ 1/B_n, times C_n(d) ~ 1/B_n). The TFM consumer
    (msrnoise.tfm.manufactured.SlabSeriesTFM.continuous_response) therefore
    forms the births from the production, births = N(s) x production + q per
    bin (q the source mode's external births, exact on the bins; zero for
    the production_scaling mode, whose direct term is in the production),
    the identity of the continuous equations."""
    _check_one_speed(sigma_t, sigma_a, v, nu_sigma_f, D)
    if not nu_sigma_f > 0:
        raise ValueError('nu_sigma_f must be positive (critical normalization)')
    if mode not in SLAB_MODES:
        raise ValueError(f'mode must be one of {SLAB_MODES}')
    om = np.atleast_1d(np.asarray(omega, dtype=float))
    if om.ndim != 1 or np.any(~np.isfinite(om)) or np.any(om <= 0):
        raise ValueError('omega must be finite and positive')
    e = _check_edges(edges)
    w = np.asarray(weights, dtype=complex)
    if w.shape != (e.size - 1,) or np.any(~np.isfinite(w)):
        raise ValueError('weights must be one finite value per bin')
    B, C = slab_bin_cosines(e, n_terms)
    L = e[-1]
    h = np.diff(e)
    k = nu_sigma_f / sigma_a
    Wn = C @ w                                   # int w(x) cos(B_n x) dx
    births = np.empty((om.size, h.size), dtype=complex)
    prod = np.empty_like(births)
    for i, o in enumerate(om):
        s = 1j * o
        nf = emission_factor(s, precursors)
        g = slab_mode_green(B, s, sigma_t=sigma_t, sigma_a=sigma_a, v=v, model=model, D=D)
        qn = (nf if mode == 'production_scaling' else 1.0) * Wn / L
        zn = qn / (1.0 - nf * nu_sigma_f * g / k)
        pn = (nu_sigma_f / k) * g * zn
        coef = np.full(B.size, 2.0 / L)
        coef[0] = 1.0 / L
        births[i] = (coef * zn) @ C
        prod[i] = (coef * pn) @ C
        if mode == 'production_scaling':
            prod[i] += w * h / L
    return {'births': births, 'production': prod, 'k': k, 'n_terms': int(n_terms),
            'model': model, 'mode': mode, 'omega': om}
