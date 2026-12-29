"""Small spectral kernel utility; no stochastic time-series claim implied."""
from __future__ import annotations
import numpy as np

_DBL_MAX = float(np.finfo(float).max)
_BOUND_SCALE = 2.0**-1021       # exact; a part up to DBL_MAX scales below 8


def _holds_bool(value) -> bool:
    """True when ``value`` is a bool or np.bool_, an array of dtype bool, or
    an object array or a (nested) sequence holding any of these. A cast to
    float reads True as 1.0 and False as 0.0, and numpy gives a list mixing
    bools and numbers a numeric dtype, so the test looks at the elements.
    Only the test: nothing is converted, and an input that is no array is
    left to the caller's own cast and message."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if not isinstance(value, np.ndarray):
        try:
            value = np.asarray(value, dtype=object)     # keeps each element's type
        except (TypeError, ValueError):
            return False
    if value.dtype != object:
        return value.dtype == bool
    return any(isinstance(v, (bool, np.bool_))
               or (isinstance(v, np.ndarray) and v is not value and _holds_bool(v))
               for v in value.flat)


def _check_bounded(s: np.ndarray, name: str) -> None:
    """Refuse (ValueError) at the smallest frequency of a finite (F, m, m)
    stack that holds an entry over b_m = DBL_MAX/(4m), m = s.shape[1], the
    bound synthesis applies to its own inputs:

        '<name> must be bounded (frequency index k: an entry whose modulus
         exceeds b_m = DBL_MAX/(4m) = <b_m> with m = <m>)'

    An entry s is over the bound when

        r > beta,  r = sqrt(x*x + y*y),  x = Re s 2^-1021,  y = Im s 2^-1021,
        beta = b_m 2^-1021,

    each multiply, the add and the square root one numpy float64 operation
    on whole bins (no np.abs, no np.hypot, no fused multiply-add), which
    every scalar and SIMD loop computes alike element by element. The
    scalings are exact (a power of two; a part below 2^-1 in modulus
    rounds to a subnormal, which cannot reach the decision), beta is exact
    and x*x + y*y < 128
    cannot overflow, so the decision is bitwise the same for every layout
    (C, Fortran, negative strides, non-contiguous views), every dispatch
    level, kernel and thread count, and equals the same steps in Python
    floats with math.sqrt. Where |s| >= b_m/2 the rounding of r is within a
    relative 2^-52 (1 + 2^-52), so an entry is refused whenever
    |s| > b_m (1 + 2^-51) and accepted whenever |s| < b_m (1 - 2^-51); in
    between the rounding of r decides, and an entry exactly b_m on an axis
    (r = beta) is accepted. With every entry within the bound the spectral
    norm is at most m b_m <= DBL_MAX/4, so abs, the Hermitian tolerance and
    the eigenvalues below cannot overflow (the rule of
    synthesis._finite_band). s is read only,
    never written; it must already have passed a finiteness test (a NaN part
    decides nothing here)."""
    m = s.shape[1]
    bound = _DBL_MAX/(4*m)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        x = np.multiply(s.real, _BOUND_SCALE)
        np.multiply(x, x, out=x)
        y = np.multiply(s.imag, _BOUND_SCALE)
        np.multiply(y, y, out=y)
        np.add(x, y, out=x)
        np.sqrt(x, out=x)
        over = np.greater(x, bound*_BOUND_SCALE).any(axis=(-2, -1))
    bad = np.flatnonzero(over)
    if bad.size:
        k = int(bad[0])
        raise ValueError(f'{name} must be bounded (frequency index {k}: an entry whose modulus '
                         f'exceeds b_m = DBL_MAX/(4m) = {bound!r} with m = {m})')


def propagate_csd(kernel, source_csd, noise_csd=None):
    """S_y = K S_q K^H + S_e using S_ij=E[Y_i conj(Y_j)].

    Inputs: K[f,detector,source], S_q[f,source,source], optional
    S_e[f,detector,detector]. All densities use the SAME frequency unit and
    one-/two-sided convention. SciPy csd(x,y) uses the conjugate convention.
    S_q and S_e are refused when an entry of a frequency exceeds
    b_m = DBL_MAX/(4m), m their own matrix size (the modes, the detectors),
    before the Hermitian and PSD tests; the kernel is not bounded.
    """
    k = np.asarray(kernel, dtype=complex)
    q = np.asarray(source_csd, dtype=complex)
    if k.ndim != 3 or q.shape != (k.shape[0], k.shape[2], k.shape[2]):
        raise ValueError('kernel/CSD shape mismatch')
    if not all(k.shape) or not np.all(np.isfinite(k)):
        raise ValueError('kernel must be finite and nonempty')

    def check(s, shape):
        if s.shape != shape or not np.all(np.isfinite(s)):
            raise ValueError('CSD must be finite with matching shape')
        _check_bounded(s, 'CSD')
        scales = np.max(abs(s), axis=(-2,-1))
        for a, scale in zip(s, scales):
            tolerance = 1e-12*max(float(scale), np.finfo(float).tiny)
            if not np.allclose(a, a.conj().T, rtol=1e-12, atol=tolerance):
                raise ValueError('CSD must be Hermitian')
            if np.linalg.eigvalsh(a).min() < -tolerance:
                raise ValueError('CSD must be positive semidefinite')
    check(q, (k.shape[0], k.shape[2], k.shape[2]))
    result = k@q@k.conj().transpose(0,2,1)
    if noise_csd is not None:
        e = np.asarray(noise_csd, dtype=complex)
        check(e, result.shape)
        result += e
    return result


# ---------------------------------------------------------------------------
# Noise-output spectral layer. Plain arrays only:
# any kernel K[omega, detector, mode] fits (msrnoise.noise_sim, a fission-matrix
# kernel, an identity kernel); this module imports no solver.
#
# Stored convention: every density is ONE-SIDED
# PER HZ, variance = integral_0^inf S(f) df, S_ij = E[Y_i conj(Y_j)]; the
# frequency axis is carried twice, f_hz and omega_rad_s = 2 pi f_hz, and the
# kernel is evaluated at omega_rad_s (harmonic convention exp(+i omega t)).
# A density given per rad/s or two-sided is converted on input
# (to_one_sided_per_hz) and says so in its arguments.
# ---------------------------------------------------------------------------

TWO_PI = 2.0*np.pi
DENSITY_PER = ('Hz', 'rad/s')
DENSITY_SIDES = ('one', 'two')
BAND_RULES = ('trapezoid_log_f', 'trapezoid_f')
BELOW_BAND = ('refuse', 'flag')
CSD_RTOL = 1e-12        # the propagate_csd Hermitian/PSD tolerance


def conventions() -> dict:
    """The stored spectral conventions, as fields and in words."""
    return dict(
        density='one-sided power spectral density per Hz',
        sides='one', per='Hz',
        variance='variance = integral_0^inf S(f) df (one-sided, per Hz)',
        cross_spectrum='S_ij = E[Y_i conj(Y_j)]',
        harmonic='exp(+i omega t)',
        frequency_axes=dict(f_hz='Hz', omega_rad_s='rad/s',
                            relation='omega_rad_s = 2 pi f_hz; the kernel is '
                                     'evaluated at omega_rad_s'),
        kernel_orientation='[f, detector, mode]',
        propagation='S_y = K S_q K^H + S_e',
        coherence='gamma^2_ij = |S_ij|^2 / (S_ii S_jj)',
        phase='arg S_ij in rad, [-pi, pi] (np.angle: a value on the negative '
              'real axis can come back as +pi or -pi); arg S_12 = omega (t2 - t1) for '
              'detector 2 a pure delay t2 - t1 behind detector 1')


def _refuse_bool(values, name: str) -> None:
    """ValueError when a level or density holds a bool, also inside a list or
    an object array (a cast would read it as 0 or 1)."""
    if _holds_bool(values):
        raise ValueError(f'{name} must hold numbers, not bool values')


def _positive_axis(values, name: str) -> np.ndarray:
    """A nonempty 1-D real array of finite values > 0 (a copy); bools are
    refused, also inside a list or an object array."""
    if _holds_bool(values):
        raise ValueError(f'{name} must hold real numbers, not bool values')
    a = np.asarray(values)
    if np.iscomplexobj(a) or a.ndim != 1 or a.size < 1:
        raise ValueError(f'{name} must be a nonempty 1-D real array')
    a = np.array(a, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f'{name} must be finite and > 0: omega <= 0 (and '
                         'f <= 0) is rejected (one-sided spectra; the '
                         'critical kernel has a 1/omega pole at DC)')
    return a


def frequency_axes(omega_rad_s) -> tuple[np.ndarray, np.ndarray]:
    """(f_hz, omega_rad_s) from the kernel's omega grid, f = omega/(2 pi)."""
    omega = _positive_axis(omega_rad_s, 'omega_rad_s')
    return omega/TWO_PI, omega


def omega_from_hz(f_hz) -> np.ndarray:
    """omega_rad_s = 2 pi f_hz (to evaluate a kernel on an Hz grid)."""
    return TWO_PI*_positive_axis(f_hz, 'f_hz')


def to_one_sided_per_hz(values, per: str = 'Hz', sides: str = 'one') -> np.ndarray:
    """Convert a density (array, CSD matrices included) to the stored
    one-sided per-Hz convention, value by value at the same physical
    frequency (a copy):

    * per='rad/s': S_f(f) = 2 pi S_omega(2 pi f) (the variance integral
      over omega equals the one over f = omega/(2 pi));
    * sides='two' (a density over -inf..inf of a real process, S(-f) =
      conj S(f)): the one-sided density is 2 S(f) for f > 0.

    per='Hz', sides='one' returns the values unchanged. Bools are refused."""
    if per not in DENSITY_PER:
        raise ValueError(f'density per must be one of {DENSITY_PER}, not {per!r}')
    if sides not in DENSITY_SIDES:
        raise ValueError(f'density sides must be one of {DENSITY_SIDES}, not {sides!r}')
    _refuse_bool(values, 'density')
    a = np.array(values, dtype=complex if np.iscomplexobj(values) else float)
    factor = (TWO_PI if per == 'rad/s' else 1.0)*(2.0 if sides == 'two' else 1.0)
    return a if factor == 1.0 else a*factor


def check_csd(csd, name: str = 'CSD') -> np.ndarray:
    """A finite, nonempty (F, N, N) array whose every entry is of modulus at
    most b_N (1 + 2^-51), Hermitian and positive semidefinite at every
    frequency to the propagate_csd tolerance (rtol 1e-12, atol 1e-12 x max|S|
    of that frequency); returns it as complex, never writing into it. Bools
    are refused."""
    _refuse_bool(csd, name)
    s = np.asarray(csd, dtype=complex)
    if s.ndim != 3 or s.shape[1] != s.shape[2] or not all(s.shape):
        raise ValueError(f'{name} must be a nonempty (F, N, N) array')
    if not np.all(np.isfinite(s)):
        raise ValueError(f'{name} must be finite')
    _check_bounded(s, name)
    scales = np.max(abs(s), axis=(-2, -1))
    for k, (a, scale) in enumerate(zip(s, scales)):
        tolerance = CSD_RTOL*max(float(scale), np.finfo(float).tiny)
        if not np.allclose(a, a.conj().T, rtol=CSD_RTOL, atol=tolerance):
            raise ValueError(f'{name} must be Hermitian (frequency index {k})')
        if np.linalg.eigvalsh(a).min() < -tolerance:
            raise ValueError(f'{name} must be positive semidefinite '
                             f'(frequency index {k})')
    return s


def _level_matrix(level, name: str, per: str, sides: str) -> np.ndarray:
    """A constant density level as the stored one-sided per-Hz (M, M)
    matrix: a scalar (one mode), one nonnegative value per mode (1-D:
    independent modes, diagonal) or a Hermitian positive semidefinite (M, M)
    matrix (correlated modes), converted from (per, sides) by
    to_one_sided_per_hz first and then checked by check_csd (explicit_csd's
    order), so the bound applies to the stored matrix. Bools are refused."""
    _refuse_bool(level, name)
    a = np.asarray(level)
    if a.ndim <= 1:
        if np.iscomplexobj(a):
            raise ValueError(f'{name}: a scalar or per-mode level must be real')
        a = np.atleast_1d(np.asarray(a, dtype=float))
        if a.size < 1 or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError(f'{name} must be finite and nonnegative')
        m = np.diag(a).astype(complex)
    elif a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f'{name} must be a scalar, a 1-D array or a square matrix')
    else:
        m = np.array(a, dtype=complex)
    return check_csd(to_one_sided_per_hz(m, per, sides)[None], name)[0]


def white_csd(f_hz, level, per: str = 'Hz', sides: str = 'one') -> np.ndarray:
    """White source CSD S_q[f, mode, mode] on the grid f_hz, stored one-sided
    per Hz. level: a scalar (one mode), one value per mode (independent
    modes) or an (M, M) Hermitian PSD matrix (correlated modes), in the
    density convention (per, sides), converted by to_one_sided_per_hz;
    the stored one-sided per-Hz matrix is checked by check_csd after the
    conversion (finite, every entry of modulus at most b_M (1 + 2^-51),
    Hermitian, PSD), so the bound applies to the stored matrix."""
    f = _positive_axis(f_hz, 'f_hz')
    m = _level_matrix(level, 'white level', per, sides)
    return np.broadcast_to(m, (f.size,)+m.shape).copy()


def lowpass_csd(f_hz, level, corner_hz: float, per: str = 'Hz',
                sides: str = 'one') -> np.ndarray:
    """First-order low-pass source CSD S_q(f) = level/(1 + (f/f_c)^2) on
    the grid f_hz (corner f_c in Hz, one corner for every mode), stored
    one-sided per Hz; level and (per, sides) as in white_csd, the stored
    one-sided per-Hz level checked as there after the conversion (every
    entry of modulus at most b_M (1 + 2^-51))."""
    f = _positive_axis(f_hz, 'f_hz')
    if _holds_bool(corner_hz) or not np.isfinite(corner_hz) or corner_hz <= 0:
        raise ValueError('corner_hz must be finite and positive')
    m = _level_matrix(level, 'low-pass level', per, sides)
    return m[None]/(1.0+(f/float(corner_hz))**2)[:, None, None]


def explicit_csd(f_hz, values, per: str = 'Hz', sides: str = 'one') -> np.ndarray:
    """An explicit source CSD, one Hermitian PSD (M, M) matrix per
    frequency of f_hz (or one value per frequency for one mode, (F,)),
    converted to the stored one-sided per-Hz convention and checked finite,
    bounded (every entry of modulus at most b_M (1 + 2^-51)), Hermitian
    and PSD by check_csd. Bools are refused."""
    f = _positive_axis(f_hz, 'f_hz')
    _refuse_bool(values, 'explicit CSD')
    a = np.asarray(values)
    if a.ndim == 1:
        a = a[:, None, None]
    if a.ndim != 3 or a.shape[0] != f.size:
        raise ValueError(f'explicit CSD must be (F, M, M) or (F,) with F = {f.size}')
    return check_csd(to_one_sided_per_hz(a, per, sides), 'explicit CSD')


def white_detector_noise(f_hz, levels, per: str = 'Hz',
                         sides: str = 'one') -> np.ndarray:
    """Independent white additive detector noise S_e[f, det, det] (diagonal),
    one nonnegative level per detector (a scalar for one detector), stored
    one-sided per Hz. Bools are refused."""
    _refuse_bool(levels, 'detector noise levels')
    lv = np.asarray(levels)
    if lv.ndim > 1:
        raise ValueError('detector noise levels: a scalar or one value per detector')
    return white_csd(f_hz, lv, per, sides)


def apsd(csd) -> np.ndarray:
    """Auto power spectral densities S_ii (real), shape (F, N)."""
    s = np.asarray(csd)
    if s.ndim != 3 or s.shape[1] != s.shape[2]:
        raise ValueError('CSD must be (F, N, N)')
    return np.real(np.diagonal(s, axis1=1, axis2=2)).copy()


def coherence(csd) -> np.ndarray:
    """Magnitude-squared coherence gamma^2_ij = |S_ij|^2/(S_ii S_jj),
    shape (F, N, N); NaN where S_ii <= 0 or S_jj <= 0 (undefined; S_ii is
    Re S_ii, the APSD).

    Scale-safe evaluation: with p_i = Re S_ii = m_i 2^e_i (frexp), k =
    floor((e_i + e_j)/2) and r = e_i + e_j - 2k, gamma^2 = (2^-k |S_ij|)^2 /
    (m_i m_j 2^r). The power-of-two scalings are exact, so the value is
    invariant under a positive power-of-two scaling of the CSD and finite
    for every finite CSD with positive APSDs (no underflow of S_ii S_jj or
    |S_ij|^2 to 0/0, no overflow to inf/inf). It equals the direct
    |S_ij|^2/(S_ii S_jj) bit for bit wherever S_ii S_jj is a normal double,
    |S_ij|^2 is zero or a normal double and gamma^2 is zero or not below the
    smallest normal double."""
    s = np.asarray(csd, dtype=complex)
    p = apsd(s)
    m, e = np.frexp(p)
    esum = e[:, :, None].astype(np.int64)+e[:, None, :]
    k = esum//2
    num = np.ldexp(abs(s), -k)**2
    den = np.ldexp(m[:, :, None]*m[:, None, :], esum-2*k)
    defined = (p[:, :, None] > 0) & (p[:, None, :] > 0)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=defined)
    return out


def phase(csd) -> np.ndarray:
    """Cross phase arg S_ij in rad, [-pi, pi] (np.angle; on the negative
    real axis +pi or -pi by the sign of the zero imaginary part, e.g. the
    Hermitian partner of +pi is -pi), shape (F, N, N)."""
    return np.angle(np.asarray(csd, dtype=complex))


def band_flags(omega_rad_s, verified_band_rad_s) -> dict:
    """Per-frequency flags against a case's verified band [lo, hi] (rad/s):
    below_verified_band (omega < lo; flowing cases lo = 0.1 rad/s, where
    the FV O(dx) off-criticality bias and the 1/omega pole meet) and
    above_verified_band (omega > hi). Values are flagged, never removed."""
    omega = _positive_axis(omega_rad_s, 'omega_rad_s')
    lo, hi = _band(verified_band_rad_s, 'verified_band_rad_s')
    return dict(below_verified_band=omega < lo, above_verified_band=omega > hi)


def _band(band, name: str) -> tuple[float, float]:
    b = np.asarray(band, dtype=float)
    if _holds_bool(band) or b.shape != (2,) or not np.all(np.isfinite(b)) or not 0 < b[0] <= b[1]:
        raise ValueError(f'{name} must be (lo, hi) with 0 < lo <= hi, finite')
    return float(b[0]), float(b[1])


def detector_spectra(kernel, omega_rad_s, source_csd, noise_csd=None,
                     verified_band_rad_s=None) -> dict:
    """Detector spectra from a kernel K[omega, detector, mode] (plain array,
    evaluated at omega_rad_s) and a source CSD S_q[f, mode, mode] (one-sided
    per Hz, e.g. white_csd / lowpass_csd / explicit_csd) plus optional
    detector noise S_e[f, det, det]: S_y = K S_q K^H + S_e through
    propagate_csd (inputs checked there: finite, every entry of a frequency
    of modulus at most b_m (1 + 2^-51) with m their own matrix size,
    Hermitian and PSD), the result checked the same way (bounded, Hermitian
    and PSD) with the same tolerance. Returns f_hz, omega_rad_s, S_y, S_q, S_e
    (zeros without detector noise), apsd (F, D), coherence (F, D, D; NaN
    where undefined), phase (F, D, D, rad), the band flags when
    verified_band_rad_s is given, and the conventions."""
    f_hz, omega = frequency_axes(omega_rad_s)
    k = np.asarray(kernel, dtype=complex)
    if k.ndim != 3 or k.shape[0] != omega.size:
        raise ValueError('kernel must be K[omega, detector, mode] with one row '
                         'per omega_rad_s value')
    s_y = check_csd(propagate_csd(k, source_csd, noise_csd), 'detector CSD S_y')
    s_q = np.asarray(source_csd, dtype=complex).copy()
    s_e = (np.zeros(s_y.shape, dtype=complex) if noise_csd is None
           else np.asarray(noise_csd, dtype=complex).copy())
    out = dict(f_hz=f_hz, omega_rad_s=omega, S_y=s_y, S_q=s_q, S_e=s_e,
               detector_noise=noise_csd is not None, apsd=apsd(s_y),
               coherence=coherence(s_y), phase=phase(s_y),
               conventions=conventions())
    if verified_band_rad_s is not None:
        out.update(band_flags(omega, verified_band_rad_s))
        lo, hi = _band(verified_band_rad_s, 'verified_band_rad_s')
        out['verified_band_rad_s'] = (lo, hi)
        out['verified_band_hz'] = (lo/TWO_PI, hi/TWO_PI)
    return out


def band_variance(f_hz, density, band_hz=None, verified_min_hz=None,
                  below_band: str = 'refuse', rule: str = 'trapezoid_log_f') -> dict:
    """One-sided band variance (covariance) integral S(f) df of a stored
    density on its grid (axis 0: frequency, one-sided per Hz): an APSD (F,)
    or (F, D), or a CSD (F, D, D). The grid points with band_hz[0] <= f <=
    band_hz[1] are used (the whole grid by default; at least two); the
    band actually integrated is returned.

    rule 'trapezoid_log_f' (default): the trapezoid rule in ln f on
    integral f S(f) d(ln f), second order in the log spacing and accurate on
    log grids (white forcing through a first-order pole on 4001 log points
    over 8 decades: 2.3e-10 relative); 'trapezoid_f': the trapezoid rule in
    f (the same case: 3.5e-6 relative, about (d ln f)^2/6).

    Critical kernels have a 1/omega pole: for white forcing the variance
    diverges as the lower band edge goes to 0, and values below the case's
    verified band are not verified. With verified_min_hz (the verified
    band's lower edge in Hz) a band reaching below it is refused
    (ValueError, below_band='refuse', the default) or integrated and flagged
    (below_band='flag': below_verified_band=True); a band inside it returns
    below_verified_band=False. Without verified_min_hz NO check is made:
    below_verified_band is None (unchecked) and verified_band_checked is
    False (pass the verified band's lower edge, e.g. a detector_spectra
    result's verified_band_hz[0], to check)."""
    f = _positive_axis(f_hz, 'f_hz')
    if f.size >= 2 and not np.all(np.diff(f) > 0):
        raise ValueError('f_hz must be strictly increasing')
    if rule not in BAND_RULES:
        raise ValueError(f'rule must be one of {BAND_RULES}')
    if below_band not in BELOW_BAND:
        raise ValueError(f'below_band must be one of {BELOW_BAND}')
    _refuse_bool(density, 'density')
    d = np.asarray(density)
    if d.ndim < 1 or d.shape[0] != f.size or not np.all(np.isfinite(d)):
        raise ValueError('density must be finite with one entry per f_hz value on axis 0')
    if band_hz is None:
        sel = np.ones(f.size, dtype=bool)
    else:
        lo, hi = _band(band_hz, 'band_hz')
        sel = (f >= lo) & (f <= hi)
    if sel.sum() < 2:
        raise ValueError('the band holds fewer than two grid points')
    fs, ds = f[sel], d[sel]
    if verified_min_hz is not None and (_holds_bool(verified_min_hz) or not (
            np.isfinite(verified_min_hz) and verified_min_hz > 0)):
        raise ValueError('verified_min_hz must be finite and positive')
    checked = verified_min_hz is not None
    below = bool(fs[0] < float(verified_min_hz)) if checked else None
    if below and below_band == 'refuse':
        raise ValueError(
            f'band from {fs[0]:.6g} Hz reaches below the verified band '
            f'(from {float(verified_min_hz):.6g} Hz): a critical kernel has a '
            '1/omega pole and the variance of white forcing diverges as the '
            'lower edge goes to 0; pass below_band="flag" to integrate and flag')
    shape = (-1,)+(1,)*(ds.ndim-1)
    if rule == 'trapezoid_log_f':
        var = np.trapezoid(ds*fs.reshape(shape), np.log(fs), axis=0)
    else:
        var = np.trapezoid(ds, fs, axis=0)
    return dict(variance=var, f_lo_hz=float(fs[0]), f_hi_hz=float(fs[-1]),
                n_points=int(sel.sum()), rule=rule, below_verified_band=below,
                verified_band_checked=checked,
                verified_min_hz=float(verified_min_hz) if checked else None,
                convention='one-sided per Hz; variance = integral S(f) df over the band')
