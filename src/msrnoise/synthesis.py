"""Time-domain synthesis of stationary noise records from one-sided per-Hz
CSDs, and the msrnoise-order Welch estimator.

The grid: N even, f_j = j fs/N (numpy.fft.rfftfreq(N, d=1/fs)), df = fs/N,
T = N/fs. A band B = {j : band_hz[0] <= f_j <= band_hz[1]} lies inside
{1, ..., N/2 - 1}; DC and Nyquist are always zero.

    X_j = sqrt(N fs/2) L_j xi_j  (j in B),  X_j = 0 otherwise,
    x = numpy.fft.irfft(X, n=N)  per channel,

with S_j = L_j L_j^H, L_j = U_j diag(sqrt(max(lambda_j, 0))) from
numpy.linalg.eigh and xi_j iid CN(0, I) (real and imaginary parts N(0,
1/2)). Then x is real, zero mean, N-periodic, E[(1/N) sum_m x_d,m x_e,m] =
sum_{j in B} Re S_de,j df, and a channel e with S_de = S exp(+i omega tau)
lags channel d by tau (S_ij = E[Y_i conj(Y_j)], harmonic exp(+i omega t)).
For one channel this is the Smith-Williams generator.

The two-stage route (synthesize_modes) draws mode records X_q = sqrt(N fs/2)
L_q xi_q and forms X_y = K X_q + X_e; the Poisson void train
(poisson_void_train) superposes per-void responses fs H(omega_j) a_n
exp(-i omega_j t_n), whose expected CSD on B is 2 nu m2 H H^H (Campbell).

The estimator welch_csd returns S_hat[:, i, j] = conj(scipy.signal.csd(
x[i], x[j], ...)[1]) per pair (msrnoise order E[Y_i conj(Y_j)]; SciPy's
csd(x, y) is the conjugate convention, and conj(csd(x_i, x_j)) is not
bitwise csd(x_j, x_i)); expected_welch is its exact expectation for a
record synthesized here (window leakage included).

Input and output checks. A CSD or covariance stack (|B|, m, m) (S_band,
Sq_band, Se_band) is refused at the first band bin, in band order, that
holds an entry with a NaN or an infinity in a part ('must be finite') or,
failing that, an entry whose modulus exceeds b_m = DBL_MAX/(4m) ('must be
bounded'; _finite_band, which decides without numpy's complex abs, so the
same way for every memory layout and SIMD dispatch level). An accepted bin
has spectral norm <= m max|s|, at most about DBL_MAX/4: its eigenvalues
and Hermitian residuals are finite. Every array a synthesis or estimator returns is then
checked finite (_finite_records): finite inputs can still overflow in the
products or the inverse FFT, e.g. a very large K_band or H_band.

This module imports numpy, scipy.signal and msrnoise.spectra only, plus
the standard-library ctypes inside the seed record's BLAS kernel reading
(_blas_kernel): no solver."""
from __future__ import annotations

import numpy as np
import scipy.signal

from . import spectra

OUTSIDE = ('refuse', 'flag')
FACTORS = ('eigh', 'cholesky')   # synthesize_csd's factor of S_j
COVARIANCE_PSD_RTOL = 1e-12      # = noise_field.COVARIANCE_PSD_RTOL
WINDOW = 'hann'                  # scipy.signal.get_window('hann', M): periodic (fftbins=True)
BIT_GENERATOR = 'PCG64'
_CHUNK = 1 << 22                 # complex entries per chunk of the void-train phase matrix
_CHECK_CHUNK = 1 << 20           # complex entries (16 MiB) per chunk of bins in the input checks
_DBL_MAX = float(np.finfo(float).max)
_BOUND_SCALE = 2.0**-1021        # exact; parts up to DBL_MAX scale below 8

DRAW_ORDER = dict(
    generator='numpy.random.Generator(numpy.random.PCG64(seed_sequence))',
    xi=('z = rng.standard_normal((n_bins, Q, 2)); xi = (z[..., 0] + 1j z[..., 1])/sqrt(2) '
        '(bin j ascending slowest, then channel, then the real and imaginary parts)'),
    synthesize_csd='xi (Q = D)',
    synthesize_modes='xi_q (Q = number of modes), then xi_e (Q = D) when Se_band is given',
    poisson_void_train=('count = rng.poisson(rate T); t = rng.uniform(0.0, T, count); '
                        'a = rng.uniform(lo, hi, count) (uniform law; a constant '
                        'amplitude draws nothing)'))


def conventions() -> dict:
    """The stored spectral conventions (spectra.conventions(), every key and
    value unchanged, its 'variance' included) and the synthesis and
    estimator conventions of this module (the record variance under its own
    key, 'record_variance')."""
    return dict(
        spectra.conventions(),
        grid='f_j = j fs/N = numpy.fft.rfftfreq(N, d=1/fs), df = fs/N, T = N/fs',
        synthesis=('X_j = sqrt(N fs/2) L_j xi_j on the band, 0 elsewhere (DC and Nyquist '
                   'always 0); x = numpy.fft.irfft(X, n=N) per channel'),
        factor='S_j = L_j L_j^H, L_j = U_j diag(sqrt(max(lambda_j, 0))) (numpy.linalg.eigh)',
        draws='xi_j iid CN(0, I): real and imaginary parts N(0, 1/2)',
        record_variance='E[(1/N) sum_m x_d,m x_e,m] = sum_{j in B} Re S_de,j df',
        lag=('S_de = S exp(+i omega tau): channel e lags channel d by tau (circular '
             'cross-correlation irfft(conj(rfft(x_d)) rfft(x_e)) peaks at lag +tau fs)'),
        estimator=("S_hat[:, i, j] = conj(scipy.signal.csd(x[i], x[j], fs=fs, window='hann', "
                   'nperseg=M, noverlap=M//2, detrend=False, scaling=\'density\', '
                   'return_onesided=True)[1]), one call per pair (the msrnoise order '
                   'E[Y_i conj(Y_j)]; SciPy csd(x, y) is the conjugate convention)'))


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------

def _int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer, not {type(value).__name__}')
    return int(value)


def _positive(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
        raise ValueError(f'{name} must be a real number')
    a = np.asarray(value, dtype=float)
    if a.shape != () or not np.isfinite(a) or not a > 0:
        raise ValueError(f'{name} must be finite and > 0')
    return float(a)


def _grid(fs, N) -> tuple[float, int, np.ndarray]:
    fs = _positive(fs, 'fs')
    N = _int(N, 'N')
    if N < 2 or N % 2:
        raise ValueError(f'N must be even and >= 2, not {N}')
    return fs, N, np.fft.rfftfreq(N, d=1.0/fs)


def fft_grid(fs, N) -> dict:
    """The synthesis grid of N samples at fs (Hz): f_hz = rfftfreq(N, d=1/fs)
    (N/2 + 1 values, DC to Nyquist), omega_rad_s = 2 pi f_hz, df = fs/N, T =
    N/fs, dt = 1/fs. N must be even. Synthesized bins lie inside 1..N/2 - 1:
    DC and Nyquist are always zero."""
    fs, N, f = _grid(fs, N)
    return dict(fs_hz=fs, N=N, df_hz=fs/N, T_s=N/fs, dt_s=1.0/fs, f_hz=f,
                omega_rad_s=spectra.TWO_PI*f, n_bins=N//2+1,
                synthesized_bins='1..N/2 - 1 (DC and Nyquist always zero)')


def _pair(band, name: str) -> tuple[float, float]:
    b = np.asarray(band)
    if np.iscomplexobj(b) or b.shape != (2,):
        raise ValueError(f'{name} must be (lo, hi) in Hz')
    b = b.astype(float)
    if not np.all(np.isfinite(b)) or not 0 < b[0] <= b[1]:
        raise ValueError(f'{name} must be (lo, hi) with 0 < lo <= hi, finite')
    return float(b[0]), float(b[1])


def _band_bins(fs: float, N: int, f: np.ndarray, band_hz) -> np.ndarray:
    """B = {j : lo <= f_j <= hi}: nonempty, inside 1..N/2 - 1, and the band
    edges inside (0, fs/2)."""
    lo, hi = _pair(band_hz, 'band_hz')
    if hi >= 0.5*fs or hi >= f[-1]:
        raise ValueError(f'band_hz {(lo, hi)} reaches the Nyquist frequency {0.5*fs:g} Hz: '
                         'the band must lie inside [fs/N, fs/2) (bins 1..N/2 - 1)')
    bins = np.flatnonzero((f >= lo) & (f <= hi))
    if bins.size == 0:
        raise ValueError(f'band_hz {(lo, hi)} holds no grid frequency (df = {fs/N:g} Hz)')
    if bins[0] < 1 or bins[-1] > N//2-1:
        raise ValueError(f'band_hz {(lo, hi)} selects bins outside 1..N/2 - 1')
    return bins


BLAS_KERNEL_NOTE = (
    'blas_kernel is the runtime core of numpy\'s OpenBLAS (e.g. SkylakeX, or Haswell under '
    'OPENBLAS_CORETYPE=Haswell), read with ctypes as scipy_openblas_get_corename64_() from the '
    'scipy-openblas64 library numpy has already loaded (found by dl_iterate_phdr and opened '
    'by its loaded name, so no second copy is loaded); None where it cannot be read, with the '
    'reason after this note. blas_library is numpy\'s BLAS as built (numpy.show_config name '
    'and version); the build configuration string is not recorded: it names the build target '
    '(Haswell in a DYNAMIC_ARCH wheel), not the kernel selected at run time. A record '
    'reproduces bitwise from this seed record only with the same input arrays (the caller\'s), '
    'numpy and scipy versions and BLAS kernel')


def _without_paths(exc) -> str:
    """The text of an exception with every word that holds a slash as <path>: a
    stored record names no directory."""
    return ' '.join('<path>' if '/' in w or '\\' in w else w for w in str(exc).split())


def _blas_kernel() -> tuple[str | None, str | None]:
    """numpy's OpenBLAS runtime core name, (kernel, None), or (None, reason)
    where it cannot be read. It is scipy_openblas_get_corename64_() of the
    scipy-openblas64 library that numpy has already loaded: libc's
    dl_iterate_phdr lists the loaded objects, and each one whose loaded name
    contains 'openblas' is opened by exactly that name, which dlopen matches
    among the objects already loaded before it opens any file, so no second
    copy of OpenBLAS is loaded. ctypes is imported here only. Every library
    that exports the symbol must give the same name; nothing is cached (the
    core is fixed when the library loads)."""
    try:
        import ctypes
    except ImportError as exc:
        return None, f'ctypes cannot be imported ({_without_paths(exc)})'
    symbol = 'scipy_openblas_get_corename64_'
    try:
        class _PhdrInfo(ctypes.Structure):     # the leading fields of struct dl_phdr_info
            _fields_ = [('dlpi_addr', ctypes.c_void_p), ('dlpi_name', ctypes.c_char_p)]

        names = []

        def visit(info, size, data):
            name = info.contents.dlpi_name
            if name and b'openblas' in name.lower():
                names.append(name)
            return 0

        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_PhdrInfo), ctypes.c_size_t,
                                    ctypes.c_void_p)
        iterate = ctypes.CDLL(None).dl_iterate_phdr
        iterate.argtypes = [callback, ctypes.c_void_p]
        iterate.restype = ctypes.c_int
        iterate(callback(visit), None)
        cores = {}
        for name in names:
            try:
                lib = ctypes.CDLL(name)
            except TypeError:
                # Python >= 3.13 refuses a bytes name before dlopen (it calls
                # name.endswith('.fwork')); open it by the same bytes as text
                # (UTF-8, surrogateescape: the bytes return unchanged under the
                # UTF-8 file system encoding). No os or sys import.
                lib = ctypes.CDLL(name.decode('utf-8', 'surrogateescape'))
            get = getattr(lib, symbol, None)
            if get is not None:
                get.restype = ctypes.c_char_p
                core = get()
                cores[name.rsplit(b'/', 1)[-1].decode(errors='backslashreplace')] = (
                    None if core is None else core.decode('ascii', 'backslashreplace'))
    except Exception as exc:                   # noqa: BLE001 - provenance only
        return None, ('the loaded libraries could not be searched '
                      f'({type(exc).__name__}: {_without_paths(exc)})')
    if not names:
        return None, 'no loaded library has openblas in its name'
    if not cores:
        found = [n.rsplit(b'/', 1)[-1].decode(errors='backslashreplace') for n in names]
        return None, f'no loaded OpenBLAS library exports {symbol} (loaded: {found})'
    values = set(cores.values())
    if len(values) != 1 or not next(iter(values)):
        return None, f'{symbol} gave {cores}'
    return values.pop(), None


def _blas_library() -> dict | str:
    """numpy's BLAS as built (numpy.show_config, 'Build Dependencies'): name
    and version; 'unavailable' if they cannot be read. The configuration
    string is left out: it names the build target, not the runtime kernel."""
    try:
        blas = np.show_config(mode='dicts')['Build Dependencies']['blas']
        return {k: (None if blas.get(k) is None else str(blas.get(k)))
                for k in ('name', 'version')}
    except Exception:                      # noqa: BLE001 - provenance only
        return 'unavailable'


def _seed(seed) -> tuple[np.random.Generator, dict]:
    if isinstance(seed, np.random.SeedSequence):
        ss = seed
    elif isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_)):
        if seed < 0:
            raise ValueError('an integer seed must be nonnegative')
        ss = np.random.SeedSequence(int(seed))
    else:
        raise ValueError('seed must be a numpy.random.SeedSequence or a nonnegative int '
                         f'(not {type(seed).__name__}: a Generator, RandomState or None '
                         'is refused, so that the record reproduces)')
    entropy = ss.entropy
    entropy = int(entropy) if isinstance(entropy, (int, np.integer)) else \
        [int(e) for e in np.atleast_1d(entropy)]
    kernel, reason = _blas_kernel()
    note = BLAS_KERNEL_NOTE if reason is None else \
        f'{BLAS_KERNEL_NOTE}. blas_kernel is None here: {reason}'
    record = dict(entropy=entropy, spawn_key=[int(k) for k in ss.spawn_key],
                  pool_size=int(ss.pool_size), bit_generator=BIT_GENERATOR,
                  draw_order=dict(DRAW_ORDER), numpy_version=np.__version__,
                  scipy_version=scipy.__version__,
                  blas_kernel=kernel, blas_kernel_note=note, blas_library=_blas_library(),
                  reproduce=('numpy.random.Generator(numpy.random.PCG64(numpy.random.'
                             'SeedSequence(entropy, spawn_key=spawn_key, '
                             'pool_size=pool_size)))'))
    return np.random.Generator(np.random.PCG64(ss)), record


def _draw_xi(rng: np.random.Generator, n_bins: int, Q: int) -> np.ndarray:
    z = rng.standard_normal((n_bins, Q, 2))
    return (z[..., 0]+1j*z[..., 1])/np.sqrt(2.0)


def _stack(values, shape: tuple, name: str) -> np.ndarray:
    a = np.asarray(values, dtype=complex)
    if a.shape != shape:
        raise ValueError(f'{name} must have shape {shape} for the band, got {a.shape}')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite')
    return a


def _check_step(m: int) -> int:
    """Bins per chunk of an (|B|, m, m) stack in the input checks: at most
    _CHECK_CHUNK entries, at least one bin."""
    return max(1, _CHECK_CHUNK//(m*m))


def _magnitude_bound(m: int) -> float:
    """b_m = DBL_MAX/(4m), the largest modulus accepted in an (m, m) CSD or
    covariance entry: the double nearest that quotient (Python float
    division; exact when m is a power of two, e.g. b_1 = 0x1.fffffffffffffp+1021
    = 4.4942328371557893e+307)."""
    return _DBL_MAX/(4*int(m))


def _over_bound(c: np.ndarray, beta: float) -> np.ndarray:
    """(n,) bool for a chunk c (n, m, m): some entry of the bin has r > beta,
    r = sqrt(x*x + y*y), x = Re c 2^-1021, y = Im c 2^-1021, every step one
    numpy float64 operation rounded to nearest (_finite_band states the
    rule). NaN parts give False here (the finite check comes first)."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        x = np.multiply(c.real, _BOUND_SCALE)
        np.multiply(x, x, out=x)
        y = np.multiply(c.imag, _BOUND_SCALE)
        np.multiply(y, y, out=y)
        np.add(x, y, out=x)
        np.sqrt(x, out=x)
        return np.greater(x, beta).any(axis=(1, 2))


def _finite_band(s: np.ndarray, name: str) -> np.ndarray:
    """max|s_j| per band bin of a complex (|B|, m, m) stack after two input
    checks, refused (ValueError) at the first bin in band order that fails
    either; within a bin the first check's reason comes first:

    1. an entry with a NaN or an infinity in its real or imaginary part:
       '<name> must be finite (band index k: ...)';
    2. an entry whose modulus exceeds b_m = DBL_MAX/(4m) (_magnitude_bound;
       m the stack's matrix size, D for S_band and Se_band, Q for Sq_band):
       '<name> must be bounded (band index k: ...)', naming b_m and m.

    The bound keeps the spectral norm of an accepted bin at most m max|s| <=
    (1 + 2^-51) m b_m < (1 + 2^-50) DBL_MAX/4: an accepted |s| is at most
    b_m (1 + 2^-51) (below), and m b_m <= (1 + 2^-53) DBL_MAX/4, b_m being
    the quotient rounded to nearest (checked exactly with fractions.Fraction
    for m = 1..10^5), so its eigenvalues, factors and Hermitian residuals
    cannot overflow.

    The bound is decided without numpy's complex abs or np.hypot, whose
    loops differ with the memory layout and the SIMD dispatch level (numpy
    2.5.3 on AVX512: a (|B|, 1, 1) stack with a negative bin stride selects
    another abs loop, and an entry near DBL_MAX refused in C order was
    accepted there). An entry s is refused when

        r > beta,  r = sqrt(x*x + y*y),  x = Re s 2^-1021,  y = Im s 2^-1021,
        beta = b_m 2^-1021,

    each multiply, the add and the square root one numpy float64 operation
    on whole arrays, rounded to nearest (IEEE 754), which the scalar loop
    and every SIMD loop compute alike element by element (no fused
    multiply-add across separate operations), and the comparison exact. The
    same steps in Python floats (math.sqrt) give the same decision. The
    scalings are exact (a power of two; a part below 2^-1 in modulus rounds
    to a subnormal, which cannot reach the decision), beta is exact and
    x*x + y*y < 128 cannot overflow. The decision is therefore bitwise the
    same for every layout (C, F, negative strides, non-contiguous views),
    every dispatch level and every host with IEEE double arithmetic
    (flush-to-zero only touches values that cannot reach the decision). How
    it rounds at the bound: where |s| >= b_m/2, r is within a relative
    2^-52 (1 + 2^-52) of the exact scaled modulus, so an entry is refused
    whenever |s| > b_m (1 + 2^-51) and accepted whenever |s| < b_m (1 -
    2^-51); in between (within about two ulps of b_m) the rounding of r
    decides. An entry exactly b_m on an axis (r = beta) is accepted.

    The returned maxima (the Hermitian tolerance of _covariance_band) are
    np.abs(s[i:i+step]).max(axis=(1, 2)) per chunk of bins (_CHECK_CHUNK
    entries), computed after the chunk passes both checks, where np.abs
    cannot overflow. Their last bits (up to 4 ulps, numpy 2.5.3) depend on
    the complex abs loop numpy picks for the chunk's layout and dispatch
    level, so the Hermitian test's own tolerance edge is host dependent in
    the last bits."""
    n, m = s.shape[0], s.shape[1]
    bound = _magnitude_bound(m)
    beta = bound*_BOUND_SCALE
    step = _check_step(m)
    amax = np.empty(n)
    for i in range(0, n, step):
        c = s[i:i+step]
        finite = np.isfinite(c).all(axis=(1, 2))
        bad = np.flatnonzero(~finite | _over_bound(c, beta))
        if bad.size:
            k = int(bad[0])
            if not finite[k]:
                raise ValueError(f'{name} must be finite (band index {i+k}: an entry with a NaN '
                                 'or an infinity in its real or imaginary part)')
            raise ValueError(f'{name} must be bounded (band index {i+k}: an entry whose modulus '
                             f'exceeds b_m = DBL_MAX/(4m) = {bound!r} with m = {m})')
        amax[i:i+step] = np.abs(c).max(axis=(1, 2))
    return amax


def _all_finite(a: np.ndarray) -> bool:
    """Every element finite, judged in chunks along the first axis
    (_CHECK_CHUNK elements), so the boolean temporary stays small."""
    a = np.asarray(a)
    if a.ndim == 0 or a.size == 0:
        return bool(np.all(np.isfinite(a)))
    step = max(1, _CHECK_CHUNK//max(1, a[0].size))
    return all(bool(np.isfinite(a[i:i+step]).all()) for i in range(0, a.shape[0], step))


def _finite_records(where: str, why: str, **fields) -> None:
    """The final check of a result: ValueError naming every returned array
    (in the order given; None skipped) that holds a NaN or an infinity.
    Finite inputs can still overflow in the products, the factors or the
    inverse FFT (why: the usual causes for this function)."""
    bad = [k for k, v in fields.items() if v is not None and not _all_finite(v)]
    if bad:
        raise ValueError(f"{where}: the returned {', '.join(bad)} must be finite (a NaN or an "
                         f'infinity arose from finite inputs: {why})')


def _csd_band(values, n_bins: int, name: str, D: int | None = None) -> np.ndarray:
    """A (|B|, D, D) CSD on the band: every entry finite and of modulus at
    most b_D = DBL_MAX/(4D) (_finite_band, m = D), then checked by
    spectra.check_csd (Hermitian and PSD, atol 1e-12 x max|S| per
    frequency; that maximum is numpy's complex abs, so the edge of its
    tolerance is host dependent in the last bits, as in _finite_band)."""
    a = np.asarray(values)
    if a.ndim != 3 or a.shape[0] != n_bins or a.shape[1] != a.shape[2] or a.shape[1] < 1:
        raise ValueError(f'{name} must have shape ({n_bins}, D, D) for the band, got '
                         f'{a.shape}')
    if D is not None and a.shape[1] != D:
        raise ValueError(f'{name} must have shape {(n_bins, D, D)} for the band, got '
                         f'{a.shape}')
    c = np.asarray(a, dtype=complex)
    _finite_band(c, name)
    return spectra.check_csd(c, name)


def _covariance_band(values, n_bins: int, name: str, Q: int) -> np.ndarray:
    """A (|B|, Q, Q) source CSD: every entry finite and of modulus at most
    b_Q = DBL_MAX/(4Q) (_finite_band, m = Q; both checks over the whole band
    before the matrix tests), Hermitian to the spectra.check_csd tolerance
    (rtol 1e-12, atol 1e-12 x the bin's max|s| from _finite_band, whose last
    bits are host dependent) and smallest eigenvalue >=
    -COVARIANCE_PSD_RTOL x the largest (the scale-invariant n x n rule; no
    clipping beyond it). Batched over chunks of bins (_CHECK_CHUNK entries,
    which bounds the working memory), with the per-bin tolerances, and
    refused at the first failing bin in band order (the Hermitian test of a
    bin before its eigenvalue test), as a loop over the bins would: within a
    chunk the eigenvalues are taken on the bins before its first
    non-Hermitian bin, and a chunk is judged only when every earlier chunk
    has passed."""
    shape = (n_bins, Q, Q)
    s = np.asarray(values, dtype=complex)
    if s.shape != shape:
        raise ValueError(f'{name} must have shape {shape} for the band, got {s.shape}')
    tol = spectra.CSD_RTOL*np.maximum(_finite_band(s, name), np.finfo(float).tiny)
    step = _check_step(Q)
    for i in range(0, n_bins, step):
        c = s[i:i+step]
        herm = np.isclose(c, c.conj().transpose(0, 2, 1), rtol=spectra.CSD_RTOL,
                          atol=tol[i:i+step, None, None]).all(axis=(1, 2))
        bad_h = np.flatnonzero(~herm)
        stop = int(bad_h[0]) if bad_h.size else c.shape[0]
        ev = np.linalg.eigvalsh(c[:stop])
        bad_p = np.flatnonzero(ev[:, 0] < -COVARIANCE_PSD_RTOL*ev[:, -1])
        if bad_p.size:
            k = int(bad_p[0])
            raise ValueError(f'{name} must be positive semidefinite (band index {i+k}: '
                             f'smallest eigenvalue {ev[k, 0]:.3e}, largest {ev[k, -1]:.3e})')
        if bad_h.size:
            raise ValueError(f'{name} must be Hermitian (band index {i+stop})')
    return s


def _factor(S: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, dict]:
    """L_j = U_j diag(sqrt(max(lambda_j, 0))) from numpy.linalg.eigh, and the
    largest clipped |lambda|/lambda_max (0 if nothing is clipped)."""
    lam, U = np.linalg.eigh(S)
    L = U*np.sqrt(np.maximum(lam, 0.0))[:, None, :]
    neg = lam[:, 0] < 0
    ratio = np.zeros(lam.shape[0])
    if neg.any():
        top = lam[neg, -1]
        ratio[neg] = np.where(top > 0, -lam[neg, 0]/np.where(top > 0, top, 1.0), np.inf)
    k = int(np.argmax(ratio))
    clipped = dict(largest_clipped_ratio=float(ratio[k]),
                   largest_clipped_bin=(int(bins[k]) if ratio[k] > 0 else None),
                   n_bins_clipped=int(neg.sum()),
                   definition=('largest |lambda_min|/lambda_max over the band bins with '
                               'lambda_min < 0, clipped to 0 in L (0 if none)'))
    return L, clipped


def _factor_cholesky(S: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, dict]:
    """L_j = numpy.linalg.cholesky(S_j) (lower, positive real diagonal): the
    factor unique to S_j and continuous in it (the eigh basis inside a
    repeated eigenspace is not). A bin whose S_j is not positive definite is
    refused (ValueError naming it); nothing is clipped."""
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        for k in range(S.shape[0]):
            try:
                np.linalg.cholesky(S[k])
            except np.linalg.LinAlgError:
                raise ValueError(f"factor='cholesky': S_band is not positive definite at band "
                                 f'index {k} (bin {int(bins[k])}); no clipping with this '
                                 "factor (use factor='eigh')") from None
        raise
    clipped = dict(largest_clipped_ratio=0.0, largest_clipped_bin=None, n_bins_clipped=0,
                   definition=("factor='cholesky': L_j = cholesky(S_j); a bin that is not "
                               'positive definite is refused, nothing is clipped'))
    return L, clipped


def _flags(f_band: np.ndarray, bins: np.ndarray, verified_band_hz, outside: str,
           unverified) -> dict:
    """The verified-band and solver flags on the band (validated; refused
    later by _refuse)."""
    if not isinstance(outside, str) or outside not in OUTSIDE:
        raise ValueError(f'outside must be one of {OUTSIDE}, not {outside!r}')
    n = bins.size
    if unverified is None:
        mask = None
    else:
        mask = np.asarray(unverified)
        if mask.dtype != bool or mask.shape != (n,):
            raise ValueError(f'unverified must be a ({n},) bool mask on the band, got '
                             f'{mask.dtype} {mask.shape}')
        mask = mask.copy()
    if verified_band_hz is None:
        below = above = None
        vb = None
    else:
        vb = _pair(verified_band_hz, 'verified_band_hz')
        below, above = f_band < vb[0], f_band > vb[1]
    any_flag = np.zeros(n, dtype=bool)
    for m in (below, above, mask):
        if m is not None:
            any_flag |= m
    return dict(outside=outside, verified_band_hz=vb, verified_band_checked=vb is not None,
                below_verified_band=below, above_verified_band=above,
                n_below_verified_band=(None if below is None else int(below.sum())),
                n_above_verified_band=(None if above is None else int(above.sum())),
                unverified=mask, n_unverified=(None if mask is None else int(mask.sum())),
                flagged=any_flag, n_flagged=int(any_flag.sum()),
                rule=('a band bin is flagged when below or above verified_band_hz or True '
                      "in unverified; outside='refuse' raises at the first, "
                      "outside='flag' synthesizes and carries the flags; "
                      'verified_band_hz=None: no band check (None, unchecked)'))


def _refuse(flags: dict, bins: np.ndarray, f_band: np.ndarray) -> None:
    """outside='refuse': ValueError at the first flagged band bin, naming the
    bin, its frequency and the reason."""
    if flags['outside'] != 'refuse' or not flags['flagged'].any():
        return
    i = int(np.flatnonzero(flags['flagged'])[0])
    below, above, mask = (flags['below_verified_band'], flags['above_verified_band'],
                          flags['unverified'])
    vb = flags['verified_band_hz']
    why = [w for w, m in (('below the verified band', below),
                          ('above the verified band', above),
                          ('flagged unverified by the solver', mask))
           if m is not None and m[i]]
    band = (f' [{vb[0]:.9g}, {vb[1]:.9g}] Hz'
            if vb is not None and (below[i] or above[i]) else '')
    raise ValueError(f'band bin j = {int(bins[i])} (f = {f_band[i]:.9g} Hz) is '
                     f"{' and '.join(why)}{band}; pass outside='flag' to synthesize "
                     'and flag')


def _provenance(provenance):
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError('provenance must be a dict or None')
    return provenance


def _setup(fs, N, band_hz, verified_band_hz, outside, unverified, provenance):
    fs, N, f = _grid(fs, N)
    bins = _band_bins(fs, N, f, band_hz)
    f_band = f[bins]
    flags = _flags(f_band, bins, verified_band_hz, outside, unverified)
    _provenance(provenance)
    return fs, N, f, bins, f_band, flags


def _records(Xb: np.ndarray, bins: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """X (channels, N/2 + 1), zero outside the band, from its band values
    Xb (|B|, channels), and x = irfft(X, n=N) (channels, N) float64."""
    X = np.zeros((Xb.shape[1], N//2+1), dtype=complex)
    X[:, bins] = Xb.T
    return X, np.fft.irfft(X, n=N, axis=-1)


def _result(fs, N, band_hz, bins, f_band, flags, seed_record, provenance, **fields) -> dict:
    return dict(fields, fs_hz=fs, N=N, df_hz=fs/N, T_s=N/fs, scale=float(np.sqrt(N*fs/2.0)),
                band_hz=tuple(float(b) for b in band_hz), bins=bins.copy(), f_hz=f_band.copy(),
                omega_rad_s=spectra.TWO_PI*f_band, band_hz_actual=(float(f_band[0]),
                                                                  float(f_band[-1])),
                n_bins=int(bins.size), flags=flags, seed_record=seed_record,
                numpy_version=np.__version__, scipy_version=scipy.__version__,
                conventions=conventions(), provenance=provenance)


# ---------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------

def synthesize_csd(S_band, fs, N, band_hz, seed, *, verified_band_hz=None,
                   outside: str = 'refuse', unverified=None, provenance=None,
                   factor: str = 'eigh') -> dict:
    """One record of D real channels, N samples at fs (Hz), whose one-sided
    per-Hz CSD on the band is S_band (|B|, D, D), j ascending (every entry
    finite and of modulus at most b_D = DBL_MAX/(4D), refused at the first
    failing bin otherwise ('must be finite', 'must be bounded';
    _finite_band); then checked by spectra.check_csd: Hermitian and PSD to
    rtol 1e-12, refused otherwise; negative eigenvalues inside that
    tolerance are clipped and the largest |lambda|/lambda_max is recorded):

        X_j = sqrt(N fs/2) L_j xi_j (j in B), 0 elsewhere; x = irfft(X, n=N).

    band_hz (lo, hi) selects B = {j : lo <= f_j <= hi} inside 1..N/2 - 1.
    seed: a numpy.random.SeedSequence or a nonnegative int (SeedSequence(int));
    the record holds its entropy, spawn key, PCG64, the draw order, the
    numpy and scipy versions, numpy's OpenBLAS runtime kernel (blas_kernel,
    e.g. 'SkylakeX'; None with the reason in blas_kernel_note where it
    cannot be read) and numpy's BLAS name and version (blas_library): see
    BLAS_KERNEL_NOTE. verified_band_hz (lo, hi) in Hz and unverified
    ((|B|,) bool, e.g. a solver's flags on the band): with outside='refuse'
    a bin below or above the verified band or flagged unverified raises
    ValueError; with outside='flag' the record is made and carries the
    flags. provenance: an optional dict carried verbatim. factor (keyword
    only): 'eigh' (default, the
    factor above, bit for bit as before) or 'cholesky', L_j =
    numpy.linalg.cholesky(S_j) (lower, positive real diagonal), the factor
    unique to S_j and continuous in it, so a seed fixes the record across
    LAPACK paths to about cond(S) eps (the eigh basis inside a repeated
    eigenspace depends on the path); a bin whose S_j is not positive definite
    is refused (ValueError), nothing clipped. Both give the same law: L xi
    is circular complex normal with covariance L L^H = S_j.

    Returns x (D, N) float64, X (D, N/2 + 1) complex, L (|B|, D, D), factor, the
    band (bins, f_hz, omega_rad_s, band_hz, band_hz_actual), the grid (fs_hz,
    N, df_hz, T_s, scale), the clipping record, flags, seed_record,
    numpy_version, scipy_version, conventions and provenance. x, X and L
    are checked finite before the return (ValueError naming each that is
    not: e.g. sqrt(N fs/2) L xi overflowing for a very large fs)."""
    fs, N, f, bins, f_band, flags = _setup(fs, N, band_hz, verified_band_hz, outside,
                                           unverified, provenance)
    S = _csd_band(S_band, bins.size, 'S_band')
    D = S.shape[1]
    if not isinstance(factor, str) or factor not in FACTORS:
        raise ValueError(f'factor must be one of {FACTORS}, not {factor!r}')
    rng, seed_record = _seed(seed)
    _refuse(flags, bins, f_band)
    L, clipped = _factor(S, bins) if factor == 'eigh' else _factor_cholesky(S, bins)
    xi = _draw_xi(rng, bins.size, D)
    with np.errstate(over='ignore', invalid='ignore'):
        Xb = np.sqrt(N*fs/2.0)*(L@xi[..., None])[..., 0]
        X, x = _records(Xb, bins, N)
    _finite_records('synthesize_csd', 'overflow in sqrt(N fs/2) L xi or the inverse FFT',
                    x=x, X=X, L=L)
    definition = 'X_j = sqrt(N fs/2) L_j xi_j on B; x = irfft(X, n=N)'
    if factor == 'cholesky':
        definition += '; L_j = cholesky(S_j)'
    return _result(fs, N, band_hz, bins, f_band, flags, seed_record, provenance,
                   kind='csd', x=x, X=X, L=L, n_channels=D, clipping=clipped,
                   largest_clipped_ratio=clipped['largest_clipped_ratio'], factor=factor,
                   definition=definition)


def synthesize_modes(K_band, Sq_band, Se_band, fs, N, band_hz, seed, *,
                     verified_band_hz=None, outside: str = 'refuse', unverified=None,
                     provenance=None) -> dict:
    """The two-stage route: mode records X_q,j = sqrt(N fs/2) L_q,j xi_q,j
    from the source CSD Sq_band (|B|, Q, Q) (entries finite and of modulus
    at most b_Q = DBL_MAX/(4Q), Hermitian to the check_csd tolerance,
    smallest eigenvalue >= -1e-12 x the largest), detector records X_y,j =
    K_j X_q,j + X_e,j with K_band (|B|, D, Q) (finite) and, when Se_band
    (|B|, D, D) is given (entries finite and of modulus at most b_D =
    DBL_MAX/(4D), then spectra.check_csd), X_e,j = sqrt(N fs/2) L_e,j
    xi_e,j (drawn after xi_q from the same generator); X_e = 0 when Se_band
    is None. Equal in distribution to synthesize_csd of K Sq K^H + Se, and
    it keeps the source records. Band, seed, flags and provenance as
    synthesize_csd.

    Returns x (D, N) and X (D, N/2 + 1) of the detectors, x_q (Q, N) and X_q
    (Q, N/2 + 1) of the modes, X_e (D, N/2 + 1) or None, the factors L_q and
    L_e (or None), K (the band kernel), expected_csd (|B|, D, D: the
    Hermitian part of K Sq K^H, plus Se), the clipping records and the
    synthesize_csd fields. x, X, x_q, X_q, X_e, L_q, L_e, K and expected_csd
    are checked finite before the return (ValueError naming each that is
    not: e.g. a finite but very large K_band overflowing K X_q or K Sq
    K^H)."""
    fs, N, f, bins, f_band, flags = _setup(fs, N, band_hz, verified_band_hz, outside,
                                           unverified, provenance)
    nb = bins.size
    Ka = np.asarray(K_band)
    if Ka.ndim != 3 or Ka.shape[0] != nb or not Ka.shape[1] or not Ka.shape[2]:
        raise ValueError(f'K_band must have shape ({nb}, D, Q) for the band, got {Ka.shape}')
    K = _stack(Ka, Ka.shape, 'K_band')
    D, Q = K.shape[1], K.shape[2]
    Sq = _covariance_band(Sq_band, nb, 'Sq_band', Q)
    Se = None if Se_band is None else _csd_band(Se_band, nb, 'Se_band', D)
    rng, seed_record = _seed(seed)
    _refuse(flags, bins, f_band)
    scale = np.sqrt(N*fs/2.0)
    Lq, clip_q = _factor(Sq, bins)
    Le, clip_e = (None, None) if Se is None else _factor(Se, bins)
    xi_q = _draw_xi(rng, nb, Q)
    with np.errstate(over='ignore', invalid='ignore'):
        Xq_b = scale*(Lq@xi_q[..., None])[..., 0]
        Xy_b = (K@Xq_b[..., None])[..., 0]
        Xe_b = None
        if Se is not None:
            xi_e = _draw_xi(rng, nb, D)
            Xe_b = scale*(Le@xi_e[..., None])[..., 0]
            Xy_b = Xy_b+Xe_b
        X, x = _records(Xy_b, bins, N)
        Xq, xq = _records(Xq_b, bins, N)
        Xe = None if Xe_b is None else _records(Xe_b, bins, N)[0]
        P = K@Sq@K.conj().transpose(0, 2, 1)
        expected = 0.5*(P+P.conj().transpose(0, 2, 1))
        if Se is not None:
            expected = expected+Se
    _finite_records('synthesize_modes', 'overflow in sqrt(N fs/2) L xi, K X_q, K Sq K^H or '
                    'the inverse FFT, e.g. from a very large K_band',
                    x=x, X=X, x_q=xq, X_q=Xq, X_e=Xe, L_q=Lq, L_e=Le, K=K, expected_csd=expected)
    ratios = [clip_q['largest_clipped_ratio']]+([] if clip_e is None
                                                else [clip_e['largest_clipped_ratio']])
    return _result(fs, N, band_hz, bins, f_band, flags, seed_record, provenance,
                   kind='modes', x=x, X=X, x_q=xq, X_q=Xq, X_e=Xe, L_q=Lq, L_e=Le,
                   K=K.copy(), n_channels=D, n_modes=Q, detector_noise=Se is not None,
                   expected_csd=expected, clipping_q=clip_q, clipping_e=clip_e,
                   largest_clipped_ratio=float(max(ratios)),
                   definition=('X_q,j = sqrt(N fs/2) L_q,j xi_q,j; X_y,j = K_j X_q,j + '
                               'X_e,j (X_e,j = sqrt(N fs/2) L_e,j xi_e,j, or 0); '
                               'x = irfft(X_y, n=N)'))


def _real_scalar(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.iscomplexobj(value) \
            or np.ndim(value) != 0:
        raise ValueError(f'{name} must be a finite real number')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number') from None
    if not np.isfinite(v):
        raise ValueError(f'{name} must be a finite real number')
    return v


def _uniform_m2(lo: float, hi: float) -> float:
    """(lo^2 + lo hi + hi^2)/3 term by term, lo (lo/3) + lo (hi/3) + hi (hi/3):
    every term and partial sum is at most the value (0 <= lo <= hi), so it is
    inf only when the value is not representable (to rounding at the edge)."""
    return lo*(lo/3.0) + lo*(hi/3.0) + hi*(hi/3.0)


def _amplitude_law(amplitudes) -> tuple[tuple, float]:
    """('uniform', lo, hi) with 0 <= lo <= hi finite, or a constant >= 0;
    returns the law and its second moment m2: a*a, or _uniform_m2(lo, hi).
    m2 is inf only when it is not representable (e.g. a constant above
    sqrt(DBL_MAX) ~ 1.34e154)."""
    if isinstance(amplitudes, (tuple, list)):
        if len(amplitudes) != 3 or not isinstance(amplitudes[0], str) \
                or amplitudes[0] != 'uniform':
            raise ValueError("amplitudes must be ('uniform', lo, hi) or a constant float")
        lo = _real_scalar(amplitudes[1], 'the lower amplitude bound')
        hi = _real_scalar(amplitudes[2], 'the upper amplitude bound')
        if lo < 0 or hi < 0:
            raise ValueError('amplitudes must be nonnegative')
        if lo > hi:
            raise ValueError(f'amplitude bounds reversed: lo = {lo} > hi = {hi}')
        return ('uniform', lo, hi), _uniform_m2(lo, hi)
    a = _real_scalar(amplitudes, "amplitudes (('uniform', lo, hi) or a constant)")
    if a < 0:
        raise ValueError('a constant amplitude must be nonnegative')
    return ('constant', a), a*a


def _campbell_factor(H: np.ndarray, nu: float, law: tuple) -> np.ndarray:
    """g = sqrt(2 rate m2) H (|B|, D), so that g g^H = 2 rate m2 H H^H, in
    scaled real arithmetic (np.frexp, np.ldexp: exact powers of two):
    r = sqrt(m2) is a for the constant law and, for the uniform law,
    sqrt(_uniform_m2(lo 2^-h, hi 2^-h)) 2^h with hi = h_m 2^h; the real scale
    c = sqrt(2 rate) r is kept as c_m 2^e, c_m in [1/2, 1) (rate = n_m 2^n_e
    with n_e made even, so that sqrt(2 rate) = sqrt(2 n_m) 2^(n_e/2)); then
    g = ldexp(c_m H, e), real and imaginary parts alike. Neither m2 nor c is
    formed as one double (either may exceed the largest double while c H does
    not), and |c_m H| <= |H|. Where every intermediate is a normal double
    this is (sqrt(2 rate) sqrt(m2)) H bit for bit. An entry of g is not
    finite only when |g_d|^2, a diagonal entry of the expected CSD, exceeds
    the largest double."""
    if law[0] == 'uniform':
        lo, hi = law[1], law[2]
        h_m, h_e = np.frexp(hi)                    # hi = h_m 2^h_e (0, 0 at hi = 0)
        m2_s = _uniform_m2(float(np.ldexp(lo, -int(h_e))), float(h_m))   # m2 4^-h_e
        r_m, r_e = np.frexp(float(np.sqrt(m2_s)))
        r_e = int(r_e) + int(h_e)                # r = r_m 2^r_e
    else:
        r_m, r_e = np.frexp(law[1])
        r_e = int(r_e)
    n_m, n_e = np.frexp(nu)                        # rate = n_m 2^n_e, n_m in [1/2, 1)
    n_m, n_e = float(n_m), int(n_e)
    if n_e % 2:
        n_m, n_e = 2.0*n_m, n_e - 1                # exact; n_m in [1/2, 2), n_e even
    c_m, c_e = np.frexp(float(np.sqrt(2.0*n_m))*float(r_m))
    e = n_e//2 + r_e + int(c_e)
    g = np.empty_like(H)
    g.real = np.ldexp(float(c_m)*H.real, e)
    g.imag = np.ldexp(float(c_m)*H.imag, e)
    return g


def poisson_void_train(H_band, rate, amplitudes, fs, N, band_hz, seed, *,
                       verified_band_hz=None, outside: str = 'refuse', unverified=None,
                       provenance=None) -> dict:
    """A Poisson train of voids: count ~ Poisson(rate T) arrivals t_n uniform
    on [0, T), amplitudes a_n iid (('uniform', lo, hi), 0 <= lo <= hi, or a
    constant), and the per-void transfer H_band (|B|, D) (the detector
    responses per unit void impulse, e.g. a field_csd rank1_factor at S_in =
    1, l = inf):

        X_d,j = fs H_d,j sum_n a_n exp(-i omega_j t_n) on B, 0 elsewhere,

    x = irfft(X, n=N). Its expected CSD on B is 2 rate m2 H H^H (Campbell;
    the mean sits at DC, which is excluded), m2 = E[a^2] ((lo^2 + lo hi +
    hi^2)/3 for the uniform law). Non-Gaussian and band-limited. Band, seed
    (draws: the count, then the times, then the amplitudes), flags and
    provenance as synthesize_csd.

    Returns x, X, H, count, times_s, amplitudes (drawn), amplitude_law, m2,
    rate_per_s, expected_csd (|B|, D, D) and the synthesize_csd fields. The
    expected CSD is built from its factor, g g^H with g = sqrt(2 rate m2) H
    in scaled real arithmetic (_campbell_factor): exactly Hermitian, and the
    product does not pass through m2, 2 rate m2 or H H^H, so none of them
    overflows first. The returned m2 is inf when a^2 (or the uniform second
    moment) exceeds the largest double; expected_csd can still be finite.
    H_band must be finite; x, X, H and expected_csd are checked finite
    before the return (ValueError naming each that is not: e.g. a finite but
    very large H_band or amplitude overflowing fs H A or its inverse FFT).
    expected_csd is refused only when an entry of 2 rate m2 H H^H is not
    representable. A bin whose sum A_j = sum_n a_n exp(-i omega_j t_n) is
    exactly zero (no arrival, or zero amplitudes) has X_d,j = 0 whatever
    fs H_d,j, also when fs |H_d,j| exceeds the largest double, while an
    overflow at a bin with A_j != 0 (count >= 1) is not restored and stays
    a limit (the train is refused). The drawn times and amplitudes are
    finite by construction."""
    fs, N, f, bins, f_band, flags = _setup(fs, N, band_hz, verified_band_hz, outside,
                                           unverified, provenance)
    nb = bins.size
    Ha = np.asarray(H_band)
    if Ha.ndim != 2 or Ha.shape[0] != nb or not Ha.shape[1]:
        raise ValueError(f'H_band must have shape ({nb}, D) for the band, got {Ha.shape}')
    H = _stack(Ha, Ha.shape, 'H_band')
    nu = _positive(rate, 'rate')
    law, m2 = _amplitude_law(amplitudes)
    rng, seed_record = _seed(seed)
    _refuse(flags, bins, f_band)
    T = N/fs
    count = int(rng.poisson(nu*T))
    t = rng.uniform(0.0, T, count)
    a = rng.uniform(law[1], law[2], count) if law[0] == 'uniform' else np.full(count, law[1])
    omega = spectra.TWO_PI*f_band
    A = np.zeros(nb, dtype=complex)
    step = max(1, _CHUNK//max(nb, 1))
    with np.errstate(over='ignore', invalid='ignore'):
        for i in range(0, count, step):
            A += np.exp(-1j*np.outer(omega, t[i:i+step]))@a[i:i+step]
        Xb = fs*H*A[:, None]
        Xb[(A == 0)[:, None] & ~np.isfinite(Xb)] = 0j
        X, x = _records(Xb, bins, N)
        g = _campbell_factor(H, nu, law)
        expected = np.einsum('bd,be->bde', g, g.conj())
    _finite_records('poisson_void_train', 'overflow in fs H sum_n a_n exp(-i omega t_n), '
                    '2 rate m2 H H^H or the inverse FFT, e.g. from a very large H_band or '
                    'amplitude',
                    x=x, X=X, H=H, expected_csd=expected)
    return _result(fs, N, band_hz, bins, f_band, flags, seed_record, provenance,
                   kind='poisson_void_train', x=x, X=X, H=H.copy(), n_channels=H.shape[1],
                   count=count, times_s=t, amplitudes=a, amplitude_law=law, m2=m2,
                   rate_per_s=nu, expected_csd=expected, largest_clipped_ratio=0.0,
                   definition=('X_d,j = fs H_d,j sum_n a_n exp(-i omega_j t_n) on B; '
                               'x = irfft(X, n=N); expected CSD 2 rate m2 H H^H'))


# ---------------------------------------------------------------------------
# estimator and its exact expectation
# ---------------------------------------------------------------------------

def _nperseg(nperseg, N: int) -> int:
    M = _int(nperseg, 'nperseg')
    if M < 2 or M % 2:
        raise ValueError(f'nperseg must be even and >= 2 (overlap M/2), not {M}')
    if M > N:
        raise ValueError(f'nperseg {M} exceeds the record length {N}')
    if N % M:
        raise ValueError(f'nperseg {M} does not divide N = {N}')
    return M


def welch_csd(x, fs, nperseg) -> dict:
    """The msrnoise-order Welch CSD estimate of records x (D, N) (real,
    finite): Hann window (periodic), nperseg = M samples, M/2 overlap, no
    detrending, density scaling, one-sided, per Hz:

        S_hat[:, i, j] = conj(scipy.signal.csd(x[i], x[j], fs=fs,
            window='hann', nperseg=M, noverlap=M//2, detrend=False,
            scaling='density', return_onesided=True)[1]),

    one call per pair, the diagonal included, so S_hat_ij estimates
    E[Y_i conj(Y_j)] (SciPy's csd(x, y) estimates E[conj(X) Y]). M must be
    even and divide N. Returns f_hz (M/2 + 1), S_hat (M/2 + 1, D, D), the
    window, overlap, segment count, the Hermitian residual max|S_hat -
    S_hat^H|/max|S_hat|, the scipy version and the conventions. S_hat is
    checked finite (ValueError otherwise: finite records near the largest
    double can overflow in the segment FFTs)."""
    fs = _positive(fs, 'fs')
    a = np.asarray(x)
    if np.iscomplexobj(a) or a.ndim != 2 or not all(a.shape):
        raise ValueError('x must be a nonempty real (D, N) array of records')
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError('x must be finite')
    D, N = a.shape
    M = _nperseg(nperseg, N)
    kw = dict(fs=fs, window=WINDOW, nperseg=M, noverlap=M//2, detrend=False,
              scaling='density', return_onesided=True)
    S = np.empty((M//2+1, D, D), dtype=complex)
    f_hz = None
    with np.errstate(over='ignore', invalid='ignore'):
        for i in range(D):
            for j in range(D):
                f_hz, p = scipy.signal.csd(a[i], a[j], **kw)
                S[:, i, j] = np.conj(p)
    _finite_records('welch_csd', 'overflow in scipy.signal.csd of very large records',
                    S_hat=S)
    scale = float(np.abs(S).max())
    herm = float(np.abs(S-S.conj().transpose(0, 2, 1)).max()/scale) if scale > 0 else 0.0
    return dict(f_hz=f_hz, S_hat=S, fs_hz=fs, N=N, nperseg=M, noverlap=M//2,
                n_segments=(N-M//2)//(M//2), window=(WINDOW, 'periodic'), detrend=False,
                scaling='density', one_sided=True, hermitian_residual=herm,
                scipy_version=scipy.__version__, conventions=conventions(),
                definition=('S_hat[:, i, j] = conj(scipy.signal.csd(x[i], x[j], ...)[1]) '
                            'per pair: S_hat_ij estimates E[Y_i conj(Y_j)]'))


def expected_welch(S_band, fs, N, nperseg, band_hz) -> dict:
    """The exact expectation of welch_csd for a record synthesized here from
    the band CSD S_band (|B|, D, D) (entries finite and of modulus at most
    b_D = DBL_MAX/(4D), then spectra.check_csd, as synthesize_csd), N/M
    integer: with P(m) = |sum_{n<M} w_n exp(-2 pi i n m/N)|^2 (w =
    scipy.signal.get_window('hann', M), periodic, zero-padded to N) and Sw2 =
    sum w_n^2,

        E[S_hat_de(f_k)] = c_k/(N Sw2) sum_{j in B} [S_de,j P(j - k N/M)
                           + conj(S_de,j) P(-j - k N/M)],

    indices mod N, k = 0..M/2, c_k = 1 for k = 1..M/2 - 1 and 1/2 at k = 0
    and M/2 (SciPy doubles only the inner one-sided bins). It contains the
    window leakage exactly. Returns f_hz (M/2 + 1), k, E (M/2 + 1, D, D) and
    the window record. E is checked finite (ValueError otherwise: entries
    near b_D summed over many bins can overflow)."""
    fs, N, f = _grid(fs, N)
    bins = _band_bins(fs, N, f, band_hz)
    S = _csd_band(S_band, bins.size, 'S_band')
    D = S.shape[1]
    M = _nperseg(nperseg, N)
    r = N//M
    w = scipy.signal.get_window(WINDOW, M)
    sw2 = float(np.sum(w*w))
    P = np.abs(np.fft.fft(w, n=N))**2
    k = np.arange(M//2+1)
    plus = P[(bins[None, :]-r*k[:, None]) % N]
    minus = P[(-bins[None, :]-r*k[:, None]) % N]
    s = S.reshape(bins.size, D*D)
    with np.errstate(over='ignore', invalid='ignore'):
        E = (plus@s+minus@s.conj())/(N*sw2)
        E[0] *= 0.5
        E[-1] *= 0.5
    _finite_records('expected_welch', 'overflow in the window-weighted sum over the band',
                    E=E)
    return dict(f_hz=np.fft.rfftfreq(M, d=1.0/fs), k=k, E=E.reshape(M//2+1, D, D),
                fs_hz=fs, N=N, nperseg=M, noverlap=M//2, window=(WINDOW, 'periodic'),
                Sw2=sw2, bins=bins.copy(), band_hz=tuple(float(b) for b in band_hz),
                conventions=conventions(),
                definition=('E[S_hat_de(f_k)] = c_k/(N Sw2) sum_{j in B} [S_de,j '
                            'P(j - k N/M) + conj(S_de,j) P(-j - k N/M)], c_k = 1 '
                            '(k = 1..M/2 - 1), 1/2 (k = 0, M/2)'))
