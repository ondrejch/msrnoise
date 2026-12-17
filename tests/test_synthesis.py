"""Gates Y1-Y9 (with Y1b and Y4b) and the readings C1-C4 of card
TASK-20261012-03 P3 (time-domain synthesis, msrnoise.synthesis), with the
P3 addendum of 2026-10-15 (section C) and the owner's answers of the same
day: OQ-22 (a), T-C stays at n = 512 with the default void and l = 20 cm,
synthesized with outside='flag', its 623 flags carried and asserted (C4);
OQ-21 (b), the flag extension is a later phase (no new noise_field flag is
tested here).

References, derived here and not read from the code under test or from the
implementer's or the planner's scripts:

* Y1b: the draws regenerated from the result's seed record by C2 in this
  module's own code (SeedSequence(entropy, spawn_key) -> PCG64; z =
  standard_normal((|B|, Q, 2)), xi = (z0 + i z1)/sqrt(2); modes: xi_q, then
  xi_e), the factor U diag(sqrt(max(lambda, 0))) of this module's own
  numpy.linalg.eigh per bin.
* Y2: Parseval for an irfft record with only bins 1..N/2 - 1 occupied,
  (1/N) x x^T = (2/N^2) sum_j Re(X_j X_j^H).
* Y3: E[(1/N) x x^T] = sum_{j in B} Re S_j df.
* Y4, Y4b, Y6: the exact expected Welch estimate written here from M4's
  model: with w_n = 0.5 - 0.5 cos(2 pi n/M) (periodic Hann, written here),
  Sw2 = 3M/8 (its closed form), r = N/M,

      E[S_hat_de(f_k)] = c_k/(N Sw2) sum_{j in B} [S_de,j P(k r - j)
                         + conj(S_de,j) P(k r + j)],

  c_k = 1 for k = 1..M/2 - 1 and 1/2 at k = 0 and M/2 (SciPy doubles only
  the inner one-sided bins), P(q) = |sum_{n<M} w_n exp(-2 pi i q n/N)|^2
  in CLOSED form: with the Dirichlet kernel, after removing the common
  phase exp(-i pi q (M - 1)/N),

      W(q) ~ sin(pi q/r) [1/(2 sin(pi q/N)) - exp(-i pi/M)/(4 sin(pi (q - r)/N))
                          - exp(+i pi/M)/(4 sin(pi (q + r)/N))],

  q taken in [-N/2, N/2), W(0) = M/2, |W(+-r)| = M/4 (checked against a
  40-digit mpmath sum at 19 q on both grids during the derivation: <= 3.7e-15
  of P(0)). Derivation: S_hat_de = (2/(fs Sw2)) mean_s F_d,s conj(F_e,s)
  (msrnoise order), F_d,s(k) the windowed segment DFT; with E[X_j X_j'^H]
  = (N fs/2) S_j delta_jj' and E[X_j X_j'^T] = 0 the segment offsets drop
  out. The quadrature-pair records of Y4b (xi = 1 and xi = i, whose mean
  Welch estimate is the expectation exactly) check both this formula and
  the module's.
* Y5b, Y5c: the circular cross-correlation irfft(conj(rfft(x_0)) rfft(x_1))
  (x_1 lags x_0 by tau when S_01 = S exp(+i omega tau), M4).
* Y7: Campbell's theorem for a Poisson count of mean nu T, arrivals uniform
  on [0, T) and iid amplitudes: E[X_j X_j'^H] = N fs nu m2 H_j H_j^H
  delta_jj' on B, so the CSD is 2 nu m2 H H^H; m2 = (lo^2 + lo hi + hi^2)/3
  for the uniform law; the train regenerated from its seed record (count,
  then times, then amplitudes) and X_d,j = fs H_d,j sum_n a_n (cos(omega_j
  t_n) - i sin(omega_j t_n)) summed here void by void.
* Sidak: t_crit = t_{R-1}^{-1}(1 - (1 - (1 - 1e-3)^(1/m))/2), checked
  against the addendum's derived bounds (4.0041, 5.8161, 5.3736, 6.8906).
* Y8 input checks (owner 2026-10-16, "Magnitude bound"): b_m = DBL_MAX/(4m)
  from exact rational arithmetic; the stated decision r = sqrt(x^2 + y^2) >
  b_m 2^-1021, x, y = parts x 2^-1021, in Python floats (math.sqrt); exact
  arithmetic (Fraction) with the stated rounding band b_m (1 -+ 2^-51); |z|
  rounded to the nearest double exactly (Fraction midpoints). The final
  check of the records: the non-finite fields predicted from records,
  trains and estimates regenerated here.

Statistical families (Y3, Y4, Y7, Y9): one per (gate, spectrum, kernel);
seeds SeedSequence(20261012).spawn(R), child r for record r; m the tests
left after exclusions; a Y4 entry is excluded where its seed standard
deviation is <= 1e-12 sqrt(E_dd E_ee) at that bin, and the exclusions are
listed in the failure message and in the report. No reseeding: a failure
here is a defect signal (stop for owner).

Default suite (about 1.5-2 min on a loaded owl at 4-6 threads; the
addendum's 20 s estimate did not include the module's per-bin input
checks, mainly spectra.check_csd, about 0.3 s for each of the 256 records
of T-A, T-B, the Y5c mirror and Y9 (b)): Y1, Y1b, Y2, Y3 and Y4 on T-A
and T-B, Y4b, Y5 (a, b, c), Y6 on T-A and T-B (reported), Y8, Y9 (a, b),
C1-C3, and small deterministic Poisson-train checks (regeneration from
the seed record, m2, expected_csd; the void sum over several chunks of the
phase matrix, with the module's chunk size lowered and with a train above
it). The input checks are also run over several chunks of bins, with the
module's check chunk lowered (decisions and the refused bin unchanged),
and the seed record's kernel reading over stand-in libraries (failures,
disagreement). The magnitude bound is checked at its edge for m = 1, 2, 3
and D != Q, in every input, in four memory layouts and, in two fresh
interpreters, at numpy's X86_V3 and baseline dispatch levels
(NPY_DISABLE_CPU_FEATURES, about 1 s each); the final check of the records
on overflowing finite inputs of every entry point. MSRNOISE_ST_P3_FULL=1
adds T-C (C4, Y1-Y4, Y6), Y7, Y9 (c) and 4000 random entries at the bound
over the layouts and dispatch levels (the whole module about 4.5 min per
kernel). MSRNOISE_ST_P3_REPORT=<path>
writes the reported values (Y6, the largest |t| per family, the
exclusions, the Y7 kurtosis and its Gaussian baseline, and this module's
own ctypes readings of numpy's OpenBLAS runtime core: here, in a fresh
interpreter without OPENBLAS_CORETYPE, and the forced value) to that JSON
file.

Judgment call (flagged for the verifier): a lower band edge in (0, fs/N) is
ACCEPTED when B starts at bin 1. C1 and M4 define the band by the selected
set B = {j : lo <= f_j <= hi}, which must be nonempty and inside {1, ...,
N/2 - 1}; no grid frequency lies in (0, fs/N), so such an edge selects
nothing outside [fs/N, fs/2) (Y8), and refusing it would make bin 1
unreachable wherever rfftfreq rounds f_1 below fs/N. Refused: lo <= 0 (DC)
and hi >= fs/2 (Nyquist). One test pins this
(test_y8_band_edges_open_point).
"""
from __future__ import annotations

import ast
import functools
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy
import scipy.signal
import scipy.stats

from msrnoise import spectra
from msrnoise import synthesis as sy

FULL = os.environ.get('MSRNOISE_ST_P3_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P3_FULL=1')
REPORT_PATH = os.environ.get('MSRNOISE_ST_P3_REPORT')

ROOT = Path(__file__).resolve().parents[1]
ENTROPY = 20261012
FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12

# T-A, T-B (fixed by the card)
TAU = 3.7e-3
FS_AB, N_AB, M_AB, R_AB = 2000.0, 2**14, 2**10, 64
# every bin 1..N/2 - 1: both edges are exactly the rfftfreq values on this grid
BAND_AB = (FS_AB/N_AB, FS_AB/2-FS_AB/N_AB)
# T-C, Y7, Y9 (c)
FS_C, N_C, M_C, R_C = 500.0, 2**16, 2**12, 32
BAND_C = (0.1/(2.0*np.pi), 30.0/(2.0*np.pi))
RATE_Y7 = 5.0
AMP_Y7 = ('uniform', 0.5, 1.5)

REPORT: dict = {}


@pytest.fixture(scope='module', autouse=True)
def _write_report():
    yield
    if REPORT_PATH:
        Path(REPORT_PATH).write_text(json.dumps(REPORT, indent=1, sort_keys=True,
                                                default=str))


# ===========================================================================
# references written here
# ===========================================================================

def spawn(R):
    return np.random.SeedSequence(ENTROPY).spawn(R)


def t_crit(R, m):
    """Sidak at family alpha 1e-3 over m two-sided t-tests, R - 1 dof."""
    p = -np.expm1(np.log1p(-FAMILY_ALPHA)/m)
    return float(scipy.stats.t.ppf(1.0-p/2.0, R-1))


def grid(fs, N):
    return np.fft.rfftfreq(N, d=1.0/fs)


def band_bins(fs, N, band):
    f = grid(fs, N)
    return np.flatnonzero((f >= band[0]) & (f <= band[1]))


def ta_parts(f_hz, sign=-1.0):
    om = 2.0*np.pi*f_hz
    one = np.ones_like(f_hz)
    s1 = 1.0/(1.0+(f_hz/50.0)**2)
    s2 = 0.5/(1.0+(f_hz/200.0)**2)
    k1 = np.stack([one+0j, np.exp(sign*1j*om*TAU), 0.3*one+0j], axis=1)
    k2 = np.tile(np.array([0.0, 0.2, 1.0], dtype=complex), (f_hz.size, 1))
    return s1, k1, s2, k2


def outer(a, b):
    return np.einsum('bi,bj->bij', a, b.conj())


def spectrum(name, f_hz):
    """T-A, T-B (k1 = (1, exp(-i omega tau), 0.3)) and the Y5c mirror T-B+
    (k1 = (1, exp(+i omega tau), 0.3)), one-sided per Hz, (F, 3, 3)."""
    sign = +1.0 if name == 'T-B+' else -1.0
    s1, k1, s2, k2 = ta_parts(f_hz, sign)
    S = s1[:, None, None]*outer(k1, k1)
    if name == 'T-A':
        S = S+s2[:, None, None]*outer(k2, k2)+np.diag([1e-3, 2e-3, 0.0])[None]
    return S


def hann_power(N, M):
    """P(q) = |sum_{n<M} w_n exp(-2 pi i q n/N)|^2 for q = 0..N-1, w the
    periodic Hann window, from the closed form in the module docstring."""
    r = N//M
    s = np.arange(-(N//2), N//2)
    a, t = np.divmod(s, r)
    sin_s = np.where(a % 2 == 0, 1.0, -1.0)*np.sin(np.pi*t/r)
    d0, dm, dp = (np.sin(np.pi*s/N), np.sin(np.pi*(s-r)/N), np.sin(np.pi*(s+r)/N))
    em, ep = np.exp(-1j*np.pi/M), np.exp(1j*np.pi/M)
    gen = (s != 0) & (s != r) & (s != -r)
    W = np.zeros(s.shape, dtype=complex)
    W[gen] = sin_s[gen]*(0.5/d0[gen]-0.25*em/dm[gen]-0.25*ep/dp[gen])
    W[s == 0] = 0.5*M
    W[s == r] = 0.25*M*em
    W[s == -r] = 0.25*M*ep
    out = np.empty(N)
    out[np.mod(s, N)] = np.abs(W)**2
    return out


@functools.lru_cache(maxsize=None)
def _hann_power_cached(N, M):
    return hann_power(N, M)


def own_expected_welch(S_band, bins, N, M):
    """(M/2 + 1, D, D): the exact expected msrnoise-order Welch estimate."""
    r = N//M
    P = _hann_power_cached(N, M)
    sw2 = 3.0*M/8.0
    k = np.arange(M//2+1)
    Pp = P[np.mod(k[:, None]*r-bins[None, :], N)]
    Pm = P[np.mod(k[:, None]*r+bins[None, :], N)]
    D = S_band.shape[1]
    s = S_band.reshape(bins.size, D*D)
    E = (Pp@s+Pm@s.conj())/(N*sw2)
    c = np.ones(M//2+1)
    c[0] = c[-1] = 0.5
    return (E*c[:, None]).reshape(M//2+1, D, D)


def own_factor(S):
    """Per bin: U diag(sqrt(max(lambda, 0))) of numpy.linalg.eigh(S_j), and
    the eigenvalues."""
    L = np.empty(S.shape, dtype=complex)
    lam = np.empty(S.shape[:2])
    for j, a in enumerate(S):
        lj, U = np.linalg.eigh(a)
        L[j] = U*np.sqrt(np.maximum(lj, 0.0))[None, :]
        lam[j] = lj
    return L, lam


def regen_rng(record):
    """C2: the generator rebuilt from the seed record (entropy, spawn key and
    pool size, as the record's reproduce line says)."""
    ss = np.random.SeedSequence(record['entropy'], spawn_key=tuple(record['spawn_key']),
                                pool_size=record['pool_size'])
    return np.random.Generator(np.random.PCG64(ss))


def regen_xi(rng, n_bins, Q):
    z = rng.standard_normal((n_bins, Q, 2))
    return (z[..., 0]+1j*z[..., 1])/np.sqrt(2.0)


def e_rel(x, ref) -> float:
    x, ref = np.asarray(x), np.asarray(ref)
    return float(np.abs(x-ref).max()/np.abs(ref).max())


def per_bin_rel(x, ref) -> float:
    """max over bins of max|x_j - ref_j| / max|ref_j|."""
    num = np.abs(x-ref).reshape(x.shape[0], -1).max(axis=1)
    den = np.abs(ref).reshape(ref.shape[0], -1).max(axis=1)
    return float((num/den).max())


def scipy_csd(xi, xj, fs, M):
    return scipy.signal.csd(xi, xj, fs=fs, window='hann', nperseg=M, noverlap=M//2,
                            detrend=False, scaling='density', return_onesided=True)


def y1_metrics(res, bins):
    x, X = res['x'], res['X']
    N = x.shape[1]
    outside = np.ones(N//2+1, dtype=bool)
    outside[bins] = False
    return dict(e_y1=e_rel(np.fft.rfft(x, axis=-1), X),
                real=bool(x.dtype == np.float64 and np.isrealobj(x)),
                zero_outside=bool(np.all(X[:, outside] == 0)),
                shape_ok=bool(X.shape == (x.shape[0], N//2+1)))


def y2_metric(x, X, bins):
    N = x.shape[1]
    C = x@x.T/N
    XB = X[:, bins]
    CX = (2.0/N**2)*np.real(XB@XB.conj().T)
    return e_rel(C, CX), C


def var_t(C, E):
    """Y3: upper triangle with the diagonal; C (R, D, D) record covariances."""
    R, D = C.shape[0], C.shape[1]
    iu = np.triu_indices(D)
    smp = C[:, iu[0], iu[1]]
    sd = smp.std(axis=0, ddof=1)
    t = (smp.mean(axis=0)-E[iu])/(sd/np.sqrt(R))
    return dict(t=t, m=t.size, tcrit=t_crit(R, t.size), max_abs_t=float(np.abs(t).max()))


def welch_t(Shat, E, ks):
    """Y4: Shat (R, K, D, D) seed estimates on the Welch bins ks, E (K, D, D)
    expectations; Re of the diagonal, Re and Im of the strict upper
    triangle; exclusions per entry (seed sd <= 1e-12 sqrt(E_dd E_ee))."""
    R, D = Shat.shape[0], Shat.shape[2]
    assert E.shape == Shat.shape[1:] and len(ks) == Shat.shape[1]
    edd = np.real(np.einsum('kdd->kd', E))
    cols, exp, thr, labels = [], [], [], []
    for d in range(D):
        cols.append(Shat[:, :, d, d].real)
        exp.append(E[:, d, d].real)
        thr.append(edd[:, d])
        labels += [(int(k), d, d, 're') for k in ks]
    for d in range(D):
        for e in range(d+1, D):
            g = np.sqrt(np.abs(edd[:, d]*edd[:, e]))
            for part, fn in (('re', np.real), ('im', np.imag)):
                cols.append(fn(Shat[:, :, d, e]))
                exp.append(fn(E[:, d, e]))
                thr.append(g)
                labels += [(int(k), d, e, part) for k in ks]
    smp = np.concatenate(cols, axis=1)
    exp = np.concatenate(exp)
    thr = np.concatenate(thr)
    sd = smp.std(axis=0, ddof=1)
    excl = sd <= EXCLUDE_RTOL*thr
    keep = ~excl
    t = (smp.mean(axis=0)[keep]-exp[keep])/(sd[keep]/np.sqrt(R))
    m = int(keep.sum())
    return dict(t=t, m=m, tcrit=t_crit(R, m), max_abs_t=float(np.abs(t).max()),
                excluded=[labels[i] for i in np.flatnonzero(excl)], n_tests=len(labels))


def welch_bins_in_band(fs, M, band):
    """Welch bins k = 1..M/2 - 1 with f_k = k fs/M inside the band."""
    fk = np.fft.rfftfreq(M, d=1.0/fs)
    k = np.arange(1, M//2)
    return k[(fk[k] >= band[0]) & (fk[k] <= band[1])]


def lag_peak(x0, x1):
    N = x0.size
    c = np.fft.irfft(np.conj(np.fft.rfft(x0))*np.fft.rfft(x1), n=N)
    i = int(np.argmax(c))
    return i if i <= N//2 else i-N


def report(key, value):
    REPORT[key] = value
    print(f'[report] {key}: {value}')


# ===========================================================================
# campaigns (one pass over the records of a spectrum, shared by its gates)
# ===========================================================================

def _y5a_record(x, fs, M, S_hat):
    """Y5a on one record: bitwise per pair, the diagonal included."""
    D = x.shape[0]
    for i in range(D):
        for j in range(D):
            ref = np.conj(scipy_csd(x[i], x[j], fs, M)[1])
            if not np.array_equal(S_hat[:, i, j], ref):
                return False
    return True


def csd_campaign(S_band, fs, N, M, band, R, *, y5a_records=None, lags=False, **kw):
    bins = band_bins(fs, N, band)
    ks = welch_bins_in_band(fs, M, band)
    scale = np.sqrt(N*fs/2.0)
    L_own, lam = own_factor(S_band)
    out = dict(bins=bins, ks=ks, e_y1=[], real=[], zero_outside=[], shape_ok=[],
               e_y1b_X=[], e_y1b_L=[], e_y1b_LL=[], e_y2=[], C=[], Shat=[], herm=[],
               y5a=[], lag=[], clipped=[], records=[])
    for r, ss in enumerate(spawn(R)):
        res = sy.synthesize_csd(S_band, fs, N, band, ss, **kw)
        assert np.array_equal(res['bins'], bins)
        for k, v in y1_metrics(res, bins).items():
            out[k].append(v)
        D = res['x'].shape[0]
        rec = res['seed_record']
        out['records'].append((rec['entropy'], tuple(rec['spawn_key'])))
        xi = regen_xi(regen_rng(rec), bins.size, D)
        Xref = scale*(res['L']@xi[..., None])[..., 0]
        out['e_y1b_X'].append(e_rel(res['X'][:, bins].T, Xref))
        out['e_y1b_L'].append(per_bin_rel(res['L'], L_own))
        LL = res['L']@res['L'].conj().transpose(0, 2, 1)
        out['e_y1b_LL'].append(per_bin_rel(LL, S_band))
        out['clipped'].append(res['largest_clipped_ratio'])
        e2, C = y2_metric(res['x'], res['X'], bins)
        out['e_y2'].append(e2)
        out['C'].append(C)
        W = sy.welch_csd(res['x'], fs, M)
        S_hat = W['S_hat']
        out['herm'].append(float(np.abs(S_hat-S_hat.conj().transpose(0, 2, 1)).max()
                                 / np.abs(S_hat).max()))
        if y5a_records is None or r < y5a_records:
            out['y5a'].append(_y5a_record(res['x'], fs, M, S_hat))
        out['Shat'].append(S_hat[ks])
        if lags:
            out['lag'].append(lag_peak(res['x'][0], res['x'][1]))
        if r == 0:
            out['first'] = {k: res[k] for k in ('flags', 'seed_record', 'clipping',
                                                'largest_clipped_ratio', 'conventions',
                                                'numpy_version', 'scipy_version', 'scale',
                                                'df_hz', 'T_s', 'n_bins', 'band_hz',
                                                'band_hz_actual', 'f_hz', 'omega_rad_s',
                                                'provenance')}
            out['first_welch'] = {k: W[k] for k in W if k != 'S_hat'}
    out['C'] = np.array(out['C'])
    out['Shat'] = np.array(out['Shat'])
    out['lam'] = lam
    out['E_var'] = np.real(S_band).sum(axis=0)*(fs/N)
    ew = sy.expected_welch(S_band, fs, N, M, band)
    out['ew'] = ew
    out['E_own'] = own_expected_welch(S_band, bins, N, M)
    return out


def modes_campaign(K, Sq, Se, fs, N, M, band, R, **kw):
    bins = band_bins(fs, N, band)
    ks = welch_bins_in_band(fs, M, band)
    scale = np.sqrt(N*fs/2.0)
    Lq_own, _ = own_factor(Sq)
    Le_own = None if Se is None else own_factor(Se)[0]
    out = dict(bins=bins, ks=ks, e_y1=[], real=[], zero_outside=[], shape_ok=[],
               e_y1_q=[], zero_outside_q=[], e_y1b_X=[], e_y1b_Xq=[], e_y1b_Xe=[],
               e_y1b_Lq=[], e_y1b_LLq=[], e_y1b_Le=[], e_y1b_LLe=[], e_y2=[], C=[],
               Shat=[], y5a=[])
    for r, ss in enumerate(spawn(R)):
        res = sy.synthesize_modes(K, Sq, Se, fs, N, band, ss, **kw)
        for k, v in y1_metrics(res, bins).items():
            out[k].append(v)
        q = y1_metrics(dict(x=res['x_q'], X=res['X_q']), bins)
        out['e_y1_q'].append(q['e_y1'])
        out['zero_outside_q'].append(q['zero_outside'])
        D, Q = K.shape[1], K.shape[2]
        rng = regen_rng(res['seed_record'])
        xq = regen_xi(rng, bins.size, Q)
        Xq = scale*(res['L_q']@xq[..., None])[..., 0]
        if Se is not None:
            xe = regen_xi(rng, bins.size, D)
            Xe = scale*(res['L_e']@xe[..., None])[..., 0]
            out['e_y1b_Xe'].append(e_rel(res['X_e'][:, bins].T, Xe))
            out['e_y1b_Le'].append(per_bin_rel(res['L_e'], Le_own))
            LLe = res['L_e']@res['L_e'].conj().transpose(0, 2, 1)
            out['e_y1b_LLe'].append(per_bin_rel(LLe, Se))
        else:
            Xe = 0.0
        Xy = (K@Xq[..., None])[..., 0]+Xe
        out['e_y1b_X'].append(e_rel(res['X'][:, bins].T, Xy))
        out['e_y1b_Xq'].append(e_rel(res['X_q'][:, bins].T, Xq))
        out['e_y1b_Lq'].append(per_bin_rel(res['L_q'], Lq_own))
        LLq = res['L_q']@res['L_q'].conj().transpose(0, 2, 1)
        out['e_y1b_LLq'].append(per_bin_rel(LLq, Sq))
        e2, C = y2_metric(res['x'], res['X'], bins)
        out['e_y2'].append(e2)
        out['C'].append(C)
        S_hat = sy.welch_csd(res['x'], fs, M)['S_hat']
        out['Shat'].append(S_hat[ks])
        if r == 0:
            out['first'] = res
    out['C'] = np.array(out['C'])
    out['Shat'] = np.array(out['Shat'])
    return out


@functools.lru_cache(maxsize=None)
def ab_set(name):
    f = grid(FS_AB, N_AB)
    bins = band_bins(FS_AB, N_AB, BAND_AB)
    S = spectrum(name, f[bins])
    return csd_campaign(S, FS_AB, N_AB, M_AB, BAND_AB, R_AB, lags=True) | dict(S=S)


@functools.lru_cache(maxsize=None)
def y9b_set():
    f = grid(FS_AB, N_AB)
    bins = band_bins(FS_AB, N_AB, BAND_AB)
    s1, k1, s2, k2 = ta_parts(f[bins])
    K = np.stack([k1, k2], axis=2)
    Sq = np.zeros((bins.size, 2, 2), dtype=complex)
    Sq[:, 0, 0], Sq[:, 1, 1] = s1, s2
    Se = np.tile(np.diag([1e-3, 2e-3, 0.0]).astype(complex), (bins.size, 1, 1))
    return modes_campaign(K, Sq, Se, FS_AB, N_AB, M_AB, BAND_AB, R_AB) | dict(K=K, Sq=Sq,
                                                                              Se=Se)


# ===========================================================================
# the Sidak bound and the reference formulas themselves
# ===========================================================================

def test_t_crit_matches_the_addendum_bounds():
    """The Sidak bound written here reproduces the addendum's derived bounds
    (Y3 reading): R = 64, m = 6 -> 4.0041, m = 4599 -> 5.8161; R = 32, m =
    136 -> 5.3736, m = 9984 -> 6.8906."""
    for R, m, bound in ((64, 6, 4.0041), (64, 4599, 5.8161), (32, 136, 5.3736),
                        (32, 9984, 6.8906)):
        assert round(t_crit(R, m), 4) == bound


def test_own_hann_power_against_the_direct_sum():
    """The closed-form window power written here against a direct float sum
    at 40 q (both grids), within 1e-13 of P(0); P is 0 exactly at the
    nonzero multiples of r beyond the first sidelobe pair."""
    for N, M in ((N_AB, M_AB), (N_C, M_C)):
        P = hann_power(N, M)
        n = np.arange(M)
        w = 0.5-0.5*np.cos(2.0*np.pi*n/M)
        r = N//M
        qs = [0, 1, 2, 3, r-1, r, r+1, 2*r, 3*r+5, 101, N//4+3, N//2-1, N//2, N//2+1,
              N-1, N-r-1, N-r, N-r+1, N-2, N-2*r]
        qs += list(np.random.default_rng(5).integers(0, N, 20))
        for q in qs:
            direct = abs(np.sum(w*np.exp(-2j*np.pi*((int(q)*n) % N)/N)))**2
            assert abs(P[q]-direct) <= 1e-13*(M/2)**2, (N, q, P[q], direct)
        assert np.all(P[np.arange(2, N//r-1)*r] == 0.0)


# ===========================================================================
# C1 API and imports
# ===========================================================================

def _params(fn):
    sig = inspect.signature(fn)
    pos = [p.name for p in sig.parameters.values()
           if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    kwo = {p.name: p.default for p in sig.parameters.values() if p.kind == p.KEYWORD_ONLY}
    return pos, kwo


def test_c1_api_signatures():
    """C1: positional names and the keywords verified_band_hz=None,
    outside='refuse', unverified=None (and C3's provenance=None) on the
    three synthesis functions; welch_csd(x, fs, nperseg); expected_welch(
    S_band, fs, N, nperseg, band_hz); fft_grid(fs, N)."""
    kw = dict(verified_band_hz=None, outside='refuse', unverified=None, provenance=None)
    pos, kwo = _params(sy.synthesize_csd)
    # card TASK-20261012-03 P6d amendment 4 (OQ-67 (a)): synthesize_csd gains the
    # keyword-only factor, default 'eigh' (retargeted from the C1 list above)
    assert pos == ['S_band', 'fs', 'N', 'band_hz', 'seed'] and kwo == dict(kw, factor='eigh')
    assert sy.FACTORS == ('eigh', 'cholesky')
    pos, kwo = _params(sy.synthesize_modes)
    assert pos == ['K_band', 'Sq_band', 'Se_band', 'fs', 'N', 'band_hz', 'seed']
    assert kwo == kw
    pos, kwo = _params(sy.poisson_void_train)
    assert pos == ['H_band', 'rate', 'amplitudes', 'fs', 'N', 'band_hz', 'seed']
    assert kwo == kw
    assert _params(sy.welch_csd) == (['x', 'fs', 'nperseg'], {})
    assert _params(sy.expected_welch) == (['S_band', 'fs', 'N', 'nperseg', 'band_hz'], {})
    assert _params(sy.fft_grid) == (['fs', 'N'], {})


def test_c1_imports_numpy_scipy_signal_spectra_only():
    """C1: synthesis.py imports numpy, scipy.signal and spectra only (AST),
    plus the standard-library ctypes (owner, 2026-10-16, a post-results
    change of C1: only to read scipy-openblas's runtime core name for the
    seed record); no other msrnoise module and no solver module."""
    tree = ast.parse(Path(sy.__file__).read_text())
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.module == '__future__':
                continue
            base = ('.'*node.level)+(node.module or '')
            seen |= {f'{base}:{a.name}' for a in node.names}
    assert seen <= {'numpy', 'scipy.signal', '.:spectra', 'msrnoise:spectra', 'ctypes'}, seen


def test_y8_fresh_interpreter_loads_no_solver():
    """Y8: importing msrnoise.synthesis in a fresh interpreter loads no
    msrnoise.flowing, msrnoise.noise_sim or msrnoise.noise_field (and it is
    this tree's module)."""
    code = ('import json, sys, msrnoise.synthesis as s; '
            "print(json.dumps([s.__file__, sorted(m for m in sys.modules "
            "if m.startswith('msrnoise'))]))")
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         env=env, check=True)
    path, mods = json.loads(out.stdout.strip().splitlines()[-1])
    assert Path(path).resolve() == Path(sy.__file__).resolve()
    for bad in ('msrnoise.flowing', 'msrnoise.noise_sim', 'msrnoise.noise_field'):
        assert bad not in mods, mods


def test_fft_grid():
    """fft_grid: f_hz = rfftfreq(N, 1/fs) (DC to Nyquist), omega = 2 pi f,
    df = fs/N, T = N/fs, dt = 1/fs; odd N refused."""
    g = sy.fft_grid(FS_AB, N_AB)
    assert np.array_equal(g['f_hz'], grid(FS_AB, N_AB))
    assert np.array_equal(g['omega_rad_s'], 2.0*np.pi*grid(FS_AB, N_AB))
    assert g['df_hz'] == FS_AB/N_AB and g['T_s'] == N_AB/FS_AB and g['dt_s'] == 1/FS_AB
    assert g['N'] == N_AB and g['f_hz'].size == N_AB//2+1
    with pytest.raises(ValueError):
        sy.fft_grid(FS_AB, N_AB+1)


# ===========================================================================
# Y1, Y1b, Y2 on T-A and T-B
# ===========================================================================

@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y1_identity(name):
    """Y1 (gate): per record, e(rfft(x), X) <= 1e-13 over every bin, x real
    float64 (D, N), X exactly 0 outside B (DC and Nyquist included)."""
    c = ab_set(name)
    assert all(c['real']) and all(c['zero_outside']) and all(c['shape_ok'])
    assert max(c['e_y1']) <= 1e-13, max(c['e_y1'])
    report(f'Y1 {name} max e', max(c['e_y1']))


@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y1b_regeneration(name):
    """Y1b (gate): from each result's seed record (entropy 20261012, spawn
    key [r]) the draws regenerated here give X_j = sqrt(N fs/2) L_j xi_j on B
    within 1e-13 (abs-max over the record), with L the returned factor; L_j
    against this module's eigh factor within 1e-13 and L_j L_j^H against S_j
    within 1e-13, per bin."""
    c = ab_set(name)
    assert c['records'] == [(ENTROPY, (r,)) for r in range(R_AB)]
    for key in ('e_y1b_X', 'e_y1b_L', 'e_y1b_LL'):
        assert max(c[key]) <= 1e-13, (key, max(c[key]))
    report(f'Y1b {name} max e (X, L, LL^H)',
           [max(c['e_y1b_X']), max(c['e_y1b_L']), max(c['e_y1b_LL'])])


@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y2_parseval(name):
    """Y2 (gate): e((1/N) x x^T, (2/N^2) sum_j Re X_j X_j^H) <= 1e-12 for
    every record."""
    c = ab_set(name)
    assert max(c['e_y2']) <= 1e-12, max(c['e_y2'])
    report(f'Y2 {name} max e', max(c['e_y2']))


def test_clipping_record_t_b():
    """C2 record on T-B (rank 1, singular at every bin): the largest clipped
    |lambda|/lambda_max equals this module's own eigh over the bins with
    lambda_min < 0, and the clipped bin and count agree; T-A (positive
    definite) clips nothing (0)."""
    c = ab_set('T-B')
    lam = c['lam']
    neg = lam[:, 0] < 0
    assert neg.any()
    ratio = np.where(neg, -lam[:, 0]/lam[:, -1], 0.0)
    rec = c['first']['clipping']
    assert rec['largest_clipped_ratio'] == pytest.approx(ratio.max(), rel=1e-12, abs=0)
    assert c['first']['largest_clipped_ratio'] == rec['largest_clipped_ratio']
    assert rec['n_bins_clipped'] == int(neg.sum())
    assert rec['largest_clipped_bin'] == int(c['bins'][np.argmax(ratio)])
    assert all(v == c['first']['largest_clipped_ratio'] for v in c['clipped'])
    assert ab_set('T-A')['first']['largest_clipped_ratio'] == 0.0
    report('T-B largest clipped ratio', rec['largest_clipped_ratio'])


# ===========================================================================
# Y3, Y4 on T-A and T-B; expected_welch against the formula written here
# ===========================================================================

@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y3_variance(name):
    """Y3 (gate): seed means of (1/N) x x^T against sum_{j in B} Re S_j df,
    upper triangle with the diagonal (m = 6), Sidak, max |t| <= t_crit
    (4.0041 at R = 64)."""
    c = ab_set(name)
    v = var_t(c['C'], c['E_var'])
    assert v['m'] == 6 and round(v['tcrit'], 4) == 4.0041
    report(f'Y3 {name} max|t| (t_crit)', [v['max_abs_t'], v['tcrit']])
    assert v['max_abs_t'] <= v['tcrit'], v


@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_expected_welch_against_own_formula(name):
    """expected_welch (module) against the closed-form expectation written
    here, every Welch bin k = 0..M/2: e <= 1e-12 (abs-max over the whole
    array); its record: k = 0..M/2, f_hz = rfftfreq(M, 1/fs), the window
    ('hann', periodic), Sw2 = 3M/8 to roundoff."""
    c = ab_set(name)
    ew = c['ew']
    assert ew['E'].shape == (M_AB//2+1, 3, 3)
    assert np.array_equal(ew['k'], np.arange(M_AB//2+1))
    assert np.array_equal(ew['f_hz'], np.fft.rfftfreq(M_AB, 1.0/FS_AB))
    assert tuple(ew['window']) == ('hann', 'periodic')
    assert ew['Sw2'] == pytest.approx(3.0*M_AB/8.0, rel=1e-14)
    e = e_rel(ew['E'], c['E_own'])
    report(f'expected_welch vs own {name}', e)
    assert e <= 1e-12, e


@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y4_welch(name):
    """Y4 (gate): seed means of welch_csd against expected_welch on k =
    1..M/2 - 1 (all 511 in the band): Re of the diagonal, Re and Im of the
    strict upper triangle, entries with seed sd <= 1e-12 sqrt(E_dd E_ee)
    excluded and listed, Sidak at the actual m, max |t| <= t_crit. T-A is
    positive definite, so nothing is excluded there (m = 4599, 5.8161)."""
    c = ab_set(name)
    assert np.array_equal(c['ks'], np.arange(1, M_AB//2))
    v = welch_t(c['Shat'], c['ew']['E'][c['ks']], c['ks'])
    if name == 'T-A':
        assert v['excluded'] == [] and v['m'] == 4599 and round(v['tcrit'], 4) == 5.8161
    report(f'Y4 {name} max|t| (t_crit, m, n excluded)',
           [v['max_abs_t'], v['tcrit'], v['m'], len(v['excluded'])])
    REPORT[f'Y4 {name} exclusions'] = v['excluded']
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'],
                                          v['excluded'][:20])


@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y6_leakage_reported(name):
    """Y6 (reported, not gated): e(expected_welch, S) over the Welch bins
    with f_k >= 10 fs/M in the band, S analytic at f_k."""
    c = ab_set(name)
    fk = np.fft.rfftfreq(M_AB, 1.0/FS_AB)
    ks = c['ks'][fk[c['ks']] >= 10*FS_AB/M_AB]
    S = spectrum(name, fk[ks])
    e = e_rel(c['ew']['E'][ks], S)
    report(f'Y6 {name}', e)
    assert np.isfinite(e)


# ===========================================================================
# Y4b: the expected Welch against quadrature-pair records
# ===========================================================================

def _j0_list(N, M):
    r = N//M
    return (1, 2, r//2, r-1, r, r+1, 5*r+r//2, N//4+3, N//2-r//2, N//2-1)


@pytest.mark.parametrize('fs,N,M', ((FS_AB, N_AB, M_AB), (FS_C, N_C, M_C)),
                         ids=('T-A-grid', 'T-C-grid'))
def test_y4b_expected_welch_exact(fs, N, M):
    """Y4b (gate): expected_welch against the mean welch_csd of the
    single-bin quadrature-pair records X_j0 = sqrt(N fs/2) L xi, xi in {1,
    i}, zero elsewhere (D = 2, rank 1, L = (1, 0.6 exp(-0.7 i))^T, so S_01 =
    0.6 exp(0.7 i)), at j0 in {1, 2, N/(2M), N/M - 1, N/M, N/M + 1, 5N/M +
    N/(2M), N/4 + 3, N/2 - N/(2M), N/2 - 1}: e <= 1e-12 over every Welch bin
    k = 0..M/2 (k = 0 and M/2 at half M4's sum); this module's formula
    against the same mean within 1e-12."""
    f = grid(fs, N)
    v = np.array([1.0, 0.6*np.exp(-0.7j)])
    S0 = np.outer(v, v.conj())[None]
    assert S0[0, 0, 1] == pytest.approx(0.6*np.exp(0.7j), rel=1e-15)
    worst, worst_own = 0.0, 0.0
    for j0 in _j0_list(N, M):
        mean = 0.0
        for xi in (1.0, 1.0j):
            X = np.zeros((2, N//2+1), dtype=complex)
            X[:, j0] = np.sqrt(N*fs/2.0)*v*xi
            x = np.fft.irfft(X, n=N, axis=-1)
            mean = mean+0.5*sy.welch_csd(x, fs, M)['S_hat']
        band = (f[j0], f[j0])
        ew = sy.expected_welch(S0, fs, N, M, band)
        assert np.array_equal(ew['bins'], [j0])
        assert ew['E'].shape == (M//2+1, 2, 2)
        e = e_rel(ew['E'], mean)
        e_own = e_rel(own_expected_welch(S0, np.array([j0]), N, M), mean)
        worst, worst_own = max(worst, e), max(worst_own, e_own)
        assert e <= 1e-12, (j0, e)
        assert e_own <= 1e-12, (j0, e_own)
    report(f'Y4b grid N={N} worst e (module, own)', [worst, worst_own])


# ===========================================================================
# Y5: conventions
# ===========================================================================

@pytest.mark.parametrize('name', ('T-A', 'T-B'))
def test_y5a_estimator_order(name):
    """Y5a (gate): welch_csd(x)[:, i, j] equals conj(scipy.signal.csd(x_i,
    x_j, fs, window='hann', nperseg=M, noverlap=M/2, detrend=False,
    scaling='density', return_onesided=True)[1]) bitwise for every (i, j),
    the diagonal included, in every record; S_hat Hermitian within 1e-14
    (abs-max); the record: window ('hann', periodic), overlap M/2, 2N/M - 1
    segments, f_hz = rfftfreq(M, 1/fs), the scipy version."""
    c = ab_set(name)
    assert len(c['y5a']) == R_AB and all(c['y5a'])
    report(f'Y5a {name} Hermitian residual max', max(c['herm']))
    assert max(c['herm']) <= 1e-14, max(c['herm'])
    w = c['first_welch']
    assert tuple(w['window']) == ('hann', 'periodic')
    assert w['noverlap'] == M_AB//2 and w['nperseg'] == M_AB
    assert w['n_segments'] == 2*N_AB//M_AB-1
    assert w['scipy_version'] == scipy.__version__
    assert np.array_equal(w['f_hz'], scipy_csd(np.zeros(N_AB), np.zeros(N_AB), FS_AB,
                                               M_AB)[0])


def test_y5a_lower_triangle_is_not_the_conjugate_of_the_upper():
    """Y5a reading (fact B1): on T-A's first record conj(csd(x_i, x_j)) is not
    bitwise csd(x_j, x_i) for some pair, so an estimator that fills one
    triangle from the other (or calls csd(x_j, x_i)) is visible to Y5a."""
    f = grid(FS_AB, N_AB)
    bins = band_bins(FS_AB, N_AB, BAND_AB)
    x = sy.synthesize_csd(spectrum('T-A', f[bins]), FS_AB, N_AB, BAND_AB,
                          spawn(1)[0])['x']
    differ = 0
    for i in range(3):
        for j in range(3):
            a = np.conj(scipy_csd(x[i], x[j], FS_AB, M_AB)[1])
            b = scipy_csd(x[j], x[i], FS_AB, M_AB)[1]
            differ += int(not np.array_equal(a, b))
    assert differ > 0


def test_y5b_lag():
    """Y5b (gate): on T-B (S_01 = s1 exp(+i omega tau)) the circular
    cross-correlation of (x_0, x_1) peaks at lag +7 samples (tau fs = 7.4;
    x_1 lags) in each of the 64 records."""
    c = ab_set('T-B')
    assert c['lag'] == [7]*R_AB, c['lag']


def test_y5c_mirror_lag():
    """Y5c (gate): T-B with k1 = (1, exp(+i omega tau), 0.3) and the same
    seeds makes x_1 lead: lag -7 in each record."""
    f = grid(FS_AB, N_AB)
    bins = band_bins(FS_AB, N_AB, BAND_AB)
    S = spectrum('T-B+', f[bins])
    lags = [lag_peak(*sy.synthesize_csd(S, FS_AB, N_AB, BAND_AB, ss)['x'][:2])
            for ss in spawn(R_AB)]
    assert lags == [-7]*R_AB, lags


# ===========================================================================
# Y9 (a, b): the two-stage route on T-A
# ===========================================================================

def test_y9a_modes_identity_and_regeneration():
    """Y9 (a) (gate): Y1 and Y1b for synthesize_modes (T-A as K = [k1, k2],
    Sq = diag(s1, s2), Se = diag(1e-3, 2e-3, 0)): rfft(x) = X and rfft(x_q)
    = X_q within 1e-13, zero outside B, x real; from the seed record xi_q (Q
    = 2) and then xi_e (Q = D = 3): X_q = sqrt(N fs/2) L_q xi_q, X_e =
    sqrt(N fs/2) L_e xi_e and X_y = K X_q + X_e within 1e-13; L_q, L_e
    against this module's eigh factors and L L^H against Sq, Se within 1e-13
    per bin."""
    c = y9b_set()
    assert all(c['real']) and all(c['zero_outside']) and all(c['zero_outside_q'])
    for key in ('e_y1', 'e_y1_q', 'e_y1b_X', 'e_y1b_Xq', 'e_y1b_Xe', 'e_y1b_Lq',
                'e_y1b_LLq', 'e_y1b_Le', 'e_y1b_LLe'):
        assert len(c[key]) == R_AB and max(c[key]) <= 1e-13, (key, max(c[key]))
    assert max(c['e_y2']) <= 1e-12, max(c['e_y2'])
    report('Y9a max e (X_y, X_q, X_e)', [max(c['e_y1b_X']), max(c['e_y1b_Xq']),
                                         max(c['e_y1b_Xe'])])


def test_y9a_modes_result_fields():
    """synthesize_modes' result: expected_csd = K Sq K^H + Se within 1e-14
    (abs-max) and exactly Hermitian (its Hermitian part); K carried; X_e and
    L_e present with Se given; the detector-noise flag; the largest clipped
    ratio the larger of the two factors' (0 here: Sq and Se diagonal >= 0)."""
    c = y9b_set()
    res = c['first']
    K, Sq, Se = c['K'], c['Sq'], c['Se']
    ref = K@Sq@K.conj().transpose(0, 2, 1)+Se
    E = res['expected_csd']
    assert e_rel(E, ref) <= 1e-14
    assert np.array_equal(E, E.conj().transpose(0, 2, 1))
    assert np.array_equal(res['K'], K)
    assert res['X_e'] is not None and res['L_e'] is not None
    assert res['n_modes'] == 2 and res['n_channels'] == 3
    assert res['largest_clipped_ratio'] == 0.0
    assert res['x_q'].shape == (2, N_AB) and res['X_q'].shape == (2, N_AB//2+1)


def test_y9a_modes_without_detector_noise():
    """Se_band = None: X_e = 0 (None), X_y = K X_q from xi_q alone (within
    1e-13), expected_csd = K Sq K^H, exactly Hermitian."""
    fs, N, band = 1000.0, 1000, (5.0, 120.0)
    bins = band_bins(fs, N, band)
    f = grid(fs, N)[bins]
    K = np.stack([np.stack([1.0/(1+1j*f/30.0), np.exp(-2j*np.pi*f*0.004)], axis=1),
                  np.stack([0.3+0*f, 0.5j/(1+1j*f/60.0)], axis=1)], axis=2)
    Sq = np.zeros((bins.size, 2, 2), dtype=complex)
    Sq[:, 0, 0], Sq[:, 1, 1] = 1.0/(1.0+(f/40.0)**2), 0.2
    Sq[:, 0, 1] = 0.1*np.exp(0.3j)
    Sq[:, 1, 0] = 0.1*np.exp(-0.3j)
    res = sy.synthesize_modes(K, Sq, None, fs, N, band, spawn(3)[2])
    assert res['X_e'] is None and res['L_e'] is None
    xq = regen_xi(regen_rng(res['seed_record']), bins.size, 2)
    Xq = np.sqrt(N*fs/2.0)*(res['L_q']@xq[..., None])[..., 0]
    assert e_rel(res['X'][:, bins].T, (K@Xq[..., None])[..., 0]) <= 1e-13
    ref = K@Sq@K.conj().transpose(0, 2, 1)
    assert e_rel(res['expected_csd'], ref) <= 1e-14
    E = res['expected_csd']
    assert np.array_equal(E, E.conj().transpose(0, 2, 1))


def test_y9b_modes_statistics():
    """Y9 (b) (gate): the two-stage records of T-A (same seeds as T-A, R =
    64): Y3 against sum Re S df of T-A (m = 6, 4.0041) and Y4 against T-A's
    expected_welch (m = 4599, 5.8161)."""
    c = y9b_set()
    ta = ab_set('T-A')
    v3 = var_t(c['C'], ta['E_var'])
    v4 = welch_t(c['Shat'], ta['ew']['E'][ta['ks']], ta['ks'])
    assert v4['excluded'] == [] and v4['m'] == 4599
    report('Y9b Y3 max|t| (t_crit)', [v3['max_abs_t'], v3['tcrit']])
    report('Y9b Y4 max|t| (t_crit, m)', [v4['max_abs_t'], v4['tcrit'], v4['m']])
    assert v3['max_abs_t'] <= v3['tcrit'], v3
    assert v4['max_abs_t'] <= v4['tcrit'], (v4['max_abs_t'], v4['tcrit'])


# ===========================================================================
# C2, C3: square roots, draws, seeds, flags and records
# ===========================================================================

def small_case(D=2, fs=500.0, N=1000, band=(2.5, 40.0)):
    """A small CSD on df = 0.5 Hz: bins 5..80."""
    bins = band_bins(fs, N, band)
    f = grid(fs, N)[bins]
    s = 1.0/(1.0+(f/20.0)**2)
    k = np.stack([np.ones_like(f)+0j]+[0.5*np.exp(-2j*np.pi*f*0.01*(d+1))
                                       for d in range(D-1)], axis=1)
    S = s[:, None, None]*outer(k, k)+0.01*np.eye(D)[None]
    return S, fs, N, band, bins


def test_c2_constant_equals_noise_field():
    """C2: the Sq rule constant equals noise_field.COVARIANCE_PSD_RTOL."""
    from msrnoise import noise_field
    assert sy.COVARIANCE_PSD_RTOL == noise_field.COVARIANCE_PSD_RTOL == 1e-12


def _ones_minus(n, c):
    """ones(n, n) - c u u^T, u = (1, -1, 0, ...)/sqrt(2): eigenvalues n, 0
    (n - 2 times), -c; max|entry| about 1."""
    a = np.ones((n, n))
    a[0, 0] -= 0.5*c
    a[1, 1] -= 0.5*c
    a[0, 1] += 0.5*c
    a[1, 0] += 0.5*c
    return a.astype(complex)


def test_c2_sq_rule_is_scale_invariant():
    """C2: Sq_band (any Q) is judged by smallest >= -1e-12 x largest
    eigenvalue: Q = 4 all-ones minus 2e-12 u u^T (smallest -2e-12, largest
    4: 2x inside) is accepted, minus 8e-12 (2x outside) refused, although
    the first is 2x outside check_csd's max|S| rule (S_band and Se_band are
    judged by check_csd: the same matrix there is refused)."""
    fs, N, band = 1000.0, 1000, (10.0, 12.0)
    nb = band_bins(fs, N, band).size
    ok = np.tile(_ones_minus(4, 2e-12), (nb, 1, 1))
    bad = np.tile(_ones_minus(4, 8e-12), (nb, 1, 1))
    assert np.linalg.eigvalsh(ok[0])[0] == pytest.approx(-2e-12, rel=1e-3)
    assert np.linalg.eigvalsh(bad[0])[0] == pytest.approx(-8e-12, rel=1e-3)
    K = np.tile(np.eye(4, dtype=complex), (nb, 1, 1))
    res = sy.synthesize_modes(K, ok, None, fs, N, band, 7)
    assert res['clipping_q']['largest_clipped_ratio'] == pytest.approx(0.5e-12, rel=1e-3)
    with pytest.raises(ValueError, match='Sq_band'):
        sy.synthesize_modes(K, bad, None, fs, N, band, 7)
    # the same accepted matrix as S_band or Se_band: check_csd refuses it
    with pytest.raises(ValueError, match='semidefinite'):
        sy.synthesize_csd(ok, fs, N, band, 7)
    with pytest.raises(ValueError, match='semidefinite'):
        sy.expected_welch(ok, fs, N, 100, band)
    with pytest.raises(ValueError, match='semidefinite'):
        sy.synthesize_modes(K, np.tile(np.eye(4, dtype=complex), (nb, 1, 1)), ok, fs, N,
                            band, 7)


def test_c2_sq_rule_per_bin_on_mixed_scales():
    """C2: the Sq rule is per bin, not over the band: on 8 bins scaled by
    1e8, 1e-8, 1, 1e8, 1e-8, 1e4, 1e-4 and 1, the all-ones Q = 4 matrix
    minus 2e-12 u u^T (smallest/largest -5e-13 in every bin) is accepted,
    its clipped ratio 5e-13; the same set with bin 1 (scale 1e-8) at minus
    8e-12 u u^T (ratio -2e-12, 2x outside its own bin's rule, far inside a
    rule scaled by the band's largest eigenvalue, 4e8) is refused, and so is
    bin 1 made non-Hermitian by 1e-15 (1e-7 of its entries; inside a
    tolerance scaled by the band's max|Sq|) while bin 0 (scale 1e8) is
    non-Hermitian by 1e-6 (1e-14 of its entries) and accepted."""
    fs, N, band = 1000.0, 1000, (10.0, 17.0)
    nb = band_bins(fs, N, band).size
    assert nb == 8
    scale = np.array([1e8, 1e-8, 1.0, 1e8, 1e-8, 1e4, 1e-4, 1.0])
    ok = scale[:, None, None]*np.tile(_ones_minus(4, 2e-12), (nb, 1, 1))
    K = np.tile(np.eye(4, dtype=complex), (nb, 1, 1))
    res = sy.synthesize_modes(K, ok, None, fs, N, band, 7)
    assert res['clipping_q']['largest_clipped_ratio'] == pytest.approx(0.5e-12, rel=1e-3)
    assert res['clipping_q']['n_bins_clipped'] == nb
    bad = ok.copy()
    bad[1] = 1e-8*_ones_minus(4, 8e-12)
    with pytest.raises(ValueError, match='Sq_band.*semidefinite'):
        sy.synthesize_modes(K, bad, None, fs, N, band, 7)
    herm = ok.copy()
    herm[0, 0, 1] += 1e-6
    sy.synthesize_modes(K, herm, None, fs, N, band, 7)
    herm[1, 0, 1] += 1e-15
    with pytest.raises(ValueError, match='Sq_band.*Hermitian'):
        sy.synthesize_modes(K, herm, None, fs, N, band, 7)


def _own_sq_verdict(s):
    """C2's Sq rule judged bin by bin in band order, written here: per bin
    Hermitian to check_csd's tolerance (allclose(a, a^H, rtol=CSD_RTOL,
    atol=CSD_RTOL max|a|)), then smallest eigenvalue >= -1e-12 x the
    largest; returns (reason, band index) of the first failure, or None."""
    for k, a in enumerate(s):
        tol = spectra.CSD_RTOL*max(float(np.abs(a).max()), np.finfo(float).tiny)
        if not np.allclose(a, a.conj().T, rtol=spectra.CSD_RTOL, atol=tol):
            return 'Hermitian', k
        ev = np.linalg.eigvalsh(a)
        if ev[0] < -1e-12*ev[-1]:
            return 'semidefinite', k
    return None


@pytest.mark.parametrize('nonherm,nonpsd', (
    ((5,), (2,)), ((2,), (5,)), ((0,), (3,)), ((), (0, 7)), ((7,), ()), ((), (7,)),
    ((4,), (4,)), ((1, 6), (3, 6))))
def test_c2_sq_refusal_names_the_first_failing_bin(nonherm, nonpsd):
    """C2: Sq_band is refused at the first bin in band order that fails the
    rule, a bin's Hermitian test before its eigenvalue test (as
    _own_sq_verdict judges it), on the mixed-scale set of
    test_c2_sq_rule_per_bin_on_mixed_scales: the message names the reason
    and that band index, also when bin 0 or the last bin fails, and a
    non-Hermitian bin is not judged by its eigenvalues (bin 4 both)."""
    fs, N, band = 1000.0, 1000, (10.0, 17.0)
    nb = band_bins(fs, N, band).size
    scale = np.array([1e8, 1e-8, 1.0, 1e8, 1e-8, 1e4, 1e-4, 1.0])
    s = scale[:, None, None]*np.tile(_ones_minus(4, 2e-12), (nb, 1, 1))
    for k in nonpsd:
        s[k] = scale[k]*_ones_minus(4, 8e-12)
    for k in nonherm:
        s[k, 0, 1] += 1e-6*scale[k]
    want = _own_sq_verdict(s)
    first = min(nonherm+nonpsd)
    assert want == ('Hermitian' if first in nonherm else 'semidefinite', first)
    K = np.tile(np.eye(4, dtype=complex), (nb, 1, 1))
    with pytest.raises(ValueError, match=f'Sq_band.*{want[0]}') as exc:
        sy.synthesize_modes(K, s, None, fs, N, band, 7)
    m = re.search(r'band index (\d+)', str(exc.value))
    assert m and int(m.group(1)) == want[1], str(exc.value)


def test_c2_sq_zero_bin_is_accepted():
    """C2 (REV-abbb280-02): an all-zero Sq bin (the modes switched off there:
    smallest = largest = 0, and 0 >= -1e-12 x 0) is accepted, alone among
    nonzero bins and as the whole band; L_q and the mode records are exactly
    0 at such a bin, and an all-zero Sq without Se gives x exactly 0. The
    same zero bin in S_band and Se_band (check_csd) is accepted too."""
    fs, N, band = 1000.0, 1000, (10.0, 17.0)
    bins = band_bins(fs, N, band)
    nb = bins.size
    assert nb == 8
    K = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    scale = np.array([1e8, 1.0, 1e-8, 0.0, 1.0, 0.0, 1e-8, 1.0])
    base = np.array([[2.0, 1.0-0.5j], [1.0+0.5j, 2.0]])
    s = scale[:, None, None]*base
    assert np.all(s[[3, 5]] == 0)
    res = sy.synthesize_modes(K, s, None, fs, N, band, 7)
    for k in (3, 5):
        assert np.all(res['L_q'][k] == 0)
        assert np.all(res['X_q'][:, bins[k]] == 0) and np.all(res['X'][:, bins[k]] == 0)
    assert np.all(res['X_q'][:, bins[[0, 1, 2, 4, 6, 7]]] != 0)
    zero = np.zeros((nb, 2, 2), dtype=complex)
    res0 = sy.synthesize_modes(K, zero, None, fs, N, band, 7)
    assert np.all(res0['x'] == 0) and np.all(res0['x_q'] == 0)
    assert res0['clipping_q']['largest_clipped_ratio'] == 0.0
    sy.synthesize_csd(s, fs, N, band, 7)
    sy.synthesize_modes(K, np.tile(np.eye(2, dtype=complex), (nb, 1, 1)), s, fs, N, band, 7)


def test_c2_sq_hermitian_test_has_check_csd_rtol():
    """C2 (REV-abbb280-02): the Sq Hermitian test is check_csd's allclose per
    bin, |a - a^H| <= atol + rtol |a^H| entrywise with atol = 1e-12 max|a| of
    the bin and rtol = 1e-12, not atol alone. On c [[1, 1], [1, 1]] (c =
    1e8, 1, 1e-8 in three bins; |a^H| = max|a| there, so the bound is 2e-12
    c) a (0, 1) entry raised by 1.5e-12 c in all three bins is accepted
    (0.75 of the bound, 1.5x beyond atol alone), and raised by 3e-12 c in
    one of them (1.5x the bound) is refused as non-Hermitian at that band
    index. Margins checked here with this test's own arithmetic."""
    fs, N, band = 1000.0, 1000, (10.0, 12.0)
    nb = band_bins(fs, N, band).size
    assert nb == 3
    c = np.array([1e8, 1.0, 1e-8])
    base = np.ones((2, 2), dtype=complex)
    K = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))

    def stack(rel):
        s = c[:, None, None]*base
        s[:, 0, 1] = c*(1.0+np.asarray(rel))
        return s

    ok = stack(1.5e-12)
    for k in range(nb):
        a = ok[k]
        d = abs(a[0, 1]-np.conj(a[1, 0]))
        atol = spectra.CSD_RTOL*np.abs(a).max()
        bound = atol+spectra.CSD_RTOL*abs(np.conj(a[1, 0]))
        assert 0.7 < d/bound < 0.8 and 1.4 < d/atol < 1.6, (k, d/bound, d/atol)
    res = sy.synthesize_modes(K, ok, None, fs, N, band, 7)
    assert np.all(np.isfinite(res['x']))
    for k in range(nb):
        rel = np.full(nb, 1.5e-12)
        rel[k] = 3e-12
        bad = stack(rel)
        d = abs(bad[k, 0, 1]-np.conj(bad[k, 1, 0]))
        bound = spectra.CSD_RTOL*(np.abs(bad[k]).max()+abs(bad[k, 1, 0]))
        assert 1.4 < d/bound < 1.6, (k, d/bound)
        assert _own_sq_verdict(bad) == ('Hermitian', k)
        with pytest.raises(ValueError, match='Sq_band.*Hermitian') as exc:
            sy.synthesize_modes(K, bad, None, fs, N, band, 7)
        m = re.search(r'band index (\d+)', str(exc.value))
        assert m and int(m.group(1)) == k, str(exc.value)


def test_c2_clipping_inside_the_check_csd_tolerance():
    """C2: S_band with smallest eigenvalue -5e-13 max|S| (2x inside check_csd)
    is accepted and clipped: the record holds -lambda_min/lambda_max of this
    module's eigh (1.25e-13 for the all-ones Q = 4 case), the bin and the
    count; the clipped column of L is exactly 0."""
    fs, N, band = 1000.0, 1000, (10.0, 12.0)
    nb = band_bins(fs, N, band).size
    S = np.tile(_ones_minus(4, 5e-13), (nb, 1, 1))
    lam = np.linalg.eigvalsh(S[0])
    res = sy.synthesize_csd(S, fs, N, band, 11)
    assert res['largest_clipped_ratio'] == pytest.approx(-lam[0]/lam[-1], rel=1e-12)
    assert res['largest_clipped_ratio'] == pytest.approx(1.25e-13, rel=1e-3)
    assert res['clipping']['n_bins_clipped'] == nb
    assert res['clipping']['largest_clipped_bin'] == 10
    L_own, _ = own_factor(S)
    assert np.array_equal(res['L'][:, :, 0], np.zeros((nb, 4)))
    assert per_bin_rel(res['L'], L_own) <= 1e-13


def test_c2_seed_forms_and_reproduction():
    """C2, Y8: an int seed is SeedSequence(int) (bitwise the same record; the
    record holds entropy and an empty spawn key); a spawned SeedSequence's
    record (entropy, spawn key) reproduces the record bitwise; the same seed
    twice gives the same record; the record names PCG64, the draw order and
    the numpy and scipy versions; a Generator, RandomState, None, a negative
    int or a float is refused."""
    S, fs, N, band, bins = small_case(3)
    a = sy.synthesize_csd(S, fs, N, band, 12345)
    b = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(12345))
    assert np.array_equal(a['x'], b['x']) and np.array_equal(a['X'], b['X'])
    assert a['seed_record']['entropy'] == 12345 and list(a['seed_record']['spawn_key']) == []
    ss = np.random.SeedSequence(ENTROPY).spawn(5)[4]
    c = sy.synthesize_csd(S, fs, N, band, ss)
    rec = c['seed_record']
    assert rec['entropy'] == ENTROPY and list(rec['spawn_key']) == [4]
    d = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(
        rec['entropy'], spawn_key=tuple(rec['spawn_key'])))
    assert np.array_equal(c['x'], d['x'])
    e = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(ENTROPY).spawn(5)[4])
    assert np.array_equal(c['x'], e['x'])
    assert not np.array_equal(a['x'], c['x'])
    assert rec['bit_generator'] == 'PCG64'
    assert rec['numpy_version'] == np.__version__ and rec['scipy_version'] == scipy.__version__
    assert rec['draw_order']
    for bad in (np.random.default_rng(1), np.random.RandomState(1), None, -1, 1.5, '1'):
        with pytest.raises(ValueError):
            sy.synthesize_csd(S, fs, N, band, bad)


def test_c2_seed_record_pool_size():
    """C2 (REV-aa4675b-02): the seed record holds the SeedSequence's pool
    size, which the record's reproduce line uses: numpy's default 4 for an
    int seed and a spawned child, and 8 for SeedSequence(..., pool_size=8),
    whose record is reproduced bitwise only with that pool size (with the
    default 4 the draws differ, so the field is load-bearing)."""
    S, fs, N, band, bins = small_case(2)
    assert np.random.SeedSequence(1).pool_size == 4
    a = sy.synthesize_csd(S, fs, N, band, 12345)
    assert a['seed_record']['pool_size'] == 4
    ss = np.random.SeedSequence(ENTROPY).spawn(3)[2]
    assert sy.synthesize_csd(S, fs, N, band, ss)['seed_record']['pool_size'] == 4
    s8 = np.random.SeedSequence(ENTROPY, spawn_key=(7,), pool_size=8)
    b = sy.synthesize_csd(S, fs, N, band, s8)
    rec = b['seed_record']
    assert rec['pool_size'] == 8 and rec['entropy'] == ENTROPY and list(rec['spawn_key']) == [7]
    assert 'pool_size' in rec['reproduce']
    c = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(
        rec['entropy'], spawn_key=tuple(rec['spawn_key']), pool_size=rec['pool_size']))
    assert np.array_equal(b['x'], c['x']) and np.array_equal(b['X'], c['X'])
    d = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(
        rec['entropy'], spawn_key=tuple(rec['spawn_key'])))
    assert not np.array_equal(b['x'], d['x'])
    # this test module's regeneration helper (Y1b) uses the recorded pool size
    xi = regen_xi(regen_rng(rec), bins.size, 2)
    L_own, _ = own_factor(S)
    Xref = np.sqrt(N*fs/2.0)*(L_own@xi[..., None])[..., 0]
    assert e_rel(b['X'][:, bins].T, Xref) <= 1e-13


def test_c2_draw_order_csd_small():
    """C2 draw order on a small case: z = standard_normal((|B|, D, 2)), xi =
    (z0 + i z1)/sqrt(2), X = sqrt(N fs/2) L xi; this pins j slowest, then
    channel, then (Re, Im)."""
    S, fs, N, band, bins = small_case(3)
    res = sy.synthesize_csd(S, fs, N, band, np.random.SeedSequence(99, spawn_key=(2, 1)))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(99,
                                                                      spawn_key=(2, 1))))
    z = rng.standard_normal((bins.size, 3, 2))
    xi = (z[..., 0]+1j*z[..., 1])/np.sqrt(2.0)
    L_own, _ = own_factor(S)
    Xref = np.sqrt(N*fs/2.0)*(L_own@xi[..., None])[..., 0]
    assert e_rel(res['X'][:, bins].T, Xref) <= 1e-13
    assert res['scale'] == pytest.approx(np.sqrt(N*fs/2.0), rel=1e-15)
    assert res['df_hz'] == fs/N and res['T_s'] == N/fs and res['n_bins'] == bins.size


def test_c3_result_records():
    """C3: the result carries the conventions (those of spectra, S_ij =
    E[Y_i conj(Y_j)], exp(+i omega t)), the band (bins, f_hz, omega,
    band_hz, the actual edges), the seed record, the numpy version, the
    largest clipped ratio and the provenance dict verbatim (all three
    routes)."""
    S, fs, N, band, bins = small_case(2)
    prov = dict(source='test', nested=dict(a=[1, 2]))
    res = sy.synthesize_csd(S, fs, N, band, 3, provenance=prov)
    assert res['provenance'] is prov and res['provenance'] == dict(source='test',
                                                                   nested=dict(a=[1, 2]))
    conv = res['conventions']
    # every spectra key is carried with spectra's value, 'variance' included
    # (REV-856f46b-01: synthesis no longer overrides it)
    for k, v in spectra.conventions().items():
        assert conv[k] == v, k
    assert conv['cross_spectrum'] == 'S_ij = E[Y_i conj(Y_j)]'
    assert conv['harmonic'] == 'exp(+i omega t)'
    assert (conv['sides'], conv['per']) == ('one', 'Hz')
    assert np.array_equal(res['bins'], bins)
    assert np.array_equal(res['f_hz'], grid(fs, N)[bins])
    assert np.allclose(res['omega_rad_s'], 2*np.pi*grid(fs, N)[bins], rtol=1e-15, atol=0)
    assert tuple(res['band_hz']) == band
    assert tuple(res['band_hz_actual']) == (grid(fs, N)[bins[0]], grid(fs, N)[bins[-1]])
    assert res['numpy_version'] == np.__version__
    assert res['largest_clipped_ratio'] == 0.0
    assert res['x'].shape == (2, N) and res['L'].shape == (bins.size, 2, 2)
    with pytest.raises(ValueError):
        sy.synthesize_csd(S, fs, N, band, 3, provenance=['not', 'a', 'dict'])
    for call in _flag_calls(S, fs, N, band, provenance=prov):
        r = call()
        assert r['provenance'] is prov
        assert r['seed_record']['entropy'] == 1 and r['numpy_version'] == np.__version__
        assert 'conventions' in r and 'largest_clipped_ratio' in r and 'flags' in r


def _flag_calls(S, fs, N, band, **kw):
    """The three synthesis routes on the same band and flags."""
    nb = S.shape[0]
    D = S.shape[1]
    K = np.tile(np.eye(D, dtype=complex), (nb, 1, 1))
    H = np.ones((nb, D), dtype=complex)
    return (lambda: sy.synthesize_csd(S, fs, N, band, 1, **kw),
            lambda: sy.synthesize_modes(K, S, None, fs, N, band, 1, **kw),
            lambda: sy.poisson_void_train(H, 5.0, 1.0, fs, N, band, 1, **kw))


def test_c3_refuse_below_names_first_bin():
    """C3, Y8: outside='refuse' (the default) and a band reaching below the
    verified band raise ValueError naming the first such bin (j = 5) and its
    frequency (2.5 Hz), on all three routes; outside='flag' makes the record
    and carries the below/above masks and their counts."""
    S, fs, N, band, bins = small_case(2)
    vb = (4.25, 30.25)
    for call in _flag_calls(S, fs, N, band, verified_band_hz=vb):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert re.search(r'\bj\s*=\s*5\b', msg) and re.search(r'\b2\.5\b', msg), msg
    for call in _flag_calls(S, fs, N, band, verified_band_hz=vb, outside='flag'):
        fl = call()['flags']
        f = grid(fs, N)[bins]
        assert np.array_equal(fl['below_verified_band'], f < vb[0])
        assert np.array_equal(fl['above_verified_band'], f > vb[1])
        assert fl['n_below_verified_band'] == 4 and fl['n_above_verified_band'] == 20
        assert fl['n_flagged'] == 24 and tuple(fl['verified_band_hz']) == vb
        assert fl['outside'] == 'flag' and fl['verified_band_checked'] is True


def test_c3_refuse_above_both_edges():
    """C3, Y8: a band reaching only ABOVE the verified band is refused too
    (both edges), naming its first bin above (j = 61, 30.5 Hz)."""
    S, fs, N, band, bins = small_case(2)
    vb = (1.0, 30.25)
    for call in _flag_calls(S, fs, N, band, verified_band_hz=vb):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert re.search(r'\bj\s*=\s*61\b', msg) and re.search(r'\b30\.5\b', msg), msg


def test_c3_unverified_mask():
    """C3, Y8: a True in unverified refuses under 'refuse' (naming that bin:
    band index 7, j = 12, 6 Hz), and under 'flag' the mask is carried
    bitwise with its count; verified_band_hz=None is no band check (None,
    unchecked)."""
    S, fs, N, band, bins = small_case(2)
    mask = np.zeros(bins.size, dtype=bool)
    mask[[7, 30]] = True
    for call in _flag_calls(S, fs, N, band, unverified=mask):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert re.search(r'\bj\s*=\s*12\b', msg) and re.search(r'\b6\b', msg), msg
    for call in _flag_calls(S, fs, N, band, unverified=mask, outside='flag'):
        fl = call()['flags']
        assert np.array_equal(fl['unverified'], mask) and fl['n_unverified'] == 2
        assert np.array_equal(fl['flagged'], mask) and fl['n_flagged'] == 2
        assert fl['verified_band_hz'] is None and fl['verified_band_checked'] is False
        assert fl['below_verified_band'] is None and fl['above_verified_band'] is None
    for call in _flag_calls(S, fs, N, band):
        fl = call()['flags']
        assert fl['unverified'] is None and fl['n_flagged'] == 0
        assert fl['verified_band_hz'] is None and fl['outside'] == 'refuse'


def test_c3_verified_band_edges_inclusive():
    """C3: a band whose edges equal the verified band's is not flagged
    (below is f < lo, above is f > hi)."""
    S, fs, N, band, bins = small_case(2)
    res = sy.synthesize_csd(S, fs, N, band, 1, verified_band_hz=band)
    assert res['flags']['n_flagged'] == 0
    assert not res['flags']['below_verified_band'].any()
    assert not res['flags']['above_verified_band'].any()


def test_c3_conventions_keep_spectra_variance():
    """REV-856f46b-01: synthesis.conventions() carries every key of
    spectra.conventions() with spectra's value, conventions()['variance']
    included, and states the record variance of Y3 (E[(1/N) x x^T] = sum_B
    Re S df) under its own key; the welch_csd and expected_welch results and
    the three synthesis routes carry the same dict."""
    conv = sy.conventions()
    sc = spectra.conventions()
    assert conv['variance'] == sc['variance']
    assert {k: conv[k] for k in sc} == sc
    assert 'record_variance' not in sc
    assert 'sum_{j in B} Re S_de,j df' in conv['record_variance']
    S, fs, N, band, bins = small_case(2)
    x = np.random.default_rng(0).standard_normal((2, N))
    assert sy.welch_csd(x, fs, 200)['conventions'] == conv
    assert sy.expected_welch(S, fs, N, 200, band)['conventions'] == conv
    for call in _flag_calls(S, fs, N, band):
        assert call()['conventions'] == conv


def own_blas_core():
    """numpy's OpenBLAS runtime core name (e.g. 'SkylakeX', 'Haswell'), read
    here by ctypes from the loaded scipy-openblas64 library
    (scipy_openblas_get_corename64_); None where it cannot be read."""
    import ctypes
    try:
        with open('/proc/self/maps') as fh:
            paths = sorted({ln.split()[-1] for ln in fh
                            if 'scipy_openblas64_' in ln and '.so' in ln.split()[-1]})
        for path in paths:
            fn = getattr(ctypes.CDLL(path), 'scipy_openblas_get_corename64_', None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                return fn().decode()
    except (OSError, ValueError, AttributeError):
        pass
    return None


def own_blas_core_fresh(drop=()):
    """own_blas_core() in a fresh interpreter (python -I, numpy imported
    first), with this process's environment minus GIT_* and the variables
    named in drop: the core OpenBLAS selects when it loads under that
    environment."""
    code = ('import json, numpy\n'+inspect.getsource(own_blas_core)
            +'\nprint(json.dumps(own_blas_core()))\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('GIT_') and k not in drop}
    out = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True,
                         env=env, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def own_blas_library():
    """numpy's BLAS name and version as numpy.show_config reports them
    (read here), or None where show_config cannot be read."""
    try:
        blas = np.show_config(mode='dicts')['Build Dependencies']['blas']
    except Exception:                      # noqa: BLE001 - reading only
        return None
    return dict(name=str(blas['name']), version=str(blas['version']))


def test_c2_seed_record_blas_kernel():
    """REV-856f46b-03 and the owner's C1 change of 2026-10-16: bitwise
    reproduction is per BLAS kernel (Y8, "on the same kernel"), so the seed
    record names numpy's OpenBLAS RUNTIME kernel in blas_kernel on all three
    routes, equal to this module's own ctypes reading (e.g. SkylakeX on owl,
    Haswell under OPENBLAS_CORETYPE=Haswell), and its note is then the plain
    BLAS_KERNEL_NOTE; None only where that reading fails too, with a note
    saying why. The build target that numpy.show_config reports (its
    'openblas configuration' string, which names Haswell for a DYNAMIC_ARCH
    build on any CPU) is recorded nowhere in the seed record; blas_library
    is numpy's BLAS name and version as numpy.show_config reports them
    wherever show_config is readable (REV-abbb280-01: never 'unavailable'
    there).

    The forced kernel (REV-abbb280-03): the own reading in this process
    equals the own reading of a fresh interpreter under the same environment,
    OPENBLAS_CORETYPE included, so the variable reached OpenBLAS when it
    loaded (a variable set after numpy's import would leave this process on
    the native core while the fresh interpreter takes the forced one). The
    reading is compared with OpenBLAS's own name for the forced type, not
    with the variable's text: this wheel reports only Katmai, Nehalem,
    Sandybridge, Haswell and SkylakeX, so 21 of OpenBLAS's 26 x86-64 type
    names are read as another (Zen as Haswell, Prescott as Katmai, Atom as
    Nehalem, Steamroller as Sandybridge, Cooperlake as SkylakeX; measured on
    owl under each name).
    For the cross-run leg's value Haswell (any case) the reading is
    'Haswell' itself. The readings go to the report (the native one from a
    fresh interpreter without OPENBLAS_CORETYPE)."""
    core = own_blas_core()
    REPORT['blas_runtime_core_own_reading'] = core
    forced = os.environ.get('OPENBLAS_CORETYPE')
    fresh = own_blas_core_fresh()
    assert core == fresh, (core, fresh, forced)
    REPORT['blas_runtime_core_forced'] = forced
    REPORT['blas_runtime_core_native_fresh'] = (
        own_blas_core_fresh(drop=('OPENBLAS_CORETYPE',)) if forced is not None else fresh)
    if core is not None and forced is not None and forced.lower() == 'haswell':
        assert core == 'Haswell', (core, forced)
    blas = np.show_config(mode='dicts')['Build Dependencies']['blas']
    build_cfg = blas.get('openblas configuration')
    library = own_blas_library()
    assert library is not None
    S, fs, N, band, bins = small_case(2)
    for call in _flag_calls(S, fs, N, band):
        rec = call()['seed_record']
        assert 'blas_kernel' in rec
        if core is not None:
            assert rec['blas_kernel'] == core, (rec['blas_kernel'], core)
            assert rec['blas_kernel_note'] == sy.BLAS_KERNEL_NOTE
        elif rec['blas_kernel'] is None:
            note = rec['blas_kernel_note']
            assert isinstance(note, str) and 'kernel' in note and len(note) > 40, note
        else:
            assert isinstance(rec['blas_kernel'], str) and rec['blas_kernel']
        if build_cfg:
            assert rec['blas_kernel'] != build_cfg
            assert str(build_cfg) not in json.dumps(rec, default=str)
        assert rec['blas_library'] == library, (rec['blas_library'], library)


class _NoSymbols:
    """A stand-in for ctypes.CDLL whose libraries export nothing (as on a
    platform without dl_iterate_phdr): every attribute is an AttributeError."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        raise AttributeError(f'test stand-in exports no {name}')


def _cannot_open(*args, **kwargs):
    raise OSError('test stand-in: cannot open a library')


class _FakeFunction:
    """A stand-in foreign function: calls fn; argtypes and restype settable
    (and ignored)."""

    def __init__(self, fn):
        self.fn, self.argtypes, self.restype = fn, None, None

    def __call__(self, *args):
        return self.fn(*args)


class _FakeLib:
    """A library of _FakeLoader: CDLL(None) exports dl_iterate_phdr, a
    library named in the loader's cores exports
    scipy_openblas_get_corename64_, and nothing else is exported."""

    def __init__(self, loader, name):
        self._loader, self._name = loader, name

    def __getattr__(self, attr):
        ld = self._loader
        if self._name is None and attr == 'dl_iterate_phdr':
            return _FakeFunction(self._iterate)
        if self._name is not None and attr == 'scipy_openblas_get_corename64_' \
                and self._name in ld.cores:
            return _FakeFunction(self._core)
        raise AttributeError(f'test stand-in {self._name!r} exports no {attr}')

    def _iterate(self, callback, data):
        """dl_iterate_phdr over the loader's names: each is passed to the
        callback in the callback's own dl_phdr_info structure type (its
        first argument type), until the callback returns nonzero."""
        import ctypes
        ld = self._loader
        if ld.iterate_error is not None:
            raise ld.iterate_error
        info_type = type(callback)._argtypes_[0]._type_
        for name in ld.names:
            info = info_type()
            info.dlpi_name = name
            if callback(ctypes.pointer(info), ctypes.sizeof(info), None):
                break
        return 0

    def _core(self):
        ld = self._loader
        if ld.symbol_error is not None:
            raise ld.symbol_error
        return ld.cores[self._name]


class _FakeLoader:
    """A stand-in for ctypes.CDLL over made-up loaded libraries: names (bytes)
    are the loaded objects that dl_iterate_phdr reports, cores maps a name to
    the bytes (or None, a NULL char*) its scipy_openblas_get_corename64_
    returns (a name not in cores exports no symbol), iterate_error and
    symbol_error are raised instead by the iterator or by the symbol; every
    name CDLL is called with is kept in opened."""

    def __init__(self, names, cores, iterate_error=None, symbol_error=None):
        self.names, self.cores = list(names), dict(cores)
        self.iterate_error, self.symbol_error = iterate_error, symbol_error
        self.opened = []

    def __call__(self, name=None, *args, **kwargs):
        self.opened.append(name)
        return _FakeLib(self, name)


_LIB_A = b'/opt/stand-in/a/libscipy_openblas64_-fakeA.so'
_LIB_B = b'/opt/stand-in/b/libopenblas.so.0'
_LIB_NOSYM = b'/opt/stand-in/c/libopenblas_nosym.so'
_LIB_OTHER = b'/opt/stand-in/d/libfoo.so'

# failure -> (the stand-in, the texts its reason must contain); 'no-ctypes'
# hides ctypes from the import system instead (its text: the ImportError's)
_KERNEL_FAILURES = {
    'no-symbols': (lambda: _NoSymbols, ('test stand-in exports no',)),
    'cannot-open': (lambda: _cannot_open, ('test stand-in: cannot open a library',)),
    'no-ctypes': (None, ()),
    'iterator-raises': (lambda: _FakeLoader(
        [_LIB_A], {_LIB_A: b'FakeCoreA'},
        iterate_error=RuntimeError('test stand-in: the iterator failed')),
        ('RuntimeError', 'test stand-in: the iterator failed')),
    'symbol-raises': (lambda: _FakeLoader(
        [_LIB_A], {_LIB_A: b'FakeCoreA'},
        symbol_error=LookupError('test stand-in: the symbol failed')),
        ('LookupError', 'test stand-in: the symbol failed')),
    'libraries-disagree': (lambda: _FakeLoader(
        [_LIB_A, _LIB_B], {_LIB_A: b'FakeCoreA', _LIB_B: b'FakeCoreB'}),
        ('FakeCoreA', 'FakeCoreB')),
    'null-core': (lambda: _FakeLoader([_LIB_A], {_LIB_A: None}), ()),
    'empty-core': (lambda: _FakeLoader([_LIB_A], {_LIB_A: b''}), ()),
    'no-openblas-loaded': (lambda: _FakeLoader(
        [_LIB_OTHER, b'/lib/x86_64-linux-gnu/libm.so.6'], {_LIB_OTHER: b'FakeCoreA'}), ()),
    'no-export': (lambda: _FakeLoader([_LIB_NOSYM], {}), ()),
}


def _with_kernel_failure(monkeypatch, failure, calls):
    """Run calls under the failure; returns (results, the injected texts)."""
    import ctypes
    make, texts = _KERNEL_FAILURES[failure]
    with monkeypatch.context() as mp:
        if make is None:
            mp.setitem(sys.modules, 'ctypes', None)
            try:
                import ctypes as _hidden  # noqa: F401
            except ImportError as exc:
                texts = (str(exc),)
            else:
                raise AssertionError('ctypes is still importable')
        else:
            mp.setattr(ctypes, 'CDLL', make())
        return [call() for call in calls], texts


def _note_reason(note):
    """The reason after BLAS_KERNEL_NOTE in a seed record's note."""
    assert isinstance(note, str) and note.startswith(sy.BLAS_KERNEL_NOTE), note
    return note[len(sy.BLAS_KERNEL_NOTE):]


@pytest.mark.parametrize('failure', tuple(_KERNEL_FAILURES))
def test_c2_seed_record_blas_kernel_failure_is_recorded(monkeypatch, failure):
    """The owner's C1 change of 2026-10-16: where the kernel cannot be read,
    the synthesis call still succeeds and its seed record holds blas_kernel
    None and a note that gives the reason after BLAS_KERNEL_NOTE, on all
    three routes; the draws are unchanged (bitwise the same x) and so is
    blas_library. Failures made here: every library without symbols
    (AttributeError), libraries that cannot be opened (OSError), ctypes that
    cannot be imported, and over made-up loaded libraries (_FakeLoader) the
    iterator raising RuntimeError, the symbol raising LookupError (neither
    an OSError nor an AttributeError), two OpenBLAS libraries whose cores
    disagree (FakeCoreA, FakeCoreB), a NULL and an empty core name, no
    loaded name with openblas in it (a libfoo.so that exports the symbol is
    not read), and an OpenBLAS library without the symbol. REV-abbb280-01:
    the injected cause (the exception's type and text, or the two cores) is
    in the reason."""
    S, fs, N, band, bins = small_case(2)
    ok = [call() for call in _flag_calls(S, fs, N, band)]
    bad, texts = _with_kernel_failure(monkeypatch, failure, _flag_calls(S, fs, N, band))
    for a, b in zip(ok, bad):
        rec = b['seed_record']
        assert rec['blas_kernel'] is None, rec['blas_kernel']
        reason = _note_reason(rec['blas_kernel_note'])
        assert reason.strip(' .:'), rec['blas_kernel_note']
        for text in texts:
            assert text in reason, (text, reason)
        assert np.array_equal(a['x'], b['x'])
        assert rec['blas_library'] == a['seed_record']['blas_library']


def test_c2_seed_record_blas_kernel_reasons_differ(monkeypatch):
    """REV-abbb280-01: the reason names the failure, so the failures of
    test_c2_seed_record_blas_kernel_failure_is_recorded with different
    causes give different reasons (the NULL and the empty core name are one
    cause, a missing core name: only the NULL one is compared)."""
    S, fs, N, band, bins = small_case(2)
    reasons = {}
    for failure in _KERNEL_FAILURES:
        if failure == 'empty-core':
            continue
        (res,), _ = _with_kernel_failure(
            monkeypatch, failure, (lambda: sy.synthesize_csd(S, fs, N, band, 1),))
        reasons[failure] = _note_reason(res['seed_record']['blas_kernel_note'])
    assert len(set(reasons.values())) == len(reasons), reasons


def test_c2_seed_record_blas_kernel_libraries_that_agree(monkeypatch):
    """The kernel is read from every loaded library whose name contains
    openblas, each opened by exactly its loaded name: over made-up libraries
    (_FakeLoader) two OpenBLAS libraries giving FakeCoreA are read as
    FakeCoreA with the plain note, an OpenBLAS library without the symbol is
    passed over, and libfoo.so, which exports the symbol (FakeCoreZ) but has
    no openblas in its name, is never opened."""
    import ctypes
    S, fs, N, band, bins = small_case(2)
    ok = sy.synthesize_csd(S, fs, N, band, 5)
    loader = _FakeLoader([_LIB_OTHER, _LIB_A, _LIB_NOSYM, _LIB_B],
                         {_LIB_A: b'FakeCoreA', _LIB_B: b'FakeCoreA', _LIB_OTHER: b'FakeCoreZ'})
    with monkeypatch.context() as mp:
        mp.setattr(ctypes, 'CDLL', loader)
        res = sy.synthesize_csd(S, fs, N, band, 5)
    rec = res['seed_record']
    assert rec['blas_kernel'] == 'FakeCoreA'
    assert rec['blas_kernel_note'] == sy.BLAS_KERNEL_NOTE
    assert set(loader.opened) == {None, _LIB_A, _LIB_NOSYM, _LIB_B}, loader.opened
    assert np.array_equal(ok['x'], res['x'])


@pytest.mark.parametrize('broken', ('raises', 'no-build-dependencies'))
def test_c2_seed_record_blas_library_unavailable(monkeypatch, broken):
    """REV-abbb280-01: blas_library is 'unavailable' where numpy.show_config
    cannot be read (it raises, or it has no 'Build Dependencies'), on all
    three routes; the call succeeds, the kernel reading and the draws are
    unchanged."""
    S, fs, N, band, bins = small_case(2)
    ok = [call() for call in _flag_calls(S, fs, N, band)]

    def show_config(*args, **kwargs):
        if broken == 'raises':
            raise RuntimeError('test stand-in: show_config failed')
        return {}

    with monkeypatch.context() as mp:
        mp.setattr(np, 'show_config', show_config)
        assert own_blas_library() is None
        bad = [call() for call in _flag_calls(S, fs, N, band)]
    for a, b in zip(ok, bad):
        assert b['seed_record']['blas_library'] == 'unavailable'
        assert a['seed_record']['blas_library'] != 'unavailable'
        assert b['seed_record']['blas_kernel'] == a['seed_record']['blas_kernel']
        assert np.array_equal(a['x'], b['x'])


def test_c3_flag_records_unchanged():
    """outside='flag' changes no number: the flagged record equals the
    unflagged one bitwise (same seed)."""
    S, fs, N, band, bins = small_case(2)
    a = sy.synthesize_csd(S, fs, N, band, 21)
    b = sy.synthesize_csd(S, fs, N, band, 21, verified_band_hz=(10.0, 20.0),
                          outside='flag', unverified=np.ones(bins.size, dtype=bool))
    assert np.array_equal(a['x'], b['x'])


# ===========================================================================
# Y8: refusals
# ===========================================================================

def test_y8_non_psd_and_non_hermitian_refused():
    """Y8: a non-PSD S beyond the check_csd tolerance (smallest eigenvalue
    -1e-9 max|S|) is refused, not clipped, by synthesize_csd, expected_welch
    and as Se_band; a non-Hermitian S (S_01 = 0.5, S_10 = 0.4) likewise; Sq
    with smallest/largest -1e-9, or non-Hermitian, is refused."""
    fs, N, band = 1000.0, 1000, (10.0, 12.0)
    nb = band_bins(fs, N, band).size
    nonpsd = np.tile(np.diag([1.0, -1e-9]).astype(complex), (nb, 1, 1))
    nonherm = np.tile(np.array([[1.0, 0.5], [0.4, 1.0]], dtype=complex), (nb, 1, 1))
    eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    sy.synthesize_modes(eye, eye, eye, fs, N, band, 1)       # well formed
    for S, why in ((nonpsd, 'semidefinite'), (nonherm, 'Hermitian')):
        with pytest.raises(ValueError, match=why):
            sy.synthesize_csd(S, fs, N, band, 1)
        with pytest.raises(ValueError, match=why):
            sy.expected_welch(S, fs, N, 100, band)
        with pytest.raises(ValueError, match=why):
            sy.synthesize_modes(eye, eye, S, fs, N, band, 1)
        with pytest.raises(ValueError, match=why):
            sy.synthesize_modes(eye, S, None, fs, N, band, 1)
    # a single bad bin among good ones
    S = eye.copy()
    S[1] = nonpsd[0]
    with pytest.raises(ValueError, match='semidefinite'):
        sy.synthesize_csd(S, fs, N, band, 1)


def test_y8_odd_n_and_bad_grid():
    """Y8: odd N refused (synthesis, expected_welch, fft_grid); fs not finite
    or <= 0 refused."""
    S, fs, N, band, bins = small_case(2)
    with pytest.raises(ValueError):
        sy.synthesize_csd(S, fs, N+1, band, 1)
    with pytest.raises(ValueError):
        sy.expected_welch(S, fs, N+1, 100, band)
    for bad in (0.0, -500.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            sy.synthesize_csd(S, bad, N, band, 1)
        with pytest.raises(ValueError):
            sy.welch_csd(np.zeros((1, N)), bad, 100)


def test_y8_band_outside_refused():
    """Y8: a band reaching DC (lo = 0, lo < 0) or the Nyquist frequency (hi =
    fs/2, hi > fs/2) is refused, also by expected_welch; so are a band
    holding no grid frequency, reversed edges and non-finite edges."""
    fs, N = 500.0, 1000
    f = grid(fs, N)
    for band in ((0.0, 10.0), (-1.0, 10.0), (10.0, 250.0), (10.0, 260.0), (0.0, 250.0),
                 (10.2, 10.3), (20.0, 10.0), (np.nan, 10.0), (1.0, np.inf)):
        nb = max(band_bins(fs, N, band).size, 1) if np.all(np.isfinite(band)) else 1
        S = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
        with pytest.raises(ValueError):
            sy.synthesize_csd(S, fs, N, band, 1)
        with pytest.raises(ValueError):
            sy.expected_welch(S, fs, N, 100, band)
    assert f[-1] == 250.0


def test_y8_band_edges_open_point():
    """Judgment call (module docstring; flagged for the verifier): a lower
    edge in (0, fs/N) selects bin 1 first and is accepted, with B identical
    to lo = fs/N; an upper edge in (f_{N/2-1}, fs/2) selects up to N/2 - 1
    and is accepted. DC and Nyquist stay exactly 0."""
    fs, N = 500.0, 1000
    df = fs/N
    nb = N//2-1
    S = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    a = sy.synthesize_csd(S, fs, N, (0.5*df, fs/2-0.5*df), 4)
    b = sy.synthesize_csd(S, fs, N, (df, fs/2-df), 4)
    assert np.array_equal(a['bins'], np.arange(1, N//2))
    assert np.array_equal(a['x'], b['x'])
    assert np.all(a['X'][:, 0] == 0) and np.all(a['X'][:, -1] == 0)


def test_y8_shapes_refused():
    """Y8: S_band, K_band, Sq_band, Se_band, H_band or unverified of the
    wrong shape for the band are refused, and so is an unverified mask that
    is not bool (C3: a (|B|,) bool mask)."""
    S, fs, N, band, bins = small_case(2)
    nb = bins.size
    eye2 = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    for bad in (S[:-1], np.concatenate([S, S[:1]]), S[:, :, :1], S[0], S[..., None]):
        with pytest.raises(ValueError):
            sy.synthesize_csd(bad, fs, N, band, 1)
        with pytest.raises(ValueError):
            sy.expected_welch(bad, fs, N, 100, band)
    K = np.ones((nb, 2, 1), dtype=complex)
    Sq = np.ones((nb, 1, 1), dtype=complex)
    sy.synthesize_modes(K, Sq, eye2, fs, N, band, 1)        # well formed
    for k_bad in (K[:-1], K[:, :, 0], np.ones((nb, 2, 0))):
        with pytest.raises(ValueError):
            sy.synthesize_modes(k_bad, Sq, eye2, fs, N, band, 1)
    for q_bad in (Sq[:-1], np.tile(np.eye(2, dtype=complex), (nb, 1, 1)), Sq[:, 0]):
        with pytest.raises(ValueError):
            sy.synthesize_modes(K, q_bad, eye2, fs, N, band, 1)
    for e_bad in (eye2[:-1], np.tile(np.eye(3, dtype=complex), (nb, 1, 1))):
        with pytest.raises(ValueError):
            sy.synthesize_modes(K, Sq, e_bad, fs, N, band, 1)
    H = np.ones((nb, 2), dtype=complex)
    sy.poisson_void_train(H, 5.0, 1.0, fs, N, band, 1)       # well formed
    for h_bad in (H[:-1], H[:, :, None], H[:, 0], np.ones((nb, 0))):
        with pytest.raises(ValueError):
            sy.poisson_void_train(h_bad, 5.0, 1.0, fs, N, band, 1)
    for m_bad in (np.zeros(nb-1, dtype=bool), np.zeros((nb, 1), dtype=bool),
                  np.zeros(nb, dtype=int), np.zeros(nb)):
        with pytest.raises(ValueError):
            sy.synthesize_csd(S, fs, N, band, 1, unverified=m_bad)


def test_y8_non_finite_refused():
    """Y8: non-finite S_band, K_band, Sq_band, Se_band, H_band and records x
    are refused."""
    S, fs, N, band, bins = small_case(2)
    nb = bins.size
    for v in (np.nan, np.inf):
        bad = S.copy()
        bad[3, 0, 0] = v
        with pytest.raises(ValueError):
            sy.synthesize_csd(bad, fs, N, band, 1)
        with pytest.raises(ValueError):
            sy.expected_welch(bad, fs, N, 100, band)
        eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
        with pytest.raises(ValueError):
            sy.synthesize_modes(eye, bad, None, fs, N, band, 1)
        with pytest.raises(ValueError):
            sy.synthesize_modes(eye, eye, bad, fs, N, band, 1)
        kb = eye.copy()
        kb[2, 1, 0] = v
        with pytest.raises(ValueError):
            sy.synthesize_modes(kb, eye, None, fs, N, band, 1)
        H = np.ones((nb, 2), dtype=complex)
        H[4, 1] = v
        with pytest.raises(ValueError):
            sy.poisson_void_train(H, 5.0, 1.0, fs, N, band, 1)
        x = np.zeros((2, N))
        x[1, 7] = v
        with pytest.raises(ValueError):
            sy.welch_csd(x, fs, 100)
    with pytest.raises(ValueError):
        sy.welch_csd(np.zeros((2, N), dtype=complex), fs, 100)


# ===========================================================================
# Y8: the input checks of a CSD or covariance stack (|B|, m, m) (S_band of
# synthesize_csd and expected_welch, Sq_band with m = Q, Se_band with m = D;
# owner 2026-10-16, "Magnitude bound", which replaced the 8bfa138 rule that
# refused an entry only where numpy's complex abs computed its modulus as
# infinite): an entry with a NaN or an infinity in a part is refused as
# 'must be finite', else one whose modulus exceeds b_m = DBL_MAX/(4m) as
# 'must be bounded', at the first bin in band order, the first reason first
# within a bin; then every returned record is checked finite. References
# written here: b_m from exact rational arithmetic, the stated decision in
# Python floats (math.sqrt), exact arithmetic with the stated rounding band
# b_m (1 -+ 2^-51), and |z| rounded to the nearest double exactly.
# ===========================================================================

DBL_MAX = sys.float_info.max
BOUND_SCALE = 2.0**-1021
ROUND_BAND = Fraction(1, 2**51)
EDGE = 2.0**-49                  # 4x the stated band: exact arithmetic decides


def own_bound(m):
    """b_m = DBL_MAX/(4m), the double nearest, from exact rational
    arithmetic (Fraction to float rounds to nearest)."""
    return float(Fraction(DBL_MAX)/(4*m))


def own_over_float(z, m):
    """The stated decision in Python floats (IEEE double, each operation
    rounded to nearest, no fused multiply-add): x = Re z 2^-1021, y = Im z
    2^-1021, r = math.sqrt(x*x + y*y); True (refused) iff r > b_m 2^-1021."""
    x = float(z.real)*BOUND_SCALE
    y = float(z.imag)*BOUND_SCALE
    return math.sqrt(x*x+y*y) > own_bound(m)*BOUND_SCALE


def own_over_exact(z, m):
    """Exact arithmetic with the stated rounding band: True when |z| > b_m
    (1 + 2^-51), False when |z| < b_m (1 - 2^-51), None in between (where
    the rounding of the rule decides)."""
    b = Fraction(own_bound(m))
    a2 = Fraction(float(z.real))**2+Fraction(float(z.imag))**2
    if a2 > (b*(1+ROUND_BAND))**2:
        return True
    if a2 < (b*(1-ROUND_BAND))**2:
        return False
    return None


def own_rounded_abs(z):
    """|z| (< DBL_MAX/2) rounded to the nearest double, exactly: a 60-digit
    decimal square root, then moved to the neighbour whose rounding interval
    (exact Fraction midpoints) holds |z|^2."""
    a2 = Fraction(float(z.real))**2+Fraction(float(z.imag))**2
    assert a2 < Fraction(DBL_MAX/2)**2
    if a2 == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 60
        c = float(Decimal(a2.numerator).sqrt()/Decimal(a2.denominator).sqrt())
    while a2 < ((Fraction(math.nextafter(c, 0.0))+Fraction(c))/2)**2:
        c = math.nextafter(c, 0.0)
    while a2 > ((Fraction(c)+Fraction(math.nextafter(c, math.inf)))/2)**2:
        c = math.nextafter(c, math.inf)
    return c


def own_input_verdict(s):
    """('finite' or 'bounded', band index) of the first bin in band order
    that holds an entry with a NaN or an infinity in a part (judged first
    within the bin) or, failing that, an entry that own_over_float refuses
    (m the stack's matrix size); None when every bin passes. Where
    own_over_exact is determinate the two references must agree (asserted)."""
    s = np.asarray(s, dtype=complex)
    m = s.shape[1]
    half = 0.5*own_bound(m)
    for k, a in enumerate(s):
        zs = [complex(z) for z in a.ravel()]
        if not all(math.isfinite(z.real) and math.isfinite(z.imag) for z in zs):
            return 'finite', k
        over = False
        for z in zs:
            if max(abs(z.real), abs(z.imag)) < half:
                continue                 # |z| < b_m/sqrt(2): accepted by both
            o = own_over_float(z, m)
            e = own_over_exact(z, m)
            assert e is None or e == o, (z, m, o, e)
            over |= o
        if over:
            return 'bounded', k
    return None


def _input_refusal(call, name, k, kind, m):
    """call() raises ValueError for the input stack name at band index k:
    kind 'finite' '<name> must be finite (band index k: an entry with a NaN
    or an infinity in its real or imaginary part)', kind 'bounded' '<name>
    must be bounded (band index k: ...)' naming b_m, its value (the repr of
    own_bound(m)) and m; never the other kind's wording."""
    with pytest.raises(ValueError) as exc:
        call()
    msg = str(exc.value)
    if kind == 'finite':
        assert msg.startswith(f'{name} must be finite (band index {k}: an entry with a NaN '
                              'or an infinity in its real or imaginary part'), msg
        assert 'bounded' not in msg and 'b_m' not in msg, msg
    else:
        assert msg.startswith(f'{name} must be bounded (band index {k}: '), msg
        assert 'b_m' in msg and repr(own_bound(m)) in msg, msg
        found = re.search(r'\bm = (\d+)\)', msg)
        assert found and int(found.group(1)) == m, msg
        assert 'must be finite' not in msg and 'NaN' not in msg, msg


def _input_calls(s, fs, N, band, M=2):
    """(name, call) for the four CSD and covariance inputs, each given the
    same (|B|, m, m) stack s: S_band of synthesize_csd and of expected_welch
    (nperseg M; with M = 2 the window is (0, 1), so P = 1 and Sw2 = 1 and an
    accepted stack with one bin near the bound keeps E finite), Sq_band and
    Se_band of synthesize_modes (K = I, D = Q = m, the other stack I)."""
    nb, m = s.shape[0], s.shape[1]
    eye = np.tile(np.eye(m, dtype=complex), (nb, 1, 1))
    return (('S_band', lambda: sy.synthesize_csd(s, fs, N, band, 1)),
            ('S_band', lambda: sy.expected_welch(s, fs, N, M, band)),
            ('Sq_band', lambda: sy.synthesize_modes(eye, s, None, fs, N, band, 1)),
            ('Se_band', lambda: sy.synthesize_modes(eye, eye, s, fs, N, band, 1)))


_RETURNED = ('x', 'X', 'L', 'x_q', 'X_q', 'X_e', 'L_q', 'L_e', 'K', 'H', 'expected_csd',
             'S_hat', 'E')


def _all_returned_finite(res):
    """Every returned array of a result finite (the arrays _finite_records
    names)."""
    for key in _RETURNED:
        if res.get(key) is not None:
            assert np.all(np.isfinite(res[key])), key


def _bound_outcome(call):
    """('bounded', band index) when call() refuses an entry as bounded,
    ('other', None) when it returns or refuses for another reason (never
    the finite reason here)."""
    try:
        call()
    except ValueError as exc:
        msg = str(exc)
        found = re.match(r'\w+ must be bounded \(band index (\d+):', msg)
        if found:
            return 'bounded', int(found.group(1))
        assert 'must be finite' not in msg, msg
    return 'other', None


# the bad entries placed by test_y8_non_finite_or_unbounded_entry_refused:
# (where, value) at band index 9 of a (|B|, 2, 2) stack, the (1, 0) entry kept
# the conjugate of the (0, 1) one; 'bound' is (0, 1) = v (1 + 1j), finite
# parts of modulus 2.1e308 for v = 1.5e308, above b_2 = DBL_MAX/8 = 2.2e307
_BAD_ENTRIES = (('diag-real', np.nan), ('diag-real', np.inf), ('diag-real', -np.inf),
                ('offdiag-real', np.nan), ('offdiag-real', np.inf),
                ('offdiag-imag', np.nan), ('offdiag-imag', np.inf), ('offdiag-imag', -np.inf),
                ('bound', 1.5e308))


def _place_entry(s, k, where, v):
    """s with the entry of _BAD_ENTRIES at band index k: the real part of
    (0, 0), the real or imaginary part of (0, 1) (and (1, 0) its conjugate),
    or (bound) (0, 1) = v (1 + 1j)."""
    s = s.copy()
    if where == 'diag-real':
        s[k, 0, 0] = complex(v, 0.0)
    elif where == 'offdiag-real':
        s[k, 0, 1] = complex(v, s[k, 0, 1].imag)
    elif where == 'offdiag-imag':
        s[k, 0, 1] = complex(s[k, 0, 1].real, v)
    else:
        s[k, 0, 1] = complex(v, v)
    if where != 'diag-real':
        s[k, 1, 0] = np.conj(s[k, 0, 1])
    return s


def _entry_kind(where):
    """The refusal kind of a _BAD_ENTRIES placement."""
    return 'bounded' if where == 'bound' else 'finite'


def _herm_bad(s, k):
    """s with bin k non-Hermitian far beyond the check_csd tolerance."""
    s = s.copy()
    s[k, 0, 1] += 1e-3
    return s


def _psd_bad(s, k):
    """s with bin k Hermitian and indefinite (eigenvalues 3, -1)."""
    s = s.copy()
    s[k] = np.array([[1.0, 2.0], [2.0, 1.0]])
    return s


BASE2 = np.array([[2.0, 0.5-0.25j], [0.5+0.25j, 1.0]])


@pytest.mark.parametrize('where,v', _BAD_ENTRIES)
def test_y8_non_finite_or_unbounded_entry_refused(where, v):
    """Y8, REV-856f46b-04, owner 2026-10-16: a NaN or an infinity in the
    real or the imaginary part of one entry is refused as 'must be finite'
    and finite parts of modulus above b_2 (1.5e308 (1 + 1j), modulus
    2.1e308) as 'must be bounded' (naming b_2 and m = 2), at band index 9,
    in each CSD and covariance input: S_band (synthesize_csd,
    expected_welch), Sq_band and Se_band. This holds also when a later bin
    (12) holds an entry of the other kind, so the first bin in band order is
    named (not a whole-stack NaN scan first), and when an earlier bin (2)
    fails the Hermitian or the eigenvalue rule, since both input checks
    precede the matrix tests. K_band and H_band refuse a NaN or an infinity
    in either part and are not CSD stacks: the 'bound' entry there reaches
    the final check of the records (the products overflow), not a bound
    refusal. Retargeted: the 'bound' parameter replaces the 8bfa138
    'modulus' one of test_y8_non_finite_parts_refused, refused then as
    'must be finite' because numpy's complex abs overflowed."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    assert nb == 16
    s0 = np.tile(BASE2, (nb, 1, 1))
    bad = _place_entry(s0, 9, where, v)
    kind = _entry_kind(where)
    assert own_input_verdict(s0) is None
    eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    other = ('offdiag-imag', np.nan) if kind == 'bounded' else ('bound', 1.5e308)
    for s in (bad, _place_entry(bad, 12, *other),
              _place_entry(_herm_bad(s0, 2), 9, where, v),
              _place_entry(_psd_bad(s0, 2), 9, where, v)):
        assert own_input_verdict(s) == (kind, 9)
        for name, call in _input_calls(s, fs, N, band, M=100):
            _input_refusal(call, name, 9, kind, 2)
    # the same stacks without the bad entry: accepted, or refused by the other
    # rule (not by an input check)
    sy.synthesize_csd(s0, fs, N, band, 1)
    sy.synthesize_modes(eye, s0, s0, fs, N, band, 1)
    with pytest.raises(ValueError, match='Hermitian'):
        sy.synthesize_modes(eye, _herm_bad(s0, 2), None, fs, N, band, 1)
    with pytest.raises(ValueError, match='semidefinite'):
        sy.synthesize_modes(eye, _psd_bad(s0, 2), None, fs, N, band, 1)
    kb = _place_entry(eye, 9, where, v)
    H = np.tile(BASE2[0], (nb, 1)).astype(complex)
    if where == 'bound':
        H[9, 1] = complex(v, v)
    else:
        H[9, 1] = complex(H[9, 1].real, v) if where == 'offdiag-imag' else complex(v, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        if kind == 'finite':
            with pytest.raises(ValueError, match='K_band must be finite'):
                sy.synthesize_modes(kb, eye, None, fs, N, band, 1)
            with pytest.raises(ValueError, match='H_band must be finite'):
                sy.poisson_void_train(H, 5.0, 1.0, fs, N, band, 1)
        else:
            with pytest.raises(ValueError, match=r'^synthesize_modes: the returned .*'
                               r'expected_csd must be finite'):
                sy.synthesize_modes(kb, eye, None, fs, N, band, 1)
            with pytest.raises(ValueError, match=r'^poisson_void_train: the returned .*'
                               r'expected_csd must be finite'):
                sy.poisson_void_train(H, 5.0, 1.0, fs, N, band, 1)


def test_y8_input_check_order():
    """Y8 (owner 2026-10-16): the first failing bin in band order is named,
    with the NaN/infinity reason first within a bin: (a) a NaN at (1, 1) and
    an over-bound entry at (0, 1) of bin 4, or a NaN imaginary part at (0, 1)
    and an over-bound (0, 0): 'must be finite', band index 4; (b) over-bound
    entries at bins 3 and 9 (bin 9 the larger): 'must be bounded', 3; (c) an
    over-bound bin 3 and a NaN at bin 9: 'must be bounded', 3; (d) a NaN at
    bin 3 and an over-bound bin 9: 'must be finite', 3; (e) a non-Hermitian
    or an indefinite bin 2 before an over-bound bin 9: 'must be bounded', 9.
    In every input; own_input_verdict agrees in every case."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    s0 = np.tile(BASE2, (nb, 1, 1))
    b2 = own_bound(2)
    over = 1.25*b2*np.exp(0.3j)
    a = s0.copy()
    a[4, 1, 1] = np.nan
    a[4, 0, 1], a[4, 1, 0] = over, np.conj(over)
    a2 = s0.copy()
    a2[4, 0, 1] = complex(0.5, np.nan)
    a2[4, 0, 0] = 1.5*b2
    b = s0.copy()
    b[3, 0, 1], b[3, 1, 0] = over, np.conj(over)
    b[9, 0, 0] = 1e308
    c = s0.copy()
    c[3, 0, 1], c[3, 1, 0] = over, np.conj(over)
    c[9, 1, 0] = complex(np.nan, 0.0)
    d = s0.copy()
    d[3, 1, 1] = np.nan
    d[9, 0, 1], d[9, 1, 0] = over, np.conj(over)
    e1 = _herm_bad(s0, 2)
    e1[9, 0, 0] = 1.5*b2
    e2 = _psd_bad(s0, 2)
    e2[9, 1, 1] = 1.5*b2
    for s, kind, k in ((a, 'finite', 4), (a2, 'finite', 4), (b, 'bounded', 3),
                       (c, 'bounded', 3), (d, 'finite', 3), (e1, 'bounded', 9),
                       (e2, 'bounded', 9)):
        assert own_input_verdict(s) == (kind, k)
        for name, call in _input_calls(s, fs, N, band, M=100):
            _input_refusal(call, name, k, kind, 2)


BASE3 = np.array([[3.0, 0.5-0.25j, 0.1j], [0.5+0.25j, 2.0, 0.2], [-0.1j, 0.2, 1.0]])


@pytest.mark.parametrize('inp', range(4), ids=('csd', 'welch', 'Sq', 'Se'))
@pytest.mark.parametrize('m,ij', [(2, (1, 0)), (2, (0, 1)), (3, (1, 0)), (3, (2, 0)),
                                  (3, (2, 1)), (3, (0, 2))])
def test_y8_bound_single_triangle_entry_refused(m, ij, inp):
    """Y8, REV-0752d2c-01 (b), owner 2026-10-16 ("every entry"): a
    non-Hermitian bin 9 whose only over-bound entry lies in ONE triangle
    (its mirror keeps the Hermitian base value) is refused as 'must be
    bounded (band index 9: ...)' naming b_m and m, in each input (inp:
    S_band of synthesize_csd and of expected_welch, Sq_band, Se_band; one
    case each, so each stack kills the mutants on its own), before the
    Hermitian test and with no warning; entries 3e307 (above b_2 = 2.2e307
    and b_3 = 1.5e307), -1e308 i and 1.5e308 (1 + 1j) (finite parts,
    modulus 2.1e308). Below the diagonal it kills a bound judged on the
    upper triangle (verifier mutant V31, np.triu), above it one judged on
    the lower triangle; the over-bound entries of the other Y8 tests are on
    the diagonal or in conjugate pairs."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    s0 = np.tile({2: BASE2, 3: BASE3}[m], (nb, 1, 1)).astype(complex)
    assert own_input_verdict(s0) is None
    sy.synthesize_csd(s0, fs, N, band, 1)
    for v in (3e307, -1e308j, 1.5e308*(1+1j)):
        s = s0.copy()
        s[(9,)+ij] = v
        assert v != np.conj(s[9, ij[1], ij[0]])            # bin 9 is not Hermitian
        assert own_input_verdict(s) == ('bounded', 9)
        # without that strict triangle (all a judge of the other one sees) it passes
        tri = np.tril(s, -1) if ij[0] > ij[1] else np.triu(s, 1)
        assert own_input_verdict(s-tri) is None
        name, call = _input_calls(s, fs, N, band, M=100)[inp]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _input_refusal(call, name, 9, 'bounded', m)


def test_y8_magnitude_bound_values():
    """b_m = DBL_MAX/(4m), the double nearest (owner 2026-10-16): the
    module's bound equals own_bound (exact rational) for m = 1..8, 12, 16 and
    1024; b_1 = DBL_MAX/4 exactly, 0x1.fffffffffffffp+1021, and every scaled
    bound b_m 2^-1021 is exact. The Python-float decision agrees with exact
    arithmetic outside the stated band b_m (1 -+ 2^-51) on 16000 entries
    within a relative 6 x 2^-53 of b_m (m = 1, 2, 3, 5; real, imaginary and
    complex directions; about 4800 of them outside the band), so the band
    stated in the module is a property of the rule and not only of the code
    (no entry outside it is decided otherwise)."""
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 1024):
        b = own_bound(m)
        assert sy._magnitude_bound(m) == b, m
        assert Fraction(b*BOUND_SCALE) == Fraction(b)*Fraction(BOUND_SCALE)
        assert abs(Fraction(b)-Fraction(DBL_MAX)/(4*m)) <= Fraction(math.ulp(b))/2
    assert own_bound(1) == float.fromhex('0x1.fffffffffffffp+1021') == 0.25*DBL_MAX
    rng = random.Random(20261016)
    undecided = 0
    for m in (1, 2, 3, 5):
        b = own_bound(m)
        for i in range(4000):
            r = b*(1.0+rng.uniform(-6.0, 6.0)*2.0**-53)
            if i % 3 == 0:
                z = complex(r, 0.0) if i % 2 else complex(0.0, r)
            else:
                t = rng.uniform(0.0, 2.0*math.pi)
                z = complex(r*math.cos(t), r*math.sin(t))
            e = own_over_exact(z, m)
            if e is None:
                undecided += 1
            else:
                assert own_over_float(z, m) == e, (m, z.real.hex(), z.imag.hex())
    assert 0 < undecided < 16000
    report('Y8 bound: random entries within 6 ulps of b_m undecided by exact arithmetic '
           '(of 16000)', undecided)


def _edge_entries(m):
    """(where, z, refused) at the bound b_m, decided by exact arithmetic
    except the two axis entries |z| = b_m (decided by the rule: r = beta,
    accepted): diagonal b_m (1 -+ 2^-49), b_m, 0.9999 b_m, 1.0001 b_m; for
    m >= 2 the (0, 1) entry b_m (1 -+ 2^-49) exp(0.7 i), i b_m, 0.8 b_m (1 +
    i) (modulus 1.13 b_m, each part below b_m) and 0.6 b_m (1 + i) (modulus
    0.85 b_m, |Re| + |Im| = 1.2 b_m)."""
    b = own_bound(m)
    out = [('diag', b*(1.0-EDGE), False), ('diag', b*(1.0+EDGE), True), ('diag', b, False),
           ('diag', 0.9999*b, False), ('diag', 1.0001*b, True)]
    if m >= 2:
        ph = complex(math.cos(0.7), math.sin(0.7))
        out += [('offdiag', b*(1.0-EDGE)*ph, False), ('offdiag', b*(1.0+EDGE)*ph, True),
                ('offdiag', complex(0.0, b), False), ('offdiag', complex(0.8*b, 0.8*b), True),
                ('offdiag', complex(0.6*b, 0.6*b), False)]
    return [(w, complex(z), r) for w, z, r in out]


def _edge_stack(nb, m, k, where, z):
    """2 I in every bin; bin k holds z at (0, 0) ('diag') or z at (0, 1),
    conj z at (1, 0) and b_m on both of those diagonals ('offdiag'): then
    an accepted bin is Hermitian and positive semidefinite (within the
    check_csd tolerance where |z| = b_m)."""
    s = np.tile(2.0*np.eye(m, dtype=complex), (nb, 1, 1))
    if where == 'diag':
        s[k, 0, 0] = z
    else:
        b = own_bound(m)
        s[k, 0, 0] = s[k, 1, 1] = b
        s[k, 0, 1], s[k, 1, 0] = z, z.conjugate()
    return s


@pytest.mark.parametrize('m', (1, 2, 3))
def test_y8_bound_edge_every_input(m):
    """Y8, the magnitude bound at its edge (owner 2026-10-16; implementer
    mutants B1, B2, B4-B7, R2-R4): at band index 5 of a 16-bin stack, each
    entry of _edge_entries(m) is refused as 'must be bounded' (naming b_m and
    m) or accepted, by exact arithmetic (4x outside the stated band) or, on
    an axis at |z| = b_m exactly, by the rule (r = beta: accepted), in each
    CSD and covariance input (S_band of synthesize_csd and expected_welch,
    Sq_band, Se_band); an accepted stack returns finite records (the bound
    keeps the factors, K Sq K^H and the nperseg = 2 expected Welch sum
    finite)."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    assert nb == 16
    for where, z, refused in _edge_entries(m):
        e = own_over_exact(z, m)
        if abs(z) == own_bound(m) and (z.real == 0.0 or z.imag == 0.0):
            assert e is None and own_over_float(z, m) is False
        else:
            assert e is refused, (where, z)
        s = _edge_stack(nb, m, 5, where, z)
        assert own_input_verdict(s) == (('bounded', 5) if refused else None)
        for name, call in _input_calls(s, fs, N, band):
            if refused:
                _input_refusal(call, name, 5, 'bounded', m)
            else:
                _all_returned_finite(call())


@pytest.mark.parametrize('D,Q', ((1, 4), (4, 1), (2, 3)))
def test_y8_bound_uses_each_stack_size(D, Q):
    """Y8: Sq_band is judged with m = Q and Se_band with m = D (implementer
    mutants B3, B4): with |B| = 16 an Sq diagonal entry b_Q (1 + 2^-49) is
    refused naming m = Q and b_Q (1 - 2^-49) accepted, likewise an Se entry
    around b_D. For (1, 4) and (4, 1) the refused entry of the larger stack
    lies below the smaller stack's bound and the accepted entry of the
    smaller stack above the larger stack's bound, so a bound taken from the
    other stack, from |B| or from m^2 entries decides otherwise."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    K = np.zeros((nb, D, Q), dtype=complex)
    for i in range(min(D, Q)):
        K[:, i, i] = 1.0
    sq0 = np.tile(2.0*np.eye(Q, dtype=complex), (nb, 1, 1))
    se0 = np.tile(2.0*np.eye(D, dtype=complex), (nb, 1, 1))
    assert own_bound(4)*(1.0+EDGE) < own_bound(1)*(1.0-EDGE)
    for name, m in (('Sq_band', Q), ('Se_band', D)):
        for factor, refused in ((1.0+EDGE, True), (1.0-EDGE, False)):
            z = own_bound(m)*factor
            stack = (sq0 if name == 'Sq_band' else se0).copy()
            stack[5, 0, 0] = z
            assert own_input_verdict(stack) == (('bounded', 5) if refused else None)
            sq, se = (stack, se0) if name == 'Sq_band' else (sq0, stack)
            call = (lambda: sy.synthesize_modes(K, sq, se, fs, N, band, 1))
            if refused:
                _input_refusal(call, name, 5, 'bounded', m)
            else:
                _all_returned_finite(call())


# entries whose exact modulus lies within the stated band of b_m (m = 1, 2),
# with their class: 'rule-accepts', the rule accepts although |z| rounded to
# the nearest double exceeds b_m; 'rule-refuses', the reverse; 'agree', both
# refuse or both accept. Found by a random search on owl (scratch, numpy
# 2.5.3, X86_V4): there numpy's complex abs of a (16, 1, 1) stack differs
# between the C and the negative-stride layout at four of the m = 1 entries.
# The class is re-derived here (own_rounded_abs).
_BAND_ENTRIES = {
    1: (
        ('-0x1.7d620542ae228p+1018', '-0x1.fdc6967539e49p+1021', 'rule-accepts'),
        ('0x1.f7dc72e3b9f0bp+1021', '-0x1.6bb69f9ff8712p+1019', 'rule-accepts'),
        ('0x1.9fda230f16339p+1020', '0x1.d3e1061e094d3p+1021', 'rule-accepts'),
        ('-0x1.f71233fd7b48ap+1021', '0x1.7ccf127f41640p+1019', 'rule-accepts'),
        ('0x1.cb84617af5c10p+1021', '-0x1.c39c4d57c53c2p+1020', 'rule-accepts'),
        ('0x1.5424d793e97d7p+1020', '0x1.e2ed9693bab4cp+1021', 'rule-accepts'),
        ('-0x1.481158d969a02p+1021', '0x1.8915abbef7e16p+1021', 'rule-refuses'),
        ('-0x1.5748cca3f9098p+1021', '0x1.7bde418215c51p+1021', 'rule-refuses'),
        ('-0x1.de21fa3e64d8ep+1021', '-0x1.6e3dab0c4a5d8p+1020', 'rule-refuses'),
        ('-0x1.922e83aaafcdfp+1021', '0x1.3cd995823f76dp+1021', 'rule-refuses'),
        ('-0x1.2c7a10949f97bp+1021', '-0x1.9e8ea58ceaeccp+1021', 'rule-refuses'),
        ('0x1.48e24b53075e1p+1021', '0x1.8866ea4f37c38p+1021', 'rule-refuses'),
        ('0x1.56704ccacfe03p+1021', '0x1.7ca177d1d18bfp+1021', 'agree'),
        ('-0x1.0790056cd5f51p+1021', '-0x1.b6f3af4dbc42fp+1021', 'agree'),
        ('-0x1.f8fdd5429d6a2p+1021', '-0x1.51b3027642f36p+1019', 'agree'),
        ('0x1.e3cc5b952618fp+1021', '0x1.4f293a450ce17p+1020', 'agree'),
    ),
    2: (
        ('-0x1.b35446844feffp+1020', '-0x1.0d810ff5f61afp+1020', 'rule-accepts'),
        ('-0x1.cc5d56fd67f2cp+1019', '-0x1.c9571acddecc2p+1020', 'rule-accepts'),
        ('-0x1.f4c082fd4bb9dp+1020', '0x1.aaec348f0ff31p+1018', 'rule-accepts'),
        ('0x1.7ddd4c11dc5bcp+1020', '0x1.550ff838d2b24p+1020', 'rule-accepts'),
        ('0x1.0f078ad5026ccp+1020', '-0x1.b261969abcc65p+1020', 'rule-accepts'),
        ('-0x1.f9e246bcad0ecp+1020', '0x1.3b9b675893113p+1018', 'rule-accepts'),
        ('0x1.743270ca59987p+1020', '-0x1.5f9640f080920p+1020', 'rule-refuses'),
        ('0x1.a35ea123189f6p+1020', '-0x1.25b90b44a0fd1p+1020', 'rule-refuses'),
        ('-0x1.73618e5cd7a22p+1020', '0x1.6072dec831ed8p+1020', 'rule-refuses'),
        ('0x1.35883d00ebb70p+1020', '0x1.97d727707989fp+1020', 'rule-refuses'),
        ('-0x1.6afac3faa711cp+1020', '-0x1.6918682a92a23p+1020', 'rule-refuses'),
        ('-0x1.70730f36662ebp+1020', '0x1.638326b5d4315p+1020', 'rule-refuses'),
        ('0x1.04da9778683b4p+1017', '-0x1.fef5ee1f63185p+1020', 'agree'),
        ('0x1.0594020fc81e9p+1020', '-0x1.b82327f8492dbp+1020', 'agree'),
        ('0x1.c6bbf9c9d0587p+1018', '-0x1.f3382cff94992p+1020', 'agree'),
        ('0x1.8a3e9d2d6cc46p+1019', '0x1.d88846b103012p+1020', 'agree'),
    ),
}
# far above every b_m: the round-4 verifier's 1x1 entry (refused in C order
# and accepted in the negative-stride view on AVX512 under the 8bfa138 rule)
# and the two entries of the dropped test_y8_modulus_edge_judged_by_numpy_abs
_VERIFIER_1X1 = ('0x1.71d3f48638373p+1020', '0x1.fde8a3648b429p+1023')
_OLD_ABS_EDGE = (('0x1.6a09e667f3bccp+1023', '0x1.6a09e667f3bccp+1023'),
                 ('0x1.f5ed2236ee115p+1023', '0x1.9441cf2adaf75p+1021'))
LAYOUTS = ('C', 'F', 'negative', 'strided')


def _layout(s, name):
    """The stack s as a C-ordered array, a Fortran-ordered one, a view with a
    negative bin stride, or a view strided in every axis; values unchanged."""
    if name == 'C':
        return np.ascontiguousarray(s)
    if name == 'F':
        return np.asfortranarray(s)
    if name == 'negative':
        return np.ascontiguousarray(s[::-1])[::-1]
    big = np.zeros((2*s.shape[0], 2*s.shape[1], 2*s.shape[2]), dtype=complex)
    big[::2, ::2, ::2] = s
    return big[::2, ::2, ::2]


def _band_stack(m, z, b, k=5, nb=16):
    """m = 1: 2 in every bin, z at bin k; m = 2: BASE2 in every bin, bin k
    [[b, z], [conj z, b]] (b = b_2: accepted on its axis; the bin is then
    positive semidefinite within the check_csd tolerance)."""
    if m == 1:
        s = np.full((nb, 1, 1), 2.0+0j)
        s[k, 0, 0] = z
    else:
        s = np.tile(np.array([[2.0, 0.5-0.25j], [0.5+0.25j, 1.0]]), (nb, 1, 1))
        s[k] = np.array([[b, z], [np.conj(z), b]])
    return s


def _band_cases():
    """(m, z, refused) of _BAND_ENTRIES, each class re-derived here: within
    the band (own_over_exact None), refused by own_over_float, and the
    rounded modulus own_rounded_abs agreeing or not as the class says."""
    out = []
    for m, entries in _BAND_ENTRIES.items():
        b = own_bound(m)
        for re_hex, im_hex, cls in entries:
            z = complex(float.fromhex(re_hex), float.fromhex(im_hex))
            assert own_over_exact(z, m) is None, z
            over = own_over_float(z, m)
            rounded = own_rounded_abs(z) > b
            assert cls == ('agree' if over == rounded else
                           'rule-refuses' if over else 'rule-accepts'), (m, z)
            out.append((m, z, over))
    return out


def _check_layout(s, name):
    v = _layout(s, name)
    assert np.array_equal(v, s)
    if name == 'negative':
        assert v.strides[0] < 0
    if name == 'strided':
        assert not v.flags.c_contiguous and not v.flags.f_contiguous
    if name == 'F' and s.shape[1] > 1:
        assert v.flags.f_contiguous and not v.flags.c_contiguous
    return v


@pytest.mark.parametrize('layout', LAYOUTS)
def test_y8_bound_decision_independent_of_layout(layout):
    """Y8, REV-7c1089b-01 (b) (implementer mutants R1, R6): the decision is
    the stated rule, bitwise, whatever the memory layout. Each of the 32
    entries of _BAND_ENTRIES (within the band of b_1 or b_2, where only the
    rounding of r decides; 24 of them decided otherwise by a correctly
    rounded modulus) at band index 5 of a 16-bin stack in this layout (C,
    Fortran, negative bin stride, strided in every axis) is refused as
    'must be bounded' by S_band (synthesize_csd) and Sq_band exactly when
    own_over_float refuses it. The round-4 verifier's 1x1 entry
    1.623e307 + 1.790e308 i (bin 5 of a (16, 1, 1) stack, 2 elsewhere) and
    the two entries of the dropped abs-edge test (modulus about DBL_MAX, as
    (0, 1) of a 2x2) are refused as bounded in every input and layout."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    assert nb == 16
    for m, z, over in _band_cases():
        s = _check_layout(_band_stack(m, z, own_bound(m)), layout)
        eye = np.tile(np.eye(m, dtype=complex), (nb, 1, 1))
        want = ('bounded', 5) if over else ('other', None)
        assert _bound_outcome(lambda: sy.synthesize_csd(s, fs, N, band, 1)) == want, (m, z)
        assert _bound_outcome(lambda: sy.synthesize_modes(eye, s, None, fs, N, band, 1)) \
            == want, (m, z)
    far = [(1, complex(float.fromhex(_VERIFIER_1X1[0]), float.fromhex(_VERIFIER_1X1[1])))]
    far += [(2, complex(float.fromhex(r), float.fromhex(i))) for r, i in _OLD_ABS_EDGE]
    for m, z in far:
        assert own_over_exact(z, m) is True
        s = _check_layout(_band_stack(m, z, 2.0), layout)
        for name, call in _input_calls(s, fs, N, band):
            _input_refusal(call, name, 5, 'bounded', m)


# NPY_DISABLE_CPU_FEATURES for two dispatch levels below owl's native
# X86_V4 (features this host lacks are ignored by numpy)
_DISPATCH = {'X86_V3': 'X86_V4 AVX512_ICL AVX512_SPR',
             'baseline': 'X86_V3 X86_V4 AVX512_ICL AVX512_SPR'}

_DISPATCH_CHILD = r'''
import json, sys
import numpy as np
from numpy._core._multiarray_umath import __cpu_features__ as F
import msrnoise.synthesis as sy
{helpers}
def outcome(call):
    try:
        call()
    except ValueError as exc:
        msg = str(exc)
        if ' must be bounded (band index ' in msg:
            return int(msg.split('band index ')[1].split(':')[0])
    return None
job = json.loads(sys.stdin.read())
fs, N, band, layouts = job['fs'], job['N'], tuple(job['band']), job['layouts']
out = []
for m, b_hex, re_hex, im_hex in job['cases']:
    b = float.fromhex(b_hex)
    z = complex(float.fromhex(re_hex), float.fromhex(im_hex))
    for name in layouts:
        s = _layout(_band_stack(m, z, b), name)
        eye = np.tile(np.eye(m, dtype=complex), (s.shape[0], 1, 1))
        if job['direct']:
            out.append([outcome(lambda: sy._finite_band(s, 'S')), None,
                        bool((np.abs(s)[5] > b).any())])
        else:
            out.append([outcome(lambda: sy.synthesize_csd(s, fs, N, band, 1)),
                        outcome(lambda: sy.synthesize_modes(eye, s, None, fs, N, band, 1)),
                        bool((np.abs(s)[5] > b).any())])
print(json.dumps(dict(file=sy.__file__, numpy=np.__version__,
                      features={{k: bool(F.get(k)) for k in ('X86_V3', 'X86_V4', 'AVX512F')}},
                      out=out)))
'''


def _dispatch_run(level, cases, *, direct=False, fs=1000.0, N=1000, band=(10.0, 25.0)):
    """The module's bound decisions on cases [(m, z)] in the four layouts,
    from a fresh interpreter (this tree's msrnoise first on PYTHONPATH) with
    NPY_DISABLE_CPU_FEATURES set for level; also numpy's complex abs there,
    for the report. direct: synthesis._finite_band on the stack (the input
    check alone), else synthesize_csd and Sq_band of synthesize_modes."""
    helpers = inspect.getsource(_layout)+'\n'+inspect.getsource(_band_stack)
    code = _DISPATCH_CHILD.format(helpers=helpers)
    src = str(Path(sy.__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['PYTHONPATH'] = src+((os.pathsep+env['PYTHONPATH']) if env.get('PYTHONPATH') else '')
    env['NPY_DISABLE_CPU_FEATURES'] = _DISPATCH[level]
    job = dict(fs=fs, N=N, band=list(band), layouts=list(LAYOUTS), direct=direct,
               cases=[[m, own_bound(m).hex(), z.real.hex(), z.imag.hex()] for m, z in cases])
    out = subprocess.run([sys.executable, '-c', code], input=json.dumps(job),
                         capture_output=True, text=True, env=env, check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert Path(res['file']).resolve() == Path(sy.__file__).resolve()
    assert not res['features']['X86_V4'], res['features']
    if level == 'baseline':
        assert not res['features']['X86_V3'], res['features']
    return res


@pytest.mark.parametrize('level', tuple(_DISPATCH))
def test_y8_bound_decision_at_other_dispatch_levels(level):
    """Y8, REV-7c1089b-01 (b): the decisions of
    test_y8_bound_decision_independent_of_layout (the 32 band entries and
    the far entries, four layouts, S_band of synthesize_csd and Sq_band)
    hold at numpy's X86_V3 (AVX2, the level of tnas) and baseline dispatch
    levels, set by NPY_DISABLE_CPU_FEATURES in a fresh interpreter: each
    equals own_over_float (the far entries: refused). numpy's complex abs
    there, judged against b_m, is reported (count of disagreements with the
    rule), not asserted."""
    cases = [(m, z) for m, z, _ in _band_cases()]
    far = [(1, complex(float.fromhex(_VERIFIER_1X1[0]), float.fromhex(_VERIFIER_1X1[1])))]
    far += [(2, complex(float.fromhex(r), float.fromhex(i))) for r, i in _OLD_ABS_EDGE]
    res = _dispatch_run(level, cases+far)
    want = [5 if (own_over_float(z, m) if (m, z) not in far else True) else None
            for m, z in cases+far for _ in LAYOUTS]
    got = res['out']
    assert len(got) == len(want)
    for (csd, sq, _), w in zip(got, want):
        assert csd == w and sq == w, (level, got, want)
    n_abs = sum(1 for (_, _, a), w in zip(got, want) if a != (w is not None))
    report(f'Y8 bound: numpy complex abs against b_m disagrees with the rule at {level} '
           f'(of {len(got)} entry-layouts)', n_abs)


@full_only
def test_y8_bound_random_band_entries_full():
    """Opt-in (MSRNOISE_ST_P3_FULL=1): 2000 random entries within a relative
    6 x 2^-53 of b_m for each m in (1, 2), placed as in _band_stack, decided
    by the input check alone (synthesis._finite_band) in the four layouts,
    natively and at the X86_V3 and baseline dispatch levels: every decision equals
    own_over_float (and, outside the band, own_over_exact). numpy's complex
    abs against b_m: disagreements reported per level."""
    rng = random.Random(51)
    cases = []
    for m in (1, 2):
        b = own_bound(m)
        for _ in range(2000):
            r = b*(1.0+rng.uniform(-6.0, 6.0)*2.0**-53)
            t = rng.uniform(0.0, 2.0*math.pi)
            cases.append((m, complex(r*math.cos(t), r*math.sin(t))))
    want = []
    for m, z in cases:
        o = own_over_float(z, m)
        e = own_over_exact(z, m)
        assert e is None or e == o
        want += [5 if o else None]*len(LAYOUTS)
    native = []
    for m, z in cases:
        for name in LAYOUTS:
            s = _layout(_band_stack(m, z, own_bound(m)), name)
            try:
                sy._finite_band(s, 'S')
                native.append(None)
            except ValueError as exc:
                assert 'must be bounded (band index 5:' in str(exc), str(exc)
                native.append(5)
    assert native == want
    for level in _DISPATCH:
        got = _dispatch_run(level, cases, direct=True)['out']
        assert [g[0] for g in got] == want, level
        report(f'Y8 bound (full): numpy complex abs disagrees with the rule at {level} '
               f'(of {len(got)})', sum(1 for g, w in zip(got, want) if g[2] != (w is not None)))


def test_y8_1e308_ones_refused():
    """Y8 (owner 2026-10-16): 1e308 ones((2, 2)) (positive semidefinite,
    rank 1, eigenvalue 2e308, which numpy.linalg.eigvalsh returns as inf)
    is refused as 'must be bounded' (b_2 = DBL_MAX/8 = 2.2e307) in every
    input: in every bin (band index 0) and as bin 7 of a stack accepted
    otherwise; 1e308 ones((1, 1)) likewise with m = 1 (b_1 = 4.5e307)."""
    assert not np.all(np.isfinite(np.linalg.eigvalsh(1e308*np.ones((2, 2)))))
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    for m, base in ((2, BASE2), (1, np.array([[2.0+0j]]))):
        every = np.tile(1e308*np.ones((m, m), dtype=complex), (nb, 1, 1))
        one = np.tile(base, (nb, 1, 1))
        one[7] = 1e308*np.ones((m, m))
        for s, k in ((every, 0), (one, 7)):
            assert own_input_verdict(s) == ('bounded', k)
            for name, call in _input_calls(s, fs, N, band, M=100):
                _input_refusal(call, name, k, 'bounded', m)


def test_y8_large_finite_entries_accepted():
    """Y8: entries of modulus 1e300 (far below b_2 = 2.2e307 but with
    squares far above the largest double) are accepted by every CSD and
    covariance input and give finite records and a finite expected Welch
    estimate, so the bound is decided on the scaled parts, not on unscaled
    squares (implementer mutant R2)."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    s = 1e300*np.tile(BASE2, (nb, 1, 1))
    assert own_input_verdict(s) is None
    eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    assert np.all(np.isfinite(sy.synthesize_csd(s, fs, N, band, 1)['x']))
    assert np.all(np.isfinite(sy.expected_welch(s, fs, N, 100, band)['E']))
    res = sy.synthesize_modes(eye, s, s, fs, N, band, 1)
    assert np.all(np.isfinite(res['x'])) and np.all(np.isfinite(res['x_q']))


def _sq_outcome(call):
    """('accepted', None) or (reason, band index) of a synthesis call's Sq
    or input refusal."""
    try:
        call()
    except ValueError as exc:
        msg = str(exc)
        m = re.search(r'band index (\d+)', msg)
        assert m, msg
        for reason in ('finite', 'bounded', 'Hermitian', 'positive semidefinite'):
            if f'must be {reason} (band index' in msg:
                return reason.split()[-1], int(m.group(1))
        raise AssertionError(msg) from None
    return 'accepted', None


def _own_input_verdict(s):
    """The input checks first (own_input_verdict: over the whole band, bin
    by bin), then C2's Sq rule bin by bin (_own_sq_verdict): ('accepted',
    None) or (reason, band index)."""
    return own_input_verdict(s) or _own_sq_verdict(s) or ('accepted', None)


# 17 bins on alternating scales; failures placed around the chunk boundaries
_CHUNK_SCALE = np.array([1e8, 1e-8, 1.0, 1e8, 1e-8, 1e4, 1e-4, 1.0, 1e-8, 1e8, 1.0, 1e-4,
                         1e4, 1e-8, 1.0, 1e8, 1e-8])


def _chunk_cases(n, step):
    """(non-Hermitian, non-PSD, non-finite) band-index sets around every
    chunk boundary b (a multiple of step) for chunks of step bins, plus the
    first and the last bin."""
    cases = [((), (), ())]
    edges = sorted({b for b in range(step, n, step)} | {n-1})
    for b in edges:
        lo = b-1
        cases += [((lo,), (), ()), ((b,), (), ()), ((), (lo,), ()), ((), (b,), ()),
                  ((lo,), (b,), ()), ((b,), (lo,), ()), ((), (), (lo,)), ((), (), (b,)),
                  ((), (0,), (b,)), ((0,), (), (b,))]
        if b+step < n:
            cases += [((b+step,), (lo,), ()), ((lo,), (b+step,), ())]
    cases += [((0,), (), ()), ((), (0,), ()), ((), (), (0,)), ((n-1,), (), ()),
              ((), (n-1,), ()), ((), (), (n-1,))]
    return cases


@pytest.mark.parametrize('step', (1, 2, 3, 4, 5, 8, 16, 17))
def test_c2_sq_check_chunks_keep_decisions(monkeypatch, step):
    """REV-8928dcf-01: the Sq check runs over chunks of bins
    (synthesis._CHECK_CHUNK complex entries per chunk, lowered here to step
    bins of Q = 4: 16 step entries) and must make the decisions of one pass
    over the band. On 17 bins of alternating scales (1e-8 to 1e8, every bin
    the all-ones Q = 4 matrix minus 2e-12 u u^T: accepted), with a
    non-Hermitian bin (1e-6 of its scale), a non-PSD bin (minus 8e-12 u u^T,
    2x outside its own bin's rule) or a NaN placed just before and at every
    chunk boundary, in the next chunk, and at the first and the last bin,
    every outcome (accepted, or the reason and the band index of the first
    failing bin) equals this test's own verdict (_own_input_verdict: the
    input checks first, then bin by bin, the Hermitian test before the
    eigenvalues) and the outcome with one chunk of all 17 bins; accepted
    records are bitwise those of one chunk."""
    fs, N, band = 1000.0, 1000, (10.0, 26.0)
    nb = band_bins(fs, N, band).size
    assert nb == _CHUNK_SCALE.size == 17
    Q = 4
    K = np.tile(np.eye(Q, dtype=complex), (nb, 1, 1))
    good = _CHUNK_SCALE[:, None, None]*np.tile(_ones_minus(Q, 2e-12), (nb, 1, 1))
    with monkeypatch.context() as mp:
        mp.setattr(sy, '_CHECK_CHUNK', nb*Q*Q)
        ref = sy.synthesize_modes(K, good, None, fs, N, band, 7)
    seen = set()
    for nonherm, nonpsd, nonfin in _chunk_cases(nb, step):
        s = good.copy()
        for k in nonpsd:
            s[k] = _CHUNK_SCALE[k]*_ones_minus(Q, 8e-12)
        for k in nonherm:
            s[k, 0, 1] += 1e-6*_CHUNK_SCALE[k]
        for k in nonfin:
            s[k, 2, 3] = complex(np.nan, 0.0)
        want = _own_input_verdict(s)
        call = (lambda: sy.synthesize_modes(K, s, None, fs, N, band, 7))
        with monkeypatch.context() as mp:
            mp.setattr(sy, '_CHECK_CHUNK', nb*Q*Q)
            one = _sq_outcome(call)
        with monkeypatch.context() as mp:
            mp.setattr(sy, '_CHECK_CHUNK', step*Q*Q)
            got = _sq_outcome(call)
            if got[0] == 'accepted':
                res = call()
                assert np.array_equal(res['x'], ref['x'])
                assert np.array_equal(res['L_q'], ref['L_q'])
        assert got == one == want, (step, nonherm, nonpsd, nonfin, got, one, want)
        seen.add(want[0])
    assert seen == {'accepted', 'finite', 'Hermitian', 'semidefinite'}


@pytest.mark.parametrize('step', (1, 2, 3, 7))
def test_csd_input_check_chunks_name_the_first_bin(monkeypatch, step):
    """The input checks of S_band (synthesize_csd, expected_welch), Se_band
    and Sq_band (D = Q = 2) run over chunks of bins: with _CHECK_CHUNK
    lowered to step bins (4 step entries), a NaN in an imaginary part or an
    over-bound entry (1.5e308 (1 + 1j), modulus 2.1e308 > b_2) placed just
    before or at a chunk boundary, or at the first or the last bin, is
    refused naming that band index and its reason, also with a second bad
    bin a chunk later (an infinite real part), so no chunk but the first
    failing one decides (implementer mutant R5); the accepted S_band record
    is bitwise that of the default chunk. Retargeted from
    test_csd_finite_check_chunks_name_the_first_bin, whose modulus entry was
    refused as 'must be finite' under the 8bfa138 rule."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    nb = band_bins(fs, N, band).size
    assert nb == 16
    s0 = np.tile(BASE2, (nb, 1, 1))
    ref = sy.synthesize_csd(s0, fs, N, band, 3)
    with monkeypatch.context() as mp:
        mp.setattr(sy, '_CHECK_CHUNK', step*4)
        assert np.array_equal(sy.synthesize_csd(s0, fs, N, band, 3)['x'], ref['x'])
        places = sorted({b for b in range(step, nb, step)} | {b-1 for b in range(step, nb, step)}
                        | {0, nb-1})
        for k in places:
            for where, v in (('offdiag-imag', np.nan), ('bound', 1.5e308)):
                s = _place_entry(s0, k, where, v)
                if k+step < nb:
                    s = _place_entry(s, k+step, 'diag-real', np.inf)
                kind = _entry_kind(where)
                assert own_input_verdict(s) == (kind, k)
                for name, call in _input_calls(s, fs, N, band, M=100):
                    _input_refusal(call, name, k, kind, 2)


# ===========================================================================
# the final check of the returned records (owner 2026-10-16): finite inputs
# whose products or inverse FFT overflow; the non-finite fields predicted
# here from the records regenerated by C2 in this module's own code
# ===========================================================================

def _final_refusal(call, where, fields, monkeypatch):
    """call() raises ValueError '<where>: the returned <fields, in order>
    must be finite (...)' with every warning an error (no RuntimeWarning
    escapes the module's errstate), with the default check chunk and with
    _CHECK_CHUNK lowered to 1 (the finite check of each array then runs
    over one row of its first axis at a time)."""
    for chunk in (None, 1):
        with monkeypatch.context() as mp:
            if chunk is not None:
                mp.setattr(sy, '_CHECK_CHUNK', chunk)
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                with pytest.raises(ValueError) as exc:
                    call()
        msg = str(exc.value)
        assert type(exc.value) is ValueError, type(exc.value)
        assert msg.startswith(f"{where}: the returned {', '.join(fields)} must be finite ("), \
            (chunk, msg)


def _nonfinite(**arrays):
    """The names of the arrays (in order) holding a NaN or an infinity."""
    with np.errstate(all='ignore'):
        return [k for k, v in arrays.items() if v is not None and not np.all(np.isfinite(v))]


def _own_records(Lfac, xi, scale, bins, N):
    """X (channels, N/2 + 1) and x = irfft(X) from X_j = scale L_j xi_j on
    the band (own code; errstate quiet)."""
    with np.errstate(all='ignore'):
        Xb = scale*np.einsum('bij,bj->bi', Lfac, xi)
        X = np.zeros((Xb.shape[1], N//2+1), dtype=complex)
        X[:, bins] = Xb.T
        return X, np.fft.irfft(X, n=N, axis=-1)


def _wide_case(A=1e307, S=1e307, N=2**14):
    """A 1x1 band of every bin 1..N/2 - 1 with S_j = S and fs chosen so
    that sqrt(N fs/2) sqrt(S) = A: band values |X_j| = A |xi_j| stay finite
    (|xi| < 17) while the inverse FFT's unnormalized sum over 8191 bins of
    random phase exceeds the largest double."""
    fs = 2.0*(A/math.sqrt(S))**2/N
    band = (0.5*fs/N, fs/2-0.5*fs/N)
    bins = band_bins(fs, N, band)
    assert bins.size == N//2-1
    return fs, N, band, bins


def test_final_check_synthesize_csd(monkeypatch):
    """synthesize_csd's final check (implementer mutants F1-F4): (a) fs =
    1e306, N = 1000 (N fs overflows, so sqrt(N fs/2) is inf): x and X are
    named, not L; (b) the wide case: X finite, x not (the inverse FFT
    overflows): only x is named, so the check follows the inverse FFT; (c)
    the same with two channels, only the second overflowing.
    The fields are predicted from records regenerated here (C2 draws, the
    factor sqrt(S) of a diagonal stack)."""
    fs, N = 1e306, 1000
    band = (1.05e304, 2.45e304)
    bins = band_bins(fs, N, band)
    S = np.tile(np.eye(2, dtype=complex), (bins.size, 1, 1))
    xi = regen_xi(np.random.Generator(np.random.PCG64(np.random.SeedSequence(1))), bins.size, 2)
    X, x = _own_records(np.sqrt(S.real).astype(complex), xi, math.sqrt(N*fs/2.0), bins, N)
    assert _nonfinite(x=x, X=X, L=S) == ['x', 'X']
    _final_refusal(lambda: sy.synthesize_csd(S, fs, N, band, 1), 'synthesize_csd', ['x', 'X'],
                   monkeypatch)
    fs, N, band, bins = _wide_case()
    S = np.full((bins.size, 1, 1), 1e307+0j)
    xi = regen_xi(np.random.Generator(np.random.PCG64(np.random.SeedSequence(1))), bins.size, 1)
    X, x = _own_records(np.sqrt(S.real).astype(complex), xi, math.sqrt(N*fs/2.0), bins, N)
    assert np.abs(X).max() < DBL_MAX/4
    assert _nonfinite(x=x, X=X) == ['x']
    _final_refusal(lambda: sy.synthesize_csd(S, fs, N, band, 1), 'synthesize_csd', ['x'],
                   monkeypatch)
    # (c) two channels, only the second overflowing in the inverse FFT: the
    # check must reach every row (with _CHECK_CHUNK = 1, one channel a chunk)
    S = np.tile(np.diag([1e-300, 1e307]).astype(complex), (bins.size, 1, 1))
    xi = regen_xi(np.random.Generator(np.random.PCG64(np.random.SeedSequence(1))), bins.size, 2)
    X, x = _own_records(np.sqrt(S.real).astype(complex), xi, math.sqrt(N*fs/2.0), bins, N)
    assert np.abs(X).max() < DBL_MAX/4 and np.all(np.isfinite(x[0]))
    assert _nonfinite(x=x, X=X) == ['x']
    _final_refusal(lambda: sy.synthesize_csd(S, fs, N, band, 1), 'synthesize_csd', ['x'],
                   monkeypatch)


def test_final_check_synthesize_modes(monkeypatch):
    """synthesize_modes' final check (F1-F4): (a) fs = 1e306 (sqrt(N fs/2)
    inf) with Se: x, X, x_q, X_q and X_e named (not L_q, L_e, K or
    expected_csd), without Se: x, X, x_q, X_q; (b) K_band = 1e305 I, Sq =
    1e-20 I: only expected_csd (K Sq K^H = 1e590) while the records stay
    finite, also with K = 1e305 I at the last bin only; (c) the wide case
    with K = 1e-200, Sq = 1e-300 and Se = 1e307:
    only x (X = K X_q + X_e finite, its inverse FFT not; x_q finite). The
    fields are predicted from records regenerated here (xi_q, then xi_e)."""
    fs, N = 1e306, 1000
    band = (1.05e304, 2.45e304)
    bins = band_bins(fs, N, band)
    nb = bins.size
    eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    assert math.isinf(math.sqrt(N*fs/2.0)) and _nonfinite(K=eye, P=eye@eye@eye) == []
    _final_refusal(lambda: sy.synthesize_modes(eye, eye, eye, fs, N, band, 1),
                   'synthesize_modes', ['x', 'X', 'x_q', 'X_q', 'X_e'], monkeypatch)
    _final_refusal(lambda: sy.synthesize_modes(eye, eye, None, fs, N, band, 1),
                   'synthesize_modes', ['x', 'X', 'x_q', 'X_q'], monkeypatch)
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    bins = band_bins(fs, N, band)
    nb = bins.size
    eye = np.tile(np.eye(2, dtype=complex), (nb, 1, 1))
    K, Sq = 1e305*eye, 1e-20*eye
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(1)))
    Xq, xq = _own_records(np.sqrt(Sq.real).astype(complex), regen_xi(rng, nb, 2),
                          math.sqrt(N*fs/2.0), bins, N)
    X, x = _own_records(K, Xq[:, bins].T, 1.0, bins, N)       # X_j = K_j X_q,j
    with np.errstate(all='ignore'):
        P = K@Sq@K.conj().transpose(0, 2, 1)
    assert _nonfinite(x=x, X=X, x_q=xq, X_q=Xq, expected_csd=P) == ['expected_csd']
    _final_refusal(lambda: sy.synthesize_modes(K, Sq, None, fs, N, band, 1),
                   'synthesize_modes', ['expected_csd'], monkeypatch)
    # (b') the same at the last band bin only (K = I elsewhere): the check must
    # reach every bin (with _CHECK_CHUNK = 1, one bin a chunk)
    K1 = eye.copy()
    K1[-1] = K[-1]
    with np.errstate(all='ignore'):
        P1 = K1@Sq@K1.conj().transpose(0, 2, 1)
    assert np.all(np.isfinite(P1[:-1])) and not np.all(np.isfinite(P1[-1]))
    _final_refusal(lambda: sy.synthesize_modes(K1, Sq, None, fs, N, band, 1),
                   'synthesize_modes', ['expected_csd'], monkeypatch)
    fs, N, band, bins = _wide_case()
    nb = bins.size
    K = np.full((nb, 1, 1), 1e-200+0j)
    Sq = np.full((nb, 1, 1), 1e-300+0j)
    Se = np.full((nb, 1, 1), 1e307+0j)
    scale = math.sqrt(N*fs/2.0)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(1)))
    xi_q, xi_e = regen_xi(rng, nb, 1), regen_xi(rng, nb, 1)
    Xq, xq = _own_records(np.sqrt(Sq.real).astype(complex), xi_q, scale, bins, N)
    Xe, _ = _own_records(np.sqrt(Se.real).astype(complex), xi_e, scale, bins, N)
    X, x = _own_records(np.ones((nb, 1, 1), dtype=complex),
                        (K[:, :, 0]*Xq[:, bins].T)+Xe[:, bins].T, 1.0, bins, N)
    assert np.abs(X).max() < DBL_MAX/4
    assert _nonfinite(x=x, X=X, x_q=xq, X_q=Xq, X_e=Xe) == ['x']
    _final_refusal(lambda: sy.synthesize_modes(K, Sq, Se, fs, N, band, 1),
                   'synthesize_modes', ['x'], monkeypatch)


def test_final_check_modes_hermitian_part(monkeypatch):
    """synthesize_modes' final check judges the RETURNED expected_csd, the
    Hermitian part 0.5 (P + P^H) of P = K Sq K^H (plus Se), not P
    (REV-0752d2c-01 (a); kills verifier mutant V3): (a) D = Q = 1, K =
    1e154, Sq = 1, without and with Se = 1: P = 1e308 is finite, P + P^H =
    2e308 is not, so only expected_csd is named; (b) D = 2, Q = 1, K =
    (1e154 exp(0.7i), 1e-3) at the last band bin only (K = (1, 0)
    elsewhere): the same at one bin, with D != Q; (c) K = 9e153: P + P^H =
    1.62e308 finite, accepted, and expected_csd equals the Hermitian part
    computed here (+ Se). The sum with Se cannot overflow once the Hermitian
    part is finite: its parts are <= DBL_MAX/2 and |Se| <= b_D <= DBL_MAX/4.
    The records are predicted finite from draws regenerated here (xi_q,
    then xi_e)."""
    fs, N, band = 1000.0, 1000, (10.0, 25.0)
    bins = band_bins(fs, N, band)
    nb = bins.size
    scale = math.sqrt(N*fs/2.0)

    def own(K, Sq, Se):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(1)))
        xi_q = regen_xi(rng, nb, K.shape[2])
        Xq, xq = _own_records(np.sqrt(Sq.real).astype(complex), xi_q, scale, bins, N)
        Xb = np.einsum('bdq,bq->bd', K, Xq[:, bins].T)
        if Se is not None:
            Xe, _ = _own_records(np.sqrt(Se.real).astype(complex),
                                 regen_xi(rng, nb, K.shape[1]), scale, bins, N)
            Xb = Xb+Xe[:, bins].T
        else:
            Xe = None
        X, x = _own_records(np.tile(np.eye(K.shape[1], dtype=complex), (nb, 1, 1)), Xb, 1.0,
                            bins, N)
        with np.errstate(all='ignore'):
            P = np.einsum('bdq,bqr,ber->bde', K, Sq, K.conj())
            E = 0.5*(P+P.conj().transpose(0, 2, 1))
            if Se is not None:
                E = E+Se
        return x, X, xq, Xq, Xe, P, E

    one = np.ones((nb, 1, 1), dtype=complex)
    K2 = np.zeros((nb, 2, 1), dtype=complex)
    K2[:, 0, 0] = 1.0
    K2[-1, :, 0] = (1e154*np.exp(0.7j), 1e-3)
    for K, Sq, Se in ((1e154*one, one, None), (1e154*one, one, one), (K2, one, None),
                      (K2, one, np.tile(np.eye(2, dtype=complex), (nb, 1, 1)))):
        x, X, xq, Xq, Xe, P, E = own(K, Sq, Se)
        assert _nonfinite(x=x, X=X, x_q=xq, X_q=Xq, X_e=Xe, K=K, P=P) == []
        assert _nonfinite(expected_csd=E) == ['expected_csd']
        _final_refusal(lambda: sy.synthesize_modes(K, Sq, Se, fs, N, band, 1),
                       'synthesize_modes', ['expected_csd'], monkeypatch)
    for Se in (None, one):
        x, X, xq, Xq, Xe, P, E = own(9e153*one, one, Se)
        assert _nonfinite(x=x, X=X, x_q=xq, X_q=Xq, X_e=Xe, expected_csd=E) == []
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            res = sy.synthesize_modes(9e153*one, one, Se, fs, N, band, 1)
        assert np.array_equal(res['expected_csd'], E)
        _all_returned_finite(res)


def _own_train(seed, H, rate, a, fs, N, bins):
    """X, x and the expected CSD of a constant-amplitude train regenerated
    here (C2: count, then times), void by void."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    T = N/fs
    count = int(rng.poisson(rate*T))
    t = rng.uniform(0.0, T, count)
    om = 2.0*np.pi*grid(fs, N)[bins]
    A = np.zeros(bins.size, dtype=complex)
    for tn in t:
        A += a*(np.cos(om*tn)-1j*np.sin(om*tn))
    with np.errstate(all='ignore'):
        Xb = fs*H*A[:, None]
        X = np.zeros((H.shape[1], N//2+1), dtype=complex)
        X[:, bins] = Xb.T
        x = np.fft.irfft(X, n=N, axis=-1)
        E = 2.0*rate*a*a*np.einsum('bd,be->bde', H, H.conj())
    return count, X, x, E


def test_final_check_poisson_void_train(monkeypatch):
    """poisson_void_train's final check (F1-F4): (a) H = 1e160, fs = 1 kHz:
    only expected_csd (2 rate m2 H H^H = 1e321); (b) fs = 1e303, H = 1e3,
    rate T = 3, bins 1..498: X = fs H A finite (|X| <= count 1e306), its
    inverse FFT not (the void pulses sum about 2 |B| 1e306): only x; (c) fs
    = 1e306, H = 1e3, rate T = 3: x, X and expected_csd. H itself is never
    named (finite input). The fields are predicted from trains regenerated
    here (seed 1)."""
    for fs, N, band, Hv, rate, fields in (
            (1000.0, 1000, (10.0, 25.0), 1e160, 5.0, ['expected_csd']),
            (1e303, 1000, (1e300, 4.98e302), 1e3, 3e300, ['x']),
            (1e306, 1000, (1e303, 4.98e305), 1e3, 3e303, ['x', 'X', 'expected_csd'])):
        bins = band_bins(fs, N, band)
        H = np.full((bins.size, 1), Hv+0j)
        count, X, x, E = _own_train(1, H, rate, 1.0, fs, N, bins)
        assert count >= 1
        assert _nonfinite(x=x, X=X, H=H, expected_csd=E) == fields, (fs, count)
        _final_refusal(lambda: sy.poisson_void_train(H, rate, 1.0, fs, N, band, 1),
                       'poisson_void_train', fields, monkeypatch)


def test_final_check_welch_and_expected_welch(monkeypatch):
    """The estimators' final checks (F1-F4): welch_csd of records 1e160 and
    1e308 (finite; the segment periodograms overflow): S_hat named;
    expected_welch of a 1x1 band 1e307 (below b_1 = 4.5e307) over 16 bins
    (the window-weighted sum overflows): E named. Predicted here by
    scipy.signal.csd of the same records and by own_expected_welch."""
    fs, N, M = 1000.0, 1000, 100
    for v in (1e160, 1e308):
        x = np.full((2, N), v)
        with np.errstate(all='ignore'):
            own = scipy_csd(x[0], x[1], fs, M)[1]
        assert not np.all(np.isfinite(own))
        _final_refusal(lambda: sy.welch_csd(x, fs, M), 'welch_csd', ['S_hat'], monkeypatch)
    band = (10.0, 25.0)
    bins = band_bins(fs, N, band)
    S = np.full((bins.size, 1, 1), 1e307+0j)
    assert own_input_verdict(S) is None
    with np.errstate(all='ignore'):
        assert not np.all(np.isfinite(own_expected_welch(S, bins, N, M)))
    _final_refusal(lambda: sy.expected_welch(S, fs, N, M, band), 'expected_welch', ['E'],
                   monkeypatch)


def test_y8_nperseg_refused():
    """Y8: nperseg odd, > N, or not dividing N is refused by welch_csd and
    expected_welch; a dividing even nperseg is accepted. The non-dividing
    set includes N/M half-integers (M = 16, 80, 400 for N = 1000: N/M =
    62.5, 12.5, 2.5), which M/2 divides, so a test of N % (M/2) instead of
    N % M is caught (REV-aa4675b-01 (b))."""
    S, fs, N, band, bins = small_case(2)
    x = np.random.default_rng(0).standard_normal((2, N))
    half = (16, 80, 400)
    assert all(N % M and not N % (M//2) and (2*N) % M == 0 for M in half)
    for M in (99, 2*N, 48, 120, 0)+half:
        with pytest.raises(ValueError):
            sy.welch_csd(x, fs, M)
        with pytest.raises(ValueError):
            sy.expected_welch(S, fs, N, M, band)
    assert sy.welch_csd(x, fs, 200)['n_segments'] == 9
    assert sy.expected_welch(S, fs, N, 200, band)['E'].shape == (101, 2, 2)


def test_y8_outside_keyword_refused():
    """Y8: outside not in ('refuse', 'flag') is refused on all routes."""
    S, fs, N, band, bins = small_case(2)
    for bad in ('ignore', 'Flag', None, 1):
        for call in _flag_calls(S, fs, N, band, outside=bad):
            with pytest.raises(ValueError):
                call()


def test_y8_train_rate_and_amplitudes_refused():
    """Y8: rate <= 0 or non-finite; amplitudes negative, lo > hi, non-finite,
    of an unknown law or malformed, are refused."""
    S, fs, N, band, bins = small_case(2)
    H = np.ones((bins.size, 2), dtype=complex)
    for rate in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            sy.poisson_void_train(H, rate, 1.0, fs, N, band, 1)
    for amp in (('uniform', -0.5, 1.0), ('uniform', 1.5, 0.5), ('uniform', 0.5, np.inf),
                ('uniform', np.nan, 1.0), -0.2, np.inf, np.nan, ('normal', 0.0, 1.0),
                ('uniform', 0.5)):
        with pytest.raises(ValueError):
            sy.poisson_void_train(H, 5.0, amp, fs, N, band, 1)


# ===========================================================================
# the Poisson void train (default: regeneration on a small case)
# ===========================================================================

def _train_regen(res, H, fs, N, bins, law):
    """count, times and amplitudes regenerated from the seed record (C2:
    count = poisson(rate T), then t = uniform(0, T, count), then the
    amplitudes), and X_d,j = fs H_d,j sum_n a_n exp(-i omega_j t_n) summed
    void by void."""
    T = N/fs
    rng = regen_rng(res['seed_record'])
    count = int(rng.poisson(res['rate_per_s']*T))
    t = rng.uniform(0.0, T, count)
    a = rng.uniform(law[1], law[2], count) if law[0] == 'uniform' else np.full(count, law[1])
    om = 2.0*np.pi*grid(fs, N)[bins]
    A = np.zeros(bins.size, dtype=complex)
    for tn, an in zip(t, a):
        ph = om*tn
        A += an*(np.cos(ph)-1j*np.sin(ph))
    return count, t, a, fs*H*A[:, None]


def small_train_H(fs, N, band):
    bins = band_bins(fs, N, band)
    f = grid(fs, N)[bins]
    H = np.stack([1.0/(1.0+1j*f/10.0), 0.5*np.exp(-2j*np.pi*f*0.02)/(1.0+1j*f/10.0),
                  2.0/(1.0+(f/20.0)**2)+0j], axis=1)
    return H, bins


@pytest.mark.parametrize('law', (('uniform', 0.5, 1.5), ('constant', 0.8)),
                         ids=('uniform', 'constant'))
def test_train_regeneration_and_campbell_record(law):
    """Y7 record on a small case (default suite): count, times and
    amplitudes equal the regeneration from the seed record bitwise; X equals
    fs H sum_n a_n exp(-i omega t_n) within 1e-12; Y1 and Y2; m2 =
    (lo^2 + lo hi + hi^2)/3 = 13/12 (or a^2) and expected_csd = 2 nu m2 H
    H^H within 1e-15; the rate and the amplitude law recorded."""
    fs, N, band = 500.0, 2**12, (1.0, 50.0)
    H, bins = small_train_H(fs, N, band)
    amp = law if law[0] == 'uniform' else law[1]
    res = sy.poisson_void_train(H, RATE_Y7, amp, fs, N, band, spawn(4)[3])
    count, t, a, Xref = _train_regen(res, H, fs, N, bins, law)
    assert res['count'] == count and count > 10
    assert np.array_equal(res['times_s'], t) and np.array_equal(res['amplitudes'], a)
    assert e_rel(res['X'][:, bins].T, Xref) <= 1e-12
    m = y1_metrics(res, bins)
    assert m['real'] and m['zero_outside'] and m['e_y1'] <= 1e-13
    assert y2_metric(res['x'], res['X'], bins)[0] <= 1e-12
    m2 = 13.0/12.0 if law[0] == 'uniform' else 0.64
    assert res['m2'] == pytest.approx(m2, rel=2e-16)
    ref = 2.0*RATE_Y7*m2*outer(H, H)
    assert e_rel(res['expected_csd'], ref) <= 1e-15
    assert res['rate_per_s'] == RATE_Y7
    assert tuple(res['amplitude_law']) == tuple(law)
    assert np.array_equal(res['H'], H)


def _train_chunks(count, nb, chunk):
    """The number of void chunks for a chunk of `chunk` complex entries
    (at least one void per chunk) and the voids in the last one."""
    step = max(1, chunk//nb)
    n = -(-count//step)
    return n, count-(n-1)*step


def test_train_multi_chunk_accumulation(monkeypatch):
    """REV-aa4675b-01 (a): the void train summed over several chunks of its
    phase matrix. The small uniform-law train of the regeneration test above
    (401 bins, 38 voids) runs in one chunk at the module's chunk
    size; with the chunk lowered to 7 x |B| (7 voids a chunk, a partial
    last chunk), to |B| (one void a chunk) and to 1 entry (below one bin
    row: still one void a chunk), the count, times and amplitudes are
    bitwise those of the one-chunk run and X equals this module's
    void-by-void sum within 1e-12 and the one-chunk X within 1e-13 (both
    relative to max|X|); x is irfft(X)."""
    fs, N, band = 500.0, 2**12, (1.0, 50.0)
    law = ('uniform', 0.5, 1.5)
    H, bins = small_train_H(fs, N, band)
    nb = bins.size
    seed = spawn(4)[3]
    one = sy.poisson_void_train(H, RATE_Y7, law, fs, N, band, seed)
    count, t, a, Xref = _train_regen(one, H, fs, N, bins, law)
    assert one['count'] == count and count > 20
    assert _train_chunks(count, nb, sy._CHUNK)[0] == 1
    X1 = one['X'][:, bins].T
    assert e_rel(X1, Xref) <= 1e-12
    for chunk in (7*nb, nb, 1):
        n_chunks, last = _train_chunks(count, nb, chunk)
        assert n_chunks >= 3
        if chunk == 7*nb:
            assert 0 < last < 7, (count, last)
        with monkeypatch.context() as mp:
            mp.setattr(sy, '_CHUNK', chunk)
            res = sy.poisson_void_train(H, RATE_Y7, law, fs, N, band, seed)
        assert res['count'] == count
        assert np.array_equal(res['times_s'], t) and np.array_equal(res['amplitudes'], a)
        Xc = res['X'][:, bins].T
        assert e_rel(Xc, Xref) <= 1e-12, chunk
        assert e_rel(Xc, X1) <= 1e-13, chunk
        m = y1_metrics(res, bins)
        assert m['real'] and m['zero_outside'] and m['e_y1'] <= 1e-13
        assert np.array_equal(res['expected_csd'], one['expected_csd'])


def test_train_long_crosses_the_chunk_size():
    """REV-aa4675b-01 (a), without patching the module: a train of about
    4900 voids on 2047 bins (rate 600/s, T = 8.192 s, every bin 1..N/2 - 1
    at fs = 500 Hz, N = 2^12) has count x |B| above the module's chunk size
    (asserted), so it runs in at least two chunks; the count, times and
    amplitudes are bitwise the regeneration from the seed record and X is
    this module's void-by-void sum within 1e-12 of max|X|."""
    fs, N = 500.0, 2**12
    band = (fs/N, fs/2-fs/N)
    law = ('uniform', 0.2, 2.0)
    rate = 600.0
    bins = band_bins(fs, N, band)
    assert np.array_equal(bins, np.arange(1, N//2))
    f = grid(fs, N)[bins]
    H = np.stack([1.0/(1.0+1j*f/10.0), 0.3*np.exp(-2j*np.pi*f*0.004)+0j], axis=1)
    res = sy.poisson_void_train(H, rate, law, fs, N, band, spawn(6)[5])
    count, t, a, Xref = _train_regen(res, H, fs, N, bins, law)
    assert res['count'] == count
    assert count*bins.size > sy._CHUNK
    assert _train_chunks(count, bins.size, sy._CHUNK)[0] >= 2
    assert np.array_equal(res['times_s'], t) and np.array_equal(res['amplitudes'], a)
    assert e_rel(res['X'][:, bins].T, Xref) <= 1e-12


# ===========================================================================
# FULL: T-C (C4, Y1-Y4, Y6), Y7, Y9 (c)
# ===========================================================================

@functools.lru_cache(maxsize=None)
def tc_build():
    """C4: flowing_system(slab_1d(100, 512), msr_1g_flowing, 8 s loop, r = 1,
    verified band (0.1, 1e3) rad/s, zero-flux faces; D_1D (16 detectors);
    void_terms (defaults); field_csd of propagating(S_in = 1, l = 20 cm) on
    omega = 2 pi f_j, j in B (623 bins); S_e = diag(1e-3 max_B S_y,dd) added;
    and the l = inf rank-1 factor (Y7, Y9 (c))."""
    import test_noise_field_p1 as p1
    from msrnoise import config, noise_field as nf, noise_sim as ns
    from msrnoise.mesh import slab_1d
    d = config.load_yaml(ROOT/'configs'/'materials'/'msr_1g_flowing.yaml')
    system = ns.flowing_system(slab_1d(100.0, 512), d['medium'], d['precursors'], 8.0, 1.0,
                               verified_band_rad_s=(0.1, 1e3), left='zero_flux',
                               right='zero_flux')
    dets = p1.d1d(1, True)
    terms = nf.void_terms(system)
    bins = band_bins(FS_C, N_C, BAND_C)
    omega = 2.0*np.pi*grid(FS_C, N_C)[bins]
    r20 = nf.field_csd(system, dets, terms, nf.propagating(system, 1.0, ell=20.0), omega)
    rinf = nf.field_csd(system, dets, terms, nf.propagating(system, 1.0), omega)
    Sy = r20['S_y']
    apsd_max = np.real(np.einsum('bdd->bd', Sy)).max(axis=0)
    Se = np.tile(np.diag(1e-3*apsd_max).astype(complex), (bins.size, 1, 1))

    def mask(r):
        return r['propagating_unverified'] | r['below_verified_band'] | r['above_verified_band']
    prov = {k: r20[k] for k in ('covariance', 'propagating_verification', 'detectors',
                                'system')}
    return dict(bins=bins, omega=omega, S=Sy+Se, Se=Se, n_det=len(dets),
                unverified=mask(r20), unverified_inf=mask(rinf), H=rinf['rank1_factor'],
                vb=tuple(r20['verified_band_hz']), provenance=prov)


@functools.lru_cache(maxsize=None)
def tc_set():
    b = tc_build()
    return csd_campaign(b['S'], FS_C, N_C, M_C, BAND_C, R_C, y5a_records=1,
                        verified_band_hz=b['vb'], outside='flag', unverified=b['unverified'],
                        provenance=b['provenance'])


@functools.lru_cache(maxsize=None)
def y7_set():
    b = tc_build()
    bins, H = b['bins'], b['H']
    ks = welch_bins_in_band(FS_C, M_C, BAND_C)
    kw = dict(verified_band_hz=b['vb'], outside='flag', unverified=b['unverified_inf'])
    out = dict(bins=bins, ks=ks, e_regen=[], regen_exact=[], e_y1=[], real=[],
               zero_outside=[], e_y2=[], C=[], Shat=[], kurt=[], kurt_gauss=[], counts=[],
               e_expected=[])
    expected = None
    for r, ss in enumerate(spawn(R_C)):
        res = sy.poisson_void_train(H, RATE_Y7, AMP_Y7, FS_C, N_C, BAND_C, ss, **kw)
        count, t, a, Xref = _train_regen(res, H, FS_C, N_C, bins, AMP_Y7)
        out['regen_exact'].append(res['count'] == count and np.array_equal(res['times_s'], t)
                                  and np.array_equal(res['amplitudes'], a))
        out['counts'].append(count)
        out['e_regen'].append(e_rel(res['X'][:, bins].T, Xref))
        m = y1_metrics(res, bins)
        for k in ('e_y1', 'real', 'zero_outside'):
            out[k].append(m[k])
        e2, C = y2_metric(res['x'], res['X'], bins)
        out['e_y2'].append(e2)
        out['C'].append(C)
        out['Shat'].append(sy.welch_csd(res['x'], FS_C, M_C)['S_hat'][ks])
        out['kurt'].append(float(scipy.stats.kurtosis(res['x'][0])))
        if expected is None:
            expected = res['expected_csd']
            out['first'] = {k: res[k] for k in ('m2', 'flags', 'rate_per_s', 'amplitude_law')}
        out['e_expected'].append(e_rel(res['expected_csd'], expected))
        g = sy.synthesize_csd(expected, FS_C, N_C, BAND_C, ss, **kw)
        out['kurt_gauss'].append(float(scipy.stats.kurtosis(g['x'][0])))
    out['C'] = np.array(out['C'])
    out['Shat'] = np.array(out['Shat'])
    out['expected'] = expected
    out['ew'] = sy.expected_welch(expected, FS_C, N_C, M_C, BAND_C)
    out['E_own'] = own_expected_welch(expected, bins, N_C, M_C)
    return out


@functools.lru_cache(maxsize=None)
def y9c_set():
    b = tc_build()
    nb = b['bins'].size
    K = b['H'][:, :, None]
    Sq = np.ones((nb, 1, 1), dtype=complex)
    out = modes_campaign(K, Sq, b['Se'], FS_C, N_C, M_C, BAND_C, R_C,
                         verified_band_hz=b['vb'], outside='flag', unverified=b['unverified_inf'])
    S = outer(b['H'], b['H'])+b['Se']
    out['ew'] = sy.expected_welch(S, FS_C, N_C, M_C, BAND_C)
    return out


@full_only
def test_c4_t_c_flags_carried():
    """C4 (OQ-22 (a)): T-C has 16 detectors and 623 bins (j = 3..625,
    0.1438-29.96 rad/s); every bin is propagating_unverified (512 cells), so
    with outside='flag' the records carry the mask (all 623 True), its count
    and the verified band (0.1, 1e3) rad/s in Hz (no bin outside it); the
    provenance (covariance, propagating_verification, detectors, system) is
    carried verbatim; with outside='refuse' synthesis is refused at j = 3."""
    b = tc_build()
    assert b['n_det'] == 16 and b['S'].shape == (623, 16, 16)
    assert np.array_equal(b['bins'], np.arange(3, 626))
    assert b['unverified'].dtype == bool and b['unverified'].all()
    assert b['unverified_inf'].all()
    assert b['vb'] == pytest.approx((0.1/(2*np.pi), 1e3/(2*np.pi)), rel=1e-15)
    fl = tc_set()['first']['flags']
    assert fl['outside'] == 'flag' and fl['n_unverified'] == 623 and fl['n_flagged'] == 623
    assert np.array_equal(fl['unverified'], b['unverified'])
    assert fl['n_below_verified_band'] == 0 and fl['n_above_verified_band'] == 0
    assert tuple(fl['verified_band_hz']) == b['vb']
    assert tc_set()['first']['provenance'] is b['provenance']
    with pytest.raises(ValueError) as exc:
        sy.synthesize_csd(b['S'], FS_C, N_C, BAND_C, spawn(1)[0], verified_band_hz=b['vb'],
                          unverified=b['unverified'])
    assert re.search(r'\bj\s*=\s*3\b', str(exc.value)), str(exc.value)
    assert y7_set()['first']['flags']['n_unverified'] == 623


@full_only
def test_t_c_y1_y1b_y2():
    """T-C: Y1 (<= 1e-13, real, zero outside B), Y1b (X from the regenerated
    draws, L against this module's eigh, L L^H against S, each <= 1e-13) and
    Y2 (<= 1e-12) on every record; Y5a bitwise on the first record and S_hat
    Hermitian within 1e-14."""
    c = tc_set()
    assert c['records'] == [(ENTROPY, (r,)) for r in range(R_C)]
    assert all(c['real']) and all(c['zero_outside'])
    for key, tol in (('e_y1', 1e-13), ('e_y1b_X', 1e-13), ('e_y1b_L', 1e-13),
                     ('e_y1b_LL', 1e-13), ('e_y2', 1e-12), ('herm', 1e-14)):
        assert max(c[key]) <= tol, (key, max(c[key]))
    assert c['y5a'] == [True]
    report('T-C max e (Y1, Y1b X, L, LL, Y2)', [max(c[k]) for k in (
        'e_y1', 'e_y1b_X', 'e_y1b_L', 'e_y1b_LL', 'e_y2')])
    report('T-C largest clipped ratio', c['first']['largest_clipped_ratio'])


@full_only
def test_t_c_y3_variance():
    """T-C Y3 (gate): m = 136, Sidak at R = 32 (5.3736)."""
    c = tc_set()
    v = var_t(c['C'], c['E_var'])
    assert v['m'] == 136 and round(v['tcrit'], 4) == 5.3736
    report('Y3 T-C max|t| (t_crit)', [v['max_abs_t'], v['tcrit']])
    assert v['max_abs_t'] <= v['tcrit'], v


@full_only
def test_t_c_y4_welch_and_own_formula():
    """T-C Y4 (gate): the Welch bins k = 1..39 in the band; the detector noise
    is independent per channel, so nothing is excluded (m = 39 x 256 = 9984,
    6.8906); expected_welch against the formula written here within 1e-12."""
    c = tc_set()
    assert np.array_equal(c['ks'], np.arange(1, 40))
    e = e_rel(c['ew']['E'], c['E_own'])
    report('expected_welch vs own T-C', e)
    assert e <= 1e-12, e
    v = welch_t(c['Shat'], c['ew']['E'][c['ks']], c['ks'])
    assert v['excluded'] == [] and v['m'] == 9984 and round(v['tcrit'], 4) == 6.8906
    report('Y4 T-C max|t| (t_crit, m)', [v['max_abs_t'], v['tcrit'], v['m']])
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'])


@full_only
def test_t_c_y6_leakage_reported():
    """Y6 (reported) on T-C and Y7: e(expected_welch, S) over k >= 10 in the
    band, S the band value at j = k N/M."""
    for name, S, ew in (('T-C', tc_build()['S'], tc_set()['ew']),
                        ('Y7', y7_set()['expected'], y7_set()['ew'])):
        bins = tc_build()['bins']
        ks = np.arange(10, 40)
        idx = np.searchsorted(bins, ks*(N_C//M_C))
        assert np.array_equal(bins[idx], ks*(N_C//M_C))
        e = e_rel(ew['E'][ks], S[idx])
        report(f'Y6 {name}', e)
        assert np.isfinite(e)


@full_only
def test_y7_train_records():
    """Y7 records: every train regenerates bitwise from its seed record
    (count, times, amplitudes) and its X within 1e-12; Y1 and Y2; m2 =
    13/12; expected_csd = 2 nu m2 H H^H (within 1e-15) and the same for every
    record; the l = inf flags (all 623) carried."""
    c = y7_set()
    b = tc_build()
    assert all(c['regen_exact'])
    assert max(c['e_regen']) <= 1e-12, max(c['e_regen'])
    assert all(c['real']) and all(c['zero_outside'])
    assert max(c['e_y1']) <= 1e-13 and max(c['e_y2']) <= 1e-12
    assert c['first']['m2'] == pytest.approx(13.0/12.0, rel=2e-16)
    ref = 2.0*RATE_Y7*(13.0/12.0)*outer(b['H'], b['H'])
    assert e_rel(c['expected'], ref) <= 1e-15
    assert max(c['e_expected']) == 0.0
    assert c['first']['flags']['n_unverified'] == 623
    report('Y7 counts (min, max, mean)', [min(c['counts']), max(c['counts']),
                                          float(np.mean(c['counts']))])


@full_only
def test_y7_campbell_variance_and_welch():
    """Y7 (gate): Y3 on the train (the Campbell variance; m = 136, 5.3736)
    and Y4 against the expected Welch of 2 nu m2 H H^H (k = 1..39). The
    absolute and own channels of one detector are proportional (own = absolute
    over the static reading), so exactly the imaginary parts of those eight
    pairs are excluded at every Welch bin (8 x 39 = 312; m = 9672); the
    expected_welch against the formula written here within 1e-12. Reported:
    the seed-mean excess kurtosis of x_0 and its Gaussian baseline
    (synthesize_csd of the same expected CSD and seeds)."""
    c = y7_set()
    e = e_rel(c['ew']['E'], c['E_own'])
    report('expected_welch vs own Y7', e)
    assert e <= 1e-12, e
    v3 = var_t(c['C'], np.real(c['expected']).sum(axis=0)*(FS_C/N_C))
    assert v3['m'] == 136
    v4 = welch_t(c['Shat'], c['ew']['E'][c['ks']], c['ks'])
    want = sorted((int(k), d, d+8, 'im') for k in range(1, 40) for d in range(8))
    report('Y7 Y3 max|t| (t_crit)', [v3['max_abs_t'], v3['tcrit']])
    report('Y7 Y4 max|t| (t_crit, m, n excluded)',
           [v4['max_abs_t'], v4['tcrit'], v4['m'], len(v4['excluded'])])
    REPORT['Y7 Y4 exclusions'] = v4['excluded']
    kt, kg = np.array(c['kurt']), np.array(c['kurt_gauss'])
    report('Y7 seed-mean excess kurtosis of x_0 (train, Gaussian baseline, their sems)',
           [float(kt.mean()), float(kg.mean()), float(kt.std(ddof=1)/np.sqrt(kt.size)),
            float(kg.std(ddof=1)/np.sqrt(kg.size))])
    assert sorted(v4['excluded']) == want
    assert v4['m'] == 9984-312
    assert v3['max_abs_t'] <= v3['tcrit'], v3
    assert v4['max_abs_t'] <= v4['tcrit'], (v4['max_abs_t'], v4['tcrit'])


@full_only
def test_y9c_modes_rank1_void():
    """Y9 (c) (gate): T-C's rank-1 void through synthesize_modes (K =
    rank1_factor[:, :, None], Sq = 1, Se = T-C's S_e, R = 32): Y1, Y1b and Y2
    on every record, and Y4 against expected_welch(m m^H + S_e) (nothing
    excluded: m = 9984)."""
    c = y9c_set()
    assert all(c['real']) and all(c['zero_outside'])
    for key in ('e_y1', 'e_y1_q', 'e_y1b_X', 'e_y1b_Xq', 'e_y1b_Xe', 'e_y1b_Le',
                'e_y1b_LLe'):
        assert max(c[key]) <= 1e-13, (key, max(c[key]))
    assert max(c['e_y2']) <= 1e-12
    v = welch_t(c['Shat'], c['ew']['E'][c['ks']], c['ks'])
    report('Y9c Y4 max|t| (t_crit, m)', [v['max_abs_t'], v['tcrit'], v['m']])
    assert v['excluded'] == [] and v['m'] == 9984
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'])


# ===========================================================================
# Card TASK-20261012-03 P6d amendment 4 (2026-11-05; owner OQ-67 (a)): the
# opt-in factor='cholesky' of synthesize_csd. References written here: the
# factor by this module's own numpy.linalg.cholesky per bin (lower, positive
# real diagonal, L L^H = S_j), the draws regenerated from the seed record
# (regen_rng, regen_xi), X_j = sqrt(N fs/2) L_j xi_j and x = irfft(X, n=N);
# the default path against 8645cec's synthesis.py (git show; skips outside a
# clone holding the commit, as CI's shallow checkout) and, without git,
# against this module's own eigh factor (own_factor). Mutants (implementer's
# list): MF58 (default switched to 'cholesky'), MF59 (the upper factor, L^H L
# = S), MF61 ('cholesky' clipping instead of refusing a non-PD bin).
# ===========================================================================

P6D_FS, P6D_N = 500.0, 4096
P6D_BAND = (500.0*3/4096, 500.0*40/4096)        # bins 3..40


def p6d_bins():
    f = np.fft.rfftfreq(P6D_N, d=1.0/P6D_FS)
    return np.flatnonzero((f >= P6D_BAND[0]) & (f <= P6D_BAND[1]))


def p6d_repeated_csd(n_bins, na=4, nx=3, seed=11):
    """A disk-like CSD with repeated eigenvalues (amendment 4, 4A.2): the
    detector noise repeats over the na azimuths of each of the nx heights
    (nx distinct levels among D = na nx detectors), plus a rank-2 signal per
    bin; positive definite."""
    rng = np.random.default_rng(seed)
    D = na*nx
    noise = np.tile(np.array([0.7, 1.3, 2.1])[:nx], na)
    out = np.empty((n_bins, D, D), dtype=complex)
    for j in range(n_bins):
        V = rng.standard_normal((D, 2))+1j*rng.standard_normal((D, 2))
        out[j] = np.diag(noise)+0.3*V@V.conj().T
        out[j] = 0.5*(out[j]+out[j].conj().T)
    return out


def p6d_pure_repeat(n_bins, D=6):
    """S_j = 2 I + v v^H: D - 1 equal eigenvalues (2) at every bin."""
    v = np.exp(1j*np.arange(D)*0.7)/math.sqrt(D)
    S = 2.0*np.eye(D)+np.outer(v, v.conj())
    return np.broadcast_to(S, (n_bins, D, D)).copy()


def own_cholesky_record(S, res):
    """X and x from this module's own cholesky factor and the draws
    regenerated from res's seed record."""
    bins = res['bins']
    L = np.stack([np.linalg.cholesky(a) for a in S])
    rng = regen_rng(res['seed_record'])
    xi = regen_xi(rng, bins.size, S.shape[1])
    Xb = np.sqrt(P6D_N*P6D_FS/2.0)*np.einsum('jab,jb->ja', L, xi)
    X = np.zeros((S.shape[1], P6D_N//2+1), dtype=complex)
    X[:, bins] = Xb.T
    return L, X, np.fft.irfft(X, n=P6D_N, axis=-1)


def test_p6d_cholesky_factor_form_and_covariance():
    """MF59: with factor='cholesky' the returned L_j is lower triangular with a
    positive real diagonal, L_j L_j^H = S_j within 1e-14 (per bin, abs-max),
    and L_j is this module's numpy.linalg.cholesky(S_j); the record is X_j =
    sqrt(N fs/2) L_j xi_j from the regenerated draws (1e-13, as Y1b) and x =
    irfft(X); the result records factor 'cholesky' (and its definition), the
    clipping record reads 0 and names the factor."""
    bins = p6d_bins()
    for S in (p6d_repeated_csd(bins.size), p6d_pure_repeat(bins.size)):
        res = sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, np.random.SeedSequence([20261022, 9]),
                                factor='cholesky')
        L = res['L']
        assert np.array_equal(res['bins'], bins)
        assert np.all(np.triu(L, 1) == 0)
        d = np.diagonal(L, axis1=1, axis2=2)
        assert np.all(d.imag == 0) and np.all(d.real > 0)
        assert per_bin_rel(L@np.conj(np.swapaxes(L, 1, 2)), S) <= 1e-14
        Lo, X, x = own_cholesky_record(S, res)
        assert per_bin_rel(L, Lo) <= 1e-15
        assert e_rel(res['X'], X) <= 1e-13
        assert e_rel(res['x'], x) <= 1e-13
        assert res['factor'] == 'cholesky'
        assert 'cholesky' in res['definition']
        clip = res['clipping']
        assert clip['largest_clipped_ratio'] == 0.0 and clip['n_bins_clipped'] == 0
        assert clip['largest_clipped_bin'] is None and 'cholesky' in clip['definition']
        assert res['largest_clipped_ratio'] == 0.0
        # the eigh factor of the same S is not triangular (the two draws differ)
        eig = sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, np.random.SeedSequence([20261022, 9]))
        assert eig['factor'] == 'eigh' and not np.all(np.triu(eig['L'], 1) == 0)


def test_p6d_default_is_eigh_and_explicit_eigh_is_the_default():
    """MF58: the default factor is 'eigh': explicit factor='eigh' gives the
    default result bit for bit (x, X, L, clipping), it records 'eigh', and
    its L is this module's own eigh factor (own_factor, 1e-13 as Y1b); the
    default definition string is the original one."""
    bins = p6d_bins()
    S = p6d_repeated_csd(bins.size)
    seed = np.random.SeedSequence([20261022, 9])
    a = sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, seed)
    b = sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, seed, factor='eigh')
    for k in ('x', 'X', 'L'):
        assert a[k].tobytes() == b[k].tobytes(), k
    assert a['clipping'] == b['clipping'] and a['factor'] == b['factor'] == 'eigh'
    assert a['definition'] == 'X_j = sqrt(N fs/2) L_j xi_j on B; x = irfft(X, n=N)'
    Lo, _ = own_factor(S)
    assert per_bin_rel(a['L'], Lo) <= 1e-13


@pytest.mark.parametrize('kind', ('singular', 'slightly_negative', 'indefinite'))
def test_p6d_cholesky_refuses_a_bin_that_is_not_positive_definite(kind):
    """MF61: 'cholesky' refuses (ValueError naming the band index and the bin)
    a bin whose S_j is not positive definite, where 'eigh' clips (within
    check_csd's tolerance) or refuses (beyond it); nothing is clipped with
    the Cholesky factor."""
    bins = p6d_bins()
    S = p6d_pure_repeat(bins.size, D=3)
    k = 5
    v = np.array([1.0, 1.0j, -1.0])
    if kind == 'singular':
        S[k] = np.outer(v, v.conj())                       # PSD, rank 1
    elif kind == 'slightly_negative':
        S[k] = np.outer(v, v.conj())-1e-14*np.eye(3)       # within check_csd's tolerance
    else:
        S[k] = np.diag([1.0, -1.0, 1.0]).astype(complex)
    # an indefinite bin beyond check_csd's tolerance is refused by check_csd first
    msg = rf'band index {k} \(bin {bins[k]}\)' if kind != 'indefinite' else 'positive'
    with pytest.raises(ValueError, match=msg):
        sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, 3, factor='cholesky')
    if kind != 'indefinite':
        res = sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, 3)
        assert res['clipping']['n_bins_clipped'] >= (1 if kind == 'slightly_negative' else 0)
    else:
        with pytest.raises(ValueError):
            sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, 3)


def test_p6d_factor_refusals():
    bins = p6d_bins()
    S = p6d_pure_repeat(bins.size, D=2)
    for bad in ('Cholesky', 'qr', None, 1, True, ('eigh',)):
        with pytest.raises(ValueError, match='factor must be one of'):
            sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, 3, factor=bad)


def _old_synthesis(sha, tmp_path):
    """synthesis.py of commit sha (git show; GIT_* stripped), loaded as
    msrnoise._synthesis_<sha> beside the current modules (its relative import
    of spectra resolves to this tree's, unchanged since 8645cec); skips
    outside a clone that holds the commit (CI's shallow checkout)."""
    import importlib.util
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        r = subprocess.run(['git', '-C', str(ROOT), 'show', f'{sha}:src/msrnoise/synthesis.py'],
                           env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip('git is not available')
    if r.returncode != 0:
        pytest.skip(f'commit {sha} is not in this clone')
    path = tmp_path/f'synthesis_{sha}.py'
    path.write_text(r.stdout)
    spec = importlib.util.spec_from_file_location(f'msrnoise._synthesis_{sha}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p6d_default_path_bitwise_against_8645cec(tmp_path):
    """Amendment 4, R1''': the default path (factor omitted) is 8645cec's,
    bit for bit, on fixed inputs: a CSD with repeated eigenvalues, a random
    positive definite one, a PSD singular one whose clipping is recorded,
    through synthesize_csd, synthesize_modes and poisson_void_train (every
    array output byte-equal, every other key equal; the new key 'factor'
    only added)."""
    old = _old_synthesis('8645cec', tmp_path)
    if sys.version_info >= (3, 13):
        # 8645cec's kernel probe passes bytes to ctypes.CDLL, which 3.13+ refuses (it then reports
        # no kernel: TASK-20261204-04 F1). Only that probe is swapped for the fixed one, so
        # seed_record's kernel fields are judged against the running probe; every other field
        # and every array stays bit for bit. On 3.12 the old module is used as it is.
        old._blas_kernel = sy._blas_kernel
    bins = p6d_bins()
    nb = bins.size
    rng = np.random.default_rng(5)
    v = rng.standard_normal((nb, 3, 1))+1j*rng.standard_normal((nb, 3, 1))
    sets = [p6d_repeated_csd(nb), p6d_pure_repeat(nb),
            v@np.conj(np.swapaxes(v, 1, 2))]
    seeds = [np.random.SeedSequence([20261022, 9]).spawn(3)[i] for i in range(3)]

    def same(a, b):
        assert set(a) - set(b) <= {'factor'} and set(b) <= set(a), (set(a) ^ set(b))
        for k in b:
            if isinstance(b[k], np.ndarray):
                assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k
            elif k not in ('numpy_version', 'scipy_version'):
                assert a[k] == b[k] if not isinstance(b[k], dict) else \
                    json.dumps(a[k], sort_keys=True, default=str) == \
                    json.dumps(b[k], sort_keys=True, default=str), k

    for S, sd in zip(sets, seeds):
        same(sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, sd),
             old.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, sd))
    K = rng.standard_normal((nb, 3, 2))+1j*rng.standard_normal((nb, 3, 2))
    Sq = np.broadcast_to(np.eye(2, dtype=complex), (nb, 2, 2)).copy()
    Se = np.broadcast_to(0.1*np.eye(3, dtype=complex), (nb, 3, 3)).copy()
    same(sy.synthesize_modes(K, Sq, Se, P6D_FS, P6D_N, P6D_BAND, 4),
         old.synthesize_modes(K, Sq, Se, P6D_FS, P6D_N, P6D_BAND, 4))
    H = rng.standard_normal((nb, 3))+1j*rng.standard_normal((nb, 3))
    same(sy.poisson_void_train(H, 2.0, ('uniform', 0.5, 1.5), P6D_FS, P6D_N, P6D_BAND, 6),
         old.poisson_void_train(H, 2.0, ('uniform', 0.5, 1.5), P6D_FS, P6D_N, P6D_BAND, 6))


_P6D_CHILD = r'''
import json, sys
import numpy as np
from msrnoise import synthesis as sy
S = np.load(sys.argv[1])
out = {}
for f in ('cholesky', 'eigh'):
    r = sy.synthesize_csd(S, %(fs)r, %(N)r, %(band)r, np.random.SeedSequence([20261022, 9]),
                          factor=f)
    np.save(sys.argv[2]+'_'+f+'.npy', r['x'])
print(json.dumps(np.__file__))
'''


def test_p6d_cholesky_record_reproduces_under_haswell_and_one_thread(tmp_path):
    """Amendment 4 (4A.4, OQ-67 (a)): on a CSD with repeated eigenvalues (the
    disk's azimuthal noise repeat) the 'cholesky' record of a seed computed in
    a fresh interpreter under OPENBLAS_CORETYPE=Haswell and one thread equals
    this process's record within 1e-12 (abs-max relative); the eigh records'
    difference is printed (reported: it is O(1) where the LAPACK path
    differs)."""
    bins = p6d_bins()
    S = p6d_repeated_csd(bins.size, na=8, nx=3)
    np.save(tmp_path/'S.npy', S)
    code = _P6D_CHILD % dict(fs=P6D_FS, N=P6D_N, band=P6D_BAND)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(OPENBLAS_CORETYPE='Haswell', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    subprocess.run([sys.executable, '-c', code, str(tmp_path/'S.npy'), str(tmp_path/'child')],
                   env=env, check=True, capture_output=True, text=True, timeout=600)
    here = {f: sy.synthesize_csd(S, P6D_FS, P6D_N, P6D_BAND, np.random.SeedSequence([20261022, 9]),
                                 factor=f)['x'] for f in ('cholesky', 'eigh')}
    child = {f: np.load(tmp_path/f'child_{f}.npy') for f in ('cholesky', 'eigh')}
    e_chol = e_rel(child['cholesky'], here['cholesky'])
    e_eigh = e_rel(child['eigh'], here['eigh'])
    print(f"P6d amendment 4: Haswell/1 thread vs this process: cholesky {e_chol:.3g}, "
          f"eigh {e_eigh:.3g} (reported)")
    report('P6d cholesky record Haswell-1 vs this process (cholesky, eigh)', [e_chol, e_eigh])
    assert e_chol <= 1e-12, e_chol
