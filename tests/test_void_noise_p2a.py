"""Checks L1-L11 of card TASK-20261025-07 P2a (standing localized sources in
msrnoise.void_noise: V8 blockage as an absorber of variable strength, V10
standing hot spot), addendum of 2026-11-11, section D, with the owner's
answers of 2026-11-12 (OQ-B2: all three hot-spot forms; OQ-B5: Cholesky
records by default, refused for a CSD that is not positive definite).

References, derived here and not read from the code under test:

* L1: the closed forms level/(1 + (omega tau)^2) and the band indicator
  f_lo <= omega/(2 pi) <= f_hi, and spectra.lowpass_csd at corner
  1/(2 pi tau); the band edges at an omega whose omega/(2 pi) is the edge
  exactly, and at the neighbouring double outside.
* L2: the overlap fraction of each cell written here from the cell faces
  k L/n, and exp(-(x_c - x0)^2/(2 width^2)) at the cell centers.
* L3: element_kernel(...) @ s written here; noise_field.kernel with the
  shape inside the mode (adjoint route); field_csd with
  propagating(system, 1.0, u_p=inf, window) (rank-1 factor).
* L4: the relative fission term written here; feedback.density_channels
  through channels=; beta_V times the void element kernel.
* L5: sum_q S_q h_q h_q^H in mpmath at 50 digits from the module's h and
  S_q; field_csd with propagating(system, level, u_p=inf, window); with
  detector noise, Re S_ii, |S_ij|^2/(S_ii S_jj) and arctan2(Im, Re) of
  that reference plus S_e.
* L6: synthesis.synthesize_csd on the module's S_aug; S_aug written here
  from k_q = (e_q; h_q); a fixture record written on owl's native kernel
  by tests/fixtures/make_void_noise_p2a_references.py.
* L7, L8: the Y3/Y4 readings of the P3 statistical precedent on the
  (Q + D) channels (single stage, R = 64, Sidak family alpha 1e-3).

Default suite: L1, L2, L3 and L5 (a)-(c) on 512 cells, L4, L6, L7, L8,
L11 and the API checks. MSRNOISE_VOID_P2A_FULL=1 adds L3 and L5 (a)-(c) on
1024 cells, L5 (d), L9 and L10 (reported values are printed; run with -s).
"""
from __future__ import annotations

import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import pytest
import scipy.stats

from msrnoise import feedback as fb
from msrnoise import noise_field as nf
from msrnoise import noise_sim as ns
from msrnoise import spectra
from msrnoise import synthesis as sy
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d

FULL = os.environ.get('MSRNOISE_VOID_P2A_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P2A_FULL=1')

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests' / 'fixtures' / 'void_noise_p2a_record0.json'

TWO_PI = 2.0 * np.pi
L_CM = 100.0
Z_DETECTORS = (15.0, 45.0, 75.0)
TAU_DET = 0.5
ALPHA_HS = -8.712e-5          # 1/K (card fact 5: alpha_salt of the feedback toy case)
BETA_V = 2.0e-4               # 1/K (L4)
HS_GAIN = -4.356e-3           # L-A synthetic hot-spot gain

FS = 16.0
N = 2 ** 14
M = 2 ** 10
BAND_RAD = (0.1, 30.0)
BAND_HZ = (0.1 / TWO_PI, 30.0 / TWO_PI)
R = 64
ENTROPY_LA = 2026111101
ENTROPY_LS = 2026111102
FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12

OMEGA_Q = np.array(nf.OMEGA_Q_RAD_S)
OMEGA_FOUR = np.array([0.1, 1.0, 10.0, 30.0])
CELLS = [512, pytest.param(1024, marks=full_only)]


# ===========================================================================
# helpers
# ===========================================================================

def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    den = np.abs(ref).max()
    return float(np.abs(x - ref).max() / den)


def _e_per(x, ref) -> np.ndarray:
    """e per leading index (per omega)."""
    return np.array([_e(a, b) for a, b in zip(x, ref)])


def t_crit(r: int, m: int) -> float:
    p = -np.expm1(np.log1p(-FAMILY_ALPHA) / m)
    return float(scipy.stats.t.ppf(1.0 - p / 2.0, r - 1))


@functools.lru_cache(maxsize=None)
def system(n_cells: int = 512, groups: int = 1):
    """SYS-1 (groups=1) or SYS-2 (groups=2): the C8 zero-flux loop slabs,
    sigma_a supplied, loop 8.0 s, return 1.0, band (0.1, 1e3) rad/s."""
    key, sid = (('msr_1g_flowing', '1g-zero_flux-loop') if groups == 1
                else ('msr_2g_flowing', '2g-zero_flux-loop'))
    media = nf.C8_MEDIA[key]
    return ns.flowing_system(
        slab_1d(L_CM, n_cells), dict(media['medium']), list(media['precursors']),
        nf.C8_LOOP_TIME_S, nf.C8_RETURN_FRACTION, verified_band_rad_s=(0.1, 1.0e+3),
        sigma_a=nf.C8_CRITICAL_SIGMA_A[sid], left='zero_flux', right='zero_flux',
        name=sid)


def detectors(groups: int = 1):
    g = None if groups == 1 else (1.0, 1.0)
    return [ns.Detector(f'w{z:g}', 'window', x_lo_cm=z - 1.0, x_hi_cm=z + 1.0, groups=g,
                        normalization='own') for z in Z_DETECTORS]


def blk(psd=None, name='BLK'):
    return vn.localized_source(name, kind='absorber',
                               psd=vn.lorentzian_psd(1.0e-6, 1.0) if psd is None else psd,
                               amplitude_unit='relative', shape='window',
                               x_lo_cm=29.0, x_hi_cm=31.0)


def hs(name='HS'):
    return vn.localized_source(name, kind='hot_spot', psd=vn.lorentzian_psd(1.0, 5.0),
                               amplitude_unit='K', shape='gaussian', x0_cm=60.0,
                               width_cm=3.0)


BLK_TERMS = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)


def hs_terms(sys_):
    return vn.hot_spot_terms(sys_, form='production', alpha_per_K=ALPHA_HS)


def lorentz(level, tau, omega):
    return level / (1.0 + (np.asarray(omega) * tau) ** 2)


def band_grid(fs=FS, n=N):
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    return bins, f[bins], TWO_PI * f[bins]


def la_h(omega: np.ndarray) -> np.ndarray:
    """L-A synthetic transfers (Q = 2, F, D = 3): BLK then HS."""
    z = np.asarray(Z_DETECTORS)
    low = 1.0 / (1.0 + 1j * omega * TAU_DET)
    h_blk = np.exp(-np.abs(z - 30.0) / 10.0)[None, :] * low[:, None]
    h_hs = HS_GAIN * np.exp(-np.abs(z - 60.0) / 10.0)[None, :] * low[:, None]
    return np.stack([h_blk, h_hs])


def own_s_q(omega: np.ndarray) -> np.ndarray:
    """(F, 2): the BLK and HS Lorentzians written here."""
    return np.stack([lorentz(1.0e-6, 1.0, omega), lorentz(1.0, 5.0, omega)], axis=1)


def noise_from(h: np.ndarray, s_q: np.ndarray) -> np.ndarray:
    """S_e = diag(1e-3 max_f APSD_d) of the noiseless band CSD (white)."""
    apsd = np.einsum('fq,qfd->fd', s_q, h.real ** 2 + h.imag ** 2)
    return np.diag(1.0e-3 * apsd.max(axis=0)).astype(complex)


def own_s_aug(h: np.ndarray, s_q: np.ndarray, s_e) -> np.ndarray:
    """S_aug = sum_q S_q k_q k_q^H + (0 (+) S_e), k_q = (e_q; h_q)."""
    q, f, d = h.shape
    p = q + d
    out = np.zeros((f, p, p), dtype=complex)
    for k in range(q):
        kq = np.zeros((f, p), dtype=complex)
        kq[:, k] = 1.0
        kq[:, q:] = h[k]
        out += s_q[:, k, None, None] * (kq[:, :, None] * kq.conj()[:, None, :])
    if s_e is not None:
        out[:, q:, q:] += s_e
    return out


def mp_sum(h: np.ndarray, s_q: np.ndarray) -> np.ndarray:
    """sum_q S_q h_q h_q^H at 50 digits, rounded to complex."""
    q, f, d = h.shape
    out = np.empty((f, d, d), dtype=complex)
    with mpmath.workdps(50):
        for i in range(f):
            for a in range(d):
                for b in range(d):
                    acc = mpmath.mpc(0)
                    for k in range(q):
                        ha = mpmath.mpc(h[k, i, a].real, h[k, i, a].imag)
                        hb = mpmath.mpc(h[k, i, b].real, h[k, i, b].imag)
                        acc += mpmath.mpf(float(s_q[i, k])) * ha * mpmath.conj(hb)
                    out[i, a, b] = complex(acc)
    return out


def own_overlap_fraction(n_cells: int, lo: float, hi: float) -> np.ndarray:
    faces = np.arange(n_cells + 1) * (L_CM / n_cells)
    left, right = faces[:-1], faces[1:]
    cut = np.clip(np.minimum(right, hi) - np.maximum(left, lo), 0.0, None)
    return cut / (right - left)


def omega_at_edge(f_edge: float):
    """(omega_in, omega_out_below, omega_out_above): omega_in/(2 pi) == f_edge
    exactly; the neighbouring doubles whose omega/(2 pi) lies strictly below
    and above f_edge."""
    w = f_edge * TWO_PI
    for _ in range(64):
        f = w / TWO_PI
        if f == f_edge:
            break
        w = np.nextafter(w, np.inf if f < f_edge else -np.inf)
    assert w / TWO_PI == f_edge
    lo = np.nextafter(w, -np.inf)
    while lo / TWO_PI >= f_edge:
        lo = np.nextafter(lo, -np.inf)
    hi = np.nextafter(w, np.inf)
    while hi / TWO_PI <= f_edge:
        hi = np.nextafter(hi, np.inf)
    return float(w), float(lo), float(hi)


# ===========================================================================
# L1 spectrum laws
# ===========================================================================

OMEGA_50 = np.logspace(-3.0, 3.0, 50)


@pytest.mark.parametrize('level,tau', [(1.0e-6, 1.0), (1.0, 5.0), (2.5e-3, 0.37)])
def test_l1_lorentzian_closed_form_and_lowpass(level, tau):
    psd = vn.lorentzian_psd(level, tau)
    got = np.asarray(psd(OMEGA_50))
    ref = level / (1.0 + (OMEGA_50 * tau) ** 2)
    assert got.shape == (50,) and got.dtype == float
    assert np.max(np.abs(got - ref) / ref) <= 1e-15
    low = spectra.lowpass_csd(OMEGA_50 / TWO_PI, level, 1.0 / (TWO_PI * tau))[:, 0, 0]
    assert np.max(np.abs(got - low.real) / low.real) <= 1e-14
    assert np.all(low.imag == 0.0)
    rec = psd.record
    assert rec['law'] == 'lorentzian' and rec['level'] == level
    assert rec['correlation_time_s'] == tau
    assert rec['corner_hz'] == 1.0 / (TWO_PI * tau)
    # a scalar omega gives a scalar, the same value
    assert float(psd(2.0)) == float(psd(np.array([2.0]))[0])


@pytest.mark.parametrize('level,f_lo,f_hi', [(3.0e-4, 0.5, 2.0), (1.0, 0.3, 4.7), (2.0, 0.0, 0.05)])
def test_l1_band_closed_form_and_edges(level, f_lo, f_hi):
    psd = vn.band_psd(level, f_lo, f_hi)
    got = np.asarray(psd(OMEGA_50))
    f = OMEGA_50 / TWO_PI
    ref = np.where((f >= f_lo) & (f <= f_hi), level, 0.0)
    assert np.array_equal(got, ref)
    for edge in (f_lo, f_hi):
        if edge == 0.0:
            continue
        w_in, w_below, w_above = omega_at_edge(edge)
        assert float(psd(np.array([w_in]))[0]) == level
        outside = w_below if edge == f_lo else w_above
        assert float(psd(np.array([outside]))[0]) == 0.0
    rec = psd.record
    assert rec['law'] == 'band' and (rec['f_lo_hz'], rec['f_hi_hz']) == (f_lo, f_hi)


def test_l1_band_is_in_hz_not_rad_s():
    """level at omega = 2 pi * 1 Hz inside [0.5, 2] Hz, 0 at omega = 1 rad/s
    (0.159 Hz) though 1 lies inside [0.5, 2]."""
    psd = vn.band_psd(7.0, 0.5, 2.0)
    assert float(psd(np.array([TWO_PI]))[0]) == 7.0
    assert float(psd(np.array([1.0]))[0]) == 0.0
    assert float(psd(np.array([TWO_PI * 2.5]))[0]) == 0.0


def test_l1_white_and_callable_psd_columns():
    w = np.array([0.2, 1.0, 7.0])
    s = vn.localized_source('W', kind='absorber', psd=3.0e-7, amplitude_unit='relative',
                            shape='window', x_lo_cm=10.0, x_hi_cm=12.0)
    assert np.array_equal(s.psd_column(w), np.full(3, 3.0e-7))
    c = vn.localized_source('C', kind='absorber', psd=lambda om: 2.0 * om,
                            amplitude_unit='relative', shape='window',
                            x_lo_cm=10.0, x_hi_cm=12.0)
    assert np.array_equal(c.psd_column(w), 2.0 * w)
    lz = blk()
    assert np.array_equal(lz.psd_column(w), lorentz(1.0e-6, 1.0, w))
    with pytest.raises(ValueError, match="source 'N' psd"):
        vn.localized_source('N', kind='absorber', psd=lambda om: -om,
                            amplitude_unit='relative', shape='window',
                            x_lo_cm=10.0, x_hi_cm=12.0).psd_column(w)


# ===========================================================================
# L2 shapes
# ===========================================================================

def _shape(sys_, src):
    return vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, src,
                                       np.array([1.0]))['shape_cells']


@pytest.mark.parametrize('lo,hi', [(29.0, 31.0), (29.03, 31.07), (148 * 0.1953125, 159 * 0.1953125)])
def test_l2_window_overlap_fraction(lo, hi):
    sys_ = system(512)
    src = vn.localized_source('B', kind='absorber', psd=1.0, amplitude_unit='relative',
                              shape='window', x_lo_cm=lo, x_hi_cm=hi)
    s = _shape(sys_, src)
    assert s.shape == (512,) and s.dtype == float
    assert np.array_equal(s, ns.window(lo, hi).cell_values(sys_, 1.0))
    own = own_overlap_fraction(512, lo, hi)
    assert np.max(np.abs(s - own)) <= 1e-15
    # never normalized: the fractions sum to (hi - lo)/dx
    assert math.isclose(s.sum(), (hi - lo) / (L_CM / 512), rel_tol=1e-12)


@pytest.mark.parametrize('lo,hi', [(97.3, 100.0), (0.0, 2.7), (0.0, 100.0),
                                   (98.0 + 0.1953125 / 3.0, 100.0)])
def test_l2_window_touching_a_slab_end_is_accepted(lo, hi):
    """A window ending exactly at L (an outlet blockage) or starting at 0 lies
    inside the slab [0, L] and is accepted, with its overlap fractions
    (REV-0e347a0-01, verifier mutant V-O1: x_hi_cm < L in place of <= L)."""
    sys_ = system(512)
    assert float(sys_.mesh.length) == L_CM == 100.0
    src = vn.localized_source('END', kind='absorber', psd=1.0, amplitude_unit='relative',
                              shape='window', x_lo_cm=lo, x_hi_cm=hi)
    res = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, src, np.array([1.0]))
    s = res['shape_cells']
    own = own_overlap_fraction(512, lo, hi)
    assert np.max(np.abs(s - own)) <= 1e-15
    assert math.isclose(s.sum(), (hi - lo) / (L_CM / 512), rel_tol=1e-12)
    # the end cell is fully covered
    if hi == L_CM:
        assert s[-1] == 1.0
    if lo == 0.0:
        assert s[0] == 1.0
    assert np.all(np.isfinite(res['h'])) and np.abs(res['h']).max() > 0.0


def test_l2_window_one_ulp_past_the_slab_end_is_refused():
    """The boundary from the other side: x_hi_cm = nextafter(L, inf) is outside."""
    sys_ = system(512)
    past = float(np.nextafter(L_CM, np.inf))
    src = vn.localized_source('PAST', kind='absorber', psd=1.0, amplitude_unit='relative',
                              shape='window', x_lo_cm=98.0, x_hi_cm=past)
    with pytest.raises(ValueError, match="'PAST'.*outside the slab"):
        vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, src, np.array([1.0]))


def test_l2_narrow_gaussian_with_zero_cells_is_accepted():
    """A gaussian whose far cells underflow to exactly 0 still forces the slab
    (only an all-zero shape is refused; M-gauss-zero-2: any zero refused)."""
    sys_ = system(512)
    src = vn.localized_source('NG', kind='hot_spot', psd=1.0, amplitude_unit='K',
                              shape='gaussian', x0_cm=50.0, width_cm=0.5)
    s = _shape(sys_, src)
    xc = (np.arange(512) + 0.5) * (L_CM / 512)
    own = np.exp(-(xc - 50.0) ** 2 / (2.0 * 0.5 ** 2))
    assert np.max(np.abs(s - own)) <= 1e-15
    assert np.count_nonzero(s == 0.0) == np.count_nonzero(own == 0.0) > 300 and s.max() > 0.9
    # center off the slab, tail on it: accepted, a few cells nonzero
    tail = vn.localized_source('TL', kind='hot_spot', psd=1.0, amplitude_unit='K',
                               shape='gaussian', x0_cm=-5.0, width_cm=3.0)
    st = _shape(sys_, tail)
    own_t = np.exp(-(xc + 5.0) ** 2 / (2.0 * 3.0 ** 2))
    assert np.max(np.abs(st - own_t)) <= 1e-15 and st[0] > 0.2


def test_l2_gaussian_peak_not_rescaled():
    sys_ = system(512)
    s = _shape(sys_, hs())
    assert np.array_equal(s, ns.gaussian(60.0, 3.0).cell_values(sys_, 1.0))
    xc = (np.arange(512) + 0.5) * (L_CM / 512)
    own = np.exp(-(xc - 60.0) ** 2 / (2.0 * 3.0 ** 2))
    k = int(np.argmin(np.abs(xc - 60.0)))
    assert abs(s[k] - own[k]) <= 1e-15
    assert np.max(np.abs(s - own)) <= 1e-15
    assert s[k] > 0.999   # center 60.059 cm: exp(-(0.0586)^2/18)


def test_l2_explicit_values_passed_through():
    sys_ = system(512)
    vals = np.random.default_rng(7).normal(size=512)
    src = vn.localized_source('E', kind='absorber', psd=1.0, amplitude_unit='relative',
                              shape='explicit', values=vals)
    s = _shape(sys_, src)
    assert np.array_equal(s, vals)
    vals[0] = 99.0          # the source keeps its own copy
    assert s[0] != 99.0


# ===========================================================================
# L3 transfers
# ===========================================================================

def _l3_modes(sys_):
    return dict(
        BLK=(blk(), BLK_TERMS, ns.Mode('BLK', (ns.Term('absorption', ns.window(29.0, 31.0), 0,
                                                       'relative', 1.0),))),
        HS=(hs(), hs_terms(sys_), ns.Mode('HS', (ns.Term('fission', ns.gaussian(60.0, 3.0),
                                                         (1.0,), 'relative', ALPHA_HS),))))


@pytest.mark.parametrize('n_cells', CELLS)
@pytest.mark.parametrize('name', ['BLK', 'HS'])
def test_l3_transfers(n_cells, name):
    sys_ = system(n_cells)
    dets = detectors()
    src, terms, mode = _l3_modes(sys_)[name]
    out = vn.slab_localized_transfers(sys_, dets, terms, src, OMEGA_Q)
    h = out['h']
    assert h.shape == (OMEGA_Q.size, 3) and h.dtype == complex
    s = src.noise_sim_shape().cell_values(sys_, 1.0)
    # (a) bitwise the test's own element_kernel @ s
    own = np.array([nf.element_kernel(sys_, dets, terms, float(w)) @ s for w in OMEGA_Q])
    assert np.array_equal(h, own)
    # (b) the adjoint kernel with the shape inside the mode
    k_adj = nf.kernel(sys_, [mode], dets, OMEGA_Q, method='adjoint')['K'][:, :, 0]
    e_b = _e_per(h, k_adj)
    print(f'L3 (b) {name} n={n_cells}: max e vs adjoint kernel = {e_b.max():.3e}')
    assert np.all(e_b <= 1e-13), e_b
    # (c) BLK: the rank-1 factor of field_csd with propagating(u_p=inf, window)
    if name == 'BLK':
        fc = nf.field_csd(sys_, dets, terms,
                          nf.propagating(sys_, 1.0, u_p=math.inf, window=(29.0, 31.0)),
                          OMEGA_Q)
        e_c = _e_per(h, fc['rank1_factor'])
        print(f'L3 (c) BLK n={n_cells}: max e vs field_csd rank-1 factor = {e_c.max():.3e}')
        assert np.all(e_c <= 1e-13), e_c
    # reported: route differences
    k_fwd = nf.kernel(sys_, [mode], dets, OMEGA_Q, method='forward')['K'][:, :, 0]
    k_ns = ns.kernel(sys_, [mode], dets, OMEGA_Q)['K'][:, :, 0]
    print(f'L3 reported {name} n={n_cells}: max e vs forward = {_e_per(h, k_fwd).max():.3e}, '
          f'vs noise_sim.kernel = {_e_per(h, k_ns).max():.3e}')
    # the result fields
    assert np.array_equal(out['omega_rad_s'], OMEGA_Q)
    assert np.array_equal(out['f_hz'], OMEGA_Q / TWO_PI)
    assert np.array_equal(out['shape_cells'], s)


def test_l3_exact_route_flags_and_band_flags():
    sys_ = system(512)
    om = np.array([0.05, 1.0, 2000.0])
    out = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, blk(), om)
    erc = np.asarray(out['exact_route_checked'])
    assert erc.dtype == bool and erc.shape == (3,) and not erc.any()
    assert out['exact_route_note'] == (
        'standing localized sources: partial windows and explicit covariances are '
        'not exact-route checked (`EXACT_ROUTE_NOT_CHECKED`)')
    assert np.array_equal(out['below_verified_band'], [True, False, False])
    assert np.array_equal(out['above_verified_band'], [False, False, True])
    assert tuple(out['verified_band_rad_s']) == (0.1, 1.0e+3)
    assert out['source']['name'] == 'BLK'
    assert len(out['detectors']) == 3 and len(out['terms']) == 1


def test_l3_stagnant_system():
    """A stagnant (u = 0) reflecting critical 1-G system: h is the element
    kernel times the shape (the stagnant path of element_kernel)."""
    medium = {'D': 1.0, 'v': 2.2e+5, 'sigma_a': 1.0e-2, 'nu_sigma_f': 1.0e-2, 'u': 0.0}
    sys_ = ns.stagnant_system(slab_1d(L_CM, 128), medium, [{'beta': 0.0064, 'lambda': 0.0784}],
                              verified_band_rad_s=(0.1, 1.0e+3))
    dets = detectors()
    om = np.array([0.3, 3.0])
    out = vn.slab_localized_transfers(sys_, dets, BLK_TERMS, blk(), om)
    s = ns.window(29.0, 31.0).cell_values(sys_, 1.0)
    own = np.array([nf.element_kernel(sys_, dets, BLK_TERMS, w) @ s for w in om])
    assert np.array_equal(out['h'], own)
    assert np.all(np.abs(own) > 0)


# ===========================================================================
# L4 hot-spot forms
# ===========================================================================

def _h(sys_, terms, omega=OMEGA_FOUR):
    return vn.slab_localized_transfers(sys_, detectors(sys_.G), terms, hs(), omega)['h']


@pytest.mark.parametrize('groups', [1, 2])
def test_l4a_production_is_a_relative_fission_term(groups):
    sys_ = system(512, groups)
    terms = vn.hot_spot_terms(sys_, form='production', alpha_per_K=ALPHA_HS)
    assert len(terms) == 1
    t = terms[0]
    assert (t.kind, t.unit, t.coefficient, t.shape.kind) == ('fission', 'relative', ALPHA_HS,
                                                             'uniform')
    weights = tuple(1.0 if v > 0 else 0.0 for v in sys_.group_values('nu_sigma_f'))
    assert tuple(t.groups) == weights
    own = (ns.Term('fission', ns.uniform(), weights, 'relative', ALPHA_HS),)
    dets = detectors(groups)
    for w in OMEGA_FOUR:
        assert np.array_equal(nf.element_kernel(sys_, dets, terms, float(w)),
                              nf.element_kernel(sys_, dets, own, float(w)))


def test_l4a_production_skips_groups_without_fission():
    """A 2-G medium with no fast fission: the production term carries weight
    0 on the fast group (a relative weight there is refused by noise_sim)."""
    media = nf.C8_MEDIA['msr_2g_flowing']
    medium = dict(media['medium'], nu_sigma_f=[0.0, 2.02e-2])
    sys_ = ns.flowing_system(slab_1d(L_CM, 128), medium, list(media['precursors']),
                             nf.C8_LOOP_TIME_S, nf.C8_RETURN_FRACTION,
                             verified_band_rad_s=(0.1, 1.0e+3), left='zero_flux',
                             right='zero_flux')
    terms = vn.hot_spot_terms(sys_, form='production', alpha_per_K=ALPHA_HS)
    assert tuple(terms[0].groups) == (0.0, 1.0)
    k = nf.element_kernel(sys_, detectors(2), terms, 1.0)
    assert np.all(np.isfinite(k)) and np.abs(k).max() > 0


@pytest.mark.parametrize('groups', [1, 2])
def test_l4b_expansion_without_removal_equals_density_derivatives(groups):
    sys_ = system(512, groups)
    exp_terms = vn.hot_spot_terms(sys_, form='expansion', expansion_per_K=BETA_V, c_r=0.0)
    chans = fb.density_channels(BETA_V, {'sigma_a': 1.0, 'nu_sigma_f': 1.0}, sys_)
    der_terms = vn.hot_spot_terms(sys_, form='derivative', channels=chans)
    h_exp, h_der = _h(sys_, exp_terms), _h(sys_, der_terms)
    e = _e_per(h_exp, h_der)
    print(f'L4 (b) G={groups}: max e = {e.max():.3e}')
    assert np.all(e <= 1e-13), e
    # the derivative terms: '1/cm' absorption then fission, weights the salt rows
    assert [t.kind for t in der_terms] == ['absorption', 'fission']
    assert all(t.unit == '1/cm' and t.coefficient == 1.0 for t in der_terms)
    assert np.array_equal(der_terms[0].groups, -BETA_V * 1.0 * sys_.group_values('sigma_a'))
    assert np.array_equal(der_terms[1].groups, -BETA_V * 1.0 * sys_.group_values('nu_sigma_f'))
    # a temperature rise lowers the density: dsigma_a < 0
    assert np.all(np.asarray(der_terms[0].groups) < 0)


@pytest.mark.parametrize('groups', [1, 2])
def test_l4c_expansion_is_beta_v_times_the_void_element(groups):
    sys_ = system(512, groups)
    s = hs().noise_sim_shape().cell_values(sys_, 1.0)
    dets = detectors(groups)
    exp_terms = vn.hot_spot_terms(sys_, form='expansion', expansion_per_K=BETA_V)
    h = _h(sys_, exp_terms)
    own = np.array([BETA_V * (nf.element_kernel(sys_, dets, nf.void_terms(sys_), float(w)) @ s)
                    for w in OMEGA_FOUR])
    e = _e_per(h, own)
    print(f'L4 (c) G={groups}: max e = {e.max():.3e}')
    assert np.all(e <= 1e-13), e
    if groups == 2:
        # removal included by default on SYS-2 and not negligible there
        no_rem = _h(sys_, vn.hot_spot_terms(sys_, form='expansion', expansion_per_K=BETA_V,
                                            c_r=0.0))
        assert _e(no_rem, h) > 1e-6
        assert any(isinstance(t, nf.RemovalTerm) for t in exp_terms)
    # c_a, c_f, c_r scale with beta_V
    scaled = vn.hot_spot_terms(sys_, form='expansion', expansion_per_K=BETA_V,
                               c_a=0.5, c_f=2.0, c_r=3.0)
    ref = nf.void_terms(sys_, c_a=BETA_V * 0.5, c_f=BETA_V * 2.0, c_r=BETA_V * 3.0)
    assert [t.describe() for t in scaled] == [t.describe() for t in ref]


def test_l4d_per_group_arrays_equal_channels():
    for groups in (1, 2):
        sys_ = system(512, groups)
        chans = fb.density_channels(BETA_V, {'sigma_a': 1.0, 'nu_sigma_f': 1.0}, sys_)
        via_ch = vn.hot_spot_terms(sys_, form='derivative', channels=chans)
        via_arr = vn.hot_spot_terms(sys_, form='derivative',
                                    sigma_a_per_cm_K=np.asarray(chans.sigma_a_salt_per_cm_K),
                                    nu_sigma_f_per_cm_K=np.asarray(chans.nu_sigma_f_salt_per_cm_K))
        assert [t.describe() for t in via_ch] == [t.describe() for t in via_arr]
        assert np.array_equal(_h(sys_, via_ch), _h(sys_, via_arr))


def test_l4d_scalar_derivative_applies_to_every_group():
    sys_ = system(512, 2)
    a, f = -3.0e-6, -1.0e-6
    scal = vn.hot_spot_terms(sys_, form='derivative', sigma_a_per_cm_K=a, nu_sigma_f_per_cm_K=f)
    arr = vn.hot_spot_terms(sys_, form='derivative', sigma_a_per_cm_K=[a, a],
                            nu_sigma_f_per_cm_K=[f, f])
    assert tuple(scal[0].groups) == (a, a) and tuple(scal[1].groups) == (f, f)
    assert np.array_equal(_h(sys_, scal), _h(sys_, arr))


def test_l4d_single_derivative_gives_one_term():
    sys_ = system(512, 2)
    only_f = vn.hot_spot_terms(sys_, form='derivative', nu_sigma_f_per_cm_K=[0.0, -2.0e-6])
    assert len(only_f) == 1 and only_f[0].kind == 'fission'
    assert tuple(only_f[0].groups) == (0.0, -2.0e-6)
    only_a = vn.hot_spot_terms(sys_, form='derivative', sigma_a_per_cm_K=-1.0e-6)
    assert len(only_a) == 1 and only_a[0].kind == 'absorption'
    zero_g = fb.DerivativeChannels(sigma_a_salt_per_cm_K=[-1.0e-6, -2.0e-6],
                                   sigma_a_graphite_per_cm_K=0.0,
                                   nu_sigma_f_graphite_per_cm_K=[0.0, 0.0])
    t = vn.hot_spot_terms(sys_, form='derivative', channels=zero_g)
    assert len(t) == 1 and tuple(t[0].groups) == (-1.0e-6, -2.0e-6)


# ===========================================================================
# L5 CSD
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _l5_transfers(n_cells: int, omega_key: tuple):
    sys_ = system(n_cells)
    om = np.array(omega_key)
    hb = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, blk(), om)['h']
    hh = vn.slab_localized_transfers(sys_, detectors(), hs_terms(sys_), hs(), om)['h']
    return np.stack([hb, hh])


@pytest.mark.parametrize('n_cells', CELLS)
def test_l5a_b_csd_against_mpmath(n_cells):
    h = _l5_transfers(n_cells, tuple(OMEGA_Q))
    res = vn.localized_csd(h, [blk(), hs()], OMEGA_Q)
    s_q = res['S_q']
    assert s_q.shape == (OMEGA_Q.size, 2)
    assert np.max(np.abs(s_q - own_s_q(OMEGA_Q)) / own_s_q(OMEGA_Q)) <= 1e-15
    assert np.array_equal(res['h'], h)
    ref = mp_sum(h, s_q)
    e = _e_per(res['S_y'], ref)
    print(f'L5 (a) n={n_cells}: max e vs mpmath = {e.max():.3e}')
    assert np.all(e <= 1e-14), e
    s_y = res['S_y']
    # (b) exactly Hermitian, real diagonal
    assert np.array_equal(s_y, s_y.conj().transpose(0, 2, 1))
    assert np.all(np.einsum('fdd->fd', s_y).imag == 0.0)
    # the factors are sqrt(S_q) h_q (amplitude, not power)
    g = res['factors']
    assert g.shape == (2, OMEGA_Q.size, 3)
    assert _e(g, np.sqrt(s_q).T[:, :, None] * h) <= 1e-15
    assert res['n_sources'] == 2 and res['n_detectors'] == 3
    assert res['sources'] == ('BLK', 'HS') and res['detector_noise'] is False
    assert np.array_equal(res['S_e'], np.zeros_like(s_y))
    # powers add: S_y is the sum of the single-source CSDs
    one = [vn.localized_csd(h[k:k + 1], [src], OMEGA_Q)['S_y'] for k, src in
           enumerate((blk(), hs()))]
    assert _e(s_y, one[0] + one[1]) <= 1e-15


def test_l5_noise_csd_added_once_and_sequence_input():
    om = np.array([0.3, 1.0, 3.0])
    h = la_h(om)
    s_e = np.diag([2.0e-9, 3.0e-9, 5.0e-9]).astype(complex)
    srcs = [blk(), hs()]
    base = vn.localized_csd(h, srcs, om)
    noisy = vn.localized_csd([h[0], h[1]], srcs, om, noise_csd=s_e)
    assert _e(noisy['S_y'], base['S_y'] + s_e[None]) <= 1e-15
    assert np.array_equal(noisy['S_e'], np.broadcast_to(s_e, (3, 3, 3)))
    assert noisy['detector_noise'] is True
    full = np.broadcast_to(s_e, (3, 3, 3)).copy()
    assert np.array_equal(vn.localized_csd(h, srcs, om, noise_csd=full)['S_y'], noisy['S_y'])


def test_l5_spectra_of_s_y_include_detector_noise():
    """apsd, coherence and phase are those of the returned S_y WITH the
    detector noise (REV-0e347a0-02, verifier mutant V-O4: apsd of S_y - S_e).
    The noise is correlated with complex off-diagonals of the size of the
    signal CSD, so a spectrum taken without it differs in every entry."""
    om = np.array([0.3, 1.0, 3.0, 10.0])
    h = la_h(om)
    srcs = [blk(), hs()]
    a = np.array([[1.0, 0.4 + 0.3j, -0.2j], [0.0, 1.3, 0.5 - 0.1j], [0.0, 0.0, 0.8]])
    s_e = 2.0e-8 * (a @ a.conj().T)
    s_e = 0.5 * (s_e + s_e.conj().T)
    res = vn.localized_csd(h, srcs, om, noise_csd=s_e)
    ref = mp_sum(h, own_s_q(om)) + s_e[None]
    assert _e(res['S_y'], ref) <= 1e-14
    s_y = res['S_y']
    # own spectra of the reference CSD (derived here)
    own_apsd = np.real(np.einsum('fdd->fd', ref))
    own_coh = np.abs(ref) ** 2 / (own_apsd[:, :, None] * own_apsd[:, None, :])
    own_phase = np.arctan2(ref.imag, ref.real)
    assert res['apsd'].shape == (4, 3)
    assert np.max(np.abs(res['apsd'] - own_apsd) / own_apsd) <= 1e-14
    assert np.max(np.abs(res['coherence'] - own_coh)) <= 1e-13
    off = ~np.eye(3, dtype=bool)
    assert np.max(np.abs(res['phase'] - own_phase)[:, off]) <= 1e-12
    # and exactly the spectra functions of the returned S_y
    assert np.array_equal(res['apsd'], spectra.apsd(s_y))
    assert np.array_equal(res['coherence'], spectra.coherence(s_y))
    assert np.array_equal(res['phase'], spectra.phase(s_y))
    # the noise is visible in each: the noiseless spectra are far from them
    quiet = vn.localized_csd(h, srcs, om)
    assert np.min(res['apsd'] - quiet['apsd']) >= 0.5 * 2.0e-8 * np.min(
        np.real(np.diag(a @ a.conj().T)))
    assert np.max(np.abs(res['coherence'] - quiet['coherence'])[:, off]) > 1e-2
    assert np.max(np.abs(res['phase'] - quiet['phase'])[:, off]) > 1e-2


@pytest.mark.parametrize('n_cells', CELLS)
def test_l5c_white_blockage_equals_field_csd(n_cells):
    sys_ = system(n_cells)
    src = blk(psd=2.5e-6)
    h = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, src, OMEGA_Q)['h']
    s_y = vn.localized_csd(h[None], [src], OMEGA_Q)['S_y']
    fc = nf.field_csd(sys_, detectors(), BLK_TERMS,
                      nf.propagating(sys_, 2.5e-6, u_p=math.inf, window=(29.0, 31.0)), OMEGA_Q)
    e = _e_per(s_y, fc['S_y'])
    print(f'L5 (c) n={n_cells}: max e vs field_csd = {e.max():.3e}')
    assert np.all(e <= 1e-13), e
    # reported: field_csd with an explicit covariance S_q s s^T, per omega
    s = ns.window(29.0, 31.0).cell_values(sys_, 1.0)
    refused = []
    for w in OMEGA_Q:
        try:
            nf.field_csd(sys_, detectors(), BLK_TERMS,
                         nf.explicit_covariance(2.5e-6 * np.outer(s, s)), np.array([w]))
            refused.append(False)
        except ValueError:
            refused.append(True)
    print(f'L5 reported n={n_cells}: explicit_covariance refused at {sum(refused)} of '
          f'{len(refused)} omegas')


# ===========================================================================
# L6 records
# ===========================================================================

LA_SMALL_N = 2 ** 10


def _la_inputs(n=N):
    bins, f_b, om_b = band_grid(FS, n)
    h = la_h(om_b)
    s_e = noise_from(h, own_s_q(om_b))
    return bins, om_b, h, s_e


def _seed(entropy, index):
    return np.random.SeedSequence(entropy).spawn(R)[index]


def _same(a, b, where='') -> None:
    """Exact equality, arrays bitwise (NaN-free), recursively through dicts,
    lists and tuples."""
    if isinstance(b, np.ndarray) or isinstance(a, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), where
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b), where
    elif isinstance(b, dict):
        assert isinstance(a, dict) and set(a) == set(b), where
        for k in b:
            _same(a[k], b[k], f'{where}.{k}')
    elif isinstance(b, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f'{where}[{i}]')
    else:
        assert a == b, where


def _same_result(a: dict, b: dict):
    """Every key of the synthesize_csd result b is in a, exactly equal."""
    for key, val in b.items():
        assert key in a, key
        _same(a[key], val, key)


def test_l6a_c_records_cholesky_default():
    bins, om_b, h, s_e = _la_inputs()
    assert bins.size == 4873
    res = vn.localized_records(h, [blk(), hs()], FS, N, BAND_HZ, _seed(ENTROPY_LA, 0),
                               noise_csd_band=s_e)
    assert res['factor'] == 'cholesky'
    ref = sy.synthesize_csd(res['S_aug'], FS, N, BAND_HZ, _seed(ENTROPY_LA, 0),
                            factor='cholesky')
    _same_result(res, ref)
    # (b) S_aug written here
    own = own_s_aug(h, own_s_q(om_b), s_e)
    e = _e_per(res['S_aug'], own)
    assert np.all(e <= 1e-14), e.max()
    s_aug = res['S_aug']
    assert s_aug.shape == (4873, 5, 5)
    assert np.array_equal(s_aug, s_aug.conj().transpose(0, 2, 1))
    assert np.all(np.einsum('fdd->fd', s_aug).imag == 0.0)
    assert np.max(np.abs(res['S_q'] - own_s_q(om_b)) / own_s_q(om_b)) <= 1e-15
    assert np.array_equal(res['h'], h)
    assert np.array_equal(res['S_e_band'], np.broadcast_to(s_e, (4873, 3, 3)))
    # (c) channel order and rfft
    assert res['channels'] == ('q:BLK', 'q:HS', 0, 1, 2)
    assert res['source_channels'] == (0, 1) and res['detector_channels'] == (2, 3, 4)
    assert res['units'][:2] == ('relative', 'K') and len(res['units']) == 5
    x, X = res['x'], res['X']
    assert x.shape == (5, N)
    assert _e(np.fft.rfft(x, axis=1), X) <= 1e-13
    # the source channels carry the strength records: zero detector entries
    # of their own rows only through h (source 0 is uncorrelated with source 1)
    assert np.all(s_aug[:, 0, 1] == 0.0)
    assert np.max(np.abs(s_aug[:, 0, 0].real - res['S_q'][:, 0]) / res['S_q'][:, 0]) <= 1e-15


def test_l6d_eigh_opt_in():
    bins, om_b, h, s_e = _la_inputs(LA_SMALL_N)
    res = vn.localized_records(h, [blk(), hs()], FS, LA_SMALL_N, BAND_HZ, 11,
                               noise_csd_band=s_e, factor='eigh')
    assert res['factor'] == 'eigh'
    ref = sy.synthesize_csd(res['S_aug'], FS, LA_SMALL_N, BAND_HZ, 11, factor='eigh')
    _same_result(res, ref)
    chol = vn.localized_records(h, [blk(), hs()], FS, LA_SMALL_N, BAND_HZ, 11,
                                noise_csd_band=s_e)
    assert np.array_equal(chol['S_aug'], res['S_aug'])
    assert not np.array_equal(chol['x'], res['x'])


def test_l6_records_forward_band_rules():
    """verified_band_hz and outside='refuse'/'flag' are synthesis's rules."""
    bins, om_b, h, s_e = _la_inputs(LA_SMALL_N)
    vb = (0.5, 4.0)
    with pytest.raises(ValueError):
        vn.localized_records(h, [blk(), hs()], FS, LA_SMALL_N, BAND_HZ, 3,
                             noise_csd_band=s_e, verified_band_hz=vb)
    res = vn.localized_records(h, [blk(), hs()], FS, LA_SMALL_N, BAND_HZ, 3,
                               noise_csd_band=s_e, verified_band_hz=vb, outside='flag')
    ref = sy.synthesize_csd(res['S_aug'], FS, LA_SMALL_N, BAND_HZ, 3, factor='cholesky',
                            verified_band_hz=vb, outside='flag')
    _same_result(res, ref)


def la_record0():
    """Record 0 of L-A (seed SeedSequence(2026111101).spawn(64)[0])."""
    bins, om_b, h, s_e = _la_inputs()
    return vn.localized_records(h, [blk(), hs()], FS, N, BAND_HZ, _seed(ENTROPY_LA, 0),
                                noise_csd_band=s_e)


def test_l6e_record0_against_fixture():
    fx = json.loads(FIXTURE.read_text())
    assert fx['entropy'] == ENTROPY_LA and fx['spawn_index'] == 0
    assert fx['channels'] == ['q:BLK', 'q:HS', 0, 1, 2]
    stored = np.array(fx['x_first64'])
    assert stored.shape == (5, 64)
    x = la_record0()['x'][:, :64]
    for c in range(5):
        d = np.abs(x[c] - stored[c]).max()
        print(f'L6 (e) channel {c}: max|x - fixture| = {d:.3e} ({d / np.abs(x[c]).max():.3e} rel)')
        assert d <= 1e-12 * np.abs(x[c]).max(), (c, d)


# ===========================================================================
# L7-L9 statistics
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _campaign(which: str):
    bins, f_b, om_b = band_grid()
    if which == 'LA':
        h, entropy = la_h(om_b), ENTROPY_LA
    else:
        h, entropy = _ls_transfers(), ENTROPY_LS
    s_q = own_s_q(om_b)
    s_e = noise_from(h, s_q)
    s_aug = own_s_aug(h, s_q, s_e)
    df = FS / N
    e_var = np.real(s_aug).sum(axis=0) * df
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = np.arange(1, M // 2)
    ks = ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]
    ew = sy.expected_welch(s_aug, FS, N, M, BAND_HZ)
    cs, shat = [], []
    t0 = time.perf_counter()
    for ss in np.random.SeedSequence(entropy).spawn(R):
        x = vn.localized_records(h, [blk(), hs()], FS, N, BAND_HZ, ss, noise_csd_band=s_e)['x']
        cs.append(x @ x.T / N)
        shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    wall = time.perf_counter() - t0
    return dict(C=np.stack(cs), Shat=np.stack(shat), E_var=e_var, E_welch=ew['E'][ks], ks=ks,
                wall=wall, s_aug=s_aug)


def var_t(c, e_var):
    """Y3: upper triangle with the diagonal of the record covariance."""
    p = c.shape[1]
    iu = np.triu_indices(p)
    smp = c[:, iu[0], iu[1]]
    sd = smp.std(axis=0, ddof=1)
    t = (smp.mean(axis=0) - e_var[iu]) / (sd / np.sqrt(c.shape[0]))
    return dict(m=t.size, tcrit=t_crit(c.shape[0], t.size), max_abs_t=float(np.abs(t).max()))


def welch_t(shat, e, ks):
    """Y4: Re of the diagonal, Re and Im of the strict upper triangle; a
    statistic whose seed sd <= 1e-12 sqrt(E_dd E_ee) is excluded (listed)."""
    r, p = shat.shape[0], shat.shape[2]
    edd = np.real(np.einsum('kdd->kd', e))
    cols, exp, thr, labels = [], [], [], []
    for d in range(p):
        cols.append(shat[:, :, d, d].real)
        exp.append(e[:, d, d].real)
        thr.append(edd[:, d])
        labels += [(int(k), d, d, 're') for k in ks]
    for d in range(p):
        for f in range(d + 1, p):
            g = np.sqrt(np.abs(edd[:, d] * edd[:, f]))
            for part, fn in (('re', np.real), ('im', np.imag)):
                cols.append(fn(shat[:, :, d, f]))
                exp.append(fn(e[:, d, f]))
                thr.append(g)
                labels += [(int(k), d, f, part) for k in ks]
    smp = np.concatenate(cols, axis=1)
    exp = np.concatenate(exp)
    thr = np.concatenate(thr)
    sd = smp.std(axis=0, ddof=1)
    excl = sd <= EXCLUDE_RTOL * thr
    keep = ~excl
    t = (smp.mean(axis=0)[keep] - exp[keep]) / (sd[keep] / np.sqrt(r))
    m = int(keep.sum())
    return dict(m=m, tcrit=t_crit(r, m), max_abs_t=float(np.abs(t).max()),
                excluded=[labels[i] for i in np.flatnonzero(excl)], n_tests=len(labels))


def test_l7_variance_la():
    camp = _campaign('LA')
    v = var_t(camp['C'], camp['E_var'])
    print(f'L7 L-A: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, m = {v["m"]}, '
          f'campaign wall {camp["wall"]:.1f} s')
    assert v['m'] == 15 and round(v['tcrit'], 4) == 4.2719
    assert v['max_abs_t'] <= v['tcrit'], v


def test_l8_welch_la():
    camp = _campaign('LA')
    assert camp['ks'][0] == 2 and camp['ks'][-1] == 305
    v = welch_t(camp['Shat'], camp['E_welch'], camp['ks'])
    print(f'L8 L-A: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, m = {v["m"]}, '
          f'excluded {len(v["excluded"])}: {v["excluded"][:10]}')
    assert v['n_tests'] == 7600
    if v['m'] == 7600:
        assert round(v['tcrit'], 4) == 5.9450
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'])


@functools.lru_cache(maxsize=None)
def _ls_transfers():
    """L-S: SYS-1 at 1024 cells, BLK and HS transfers on the band."""
    bins, f_b, om_b = band_grid()
    sys_ = system(1024)
    t0 = time.perf_counter()
    hb = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, blk(), om_b)['h']
    hh = vn.slab_localized_transfers(sys_, detectors(), hs_terms(sys_), hs(), om_b)['h']
    print(f'L-S transfers at {om_b.size} bins: {time.perf_counter() - t0:.1f} s')
    return np.stack([hb, hh])


@full_only
def test_l5d_check_csd_on_ls_band():
    bins, f_b, om_b = band_grid()
    h = _ls_transfers()
    srcs = [blk(), hs()]
    s_q = own_s_q(om_b)
    s_e = noise_from(h, s_q)
    for noise in (None, s_e):
        s_y = vn.localized_csd(h, srcs, om_b, noise_csd=noise)['S_y']
        assert spectra.check_csd(s_y, 'L-S S_y').shape == (4873, 3, 3)


@full_only
def test_l9_variance_ls():
    camp = _campaign('LS')
    v = var_t(camp['C'], camp['E_var'])
    print(f'L9 L-S variance: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, '
          f'm = {v["m"]}, campaign wall {camp["wall"]:.1f} s')
    assert v['m'] == 15
    assert v['max_abs_t'] <= v['tcrit'], v


@full_only
def test_l9_welch_ls():
    camp = _campaign('LS')
    v = welch_t(camp['Shat'], camp['E_welch'], camp['ks'])
    print(f'L9 L-S Welch: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, '
          f'm = {v["m"]}, excluded {len(v["excluded"])}: {v["excluded"][:10]}')
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'])


# ===========================================================================
# L11 refusals and imports
# ===========================================================================

def _src(name='S', **kw):
    args = dict(kind='absorber', psd=1.0, amplitude_unit='relative', shape='window',
                x_lo_cm=10.0, x_hi_cm=12.0)
    args.update(kw)
    return vn.localized_source(name, **args)


@pytest.mark.parametrize('call,match', [
    (lambda: vn.lorentzian_psd(-1.0, 1.0), 'level'),
    (lambda: vn.lorentzian_psd(math.nan, 1.0), 'level'),
    (lambda: vn.lorentzian_psd(math.inf, 1.0), 'level'),
    (lambda: vn.lorentzian_psd(1.0, 0.0), 'correlation_time_s'),
    (lambda: vn.lorentzian_psd(1.0, -2.0), 'correlation_time_s'),
    (lambda: vn.lorentzian_psd(1.0, math.inf), 'correlation_time_s'),
    (lambda: vn.band_psd(-1.0, 0.1, 1.0), 'level'),
    (lambda: vn.band_psd(math.nan, 0.1, 1.0), 'level'),
    (lambda: vn.band_psd(1.0, 2.0, 2.0), 'f_lo_hz'),
    (lambda: vn.band_psd(1.0, 3.0, 2.0), 'f_lo_hz'),
    (lambda: vn.band_psd(1.0, -0.1, 1.0), 'f_lo_hz'),
    (lambda: vn.band_psd(1.0, 0.1, math.inf), 'f_hi_hz'),
    (lambda: _src(psd='lorentzian'), 'unknown law'),
    (lambda: _src(psd=-1.0), 'psd'),
    (lambda: _src(psd=math.nan), 'psd'),
    (lambda: _src(shape='box'), 'shape'),
    (lambda: _src(kind='bubble'), 'kind'),
    (lambda: _src(x_hi_cm=None), 'x_hi_cm'),
    (lambda: _src(x0_cm=11.0), 'x0_cm'),
    (lambda: _src(x_lo_cm=math.nan), 'x_lo_cm'),
    (lambda: _src(x_hi_cm=math.inf), 'x_hi_cm'),
    (lambda: _src(x_lo_cm=12.0, x_hi_cm=10.0), 'x_lo_cm'),
    (lambda: _src(shape='gaussian', x_lo_cm=None, x_hi_cm=None, x0_cm=50.0), 'width_cm'),
    (lambda: _src(shape='gaussian', x_lo_cm=None, x_hi_cm=None, x0_cm=50.0, width_cm=0.0),
     'width_cm'),
    (lambda: _src(shape='gaussian', x_lo_cm=None, x_hi_cm=None, x0_cm=math.nan, width_cm=1.0),
     'x0_cm'),
    (lambda: _src(shape='gaussian', x0_cm=50.0, width_cm=1.0), 'superfluous'),
    (lambda: _src(shape='explicit', x_lo_cm=None, x_hi_cm=None, values=np.ones(4) * 1j),
     'real'),
    (lambda: _src(shape='explicit', x_lo_cm=None, x_hi_cm=None, values=np.zeros(4)),
     'all zero'),
    (lambda: _src(shape='explicit', x_lo_cm=None, x_hi_cm=None,
                  values=np.array([1.0, np.nan])), 'finite'),
    (lambda: _src(amplitude_unit=''), 'amplitude_unit'),
])
def test_l11_source_and_spectrum_refusals(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_l11_slab_refusals():
    sys_ = system(512)
    dets = detectors()
    out = _src(name='OUT', x_lo_cm=99.0, x_hi_cm=101.0)
    with pytest.raises(ValueError, match="'OUT'.*outside the slab"):
        vn.slab_localized_transfers(sys_, dets, BLK_TERMS, out, np.array([1.0]))
    short = _src(name='SH', shape='explicit', x_lo_cm=None, x_hi_cm=None, values=np.ones(100))
    with pytest.raises(ValueError, match="'SH'.*100 entries for 512 cells"):
        vn.slab_localized_transfers(sys_, dets, BLK_TERMS, short, np.array([1.0]))
    with pytest.raises(ValueError, match='LocalizedSource'):
        vn.slab_localized_transfers(sys_, dets, BLK_TERMS, ns.window(29.0, 31.0),
                                    np.array([1.0]))


@pytest.mark.parametrize('x0,width', [(1.0e+5, 3.0), (-1.0e+3, 3.0), (50.0, 1.0e-3)])
def test_l11_all_zero_gaussian_shape_is_refused(x0, width):
    """REV-99ab264-01 (d38ee28): a gaussian whose cell values on the slab are
    all zero (center far off the slab, or so narrow that every cell center
    underflows; 50 cm is a face at 512 cells, the nearest centers 0.098 cm
    away) is refused like an all-zero explicit shape (M-gauss-zero-1)."""
    sys_ = system(512)
    xc = (np.arange(512) + 0.5) * (L_CM / 512)
    assert not np.any(np.exp(-(xc - x0) ** 2 / (2.0 * width ** 2)) != 0.0)
    src = vn.localized_source('GZ', kind='hot_spot', psd=1.0, amplitude_unit='K',
                              shape='gaussian', x0_cm=x0, width_cm=width)
    with pytest.raises(ValueError, match="'GZ'.*cell values on the slab are all zero"):
        vn.slab_localized_transfers(sys_, detectors(), hs_terms(sys_), src, np.array([1.0]))


def test_l11_hot_spot_refusals():
    sys1, sys2 = system(512, 1), system(512, 2)
    cases = [
        (dict(form='linear', alpha_per_K=1e-5), 'form'),
        (dict(form=None), 'form'),
        (dict(form=('production', 'expansion'), alpha_per_K=1e-5), 'form'),
        (dict(form='production'), 'alpha_per_K'),
        (dict(form='production', alpha_per_K=0.0), 'alpha_per_K'),
        (dict(form='production', alpha_per_K=math.nan), 'alpha_per_K'),
        (dict(form='production', alpha_per_K=-1e-5, expansion_per_K=2e-4), 'expansion_per_K'),
        (dict(form='production', alpha_per_K=-1e-5, c_a=2.0), 'c_a'),
        (dict(form='expansion'), 'expansion_per_K'),
        (dict(form='expansion', expansion_per_K=0.0), 'expansion_per_K'),
        (dict(form='expansion', expansion_per_K=-2e-4), 'expansion_per_K'),
        (dict(form='expansion', expansion_per_K=2e-4, alpha_per_K=-1e-5), 'alpha_per_K'),
        (dict(form='derivative'), 'derivative'),
        (dict(form='derivative', sigma_a_per_cm_K=0.0, nu_sigma_f_per_cm_K=[0.0]), 'zero'),
        (dict(form='derivative', sigma_a_per_cm_K=[1e-6, 2e-6]), 'sigma_a_per_cm_K'),
        (dict(form='derivative', nu_sigma_f_per_cm_K=1j), 'nu_sigma_f_per_cm_K'),
        (dict(form='derivative', sigma_a_per_cm_K=math.inf), 'sigma_a_per_cm_K'),
        (dict(form='derivative', channels={'sigma_a': 1.0}), 'DerivativeChannels'),
        (dict(form='derivative', channels=fb.DerivativeChannels(sigma_a_salt_per_cm_K=-1e-6),
              sigma_a_per_cm_K=-1e-6), 'exclusive'),
    ]
    for kw, match in cases:
        with pytest.raises(ValueError, match=match):
            vn.hot_spot_terms(sys1, **kw)
    for key in ('sigma_a_graphite_per_cm_K', 'nu_sigma_f_graphite_per_cm_K'):
        ch = fb.DerivativeChannels(sigma_a_salt_per_cm_K=-1e-6, **{key: [0.0, -1e-7]})
        with pytest.raises(ValueError, match=f'channels.{key}.*graphite'):
            vn.hot_spot_terms(sys2, form='derivative', channels=ch)


def test_l11_csd_and_record_input_refusals():
    om = np.array([0.5, 1.0])
    h = la_h(om)
    srcs = [blk(), hs()]
    with pytest.raises(ValueError, match='unique'):
        vn.localized_csd(h, [blk(), blk()], om)
    with pytest.raises(ValueError, match='h must have shape'):
        vn.localized_csd(h[:, :, :, None], srcs, om)
    with pytest.raises(ValueError, match='h must have shape'):
        vn.localized_csd(h[:1], srcs, om)
    with pytest.raises(ValueError, match='h must have shape'):
        vn.localized_csd(h[:, :1], srcs, om)
    bad = h.copy()
    bad[1, 0, 2] = np.nan
    with pytest.raises(ValueError, match='h must be finite'):
        vn.localized_csd(bad, srcs, om)
    with pytest.raises(ValueError, match='noise_csd'):
        vn.localized_csd(h, srcs, om, noise_csd=np.eye(2))
    with pytest.raises(ValueError, match='noise_csd'):
        vn.localized_csd(h, srcs, om, noise_csd=np.zeros((3, 3, 3)))
    with pytest.raises(ValueError, match='sources'):
        vn.localized_csd(h, [], om)
    bins, om_b, hb, s_e = _la_inputs(LA_SMALL_N)
    with pytest.raises(ValueError, match='unique'):
        vn.localized_records(hb, [hs(), hs()], FS, LA_SMALL_N, BAND_HZ, 1, noise_csd_band=s_e)
    with pytest.raises(ValueError, match='h_band'):
        vn.localized_records(hb[:, :-1], srcs, FS, LA_SMALL_N, BAND_HZ, 1, noise_csd_band=s_e)
    with pytest.raises(ValueError, match='noise_csd_band'):
        vn.localized_records(hb, srcs, FS, LA_SMALL_N, BAND_HZ, 1, noise_csd_band=np.eye(4))
    with pytest.raises(ValueError, match='factor'):
        vn.localized_records(hb, srcs, FS, LA_SMALL_N, BAND_HZ, 1, noise_csd_band=s_e,
                             factor='svd')


def _no_call(monkeypatch):
    calls = []

    def sentinel(*a, **k):
        calls.append(1)
        raise AssertionError('synthesize_csd was called before the Cholesky pre-check')
    monkeypatch.setattr(sy, 'synthesize_csd', sentinel)
    return calls


def test_l11_cholesky_refuses_zero_source_psd(monkeypatch):
    bins, om_b, h, s_e = _la_inputs(LA_SMALL_N)
    f_b = om_b / TWO_PI
    # BLK band-limited to [0, 1] Hz: S_q = 0 from the first bin above 1 Hz
    cut = vn.localized_source('CUT', kind='absorber', psd=vn.band_psd(1.0e-6, 0.0, 1.0),
                              amplitude_unit='relative', shape='window', x_lo_cm=29.0,
                              x_hi_cm=31.0)
    j_first = int(bins[np.flatnonzero(f_b > 1.0)[0]])
    real = sy.synthesize_csd
    calls = _no_call(monkeypatch)
    with pytest.raises(ValueError, match=f"source 'CUT'.*S_q = 0.0.*band bin j = {j_first}\\b"):
        vn.localized_records(h, [cut, hs()], FS, LA_SMALL_N, BAND_HZ, 5, noise_csd_band=s_e)
    assert not calls
    monkeypatch.setattr(sy, 'synthesize_csd', real)
    res = vn.localized_records(h, [cut, hs()], FS, LA_SMALL_N, BAND_HZ, 5, noise_csd_band=s_e,
                               factor='eigh')
    assert res['factor'] == 'eigh' and np.all(np.isfinite(res['x']))


def test_l11_cholesky_refuses_missing_or_zero_detector_noise(monkeypatch):
    bins, om_b, h, s_e = _la_inputs(LA_SMALL_N)
    srcs = [blk(), hs()]
    real = sy.synthesize_csd
    calls = _no_call(monkeypatch)
    with pytest.raises(ValueError, match=f'detector 0.*band bin j = {int(bins[0])}\\b'):
        vn.localized_records(h, srcs, FS, LA_SMALL_N, BAND_HZ, 5)
    noise = np.broadcast_to(s_e, (bins.size, 3, 3)).copy()
    i0 = 40
    noise[i0:, 1, 1] = 0.0
    with pytest.raises(ValueError, match=f'detector 1 .*band bin j = {int(bins[i0])}\\b'):
        vn.localized_records(h, srcs, FS, LA_SMALL_N, BAND_HZ, 5, noise_csd_band=noise)
    assert not calls
    monkeypatch.setattr(sy, 'synthesize_csd', real)
    for kw in (dict(), dict(noise_csd_band=noise)):
        res = vn.localized_records(h, srcs, FS, LA_SMALL_N, BAND_HZ, 5, factor='eigh', **kw)
        assert res['factor'] == 'eigh' and np.all(np.isfinite(res['x']))


def test_l11_fresh_import_loads_no_solver():
    code = (
        'import sys\n'
        'import msrnoise.void_noise\n'
        'bad = sorted(m for m in sys.modules if m in {"msrnoise.flowing", "msrnoise.noise_sim",'
        ' "msrnoise.noise_field", "msrnoise.modal", "msrnoise.feedback",'
        ' "msrnoise.time_domain"} or m == "msrnoise.inverse" or m.startswith("msrnoise.inverse."))\n'
        'print("OK" if not bad else f"FOUND: {bad}")\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env,
                          cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == 'OK', proc.stdout


# ===========================================================================
# API: constants, descriptions, conventions
# ===========================================================================

def test_api_constants_and_conventions():
    assert vn.LOCALIZED_SHAPES == ('window', 'gaussian', 'explicit')
    assert vn.HOT_SPOT_FORMS == ('production', 'derivative', 'expansion')
    assert vn.LOCALIZED_KINDS == ('absorber', 'hot_spot')
    c = vn.conventions()
    for key in ('localized_sources', 'localized_spectra', 'localized_shapes', 'hot_spot_forms',
                'localized_transfer', 'localized_csd', 'localized_records',
                'compression', 'transport', 'loop_laws', 'carrier_speed', 'psds', 'modes',
                'channels', 'scaling'):
        assert key in c, key
    assert 'EXACT_ROUTE_NOT_CHECKED' in c['localized_transfer']


def test_api_describe_grounding():
    for src in (blk(), hs(), _src(shape='explicit', x_lo_cm=None, x_hi_cm=None,
                                  values=[0.0, 1.0, 2.0])):
        d = src.describe()
        for key in ('strength', 'spectrum', 'position', 'extent'):
            assert d[key]['status'] == 'labeled assumption', key
        assert set(d['literature']) >= {'handbook', 'ssl', 'suzuki', 'note'}
        assert d['name'] == src.name and d['kind']['value'] == src.kind
        assert d['amplitude_unit']['value'] == src.amplitude_unit
        assert d['shape']['kind'] == src.shape
    dh = hs().describe()
    assert dh['spectrum']['psd']['law'] == 'lorentzian'
    assert (dh['shape']['x0_cm'], dh['shape']['width_cm']) == (60.0, 3.0)
    db = blk().describe()
    assert (db['shape']['x_lo_cm'], db['shape']['x_hi_cm']) == (29.0, 31.0)
    assert _src(psd=2.0).describe()['spectrum']['psd'] == dict(
        law='white', level=2.0, definition='S(omega) = level at every omega, one-sided per Hz')
