"""Gates C1-C11 of card TASK-20261025-07 P1 (void-fraction continuum noise,
msrnoise.void_noise), with the P1 addendum of 2026-10-25.

References, derived here and not read from the code under test or from the
implementer's or the planner's scripts:

* C1: the loop factor L(omega) expanded as the Neumann series phi sum_j
  (r phi exp(-i omega tau_c))^j; the gamma law phi as the Fourier integral
  of the gamma density computed by scipy.integrate.quad (real and imaginary
  parts, epsabs 1e-13) and by mpmath high-precision references stored in
  tests/fixtures/void_noise_p1_references.json.
* C2: the alpha0^2 scaling derived from the model; the compression cross
  term -(alpha0/P0) S_P h_inf; the slip ratio S = (1 - alpha0)/(K - alpha0).
* C3: the reductions to field_csd with propagating(system, level, u_p=inf)
  for compression and propagating(system, level, u_p=u_g) for the transported
  option.
* C4: the product route K_T Sigma_p K_T^H written here with Sigma_p built
  from PropagatingCovariance.factor (u_p = inf for compression and u_p = u_g
  for transport) and the scalar weights (alpha0/P0)^2 S_P and
  alpha0^2 S_theta |L(omega)|^2. The compression-off case is gated against
  the same S_y assembled in extended precision (mpmath, 50 working digits)
  from the module's own element-kernel and factor doubles, to 2e-9 per
  omega (owner decision 2026-10-26, findings loop R1 for REV-7a032dc-01:
  the double product route is itself roundoff-limited on the cancelling
  cell sum and cannot measure the code there); the double product-route
  difference is reported as a diagnostic.
* C6: the two-stage synthesize_modes route with the module's own K_aug,
  S_q and S_e,aug.
* C7-C9: the P3 statistical precedent (Y3/Y4) from test_synthesis.py,
  adapted to the (1 + D) augmented channels.

Default suite: C1-C3, C4 on 512 cells, C5 (four omegas), C6, C7, C8 on C-A,
the REV-bf1aaea-11 coverage tests (slip transfers and transit, PSD
callables, noise_csd, band-flag forwarding, the compression-off pressure
channel), C11. MSRNOISE_VOID_P1_FULL=1 adds C4 on 1024 cells, C9 and C10.
"""
from __future__ import annotations

import functools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import mpmath
import numpy as np
import pytest
import scipy.integrate
import scipy.stats

from msrnoise import noise_field as nf, noise_sim as ns, spectra, synthesis as sy
from msrnoise.mesh import slab_1d
from msrnoise.void_noise import (
    ALPHA0_MAX,
    LOOP_LAWS,
    continuum_csd,
    continuum_records,
    conventions,
    loop_factor,
    slab_continuum_transfers,
    void_continuum,
)

FULL = os.environ.get('MSRNOISE_VOID_P1_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P1_FULL=1')

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'
REF_JSON = FIXTURES / 'void_noise_p1_references.json'

L = 100.0
U = 20.0
P0 = 19.696
SP = 2.5e-5
STHETA = 1.0e-4
ALPHA_LO = 2.3e-4
ALPHA_HI = 4.5e-4
TAU_L = 20.0
TAU_C = 5.0
R_RET = 1.0
N_STAGES = 4
K_SLIP = 1.0

FS = 16.0
N = 2 ** 14
M = 2 ** 10
BAND_RAD = (0.1, 30.0)
BAND_HZ = tuple(b / (2.0 * np.pi) for b in BAND_RAD)
R = 64
ENTROPY_CA = 2026102510
ENTROPY_CS = 2026102511

FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12

Z_DETECTORS = (15.0, 45.0, 75.0)
TAU_DET = 0.5

OMEGA_FOUR = (0.1, 1.0, 10.0, 30.0)


def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    den = np.abs(ref).max()
    return float(np.abs(x - ref).max() / den) if den > 0 else float(np.abs(x - ref).max())


def t_crit(R: int, m: int) -> float:
    p = -np.expm1(np.log1p(-FAMILY_ALPHA) / m)
    return float(scipy.stats.t.ppf(1.0 - p / 2.0, R - 1))


def spawn(entropy, R):
    return np.random.SeedSequence(entropy).spawn(R)


def c8_system(n_cells: int, system_id: str = '1g-zero_flux-loop'):
    medium = dict(nf.C8_MEDIA['msr_1g_flowing']['medium'])
    precursors = list(nf.C8_MEDIA['msr_1g_flowing']['precursors'])
    sigma_a = nf.C8_CRITICAL_SIGMA_A[system_id]
    left, right = system_id.split('-')[1], system_id.split('-')[1]
    loop_time_s = None if system_id.endswith('-open') else nf.C8_LOOP_TIME_S
    return ns.flowing_system(
        slab_1d(L, n_cells), medium, precursors, loop_time_s, nf.C8_RETURN_FRACTION,
        verified_band_rad_s=(0.1, 1.0e3), sigma_a=sigma_a, left=left, right=right,
        name=system_id,
    )


def c8_detectors():
    return [ns.Detector(f'w{z}', 'window', x_lo_cm=z - 1.0, x_hi_cm=z + 1.0,
                        normalization='own') for z in Z_DETECTORS]


def synthetic_h_inf(omega: np.ndarray) -> np.ndarray:
    """h_inf,d = 1/(1 + i omega tau) for C-A."""
    return 1.0 / (1.0 + 1j * omega * TAU_DET)[:, None] * np.ones((omega.size, 3))


def synthetic_h_g(omega: np.ndarray, u_g: float) -> np.ndarray:
    """h_g,d = exp(-i omega z_d/u_g)/(1 + i omega tau) for C-A."""
    z = np.asarray(Z_DETECTORS)
    return np.exp(-1j * omega[:, None] * z[None, :] / u_g) / (1.0 + 1j * omega * TAU_DET)[:, None]


def detector_noise(S_y: np.ndarray) -> np.ndarray:
    """S_e = diag(1e-3 max_f APSD_d) from the noiseless band CSD."""
    apsd = np.real(np.einsum('fdd->fd', S_y))
    levels = 1e-3 * apsd.max(axis=0)
    return np.diag(levels).astype(complex)


def con_m(alpha: float = ALPHA_HI):
    return void_continuum(mean_void_fraction=alpha, pressure_abs=P0, pressure_psd=SP,
                          salt_speed_cm_s=U, core_length_cm=L)


def con_t(alpha: float = ALPHA_HI):
    return void_continuum(mean_void_fraction=alpha, pressure_abs=P0, pressure_psd=SP,
                          salt_speed_cm_s=U, core_length_cm=L,
                          transport_psd=STHETA, return_fraction=R_RET,
                          loop_time_s=TAU_L, loop_law='gamma', loop_stages=N_STAGES)


def con_t_nocomp(alpha: float = ALPHA_HI):
    """CON-T with the compression component off (transport only)."""
    return void_continuum(mean_void_fraction=alpha, pressure_abs=P0, pressure_psd=SP,
                          salt_speed_cm_s=U, core_length_cm=L, compression=False,
                          transport_psd=STHETA, return_fraction=R_RET,
                          loop_time_s=TAU_L, loop_law='gamma', loop_stages=N_STAGES)


def omega_grid(lo: float = 0.1, hi: float = 30.0, n: int = 50) -> np.ndarray:
    return np.logspace(np.log10(lo), np.log10(hi), n)


# ===========================================================================
# C1 loop factor
# ===========================================================================

def _neumann_reference(omega: np.ndarray, phi: np.ndarray, r: float, tau_c: float) -> np.ndarray:
    """Truncated Neumann series phi sum_j (r phi exp(-i omega tau_c))^j."""
    z = r * phi * np.exp(-1j * omega * tau_c)
    max_j = 0
    if r > 0:
        mz = np.abs(z).max()
        if mz > 0:
            max_j = int(np.ceil(np.log(1e-18) / np.log(mz)))
            max_j = max(0, max_j)
    s = np.zeros_like(omega, dtype=complex)
    term = np.ones_like(omega, dtype=complex)
    for _ in range(max_j + 1):
        s += term
        term *= z
    return phi * s


def test_c1_loop_factor_vs_neumann():
    """C1 (a): loop_factor against truncated Neumann series, <= 1e-12."""
    omega = omega_grid()
    for r in (0.5, 1.0):
        for law, stages in (('gamma', 1), ('gamma', 4), ('gamma', 16)):
            phi = np.exp(-stages * np.log(1.0 + 1j * omega * TAU_L / stages)) if law == 'gamma' else np.exp(-1j * omega * TAU_L)
            ref = _neumann_reference(omega, phi, r, TAU_C)
            got = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                              return_fraction=r, loop_law=law, loop_stages=stages)
            assert _e(got, ref) <= 1e-12, (r, law, stages, _e(got, ref))
    # plug with r = 0.5
    phi = np.exp(-1j * omega * TAU_L)
    ref = _neumann_reference(omega, phi, 0.5, TAU_C)
    got = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                      return_fraction=0.5, loop_law='plug', loop_stages=None)
    assert _e(got, ref) <= 1e-12, _e(got, ref)


def _gamma_phi_quad(omega: np.ndarray, tau_l: float, n: int) -> np.ndarray:
    """Fourier integral of the gamma density by scipy.integrate.quad.

    The normalized density t^(n-1) exp(-t) / Gamma(n) is oscillatory at
    large omega, so the domain is split at full periods of the oscillation
    (damped/split quadrature).  Each piece is integrated by quad with
    epsabs=1e-13; the tail beyond the cutoff is below 1e-15 for n <= 4.
    """
    out = np.empty_like(omega, dtype=complex)
    cutoff = 50.0
    for i, w in enumerate(omega):
        a = w * tau_l / n

        def real(t):
            return t ** (n - 1) * math.exp(-t) * math.cos(a * t)

        def imag(t):
            return -t ** (n - 1) * math.exp(-t) * math.sin(a * t)

        if a < 0.5:
            val, _ = scipy.integrate.quad(real, 0.0, cutoff,
                                          limit=200, epsabs=1e-13)
            vai, _ = scipy.integrate.quad(imag, 0.0, cutoff,
                                          limit=200, epsabs=1e-13)
        else:
            period = 2.0 * math.pi / a
            n_seg = int(math.ceil(cutoff / period))
            val = vai = 0.0
            for k in range(n_seg):
                lo = k * period
                hi = min((k + 1) * period, cutoff)
                vr, _ = scipy.integrate.quad(real, lo, hi,
                                             limit=100, epsabs=1e-13)
                vi, _ = scipy.integrate.quad(imag, lo, hi,
                                             limit=100, epsabs=1e-13)
                val += vr
                vai += vi
        out[i] = (val + 1j * vai) / math.gamma(n)
    return out


def test_c1_gamma_phi_vs_quad():
    """C1 (b): gamma phi against scipy.integrate.quad, <= 1e-10."""
    omega = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0])
    for n in (1, 4):
        ref = _gamma_phi_quad(omega, TAU_L, n)
        got = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                          return_fraction=0.0, loop_law='gamma', loop_stages=n)
        assert _e(got, ref) <= 1e-10, (n, _e(got, ref))


def test_c1_gamma_phi_vs_mpmath_references():
    """C1 (b): gamma phi against stored mpmath references, <= 1e-12."""
    assert REF_JSON.exists(), (
        'the committed fixture is missing; regenerate it with '
        'tests/fixtures/make_void_noise_p1_references.py')
    refs = json.loads(REF_JSON.read_text())
    for key in ('gamma_phi_n1', 'gamma_phi_n4'):
        n = 1 if key.endswith('n1') else 4
        data = refs[key]
        omega = np.array([d['omega'] for d in data])
        ref = np.array([d['real'] + 1j * d['imag'] for d in data])
        got = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                          return_fraction=0.0, loop_law='gamma', loop_stages=n)
        assert _e(got, ref) <= 1e-12, (key, _e(got, ref))


def test_c1_gamma_large_n_vs_plug():
    """C1 (c): gamma with n = 10**6 against plug, <= 1e-4 at omega tau_L <= 10."""
    omega = np.linspace(0.01, 0.5, 50)  # omega * TAU_L <= 10
    got = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                      return_fraction=0.0, loop_law='gamma', loop_stages=10 ** 6)
    ref = loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                      return_fraction=0.0, loop_law='plug', loop_stages=None)
    mask = omega * TAU_L <= 10.0
    assert _e(got[mask], ref[mask]) <= 1e-4, _e(got[mask], ref[mask])


# ===========================================================================
# C2 compression / alpha0^2 scaling
# ===========================================================================

def test_c2_alpha0_squared_scaling():
    """C2 (a): S_y ratio equals (alpha_hi/alpha_lo)^2 within 1e-14."""
    omega = np.array(nf.OMEGA_Q_RAD_S)
    h_inf = synthetic_h_inf(omega)
    h_g = synthetic_h_g(omega, U)
    ratio = (ALPHA_HI / ALPHA_LO) ** 2
    # compare high-alpha cases to their low-alpha counterparts
    pairs = ((con_m(ALPHA_HI), con_m(ALPHA_LO), None),
             (con_t(ALPHA_HI), con_t(ALPHA_LO), h_g))
    for cont, other, hg in pairs:
        c = continuum_csd(h_inf, hg if cont.transport else None, cont, omega)
        c0 = continuum_csd(h_inf, hg if other.transport else None, other, omega)
        got = c['S_y'] / c0['S_y']
        assert _e(got, ratio) <= 1e-14, (cont.compression, cont.transport, _e(got, ratio))


def test_c2_s_aug_cross_term():
    """C2 (b): S_aug[:, 1+d, 0] = -(alpha0/P0) h_inf,d S_P."""
    omega = np.array(nf.OMEGA_Q_RAD_S)
    h_inf = synthetic_h_inf(omega)
    h_g = synthetic_h_g(omega, U)
    cont = con_t()
    c = continuum_csd(h_inf, h_g, cont, omega)
    ref = -(cont.mean_void_fraction / cont.pressure_abs) * cont.pressure_psd * h_inf
    assert _e(c['S_aug'][:, 1:, 0], ref) <= 1e-14, _e(c['S_aug'][:, 1:, 0], ref)


def test_c2_slip_and_tau_c():
    """C2 (c): K=1 gives u_g == u bitwise; K=0.8 gives the slip formula."""
    cont1 = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                           salt_speed_cm_s=U, core_length_cm=L)
    assert cont1.carrier_speed_cm_s == U
    assert cont1.tau_core_s == L / U
    cont2 = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                           salt_speed_cm_s=U, core_length_cm=L, slip_K=0.8)
    s = (1.0 - ALPHA_HI) / (0.8 - ALPHA_HI)
    assert _e(cont2.slip_ratio, s) <= 1e-15
    assert _e(cont2.carrier_speed_cm_s, U * s) <= 1e-15
    assert _e(cont2.tau_core_s, L / (U * s)) <= 1e-15


def test_c2_slip_carrier_speed_drives_transfers_and_transit():
    """C2 (c) extended (r1 item 1, V04/V05): with slip_K = 0.8 the
    transported rank-1 factor rides the carrier speed u_g = S u on the slab
    route (not the salt speed), and S_aug's loop factor uses tau_c = L/u_g."""
    omega = np.array(OMEGA_FOUR)
    system = c8_system(512, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                          pressure_psd=SP, salt_speed_cm_s=U, core_length_cm=L,
                          transport_psd=STHETA, return_fraction=R_RET,
                          loop_time_s=TAU_L, loop_law='gamma',
                          loop_stages=N_STAGES, slip_K=0.8)
    u_g = cont.carrier_speed_cm_s
    assert u_g > 1.2 * U  # S = (1 - alpha0)/(0.8 - alpha0) > 1.25
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega)
    ref_g = nf.field_csd(system, detectors, terms,
                         nf.propagating(system, 1.0, u_p=u_g), omega)
    assert np.array_equal(trans['h_g'], ref_g['rank1_factor'])
    salt_g = nf.field_csd(system, detectors, terms,
                          nf.propagating(system, 1.0, u_p=U), omega)
    # liveness: the carrier and salt-speed transfers are visibly different,
    # so the bitwise check above cannot pass with u_p = u
    assert not np.array_equal(trans['h_g'], salt_g['rank1_factor'])
    # the module's tau_c enters S_aug: assemble with loop_factor at L/u_g
    c = continuum_csd(trans['h_inf'], trans['h_g'], cont, omega)

    def assemble(tau_c):
        low = loop_factor(omega, tau_core_s=tau_c, loop_time_s=TAU_L,
                          return_fraction=R_RET, loop_law='gamma',
                          loop_stages=N_STAGES)
        kappa = np.zeros((omega.size, 1 + 3, 2), dtype=complex)
        kappa[:, 0, 0] = 1.0
        kappa[:, 1:, 0] = -(ALPHA_HI / P0) * trans['h_inf']
        kappa[:, 1:, 1] = ALPHA_HI * low[:, None] * trans['h_g']
        col_p = kappa[:, :, 0]
        col_g = kappa[:, :, 1]
        return (SP * col_p[:, :, None] * col_p.conj()[:, None, :]
                + STHETA * col_g[:, :, None] * col_g.conj()[:, None, :])

    assert _e(c['S_aug'], assemble(L / u_g)) <= 1e-14
    # liveness: a transit L/u instead of L/u_g is outside that margin
    assert _e(c['S_aug'], assemble(L / U)) > 1e-12


def test_c2_grounding_table():
    """C2 (d): describe() statuses match Table A for CON-M and CON-T."""
    expected = {
        'mean_void_fraction': 'grounded',
        'pressure_abs': 'grounded',
        'pressure_psd': 'labeled assumption',
        'pressure_unit': 'labeled assumption',
        'salt_speed_cm_s': 'labeled assumption',
        'core_length_cm': 'labeled assumption',
        'compression': 'grounded',
        'transport_psd': 'not supported by the MSRE reports',
        'return_fraction': 'labeled assumption',
        'loop_time_s': 'labeled assumption',
        'loop_law': 'labeled assumption',
        'loop_stages': 'labeled assumption',
        'slip_K': 'labeled assumption',
    }
    for cont in (con_m(), con_t()):
        d = cont.describe()
        for key, status in expected.items():
            assert key in d, (cont.compression, cont.transport, key)
            assert d[key]['status'] == status, (key, d[key]['status'], status)


# ===========================================================================
# C3 reductions to P2/P3
# ===========================================================================

def test_c3_reductions():
    """C3: reductions to field_csd with propagating covariance."""
    omega = np.array(nf.OMEGA_Q_RAD_S)
    system = c8_system(512, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)

    # (a) CON-M against propagating(system, (alpha0/P0)^2 S_P, u_p=inf)
    cont_m = con_m()
    h_inf = slab_continuum_transfers(system, detectors, terms, cont_m, omega)['h_inf']
    c = continuum_csd(h_inf, None, cont_m, omega)
    ref_m = nf.field_csd(system, detectors, terms,
                         nf.propagating(system, (ALPHA_HI / P0) ** 2 * SP, u_p=math.inf),
                         omega)
    assert _e(c['S_y'], ref_m['S_y']) <= 1e-13, _e(c['S_y'], ref_m['S_y'])

    # (b) compression off, transport on, plug r=0 against propagating(system, alpha0^2 S_theta, u_p=u_g)
    cont_t0 = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                             salt_speed_cm_s=U, core_length_cm=L, compression=False,
                             transport_psd=STHETA, return_fraction=0.0, loop_time_s=TAU_L,
                             loop_law='plug', loop_stages=None)
    assert cont_t0.transport
    assert not cont_t0.compression
    trans = slab_continuum_transfers(system, detectors, terms, cont_t0, omega)
    h_g = trans['h_g']
    c0 = continuum_csd(None, h_g, cont_t0, omega)
    ref_t0 = nf.field_csd(system, detectors, terms,
                          nf.propagating(system, ALPHA_HI ** 2 * STHETA, u_p=U),
                          omega)
    assert _e(c0['S_y'], ref_t0['S_y']) <= 1e-13, _e(c0['S_y'], ref_t0['S_y'])
    # |L| = 1 for plug r=0, judged at an explicit tolerance (REV-bf1aaea-13)
    l_mod = np.abs(loop_factor(omega, tau_core_s=TAU_C, loop_time_s=TAU_L,
                               return_fraction=0.0, loop_law='plug',
                               loop_stages=None))
    l_dev = float(np.abs(l_mod - 1.0).max())
    assert l_dev <= 1e-13, l_dev


# ===========================================================================
# C4 factor route
# ===========================================================================

def _product_route_s_y(system, detectors, terms, cont, omega: np.ndarray):
    """Build S_y via K_T Sigma_p K_T^H using PropagatingCovariance.factor.

    Sigma_p = sum_c s_c w_c w_c^H, with w_c from the rank-1 factor of a
    PropagatingCovariance at S_in = 1.0 (u_p = inf for compression, u_p = u_g
    for transport).  The scalar weights are (alpha0/P0)^2 S_P for compression
    and alpha0^2 S_theta |L(omega)|^2 for transport.  The result is the
    Hermitian part of K_T Sigma_p K_T^H.
    """
    D = len(detectors)
    S_ref = np.zeros((omega.size, D, D), dtype=complex)
    if cont.compression:
        cov_inf = nf.PropagatingCovariance(system, 1.0, u_p=math.inf)
        s_c = (cont.mean_void_fraction / cont.pressure_abs) ** 2 * float(cont.pressure_psd)
    else:
        cov_inf = None
        s_c = None
    if cont.transport:
        cov_g = nf.PropagatingCovariance(system, 1.0, u_p=cont.carrier_speed_cm_s)
        s_t = (cont.mean_void_fraction ** 2 * float(cont.transport_psd)
               * np.abs(loop_factor(omega, tau_core_s=cont.tau_core_s,
                                    loop_time_s=cont.loop_time_s,
                                    return_fraction=cont.return_fraction,
                                    loop_law=cont.loop_law,
                                    loop_stages=cont.loop_stages)) ** 2)
    else:
        cov_g = None
    for i, w in enumerate(omega):
        K = nf.element_kernel(system, detectors, terms, w)
        Sigma = np.zeros((system.n, system.n), dtype=complex)
        if cov_inf is not None:
            wf = cov_inf.factor(w)
            Sigma += s_c * np.outer(wf, wf.conj())
        if cov_g is not None:
            wf = cov_g.factor(w)
            Sigma += s_t[i] * np.outer(wf, wf.conj())
        P = K @ Sigma @ K.conj().T
        S_ref[i] = 0.5 * (P + P.conj().T)
    return S_ref


def _hp_transport_s_y(system, detectors, terms, cont, omega: np.ndarray):
    """The transport-only S_y assembled at 50 working decimal digits.

    s_t(omega) v v^H with v = K_T w evaluated in mpmath, the module's own
    double-precision element_kernel rows and propagating factor at
    u_p = u_g taken as exact inputs.  The double product route is itself
    roundoff-limited on the cancelling cell sum (the rank-1 rule in
    AGENTS.md), so it cannot bound the code there; this reference isolates
    the code's matvec and assembly roundoff (REV-7a032dc-01, owner
    decision 2026-10-26)."""
    assert not cont.compression and cont.transport
    D = len(detectors)
    cov_g = nf.PropagatingCovariance(system, 1.0, u_p=cont.carrier_speed_cm_s)
    s_t = (cont.mean_void_fraction ** 2 * float(cont.transport_psd)
           * np.abs(loop_factor(omega, tau_core_s=cont.tau_core_s,
                                loop_time_s=cont.loop_time_s,
                                return_fraction=cont.return_fraction,
                                loop_law=cont.loop_law,
                                loop_stages=cont.loop_stages)) ** 2)
    out = np.empty((omega.size, D, D), dtype=complex)
    with mpmath.workprec(168):  # > 50 working decimal digits
        for i, w in enumerate(omega):
            K = np.asarray(nf.element_kernel(system, detectors, terms, w))
            wf = np.asarray(cov_g.factor(w))
            v = []
            for d in range(D):
                acc = mpmath.mpc(0)
                for k in range(wf.size):
                    acc += (mpmath.mpc(float(K[d, k].real), float(K[d, k].imag))
                            * mpmath.mpc(float(wf[k].real), float(wf[k].imag)))
                v.append(acc)
            si = mpmath.mpf(float(s_t[i]))
            for a in range(D):
                for b in range(D):
                    out[i, a, b] = complex(si * v[a] * mpmath.conj(v[b]))
    return out


def _c4_at_resolution(n_cells: int, cont=None, bound: float = 1e-9,
                      label: str = '', hp: bool = False):
    omega = np.array(nf.OMEGA_Q_RAD_S)
    system = c8_system(n_cells, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = con_t() if cont is None else cont
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega)
    c = continuum_csd(trans['h_inf'], trans['h_g'], cont, omega)
    if hp:
        ref = _hp_transport_s_y(system, detectors, terms, cont, omega)
    else:
        ref = _product_route_s_y(system, detectors, terms, cont, omega)
    e_per = np.array([_e(c['S_y'][i], ref[i]) for i in range(omega.size)])
    max_e = float(e_per.max())
    kind = '50-digit factor route' if hp else 'product route'
    print(f'C4 {label}n={n_cells} max per-omega e vs {kind}: {max_e}')
    print(f'C4 {label}n={n_cells} per-omega e vs {kind}: {e_per}')
    if hp:
        prod = _product_route_s_y(system, detectors, terms, cont, omega)
        e_prod = max(float(_e(c['S_y'][i], prod[i])) for i in range(omega.size))
        print(f'C4 {label}n={n_cells} double product-route difference '
              f'(diagnostic, not gated): {e_prod}')
    assert max_e <= bound, (n_cells, label, max_e, e_per)


def test_c4_factor_route_512():
    """C4 (default): product route e <= 1e-9 per omega on 512 cells."""
    _c4_at_resolution(512)


@full_only
def test_c4_factor_route_1024():
    """C4 (full): product route e <= 1e-9 per omega on 1024 cells."""
    _c4_at_resolution(1024)


def test_c4_compression_off_512():
    """C4 (default): compression off, 50-digit reference e <= 2e-9 per
    omega on 512 cells (REV-7a032dc-01 remedy)."""
    _c4_at_resolution(512, con_t_nocomp(), 2e-9, 'compression off ', hp=True)


@full_only
def test_c4_compression_off_1024():
    """C4 (full): compression off, 50-digit reference e <= 2e-9 per omega
    on 1024 cells (REV-7a032dc-01 remedy)."""
    _c4_at_resolution(1024, con_t_nocomp(), 2e-9, 'compression off ', hp=True)


@full_only
def test_c4_check_csd_cs():
    """C4 (full): factor-route S_aug passes check_csd at every bin of C-S."""
    system = c8_system(1024, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = con_t()
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    omega = 2.0 * np.pi * f
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = omega[bins]
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega_b)
    # noiseless S_aug
    c = continuum_csd(trans['h_inf'], trans['h_g'], cont, omega_b)
    # must not raise
    spectra.check_csd(c['S_aug'], 'S_aug from continuum_csd')
    assert np.isfinite(c['S_aug']).all()


# ===========================================================================
# C5 slab transfers and flags
# ===========================================================================

def _check_slab_transfers(system, detectors, terms, cont, omega):
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega)
    if cont.compression:
        ref_inf = nf.field_csd(system, detectors, terms,
                               nf.propagating(system, 1.0, u_p=math.inf), omega)
        assert np.array_equal(trans['h_inf'], ref_inf['rank1_factor'])
        assert np.array_equal(trans['records']['compression']['propagating_unverified'],
                              ref_inf['propagating_unverified'])
        assert np.array_equal(trans['records']['compression']['exact_route_checked'],
                              ref_inf['exact_route_checked'])
        # u_p=inf is never exact-route-checked
        assert not np.any(trans['records']['compression']['exact_route_checked'])
    if cont.transport:
        ref_g = nf.field_csd(system, detectors, terms,
                             nf.propagating(system, 1.0, u_p=cont.carrier_speed_cm_s), omega)
        assert np.array_equal(trans['h_g'], ref_g['rank1_factor'])
        assert np.array_equal(trans['records']['transport']['propagating_unverified'],
                              ref_g['propagating_unverified'])
        assert np.array_equal(trans['records']['transport']['exact_route_checked'],
                              ref_g['exact_route_checked'])
    # the aggregate flags are the OR / AND of the components' records
    # (REV-bf1aaea-11 item 5: until r1 this was asserted only where every
    # flag was False, so an ignored OR survived)
    expect_unverified = np.zeros(omega.size, dtype=bool)
    expect_checked = np.ones(omega.size, dtype=bool)
    for res in (trans['records']['compression'], trans['records']['transport']):
        if res is not None:
            expect_unverified |= res['propagating_unverified']
            expect_checked &= res['exact_route_checked']
    assert np.array_equal(trans['unverified'], expect_unverified)
    assert np.array_equal(trans['exact_route_all'], expect_checked)
    # exact_route_all is AND -> False because compression contributes all False
    if cont.compression:
        assert not np.any(trans['exact_route_all'])
    return trans


def test_c5_slab_transfers_four_omegas():
    """C5 (default): bitwise transfers and flags at four omegas on 512 cells."""
    omega = np.array(OMEGA_FOUR)
    system = c8_system(512, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = con_t()
    trans = _check_slab_transfers(system, detectors, terms, cont, omega)
    # 512 cells are below the verified propagating mesh, so at all four
    # omegas the transported component is flagged unverified (probe
    # 2026-10-26) and no u_p = inf call is exact-route-checked: the OR is
    # all True and the AND all False (kills a dropped flag OR).
    assert trans['unverified'].all()
    assert not trans['exact_route_all'].any()


def test_c5_transport_only_exact_route_all():
    """C5 (transport-only): exact_route_all at four omegas on 1024 cells."""
    omega = np.array(OMEGA_FOUR)
    system = c8_system(1024, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                          pressure_psd=SP, salt_speed_cm_s=U,
                          core_length_cm=L, compression=False,
                          transport_psd=STHETA, return_fraction=R_RET,
                          loop_time_s=TAU_L, loop_law='gamma',
                          loop_stages=N_STAGES)
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega)
    assert trans['compression'] is False
    assert trans['transport'] is True
    assert np.all(~trans['unverified'])
    assert np.all(trans['exact_route_all'])


@full_only
def test_c5_cs_flags_unverified_all_false():
    """C5 (full): on C-S at 1024 cells unverified is all False."""
    system = c8_system(1024, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    cont = con_t()
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    omega = 2.0 * np.pi * f
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = omega[bins]
    trans = _check_slab_transfers(system, detectors, terms, cont, omega_b)
    assert not np.any(trans['unverified'])


# ===========================================================================
# C6 records identity
# ===========================================================================

def _synthetic_records(cont, seed, with_noise: bool):
    """Build synthetic-transfer records for C-A/C6/C7/C8."""
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    omega = 2.0 * np.pi * f
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = omega[bins]
    h_inf = synthetic_h_inf(omega_b)
    h_g = synthetic_h_g(omega_b, cont.carrier_speed_cm_s) if cont.transport else None

    # noiseless expected CSD to define detector noise
    c0 = continuum_csd(h_inf, h_g, cont, omega_b)
    s_e = detector_noise(c0['S_y']) if with_noise else None

    res = continuum_records(h_inf, h_g, cont, FS, N, BAND_HZ, seed,
                            noise_csd_band=s_e)
    res['h_inf'] = h_inf
    res['h_g'] = h_g
    return res, s_e, bins


@pytest.mark.parametrize('with_noise', [True, False])
def test_c6_records_equal_synthesize_modes(with_noise):
    """C6: continuum_records equals synthesize_modes with its K_aug/S_q/S_e,
    with and without detector noise; X_e is compared too (REV-bf1aaea-13)."""
    cont = con_t()
    seed = np.random.SeedSequence(ENTROPY_CA).spawn(1)[0]
    res, s_e, _ = _synthetic_records(cont, seed, with_noise=with_noise)
    # build Sq_band diagonal from S_q
    bins = res['bins']
    q = res['S_q'].shape[1]
    sq_band = np.zeros((bins.size, q, q))
    sq_band[:, np.arange(q), np.arange(q)] = res['S_q']
    ref = sy.synthesize_modes(res['K_aug'], sq_band, res['S_e_band'], FS, N, BAND_HZ, seed)
    # bitwise equality of all arrays in the result (None fields match None)
    for key in ('x', 'X', 'x_q', 'X_q', 'X_e', 'K', 'expected_csd', 'L_q', 'L_e',
                'bins', 'f_hz', 'omega_rad_s', 'fs_hz', 'N', 'df_hz', 'T_s',
                'scale'):
        if key in ref and key in res:
            if ref[key] is None or res[key] is None:
                assert ref[key] is None and res[key] is None, key
            else:
                assert np.array_equal(ref[key], res[key]), key
    # K_aug against our own build
    kappa, _, _, _ = _build_kappa(cont, res['omega_rad_s'], res['h_inf'] if cont.compression else None,
                                  res['h_g'] if cont.transport else None)
    assert _e(res['K_aug'], kappa) <= 1e-14, _e(res['K_aug'], kappa)
    # pressure record equals the delta-P mode record
    assert np.array_equal(res['x'][0], res['x_q'][0])
    # rfft(x) = X
    Xr = np.fft.rfft(res['x'], axis=-1)
    assert _e(Xr, res['X']) <= 1e-13, _e(Xr, res['X'])
    # x is real
    assert np.isrealobj(res['x'])


def _build_kappa(cont, omega, h_inf, h_g):
    """Test's own K_aug from the model equations."""
    q = 2 if cont.transport else 1
    d = h_inf.shape[1] if h_inf is not None else h_g.shape[1]
    kappa = np.zeros((omega.size, 1 + d, q), dtype=complex)
    kappa[:, 0, 0] = 1.0
    s_q = np.zeros((omega.size, q))
    s_q[:, 0] = float(cont.pressure_psd)
    if cont.compression:
        kappa[:, 1:, 0] = -(cont.mean_void_fraction / cont.pressure_abs) * h_inf
    if cont.transport:
        s_q[:, 1] = float(cont.transport_psd)
        low = loop_factor(omega, tau_core_s=cont.tau_core_s, loop_time_s=cont.loop_time_s,
                          return_fraction=cont.return_fraction, loop_law=cont.loop_law,
                          loop_stages=cont.loop_stages)
        kappa[:, 1:, 1] = cont.mean_void_fraction * low[:, None] * h_g
    return kappa, s_q, d, q


# ===========================================================================
# C7-C9 statistics
# ===========================================================================

def _augmented_s_band(cont, with_noise: bool):
    """S_aug on the C-A band for expected covariance / Welch expectation."""
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    omega = 2.0 * np.pi * f
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = omega[bins]
    h_inf = synthetic_h_inf(omega_b)
    h_g = synthetic_h_g(omega_b, cont.carrier_speed_cm_s) if cont.transport else None
    c = continuum_csd(h_inf, h_g, cont, omega_b)
    s_aug = c['S_aug']
    if with_noise:
        s_e = detector_noise(c['S_y'])
        s_aug = s_aug.copy()
        s_aug[:, 1:, 1:] += s_e[None, :, :]
    return s_aug, bins


def _records_campaign(cont, entropy, with_noise: bool):
    seed_seq = np.random.SeedSequence(entropy)
    s_aug, bins = _augmented_s_band(cont, with_noise)
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    df = FS / N
    E_var = np.real(s_aug).sum(axis=0) * df
    ks = np.arange(1, M // 2)
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]
    ew = sy.expected_welch(s_aug, FS, N, M, BAND_HZ)
    C, Shat = [], []
    for ss in seed_seq.spawn(R):
        res, _, _ = _synthetic_records(cont, ss, with_noise)
        x = res['x']
        C.append(x @ x.T / N)
        Shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    return dict(C=np.stack(C), Shat=np.stack(Shat), E_var=E_var,
                E_welch=ew['E'][ks], ks=ks, s_aug=s_aug, df=df)


def var_t_aug(C, E_var):
    """Y3 on the augmented (1+D) channels: upper triangle with diagonal."""
    R, P = C.shape[0], C.shape[1]
    iu = np.triu_indices(P)
    smp = C[:, iu[0], iu[1]]
    sd = smp.std(axis=0, ddof=1)
    t = (smp.mean(axis=0) - E_var[iu]) / (sd / np.sqrt(R))
    return dict(t=t, m=t.size, tcrit=t_crit(R, t.size), max_abs_t=float(np.abs(t).max()))


def welch_t_aug(Shat, E, ks):
    """Y4 on the augmented channels."""
    R, P = Shat.shape[0], Shat.shape[2]
    edd = np.real(np.einsum('kdd->kd', E))
    cols, exp, thr, labels = [], [], [], []
    for d in range(P):
        cols.append(Shat[:, :, d, d].real)
        exp.append(E[:, d, d].real)
        thr.append(edd[:, d])
        labels += [(int(k), d, d, 're') for k in ks]
    for d in range(P):
        for e in range(d + 1, P):
            g = np.sqrt(np.abs(edd[:, d] * edd[:, e]))
            for part, fn in (('re', np.real), ('im', np.imag)):
                cols.append(fn(Shat[:, :, d, e]))
                exp.append(fn(E[:, d, e]))
                thr.append(g)
                labels += [(int(k), d, e, part) for k in ks]
    smp = np.concatenate(cols, axis=1)
    exp = np.concatenate(exp)
    thr = np.concatenate(thr)
    sd = smp.std(axis=0, ddof=1)
    excl = sd <= EXCLUDE_RTOL * thr
    keep = ~excl
    t = (smp.mean(axis=0)[keep] - exp[keep]) / (sd[keep] / np.sqrt(R))
    m = int(keep.sum())
    return dict(t=t, m=m, tcrit=t_crit(R, m), max_abs_t=float(np.abs(t).max()),
                excluded=[labels[i] for i in np.flatnonzero(excl)], n_tests=len(labels))


def test_c7_variance_ca():
    """C7 (gate): Y3 on C-A, m = 10, max |t| <= 4.1544 (R = 64)."""
    camp = _records_campaign(con_t(), ENTROPY_CA, with_noise=True)
    v = var_t_aug(camp['C'], camp['E_var'])
    assert v['m'] == 10 and round(v['tcrit'], 4) == 4.1544
    print(f'C7 C-A max|t| (tcrit, m): {v["max_abs_t"]}, {v["tcrit"]}, {v["m"]}')
    assert v['max_abs_t'] <= v['tcrit'], v


def test_c8_welch_ca():
    """C8 (gate): Y4 on C-A with t_crit from the actual retained count m
    (R = 64); r1 measured m = 4864 and t_crit = 5.8305 — reported, not
    hard-gated (REV-bf1aaea-13)."""
    camp = _records_campaign(con_t(), ENTROPY_CA, with_noise=True)
    v = welch_t_aug(camp['Shat'], camp['E_welch'], camp['ks'])
    assert math.isclose(v['tcrit'], t_crit(R, v['m']), rel_tol=0.0, abs_tol=1e-12)
    print(f'C8 C-A max|t| (tcrit, m, excluded): {v["max_abs_t"]}, {v["tcrit"]}, {v["m"]}, {len(v["excluded"])}')
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'], v['excluded'][:20])


@full_only
def test_c9_cs_variance():
    """C9 (full): C7 on C-S."""
    cont = con_t()
    camp = _records_campaign_cs(cont, ENTROPY_CS, with_noise=True)
    v = var_t_aug(camp['C'], camp['E_var'])
    print(f'C9 C-S variance max|t| (tcrit, m): {v["max_abs_t"]}, {v["tcrit"]}, {v["m"]}')
    assert v['max_abs_t'] <= v['tcrit'], v


@full_only
def test_c9_cs_welch():
    """C9 (full): C8 on C-S."""
    cont = con_t()
    camp = _records_campaign_cs(cont, ENTROPY_CS, with_noise=True)
    v = welch_t_aug(camp['Shat'], camp['E_welch'], camp['ks'])
    print(f'C9 C-S Welch max|t| (tcrit, m, excluded): {v["max_abs_t"]}, {v["tcrit"]}, {v["m"]}, {len(v["excluded"])}')
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'], v['excluded'][:20])


def _records_campaign_cs(cont, entropy, with_noise: bool):
    """Records campaign on the C-S solver spectrum."""
    seed_seq = np.random.SeedSequence(entropy)
    system = c8_system(1024, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    omega = 2.0 * np.pi * f
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = omega[bins]
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega_b)
    c0 = continuum_csd(trans['h_inf'], trans['h_g'], cont, omega_b)
    s_e = detector_noise(c0['S_y']) if with_noise else None
    s_aug = c0['S_aug'].copy()
    if with_noise:
        s_aug[:, 1:, 1:] += s_e[None, :, :]
    df = FS / N
    E_var = np.real(s_aug).sum(axis=0) * df

    ks = np.arange(1, M // 2)
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]
    ew = sy.expected_welch(s_aug, FS, N, M, BAND_HZ)

    C, Shat = [], []
    for ss in seed_seq.spawn(R):
        res = continuum_records(trans['h_inf'], trans['h_g'], cont, FS, N, BAND_HZ, ss,
                                noise_csd_band=s_e)
        x = res['x']
        C.append(x @ x.T / N)
        Shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    return dict(C=np.stack(C), Shat=np.stack(Shat), E_var=E_var,
                E_welch=ew['E'][ks], ks=ks, s_aug=s_aug, df=df)


# ===========================================================================
# C10 reported
# ===========================================================================

@full_only
def test_c10_reported():
    """C10 (reported, not gated): transfer estimate, coherence, APSD, drop, share."""
    cont = con_t()
    camp = _records_campaign(cont, ENTROPY_CA, with_noise=True)
    S_aug = camp['s_aug']
    E_welch = camp['E_welch']
    # (i) transfer estimate G_hat_d = S_hat[1+d,0]/S_hat[0,0] (seed mean),
    # the expected-Welch ratio and -(alpha0/P0) h_inf,d
    S_hat_mean = camp['Shat'].mean(axis=0)
    f_w = np.fft.rfftfreq(M, d=1.0 / FS)[camp['ks']]
    omega_w = 2.0 * np.pi * f_w
    h_inf_w = synthetic_h_inf(omega_w)
    G_meas = S_hat_mean[:, 1:, 0] / S_hat_mean[:, 0:1, 0]
    G_welch = E_welch[:, 1:, 0] / E_welch[:, 0:1, 0]
    G_analytic = -(cont.mean_void_fraction / cont.pressure_abs) * h_inf_w
    print(f'C10(i) seed-mean transfer estimate (first bin): {G_meas[0]}')
    print(f'C10(i) expected-Welch ratio (first bin): {G_welch[0]}')
    print(f'C10(i) -(alpha0/P0) h_inf (first bin): {G_analytic[0]}')
    print('C10(i) e(seed mean vs expected-Welch) = '
          f'{_e(G_meas, G_welch)}, e(seed mean vs analytic) = {_e(G_meas, G_analytic)}')
    e_bins = np.abs(G_meas - G_welch).max(axis=1) / np.abs(G_welch).max(axis=1)
    i_worst = int(np.argmax(e_bins))
    mid = f_w >= 4.0 * (FS / M)
    print(f'C10(i) worst bin f = {f_w[i_worst]:.6g} Hz, e = {e_bins[i_worst]:.4g}; '
          f'mid-band max e = {e_bins[mid].max():.4g} (bins f >= {4.0 * FS / M:.6g} Hz)')
    print(f'C10(i) expected-Welch vs analytic e = {_e(G_welch, G_analytic):.4g}')
    coh = spectra.coherence(S_aug)
    print(f'C10(i) mean coherence pressure-det: {np.abs(coh[:, 1:, 0]).mean(axis=0)}')
    # (ii) band-averaged own APSD at both alpha0 values (C-A grid, not Welch)
    f_hz_all = np.fft.rfftfreq(N, d=1.0 / FS)
    for alpha in (ALPHA_LO, ALPHA_HI):
        c = con_t(alpha)
        s_aug, bins_aug = _augmented_s_band(c, with_noise=False)
        f_aug = f_hz_all[bins_aug]
        apsd = spectra.apsd(s_aug[:, 1:, 1:])
        band_avg = np.mean(apsd[(f_aug >= 0.5) & (f_aug <= 2.0)], axis=0)
        print(f'C10(ii) alpha={alpha} 0.5-2 Hz APSD avg: {band_avg}')
    # (iii) APSD drop from 0.2 to 1 Hz on C-S
    system = c8_system(1024, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    trans = slab_continuum_transfers(system, detectors, terms, cont, omega_w)
    c = continuum_csd(trans['h_inf'], trans['h_g'], cont, omega_w)
    apsd = spectra.apsd(c['S_y'])
    i0 = int(np.argmin(np.abs(f_w - 0.2)))
    i1 = int(np.argmin(np.abs(f_w - 1.0)))
    print(f'C10(iii) C-S APSD drop 0.2->1.0 Hz: {apsd[i0]} -> {apsd[i1]}')
    # (iv) transported share of the detector APSD on C-S (REV-bf1aaea-12):
    # the alpha0^2 S_theta |L(omega)|^2 |h_g|^2 term over the noise-free
    # APSD, reported per decade of the [0.1, 30] rad/s band
    omega_dec = np.array(OMEGA_FOUR)
    trans_d = slab_continuum_transfers(system, detectors, terms, cont, omega_dec)
    c_d = continuum_csd(trans_d['h_inf'], trans_d['h_g'], cont, omega_dec)
    low_d = loop_factor(omega_dec, tau_core_s=cont.tau_core_s,
                        loop_time_s=cont.loop_time_s,
                        return_fraction=cont.return_fraction,
                        loop_law=cont.loop_law, loop_stages=cont.loop_stages)
    apsd_dec = spectra.apsd(c_d['S_y'])
    transported = ((STHETA * ALPHA_HI ** 2 * np.abs(low_d) ** 2)[:, None]
                   * np.abs(trans_d['h_g']) ** 2)
    share_dec = transported / apsd_dec
    for i, w in enumerate(omega_dec):
        print(f'C10(iv) C-S omega = {w} rad/s: |L|^2 = '
              f'{np.abs(low_d[i]) ** 2:.6g}, transported APSD share = '
              f'{share_dec[i]}')
    # (v) toy slab reactivity per unit void from the one-group buckling
    # estimate rho = -D B^2/(sigma_a + D B^2), B = pi/L, D = 1 cm
    B2 = (math.pi / L) ** 2
    sigma_a_crit = nf.C8_CRITICAL_SIGMA_A['1g-zero_flux-loop'][0]
    rho = -B2 / (sigma_a_crit + B2)
    print(f'C10(v) buckling estimate rho = {rho:.6g} per unit void fraction '
          f'= {rho:.4g} %/vol% (reports: -0.18 %/vol%)')
    # (vi) runtimes omitted in unit test


# ===========================================================================
# REV-bf1aaea-11: behaviour the r1 mutants found uncovered
# ===========================================================================

def test_callable_psds_evaluated_at_omega_and_sign_checked():
    """r1 items 2-3 (V03, V08): non-flat PSD callables are evaluated at the
    omega axis (rad/s, not f), and a callable returning a negative density
    is refused at evaluation."""
    omega = np.array([0.5, 2.0, 8.0])
    calls_p, calls_t = [], []

    def sp(w):
        w = np.asarray(w, dtype=float)
        calls_p.append(w.copy())
        return SP * (1.0 + (w / 10.0) ** 2)

    def st(w):
        w = np.asarray(w, dtype=float)
        calls_t.append(w.copy())
        return STHETA * (1.0 + 0.5 * np.cos(w / 7.0))

    def h(w):
        return (1.0 / (1.0 + 1j * np.asarray(w, dtype=float) * TAU_DET)[:, None]
                * np.ones((np.size(w), 3)))

    cont = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                          pressure_psd=sp, salt_speed_cm_s=U,
                          core_length_cm=L, transport_psd=st,
                          return_fraction=R_RET, loop_time_s=TAU_L,
                          loop_law='gamma', loop_stages=N_STAGES)
    c = continuum_csd(h(omega), synthetic_h_g(omega, cont.carrier_speed_cm_s),
                      cont, omega)
    assert any(np.array_equal(a, omega) for a in calls_p), \
        'the pressure PSD was never evaluated at the omega grid'
    assert any(np.array_equal(a, omega) for a in calls_t), \
        'the transport PSD was never evaluated at the omega grid'
    assert np.array_equal(c['S_q'][:, 0], sp(omega))
    assert np.array_equal(c['S_q'][:, 1], st(omega))
    # negative densities refused, naming the PSD
    neg_p = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                           pressure_psd=lambda w: -SP * np.ones_like(np.asarray(w)),
                           salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='pressure_psd'):
        continuum_csd(h(omega), None, neg_p, omega)
    neg_t = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                           pressure_psd=SP, salt_speed_cm_s=U, core_length_cm=L,
                           compression=False,
                           transport_psd=lambda w: -STHETA * np.ones_like(np.asarray(w)),
                           return_fraction=R_RET, loop_time_s=TAU_L,
                           loop_law='gamma', loop_stages=N_STAGES)
    with pytest.raises(ValueError, match='transport_psd'):
        continuum_csd(None, synthetic_h_g(omega, cont.carrier_speed_cm_s),
                      neg_t, omega)


def test_continuum_csd_noise_csd_added_to_detector_block():
    """r1 item 3 (V12): continuum_csd(noise_csd=...) adds the detector
    noise to the detector block only: S_y grows by exactly S_e, the
    pressure row and column of S_e,aug stay zero, and the pressure
    channel's own density is unchanged."""
    omega = np.array(nf.OMEGA_Q_RAD_S)
    cont = con_t()
    h_inf = synthetic_h_inf(omega)
    h_g = synthetic_h_g(omega, cont.carrier_speed_cm_s)
    c0 = continuum_csd(h_inf, h_g, cont, omega)
    s_e = detector_noise(c0['S_y'])
    c1 = continuum_csd(h_inf, h_g, cont, omega, noise_csd=s_e)
    assert c1['detector_noise'] is True and c0['detector_noise'] is False
    se_b = np.broadcast_to(s_e, (omega.size, 3, 3))
    assert np.array_equal(c1['S_y'], c0['S_y'] + se_b)
    assert np.array_equal(c1['S_e'], se_b)
    assert np.array_equal(c1['S_aug'][:, 1:, 1:], c1['S_y'])
    assert np.array_equal(c1['S_e_aug'][:, 1:, 1:], se_b)
    z3 = np.zeros((omega.size, 3), dtype=complex)
    # S_e,aug has a zero pressure row and column, and the noise changes
    # nothing outside the detector block (the nonzero pressure cross-block
    # of S_aug is the compression term, identical in c0)
    assert np.array_equal(c1['S_e_aug'][:, 1:, 0], z3)
    assert np.array_equal(c1['S_e_aug'][:, 0, 1:], z3)
    assert not np.any(c1['S_e_aug'][:, 0, 0])
    assert np.array_equal(c1['S_aug'][:, 1:, 0], c0['S_aug'][:, 1:, 0])
    assert np.array_equal(c1['S_aug'][:, 0, 1:], c0['S_aug'][:, 0, 1:])
    assert np.array_equal(c1['S_aug'][:, 0, 0], c0['S_aug'][:, 0, 0])


def test_continuum_records_forwards_verified_band_and_unverified():
    """r1 item 4 (V06, V07): continuum_records forwards verified_band_hz
    and the unverified mask to synthesis (outside='refuse' raises at a
    flagged bin; outside='flag' carries the solver flags and the records
    equal a direct synthesize_modes call with the same rules)."""
    cont = con_t()
    seed = np.random.SeedSequence(ENTROPY_CA).spawn(1)[0]
    res0, s_e, bins = _synthetic_records(cont, seed, with_noise=True)
    omega_b = res0['omega_rad_s']
    h_inf = synthetic_h_inf(omega_b)
    h_g = synthetic_h_g(omega_b, cont.carrier_speed_cm_s)
    n = bins.size
    verified = (2.0 * BAND_HZ[0], 0.9 * BAND_HZ[1])
    with pytest.raises(ValueError, match='below the verified band'):
        continuum_records(h_inf, h_g, cont, FS, N, BAND_HZ, seed,
                          noise_csd_band=s_e, verified_band_hz=verified,
                          outside='refuse')
    mask = np.zeros(n, dtype=bool)
    mask[n // 2] = True
    with pytest.raises(ValueError, match='flagged unverified'):
        continuum_records(h_inf, h_g, cont, FS, N, BAND_HZ, seed,
                          noise_csd_band=s_e, unverified=mask,
                          outside='refuse')
    res = continuum_records(h_inf, h_g, cont, FS, N, BAND_HZ, seed,
                            noise_csd_band=s_e, verified_band_hz=verified,
                            outside='flag', unverified=mask)
    f_band = res['f_hz']
    expect_below = f_band < verified[0]
    expect_above = f_band > verified[1]
    fl = res['flags']
    assert fl['outside'] == 'flag' and fl['verified_band_hz'] == verified
    assert np.array_equal(fl['below_verified_band'], expect_below)
    assert np.array_equal(fl['above_verified_band'], expect_above)
    assert np.array_equal(fl['unverified'], mask)
    assert np.array_equal(fl['flagged'], expect_below | expect_above | mask)
    assert fl['n_unverified'] == 1
    q = res['S_q'].shape[1]
    sq_band = np.zeros((n, q, q))
    sq_band[:, np.arange(q), np.arange(q)] = res['S_q']
    direct = sy.synthesize_modes(res['K_aug'], sq_band, res['S_e_band'],
                                 FS, N, BAND_HZ, seed,
                                 verified_band_hz=verified, outside='flag',
                                 unverified=mask)
    for key in ('x', 'X', 'x_q', 'X_q', 'X_e'):
        assert np.array_equal(direct[key], res[key]), key
    assert np.array_equal(direct['flags']['flagged'], fl['flagged'])


def test_compression_off_pressure_channel():
    """r1 item 6 (V10): with compression off the pressure mode still
    drives channel 0 with unit gain: S_aug[:, 0, 0] = S_P with zero
    cross-blocks, and the noise-free pressure record equals the delta-P
    mode record (and is not identically zero)."""
    omega = np.array(nf.OMEGA_Q_RAD_S)
    cont = con_t_nocomp()
    h_g = synthetic_h_g(omega, cont.carrier_speed_cm_s)
    c = continuum_csd(None, h_g, cont, omega)
    assert np.array_equal(c['S_aug'][:, 0, 0], np.full(omega.size, SP))
    assert not np.any(c['S_aug'][:, 1:, 0])
    assert not np.any(c['S_aug'][:, 0, 1:])
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    omega_b = 2.0 * np.pi * f[bins]
    seed = np.random.SeedSequence(ENTROPY_CS).spawn(1)[0]
    res = continuum_records(None, synthetic_h_g(omega_b, cont.carrier_speed_cm_s),
                            cont, FS, N, BAND_HZ, seed)
    assert np.array_equal(res['x'][0], res['x_q'][0])
    assert np.any(res['x'][0] != 0.0)


# ===========================================================================
# C11 refusals and imports
# ===========================================================================

def test_c11_refusals():
    """C11: every refusal raises ValueError naming the input."""
    with pytest.raises(ValueError, match='mean_void_fraction'):
        void_continuum(mean_void_fraction=0.0, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='mean_void_fraction'):
        void_continuum(mean_void_fraction=0.02, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='mean_void_fraction'):
        void_continuum(mean_void_fraction=ALPHA0_MAX, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='pressure_abs'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=0.0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='pressure_psd'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=-1.0,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='pressure_psd'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=np.inf,
                       salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='salt_speed_cm_s'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=0.0, core_length_cm=L)
    with pytest.raises(ValueError, match='core_length_cm'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=0.0)
    with pytest.raises(ValueError, match='slip_K'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, slip_K=ALPHA_HI)
    with pytest.raises(ValueError, match='transport_psd'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=-1.0,
                       return_fraction=0.5, loop_time_s=TAU_L)
    with pytest.raises(ValueError, match='return_fraction'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=1.5, loop_time_s=TAU_L)
    with pytest.raises(ValueError, match=r"return_fraction = 1.*'plug'"):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=1.0, loop_time_s=TAU_L, loop_law='plug')
    with pytest.raises(ValueError, match='loop_stages'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=0.5, loop_time_s=TAU_L, loop_law='gamma',
                       loop_stages=0)
    with pytest.raises(ValueError, match='loop_law'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=0.5, loop_time_s=TAU_L, loop_law='bogus')
    with pytest.raises(ValueError, match='loop_stages'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=0.5, loop_time_s=TAU_L, loop_law='gamma',
                       loop_stages=2.5)
    with pytest.raises(ValueError, match='return_fraction'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       loop_time_s=TAU_L)
    with pytest.raises(ValueError, match='return_fraction'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, return_fraction=0.5)
    with pytest.raises(ValueError, match='loop_time_s'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, loop_time_s=TAU_L)
    # transport with a nonpositive loop time is refused (V02, r1 item 7):
    # void_continuum, and loop_factor directly
    with pytest.raises(ValueError, match='loop_time_s'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=0.5, loop_time_s=0.0, loop_law='gamma',
                       loop_stages=N_STAGES)
    with pytest.raises(ValueError, match='loop_time_s'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=0.5, loop_time_s=-TAU_L, loop_law='gamma',
                       loop_stages=N_STAGES)
    with pytest.raises(ValueError, match='loop_time_s'):
        loop_factor(np.array([1.0]), tau_core_s=TAU_C, loop_time_s=0.0,
                    return_fraction=0.5, loop_law='gamma', loop_stages=N_STAGES)
    # a negative return fraction is refused (r1 item 7)
    with pytest.raises(ValueError, match='return_fraction'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, transport_psd=STHETA,
                       return_fraction=-0.5, loop_time_s=TAU_L, loop_law='gamma',
                       loop_stages=N_STAGES)
    with pytest.raises(ValueError, match='loop_law'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, loop_law='plug')
    with pytest.raises(ValueError, match='at least one noise component'):
        void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                       salt_speed_cm_s=U, core_length_cm=L, compression=False)
    # callable PSD wrong shape is refused when evaluated
    bad_cont = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                              pressure_psd=lambda w: np.ones((2, 2)),
                              salt_speed_cm_s=U, core_length_cm=L)
    with pytest.raises(ValueError, match='pressure_psd'):
        continuum_csd(synthetic_h_inf(np.array([1.0])), None, bad_cont,
                      np.array([1.0]))
    # h shape errors
    cont = con_t()
    with pytest.raises(ValueError, match='h_inf'):
        continuum_csd(np.ones(5), None, cont, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match='h_g'):
        continuum_csd(np.ones((2, 3)), np.ones((2, 2)), cont, np.array([1.0, 2.0]))
    # slab transfer mismatches
    system = c8_system(512, '1g-zero_flux-loop')
    detectors = c8_detectors()
    terms = nf.void_terms(system, c_f=0.0, c_r=0.0)
    bad_cont = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                              salt_speed_cm_s=U + 1.0, core_length_cm=L)
    with pytest.raises(ValueError, match='salt speed'):
        slab_continuum_transfers(system, detectors, terms, bad_cont, np.array([1.0]))
    bad_cont2 = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0, pressure_psd=SP,
                               salt_speed_cm_s=U, core_length_cm=L + 1.0)
    with pytest.raises(ValueError, match='mesh length'):
        slab_continuum_transfers(system, detectors, terms, bad_cont2, np.array([1.0]))
    # the 1e-12 relative match rule, pinned from both sides (V09, V13: a
    # 1e-3 tolerance passed r1): a 1e-9-relative mismatch is refused and a
    # 1e-13-relative one accepted, for the speed and the length alike
    for rel, raises in ((1e-9, True), (1e-13, False)):
        fine_u = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                                pressure_psd=SP, salt_speed_cm_s=U * (1.0 + rel),
                                core_length_cm=L)
        fine_l = void_continuum(mean_void_fraction=ALPHA_HI, pressure_abs=P0,
                                pressure_psd=SP, salt_speed_cm_s=U,
                                core_length_cm=L * (1.0 + rel))
        if raises:
            with pytest.raises(ValueError, match='salt speed'):
                slab_continuum_transfers(system, detectors, terms, fine_u,
                                         np.array([1.0]))
            with pytest.raises(ValueError, match='mesh length'):
                slab_continuum_transfers(system, detectors, terms, fine_l,
                                         np.array([1.0]))
        else:
            slab_continuum_transfers(system, detectors, terms, fine_u,
                                     np.array([1.0]))
            slab_continuum_transfers(system, detectors, terms, fine_l,
                                     np.array([1.0]))
    stag_medium = dict(system.medium)
    stag_medium['u'] = 0.0
    stagnant = ns.NoiseSystem('stagnant', system.mesh, stag_medium,
                              list(system.precursors), np.asarray(system.phi0),
                              (0.1, 1.0e3), name='stagnant')
    with pytest.raises(ValueError, match='flowing noise system'):
        slab_continuum_transfers(stagnant, detectors, terms, con_t(), np.array([1.0]))


def test_c11_fresh_import_does_not_load_solvers():
    """C11: a fresh import of msrnoise.void_noise loads none of flowing,
    noise_sim, noise_field, modal."""
    code = (
        'import sys\n'
        'before = set(sys.modules)\n'
        'import msrnoise.void_noise\n'
        'after = set(sys.modules)\n'
        'forbidden = {"msrnoise.flowing", "msrnoise.noise_sim", "msrnoise.noise_field", "msrnoise.modal"}\n'
        'found = forbidden & after\n'
        'print("OK" if not found else f"FOUND: {found}")\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True, text=True, env=env,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert 'OK' in proc.stdout, proc.stdout


# ===========================================================================
# Regression / sanity helpers
# ===========================================================================

def test_module_conventions():
    """Sanity: conventions() carries the continuum keys."""
    c = conventions()
    for key in ('compression', 'transport', 'loop_laws', 'carrier_speed', 'psds',
                'modes', 'channels', 'scaling'):
        assert key in c
