"""Checks PL1-PL7 of card TASK-20261025-07 P2b (the salt-carried hot spot,
V10 plume, with heat exchange, in msrnoise.void_noise), addendum of
2026-11-11, section E, with the owner's post-results ruling of 2026-11-13
on PL2 (b): judged as max|h - h_fc| / max_d sum_k |K_dk||w_k| <= 1e-13
(the original route-against-route 1e-12 is printed as a reading).

References, derived here and not read from the code under test:

* PL1: kappa = omega^2 a_f/(u (a_g^2 + omega^2)) + i (omega/u)(1 + a_f
  a_g/(a_g^2 + omega^2)) (real and imaginary parts written out); the cell
  average (1/dx_k) int_{max(x_k, x_s)}^{x_k+1} exp(-kappa (x - x_s)) dx in
  mpmath at 50 digits; E1(z) = (1 - exp(-z))/z in mpmath on one cell.
* PL2: noise_field.propagating(...).factor (window (x_s, L)) and
  field_csd(..., propagating(system, 1.0))['rank1_factor'], judged against
  the term scale max_d sum_k |K_dk||w_k| of the element kernel.
* PL3, PL4: feedback.kernel at zero power, nodes='cells', one inlet
  temperature mode (first-order upwind salt rows, graphite rows); the
  graphite factor a_g (a_g - i omega)/(a_g^2 + omega^2).
* PL5: the P2a route (localized_csd, localized_records) with a
  LocalizedSource of the same name and spectrum in place of the plume;
  synthesis.synthesize_csd on the module's S_aug; S_aug written here; the
  Y4 Welch reading of the P3 statistical precedent (single stage, R = 64,
  Sidak family alpha 1e-3).
* PL7: the refusals; a fresh interpreter for the import rule.

Default suite: PL1, PL2, PL3 (256 and 1024 cells), PL4, PL5 (a)-(c), PL7
and the API checks. MSRNOISE_VOID_P2B_FULL=1 adds PL5's statistical family
and the reported PL6 (R-F1, R-T1, R-U; values printed, run with -s).
"""
from __future__ import annotations

import dataclasses
import functools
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
from msrnoise import synthesis as sy
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d

FULL = os.environ.get('MSRNOISE_VOID_P2B_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P2B_FULL=1')

ROOT = Path(__file__).resolve().parents[1]

TWO_PI = 2.0 * np.pi
L_CM = 100.0
U = 20.0                      # cm/s, the salt speed of SYS-1 (C8 msr_1g_flowing)
Z_DETECTORS = (15.0, 45.0, 75.0)
TAU_DET = 0.5
ALPHA_S = -8.712e-5           # 1/K, salt (card fact 5)
ALPHA_G = -6.66e-5            # 1/K, graphite (card fact 5)
HS_GAIN = -4.356e-3           # L-A synthetic hot-spot gain
M_F = 1.8e+6                  # J/K
M_G = 6.444e+6                # J/K
HA = {'EX-M': 3.6e+4, 'EX-S': 3.6e+6}
EX = {'EX-0': (0.0, 0.0),
      'EX-M': (HA['EX-M'] / M_F, HA['EX-M'] / M_G),
      'EX-S': (HA['EX-S'] / M_F, HA['EX-S'] / M_G)}
X_S = (0.0, 30.0, 30.03)
X_PLM = 30.0

FS = 16.0
N = 2 ** 14
M = 2 ** 10
N_SMALL = 2 ** 10
BAND_HZ = (0.1 / TWO_PI, 30.0 / TWO_PI)
R = 64
ENTROPY_PL5 = 2026111103
FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12

OMEGA_Q = np.array(nf.OMEGA_Q_RAD_S)
OMEGA_LOW = OMEGA_Q[OMEGA_Q <= 1.0]           # PL3: the seven omegas at or below 1 rad/s
OMEGA_HIGH = OMEGA_Q[OMEGA_Q > 1.0]
OMEGA_FOUR = np.array([0.1, 1.0, 10.0, 30.0])
OMEGA_DC = 1.0e-6
CELLS = (512, 1024)


# ===========================================================================
# helpers
# ===========================================================================

def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    return float(np.abs(x - ref).max() / np.abs(ref).max())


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


def edges(n_cells: int) -> np.ndarray:
    e = np.linspace(0.0, L_CM, n_cells + 1)
    assert np.array_equal(e, np.arange(n_cells + 1) * (L_CM / n_cells))   # exact multiples
    return e


def plume(x_s=X_PLM, ex='EX-M', psd=1.0, name='PLM', u=U, length=L_CM):
    a_f, a_g = EX[ex]
    return vn.plume_source(name, psd=psd, x_s_cm=x_s, salt_speed_cm_s=u, core_length_cm=length,
                           exchange_salt_per_s=a_f, exchange_graphite_per_s=a_g)


def plm():
    """PLM of the card: x_s = 30 cm, lorentzian_psd(1.0, 5.0) K^2/Hz, EX-M."""
    return plume(X_PLM, 'EX-M', psd=vn.lorentzian_psd(1.0, 5.0), name='PLM')


def plm_standin():
    """The P2a route's LocalizedSource with the plume's name, spectrum and unit."""
    return vn.localized_source('PLM', kind='hot_spot', psd=vn.lorentzian_psd(1.0, 5.0),
                               amplitude_unit='K', shape='window', x_lo_cm=30.0, x_hi_cm=100.0)


def blk():
    return vn.localized_source('BLK', kind='absorber', psd=vn.lorentzian_psd(1.0e-6, 1.0),
                               amplitude_unit='relative', shape='window',
                               x_lo_cm=29.0, x_hi_cm=31.0)


BLK_TERMS = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)


def salt_terms(sys_):
    return vn.hot_spot_terms(sys_, form='production', alpha_per_K=ALPHA_S)


def graphite_terms(sys_):
    return vn.hot_spot_terms(sys_, form='production', alpha_per_K=ALPHA_G)


def own_kappa(omega, a_f, a_g, u=U):
    """kappa = (i omega/u)(1 + a_f/(i omega + a_g)), real and imaginary
    parts written out."""
    om = np.asarray(omega, dtype=float)
    den = a_g ** 2 + om ** 2
    return om ** 2 * a_f / (u * den) + 1j * (om / u) * (1.0 + a_f * a_g / den)


def own_graphite(omega, a_g):
    """a_g/(i omega + a_g) = a_g (a_g - i omega)/(a_g^2 + omega^2)."""
    om = np.asarray(omega, dtype=float)
    return a_g * (a_g - 1j * om) / (a_g ** 2 + om ** 2)


def lorentz(level, tau, omega):
    return level / (1.0 + (np.asarray(omega) * tau) ** 2)


@functools.lru_cache(maxsize=None)
def mp_plume(n_cells: int, x_s: float, ex: str, omega: float) -> np.ndarray:
    """The exact cell averages of exp(-kappa (x - x_s)) over the part of each
    cell at or beyond x_s (edges k L/n), 0 upstream, at 50 digits."""
    a_f, a_g = EX[ex]
    e = edges(n_cells)
    out = np.zeros(n_cells, dtype=complex)
    with mpmath.workdps(50):
        s = mpmath.mpc(0, mpmath.mpf(omega))
        kap = (s / mpmath.mpf(U)) * (1 + mpmath.mpf(a_f) / (s + mpmath.mpf(a_g)))
        xs = mpmath.mpf(x_s)
        dx = mpmath.mpf(L_CM) / n_cells                       # exact: L/n is a dyadic double
        step = mpmath.exp(-kap * dx)
        first = int(np.flatnonzero(e[1:] > x_s)[0])
        e_hi = mpmath.exp(-kap * (mpmath.mpf(e[first + 1]) - xs))
        e_lo = mpmath.exp(-kap * (max(mpmath.mpf(e[first]), xs) - xs))
        den = kap * dx
        for k in range(first, n_cells):
            out[k] = complex((e_lo - e_hi) / den)
            e_lo, e_hi = e_hi, e_hi * step
    return out


def mp_e1(z: complex) -> complex:
    with mpmath.workdps(50):
        zz = mpmath.mpc(z.real, z.imag)
        return complex((1 - mpmath.exp(-zz)) / zz)


def term_scale(k_t: np.ndarray, w: np.ndarray) -> float:
    """max_d sum_k |K_dk||w_k|."""
    return float((np.abs(k_t) @ np.abs(w)).max())


# ===========================================================================
# PL1 decay and plume factor
# ===========================================================================

@pytest.mark.parametrize('ex', list(EX))
def test_pl1_decay_closed_form(ex):
    a_f, a_g = EX[ex]
    om = np.concatenate([OMEGA_Q, [OMEGA_DC, 1.0e-3, 1.0e+2, 1.0e+3]])
    kap = vn.plume_decay(om, salt_speed_cm_s=U, exchange_salt_per_s=a_f,
                         exchange_graphite_per_s=a_g)
    ref = own_kappa(om, a_f, a_g)
    assert kap.shape == om.shape and kap.dtype == complex
    rel = np.abs(kap - ref) / np.abs(ref)
    print(f'PL1 decay {ex}: max relative error {rel.max():.3e}')
    assert np.all(rel <= 1e-15), rel.max()
    # Re kappa >= 0 (decays downstream); exactly 0 for the frozen pattern
    assert np.all(kap.real >= 0.0)
    if ex == 'EX-0':
        assert np.all(kap.real == 0.0)
    # scalar omega and the source's own method give the same numbers
    assert np.array_equal(vn.plume_decay(1.0, salt_speed_cm_s=U, exchange_salt_per_s=a_f,
                                         exchange_graphite_per_s=a_g),
                          vn.plume_decay(np.array([1.0]), salt_speed_cm_s=U,
                                         exchange_salt_per_s=a_f, exchange_graphite_per_s=a_g))
    assert np.array_equal(plume(30.0, ex).decay(om), kap)


def test_pl1_decay_depends_on_u_and_on_each_rate():
    """Distinct inputs give distinct kappa (a swap or a dropped rate shows)."""
    om = np.array([0.01, 0.3, 3.0])
    base = vn.plume_decay(om, salt_speed_cm_s=U, exchange_salt_per_s=0.05,
                          exchange_graphite_per_s=0.2)
    swapped = vn.plume_decay(om, salt_speed_cm_s=U, exchange_salt_per_s=0.2,
                             exchange_graphite_per_s=0.05)
    assert np.all(np.abs(base - own_kappa(om, 0.05, 0.2)) <= 1e-15 * np.abs(base))
    assert np.all(np.abs(swapped - own_kappa(om, 0.2, 0.05)) <= 1e-15 * np.abs(swapped))
    assert np.all(np.abs(base - swapped) > 1e-3 * np.abs(base))
    half = vn.plume_decay(om, salt_speed_cm_s=2 * U, exchange_salt_per_s=0.05,
                          exchange_graphite_per_s=0.2)
    assert np.all(np.abs(half - 0.5 * base) <= 1e-15 * np.abs(base))


@pytest.mark.parametrize('n_cells', CELLS)
@pytest.mark.parametrize('x_s', X_S)
@pytest.mark.parametrize('ex', list(EX))
def test_pl1_factor_against_mpmath(n_cells, x_s, ex):
    p = plume(x_s, ex)
    e = edges(n_cells)
    worst, worst_dc = 0.0, 0.0
    upstream = e[1:] <= x_s
    for w in list(OMEGA_Q) + [OMEGA_DC]:
        got = vn.plume_factor(e, float(w), p)
        assert got.shape == (n_cells,) and got.dtype == complex
        ref = mp_plume(n_cells, x_s, ex, float(w))
        err = float(np.abs(got - ref).max())
        assert np.all(np.abs(got) <= 1.0 + 2.0 ** -50)
        # cells wholly upstream of x_s: exactly 0.0
        assert np.all(got[upstream] == 0.0)
        assert np.all(got[~upstream] != 0.0)
        if w == OMEGA_DC:
            worst_dc = max(worst_dc, err)
        else:
            worst = max(worst, err)
    print(f'PL1 factor n={n_cells} x_s={x_s} {ex}: max abs error {worst:.3e}, '
          f'at omega = 1e-6: {worst_dc:.3e}')
    assert worst <= 1e-13, worst
    assert worst_dc <= 1e-14, worst_dc


def test_pl1_cut_cell_and_upstream_cells():
    """x_s = 30.03 cm cuts a 0.1953125 cm cell at 512 cells: w of the cut
    cell is (l/dx) E1(kappa l) referenced to x_s; the cell ending exactly at
    x_s (x_s on a face) is 0.0."""
    e = edges(512)
    dx = L_CM / 512
    p = plume(30.03, 'EX-S')
    k = int(np.flatnonzero(e[1:] > 30.03)[0])
    assert e[k] < 30.03 < e[k + 1]
    w = 3.0
    got = vn.plume_factor(e, w, p)
    kap = own_kappa(w, *EX['EX-S'])
    ln = e[k + 1] - 30.03
    ref_cut = (ln / dx) * mp_e1(complex(kap * ln))
    assert abs(got[k] - ref_cut) <= 1e-14
    # the next cell: referenced to x_s, not to 0 nor to its own left edge
    ref_next = np.exp(-kap * (e[k + 1] - 30.03)) * mp_e1(complex(kap * dx))
    assert abs(got[k + 1] - ref_next) <= 1e-14
    # a source on a face: the cell ending there is exactly 0.0, the next one full
    x_face = e[160]
    pf = plume(float(x_face), 'EX-M')
    gf = vn.plume_factor(e, w, pf)
    assert np.all(gf[:160] == 0.0)
    assert abs(gf[160] - mp_e1(complex(own_kappa(w, *EX['EX-M']) * dx))) <= 1e-14


@pytest.mark.parametrize('ex', list(EX))
def test_pl1_e1_series_and_plain_form(ex):
    """One cell [0, L] with x_s = 0: w = E1(kappa L) exactly. At |kappa L|
    from 1e-14 to 100 (the series range, its threshold and the plain form)
    the module's value against E1 in mpmath, relative error <= 4e-15 (probe
    at most 2.4e-16; a plain form used down to |z| = 1e-2 errs by ~1e-14)."""
    a_f, a_g = EX[ex]
    p = plume(0.0, ex)
    worst = 0.0
    for target in (1e-14, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.45, 0.49,
                   0.4999, 0.5, 0.5001, 0.51, 0.6, 1.0, 3.0, 10.0, 30.0, 100.0):
        # omega with |kappa(omega) L| ~ target (bisection on the closed form)
        lo, hi = 1e-20, 1e+6
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if abs(own_kappa(mid, a_f, a_g)) * L_CM < target:
                lo = mid
            else:
                hi = mid
        om = math.sqrt(lo * hi)
        got = vn.plume_factor(np.array([0.0, L_CM]), om, p)[0]
        kap = vn.plume_decay(om, salt_speed_cm_s=U, exchange_salt_per_s=a_f,
                             exchange_graphite_per_s=a_g)[0]
        ref = mp_e1(complex(kap * L_CM))
        rel = abs(got - ref) / abs(ref)
        worst = max(worst, rel)
        assert rel <= 4e-15, (target, om, rel)
    print(f'PL1 E1 one cell {ex}: worst relative error {worst:.3e}')


# ===========================================================================
# PL2 reduction to the landed route
# ===========================================================================

def mesh_edges(sys_) -> np.ndarray:
    m = sys_.mesh
    return np.concatenate([[0.0], np.cumsum(m.cell_widths)])


@pytest.mark.parametrize('n_cells', CELLS)
@pytest.mark.parametrize('x_s', X_S)
def test_pl2a_frozen_plume_is_the_windowed_propagating_factor(n_cells, x_s):
    sys_ = system(n_cells)
    assert float(sys_.u) == U
    p = plume(x_s, 'EX-0')
    cov = nf.propagating(sys_, 1.0, u_p=U, window=(x_s, L_CM))
    e = mesh_edges(sys_)
    worst = 0.0
    for w in OMEGA_Q:
        got = vn.plume_factor(e, float(w), p) * np.exp(-1j * w * x_s / U)
        worst = max(worst, float(np.abs(got - cov.factor(float(w))).max()))
    print(f'PL2 (a) n={n_cells} x_s={x_s}: max abs difference {worst:.3e}')
    assert worst <= 1e-12, worst


@pytest.mark.parametrize('n_cells', CELLS)
def test_pl2b_transfer_against_field_csd_term_scale(n_cells):
    sys_ = system(n_cells)
    dets = detectors()
    p = plume(0.0, 'EX-0')
    out = vn.slab_plume_transfers(sys_, dets, BLK_TERMS, p, OMEGA_Q)
    fc = nf.field_csd(sys_, dets, BLK_TERMS, nf.propagating(sys_, 1.0), OMEGA_Q)
    h, h_fc = out['h'], fc['rank1_factor']
    assert h.shape == h_fc.shape == (OMEGA_Q.size, 3)
    e_ts, e_orig = [], []
    for i, w in enumerate(OMEGA_Q):
        k_t = nf.element_kernel(sys_, dets, BLK_TERMS, float(w))
        scale = term_scale(k_t, out['plume_factor'][i])
        diff = float(np.abs(h[i] - h_fc[i]).max())
        e_ts.append(diff / scale)
        # the original measure, e = max|h - h_fc|/max|h_fc| (reported, not judged)
        e_orig.append(diff / float(np.abs(h_fc[i]).max()))
    e_ts, e_orig = np.array(e_ts), np.array(e_orig)
    for i, w in enumerate(OMEGA_Q):
        print(f'PL2 (b) n={n_cells} omega {w:.4g}: judged term-scale error {e_ts[i]:.3e} '
              f'(ruled bound 1e-13); original e = max|h - h_fc|/max|h_fc| {e_orig[i]:.3e}')
    print(f'PL2 (b) n={n_cells}: JUDGED max term-scale error {e_ts.max():.3e} <= 1e-13 (ruled); '
          f'reading, original e max {e_orig.max():.3e} vs original 1e-12: '
          f'{"fails" if e_orig.max() > 1e-12 else "passes"} (superseded, not judged)')
    assert np.all(e_ts <= 1e-13), e_ts


# ===========================================================================
# transfer definition, records of slab_plume_transfers
# ===========================================================================

@pytest.mark.parametrize('ex', ['EX-M', 'EX-S'])
def test_transfer_is_salt_plus_graphite_factor_times_graphite(ex):
    """h = K_salt w + [a_g/(i omega + a_g)] K_graphite w with w the mpmath
    cell averages: error <= 1e-12 of max_d (sum_k |K_salt| + |g| sum_k
    |K_graphite|); the salt-only call omits the graphite term."""
    sys_ = system(512)
    dets = detectors()
    p = plume(X_PLM, ex)
    a_f, a_g = EX[ex]
    both = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, OMEGA_Q,
                                   terms_graphite=graphite_terms(sys_))
    salt = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, OMEGA_Q)
    assert both['graphite'] is True and salt['graphite'] is False
    for i, w in enumerate(OMEGA_Q):
        w_ref = mp_plume(512, X_PLM, ex, float(w))
        ks = nf.element_kernel(sys_, dets, salt_terms(sys_), float(w))
        kg = nf.element_kernel(sys_, dets, graphite_terms(sys_), float(w))
        g = own_graphite(w, a_g)
        ref = ks @ w_ref + g * (kg @ w_ref)
        scale = float((np.abs(ks).sum(axis=1) + abs(g) * np.abs(kg).sum(axis=1)).max())
        assert np.abs(both['h'][i] - ref).max() <= 1e-12 * scale, (w, ex)
        ref_s = ks @ w_ref
        assert np.abs(salt['h'][i] - ref_s).max() <= 1e-12 * float(np.abs(ks).sum(axis=1).max())
        # the graphite term is visible: far above the tolerance
        assert np.abs(both['h'][i] - salt['h'][i]).max() > 1e-6 * scale


def test_transfer_two_group_slab():
    """SYS-2 (D = (1.45, 0.85), two groups): the same definition with the
    production terms on the fissile group, 512 cells, four omegas."""
    sys_ = system(512, 2)
    dets = detectors(2)
    p = plume(30.03, 'EX-S')
    a_f, a_g = EX['EX-S']
    out = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, OMEGA_FOUR,
                                  terms_graphite=graphite_terms(sys_))
    for i, w in enumerate(OMEGA_FOUR):
        w_ref = mp_plume(512, 30.03, 'EX-S', float(w))
        ks = nf.element_kernel(sys_, dets, salt_terms(sys_), float(w))
        kg = nf.element_kernel(sys_, dets, graphite_terms(sys_), float(w))
        g = own_graphite(w, a_g)
        ref = ks @ w_ref + g * (kg @ w_ref)
        scale = float((np.abs(ks).sum(axis=1) + abs(g) * np.abs(kg).sum(axis=1)).max())
        assert np.abs(out['h'][i] - ref).max() <= 1e-12 * scale


def test_transfer_record_fields():
    sys_ = system(512)
    dets = detectors()
    p = plm()
    om = np.array([0.05, 1.0, 2000.0])
    out = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, om,
                                  terms_graphite=graphite_terms(sys_))
    a_f, a_g = EX['EX-M']
    assert out['h'].shape == (3, 3) and out['h'].dtype == complex
    assert np.array_equal(out['omega_rad_s'], om)
    assert np.array_equal(out['f_hz'], om / TWO_PI)
    assert np.all(np.abs(out['kappa'] - own_kappa(om, a_f, a_g)) <= 1e-15 * np.abs(out['kappa']))
    assert np.all(np.abs(out['graphite_factor'] - own_graphite(om, a_g))
                  <= 1e-15 * np.abs(own_graphite(om, a_g)))
    assert out['plume_factor'].shape == (3, 512)
    for i, w in enumerate(om[:2]):        # at 2000 rad/s the phase kappa x reaches 1e+4
        assert np.abs(out['plume_factor'][i] - mp_plume(512, X_PLM, 'EX-M', float(w))).max() <= 1e-13
    erc = np.asarray(out['exact_route_checked'])
    assert erc.dtype == bool and erc.shape == (3,) and not erc.any()
    assert 'EXACT_ROUTE_NOT_CHECKED' in out['exact_route_note']
    assert out['thermal_note'] == (
        'analytic transport: no upwind damping; compare `feedback.thermal_omega_res`; '
        'for fission terms (the delayed-neutron source riding the plume) the bound is '
        '`noise_sim.advected_omega_res` (`noise_field.field_csd` flags '
        '`propagating_unverified` above it)')
    assert out['thermal_note'] == vn.PLUME_THERMAL_NOTE
    assert np.array_equal(out['below_verified_band'], [True, False, False])
    assert np.array_equal(out['above_verified_band'], [False, False, True])
    assert tuple(out['verified_band_rad_s']) == (0.1, 1.0e+3)
    assert out['plume']['name'] == 'PLM'
    assert len(out['detectors']) == 3 and len(out['terms_salt']) == 1
    assert len(out['terms_graphite']) == 1
    salt_only = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, om)
    assert salt_only['terms_graphite'] is None
    assert not np.asarray(salt_only['exact_route_checked']).any()


def test_frozen_plume_graphite_terms_vanish():
    """EX-0 (a_g = 0): the graphite factor is exactly 0, so graphite terms add
    nothing."""
    sys_ = system(512)
    dets = detectors()
    p = plume(X_PLM, 'EX-0')
    a = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, OMEGA_FOUR)
    b = vn.slab_plume_transfers(sys_, dets, salt_terms(sys_), p, OMEGA_FOUR,
                                terms_graphite=graphite_terms(sys_))
    assert np.all(b['graphite_factor'] == 0.0)
    assert np.array_equal(a['h'], b['h'])


# ===========================================================================
# PL3, PL4 against msrnoise.feedback at zero power
# ===========================================================================

@functools.lru_cache(maxsize=None)
def fb_zero_power(n_cells: int, ex: str) -> dict:
    sys_ = system(n_cells)
    thermal = fb.ThermalModel(power_W=0.0, salt_heat_capacity_J_per_K=M_F,
                              graphite_heat_capacity_J_per_K=M_G,
                              conductance_W_per_K=HA[ex], salt_power_fraction=0.934,
                              loop_return_fraction_T=0.0, nodes='cells')
    model = fb.FeedbackModel(thermal, fb.ProductionChannels(ALPHA_S, ALPHA_G))
    out = fb.kernel(sys_, model, [fb.inlet_temperature_mode('Tin')], detectors(), OMEGA_Q)
    p = plume(0.0, ex)
    tr = vn.slab_plume_transfers(sys_, detectors(), salt_terms(sys_), p, OMEGA_Q,
                                 terms_graphite=graphite_terms(sys_))
    return dict(K=out['K'][:, :, 0], dT_s=out['dT_salt'][:, 0, :], dT_g=out['dT_graphite'][:, 0, :],
                h=tr['h'], w=tr['plume_factor'],
                omega_T=out['thermal_omega_res']['omega_T_rad_s'])


def pl3_errors(n_cells: int, ex: str, omegas) -> tuple[np.ndarray, np.ndarray]:
    d = fb_zero_power(n_cells, ex)
    idx = [int(np.flatnonzero(OMEGA_Q == w)[0]) for w in omegas]
    e_t = np.array([np.abs(d['dT_s'][i] - d['w'][i]).max() / np.abs(d['w'][i]).max() for i in idx])
    e_k = np.array([(np.abs(d['h'][i] - d['K'][i]) / np.abs(d['K'][i])).max() for i in idx])
    return e_t, e_k


@pytest.mark.parametrize('ex', ['EX-M', 'EX-S'])
def test_pl3_against_feedback_zero_power(ex):
    assert OMEGA_LOW.size == 7
    d = fb_zero_power(1024, ex)
    print(f'PL3 {ex}: omega_T at 1024 cells = {d["omega_T"]:.4f} rad/s')
    assert d['omega_T'] > OMEGA_LOW.max()
    et_hi, ek_hi = pl3_errors(1024, ex, OMEGA_LOW)
    et_lo, ek_lo = pl3_errors(256, ex, OMEGA_LOW)
    print(f'PL3 {ex}: e_T(1024) max {et_hi.max():.3e}, e_K(1024) max {ek_hi.max():.3e}; '
          f'ratio e_T(1024)/e_T(256) max {np.max(et_hi / et_lo):.3f}, '
          f'e_K ratio max {np.max(ek_hi / ek_lo):.3f}')
    assert np.all(et_hi <= fb.THERMAL_EPS) and fb.THERMAL_EPS == 2e-2, et_hi
    assert np.all(et_hi < et_lo), (et_hi, et_lo)
    assert np.all(ek_hi <= 2e-2), ek_hi
    assert np.all(ek_hi < ek_lo), (ek_hi, ek_lo)


@pytest.mark.parametrize('n_cells', [256, 1024])
@pytest.mark.parametrize('ex', ['EX-M', 'EX-S'])
def test_pl4_graphite_follower(n_cells, ex):
    a_f, a_g = EX[ex]
    d = fb_zero_power(n_cells, ex)
    g_ref = own_graphite(OMEGA_Q, a_g)
    worst = 0.0
    for i in range(OMEGA_Q.size):
        ts, tg = d['dT_s'][i], d['dT_g'][i]
        sel = np.abs(ts) > 1e-6 * np.abs(ts).max()
        assert sel.sum() > 0
        rel = np.abs(tg[sel] / ts[sel] - g_ref[i]) / abs(g_ref[i])
        worst = max(worst, float(rel.max()))
    print(f'PL4 n={n_cells} {ex}: max |dT_g/dT_s - a_g/(i omega + a_g)| rel {worst:.3e}')
    assert worst <= 1e-12, worst
    # the module's graphite factor against the test's formula
    p = plume(0.0, ex)
    gm = p.graphite_factor(OMEGA_Q)
    assert np.all(np.abs(gm - g_ref) <= 1e-15 * np.abs(g_ref))
    tr = vn.slab_plume_transfers(system(256), detectors(), salt_terms(system(256)), p, OMEGA_Q)
    assert np.all(np.abs(tr['graphite_factor'] - g_ref) <= 1e-15 * np.abs(g_ref))


def test_pl4_graphite_factor_is_not_af_based():
    """With a_f != a_g (EX-M: a_f/a_g = M_g/M_f = 3.58) a factor built on a_f
    or on i omega differs from a_g/(i omega + a_g) by O(1)."""
    a_f, a_g = EX['EX-M']
    p = plume(0.0, 'EX-M')
    om = np.array([1e-3, 1e-2, 0.1])
    g = p.graphite_factor(om)
    assert np.all(np.abs(g - a_f / (1j * om + a_g)) > 0.5 * np.abs(g))
    assert np.all(np.abs(g - 1j * om / (1j * om + a_g)) > 0.1 * np.abs(g))


# ===========================================================================
# PL5 CSD and records
# ===========================================================================

def band_grid(fs=FS, n=N):
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    return bins, f[bins], TWO_PI * f[bins]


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


def _same(a, b, where='') -> None:
    """Exact equality, arrays bitwise, recursively through dicts, lists, tuples."""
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


@functools.lru_cache(maxsize=None)
def _sys1_transfers(n_cells: int, omega_key: tuple):
    sys_ = system(n_cells)
    om = np.array(omega_key)
    hb = vn.slab_localized_transfers(sys_, detectors(), BLK_TERMS, blk(), om)['h']
    hp = vn.slab_plume_transfers(sys_, detectors(), salt_terms(sys_), plm(), om,
                                 terms_graphite=graphite_terms(sys_))['h']
    return np.stack([hb, hp])


def test_pl5_csd_with_plume_equals_p2a_route():
    h = _sys1_transfers(512, tuple(OMEGA_Q))
    res = vn.localized_csd(h, [blk(), plm()], OMEGA_Q)
    ref = vn.localized_csd(h, [blk(), plm_standin()], OMEGA_Q)
    for key in ('S_y', 'S_e', 'factors', 'S_q', 'h', 'apsd', 'coherence', 'phase', 'f_hz',
                'omega_rad_s'):
        _same(res[key], ref[key], key)
    assert res['sources'] == ('BLK', 'PLM')
    # S_q of the plume is the Lorentzian written here (not a column of ones)
    s_q = res['S_q']
    own = np.stack([lorentz(1.0e-6, 1.0, OMEGA_Q), lorentz(1.0, 5.0, OMEGA_Q)], axis=1)
    assert np.max(np.abs(s_q - own) / own) <= 1e-15
    assert np.max(np.abs(plm().psd_column(OMEGA_Q) - own[:, 1]) / own[:, 1]) <= 1e-15
    # L5 (a), (b) on the plume: S_y against mpmath, exactly Hermitian
    e = np.array([_e(a, b) for a, b in zip(res['S_y'], mp_sum(h, s_q))])
    print(f'PL5 S_y vs mpmath: max e {e.max():.3e}')
    assert np.all(e <= 1e-14), e
    s_y = res['S_y']
    assert np.array_equal(s_y, s_y.conj().transpose(0, 2, 1))
    # a plume alone works too
    one = vn.localized_csd(h[1:], plm(), OMEGA_Q)
    assert one['sources'] == ('PLM',)


def test_pl5_records_with_plume_equal_p2a_route():
    bins, f_b, om_b = band_grid(FS, N_SMALL)
    h = _sys1_transfers(512, tuple(om_b))
    s_q = np.stack([lorentz(1.0e-6, 1.0, om_b), lorentz(1.0, 5.0, om_b)], axis=1)
    s_e = noise_from(h, s_q)
    seed = np.random.SeedSequence(ENTROPY_PL5).spawn(R)[0]
    res = vn.localized_records(h, [blk(), plm()], FS, N_SMALL, BAND_HZ, seed, noise_csd_band=s_e)
    seed = np.random.SeedSequence(ENTROPY_PL5).spawn(R)[0]
    ref = vn.localized_records(h, [blk(), plm_standin()], FS, N_SMALL, BAND_HZ, seed,
                               noise_csd_band=s_e)
    assert res['factor'] == 'cholesky'
    for key in ('x', 'X', 'S_aug', 'S_q', 'h', 'S_e_band', 'channels', 'units',
                'source_channels', 'detector_channels'):
        _same(res[key], ref[key], key)
    assert res['channels'] == ('q:BLK', 'q:PLM', 0, 1, 2)
    assert res['units'][:2] == ('relative', 'K')
    assert np.max(np.abs(res['S_q'] - s_q) / s_q) <= 1e-15


def la_plume_h(omega: np.ndarray) -> np.ndarray:
    """L-A with the plume (Q = 2, F, D = 3): BLK then PLM,
    h_PLM,d = -4.356e-3 exp(-kappa_M (z_d - 30)_+) 1[z_d >= 30]/(1 + i omega tau)."""
    z = np.asarray(Z_DETECTORS)
    low = 1.0 / (1.0 + 1j * omega * TAU_DET)
    h_blk = np.exp(-np.abs(z - 30.0) / 10.0)[None, :] * low[:, None]
    kap = own_kappa(omega, *EX['EX-M'])
    dz = np.clip(z - 30.0, 0.0, None)
    h_plm = (HS_GAIN * np.exp(-kap[:, None] * dz[None, :]) * (z >= 30.0)[None, :]
             * low[:, None])
    return np.stack([h_blk, h_plm])


def la_inputs(n=N):
    bins, f_b, om_b = band_grid(FS, n)
    h = la_plume_h(om_b)
    s_q = np.stack([lorentz(1.0e-6, 1.0, om_b), lorentz(1.0, 5.0, om_b)], axis=1)
    return bins, om_b, h, s_q, noise_from(h, s_q)


def test_pl5_l6abc_records_on_la_plume():
    bins, om_b, h, s_q, s_e = la_inputs()
    assert bins.size == 4873
    seed = np.random.SeedSequence(ENTROPY_PL5).spawn(R)[0]
    res = vn.localized_records(h, [blk(), plm()], FS, N, BAND_HZ, seed, noise_csd_band=s_e)
    # (a) bitwise the test's own synthesize_csd call on the module's S_aug
    seed = np.random.SeedSequence(ENTROPY_PL5).spawn(R)[0]
    ref = sy.synthesize_csd(res['S_aug'], FS, N, BAND_HZ, seed, factor='cholesky')
    for key, val in ref.items():
        assert key in res, key
        _same(res[key], val, key)
    # (b) S_aug written here
    own = own_s_aug(h, s_q, s_e)
    e = np.array([_e(a, b) for a, b in zip(res['S_aug'], own)])
    assert np.all(e <= 1e-14), e.max()
    s_aug = res['S_aug']
    assert s_aug.shape == (4873, 5, 5)
    assert np.array_equal(s_aug, s_aug.conj().transpose(0, 2, 1))
    # detector at z = 15 cm (upstream of the plume) carries no plume: S_aug[PLM, det 0] = 0
    assert np.all(s_aug[:, 1, 2] == 0.0)
    # (c) channel order, units and rfft
    assert res['channels'] == ('q:BLK', 'q:PLM', 0, 1, 2)
    assert res['source_channels'] == (0, 1) and res['detector_channels'] == (2, 3, 4)
    assert res['units'][:2] == ('relative', 'K') and len(res['units']) == 5
    x, X = res['x'], res['X']
    assert x.shape == (5, N)
    assert _e(np.fft.rfft(x, axis=1), X) <= 1e-13


# ===========================================================================
# PL5 statistical family (full)
# ===========================================================================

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


@full_only
def test_pl5_welch_family_la_plume():
    bins, om_b, h, s_q, s_e = la_inputs()
    s_aug = own_s_aug(h, s_q, s_e)
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = np.arange(1, M // 2)
    ks = ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]
    assert ks[0] == 2 and ks[-1] == 305
    ew = sy.expected_welch(s_aug, FS, N, M, BAND_HZ)['E'][ks]
    shat = []
    t0 = time.perf_counter()
    for ss in np.random.SeedSequence(ENTROPY_PL5).spawn(R):
        x = vn.localized_records(h, [blk(), plm()], FS, N, BAND_HZ, ss, noise_csd_band=s_e)['x']
        shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    wall = time.perf_counter() - t0
    v = welch_t(np.stack(shat), ew, ks)
    print(f'PL5 family (Y4 Welch, L-A with the plume): max|t| = {v["max_abs_t"]:.4f}, '
          f't_crit = {v["tcrit"]:.4f}, m = {v["m"]} of {v["n_tests"]}, excluded '
          f'{len(v["excluded"])}: {v["excluded"][:10]}; {R} records in {wall:.1f} s')
    assert v['n_tests'] == 7600
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'])


# ===========================================================================
# PL6 (reported, full)
# ===========================================================================

_RT1_CHILD = r'''
import json, sys, time
import numpy as np
sys.path.insert(0, {tests!r})
import test_void_noise_p2b as t
from msrnoise import feedback as fb, noise_sim as ns, time_domain as td
power, amp, linear = {power!r}, {amp!r}, {linear!r}
sys_ = t.system(256)
mode = ns.Mode('BLK', (ns.Term('absorption', ns.window(29.0, 31.0), 0, 'relative', 1.0),))
kw = {{}}
if power:
    thermal = fb.ThermalModel(power_W=8.0e+6, salt_heat_capacity_J_per_K=1.8e+6,
                              graphite_heat_capacity_J_per_K=6.444e+6, conductance_W_per_K=3.6e+4,
                              salt_power_fraction=0.934, loop_return_fraction_T=0.0, nodes='cells')
    kw['feedback'] = fb.FeedbackModel(thermal, fb.ProductionChannels(-8.712e-5, -6.66e-5))
tds = td.from_noise_system(sys_)
t0 = time.perf_counter()
g = td.gain(tds, mode, t.detectors(), 1.0, amp, linear=linear, **kw)
print(json.dumps(dict(K=[[float(np.real(k)), float(np.imag(k))] for k in np.ravel(g['K'])],
                      settle=float(np.max(np.abs(g['settle_indicator']))),
                      wall=time.perf_counter() - t0)))
'''


def _rt1_run(power: bool, amp: float, linear: bool, cap_s: float = 900.0) -> dict:
    code = _RT1_CHILD.format(tests=str(ROOT / 'tests'), power=power, amp=amp, linear=linear)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env,
                           cwd=str(ROOT), timeout=cap_s)
    except subprocess.TimeoutExpired:
        return dict(finished=False, wall=time.perf_counter() - t0)
    if p.returncode != 0:
        return dict(finished=False, wall=time.perf_counter() - t0, error=p.stderr[-800:])
    import json
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out['K'] = np.array([complex(a, b) for a, b in out['K']])
    out['finished'] = True
    return out


@full_only
def test_pl6_rt1_time_domain_reading():
    """R-T1: time_domain.gain of the BLK mode on SYS-1 at 256 cells, omega =
    1 rad/s, linear against bilinear; zero power at 1e-4, 1e-3, 1e-2 and
    at power (8.0e+6 W) at 1e-3, 1e-2, 1e-1; each run capped at 15 min."""
    for power, amps in ((False, (1e-4, 1e-3, 1e-2)), (True, (1e-3, 1e-2, 1e-1))):
        tag = 'at power 8.0e+6 W' if power else 'zero power'
        lin = _rt1_run(power, 1e-3, True)
        if not lin['finished']:
            print(f'PL6 R-T1 {tag} linear: not finished, wall {lin["wall"]:.1f} s '
                  f'{lin.get("error", "")}')
            continue
        print(f'PL6 R-T1 {tag} linear: wall {lin["wall"]:.1f} s')
        for a in amps:
            nl = _rt1_run(power, a, False)
            if not nl['finished']:
                print(f'PL6 R-T1 {tag} amplitude {a:g}: not finished, wall {nl["wall"]:.1f} s '
                      f'{nl.get("error", "")}')
                continue
            dev = float(np.max(np.abs(nl['K'] / lin['K'] - 1.0)))
            print(f'PL6 R-T1 {tag} amplitude {a:g}: max |K_nl/K_l - 1| = {dev:.3e}, settle '
                  f'indicator {nl["settle"]:.3e}, wall {nl["wall"]:.1f} s')


@full_only
@pytest.mark.parametrize('ex', ['EX-M', 'EX-S'])
def test_pl6_ru_errors_above_omega_t(ex):
    """R-U: PL3's errors at the seven omegas above 1 rad/s (reported)."""
    et_hi, ek_hi = pl3_errors(1024, ex, OMEGA_HIGH)
    et_lo, ek_lo = pl3_errors(256, ex, OMEGA_HIGH)
    for i, w in enumerate(OMEGA_HIGH):
        print(f'PL6 R-U {ex} omega {w:.4g}: e_T 1024 {et_hi[i]:.3e} (256 {et_lo[i]:.3e}), '
              f'e_K 1024 {ek_hi[i]:.3e} (256 {ek_lo[i]:.3e})')


# ===========================================================================
# PL7 refusals and imports
# ===========================================================================

def _ps(**kw):
    args = dict(psd=1.0, x_s_cm=30.0, salt_speed_cm_s=U, core_length_cm=L_CM,
                exchange_salt_per_s=0.02, exchange_graphite_per_s=0.005)
    args.update(kw)
    return vn.plume_source('P', **args)


@pytest.mark.parametrize('kw,match', [
    (dict(x_s_cm=-0.1), 'x_s_cm'),
    (dict(x_s_cm=-1e-300), 'x_s_cm'),
    (dict(x_s_cm=L_CM), 'x_s_cm'),
    (dict(x_s_cm=150.0), 'x_s_cm'),
    (dict(x_s_cm=math.nan), 'x_s_cm'),
    (dict(x_s_cm=math.inf), 'x_s_cm'),
    (dict(salt_speed_cm_s=0.0), 'salt_speed_cm_s'),
    (dict(salt_speed_cm_s=-20.0), 'salt_speed_cm_s'),
    (dict(salt_speed_cm_s=math.nan), 'salt_speed_cm_s'),
    (dict(salt_speed_cm_s=math.inf), 'salt_speed_cm_s'),
    (dict(exchange_salt_per_s=-0.02), 'exchange_salt_per_s'),
    (dict(exchange_graphite_per_s=-0.005), 'exchange_graphite_per_s'),
    (dict(exchange_salt_per_s=-0.02, exchange_graphite_per_s=0.0), 'exchange_salt_per_s'),
    (dict(exchange_salt_per_s=math.nan), 'exchange_salt_per_s'),
    (dict(exchange_salt_per_s=0.02, exchange_graphite_per_s=0.0), 'exchange_graphite_per_s'),
    (dict(core_length_cm=0.0), 'core_length_cm'),
    (dict(core_length_cm=-100.0), 'core_length_cm'),
    (dict(psd=-1.0), 'psd'),
    (dict(psd=math.nan), 'psd'),
    (dict(psd='lorentzian'), 'unknown law'),
])
def test_pl7_plume_source_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        _ps(**kw)


def test_pl7_plume_source_accepts_the_boundaries():
    assert _ps(x_s_cm=0.0).x_s_cm == 0.0
    last = float(np.nextafter(L_CM, 0.0))
    assert _ps(x_s_cm=last).x_s_cm == last
    p = _ps(exchange_salt_per_s=0.0, exchange_graphite_per_s=0.0)
    assert (p.exchange_salt_per_s, p.exchange_graphite_per_s) == (0.0, 0.0)
    q = _ps(exchange_salt_per_s=0.0, exchange_graphite_per_s=0.3)   # a_g alone is allowed
    assert q.exchange_graphite_per_s == 0.3
    with pytest.raises(ValueError, match='name'):
        vn.plume_source('', psd=1.0, x_s_cm=0.0, salt_speed_cm_s=U, core_length_cm=L_CM)
    # direct construction runs the same validation
    with pytest.raises(ValueError, match='x_s_cm'):
        vn.PlumeSource('P', 1.0, -1.0, U, L_CM)
    # frozen
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.x_s_cm = 1.0


@pytest.mark.parametrize('kw,match', [
    (dict(salt_speed_cm_s=0.0), 'salt_speed_cm_s'),
    (dict(salt_speed_cm_s=-1.0), 'salt_speed_cm_s'),
    (dict(exchange_salt_per_s=-1e-3), 'exchange_salt_per_s'),
    (dict(exchange_graphite_per_s=-1e-3), 'exchange_graphite_per_s'),
    (dict(exchange_salt_per_s=1e-3, exchange_graphite_per_s=0.0), 'exchange_graphite_per_s'),
])
def test_pl7_plume_decay_refusals(kw, match):
    args = dict(salt_speed_cm_s=U, exchange_salt_per_s=0.02, exchange_graphite_per_s=0.005)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        vn.plume_decay(np.array([1.0]), **args)


@pytest.mark.parametrize('omega', [0.0, -1.0, math.nan, math.inf])
def test_pl7_omega_refusals(omega):
    with pytest.raises(ValueError):
        vn.plume_decay(omega, salt_speed_cm_s=U, exchange_salt_per_s=0.0,
                       exchange_graphite_per_s=0.0)
    with pytest.raises(ValueError):
        vn.plume_factor(edges(8), omega, _ps())


def test_pl7_plume_factor_shape_refusals():
    p = _ps()
    e = edges(64)
    vn.plume_factor(e, 1.0, p)
    tiny = e.copy()
    tiny[-1] = L_CM * (1.0 + 5e-13)                   # within 1e-12 relative: accepted
    vn.plume_factor(tiny, 1.0, p)
    bad = [
        (np.linspace(0.0, 99.0, 65), 'span'),             # short of L
        (np.linspace(1.0, 100.0, 65), 'span'),            # does not start at 0
        (np.linspace(0.0, 101.0, 65), 'span'),
        (e[::-1], 'increasing'),
        (np.array([0.0, 50.0, 50.0, 100.0]), 'increasing'),
        (np.array([0.0, np.nan, 100.0]), 'finite'),
        (np.array([100.0]), 'edges'),
        (e.reshape(5, 13), 'edges'),
        (e.astype(complex), 'edges'),
    ]
    for arr, match in bad:
        with pytest.raises(ValueError, match=match):
            vn.plume_factor(arr, 1.0, p)
    off = e.copy()
    off[-1] = L_CM * (1.0 + 2e-12)
    with pytest.raises(ValueError, match='span'):
        vn.plume_factor(off, 1.0, p)
    with pytest.raises(ValueError, match='PlumeSource'):
        vn.plume_factor(e, 1.0, blk())
    with pytest.raises(ValueError):
        vn.plume_factor(e, np.array([1.0, 2.0]), p)


def test_pl7_slab_refusals():
    sys_ = system(512)
    dets = detectors()
    st = salt_terms(sys_)
    om = np.array([1.0])
    # speed mismatch beyond 1e-12 relative; within it accepted
    with pytest.raises(ValueError, match='speed'):
        vn.slab_plume_transfers(sys_, dets, st, plume(30.0, 'EX-M', u=U * (1.0 + 1e-10)), om)
    with pytest.raises(ValueError, match='speed'):
        vn.slab_plume_transfers(sys_, dets, st, plume(30.0, 'EX-M', u=10.0), om)
    vn.slab_plume_transfers(sys_, dets, st, plume(30.0, 'EX-M', u=U * (1.0 + 2e-16)), om)
    # length mismatch
    with pytest.raises(ValueError, match='length'):
        vn.slab_plume_transfers(sys_, dets, st, plume(30.0, 'EX-M', length=50.0), om)
    with pytest.raises(ValueError, match='length'):
        vn.slab_plume_transfers(sys_, dets, st,
                                plume(30.0, 'EX-M', length=L_CM * (1.0 + 1e-10)), om)
    # graphite terms in another unit than the salt terms
    g_cm = (ns.Term('fission', ns.uniform(), (1.0,), '1/cm', -1.0e-7),)
    with pytest.raises(ValueError, match='unit'):
        vn.slab_plume_transfers(sys_, dets, st, plm(), om, terms_graphite=g_cm)
    # the unit sets must be equal, not nested: graphite a proper subset of the
    # salt units, and a proper superset, are both refused by slab_plume_transfers
    # itself, naming terms_graphite (noise_field.element_kernel would refuse the
    # two-unit set later with its own message; mutant V2 of the r1 review)
    st2 = tuple(st) + g_cm
    assert {t.unit for t in st} == {'relative'} and {t.unit for t in st2} == {'relative', '1/cm'}
    with pytest.raises(ValueError, match='terms_graphite units'):
        vn.slab_plume_transfers(sys_, dets, st2, plm(), om, terms_graphite=st)
    with pytest.raises(ValueError, match='terms_graphite units'):
        vn.slab_plume_transfers(sys_, dets, st, plm(), om, terms_graphite=st2)
    with pytest.raises(ValueError, match='terms_salt'):
        vn.slab_plume_transfers(sys_, dets, (), plm(), om)
    with pytest.raises(ValueError, match='terms_graphite'):
        vn.slab_plume_transfers(sys_, dets, st, plm(), om, terms_graphite=())
    with pytest.raises(ValueError, match='PlumeSource'):
        vn.slab_plume_transfers(sys_, dets, st, blk(), om)
    # a stagnant system
    medium = {'D': 1.0, 'v': 2.2e+5, 'sigma_a': 1.0e-2, 'nu_sigma_f': 1.0e-2, 'u': 0.0}
    stag = ns.stagnant_system(slab_1d(L_CM, 128), medium, [{'beta': 0.0064, 'lambda': 0.0784}],
                              verified_band_rad_s=(0.1, 1.0e+3))
    with pytest.raises(ValueError, match='flowing'):
        vn.slab_plume_transfers(stag, dets, BLK_TERMS, plm(), om)


def test_pl7_a_slower_plume_on_a_slower_system():
    """The plume's own speed is used: a 10 cm/s system and plume give the
    10 cm/s pattern (not the C8 20 cm/s)."""
    media = nf.C8_MEDIA['msr_1g_flowing']
    med = dict(media['medium'], u=10.0)
    sys10 = ns.flowing_system(slab_1d(L_CM, 128), med, list(media['precursors']),
                              nf.C8_LOOP_TIME_S, nf.C8_RETURN_FRACTION,
                              verified_band_rad_s=(0.1, 1.0e+3),
                              left='zero_flux', right='zero_flux', name='u10')
    p = plume(30.0, 'EX-M', u=10.0)
    out = vn.slab_plume_transfers(sys10, detectors(), salt_terms(sys10), p, np.array([3.0]))
    assert np.abs(out['kappa'][0] - own_kappa(3.0, *EX['EX-M'], u=10.0)) <= 1e-15 * abs(
        out['kappa'][0])


def test_pl7_csd_and_records_refusals_with_plume():
    om = np.array([0.5, 1.0])
    h = la_plume_h(om)
    with pytest.raises(ValueError, match='unique'):
        vn.localized_csd(h, [plm(), plm()], om)
    with pytest.raises(ValueError, match='unique'):
        vn.localized_csd(h, [plume(name='BLK'), blk()], om)   # a name across both kinds
    with pytest.raises(ValueError, match='h must have shape'):
        vn.localized_csd(h[:1], [blk(), plm()], om)
    with pytest.raises(ValueError, match='sources'):
        vn.localized_csd(h, [blk(), 'PLM'], om)


def test_pl7_fresh_import_loads_no_solver():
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
    for name in ('PlumeSource', 'plume_source', 'plume_decay', 'plume_factor',
                 'slab_plume_transfers', 'PLUME_SERIES_RADIUS', 'PLUME_THERMAL_NOTE'):
        assert name in vn.__all__, name
    assert 0.0 < vn.PLUME_SERIES_RADIUS <= 1.0
    c = vn.conventions()
    for key in ('plume', 'plume_factor', 'plume_transfer', 'localized_csd', 'localized_records'):
        assert key in c, key
    assert 'EXACT_ROUTE_NOT_CHECKED' in c['plume_transfer']
    assert vn.PLUME_THERMAL_NOTE in c['plume_transfer']


def test_api_plume_describe_grounding():
    p = plm()
    assert p.kind == 'plume' and p.amplitude_unit == 'K'
    d = p.describe()
    assert d['name'] == 'PLM'
    assert d['transport_law']['status'] == 'grounded'
    assert 'feedback' in d['transport_law']['grounding']
    for key in ('strength', 'spectrum', 'position', 'salt_speed_cm_s', 'core_length_cm',
                'exchange_salt_per_s', 'exchange_graphite_per_s'):
        assert d[key]['status'] == 'labeled assumption', key
    assert d['position']['x_s_cm'] == 30.0
    assert d['salt_speed_cm_s']['value'] == U and d['core_length_cm']['value'] == L_CM
    assert d['exchange_salt_per_s']['value'] == EX['EX-M'][0]
    assert d['exchange_graphite_per_s']['value'] == EX['EX-M'][1]
    assert d['spectrum']['psd']['law'] == 'lorentzian'
    assert d['amplitude_unit']['value'] == 'K'
    assert set(d['literature']) >= {'handbook', 'ssl', 'suzuki', 'note'}
