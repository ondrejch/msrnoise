"""Checks B1-B13 of card TASK-20261025-07 P1s (the labeled synthetic bubble
stream of msrnoise.void_noise): the original P1 text (card lines 246-498)
with addendum J, section F of 2026-11-11 and section B of 2026-11-19.

References, derived here and not read from the code under test or from the
implementer's or the planner's scripts:

* B1: the slip laws (rho_l - rho_g) g d^2/(18 mu) and /(12 mu), Re = rho_l
  u_slip d/mu, u_c = u +- u_slip, written out here.
* B2: the sphere form factor at 50 digits (mpmath, stored by
  tests/fixtures/make_void_noise_p1s_references.py in
  tests/fixtures/void_noise_p1s_references.json); elsewhere F(z) = 3
  j_1(z)/z by scipy.special.spherical_jn.
* B3, B3': the truncated double sum sum_{j,l=0}^{J} q^max(j,l) phi^(j-l)
  (conj(phi) for l > j; J the first with q^J <= 1e-18), regrouped by d = j -
  l (sum_l q^(l+d) phi^d over l <= J - d) and evaluated in mpmath at 30
  digits with phi from the exact doubles (plug: exp(-i omega T); gamma:
  exp(-i omega L/u_c) (1 + i omega tau/n)^(-n), no log form).
* Class weights, the expected CSD and the population values: the model of
  M1-M5 written out here (G as Re[(1 + q phi)/(1 - q phi)]/(1 - q), a
  different algebraic form from the module's).
* B4: noise_field.field_csd with propagating(system, 2 nu a^2) and
  synthesis.poisson_void_train as they stand.
* B6: the product route K_T Sigma_p K_T^H (Hermitian part), Sigma_p =
  sum_c s_c w_c w_c^H from PropagatingCovariance.factor and K_T from
  element_kernel.
* B7, B7': the test's own regeneration from the seed record: the draw order
  of the card, pass times formed as M6 fixes them (plug t_n + p T_c; gamma
  (t_n + p L/u_c) + the sequential sum of the bubble's own loop transits,
  the module's stated order), every pass superposed by cos/sin sums.
* B8-B11, POP-D: the Y3/Y4 statistical readings of the P3 precedent, with
  the two-stage reading of card lines 430-444 coded in _two_stage.

Default suite: B1-B4, B3', B5's constructed case at {0.1, 1, 10, 30} rad/s,
B6 (a) at those four omegas on 512 cells, B7, B7' (records 0-3 of POP-D),
B8-B10 on B-A, B12, and the test author's own checks (population values,
class weights, expected CSD, exact Hermitian symmetry, refusals).
MSRNOISE_VOID_P1S_FULL=1 adds B5 on B-S, B6 at all 14 omegas on 1024 cells
and B6 (b), B11, POP-D (B8-B10 and B7' on all 64 records) and B13
(i)-(vii) (reported).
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
import scipy.special
import scipy.stats

from msrnoise import noise_field as nf, noise_sim as ns, spectra, synthesis as sy
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d

FULL = os.environ.get('MSRNOISE_VOID_P1S_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P1S_FULL=1')

ROOT = Path(__file__).resolve().parents[1]
REF_JSON = ROOT / 'tests' / 'fixtures' / 'void_noise_p1s_references.json'

# POP-A (card, labeled assumptions)
L_CORE = 100.0
U_SALT = 20.0
AREA = 0.1
RATE = 2.0
Q_A = 0.75            # survival probability (eta = 0.25 of the original text)
LOOP = 8.0
D_CLASSES = (0.05, 0.08)
P_CLASSES = (0.6, 0.4)
SLIP_TABLE = (0.0, 20.0)
POP_D_STAGES = 4

# B-A grid and transfers
FS = 16.0
N = 2 ** 14
M = 2 ** 10
BAND_HZ = (0.1 / (2.0 * np.pi), 30.0 / (2.0 * np.pi))
Z_DET = (15.0, 45.0, 75.0)
TAU_DET = 0.5
R = 64
T_REC = N / FS

ENTROPY_BA = (2026102507, 2026102607)
ENTROPY_BS = (2026102508, 2026102608)
ENTROPY_POPD = (2026111107, 2026111108)

FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12
SD_WINDOW = (0.9, 1.15)

OMEGA_FOUR = (0.1, 1.0, 10.0, 30.0)
OMEGA_14 = tuple(nf.OMEGA_Q_RAD_S)

# B1 fluid
RHO_L, RHO_G, MU = 2.0, 0.0, 0.08
G_CM_S2 = 980.665


# ===========================================================================
# helpers
# ===========================================================================

def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    return float(np.abs(x - ref).max() / np.abs(ref).max())


def t_crit(R_: int, m: int) -> float:
    p = -np.expm1(np.log1p(-FAMILY_ALPHA) / m)
    return float(scipy.stats.t.ppf(1.0 - p / 2.0, R_ - 1))


def band():
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    return f, bins, 2.0 * np.pi * f[bins]


def classes(slips=SLIP_TABLE, diam=D_CLASSES, frac=P_CLASSES):
    return [vn.SyntheticBubbleClass(d, p, s) for d, p, s in zip(diam, frac, slips)]


def pop_a(**kw):
    args = dict(rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=U_SALT,
                core_length_cm=L_CORE, slip='table', pass_survival_probability=Q_A,
                loop_time_s=LOOP, form='sphere')
    args.update(kw)
    cl = args.pop('classes', None) or classes()
    return vn.synthetic_population(cl, **args)


def pop_d():
    return pop_a(loop_law='gamma', loop_stages=POP_D_STAGES)


def h_ba(omega, u_c):
    """B-A's synthetic per-void transfer of a class at u_c: (F, 3)."""
    omega = np.asarray(omega, dtype=float)
    return (np.exp(-1j * np.outer(omega, Z_DET) / u_c)
            / (1.0 + 1j * omega * TAU_DET)[:, None])


def H_ba(omega, speeds):
    return np.stack([h_ba(omega, u) for u in speeds])


def own_form(z):
    """F(z) = 3 j_1(z)/z (scipy), F(0) = 1."""
    z = np.asarray(z, dtype=float)
    out = np.ones(z.shape)
    nz = z != 0
    out[nz] = 3.0 * scipy.special.spherical_jn(1, z[nz]) / z[nz]
    return out


def own_gain(omega, q, core, loop, law='plug', n=None):
    """G = Re[(1 + q phi)/(1 - q phi)]/(1 - q), phi the circuit's
    characteristic function (plug: exp(-i omega (core + loop)))."""
    omega = np.asarray(omega, dtype=float)
    if q == 0.0:
        return np.ones(omega.size)
    if law == 'plug':
        phi = np.exp(-1j * omega * (core + loop))
    else:
        phi = np.exp(-1j * omega * core) / (1.0 + 1j * omega * loop / n) ** n
    return ((1.0 + q * phi) / (1.0 - q * phi)).real / (1.0 - q)


def own_population(diam, frac, speeds, *, rate=RATE, area=AREA, q=Q_A, loop=LOOP):
    d = np.asarray(diam, dtype=float)
    p = np.asarray(frac, dtype=float)
    u = np.asarray(speeds, dtype=float)
    nu_c = rate * p
    V = np.pi * d ** 3 / 6.0
    v = V / area
    a = v / u
    core = L_CORE / u
    return dict(nu_c=nu_c, V_c=V, v_c=v, a_c=a, core_time_s=core,
                T_c=None if q == 0.0 else core + loop,
                alpha_c=nu_c * v / ((1.0 - q) * u),
                alpha=float(np.sum(nu_c * v / ((1.0 - q) * u))))


def own_weights(omega, diam, frac, speeds, *, form='sphere', q=Q_A, loop=LOOP,
                law='plug', n=None, rate=RATE, area=AREA):
    pop = own_population(diam, frac, speeds, rate=rate, area=area, q=q, loop=loop)
    omega = np.asarray(omega, dtype=float)
    s = np.empty((len(diam), omega.size))
    for c, (d, u) in enumerate(zip(diam, speeds)):
        F = own_form(omega * d / (2.0 * u)) if form == 'sphere' else np.ones(omega.size)
        G = own_gain(omega, q, L_CORE / u, loop, law, n)
        s[c] = 2.0 * pop['nu_c'][c] * pop['a_c'][c] ** 2 * F ** 2 * G
    return s


def own_csd(H, s):
    """sum_c s_c h_c h_c^H, (F, D, D)."""
    return np.einsum('cf,cfd,cfe->fde', s, H, H.conj())


def c8_system(n_cells: int):
    medium = dict(nf.C8_MEDIA['msr_1g_flowing']['medium'])
    precursors = list(nf.C8_MEDIA['msr_1g_flowing']['precursors'])
    return ns.flowing_system(
        slab_1d(L_CORE, n_cells), medium, precursors, 8.0, 1.0,
        verified_band_rad_s=(0.1, 1.0e+3),
        sigma_a=nf.C8_CRITICAL_SIGMA_A['1g-zero_flux-loop'][0],
        left='zero_flux', right='zero_flux', name='1g-zero_flux-loop')


@functools.lru_cache(maxsize=None)
def c8_cached(n_cells: int):
    return c8_system(n_cells)


def c8_detectors():
    return [ns.Detector(f'w{z:g}', 'window', x_lo_cm=z - 1.0, x_hi_cm=z + 1.0,
                        normalization='own') for z in Z_DET]


def c8_terms(system):
    return nf.void_terms(system, c_f=0.0, c_r=0.0)


# ===========================================================================
# B1 slip laws
# ===========================================================================

def _buoyant(law, d, orientation, rho_g=RHO_G, u=U_SALT):
    cl = [vn.SyntheticBubbleClass(dd, 1.0 / len(d)) for dd in d]
    frac = [1.0 / len(d)] * len(d)
    if abs(math.fsum(frac) - 1.0) > 1e-12:
        raise AssertionError('test fractions')
    return vn.synthetic_population(
        cl, rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=u, core_length_cm=L_CORE,
        slip=law, liquid_density_g_cm3=RHO_L, gas_density_g_cm3=rho_g,
        viscosity_g_cm_s=MU, orientation=orientation)


@pytest.mark.parametrize('orientation', ['up', 'down'])
@pytest.mark.parametrize('law, divisor', [('stokes', 18.0), ('hadamard', 12.0)])
@pytest.mark.parametrize('rho_g', [RHO_G, 0.3])
def test_b1_buoyant_slip_laws(law, divisor, orientation, rho_g):
    """B1: Stokes and Hadamard-Rybczynski against the closed forms within
    1e-14 relative at rho_l = 2.0, mu = 0.08, d in {0.005, 0.01, 0.02} cm,
    both orientations; Re = rho_l u_slip d/mu likewise. rho_g = 0.3 (the
    test author's addition) separates rho_l from rho_l - rho_g in Re."""
    d = np.array([0.005, 0.01, 0.02])
    pop = _buoyant(law, list(d), orientation, rho_g=rho_g)
    u_slip = (RHO_L - rho_g) * G_CM_S2 * d ** 2 / (divisor * MU)
    u_c = U_SALT + u_slip if orientation == 'up' else U_SALT - u_slip
    re = RHO_L * u_slip * d / MU
    assert np.abs(pop.u_slip / u_slip - 1.0).max() <= 1e-14
    assert np.abs(pop.u_c / u_c - 1.0).max() <= 1e-14
    assert np.abs(pop.Re / re - 1.0).max() <= 1e-14
    assert np.all(pop.Re <= 1.0)


def test_b1_table_and_none():
    """B1: 'table' u_c = u + slip_cm_s (signed), 'none' u_c = u; Re None
    without fluid data."""
    pop = pop_a()
    assert np.array_equal(pop.u_slip, np.array(SLIP_TABLE))
    assert np.array_equal(pop.u_c, np.array([20.0, 40.0]))
    assert pop.Re is None
    neg = pop_a(classes=classes(slips=(-5.0, 7.5)))
    assert np.array_equal(neg.u_c, np.array([15.0, 27.5]))
    none = pop_a(classes=[vn.SyntheticBubbleClass(0.05, 0.6),
                          vn.SyntheticBubbleClass(0.08, 0.4)], slip='none')
    assert np.array_equal(none.u_slip, np.zeros(2))
    assert np.array_equal(none.u_c, np.array([20.0, 20.0]))
    # 'none' and 'table' ignore the orientation
    down = pop_a(orientation='down')
    assert np.array_equal(down.u_c, pop.u_c)


def test_b1_refusals():
    """B1 refusals, each a ValueError naming the input."""
    d02 = vn.SyntheticBubbleClass(0.2, 1.0)
    with pytest.raises(ValueError, match='Reynolds'):     # Re about 272
        vn.synthetic_population([d02], rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=U_SALT,
                                core_length_cm=L_CORE, slip='stokes',
                                liquid_density_g_cm3=RHO_L, viscosity_g_cm_s=MU)
    with pytest.raises(ValueError, match='Reynolds'):
        vn.synthetic_population([d02], rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=U_SALT,
                                core_length_cm=L_CORE, slip='hadamard',
                                liquid_density_g_cm3=RHO_L, viscosity_g_cm_s=MU)
    # 'down' with u_slip >= u: Stokes slip of 0.02 cm is 0.5448 cm/s
    with pytest.raises(ValueError, match='u_c'):
        _buoyant('stokes', [0.02], 'down', u=0.5)
    # 'table' with u_c <= 0
    with pytest.raises(ValueError, match='u_c'):
        pop_a(classes=classes(slips=(-20.0, 0.0)))
    with pytest.raises(ValueError, match='u_c'):
        pop_a(classes=classes(slips=(0.0, -25.0)))
    # missing fluid data for a buoyant law
    for law in ('stokes', 'hadamard'):
        with pytest.raises(ValueError, match='viscosity_g_cm_s'):
            vn.synthetic_population([d02], rate_per_s=RATE, area_cm2=AREA,
                                    salt_speed_cm_s=U_SALT, core_length_cm=L_CORE, slip=law,
                                    liquid_density_g_cm3=RHO_L)
        with pytest.raises(ValueError, match='liquid_density_g_cm3'):
            vn.synthetic_population([d02], rate_per_s=RATE, area_cm2=AREA,
                                    salt_speed_cm_s=U_SALT, core_length_cm=L_CORE, slip=law,
                                    viscosity_g_cm_s=MU)
    # slip_cm_s with a non-table law
    for law in ('none', 'stokes', 'hadamard'):
        with pytest.raises(ValueError, match='slip_cm_s'):
            vn.synthetic_population([vn.SyntheticBubbleClass(0.01, 1.0, 1.0)],
                                    rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=U_SALT,
                                    core_length_cm=L_CORE, slip=law,
                                    liquid_density_g_cm3=RHO_L, viscosity_g_cm_s=MU)
    # 'table' without slip_cm_s
    with pytest.raises(ValueError, match='slip_cm_s'):
        pop_a(classes=[vn.SyntheticBubbleClass(0.05, 0.6, 0.0),
                       vn.SyntheticBubbleClass(0.08, 0.4)])
    # rho_l <= rho_g
    with pytest.raises(ValueError, match='liquid_density_g_cm3'):
        vn.synthetic_population([vn.SyntheticBubbleClass(0.01, 1.0)], rate_per_s=RATE,
                                area_cm2=AREA, salt_speed_cm_s=U_SALT, core_length_cm=L_CORE,
                                slip='stokes', liquid_density_g_cm3=1.0,
                                gas_density_g_cm3=1.0, viscosity_g_cm_s=MU)


# ===========================================================================
# B2 form factor
# ===========================================================================

def _fixture():
    return json.loads(REF_JSON.read_text())


@pytest.mark.parametrize('key', ['b2', 'extra'])
def test_b2_form_factor_vs_mpmath(key):
    """B2: synthetic_form_factor against the 50-digit references, absolute
    error <= 1e-14 (the card's 11 z values; 'extra': the test author's z
    values across any series threshold, negative z and the zeros of F)."""
    rows = _fixture()[key]
    z = np.array([float(r['z']) for r in rows])
    ref = np.array([float(mpmath.mpf(r['F'])) for r in rows])
    got = vn.synthetic_form_factor(z)
    assert got.shape == z.shape and got.dtype == float
    err = np.abs(got - ref)
    print(f'B2 {key}: max abs error {err.max():.3e} at z = {z[np.argmax(err)]!r}')
    assert err.max() <= 1e-14, list(zip(z[err > 1e-14], err[err > 1e-14]))
    if key == 'b2':
        assert got[0] == 1.0


def test_b2_form_factor_shape_and_point():
    """B2: array in, array out (shape kept), F(0) = 1 exactly; 'point'
    gives F = 1.0 exactly: the class weights of a point population at q = 0
    equal 2 nu_c a_c^2 bitwise at every omega."""
    z = np.array([[0.0, 0.5], [2.0, -2.0]])
    F = vn.synthetic_form_factor(z)
    assert F.shape == (2, 2) and F[0, 0] == 1.0 and F[1, 0] == F[1, 1]
    pop = pop_a(form='point', pass_survival_probability=0.0, loop_time_s=None)
    omega = np.geomspace(0.1, 1.0e+4, 25)
    s = vn.synthetic_class_weights(pop, omega)
    for c in range(2):
        assert np.all(s[c] == 2.0 * pop.nu_c[c] * pop.a_c[c] ** 2)


def test_fixture_generator_is_reproducible():
    """The committed fixture equals what its generator writes (mpmath only,
    no msrnoise import), checked in memory."""
    sys.path.insert(0, str(ROOT / 'tests' / 'fixtures'))
    try:
        import make_void_noise_p1s_references as mk
    finally:
        sys.path.pop(0)
    data = _fixture()
    assert [r['F'] for r in data['b2']] == [mk.form_factor(float(r['z'])) for r in data['b2']]
    assert [float(r['z']) for r in data['b2']] == list(mk.Z_B2)


# ===========================================================================
# population values (the test author's own) and class weights
# ===========================================================================

@pytest.mark.parametrize('which', ['A', 'D', 'q0'])
def test_population_values(which):
    """M1-M4 per-class values against the test's own arithmetic: nu_c, V_c,
    v_c, a_c = v_c/u_c, core_time_s = L/u_c, T_c = L/u_c + loop_time_s (None
    at q = 0), alpha_c = nu_c v_c/((1 - q) u_c) and alpha, within 1e-15
    relative; describe() carries J's label."""
    if which == 'A':
        pop, q = pop_a(), Q_A
    elif which == 'D':
        pop, q = pop_d(), Q_A
    else:
        pop, q = pop_a(pass_survival_probability=0.0, loop_time_s=None), 0.0
    ref = own_population(D_CLASSES, P_CLASSES, (20.0, 40.0), q=q)
    for k in ('nu_c', 'V_c', 'v_c', 'a_c', 'core_time_s', 'alpha_c'):
        assert np.abs(getattr(pop, k) / ref[k] - 1.0).max() <= 1e-15, k
    assert abs(pop.alpha / ref['alpha'] - 1.0) <= 1e-15
    if q == 0.0:
        assert pop.T_c is None and pop.loop_time_s is None
    else:
        assert np.array_equal(pop.T_c, np.array([13.0, 10.5]))
        assert pop.loop_time_s == LOOP
    if which == 'A':
        print(f'B13 (iii): alpha of POP-A = {pop.alpha:.6e} (planner 3.715e-4)')
        assert abs(pop.alpha - 3.715e-4) <= 1e-7
    desc = pop.describe()
    assert desc['synthetic'] == vn.SYNTHETIC_NOTE
    assert 'no bubble size, rate, slip value or stripping efficiency' in vn.SYNTHETIC_NOTE
    assert desc['pass_survival_probability']['value'] == q


@pytest.mark.parametrize('which', ['A-sphere', 'A-point', 'D-gamma', 'q0', 'gamma-n1'])
def test_class_weights_vs_own(which):
    """M5: s_c = 2 nu_c a_c^2 F_c(k_c)^2 G_c against the test's own
    arithmetic within 1e-13 relative on B-A's band (and to 1e+4 rad/s,
    where the sphere's F is far from 1)."""
    f, bins, omega = band()
    omega = np.concatenate([omega, np.geomspace(31.0, 1.0e+4, 40)])
    kw = dict(q=Q_A)
    if which == 'A-sphere':
        pop = pop_a()
    elif which == 'A-point':
        pop = pop_a(form='point')
        kw['form'] = 'point'
    elif which == 'D-gamma':
        pop = pop_d()
        kw.update(law='gamma', n=POP_D_STAGES)
    elif which == 'gamma-n1':
        pop = pop_a(loop_law='gamma', loop_stages=1, pass_survival_probability=0.5)
        kw.update(law='gamma', n=1, q=0.5)
    else:
        pop = pop_a(pass_survival_probability=0.0, loop_time_s=None)
        kw['q'] = 0.0
    s = vn.synthetic_class_weights(pop, omega)
    ref = own_weights(omega, D_CLASSES, P_CLASSES, (20.0, 40.0), **kw)
    assert s.shape == (2, omega.size)
    err = np.abs(s / ref - 1.0).max()
    print(f'class weights {which}: max rel error {err:.3e}')
    assert err <= 1e-13


# ===========================================================================
# B3, B3' recirculation gain
# ===========================================================================

def double_sum_gain(omega, q, core, loop, law='plug', n=None, dps=30):
    """sum_{j,l=0}^{J} q^max(j,l) phi^(j-l) (conj(phi)^(l-j) for l > j), J the
    first with q^J <= 1e-18, regrouped by d = j - l: P_J(q) + 2 Re sum_{d=1}^J
    (q phi)^d P_(J-d)(q), P_m = sum_{l=0}^m q^l; mpmath at dps digits, phi
    from the exact doubles."""
    J = 1
    while q ** J > 1e-18:
        J += 1
    out = np.empty(len(omega))
    with mpmath.workdps(dps):
        mq = mpmath.mpf(q)
        P = [mpmath.mpf(1)]
        t = mpmath.mpf(1)
        for _ in range(J):
            t *= mq
            P.append(P[-1] + t)
        for i, w in enumerate(omega):
            mw = mpmath.mpf(float(w))
            if law == 'plug':
                phi = mpmath.exp(mpmath.mpc(0, -1) * mw * (mpmath.mpf(core) + mpmath.mpf(loop)))
            else:
                phi = (mpmath.exp(mpmath.mpc(0, -1) * mw * mpmath.mpf(core))
                       * mpmath.power(1 + mpmath.mpc(0, 1) * mw * mpmath.mpf(loop) / n, -n))
            s = P[J]
            zp = mpmath.mpc(1)
            for dd in range(1, J + 1):
                zp *= mq * phi
                s += 2 * mpmath.re(zp) * P[J - dd]
            out[i] = float(mpmath.re(s))
    return out


T_B3 = 13.0
CORE_B3, LOOP_B3 = 5.0, 8.0


def b3_omegas():
    m = np.array([1, 2, 3])
    return np.concatenate([np.geomspace(1e-3, 30.0, 50), 2.0 * np.pi * m / T_B3,
                           np.pi * (2 * m + 1) / T_B3])


@pytest.mark.parametrize('q', [0.1, 0.5, 0.75, 0.95])
def test_b3_plug_gain_vs_double_sum(q):
    """B3: the plug gain (T_c = 5 + 8 = 13 s) against the double sum within
    1e-12 relative at 50 log-spaced omegas on [1e-3, 30] rad/s and omega T =
    2 pi m, pi (2m + 1), m = 1, 2, 3; at omega T = 2 pi m within 1e-13 of
    (1 + q)/(1 - q)^2. The largest error is the rounding of omega T in
    double (1.22e-13 at q = 0.95, owl)."""
    omega = b3_omegas()
    g = vn.synthetic_recirculation_gain(omega, q, core_time_s=CORE_B3, loop_time_s=LOOP_B3)
    ref = double_sum_gain(omega, q, CORE_B3, LOOP_B3)
    err = np.abs(g / ref - 1.0)
    print(f'B3 q = {q}: max rel error {err.max():.3e}')
    assert err.max() <= 1e-12
    peak = (1.0 + q) / (1.0 - q) ** 2
    assert np.abs(g[50:53] / peak - 1.0).max() <= 1e-13
    # omega enters through cos(omega T) only: even in omega (the q exp(+i
    # omega T) equivalent mutant) is not tested; the law is plug by default
    g2 = vn.synthetic_recirculation_gain(omega, q, core_time_s=CORE_B3, loop_time_s=LOOP_B3,
                                         loop_law='plug')
    assert np.array_equal(g, g2)


def test_b3_q0_is_one_exactly():
    """B3: q = 0 gives 1.0 exactly (both laws, times optional)."""
    omega = b3_omegas()
    for kw in (dict(core_time_s=CORE_B3, loop_time_s=LOOP_B3),
               dict(core_time_s=None, loop_time_s=None),
               dict(core_time_s=CORE_B3, loop_time_s=LOOP_B3, loop_law='gamma', loop_stages=4)):
        g = vn.synthetic_recirculation_gain(omega, 0.0, **kw)
        assert np.all(g == 1.0) and g.shape == omega.shape


@pytest.mark.parametrize('n', [1, 4, 16])
@pytest.mark.parametrize('q', [0.1, 0.5, 0.75, 0.95])
def test_b3prime_gamma_gain_vs_double_sum(q, n):
    """B3': the gamma gain (L/u_c = 5 s, loop_time_s = 8 s) against the
    double sum within 1e-12 relative at 50 log-spaced omegas on [1e-3, 30]
    rad/s (Q-1: 1.24e-14)."""
    omega = np.geomspace(1e-3, 30.0, 50)
    g = vn.synthetic_recirculation_gain(omega, q, core_time_s=CORE_B3, loop_time_s=LOOP_B3,
                                        loop_law='gamma', loop_stages=n)
    ref = double_sum_gain(omega, q, CORE_B3, LOOP_B3, 'gamma', n)
    err = np.abs(g / ref - 1.0)
    print(f"B3' q = {q}, n = {n}: max rel error {err.max():.3e}")
    assert err.max() <= 1e-12


def test_b3prime_large_n_vs_plug():
    """B3': 'gamma' at n = 10**6 against 'plug' at q = 0.5 and omega
    loop_time_s <= 10: relative error <= 1e-3 (Q-1: 6.55e-5)."""
    omega = np.geomspace(1e-3, 10.0 / LOOP_B3, 50)
    g = vn.synthetic_recirculation_gain(omega, 0.5, core_time_s=CORE_B3, loop_time_s=LOOP_B3,
                                        loop_law='gamma', loop_stages=10 ** 6)
    p = vn.synthetic_recirculation_gain(omega, 0.5, core_time_s=CORE_B3, loop_time_s=LOOP_B3)
    err = np.abs(g / p - 1.0).max()
    print(f"B3' n = 1e6 vs plug: {err:.3e}")
    assert err <= 1e-3


def test_gain_refusals():
    """B12 (gain): q outside [0, 1), q > 0 without the times, negative or
    (gamma) zero loop time, bad stages, unknown law, omega <= 0."""
    w = [1.0]
    for q in (1.0, -0.1, 1.5, float('nan')):
        with pytest.raises(ValueError, match='pass_survival_probability'):
            vn.synthetic_recirculation_gain(w, q, core_time_s=5.0, loop_time_s=8.0)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=None)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=-1.0)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=0.0,
                                        loop_law='gamma', loop_stages=4)
    with pytest.raises(ValueError, match='core_time_s'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=None, loop_time_s=8.0)
    with pytest.raises(ValueError, match='core_time_s'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=0.0, loop_time_s=8.0)
    for st in (0, True, 2.0, None):
        with pytest.raises(ValueError, match='loop_stages'):
            vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=8.0,
                                            loop_law='gamma', loop_stages=st)
    with pytest.raises(ValueError, match='loop_stages'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=8.0,
                                        loop_stages=4)
    with pytest.raises(ValueError, match='loop_law'):
        vn.synthetic_recirculation_gain(w, 0.5, core_time_s=5.0, loop_time_s=8.0,
                                        loop_law='lognormal')
    for bad in ([0.0], [-1.0], [float('inf')]):
        with pytest.raises(ValueError):
            vn.synthetic_recirculation_gain(bad, 0.5, core_time_s=5.0, loop_time_s=8.0)
    # plug accepts a zero loop time (T_c = core only)
    g = vn.synthetic_recirculation_gain([1.0], 0.5, core_time_s=5.0, loop_time_s=0.0)
    assert abs(g[0] / own_gain([1.0], 0.5, 5.0, 0.0)[0] - 1.0) <= 1e-14


# ===========================================================================
# B4 reductions
# ===========================================================================

def pop_one():
    return vn.synthetic_population(
        [vn.SyntheticBubbleClass(0.05, 1.0)], rate_per_s=RATE, area_cm2=AREA,
        salt_speed_cm_s=U_SALT, core_length_cm=L_CORE, slip='none',
        pass_survival_probability=0.0, form='point')


def test_b4a_reduction_to_field_csd_512():
    """B4 (a): one point class, q = 0, slip 'none', on B-S's system at 512
    cells at the 14 omegas of OMEGA_Q_RAD_S: synthetic_bubble_csd of the
    slab transfers against field_csd(propagating(system, 2 nu a^2)), e <=
    1e-13 per omega."""
    system = c8_cached(512)
    dets = c8_detectors()
    terms = c8_terms(system)
    pop = pop_one()
    a = (np.pi * 0.05 ** 3 / 6.0 / AREA) / U_SALT
    omega = np.array(OMEGA_14)
    tr = vn.slab_synthetic_class_transfers(system, dets, terms, pop, omega)
    got = vn.synthetic_bubble_csd(tr['H'], pop, omega)['S_y']
    ref = nf.field_csd(system, dets, terms, nf.propagating(system, 2.0 * RATE * a ** 2),
                       omega)['S_y']
    worst = max(_e(got[i], ref[i]) for i in range(omega.size))
    print(f'B4 (a): worst e over 14 omegas {worst:.3e}')
    assert worst <= 1e-13


def test_b4b_reduction_to_poisson_void_train():
    """B4 (b): the one-class point population with B-A's class-0 transfer
    against synthesis.poisson_void_train(h, nu, a): count and times bitwise,
    e(X), e(x), e(expected_csd) <= 1e-13; at q = 0 every pass count is 1 and
    the stream is the no-geometric one (B10's exact item)."""
    f, bins, omega = band()
    pop = pop_one()
    h = h_ba(omega, U_SALT)
    seed = np.random.SeedSequence(ENTROPY_BA[0]).spawn(R)[0]
    got = vn.synthetic_bubble_train(h[None], pop, FS, N, BAND_HZ, seed)
    ref = sy.poisson_void_train(h, RATE, float(pop.a_c[0]), FS, N, BAND_HZ, seed)
    assert int(got['counts'][0]) == ref['count']
    assert np.array_equal(got['injection_times_s'][0], ref['times_s'])
    assert np.all(got['passes'][0] == 1) and got['n_passes'][0] == ref['count']
    assert got['loop_transits_s'][0] is None
    eX, ex = _e(got['X'], ref['X']), _e(got['x'], ref['x'])
    eS = _e(got['expected_csd'], ref['expected_csd'])
    print(f'B4 (b): e(X) {eX:.3e}, e(x) {ex:.3e}, e(expected_csd) {eS:.3e}')
    assert max(eX, ex, eS) <= 1e-13


# ===========================================================================
# B5 class transfers
# ===========================================================================

def _check_b5(system, pop, omega):
    dets = c8_detectors()
    terms = c8_terms(system)
    tr = vn.slab_synthetic_class_transfers(system, dets, terms, pop, omega)
    C = pop.n_classes
    assert tr['H'].shape == (C, omega.size, len(dets))
    for c in range(C):
        rec = nf.field_csd(system, dets, terms,
                           nf.propagating(system, 1.0, u_p=float(pop.u_c[c])), omega)
        assert np.array_equal(tr['H'][c], rec['rank1_factor'])
        assert np.array_equal(tr['propagating_unverified'][c],
                              np.asarray(rec['propagating_unverified'], dtype=bool))
        assert np.array_equal(tr['exact_route_checked'][c],
                              np.asarray(rec['exact_route_checked'], dtype=bool))
        assert np.array_equal(tr['records'][c]['S_y'], rec['S_y'])
    assert np.array_equal(tr['unverified'], tr['propagating_unverified'].any(axis=0))
    assert np.array_equal(tr['exact_route_all'], tr['exact_route_checked'].all(axis=0))
    # the flag rule does not depend on u_p: per-class rows equal, OR = AND
    assert np.array_equal(tr['propagating_unverified'][0], tr['propagating_unverified'][-1])
    return tr


def test_b5_constructed_case_exact_route_all_false():
    """B5 (default): B-S's system with classes at 20 and 25 cm/s ('table'
    slips 0 and 5): per-class transfers bitwise equal to the separate
    field_csd calls; exact_route_all False at {0.1, 1, 10, 30} rad/s, while
    the 20 cm/s class alone is exact-route checked there (so an OR would
    read True)."""
    system = c8_cached(1024)
    pop = pop_a(classes=classes(slips=(0.0, 5.0)))
    assert np.array_equal(pop.u_c, np.array([20.0, 25.0]))
    omega = np.array(OMEGA_FOUR)
    tr = _check_b5(system, pop, omega)
    print(f"B5 constructed: exact_route_checked {tr['exact_route_checked'].tolist()}, "
          f"unverified {tr['unverified'].tolist()}")
    assert not tr['exact_route_all'].any()
    assert tr['exact_route_checked'][0].all() and not tr['exact_route_checked'][1].any()


def test_b5_slab_route_refusals():
    """B12 (slab route): a non-flowing system, the speed and the length
    mismatch, each refused."""
    system = c8_cached(512)
    dets = c8_detectors()
    terms = c8_terms(system)
    w = [1.0]
    with pytest.raises(ValueError, match='salt_speed_cm_s'):
        vn.slab_synthetic_class_transfers(system, dets, terms, pop_a(salt_speed_cm_s=20.001), w)
    with pytest.raises(ValueError, match='salt_speed_cm_s'):
        vn.slab_synthetic_class_transfers(system, dets, terms, pop_a(salt_speed_cm_s=19.0), w)
    with pytest.raises(ValueError, match='core_length_cm'):
        vn.slab_synthetic_class_transfers(system, dets, terms, pop_a(core_length_cm=100.001), w)
    with pytest.raises(ValueError, match='core_length_cm'):
        vn.slab_synthetic_class_transfers(system, dets, terms, pop_a(core_length_cm=50.0), w)

    class _Stagnant:
        kind = 'stagnant'
        u = U_SALT
    with pytest.raises(ValueError, match='flowing'):
        vn.slab_synthetic_class_transfers(_Stagnant(), dets, terms, pop_a(), w)
    with pytest.raises(ValueError, match='pop'):
        vn.slab_synthetic_class_transfers(system, dets, terms, 'POP-A', w)


# The two mismatch tolerances of the slab route are 1e-12 relative (card section B,
# API of slab_synthetic_class_transfers: refused when |system.u - pop.salt_speed_cm_s| >
# 1e-12 |system.u| or |system.mesh.length - pop.core_length_cm| > 1e-12 L). Probe each
# far from its bound on both sides: a mismatch of 1e-10 relative (100x above, 1e4x below a
# tolerance widened to 1e-6) must be refused, one of 1e-13 (10x below) accepted. The
# decision is scalar double arithmetic on exact inputs, with no BLAS in it
# (REV-66b926c-01; the verifier's mutants V30, V31).
_TOL_PROBES = [(+1e-10, False), (-1e-10, False), (+1e-13, True), (-1e-13, True)]


def _slab_tolerance_call(field, rel):
    system = c8_cached(512)
    assert float(system.u) == U_SALT
    length = float(system.mesh.length)
    assert abs(length - L_CORE) <= 1e-14 * L_CORE
    if field == 'salt_speed_cm_s':
        value = U_SALT * (1.0 + rel)
        mismatch = abs(value - U_SALT) / U_SALT
    else:
        value = length * (1.0 + rel)
        mismatch = abs(value - length) / length
    # the probe's own mismatch, in exact doubles, lies where it is meant to
    assert 0.5 * abs(rel) <= mismatch <= 2.0 * abs(rel)
    pop = pop_a(**{field: value})
    return vn.slab_synthetic_class_transfers(system, c8_detectors(), c8_terms(system),
                                             pop, [1.0])


@pytest.mark.parametrize('rel, accepted', _TOL_PROBES)
@pytest.mark.parametrize('field', ['salt_speed_cm_s', 'core_length_cm'])
def test_b5_slab_route_tolerance_bounds(field, rel, accepted):
    """B12 (slab route): the 1e-12 relative speed and length tolerances, probed at 1e-10
    (refused, naming the field) and 1e-13 (accepted)."""
    if not accepted:
        with pytest.raises(ValueError, match=field) as info:
            _slab_tolerance_call(field, rel)
        assert '1e-12 relative' in str(info.value)
        return
    tr = _slab_tolerance_call(field, rel)
    assert tr['H'].shape == (len(D_CLASSES), 1, len(Z_DET))
    assert np.all(np.isfinite(tr['H']))


# ===========================================================================
# B6 factor route; exact Hermitian symmetry
# ===========================================================================

def _product_route(system, dets, terms, pop, omega):
    s = own_weights(omega, D_CLASSES, P_CLASSES, tuple(pop.u_c),
                    q=pop.pass_survival_probability)
    covs = [nf.PropagatingCovariance(system, 1.0, u_p=float(u)) for u in pop.u_c]
    out = np.empty((omega.size, len(dets), len(dets)), dtype=complex)
    for i, w in enumerate(omega):
        K = nf.element_kernel(system, dets, terms, float(w))
        Sig = np.zeros((system.n, system.n), dtype=complex)
        for c, cov in enumerate(covs):
            wf = cov.factor(float(w))
            Sig += s[c, i] * np.outer(wf, wf.conj())
        P = K @ Sig @ K.conj().T
        out[i] = 0.5 * (P + P.conj().T)
    return out


def _b6a(n_cells, omegas):
    system = c8_cached(n_cells)
    dets = c8_detectors()
    terms = c8_terms(system)
    pop = pop_a()
    omega = np.array(omegas)
    tr = vn.slab_synthetic_class_transfers(system, dets, terms, pop, omega)
    got = vn.synthetic_bubble_csd(tr['H'], pop, omega)['S_y']
    ref = _product_route(system, dets, terms, pop, omega)
    errs = [_e(got[i], ref[i]) for i in range(omega.size)]
    product_ok = []
    for i in range(omega.size):
        try:
            spectra.check_csd(ref[i:i + 1], 'product')
            product_ok.append(True)
        except ValueError:
            product_ok.append(False)
    print(f'B6 (a) {n_cells} cells: e per omega '
          + ', '.join(f'{w:g}: {x:.2e}' for w, x in zip(omega, errs)))
    print(f'B13 (v) {n_cells} cells: product route passes check_csd '
          + ', '.join(f'{w:g}: {ok}' for w, ok in zip(omega, product_ok)))
    assert max(errs) <= 1e-9
    return got


def test_b6a_factor_route_512():
    """B6 (a) (default): the factor route against the Hermitian part of K_T
    Sigma_p K_T^H at {0.1, 1, 10, 30} rad/s on 512 cells, e <= 1e-9."""
    _b6a(512, OMEGA_FOUR)


def _assert_exact_hermitian(S):
    S = np.asarray(S)
    assert np.array_equal(S, np.conj(np.swapaxes(S, -1, -2)))
    d = np.arange(S.shape[-1])
    assert np.all(S[:, d, d].imag == 0.0)


@pytest.mark.parametrize('which', ['A', 'D', 'noise'])
def test_csd_exact_hermitian_and_vs_own(which):
    """M5: S_y = sum_c g_c g_c^H from factors, exactly Hermitian (bitwise
    S = S^H, real diagonal) and within 1e-13 of the test's own sum_c s_c h_c
    h_c^H on B-A's band; noise_csd added as given; factors and
    class_weights returned."""
    f, bins, omega = band()
    pop = pop_d() if which == 'D' else pop_a()
    H = H_ba(omega, pop.u_c)
    s_ref = own_weights(omega, D_CLASSES, P_CLASSES, (20.0, 40.0),
                        **(dict(law='gamma', n=POP_D_STAGES) if which == 'D' else {}))
    ref = own_csd(H, s_ref)
    noise = None
    if which == 'noise':
        noise = np.diag([1e-9, 2e-9, 3e-9]).astype(complex)
        ref = ref + noise[None]
    out = vn.synthetic_bubble_csd(H, pop, omega, noise_csd=noise)
    _assert_exact_hermitian(out['S_y'])
    assert _e(out['S_y'], ref) <= 1e-13
    assert np.abs(out['class_weights'] / s_ref - 1.0).max() <= 1e-13
    assert _e(out['factors'], np.sqrt(s_ref)[:, :, None] * H) <= 1e-13
    assert out['n_classes'] == 2 and out['n_detectors'] == 3
    assert out['detector_noise'] == (noise is not None)
    if noise is not None:
        assert np.array_equal(out['S_e'], np.broadcast_to(noise, out['S_e'].shape))


def test_csd_refusals():
    """B12 (CSD): H of the wrong shape (class count, band length, D = 0, 2-D)
    or not finite; a population that is not one."""
    f, bins, omega = band()
    omega = omega[:20]
    pop = pop_a()
    H = H_ba(omega, pop.u_c)
    for bad in (np.concatenate([H, H[:1]]), H[:1], H[:, :-1], H[:, :, :0], H[0]):
        with pytest.raises(ValueError, match='H_classes'):
            vn.synthetic_bubble_csd(bad, pop, omega)
    Hn = H.copy()
    Hn[1, 3, 2] = np.nan
    with pytest.raises(ValueError, match='H_classes'):
        vn.synthetic_bubble_csd(Hn, pop, omega)
    with pytest.raises(ValueError, match='pop'):
        vn.synthetic_bubble_csd(H, object(), omega)
    with pytest.raises(ValueError, match='pop'):
        vn.synthetic_class_weights(None, omega)


# ===========================================================================
# records: campaigns, B7 identities, own regeneration
# ===========================================================================

KEEP = ('x', 'X', 'counts', 'n_passes', 'passes', 'injection_times_s', 'loop_transits_s',
        'seed_record', 'f_hz', 'omega_rad_s', 'bins', 'flags')


def _welch_bins():
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = np.arange(1, M // 2)
    return ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]


@functools.lru_cache(maxsize=None)
def _transfers(kind: str):
    """(pop, H band (C, |B|, D), own S band, unverified mask) of a campaign
    kind: 'BA' (POP-A, B-A transfers), 'BD' (POP-D, B-A transfers), 'BS'
    (POP-A on B-S's 1024-cell system)."""
    f, bins, omega = band()
    if kind == 'BD':
        pop = pop_d()
        law = dict(law='gamma', n=POP_D_STAGES)
    else:
        pop = pop_a()
        law = {}
    if kind == 'BS':
        system = c8_cached(1024)
        tr = vn.slab_synthetic_class_transfers(system, c8_detectors(), c8_terms(system), pop,
                                               omega)
        H, unv = tr['H'], tr['unverified']
        extra = dict(transfers=tr)
    else:
        H, unv, extra = H_ba(omega, pop.u_c), None, {}
    s = own_weights(omega, D_CLASSES, P_CLASSES, tuple(pop.u_c), **law)
    return dict(pop=pop, H=H, S=own_csd(H, s), unverified=unv, s=s, **extra)


@functools.lru_cache(maxsize=None)
def _campaign(kind: str, entropy: int):
    t0 = time.perf_counter()
    tf = _transfers(kind)
    pop, H, S = tf['pop'], tf['H'], tf['S']
    ks = _welch_bins()
    recs, C, Shat = [], [], []
    for ss in np.random.SeedSequence(entropy).spawn(R):
        res = vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, ss, unverified=tf['unverified'])
        recs.append({k: res[k] for k in KEEP})
        x = res['x']
        C.append(x @ x.T / N)
        Shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    df = FS / N
    E_var = np.real(S).sum(axis=0) * df
    E_w = sy.expected_welch(S, FS, N, M, BAND_HZ)['E'][ks]
    return dict(recs=recs, C=np.stack(C), Shat=np.stack(Shat), E_var=E_var, E_welch=E_w,
                ks=ks, pop=pop, H=H, S=S, wall=time.perf_counter() - t0)


def _regen_draws(rec, pop):
    """The test's own draws from the seed record, in the card's order."""
    sr = rec['seed_record']
    ss = np.random.SeedSequence(sr['entropy'], spawn_key=tuple(sr['spawn_key']),
                                pool_size=sr['pool_size'])
    rng = np.random.Generator(np.random.PCG64(ss))
    q = pop.pass_survival_probability
    out = []
    for c in range(pop.n_classes):
        count = rng.poisson(RATE * pop.fraction[c] * T_REC)
        t = rng.uniform(0.0, T_REC, count)
        K = rng.geometric(1.0 - q, count) if q > 0.0 else np.ones(count, dtype=np.int64)
        g = None
        if q > 0.0 and pop.loop_law == 'gamma':
            n = pop.loop_stages
            g = rng.gamma(n, pop.loop_time_s / n, size=int(K.sum()) - count)
        out.append((count, t, K, g))
    return out


def _pass_times(t, K, g, pop, c):
    """Pass times bubble by bubble, pass by pass: plug t_n + p T_c; gamma
    (t_n + p L/u_c) + s_n,p, s the sequential sum of the bubble's own loop
    transits (Python floats)."""
    core = L_CORE / float(pop.u_c[c])
    if pop.pass_survival_probability == 0.0:
        return np.array(t, dtype=float)
    taus = []
    gi = 0
    for tn, k in zip(t.tolist(), K.tolist()):
        s = 0.0
        for p in range(k):
            if pop.loop_law == 'plug':
                taus.append(tn + p * (core + pop.loop_time_s))
            else:
                if p > 0:
                    s = s + float(g[gi])
                    gi += 1
                taus.append((tn + p * core) + s)
    assert g is None or gi == g.size
    return np.array(taus)


def _regen_X(draws, pop, H, omega):
    Xb = np.zeros((omega.size, H.shape[2]), dtype=complex)
    for c, (count, t, K, g) in enumerate(draws):
        tau = _pass_times(t, K, g, pop, c)
        A = np.zeros(omega.size, dtype=complex)
        for i in range(0, tau.size, 512):
            ph = np.multiply.outer(omega, tau[i:i + 512])
            A += np.cos(ph).sum(axis=1) - 1j * np.sin(ph).sum(axis=1)
        d, u = float(pop.diameter_cm[c]), float(pop.u_c[c])
        F = own_form(omega * d / (2.0 * u)) if pop.form == 'sphere' else 1.0
        a = (np.pi * d ** 3 / 6.0 / AREA) / u
        Xb += FS * H[c] * (a * F * A)[:, None]
    return Xb


def _b7_identities(rec):
    f, bins, omega = band()
    x, X = rec['x'], rec['X']
    assert x.dtype == np.float64 and x.shape == (3, N)
    assert X.shape == (3, N // 2 + 1)
    outside = np.ones(N // 2 + 1, dtype=bool)
    outside[bins] = False
    assert np.all(X[:, outside] == 0)
    assert np.array_equal(rec['bins'], bins)
    assert np.array_equal(rec['f_hz'], f[bins])
    e_fft = _e(np.fft.rfft(x, axis=-1), X)
    lhs = x @ x.T / N
    Xb = X[:, bins]
    rhs = (2.0 / N ** 2) * np.real(Xb @ Xb.conj().T)
    e_par = _e(lhs, rhs)
    return e_fft, e_par


def _b7_regeneration(rec, pop, H):
    f, bins, omega = band()
    draws = _regen_draws(rec, pop)
    for c, (count, t, K, g) in enumerate(draws):
        assert int(rec['counts'][c]) == count
        assert np.array_equal(rec['injection_times_s'][c], t)
        assert np.array_equal(rec['passes'][c], K)
        assert rec['passes'][c].dtype.kind == 'i' and np.all(rec['passes'][c] >= 1)
        assert int(rec['n_passes'][c]) == int(K.sum())
        if g is None:
            assert rec['loop_transits_s'][c] is None
        else:
            assert np.array_equal(rec['loop_transits_s'][c], g)
    Xb = _regen_X(draws, pop, H, omega)
    return _e(rec['X'][:, bins].T, Xb)


def _check_b7(camp, label, records=None):
    pop, H = camp['pop'], camp['H']
    idx = range(len(camp['recs'])) if records is None else records
    worst = [0.0, 0.0, 0.0]
    for r in idx:
        rec = camp['recs'][r]
        e_fft, e_par = _b7_identities(rec)
        e_reg = _b7_regeneration(rec, pop, H)
        worst = [max(worst[0], e_fft), max(worst[1], e_par), max(worst[2], e_reg)]
    print(f'{label}: {len(idx)} records: e(rfft x, X) {worst[0]:.3e}, Parseval '
          f'{worst[1]:.3e}, regeneration e(X) {worst[2]:.3e}')
    assert worst[0] <= 1e-13
    assert worst[1] <= 1e-12
    assert worst[2] <= 1e-12


def test_b7_record_identities_and_regeneration_ba():
    """B7 (default): every record of B-A (stage-1 seeds): rfft(x) = X (e <=
    1e-13), x real, X exactly 0 outside B, Parseval (e <= 1e-12), and the
    test's own regeneration from the seed record: counts, injection times
    and passes bitwise, X within 1e-12."""
    _check_b7(_campaign('BA', ENTROPY_BA[0]), 'B7 B-A')


def test_b7prime_gamma_regeneration_default():
    """B7' (default): records 0-3 of POP-D's stage-1 seeds: the identities
    and the regeneration with the gamma draws (draws bitwise, X within
    1e-12)."""
    tf = _transfers('BD')
    pop, H = tf['pop'], tf['H']
    seeds = np.random.SeedSequence(ENTROPY_POPD[0]).spawn(R)[:4]
    recs = [vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, ss) for ss in seeds]
    for rec in recs:
        assert all(g is not None and g.size == int(k.sum()) - k.size
                   for g, k in zip(rec['loop_transits_s'], rec['passes']))
    _check_b7(dict(recs=recs, pop=pop, H=H), "B7' POP-D")


@pytest.mark.parametrize('law', ['plug', 'gamma'])
def test_records_single_pass_two_classes(law):
    """B10's exact item at q = 0 with two classes: nothing is drawn after
    the times (no geometric, no gamma), so the second class's draws follow
    the first's; passes all ones, loop transits None; regeneration as B7."""
    f, bins, omega = band()
    kw = dict(pass_survival_probability=0.0, loop_time_s=None)
    if law == 'gamma':
        kw.update(loop_law='gamma', loop_stages=4)
    pop = pop_a(**kw)
    H = H_ba(omega, pop.u_c)
    seed = np.random.SeedSequence(ENTROPY_BA[0]).spawn(R)[5]
    rec = vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed)
    assert all(np.all(p == 1) for p in rec['passes'])
    assert all(g is None for g in rec['loop_transits_s'])
    assert np.array_equal(rec['n_passes'], rec['counts'])
    _check_b7(dict(recs=[rec], pop=pop, H=H), f'B7 q = 0 ({law})')
    S = own_csd(H, own_weights(omega, D_CLASSES, P_CLASSES, (20.0, 40.0), q=0.0))
    assert _e(rec['expected_csd'], S) <= 1e-13


def test_train_expected_csd_and_fields():
    """M6: the record's expected CSD is M5 with G_c (no S_e) against the
    test's own, within 1e-13, exactly Hermitian; class_weights, kind,
    labels and draw-order record; x and X finite."""
    tf = _transfers('BA')
    pop, H = tf['pop'], tf['H']
    seed = np.random.SeedSequence(ENTROPY_BA[0]).spawn(R)[0]
    rec = vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed)
    assert rec['expected_csd'].shape == (H.shape[1], 3, 3)
    assert _e(rec['expected_csd'], tf['S']) <= 1e-13
    _assert_exact_hermitian(rec['expected_csd'])
    assert np.abs(rec['class_weights'] / tf['s'] - 1.0).max() <= 1e-13
    assert rec['synthetic'] == vn.SYNTHETIC_NOTE
    assert rec['population']['synthetic'] == vn.SYNTHETIC_NOTE
    assert rec['seed_record']['entropy'] == ENTROPY_BA[0]
    assert rec['seed_record']['spawn_key'] == [0]
    assert rec['N'] == N and rec['fs_hz'] == FS and rec['n_bins'] == 4873
    assert rec['bins'][0] == 17 and rec['bins'][-1] == 4889
    assert np.all(np.isfinite(rec['x'])) and np.all(np.isfinite(rec['X']))


def test_train_flags_and_refusals():
    """B12 (records): the unverified mask is honored under 'refuse' and
    carried under 'flag'; the band, seed and H refusals of synthesis are
    inherited; H of the wrong class count or band length refused."""
    f, bins, omega = band()
    pop = pop_a()
    H = H_ba(omega, pop.u_c)
    seed = np.random.SeedSequence(ENTROPY_BA[0]).spawn(R)[0]
    mask = np.zeros(bins.size, dtype=bool)
    mask[100] = True
    with pytest.raises(ValueError, match='unverified'):
        vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed, unverified=mask)
    with pytest.raises(ValueError, match='verified band'):
        vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed,
                                  verified_band_hz=(0.05, 10.0))
    out = vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed, unverified=mask,
                                    outside='flag')
    assert np.array_equal(out['flags']['unverified'], mask)
    assert out['flags']['n_flagged'] == 1
    with pytest.raises(ValueError, match='seed'):
        vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, np.random.default_rng(1))
    with pytest.raises(ValueError, match='seed'):
        vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, -3)
    with pytest.raises(ValueError, match='N'):
        vn.synthetic_bubble_train(H, pop, FS, N + 1, BAND_HZ, seed)
    with pytest.raises(ValueError):
        vn.synthetic_bubble_train(H, pop, FS, N, (5.0, 1.0), seed)
    with pytest.raises(ValueError, match='outside'):
        vn.synthetic_bubble_train(H, pop, FS, N, BAND_HZ, seed, outside='clip')
    for bad in (np.concatenate([H, H[:1]]), H[:1], H[:, :-1], H[0]):
        with pytest.raises(ValueError, match='H_band'):
            vn.synthetic_bubble_train(bad, pop, FS, N, BAND_HZ, seed)
    Hn = H.copy()
    Hn[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match='H_band'):
        vn.synthetic_bubble_train(Hn, pop, FS, N, BAND_HZ, seed)


# ===========================================================================
# B8-B10: statistics with the two-stage reading
# ===========================================================================

def var_t(C, E_var):
    """Y3: upper triangle with the diagonal of the seed means of x x^T/N."""
    R_ = C.shape[0]
    iu = np.triu_indices(C.shape[1])
    smp = C[:, iu[0], iu[1]]
    sd = smp.std(axis=0, ddof=1)
    t = (smp.mean(axis=0) - E_var[iu]) / (sd / np.sqrt(R_))
    return dict(t=t, m=t.size, tcrit=t_crit(R_, t.size), max_abs_t=float(np.abs(t).max()))


def welch_t(Shat, E):
    """Y4: Re of the diagonal, Re and Im of the strict upper triangle; an
    entry excluded where its seed sd <= 1e-12 sqrt(E_dd E_ee)."""
    R_, P = Shat.shape[0], Shat.shape[2]
    edd = np.real(np.einsum('kdd->kd', E))
    cols, exp, thr, labels = [], [], [], []
    for d in range(P):
        cols.append(Shat[:, :, d, d].real)
        exp.append(E[:, d, d].real)
        thr.append(edd[:, d])
        labels += [(k, d, d, 're') for k in range(E.shape[0])]
    for d in range(P):
        for e in range(d + 1, P):
            g = np.sqrt(np.abs(edd[:, d] * edd[:, e]))
            for part, fn in (('re', np.real), ('im', np.imag)):
                cols.append(fn(Shat[:, :, d, e]))
                exp.append(fn(E[:, d, e]))
                thr.append(g)
                labels += [(k, d, e, part) for k in range(E.shape[0])]
    smp = np.concatenate(cols, axis=1)
    exp = np.concatenate(exp)
    thr = np.concatenate(thr)
    sd = smp.std(axis=0, ddof=1)
    excl = sd <= EXCLUDE_RTOL * thr
    keep = ~excl
    t = (smp.mean(axis=0)[keep] - exp[keep]) / (sd[keep] / np.sqrt(R_))
    m = int(keep.sum())
    return dict(t=t, m=m, tcrit=t_crit(R_, m), max_abs_t=float(np.abs(t).max()),
                excluded=[labels[i] for i in np.flatnonzero(excl)], n_tests=len(labels))


def count_t(camp):
    """B10: per class, seed means of counts against nu_c T and of n_passes
    against nu_c T/(1 - q), with the seed standard deviations (m = 4)."""
    pop = camp['pop']
    q = pop.pass_survival_probability
    counts = np.array([r['counts'] for r in camp['recs']], dtype=float)
    passes = np.array([r['n_passes'] for r in camp['recs']], dtype=float)
    nu_T = RATE * np.array(P_CLASSES) * T_REC
    smp = np.concatenate([counts, passes], axis=1)
    exp = np.concatenate([nu_T, nu_T / (1.0 - q)])
    R_ = smp.shape[0]
    t = (smp.mean(axis=0) - exp) / (smp.std(axis=0, ddof=1) / np.sqrt(R_))
    return dict(t=t, m=t.size, tcrit=t_crit(R_, t.size), max_abs_t=float(np.abs(t).max()))


FAMILIES = dict(
    variance=lambda c: var_t(c['C'], c['E_var']),
    welch=lambda c: welch_t(c['Shat'], c['E_welch']),
    counts=count_t)


def _two_stage(label, kind, entropies, family):
    """The two-stage reading (card lines 430-444): stage 1 on the first
    seeds; only if it fails, stage 2 on the second; pass when stage 1
    passes, or when stage 2 passes and stage 1's sd of t lies in [0.9,
    1.15] (read as a tail false alarm of stage 1, reported first)."""
    fn = FAMILIES[family]
    camp1 = _campaign(kind, entropies[0])
    v1 = fn(camp1)
    sd1 = float(np.std(v1['t'], ddof=1))
    print(f'{label} stage 1 (SeedSequence({entropies[0]})): max|t| = {v1["max_abs_t"]:.4f}, '
          f't_crit = {v1["tcrit"]:.4f}, m = {v1["m"]}, sd(t) = {sd1:.3f}'
          + (f', excluded {len(v1["excluded"])} of {v1["n_tests"]}' if 'excluded' in v1 else '')
          + f'; campaign {camp1["wall"]:.1f} s')
    assert math.isclose(v1['tcrit'], t_crit(R, v1['m']), rel_tol=0.0, abs_tol=0.0)
    if v1['max_abs_t'] <= v1['tcrit']:
        return v1
    camp2 = _campaign(kind, entropies[1])
    v2 = fn(camp2)
    sd2 = float(np.std(v2['t'], ddof=1))
    print(f'{label} stage 2 (SeedSequence({entropies[1]})): max|t| = {v2["max_abs_t"]:.4f}, '
          f't_crit = {v2["tcrit"]:.4f}, m = {v2["m"]}, sd(t) = {sd2:.3f}')
    tail = v2['max_abs_t'] <= v2['tcrit'] and SD_WINDOW[0] <= sd1 <= SD_WINDOW[1]
    if tail:
        print(f'{label} READING (i): stage 1 failed, stage 2 passed, stage-1 sd(t) {sd1:.3f} '
              f'in [0.9, 1.15]: a tail false alarm of stage 1 (report it first)')
    else:
        print(f'{label} READING (ii): a defect: stop for the owner')
    assert tail, (label, v1['max_abs_t'], v1['tcrit'], sd1, v2['max_abs_t'], v2['tcrit'])
    return v2


def test_b8_variance_ba():
    """B8 (Y3) on B-A: m = 6, t_crit(6, 64) = 4.0041."""
    v = _two_stage('B8 B-A', 'BA', ENTROPY_BA, 'variance')
    assert v['m'] == 6 and round(t_crit(R, 6), 4) == 4.0041


def test_b9_welch_ba():
    """B9 (Y4) on B-A: Welch bins k = 2..305, m = 2736 with no exclusion
    (t_crit 5.6821), recomputed from the actual m."""
    assert np.array_equal(_welch_bins(), np.arange(2, 306))
    v = _two_stage('B9 B-A', 'BA', ENTROPY_BA, 'welch')
    assert v['n_tests'] == 2736
    if v['m'] == 2736:
        assert round(v['tcrit'], 4) == 5.6821


def test_b10_counts_ba():
    """B10 on B-A: counts and pass totals per class, m = 4, t_crit 3.8828;
    exactly: every pass count >= 1."""
    v = _two_stage('B10 B-A', 'BA', ENTROPY_BA, 'counts')
    assert v['m'] == 4 and round(v['tcrit'], 4) == 3.8828
    camp = _campaign('BA', ENTROPY_BA[0])
    assert all(np.all(p >= 1) for r in camp['recs'] for p in r['passes'])


# ===========================================================================
# B12 population refusals, imports, API
# ===========================================================================

def test_b12_population_refusals():
    """B12: each refusal of M1-M4 raises ValueError naming the input."""
    ok = dict(rate_per_s=RATE, area_cm2=AREA, salt_speed_cm_s=U_SALT, core_length_cm=L_CORE)
    one = [vn.SyntheticBubbleClass(0.05, 1.0)]
    with pytest.raises(ValueError, match='classes'):
        vn.synthetic_population([], **ok)
    with pytest.raises(ValueError, match='classes'):
        vn.synthetic_population([dict(diameter_cm=0.05, fraction=1.0)], **ok)
    for bad in (0.0, -0.05, float('nan'), float('inf'), True, '0.05', 1j):
        with pytest.raises(ValueError, match='diameter_cm'):
            vn.SyntheticBubbleClass(bad, 1.0)
    for bad in (0.0, -0.4, float('nan')):
        with pytest.raises(ValueError, match='fraction'):
            vn.SyntheticBubbleClass(0.05, bad)
    with pytest.raises(ValueError, match='slip_cm_s'):
        vn.SyntheticBubbleClass(0.05, 1.0, float('nan'))
    for key in ('rate_per_s', 'area_cm2', 'core_length_cm'):
        for bad in (0.0, -1.0, float('nan'), float('inf')):
            with pytest.raises(ValueError, match=key):
                vn.synthetic_population(one, **dict(ok, **{key: bad}))
    for bad in (-1.0, float('nan')):
        with pytest.raises(ValueError, match='salt_speed_cm_s'):
            vn.synthetic_population(one, **dict(ok, salt_speed_cm_s=bad))
    for key in ('viscosity_g_cm_s', 'liquid_density_g_cm3'):
        for bad in (0.0, -1.0, float('nan')):
            with pytest.raises(ValueError, match=key):
                fluid = dict(liquid_density_g_cm3=RHO_L, viscosity_g_cm_s=MU)
                fluid[key] = bad
                vn.synthetic_population(one, slip='stokes', **ok, **fluid)
    with pytest.raises(ValueError, match='gas_density_g_cm3'):
        vn.synthetic_population(one, gas_density_g_cm3=-0.1, **ok)
    # fractions off by more than 1e-12 (never renormalized)
    for frac in ((0.6, 0.3), (0.6, 0.4 + 1e-10), (0.6, 0.4 + 1e-9), (0.7, 0.4)):
        with pytest.raises(ValueError, match='fractions'):
            vn.synthetic_population(classes(frac=frac, slips=(None, None)), **ok)
    for key, bad in (('slip', 'drift'), ('form', 'ellipsoid'), ('orientation', 'sideways'),
                     ('loop_law', 'lognormal')):
        with pytest.raises(ValueError, match=key):
            vn.synthetic_population(one, **dict(ok, **{key: bad}))
    for q in (1.0, -0.25, 1.25, float('nan')):
        with pytest.raises(ValueError, match='pass_survival_probability'):
            vn.synthetic_population(one, pass_survival_probability=q, loop_time_s=LOOP, **ok)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_population(one, pass_survival_probability=0.5, **ok)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_population(one, pass_survival_probability=0.5, loop_time_s=-1.0, **ok)
    with pytest.raises(ValueError, match='loop_time_s'):
        vn.synthetic_population(one, pass_survival_probability=0.5, loop_time_s=0.0,
                                loop_law='gamma', loop_stages=4, **ok)
    with pytest.raises(ValueError, match='loop_stages'):
        vn.synthetic_population(one, pass_survival_probability=0.5, loop_time_s=LOOP,
                                loop_law='gamma', **ok)
    with pytest.raises(ValueError, match='loop_stages'):
        vn.synthetic_population(one, pass_survival_probability=0.5, loop_time_s=LOOP,
                                loop_law='gamma', loop_stages=0, **ok)
    # accepted: q = 0 ignores the loop time (recorded None); exact fractions
    p0 = vn.synthetic_population(one, pass_survival_probability=0.0, loop_time_s=LOOP, **ok)
    assert p0.loop_time_s is None and p0.T_c is None
    assert vn.synthetic_population(classes(frac=(0.6, 0.4), slips=(None, None)), **ok)


def test_b12_fresh_import_loads_no_solver():
    """B12 (B.3): a fresh interpreter's `import msrnoise.void_noise` loads
    none of flowing, noise_sim, noise_field, modal, feedback, time_domain,
    inverse, fv2d."""
    code = (
        'import sys\n'
        'import msrnoise.void_noise\n'
        'bad = ("msrnoise.flowing", "msrnoise.noise_sim", "msrnoise.noise_field",\n'
        '       "msrnoise.modal", "msrnoise.feedback", "msrnoise.time_domain",\n'
        '       "msrnoise.inverse", "msrnoise.fv2d")\n'
        'found = sorted(m for m in sys.modules if m in bad or m.startswith("msrnoise.inverse."))\n'
        'print("OK" if not found else "FOUND " + repr(found))\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          env=env, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == 'OK', proc.stdout


def test_api_names_and_conventions():
    """F item 1: the public names and constants; conventions() carries the
    synthetic definitions; the population is frozen."""
    names = ('SyntheticBubbleClass', 'synthetic_population', 'synthetic_form_factor',
             'synthetic_recirculation_gain', 'synthetic_class_weights',
             'slab_synthetic_class_transfers', 'synthetic_bubble_csd',
             'synthetic_bubble_train', 'GRAVITY_CM_S2', 'RE_MAX', 'SYNTHETIC_SLIP_LAWS',
             'SYNTHETIC_FORMS', 'SYNTHETIC_ORIENTATIONS')
    for n in names:
        assert n in vn.__all__ and hasattr(vn, n), n
    assert vn.GRAVITY_CM_S2 == 980.665 and vn.RE_MAX == 1.0
    assert vn.SYNTHETIC_SLIP_LAWS == ('none', 'table', 'stokes', 'hadamard')
    assert vn.SYNTHETIC_FORMS == ('point', 'sphere')
    assert vn.SYNTHETIC_ORIENTATIONS == ('up', 'down')
    c = vn.conventions()
    for k in ('synthetic', 'synthetic_population', 'synthetic_recirculation',
              'synthetic_csd', 'synthetic_records', 'synthetic_draws'):
        assert k in c, k
    pop = pop_a()
    with pytest.raises(Exception):
        pop.alpha = 1.0
    with pytest.raises(ValueError):
        pop.u_c[0] = 1.0


# ===========================================================================
# full mode: B5 and B6 on B-S, B11, POP-D, B13
# ===========================================================================

@full_only
def test_b5_bs_full():
    """B5 (full): on B-S's band, per-class transfers bitwise equal to the
    separate field_csd calls; unverified all False and exact_route_all all
    True."""
    t0 = time.perf_counter()
    f, bins, omega = band()
    tr = _check_b5(c8_cached(1024), pop_a(), omega)
    print(f'B5 B-S: unverified any {bool(tr["unverified"].any())}, exact_route_all all '
          f'{bool(tr["exact_route_all"].all())}; {time.perf_counter() - t0:.1f} s')
    assert not tr['unverified'].any()
    assert tr['exact_route_all'].all()
    # the campaign's transfers are the same
    assert np.array_equal(_transfers('BS')['H'], tr['H'])


@full_only
def test_b6a_factor_route_1024_full():
    """B6 (a) (full): at the 14 omegas of OMEGA_Q_RAD_S on 1024 cells, e <=
    1e-9 per omega; (b) part 1: the factor-route S_y passes check_csd at
    each."""
    S = _b6a(1024, OMEGA_14)
    spectra.check_csd(S, 'S_y')


@full_only
def test_b6b_check_csd_every_band_bin_bs():
    """B6 (b) (full): synthetic_bubble_csd's S_y passes spectra.check_csd at
    every band bin of B-S; exactly Hermitian."""
    tf = _transfers('BS')
    f, bins, omega = band()
    S = vn.synthetic_bubble_csd(tf['H'], tf['pop'], omega)['S_y']
    spectra.check_csd(S, 'S_y B-S')
    _assert_exact_hermitian(S)
    assert _e(S, tf['S']) <= 1e-13


@full_only
def test_b11_variance_bs():
    """B11: B8 on B-S."""
    v = _two_stage('B11 B8 B-S', 'BS', ENTROPY_BS, 'variance')
    assert v['m'] == 6


@full_only
def test_b11_welch_bs():
    """B11: B9 on B-S (m recomputed)."""
    v = _two_stage('B11 B9 B-S', 'BS', ENTROPY_BS, 'welch')
    assert v['n_tests'] == 2736


@full_only
def test_b11_counts_bs():
    """B11: B10 on B-S."""
    v = _two_stage('B11 B10 B-S', 'BS', ENTROPY_BS, 'counts')
    assert v['m'] == 4


@full_only
def test_b11_records_bs_identities():
    """B7 on B-S's records (opt-in): identities and regeneration; the
    unverified mask passed is the transfers' OR (all False)."""
    camp = _campaign('BS', ENTROPY_BS[0])
    assert all(r['flags']['n_unverified'] == 0 for r in camp['recs'])
    _check_b7(camp, 'B7 B-S')


@full_only
def test_popd_variance():
    """POP-D: B8 with the gamma loop (n = 4)."""
    _two_stage('POP-D B8', 'BD', ENTROPY_POPD, 'variance')


@full_only
def test_popd_welch():
    """POP-D: B9 with the gamma loop."""
    _two_stage('POP-D B9', 'BD', ENTROPY_POPD, 'welch')


@full_only
def test_popd_counts():
    """POP-D: B10 with the gamma loop; the transit draws' seed mean against
    loop_time_s per class is reported."""
    _two_stage('POP-D B10', 'BD', ENTROPY_POPD, 'counts')
    camp = _campaign('BD', ENTROPY_POPD[0])
    g = np.concatenate([r['loop_transits_s'][c] for r in camp['recs'] for c in range(2)])
    print(f'POP-D loop transits: {g.size} draws, mean {g.mean():.5f} s (8.0), var '
          f'{g.var():.5f} s^2 (16.0)')


@full_only
def test_popd_b7prime_all_records():
    """B7' (full): every POP-D stage-1 record."""
    _check_b7(_campaign('BD', ENTROPY_POPD[0]), "B7' POP-D")


