"""Linear time-domain solver tests:
D-1, U-1, I-1, L-1, L-1', L-2, R-1.

Independent constructions (written here, never imported from time_domain):
* K_disc built from flowing.coupled_block / noise_sim.kernel pieces with the
  CN warped frequency omega' = (2/dt) tan(omega dt/2), loop at true omega;
* L(omega) built from transport.loop_transfer;
* A0 compared bit for bit with coupled_block(..., 0.0, None, ...).

The default run judges every criterion at 0.1 and 1 rad/s. With
MSRNOISE_TD_FULL=1 it also runs 10 rad/s and the N=512 order nodes
(L-1's ratio). Those nodes are the ones past the specified 180 s budget.

Rules of judgment:
1. A fixture whose 64-cell FV has k > 1 is slightly supercritical, so its
   time-domain response grows. I-1 and L-1 (and L-1's order rule) judge it
   on ``base='fv_critical'``; K_disc and K_ns are built from the rebuilt
   system. Its base-``system`` values are recorded beside them (junit
   properties), not judged. Every flowing fixture has k > 1 at 64 cells
   (k - 1 >= 7.06e-6); tS (stagnant, k = 1 exactly) stays on base
   ``system``. Each node records k and the base.
2. L-2 is judged on 256 cells for tN 1-G, tN 2-G and tZ and on 64 for tS,
   bound 2e-2, with the FV's own error recorded beside it.
3. I-1's K_TD is the test's own fit of the run's window samples: the basis
   of the solver's fit plus one (-1)^k column for Crank-Nicolson's undamped
   stiff mode (every fixture and base; bound 1e-6). The column's amplitude
   and the solver's own (no-column) I-1 error are recorded, not judged.
The base-system values of rule 1 are computed with MSRNOISE_TD_FULL=1 only,
and the default nodes past the 180 s budget (the reference machine's times)
run behind it too (``_DEFAULT_SKIP``).

The sine start is checked by a synthetic fit and by a linearized tS run
against noise_sim.kernel (L-1's bound), and R-1 refuses a non-finite omega.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from msrnoise import analytical, flowing, mesh, noise_sim as ns, operators
from msrnoise import time_domain as td
from msrnoise import transport

# Materials (the specified fixed test configurations)
MED_1G = dict(D=1.0, v=2.2e+5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=20.0)
PRE_1G = [{'beta': 0.0064, 'lambda': 0.0784}]
MED_2G = dict(D=[1.45, 0.85], v=[1.8e+7, 4.0e+5],
              sigma_a=[2.0e-3, 1.73e-2], nu_sigma_f=[1.0e-3, 2.02e-2],
              u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
              chi_prompt=[1.0, 0.0])
PRE_2G = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
BAND = (0.1, 1e3)


def _full() -> bool:
    return os.environ.get('MSRNOISE_TD_FULL', '0') == '1'


def _gate_heavy(omega, *, order=False):
    """10 rad/s and the N=512 order nodes sit behind MSRNOISE_TD_FULL."""
    if _full():
        return
    if order or float(omega) == 10.0:
        pytest.skip('10 rad/s and the N=512 order nodes are behind '
                    'MSRNOISE_TD_FULL')


# Budget of the default run (180 s for this module and the nonlinear one
# together, on the reference machine with 6 threads). The (fixture, omega) sets
# listed here run their I-1, L-1 and L-1' nodes with MSRNOISE_TD_FULL=1 only
# (the three share the five gain runs, so they move together). It is the
# slowest set of this module (12.8 s). The nonlinear module's
# ``_N1_DEFAULT_SKIP`` holds the N-1 nodes behind the variable.
_DEFAULT_SKIP = {('tN_2g', 1.0)}


def _gate_budget(system_name, omega):
    if _full():
        return
    if (system_name, float(omega)) in _DEFAULT_SKIP:
        pytest.skip(f'{system_name} at {omega} rad/s is behind '
                    'MSRNOISE_TD_FULL (default-leg budget)')


def _relmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def _ns_kernel(system, mode, detectors, omega):
    """noise_sim.kernel on a scalar omega, returning a (D,) response."""
    return ns.kernel(system, [mode], detectors,
                     np.array([float(omega)], dtype=float))['K'][0, :, 0]


def _tN_1g(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_1G, PRE_1G, 8.0, 1.0,
                             verified_band_rad_s=BAND)


def _tN_2g(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_2G, PRE_2G, 8.0, 1.0,
                             verified_band_rad_s=BAND)


def _tZ(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_1G, PRE_1G, 2.0, 0.9,
                             verified_band_rad_s=BAND,
                             left='zero_flux', right='reflecting')


def _tO(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_1G, PRE_1G, None, 1.0,
                             verified_band_rad_s=BAND)


def _t0(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_1G, PRE_1G, 0.0, 0.5,
                             verified_band_rad_s=BAND)


def _tS(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.stagnant_system(m, dict(MED_1G, u=0.0), PRE_1G,
                              verified_band_rad_s=BAND)


@pytest.fixture
def tN_1g():
    return _tN_1g()


@pytest.fixture
def tN_2g():
    return _tN_2g()


@pytest.fixture
def tZ():
    return _tZ()


@pytest.fixture
def tO():
    return _tO()


@pytest.fixture
def t0():
    return _t0()


@pytest.fixture
def tS():
    return _tS()


# ---------------------------------------------------------------------------
# mode and detector factories
# ---------------------------------------------------------------------------
def _uniform_absorption():
    return ns.absorption_mode('A_uniform', shape=ns.uniform(), groups=0,
                              unit=ns.RELATIVE)


def _uniform_fission(group=0):
    return ns.fission_mode('F_uniform', shape=ns.uniform(), groups=group,
                           unit=ns.RELATIVE)


def _advected_absorption():
    return ns.absorption_mode('A_advected', shape=ns.advected(), groups=0,
                              unit=ns.RELATIVE)


def _window_absorption():
    return ns.absorption_mode('A_window', shape=ns.window(40.0, 60.0),
                              groups=0, unit='1/cm')


def _uniform_source():
    return ns.source_mode('S_uniform', shape=ns.uniform(), groups=0)


def _test_modes(system):
    """The specified test modes on a given system."""
    modes = [_uniform_absorption(), _uniform_fission(0), _advected_absorption(),
             _window_absorption(), _uniform_source()]
    if system.G == 2:
        modes[1] = _uniform_fission(1)
    if system.kind != 'flowing':
        # advected is refused on stagnant systems (tested in R-1)
        modes = [m for m in modes if not m.advected]
    return modes


def _uniform_absolute_detectors(system):
    return [ns.Detector(f'abs_g{g}', kind='uniform', groups=g,
                        normalization='absolute')
            for g in range(system.G)]


def _window_own_detectors():
    return [ns.Detector('own_up', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                        groups=0, normalization='own'),
            ns.Detector('own_down', kind='window', x_lo_cm=75.0, x_hi_cm=100.0,
                        groups=0, normalization='own'),
            ns.Detector('own_point', kind='point', x_cm=50.0, groups=0,
                        normalization='own')]


def _all_detectors(system):
    return _uniform_absolute_detectors(system) + _window_own_detectors()


# ---------------------------------------------------------------------------
# independent K_disc construction
# ---------------------------------------------------------------------------
def _full_state_forcing(system, mode, omega):
    """B(omega) as a flat complex vector in the block layout."""
    b_n, b_C = mode.forcing(system, omega)
    b_C = np.zeros((system.C, system.n)) if b_C is None else np.asarray(b_C)
    return np.concatenate([np.asarray(b_n, dtype=complex).ravel(),
                           np.asarray(b_C, dtype=complex).ravel()])


def _loop_matrix(system):
    """L(omega): built independently from transport.loop_transfer."""
    N = system.n * (system.G + system.C)
    if system.loop_time_s is None:
        return sp.csc_matrix((N, N))
    u = system.u
    rates0 = u / system.mesh.cell_widths[0]
    rows, cols, vals = [], [], []
    for i, p in enumerate(system.precursors):
        h = transport.loop_transfer(0.0, float(p['lambda']),
                                    float(system.loop_time_s),
                                    float(system.return_fraction))
        # h at 0.0 is r*exp(-lambda*tau); the L(omega) value adds exp(-i omega tau)
        rows.append((system.G + i) * system.n)
        cols.append((system.G + i) * system.n + system.n - 1)
        vals.append(-rates0 * h)
    return sp.csc_matrix((np.asarray(vals, dtype=complex),
                          (np.asarray(rows, dtype=np.int64),
                           np.asarray(cols, dtype=np.int64))),
                         shape=(N, N)).tocsc()


def _L_at_omega(system, omega):
    """L(omega) with the true omega phase."""
    N = system.n * (system.G + system.C)
    if system.loop_time_s is None:
        return sp.csc_matrix((N, N))
    u = system.u
    rates0 = u / system.mesh.cell_widths[0]
    rows, cols, vals = [], [], []
    for i, p in enumerate(system.precursors):
        h = transport.loop_transfer(omega, float(p['lambda']),
                                    float(system.loop_time_s),
                                    float(system.return_fraction))
        rows.append((system.G + i) * system.n)
        cols.append((system.G + i) * system.n + system.n - 1)
        vals.append(-rates0 * h)
    return sp.csc_matrix((np.asarray(vals, dtype=complex),
                          (np.asarray(rows, dtype=np.int64),
                           np.asarray(cols, dtype=np.int64))),
                         shape=(N, N)).tocsc()


def _A0_independent(system):
    """A0 from the block at omega=0, open inlet (canonicalized real csc)."""
    if system.kind == 'flowing':
        a = flowing.coupled_block(system.mesh, system.medium,
                                  list(system.precursors), 0.0, None, 1.0,
                                  left=system.faces[0], right=system.faces[1])
    else:
        a = operators.noise_block(system.mesh, system.medium,
                                  list(system.precursors), 0.0)
    a = a.tocsc()
    data = np.asarray(a.data, dtype=complex)
    assert np.all(data.imag == 0), 'A0 must be exactly real'
    return sp.csc_matrix((data.real.copy(), a.indices.copy(), a.indptr.copy()),
                         shape=a.shape)


def _mass_matrix(system):
    """M diagonal: 1/v_g on neutron rows, 1 on precursor rows."""
    n, G, C = system.n, system.G, system.C
    if system.kind == 'flowing':
        p = flowing._group_arrays(system.medium)
        m = np.concatenate([np.repeat(1.0 / p['v'][g], n) for g in range(G)]
                           + [np.ones(n * C)])
    else:
        m = np.concatenate([np.repeat(1.0 / system.medium['v'], n),
                            np.ones(n * C)])
    return sp.diags(m, 0, format='csc')


def _discrete_kernel_flowing(system, mode, detectors, omega, dt):
    """K_disc for flowing systems (loop at true omega, core warped)."""
    wp = (2.0 / dt) * math.tan(omega * dt / 2.0)
    A0 = _A0_independent(system)
    M = _mass_matrix(system)
    left = (A0 + _L_at_omega(system, omega)
            + 1j * wp * sp.diags(M.diagonal(), 0, format='csc')).tocsc()
    b = _full_state_forcing(system, mode, omega)
    x = splu(left).solve(b)
    nG = system.n * system.G
    dphi = x[:nG].reshape(system.G, system.n)
    y0 = np.array([d.steady(system) for d in detectors])
    K = np.array([d.apply(system, dphi, omega, y0[j])
                  for j, d in enumerate(detectors)])
    return K


def _discrete_kernel_stagnant_or_open(system, mode, detectors, omega, dt):
    """K_disc = noise_sim.kernel at the warped omega'."""
    wp = (2.0 / dt) * math.tan(omega * dt / 2.0)
    return _ns_kernel(system, mode, detectors, wp)


def _discrete_kernel(system, mode, detectors, omega, dt):
    """The reference transfer. A flowing system, open inlet included, is the warped
    operator applied to B at the true omega. ``noise_sim.kernel`` at the
    warped frequency equals that operator when B does not depend on omega;
    an advected shape is a different B at the warped frequency, so the
    identity keeps the operator. A stagnant system has no loop and no
    advected shape, and the kernel at the warped frequency is the operator.
    """
    if system.kind == 'flowing':
        return _discrete_kernel_flowing(system, mode, detectors, omega, dt)
    return _discrete_kernel_stagnant_or_open(system, mode, detectors, omega, dt)


_FLOOR = {}


def _pair_floor(system, mode, detectors):
    """Per-detector max |K_disc| over 0.1, 1 and 10 rad/s (I-1)."""
    key = (_system_key(system), mode.name, tuple(d.name for d in detectors))
    hit = _FLOOR.get(key)
    if hit is None:
        tds = td.from_noise_system(system)
        acc = None
        for w in (0.1, 1.0, 10.0):
            dt = td.step_size(tds, w, N=256)
            mag = np.abs(_discrete_kernel(system, mode, detectors, w, dt))
            acc = mag if acc is None else np.maximum(acc, mag)
        hit = acc
        _FLOOR[key] = hit
    return hit


# ---------------------------------------------------------------------------
# D-1 Decomposition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('factory_name', ['tN_1g', 'tN_2g', 'tZ', 't0'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_D1_decomposition(factory_name, omega, request):
    """A(omega) == A0 + i omega M + L(omega) to 4 eps, and A0 is bit for
    bit the block at omega=0 open inlet with zero imaginary part."""
    system = request.getfixturevalue(factory_name)
    tds = td.from_noise_system(system)
    A_omega = flowing.coupled_block(system.mesh, system.medium,
                                    list(system.precursors), omega,
                                    system.loop_time_s,
                                    system.return_fraction,
                                    left=system.faces[0],
                                    right=system.faces[1]).tocsc()
    A0_test = _A0_independent(system)
    M_test = _mass_matrix(system)
    L_test = _L_at_omega(system, omega)
    recon = (A0_test + 1j * omega * sp.diags(M_test.diagonal(), 0,
                                             format='csc')
             + L_test).tocsc()
    denom = np.abs(A_omega.toarray()).max()
    err = np.abs(recon.toarray() - A_omega.toarray()).max()
    eps = np.finfo(float).eps
    assert err <= 4 * eps * denom, f'D-1 err={err:.3e} denom={denom:.3e}'

    # A0 from TimeDomainSystem equals the independent A0 bit for bit
    a0_tds = tds.A0.toarray()
    a0_ind = A0_test.toarray()
    assert a0_tds.shape == a0_ind.shape
    assert a0_tds.dtype == float and a0_ind.dtype == float
    assert np.array_equal(a0_tds, a0_ind), 'A0 not bit-for-bit equal'


# ---------------------------------------------------------------------------
# The step and settle rule
# ---------------------------------------------------------------------------
def _t40():
    """The 40 s loop of the shipped t1_loop_delay_1g case on the test mesh,
    where the loop and transit dominate the circuit time (the step and settle rule: 900 s)."""
    m = mesh.slab_1d(100.0, 64)
    return ns.flowing_system(m, MED_1G, PRE_1G, 40.0, 1.0,
                             verified_band_rad_s=BAND)


@pytest.fixture
def t40():
    return _t40()


# The specified settle values where 20 T_c binds (omega = 1 and 10 rad/s):
# 260 s (8 s loop: 20 (8 + 100/20)), 900 s (40 s loop: 20 (40 + 5)),
# 255.1 s (stagnant: 20/0.0784); tZ, tO and t0 are bound by 1/lambda too.
_SETTLE_PINS = {'tN_1g': 260.0, 'tN_2g': 260.0, 't40': 900.0,
                   'tS': 20.0 / 0.0784, 'tZ': 20.0 / 0.0784,
                   'tO': 20.0 / 0.0784, 't0': 20.0 / 0.0784}


@pytest.mark.parametrize('system_name',
                         ['tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS', 't40'])
def test_step_and_settle(system_name, request):
    """step_size and settle_time follow the step and settle rule, built here: T = 2 pi/omega,
    dt = T/N, or tau/m with m = ceil(tau/(T/N)) on a closed loop with
    tau > 0; t_s = max(10 T, 20 T_c), T_c = max(tau + L/u, 1/lambda_min)
    (closed loop, tau = 0 included), max(L/u, 1/lambda_min) (open inlet),
    1/lambda_min (stagnant). The specified settle values are pinned where
    20 T_c binds."""
    system = request.getfixturevalue(system_name)
    tds = td.from_noise_system(system)
    lam_min = min(float(p['lambda']) for p in system.precursors)
    if system.kind == 'stagnant':
        T_c = 1.0 / lam_min
    else:
        transit = float(system.mesh.length) / float(system.u)
        tau = system.loop_time_s
        T_c = max((0.0 if tau is None else float(tau)) + transit,
                  1.0 / lam_min)
    for omega in (0.1, 1.0, 10.0):
        T = 2.0 * math.pi / omega
        for N in (256, 512):
            dt_max = T / N
            tau = system.loop_time_s if system.kind == 'flowing' else None
            if tau is not None and tau > 0:
                dt_ref = tau / math.ceil(tau / dt_max)
            else:
                dt_ref = dt_max
            dt = td.step_size(tds, omega, N=N)
            assert abs(dt - dt_ref) <= 4e-16 * dt_ref, (
                f'step rule dt {system_name} {omega} N={N}: {dt!r} vs {dt_ref!r}')
        t_s = td.settle_time(tds, omega)
        ref = max(10.0 * T, 20.0 * T_c)
        assert abs(t_s - ref) <= 1e-14 * ref, (
            f'settle rule t_s {system_name} @ {omega}: {t_s!r} vs {ref!r}')
        if omega >= 1.0:
            pin = _SETTLE_PINS[system_name]
            assert abs(t_s - pin) <= 1e-12 * pin, (
                f'settle rule t_s {system_name} @ {omega}: {t_s!r}, pin {pin!r}')


# ---------------------------------------------------------------------------
# U-1 Forcing
# ---------------------------------------------------------------------------
def _solver_forcing(system, mode, omega, amplitude, start, t):
    """-dA(t) x0 + q(t) as integrate samples it (U-1)."""
    tds = td.from_noise_system(system)
    plan, _ = td._plan(tds, mode, td.Sinusoid(omega, amplitude, start))
    dsa, dnu, q = td._plan_signals(plan, t, tds.G, tds.n)
    return td._deviation_forcing(tds, dsa, dnu, q)


@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS'])
def test_U1_forcing_cos_and_sin(system_name, request):
    """The solver forcing equals A Re(phase B exp(i omega t)) at 17 times.

    phase is 1 for the cosine start and -i for the sine start. B is
    Mode.forcing, built here, not taken from the solver.
    """
    system = request.getfixturevalue(system_name)
    omega = 1.0
    T = 2.0 * math.pi / omega
    amplitude = 0.05
    for mode in _test_modes(system):
        if mode.advected and system.kind != 'flowing':
            continue
        B = _full_state_forcing(system, mode, omega)
        scale = float(np.abs(amplitude * B).max())
        denom = scale if scale > 0.0 else 1.0
        for start, phase in (('cos', 1.0 + 0.0j), ('sin', -1.0j)):
            for j in range(17):
                t = j * T / 16.0
                f = _solver_forcing(system, mode, omega, amplitude, start, t)
                s = phase * np.exp(1j * omega * t)
                f_ref = amplitude * (B.real * s.real - B.imag * s.imag)
                err = float(np.abs(f - f_ref).max())
                assert err <= 1e-14 * denom, (
                    f'U-1 {mode.name} {start} t={t}: {err:.3e}')


# ---------------------------------------------------------------------------
# I-1 Discrete identity
# ---------------------------------------------------------------------------
def _bytes(v) -> bytes:
    return np.ascontiguousarray(np.asarray(v, dtype=float)).tobytes()


def _system_key(system):
    med = system.medium
    return (system.kind, system.n, float(system.mesh.length),
            system.loop_time_s, system.faces,
            _bytes(system.phi0), _bytes(med['D']), _bytes(med['v']),
            _bytes(med['sigma_a']), _bytes(med['nu_sigma_f']))


_GAIN = {}


def _run_cached(key, tds, mode, detectors, omega, N):
    """One linearized cos-start CN gain run at amplitude 1, kept as its
    solver gain K and the window samples (t, y) with dt, so that I-1's own
    fit and L-1 share one run."""
    hit = _GAIN.get(key)
    if hit is None:
        g = td.gain(tds, mode, detectors, omega, 1.0, N=N, linear=True,
                    start='cos', scheme='cn')
        hit = dict(K=np.asarray(g['K']), t=np.asarray(g['t'], dtype=float),
                   y=np.asarray(g['y'], dtype=float), dt=float(g['dt']))
        _GAIN[key] = hit
    return hit


def _run_td(system, mode, detectors, omega, N=256):
    """The run on base system. Repeated criteria share one run."""
    key = (_system_key(system), mode.name, float(omega), int(N),
           tuple(d.name for d in detectors))
    tds = None if key in _GAIN else td.from_noise_system(system)
    return _run_cached(key, tds, mode, detectors, omega, N)


def _run_on(tds, mode, detectors, omega, N=256):
    """The run of an already built TimeDomainSystem (L-1', fv_critical)."""
    key = ('built', tds.base, float(tds.k_fv), _system_key(tds.noise_system),
           mode.name, float(omega), int(N), tuple(d.name for d in detectors))
    return _run_cached(key, tds, mode, detectors, omega, N)


def _K_td(system, mode, detectors, omega, N=256):
    """Linearized solver gain (stepped and fitted by the stepping and fit rule) on base system."""
    return _run_td(system, mode, detectors, omega, N=N)['K']


def _K_on(tds, mode, detectors, omega, N=256):
    """Linearized solver gain (stepped and fitted by the stepping and fit rule) of an already built system (L-1')."""
    return _run_on(tds, mode, detectors, omega, N=N)['K']


def _fit_with_alternating(t, y, omega, dt):
    """I-1's own fit: the basis of the solver's fit [cos(omega t), sin(omega t),
    P_0..P_3(tau)] plus one column (-1)^k, k = t/dt the step index, which carries
    Crank-Nicolson's undamped stiff mode. Written here, not taken from time_domain. Cos
    start, amplitude 1: K = a - i b. Returns K (D,) and the (-1)^k coefficients (D,)."""
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    tau = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
    k = np.rint(t / dt)
    assert np.all(np.abs(t / dt - k) <= 1e-6), 'window samples off the steps'
    alt = np.where(k % 2 == 0, 1.0, -1.0)
    A = np.column_stack([np.cos(omega * t), np.sin(omega * t),
                         np.ones_like(tau), tau, 0.5 * (3.0 * tau**2 - 1.0),
                         0.5 * (5.0 * tau**3 - 3.0 * tau), alt])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0] - 1j * coef[1], coef[6]


# ---------------------------------------------------------------------------
# Rule 1: the base on which I-1 and L-1 are judged
# ---------------------------------------------------------------------------
# Pinned per fixture (decisions per configuration, far from the
# boundary): the rule "64-cell FV k > 1 -> fv_critical" is re-checked on
# every judged node, with k - 1 at least K_EXCESS_MIN from 1 (the smallest
# measured excess is 7.06e-6, tN_2g; reference machine, native kernel).
JUDGED_BASE = {'tN_1g': 'fv_critical', 'tN_2g': 'fv_critical',
               'tZ': 'fv_critical', 'tO': 'fv_critical', 't0': 'fv_critical',
               'tS': 'system'}
K_EXCESS_MIN = 1e-6

_TDS_FV = {}


def _fv_critical(system):
    """from_noise_system(system, base='fv_critical'), one build per system."""
    key = _system_key(system)
    hit = _TDS_FV.get(key)
    if hit is None:
        hit = td.from_noise_system(system, base='fv_critical')
        _TDS_FV[key] = hit
    return hit


def _judged_base(system_name, system, record_property):
    """(base, TimeDomainSystem, NoiseSystem) on which I-1 and L-1 are judged.

    k is read from fv_critical's rebuild and recorded with the base. A
    fixture pinned to fv_critical must have k - 1 >= K_EXCESS_MIN; one
    pinned to system must have k <= 1 (tS: exactly 1)."""
    tds_fv = _fv_critical(system)
    k = float(tds_fv.k_fv)
    base = JUDGED_BASE[system_name]
    record_property('k_fv_64', repr(k))
    record_property('base_judged', base)
    if base == 'fv_critical':
        assert tds_fv.base == 'fv_critical' and k - 1.0 >= K_EXCESS_MIN, (
            f'{system_name}: pinned to fv_critical but k = {k!r} '
            f'(base {tds_fv.base})')
        return base, tds_fv, tds_fv.noise_system
    assert k <= 1.0, f'{system_name}: pinned to system but k = {k!r}'
    return base, td.from_noise_system(system), system


def _run_of_record(base, tds, system, mode, detectors, omega, N=256):
    """The linearized run on the judged base (shares the gain caches)."""
    if base == 'system':
        return _run_td(system, mode, detectors, omega, N=N)
    return _run_on(tds, mode, detectors, omega, N=N)


def _gain_of_record(base, tds, system, mode, detectors, omega, N=256):
    """The linearized solver gain (stepped and fitted by the stepping and fit rule) on the judged base."""
    return _run_of_record(base, tds, system, mode, detectors, omega, N=N)['K']


def _i1_error(system, K_td, mode, detectors, omega, dt):
    """I-1 relative error on one system, or None when no pair is judged
    (pairs below 1e-9 of their own maximum over the three frequencies are
    reported, not judged; I-1)."""
    K_disc = _discrete_kernel(system, mode, detectors, omega, dt)
    floor = _pair_floor(system, mode, detectors)
    judge = np.abs(K_disc) >= 1e-9 * np.maximum(floor, 1e-300)
    if not np.any(judge):
        return None
    return float(np.abs(K_td[judge] - K_disc[judge]).max()
                 / np.abs(K_disc[judge]).max())


@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_I1_discrete_identity(system_name, omega, request, record_property):
    """Linearized CN gain equals the independently-built K_disc.

    Judged on the chosen base (rule 1: fv_critical where the 64-cell
    FV has k > 1, K_disc from the rebuilt system), with K_TD from I-1's own
    fit of the run's window samples, the stepping and fit rule basis plus a (-1)^k column
    (every fixture and base). Recorded beside it,
    not judged: the (-1)^k amplitude, max |c| over detectors / max |K|;
    the error of the solver's own fitted gain (no column); and, with
    MSRNOISE_TD_FULL=1 only, the base-system value."""
    _gate_heavy(omega)
    _gate_budget(system_name, omega)
    system = request.getfixturevalue(system_name)
    base, tds_j, sys_j = _judged_base(system_name, system, record_property)
    dt = td.step_size(tds_j, omega, N=256)
    detectors = _all_detectors(system)
    failures = []
    alt_max = 0.0
    for mode in _test_modes(system):
        if mode.advected and system.kind != 'flowing':
            continue
        run = _run_of_record(base, tds_j, sys_j, mode, detectors, omega)
        assert run['dt'] == dt
        K_j, c_alt = _fit_with_alternating(run['t'], run['y'], omega, dt)
        alt_rel = float(np.abs(c_alt).max() / np.abs(K_j).max())
        alt_max = max(alt_max, alt_rel)
        record_property(f'I1_alt_amp_rel[{mode.name}]', f'{alt_rel:.4e}')
        err = _i1_error(sys_j, K_j, mode, detectors, omega, dt)
        err_old = _i1_error(sys_j, run['K'], mode, detectors, omega, dt)
        record_property(f'I1[{mode.name}]', 'not judged' if err is None
                        else f'{err:.4e}')
        record_property(f'I1_nocolumn_reported[{mode.name}]',
                        'not judged' if err_old is None else f'{err_old:.4e}')
        line = f'{mode.name}: {base} ' + ('not judged' if err is None
                                          else f'{err:.3e}')
        line += ', no column (reported) ' + ('-' if err_old is None
                                             else f'{err_old:.3e}')
        if base != 'system' and _full():
            run_s = _run_td(system, mode, detectors, omega, N=256)
            K_s, _ = _fit_with_alternating(run_s['t'], run_s['y'], omega, dt)
            err_sys = _i1_error(system, K_s, mode, detectors, omega, dt)
            record_property(f'I1_system_reported[{mode.name}]',
                            'not judged' if err_sys is None
                            else f'{err_sys:.4e}')
            line += ', system (reported) ' + ('-' if err_sys is None
                                              else f'{err_sys:.3e}')
        if err is not None and err > 1e-6:
            failures.append(line)
    record_property('I1_alt_amp_rel_max', f'{alt_max:.4e}')
    assert not failures, f'I-1 failed @ {omega}: ' + '; '.join(failures)


# ---------------------------------------------------------------------------
# L-1 Linear limit against noise_sim.kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_L1_linear_limit(system_name, omega, request, record_property):
    """Time-domain gain matches noise_sim.kernel at true omega to 2e-4.

    Judged on the chosen base (rule 1: fv_critical where the 64-cell
    FV has k > 1, against noise_sim.kernel of the rebuilt system); on such a
    fixture the base-system value is recorded beside it, not judged, with
    MSRNOISE_TD_FULL=1 only."""
    _gate_heavy(omega)
    _gate_budget(system_name, omega)
    system = request.getfixturevalue(system_name)
    base, tds_j, sys_j = _judged_base(system_name, system, record_property)
    detectors = _all_detectors(system)
    failures = []
    for mode in _test_modes(system):
        if mode.advected and system.kind != 'flowing':
            continue
        K_j = _gain_of_record(base, tds_j, sys_j, mode, detectors, omega)
        K_ns = _ns_kernel(sys_j, mode, detectors, omega)
        if np.abs(K_ns).max() == 0:
            continue
        err = _relmax(K_j, K_ns)
        record_property(f'L1[{mode.name}]', f'{err:.4e}')
        line = f'{mode.name}: {base} {err:.3e}'
        if base != 'system' and _full():
            K_sys = _K_td(system, mode, detectors, omega, N=256)
            err_sys = _relmax(K_sys, _ns_kernel(system, mode, detectors,
                                                omega))
            record_property(f'L1_system_reported[{mode.name}]',
                            f'{err_sys:.4e}')
            line += f', system (reported) {err_sys:.3e}'
        if err > 2e-4:
            failures.append(line)
    assert not failures, f'L-1 N=256 failed @ {omega}: ' + '; '.join(failures)


@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_L1_order(system_name, omega, request, record_property):
    """CN order: e_256/e_512 in [3.5, 4.5] when e_512 >= 10 * e_I1, on the
    chosen base (rule 1)."""
    _gate_heavy(omega, order=True)
    system = request.getfixturevalue(system_name)
    base, tds_j, sys_j = _judged_base(system_name, system, record_property)
    detectors = _all_detectors(system)
    dt256 = td.step_size(tds_j, omega, N=256)
    for mode in _test_modes(system):
        if mode.advected and system.kind != 'flowing':
            continue
        K_ns = _ns_kernel(sys_j, mode, detectors, omega)
        K256 = _gain_of_record(base, tds_j, sys_j, mode, detectors, omega,
                               N=256)
        K512 = _gain_of_record(base, tds_j, sys_j, mode, detectors, omega,
                               N=512)
        scale = np.abs(K_ns).max()
        if scale == 0:
            continue
        e256 = _relmax(K256, K_ns)
        e512 = _relmax(K512, K_ns)
        # e_I1 is measured by the discrete-kernel identity at N=256
        K_disc = _discrete_kernel(sys_j, mode, detectors, omega, dt256)
        eI1 = _relmax(K256, K_disc)
        if e512 < 10 * eI1:
            record_property(f'L1_order[{mode.name}]',
                            'order below resolution')
            continue
        ratio = e256 / e512 if e512 > 0 else float('inf')
        record_property(f'L1_order[{mode.name}]', f'{ratio:.4f}')
        assert 3.5 <= ratio <= 4.5, \
            f'L-1 order failed {mode.name} @ {omega}: ratio={ratio:.3f}'


# ---------------------------------------------------------------------------
# L-1' fv_critical base
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_L1_prime_fv_critical(system_name, omega, request, record_property):
    """fv_critical base matches noise_sim.kernel on the rebuilt system."""
    _gate_heavy(omega)
    _gate_budget(system_name, omega)
    system = request.getfixturevalue(system_name)
    tds_fv = td.from_noise_system(system, base='fv_critical')
    record_property('abs_k_fv_minus_1', f'{abs(tds_fv.k_fv - 1.0):.6e}')
    detectors = _all_detectors(system)
    for mode in _test_modes(system):
        if mode.advected and system.kind != 'flowing':
            continue
        K_fv = _K_on(tds_fv, mode, detectors, omega, N=256)
        K_ns_fv = _ns_kernel(tds_fv.noise_system, mode, detectors, omega)
        err = _relmax(K_fv, K_ns_fv)
        assert err <= 2e-4, f"L-1' failed {mode.name} @ {omega}: {err:.3e}"

        K_ns_sys = _ns_kernel(system, mode, detectors, omega)
        diff = _relmax(K_ns_fv, K_ns_sys)
        # recorded: k_FV and the kernel difference between bases
        record_property(f'Kns_fv_vs_system[{mode.name}]', f'{diff:.4e}')
        assert tds_fv.k_fv != 1.0 or system.kind == 'stagnant'


# ---------------------------------------------------------------------------
# L-2 Against exact references
# ---------------------------------------------------------------------------
# Rule 2: the flowing L-2 fixtures on 256 cells.
L2_CELLS = {'tN_1g': 256, 'tN_2g': 256, 'tZ': 256, 'tS': 64}
_L2_FACTORY = {'tN_1g': _tN_1g, 'tN_2g': _tN_2g, 'tZ': _tZ, 'tS': _tS}


@pytest.mark.parametrize('system_name', ['tN_1g', 'tN_2g', 'tZ', 'tS'])
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_L2_exact_reference(system_name, omega, record_property):
    """Absorption 1/cm mode vs harmonic_reference_cell_averages (flowing)
    or analytical.g_uniform_1g (stagnant); base system, the mesh of
    L2_CELLS (rule 2), the FV's own error recorded beside the solver's."""
    _gate_heavy(omega)
    system = _L2_FACTORY[system_name](L2_CELLS[system_name])
    assert system.n == L2_CELLS[system_name]
    record_property('cells', system.n)
    record_property('base_judged', 'system')
    # mode: uniform absorption 1/cm on group 0
    mode = ns.absorption_mode('A_abs', shape=ns.uniform(), groups=0, unit='1/cm')
    detectors = _uniform_absolute_detectors(system)
    K_td = _K_td(system, mode, detectors, omega, N=256)
    if system.kind == 'flowing':
        # The exact reference uses delta_sigma_a = 1 (a perturbation of group 0
        # sigma_a by 1 1/cm) and returns a per-group response.
        ref = flowing.harmonic_reference_cell_averages(
            system.medium, list(system.precursors), system.mesh, omega,
            system.loop_time_s, system.return_fraction, delta_sigma_a=1.0,
            left=system.faces[0], right=system.faces[1])
        # 1-G returns (n,); wrap to (G, n) for Detector.apply
        ref = np.asarray(ref)
        if ref.ndim == 1:
            ref = ref[None, :]
        # ref is (G, n); apply detectors
        K_ex = np.array([d.apply(system, ref, omega, d.steady(system))
                         for d in detectors])
    else:
        # stagnant: closed-form transfer per unit production, phi0 uniform
        phi0 = system.phi0[0, 0]
        K_ex = analytical.g_uniform_1g(
            np.array([omega]), phi0, system.medium['v'],
            system.medium['nu_sigma_f'], list(system.precursors))[0]
        K_ex = np.full(len(detectors), K_ex)  # all uniform detectors same
    tol = 2e-2 if system.kind == 'flowing' else 2e-4
    err = _relmax(K_td, K_ex)
    record_property('L2', f'{err:.4e}')
    if system.kind == 'flowing':
        # The specified reading of a miss: the finite-volume kernel on this
        # mesh against the same reference, recorded beside the solver's.
        K_ns = _ns_kernel(system, mode, detectors, omega)
        fv_err = _relmax(K_ns, K_ex)
        record_property('L2_FV_alone_reported', f'{fv_err:.4e}')
        detail = f'solver {err:.3e}, FV alone {fv_err:.3e}'
    else:
        detail = f'{err:.3e}'
    assert err <= tol, f'L-2 failed {system_name} @ {omega}: {detail}'


# ---------------------------------------------------------------------------
# R-1 Refusals
# ---------------------------------------------------------------------------
def test_R1_refusals(tN_1g, tS):
    tds = td.from_noise_system(tN_1g)
    mode = _uniform_absorption()
    dets = _all_detectors(tN_1g)
    bad_electronics = ns.Detector('bad', electronics=dict(gain=1.0, time_constant_s=1e-3))

    with pytest.raises(ValueError, match='omega'):
        td.gain(tds, mode, dets, 0.0, 1.0)
    with pytest.raises(ValueError, match='omega'):
        td.gain(tds, mode, dets, -1.0, 1.0)
    with pytest.raises(ValueError, match='amplitude'):
        td.gain(tds, mode, dets, 1.0, float('inf'))
    with pytest.raises(ValueError, match='N'):
        td.gain(tds, mode, dets, 1.0, 1.0, N=8)
    with pytest.raises(ValueError, match='electronics'):
        td.gain(tds, mode, [bad_electronics], 1.0, 1.0)
    with pytest.raises(ValueError, match='advected'):
        td.gain(td.from_noise_system(tS), _advected_absorption(), dets[:1], 1.0, 1.0)
    with pytest.raises(ValueError, match='base'):
        td.from_noise_system(tN_1g, base='unknown')
    with pytest.raises(ValueError, match='scheme'):
        td.gain(tds, mode, dets, 1.0, 1.0, scheme='rk4')

    # dt/tau non-integer on a closed loop
    with pytest.raises(ValueError, match='tau/dt'):
        td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=0.123, t_end=1.0)

    # complex explicit shape with general law
    complex_shape = ns.explicit(np.exp(1j * np.linspace(0, 1, tN_1g.n)))
    mode_cplx = ns.source_mode('S_cplx', shape=complex_shape, groups=0)
    with pytest.raises(ValueError, match='sinusoids only'):
        td.integrate(tds, mode_cplx, lambda t: 1.0, dt=0.01, t_end=0.1)

    # fv_critical on stagnant returns the system base, k_fv = 1, and
    # bitwise-equal gains (R-1).
    tds_s = td.from_noise_system(tS, base='system')
    tds_fv = td.from_noise_system(tS, base='fv_critical')
    assert tds_fv.base == 'system'
    assert tds_fv.k_fv == 1.0
    assert np.array_equal(tds_s.A0.toarray(), tds_fv.A0.toarray())
    assert np.array_equal(tds_s.phi0, tds_fv.phi0)
    det_s = [ns.Detector('own_s', kind='uniform', groups=0, normalization='own')]
    K_s = td.gain(tds_s, _uniform_absorption(), det_s, 1.0, 1.0,
                  N=256, linear=True)['K']
    K_fv = td.gain(tds_fv, _uniform_absorption(), det_s, 1.0, 1.0,
                   N=256, linear=True)['K']
    assert np.array_equal(K_s, K_fv)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')],
                         ids=['nan', 'inf'])
def test_R1_nonfinite_omega(bad, tN_1g):
    """R-1: a non-finite omega is refused (ValueError naming omega) by every
    entry point that takes one."""
    tds = td.from_noise_system(tN_1g)
    mode = _uniform_absorption()
    dets = _uniform_absolute_detectors(tN_1g)
    t = np.linspace(0.0, 10.0, 64)
    with pytest.raises(ValueError, match='omega'):
        td.gain(tds, mode, dets, bad, 1.0)
    with pytest.raises(ValueError, match='omega'):
        td.Sinusoid(bad, 1.0)
    with pytest.raises(ValueError, match='omega'):
        td.Sinusoid(bad, 1.0, 'sin')
    with pytest.raises(ValueError, match='omega'):
        td.step_size(tds, bad)
    with pytest.raises(ValueError, match='omega'):
        td.settle_time(tds, bad)
    with pytest.raises(ValueError, match='omega'):
        td.discrete_kernel(tds, mode, dets, bad, 0.01)
    with pytest.raises(ValueError, match='omega'):
        td.fit_gain(t, np.sin(t), bad, 1.0)


def _tS16():
    m = mesh.slab_1d(100.0, 16)
    return ns.stagnant_system(m, dict(MED_1G, u=0.0), PRE_1G,
                              verified_band_rad_s=BAND)


def test_R1_zero_amplitude(monkeypatch):
    """gain and fit_gain refuse an amplitude of 0, -0.0 included: a zero
    amplitude has no gain; gain refuses it before any
    integration. A negative amplitude is a gain (the ladder's ``neg``
    runs): linearized, it equals the positive one to N-2(i)'s 1e-12, and
    fit_gain divides by it. integrate keeps A = 0, the unperturbed run of
    N-2(iii)."""
    tds = td.from_noise_system(_tS16())
    mode = _uniform_absorption()
    det = [ns.Detector('own', kind='uniform', groups=0, normalization='own')]
    omega = 1.3
    t = 50.0 + (2.0 * math.pi / omega / 256) * np.arange(10 * 256 + 1)

    def no_run(*_args, **_kwargs):
        raise AssertionError('gain integrated a zero amplitude')

    with monkeypatch.context() as patch:
        patch.setattr(td, 'integrate', no_run)
        for zero in (0.0, -0.0):
            with pytest.raises(ValueError, match='amplitude'):
                td.gain(tds, mode, det, 1.0, zero)
    for zero in (0.0, -0.0):
        with pytest.raises(ValueError, match='amplitude'):
            td.fit_gain(t, np.cos(omega * t), omega, zero)
    K_true = 0.7 - 1.3j
    y = -0.37 * np.real(K_true * np.exp(1j * omega * t))
    got = td.fit_gain(t, y, omega, -0.37)['K'][0]
    assert abs(got - K_true) <= 1e-12 * abs(K_true), got
    K_pos = td.gain(tds, mode, det, 1.0, 0.5, linear=True)['K']
    K_neg = td.gain(tds, mode, det, 1.0, -0.5, linear=True)['K']
    assert _relmax(K_neg, K_pos) <= 1e-12
    run = td.integrate(tds, mode, td.Sinusoid(1.0, 0.0), dt=0.05,
                       t_end=5.0, linear=False)
    assert run['steps'] == 100 and np.all(run['dx_all'] == 0.0)


def test_decimation_cap(monkeypatch):
    """The whole run is stored decimated to at most 1e5 samples (the step and settle rule,
    stride = ceil((steps + 1)/cap), every stride-th step
    from t = 0, the last at (steps//stride) stride dt. The cap is checked at
    its shipped value; the arithmetic on runs of up to 201 steps with the
    cap patched to 100 (boundaries steps + 1 = 100, 101, 150, 200, 201),
    each sample bitwise the undecimated run's at that step."""
    assert td._DECIMATE_MAX == 100000
    tds = td.from_noise_system(_tS16())
    mode = _uniform_source()
    dt = 0.01

    def run_of(steps):
        return td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=dt,
                            t_end=(steps - 0.5) * dt, linear=True)

    full = run_of(201)
    assert full['steps'] == 201 and len(full['t_all']) == 202
    monkeypatch.setattr(td, '_DECIMATE_MAX', 100)
    for steps in (10, 98, 99, 100, 149, 199, 200, 201):
        run = run_of(steps)
        assert run['steps'] == steps
        stride = -(-(steps + 1) // 100)
        n = steps // stride + 1
        assert len(run['t_all']) == n <= 100, (steps, len(run['t_all']))
        idx = np.arange(n) * stride
        assert np.array_equal(run['dx_all'], full['dx_all'][idx]), steps
        assert np.array_equal(run['t_all'], full['t_all'][idx]), steps
        assert run['t_all'][-1] == pytest.approx((steps // stride) * stride
                                                 * dt, rel=1e-14)


# ---------------------------------------------------------------------------
# The sine start
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('start', ['cos', 'sin'])
def test_fit_gain_start(start):
    """fit_gain recovers a known gain from a synthetic window: the response
    to ``p(t) = A Re(phase_s exp(i omega t))`` is
    ``y(t) = A Re(phase_s K exp(i omega t))`` plus a cubic trend in tau,
    ``phase_s = 1`` (cos start) or ``-i`` (sin start). Two detectors, gains away
    from the real axis, so a conjugated or swapped conversion is off by more than 1
    relative; the fit is exact up to roundoff (1e-12 of max |K|)."""
    omega, amp = 1.3, 0.37
    T = 2.0 * math.pi / omega
    dt = T / 256
    t = 50.0 + dt * np.arange(10 * 256 + 1)
    K_true = np.array([0.7 - 1.3j, -2.1 + 0.4j])
    phase = 1.0 if start == 'cos' else -1.0j
    tau = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
    trend = np.column_stack([
        0.3 + 0.2 * tau - 0.05 * 0.5 * (3 * tau**2 - 1)
        + 0.01 * 0.5 * (5 * tau**3 - 3 * tau),
        -1.1 + 0.4 * tau])
    y = amp * np.real(phase * K_true[None, :]
                      * np.exp(1j * omega * t)[:, None]) + trend
    got = td.fit_gain(t, y, omega, amp, start)['K']
    err = float(np.abs(got - K_true).max() / np.abs(K_true).max())
    assert err <= 1e-12, f'fit_gain {start} start: {err:.3e} ({got})'


def test_L1_sine_start_tS(tS, record_property):
    """A linearized sine-start run on tS (exactly critical) meets L-1's bound against
    noise_sim.kernel at 1 rad/s; its distance to the cosine-start twin is recorded. A conjugated
    sine-start conversion is off by 2 |sin(arg K)| (0.29 or more here)."""
    mode = _uniform_absorption()
    detectors = _all_detectors(tS)
    tds = td.from_noise_system(tS)
    K_sin = td.gain(tds, mode, detectors, 1.0, 1.0, N=256, linear=True,
                    start='sin', scheme='cn')['K']
    K_ns = _ns_kernel(tS, mode, detectors, 1.0)
    err = _relmax(K_sin, K_ns)
    record_property('L1_sin', f'{err:.4e}')
    K_cos = _K_td(tS, mode, detectors, 1.0, N=256)
    record_property('sin_vs_cos', f'{_relmax(K_sin, K_cos):.4e}')
    assert err <= 2e-4, f'L-1 sine start tS @ 1 rad/s: {err:.3e}'


# ---------------------------------------------------------------------------
# a run that ends not finite raises
# ---------------------------------------------------------------------------
NOT_FINITE = 'non-finite state or detector series at the end of the run'


def _last_step_source(tds, value):
    """An extra source, 0 until the last step of a run to 0.2 s at dt = 0.01 s, then ``value``."""
    size = tds.n_state

    def extra(t):
        return np.full(size, value if t > 0.195 else 0.0)
    return extra


def _short_run(tds, detectors, **kw):
    return td.integrate(tds, _uniform_absorption(), td.Sinusoid(1e-3, 10.0), dt=0.01, t_end=0.2,
                        linear=True, detectors=detectors, **kw)


@pytest.mark.parametrize('value', [np.nan, np.inf])
@pytest.mark.parametrize('watched', [False, True], ids=['no-detectors', 'detector'])
def test_a_state_that_ends_not_finite_raises(value, watched):
    """Only the source of the last step is not finite, so the run is otherwise an ordinary one.
    Without detectors the state is all that there is to judge. With one, the detector refuses the
    sample first, with its own ValueError; either way nothing is returned."""
    tds = td.from_noise_system(_tN_1g(16))
    dets = (ns.Detector('all', kind='uniform', groups=0),) if watched else ()
    out = _short_run(tds, dets, window=(0.0, 0.2), extra_source=_last_step_source(tds, 0.0))
    assert np.all(np.isfinite(out['dx_all'])) and np.all(np.isfinite(out['y']))
    error, said = (ValueError, 'finite input required') if watched else (FloatingPointError,
                                                                       NOT_FINITE)
    with pytest.raises(error, match=said):
        _short_run(tds, dets, window=(0.0, 0.2), extra_source=_last_step_source(tds, value))


def test_a_detector_reading_that_overflows_raises():
    """The last state is finite and near the largest double; the detector's sum over the cells
    is not."""
    tds = td.from_noise_system(_tN_1g(16))
    big = _last_step_source(tds, 1e300)
    state = _short_run(tds, (), extra_source=big)
    assert np.all(np.isfinite(state['dx_all'])) and np.abs(state['dx_all'][-1]).max() > 1e300
    heavy = ns.Detector('heavy', kind='uniform', groups=[1e12])
    with np.errstate(over='ignore', invalid='ignore'):
        with pytest.raises(FloatingPointError, match=NOT_FINITE):
            _short_run(tds, (heavy,), extra_source=big)


def test_a_large_reactivity_step_that_overflows_raises():
    """Half the absorption removed: the flux grows by about a factor 3 a step and passes the
    largest double. Stopped before that, the same run is returned."""
    tds = td.from_noise_system(_tN_1g(16))

    def run(steps):
        return td.integrate(tds, _uniform_absorption(), lambda t: -0.5*np.ones_like(t, dtype=float),
                            dt=1e-3, t_end=steps*1e-3, linear=False)
    with np.errstate(over='ignore', invalid='ignore'):
        short = run(100)
        assert np.all(np.isfinite(short['dx_all'])) and np.abs(short['dx_all'][-1]).max() > 1e20
        with pytest.raises(FloatingPointError, match=NOT_FINITE):
            run(2000)


@pytest.mark.parametrize('series', ['window', 'decimated'])
def test_one_detector_series_alone_that_overflows_raises(monkeypatch, series):
    """The state stays finite and the heavy detector's sum does not, in one series only: 'window'
    keeps no decimated sample but the initial one, 'decimated' ends the window before the source
    starts. The same runs with an ordinary detector are returned."""
    tds = td.from_noise_system(_tN_1g(16))
    if series == 'window':
        monkeypatch.setattr(td, '_DECIMATE_MAX', 1)
    window = (0.0, 0.2 if series == 'window' else 0.08)

    def run(weight):
        return _short_run(tds, (ns.Detector('d', kind='uniform', groups=[weight]),), window=window,
                          extra_source=lambda t: np.full(tds.n_state, 1e300 if t > 0.1 else 0.0))
    out = run(1.0)
    assert np.all(np.isfinite(out['y'])) and np.all(np.isfinite(out['y_all']))
    with np.errstate(over='ignore', invalid='ignore'):
        with pytest.raises(FloatingPointError, match=NOT_FINITE):
            run(1e12)
