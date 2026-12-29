"""Nonlinear circuit-wide flow-rate change on the fluid clock (the
flow-rate model): V-N1, V-M1, constant shift, V-Z1, V-R2.

The system (flow model): ``u(t) = u0 (1 + a p(t))`` uniform over core and
loop, ``eps(t) = a p(t)``; with ``x = x0 + dx``,

    M dx' + A0 dx + eps(t) A_u (x0 + dx) + Lam(t) = extra(t),

``A_u`` the u-proportional entries of the precursor advection rows (and,
on a tau = 0 loop, the recycle entry), ``x0 = (phi0, C0)`` and, on a
delayed loop, on the inlet row of family i,
``Lam_i(t) = -(r/dx_0)[u(t) exp(-lambda_i tau(t)) C_out,i(t - tau(t))
- u0 exp(-lambda_i tau0) C0_out,i]``, ``C_out = C0_out + dC_out`` the total
outlet value and ``tau(t)`` the realized loop time of the fluid entering at
t: ``int_(t - tau)^t u = u0 tau0`` (u = u0 before t = 0).

Independent constructions (written here, never taken from time_domain):
* M, A0 (flowing.coupled_block at omega = 0, open inlet), A_u from the
  mesh and u0, the recycle entry, the loop coefficients and decays;
* C0 by the first-order upwind recursion of the precursor rows with the
  loop entry as an affine fixed point (as the linear-velocity module);
* the realized loop time tau(t) by a root solve (scipy brentq) of the
  closed-form fluid displacement s(t) - s(t - tau) = tau0, never the
  solver's clock;
* the clock's step times by brentq on s(t_k) = k ds;
* the gain fit, least squares on [cos, sin, P_0..P_3] on the window
  samples (the stepping and fit rule's basis, written here).

Criteria (fixed; the +-a even
part'):
* V-N1 on tN 1-G, tN 2-G and tZ (64 cells), uniform absolute detectors per
  group, cos start, N = 256, a in {2e-2, 1e-2, 5e-3} and their negatives
  (du = a u0): E(a) = max over detectors |(G(a) + G(-a))/2 - G_lin| /
  |G_lin|, G_lin the linear-velocity gain at the same N; E(2a)/E(a) in
  [3.5, 4.5] where E(a) > 1e-7, and E(5e-3) <= 2e-4. The odd part
  max |G(a) - G(-a)|/(2 |G_lin|) is reported (record_property), with its
  window dependence (FULL), each also from the stepping and fit rule basis plus cos 2wt and
  sin 2wt (the odd part is the a^2 second harmonic
  leaking through the cubic trend columns; reported, not judged). Default: tZ fv_critical at 1 rad/s; FULL
  (MSRNOISE_TD_FULL=1): 10 rad/s, tN 1-G and 2-G, and the system base.
* V-M1 manufactured dx_m = Phi_c(x) f(t) (M-1's) on M-1's fixtures (tZ
  1-G and the looped 2-G tN, 32 cells, tau0 = 2 s, r = 0.9), u(t) = u0
  (1 + 0.2 sin(2 t)) on [0, 4 s], m in {32, 64, 128, 256}, the residual
  source built here with the delayed outlet value at t - tau(t) from the
  test's own root solve; CN order log2(E(m)/E(2m)) in [1.8, 2.2] for the
  pairs (64, 128) and (128, 256) (M-1's reading of "m = 64 and 128"); BE
  reported. Added by the test: the same on a tau = 0 loop (t0,
  r = 0.5, the step from N), which the specified fixtures do not reach.
* Constant shift: FlowStep (p = 1 from t = 0), a = 0.1, three loop circuits: the
  realized loop time t_k - t_(k-m) equals tau0/1.1 within 1e-12 relative
  for every k >= m, and dt is constant within 1e-12 relative. Reading
  (confirmed here): "every realized loop time" means the fluid that
  entered at t_k with k >= m, which left the outlet at t_(k-m) >= 0; the
  fluid entering at k < m left the outlet before t = 0, at u0, and its loop
  time is k ds/1.1 + (m - k) ds, between tau0/1.1 and tau0, as checked.
* V-Z1 a = 0: dx exactly 0 for 1000 steps and the step times those of a linear-model
  run at dt = ds, bit for bit.
* V-R2 the refusals of the flow model and of the API (N, m, dt, FlowStep).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.special import eval_legendre

from msrnoise import flowing, mesh, noise_sim as ns, surrogate
from msrnoise import time_domain as td

MED_1G = dict(D=1.0, v=2.2e+5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=20.0)
PRE_1G = [{'beta': 0.0064, 'lambda': 0.0784}]
MED_2G = dict(D=[1.45, 0.85], v=[1.8e+7, 4.0e+5],
              sigma_a=[2.0e-3, 1.73e-2], nu_sigma_f=[1.0e-3, 2.02e-2],
              u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
              chi_prompt=[1.0, 0.0])
PRE_2G = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
BAND = (0.1, 1e3)
LENGTH = 100.0
U0 = 20.0

# V-N1 (the +-a even part)
VN1_AMPS = (2e-2, 1e-2, 5e-3)
VN1_RATIO = (3.5, 4.5)
VN1_FLOOR = 1e-7
VN1_BOUND = 2e-4
VN1_N = 256
TOL_FIT = 1e-10          # gain's K against the test's own fit (same basis)
# V-M1
VM1_MS = (32, 64, 128, 256)
VM1_A = 0.2
VM1_OMEGA = 2.0
VM1_T_END = 4.0
ORDER_CN = (1.8, 2.2)
# constant shift
TOL_C1 = 1e-12
# clock against the test's own root of s(t_k) = k ds
TOL_CLOCK = 1e-13

MODE = td.VelocityMode(0.0, 'advective', 'modulated')
MODE_CONS = td.VelocityMode(0.0, 'conservative', 'modulated')
K_EXCESS_MIN = 1e-6


def _full() -> bool:
    return os.environ.get('MSRNOISE_TD_FULL', '0') == '1'


# ---------------------------------------------------------------------------
# fixtures (the specified tN 1-G, 2-G, tZ of the linear model; M-1's 32-cell pair; t0)
# ---------------------------------------------------------------------------
def _tN_1g(n=64):
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_1G, PRE_1G, 8.0, 1.0,
                             verified_band_rad_s=BAND)


def _tN_2g(n=64):
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_2G, PRE_2G, 8.0, 1.0,
                             verified_band_rad_s=BAND)


def _tZ(n=64):
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_1G, PRE_1G, 2.0, 0.9,
                             verified_band_rad_s=BAND, left='zero_flux',
                             right='reflecting')


def _tN_2g_looped(n=32):
    """M-1's 2-G fixture: tN 2-G with the loop tau = 2 s, r = 0.9."""
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_2G, PRE_2G, 2.0, 0.9,
                             verified_band_rad_s=BAND)


def _t0(n=32):
    """A tau = 0 loop (r = 0.5): the recycle entry scales with u(t)."""
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_1G, PRE_1G, 0.0, 0.5,
                             verified_band_rad_s=BAND)


def _tO(n=32):
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_1G, PRE_1G, None, 1.0,
                             verified_band_rad_s=BAND)


def _tS(n=32):
    return ns.stagnant_system(mesh.slab_1d(LENGTH, n), dict(MED_1G, u=0.0),
                              PRE_1G, verified_band_rad_s=BAND)


FACTORY = {'tN_1g': _tN_1g, 'tN_2g': _tN_2g, 'tZ': _tZ,
           'tN_2g_looped': _tN_2g_looped, 't0': _t0}
MEDIUM = {'tN_1g': MED_1G, 'tN_2g': MED_2G, 'tZ': MED_1G,
          'tN_2g_looped': MED_2G, 't0': MED_1G}
PRECURSORS = {'tN_1g': PRE_1G, 'tN_2g': PRE_2G, 'tZ': PRE_1G,
              'tN_2g_looped': PRE_2G, 't0': PRE_1G}

_SYS: dict = {}
_TDS: dict = {}


def _system(name, n):
    key = (name, n)
    if key not in _SYS:
        _SYS[key] = FACTORY[name](n)
    return _SYS[key]


def _tds(name, base='system', n=64):
    key = (name, base, n)
    if key not in _TDS:
        t = td.from_noise_system(_system(name, n), base=base)
        if base == 'fv_critical':
            assert t.base == 'fv_critical' and t.k_fv - 1.0 >= K_EXCESS_MIN, \
                f'{name}: k_FV = {t.k_fv!r}'
        _TDS[key] = t
    return _TDS[key]


def _abs_detectors(G):
    return [ns.Detector(f'abs_g{g}', kind='uniform', groups=g,
                        normalization='absolute') for g in range(G)]


# ---------------------------------------------------------------------------
# independent pieces
# ---------------------------------------------------------------------------
def _group_table(value, G):
    a = np.asarray(value, dtype=float)
    return np.full(G, float(a)) if a.ndim == 0 else a.reshape(G)


def _nu(name, tds):
    """(G,) nu_sigma_f of the solver's base: the fixture's own, over k_FV
    on fv_critical."""
    nu = _group_table(MEDIUM[name]['nu_sigma_f'], tds.G)
    return nu / tds.k_fv if tds.base == 'fv_critical' else nu


def _own_C0(name, tds):
    """(C, n) steady precursors: C_j (lambda + u/dx_j) = S_j + (u/dx_j)
    C_(j-1), the inlet C_(-1) = r exp(-lambda tau) C_(n-1), solved as an
    affine fixed point."""
    sysm = tds.noise_system
    G, n = tds.G, tds.n
    phi0 = np.asarray(tds.phi0, dtype=float).reshape(G, n)
    nu = _nu(name, tds)
    u = float(MEDIUM[name]['u'])
    dx = sysm.mesh.cell_widths
    out = []
    for p in PRECURSORS[name]:
        lam = float(p['lambda'])
        beta = _group_table(p['beta'], G)
        S = ((beta * nu)[:, None] * phi0).sum(axis=0)
        a = np.zeros(n)
        b = np.zeros(n)
        a_prev, b_prev = 0.0, 1.0
        for j in range(n):
            rate = u / dx[j]
            a[j] = (S[j] + rate * a_prev) / (lam + rate)
            b[j] = rate * b_prev / (lam + rate)
            a_prev, b_prev = a[j], b[j]
        if sysm.loop_time_s is None:
            h = 0.0
        else:
            h = float(sysm.return_fraction) * math.exp(
                -lam * float(sysm.loop_time_s))
        c_in = h * a[-1] / (1.0 - h * b[-1])
        out.append(a + b * c_in)
    return np.array(out)


def _mass_diagonal(name, tds):
    G, n, C = tds.G, tds.n, tds.C
    v = _group_table(MEDIUM[name]['v'], G)
    return np.concatenate([np.full(n, 1.0 / vg) for vg in v]
                          + [np.ones(n * C)])


def _A0(tds):
    """flowing.coupled_block at omega = 0, open inlet (real)."""
    s = tds.noise_system
    a = flowing.coupled_block(s.mesh, s.medium, list(s.precursors), 0.0, None,
                              1.0, left=s.faces[0], right=s.faces[1]).tocsr()
    assert np.all(np.asarray(a.data).imag == 0)
    return a.real


def _own_A_u(name, tds):
    """The u0-proportional advection entries of every family's precursor
    rows: +u0/dx_j on the diagonal, -u0/dx_j on the sub-diagonal."""
    G, n, C = tds.G, tds.n, tds.C
    N = n * (G + C)
    dx = tds.noise_system.mesh.cell_widths
    u0 = float(MEDIUM[name]['u'])
    out = sp.lil_matrix((N, N))
    for i in range(C):
        base = (G + i) * n
        for j in range(n):
            out[base + j, base + j] = u0 / dx[j]
            if j >= 1:
                out[base + j, base + j - 1] = -u0 / dx[j]
    return out.tocsr()


def _recycle(name, tds):
    """The tau = 0 loop's inlet entries -(u0/dx_0) r at (inlet row, last
    cell) of every family."""
    G, n, C = tds.G, tds.n, tds.C
    N = n * (G + C)
    sysm = tds.noise_system
    rate0 = float(MEDIUM[name]['u']) / float(sysm.mesh.cell_widths[0])
    r = float(sysm.return_fraction)
    out = sp.lil_matrix((N, N))
    for i in range(C):
        out[(G + i) * n, (G + i) * n + n - 1] = -rate0 * r
    return out.tocsr()


def _x0(name, tds):
    phi0 = np.asarray(tds.phi0, dtype=float).ravel()
    return np.concatenate([phi0, _own_C0(name, tds).ravel()])


def _s_closed(a, omega, start):
    """s(t) = int_0^t u/u0: t + a S(t) for t >= 0, t before."""
    w = float(omega)

    def s(t):
        if t <= 0.0:
            return t
        if start == 'cos':
            return t + a * math.sin(w * t) / w
        if start == 'sin':
            return t + a * (1.0 - math.cos(w * t)) / w
        return t * (1.0 + a)            # FlowStep
    return s


def _p_law(a, omega, start):
    w = float(omega)

    def eps(t):
        if t < 0.0:
            return 0.0
        if start == 'cos':
            return a * math.cos(w * t)
        if start == 'sin':
            return a * math.sin(w * t)
        return a
    return eps


def _loop_time(s, tau0, a):
    """tau(t): the root of s(t) - s(t - tau) = tau0 (brentq)."""
    lo = tau0 / (1.0 + abs(a)) * (1.0 - 1e-9)
    hi = tau0 / (1.0 - abs(a)) * (1.0 + 1e-9)

    def tau(t):
        st = s(t)
        return brentq(lambda x: st - s(t - x) - tau0, lo, hi, xtol=1e-15,
                      maxiter=400)
    return tau


def _flow_residual(name, tds, a, omega, start, dx_m, dx_m_deriv):
    """extra(t) = M dx_m' + A0 dx_m + eps A_u (x0 + dx_m) + Lam(t), every
    piece built here; on a tau = 0 loop the recycle R enters as (A0 + R) dx
    + eps (A_u + R)(x0 + dx)."""
    sysm = tds.noise_system
    G, n, C = tds.G, tds.n, tds.C
    Md = _mass_diagonal(name, tds)
    A0 = _A0(tds)
    Au = _own_A_u(name, tds)
    x0 = _x0(name, tds)
    eps = _p_law(a, omega, start)
    s = _s_closed(a, omega, start)
    tau0 = float(sysm.loop_time_s)
    delayed = tau0 > 0.0
    if not delayed:
        R = _recycle(name, tds)
        A0 = (A0 + R).tocsr()
        Au = (Au + R).tocsr()
    u0 = float(MEDIUM[name]['u'])
    rate0 = u0 / float(sysm.mesh.cell_widths[0])
    r = float(sysm.return_fraction)
    lam = np.array([float(p['lambda']) for p in PRECURSORS[name]])
    rows = [(G + i) * n for i in range(C)]
    cols = [(G + i) * n + n - 1 for i in range(C)]
    C0_out = x0[cols]
    tau_of = _loop_time(s, tau0, a) if delayed else None

    def extra(t):
        t = float(t)
        x = np.asarray(dx_m(t), dtype=float)
        out = Md * np.asarray(dx_m_deriv(t), dtype=float) + A0 @ x \
            + eps(t) * (Au @ (x0 + x))
        if delayed:
            tau = tau_of(t)
            back = np.asarray(dx_m(t - tau), dtype=float)[cols]
            lam_t = -r * rate0 * ((1.0 + eps(t)) * np.exp(-lam * tau)
                                  * (C0_out + back)
                                  - np.exp(-lam * tau0) * C0_out)
            out = out.copy()
            out[rows] += lam_t
        return out
    return extra


def _fit(t, y, omega, amplitude, start='cos', harmonic2=False):
    """Least squares on [cos, sin, P_0..P_3(tau)] (the stepping and fit rule's basis, written
    here); K per detector. ``harmonic2`` appends cos 2wt and sin 2wt (the
    reported odd-part diagnostic only, never a judged gain)."""
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    tau = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
    A = np.column_stack([np.cos(omega * t), np.sin(omega * t)]
                        + [eval_legendre(k, tau) for k in range(4)]
                        + ([np.cos(2.0 * omega * t), np.sin(2.0 * omega * t)]
                           if harmonic2 else []))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = coef[0], coef[1]
    if start == 'cos':
        return (a - 1j * b) / amplitude
    return (b + 1j * a) / amplitude


# ---------------------------------------------------------------------------
# V-M1 manufactured solution with a moving delay
# ---------------------------------------------------------------------------
def _f_scalar(t):
    if t < 0:
        return 0.0
    return t * t * (math.exp(-t / 2.0) + 0.2 * math.sin(2.0 * t + 0.3))


def _f_deriv(t):
    if t < 0:
        return 0.0
    e = math.exp(-t / 2.0)
    s = math.sin(2.0 * t + 0.3)
    c = math.cos(2.0 * t + 0.3)
    return 2 * t * (e + 0.2 * s) + t * t * (-0.5 * e + 0.4 * c)


def _manufactured(tds, scale=None):
    """M-1's dx_m = Phi_c(x) f(t); with ``scale`` (one factor per state
    component block) the block c is multiplied by scale[c]."""
    n, G, C = tds.n, tds.G, tds.C
    x = tds.noise_system.mesh.cell_centers
    L = tds.noise_system.mesh.length
    sc = np.ones(G + C) if scale is None else np.asarray(scale, dtype=float)
    Phi = np.concatenate([sc[c] * (1.0 + 0.5 * np.cos(np.pi * x / L))
                          * (1.0 + 0.25 * c) for c in range(G + C)])

    def dx_m(t):
        return Phi * _f_scalar(t)

    def dx_m_deriv(t):
        return Phi * _f_deriv(t)
    return dx_m, dx_m_deriv


_MMS: dict = {}


def _mms_errors(name, scheme, n=32, scaled=False):
    """E(level) over [0, 4 s] for the sine law u0 (1 + 0.2 sin(2 t)); the
    level is m on a delayed loop, N (ds = T/N) on t0. ``scaled`` (for this
    test only): each block of dx_m is 0.05 max|x0_block| Phi_c f, so the
    deviation is of the order of the steady state in every block (M-1's
    unit dx_m dwarfs C0 ~ 5e-4, and the x0 terms of the residual with it),
    and E is the worst block's own relative error."""
    key = (name, scheme, n, scaled)
    if key in _MMS:
        return _MMS[key]
    tds = _tds(name, 'system', n)
    G, C, nc = tds.G, tds.C, tds.n
    scale = None
    if scaled:
        x0 = _x0(name, tds)
        scale = [0.05 * float(np.abs(x0[b * nc:(b + 1) * nc]).max())
                 for b in range(G + C)]
    dx_m, dx_m_deriv = _manufactured(tds, scale)
    extra = _flow_residual(name, tds, VM1_A, VM1_OMEGA, 'sin', dx_m, dx_m_deriv)
    law = td.Sinusoid(VM1_OMEGA, VM1_A * U0, 'sin')
    out = []
    for lev in VM1_MS:
        kw = dict(m=lev) if tds.loop.delayed else dict(N=lev)
        run = td.integrate(tds, MODE, law, t_end=VM1_T_END, scheme=scheme,
                           linear=False, extra_source=extra, **kw)
        clock_t = np.asarray(run['clock']['t'])
        assert np.array_equal(np.asarray(run['t_all']), clock_t), \
            'the whole run is stored undecimated here'
        keep = clock_t <= VM1_T_END * (1.0 + 1e-14)
        dx_num = np.asarray(run['dx_all'])[keep]
        dx_ex = np.array([dx_m(t) for t in clock_t[keep]])
        if scaled:
            err = max(float(np.abs(dx_num[:, b * nc:(b + 1) * nc]
                                   - dx_ex[:, b * nc:(b + 1) * nc]).max()
                            / np.abs(dx_ex[:, b * nc:(b + 1) * nc]).max())
                      for b in range(G + C))
        else:
            err = float(np.abs(dx_num - dx_ex).max() / np.abs(dx_ex).max())
        out.append((lev, err))
    _MMS[key] = out
    return out


def _orders(errors):
    return [math.log2(errors[i][1] / errors[i + 1][1])
            for i in range(len(errors) - 1)]


@pytest.mark.parametrize('name', ['tZ', 'tN_2g_looped', 't0'])
def test_VM1_manufactured_moving_delay(name, record_property):
    """V-M1: CN is second order on the fluid clock against the test's own
    residual (the delayed outlet value at t - tau(t) from the test's root
    solve; t0 the test's own tau = 0 extension); BE reported."""
    cn = _mms_errors(name, 'cn')
    be = _mms_errors(name, 'be')
    for lbl, errs in (('CN', cn), ('BE', be)):
        for lev, e in errs:
            record_property(f'VM1_{lbl}_E[{lev}]', repr(e))
        for (l1, _), (l2, _), o in zip(errs[:-1], errs[1:], _orders(errs)):
            record_property(f'VM1_{lbl}_order({l1},{l2})', f'{o:.4f}')
    orders = _orders(cn)
    for pair, o in zip(((64, 128), (128, 256)), orders[1:]):
        assert ORDER_CN[0] <= o <= ORDER_CN[1], \
            f'V-M1 {name} CN order {pair}: {o:.4f}'


@pytest.mark.parametrize('name', ['tZ', 'tN_2g_looped', 't0'])
def test_VM1_scaled_to_steady_state(name, record_property):
    """Test's V-M1 variant: dx_m scaled to the steady state per block
    (the x0 terms eps A_u x0 and the loop's C0_out terms are then of the
    order of the rest), per-block error; CN order in [1.8, 2.2] on the
    pairs (64, 128) and (128, 256)."""
    cn = _mms_errors(name, 'cn', scaled=True)
    for lev, e in cn:
        record_property(f'VM1s_CN_E[{lev}]', repr(e))
    orders = _orders(cn)
    for (l1, _), (l2, _), o in zip(cn[:-1], cn[1:], orders):
        record_property(f'VM1s_CN_order({l1},{l2})', f'{o:.4f}')
    for pair, o in zip(((64, 128), (128, 256)), orders[1:]):
        assert ORDER_CN[0] <= o <= ORDER_CN[1], \
            f'V-M1 (scaled) {name} CN order {pair}: {o:.4f}'


# ---------------------------------------------------------------------------
# the fluid clock against the test's own root solve
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('start', ['cos', 'sin'])
@pytest.mark.parametrize('a', [0.5, -0.5, 0.05])
def test_clock_against_own_roots(start, a, record_property):
    """t_k solves s(t_k) = k ds (the test's brentq on its closed-form s),
    eps_k = a p(t_k), dt_k = t_(k+1) - t_k, the loop time t_k - t_(k-m)
    (delta_j = 0 for j <= 0), and the run reaches t_end."""
    tds = _tds('tZ', 'system', 32)
    omega = 1.0
    t_end = 20.0
    run = td.integrate(tds, MODE, td.Sinusoid(omega, a * U0, start), N=64,
                       t_end=t_end)
    c = run['clock']
    ds = td.step_size(tds, omega, 64)
    assert c['ds'] == ds and run['dt'] == ds
    assert c['a'] == (a * U0) / U0
    m = int(round(2.0 / ds))
    assert c['m'] == m and abs(m * ds - 2.0) <= 1e-15
    t = np.asarray(c['t'])
    s = _s_closed(a, omega, start)
    eps = _p_law(a, omega, start)
    reach = 2.0 * abs(a) / omega + 1.0      # |a S(t)| <= 2 |a|/omega
    worst_t = worst_e = worst_lt = 0.0
    for k in range(1, t.size):
        tk = brentq(lambda x: s(x) - k * ds, k * ds - reach, k * ds + reach,
                    xtol=1e-15, maxiter=400)
        worst_t = max(worst_t, abs(t[k] - tk) / max(k * ds, ds))
        worst_e = max(worst_e, abs(c['eps'][k] - eps(tk)))
    lt = np.asarray(c['loop_time'])
    for k in range(t.size):
        prev = t[k - m] if k >= m else (k - m) * ds
        worst_lt = max(worst_lt, abs(lt[k] - (t[k] - prev)) / 2.0)
    dts = np.asarray(c['dt'])
    worst_dt = float(np.abs(dts - np.diff(t)).max() / ds)
    record_property('clock_t_rel', f'{worst_t:.3e}')
    record_property('clock_eps_abs', f'{worst_e:.3e}')
    record_property('clock_loop_time_rel', f'{worst_lt:.3e}')
    assert t[0] == 0.0
    assert worst_t <= TOL_CLOCK, f'step times off the own roots: {worst_t:.3e}'
    assert worst_e <= TOL_CLOCK, f'eps off a p(t_k): {worst_e:.3e}'
    assert worst_lt <= 1e-13, f'loop time off t_k - t_(k-m): {worst_lt:.3e}'
    assert worst_dt <= 1e-12, f'dt off the step-time differences: {worst_dt:.3e}'
    assert t[-1] >= t_end * (1.0 - 1e-14) and t[-2] < t_end, \
        f'the run does not end at the first step past t_end: {t[-2:]!r}'
    assert run['steps'] == t.size - 1
    rec = run['record']['clock']
    assert rec['dt_min'] == float(dts.min()) and rec['dt_max'] == float(dts.max())
    assert rec['realized_loop_time_s']['all_steps'] == [float(lt.min()),
                                                        float(lt.max())]
    assert rec['root_residual_max'] <= 1e-14


# ---------------------------------------------------------------------------
# constant shift
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('a', [0.1, -0.1])
@pytest.mark.parametrize('m', [32, 64, 256])
def test_VC1_constant_shift(a, m, record_property):
    """Constant shift: u = u0 (1 + a) from t = 0, three loop circuits: every loop time
    of the fluid entering at t_k, k >= m, is tau0/(1 + a) and dt is constant
    (1e-12 relative); for k < m the loop time is k ds/(1 + a) + (m - k) ds
    (the fluid left the outlet before t = 0). The specified case is a = 0.1,
    m = 64; a = -0.1 and m = 32, 256 are the test's own."""
    tds = _tds('tZ', 'system', 64)
    tau0 = 2.0
    t_end = 3.0 * tau0 / (1.0 + a)
    run = td.integrate(tds, MODE, td.FlowStep(a * U0), m=m, t_end=t_end)
    c = run['clock']
    ds = tau0 / m
    t = np.asarray(c['t'])
    lt = np.asarray(c['loop_time'])
    dts = np.asarray(c['dt'])
    target = tau0 / (1.0 + a)
    assert c['ds'] == ds and c['m'] == m
    assert t.size - 1 >= 3 * m
    k = np.arange(t.size)
    # the step times k ds/(1 + a), the test's closed form
    e_t = float(np.abs(t[1:] - k[1:] * ds / (1.0 + a)).max() / t[-1])
    # realized loop times from the step times themselves and as returned
    own_lt = np.array([t[j] - (t[j - m] if j >= m else (j - m) * ds)
                       for j in k])
    e_after = float(np.abs(own_lt[m:] - target).max() / target)
    e_ret = float(np.abs(lt[m:] - target).max() / target)
    # dt as returned (the specified check) and from the step-time differences
    # (the test's own, rounding of t up to 6.7 s: bound 1e-11)
    e_dt_ret = float(np.abs(dts / dts.mean() - 1.0).max())
    e_dt = float(np.abs(np.diff(t) / (ds / (1.0 + a)) - 1.0).max())
    before = k[:m] * ds / (1.0 + a) + (m - k[:m]) * ds
    e_before = float(np.abs(lt[:m] - before).max() / tau0)
    for key, v in (('t', e_t), ('loop_after', e_after), ('loop_returned', e_ret),
                   ('dt', e_dt), ('dt_returned', e_dt_ret),
                   ('loop_before', e_before)):
        record_property(f'VC1_{key}', f'{v:.3e}')
    assert e_t <= TOL_C1, f'step times off k ds/(1 + a): {e_t:.3e}'
    assert e_after <= TOL_C1, f'loop time (k >= m) off tau0/(1 + a): {e_after:.3e}'
    assert e_ret <= TOL_C1, f'returned loop time off tau0/(1 + a): {e_ret:.3e}'
    assert e_dt_ret <= TOL_C1, f'dt not constant: {e_dt_ret:.3e}'
    assert e_dt <= 1e-11, f'step-time differences not constant: {e_dt:.3e}'
    assert abs(dts.mean() / (ds / (1.0 + a)) - 1.0) <= TOL_C1
    assert e_before <= TOL_C1, f'loop time (k < m) off the mixed transit: {e_before:.3e}'
    rec = run['record']['clock']
    after = rec['realized_loop_time_s']['after_first_transit']
    assert abs(after[0] - target) <= TOL_C1 * target
    assert abs(after[1] - target) <= TOL_C1 * target
    assert rec['law']['kind'] == 'flow_step'
    assert abs(rec['dt_min'] / rec['dt_max'] - 1.0) <= TOL_C1
    assert np.all(np.asarray(c['eps']) == a)


# ---------------------------------------------------------------------------
# V-Z1 a = 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['tZ', 'tN_1g', 'tN_2g'])
def test_VZ1_zero_amplitude(name):
    """V-Z1: a = 0 gives dx = 0 exactly for 1000 steps, and the step times
    are those of a linear-model run (an absorption mode, dt = ds) bit for bit."""
    tds = _tds(name, 'fv_critical', 64)
    ds = td.step_size(tds, 1.0, VN1_N)
    t_end = 1000 * ds
    dets = _abs_detectors(tds.G)
    run = td.integrate(tds, MODE, td.Sinusoid(1.0, 0.0), N=VN1_N, t_end=t_end,
                       detectors=dets)
    assert run['steps'] >= 1000
    assert np.all(np.asarray(run['dx_all']) == 0.0)
    assert np.all(np.asarray(run['y_all']) == 0.0)
    c = run['clock']
    assert np.all(np.asarray(c['eps']) == 0.0)
    assert np.all(np.asarray(c['dt']) == ds)
    assert np.all(np.asarray(c['loop_time']) == tds.loop.tau_s)
    p1 = td.integrate(tds, ns.absorption_mode('A', shape=ns.uniform(), groups=0,
                                              unit=ns.RELATIVE, coefficient=1.0),
                      td.Sinusoid(1.0, 0.0), dt=ds, t_end=t_end, linear=True)
    assert p1['steps'] == run['steps']
    assert np.array_equal(np.asarray(run['t_all']), np.asarray(p1['t_all']))
    assert np.array_equal(np.asarray(c['t']),
                          np.arange(run['steps'] + 1, dtype=float) * ds)


def test_VZ1_zero_flow_step():
    """FlowStep(0.0) on m: dx exactly 0, t_k = k ds, loop time tau0."""
    tds = _tds('tZ', 'system', 64)
    run = td.integrate(tds, MODE, td.FlowStep(0.0), m=64, t_end=4.0)
    c = run['clock']
    assert np.all(np.asarray(run['dx_all']) == 0.0)
    assert np.array_equal(np.asarray(c['t']),
                          np.arange(run['steps'] + 1, dtype=float) * (2.0 / 64))
    assert np.all(np.asarray(c['loop_time']) == 2.0)


def test_forms_equal_bitwise():
    """At k = 0, 'modulated' the advective and conservative forms are one
    nonlinear system: the runs are equal bit for bit."""
    tds = _tds('tZ', 'system', 32)
    law = td.Sinusoid(2.0, 0.1 * U0, 'cos')
    dets = _abs_detectors(1)
    r1 = td.integrate(tds, MODE, law, m=32, t_end=4.0, detectors=dets)
    r2 = td.integrate(tds, MODE_CONS, law, m=32, t_end=4.0, detectors=dets)
    assert np.array_equal(r1['dx_all'], r2['dx_all'])
    assert np.array_equal(r1['clock']['t'], r2['clock']['t'])
    assert np.any(np.asarray(r1['dx_all']) != 0.0)
    v = r1['record']['velocity']
    assert v['nonlinear'] is True and v['relative_amplitude_a'] == 0.1


# ---------------------------------------------------------------------------
# V-N1 linear limit (even part)
# ---------------------------------------------------------------------------
_VN1: dict = {}


def _vn1(name, base, omega):
    key = (name, base, float(omega))
    if key in _VN1:
        return _VN1[key]
    tds = _tds(name, base, 64)
    dets = _abs_detectors(tds.G)
    lin = td.gain(tds, MODE, dets, omega, 1.0, N=VN1_N, linear=True)
    K_lin = _fit(lin['t'], lin['y'], omega, 1.0)
    rows = {}
    T = 2.0 * math.pi / omega
    t_s = td.settle_time(tds, omega)
    for a in VN1_AMPS:
        Ks, Ks2 = [], []
        for sgn in (1.0, -1.0):
            amp = sgn * a * U0
            g = td.gain(tds, MODE, dets, omega, amp, N=VN1_N)
            t = np.asarray(g['t'])
            ds = float(g['dt'])
            # the window is [t_s, t_s + 10 T] in t, on the clock
            assert t[0] >= t_s - 1e-9 and t[0] - t_s <= 2.0 * ds
            assert t[-1] <= t_s + 10.0 * T + 1e-9
            assert t_s + 10.0 * T - t[-1] <= 2.0 * ds
            assert np.all(np.diff(t) > 0.0)
            assert g['record']['clock']['a'] == amp / U0
            K = _fit(t, g['y'], omega, amp)
            e_fit = float(np.abs(np.asarray(g['K']) - K).max()
                          / np.abs(K_lin).min())
            assert e_fit <= TOL_FIT, f'gain K off the own fit: {e_fit:.3e}'
            Ks.append(K)
            Ks2.append(_fit(t, g['y'], omega, amp, harmonic2=True))
        even = 0.5 * (Ks[0] + Ks[1])
        odd = 0.5 * (Ks[0] - Ks[1])
        odd2 = 0.5 * (Ks2[0] - Ks2[1])
        rows[a] = dict(E=float(np.max(np.abs(even - K_lin) / np.abs(K_lin))),
                       odd=float(np.max(np.abs(odd) / np.abs(K_lin))),
                       odd_2w=float(np.max(np.abs(odd2) / np.abs(K_lin))))
    _VN1[key] = rows
    return rows


VN1_CASES = [(n, b, w) for w in (1.0, 10.0) for b in ('fv_critical', 'system')
             for n in ('tZ', 'tN_1g', 'tN_2g')]
VN1_DEFAULT = ('tZ', 'fv_critical', 1.0)


@pytest.mark.parametrize('name,base,omega', VN1_CASES)
def test_VN1_linear_limit_even_part(name, base, omega, record_property):
    """V-N1 (the +-a even part is judged): E(2a)/E(a) in [3.5, 4.5]
    where E(a) > 1e-7, E(5e-3) <= 2e-4; the odd part reported."""
    if (name, base, omega) != VN1_DEFAULT and not _full():
        pytest.skip('V-N1 beyond tZ fv_critical 1 rad/s is behind '
                    'MSRNOISE_TD_FULL=1')
    rows = _vn1(name, base, omega)
    for a in VN1_AMPS:
        record_property(f'VN1_E[{a}]', repr(rows[a]['E']))
        record_property(f'VN1_odd_over_a[{a}]', f'{rows[a]["odd"] / a:.4e}')
        record_property(f'VN1_odd_over_a_2w[{a}]',
                        f'{rows[a]["odd_2w"] / a:.4e}')
    fails = []
    for big, small in zip(VN1_AMPS[:-1], VN1_AMPS[1:]):
        e_small = rows[small]['E']
        if e_small > VN1_FLOOR:
            ratio = rows[big]['E'] / e_small
            record_property(f'VN1_ratio[{big}/{small}]', f'{ratio:.4f}')
            if not VN1_RATIO[0] <= ratio <= VN1_RATIO[1]:
                fails.append(f'ratio {big}/{small} = {ratio:.4f}')
        else:
            record_property(f'VN1_ratio[{big}/{small}]', 'not judged (E <= 1e-7)')
    e5 = rows[VN1_AMPS[-1]]['E']
    if not e5 <= VN1_BOUND:
        fails.append(f'E(5e-3) = {e5:.3e}')
    assert not fails, f'V-N1 {name} {base} {omega}: ' + '; '.join(fails)


@pytest.mark.skipif(not _full(), reason='window dependence is behind '
                    'MSRNOISE_TD_FULL=1 (reported, not judged)')
def test_VN1_odd_part_window_dependence(record_property):
    """Reported: the odd part per a and the even part per a^2 on the windows
    [j t_s, j t_s + 10 T], j = 1, 2, 3 (tZ fv_critical, 1 rad/s, a = 0.01),
    against the linear run on the same windows; the odd part also from the
    stepping and fit rule basis plus cos 2wt, sin 2wt."""
    tds = _tds('tZ', 'fv_critical', 64)
    omega, a = 1.0, 1e-2
    T = 2.0 * math.pi / omega
    t_s = td.settle_time(tds, omega)
    t_end = 3.0 * t_s + 10.0 * T
    dets = _abs_detectors(1)
    ds = td.step_size(tds, omega, VN1_N)
    lin = td.integrate(tds, MODE, td.Sinusoid(omega, 1.0), dt=ds, t_end=t_end,
                       linear=True, detectors=dets)
    runs = [td.integrate(tds, MODE, td.Sinusoid(omega, s * a * U0), N=VN1_N,
                         t_end=t_end, detectors=dets) for s in (1.0, -1.0)]
    for j in (1, 2, 3):
        w0, w1 = j * t_s, j * t_s + 10.0 * T

        def window_fit(run, amp, harmonic2=False):
            t = np.asarray(run['t_all'])
            y = np.asarray(run['y_all'])
            sel = (t >= w0 - 1e-9) & (t <= w1 + 1e-9)
            return _fit(t[sel], y[sel], omega, amp, harmonic2=harmonic2)
        K_lin = window_fit(lin, 1.0)
        Kp = window_fit(runs[0], a * U0)
        Km = window_fit(runs[1], -a * U0)
        odd = float(np.max(np.abs(0.5 * (Kp - Km)) / np.abs(K_lin))) / a
        even = float(np.max(np.abs(0.5 * (Kp + Km) - K_lin)
                            / np.abs(K_lin))) / a ** 2
        odd_2w = float(np.max(
            np.abs(0.5 * (window_fit(runs[0], a * U0, True)
                          - window_fit(runs[1], -a * U0, True)))
            / np.abs(K_lin))) / a
        record_property(f'window_{j}ts_odd_over_a', f'{odd:.4e}')
        record_property(f'window_{j}ts_odd_over_a_2w', f'{odd_2w:.4e}')
        record_property(f'window_{j}ts_even_over_a2', f'{even:.4e}')
        assert math.isfinite(odd) and math.isfinite(even)
        assert math.isfinite(odd_2w)


# ---------------------------------------------------------------------------
# V-R2 refusals (flow model and API)
# ---------------------------------------------------------------------------
def _flow(tds, law, **kw):
    kw.setdefault('t_end', 1.0)
    return td.integrate(tds, MODE, law, linear=False, **kw)


@pytest.mark.parametrize('amp', [U0, -U0, 1.5 * U0, -3.0 * U0])
def test_VR2_amplitude_at_or_beyond_u0(amp):
    tds = _tds('tZ', 'system', 32)
    with pytest.raises(ValueError, match=r'\|a\|'):
        _flow(tds, td.Sinusoid(1.0, amp), N=16)
    with pytest.raises(ValueError, match=r'\|a\|'):
        _flow(tds, td.FlowStep(amp), m=8)
    with pytest.raises(ValueError, match=r'\|a\|'):
        td.gain(tds, MODE, _abs_detectors(1), 1.0, amp, N=16)


def test_VR2_amplitude_just_below_u0_accepted():
    tds = _tds('tZ', 'system', 32)
    run = _flow(tds, td.Sinusoid(1.0, 0.9 * U0), N=16, t_end=2.0)
    assert run['clock']['a'] == 0.9
    assert np.all(np.asarray(run['clock']['dt']) > 0.0)


def test_VR2_dt_refused():
    tds = _tds('tZ', 'system', 32)
    ds = td.step_size(tds, 1.0, 16)
    with pytest.raises(ValueError, match=r'dt= is refused'):
        _flow(tds, td.Sinusoid(1.0, 1.0), dt=ds)
    with pytest.raises(ValueError, match=r'dt= is refused'):
        _flow(tds, td.Sinusoid(1.0, 1.0), dt=ds, N=16)


@pytest.mark.parametrize('kw', [{}, {'N': 16, 'm': 8}])
def test_VR2_exactly_one_of_N_m(kw):
    tds = _tds('tZ', 'system', 32)
    with pytest.raises(ValueError, match='exactly one of N'):
        _flow(tds, td.Sinusoid(1.0, 1.0), **kw)


def test_VR2_m_and_flowstep_rules():
    t0 = _tds('t0', 'system', 32)
    tz = _tds('tZ', 'system', 32)
    with pytest.raises(ValueError, match='delayed loop'):
        _flow(t0, td.Sinusoid(1.0, 1.0), m=8)
    with pytest.raises(ValueError, match='no period'):
        _flow(tz, td.FlowStep(1.0), N=16)
    with pytest.raises(ValueError):
        _flow(t0, td.FlowStep(1.0), N=16)
    with pytest.raises(ValueError):
        _flow(t0, td.FlowStep(1.0), m=8)
    for bad in (0, -1, 1.5, True, '8'):
        with pytest.raises(ValueError, match='m must be'):
            _flow(tz, td.Sinusoid(1.0, 1.0), m=bad)
    for bad in (float('nan'), float('inf'), True, '1.0', 1j):
        with pytest.raises(ValueError, match='FlowStep amplitude'):
            td.FlowStep(bad)


def test_VR2_flowstep_only_on_the_nonlinear_flow_run():
    """A FlowStep is refused on the linear path, by forcing_at, and with any
    other mode; Sinusoid stays the only law of the linear modes."""
    tz = _tds('tZ', 'system', 32)
    ds = td.step_size(tz, 1.0, 16)
    law = td.FlowStep(1.0)
    with pytest.raises(ValueError, match='FlowStep'):
        td.integrate(tz, MODE, law, dt=ds, t_end=4 * ds, linear=True)
    with pytest.raises(ValueError, match='FlowStep'):
        td.forcing_at(tz, MODE, law, 0.1)
    with pytest.raises(ValueError, match='FlowStep'):
        td.integrate(tz, td.VelocityMode('advected'), law, m=8, t_end=1.0,
                     linear=False)


@pytest.mark.parametrize('mode', [
    td.VelocityMode('advected', 'advective', 'unmodulated'),
    td.VelocityMode('advected', 'conservative', 'modulated'),
    td.VelocityMode(0.0, 'advective', 'unmodulated'),
    td.VelocityMode(0.03, 'advective', 'modulated'),
], ids=['adv_adve_unm', 'adv_cons_mod', 'k0_adve_unm', 'k003_adve_mod'])
def test_VR2_nonlinear_only_circuit_wide(mode):
    """linear=False stays refused for every mode but (k = 0.0,
    'modulated'), with or without N, m or dt."""
    tz = _tds('tZ', 'system', 32)
    ds = td.step_size(tz, 1.0, 16)
    msg = 'no consistent nonlinear 1-D state'
    for kw in (dict(N=16), dict(m=8), dict(dt=ds)):
        with pytest.raises(ValueError, match=msg):
            td.integrate(tz, mode, td.Sinusoid(1.0, 1.0), t_end=1.0,
                         linear=False, **kw)
    with pytest.raises(ValueError, match=msg):
        td.gain(tz, mode, _abs_detectors(1), 1.0, 1.0, N=16)


def test_VR2_scheme_feedback_stagnant_percell_open_inlet():
    tz = _tds('tZ', 'system', 32)
    with pytest.raises(ValueError, match='scheme'):
        _flow(tz, td.Sinusoid(1.0, 1.0), N=16, scheme='rk4')
    run = _flow(tz, td.Sinusoid(1.0, 1.0), N=16, scheme='be')
    assert run['record']['scheme'] == 'be'
    # feedback: the system's own model and the keyword
    from msrnoise import feedback as fbm
    system = _system('tZ', 32)
    tm = fbm.ThermalModel(power_W=1.0e+6,
                          salt_heat_capacity_J_per_K=3.6e+5 * LENGTH / system.u,
                          graphite_heat_capacity_J_per_K=6.444e+6,
                          conductance_W_per_K=3.6e+4, salt_power_fraction=0.934,
                          loop_return_fraction_T=0.0,
                          sink_conductance_W_per_K=None, nodes=1)
    model = fbm.FeedbackModel(tm, fbm.ProductionChannels(-8.712e-5, -6.66e-5))
    built = td.from_noise_system(system, feedback=model)
    with pytest.raises(ValueError, match='feedback'):
        _flow(built, td.Sinusoid(1.0, 1.0), N=16)
    with pytest.raises(ValueError, match='feedback'):
        _flow(tz, td.Sinusoid(1.0, 1.0), N=16, feedback=model)
    with pytest.raises(ValueError, match='feedback'):
        td.gain(built, MODE, _abs_detectors(1), 1.0, 1.0, N=16)
    # stagnant and per-cell systems
    with pytest.raises(ValueError, match='stagnant'):
        _flow(td.from_noise_system(_tS()), td.Sinusoid(1.0, 1.0), N=16)
    p = flowing._group_arrays(MED_1G)
    st = surrogate.lambda_mode(mesh.slab_1d(LENGTH, 32), p['D'], p['v'],
                               p['sigma_a'], p['nu_sigma_f'], list(PRE_1G),
                               u=20.0, groups=1, left='reflecting',
                               right='reflecting', loop_time_s=2.0,
                               return_fraction=0.9)
    with pytest.raises(ValueError, match='per-cell'):
        _flow(td.from_static_state(st), td.Sinusoid(1.0, 1.0), N=16)
    # an open inlet has no loop to modulate
    with pytest.raises(ValueError, match='loop'):
        _flow(td.from_noise_system(_tO()), td.Sinusoid(1.0, 1.0), N=16)


def test_VR2_N_m_refused_elsewhere_dt_required():
    tz = _tds('tZ', 'system', 32)
    ds = td.step_size(tz, 1.0, 16)
    absm = ns.absorption_mode('A', shape=ns.uniform(), groups=0,
                              unit=ns.RELATIVE, coefficient=1.0)
    law = td.Sinusoid(1.0, 1.0)
    for kw in (dict(N=16), dict(m=8)):
        with pytest.raises(ValueError, match='fluid clock'):
            td.integrate(tz, absm, law, dt=ds, t_end=4 * ds, **kw)
        with pytest.raises(ValueError, match='fluid clock'):
            td.integrate(tz, MODE, law, dt=ds, t_end=4 * ds, linear=True, **kw)
    with pytest.raises(ValueError, match='dt'):
        td.integrate(tz, absm, law, t_end=4 * ds)
    with pytest.raises(ValueError, match='dt'):
        td.integrate(tz, MODE, law, t_end=4 * ds, linear=True)


def test_gain_flow_record():
    """gain with the circuit-wide mode and linear=False (the default) runs
    the fluid clock: dt is ds, the record carries the clock and the
    nonlinear velocity block."""
    tz = _tds('tZ', 'system', 32)
    g = td.gain(tz, MODE, _abs_detectors(1), 1.0, 0.01 * U0, N=16)
    assert g['dt'] == td.step_size(tz, 1.0, 16)
    rec = g['record']
    assert rec['clock']['a'] == 0.01 and rec['clock']['N'] == 16
    assert rec['clock']['dt_min'] < g['dt'] < rec['clock']['dt_max']
    assert rec['velocity']['nonlinear'] is True
    assert np.all(np.isfinite(np.asarray(g['K'])))


def test_window_samples_on_the_clock():
    """The window samples are the clock's step times in [w0, w1]
    (non-uniform t), with the detector values of those steps."""
    tz = _tds('tZ', 'system', 32)
    dets = _abs_detectors(1)
    w0, w1 = 5.0, 15.0
    run = td.integrate(tz, MODE, td.Sinusoid(1.0, 0.3 * U0), N=16, t_end=20.0,
                       detectors=dets, window=(w0, w1))
    t = np.asarray(run['clock']['t'])
    assert np.array_equal(np.asarray(run['t_all']), t)
    sel = (t >= w0 - 1e-9) & (t <= w1 + 1e-9)
    assert sel.sum() >= 20
    assert np.array_equal(np.asarray(run['t']), t[sel])
    assert np.array_equal(np.asarray(run['y']), np.asarray(run['y_all'])[sel])
    assert np.ptp(np.diff(t[sel])) > 0.1 * np.diff(t[sel]).mean()


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_a_flow_run_that_ends_not_finite_raises(value):
    """The nonlinear flow-rate run judges its last state too: here only the source of its last
    step is not finite, and no detector is asked for."""
    tds = td.from_noise_system(_tN_1g(16))

    def run(last):
        return td.integrate(tds, MODE, td.FlowStep(2.0), m=64, t_end=1.0, linear=False,
                            extra_source=lambda t: np.full(tds.n_state, last if t > 0.9 else 0.0))
    assert np.all(np.isfinite(run(0.0)['dx_all']))
    with pytest.raises(FloatingPointError,
                       match='non-finite state or detector series at the end of the run'):
        run(value)


@pytest.mark.parametrize('series', ['window', 'decimated'])
def test_one_detector_series_of_a_flow_run_that_overflows_raises(monkeypatch, series):
    """As on the run without a flow change: the state stays finite, and one series alone holds
    a sum that is not."""
    tds = td.from_noise_system(_tN_1g(16))
    if series == 'window':
        monkeypatch.setattr(td, '_DECIMATE_MAX', 1)
    window = (0.0, 1.0 if series == 'window' else 0.4)

    def run(weight):
        return td.integrate(tds, MODE, td.FlowStep(2.0), m=64, t_end=1.0, linear=False,
                            window=window,
                            detectors=(ns.Detector('d', kind='uniform', groups=[weight]),),
                            extra_source=lambda t: np.full(tds.n_state, 1e300 if t > 0.5 else 0.0))
    out = run(1.0)
    assert np.all(np.isfinite(out['y'])) and np.all(np.isfinite(out['y_all']))
    with np.errstate(over='ignore', invalid='ignore'):
        with pytest.raises(FloatingPointError,
                           match='non-finite state or detector series at the end of the run'):
            run(1e12)
