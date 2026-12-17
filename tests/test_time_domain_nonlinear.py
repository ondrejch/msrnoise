"""Nonlinear and manufactured-solution tests (card TASK-20261025-03 P1):
M-1, N-1, N-2.

Independent constructions (written here, never imported from time_domain):
* the manufactured solution Phi_c(x) f(t) and its exact extra_source, with
  M, the loop coefficient and dA(t) built from the system's medium and
  precursors (card D1, D3, D5), A0 from flowing.coupled_block at omega = 0,
  open inlet (D-1 ties the solver's A0 to it bit for bit);
* dA (card D5) as a dense matrix, compared entry by entry with the solver's
  ``perturb_matrix`` (the bilinear term of every nonlinear run);
* the two-equation stagnant ODE integrated by scipy.integrate.solve_ivp, for
  a relative absorption and a relative fission perturbation;
* the gain-fit estimator of D8.

The default run judges N-1 on the fission perturbation at 0.1 rad/s.
MSRNOISE_TD_FULL=1 adds the absorption perturbation at 0.1 rad/s, both
kinds at 1 and 10 rad/s, the N-1 order nodes (N=512) and the 2-group
manufactured solution (``_N1_DEFAULT_SKIP`` and the skip marks name them).
Those nodes are past the card's 180 s budget (owl's times).

Owner ruling 3 of 2026-10-27 (post-results, card execution record, fix
round R1): the 2-G fixture's backward-Euler order band [0.9, 1.1] is judged
on the pairs (512, 1024) and (1024, 2048) (was (64, 128) and (128, 256));
Crank-Nicolson, and the 1-G fixture's two schemes, are unchanged.

Owner ruling "Add fission N-1" (2026-10-27, after the verifier of record,
REV-1041a30-02): N-1 also runs a uniform relative fission perturbation on
tS against the two-equation ODE with fission perturbed in both places
(prompt ``(1 - beta) nu_sigma_f (1 + p)``, births ``beta nu_sigma_f
(1 + p)``), with N-1's bound 2e-4, amplitudes, frequencies and order rule.
Before, N-1 ran the absorption perturbation only.

REV-1041a30-01 (2026-10-27): M-1's manufactured source no longer takes
``M``, ``A0``, the loop coefficient or ``perturb_matrix`` from the solver.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import eval_legendre

from msrnoise import flowing, mesh, noise_sim as ns
from msrnoise import time_domain as td

MED_1G = dict(D=1.0, v=2.2e+5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=20.0)
PRE_1G = [{'beta': 0.0064, 'lambda': 0.0784}]
MED_2G = dict(D=[1.45, 0.85], v=[1.8e+7, 4.0e+5],
              sigma_a=[2.0e-3, 1.73e-2], nu_sigma_f=[1.0e-3, 2.02e-2],
              u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
              chi_prompt=[1.0, 0.0])
PRE_2G = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
BAND = (0.1, 1e3)


def _relmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def _ns_kernel(system, mode, detectors, omega):
    """noise_sim.kernel on a scalar omega, returning a (D,) response."""
    return ns.kernel(system, [mode], detectors,
                     np.array([float(omega)], dtype=float))['K'][0, :, 0]


def _tZ(n=32):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_1G, PRE_1G, 2.0, 0.9,
                             verified_band_rad_s=BAND,
                             left='zero_flux', right='reflecting')


def _tN_2g_looped(n=32):
    m = mesh.slab_1d(100.0, n)
    return ns.flowing_system(m, MED_2G, PRE_2G, 2.0, 0.9,
                             verified_band_rad_s=BAND)


def _tS(n=64):
    m = mesh.slab_1d(100.0, n)
    return ns.stagnant_system(m, dict(MED_1G, u=0.0), PRE_1G,
                              verified_band_rad_s=BAND)


@pytest.fixture
def tZ():
    return _tZ()


@pytest.fixture
def tN_2g_looped():
    return _tN_2g_looped()


@pytest.fixture
def tS():
    return _tS()


# ---------------------------------------------------------------------------
# Independent pieces of the semi-discrete system (card D1, D3, D5)
# ---------------------------------------------------------------------------
def _group_data(system):
    """(v (G,), chi_prompt (G,), beta (C, G)) of the system's medium and
    precursors, read from the NoiseSystem (never from time_domain).
    ``beta[i, h]`` is family i's delayed fraction of fissioning group h."""
    G, C = system.G, system.C
    med = system.medium
    v = np.broadcast_to(np.asarray(med['v'], dtype=float).reshape(-1),
                        (G,)).copy()
    chi = med.get('chi_prompt')
    chi = (np.ones(1) if chi is None
           else np.asarray(chi, dtype=float).reshape(-1))
    assert chi.shape == (G,)
    beta = np.zeros((C, G))
    for i, p in enumerate(system.precursors):
        beta[i] = np.broadcast_to(np.asarray(p['beta'], dtype=float)
                                  .reshape(-1), (G,))
    return v, chi, beta


def _dA_dense(system, dsa, dnu):
    """dA of card D5 as a dense (n(G+C), n(G+C)) matrix, in the block
    layout (phi_1..phi_G, C_1..C_C, n cells each). ``dsa``, ``dnu``: (G, n)
    per-cell deltas of sigma_a and nu_sigma_f. Absorption: ``+dsa_g`` on the
    group's own flux diagonal; fission of group h: the prompt part
    ``-chi_g (1 - B_h) dnu_h`` on neutron row g, column h, with
    ``B_h = sum_i beta_ih``, and the births ``-beta_ih dnu_h`` on precursor
    row i, column h (the FV block's two places for nu_sigma_f)."""
    n, G, C = system.n, system.G, system.C
    _, chi, beta = _group_data(system)
    dsa = np.asarray(dsa, dtype=float)
    dnu = np.asarray(dnu, dtype=float)
    out = np.zeros((n * (G + C), n * (G + C)))
    cells = np.arange(n)
    for g in range(G):
        out[g * n + cells, g * n + cells] += dsa[g]
    for h in range(G):
        b_h = float(beta[:, h].sum())
        for g in range(G):
            out[g * n + cells, h * n + cells] += -(1.0 - b_h) * chi[g] * dnu[h]
        for i in range(C):
            out[(G + i) * n + cells, h * n + cells] += -beta[i, h] * dnu[h]
    return out


def _mass_diagonal(system):
    """The diagonal of M (card F3): 1/v_g on group g's rows, 1 on every
    precursor row."""
    n, C = system.n, system.C
    v, _, _ = _group_data(system)
    return np.concatenate([np.full(n, 1.0 / vg) for vg in v]
                          + [np.ones(n * C)])


def _A0_flowing(system):
    """A0 (card D1): the real part of flowing.coupled_block at omega = 0,
    open inlet (its imaginary part is exactly 0)."""
    a = flowing.coupled_block(system.mesh, system.medium,
                              list(system.precursors), 0.0, None, 1.0,
                              left=system.faces[0],
                              right=system.faces[1]).tocsr()
    assert np.all(np.asarray(a.data).imag == 0)
    return a.real


def _loop_coefficients(system):
    """(rows, cols, coeff) of the delayed loop (card D1, F2): family i's
    inlet row gets ``-(u/dx_0) r exp(-lambda_i tau)`` times the last cell's
    precursor deviation at t - tau."""
    n, G = system.n, system.G
    tau = float(system.loop_time_s)
    assert tau > 0.0
    r = float(system.return_fraction)
    rate0 = float(system.u) / float(system.mesh.cell_widths[0])
    rows = [(G + i) * n for i in range(system.C)]
    cols = [(G + i) * n + n - 1 for i in range(system.C)]
    coeff = np.array([-rate0 * r * math.exp(-float(p['lambda']) * tau)
                      for p in system.precursors])
    return rows, cols, coeff


def _tX_2g_two_families(n=32):
    """A 2-G system for the dA check only: two precursor families whose
    delayed fractions differ by group (B_0 = 7.4e-3, B_1 = 5.0e-3) and a
    prompt spectrum with both groups nonzero, so that the fissioning
    group's B_h and the receiving group's chi_g cannot be swapped unseen
    (the card's 2-G fixture has equal fractions and chi_prompt [1, 0])."""
    med = dict(MED_2G, chi_prompt=[0.95, 0.05])
    pre = [{'beta': [6.4e-3, 3.0e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784},
           {'beta': [1.0e-3, 2.0e-3], 'chi': [0.9, 0.1], 'lambda': 1.2}]
    return ns.flowing_system(mesh.slab_1d(100.0, n), med, pre, 2.0, 0.9,
                             verified_band_rad_s=BAND)


@pytest.fixture
def tX():
    return _tX_2g_two_families()


@pytest.mark.parametrize('name', ['tZ', 'tN_2g_looped', 'tS', 'tX'])
def test_dA_matches_D5_construction(name, request):
    """The solver's dA (``perturb_matrix``, the bilinear term of every
    nonlinear run) equals the card's D5 construction written here, entry by
    entry, for random per-cell deltas of sigma_a and nu_sigma_f in every
    group (4 eps of the largest entry; the matrices are built from the same
    products). A dropped birth term, full fission on the neutron rows, the
    prompt spectrum of the fissioning group, or the delayed fraction of the
    receiving group (tX) moves entries by 1e-3 of the largest or more."""
    system = request.getfixturevalue(name)
    tds = td.from_noise_system(system)
    rng = np.random.default_rng(20261027)
    G, n = system.G, system.n
    dsa = 1e-2 * rng.uniform(-1.0, 1.0, (G, n))
    dnu = 1e-2 * rng.uniform(-1.0, 1.0, (G, n))
    got = tds.perturb_matrix(dsa, dnu).toarray()
    ref = _dA_dense(system, dsa, dnu)
    assert got.shape == ref.shape and got.dtype == float
    err = float(np.abs(got - ref).max())
    eps = np.finfo(float).eps
    assert err <= 4 * eps * np.abs(ref).max(), \
        f'dA differs from D5 ({name}): {err:.3e} of {np.abs(ref).max():.3e}'


# ---------------------------------------------------------------------------
# M-1 Manufactured solution in time
# ---------------------------------------------------------------------------
def _manufactured_extra_source(system, dx_m_fn, dx_m_deriv_fn, omega, amp):
    """extra_source(t) = M dx_m' + A0 dx_m + L[dx_m] + dA(t)(x0 + dx_m),
    every piece built here (REV-1041a30-01): M, the loop coefficient and dA
    from the system's medium and precursors, A0 from
    flowing.coupled_block, x0's flux part the system's phi0. The mode is
    M-1's combined uniform relative absorption plus fission of group 0 at
    amplitude ``amp``, cosine start: ``dsa_0 = amp cos(omega t)
    sigma_a,0``, ``dnu_0 = amp cos(omega t) nu_sigma_f,0`` in every cell
    (the system's critical values)."""
    n, G, C = system.n, system.G, system.C
    M_diag = _mass_diagonal(system)
    A0 = _A0_flowing(system)
    rows, cols, coeff = _loop_coefficients(system)
    tau = float(system.loop_time_s)
    sa0 = float(system.group_values('sigma_a')[0])
    nf0 = float(system.group_values('nu_sigma_f')[0])
    x0 = np.zeros(n * (G + C))
    x0[:n * G] = np.asarray(system.phi0, dtype=float).ravel()

    def loop_term(t):
        # L[dx_m] = -(u/dx0) r exp(-lambda tau) C_out(t - tau) on the inlet
        # rows, the manufactured history defined for all t (zero for t < 0).
        out = np.zeros(n * (G + C))
        out[rows] = coeff * np.asarray(dx_m_fn(t - tau))[cols]
        return out

    def dA(t):
        c = amp * math.cos(omega * t)
        dsa = np.zeros((G, n))
        dnu = np.zeros((G, n))
        dsa[0] = c * sa0
        dnu[0] = c * nf0
        return _dA_dense(system, dsa, dnu)

    def es(t):
        dx = np.asarray(dx_m_fn(t), dtype=float)
        dxp = np.asarray(dx_m_deriv_fn(t), dtype=float)
        return (M_diag * dxp + np.asarray(A0 @ dx).ravel()
                + loop_term(t) + dA(t) @ (x0 + dx))

    return es


def _run_mms(system, n=32, scheme='cn', ms=(32, 64, 128, 256)):
    tds = td.from_noise_system(system)
    n_cells, G, C = system.n, system.G, system.C
    L = system.mesh.length
    x = system.mesh.cell_centers
    omega_p = 2.0
    amp = 0.05
    mode = ns.combined_mode(
        'MMS_combo',
        ns.absorption_mode('A', shape=ns.uniform(), groups=0,
                           unit=ns.RELATIVE, coefficient=1.0),
        ns.fission_mode('F', shape=ns.uniform(), groups=0,
                        unit=ns.RELATIVE, coefficient=1.0))

    def f_scalar(t):
        if t < 0:
            return 0.0
        return t * t * (math.exp(-t / 2.0) + 0.2 * math.sin(2.0 * t + 0.3))

    def f_deriv(t):
        if t < 0:
            return 0.0
        e = math.exp(-t / 2.0)
        s = math.sin(2.0 * t + 0.3)
        c = math.cos(2.0 * t + 0.3)
        return 2 * t * (e + 0.2 * s) + t * t * (-0.5 * e + 0.4 * c)

    def Phi(c):
        return (1.0 + 0.5 * np.cos(np.pi * x / L)) * (1.0 + 0.25 * c)

    def dx_m(t):
        f = f_scalar(t)
        out = np.empty(n_cells * (G + C))
        for c in range(G + C):
            out[c * n_cells:(c + 1) * n_cells] = Phi(c) * f
        return out

    def dx_m_deriv(t):
        fp = f_deriv(t)
        out = np.empty(n_cells * (G + C))
        for c in range(G + C):
            out[c * n_cells:(c + 1) * n_cells] = Phi(c) * fp
        return out

    # The loop history for t <= 0 is zero because f(t)=0 there.
    def history(t):
        return np.zeros(C)

    extra = _manufactured_extra_source(system, dx_m, dx_m_deriv, omega_p,
                                       amp)
    # dt = tau/m on the loop cases; the card's m are 32, 64, 128 and 256,
    # and the 2-G backward-Euler control runs m = 512, 1024 and 2048
    # (ruling 3, owner 2026-10-27).
    tau = system.loop_time_s
    results = []
    for m in ms:
        dt = tau / m
        run = td.integrate(tds, mode,
                           td.Sinusoid(omega_p, amp, 'cos'),
                           dt=dt, t_end=4.0, scheme=scheme, linear=False,
                           extra_source=extra, history=history)
        times = run['t_all']
        # restrict to [0,4] (t_end already is 4)
        dx_num = run['dx_all']
        dx_ex = np.array([dx_m(t) for t in times])
        scale = np.abs(dx_ex).max()
        err = np.abs(dx_num - dx_ex).max() / scale
        results.append((m, err))
    return results


def _mms_order(errors):
    return [math.log2(errors[i][1] / errors[i + 1][1])
            for i in range(len(errors) - 1)]


def _record_mms(record_property, label, errors):
    """E(m) per m (exact doubles) and the observed orders, recorded."""
    for m, e in errors:
        record_property(f'{label}_E[m={m}]', repr(float(e)))
    for (m1, _), (m2, _), o in zip(errors[:-1], errors[1:],
                                   _mms_order(errors)):
        record_property(f'{label}_order({m1},{m2})', f'{o:.4f}')


# Ruling 3 (owner, 2026-10-27, post-results): the 2-G fixture's
# backward-Euler band [0.9, 1.1] is judged on the pairs (512, 1024) and
# (1024, 2048), where it is first order; on (64, 128) it was still
# pre-asymptotic (1.619). Crank-Nicolson keeps the card's pairs, and the 1-G
# fixture keeps both.
M1_2G_BE_MS = (512, 1024, 2048)


@pytest.mark.skipif(not bool(int(os.environ.get('MSRNOISE_TD_FULL', 0))),
                    reason='M-1 2-G MMS is behind MSRNOISE_TD_FULL')
def test_M1_manufactured_2g(tN_2g_looped, record_property):
    cn = _run_mms(tN_2g_looped, scheme='cn')
    orders = _mms_order(cn)
    be = _run_mms(tN_2g_looped, scheme='be', ms=M1_2G_BE_MS)
    be_orders = _mms_order(be)
    cn_pairs = ((64, 128), (128, 256))
    be_pairs = tuple(zip(M1_2G_BE_MS[:-1], M1_2G_BE_MS[1:]))
    _record_mms(record_property, 'M1_2G_CN', cn)
    _record_mms(record_property, 'M1_2G_BE', be)
    for m_pair, o in zip(cn_pairs, orders[1:]):
        record_property(f'M1_2G_CN_order{m_pair}', f'{o:.4f}')
    for m_pair, o in zip(be_pairs, be_orders):
        record_property(f'M1_2G_BE_order{m_pair}', f'{o:.4f}')
    for m_pair, o in zip(cn_pairs, orders[1:]):
        assert 1.8 <= o <= 2.2, f'M-1 2G CN order {m_pair}: {o:.3f}'
    assert be_pairs == ((512, 1024), (1024, 2048))
    for m_pair, o in zip(be_pairs, be_orders):
        assert 0.9 <= o <= 1.1, f'M-1 2G BE order {m_pair}: {o:.3f}'


def test_M1_manufactured_1g(tZ, record_property):
    cn = _run_mms(tZ, scheme='cn')
    orders = _mms_order(cn)
    _record_mms(record_property, 'M1_1G_CN', cn)
    for m_pair, o in zip(((64, 128), (128, 256)), orders[1:]):
        assert 1.8 <= o <= 2.2, f'M-1 1G CN order {m_pair}: {o:.3f}'
    be = _run_mms(tZ, scheme='be')
    be_orders = _mms_order(be)
    _record_mms(record_property, 'M1_1G_BE', be)
    for m_pair, o in zip(((64, 128), (128, 256)), be_orders[1:]):
        assert 0.9 <= o <= 1.1, f'M-1 1G BE order {m_pair}: {o:.3f}'


# ---------------------------------------------------------------------------
# N-1 Nonlinear against independent ODE
# ---------------------------------------------------------------------------
def _fit_gain_independent(t, y, omega, amplitude, start='cos'):
    """D8 estimator written independently in the test."""
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    tau = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
    A = np.column_stack([
        np.cos(omega * t), np.sin(omega * t),
        eval_legendre(0, tau), eval_legendre(1, tau),
        eval_legendre(2, tau), eval_legendre(3, tau)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = coef[0], coef[1]
    if start == 'cos':
        K = (a - 1j * b) / amplitude
    else:
        K = (b + 1j * a) / amplitude
    return K


def _ode_gain(system, omega, amplitude, t_win, kind='absorption'):
    """Integrate the two-equation stagnant ODE and fit on ``t_win``.

    ``t_win`` is the solver's own D7 window, so both gains use one set of
    sample times (card N-1). The settle is max(10 T, 20/lambda), not 10 T.
    ``kind`` is the perturbed coefficient, ``p(t) = amplitude cos(omega t)``
    relative: ``'absorption'`` takes sigma_a (1 + p); ``'fission'`` takes
    nu_sigma_f (1 + p) in both places it acts, the prompt production
    ``(1 - beta) nu_sigma_f (1 + p)`` and the births
    ``beta nu_sigma_f (1 + p)``.
    """
    med = system.medium
    v = float(med['v'])
    sigma_a = float(med['sigma_a'])
    nu_sf = float(med['nu_sigma_f'])
    beta = float(system.precursors[0]['beta'])
    lam = float(system.precursors[0]['lambda'])
    phi0 = float(system.phi0[0, 0])

    if kind == 'absorption':
        def rhs(t, y):
            phi, C = y
            p = amplitude * math.cos(omega * t)
            dphi = v * (-(sigma_a * (1.0 + p) - (1.0 - beta) * nu_sf) * phi
                        + lam * C)
            dC = beta * nu_sf * phi - lam * C
            return [dphi, dC]
    elif kind == 'fission':
        def rhs(t, y):
            phi, C = y
            nu_t = nu_sf * (1.0 + amplitude * math.cos(omega * t))
            dphi = v * (-(sigma_a - (1.0 - beta) * nu_t) * phi + lam * C)
            dC = beta * nu_t * phi - lam * C
            return [dphi, dC]
    else:
        raise ValueError(f'unknown N-1 kind {kind!r}')

    C0 = beta * nu_sf * phi0 / lam
    t_win = np.asarray(t_win, dtype=float)
    sol = solve_ivp(rhs, [0.0, float(t_win[-1])], [phi0, C0], method='DOP853',
                    rtol=1e-12, atol=1e-14 * phi0, dense_output=True)
    if not sol.success:
        raise RuntimeError(f'N-1 ODE did not finish: {sol.message}')
    phi_win = sol.sol(t_win)[0]
    y = (phi_win - phi0) / phi0
    return _fit_gain_independent(t_win, y, omega, amplitude, 'cos')


N1_KINDS = ('absorption', 'fission')
N1_AMPLITUDES = (0.32, 0.08, 0.02, 0.005)


def _n1_mode(kind):
    """N-1's mode: uniform relative absorption (card N-1) or uniform
    relative fission (owner ruling "Add fission N-1", 2026-10-27), group
    0."""
    if kind == 'absorption':
        return ns.absorption_mode('A', shape=ns.uniform(), groups=0,
                                  unit=ns.RELATIVE)
    return ns.fission_mode('F', shape=ns.uniform(), groups=0,
                           unit=ns.RELATIVE)


def _n1_detectors():
    return [ns.Detector('own', kind='uniform', groups=0, normalization='own')]


def _td_run_stagnant(system, mode, omega, amplitude, N=256, linear=False):
    return td.gain(td.from_noise_system(system), mode, _n1_detectors(), omega,
                   amplitude, N=N, linear=linear, start='cos', scheme='cn')


# Default-leg budget (card: 180 s for the two modules together, on owl's
# times, owner ruling after R1). With the fission N-1 added the default leg
# took 259.2 s on owl (6 threads, both modules alone, run r2-default-noskip,
# load 10-17), so the slowest default nodes run with MSRNOISE_TD_FULL=1 only
# (owner budget rule), slowest first: N-1[1.0-absorption] (43.9 s),
# N-1[1.0-fission] (38.1 s) and N-1[0.1-absorption] (30.1 s); with the first
# two only the leg still took 198.2 s (load 12-19). The default leg keeps
# N-1[0.1-fission], which also exercises the bilinear term's fission
# entries (and MU5, the dropped dA dx, is killed there and by M-1 1-G).
_N1_DEFAULT_SKIP = {('absorption', 1.0), ('fission', 1.0),
                    ('absorption', 0.1)}


def _n1_gate(kind, omega, *, order=False):
    if os.environ.get('MSRNOISE_TD_FULL', '0') == '1':
        return
    if order:
        pytest.skip('the N-1 order nodes are behind MSRNOISE_TD_FULL')
    if float(omega) == 10.0:
        pytest.skip('N-1 at 10 rad/s is behind MSRNOISE_TD_FULL')
    if (kind, float(omega)) in _N1_DEFAULT_SKIP:
        pytest.skip(f'N-1 {kind} at {omega} rad/s is behind '
                    'MSRNOISE_TD_FULL (default-leg budget)')


_N1 = {}


def _n1_error(system, kind, omega, a, N):
    """|G_TD - G_ODE|/|G_ODE| of one nonlinear run on tS (64 cells) at
    response amplitude a (A = a/|K_ns|), N steps per period; one run per
    (kind, omega, a, N) in a session (the order node reuses N=256)."""
    key = (_bytes_key(system), kind, float(omega), float(a), int(N))
    hit = _N1.get(key)
    if hit is None:
        mode = _n1_mode(kind)
        K_lin = _ns_kernel(system, mode, _n1_detectors(), omega)[0]
        A = a / abs(K_lin)
        res = _td_run_stagnant(system, mode, omega, A, N=N, linear=False)
        G_ode = _ode_gain(system, omega, A, res['t'], kind)
        hit = _relmax(res['K'][0], G_ode)
        _N1[key] = hit
    return hit


def _bytes_key(system):
    med = system.medium
    return (system.kind, system.n, float(system.mesh.length),
            np.asarray(system.phi0, dtype=float).tobytes(),
            tuple(float(med[k]) for k in ('D', 'v', 'sigma_a',
                                          'nu_sigma_f')))


@pytest.mark.parametrize('kind', N1_KINDS)
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_N1_nonlinear_ode(kind, omega, tS, record_property):
    """N-1: the nonlinear CN gain on tS against the two-equation ODE,
    |G_TD - G_ODE|/|G_ODE| <= 2e-4 at N = 256 for every response amplitude,
    and the linearized gain against noise_sim.kernel as L-1 (2e-4)."""
    _n1_gate(kind, omega)
    mode = _n1_mode(kind)
    K_lin = _ns_kernel(tS, mode, _n1_detectors(), omega)[0]
    lin = _td_run_stagnant(tS, mode, omega, 1.0, N=256, linear=True)
    err_lin = _relmax(lin['K'][0], K_lin)
    record_property('N1_linear_L1', f'{err_lin:.4e}')
    assert err_lin <= 2e-4, f'N-1 {kind} linear L-1 @ {omega}: {err_lin:.3e}'
    failures = []
    for a in N1_AMPLITUDES:
        err = _n1_error(tS, kind, omega, a, 256)
        record_property(f'N1[a={a}]', f'{err:.4e}')
        if err > 2e-4:
            failures.append(f'a={a}: {err:.3e}')
    assert not failures, (f'N-1 {kind} N=256 failed @ {omega}: '
                          + '; '.join(failures))


@pytest.mark.parametrize('kind', N1_KINDS)
@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_N1_nonlinear_order(kind, omega, tS, record_property):
    """N-1's order: e_256/e_512 in [3.5, 4.5] where e_512 >= 1e-8."""
    _n1_gate(kind, omega, order=True)
    failures = []
    for a in N1_AMPLITUDES:
        e256 = _n1_error(tS, kind, omega, a, 256)
        e512 = _n1_error(tS, kind, omega, a, 512)
        if e512 >= 1e-8:
            ratio = e256 / e512
            record_property(f'N1_order[a={a}]', f'{ratio:.4f}')
            if not 3.5 <= ratio <= 4.5:
                failures.append(f'a={a}: ratio={ratio:.3f}')
        else:
            record_property(f'N1_order[a={a}]',
                            f'e512 {e512:.3e} below 1e-8, not judged')
    assert not failures, (f'N-1 {kind} order failed @ {omega}: '
                          + '; '.join(failures))


# ---------------------------------------------------------------------------
# N-2 Bilinear structure
# ---------------------------------------------------------------------------
def test_N2_linear_amplitude_free(tN_1g_request):
    system = tN_1g_request
    mode = ns.absorption_mode('A_uniform', shape=ns.uniform(), groups=0,
                              unit=ns.RELATIVE)
    det = ns.Detector('own', kind='uniform', groups=0, normalization='own')
    tds = td.from_noise_system(system)
    K1 = td.gain(tds, mode, [det], 1.0, 1e-6, N=256, linear=True)['K'][0]
    K2 = td.gain(tds, mode, [det], 1.0, 1.0, N=256, linear=True)['K'][0]
    err = _relmax(K1, K2)
    assert err <= 1e-12, f'N-2(i) failed: {err:.3e}'


@pytest.fixture
def tN_1g_request(request):
    m = mesh.slab_1d(100.0, 64)
    return ns.flowing_system(m, MED_1G, PRE_1G, 8.0, 1.0,
                             verified_band_rad_s=BAND)


def test_N2_source_exactly_linear(tN_1g_request):
    system = tN_1g_request
    mode = ns.source_mode('S_uniform', shape=ns.uniform(), groups=0)
    det = ns.Detector('own', kind='uniform', groups=0, normalization='own')
    tds = td.from_noise_system(system)
    K_nl = td.gain(tds, mode, [det], 1.0, 0.32, N=256, linear=False)['K'][0]
    K_lin = td.gain(tds, mode, [det], 1.0, 0.32, N=256, linear=True)['K'][0]
    err = _relmax(K_nl, K_lin)
    assert err <= 1e-13, f'N-2(ii) failed: {err:.3e}'


def test_N2_unperturbed_zero(tN_1g_request):
    system = tN_1g_request
    mode = ns.absorption_mode('A_uniform', shape=ns.uniform(), groups=0,
                              unit=ns.RELATIVE)
    tds = td.from_noise_system(system)
    run = td.integrate(tds, mode, td.Sinusoid(1.0, 0.0, 'cos'),
                       dt=0.01, t_end=10.0, linear=False)
    assert np.all(run['dx_all'] == 0.0), 'unperturbed dx not exactly zero'
