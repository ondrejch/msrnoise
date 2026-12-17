"""Linear velocity modes of the time-domain solver (card TASK-20261025-03
P4a): V-U1, V-I1, V-L1, V-L2, V-E1, V-R1.

Independent constructions (written here, never taken from time_domain):
* the steady precursors C0 by the first-order upwind recursion of the FV
  precursor rows, C_j (lambda + u/dx_j) = S_j + (u/dx_j) C_(j-1), with the
  loop entry C_(-1) = r exp(-lambda tau) C_(n-1) solved as an affine fixed
  point (no sparse solve);
* nu_sigma_f of the fv_critical base as the fixture's own value / k_FV;
* k = omega/u at the true omega for 'advected', the given number otherwise;
* B from the test's own call of perturbations.velocity_forcing_fv, b_C on the
  precursor rows and (u/dx_0) q_in,i added on row 0 of family i;
* K_disc = Dets [A0 + i omega' M + L(omega)]^-1 B with A0 from
  flowing.coupled_block (omega 0, open inlet), L(omega) from
  transport.loop_transfer at the true omega, omega' = (2/dt) tan(omega dt/2);
* K_FV from flowing.solve_coupled(..., source_c=b_C, source_inlet=q_in);
* the exact reference flowing.propagating_reference_cell_averages(
  forcing={'u': 1.0}, k=..., velocity_form=, loop_transit=).

Criteria as fixed by the card and the owner's rulings of 2026-11-20
(post-results):
* V-U1 B equals the test's own velocity_forcing_fv call bit for bit (on the
  solver's C0; C0 itself is judged against the recursion within 1e-12 of
  max|C0|), and at t_j = j T/16, j = 0..16, forcing_at equals A Re(phase_s B
  exp(i omega t_j)) within 1e-14 A max|B|, cos and sin starts.
* V-I1 |K_TD - K_disc| / |K_disc| <= 1e-6, K_TD the test's own fit of the
  run's window samples with the (-1)^k column (as P1's I-1).
* V-L1 (ruling) 2e-4 against K_FV at N = 512 time steps per period, with the
  order ratio e_256/e_512 in [3.5, 4.5] where resolved (e_512 >= 10 e_I1,
  P1's rule).
* V-E1 (ruling) at k = 0, 'modulated', the advective and conservative gains
  agree within 1e-12 relative.
* V-L2 (ruling), 256 to 2048 cells, base system, tN 1-G and tZ, the two
  modulated modes at k = 0 and the default at k = omega/u: (i) the FV error
  against the exact reference falls at first order, each doubling's ratio in
  [1.6, 2.4], where resolved; (ii) the time-domain solver tracks its FV
  within 1e-3 on 256 cells. The 256-cell errors against the reference are
  recorded, not judged.
  "Where resolved" (test author's reading, reported): the upwind FV damps a
  salt-carried pattern by about exp(-omega^2 dx L/(2 u^2)) (NRH 43); a
  doubling ladder is in its first-order range only where that exponent at
  256 cells, eps_256, is at most RESOLVED_EPS = 0.1. A k = 0 velocity mode
  forces precursors that the salt carries at omega/u as well, so the rule
  applies to k = 0 too: at 10 rad/s (eps_256 = 4.9) neither the k = 0 nor
  the advected ladder is first order (tZ k = 0: ratios 1.06, 1.21, 1.44),
  and those ratios are recorded, not judged. At 1 rad/s (eps_256 = 0.049)
  every case is judged.
* V-R1 the refusals of D-P4.2 and of velocity_forcing_fv; since P4b the
  circuit-wide mode (k = 0.0, 'modulated') is accepted with linear=False on
  the fluid clock (tests/test_time_domain_flow.py has P4b's criteria).

Default run: every criterion at 1 rad/s; V-U1, C0 and the discrete-kernel
identity at 1 and 10 rad/s. MSRNOISE_TD_FULL=1 adds the 10 rad/s runs
(V-I1, V-L1 and its order, V-E1, V-L2), the module's slow half.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from msrnoise import flowing, mesh, noise_sim as ns, perturbations, transport
from msrnoise import surrogate
from msrnoise import time_domain as td

# Materials: the card's fixtures tN (1-G, 2-G) and tZ of P1
MED_1G = dict(D=1.0, v=2.2e+5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=20.0)
PRE_1G = [{'beta': 0.0064, 'lambda': 0.0784}]
MED_2G = dict(D=[1.45, 0.85], v=[1.8e+7, 4.0e+5],
              sigma_a=[2.0e-3, 1.73e-2], nu_sigma_f=[1.0e-3, 2.02e-2],
              u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
              chi_prompt=[1.0, 0.0])
PRE_2G = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
BAND = (0.1, 1e3)
LENGTH = 100.0

TOL_U1 = 1e-14          # V-U1, of A max|B|
TOL_C0 = 1e-12          # C0 against the recursion, of max|C0|
TOL_DK = 1e-11          # discrete_kernel against the own K_disc (test author)
TOL_I1 = 1e-6           # V-I1
TOL_L1 = 2e-4           # V-L1 at N = 512 (ruling 2026-11-20)
ORDER_L1 = (3.5, 4.5)
TOL_E1 = 1e-12          # V-E1 (ruling 2026-11-20)
ORDER_L2 = (1.6, 2.4)   # V-L2 (i), first order (ruling 2026-11-20)
TOL_L2_TRACK = 1e-3     # V-L2 (ii)
RESOLVED_EPS = 0.1
L2_CELLS = (256, 512, 1024, 2048)
K_EXCESS_MIN = 1e-6     # P1 ruling 1: every flowing fixture has k_FV - 1 >= 7.06e-6


def _full() -> bool:
    return os.environ.get('MSRNOISE_TD_FULL', '0') == '1'


def _gate_full(omega):
    if float(omega) == 10.0 and not _full():
        pytest.skip('10 rad/s runs are behind MSRNOISE_TD_FULL=1')


def _relmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


# ---------------------------------------------------------------------------
# fixtures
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


def _tO(n=64):
    return ns.flowing_system(mesh.slab_1d(LENGTH, n), MED_1G, PRE_1G, None, 1.0,
                             verified_band_rad_s=BAND)


def _tS(n=64):
    return ns.stagnant_system(mesh.slab_1d(LENGTH, n), dict(MED_1G, u=0.0),
                              PRE_1G, verified_band_rad_s=BAND)


FACTORY = {'tN_1g': _tN_1g, 'tN_2g': _tN_2g, 'tZ': _tZ}
FIXTURES = ('tN_1g', 'tN_2g', 'tZ')
MEDIUM = {'tN_1g': MED_1G, 'tN_2g': MED_2G, 'tZ': MED_1G}
PRECURSORS = {'tN_1g': PRE_1G, 'tN_2g': PRE_2G, 'tZ': PRE_1G}

# the card's modes: the four combinations at k = omega/u, the two modulated
# ones at k = 0
MODES = {
    'adv_adve_unm': td.VelocityMode('advected', 'advective', 'unmodulated'),
    'adv_adve_mod': td.VelocityMode('advected', 'advective', 'modulated'),
    'adv_cons_unm': td.VelocityMode('advected', 'conservative', 'unmodulated'),
    'adv_cons_mod': td.VelocityMode('advected', 'conservative', 'modulated'),
    'k0_adve_mod': td.VelocityMode(0.0, 'advective', 'modulated'),
    'k0_cons_mod': td.VelocityMode(0.0, 'conservative', 'modulated'),
}
# V-U1 adds a given finite k (taken as given, D-P4.1)
EXTRA_MODES = {'k003_cons_unm': td.VelocityMode(0.03, 'conservative',
                                                'unmodulated')}
L2_MODES = ('k0_adve_mod', 'k0_cons_mod', 'adv_adve_unm')

_SYS = {}
_TDS = {}


def _system(name, n=64):
    key = (name, n)
    if key not in _SYS:
        _SYS[key] = FACTORY[name](n)
    return _SYS[key]


def _tds(name, base='fv_critical', n=64):
    """The solver's system: fv_critical for V-U1, V-I1, V-L1, V-E1 (P1 ruling
    1, every flowing fixture has k_FV > 1 at 64 cells), system for V-L2."""
    key = (name, base, n)
    if key not in _TDS:
        t = td.from_noise_system(_system(name, n), base=base)
        if base == 'fv_critical':
            assert t.base == 'fv_critical' and t.k_fv - 1.0 >= K_EXCESS_MIN, \
                f'{name}: k_FV = {t.k_fv!r}'
        _TDS[key] = t
    return _TDS[key]


def _detectors(G):
    return ([ns.Detector(f'abs_g{g}', kind='uniform', groups=g,
                         normalization='absolute') for g in range(G)]
            + [ns.Detector('own_up', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                           groups=0, normalization='own'),
               ns.Detector('own_down', kind='window', x_lo_cm=75.0,
                           x_hi_cm=100.0, groups=0, normalization='own'),
               ns.Detector('own_point', kind='point', x_cm=50.0, groups=0,
                           normalization='own')])


def _abs_detectors(G):
    return [ns.Detector(f'abs_g{g}', kind='uniform', groups=g,
                        normalization='absolute') for g in range(G)]


# ---------------------------------------------------------------------------
# independent pieces
# ---------------------------------------------------------------------------
def _group_table(value, G):
    a = np.asarray(value, dtype=float)
    return np.full(G, float(a)) if a.ndim == 0 else a.reshape(G)


def _own_nu(name, tds):
    """(G, n) nu_sigma_f of the solver's base: the fixture's own over k_FV on
    fv_critical, the fixture's own on system."""
    G, n = tds.G, tds.n
    nu = _group_table(MEDIUM[name]['nu_sigma_f'], G)
    if tds.base == 'fv_critical':
        nu = nu / tds.k_fv
    return np.repeat(nu[:, None], n, axis=1)


def _betas(precursors, G):
    out = np.zeros((len(precursors), G))
    for i, p in enumerate(precursors):
        out[i] = _group_table(p['beta'], G)
    return out


def _own_C0(name, tds):
    """Steady precursors by the upwind recursion with the loop entry."""
    sysm = tds.noise_system
    G, n = tds.G, tds.n
    phi0 = np.asarray(tds.phi0, dtype=float).reshape(G, n)
    nu = _own_nu(name, tds)
    u = float(MEDIUM[name]['u'])
    dx = sysm.mesh.cell_widths
    prec = PRECURSORS[name]
    betas = _betas(prec, G)
    C0 = np.zeros((len(prec), n))
    for i, p in enumerate(prec):
        lam = float(p['lambda'])
        S = (betas[i][:, None] * nu * phi0).sum(axis=0)
        # affine in the inlet value c: C_j = a_j + b_j c
        a_prev, b_prev = 0.0, 1.0
        a = np.zeros(n)
        b = np.zeros(n)
        for j in range(n):
            r = u / dx[j]
            a[j] = (S[j] + r * a_prev) / (lam + r)
            b[j] = r * b_prev / (lam + r)
            a_prev, b_prev = a[j], b[j]
        if sysm.loop_time_s is None:
            h = 0.0
        else:
            h = float(sysm.return_fraction) * math.exp(-lam * float(sysm.loop_time_s))
        c_in = h * a[-1] / (1.0 - h * b[-1])
        C0[i] = a + b * c_in
    return C0


def _own_k(mode, omega, u):
    return float(omega) / float(u) if isinstance(mode.k, str) else float(mode.k)


def _own_forcing(name, tds, mode, omega, C0):
    """The test's own velocity_forcing_fv call and B (block layout)."""
    sysm = tds.noise_system
    G, n = tds.G, tds.n
    u = float(MEDIUM[name]['u'])
    k = _own_k(mode, omega, u)
    b_n, b_C, q = perturbations.velocity_forcing_fv(
        sysm.mesh, tds.phi0, C0, 1.0, list(PRECURSORS[name]), u,
        _own_nu(name, tds), k=k, omega=float(omega),
        loop_time_s=sysm.loop_time_s, return_fraction=sysm.return_fraction,
        velocity_form=mode.velocity_form, loop_transit=mode.loop_transit)
    b_n = np.asarray(b_n, dtype=complex)
    b_C = np.asarray(b_C, dtype=complex)
    q = np.asarray(q, dtype=complex)
    B = np.zeros(n * (G + len(PRECURSORS[name])), dtype=complex)
    B[:n * G] = b_n.ravel()
    B[n * G:] = b_C.ravel()
    dx0 = sysm.mesh.cell_widths[0]
    for i, qi in enumerate(q):
        B[(G + i) * n] += u / dx0 * qi
    return dict(b_n=b_n, b_C=b_C, q=q, B=B, k=k)


def _L_at_omega(sysm, omega):
    G, C, n = sysm.G, sysm.C, sysm.n
    N = n * (G + C)
    if sysm.loop_time_s is None:
        return sp.csc_matrix((N, N), dtype=complex)
    rate0 = sysm.u / sysm.mesh.cell_widths[0]
    rows, cols, vals = [], [], []
    for i, p in enumerate(sysm.precursors):
        h = transport.loop_transfer(float(omega), float(p['lambda']),
                                    float(sysm.loop_time_s),
                                    float(sysm.return_fraction))
        rows.append((G + i) * n)
        cols.append((G + i) * n + n - 1)
        vals.append(-rate0 * h)
    return sp.csc_matrix((np.asarray(vals, dtype=complex), (rows, cols)),
                         shape=(N, N))


def _apply(sysm, dets, dphi, omega):
    return np.array([d.apply(sysm, dphi, omega, d.steady(sysm)) for d in dets])


def _own_K_disc(tds, B, dets, omega, dt):
    sysm = tds.noise_system
    G, n = tds.G, tds.n
    wp = (2.0 / dt) * math.tan(omega * dt / 2.0)
    A0 = flowing.coupled_block(sysm.mesh, sysm.medium, list(sysm.precursors),
                               0.0, None, 1.0, left=sysm.faces[0],
                               right=sysm.faces[1]).tocsc()
    p = flowing._group_arrays(sysm.medium)
    m = np.concatenate([np.repeat(1.0 / p['v'][g], n) for g in range(G)]
                       + [np.ones(n * sysm.C)])
    left = (A0 + _L_at_omega(sysm, omega)
            + 1j * wp * sp.diags(m, 0, format='csc')).tocsc()
    x = splu(left).solve(B)
    return _apply(sysm, dets, x[:n * G].reshape(G, n), omega)


def _K_FV(name, tds, own, dets, omega):
    sysm = tds.noise_system
    phi, _ = flowing.solve_coupled(
        sysm.mesh, sysm.medium, list(sysm.precursors), float(omega),
        sysm.loop_time_s, sysm.return_fraction, source_n=own['b_n'],
        source_c=own['b_C'], source_inlet=own['q'], left=sysm.faces[0],
        right=sysm.faces[1])
    dphi = np.asarray(phi).reshape(tds.G, tds.n) if tds.G == 1 \
        else np.asarray(phi)
    return _apply(sysm, dets, dphi, omega)


def _fit_with_alternating(t, y, omega, dt):
    """P1's I-1 fit: [cos, sin, P_0..P_3(tau), (-1)^k]; cos start, A = 1:
    K = a - i b."""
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
    return coef[0] - 1j * coef[1]


_C0 = {}
_RUN = {}


def _c0(name, tds):
    key = (name, tds.base, tds.n)
    if key not in _C0:
        _C0[key] = _own_C0(name, tds)
    return _C0[key]


def _run(name, base, n, mode_name, omega, N, dets):
    """One linearized cos-start gain run at amplitude 1 (cached)."""
    key = (name, base, n, mode_name, float(omega), int(N), len(dets))
    if key not in _RUN:
        tds = _tds(name, base, n)
        g = td.gain(tds, MODES[mode_name], dets, float(omega), 1.0, N=N,
                    linear=True, start='cos', scheme='cn')
        _RUN[key] = dict(K=np.asarray(g['K']), t=np.asarray(g['t']),
                         y=np.asarray(g['y']), dt=float(g['dt']),
                         record=g['record'])
    return _RUN[key]


# ---------------------------------------------------------------------------
# C0 and V-U1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('base', ['fv_critical', 'system'])
def test_C0_against_recursion(name, base, record_property):
    """The solver's C0 is the block's steady precursors with the loop entry,
    on the base the solver steps (the rebuilt system for fv_critical)."""
    tds = _tds(name, base)
    vs = td.velocity_source(tds, MODES['adv_adve_unm'], 1.0)
    own = _c0(name, tds)
    err = _relmax(vs['C0'], own)
    record_property('C0_rel', f'{err:.3e}')
    assert vs['C0'].shape == own.shape
    assert err <= TOL_C0, f'{name} {base}: C0 off the recursion by {err:.3e}'


@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('omega', [1.0, 10.0])
def test_VU1_B_bitwise(name, omega, record_property):
    """V-U1: B, b_C, q_in and k equal the test's own velocity_forcing_fv call
    bit for bit on the solver's C0; on the recursion's C0 within 1e-11."""
    tds = _tds(name)
    fails = []
    for mname, mode in {**MODES, **EXTRA_MODES}.items():
        vs = td.velocity_source(tds, mode, omega)
        own = _own_forcing(name, tds, mode, omega, vs['C0'])
        if not (vs['k'] == own['k'] and np.array_equal(vs['B'], own['B'])
                and np.array_equal(vs['b_C'], own['b_C'])
                and np.array_equal(vs['source_inlet'], own['q'])
                and np.array_equal(vs['b_n'], own['b_n'])):
            fails.append(f'{mname}: not bitwise (k {vs["k"]!r} vs {own["k"]!r},'
                         f' B {_relmax(vs["B"], own["B"]):.3e})')
            continue
        indep = _own_forcing(name, tds, mode, omega, _c0(name, tds))
        e = _relmax(vs['B'], indep['B'])
        record_property(f'B_vs_recursion_C0[{mname}]', f'{e:.3e}')
        if e > 1e-11:
            fails.append(f'{mname}: B off the recursion-C0 B by {e:.3e}')
    assert not fails, '; '.join(fails)


@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('omega', [1.0, 10.0])
@pytest.mark.parametrize('start', ['cos', 'sin'])
def test_VU1_forcing_times(name, omega, start, record_property):
    """V-U1: forcing_at at t_j = j T/16 equals A Re(phase_s B exp(i omega
    t_j)) within 1e-14 A max|B| (B the test's own call on the solver's C0,
    bitwise equal to the solver's B by test_VU1_B_bitwise; the conservative
    b_C differences C0 across cells, so the recursion's C0 moves B by up to
    about 1e-13 of max|B|)."""
    tds = _tds(name)
    A = 0.37
    T = 2.0 * math.pi / omega
    phase = 1.0 if start == 'cos' else -1j
    worst = 0.0
    for mname, mode in {**MODES, **EXTRA_MODES}.items():
        C0 = td.velocity_source(tds, mode, omega)['C0']
        B = _own_forcing(name, tds, mode, omega, C0)['B']
        scale = A * np.abs(B).max()
        assert scale > 0
        law = td.Sinusoid(omega, A, start)
        for j in range(17):
            t = j * T / 16.0
            f = np.asarray(td.forcing_at(tds, mode, law, t))
            assert f.shape == B.shape and np.isrealobj(f)
            ref = A * np.real(phase * B * np.exp(1j * omega * t))
            e = float(np.abs(f - ref).max() / scale)
            worst = max(worst, e)
            assert e <= TOL_U1, (f'{name} {mname} {start} t_{j}: {e:.3e} of '
                                 'A max|B|')
    record_property('VU1_forcing_worst', f'{worst:.3e}')


@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('omega', [1.0, 10.0])
def test_discrete_kernel_matches_own(name, omega, record_property):
    """td.discrete_kernel of a VelocityMode equals the test's K_disc (own B,
    own A0 + L(omega) at the true omega, warped core) within TOL_DK = 1e-11; its
    record names k at the true omega."""
    tds = _tds(name)
    dets = _detectors(tds.G)
    dt = td.step_size(tds, omega, N=256)
    worst = 0.0
    for mname, mode in {**MODES, **EXTRA_MODES}.items():
        own = _own_forcing(name, tds, mode, omega, _c0(name, tds))
        out = td.discrete_kernel(tds, mode, dets, omega, dt)
        K_own = _own_K_disc(tds, own['B'], dets, omega, dt)
        e = _relmax(out['K'], K_own)
        worst = max(worst, e)
        record_property(f'DK[{mname}]', f'{e:.3e}')
        assert e <= TOL_DK, f'{name} {mname}: discrete_kernel off by {e:.3e}'
        assert out['record']['velocity']['k_rad_cm'] == own['k']
    record_property('DK_worst', f'{worst:.3e}')


# ---------------------------------------------------------------------------
# V-I1, V-L1, V-E1 (runs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('omega', [1.0, 10.0])
def test_VI1_VL1_VE1(name, omega, record_property):
    """V-I1 (N = 256, own fit with the (-1)^k column), V-L1 (N = 512 against
    K_FV, ruling) with its order ratio where resolved, V-E1 (k = 0,
    'modulated': advective vs conservative within 1e-12, at N = 256 and
    512 and on the discrete kernel)."""
    _gate_full(omega)
    tds = _tds(name)
    dets = _detectors(tds.G)
    dt256 = td.step_size(tds, omega, N=256)
    fails = []
    worst = dict(I1=0.0, L1=0.0, E1=0.0)
    judged_order = 0
    K = {}
    for mname, mode in MODES.items():
        own = _own_forcing(name, tds, mode, omega, _c0(name, tds))
        K_disc = _own_K_disc(tds, own['B'], dets, omega, dt256)
        K_fv = _K_FV(name, tds, own, dets, omega)
        r256 = _run(name, 'fv_critical', 64, mname, omega, 256, dets)
        r512 = _run(name, 'fv_critical', 64, mname, omega, 512, dets)
        assert r256['dt'] == dt256
        assert r256['record']['velocity']['k_rad_cm'] == own['k']
        K[mname] = (r256['K'], r512['K'], K_disc)
        # V-I1
        eI = _relmax(_fit_with_alternating(r256['t'], r256['y'], omega,
                                           dt256), K_disc)
        worst['I1'] = max(worst['I1'], eI)
        record_property(f'VI1[{mname}]', f'{eI:.4e}')
        if eI > TOL_I1:
            fails.append(f'V-I1 {mname} {eI:.3e}')
        # V-L1 at N = 512, order
        e512 = _relmax(r512['K'], K_fv)
        e256 = _relmax(r256['K'], K_fv)
        worst['L1'] = max(worst['L1'], e512)
        record_property(f'VL1_512[{mname}]', f'{e512:.4e}')
        record_property(f'VL1_256_reported[{mname}]', f'{e256:.4e}')
        if e512 > TOL_L1:
            fails.append(f'V-L1 {mname} {e512:.3e}')
        eI_solver = _relmax(r256['K'], K_disc)
        if e512 >= 10 * eI_solver:
            judged_order += 1
            ratio = e256 / e512
            record_property(f'VL1_order[{mname}]', f'{ratio:.4f}')
            if not ORDER_L1[0] <= ratio <= ORDER_L1[1]:
                fails.append(f'V-L1 order {mname} {ratio:.3f}')
        else:
            record_property(f'VL1_order[{mname}]', 'below resolution')
    # V-E1
    a, c = K['k0_adve_mod'], K['k0_cons_mod']
    for label, ka, kc in (('N256', a[0], c[0]), ('N512', a[1], c[1]),
                          ('disc', a[2], c[2])):
        e = _relmax(kc, ka)
        worst['E1'] = max(worst['E1'], e)
        record_property(f'VE1[{label}]', f'{e:.3e}')
        if e > TOL_E1:
            fails.append(f'V-E1 {label} {e:.3e}')
    for key, v in worst.items():
        record_property(f'worst_{key}', f'{v:.4e}')
    record_property('VL1_order_judged', judged_order)
    assert judged_order >= 1, f'{name} @ {omega}: no order ratio judged'
    assert not fails, f'{name} @ {omega}: ' + '; '.join(fails)


# ---------------------------------------------------------------------------
# V-L2
# ---------------------------------------------------------------------------
def _eps(omega, n):
    u = float(MED_1G['u'])
    return omega**2 * (LENGTH / n) * LENGTH / (2.0 * u**2)


# pinned per configuration: judged where eps_256 <= RESOLVED_EPS
L2_JUDGED = {1.0: True, 10.0: False}


def _K_ref(name, n, mode, omega):
    sysm = _system(name, n)
    k = _own_k(mode, omega, MED_1G['u'])
    ref = flowing.propagating_reference_cell_averages(
        MEDIUM[name], list(PRECURSORS[name]), sysm.mesh, omega,
        sysm.loop_time_s, sysm.return_fraction, {'u': 1.0}, k=k,
        left=sysm.faces[0], right=sysm.faces[1],
        velocity_form=mode.velocity_form, loop_transit=mode.loop_transit)
    phi = np.asarray(ref['phi'])
    return _apply(sysm, _abs_detectors(1), phi.reshape(1, n), omega), ref


@pytest.mark.parametrize('name', ['tN_1g', 'tZ'])
@pytest.mark.parametrize('omega', [1.0, 10.0])
def test_VL2(name, omega, record_property):
    """V-L2 (ruling 2026-11-20): (i) the FV error against the exact
    reference falls at first order 256 -> 2048 cells where resolved; (ii)
    the solver tracks its FV within 1e-3 on 256 cells. Recorded: the
    256-cell errors of the solver and the FV against the reference, and the
    FV driven by the reference's own exact source."""
    _gate_full(omega)
    assert (_eps(omega, 256) <= RESOLVED_EPS) == L2_JUDGED[omega]
    assert abs(_eps(omega, 256) - RESOLVED_EPS) >= 0.4 * RESOLVED_EPS
    dets = _abs_detectors(1)
    fails = []
    for mname in L2_MODES:
        mode = MODES[mname]
        errs = []
        errs_x = []      # NRH 31: FV driven by the reference's own source
        for n in L2_CELLS:
            tds = _tds(name, 'system', n)
            own = _own_forcing(name, tds, mode, omega, _c0(name, tds))
            K_fv = _K_FV(name, tds, own, dets, omega)
            K_ex, ref = _K_ref(name, n, mode, omega)
            errs.append(_relmax(K_fv, K_ex))
            sysm = tds.noise_system
            phi_x, _ = flowing.solve_coupled(
                sysm.mesh, sysm.medium, list(sysm.precursors), omega,
                sysm.loop_time_s, sysm.return_fraction,
                source_c=ref['source_c'], source_inlet=ref['source_inlet'],
                left=sysm.faces[0], right=sysm.faces[1])
            K_fvx = _apply(sysm, dets, np.asarray(phi_x).reshape(1, n), omega)
            errs_x.append(_relmax(K_fvx, K_ex))
            if n == 256:
                record_property(f'L2_FV_exact_source_256_reported[{mname}]',
                                f'{errs_x[-1]:.4e}')
                run = _run(name, 'system', 256, mname, omega, 256, dets)
                e_track = _relmax(run['K'], K_fv)
                record_property(f'L2_track[{mname}]', f'{e_track:.4e}')
                record_property(f'L2_TD_256_reported[{mname}]',
                                f'{_relmax(run["K"], K_ex):.4e}')
                record_property(f'L2_FV_256_reported[{mname}]',
                                f'{errs[0]:.4e}')
                if e_track > TOL_L2_TRACK:
                    fails.append(f'(ii) {mname} {e_track:.3e}')
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        ratios_x = [errs_x[i] / errs_x[i + 1] for i in range(len(errs_x) - 1)]
        record_property(f'L2_FV_exact_source_errors_reported[{mname}]',
                        ', '.join(f'{e:.4e}' for e in errs_x))
        record_property(f'L2_FV_exact_source_ratios_reported[{mname}]',
                        ', '.join(f'{r:.4f}' for r in ratios_x))
        record_property(f'L2_FV_errors[{mname}]',
                        ', '.join(f'{e:.4e}' for e in errs))
        record_property(f'L2_FV_ratios[{mname}]' + ('' if L2_JUDGED[omega]
                                                    else '_reported'),
                        ', '.join(f'{r:.4f}' for r in ratios))
        if L2_JUDGED[omega]:
            bad = [r for r in ratios if not ORDER_L2[0] <= r <= ORDER_L2[1]]
            if bad:
                fails.append(f'(i) {mname} ratios {ratios}')
    assert not fails, f'V-L2 {name} @ {omega}: ' + '; '.join(fails)


# ---------------------------------------------------------------------------
# V-R1 refusals
# ---------------------------------------------------------------------------
def _per_cell_tds():
    m = mesh.slab_1d(LENGTH, 32)
    p = flowing._group_arrays(MED_1G)
    st = surrogate.lambda_mode(m, p['D'], p['v'], p['sigma_a'], p['nu_sigma_f'],
                               list(PRE_1G), u=20.0, groups=1,
                               left='reflecting', right='reflecting',
                               loop_time_s=2.0, return_fraction=0.9)
    return td.from_static_state(st)


def _feedback_model(system):
    from msrnoise import feedback as fbm
    WC = 3.6e+5
    tm = fbm.ThermalModel(power_W=1.0e+6,
                          salt_heat_capacity_J_per_K=WC * LENGTH / system.u,
                          graphite_heat_capacity_J_per_K=6.444e+6,
                          conductance_W_per_K=3.6e+4, salt_power_fraction=0.934,
                          loop_return_fraction_T=0.0,
                          sink_conductance_W_per_K=None, nodes=1)
    return fbm.FeedbackModel(tm, fbm.ProductionChannels(-8.712e-5, -6.66e-5))


def _all_entries(tds, mode, *, law=None, linear=True, feedback=None):
    """Call every entry point that takes a mode; return the messages."""
    dets = _abs_detectors(tds.G)
    law = td.Sinusoid(1.0, 1.0) if law is None else law
    dt = td.step_size(tds, 1.0, N=16)
    calls = {
        'velocity_source': lambda: td.velocity_source(tds, mode, 1.0),
        'forcing_at': lambda: td.forcing_at(tds, mode, law, 0.1,
                                            feedback=feedback),
        'integrate': lambda: td.integrate(tds, mode, law, dt=dt, t_end=4 * dt,
                                          linear=linear, detectors=dets,
                                          feedback=feedback),
        'discrete_kernel': lambda: td.discrete_kernel(tds, mode, dets, 1.0, dt,
                                                      feedback=feedback),
        'gain': lambda: td.gain(tds, mode, dets, 1.0, 1.0, N=16, linear=linear,
                                feedback=feedback),
    }
    return calls


def test_VR1_stagnant_and_per_cell():
    mode = MODES['adv_adve_unm']
    for tds, word in ((td.from_noise_system(_tS()), 'stagnant'),
                      (_per_cell_tds(), 'per-cell')):
        for entry, call in _all_entries(tds, mode).items():
            with pytest.raises(ValueError, match=word):
                call()


def test_VR1_feedback_system_and_keyword():
    system = _system('tZ')
    mode = MODES['k0_adve_mod']
    built = td.from_noise_system(system, base='fv_critical',
                                 feedback=_feedback_model(system))
    for entry, call in _all_entries(built, mode).items():
        with pytest.raises(ValueError, match='feedback'):
            call()
    plain = _tds('tZ')
    fb = _feedback_model(system)
    for entry, call in _all_entries(plain, mode, feedback=fb).items():
        if entry == 'velocity_source':
            continue                  # takes no feedback keyword
        with pytest.raises(ValueError, match='feedback'):
            call()


def test_VR1_general_law():
    tds = _tds('tZ')
    law = lambda t: np.sin(t)          # noqa: E731
    dt = td.step_size(tds, 1.0, N=16)
    with pytest.raises(ValueError, match='general law'):
        td.integrate(tds, MODES['k0_adve_mod'], law, dt=dt, t_end=4 * dt,
                     linear=True)
    with pytest.raises(ValueError, match='general law'):
        td.forcing_at(tds, MODES['k0_adve_mod'], law, 0.1)


@pytest.mark.parametrize('mname', ['adv_adve_unm', 'adv_cons_mod'])
def test_VR1_nonlinear_refused(mname):
    """linear=False is refused for every velocity mode but the circuit-wide
    k = 0 'modulated' one (card P4b, OQ-20); the message names the missing
    consistent state (BENCHMARKS D3). The defaults of integrate and gain are
    linear=False. (Retargeted for P4b: k0_adve_mod moved to
    test_VR1_circuit_wide_nonlinear_on_fluid_clock.)"""
    tds = _tds('tZ')
    mode = MODES[mname]
    dets = _abs_detectors(1)
    dt = td.step_size(tds, 1.0, N=16)
    msg = 'consistent nonlinear 1-D state.*D3'
    with pytest.raises(ValueError, match=msg):
        td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=dt, t_end=4 * dt,
                     linear=False)
    with pytest.raises(ValueError, match=msg):
        td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=dt, t_end=4 * dt)
    with pytest.raises(ValueError, match=msg):
        td.gain(tds, mode, dets, 1.0, 1.0, N=16)
    with pytest.raises(ValueError, match=msg):
        td.gain(tds, mode, dets, 1.0, 1.0, N=16, linear=False)


@pytest.mark.parametrize('mname', ['k0_adve_mod', 'k0_cons_mod'])
def test_VR1_circuit_wide_nonlinear_on_fluid_clock(mname):
    """Card P4b (D-P4.3, D-P4.5): the circuit-wide mode with linear=False is
    the fluid-clock run. dt= is refused there, N or m is required, and gain
    (default linear=False) runs it."""
    tds = _tds('tZ')
    mode = MODES[mname]
    dets = _abs_detectors(1)
    dt = td.step_size(tds, 1.0, N=16)
    with pytest.raises(ValueError, match='dt= is refused'):
        td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=dt, t_end=4 * dt,
                     linear=False)
    with pytest.raises(ValueError, match='exactly one of N'):
        td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), t_end=4 * dt)
    g = td.gain(tds, mode, dets, 1.0, 0.01, N=16)
    assert g['record']['velocity']['nonlinear'] is True
    assert g['record']['clock']['N'] == 16
    assert np.all(np.isfinite(np.asarray(g['K'])))


def test_VR1_modulated_without_loop():
    """velocity_forcing_fv's refusal: 'modulated' on an open inlet."""
    tds = td.from_noise_system(_tO(), base='fv_critical')
    for mname in ('k0_adve_mod', 'adv_cons_mod'):
        with pytest.raises(ValueError, match='loop'):
            td.velocity_source(tds, MODES[mname], 1.0)
        with pytest.raises(ValueError, match='loop'):
            td.discrete_kernel(tds, MODES[mname], _abs_detectors(1), 1.0,
                               td.step_size(tds, 1.0, N=16))
    # the default mode is accepted on an open inlet, q_in exactly 0
    out = td.velocity_source(tds, MODES['adv_adve_unm'], 1.0)
    assert np.all(out['source_inlet'] == 0)


@pytest.mark.parametrize('bad', ['advect', 'omega/u', True, np.bool_(False),
                                 float('nan'), float('inf'), -float('inf'),
                                 1j, None, [0.0]])
def test_VR1_bad_k(bad):
    with pytest.raises(ValueError):
        td.VelocityMode(bad)


@pytest.mark.parametrize('kw', [dict(velocity_form='Advective'),
                                dict(velocity_form='upwind'),
                                dict(loop_transit='Modulated'),
                                dict(loop_transit=None),
                                dict(name=3)])
def test_VR1_bad_options(kw):
    with pytest.raises(ValueError):
        td.VelocityMode(0.0, **kw)


@pytest.mark.parametrize('bad', [0.0, -1.0, float('nan'), float('inf')])
def test_VR1_bad_omega(bad):
    with pytest.raises(ValueError, match='omega'):
        td.velocity_source(_tds('tZ'), MODES['adv_adve_unm'], bad)


def test_VR1_not_a_velocity_mode_or_system():
    tds = _tds('tZ')
    with pytest.raises(ValueError):
        td.velocity_source(tds, ns.absorption_mode('A', shape=ns.uniform(),
                                                   groups=0, unit=ns.RELATIVE),
                           1.0)
    with pytest.raises(ValueError):
        td.velocity_source(_system('tZ'), MODES['adv_adve_unm'], 1.0)


def test_mode_k_rules():
    """D-P4.1: 'advected' is omega/u at the true omega; a finite number is
    taken as given (an int becomes its float); k = 0.0 with 'modulated' is
    the circuit-wide change, nothing else is."""
    m = td.VelocityMode(3)
    assert m.k == 3.0 and isinstance(m.k, float)
    assert m.wavenumber(7.0, 20.0) == 3.0
    a = td.VelocityMode()
    assert (a.k, a.velocity_form, a.loop_transit) == ('advected', 'advective',
                                                      'unmodulated')
    assert a.wavenumber(7.0, 20.0) == 7.0 / 20.0
    assert MODES['k0_adve_mod'].circuit_wide and MODES['k0_cons_mod'].circuit_wide
    assert not td.VelocityMode(0.0).circuit_wide
    assert not td.VelocityMode(-0.0 + 1e-300, loop_transit='modulated').circuit_wide
    assert not MODES['adv_adve_mod'].circuit_wide


def test_VU1_nonuniform_mesh_inlet_row():
    """REV-f89414e-02: on a non-uniform mesh (8 narrow cells at the inlet,
    then wide ones) the q_in row is u/dx_0, the first cell's width: B,
    b_C and source_inlet equal the test's own call bit for bit, the row is
    far from u/dx_last, and discrete_kernel solves the block with that B."""
    w = np.concatenate([np.full(8, 0.5 * LENGTH / 64),
                        np.full(56, (LENGTH - 8 * 0.5 * LENGTH / 64) / 56)])
    mh = mesh.Mesh1D(np.cumsum(w) - w / 2, w, float(w.sum()))
    sysm = ns.flowing_system(mh, MED_1G, PRE_1G, 8.0, 1.0,
                             verified_band_rad_s=BAND)
    tds = td.from_noise_system(sysm, base='system')
    assert w[0] != w[-1]
    for mname in ('adv_cons_mod', 'k0_cons_mod', 'adv_adve_mod'):
        mode = MODES[mname]
        vs = td.velocity_source(tds, mode, 1.0)
        own = _own_forcing('tN_1g', tds, mode, 1.0, vs['C0'])
        assert np.abs(own['q']).max() > 0
        assert np.array_equal(vs['B'], own['B']), mname
        assert np.array_equal(vs['source_inlet'], own['q']), mname
        # the row is u/dx_0, not u/dx_last (a factor of 2 apart here)
        u = float(MED_1G['u'])
        i = tds.G * tds.n
        row = own['B'][i] - own['b_C'].ravel()[0]
        assert abs(row - u / w[0] * own['q'][0]) <= 1e-12 * abs(row)
        assert abs(row - u / w[-1] * own['q'][0]) > 0.1 * abs(row)


def test_run_record_and_amplitude():
    """integrate's record carries the velocity block; a linear run scales
    with the amplitude (the decimated states of A = 0.37 against A = 1,
    within 1e-12)."""
    tds = _tds('tZ')
    dets = _abs_detectors(1)
    dt = td.step_size(tds, 1.0, N=64)
    mode = MODES['adv_cons_mod']
    r1 = td.integrate(tds, mode, td.Sinusoid(1.0, 1.0), dt=dt, t_end=200 * dt,
                      linear=True, detectors=dets)
    r2 = td.integrate(tds, mode, td.Sinusoid(1.0, 0.37), dt=dt, t_end=200 * dt,
                      linear=True, detectors=dets)
    rec = r1['record']['velocity']
    assert rec['k_rad_cm'] == 1.0 / 20.0
    assert rec['mode']['velocity_form'] == 'conservative'
    assert rec['mode']['loop_transit'] == 'modulated'
    y1, y2 = np.asarray(r1['dx_all']), np.asarray(r2['dx_all'])
    assert np.abs(y1).max() > 0
    assert _relmax(y2, 0.37 * y1) <= 1e-12
    # a negative amplitude flips the response (REV-f89414e-01): the linear
    # run is odd in the amplitude, so A = -1 gives exactly -(A = +1)
    r3 = td.integrate(tds, mode, td.Sinusoid(1.0, -1.0), dt=dt, t_end=200 * dt,
                      linear=True, detectors=dets)
    y3 = np.asarray(r3['dx_all'])
    assert _relmax(y3, -y1) <= 1e-12
