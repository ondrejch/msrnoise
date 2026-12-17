"""Per-cell systems of ``msrnoise.time_domain`` (card TASK-20261025-03 P3a,
D-P3.1 to D-P3.4; checks C-D1, C-I1, C-L1, C-L1s, C-E1, C-N1, C-R1).

Every reference is built here, independently of ``time_domain``: the
blocks come from ``flowing.coupled_block_arrays`` on the fixture's own
per-cell arrays (never the state's ``problem``), the mode forcing is minus
the block difference times x0 = (phi0, C0) plus the source, the
frequency-domain kernel ``K_fd`` is one direct solve at the true omega and
the discrete kernel ``K_disc`` one at Crank-Nicolson's warped core
frequency ``omega' = (2/dt) tan(omega dt/2)`` with the loop at the true
omega. Time-domain gains are refitted with the ``(-1)^k`` column (owner
2026-10-27).

Fixtures (card "Fixtures"): ``tP`` (3 regions x 8 cells, widths 6, 10, 6
cm, G = 2, two families, u = surrogate.STAGNANT_U, open inlet, reflecting
faces), ``tPf`` (u = 20 cm/s, loop 2.0 s, return fraction 0.9, left
zero_flux), ``tP1`` (region 0's data in all three regions; owner ruling
2026-11-19) and ``tP1f`` (its flowing form). Added by the test author:
``tPv`` (tP with v and chi_prompt varying by region; the per-cell v and chi
mutants), ``tPs`` (tP's data at u = 2 cm/s with tPf's loop: L/u + tau =
13 s exceeds 1/lambda_min, so the D7 settle rule is visible), ``tPg``
(u = STAGNANT_U with a loop: the stagnant rule must NOT apply) and ``tPo``
(u = 2 cm/s, open inlet: L/u = 11 s).

Default leg (about 85 s at six threads on owl): C-D1, C-I1/C-L1 at 1 rad/s
(N = 256 and 512) and at 10 rad/s (N = 256, plus N = 512 for one mode per
fixture), C-E1 at 1 rad/s, C-N1 on tP and the tP1 nonlinear trajectory
equivalence at 10 rad/s, the refusals and the records; with the gitignored
P8 record present, C-L1s's discrete-kernel node (skipped when absent).
MSRNOISE_TD_FULL=1 adds the other 10 rad/s N = 512 order nodes, C-E1 at
10 rad/s, the tP1 nonlinear gain equivalence and C-L1s's time-domain run
(about 4 min on owl; the P8 variant read from
``00runs/femffusion/2026-10-25/p8-f1/variant/``).
"""
from __future__ import annotations

import dataclasses
import functools
import math
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from msrnoise import flowing
from msrnoise import noise_sim as nsim
from msrnoise import surrogate as sg
from msrnoise import time_domain as td
from msrnoise.mesh import Mesh1D


def _full() -> bool:
    return os.environ.get('MSRNOISE_TD_FULL', '0') == '1'


full_only = pytest.mark.skipif(not _full(), reason='set MSRNOISE_TD_FULL=1 '
                               '(slow node; the verifier runs it)')

EPS = float(np.finfo(float).eps)
G = 2
CELLS = 8                      # cells per region
WIDTHS = (6.0, 10.0, 6.0)      # cm
N_CELLS = 3*CELLS
R = [np.arange(r*CELLS, (r + 1)*CELLS) for r in range(3)]   # region cells

# per-region data (card "Fixtures")
D_REG = ((1.4, 0.4), (1.2, 0.35), (1.4, 0.4))
V_REG = ((2e6, 2.2e5),)*3
SA_REG = ((0.010, 0.10), (0.008, 0.08), (0.010, 0.10))
SCAT_REG = (0.020, 0.025, 0.020)                       # down-scatter 0 -> 1
NU_REG = ((0.006, 0.14), (0.0, 0.0), (0.005, 0.15))
CHI_REG = ((1.0, 0.0),)*3
# the test author's per-cell variant tPv (MI7, MI8): v and chi_prompt by region
V_VAR = ((2e6, 2.2e5), (1.5e6, 1.6e5), (2.6e6, 2.9e5))
CHI_VAR = ((1.0, 0.0), (1.0, 0.0), (0.93, 0.07))
PRECURSORS = (dict(lambda_=0.3, beta=(0.004, 0.004)),
              dict(lambda_=3.0, beta=(0.003, 0.003)))


def _precursors() -> list:
    return [{'lambda': p['lambda_'], 'beta': list(p['beta']), 'chi': [1.0, 0.0]}
            for p in PRECURSORS]


@dataclasses.dataclass(frozen=True)
class Spec:
    regions: tuple = (0, 1, 2)       # whose data each region carries
    u: float = sg.STAGNANT_U
    loop_time_s: float | None = None
    return_fraction: float = 1.0
    left: str = 'reflecting'
    right: str = 'reflecting'
    v: tuple = V_REG
    chi: tuple = CHI_REG


_FLOW = dict(u=20.0, loop_time_s=2.0, return_fraction=0.9, left='zero_flux')
SPECS = {
    'tP': Spec(),
    'tPf': Spec(**_FLOW),
    'tP1': Spec(regions=(0, 0, 0)),
    'tP1f': Spec(regions=(0, 0, 0), **_FLOW),
    'tPv': Spec(v=V_VAR, chi=CHI_VAR),
    'tPs': Spec(u=2.0, loop_time_s=2.0, return_fraction=0.9),
    'tPg': Spec(loop_time_s=2.0, return_fraction=0.9),
    'tPo': Spec(u=2.0),
}


@functools.lru_cache(maxsize=None)
def _mesh() -> Mesh1D:
    w = np.repeat(np.asarray(WIDTHS)/CELLS, CELLS)
    return Mesh1D(np.cumsum(w) - w/2.0, w, float(sum(WIDTHS)))


def _per_cell(table, regions) -> np.ndarray:
    """(G, n) from a per-region table of (G,) rows."""
    out = np.empty((G, N_CELLS))
    for r, src in enumerate(regions):
        out[:, R[r]] = np.asarray(table[src], dtype=float)[:, None]
    return out


@dataclasses.dataclass(frozen=True, eq=False)
class Fixture:
    name: str
    spec: Spec
    arr: dict
    state: object
    tds: object

    @property
    def nu_crit(self) -> np.ndarray:
        return self.arr['nu']/self.state.k

    @property
    def x0(self) -> np.ndarray:
        return np.concatenate([np.asarray(self.state.phi0).ravel(),
                               np.asarray(self.state.C0).ravel()])


def _arrays(spec: Spec) -> dict:
    regs = spec.regions
    S = np.zeros((G, G, N_CELLS))
    for r, src in enumerate(regs):
        S[1, 0, R[r]] = SCAT_REG[src]
    return dict(D=_per_cell(D_REG, regs), v=_per_cell(spec.v, regs),
                sa=_per_cell(SA_REG, regs), nu=_per_cell(NU_REG, regs),
                chi=_per_cell(spec.chi, regs), S=S)


def _state(spec: Spec, arr: dict):
    return sg.lambda_mode(_mesh(), arr['D'], arr['v'], arr['sa'], arr['nu'],
                          _precursors(), u=spec.u, scatter=arr['S'],
                          chi_prompt=arr['chi'], groups=G, left=spec.left,
                          right=spec.right, loop_time_s=spec.loop_time_s,
                          return_fraction=spec.return_fraction)


@functools.lru_cache(maxsize=None)
def fx(name: str) -> Fixture:
    spec = SPECS[name]
    arr = _arrays(spec)
    state = _state(spec, arr)
    return Fixture(name, spec, arr, state, td.from_static_state(state))


def _block(f: Fixture, omega: float, *, loop: bool, dsa=None, dnu=None) -> sp.csc_matrix:
    """The reference block of the critical system (nu_sigma_f/k) at omega,
    with the fixture's loop or with an open inlet, optionally with sigma_a
    + dsa and nu_sigma_f/k + dnu."""
    a = f.arr
    sa = a['sa'] if dsa is None else a['sa'] + dsa
    nu = f.nu_crit if dnu is None else f.nu_crit + dnu
    s = f.spec
    lt = s.loop_time_s if loop else None
    rf = s.return_fraction if loop else 1.0
    return flowing.coupled_block_arrays(_mesh(), a['D'], a['v'], sa, nu, s.u,
                                        _precursors(), omega, lt, rf, a['S'],
                                        s.left, s.right, groups=G,
                                        chi_prompt=a['chi']).tocsc()


# ---------------------------------------------------------------------------
# modes and detectors of the card, built from the fixture's arrays
# ---------------------------------------------------------------------------

def _mode_values(f: Fixture, kind: str) -> np.ndarray:
    v = np.zeros((G, N_CELLS))
    if kind == 'absorption':          # sigma_a,1 in region 2's cells
        v[1, R[2]] = f.arr['sa'][1, R[2]]
    elif kind == 'fission':           # nu_sigma_f/k in region 0
        v[:, R[0]] = f.nu_crit[:, R[0]]
    elif kind == 'fission_all':       # test author: nu_sigma_f/k in every cell
        v[:] = f.nu_crit
    else:                             # source, group 0, uniform
        v[0, :] = 1.0
    return v


def _mode(f: Fixture, kind: str) -> td.CellMode:
    return td.CellMode('fission' if kind == 'fission_all' else kind,
                       _mode_values(f, kind), name=f'{kind} card')


def _det_weights(f: Fixture) -> list:
    dx = np.asarray(_mesh().cell_widths)
    w0 = np.zeros((G, N_CELLS))
    w0[:, R[2]] = f.nu_crit[:, R[2]]*dx[R[2]][None, :]
    w1 = np.zeros((G, N_CELLS))
    w1[1, R[0]] = dx[R[0]]/WIDTHS[0]
    return [w0, w1]


def _dets(f: Fixture) -> tuple:
    w0, w1 = _det_weights(f)
    return (td.CellDetector(w0, name='fission rate region 2'),
            td.CellDetector(w1, name='group-1 flux average region 0'))


def _b_ref(f: Fixture, kind: str) -> np.ndarray:
    """B per unit amplitude: -(A(X + values) - A(X)) x0 (+ q for a source),
    from the reference blocks at omega 0 with an open inlet."""
    vals = _mode_values(f, kind)
    nG = G*N_CELLS
    b = np.zeros(f.x0.size)
    if kind == 'source':
        b[:nG] = vals.ravel()
        return b
    base = _block(f, 0.0, loop=False)
    pert = (_block(f, 0.0, loop=False, dsa=vals) if kind == 'absorption'
            else _block(f, 0.0, loop=False, dnu=vals))
    out = -((pert - base) @ f.x0)
    assert np.all(out.imag == 0)
    return out.real


def _detect(f: Fixture, x: np.ndarray) -> np.ndarray:
    phi = x[:G*N_CELLS].reshape(G, N_CELLS)
    return np.array([np.sum(w*phi) for w in _det_weights(f)])


def _K_fd(f: Fixture, kind: str, omega: float) -> np.ndarray:
    A = _block(f, omega, loop=True)
    return _detect(f, splu(A).solve(_b_ref(f, kind).astype(complex)))


def _K_disc(f: Fixture, kind: str, omega: float, dt: float) -> np.ndarray:
    wp = (2.0/dt)*math.tan(omega*dt/2.0)
    L = _block(f, omega, loop=True) - _block(f, omega, loop=False)
    A = (_block(f, wp, loop=False) + L).tocsc()
    return _detect(f, splu(A).solve(_b_ref(f, kind).astype(complex)))


def _settle_guard(tds, omega: float) -> float:
    """The settle time, refused above 1e4 s before any run (card MC5: a
    dropped stagnant rule would otherwise run for L/u = 2.2e9 s)."""
    t_s = td.settle_time(tds, omega)
    assert t_s <= 1e4, f'settle time {t_s!r} s > 1e4 s'
    return t_s


@functools.lru_cache(maxsize=None)
def _gain_cells(name: str, kind: str, omega: float, N: int):
    """The per-cell gain through td.gain (linear), refitted with the
    (-1)^k column; returns (K (D,), dt)."""
    f = fx(name)
    _settle_guard(f.tds, omega)
    g = td.gain(f.tds, _mode(f, kind), _dets(f), omega, 1.0, N=N, linear=True)
    K = td.fit_gain(g['t'], g['y'], omega, 1.0, 'cos', step=g['dt'])['K']
    return np.asarray(K), float(g['dt']), g


def _rel(a, b) -> np.ndarray:
    return np.abs(np.asarray(a) - np.asarray(b))/np.abs(np.asarray(b))


def _run_fit(tds, mode, dets, omega, amplitude, N, *, linear, t_s):
    """integrate + fit (with the (-1)^k column) at the given settle time."""
    dt = td.step_size(tds, omega, N)
    T = 2.0*math.pi/omega
    t_end = t_s + 10.0*T
    run = td.integrate(tds, mode, td.Sinusoid(omega, amplitude, 'cos'), dt=dt,
                       t_end=t_end, linear=linear, detectors=dets,
                       window=(t_s, t_end))
    fit = td.fit_gain(run['t'], run['y'], omega, amplitude, 'cos', step=dt)
    return np.asarray(fit['K']), run


# ---------------------------------------------------------------------------
# D-P3.1: construction, C-D1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['tP', 'tPf', 'tPv', 'tP1', 'tP1f'])
def test_cd1_A0_bitwise_and_block_at_omega(name):
    """C-D1: A0 is real and bit for bit the omega = 0 open-inlet block with
    nu_sigma_f/k; M = 1/v per group and cell (1 on the precursor rows); A0
    + i omega M + L(omega) equals the block with the state's loop at omega
    within 4 eps max|A(omega)| (MC1, MC2, MC6, MI7)."""
    f = fx(name)
    t = f.tds
    ref0 = _block(f, 0.0, loop=False).toarray()
    assert np.all(ref0.imag == 0)
    assert not np.iscomplexobj(t.A0.data)
    assert np.array_equal(t.A0.toarray(), ref0.real)
    m = t.M.toarray()
    assert np.array_equal(m, np.diag(np.diag(m)))
    want = np.concatenate([(1.0/f.arr['v']).ravel(), np.ones(2*N_CELLS)])
    assert np.array_equal(np.diag(m), want)
    for omega in (1.0, 10.0, 0.37):
        ref = _block(f, omega, loop=True).toarray()
        got = (t.A0 + 1j*omega*t.M + t.loop_matrix(omega)).toarray()
        scale = np.abs(ref).max()
        assert np.abs(got - ref).max() <= 4.0*EPS*scale, (name, omega)


@pytest.mark.parametrize('name', ['tP', 'tPf', 'tPv'])
def test_cd1_attributes(name):
    """D-P3.1: base 'fv_critical', k_fv the state's k, phi0 and C0 the
    state's bit for bit, the loop data of the problem (MI12, MI14)."""
    f = fx(name)
    t = f.tds
    assert t.base == 'fv_critical'
    assert t.k_fv == f.state.k
    assert t.k_fv != 1.0
    assert np.array_equal(t.phi0, f.state.phi0)
    assert np.array_equal(t.cells.C0, f.state.C0)
    assert t.noise_system is None
    d = t.describe()
    assert d['base'] == 'fv_critical' and d['k_fv'] == f.state.k
    assert d['verified_band_rad_s'] is None
    if f.spec.loop_time_s is None:
        assert t.loop is None and d['loop_time_s'] is None
    else:
        assert t.loop.tau_s == f.spec.loop_time_s
        assert t.loop.return_fraction == f.spec.return_fraction
        assert d['loop_return_fraction'] == f.spec.return_fraction
    # the accepted state is critical far below the 1e-9 rule
    assert d['critical_residual'] <= 1e-12


@pytest.mark.parametrize('name', ['tP', 'tPv', 'tPf'])
def test_perturb_matrix_is_the_block_difference(name):
    """dA of a per-cell system (absorption and fission in both places the
    block carries nu_sigma_f) equals A(X + delta) - A(X) of the reference
    blocks, per cell (MC3 on the nonlinear path, MI8)."""
    f = fx(name)
    rng = np.random.default_rng(20261119)
    dsa = rng.uniform(0.0, 0.01, (G, N_CELLS))
    dnu = rng.uniform(0.0, 0.01, (G, N_CELLS))*(f.arr['nu'] > 0)
    ref = (_block(f, 0.0, loop=False, dsa=dsa, dnu=dnu)
           - _block(f, 0.0, loop=False)).toarray()
    got = f.tds.perturb_matrix(dsa, dnu).toarray()
    assert np.abs(got - ref.real).max() <= 64.0*EPS*np.abs(_block(f, 0.0, loop=False)).max()
    assert np.abs(ref.real).max() > 1e-3


@pytest.mark.parametrize('name', ['tP', 'tPv', 'tPf'])
@pytest.mark.parametrize('kind', ['absorption', 'fission', 'source', 'fission_all'])
def test_forcing_at_sinusoid_and_law(name, kind):
    """f(t) of a CellMode: A cos(omega t) B for a cosine start, a(t) B for a
    law, B the reference forcing (MC3, MC7, MI8, MI9; 'fission_all' covers
    region 2, whose chi_prompt differs on tPv)."""
    f = fx(name)
    mode = _mode(f, kind)
    b = _b_ref(f, kind)
    scale = np.abs(b).max()
    assert scale > 0
    t = 0.3
    got = td.forcing_at(f.tds, mode, td.Sinusoid(1.7, 0.7, 'cos'), t)
    assert np.abs(got - 0.7*math.cos(1.7*t)*b).max() <= 1e-13*scale
    got = td.forcing_at(f.tds, mode, td.Sinusoid(1.7, 0.7, 'sin'), t)
    assert np.abs(got - 0.7*math.sin(1.7*t)*b).max() <= 1e-13*scale

    def law(s):
        return 0.37 + 0.2*np.cos(0.5*np.asarray(s))
    got = td.forcing_at(f.tds, mode, law, t)
    assert np.abs(got - float(law(t))*b).max() <= 1e-13*scale


# ---------------------------------------------------------------------------
# C-I1, C-L1: linearized gains against K_disc and K_fd
# ---------------------------------------------------------------------------

_FLOOR = 1e-9


def _check_I1_L1(name, kind, omega, N):
    f = fx(name)
    K, dt, g = _gain_cells(name, kind, omega, N)
    Kd = _K_disc(f, kind, omega, dt)
    Kf = _K_fd(f, kind, omega)
    keep = np.abs(Kd) >= _FLOOR*np.abs(Kd).max()
    if not np.all(keep):
        print(f'C-I1 pairs below 1e-9 of max: {name} {kind} {omega} '
              f'{np.flatnonzero(~keep).tolist()}')
    assert np.any(keep)
    e_I1 = _rel(K, Kd)[keep]
    e_L1 = _rel(K, Kf)[keep]
    # discrete_kernel is the same K_disc (MI11)
    dk = td.discrete_kernel(f.tds, _mode(f, kind), _dets(f), omega, dt)
    assert np.all(_rel(dk['K'][keep], Kd[keep]) <= 1e-10)
    return e_I1, e_L1, keep, g


@pytest.mark.parametrize('name', ['tP', 'tPf'])
@pytest.mark.parametrize('kind', ['absorption', 'fission', 'source'])
def test_ci1_cl1_1rad(name, kind):
    """C-I1 (<= 1e-6 to K_disc) and C-L1 (<= 2e-4 to K_fd, order ratio
    e_256/e_512 in [3.5, 4.5] where e_512 >= 10 e_I1) at 1 rad/s (MC4,
    MC7, MI5 and the fission mode's MC3)."""
    _ci1_cl1(name, kind, 1.0)


# 10 rad/s: N = 256 for every pair; the N = 512 order on one mode per
# fixture in the default leg, the rest behind MSRNOISE_TD_FULL
_ORDER_10_DEFAULT = {('tP', 'absorption'), ('tPf', 'fission')}


@pytest.mark.parametrize('name', ['tP', 'tPf'])
@pytest.mark.parametrize('kind', ['absorption', 'fission', 'source'])
def test_ci1_cl1_10rad(name, kind):
    """C-I1 and C-L1 at 10 rad/s; the N = 512 order where listed (all with
    MSRNOISE_TD_FULL=1)."""
    order = _full() or (name, kind) in _ORDER_10_DEFAULT
    _ci1_cl1(name, kind, 10.0, order=order)


@full_only
@pytest.mark.parametrize('name', ['tP', 'tPf'])
@pytest.mark.parametrize('kind', ['absorption', 'fission', 'source'])
def test_ci1_cl1_0p1rad_full(name, kind):
    """C-I1 and C-L1 with the N = 512 order at 0.1 rad/s (MSRNOISE_TD_FULL=1;
    tPf's order ratio measured 3.568 against the floor 3.5)."""
    _ci1_cl1(name, kind, 0.1)


def _ci1_cl1(name, kind, omega, order=True):
    e_I1, e_L1, keep, g = _check_I1_L1(name, kind, omega, 256)
    assert np.all(e_I1 <= 1e-6), (e_I1, name, kind, omega)
    assert np.all(e_L1 <= 2e-4), (e_L1, name, kind, omega)
    # the run is the per-cell system's: the record names the rule and has
    # no advected flag (D-P3.3, D-P3.4)
    rec = g['record']
    assert rec['flags']['verified_band_rad_s'] is None
    assert 'advected_above_omega_res' not in rec['flags']
    if not order:
        return
    e_I1_512, e_512, keep2, _ = _check_I1_L1(name, kind, omega, 512)
    assert np.array_equal(keep, keep2)
    judged = e_512 >= 10.0*e_I1_512
    assert np.any(judged), (e_512, e_I1_512)
    ratio = e_L1/e_512
    assert np.all((ratio[judged] >= 3.5) & (ratio[judged] <= 4.5)), ratio


# ---------------------------------------------------------------------------
# D-P3.3, D-P3.4: settle rule and records
# ---------------------------------------------------------------------------

def test_settle_rule_stagnant_limit():
    """tP (u == STAGNANT_U exactly, open inlet): T_c = 1/lambda_min, so t_s
    = max(10 T, 20/0.3) and not 20 L/u = 4.4e10 s (MC5)."""
    t = fx('tP').tds
    assert td.settle_time(t, 1.0) == max(10.0*(2.0*math.pi/1.0), 20.0*(1.0/0.3))
    assert td.settle_time(t, 1.0) == 20.0*(1.0/0.3)
    assert td.settle_time(t, 0.1) == 10.0*(2.0*math.pi/0.1)
    assert td.settle_time(t, 10.0) <= 1e4
    assert t.cells.stagnant_limit is True
    assert 'stagnant' in t.cells.settle_rule


def test_settle_rule_flowing_and_loop():
    """D7 with the state's L/u and loop: tPs (u = 2 cm/s, tau = 2 s) gives
    T_c = 22/2 + 2 = 13 s > 1/0.3, tPo (u = 2 cm/s, open inlet) T_c = 11 s
    (MI1); tPg (u = STAGNANT_U with a loop)
    takes D7 too, T_c = 22/1e-8 + 2 (MI2); tPf's T_c is 1/lambda_min."""
    t = fx('tPs').tds
    assert t.cells.stagnant_limit is False
    assert td.settle_time(t, 1.0) == 20.0*13.0
    t = fx('tPo').tds
    assert t.cells.stagnant_limit is False and t.loop is None
    assert td.settle_time(t, 1.0) == 20.0*11.0
    t = fx('tPg').tds
    assert t.cells.stagnant_limit is False
    assert td.settle_time(t, 1.0) == 20.0*(22.0/sg.STAGNANT_U + 2.0)
    assert 'D7' in t.cells.settle_rule
    t = fx('tPf').tds
    assert td.settle_time(t, 1.0) == 20.0*(1.0/0.3)


def test_records_name_the_rule_and_carry_no_band():
    """integrate's record names the settle rule; flags carry
    verified_band_rad_s None and no advected flag; discrete_kernel too
    (MI10)."""
    for name, word in (('tP', 'stagnant'), ('tPf', 'D7')):
        f = fx(name)
        mode = _mode(f, 'source')
        run = td.integrate(f.tds, mode, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.5,
                           linear=True, detectors=_dets(f))
        rec = run['record']
        assert word in rec['settle_rule']
        assert rec['settle_rule'] == f.tds.cells.settle_rule
        assert rec['flags']['verified_band_rad_s'] is None
        assert 'advected_above_omega_res' not in rec['flags']
        assert rec['system']['verified_band_rad_s'] is None
        dk = td.discrete_kernel(f.tds, mode, _dets(f), 1.0, td.step_size(f.tds, 1.0))
        assert dk['record']['flags']['verified_band_rad_s'] is None
        assert 'advected_above_omega_res' not in dk['record']['flags']
        assert dk['record']['base'] == 'fv_critical'
        assert dk['record']['k_fv'] == f.state.k


def test_detector_is_absolute():
    """y = sum w dphi, never divided by the steady reading (MI5): a source
    step's first-step output equals the reference functional of dx."""
    f = fx('tP')
    run = td.integrate(f.tds, _mode(f, 'source'), lambda s: np.ones_like(np.asarray(s, dtype=float)),
                       dt=1e-3, t_end=2e-3, linear=True, detectors=_dets(f))
    ref = np.array([_detect(f, x) for x in run['dx_all']])
    assert np.abs(run['y_all'] - ref).max() <= 1e-14*np.abs(ref).max()
    assert np.abs(ref).max() > 0
    y0 = np.array([np.sum(w*f.state.phi0) for w in _det_weights(f)])
    assert np.allclose(run['y0'], y0, rtol=1e-15, atol=0)
    assert not np.allclose(y0, 1.0)


# ---------------------------------------------------------------------------
# C-E1: tP1 against the from_noise_system path of the same medium
# ---------------------------------------------------------------------------

def _medium(f: Fixture) -> dict:
    s = SPECS[f.name]
    src = s.regions[0]
    return dict(D=list(D_REG[src]), v=list(s.v[src]), sigma_a=list(SA_REG[src]),
                nu_sigma_f=list(NU_REG[src]), u=s.u,
                scatter=[[0.0, 0.0], [SCAT_REG[src], 0.0]],
                chi_prompt=list(s.chi[src]))


@functools.lru_cache(maxsize=None)
def _ns_td(name: str):
    f = fx(name)
    s = f.spec
    system = nsim.NoiseSystem('flowing', _mesh(), _medium(f), _precursors(),
                              np.ones((G, N_CELLS)), (0.1, 100.0),
                              s.loop_time_s, s.return_fraction,
                              faces=(s.left, s.right))
    return td.from_noise_system(system, base='fv_critical')


def _ns_mode(kind: str):
    if kind == 'absorption':
        ind = np.zeros(N_CELLS)
        ind[R[2]] = 1.0
        return nsim.absorption_mode('abs r2 g1', nsim.explicit(ind), groups=1,
                                    unit=nsim.RELATIVE)
    return nsim.source_mode('src g0', nsim.uniform(), groups=0)


def _e1_dets():
    cells = (td.CellDetector(np.vstack([np.zeros(N_CELLS),
                                        np.where(np.arange(N_CELLS) < CELLS,
                                                 np.asarray(_mesh().cell_widths)/6.0,
                                                 0.0)]), name='g1 avg r0'),
             td.CellDetector(np.vstack([np.where(np.arange(N_CELLS) >= 2*CELLS,
                                                 np.asarray(_mesh().cell_widths)/6.0,
                                                 0.0), np.zeros(N_CELLS)]),
                             name='g0 avg r2'))
    noise = (nsim.Detector('g1 avg r0', kind='window', x_lo_cm=0.0, x_hi_cm=6.0,
                           groups=1),
             nsim.Detector('g0 avg r2', kind='window', x_lo_cm=16.0, x_hi_cm=22.0,
                           groups=0))
    return cells, noise


@pytest.mark.parametrize('name', ['tP1', 'tP1f'])
def test_ce1_blocks_equal(name):
    """C-E1: A0 and M of the per-cell system equal the from_noise_system
    (fv_critical) system's within 4 eps of their largest entry; k and phi0
    agree; the loop entries too."""
    f = fx(name)
    t1 = f.tds
    t2 = _ns_td(name)
    assert t2.base == 'fv_critical'
    a1, a2 = t1.A0.toarray(), t2.A0.toarray()
    assert np.abs(a1 - a2).max() <= 4.0*EPS*np.abs(a2).max()
    m1, m2 = t1.M.diagonal(), t2.M.diagonal()
    assert np.abs(m1 - m2).max() <= 4.0*EPS*np.abs(m2).max()
    assert abs(t1.k_fv - t2.k_fv) <= 1e-12*t2.k_fv
    assert np.abs(t1.phi0 - t2.phi0).max() <= 1e-10*np.abs(t2.phi0).max()
    l1 = t1.loop_matrix(1.0).toarray()
    l2 = t2.loop_matrix(1.0).toarray()
    assert np.abs(l1 - l2).max() <= 4.0*EPS*max(np.abs(l2).max(), 1e-300)
    assert (np.abs(l2).max() > 0) == (f.spec.loop_time_s is not None)


def _ce1_gains(name, omega):
    f = fx(name)
    t_s = _settle_guard(f.tds, omega)
    cdets, ndets = _e1_dets()
    for kind in ('absorption', 'source'):
        cmode = td.CellMode(kind, _mode_values(f, kind) if kind == 'absorption'
                            else _mode_values(f, 'source'))
        K1, _ = _run_fit(f.tds, cmode, cdets, omega, 1.0, 256, linear=True, t_s=t_s)
        K2, _ = _run_fit(_ns_td(name), _ns_mode(kind), ndets, omega, 1.0, 256,
                         linear=True, t_s=t_s)
        assert np.all(np.abs(K2) > 0)
        assert np.all(_rel(K1, K2) <= 1e-10), (name, kind, omega, _rel(K1, K2))


@pytest.mark.parametrize('name', ['tP1', 'tP1f'])
def test_ce1_linear_gains_1rad(name):
    """C-E1: linear gains of the absorption and source modes equal within
    1e-10 relative, via integrate at the per-cell settle time (owner ruling
    2026-11-19), 1 rad/s."""
    _ce1_gains(name, 1.0)


@full_only
@pytest.mark.parametrize('name', ['tP1', 'tP1f'])
def test_ce1_linear_gains_10rad(name):
    _ce1_gains(name, 10.0)


# ---------------------------------------------------------------------------
# C-N1: the nonlinear (bilinear) path
# ---------------------------------------------------------------------------

C_N1_LEVELS = (0.08, 0.04, 0.02)     # owner ruling 2026-11-19


def test_cn1_second_order_on_tP():
    """C-N1 on tP, absorption mode, the card's first detector, 10 rad/s:
    |G(a) - G_lin|/|G_lin| falls by a factor in [3.5, 4.5] per halving of
    the response amplitude a (a fraction of the detector's steady value)
    where it exceeds 1e-8 relative (MC8)."""
    f = fx('tP')
    omega = 10.0
    mode = _mode(f, 'absorption')
    det = _dets(f)[:1]
    t_s = _settle_guard(f.tds, omega)
    K_lin, _ = _run_fit(f.tds, mode, det, omega, 1.0, 256, linear=True, t_s=t_s)
    y0 = float(np.sum(_det_weights(f)[0]*f.state.phi0))
    d = []
    for a in C_N1_LEVELS:
        A = a*y0/abs(K_lin[0])
        K_a, _ = _run_fit(f.tds, mode, det, omega, A, 256, linear=False, t_s=t_s)
        d.append(abs(K_a[0] - K_lin[0])/abs(K_lin[0]))
    print('C-N1 tP relative differences', d)
    assert d[0] > 1e-6            # the bilinear term acts (not vacuous)
    for big, small in zip(d[:-1], d[1:]):
        if small > 1e-8:
            assert 3.5 <= big/small <= 4.5, d
    assert d[-1] > 1e-8


def test_cn1_nonlinear_trajectory_equals_noise_system_path_on_tP1():
    """C-N1 on tP1, default leg: the nonlinear trajectories of the absorption
    mode (amplitude 1e-3, a response of 5.2 % of the steady readings;
    10 rad/s, the first 3 periods) of the per-cell and from_noise_system
    systems agree within 1e-9 of their largest value (about 2e-16 measured),
    and differ from the linearized run by more than 1e-3 of it (MC8)."""
    A = 1e-3
    f = fx('tP1')
    omega = 10.0
    cdets, ndets = _e1_dets()
    cmode = td.CellMode('absorption', _mode_values(f, 'absorption'))
    dt = td.step_size(f.tds, omega, 256)
    t_end = 3*2.0*math.pi/omega
    kw = dict(dt=dt, t_end=t_end, window=(0.0, t_end))
    y1 = td.integrate(f.tds, cmode, td.Sinusoid(omega, A), linear=False,
                      detectors=cdets, **kw)['y']
    y2 = td.integrate(_ns_td('tP1'), _ns_mode('absorption'), td.Sinusoid(omega, A),
                      linear=False, detectors=ndets, **kw)['y']
    yl = td.integrate(f.tds, cmode, td.Sinusoid(omega, A), linear=True,
                      detectors=cdets, **kw)['y']
    scale = np.abs(y2).max(axis=0)
    assert np.all(scale > 0)
    assert np.all(np.abs(y1 - y2).max(axis=0) <= 1e-9*scale)
    print('C-N1 tP1 trajectory', np.abs(y1 - y2).max(axis=0)/scale,
          np.abs(y1 - yl).max(axis=0)/scale, scale)
    assert np.all(np.abs(y1 - yl).max(axis=0) >= 1e-3*scale)


@full_only
def test_cn1_nonlinear_equals_noise_system_path_on_tP1():
    """C-N1 on tP1: the nonlinear gain of the absorption mode at a = 0.08
    equals the from_noise_system path's within 1e-9 relative (MC8;
    MSRNOISE_TD_FULL, two bilinear runs of 30k steps)."""
    f = fx('tP1')
    omega = 10.0
    t_s = _settle_guard(f.tds, omega)
    cdets, ndets = _e1_dets()
    cmode = td.CellMode('absorption', _mode_values(f, 'absorption'))
    K_lin, _ = _run_fit(f.tds, cmode, cdets[:1], omega, 1.0, 256, linear=True, t_s=t_s)
    y0 = float(np.sum(cdets[0].weights*f.state.phi0))
    A = 0.08*y0/abs(K_lin[0])
    K1, _ = _run_fit(f.tds, cmode, cdets, omega, A, 256, linear=False, t_s=t_s)
    K2, _ = _run_fit(_ns_td('tP1'), _ns_mode('absorption'), ndets, omega, A, 256,
                     linear=False, t_s=t_s)
    assert np.all(_rel(K1, K2) <= 1e-9), _rel(K1, K2)
    # and the nonlinear gain differs from the linear one (the bilinear term)
    assert abs(K1[0] - K_lin[0])/abs(K_lin[0]) > 1e-6


# ---------------------------------------------------------------------------
# C-R1: refusals
# ---------------------------------------------------------------------------

def test_cr1_not_a_static_state():
    f = fx('tP')
    for bad in (None, dict(f.state.problem), f.tds, f.state.problem):
        with pytest.raises(ValueError, match='StaticState'):
            td.from_static_state(bad)


def test_cr1_phi0_not_positive():
    st = fx('tP').state
    phi = np.array(st.phi0)
    phi[1, 5] = -phi[1, 5]
    with pytest.raises(ValueError, match='positive'):
        td.from_static_state(dataclasses.replace(st, phi0=phi))
    phi = np.array(st.phi0)
    phi[0, 3] = 0.0
    with pytest.raises(ValueError, match='positive'):
        td.from_static_state(dataclasses.replace(st, phi0=phi))


@pytest.mark.parametrize('name', ['tP', 'tPf'])
def test_cr1_not_critical(name):
    """||(A0 + L(0)) x0|| > 1e-9 ||F x0||: k off by 1e-6 relative, or C0 of
    one family off by 1e-6 relative, both far between the 1e-9 rule and a
    1e-3 one (MI3, MI4, MI14)."""
    st = fx(name).state
    with pytest.raises(ValueError, match='not critical'):
        td.from_static_state(dataclasses.replace(st, k=st.k*(1.0 + 1e-6)))
    c0 = np.array(st.C0)
    c0[0] *= 1.0 + 1e-6
    with pytest.raises(ValueError, match='not critical'):
        td.from_static_state(dataclasses.replace(st, C0=c0))
    # the unperturbed state is accepted
    assert td.from_static_state(st).cells.critical_residual <= 1e-12


def test_cr1_loop_is_part_of_the_check():
    """tPf's state (with its loop) is critical only with L(0): the open-inlet
    block alone leaves a residual far above 1e-9 (MI4)."""
    f = fx('tPf')
    A_open = _block(f, 0.0, loop=False)
    A_loop = _block(f, 0.0, loop=True)
    r_open = np.abs(A_open @ f.x0).max()
    r_loop = np.abs(A_loop @ f.x0).max()
    fx0 = np.abs(_block(f, 0.0, loop=False, dnu=-f.nu_crit) @ f.x0
                 - A_open @ f.x0).max()
    assert r_loop <= 1e-12*fx0
    assert r_open >= 1e-6*fx0
    assert f.tds.cells.critical_residual <= 1e-12


def test_cr1_feedback_refused():
    """No feedback: the constructor and every call refuse it (MI13)."""
    f = fx('tP')
    fb = object()
    with pytest.raises(ValueError, match='feedback'):
        td.from_static_state(f.state, feedback=fb)
    mode = _mode(f, 'source')
    dets = _dets(f)
    msg = 'takes no feedback'
    with pytest.raises(ValueError, match=msg):
        td.integrate(f.tds, mode, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.2,
                     detectors=dets, feedback=fb)
    with pytest.raises(ValueError, match=msg):
        td.gain(f.tds, mode, dets, 1.0, 1.0, feedback=fb)
    with pytest.raises(ValueError, match=msg):
        td.discrete_kernel(f.tds, mode, dets, 1.0, 0.05, feedback=fb)
    with pytest.raises(ValueError, match=msg):
        td.settle_time(f.tds, 1.0, feedback=fb)
    with pytest.raises(ValueError, match=msg):
        td.forcing_at(f.tds, mode, td.Sinusoid(1.0, 1.0), 0.1, feedback=fb)


@pytest.mark.parametrize('bad, word', [
    (np.ones(N_CELLS), 'shape'),
    (np.ones((G, N_CELLS, 1)), 'shape'),
    (np.ones((G, N_CELLS))*np.nan, 'finite'),
    (np.where(np.arange(N_CELLS) == 3, np.inf, 1.0)[None, :].repeat(G, 0), 'finite'),
    (np.ones((G, N_CELLS))*(1 + 0j), 'real'),
    (np.ones((G, N_CELLS), dtype=bool), 'real'),
    (np.full((G, N_CELLS), 'a'), 'real'),
])
def test_cr1_cell_arrays_refused(bad, word):
    with pytest.raises(ValueError, match=word):
        td.CellMode('source', bad)
    with pytest.raises(ValueError, match=word):
        td.CellDetector(bad)


def test_cr1_wrong_shape_at_use_and_kind():
    f = fx('tP')
    with pytest.raises(ValueError, match='kind'):
        td.CellMode('velocity', np.ones((G, N_CELLS)))
    for shape in ((G, N_CELLS + 1), (N_CELLS, G), (1, N_CELLS), (3, N_CELLS)):
        m = td.CellMode('source', np.ones(shape))
        with pytest.raises(ValueError, match='shape'):
            td.forcing_at(f.tds, m, td.Sinusoid(1.0, 1.0), 0.0)
        with pytest.raises(ValueError, match='shape'):
            td.discrete_kernel(f.tds, m, (), 1.0, 0.05)
        d = td.CellDetector(np.ones(shape))
        with pytest.raises(ValueError, match='shape'):
            td.integrate(f.tds, _mode(f, 'source'), td.Sinusoid(1.0, 1.0), dt=0.05,
                         t_end=0.1, detectors=(d,))


def test_cr1_fission_mode_without_fission():
    """A fission CellMode on cells whose nu_sigma_f is 0 in every group
    (region 1) is refused; touching one fissile cell too is accepted."""
    f = fx('tP')
    v = np.zeros((G, N_CELLS))
    v[:, R[1]] = 0.01
    m = td.CellMode('fission', v)
    with pytest.raises(ValueError, match='nu_sigma_f is 0'):
        td.forcing_at(f.tds, m, td.Sinusoid(1.0, 1.0), 0.0)
    with pytest.raises(ValueError, match='nu_sigma_f is 0'):
        td.discrete_kernel(f.tds, m, _dets(f), 1.0, 0.05)
    with pytest.raises(ValueError, match='nu_sigma_f is 0'):
        td.integrate(f.tds, m, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.1)
    v[:, R[0][-1]] = 0.01
    out = td.forcing_at(f.tds, td.CellMode('fission', v), td.Sinusoid(1.0, 1.0), 0.0)
    assert np.abs(out).max() > 0


def test_cr1_kinds_do_not_mix():
    """CellMode/CellDetector only on a per-cell system; noise_sim.Mode and
    Detector only on a from_noise_system system (MI6)."""
    f = fx('tP1')
    t_ns = _ns_td('tP1')
    cmode = _mode(f, 'source')
    cdets, ndets = _e1_dets()
    nmode = _ns_mode('source')
    with pytest.raises(ValueError, match='from_static_state'):
        td.forcing_at(t_ns, cmode, td.Sinusoid(1.0, 1.0), 0.0)
    with pytest.raises(ValueError, match='from_static_state'):
        td.integrate(t_ns, cmode, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.1)
    with pytest.raises(ValueError, match='from_static_state'):
        td.discrete_kernel(t_ns, cmode, ndets, 1.0, 0.05)
    with pytest.raises(ValueError, match='from_static_state'):
        td.integrate(t_ns, nmode, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.1,
                     detectors=cdets)
    with pytest.raises(ValueError, match='CellMode'):
        td.forcing_at(f.tds, nmode, td.Sinusoid(1.0, 1.0), 0.0)
    with pytest.raises(ValueError, match='CellMode'):
        td.discrete_kernel(f.tds, nmode, cdets, 1.0, 0.05)
    with pytest.raises(ValueError, match='CellDetector'):
        td.integrate(f.tds, cmode, td.Sinusoid(1.0, 1.0), dt=0.05, t_end=0.1,
                     detectors=ndets)


# ---------------------------------------------------------------------------
# C-L1s: the P8 variant against surrogate.noise_kernel (FULL only)
# ---------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parents[1]


def _variant_dir() -> Path | None:
    """The P8 variant record: this tree's 00runs, else that of a tree above
    it (a linked worktree under the main checkout's 00runs/tmp/)."""
    rel = Path('00runs/femffusion/2026-10-25/p8-f1/variant')
    for root in [_REPO] + list(_REPO.parents):
        p = root/rel
        if (p/'variant.json').is_file() and (p/'surrogate').is_dir():
            return p
    return None


@functools.lru_cache(maxsize=None)
def _p8():
    """F1.4's model on the P8 variant (m = 8, reflecting faces, open inlet,
    u = STAGNANT_U): the per-cell system, F1.4's CellMode (delta sigma_a =
    sigma_a,1 on the three regions of layer 6, z in [-10, -4] cm) and
    CellDetector (the layer's critical production rate), and K_ms = sum_r
    sigma_a,1(r) K[R6, absorption(1, region r)] of surrogate.noise_kernel
    at 10 rad/s."""
    vdir = _variant_dir()
    if vdir is None:
        pytest.skip('00runs/femffusion/2026-10-25/p8-f1/variant/ is absent '
                    '(gitignored P8 record)')
    import json
    pin = json.loads((vdir/'variant.json').read_text())['variant_sha256']
    var = sg.read(vdir/'surrogate')
    assert var.sha256 == pin
    m = 8
    ca = var.cell_arrays(m, sg.STAGNANT_U)
    state = sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                           var.precursors(), u=ca['u'], scatter=ca['scatter'],
                           chi_prompt=ca['chi_prompt'], groups=ca['groups'],
                           left='reflecting', right='reflecting', loop_time_s=None)
    tds = td.from_static_state(state)
    z = np.asarray(var.z_edges_cm, dtype=float)
    win = (-10.0, -4.0)
    regions = [r for r in range(z.size - 1)
               if z[r] >= win[0] - 1e-9 and z[r + 1] <= win[1] + 1e-9]
    assert len(regions) == 3
    mesh = ca['mesh']
    n = mesh.n_cells
    Gv = int(ca['groups'])
    low = 1
    vals = np.zeros((Gv, n))
    for r in regions:
        vals[low, r*m:(r + 1)*m] = ca['sigma_a'][low, r*m:(r + 1)*m]
    dx = np.asarray(mesh.cell_widths)
    cells = np.flatnonzero(np.abs(vals).sum(axis=0) > 0)
    assert cells.size == 3*m
    w = np.zeros((Gv, n))
    nu_c = np.asarray(ca['nu_sigma_f'])/state.k
    w[:, cells] = nu_c[:, cells]*dx[cells][None, :]
    omega = 10.0
    modes = [sg.absorption_mode(low, (float(z[r]), float(z[r + 1])), name=f'abs r{r}')
             for r in regions]
    ker = sg.noise_kernel(var, state, modes, [sg.fission_rate_detector(win, name='R6')],
                          [omega])
    sig = [float(ca['sigma_a'][low, r*m]) for r in regions]
    K_ms = complex(sum(s*ker.K[0, 0, j] for j, s in enumerate(sig)))
    return tds, td.CellMode('absorption', vals), (td.CellDetector(w),), omega, K_ms


def test_cl1s_p8_variant_discrete_kernel():
    """C-L1s, default leg (needs the gitignored P8 record): the discrete
    kernel at dt = T/256 of F1.4's mode and detector against K_ms, <= 2e-4
    (the warping alone), and K_ms the planner's F-7 value at 10 rad/s to its
    printed digits (-5.7222 + 1.3366i)."""
    tds, mode, dets, omega, K_ms = _p8()
    assert abs(K_ms - (-5.7222 + 1.3366j)) <= 1e-4
    dt = td.step_size(tds, omega, 256)
    K = td.discrete_kernel(tds, mode, dets, omega, dt)['K'][0]
    e = abs(K - K_ms)/abs(K_ms)
    print('C-L1s discrete kernel', K, K_ms, e)
    assert e <= 2e-4


@full_only
def test_cl1s_p8_variant_10rad():
    """C-L1s: F1.4's mode and detector on the P8 variant at 10 rad/s, N =
    256 (a 613k-step run, about 4 min on owl): |K_TD - K_ms|/|K_ms| <=
    2e-4."""
    tds, mode, dets, omega, K_ms = _p8()
    _settle_guard(tds, omega)
    g = td.gain(tds, mode, dets, omega, 1.0, N=256, linear=True)
    K_td = td.fit_gain(g['t'], g['y'], omega, 1.0, 'cos', step=g['dt'])['K'][0]
    e = abs(K_td - K_ms)/abs(K_ms)
    print('C-L1s', K_td, K_ms, e)
    assert e <= 2e-4
