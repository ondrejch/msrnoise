"""msrnoise.at_power.kernel and augmented_block: the noise kernel linearized
about the at-power state (AK-1..AK-6).

References are the test's own:

* own_block: the closed-loop block about the state assembled here from the
  specification's definitions and feedback's thermal rows (tests/feedback_exact.thermal_matrix_rate),
  never from at_power's internals: the open-loop block A is
  flowing.coupled_block_arrays on the state's per-cell sigma_a and nu_crit
  (by definition); B_T is (dA/dtheta) x0, taken as a difference of two
  such blocks (cross sections are cell-local and enter the block linearly,
  so the difference is exact up to roundoff and carries the prompt-only
  births on the neutron rows and the beta_i births on the precursor rows
  by construction); a mode's forcing is -(dA_mode) x0 the same way; the
  power map nu_crit dx/Pi0, the direct term e with the nu_sigma_f
  derivative divided by k_hot, and the thermal rows at the state's power.
  The channel derivatives come from tests/at_power_exact.py (the state's own).
* 50-digit solves (feedback_exact.mp_solve) of the module's own double
  matrices, judged by C kappa_1 eps with C = 10 (the near-critical roundoff rule; AK-1 is
  judged against the 50-digit solve).
* AK-2: the exact node-wise state (at_power_exact.exact_nodes) and
  flowing.harmonic_reference_cell_averages with one region per node.
* AK-3: central differences of the nonlinear steady solve at fixed k_hot
  (at_power.solve, control='power').
* AK-4: feedback.kernel on the fv_critical system (the plain kernel).

AK-1 follows two rules: the judged accuracy test is
against a 50-digit solve of the same discrete system, at_power's route A
and noise_sim alike, each within 10 kappa_1 eps of its own matrix; the
unrefined augmented solve equals noise_sim's bit for bit with one thermal
node on AP-M, and lies within 10 kappa_1(Z) eps of
it otherwise (AP-M nodes 'cells', C2 with either node choice: a stated reading of the specification); K_open equals noise_sim's K bit for bit and
the temperatures are exactly 0.0.

AK-3c reading (a judgment call, adopted
here because it is the one consistent with the kernel definition): AP-D is defined from its
system, so the channels are rebuilt on the system whose reference sigma_a
is scaled; then every per-cell sigma_a,i of the state scales by 1 +- 1e-6,
which is what a unit relative amplitude means in the kernel definition.

Default leg: AK-1 in full on AP-M 64 cells (the 50-digit items on a small
mesh) and its exact items (bitwise, temperatures 0) on AP-M 256 and C2;
AK-2..AK-6 as the specification states them; the structural and 50-digit checks at
16 cells. MSRNOISE_ATPOWER_FULL=1 adds AK-1's 50-digit and kappa items on
AP-M 256 and C2 (the specified AK-1 configurations; about 2 min on the reference machine).

Taking Pi0 as 1.0 would change nothing: the state is normalized to unit
production, so Pi0 = 1 to its last bits and no state the solve returns can tell
the two apart.
"""
from __future__ import annotations

import dataclasses
import functools
import os

import mpmath
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import at_power_exact as ex
import feedback_exact as fx
from msrnoise import at_power, feedback as fb, flowing, noise_sim as ns, time_domain as td

FULL = os.environ.get('MSRNOISE_ATPOWER_FULL') == '1'

EPS = fx.EPS                 # 2^-52
C = fx.C_KAPPA               # 10
AK1_OMEGA = (1e-2, 1e-1, 1.0, 1e1, 1e2)
AK2_OMEGA = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
AK4_OMEGA = (1e-2, 1e-1, 1.0, 1e1)
RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)          # RT_OMEGA of tests/test_feedback_routes.py
BE_MAX = 1e-10                             # test_b1_backward_error_flowing, tests/test_feedback.py


# --- systems, models and states ---------------------------------------------------

@functools.lru_cache(maxsize=None)
def system_of(key):
    """('AP-M', n) the specified AP-M; ('AP-M-open', n) its open inlet;
    ('AP-M-graded', n) widths proportional to 1.03^i and D = 1.3 cm (dx and
    D not 1); ('C2',) the shipped flowing case; ('tN2', n) the 2-G flowing
    fixture of feedback_exact."""
    kind = key[0]
    if kind == 'AP-M':
        return ex.ap_m(key[1])
    if kind == 'AP-M-open':
        return ex.ap_m(key[1], loop=False)
    if kind == 'AP-M-graded':
        return ex.ap_m(key[1], D=1.3, grading=1.03)
    if kind == 'C2':
        return fx.case('C2')[0]
    if kind == 'tN2':
        return fx.flowing_fixture('tN2', key[1])
    raise KeyError(key)


def _salt_capacity(syskey) -> float:
    if syskey[0].startswith('AP-M'):
        return ex.MF
    s = system_of(syskey)
    return fx.WC*float(s.mesh.length)/float(s.u)


def _nodes(syskey, nodes):
    if isinstance(nodes, int) and nodes > 1:
        assert syskey[0].startswith('AP-M')
        return ex.equal_edges(nodes)
    return nodes


def make_model(syskey, chan, *, P0=ex.P0_W, nodes=1, r_T=0.0, scale=1.0, system=None):
    """chan 'M' (the production channels of AP-M, alphas times scale) or 'D'
    (AP-D's density channels on `system`, default the key's system)."""
    system = system_of(syskey) if system is None else system
    th = fb.ThermalModel(power_W=float(P0), salt_heat_capacity_J_per_K=_salt_capacity(syskey),
                         graphite_heat_capacity_J_per_K=ex.MG, conductance_W_per_K=ex.HA,
                         salt_power_fraction=ex.GAMMA, loop_return_fraction_T=float(r_T),
                         nodes=_nodes(syskey, nodes))
    if chan == 'M':
        ch = fb.ProductionChannels(ex.ALPHA_S*scale, ex.ALPHA_G*scale)
    else:
        ch = fb.density_channels(ex.BETA_V, {'sigma_a': ex.SHARE_SA,
                                             'nu_sigma_f': ex.SHARE_NF}, system)
    return fb.FeedbackModel(th, ch)


def own_derivatives(system, chan, scale=1.0):
    """(d_sigma_a, d_nu_sigma_f) (2, G) from at_power_exact (the state's own)."""
    if chan == 'M':
        return ex.production_derivatives(system, ex.ALPHA_S*scale, ex.ALPHA_G*scale)
    return ex.density_derivatives(system)


@functools.lru_cache(maxsize=None)
def state_of(syskey, chan, P0=ex.P0_W, nodes=1, r_T=0.0, control='k', k_from_P=None,
             scale=1.0, offset=0.0):
    """at_power.solve on a configuration; control 'power': k_target the
    k_hot of a control 'k' solve at k_from_P W, bracket (0.8, 1.3) k_from_P
    (P0 of the model stays the given one, so the solved power differs)."""
    system = system_of(syskey)
    model = make_model(syskey, chan, P0=P0, nodes=nodes, r_T=r_T, scale=scale)
    if control == 'k':
        return at_power.solve(system, model, inlet_offset_K=offset)
    ref = state_of(syskey, chan, k_from_P, nodes, r_T, 'k', None, scale, offset)
    return at_power.solve(system, model, control='power', k_target=ref.k_hot,
                          power_bracket_W=(0.8*k_from_P, 1.3*k_from_P), inlet_offset_K=offset)


def modes_of(system, *, inlet=True):
    """The specified fixture modes, absolute fission (0.5 /cm, every group),
    advected relative fission (a complex direct power term), on 2-G
    relative fission and absorption of group 1 alone, and the
    inlet-temperature mode."""
    G = system.G
    modes = list(fx.fixture_modes(system))
    modes.append(ns.fission_mode('fis_abs', groups=fx.all_groups(G), unit='1/cm',
                                 coefficient=0.5))
    modes.append(ns.fission_mode('fis_adv', ns.advected(), groups=fx.all_groups(G)))
    if G > 1:
        modes.append(ns.fission_mode('fis_g1', groups=1))
        modes.append(ns.absorption_mode('abs_g1', groups=1, coefficient=-2.0))
    if inlet:
        modes.append(fb.inlet_temperature_mode('T_inlet'))
    return tuple(modes)


def state_system(state):
    return dataclasses.replace(state.system, phi0=state.phi0)


# --- own assembly of the block about the state -------------------------------

def _rep(system, key):
    p = flowing._group_arrays(system.medium)
    G, n = system.G, system.n
    return np.repeat(np.asarray(p[key], dtype=float).reshape(G, 1), n, axis=1)


def block_on(system, sigma_a, nu_sigma_f, omega):
    """flowing.coupled_block_arrays on per-cell (G, n) sigma_a and
    nu_sigma_f, every other coefficient the system's (the specified A)."""
    p = flowing._group_arrays(system.medium)
    return sp.csc_matrix(flowing.coupled_block_arrays(
        system.mesh, _rep(system, 'D'), _rep(system, 'v'), np.asarray(sigma_a, dtype=float),
        np.asarray(nu_sigma_f, dtype=float), p['u'], system.precursors, omega,
        system.loop_time_s, system.return_fraction, p['scatter'], system.faces[0],
        system.faces[1], None, None, groups=system.G, chi_prompt=_rep(system, 'chi_prompt')),
        dtype=complex)


class OwnBlock:
    """The closed loop about an AtPowerState, assembled from the specification."""

    def __init__(self, state, derivs):
        s = state.system
        self.state, self.s = state, s
        self.G, self.n, self.C = s.G, s.n, s.C
        self.N = self.n*(self.G+self.C)
        self.dx = np.asarray(s.mesh.cell_widths, dtype=float)
        self.phi0 = np.asarray(state.phi0, dtype=float)
        self.sa = np.asarray(state.sigma_a, dtype=float)
        self.nc = np.asarray(state.nu_crit, dtype=float)
        self.k = float(state.k_hot)
        self.node, self.w = ex.node_of_cell(s, state.feedback.thermal.nodes)
        self.nT = self.w.size
        self.x0 = np.concatenate([self.phi0.ravel(), np.zeros(self.C*self.n)])
        self.A0 = block_on(s, self.sa, self.nc, 0.0)
        self.cell_of_row = np.arange(self.N) % self.n
        d_sa, d_nf = derivs
        self.d_sa = np.asarray(d_sa, dtype=float)
        self.d_nf = np.asarray(d_nf, dtype=float)/self.k            # control factor held
        self.Pi0 = float((self.nc*self.phi0*self.dx[None, :]).sum())
        BT = np.zeros((self.N, 2*self.nT), dtype=complex)
        for c in range(2):
            col = self.dA_x0(np.repeat(self.d_sa[c][:, None], self.n, axis=1),
                             np.repeat(self.d_nf[c][:, None], self.n, axis=1))
            for j in range(self.nT):
                m = self.node[self.cell_of_row] == j
                BT[m, c*self.nT+j] = col[m]
        self.B_T = BT
        P = np.zeros((self.nT, self.N))
        for g in range(self.G):
            P[self.node, g*self.n+np.arange(self.n)] = self.nc[g]*self.dx/self.Pi0
        self.P = P
        self.e = np.array([np.bincount(self.node, weights=(self.d_nf[c][:, None]*self.phi0
                                                           * self.dx[None, :]).sum(axis=0),
                                       minlength=self.nT)/self.Pi0 for c in range(2)])
        th = state.feedback.thermal
        L, u = float(s.mesh.length), float(s.u)
        self.th = dict(P0=float(state.power_W), Mf=th.salt_heat_capacity_J_per_K,
                       Mg=th.graphite_heat_capacity_J_per_K, hA=th.conductance_W_per_K,
                       gamma=th.salt_power_fraction, r_T=th.loop_return_fraction_T, Ks=None,
                       Wc=th.salt_heat_capacity_J_per_K*u/L)
        self.part = dict(n_nodes=self.nT, weights=self.w)

    def dA_x0(self, dsa, dnf) -> np.ndarray:
        """(dA) x0 for real per-cell changes (G, n) of sigma_a and nu_sigma_f:
        the difference of two blocks over a step that keeps every cross
        section non-negative (exact up to roundoff: the block is linear in
        both); asserts that dA is cell-local and touches flux columns only."""
        dsa, dnf = np.asarray(dsa, dtype=float), np.asarray(dnf, dtype=float)
        ratios = [0.0]
        for d, base in ((dsa, self.sa), (dnf, self.nc)):
            nz = d != 0
            if np.any(nz):
                assert np.all(base[nz] > 0), 'a change on a zero cross section'
                ratios.append(float(np.max(np.abs(d[nz])/base[nz])))
        if max(ratios) == 0.0:
            return np.zeros(self.N, dtype=complex)
        t = 0.5/max(ratios)
        dA = (block_on(self.s, self.sa+t*dsa, self.nc+t*dnf, 0.0)-self.A0)/t
        coo = sp.coo_matrix(dA)
        nz = coo.data != 0
        assert np.all(coo.row[nz] % self.n == coo.col[nz] % self.n), 'dA not cell-local'
        assert np.all(coo.col[nz] < self.G*self.n), 'dA touches a precursor column'
        return np.asarray(dA@self.x0).ravel()

    def mode_changes(self, mode, omega):
        """(delta sigma_a, delta nu_sigma_f (G, n) complex, source (G, n))."""
        G, n = self.G, self.n
        dsa = np.zeros((G, n), dtype=complex)
        dnf = np.zeros((G, n), dtype=complex)
        src = np.zeros((G, n), dtype=complex)
        sysk = state_system(self.state)
        for t in mode.terms:
            wg = np.zeros(G)
            if isinstance(t.groups, int):
                wg[t.groups] = 1.0
            else:
                wg[:] = np.asarray(t.groups, dtype=float)
            shape = np.asarray(t.shape.cell_values(sysk, omega))
            amp = t.coefficient*wg[:, None]*shape[None, :]
            if t.kind == 'source':
                src = src+amp
            elif t.kind == 'absorption':
                dsa = dsa+amp*(self.sa if t.unit == ns.RELATIVE else 1.0)
            else:
                dnf = dnf+amp*(self.nc if t.unit == ns.RELATIVE else 1.0)
        return dsa, dnf, src

    def rhs(self, mode, omega):
        T0, Gp, inlet = fx.thermal_matrix_rate(self.s, self.th, self.part, omega)
        if isinstance(mode, fb.InletTemperatureMode):
            return np.zeros(self.N, dtype=complex), np.asarray(inlet, dtype=complex)
        dsa, dnf, src = self.mode_changes(mode, omega)
        b = -(self.dA_x0(dsa.real, dnf.real)+1j*self.dA_x0(dsa.imag, dnf.imag))
        b[:self.G*self.n] += src.ravel()
        dm = np.bincount(self.node, weights=(dnf*self.phi0*self.dx[None, :]).sum(axis=0).real,
                         minlength=self.nT) + 1j*np.bincount(
            self.node, weights=(dnf*self.phi0*self.dx[None, :]).sum(axis=0).imag,
            minlength=self.nT)
        return b, Gp@(dm/self.Pi0)

    def direct_power(self, mode, omega) -> np.ndarray:
        if isinstance(mode, fb.InletTemperatureMode):
            return np.zeros(self.nT, dtype=complex)
        _, dnf, _ = self.mode_changes(mode, omega)
        per_cell = (dnf*self.phi0*self.dx[None, :]).sum(axis=0)/self.Pi0
        return (np.bincount(self.node, weights=per_cell.real, minlength=self.nT)
                + 1j*np.bincount(self.node, weights=per_cell.imag, minlength=self.nT))

    def thermal(self, omega):
        T0, Gp, inlet = fx.thermal_matrix_rate(self.s, self.th, self.part, omega)
        E = np.hstack([np.diag(self.e[0]), np.diag(self.e[1])])
        return T0-Gp@E, -Gp@self.P

    def A(self, omega):
        return block_on(self.s, self.sa, self.nc, omega)


@functools.lru_cache(maxsize=None)
def own_of(cfg):
    st = state_of(*cfg)
    return OwnBlock(st, own_derivatives(st.system, cfg[1], cfg[7] if len(cfg) > 7 else 1.0))


def rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    den = float(np.abs(b).max())
    return float(np.abs(a-b).max())/den if den > 0 else float(np.abs(a).max())


def entrywise(a, b) -> float:
    """max |a - b|/max(|a|, |b|) over entries (0 where both are 0)."""
    a, b = np.asarray(a), np.asarray(b)
    den = np.maximum(np.abs(a), np.abs(b))
    q = np.divide(np.abs(a-b), den, out=np.zeros(den.shape), where=den > 0)
    return float(q.max())


# --- structural configurations (16 cells) -------------------------------------------
# cfg = (syskey, chan, P0, nodes, r_T, control, k_from_P[, scale])
S16 = ('AP-M', 16)
STRUCT = {
    'APM-1': (S16, 'M', ex.P0_W, 1, 0.0, 'k', None),
    'APM-cells': (S16, 'M', ex.P0_W, 'cells', 0.0, 'k', None),
    'APM-cells-rT0.5': (S16, 'M', ex.P0_W, 'cells', 0.5, 'k', None),
    'APM-eq4': (S16, 'M', ex.P0_W, 4, 0.0, 'k', None),
    'APD-1-rT0.5': (S16, 'D', ex.P0_W, 1, 0.5, 'k', None),
    'APD-cells': (S16, 'D', ex.P0_W, 'cells', 0.0, 'k', None),
    'APM-open-cells': (('AP-M-open', 16), 'M', ex.P0_W, 'cells', 0.0, 'k', None),
    'APM-graded-cells': (('AP-M-graded', 16), 'M', ex.P0_W, 'cells', 0.0, 'k', None),
    'APM-power-cells': (S16, 'M', ex.P0_W, 'cells', 0.0, 'power', 5.0e+6),
    'APD-power-1': (S16, 'D', ex.P0_W, 1, 0.5, 'power', 5.0e+6),
    'tN2-cells': (('tN2', 16), 'M', ex.P0_W, 'cells', 0.0, 'k', None),
}
STRUCT_OMEGA = (1e-2, 1.0)


@pytest.mark.parametrize('name', list(STRUCT))
def test_block_matches_own_assembly(name, record_property):
    """augmented_block about the state equals the block assembled here from
    A bit for bit (the specified coupled_block_arrays call on the state's
    per-cell cross sections), B_T, the right sides of the modes (fission,
    absorption, absolute, advected, source, inlet) to 1e-12 of their
    largest entry (B_T and b_m are differences of two blocks here), the
    thermal rows, the coupling rows and the power map entrywise to 1e-12."""
    cfg = STRUCT[name]
    own = own_of(cfg)
    st = own.state
    if cfg[5] == 'power':
        # the solved power differs from the model's: the thermal rows must use it
        assert abs(st.power_W/ex.P0_W-1.0) > 0.2
    modes = modes_of(st.system)
    worst = {}
    for w in STRUCT_OMEGA:
        ab = at_power.augmented_block(st, w, modes)
        N, nT = ab['n_state'], ab['n_nodes']
        assert N == own.N and nT == own.nT
        assert ab['matrix'].shape == (N+2*nT, N+2*nT)
        A_own = own.A(w)
        assert np.array_equal(ab['A'].toarray(), A_own.toarray())
        Z = ab['matrix'].toarray()
        assert np.array_equal(Z[:N, :N], A_own.toarray())
        T_own, cpl_own = own.thermal(w)
        checks = dict(
            B_T=rel(ab['B_T'].toarray(), own.B_T),
            B_T_in_Z=rel(Z[:N, N:], own.B_T),
            power_map=entrywise(ab['power_map'].toarray(), own.P),
            coupling=entrywise(ab['coupling'].toarray(), cpl_own),
            coupling_in_Z=entrywise(Z[N:, :N], cpl_own),
            T=entrywise(ab['T'].toarray(), T_own),
            T_in_Z=entrywise(Z[N:, N:], T_own))
        for jm, m in enumerate(modes):
            b, bT = own.rhs(m, w)
            checks[f'b_{m.name}'] = rel(ab['rhs'][jm, :N], b) if np.any(b) else float(
                np.abs(ab['rhs'][jm, :N]).max())
            checks[f'bT_{m.name}'] = (entrywise(ab['rhs'][jm, N:], bT) if np.any(bT) else
                                      float(np.abs(ab['rhs'][jm, N:]).max()))
        assert ab['mode_names'] == [m.name for m in modes]
        for k, v in checks.items():
            worst[k] = max(worst.get(k, 0.0), v)
    record_property('worst', worst)
    bad = {k: v for k, v in worst.items() if not v <= 1e-12}
    assert not bad, bad


@pytest.mark.parametrize('name', ['APM-cells', 'APD-cells', 'tN2-cells'])
def test_state_is_the_null_vector_of_its_own_block(name, record_property):
    """The open-loop block is that of the critical per-cell system: at
    omega = 0 the state (phi0, C0) is its null vector to the eigensolver's
    accuracy (componentwise residual <= 1e-12 of |A||x0|; 2e-15 measured), while
    the uniform critical medium's block leaves a residual >= 1e-5 (8 MW;
    1.8e-4 to 1.5e-3 measured)."""
    own = own_of(STRUCT[name])
    st = own.state
    ab = at_power.augmented_block(st, 1e-30)      # omega -> 0 (the block refuses 0)
    A = ab['A']
    x0 = np.concatenate([np.asarray(st.phi0).ravel(), np.asarray(st.C0).ravel()])
    res = np.abs(A@x0)
    den = abs(A)@np.abs(x0)
    q = float((res/den).max())
    sysk = td.from_noise_system(st.system, base='fv_critical').noise_system
    Au = fx.open_matrix(sysk, 0.0)
    qu = float((np.abs(Au@x0)/(abs(Au)@np.abs(x0))).max())
    record_property('null_residual', q)
    record_property('uniform_block_residual', qu)
    assert q <= 1e-12
    assert qu >= 1e-5


# --- route A, route 'loop' and the open loop against 50-digit solves (AK-5 +) -------

def _rt_cfgs():
    out = {}
    for chan in ('M', 'D'):
        for nodes in (1, 'cells'):
            for r in (0.0, 0.5):
                out[f'AP{chan}-{nodes}-rT{r}'] = (S16, chan, ex.P0_W, nodes, r, 'k', None)
    for k in ('APM-eq4', 'APM-open-cells', 'APM-graded-cells', 'APM-power-cells',
              'APD-power-1', 'tN2-cells'):
        out[k] = STRUCT[k]
    return out


RT_CFGS = _rt_cfgs()


@functools.lru_cache(maxsize=None)
def rt_case(name):
    cfg = RT_CFGS[name]
    st = state_of(*cfg)
    own = OwnBlock(st, own_derivatives(st.system, cfg[1]))
    modes = modes_of(st.system)
    dets = fx.fixture_detectors(st.system)
    sysk = state_system(st)
    rows = [fx.detector_row(sysk, d) for d in dets]
    kA = at_power.kernel(st, modes, dets, RT_OMEGA, return_states=True)
    kL = at_power.kernel(st, modes, dets, RT_OMEGA, route='loop', return_states=True)
    N, Gn, nT = own.N, own.G*own.n, own.nT
    per = []
    for w in RT_OMEGA:
        ab = at_power.augmented_block(st, w, modes)
        Z = ab['matrix']
        zC, sols, be = fx.mp_solve(Z, ab['rhs'])
        A = ab['A']
        xo, osols, obe = fx.mp_solve(A, ab['rhs'][:, :N])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn])) for m in range(len(modes))]
                           for row in rows])
            KOC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                 osols[m][:Gn])) for m in range(len(modes))]
                            for row in rows])
        # route 'loop' algebra pieces (double), for its first-order bound
        lu = splu(sp.csc_matrix(A))
        X_m = np.array([lu.solve(ab['rhs'][m, :N]) for m in range(len(modes))])
        X_T = lu.solve(ab['B_T'].toarray())
        S = ab['T'].toarray()+(-ab['coupling'])@X_T
        per.append(dict(zC=zC, xo=xo, KC=KC, KOC=KOC, be=max(be, obe),
                        kap_Z=fx.kappa_1(Z), kap_A=fx.kappa_1(A), kap_S=fx.kappa_1_dense(S),
                        X_m=X_m, X_T=X_T,
                        dm=[own.direct_power(m, w) for m in modes]))
    return dict(st=st, own=own, modes=modes, dets=dets, rows=rows, kA=kA, kL=kL, per=per,
                N=N, Gn=Gn, nT=nT)


@pytest.mark.parametrize('name', list(RT_CFGS))
def test_route_a_against_50_digits(name, record_property):
    """Route A (one splu, one refinement step): the state dx and the
    temperatures theta each within 10 kappa_1(Z) eps of their own largest
    50-digit entry; K per detector within 10 kappa_1(Z) eps |w|^T|dx_C|
    (the kernel form of tests/test_feedback_routes.py; rows written here with the state's phi0 for 'own'
    detectors); y0 the state's; the componentwise backward error of every
    solve <= 1e-10 (AK-5)."""
    c = rt_case(name)
    N, worst = c['N'], {}
    sysk = state_system(c['st'])
    y0_own = [float(fx.detector_row(sysk, dataclasses.replace(d, normalization='absolute'))
                    @ np.asarray(c['st'].phi0).ravel()) for d in c['dets']]
    assert rel(c['kA']['y0'], np.array(y0_own)) <= 1e-13
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        bound = C*p['kap_Z']*EPS
        for m, mode in enumerate(c['modes']):
            zC = p['zC'][m]
            z = c['kA']['states'][k, m]
            for part, sl in (('dx', slice(0, N)), ('theta', slice(N, None))):
                ref = zC[sl]
                if not np.any(ref):
                    assert np.all(z[sl] == 0)
                    continue
                r = float(np.abs(z[sl]-ref).max())/(bound*float(np.abs(ref).max()))
                worst[part] = max(worst.get(part, 0.0), r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(zC[:row.size]))
                if lim == 0:
                    assert c['kA']['K'][k, j, m] == 0
                    continue
                err = abs(c['kA']['K'][k, j, m]-p['KC'][j, m])
                worst['K'] = max(worst.get('K', 0.0), err/lim)
        assert np.all(c['kA']['backward_error'][k] <= BE_MAX), c['kA']['backward_error'][k]
        worst['backward_error_over_1e-10'] = max(
            worst.get('backward_error_over_1e-10', 0.0),
            float(c['kA']['backward_error'][k].max())/BE_MAX)
    record_property('worst_over_bound', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


@pytest.mark.parametrize('name', list(RT_CFGS))
def test_outputs_from_the_50_digit_state(name, record_property):
    """dT_salt, dT_graphite, dT_outlet (the last salt node) and power (dP/P0
    of the whole core: sum_j [P dx + e theta + dm]_j, the power rule of feedback on the
    state) against the 50-digit state, each within 10 kappa_1(Z) eps of the
    sum of the magnitudes of its terms."""
    c = rt_case(name)
    own, N, nT = c['own'], c['N'], c['nT']
    worst = 0.0
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        bound = C*p['kap_Z']*EPS
        for m in range(len(c['modes'])):
            zC = p['zC'][m]
            dx, th = zC[:N], zC[N:]
            dm = p['dm'][m]
            terms = np.concatenate([own.P.sum(axis=0)*dx, own.e[0]*th[:nT], own.e[1]*th[nT:],
                                    dm])
            ref = complex(terms.sum())
            lim = bound*float(np.abs(terms).sum())+4*EPS*abs(ref)
            err = abs(c['kA']['power'][k, m]-ref)
            worst = max(worst, err/lim)
            scale = float(np.abs(th).max())
            if scale == 0:
                assert np.all(c['kA']['dT_salt'][k, m] == 0)
                continue
            for got, want in ((c['kA']['dT_salt'][k, m], th[:nT]),
                              (c['kA']['dT_graphite'][k, m], th[nT:]),
                              (c['kA']['dT_outlet'][k, m], th[nT-1])):
                e = float(np.abs(np.asarray(got)-np.asarray(want)).max())/(bound*scale)
                worst = max(worst, e)
    record_property('worst_over_bound', worst)
    assert worst <= 1.0


@pytest.mark.parametrize('name', list(RT_CFGS))
def test_route_loop_under_route_b_bound(name, record_property):
    """The module's route 'loop' against the 50-digit state under the route-B
    bound of tests/test_feedback_routes.py, 10 eps [kappa_1(A) (|X_m| + ||X_T||theta_C||) +
    kappa_1(S) ||X_T||theta_C||], X_m, X_T, S of the state's own block
    (AK-5); the loop route reports itself."""
    c = rt_case(name)
    N, worst = c['N'], 0.0
    assert c['kL']['record']['route'] == 'loop'
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        for m in range(len(c['modes'])):
            th = p['zC'][m, N:]
            xt = float((np.abs(p['X_T'])@np.abs(th)).max())
            lim = C*EPS*(p['kap_A']*(float(np.abs(p['X_m'][m]).max())+xt)+p['kap_S']*xt)
            err = float(np.abs(c['kL']['states'][k, m, :N]-p['zC'][m, :N]).max())
            if lim == 0:
                assert err == 0
                continue
            worst = max(worst, err/lim)
    record_property('worst_over_bound', worst)
    assert worst <= 1.0


@pytest.mark.parametrize('name', list(RT_CFGS))
def test_open_loop_on_the_state_block(name, record_property):
    """K_open and delta_phi_open: the open-loop solve on the state's own
    block A, against its 50-digit solve, within 10 kappa_1(A) eps (state
    relative to its largest entry; K in the kernel form); 0 exactly for the
    inlet mode."""
    c = rt_case(name)
    N, Gn, worst = c['N'], c['Gn'], 0.0
    st = c['st']
    G, n = st.system.G, st.system.n
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        bound = C*p['kap_A']*EPS
        for m, mode in enumerate(c['modes']):
            got = c['kA']['delta_phi_open'][k, m]
            assert got.shape == (G, n)
            if isinstance(mode, fb.InletTemperatureMode):
                assert np.all(got == 0) and np.all(c['kA']['K_open'][k, :, m] == 0)
                continue
            ref = p['xo'][m, :Gn].reshape(G, n)
            worst = max(worst, float(np.abs(got-ref).max())/(bound*float(np.abs(ref).max())))
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(p['xo'][m, :Gn]))
                worst = max(worst, abs(c['kA']['K_open'][k, j, m]-p['KOC'][j, m])/lim)
    record_property('worst_over_bound', worst)
    assert worst <= 1.0


def test_route_c_certificate():
    """The 50-digit solves are certified: componentwise backward error <=
    1e-40 at 50 digits (checked in mp_solve; recorded here for one 2-G
    configuration)."""
    c = rt_case('tN2-cells')
    assert max(p['be'] for p in c['per']) <= 1e-40


# --- AK-1: the zero-power state --------------------------------------------------------

def _ak1_case(key, nodes):
    if key == 'C2':
        system = fx.case('C2')[0]
        th = fx.thermal_params(system)
        model = fb.FeedbackModel(
            fb.ThermalModel(0.0, th['Mf'], th['Mg'], th['hA'], th['gamma'], 0.0, nodes=nodes),
            fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G))
    else:
        system = ex.ap_m(key)
        model = make_model(('AP-M', key), 'M', P0=0.0, nodes=nodes)
    return system, model


@functools.lru_cache(maxsize=None)
def ak1(key, nodes):
    system, model = _ak1_case(key, nodes)
    st = at_power.solve(system, model)
    assert st.iterations == 0 and st.power_W == 0.0
    ref_sys = td.from_noise_system(system, base='fv_critical').noise_system
    modes = fx.fixture_modes(system)
    dets = fx.fixture_detectors(system)
    k = at_power.kernel(st, modes, dets, AK1_OMEGA, return_states=True)
    kn = ns.kernel(ref_sys, modes, dets, AK1_OMEGA)
    return dict(system=system, st=st, ref_sys=ref_sys, modes=modes, dets=dets, k=k, kn=kn)


AK1_EXACT = [(256, 1), (256, 'cells'), ('C2', 1), ('C2', 'cells'), (64, 1), (64, 'cells')]


@pytest.mark.parametrize('key, nodes', AK1_EXACT, ids=[f'{a}-{b}' for a, b in AK1_EXACT])
def test_ak1_zero_power_exact_items(key, nodes):
    """AK-1 exact items: every temperature exactly 0.0 for every fixture
    mode, K_open equal to noise_sim.kernel's K bit for bit, and with one
    thermal node on AP-M the unrefined solve of the augmented block equal
    to noise_sim's state bit for bit (theta exactly 0)."""
    c = ak1(key, nodes)
    k, kn = c['k'], c['kn']
    assert np.all(k['dT_salt'] == 0.0) and np.all(k['dT_graphite'] == 0.0)
    assert np.all(k['dT_outlet'] == 0.0)
    assert np.array_equal(k['K_open'], kn['K'])
    assert np.array_equal(k['y0'], kn['y0'])
    if nodes == 1 and key != 'C2':
        N = c['system'].n*(c['system'].G+c['system'].C)
        for w in AK1_OMEGA:
            ab = at_power.augmented_block(c['st'], w, c['modes'])
            lu = splu(ab['matrix'])
            r = ns.mode_responses(c['ref_sys'], c['modes'], w)
            for m in range(len(c['modes'])):
                z0 = lu.solve(ab['rhs'][m])
                x_ns = np.concatenate([r['delta_phi'][m].ravel(), r['delta_c'][m].ravel()])
                assert np.array_equal(z0[:N], x_ns), (w, c['modes'][m].name)
                assert np.all(z0[N:] == 0.0)


def _ak1_judged(key, nodes, record_property):
    """AK-1 judged items: route A's state and K, and noise_sim's, against a
    50-digit solve of the same discrete system (the augmented block; at
    zero power its theta part is 0 and its dx part the open block's
    solution), each within 10 kappa_1 eps of its own matrix; for every
    configuration but AP-M with one node, the unrefined augmented solve
    within 10 kappa_1(Z) eps of noise_sim's state."""
    c = ak1(key, nodes)
    s = c['system']
    N, Gn = s.n*(s.G+s.C), s.n*s.G
    sysk = state_system(c['st'])
    rows = [fx.detector_row(sysk, d) for d in c['dets']]
    worst = dict(atpower=0.0, noise_sim=0.0, atpower_K=0.0, noise_sim_K=0.0, unrefined=0.0)
    for kk, w in enumerate(AK1_OMEGA):
        ab = at_power.augmented_block(c['st'], w, c['modes'])
        Z = ab['matrix']
        zC, sols, be = fx.mp_solve(Z, ab['rhs'])
        assert np.all(zC[:, N:] == 0)
        A_ns = fx.open_matrix(c['ref_sys'], w)
        kZ, kA = fx.kappa_1(Z), fx.kappa_1(A_ns)
        r = ns.mode_responses(c['ref_sys'], c['modes'], w)
        lu = splu(Z)
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn])) for m in range(len(c['modes']))]
                           for row in rows])
        for m in range(len(c['modes'])):
            ref = zC[m, :N]
            sc = float(np.abs(ref).max())
            z = c['k']['states'][kk, m]
            x_ns = np.concatenate([r['delta_phi'][m].ravel(), r['delta_c'][m].ravel()])
            worst['atpower'] = max(worst['atpower'],
                                   float(np.abs(z[:N]-ref).max())/(C*kZ*EPS*sc))
            assert np.all(z[N:] == 0.0)
            worst['noise_sim'] = max(worst['noise_sim'],
                                     float(np.abs(x_ns-ref).max())/(C*kA*EPS*sc))
            if not (nodes == 1 and key != 'C2'):
                z0 = lu.solve(ab['rhs'][m])
                assert np.all(z0[N:] == 0.0)
                worst['unrefined'] = max(worst['unrefined'], float(np.abs(z0[:N]-x_ns).max())
                                         / (C*kZ*EPS*float(np.abs(x_ns).max())))
            for j, row in enumerate(rows):
                lim = float(np.abs(row)@np.abs(ref[:Gn]))
                worst['atpower_K'] = max(worst['atpower_K'], abs(c['k']['K'][kk, j, m]-KC[j, m])
                                         / (C*kZ*EPS*lim))
                worst['noise_sim_K'] = max(worst['noise_sim_K'],
                                           abs(c['kn']['K'][kk, j, m]-KC[j, m])/(C*kA*EPS*lim))
    record_property('worst_over_bound', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_ak1_zero_power_against_50_digits_small(nodes, record_property):
    """AK-1 judged items on AP-M 64 cells (default leg)."""
    _ak1_judged(64, nodes, record_property)


@pytest.mark.skipif(not FULL, reason='MSRNOISE_ATPOWER_FULL=1: AK-1 50-digit at 256 cells and C2')
@pytest.mark.parametrize('key, nodes', [(256, 1), (256, 'cells'), ('C2', 1), ('C2', 'cells')],
                         ids=['256-1', '256-cells', 'C2-1', 'C2-cells'])
def test_ak1_zero_power_against_50_digits_full(key, nodes, record_property):
    """AK-1 judged items on the specified configurations (opt-in)."""
    _ak1_judged(key, nodes, record_property)


# --- AK-2: open loop against the exact node-wise reference ----------------------------

@functools.lru_cache(maxsize=None)
def exact4():
    """The exact 4-node state (the state reference's own Picard) and its critical regions."""
    x = ex.exact_nodes(4)
    sig = float(np.asarray(ex.ap_m(64).medium['sigma_a']).ravel()[0])
    edges = x['edges']
    pre = ex.precursors()
    root = dict(ex.medium(), sigma_a=sig, nu_sigma_f=ex.NU_SIGMA_F)
    nu = ex.NU_SIGMA_F*(1.0+ex.ALPHA_S*np.asarray(x['T'])+ex.ALPHA_G*np.asarray(x['G']))
    regs0 = [dict(x0=float(edges[j]), x1=float(edges[j+1]), medium=dict(root, nu_sigma_f=float(v)))
             for j, v in enumerate(nu)]
    kw = dict(left='zero_flux', right='zero_flux')
    nu_root = float(flowing.critical_nu_sigma_f(root, pre, ex.L_CM, ex.LOOP_S,
                                                ex.RETURN_FRACTION, regions=regs0, **kw))
    s = nu_root/ex.NU_SIGMA_F
    regs = [dict(x0=float(edges[j]), x1=float(edges[j+1]),
                 medium=dict(root, nu_sigma_f=float(v*s))) for j, v in enumerate(nu)]
    return dict(x=x, root=dict(root, nu_sigma_f=nu_root), regs=regs, pre=pre, kw=kw)


@pytest.mark.parametrize('n, bound', [(128, 2e-2), (256, 1e-2)])
def test_ak2_open_loop_against_exact_reference(n, bound, record_property):
    """AK-2: delta_phi_open of a uniform absorption mode (1/cm) about the
    4-node AP-M state at 8 MW against harmonic_reference_cell_averages with
    one region per node on the exact node-wise state, largest difference
    over the largest reference magnitude <= 2e-2 (128 cells), <= 1e-2
    (256); a frequency the reference refuses as undetermined is reported."""
    e = exact4()
    st = state_of(('AP-M', n), 'M', ex.P0_W, 4, 0.0, 'k', None)
    mode = ns.absorption_mode('abs', unit='1/cm')
    k = at_power.kernel(st, [mode], [ns.Detector('u')], AK2_OMEGA, return_states=True)
    mesh = st.system.mesh
    stat = flowing.static_reference_cell_averages(e['root'], e['pre'], ex.L_CM, ex.LOOP_S,
                                                  ex.RETURN_FRACTION, mesh, regions=e['regs'],
                                                  **e['kw'])
    errs, refused = {}, {}
    for kk, w in enumerate(AK2_OMEGA):
        try:
            ref = flowing.harmonic_reference_cell_averages(
                e['root'], e['pre'], mesh, w, ex.LOOP_S, ex.RETURN_FRACTION, 1.0,
                regions=e['regs'], sigma_a=stat['sigma_a'], root_bracket=stat['root_bracket'],
                **e['kw'])
        except ValueError as exc:
            if 'undetermined' not in str(exc):
                raise
            refused[w] = str(exc)[:120]
            continue
        ref = np.asarray(ref[0] if isinstance(ref, list) else ref).reshape(1, -1)
        got = k['delta_phi_open'][kk, 0]
        errs[w] = float(np.abs(got-ref).max())/float(np.abs(ref).max())
    record_property('rel_err', errs)
    record_property('refused', refused)
    assert len(errs) >= 5, refused
    assert max(errs.values()) <= bound, errs


# --- AK-3: DC against the nonlinear steady solve at fixed k_hot ------------------------

AK3_STEP_K = 0.05
AK3_SA_STEP = 1e-6


def _power_solve(system, model, k_target, P0, offset=0.0):
    return at_power.solve(system, model, control='power', k_target=k_target,
                          power_bracket_W=(0.5*P0, 1.5*P0), inlet_offset_K=offset)


@pytest.mark.parametrize('r_T', [0.0, 0.5], ids=['a-rT0', 'b-rT0.5'])
def test_ak3_inlet_dc_against_central_differences(r_T, record_property):
    """AK-3 (a), (b): AP-M, 128 cells, nodes per cell, inlet mode at 1e-7
    rad/s: Re power and Re dT_outlet within 1e-6 relative of the central
    differences (+-0.05 K of inlet offset) of control='power' solves at the
    state's k_hot; |Im| <= 1e-4 |Re|."""
    key = ('AP-M', 128)
    st = state_of(key, 'M', ex.P0_W, 'cells', r_T, 'k', None)
    model = make_model(key, 'M', nodes='cells', r_T=r_T)
    k = at_power.kernel(st, [fb.inlet_temperature_mode('Tin')], [ns.Detector('u')], [1e-7])
    sp_ = _power_solve(st.system, model, st.k_hot, ex.P0_W, +AK3_STEP_K)
    sm_ = _power_solve(st.system, model, st.k_hot, ex.P0_W, -AK3_STEP_K)
    fd_P = (sp_.power_W-sm_.power_W)/(2*AK3_STEP_K*ex.P0_W)
    fd_T = (sp_.outlet_K-sm_.outlet_K)/(2*AK3_STEP_K)
    P, T = complex(k['power'][0, 0]), complex(k['dT_outlet'][0, 0])
    out = dict(fd_power=fd_P, power=P.real, fd_T=fd_T, T=T.real,
               rel_power=abs(P.real-fd_P)/abs(fd_P), rel_T=abs(T.real-fd_T)/abs(fd_T),
               im_power=abs(P.imag)/abs(P.real), im_T=abs(T.imag)/abs(T.real))
    record_property('ak3', out)
    assert out['rel_power'] <= 1e-6 and out['rel_T'] <= 1e-6, out
    assert out['im_power'] <= 1e-4 and out['im_T'] <= 1e-4, out


def test_ak3c_relative_absorption_dc_ap_d(record_property):
    """AK-3 (c): AP-D, 128 cells, nodes per cell, uniform relative
    absorption at 1e-7 rad/s: Re power within 1e-5 relative of the central
    difference of control='power' solves with the reference sigma_a scaled
    by 1 +- 1e-6 (dataclasses.replace; AP-D's channels rebuilt on the
    scaled system, so every per-cell sigma_a,i scales by the same factor)."""
    key = ('AP-M', 128)
    st = state_of(key, 'D', ex.P0_W, 'cells', 0.0, 'k', None)
    system = st.system
    k = at_power.kernel(st, [ns.absorption_mode('abs_rel')], [ns.Detector('u')], [1e-7])
    sa = np.asarray(system.medium['sigma_a'], dtype=float)
    P = {}
    for sgn in (+1, -1):
        s2 = dataclasses.replace(system, medium=dict(
            system.medium, sigma_a=(sa*(1.0+sgn*AK3_SA_STEP)).tolist()))
        m2 = make_model(key, 'D', nodes='cells', system=s2)
        st2 = _power_solve(s2, m2, st.k_hot, ex.P0_W)
        # the rebuilt channels: per-cell sigma_a = (1 +- step) x the state's at its own T
        P[sgn] = st2.power_W
    fd = (P[1]-P[-1])/(2*AK3_SA_STEP*ex.P0_W)
    got = complex(k['power'][0, 0])
    out = dict(fd=fd, power=got.real, rel=abs(got.real-fd)/abs(fd), im=abs(got.imag/got.real))
    record_property('ak3c', out)
    assert out['rel'] <= 1e-5, out


# --- AK-4: continuity to the plain kernel ------------------------------------------------------------

@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_ak4_continuity_to_feedback_kernel(nodes, record_property):
    """AK-4: AP-M with both coefficients times 1e-6, 256 cells, omega in
    {1e-2, 0.1, 1, 10}: K, power and dT_outlet within 1e-5 relative of
    feedback.kernel on the fv_critical system with the same model (largest
    difference over the largest reference magnitude, per frequency)."""
    key = ('AP-M', 256)
    st = state_of(key, 'M', ex.P0_W, nodes, 0.0, 'k', None, 1e-6)
    model = make_model(key, 'M', nodes=nodes, scale=1e-6)
    sysf = td.from_noise_system(st.system, base='fv_critical').noise_system
    modes = list(fx.fixture_modes(st.system))+[fb.inlet_temperature_mode('T_inlet')]
    dets = fx.fixture_detectors(st.system)
    k = at_power.kernel(st, modes, dets, AK4_OMEGA)
    kf = fb.kernel(sysf, model, modes, dets, AK4_OMEGA)
    worst = {}
    for kk in range(len(AK4_OMEGA)):
        for key_ in ('K', 'power', 'dT_outlet'):
            worst[key_] = max(worst.get(key_, 0.0), rel(k[key_][kk], kf[key_][kk]))
    record_property('worst', worst)
    assert all(v <= 1e-5 for v in worst.values()), worst


# --- AK-6: refusals --------------------------------------------------------------------

@pytest.fixture(scope='module')
def small():
    st = state_of(S16, 'M', ex.P0_W, 'cells', 0.0, 'k', None)
    return st, fx.fixture_modes(st.system), fx.fixture_detectors(st.system)


def test_ak6_refuses_a_non_state(small):
    st, modes, dets = small
    for bad in (st.system, st.record, None):
        with pytest.raises(ValueError, match='AtPowerState'):
            at_power.kernel(bad, modes, dets, [1.0])
        with pytest.raises(ValueError, match='AtPowerState'):
            at_power.augmented_block(bad, 1.0)


@pytest.mark.parametrize('omega', [0.0, -1.0, float('nan'), float('inf')])
def test_ak6_refuses_omega(small, omega):
    st, modes, dets = small
    with pytest.raises(ValueError):
        at_power.kernel(st, modes, dets, [omega])
    with pytest.raises(ValueError):
        at_power.augmented_block(st, omega)


def test_ak6_refuses_unknown_route(small):
    st, modes, dets = small
    for route in ('dense', 'Augmented', None):
        with pytest.raises(ValueError, match='route'):
            at_power.kernel(st, modes, dets, [1.0], route=route)


def test_ak6_refuses_duplicate_names(small):
    st, modes, dets = small
    with pytest.raises(ValueError, match='unique'):
        at_power.kernel(st, [modes[0], ns.fission_mode(modes[0].name)], dets, [1.0])
    with pytest.raises(ValueError, match='unique'):
        at_power.kernel(st, [modes[0], fb.inlet_temperature_mode(modes[0].name)], dets, [1.0])
    with pytest.raises(ValueError, match='unique'):
        at_power.kernel(st, modes, [dets[0], ns.Detector(dets[0].name, 'point', x_cm=10.0)],
                        [1.0])
    with pytest.raises(ValueError, match='unique'):
        at_power.augmented_block(st, 1.0, [modes[0], ns.absorption_mode(modes[0].name)])


@pytest.mark.parametrize('which', ['sigma_a', 'nu_crit'])
def test_ak6_refuses_relative_amplitude_on_a_zero_cell(small, which):
    """A relative amplitude on a group whose per-cell cross section is 0 in
    some cell (here cell 5 of a state with that one entry zeroed) raises,
    naming the per-cell value; the absolute (1/cm) unit is accepted."""
    st, _, dets = small
    X = np.array(getattr(st, which), dtype=float)
    X[0, 5] = 0.0
    bad = dataclasses.replace(st, **{which: X})
    rel_mode = (ns.absorption_mode('a') if which == 'sigma_a' else ns.fission_mode('f'))
    abs_mode = (ns.absorption_mode('a', unit='1/cm') if which == 'sigma_a'
                else ns.fission_mode('f', unit='1/cm'))
    with pytest.raises(ValueError, match='per-cell'):
        at_power.kernel(bad, [rel_mode], dets, [1.0])
    with pytest.raises(ValueError, match='per-cell'):
        at_power.augmented_block(bad, 1.0, [rel_mode])
    k = at_power.kernel(bad, [abs_mode], dets, [1.0])
    assert np.all(np.isfinite(k['K']))
    # a relative amplitude on the other group of a 1-G system does not exist;
    # a relative window that misses the zero cell still refuses (group-wise rule)
    with pytest.raises(ValueError, match='per-cell'):
        at_power.kernel(bad, [ns.absorption_mode('w', ns.window(100.0, 170.027))
                              if which == 'sigma_a' else
                              ns.fission_mode('w', ns.window(100.0, 170.027))], dets, [1.0])


@pytest.mark.parametrize('cfg', ['open', 'rT0', 'rT0.5', 'power'])
def test_ak6_inlet_mode_accepted_on_every_state(cfg):
    key = {'open': (('AP-M-open', 16), 'M', ex.P0_W, 'cells', 0.0, 'k', None),
           'rT0': STRUCT['APM-1'], 'rT0.5': STRUCT['APM-cells-rT0.5'],
           'power': STRUCT['APM-power-cells']}[cfg]
    st = state_of(*key)
    k = at_power.kernel(st, [fb.inlet_temperature_mode('Tin')], [ns.Detector('u')],
                        [1e-2, 1.0])
    assert np.all(np.isfinite(k['K'])) and np.all(k['K_open'] == 0)
    assert np.all(np.abs(k['dT_outlet']) > 0)
    assert k['record']['kind'] == 'msrnoise.at_power.kernel'


def test_kernel_record_and_shapes(small):
    st, modes, dets = small
    k = at_power.kernel(st, modes, dets, [1e-2, 1.0], return_states=True)
    F, D, M = 2, len(dets), len(modes)
    G, n, nT = st.system.G, st.system.n, st.n_nodes
    N = n*(G+st.system.C)
    assert k['K'].shape == (F, D, M) and k['K_open'].shape == (F, D, M)
    assert k['states'].shape == (F, M, N+2*nT)
    assert k['delta_phi_open'].shape == (F, M, G, n)
    assert k['dT_salt'].shape == (F, M, nT) and k['power'].shape == (F, M)
    assert k['record']['route'] == 'augmented'
    assert k['record']['state']['power_W'] == st.power_W
    assert k['record']['state']['k_hot'] == st.k_hot
    assert k['feedback']['thermal']['power_W'] == st.power_W
    assert np.array_equal(k['omega_rad_s'], np.array([1e-2, 1.0]))
    assert np.allclose(k['f_hz'], k['omega_rad_s']/(2*np.pi), rtol=1e-15, atol=0)
    k2 = at_power.kernel(st, modes, dets, [1e-2, 1.0])
    assert 'states' not in k2 and 'delta_phi_open' not in k2
    assert np.array_equal(k2['K'], k['K'])
