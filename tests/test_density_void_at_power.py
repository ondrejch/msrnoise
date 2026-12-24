"""msrnoise.at_power with salt expansion, void feedback and the pressure
mode (card TASK-20261211-02, phase DV4: AS-0 to AS-5, mutants MP1-MP4).

References are the test's own, written from the card (D1-D5 of DV1-DV3,
the DV4 Paths and AS-0..AS-5), never from at_power's internals:

* the D2 law per channel spec (production parts with the D10
  coefficients, SaltExpansion, VoidChannels as SaltExpansion(c_T/(1 -
  alpha0)), the pressure mode as SaltExpansion(c_P/(1 - alpha0)) per unit
  dP/P0), on the system's reference values (own_law);
* the open-loop block about a state, flowing.coupled_block_arrays on the
  state's per-cell sigma_a, nu_crit, D and (G, G, n) scatter (own_block);
* B_T as a central difference of that block in each node temperature
  (the cross sections, D and scatter of node j moved by +-h times the
  law, the nu_sigma_f part divided by k_hot, nothing else), times the
  state x0 = (phi0, C0) (bt_central_difference): this is the check that
  sees the leakage part taken at the reference D (MP2), which the DC
  check AS-3 does not;
* the pressure mode's forcing as minus the central difference of the
  same block under a uniform change of every cell per unit dP/P0, and its
  direct power through the D3 thermal rows (feedback_exact.
  thermal_matrix_rate);
* the D1-D3 fixed point with the D and scatter laws, iterated on the
  node power fractions from the isothermal flux to its roundoff floor,
  each pass surrogate.lambda_mode with per-cell D and scatter and refine=1
  (NRH 54) (own_fixed_point);
* AS-2's exact continuous k(T) of the medium with the D2 law applied
  directly (flowing.critical_nu_sigma_f, no stretch);
* RT-1's rules for at_power.kernel against 50-digit solves of the
  module's own double matrices (feedback_exact.mp_solve), C = 10.

AS-2 follows the owner's ruling of 2026-12-15 (post-results): tZ2 is
judged at 256 cells against 3.5e-5 (DE-3's tZ2 bound); AP-M and tZ keep
1e-5. The original 1e-5 reading of tZ2 (1.12e-5) is recorded, not judged.

The "stress" states replace the solved state's per-cell D (and scatter)
by D x (1 + 0.1 sin i) through dataclasses.replace(state, laws_cells=...):
along a uniform direction the series-resistance face derivative depends
on the D ratio of the face's two cells only at second order, so a leakage
part taken at the reference D (MP2 on one node, MI11 for the pressure
mode) is invisible on a physical state (ratios 1 + O(1e-5)) and plain on
this one. The block formulas checked there are identities in the arrays.

Mutants (each named in the docstrings of the tests that kill it): MP1
the D derivative divided by k_hot; MP2 the leakage part from the reference
D; MP3 the steady D law ignored; MP4 the scatter law ignored in the state;
MI1 refine dropped in the Picard passes; MI4 the open block at the
reference D; MI5 the open block at the reference scatter; MI8 the
pressure nu_sigma_f part not divided by k_hot; MI9 the pressure direct
power dropped; MI10 the pressure mode on the reference phi0; MI11 the
pressure leakage at the reference D; MI12 the removal sign or rows; MI14
the new path taken at zero D and scatter laws; MI15 the zero-power
short-circuit refined.
"""
from __future__ import annotations

import dataclasses
import functools

import mpmath
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import at_power_exact as ex
import density_void_exact as dx
import feedback_exact as fx
from msrnoise import at_power, density_void as dv, feedback as fb, flowing, noise_sim as ns
from msrnoise import surrogate

EPS = fx.EPS
C = fx.C_KAPPA
BV = dx.BETA_V                                  # 2.0e-4 /K
ALPHA0, T_GAS = 6.0e-3, 922.0
RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)               # tests/test_feedback_routes.py:57
BE_MAX = 1e-10

BT_STEP_K = 0.1            # central-difference step of B_T (K)
BT_RTOL = 1e-7             # B_T against the central difference, per column
P_STEP = 1e-2              # central-difference step of the pressure forcing (dP/P0)
P_RTOL = 1e-7              # pressure forcing against its central difference
AS2_BOUND = {'AP-M': 1e-5, 'tZ': 1e-5, 'tZ2': 3.5e-5}    # owner ruling 2026-12-15


def law():
    return dv.ideal_gas_void_law(ALPHA0, T_GAS, BV)


# --- channel specs: one spec, two readings (library object, own derivatives) ---------

SHARES = {'one': dx.S_ONE, 'mix': dx.S_MIX, 'xs': dx.S_XS_ONLY, 'leak': dx.S_LEAK,
          'removal': dx.S_REMOVAL}
# parts: ('Ps',) production with salt_effect spectral (D10 alphas of AP-M),
# ('E', beta_V, shares), ('V', shares) VoidChannels(law(), shares)
CHANS = {
    'PsE': (('Ps',), ('E', BV, 'one')),
    'PsEmix': (('Ps',), ('E', BV, 'mix')),
    'PsEV': (('Ps',), ('E', BV, 'one'), ('V', 'mix')),
    'E': (('E', BV, 'one'),),
    'Emix': (('E', BV, 'mix'),),
    'Exs': (('E', BV, 'xs'),),
    'PsErem': (('Ps',), ('E', BV, 'removal')),      # a scatter law without a D law
    'P0': (('P0',),),
}


def make_channels(spec):
    parts = []
    for p in CHANS[spec]:
        if p[0] == 'Ps':
            parts.append(fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G,
                                               salt_effect='salt_temperature.spectral'))
        elif p[0] == 'P0':
            parts.append(fb.ProductionChannels(0.0, 0.0))
        elif p[0] == 'E':
            parts.append(dv.SaltExpansion(p[1], dict(SHARES[p[2]])))
        else:
            parts.append(dv.VoidChannels(law(), dict(SHARES[p[1]])))
    return parts[0] if len(parts) == 1 else dv.ChannelSet(tuple(parts))


def _expansion_law(system, beta, shares) -> dict:
    """The D2 law per unit temperature on the system's reference values."""
    p = dx.medium_arrays(system)
    G = system.G
    sv = {k: dx.share_vector(shares, k, G) for k in ('sigma_a', 'nu_sigma_f', 'D', 'scatter')}
    dS = np.zeros((G, G))
    for g in range(G):
        for h in range(G):
            if g != h:
                dS[g, h] = -beta*sv['scatter'][h]*p['scatter'][g, h]
    return dict(dsa=-beta*sv['sigma_a']*p['sigma_a'], dnf=-beta*sv['nu_sigma_f']*p['nu_sigma_f'],
                dD=beta*sv['D']*p['D'], dS=dS)


def own_law(system, spec) -> dict:
    """dsa, dnf, dD (2, G) and dS (2, G, G), row 0 salt, row 1 graphite."""
    p = dx.medium_arrays(system)
    G = system.G
    out = dict(dsa=np.zeros((2, G)), dnf=np.zeros((2, G)), dD=np.zeros((2, G)),
               dS=np.zeros((2, G, G)))
    for part in CHANS[spec]:
        if part[0] == 'Ps':
            out['dnf'][0] += ex.ALPHA_S*p['nu_sigma_f']
            out['dnf'][1] += ex.ALPHA_G*p['nu_sigma_f']
            continue
        if part[0] == 'P0':
            continue
        if part[0] == 'E':
            d = _expansion_law(system, part[1], SHARES[part[2]])
        else:
            lw = law()
            d = _expansion_law(system, lw.c_T/(1.0-lw.alpha0), SHARES[part[1]])
        out['dsa'][0] += d['dsa']
        out['dnf'][0] += d['dnf']
        out['dD'][0] += d['dD']
        out['dS'][0] += d['dS']
    return out


def pressure_law(system, shares) -> dict:
    """Per unit dP/P0: SaltExpansion(c_P/(1 - alpha0), shares)'s law (D5)."""
    lw = law()
    return _expansion_law(system, lw.c_P/(1.0-lw.alpha0), shares)


# --- systems, models, states --------------------------------------------------------

@functools.lru_cache(maxsize=None)
def system_of(key):
    kind, n = key
    if kind == 'AP-M':
        return ex.ap_m(n)
    if kind == 'tZ':
        return fx.flowing_fixture('tZ', n)
    if kind == 'tZ2':
        return dx.tZ2(n)
    raise KeyError(key)


def salt_capacity(key) -> float:
    if key[0] == 'AP-M':
        return ex.MF
    s = system_of(key)
    return fx.WC*float(s.mesh.length)/float(s.u)


def nodes_arg(key, nodes):
    if isinstance(nodes, int) and nodes > 1:
        L = float(system_of(key).mesh.length)
        return tuple(float(v) for v in np.linspace(0.0, L, nodes+1))
    return nodes


def thermal(key, P0, nodes, r_T=0.0):
    return fb.ThermalModel(power_W=float(P0), salt_heat_capacity_J_per_K=salt_capacity(key),
                           graphite_heat_capacity_J_per_K=ex.MG, conductance_W_per_K=ex.HA,
                           salt_power_fraction=ex.GAMMA, loop_return_fraction_T=float(r_T),
                           nodes=nodes_arg(key, nodes))


def model_of(key, spec, P0=ex.P0_W, nodes=1, r_T=0.0):
    return fb.FeedbackModel(thermal(key, P0, nodes, r_T), make_channels(spec))


@functools.lru_cache(maxsize=None)
def state_of(key, spec, P0=ex.P0_W, nodes=1, r_T=0.0, offset=0.0):
    return at_power.solve(system_of(key), model_of(key, spec, P0, nodes, r_T),
                          inlet_offset_K=offset)


def stress_state(state):
    """The state with its per-cell D times (1 + 0.1 sin i) and its
    off-diagonal scatter times (1 + 0.1 cos i): not self-consistent, used
    for the block identities only."""
    n = state.system.n
    i = np.arange(n, dtype=float)
    D = np.asarray(state.D, dtype=float)*(1.0+0.1*np.sin(i))[None, :]
    S = np.asarray(state.scatter, dtype=float)*(1.0+0.1*np.cos(i))[None, None, :]
    return dataclasses.replace(state, laws_cells=(D, S))


def state_arrays(state) -> dict:
    """The state's per-cell arrays (D and scatter the reference values in
    every cell when the state holds none)."""
    s = state.system
    G, n = s.G, s.n
    p = dx.medium_arrays(s)
    D = (np.repeat(p['D'][:, None], n, axis=1) if state.D is None
         else np.asarray(state.D, dtype=float))
    S = (np.repeat(p['scatter'][:, :, None], n, axis=2) if state.scatter is None
         else np.asarray(state.scatter, dtype=float))
    return dict(sa=np.asarray(state.sigma_a, dtype=float),
                nc=np.asarray(state.nu_crit, dtype=float), D=D, S=S)


def own_block(system, arr: dict, omega: float) -> sp.csc_matrix:
    """flowing.coupled_block_arrays on per-cell sigma_a, nu (the block's
    nu_sigma_f), D and (G, G, n) scatter; v and chi_prompt per cell."""
    p = flowing._group_arrays(system.medium)
    n = system.n

    def rep(k):
        return np.repeat(np.asarray(p[k], dtype=float).reshape(-1, 1), n, axis=1)
    return sp.csc_matrix(flowing.coupled_block_arrays(
        system.mesh, arr['D'], rep('v'), arr['sa'], arr['nc'], p['u'], system.precursors,
        omega, system.loop_time_s, system.return_fraction, arr['S'], system.faces[0],
        system.faces[1], None, None, groups=system.G, chi_prompt=rep('chi_prompt')),
        dtype=complex)


def x0_of(state) -> np.ndarray:
    return np.concatenate([np.asarray(state.phi0, dtype=float).ravel(),
                           np.asarray(state.C0, dtype=float).ravel()])


def _moved(arr, mask, h, dsa, dnf_block, dD, dS):
    m = mask.astype(float)
    return dict(sa=arr['sa']+h*dsa[:, None]*m[None, :],
                nc=arr['nc']+h*dnf_block[:, None]*m[None, :],
                D=arr['D']+h*dD[:, None]*m[None, :],
                S=arr['S']+h*dS[:, :, None]*m[None, None, :])


def bt_central_difference(state, lw: dict, h: float = BT_STEP_K,
                          omega: float = 1.0) -> np.ndarray:
    """(N, 2 n_T): [A(theta_c,j + h) - A(theta_c,j - h)] x0/(2 h), the
    nu_sigma_f part divided by k_hot, D and scatter not."""
    s = state.system
    arr = state_arrays(state)
    node = np.asarray(state.partition['node_of_cell'])
    nT = int(state.n_nodes)
    x0 = x0_of(state)
    k = float(state.k_hot)
    out = np.zeros((x0.size, 2*nT), dtype=complex)
    for c in range(2):
        parts = (lw['dsa'][c], lw['dnf'][c]/k, lw['dD'][c], lw['dS'][c])
        if not any(np.any(q != 0) for q in parts):
            continue
        for j in range(nT):
            mask = node == j
            Ap = own_block(s, _moved(arr, mask, +h, *parts), omega)
            Am = own_block(s, _moved(arr, mask, -h, *parts), omega)
            out[:, c*nT+j] = ((Ap-Am)@x0)/(2.0*h)
    return out


def pressure_central_difference(state, plaw: dict, h: float = P_STEP,
                                omega: float = 1.0) -> np.ndarray:
    """(N,): the forcing -[A(+h) - A(-h)] x0/(2 h) of the pressure law in
    every cell (the nu_sigma_f part divided by k_hot)."""
    s = state.system
    arr = state_arrays(state)
    mask = np.ones(s.n, dtype=bool)
    parts = (plaw['dsa'], plaw['dnf']/float(state.k_hot), plaw['dD'], plaw['dS'])
    Ap = own_block(s, _moved(arr, mask, +h, *parts), omega)
    Am = own_block(s, _moved(arr, mask, -h, *parts), omega)
    return -((Ap-Am)@x0_of(state))/(2.0*h)


def column_errors(got, ref) -> float:
    """Worst over columns of max|got - ref|/max|ref| (a zero reference
    column must be exactly zero)."""
    got, ref = np.asarray(got), np.asarray(ref)
    worst = 0.0
    for c in range(ref.shape[1]):
        den = float(np.abs(ref[:, c]).max())
        if den == 0.0:
            assert np.all(got[:, c] == 0), c
            continue
        worst = max(worst, float(np.abs(got[:, c]-ref[:, c]).max())/den)
    return worst


def th_dict(state) -> dict:
    th = state.feedback.thermal
    s = state.system
    L, u = float(s.mesh.length), float(s.u)
    return dict(P0=float(state.power_W), Mf=th.salt_heat_capacity_J_per_K,
                Mg=th.graphite_heat_capacity_J_per_K, hA=th.conductance_W_per_K,
                gamma=th.salt_power_fraction, r_T=th.loop_return_fraction_T, Ks=None,
                Wc=th.salt_heat_capacity_J_per_K*u/L)


def own_direct_power(state, dnf_block) -> np.ndarray:
    """(n_T,) (1/Pi0) sum_{i in N_j} sum_g dnf_g phi0_g,i dx_i, dnf the
    change of the block's nu_sigma_f (uniform in every cell)."""
    s = state.system
    d = np.asarray(s.mesh.cell_widths, dtype=float)
    phi0 = np.asarray(state.phi0, dtype=float)
    Pi0 = float((np.asarray(state.nu_crit)*phi0*d[None, :]).sum())
    node = np.asarray(state.partition['node_of_cell'])
    per = (np.asarray(dnf_block)[:, None]*phi0).sum(axis=0)*d/Pi0
    return np.bincount(node, weights=per, minlength=int(state.n_nodes))


# =====================================================================================
# AS-0 / MI14: no D or scatter law, the paths of before DV4
# =====================================================================================

ZERO_LAW_KEYS = [(('AP-M', 32), 'cells'), (('tZ2', 16), 'cells'), (('tZ2', 16), 1)]


@pytest.mark.parametrize('key,nodes', ZERO_LAW_KEYS, ids=['APM32-cells', 'tZ2-16-cells',
                                                          'tZ2-16-1'])
def test_as0_expansion_without_d_or_scatter_law_is_density_channels(key, nodes):
    """AS-0 (the at_power modules run unmodified beside this module): a
    SaltExpansion whose D and scatter shares are 0 has no D or scatter law,
    so at 8 MW its state is the one of the cross-section-only
    density_channels(2.0e-4, {sigma_a: 0.8, nu_sigma_f: 1.0}) bit for bit
    (every array, k_hot, k_iso, the history), holds no per-cell D or
    scatter, and its record has no 'D_scatter' key; the kernel's K, power,
    dT_outlet and states and the augmented block are bitwise equal too.
    Kills MI14 (the new path taken at zero laws: refine=1 and a stored D)."""
    s = system_of(key)
    th = thermal(key, ex.P0_W, nodes)
    a = at_power.solve(s, fb.FeedbackModel(th, make_channels('Exs')))
    b = at_power.solve(s, fb.FeedbackModel(th, fb.density_channels(
        BV, {'sigma_a': 0.8, 'nu_sigma_f': 1.0}, s)))
    assert a.D is None and a.scatter is None
    for st in (a, b):
        assert 'D_scatter' not in st.record and 'D_scatter' not in st.record['definitions']
    assert a.k_hot == b.k_hot and a.k_iso == b.k_iso and a.history == b.history
    for f in ('sigma_a', 'nu_sigma_f', 'nu_crit', 'phi0', 'C0', 'salt_K', 'graphite_K',
              'node_power_fraction'):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    modes = [ns.absorption_mode('abs'), fb.inlet_temperature_mode('T_in')]
    dets = [ns.Detector('d0', groups=0)]
    ka = at_power.kernel(a, modes, dets, [1e-2, 1.0], return_states=True)
    kb = at_power.kernel(b, modes, dets, [1e-2, 1.0], return_states=True)
    for f in ('K', 'power', 'dT_outlet', 'states', 'backward_error'):
        assert np.array_equal(ka[f], kb[f]), f
    ab_a, ab_b = at_power.augmented_block(a, 1.0), at_power.augmented_block(b, 1.0)
    assert (ab_a['matrix'] != ab_b['matrix']).nnz == 0


def test_as0_production_state_record_unchanged():
    """AS-0: a production-channel state carries no per-cell D or scatter and
    no 'D_scatter' record key (the field set of AtPowerState unchanged:
    D and scatter are not dataclass fields)."""
    st = state_of(('AP-M', 32), 'PsE', ex.P0_W, 1)
    names = {f.name for f in dataclasses.fields(at_power.AtPowerState)}
    assert 'D' not in names and 'scatter' not in names and 'laws_cells' not in names
    s = system_of(('AP-M', 32))
    p = at_power.solve(s, fb.FeedbackModel(thermal(('AP-M', 32), ex.P0_W, 1),
                                           fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G)))
    assert p.D is None and p.scatter is None and 'D_scatter' not in p.record
    assert 'D_scatter' not in p.record['definitions']
    assert st.D is not None and st.record['D_scatter']['refine'] == 1


@pytest.mark.parametrize('key,spec,nodes', [(('AP-M', 32), 'PsE', 'cells'),
                                            (('tZ2', 32), 'PsEmix', 'cells'),
                                            (('tZ2', 32), 'PsErem', 4)],
                         ids=['APM32-PsE-cells', 'tZ2-32-PsEmix-cells', 'tZ2-32-PsErem-4'])
def test_record_of_the_d_and_scatter_laws(key, spec, nodes):
    """REV-00b3d0f-01: a state with D or scatter laws records them:
    record['D_scatter'] holds refine 1 and, per group, the smallest and
    largest per-cell D (cm) and, per (to, from) pair, the smallest and
    largest per-cell scatter (1/cm), each exactly the state's arrays' (the
    extremes over the cells; at 8 MW they differ); record['definitions']
    ['D_scatter'] is the law's definition (names lambda_mode and refine=1).
    A model without laws has neither key (AS-0 tests). Kills the
    verifier's V6 (D_min_cm written from the maximum) and V9
    (definitions['D_scatter'] dropped)."""
    st = state_of(key, spec, ex.P0_W, nodes)
    rec = st.record['D_scatter']
    D, S = np.asarray(st.D), np.asarray(st.scatter)
    assert rec['refine'] == 1
    assert rec['D_min_cm'] == [float(v) for v in D.min(axis=1)]
    assert rec['D_max_cm'] == [float(v) for v in D.max(axis=1)]
    assert rec['scatter_min_per_cm'] == [[float(v) for v in row] for row in S.min(axis=2)]
    assert rec['scatter_max_per_cm'] == [[float(v) for v in row] for row in S.max(axis=2)]
    if spec != 'PsErem':
        assert all(lo < hi for lo, hi in zip(rec['D_min_cm'], rec['D_max_cm']))
    if st.system.G > 1:
        assert rec['scatter_min_per_cm'][1][0] < rec['scatter_max_per_cm'][1][0]
    d = st.record['definitions']['D_scatter']
    assert isinstance(d, str) and 'lambda_mode' in d and 'refine=1' in d


def test_scatter_law_without_d_law():
    """REV-00b3d0f-02: a scatter law without a D law (shares D 0, scatter
    1; tZ2, 8 MW, nodes per cell) takes the new path: the state holds the
    reference D in every cell exactly and a per-cell scatter that differs
    from the reference (the removal law at the node temperatures), and the
    record carries 'D_scatter'. Kills the verifier's V1 (the gate looks at
    dD only)."""
    st = state_of(('tZ2', 32), 'PsErem', ex.P0_W, 'cells')
    s = st.system
    p = dx.medium_arrays(s)
    assert st.D is not None and st.scatter is not None
    assert np.array_equal(st.D, np.repeat(p['D'][:, None], s.n, axis=1))
    lw = own_law(s, 'PsErem')
    assert np.all(lw['dD'] == 0) and lw['dS'][0, 1, 0] != 0
    S_law = p['scatter'][1, 0]+lw['dS'][0, 1, 0]*st.salt_K[st.partition['node_of_cell']]
    assert np.abs(st.scatter[1, 0]-S_law).max() <= 1e-9*abs(p['scatter'][1, 0])
    assert float(np.abs(st.scatter[1, 0]-p['scatter'][1, 0]).max()) > 1e-6*p['scatter'][1, 0]
    assert 'D_scatter' in st.record


# =====================================================================================
# AS-1 / MI15: zero power, zero offset
# =====================================================================================

@pytest.mark.parametrize('key', [('AP-M', 64), ('tZ2', 32)], ids=['APM64', 'tZ2-32'])
def test_as1_zero_power_bitwise(key):
    """AS-1: zero power, zero offset, SaltExpansion(2.0e-4, S-one): the state
    is the ProductionChannels(0.0, 0.0) state bit for bit (temperatures
    exactly 0.0, k_hot = k_iso, no iteration, no per-cell D or scatter),
    and the kernel about it takes the reference D and scatter (its open
    block bitwise the reference block). Premise of MI15: refine=1 changes
    the isothermal eigenpair's bits here, so a refined short-circuit
    differs. Kills MI15."""
    s = system_of(key)
    for nodes in (1, 'cells'):
        th = thermal(key, 0.0, nodes)
        a = at_power.solve(s, fb.FeedbackModel(th, make_channels('E')))
        b = at_power.solve(s, fb.FeedbackModel(th, fb.ProductionChannels(0.0, 0.0)))
        assert a.k_hot == b.k_hot == a.k_iso == b.k_iso
        for f in ('sigma_a', 'nu_sigma_f', 'nu_crit', 'phi0', 'C0', 'phi0_iso',
                  'node_power_fraction'):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f
        assert np.all(np.concatenate([a.salt_K, a.graphite_K, [a.inlet_K]]) == 0.0)
        assert a.iterations == 0 and a.D is None and a.scatter is None
        ab = at_power.augmented_block(a, 1.0)
        assert (ab['A'] != own_block(s, state_arrays(a), 1.0)).nnz == 0
    # premise: the refined isothermal eigenpair is not the unrefined one bit for bit
    p = flowing._group_arrays(s.medium)
    G, n = s.G, s.n

    def eig(refine):
        return surrogate.lambda_mode(
            s.mesh, p['D'], p['v'], p['sigma_a'], p['nu_sigma_f'], list(s.precursors),
            u=p['u'], scatter=(p['scatter'] if np.any(p['scatter']) else None),
            chi_prompt=p['chi_prompt'], groups=G, left=s.faces[0], right=s.faces[1],
            loop_time_s=s.loop_time_s, return_fraction=s.return_fraction, refine=refine)
    e0, e1 = eig(0), eig(1)
    assert e0.k == a.k_iso and np.array_equal(np.asarray(e0.phi0), a.phi0)
    assert e1.k != e0.k or not np.array_equal(np.asarray(e1.phi0), np.asarray(e0.phi0))


# =====================================================================================
# MI1: each Picard pass is lambda_mode with per-cell D, scatter and refine=1
# =====================================================================================

@pytest.mark.parametrize('key,spec', [(('AP-M', 32), 'PsE'), (('tZ2', 32), 'PsEmix')],
                         ids=['APM32-PsE', 'tZ2-32-PsEmix'])
def test_state_is_the_refined_lambda_mode_of_its_arrays(key, spec, record_property):
    """The state's k_hot, phi0 and C0 are bit for bit those of
    surrogate.lambda_mode(refine=1) on the state's own per-cell sigma_a,
    nu_sigma_f, D and scatter (the arrays of the last Picard pass), and
    nu_crit = nu_sigma_f/k_hot exactly; the unrefined solve differs in its
    bits (premise; reading recorded). Kills MI1 (refine dropped)."""
    st = state_of(key, spec, ex.P0_W, 'cells')
    s = st.system
    p = flowing._group_arrays(s.medium)
    sc = np.asarray(st.scatter)

    def eig(refine):
        return surrogate.lambda_mode(
            s.mesh, np.asarray(st.D), p['v'], np.asarray(st.sigma_a),
            np.asarray(st.nu_sigma_f), list(s.precursors), u=p['u'],
            scatter=(sc if np.any(sc) else None), chi_prompt=p['chi_prompt'], groups=s.G,
            left=s.faces[0], right=s.faces[1], loop_time_s=s.loop_time_s,
            return_fraction=s.return_fraction, refine=refine)
    e1, e0 = eig(1), eig(0)
    record_property('dk_refine', float(e1.k-e0.k))
    assert float(e1.k) == st.k_hot
    assert np.array_equal(np.asarray(e1.phi0), st.phi0)
    assert np.array_equal(np.asarray(e1.C0), st.C0)
    assert np.array_equal(st.nu_crit, st.nu_sigma_f/st.k_hot)
    assert e0.k != e1.k or not np.array_equal(np.asarray(e0.phi0), np.asarray(e1.phi0))


# =====================================================================================
# AS-2 / MP3, MP4: uniform limit against the exact continuous model
# =====================================================================================

def k_law_exact(system, T: float) -> float:
    """k of the system's critical medium with the D2 law (S-one, beta_V =
    2.0e-4) at a uniform salt temperature T applied directly: sigma_a,
    nu_sigma_f, off-diagonal scatter times (1 - beta_V T), D times (1 +
    beta_V T); k = nu_sigma_f/critical nu_sigma_f (1-G), 1/s (G >= 2)."""
    a = dx.expansion_arrays(system, BV, dx.S_ONE, np.array([T]))
    med = dict(system.medium)
    G = system.G
    if G == 1:
        med.update(D=float(a['D'][0, 0]), sigma_a=float(a['sigma_a'][0, 0]),
                   nu_sigma_f=float(a['nu_sigma_f'][0, 0]))
    else:
        med.update(D=a['D'][:, 0].tolist(), sigma_a=a['sigma_a'][:, 0].tolist(),
                   nu_sigma_f=a['nu_sigma_f'][:, 0].tolist(),
                   scatter=a['scatter'][:, :, 0].tolist())
    out = flowing.critical_nu_sigma_f(med, system.precursors, float(system.mesh.length),
                                      system.loop_time_s, system.return_fraction,
                                      left=system.faces[0], right=system.faces[1])
    if G == 1:
        return float(a['nu_sigma_f'][0, 0])/float(out)
    return 1.0/float(out[0])


@pytest.mark.parametrize('kind', ['AP-M', 'tZ', 'tZ2'])
def test_as2_uniform_limit(kind, record_property):
    """AS-2: P0 = 0, inlet offset 10 K (open thermal inlet: every node at
    10 K), SaltExpansion(2.0e-4, S-one), 256 cells: k_hot/k_iso - 1 against
    the exact k(10 K)/k(0) - 1 of the medium with the D2 law applied
    directly; AP-M and tZ within 1e-5 relative, tZ2 within 3.5e-5 (owner
    ruling 2026-12-15; its 1e-5 reading is recorded). The state's per-cell
    D and scatter are the law at 10 K. Kills MP3 (the steady D law
    ignored) and MP4 (the scatter law ignored in the state, tZ2)."""
    key = (kind, 256)
    st = state_of(key, 'E', 0.0, 1, 0.0, 10.0)
    assert np.all(st.salt_K == 10.0) and np.all(st.graphite_K == 10.0)
    s = st.system
    a = dx.expansion_arrays(s, BV, dx.S_ONE, np.full(s.n, 10.0))
    assert np.abs(st.D-a['D']).max() <= 4*EPS*np.abs(a['D']).max()
    assert np.abs(st.scatter-a['scatter']).max() <= 4*EPS*max(np.abs(a['scatter']).max(), 1e-300)
    got = st.k_hot/st.k_iso-1.0
    want = k_law_exact(s, 10.0)/k_law_exact(s, 0.0)-1.0
    err = abs(got/want-1.0)
    record_property('as2', dict(got=got, exact=want, rel=err, bound=AS2_BOUND[kind],
                                margin=AS2_BOUND[kind]/err, over_1e_5=err/1e-5))
    assert err <= AS2_BOUND[kind], (got, want, err)


# =====================================================================================
# The open block about the state: MI4, MI5
# =====================================================================================

BLOCK_CFGS = {
    'APM32-cells-PsE': (('AP-M', 32), 'PsE', 'cells'),
    'APM32-1-PsEmix': (('AP-M', 32), 'PsEmix', 1),
    'tZ2-32-cells-PsEmix': (('tZ2', 32), 'PsEmix', 'cells'),
    'tZ2-32-4-PsEV': (('tZ2', 32), 'PsEV', 4),
}


@pytest.mark.parametrize('name', list(BLOCK_CFGS))
def test_open_block_on_state_d_and_scatter(name, record_property):
    """The kernel's open block A(omega) is coupled_block_arrays on the
    state's per-cell sigma_a, nu_crit, D and (G, G, n) scatter bit for bit,
    on the solved state and on its stress state (D and scatter replaced);
    on the solved state (phi0, C0) is its null vector at omega -> 0
    (componentwise residual <= 1e-12 of |A||x0|) while the block at the
    reference D and scatter leaves >= 1e-7. Kills MI4 (open block at the
    reference D) and MI5 (at the reference scatter; 2-G)."""
    key, spec, nodes = BLOCK_CFGS[name]
    st = state_of(key, spec, ex.P0_W, nodes)
    s = st.system
    for state in (st, stress_state(st)):
        for w in (1e-2, 1.0):
            A = at_power.augmented_block(state, w)['A']
            assert (A != own_block(s, state_arrays(state), w)).nnz == 0
    A = at_power.augmented_block(st, 1e-30)['A']
    x0 = x0_of(st)
    q = float((np.abs(A@x0)/(abs(A)@np.abs(x0))).max())
    arr = state_arrays(st)
    p = dx.medium_arrays(s)
    ref = dict(arr, D=np.repeat(p['D'][:, None], s.n, axis=1))
    if s.G > 1:
        ref['S'] = np.repeat(p['scatter'][:, :, None], s.n, axis=2)
    Ar = own_block(s, ref, 1e-30)
    qr = float((np.abs(Ar@x0)/(abs(Ar)@np.abs(x0))).max())
    record_property('null_residual', q)
    record_property('reference_block_residual', qr)
    assert q <= 1e-12
    assert qr >= 1e-7
    if s.G > 1:      # the scatter alone: the state D with the reference scatter
        As = own_block(s, dict(arr, S=ref['S']), 1e-30)
        qs = float((np.abs(As@x0)/(abs(As)@np.abs(x0))).max())
        record_property('reference_scatter_residual', qs)
        assert qs >= 1e-7


# =====================================================================================
# B_T against the central difference of the state's own block: MP1, MP2, MI12
# =====================================================================================

BT_CFGS = {
    'APM32-cells-PsE': (('AP-M', 32), 'PsE', 'cells', False),
    'APM32-1-PsEmix': (('AP-M', 32), 'PsEmix', 1, False),
    'APM32-4-PsEmix-stress': (('AP-M', 32), 'PsEmix', 4, True),
    'APM32-1-PsEmix-stress': (('AP-M', 32), 'PsEmix', 1, True),
    'tZ2-32-cells-PsEmix': (('tZ2', 32), 'PsEmix', 'cells', False),
    'tZ2-32-4-PsEV': (('tZ2', 32), 'PsEV', 4, False),
    'tZ2-32-1-PsEV-stress': (('tZ2', 32), 'PsEV', 1, True),
    'tZ2-32-cells-PsErem': (('tZ2', 32), 'PsErem', 'cells', False),
}


@pytest.mark.parametrize('name', list(BT_CFGS))
def test_bt_against_central_difference_of_state_block(name, record_property):
    """B_T of augmented_block about the state against the central
    difference (+-0.1 K per node and channel) of the state's own block
    (per-cell sigma_a, nu_crit, D and scatter moved by the D2 law of the
    channels, the nu_sigma_f part divided by k_hot, D and scatter not),
    times (phi0, C0): within 1e-7 of each column's largest entry. The
    stress states (D x (1 + 0.1 sin i)) make the leakage part's dependence
    on the per-cell D first order also on one node. Kills MP1 (the D
    derivative divided by k_hot), MP2 (the leakage part from the
    reference D), MI12 (removal sign or rows; tZ2)."""
    key, spec, nodes, stress = BT_CFGS[name]
    st = state_of(key, spec, ex.P0_W, nodes)
    if stress:
        st = stress_state(st)
    lw = own_law(st.system, spec)
    ref = bt_central_difference(st, lw)
    got = at_power.augmented_block(st, 1.0)['B_T'].toarray()
    err = column_errors(got, ref)
    record_property('bt_rel', err)
    record_property('margin', BT_RTOL/err if err else float('inf'))
    assert err <= BT_RTOL, err


# =====================================================================================
# The pressure mode about the state: MI8, MI9, MI10, MI11
# =====================================================================================

P_CFGS = {
    'APM32-cells-PsEV': (('AP-M', 32), 'PsEV', 'cells', False),
    'APM32-1-PsEV-stress': (('AP-M', 32), 'PsEV', 1, True),
    'APM32-cells-PsE-P': (('AP-M', 32), 'PsE', 'cells', False),
    'tZ2-32-cells-PsEV': (('tZ2', 32), 'PsEV', 'cells', False),
    'tZ2-32-1-PsEV-stress': (('tZ2', 32), 'PsEV', 1, True),
}


@pytest.mark.parametrize('name', list(P_CFGS))
def test_pressure_mode_rhs_about_the_state(name, record_property):
    """A PressureMode(law, S-mix) about the state, per unit dP/P0 (D5 at
    power): its forcing (neutron and precursor rows of augmented_block's
    rhs) is minus the central difference (+-1e-2) of the state's own block
    under SaltExpansion(c_P/(1 - alpha0), S-mix)'s change in every cell
    (the nu_sigma_f part divided by k_hot), within 1e-7 of its largest
    entry; its thermal rows are the D3 rates times the direct power
    fraction (1/Pi0) sum_g dnu_sigma_f,g/k_hot phi0_g dx per node, within
    1e-13 of their largest entry. Kills MI8 (nu_sigma_f not divided by
    k_hot), MI9 (direct power dropped), MI10 (the reference phi0), MI11
    (the leakage at the reference D: the stress states)."""
    key, spec, nodes, stress = P_CFGS[name]
    st = state_of(key, spec, ex.P0_W, nodes)
    if stress:
        st = stress_state(st)
    s = st.system
    pm = dv.PressureMode('press', law(), dict(dx.S_MIX))
    plaw = pressure_law(s, dx.S_MIX)
    ab = at_power.augmented_block(st, 1.0, [pm])
    N, nT = ab['n_state'], ab['n_nodes']
    b = ab['rhs'][0, :N]
    ref = pressure_central_difference(st, plaw)
    eb = float(np.abs(b-ref).max())/float(np.abs(ref).max())
    T0, Gp, _ = fx.thermal_matrix_rate(s, th_dict(st), dict(n_nodes=nT,
                                       weights=st.partition['weights']), 1.0)
    bT_ref = Gp@own_direct_power(st, plaw['dnf']/st.k_hot)
    eT = float(np.abs(ab['rhs'][0, N:]-bT_ref).max())/float(np.abs(bT_ref).max())
    record_property('forcing_rel', eb)
    record_property('thermal_rel', eT)
    assert eb <= P_RTOL, eb
    assert eT <= 1e-13, eT
    # the precursor rows carry the prompt-only/delayed split of the fission part
    assert np.any(b[s.G*s.n:] != 0)


def test_pressure_mode_equals_noise_modes_without_d_or_scatter_share():
    """A PressureMode with shares {sigma_a: 0.8, nu_sigma_f: 1.0, D: 0,
    scatter: 0} about an 8 MW state equals, column for column in
    at_power.kernel (K, power, dT_outlet; both routes) and in the
    augmented block's rhs, the combined noise mode of absolute absorption
    with group weights dsigma_a and absolute fission with group weights
    dnu_sigma_f/k_hot (1/cm, the changes of the block's entries per unit
    dP/P0), within 1e-12 of each quantity's largest magnitude. Kills MI8,
    MI9, MI10 (an independent route through the noise-mode code)."""
    key = ('tZ2', 32)
    st = state_of(key, 'PsEV', ex.P0_W, 'cells')
    s = st.system
    pm = dv.PressureMode('press', law(), dict(dx.S_XS_ONLY))
    plaw = pressure_law(s, dx.S_XS_ONLY)
    eq = ns.combined_mode(
        'eq', ns.absorption_mode('a', groups=tuple(plaw['dsa']), unit='1/cm'),
        ns.fission_mode('f', groups=tuple(plaw['dnf']/st.k_hot), unit='1/cm'))
    ab = at_power.augmented_block(st, 1.0, [pm, eq])
    r = ab['rhs']
    assert float(np.abs(r[0]-r[1]).max()) <= 1e-12*float(np.abs(r[1]).max())
    dets = fx.fixture_detectors(s)
    for route in ('augmented', 'loop'):
        k = at_power.kernel(st, [pm, eq], dets, (1e-2, 1.0, 1e2), route=route)
        for f in ('K', 'power', 'dT_outlet'):
            a, bq = np.asarray(k[f])[..., 0], np.asarray(k[f])[..., 1]
            assert float(np.abs(a-bq).max()) <= 1e-12*float(np.abs(bq).max()), (route, f)


def test_pressure_mode_beside_production_channels_only():
    """A PressureMode about a production-channel state (no D law in the
    model): its leakage part is taken at the reference D (the state's D),
    and its forcing still matches the central difference within 1e-7."""
    key = ('AP-M', 32)
    s = system_of(key)
    st = at_power.solve(s, fb.FeedbackModel(thermal(key, ex.P0_W, 'cells'),
                                            fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G)))
    assert st.D is None
    pm = dv.PressureMode('press', law(), dict(dx.S_MIX))
    ab = at_power.augmented_block(st, 1.0, [pm])
    N = ab['n_state']
    ref = pressure_central_difference(st, pressure_law(s, dx.S_MIX))
    assert float(np.abs(ab['rhs'][0, :N]-ref).max()) <= P_RTOL*float(np.abs(ref).max())


# =====================================================================================
# AS-3: DC against the nonlinear steady solve at fixed k_hot
# =====================================================================================

AS3_STEP_K = 0.05


def test_as3_inlet_dc_against_central_differences(record_property):
    """AS-3: AP-M, ChannelSet((P_s, E)), 128 cells, nodes per cell, inlet
    mode at 1e-7 rad/s: Re power and Re dT_outlet within 1e-6 relative of
    the central differences (+-0.05 K of inlet offset) of control='power'
    solves at the state's k_hot; |Im| <= 1e-4 |Re| (TASK-20261111-01
    AK-3a's bounds). Kills MP1."""
    key = ('AP-M', 128)
    st = state_of(key, 'PsE', ex.P0_W, 'cells')
    model = model_of(key, 'PsE', ex.P0_W, 'cells')
    k = at_power.kernel(st, [fb.inlet_temperature_mode('Tin')], [ns.Detector('u')], [1e-7])
    sol = {}
    for sgn in (+1, -1):
        sol[sgn] = at_power.solve(st.system, model, control='power', k_target=st.k_hot,
                                  power_bracket_W=(0.5*ex.P0_W, 1.5*ex.P0_W),
                                  inlet_offset_K=sgn*AS3_STEP_K)
    fd_P = (sol[1].power_W-sol[-1].power_W)/(2*AS3_STEP_K*ex.P0_W)
    fd_T = (sol[1].outlet_K-sol[-1].outlet_K)/(2*AS3_STEP_K)
    P, T = complex(k['power'][0, 0]), complex(k['dT_outlet'][0, 0])
    out = dict(fd_power=fd_P, power=P.real, fd_T=fd_T, T=T.real,
               rel_power=abs(P.real-fd_P)/abs(fd_P), rel_T=abs(T.real-fd_T)/abs(fd_T),
               im_power=abs(P.imag)/abs(P.real), im_T=abs(T.imag)/abs(T.real))
    record_property('as3', out)
    assert out['rel_power'] <= 1e-6 and out['rel_T'] <= 1e-6, out
    assert out['im_power'] <= 1e-4 and out['im_T'] <= 1e-4, out


# =====================================================================================
# AS-4: heat balance and the own fixed point with the D and scatter laws
# =====================================================================================

def own_fixed_point(state, spec, max_iter=100) -> dict:
    """The D1-D3 fixed point with the D2 laws of spec on the state's system
    and thermal model, iterated on the node power fractions from the
    isothermal flux to the roundoff floor; each pass lambda_mode with the
    per-cell D, scatter and refine=1."""
    s = state.system
    th = state.feedback.thermal
    lw = own_law(s, spec)
    pm = dx.medium_arrays(s)
    G, n = s.G, s.n
    node = np.asarray(state.partition['node_of_cell'])
    w = np.asarray(state.partition['weights'])
    m = w.size
    d = np.asarray(s.mesh.cell_widths, dtype=float)
    Wc = th_dict(state)['Wc']
    pa = flowing._group_arrays(s.medium)

    def eig(arr, refine):
        sc = arr['S']
        return surrogate.lambda_mode(s.mesh, arr['D'], pa['v'], arr['sa'], arr['nf'],
                                     list(s.precursors), u=pa['u'],
                                     scatter=(sc if np.any(sc) else None),
                                     chi_prompt=pa['chi_prompt'], groups=G,
                                     left=s.faces[0], right=s.faces[1],
                                     loop_time_s=s.loop_time_s,
                                     return_fraction=s.return_fraction, refine=refine)

    def arrays(T, Gm):
        Tc, Gc = T[node], Gm[node]

        def lin(ref, a):
            return ref[:, None]+np.outer(a[0], Tc)+np.outer(a[1], Gc)
        S = (pm['scatter'][:, :, None]+lw['dS'][0][:, :, None]*Tc[None, None, :]
             + lw['dS'][1][:, :, None]*Gc[None, None, :])
        return dict(sa=lin(pm['sigma_a'], lw['dsa']), nf=lin(pm['nu_sigma_f'], lw['dnf']),
                    D=lin(pm['D'], lw['dD']), S=S)

    def powers(nc, phi):
        prod = (nc*phi*d[None, :]).sum(axis=0)
        return np.bincount(node, weights=prod, minlength=m)/prod.sum()

    iso = eig(arrays(np.zeros(m), np.zeros(m)), 0)
    p = powers(pm['nu_sigma_f'][:, None]/float(iso.k), np.asarray(iso.phi0))
    hist, out = [], None
    for _ in range(max_iter):
        t_in, T, Gm = ex.thermal_field(p, P0=float(state.power_W), Wc=Wc,
                                       hA=th.conductance_W_per_K,
                                       gamma=th.salt_power_fraction, w=w)
        arr = arrays(T, Gm)
        e = eig(arr, 1)
        k = float(e.k)
        phi = np.asarray(e.phi0, dtype=float)
        p_new = powers(arr['nf']/k, phi)
        ch = float(np.abs(p_new-p).max())
        hist.append(ch)
        out = dict(k=k, k_iso=float(iso.k), phi0=phi, D=arr['D'], S=arr['S'], sa=arr['sa'])
        p = p_new
        if ch == 0.0 or (len(hist) > 3 and ch >= hist[-2]):
            break
    else:
        raise AssertionError(f'own fixed point did not reach its floor: {hist}')
    t_in, T, Gm = ex.thermal_field(p, P0=float(state.power_W), Wc=Wc,
                                   hA=th.conductance_W_per_K, gamma=th.salt_power_fraction,
                                   w=w)
    out.update(T=T, G=Gm, inlet=t_in)
    return out


AS4_CFGS = [(('AP-M', 256), 'PsE', 1), (('AP-M', 256), 'PsE', 4),
            (('AP-M', 256), 'PsEV', 'cells'), (('tZ2', 64), 'PsEmix', 'cells'),
            (('tZ2', 64), 'PsEV', 4), (('tZ2', 64), 'PsErem', 'cells')]


@pytest.mark.parametrize('key,spec,nodes', AS4_CFGS,
                         ids=['APM256-PsE-1', 'APM256-PsE-4', 'APM256-PsEV-cells',
                              'tZ2-64-PsEmix-cells', 'tZ2-64-PsEV-4', 'tZ2-64-PsErem-cells'])
def test_as4_heat_balance_and_own_fixed_point(key, spec, nodes, record_property):
    """AS-4 at 8 MW with the new channels: SS-3's heat balances (salt
    carries P0 out within 1e-13; graphite and salt of every node within
    1e-12; sum p = 1 within 1e-13; the last change <= tol; at most 12
    passes) and the state against the own fixed point with the D and
    scatter laws (k_hot within 1e-12, temperatures 1e-8 K, phi0, sigma_a
    and D within 1e-9 of their largest entry); the stored D and scatter are
    the law at the stored temperatures within the Picard tolerance. Kills
    MP3 and MP4 (and MI12 in the state through the scatter law)."""
    st = state_of(key, spec, ex.P0_W, nodes)
    s = st.system
    Wc = th_dict(st)['Wc']
    P0 = ex.P0_W
    p, w = st.node_power_fraction, st.partition['weights']
    assert abs(Wc*(st.outlet_K-st.inlet_K)/P0-1.0) <= 1e-13
    g_in = (1.0-ex.GAMMA)*P0*p
    assert np.abs(w*ex.HA*(st.graphite_K-st.salt_K)-g_in).max() <= 1e-12*np.abs(g_in).max()
    rise = np.diff(np.concatenate([[st.inlet_K], st.salt_K]))
    assert np.abs(Wc*rise-P0*p).max() <= 1e-12*P0*np.abs(p).max()
    assert abs(p.sum()-1.0) <= 1e-13
    assert st.history[-1] <= at_power.DEFAULT_TOL_K
    record_property('iterations', st.iterations)
    assert st.iterations <= 12
    ref = own_fixed_point(st, spec)
    assert st.k_iso == ref['k_iso']
    out = dict(k=abs(st.k_hot/ref['k']-1.0),
               T=float(np.abs(st.salt_K-ref['T']).max()),
               G=float(np.abs(st.graphite_K-ref['G']).max()),
               phi=float(np.abs(st.phi0-ref['phi0']).max()/np.abs(ref['phi0']).max()),
               sa=float(np.abs(st.sigma_a-ref['sa']).max()/np.abs(ref['sa']).max()),
               D=float(np.abs(st.D-ref['D']).max()/np.abs(ref['D']).max()))
    record_property('own_fixed_point', out)
    assert out['k'] <= 1e-12 and out['phi'] <= 1e-9 and out['sa'] <= 1e-9, out
    assert out['T'] <= 1e-8 and out['G'] <= 1e-8 and out['D'] <= 1e-9, out
    if s.G > 1:
        sref = float(np.abs(ref['S']).max())
        assert float(np.abs(st.scatter-ref['S']).max()) <= 1e-9*sref
    # the stored D and scatter: the law at the stored temperatures (the
    # arrays of the last pass, temperatures within the last change)
    lw = own_law(s, spec)
    node = st.partition['node_of_cell']
    Dl = (dx.medium_arrays(s)['D'][:, None]+np.outer(lw['dD'][0], st.salt_K[node]))
    tmax = float(np.abs(st.salt_K).max())
    bound = float(np.abs(lw['dD']).max())*(at_power.DEFAULT_TOL_K+1e-12*tmax)+8*EPS
    assert float(np.abs(st.D-Dl).max()) <= bound*float(np.abs(Dl).max())+bound


# =====================================================================================
# AS-5: RT-1's rules for at_power.kernel with ChannelSet((P_s, E, V)) and a PressureMode
# =====================================================================================

AS5_CFGS = {
    'APM16-1-rT0.5': (('AP-M', 16), 1, 0.5),
    'APM16-cells-rT0.5': (('AP-M', 16), 'cells', 0.5),
    'tZ2-16-cells-rT0.5': (('tZ2', 16), 'cells', 0.5),
}


@functools.lru_cache(maxsize=None)
def as5_case(name):
    key, nodes, r_T = AS5_CFGS[name]
    st = state_of(key, 'PsEV', ex.P0_W, nodes, r_T)
    s = st.system
    modes = tuple(fx.fixture_modes(s))+(dv.PressureMode('press', law(), dict(dx.S_MIX)),
                                        fb.inlet_temperature_mode('T_inlet'))
    dets = fx.fixture_detectors(s)
    sysk = dataclasses.replace(s, phi0=st.phi0)
    rows = [fx.detector_row(sysk, d) for d in dets]
    kA = at_power.kernel(st, modes, dets, RT_OMEGA, return_states=True)
    kL = at_power.kernel(st, modes, dets, RT_OMEGA, route='loop', return_states=True)
    G, n = s.G, s.n
    Gn = G*n
    per = []
    for w in RT_OMEGA:
        ab = at_power.augmented_block(st, w, modes)
        N = ab['n_state']
        Z = ab['matrix']
        zC, sols, be = fx.mp_solve(Z, ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn])) for m in range(len(modes))]
                           for row in rows])
        A = ab['A']
        lu = splu(sp.csc_matrix(A))
        X_m = np.array([lu.solve(ab['rhs'][m, :N]) for m in range(len(modes))])
        X_T = lu.solve(ab['B_T'].toarray())
        S = ab['T'].toarray()+(-ab['coupling'])@X_T
        per.append(dict(zC=zC, KC=KC, be=be, kap_Z=fx.kappa_1(Z), kap_A=fx.kappa_1(A),
                        kap_S=fx.kappa_1_dense(S), X_m=X_m, X_T=X_T, N=N,
                        nT=ab['n_nodes'], power_map=ab['power_map'].toarray(), rhs=ab['rhs']))
    return dict(st=st, modes=modes, rows=rows, kA=kA, kL=kL, per=per)


@pytest.mark.parametrize('name', list(AS5_CFGS))
def test_as5_route_a_against_50_digits(name, record_property):
    """AS-5 (RT-1 rule 1): route A's state dx and temperatures each within
    10 kappa_1(Z) eps of their 50-digit values (largest entry), K within
    10 kappa_1(Z) eps |w|^T |dx_C|, every backward error <= 1e-10; modes
    the fixture modes, the PressureMode and the inlet mode."""
    c = as5_case(name)
    worst = {}
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        N = p['N']
        bound = C*p['kap_Z']*EPS
        for m in range(len(c['modes'])):
            zC, z = p['zC'][m], c['kA']['states'][k, m]
            for part, sl in (('dx', slice(0, N)), ('theta', slice(N, None))):
                ref = zC[sl]
                if not np.any(ref):
                    assert np.all(z[sl] == 0)
                    continue
                r = float(np.abs(z[sl]-ref).max())/(bound*float(np.abs(ref).max()))
                worst[part] = max(worst.get(part, 0.0), r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(zC[:row.size]))
                err = abs(c['kA']['K'][k, j, m]-p['KC'][j, m])
                worst['K'] = max(worst.get('K', 0.0), err/lim)
        assert np.all(c['kA']['backward_error'][k] <= BE_MAX)
    record_property('worst_over_bound', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


@pytest.mark.parametrize('name', list(AS5_CFGS))
def test_as5_power_from_the_50_digit_state(name, record_property):
    """AS-5 (RT-1 rule 2): power (dP/P0 of the core, sum_j [P dx + e theta
    + dm]_j) against the 50-digit state, e from the card's channel
    derivatives (nu_sigma_f part divided by k_hot) and dm the modes' own
    direct power (the PressureMode's (1/Pi0) sum dnu_sigma_f/k_hot phi0
    dx), within 10 kappa_1(Z) eps of the sum of the terms' magnitudes plus
    4 eps |ref|; dT_outlet the last salt node. Kills MI9 in the kernel's
    power output."""
    c = as5_case(name)
    st = c['st']
    s = st.system
    lw = own_law(s, 'PsEV')
    plaw = pressure_law(s, dx.S_MIX)
    e = np.array([own_direct_power(st, lw['dnf'][ch]/st.k_hot) for ch in range(2)])
    worst = 0.0
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        N, nT = p['N'], p['nT']
        bound = C*p['kap_Z']*EPS
        for m, mode in enumerate(c['modes']):
            zC = p['zC'][m]
            dxs, th = zC[:N], zC[N:]
            if isinstance(mode, dv.PressureMode):
                dm = own_direct_power(st, plaw['dnf']/st.k_hot).astype(complex)
            elif isinstance(mode, fb.InletTemperatureMode):
                dm = np.zeros(nT, dtype=complex)
            else:
                continue          # the noise modes: test_at_power_kernel's rule
            terms = np.concatenate([p['power_map'].sum(axis=0)*dxs, e[0]*th[:nT],
                                    e[1]*th[nT:], dm])
            ref = complex(terms.sum())
            lim = bound*float(np.abs(terms).sum())+4*EPS*abs(ref)
            worst = max(worst, abs(c['kA']['power'][k, m]-ref)/lim)
            scale = float(np.abs(th).max())
            worst = max(worst, abs(c['kA']['dT_outlet'][k, m]-th[nT-1])/(bound*scale))
    record_property('worst_over_bound', worst)
    assert worst <= 1.0


@pytest.mark.parametrize('name', list(AS5_CFGS))
def test_as5_route_loop_under_route_b_bound(name, record_property):
    """AS-5 (RT-1 rule 3): route 'loop' against the 50-digit state under
    route B's bound 10 eps [kappa_1(A) (|X_m| + ||X_T|theta_C||) +
    kappa_1(S) ||X_T|theta_C||] of the state's own block."""
    c = as5_case(name)
    worst = 0.0
    assert c['kL']['record']['route'] == 'loop'
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        N = p['N']
        for m in range(len(c['modes'])):
            th = p['zC'][m, N:]
            xt = float((np.abs(p['X_T'])@np.abs(th)).max())
            lim = C*EPS*(p['kap_A']*(float(np.abs(p['X_m'][m]).max())+xt)+p['kap_S']*xt)
            err = float(np.abs(c['kL']['states'][k, m, :N]-p['zC'][m, :N]).max())
            worst = max(worst, err/lim)
    record_property('worst_over_bound', worst)
    assert worst <= 1.0


# =====================================================================================
# refusals
# =====================================================================================

def test_replace_drops_d_and_scatter_and_kernel_refuses():
    """dataclasses.replace of a state with D and scatter laws drops its
    per-cell D and scatter (init-only); at_power.kernel and
    augmented_block refuse such a state with nonzero temperatures, naming
    the cause; the original state passes."""
    st = state_of(('AP-M', 32), 'PsE', ex.P0_W, 1)
    bad = dataclasses.replace(st, history=st.history)
    assert bad.D is None and bad.scatter is None and st.D is not None
    modes, dets = [ns.absorption_mode('a')], [ns.Detector('d', groups=0)]
    for route in ('augmented', 'loop'):
        with pytest.raises(ValueError, match='dataclasses.replace'):
            at_power.kernel(bad, modes, dets, [1.0], route=route)
    with pytest.raises(ValueError, match='solve the state again'):
        at_power.augmented_block(bad, 1.0)
    at_power.kernel(st, modes, dets, [1.0])


def test_law_out_of_range_refused():
    """A D law leaving its range (D <= 0) and a scatter law leaving its
    range (scatter < 0) raise ValueError naming the law, at zero power with
    an inlet offset of 10 K."""
    key = ('tZ2', 16)
    s = system_of(key)
    th = thermal(key, 0.0, 1)
    with pytest.raises(ValueError, match='non-positive D'):
        at_power.solve(s, fb.FeedbackModel(th, dv.SaltExpansion(
            -0.2, {'sigma_a': 0.0, 'nu_sigma_f': 0.0, 'D': 1.0, 'scatter': 0.0})),
            inlet_offset_K=10.0)
    with pytest.raises(ValueError, match='negative scatter'):
        at_power.solve(s, fb.FeedbackModel(th, dv.SaltExpansion(0.2, dict(dx.S_REMOVAL))),
                       inlet_offset_K=10.0)
