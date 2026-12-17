"""msrnoise.at_power: the self-consistent at-power steady state (card
TASK-20261111-01 P1, SS-1..SS-7).

References are the test's own (tests/at_power_exact.py): the D1-D3 fixed
point on the FV lambda mode iterated on the node power fractions to its
roundoff floor, the exact node-wise state on flowing.critical_nu_sigma_f and
static_reference_cell_averages with one region per node, the closed-form
uniform limit and the D3 heat balances. SS-1 is bitwise against
time_domain.from_noise_system(..., base='fv_critical') in this process.

Beyond the card's list: a graded mesh with D = 1.3 cm (cell widths and D
not 1, so a dropped dx or w_j shows), the D4 stopping rule read off the
stored cross sections (history[-1] is the largest change of salt AND
graphite), a pure-delay loop with r_T = 0.5 converging in as few passes as
the open inlet, and r_T ignored on an open inlet.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import at_power_exact as ex
import feedback_exact as fx
from msrnoise import at_power, feedback as fb, time_domain as td

TOL_K = 1e-10


# --- builders ----------------------------------------------------------------------

def thermal(*, P0=ex.P0_W, nodes=1, r_T=0.0, hA=ex.HA, gamma=ex.GAMMA, Mf=ex.MF, Mg=ex.MG):
    return fb.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=Mf,
                           graphite_heat_capacity_J_per_K=Mg, conductance_W_per_K=hA,
                           salt_power_fraction=gamma, loop_return_fraction_T=r_T, nodes=nodes)


def ap_m_model(system=None, **kw):
    return fb.FeedbackModel(thermal(**kw), fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G))


def ap_d_model(system, **kw):
    return fb.FeedbackModel(thermal(**kw),
                            fb.density_channels(ex.BETA_V, {'sigma_a': ex.SHARE_SA,
                                                            'nu_sigma_f': ex.SHARE_NF}, system))


def wc_of(system):
    """D3's salt heat rate Wc = M_f u / L, as the thermal model defines it."""
    return ex.MF*float(system.u)/float(system.mesh.length)


def nodes_arg(nodes):
    return ex.equal_edges(nodes) if isinstance(nodes, int) and nodes > 1 else nodes


def derivs_of(kind, system):
    return (ex.production_derivatives(system) if kind == 'AP-M'
            else ex.density_derivatives(system))


MODELS = {'AP-M': ap_m_model, 'AP-D': ap_d_model}


# --- SS-1: zero power, zero offset, bitwise against time_domain --------------------

def _ss1_case(key):
    if key == 'C2':
        system = fx.case('C2')[0]
        th = fx.thermal_params(system)
        model = fb.FeedbackModel(
            fb.ThermalModel(0.0, th['Mf'], th['Mg'], th['hA'], th['gamma'], 0.0),
            fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G))
        return system, model
    if key == 'tN2':
        system = fx.flowing_fixture('tN2', 16)
        return system, two_group_model(system, P0=0.0)
    n, loop, r = key
    system = ex.ap_m(n, loop, return_fraction=r)
    return system, ap_m_model(P0=0.0, nodes='cells')


def two_group_model(system, *, P0=ex.P0_W, nodes=1):
    """tN2 (feedback_exact: msr_2g_flowing, 100 cm, loop 8 s, reflecting,
    a 2-G scatter) under the D10 thermal values (Wc = 3.6e5 W/K)."""
    th = fx.thermal_params(system)
    return fb.FeedbackModel(thermal(P0=P0, nodes=nodes, Mf=th['Mf']),
                            fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G))


@pytest.mark.parametrize('key', [(64, True, 1.0), (256, True, 1.0), 'C2', (64, False, 1.0),
                                 (64, True, 0.5), 'tN2'],
                         ids=['AP-M-64', 'AP-M-256', 'C2', 'AP-M-64-open', 'AP-M-64-r0.5',
                              'tN2-16-2G'])
def test_ss1_zero_power_bitwise_against_time_domain(key):
    system, model = _ss1_case(key)
    st = at_power.solve(system, model)
    tds = td.from_noise_system(system, base='fv_critical')
    assert tds.base == 'fv_critical'
    assert st.k_hot == tds.k_fv
    assert st.k_iso == tds.k_fv
    assert np.array_equal(st.phi0, tds.phi0)
    nu = np.asarray(tds.noise_system.medium['nu_sigma_f'], dtype=float).reshape(-1)
    assert np.array_equal(st.nu_crit, np.broadcast_to(nu[:, None], st.nu_crit.shape))
    zero_T = np.concatenate([st.salt_K, st.graphite_K, [st.inlet_K]])
    assert np.all(zero_T == 0.0)
    assert st.iterations == 0 and st.history == ()
    assert st.power_W == 0.0


# --- SS-2: uniform limit ---------------------------------------------------------------

@pytest.mark.parametrize('offset', [10.0, -25.0])
def test_ss2_uniform_limit(offset):
    system = ex.ap_m(256)
    st = at_power.solve(system, ap_m_model(P0=0.0, nodes='cells'), inlet_offset_K=offset)
    expect = 1.0+(ex.ALPHA_S+ex.ALPHA_G)*offset
    assert abs(st.k_hot/st.k_iso-expect) <= 1e-13
    flux = np.abs(st.phi0-st.phi0_iso).max()/np.abs(st.phi0_iso).max()
    assert flux <= 1e-12
    iso = ap_m_model(P0=0.0, nodes='cells')
    st0 = at_power.solve(system, iso)
    assert np.abs(st0.phi0-st.phi0_iso).max() == 0.0
    nu = np.abs(st.nu_crit-st0.nu_crit).max()/np.abs(st0.nu_crit).max()
    assert nu <= 1e-13
    # every node at the offset (open thermal inlet, no power)
    assert np.all(st.salt_K == offset) and np.all(st.graphite_K == offset)
    assert st.inlet_K == offset
    assert st.iterations >= 1 and st.history[-1] <= TOL_K


# --- SS-3: heat balance and the state's own definitions -------------------------------

def _own_power_fractions(st):
    system = st.system
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    node = st.partition['node_of_cell']
    prod = (st.nu_crit*st.phi0*dx[None, :]).sum(axis=0)
    return np.bincount(node, weights=prod, minlength=st.n_nodes), float(prod.sum())


def _check_state_definitions(st, d_sa, d_nf, tol_K):
    system = st.system
    node = st.partition['node_of_cell']
    # D2: nu_crit = nu_sigma_f / k_hot
    assert np.array_equal(st.nu_crit, st.nu_sigma_f/st.k_hot)
    # unit production and p_j
    p_own, total = _own_power_fractions(st)
    assert abs(total-1.0) <= 1e-13
    assert np.abs(p_own-st.node_power_fraction).max() <= 1e-15
    # D1 at the stored temperatures (the cross sections are those of the
    # last eigen solve, at temperatures within the last change)
    sa, nf = ex.cross_sections(system, node, st.salt_K, st.graphite_K, d_sa, d_nf)
    tmax = float(np.abs(np.concatenate([st.salt_K, st.graphite_K])).max())
    for got, want, d in ((st.sigma_a, sa, d_sa), (st.nu_sigma_f, nf, d_nf)):
        bound = (float(np.abs(d).sum(axis=0).max())*(tol_K+1e-12*tmax)
                 + 8*np.finfo(float).eps*float(np.abs(want).max()))
        assert np.abs(got-want).max() <= bound


@pytest.mark.parametrize('P0', [1.0e+6, 8.0e+6], ids=['1MW', '8MW'])
@pytest.mark.parametrize('nodes', [1, 4, 8, 'cells'])
@pytest.mark.parametrize('kind', ['AP-M', 'AP-D'])
def test_ss3_heat_balance_and_reference(kind, nodes, P0):
    system = ex.ap_m(256)
    model = MODELS[kind](system, P0=P0, nodes=nodes_arg(nodes))
    st = at_power.solve(system, model)
    Wc = wc_of(system)
    p = st.node_power_fraction
    w = st.partition['weights']
    # salt carries P0 out
    assert abs(Wc*(st.outlet_K-st.inlet_K)/P0-1.0) <= 1e-13
    # graphite of every node
    g_in = (1.0-ex.GAMMA)*P0*p
    assert np.abs(w*ex.HA*(st.graphite_K-st.salt_K)-g_in).max() <= 1e-12*np.abs(g_in).max()
    # salt of every node: Wc (T_j - T_{j-1}) = P0 p_j
    rise = np.diff(np.concatenate([[st.inlet_K], st.salt_K]))
    assert np.abs(Wc*rise-P0*p).max() <= 1e-12*P0*np.abs(p).max()
    assert abs(p.sum()-1.0) <= 1e-13
    assert st.history[-1] <= TOL_K
    if P0 == 8.0e+6:
        assert st.iterations <= 12
    d_sa, d_nf = derivs_of(kind, system)
    _check_state_definitions(st, d_sa, d_nf, TOL_K)
    # the test's own fixed point (iterated on p from the isothermal flux)
    ref = ex.fv_state(system, nodes_arg(nodes), P0=P0, Wc=Wc, derivs=(d_sa, d_nf))
    assert st.k_iso == ref['k_iso']
    assert abs(st.k_hot/ref['k']-1.0) <= 1e-12
    assert np.abs(st.salt_K-ref['T']).max() <= 1e-8
    assert np.abs(st.graphite_K-ref['G']).max() <= 1e-8
    assert abs(st.inlet_K-ref['inlet']) <= 1e-8
    assert np.abs(st.phi0-ref['phi0']).max() <= 1e-9*np.abs(ref['phi0']).max()
    assert np.abs(st.sigma_a-ref['sigma_a']).max() <= 1e-9*np.abs(ref['sigma_a']).max()


@pytest.mark.parametrize('nodes', [4, 'cells'])
def test_ss3_reference_precursor_return_half(nodes):
    """REV-2bfc34d-01: a precursor return fraction of 0.5 (AP-M, 64 cells,
    8 MW) against the test's own fixed point on the same system."""
    system = ex.ap_m(64, return_fraction=0.5)
    assert system.return_fraction == 0.5
    st = at_power.solve(system, ap_m_model(nodes=nodes_arg(nodes)))
    Wc = wc_of(system)
    ref = ex.fv_state(system, nodes_arg(nodes), Wc=Wc)
    assert st.k_iso == ref['k_iso']
    assert abs(st.k_hot/ref['k']-1.0) <= 1e-12
    assert np.abs(st.salt_K-ref['T']).max() <= 1e-8
    assert np.abs(st.graphite_K-ref['G']).max() <= 1e-8
    assert np.abs(st.phi0-ref['phi0']).max() <= 1e-9*np.abs(ref['phi0']).max()
    assert abs(Wc*(st.outlet_K-st.inlet_K)/ex.P0_W-1.0) <= 1e-13


@pytest.mark.parametrize('nodes', [4, 'cells'])
def test_two_group_scatter_against_reference(nodes):
    """REV-2bfc34d-02 (V13): a 2-G system with scatter (tN2, 16 cells, 8 MW)
    against the test's own fixed point (scatter passed to the eigen solve)."""
    system = fx.flowing_fixture('tN2', 16)
    assert system.G == 2
    nd = (tuple(float(v) for v in np.linspace(0.0, float(system.mesh.length), 5))
          if nodes == 4 else 'cells')
    st = at_power.solve(system, two_group_model(system, nodes=nd))
    th = fx.thermal_params(system)
    Wc = th['Mf']*float(system.u)/float(system.mesh.length)
    ref = ex.fv_state(system, nd, Wc=Wc)
    assert st.k_iso == ref['k_iso']
    assert abs(st.k_hot/ref['k']-1.0) <= 1e-12
    assert np.abs(st.salt_K-ref['T']).max() <= 1e-8
    assert np.abs(st.graphite_K-ref['G']).max() <= 1e-8
    assert np.abs(st.phi0-ref['phi0']).max() <= 1e-9*np.abs(ref['phi0']).max()
    assert abs(Wc*(st.outlet_K-st.inlet_K)/ex.P0_W-1.0) <= 1e-13
    _check_state_definitions(st, *ex.production_derivatives(system), TOL_K)


def _graded():
    return ex.ap_m(48, True, 1.3, 1.03)


@pytest.mark.parametrize('nodes', ['edges', 'cells'])
@pytest.mark.parametrize('kind', ['AP-M', 'AP-D'])
def test_graded_mesh_D13_against_reference(kind, nodes):
    """Unequal cells and D = 1.3 cm: dx and w_j enter every formula."""
    system = _graded()
    faces = np.concatenate([[0.0], np.cumsum(system.mesh.cell_widths)])
    nd = tuple(float(v) for v in faces[[0, 10, 25, 37, 48]]) if nodes == 'edges' else 'cells'
    model = MODELS[kind](system, nodes=nd)
    st = at_power.solve(system, model)
    Wc = wc_of(system)
    d = derivs_of(kind, system)
    ref = ex.fv_state(system, nd, Wc=Wc, derivs=d)
    assert np.abs(st.partition['weights']-ref['w']).max() <= 1e-15
    assert abs(st.k_hot/ref['k']-1.0) <= 1e-12
    assert np.abs(st.salt_K-ref['T']).max() <= 1e-8
    assert np.abs(st.graphite_K-ref['G']).max() <= 1e-8
    assert np.abs(st.node_power_fraction-ref['p']).max() <= 1e-10
    _check_state_definitions(st, *d, TOL_K)
    w = st.partition['weights']
    g_in = (1.0-ex.GAMMA)*ex.P0_W*st.node_power_fraction
    assert np.abs(w*ex.HA*(st.graphite_K-st.salt_K)-g_in).max() <= 1e-12*np.abs(g_in).max()


# --- D4: the stopping rule (salt and graphite) ----------------------------------------

def test_d4_stop_is_largest_salt_or_graphite_change():
    """sigma_a follows the salt, nu_sigma_f the graphite, so the stored cross
    sections give back both temperatures of the last eigen solve; the
    stored temperatures are one pass later (D4), and history[-1] is the
    larger of the two changes."""
    system = ex.ap_m(64)
    a, b = 8.712e-7, -6.66e-7
    ch = fb.DerivativeChannels(sigma_a_salt_per_cm_K=a, nu_sigma_f_graphite_per_cm_K=b)
    tol = 1e-6
    st = at_power.solve(system, fb.FeedbackModel(thermal(nodes=ex.equal_edges(4)), ch),
                        tol_K=tol)
    node = st.partition['node_of_cell']
    sa0 = float(system.group_values('sigma_a')[0])
    nf0 = float(system.group_values('nu_sigma_f')[0])
    T_prev = (st.sigma_a[0]-sa0)/a
    G_prev = (st.nu_sigma_f[0]-nf0)/b
    gap_T = float(np.abs(st.salt_K[node]-T_prev).max())
    gap_G = float(np.abs(st.graphite_K[node]-G_prev).max())
    gap = max(gap_T, gap_G)
    assert gap_G > 2*gap_T                      # the fixture: graphite moves more
    assert st.history[-1] <= tol
    assert abs(st.history[-1]/gap-1.0) <= 1e-3
    assert st.history[-2] > tol                 # one more pass would have been taken
    assert st.history[-2] > 10*tol and st.history[-1] < tol/1.5


# --- SS-4: the exact node-wise state ---------------------------------------------------

_EXACT = {}


def exact(m):
    if m not in _EXACT:
        _EXACT[m] = ex.exact_nodes(m)
    return _EXACT[m]


def test_ss4_exact_four_nodes_match_probe():
    r = exact(4)
    assert np.abs(r['T']-np.array(ex.F9_EXACT_SALT_K)).max() <= 1e-5
    assert abs((r['ratio']-1.0)-ex.F9_S_ISO_OVER_S_MINUS_1) <= 1e-11
    assert r['history'][-1] <= 1e-9


SS4_BOUNDS = {64: dict(T=1.0e-2, k=2e-6, p=3e-4), 256: dict(T=2.5e-3, k=5e-7, p=8e-5)}


@pytest.mark.parametrize('m', [4, 8])
def test_ss4_fv_against_exact_node_state(m):
    r = exact(m)
    errs = {}
    for n in (64, 256):
        system = ex.ap_m(n)
        st = at_power.solve(system, ap_m_model(nodes=ex.equal_edges(m)))
        eT = max(float(np.abs(st.salt_K-r['T']).max()), float(np.abs(st.graphite_K-r['G']).max()))
        ek = abs(st.k_hot/st.k_iso-r['ratio'])
        ep = float(np.abs(st.node_power_fraction-r['p']).max())
        errs[n] = (eT, ek, ep)
        b = SS4_BOUNDS[n]
        assert eT <= b['T'], (n, eT)
        assert ek <= b['k'], (n, ek)
        assert ep <= b['p'], (n, ep)
    # reported, not judged: the ratio of the 64- and 256-cell errors
    print(f'SS-4 m={m}: errors 64 {errs[64]}, 256 {errs[256]}, ratio '
          f'{tuple(a/b for a, b in zip(errs[64], errs[256]))}')


# --- SS-5: power control and the loop inlet --------------------------------------------

@pytest.mark.parametrize('P0', [1.0e+6, 8.0e+6], ids=['1MW', '8MW'])
def test_ss5_power_control_returns_the_power(P0):
    system = ex.ap_m(256)
    model = ap_m_model(P0=P0, nodes='cells')
    st_k = at_power.solve(system, model)
    st = at_power.solve(system, model, control='power', k_target=st_k.k_hot,
                        power_bracket_W=(0.5*P0, 1.5*P0))
    assert st.control == 'power' and st.k_target == st_k.k_hot
    assert abs(st.power_W/P0-1.0) <= 1e-9
    assert abs(st.k_hot-st_k.k_hot) <= 1e-12
    # the returned state is the state at the returned power
    Wc = wc_of(system)
    assert abs(Wc*(st.outlet_K-st.inlet_K)/st.power_W-1.0) <= 1e-13
    assert st.record['power_W'] == st.power_W
    assert st.history[-1] <= TOL_K
    assert st.k_iso == st_k.k_iso
    # D2: brentq at relative tolerance 1e-13 (beyond the card: the root's k
    # residual, measured <= 3.4e-16 on owl)
    assert st.record['power_search']['rtol'] == 1e-13
    assert abs(st.record['power_search']['k_minus_target_at_root']) <= 2e-14


def test_power_control_asymmetric_bracket():
    """Beyond the card: a bracket whose midpoint is not the root (the card's
    0.5-1.5 P0 has its midpoint exactly at P0)."""
    P0 = 8.0e+6
    system = ex.ap_m(256)
    model = ap_m_model(P0=P0, nodes='cells')
    k8 = at_power.solve(system, model).k_hot
    st = at_power.solve(system, model, control='power', k_target=k8,
                        power_bracket_W=(0.6*P0, 1.7*P0))
    assert abs(st.power_W/P0-1.0) <= 1e-9
    assert abs(wc_of(system)*(st.outlet_K-st.inlet_K)/st.power_W-1.0) <= 1e-13
    assert abs(st.k_hot-k8) <= 2e-14


@pytest.mark.parametrize('offset', [0.0, 5.0])
def test_ss5_loop_inlet(offset):
    system = ex.ap_m(256)
    st = at_power.solve(system, ap_m_model(nodes='cells', r_T=0.5), inlet_offset_K=offset)
    Wc = wc_of(system)
    expect = (0.5*ex.P0_W/Wc+offset)/0.5
    assert abs(st.inlet_K-expect) <= 1e-12*abs(expect)
    assert st.loop_return == 0.5
    assert abs(Wc*(st.outlet_K-st.inlet_K)/ex.P0_W-1.0) <= 1e-13
    # beyond the card: the exact inlet keeps the pass count of the open inlet
    assert st.history[-1] <= TOL_K and st.iterations <= 12
    ref = ex.fv_state(system, 'cells', Wc=Wc, rho=0.5, offset=offset)
    assert abs(st.k_hot/ref['k']-1.0) <= 1e-12
    assert np.abs(st.salt_K-ref['T']).max() <= 1e-8
    assert np.abs(st.graphite_K-ref['G']).max() <= 1e-8


def test_d4_first_pass_starts_at_the_zero_power_inlet():
    """D4: the first pass starts from T = Gamma = T_in of zero power,
    offset/(1 - rho); its cross sections are a uniform production change,
    so its flux is the isothermal one and its change is known in closed
    form from phi0_iso."""
    system = ex.ap_m(256)
    st = at_power.solve(system, ap_m_model(nodes='cells', r_T=0.5), inlet_offset_K=5.0)
    t0 = 5.0/(1.0-0.5)
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)[:, None]/st.k_iso
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    prod = (nu*st.phi0_iso*dx).sum(axis=0)
    p1 = prod/prod.sum()
    _, T1, G1 = ex.thermal_field(p1, P0=ex.P0_W, Wc=wc_of(system), hA=ex.HA, gamma=ex.GAMMA,
                                 w=st.partition['weights'], rho=0.5, offset=5.0)
    first = max(float(np.abs(T1-t0).max()), float(np.abs(G1-t0).max()))
    assert abs(st.history[0]/first-1.0) <= 1e-9


def test_d4_max_iter_is_the_number_of_passes():
    system = ex.ap_m(64)
    model = ap_m_model(nodes=ex.equal_edges(4))
    n = at_power.solve(system, model).iterations
    assert n >= 3
    st = at_power.solve(system, model, max_iter=n)
    assert st.iterations == n
    with pytest.raises(ValueError, match='not converged'):
        at_power.solve(system, model, max_iter=n-1)


def test_open_inlet_ignores_r_T():
    """D3: an open thermal inlet is T_in = offset whatever r_T says."""
    system = ex.ap_m(64, False)
    st = at_power.solve(system, ap_m_model(nodes=ex.equal_edges(4), r_T=0.5),
                        inlet_offset_K=3.0)
    assert st.inlet_K == 3.0 and st.loop_return == 0.0
    Wc = wc_of(system)
    assert abs(Wc*(st.outlet_K-3.0)/ex.P0_W-1.0) <= 1e-13


def test_r_T_one_at_zero_power_is_the_isothermal_state():
    system = ex.ap_m(64)
    st = at_power.solve(system, ap_m_model(P0=0.0, nodes='cells', r_T=1.0))
    assert st.iterations == 0 and st.k_hot == st.k_iso


# --- SS-6: refusals ---------------------------------------------------------------------

def _refuse(match, *args, **kw):
    with pytest.raises(ValueError, match=match):
        at_power.solve(*args, **kw)


def test_ss6_stagnant_system_refused():
    system = fx.tS(16)
    th = fx.thermal_params(system)
    model = fb.FeedbackModel(
        fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma'], 0.0,
                        sink_conductance_W_per_K=th['Ks']),
        fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G))
    _refuse('stagnant', system, model)


@pytest.mark.parametrize('P0, offset', [(8.0e+6, 0.0), (0.0, 2.0)])
def test_ss6_loop_return_one_refused(P0, offset):
    system = ex.ap_m(64)
    _refuse(r'rho.*>= 1.*no heat leaves', system, ap_m_model(P0=P0, nodes=1, r_T=1.0),
            inlet_offset_K=offset)


def test_ss6_no_graphite_heat_removal_refused():
    system = ex.ap_m(64)
    _refuse(r'hA = 0.*gamma', system, ap_m_model(hA=0.0))
    _refuse(r'hA = 0.*gamma', system, ap_m_model(P0=0.0, hA=0.0))


def test_hA_zero_with_gamma_one_accepted():
    system = ex.ap_m(64)
    st = at_power.solve(system, ap_m_model(hA=0.0, gamma=1.0, nodes=ex.equal_edges(4)))
    assert np.array_equal(st.graphite_K, st.salt_K)
    assert abs(wc_of(system)*(st.outlet_K-st.inlet_K)/ex.P0_W-1.0) <= 1e-13


def test_ss6_negative_sigma_a_refused():
    system = ex.ap_m(64)
    ch = fb.DerivativeChannels(sigma_a_salt_per_cm_K=-1.0e-3)
    _refuse('negative sigma_a', system, fb.FeedbackModel(thermal(nodes=ex.equal_edges(4)),
                                                         ch))


def test_ss6_non_positive_production_refused():
    system = ex.ap_m(64)
    model = fb.FeedbackModel(thermal(nodes=ex.equal_edges(4)), fb.ProductionChannels(-0.1, 0.0))
    _refuse(r'(negative nu_sigma_f|non-positive production)', system, model)


def test_ss6_zero_production_refused():
    """REV-2bfc34d-02 (V3): no negative nu_sigma_f, but the group sum is
    exactly 0 (P0 = 0, offset 2 K, alpha_salt = -0.5 /K: 1e-2 - 5e-3 x 2 = 0
    in floating point)."""
    system = ex.ap_m(64)
    model = fb.FeedbackModel(thermal(P0=0.0, nodes=1), fb.ProductionChannels(-0.5, 0.0))
    _refuse('non-positive production', system, model, inlet_offset_K=2.0)


def test_ss6_loop_return_one_refused_under_power_control():
    """REV-2bfc34d-02 (V4): rho >= 1 with control='power'."""
    system = ex.ap_m(64)
    _refuse(r'rho.*>= 1.*no heat leaves', system, ap_m_model(nodes=1, r_T=1.0),
            control='power', k_target=1.0, power_bracket_W=(1.0e+6, 2.0e+6))


def test_ss6_not_converged():
    system = ex.ap_m(64)
    with pytest.raises(ValueError, match='not converged') as e:
        at_power.solve(system, ap_m_model(nodes='cells'), max_iter=2)
    assert 'passes' in str(e.value)


def test_ss6_bracket_without_sign_change():
    system = ex.ap_m(64)
    model = ap_m_model(nodes=1)
    k8 = at_power.solve(system, model).k_hot
    _refuse('no sign change', system, model, control='power', k_target=k8,
            power_bracket_W=(1.0e+6, 2.0e+6))


def test_ss6_control_arguments():
    system = ex.ap_m(64)
    model = ap_m_model(nodes=1)
    _refuse('k_target', system, model, control='power', power_bracket_W=(1.0, 2.0))
    _refuse('power_bracket_W', system, model, control='power', k_target=1.0)
    _refuse('control', system, model, control='temperature')
    _refuse('control', system, model, control=None)
    _refuse("control='power'", system, model, k_target=1.0)
    _refuse('k_target', system, model, control='power', k_target=-1.0,
            power_bracket_W=(1.0, 2.0))
    _refuse('power_bracket_W', system, model, control='power', k_target=1.0,
            power_bracket_W=(2.0, 1.0))
    _refuse('power_bracket_W', system, model, control='power', k_target=1.0,
            power_bracket_W=3.0)


@pytest.mark.parametrize('kw', [dict(inlet_offset_K=math.nan), dict(inlet_offset_K=math.inf),
                                dict(tol_K=math.inf), dict(tol_K=math.nan), dict(tol_K=0.0),
                                dict(tol_K=-1e-10),
                                dict(control='power', k_target=math.nan,
                                     power_bracket_W=(1.0, 2.0)),
                                dict(control='power', k_target=1.0,
                                     power_bracket_W=(math.nan, 2.0)),
                                dict(control='power', k_target=1.0,
                                     power_bracket_W=(1.0, math.inf)),
                                dict(max_iter=0), dict(max_iter=True), dict(max_iter=2.5)],
                         ids=lambda kw: '-'.join(f'{k}={v}' for k, v in kw.items()))
def test_ss6_non_finite_and_invalid_inputs(kw):
    system = ex.ap_m(64)
    with pytest.raises(ValueError):
        at_power.solve(system, ap_m_model(nodes=1), **kw)


def test_ss6_wrong_objects():
    system = ex.ap_m(64)
    _refuse('NoiseSystem', object(), ap_m_model())
    _refuse('FeedbackModel', system, object())


# --- SS-7 (reported) and the record -------------------------------------------------------

@pytest.mark.parametrize('P0', [1.0e+6, 5.0e+6, 8.0e+6], ids=['1MW', '5MW', '8MW'])
def test_ss7_reported_quantities_and_record(P0):
    system = ex.ap_m(512)
    st = at_power.solve(system, ap_m_model(P0=P0, nodes='cells'))
    rec = json.loads(json.dumps(st.record))
    flux = float(np.abs(st.phi0-st.phi0_iso).max()/np.abs(st.phi0_iso).max())
    assert rec['flux_change_over_max'] == flux
    # REV-2bfc34d-02 (V2): the pointwise flux change, phi matched to the
    # isothermal production under the isothermal critical nu_sigma_f
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    nu_iso = np.asarray(system.group_values('nu_sigma_f'), dtype=float)[:, None]/st.k_iso
    scale = (nu_iso*st.phi0_iso*dx).sum()/(nu_iso*st.phi0*dx).sum()
    pointwise = float(np.abs(st.phi0*scale/st.phi0_iso-1.0).max())
    assert abs(rec['flux_change_pointwise']/pointwise-1.0) <= 1e-9
    assert abs(scale-1.0) > 1e-6        # the production match is not trivial here
    assert rec['k_hot'] == st.k_hot and rec['k_iso'] == st.k_iso
    assert rec['k_hot_over_k_iso_minus_1'] == st.k_hot/st.k_iso-1.0
    assert rec['iterations'] == st.iterations and rec['history_K'] == list(st.history)
    assert rec['salt_K'] == st.salt_K.tolist() and rec['graphite_K'] == st.graphite_K.tolist()
    assert rec['outlet_K'] == st.outlet_K and rec['inlet_K'] == st.inlet_K
    assert rec['power_W'] == P0 and rec['control'] == 'k'
    assert abs(rec['checks']['sum_p_minus_1']) <= 1e-13
    assert abs(rec['checks']['salt_heat_out_over_P0_minus_1']) <= 1e-13
    assert rec['checks']['graphite_balance_rel'] <= 1e-12
    for a in (st.phi0, st.nu_crit, st.salt_K):
        assert not a.flags.writeable
    print(f'SS-7 P0={P0:.0e} W: flux change {flux:.6e}, pointwise '
          f'{rec["flux_change_pointwise"]:.6e}, k_hot/k_iso-1 '
          f'{rec["k_hot_over_k_iso_minus_1"]:.6e}, T_out {st.outlet_K:.6f} K, '
          f'max Gamma {float(st.graphite_K.max()):.6f} K, iterations {st.iterations}')
