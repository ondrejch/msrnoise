"""Card TASK-20261201-01 R4a2: the thermal window of feedback.ThermalModel
(``window_cm``; D2), with the separate heat transport of TASK-20261027-03
P7 (``heat_speed_cm_s``, ``heat_loop_time_s``).

References are the test author's: hand values from D2, the energy balance
of D3's rows (owner ruling 2026-12-01: CA2-3 judges the balance including
the stored heat omega (M_f sum w T + M_g sum w Gamma), bound 1e-10), and
the dense closed-loop solve of ``tests/cell_feedback_ref.py`` with the
window's node map (cells below a in node 0, above b in the last node) and
card R4a2f's attachment (OQ-14 (a)): an attached cell's whole fission
power goes to its end node's salt, none to graphite, its graphite channel
is zero and its salt channel reads the end node's T. The mesh convergence,
the jump reference and the energy rows of R4a2f are in
``tests/test_feedback_window_mesh.py``.

* CA2-0  window None: the CA1-0 digests (tests/test_noise_sim_cells.py,
         base 6527d2ca) cover every default array and record; here, no
         window key in describe() or the derived record.
* CA2-1  window (0, L) with the heat option equals the heat option alone,
         every array bit for bit (dtype included), records differing by the
         added keys only: the P7a1 two-speed fixture tN1 (16 cells, u_h =
         25 cm/s, tau_h = 3.25 s), tN2 on 12 cells (cell widths whose sum
         is not L in floating point) and the TS-1-F CellSystem; nodes 1,
         'cells' and edges; kernel routes A and B, thermal_block,
         augmented_block, thermal_omega_res, reactivity_coefficients.
* CA2-2  by hand on TS-1-F (40 cells of 2 cm) with the window (22, 50)
         (11 cells below, one of them fissile; 15 above, five fissile):
         Wc = M_f u_h/28, the node weights, flow rates, tau_L, the node map
         with the attached cells, n_T, the derived record (window length,
         attached counts, attached power fractions, node power fractions)
         and thermal_omega_res = sqrt(2 eps u_h^2/(dx_max 28)); nodes
         'cells' and edges (22, 30, 40, 50).
* CA2-3  energy: omega = 1e-8 rad/s, r_T = 0, every alpha 0.0, a unit
         relative fission mode over the slab: Wc dT_out + i omega sum_j w_j
         (M_f T_j + M_g Gamma_j) = P0 p within 1e-10 relative, p the whole
         slab's fission power fraction computed here from the states, Wc
         by hand (TS-1-F and tN1, nodes 'cells' and edges, both routes).
         Without the storage term the balance is off by about 3e-7
         (reported in the implementer's notes; checked here > 1e-8).
* CA2-4  uniform-dT reactivity with a window (amended by R4a2f, CF-5): the
         salt alpha within 1e-8 (and the central difference's exact
         alpha/(1 - alpha^2) within 1e-9), k0 = 1; the graphite alpha with
         cells attached is the window's part, within 1e-7 of the test
         author's masked central difference and strictly between alpha_g
         and 0; with no window or (0, L) both alphas as in R4a2.
* CA2-5  refusals: no heat option; a window or node edge off a cell face;
         b > L, a < 0, a >= b, non-finite, bool, wrong length; node edges
         not from a to b; a stagnant system, an open inlet, decay heat,
         time_domain, at_power.
* extra  the windowed kernel (nonzero alphas, two speeds) against the dense
         reference (R4a2f's attachment) within 10 kappa_1 eps, route B
         within 1e-10; the reference with R4a2's attachment, or with the
         attached cells' salt channel removed, is far outside that bound;
         the plant's residence sum checked against heat_loop_time_s with a
         window.
* CF-6   (R4a2f, CA2-2 amended) by hand on TS-1-F and tN1, nodes 'cells' and
         edges: the coupling rows (attached cells at P0/(w_end M_f) in the
         end node's salt, graphite 0), B_T (no graphite entry in an attached
         cell's rows, its salt column the end node's), the record's direct
         power e (graphite: window cells only), the thermal rows' direct
         terms, power_input_attached and the three new record keys; no new
         key without a window. CA2-1's DERIVED_KEYS gain attached_deposit,
         graphite_channel and cells_with_graphite.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

import cell_feedback_ref as X
import feedback_exact as fx
import test_noise_sim_cells as C
from msrnoise import feedback as fb
from msrnoise import noise_sim as ns

EPS = X.EPS
CARD = 'TASK-20261201-01'
WIN = (22.0, 50.0)                # TS-1-F window: W = 28 cm
W_LEN = 28.0
U_H = 3.5                         # cm/s, heat speed on TS-1-F (W/8 s)
TAU_H = 16.73                     # s, heat loop on TS-1-F (precursor loop 10 s)
EDGES_W = (22.0, 30.0, 40.0, 50.0)
MF, MG, HA, GAM, P0 = 2.0e+6, 6.444e+6, 3.6e+4, 0.934, 8.0e+6
WINDOW_KEYS = ('window_cm', 'window_attachment')
DERIVED_KEYS = ('window_cm', 'window_length_cm', 'cells_attached_below',
                'cells_attached_above', 'power_fraction_attached_below',
                'power_fraction_attached_above', 'attachment',
                # card R4a2f (design item 4)
                'attached_deposit', 'graphite_channel', 'cells_with_graphite')
ATTACHED_DEPOSIT = 'salt: the whole fission power, no graphite share'
GRAPHITE_CHANNEL = 'window cells only'


def tm(*, nodes='cells', window=WIN, u_h=U_H, tau_h=TAU_H, r_T=0.9, P=P0, plant=None,
       Mf=MF) -> fb.ThermalModel:
    kw = {} if u_h is None else dict(heat_speed_cm_s=u_h, heat_loop_time_s=tau_h)
    if window is not None:
        kw['window_cm'] = window
    return fb.ThermalModel(power_W=P, salt_heat_capacity_J_per_K=Mf,
                           graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                           salt_power_fraction=GAM, loop_return_fraction_T=r_T, nodes=nodes,
                           plant=plant, **kw)


def model(th, alpha=(C.TH['alpha_s'], C.TH['alpha_g'])) -> fb.FeedbackModel:
    return fb.FeedbackModel(th, fb.ProductionChannels(*alpha))


def ts1f():
    return C.csys('TS-1-F')


# ===========================================================================
# CA2-0: no window, no keys
# ===========================================================================

def test_ca20_no_window_keys_by_default():
    th = tm(window=None)
    assert th.window_cm is None
    d = th.describe()
    assert not any(k in d for k in WINDOW_KEYS)
    for s in (ts1f(), fx.system_by_key(('tN1', 16))):
        rec = fb.thermal_block(s, model(th), 0.5)['record']['derived']
        assert not any(k in rec for k in DERIVED_KEYS)
    assert 'window_cm' not in tm(window=None, u_h=None).describe()
    with pytest.raises(TypeError):
        fb.ThermalModel(P0, MF, MG, HA, GAM, 0.9, None, 'cells', None, None, None, WIN)


# ===========================================================================
# CA2-1: (0, L) is the heat option alone, bit for bit
# ===========================================================================

def _digest(a) -> tuple:
    if hasattr(a, 'toarray'):
        a = a.toarray()
    a = np.asarray(a)
    return (str(a.dtype), a.shape, a.tobytes())


def _strip(rec, keys):
    """A record without the window's keys and the environment (any depth)."""
    if isinstance(rec, dict):
        return {k: _strip(v, keys) for k, v in rec.items()
                if k not in keys and k != 'environment'}
    if isinstance(rec, (list, tuple)):
        return [_strip(v, keys) for v in rec]
    return rec


IDENTITY = {
    'tN1': (lambda: fx.system_by_key(('tN1', 16)), 25.0, 3.25, (0.0, 25.0, 62.5, 100.0)),
    'tN2-12': (lambda: fx.flowing_fixture('tN2', 12), 25.0, 3.25, (0.0, 25.0, 50.0, 100.0)),
    'TS-1-F': (ts1f, U_H, TAU_H, (0.0, 22.0, 50.0, 80.0)),
}


@pytest.mark.parametrize('key', sorted(IDENTITY))
@pytest.mark.parametrize('nodes', [1, 'cells', 'edges'])
def test_ca21_full_window_is_the_heat_option_bitwise(key, nodes):
    make, u_h, tau_h, edges = IDENTITY[key]
    s = make()
    if nodes == 'edges':
        if edges is None:
            pytest.skip('no edge set on this mesh')
        nodes = edges
    L = float(s.mesh.length)
    base = model(tm(nodes=nodes, window=None, u_h=u_h, tau_h=tau_h))
    full = model(tm(nodes=nodes, window=(0.0, L), u_h=u_h, tau_h=tau_h))
    if s.G == 1:
        modes = list(fx.fixture_modes(s))
        dets = fx.fixture_detectors(s)
    else:
        modes = list(fx.fixture_modes(s)) if isinstance(s, ns.NoiseSystem) else \
            C.ca12_modes(C.ref_system('TS-1-F'))[0][:-1]
        dets = fx.fixture_detectors(s) if isinstance(s, ns.NoiseSystem) else C.ca12_detectors()[0]
    modes = list(modes)+[fb.inlet_temperature_mode('T_in')]
    om = (1e-3, 0.1, 1.0, 1e2)
    for route in ('augmented', 'loop'):
        a = fb.kernel(s, base, modes, dets, om, route=route, return_states=True)
        b = fb.kernel(s, full, modes, dets, om, route=route, return_states=True)
        for f, v in a.items():
            if isinstance(v, np.ndarray):
                assert _digest(b[f]) == _digest(v), (route, f)
        assert _strip(b['record'], WINDOW_KEYS+DERIVED_KEYS) == _strip(a['record'], ())
        assert b['thermal_omega_res'] == a['thermal_omega_res']
    ta, tb = fb.thermal_block(s, base, 0.5), fb.thermal_block(s, full, 0.5)
    for f in ('matrix', 'power_input', 'inlet_input', 'node_of_cell'):
        assert _digest(tb[f]) == _digest(ta[f]), f
    derived_a, derived_b = ta['record']['derived'], tb['record']['derived']
    assert set(derived_b)-set(derived_a) == set(DERIVED_KEYS)
    assert derived_b['cells_attached_below'] == derived_b['cells_attached_above'] == 0
    assert derived_b['power_fraction_attached_below'] == 0.0
    assert derived_b['power_fraction_attached_above'] == 0.0
    assert set(full.thermal.describe())-set(base.thermal.describe()) == set(WINDOW_KEYS)
    aa, ab = fb.augmented_block(s, base, 0.5, modes), fb.augmented_block(s, full, 0.5, modes)
    for f in ('matrix', 'A', 'B_T', 'coupling', 'T', 'power_map', 'rhs'):
        assert _digest(ab[f]) == _digest(aa[f]), f
    assert fb.thermal_omega_res(s, full) == fb.thermal_omega_res(s, base)
    ra, rb = fb.reactivity_coefficients(s, base), fb.reactivity_coefficients(s, full)
    assert (rb['alpha_salt_per_K'], rb['alpha_graphite_per_K'], rb['k0']) == (
        ra['alpha_salt_per_K'], ra['alpha_graphite_per_K'], ra['k0'])


def test_ca21_mesh_sum_differs_from_length():
    """The tN2-12 mesh of CA2-1 is the one where the cell widths do not sum
    to L in floating point (so weights over b - a differ from weights over
    the summed lengths)."""
    m = fx.flowing_fixture('tN2', 12).mesh
    assert np.cumsum(m.cell_widths)[-1] != m.length
    assert m.cell_widths.sum() != m.length


# ===========================================================================
# CA2-2: by hand
# ===========================================================================

def _phi_power(key='TS-1-F'):
    """Per-cell steady fission power fraction of a fixture, from the test
    author's arrays: nu/k phi0 dx / sum."""
    sd = C.ref_system(key)
    p = (np.asarray(sd['ns'])*sd['phi0']*sd['w']).sum(axis=0)
    return p/p.sum()


@pytest.mark.parametrize('nodes', ['cells', 'edges'])
def test_ca22_window_by_hand(nodes):
    s = ts1f()
    nd = EDGES_W if nodes == 'edges' else 'cells'
    th = tm(nodes=nd)
    fm = model(th)
    tb = fb.thermal_block(s, fm, 0.5)
    d = tb['record']['derived']
    # the node map: cells 0..10 below (attached to node 0), 11..24 inside, 25..39 above
    node = tb['node_of_cell']
    if nodes == 'cells':
        want_node = np.concatenate([np.zeros(11), np.arange(14), np.full(15, 13)])
        lengths = np.full(14, 2.0)
    else:
        want_node = np.concatenate([np.zeros(11), np.zeros(4), np.full(5, 1), np.full(5, 2),
                                    np.full(15, 2)])
        lengths = np.array([8.0, 10.0, 10.0])
    assert np.array_equal(node, want_node.astype(node.dtype))
    nT = lengths.size
    assert d['n_nodes'] == nT
    w = lengths/W_LEN
    assert np.allclose(d['node_weights'], w, rtol=1e-15, atol=0)
    assert np.allclose(d['node_lengths_cm'], lengths, rtol=1e-15, atol=0)
    assert d['node_edges_cm'] == (list(np.arange(22.0, 51.0, 2.0)) if nodes == 'cells'
                                  else list(EDGES_W))
    Wc = MF*U_H/W_LEN                     # one floating expression: exact
    assert d['Wc_W_per_K'] == Wc
    assert np.allclose(d['rates_per_s']['flow'], Wc/(w*MF), rtol=1e-15, atol=0)
    assert d['loop']['tau_L_s'] == TAU_H and d['loop']['r_T'] == 0.9
    assert d['heat_loop_time_s'] == TAU_H and d['precursor_loop_time_s'] == C.TAU
    assert d['steady_core_rise_K'] == pytest.approx(P0/Wc, rel=1e-15)
    # the window record
    assert d['window_cm'] == list(WIN) and d['window_length_cm'] == W_LEN
    assert d['cells_attached_below'] == 11 and d['cells_attached_above'] == 15
    pw = _phi_power()
    below, above = pw[:11].sum(), pw[25:].sum()
    assert below > 0.01 and above > 2*below                      # asymmetric, both fissile
    assert d['power_fraction_attached_below'] == pytest.approx(below, rel=1e-13)
    assert d['power_fraction_attached_above'] == pytest.approx(above, rel=1e-13)
    npf = np.array([pw[want_node == j].sum() for j in range(nT)])
    assert np.allclose(d['node_power_fraction'], npf, rtol=1e-13, atol=0)
    assert sum(d['node_power_fraction']) == pytest.approx(1.0, rel=1e-14)
    assert 'attached to node 0' in d['attachment']
    # inputs: the thermal model's description
    inp = tb['record']['inputs']['thermal']
    assert inp['window_cm'] == list(WIN) and 'attached' in inp['window_attachment']
    # D7 omega_T from b - a and the largest node length
    res = fb.thermal_omega_res(s, fm)
    dxm = lengths.max()
    assert res['length_cm'] == W_LEN and res['dx_max_cm'] == dxm and res['u_cm_s'] == U_H
    assert res['omega_T_rad_s'] == pytest.approx(np.sqrt(2.0*2e-2*U_H**2/(dxm*W_LEN)),
                                                 rel=1e-15)
    k = fb.kernel(s, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)], (1.0,))
    assert k['thermal_omega_res'] == res
    # the thermal rows: inlet entry and the rate-form flow rate of node 0
    assert tb['inlet_input'][0] == pytest.approx(Wc/(w[0]*MF), rel=1e-15)
    T = tb['matrix'].toarray()
    assert T[0, nT-1] == pytest.approx(-Wc/(w[0]*MF)*0.9*np.exp(-0.5j*TAU_H), rel=1e-14)
    pin = tb['power_input']
    assert np.allclose(np.diag(pin[:nT]), GAM*P0/(w*MF), rtol=1e-15, atol=0)
    assert np.allclose(np.diag(pin[nT:]), (1-GAM)*P0/(w*MG), rtol=1e-15, atol=0)


def test_ca22_window_on_a_noise_system():
    """tN1 (100 cm, 16 cells of 6.25 cm) with the window (12.5, 75): Wc =
    M_f u_h/62.5, attached 2 below and 4 above, weights over the window."""
    s = fx.system_by_key(('tN1', 16))
    th = tm(nodes='cells', window=(12.5, 75.0), u_h=25.0, tau_h=3.25)
    d = fb.thermal_block(s, model(th), 0.5)['record']['derived']
    assert d['Wc_W_per_K'] == MF*25.0/62.5
    assert d['n_nodes'] == 10 and d['cells_attached_below'] == 2
    assert d['cells_attached_above'] == 4
    assert np.allclose(d['node_weights'], np.full(10, 0.1), rtol=1e-15, atol=0)
    phi = np.asarray(s.phi0)[0]
    pw = phi/phi.sum()
    assert d['power_fraction_attached_below'] == pytest.approx(pw[:2].sum(), rel=1e-13)
    assert d['power_fraction_attached_above'] == pytest.approx(pw[12:].sum(), rel=1e-13)
    res = fb.thermal_omega_res(s, model(th))
    assert res['omega_T_rad_s'] == pytest.approx(np.sqrt(2.0*2e-2*25.0**2/(6.25*62.5)),
                                                 rel=1e-15)


# ===========================================================================
# CA2-3: energy with storage
# ===========================================================================

ENERGY = {
    'TS-1-F': (ts1f, WIN, U_H, TAU_H, EDGES_W),
    'tN1': (lambda: fx.system_by_key(('tN1', 16)), (12.5, 75.0), 25.0, 3.25,
            (12.5, 37.5, 75.0)),
}


def _nu_cells(key, s):
    if key == 'TS-1-F':
        return np.asarray(C.ref_system('TS-1-F')['ns'])
    nu = np.atleast_1d(np.asarray(s.medium['nu_sigma_f'], dtype=float))
    return np.repeat(nu.reshape(s.G, 1), s.n, axis=1)


@pytest.mark.parametrize('force', [False, True], ids=['zero', 'augmented'])
@pytest.mark.parametrize('nodes', ['cells', 'edges'])
@pytest.mark.parametrize('key', sorted(ENERGY))
def test_ca23_energy_balance_with_storage(key, nodes, force):
    make, win, u_h, tau_h, edges = ENERGY[key]
    s = make()
    nd = edges if nodes == 'edges' else 'cells'
    th = tm(nodes=nd, window=win, u_h=u_h, tau_h=tau_h, r_T=0.0)
    fm = model(th, alpha=(0.0, 0.0))
    mode = ns.fission_mode('P', groups=tuple([1.0]*s.G))
    om = 1e-8
    k = fb.kernel(s, fm, [mode], [ns.Detector('d', groups=0)], (om,), return_states=True,
                  _force_augmented=force)
    G, n = s.G, s.n
    w = np.asarray(s.mesh.cell_widths, dtype=float)
    nu = _nu_cells(key, s)
    phi0 = np.asarray(s.phi0)
    Pi0 = float((nu*phi0*w).sum())
    dphi = k['states'][0, 0, :G*n].reshape(G, n)
    p = complex((nu*dphi*w).sum()/Pi0 + (nu*phi0*w).sum()/Pi0)        # neutron + direct
    nm = X.node_map(w, np.arange(win[0], win[1]+1e-9, w[0]) if nodes == 'cells' else edges,
                    win)
    wt = nm['weights']
    assert k['dT_salt'].shape[-1] == wt.size
    Wc = MF*u_h/(win[1]-win[0])
    T, Gm = k['dT_salt'][0, 0], k['dT_graphite'][0, 0]
    store = 1j*om*(MF*(wt*T).sum()+MG*(wt*Gm).sum())
    lhs = Wc*k['dT_outlet'][0, 0]+store
    assert abs(lhs-P0*p) <= 1e-10*abs(P0*p), abs(lhs-P0*p)/abs(P0*p)
    assert abs(Wc*k['dT_outlet'][0, 0]-P0*p) > 1e-8*abs(P0*p)        # storage is resolved
    assert abs(k['power'][0, 0]/p-1.0) <= 1e-10                       # every watt deposited


# ===========================================================================
# CA2-4 (amended by R4a2f CF-5 where cells are attached): reactivity
# ===========================================================================

def masked_graphite_alpha_ts1f(window, alpha_g) -> float:
    """The test author's central difference of surrogate.lambda_mode k on
    TS-1-F's own arrays (C.arrays) with the graphite production derivative
    alpha_g nu_sigma_f applied only in the cells inside the window (own
    mask from the faces), rho(dT) = 1 - k(0)/k(dT): alpha = k0 (1/k(-1) -
    1/k(+1))/2."""
    from msrnoise import surrogate as sg
    a = C.arrays('TS-1-F')
    fam, r, faces = C.FIXTURES['TS-1-F'][1:]
    ia, ib = X.window_faces(a['w'], window)
    mask = np.zeros(a['w'].size)
    mask[ia:ib] = 1.0
    nu = a['nu_sigma_f']

    def k_of(nf):
        return float(sg.lambda_mode(C.mesh_of(a['w']), a['D'], a['v'], a['sigma_a'], nf,
                                    [dict(p) for p in fam], u=C.U, scatter=a['scatter'],
                                    chi_prompt=a['chi_prompt'], groups=2, left=faces[0],
                                    right=faces[1], loop_time_s=C.TAU, return_fraction=r).k)
    k0 = k_of(nu)
    kp, km = k_of(nu+alpha_g*nu*mask[None, :]), k_of(nu-alpha_g*nu*mask[None, :])
    return k0*(1.0/km-1.0/kp)/2.0


@pytest.mark.parametrize('nodes', ['cells', EDGES_W], ids=['cells', 'edges'])
def test_ca24_uniform_dT_reactivity_with_window(nodes):
    """Salt: alpha_s within 1e-8 (and alpha_s/(1 - alpha_s^2) within 1e-9);
    graphite (R4a2f, CF-5): the window's part only, within 1e-7 of the test
    author's masked central difference and strictly between alpha_g and 0."""
    s = ts1f()
    a = (C.TH['alpha_s'], C.TH['alpha_g'])
    rc = fb.reactivity_coefficients(s, model(tm(nodes=nodes), a))
    al = a[0]
    assert abs(rc['alpha_salt_per_K']-al) <= 1e-8*abs(al)
    assert abs(rc['alpha_salt_per_K']-al/(1.0-al*al)) <= 1e-9*abs(al)
    ag = rc['alpha_graphite_per_K']
    want = masked_graphite_alpha_ts1f(WIN, a[1])
    assert abs(ag-want) <= 1e-7*abs(want), (ag, want)
    assert a[1] < ag < 0.0 and abs(ag-a[1]) > 1e-2*abs(a[1])
    assert abs(rc['k0']-1.0) <= 1e-12
    assert rc['record']['inputs']['thermal']['window_cm'] == list(WIN)
    assert 'window' in rc['method']


@pytest.mark.parametrize('window', [None, (0.0, 80.0)], ids=['none', 'full'])
def test_ca24_no_attached_cells_reactivity_unchanged(window):
    """With no window or (0, L) each alpha within 1e-8 (and the central
    difference's alpha/(1 - alpha^2) within 1e-9), as in R4a2."""
    s = ts1f()
    a = (C.TH['alpha_s'], C.TH['alpha_g'])
    rc = fb.reactivity_coefficients(s, model(tm(nodes='cells', window=window), a))
    for name, al in zip(('alpha_salt_per_K', 'alpha_graphite_per_K'), a):
        assert abs(rc[name]-al) <= 1e-8*abs(al)
        assert abs(rc[name]-al/(1.0-al*al)) <= 1e-9*abs(al)
    assert 'window' not in rc['method']


# ===========================================================================
# CA2-5: refusals
# ===========================================================================

@pytest.mark.parametrize('win', [(-1.0, 50.0), (50.0, 22.0), (22.0, 22.0), (np.nan, 50.0),
                                 (22.0, np.inf), (True, 50.0), (22.0,), (22.0, 30.0, 50.0),
                                 '22,50', 22.0, (22.0, 1j)])
def test_ca25_window_value_refused(win):
    with pytest.raises(ValueError):
        tm(window=win)


def test_ca25_window_needs_heat_option():
    with pytest.raises(ValueError, match='heat_speed_cm_s') as e:
        tm(window=WIN, u_h=None)
    assert CARD in str(e.value)


@pytest.mark.parametrize('win, nodes, what', [
    ((23.0, 50.0), 'cells', 'not on a cell face'),
    ((22.0, 51.0), 1, 'not on a cell face'),
    ((22.0, 90.0), 'cells', '<= L = 80.0'),
    ((22.0, 80.0+1e-9), 'cells', '<= L = 80.0'),
    ((22.0, 80.0+1e-11), 'cells', '<= L = 80.0'),       # within the face tolerance, beyond L
    ((22.0, 50.0), (20.0, 30.0, 50.0), 'window start'),
    ((22.0, 50.0), (22.0, 30.0, 52.0), 'end'),
    ((22.0, 50.0), (22.0, 30.0, 48.0), 'end'),
    ((22.0, 50.0), (22.0, 31.0, 50.0), 'not on a cell face'),
    ((22.0, 50.0), (22.0, 30.0, 30.0, 50.0), 'increasing'),
])
def test_ca25_window_refused_against_the_system(win, nodes, what):
    s = ts1f()
    if what == 'increasing':                   # refused by the node spec itself
        with pytest.raises(ValueError, match=what):
            tm(nodes=nodes, window=win)
        return
    fm = model(tm(nodes=nodes, window=win))
    for fn in (lambda: fb.thermal_block(s, fm, 1.0), lambda: fb.thermal_omega_res(s, fm),
               lambda: fb.kernel(s, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)],
                                 (1.0,))):
        with pytest.raises(ValueError, match=what):
            fn()


def test_ca25_window_edges_within_tolerance_snap():
    """An edge within NODE_EDGE_RTOL L of a face is that face."""
    s = ts1f()
    d = fb.thermal_block(s, model(tm(window=(22.0+1e-13, 50.0-1e-13))), 1.0)['record']['derived']
    assert d['cells_attached_below'] == 11 and d['n_nodes'] == 14


def test_ca25_heat_option_refusals_apply():
    from msrnoise import at_power, decay_heat as dh, time_domain as td
    th = tm(nodes='cells', window=(12.5, 75.0), u_h=25.0, tau_h=3.25)
    fm = model(th)
    for key in (('tS', 16), ('tO', 16)):
        s = fx.system_by_key(key)
        with pytest.raises(ValueError, match='heat transport'):
            fb.thermal_block(s, fm, 1.0)
        with pytest.raises(ValueError, match='heat transport'):
            fb.kernel(s, fm, [ns.absorption_mode('a')], [ns.Detector('d')], (1.0,))
    s = fx.system_by_key(('tN1', 16))
    with pytest.raises(ValueError):
        fb.FeedbackModel(th, fb.ProductionChannels(-1e-5, 0.0),
                         decay_heat=dh.DecayHeat((dh.HeatFamily('f1', 0.0053, 0.041,
                                                                'fixed'),)))
    with pytest.raises(ValueError, match='TASK-20261027-03 P7'):
        td.from_noise_system(s, base='fv_critical', feedback=fm)
    with pytest.raises(ValueError, match='TASK-20261027-03 P7'):
        at_power.solve(s, fm)
    with pytest.raises(ValueError):
        td.from_noise_system(s, base='fv_critical',
                             feedback=model(tm(nodes='cells', window=(0.0, 100.0), u_h=25.0,
                                               tau_h=3.25)))


# ===========================================================================
# extra: the windowed kernel against the dense reference; the plant
# ===========================================================================

@pytest.mark.parametrize('nodes', ['cells', 'edges'])
def test_window_kernel_against_dense_reference(nodes):
    """Route A with the window, two speeds and nonzero alphas against the
    extended-precision dense solve within 10 kappa_1 eps; route B within
    1e-10. The attached cells' power and channels are in the reference."""
    s = ts1f()
    sd = C.ref_system('TS-1-F')
    edges = EDGES_W if nodes == 'edges' else tuple(np.arange(22.0, 51.0, 2.0))
    th = C.ref_thermal(edges=edges, u_h=U_H, tau=TAU_H, window=WIN)
    th.update(Mf=MF, Mg=MG, hA=HA, gamma=GAM, P0=P0, r_T=0.9)
    fm = model(tm(nodes=EDGES_W if nodes == 'edges' else 'cells'))
    modes, mspecs = C.ca12_modes(sd)
    dets, dspecs = C.ca12_detectors()
    kA = fb.kernel(s, fm, modes, dets, C.OMEGAS, return_states=True)
    kB = fb.kernel(s, fm, modes, dets, C.OMEGAS, route='loop')
    for f, om in enumerate(C.OMEGAS):
        aug = X.augmented(sd, th, om)
        bound = X.C_KAPPA*X.kappa_1(aug['Z'])*EPS
        assert bound < 1e-6
        for m, spec in enumerate(mspecs):
            r, dmj = X.augmented_rhs(sd, th, aug, spec)
            z = X.solve_hp(aug['Z'], r)
            o = X.outputs(sd, th, aug, z, dmj, dspecs)
            for name, e in (('state', C.rel(kA['states'][f, m], z)),
                            ('K', C.rel(kA['K'][f, :, m], o['K'])),
                            ('T', C.rel(kA['dT_salt'][f, m], o['dT_salt'])),
                            ('Gamma', C.rel(kA['dT_graphite'][f, m], o['dT_graphite'])),
                            ('power', C.rel(kA['power'][f, m], o['power']))):
                assert e <= bound, (om, modes[m].name, name, e, bound)
            assert C.rel(kB['K'][f, :, m], kA['K'][f, :, m]) <= 1e-10
            assert C.rel(kB['dT_salt'][f, m], kA['dT_salt'][f, m]) <= 1e-10


def test_window_reference_sees_the_attachment():
    """Not vacuous: the reference with R4a2's attachment (the attached cells
    split by gamma, both channels reading the end node) or with the attached
    cells' salt channel removed is far outside the bound the kernel meets."""
    s = ts1f()
    sd = C.ref_system('TS-1-F')
    th = C.ref_thermal(edges=EDGES_W, u_h=U_H, tau=TAU_H, window=WIN)
    th.update(Mf=MF, Mg=MG, hA=HA, gamma=GAM, P0=P0, r_T=0.9)
    fm = model(tm(nodes=EDGES_W))
    modes, mspecs = C.ca12_modes(sd)
    dets, _ = C.ca12_detectors()
    kA = fb.kernel(s, fm, modes, dets, (1e-2,), return_states=True)
    aug = X.augmented(sd, th, 1e-2)
    bound = X.C_KAPPA*X.kappa_1(aug['Z'])*EPS
    r, _ = X.augmented_rhs(sd, th, aug, mspecs[1])
    assert C.rel(kA['states'][0, 1], X.solve_hp(aug['Z'], r)) <= bound
    # R4a2's rule (the superseded attachment)
    old = X.augmented(sd, th, 1e-2, attachment='r4a2')
    r_old, _ = X.augmented_rhs(sd, th, old, mspecs[1])
    assert C.rel(kA['states'][0, 1], X.solve_hp(old['Z'], r_old)) > 1e3*bound
    # the attached cells' salt channel removed
    aug0 = X.augmented(sd, th, 1e-2)
    N, nT = aug0['N'], aug0['nT']
    nm = aug0['nm']
    for j in range(nT):
        sel = ((nm['node'] == j) & ~nm['inside']).astype(float)
        b, _ = X.fission_rhs(sd, th['alpha_s']*np.asarray(sd['ns'])*sel[None, :])
        aug0['Z'][:N, N+j] += b
    z0 = X.solve_hp(aug0['Z'], r)
    assert C.rel(kA['states'][0, 1], z0) > 1e3*bound


# ===========================================================================
# CF-6 (card R4a2f; CA2-2 amended): the attachment by hand
# ===========================================================================

CF6 = {
    # key: (system, window, u_h, tau_h, edges inside the window)
    'TS-1-F': (ts1f, WIN, U_H, TAU_H, EDGES_W),
    'tN1': (lambda: fx.system_by_key(('tN1', 16)), (12.5, 75.0), 25.0, 3.25,
            (12.5, 37.5, 75.0)),
}


def _nu_phi(s):
    """(nu (G, n) critical, phi0 (G, n)) of a system, from its public values."""
    phi0 = np.asarray(s.phi0, dtype=float)
    if isinstance(s, ns.CellSystem):
        return np.asarray(s.cell_values('nu_sigma_f'), dtype=float), phi0
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    return np.repeat(nu[:, None], s.n, axis=1), phi0


def _close(got, want, rtol=1e-15) -> bool:
    got, want = np.asarray(got), np.asarray(want)
    return bool(np.all(np.abs(got-want) <= rtol*np.abs(want)))


@pytest.mark.parametrize('nodes', ['cells', 'edges'])
@pytest.mark.parametrize('key', sorted(CF6))
def test_cf6_attachment_by_hand(key, nodes):
    """Each attached cell's power is deposited in its end node's salt at
    P0/(w_end M_f) per unit power fraction and nothing in graphite (the
    coupling rows); B_T's graphite columns are zero in the attached cells'
    rows and their salt column is the end node's; the direct power e of
    the record (graphite: window cells only), the thermal rows' direct terms
    (window cells split by gamma, the attached salt part in the end node's
    salt), power_input_attached and the new record keys equal the hand
    values (exact where one floating expression, else 1e-15 relative)."""
    make, win, u_h, tau_h, edges = CF6[key]
    s = make()
    nd = edges if nodes == 'edges' else 'cells'
    a_s, a_g = C.TH['alpha_s'], C.TH['alpha_g']
    fm = model(tm(nodes=nd, window=win, u_h=u_h, tau_h=tau_h), (a_s, a_g))
    om = 0.5
    ab = fb.augmented_block(s, fm, om)
    tb = fb.thermal_block(s, fm, om)
    d = tb['record']['derived']
    G, n = s.G, s.n
    N, nT = ab['n_state'], ab['n_nodes']
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    ia, ib = X.window_faces(dx, win)
    assert d['cells_attached_below'] == ia and d['cells_attached_above'] == n-ib
    inside = np.zeros(n, dtype=bool)
    inside[ia:ib] = True
    node = np.asarray(tb['node_of_cell'])
    assert np.all(node[:ia] == 0) and np.all(node[ib:] == nT-1)
    w = np.asarray(d['node_weights'], dtype=float)
    nu, phi0 = _nu_phi(s)
    Pi0 = float(d['Pi0'])
    assert Pi0 == pytest.approx(float((nu*phi0*dx).sum()), rel=1e-14)
    # coupling (2 n_T x N): -rate x nu dx/Pi0 on the phi columns
    cp = ab['coupling'].toarray()
    want = np.zeros((2*nT, N))
    for g in range(G):
        for i in range(n):
            j = node[i]
            v = nu[g, i]*dx[i]/Pi0
            if inside[i]:
                want[j, g*n+i] = -(GAM*P0/(w[j]*MF))*v
                want[nT+j, g*n+i] = -((1.0-GAM)*P0/(w[j]*MG))*v
            else:
                want[j, g*n+i] = -(P0/(w[j]*MF))*v
    att_cols = np.concatenate([g*n+np.flatnonzero(~inside) for g in range(G)])
    fissile_att = att_cols[want[0, att_cols] != 0.0].size+att_cols[want[nT-1, att_cols] != 0.0].size
    assert fissile_att > 0                                   # attached fissile cells exist
    assert np.all(cp[nT:, att_cols] == 0.0)                  # graphite rate 0 (exact)
    assert _close(cp, want) and np.all((cp == 0) == (want == 0))
    # B_T (N x 2 n_T): attached rows have no graphite entry; their salt entry is the end node's
    BT = ab['B_T'].toarray()
    rows_of = lambda i: np.arange(G+s.C)*n+i                 # noqa: E731
    for i in np.flatnonzero(~inside):
        r_ = rows_of(i)
        assert np.all(BT[np.ix_(r_, np.arange(nT, 2*nT))] == 0.0), i
        others = [j for j in range(nT) if j != node[i]]
        assert np.all(BT[np.ix_(r_, others)] == 0.0), i
    # a window cell's B_T row: salt and graphite in its own node, ratio alpha_g/alpha_s
    for i in np.flatnonzero(inside & (nu.sum(axis=0) > 0))[:3]:
        r_ = rows_of(i)
        bs, bg = BT[r_, node[i]], BT[r_, nT+node[i]]
        assert np.any(bs != 0) and np.allclose(bg, bs*(a_g/a_s), rtol=1e-14, atol=0)
    # an attached fissile cell's salt entry equals a window cell's form (same arrays)
    for i in np.flatnonzero(~inside & (nu.sum(axis=0) > 0)):
        assert np.any(BT[rows_of(i), node[i]] != 0.0), i
    # e: the direct power fraction per K of the record
    pc = (nu*phi0*dx).sum(axis=0)/Pi0
    e_s = np.array([a_s*pc[node == j].sum() for j in range(nT)])
    e_g = np.array([a_g*pc[(node == j) & inside].sum() for j in range(nT)])
    e_gw = np.array([a_s*pc[(node == j) & inside].sum() for j in range(nT)])
    e_sa = np.array([a_s*pc[(node == j) & ~inside].sum() for j in range(nT)])
    dp = d['direct_power_per_K']
    assert _close(dp['salt'], e_s, 1e-14) and _close(dp['graphite'], e_g, 1e-14)
    assert e_g[0] != e_s[0]*a_g/a_s                          # the attached part is excluded
    # the thermal rows' direct terms (rate form)
    T = tb['matrix'].toarray()
    T_bare = fb.thermal_block(s, model(tm(nodes=nd, window=win, u_h=u_h, tau_h=tau_h),
                                       (0.0, 0.0)), om)['matrix'].toarray()
    dT = T-T_bare
    ps, pg, pa = GAM*P0/(w*MF), (1.0-GAM)*P0/(w*MG), P0/(w*MF)
    j = np.arange(nT)
    for (rr, cc), want_v in (((j, j), -ps*e_gw-pa*e_sa),
                             ((j, nT+j), -ps*e_g),
                             ((nT+j, nT+j), -pg*e_g),
                             ((nT+j, j), -pg*e_gw)):
        # the difference of two rows carries their roundoff: 4 eps (|T| + |T_bare|)
        tol = 1e-14*np.abs(want_v)+4*EPS*(np.abs(T[rr, cc])+np.abs(T_bare[rr, cc]))
        assert np.all(np.abs(dT[rr, cc]-want_v) <= tol), (rr, dT[rr, cc], want_v)
    off = dT.copy()
    for rr, cc in ((j, j), (j, nT+j), (nT+j, nT+j), (nT+j, j)):
        off[rr, cc] = 0.0
    assert np.all(off == 0.0)
    # power_input (window cells) and power_input_attached (exact)
    pin = tb['power_input']
    assert np.array_equal(np.diag(pin[:nT]), GAM*P0/(w*MF))
    assert np.array_equal(np.diag(pin[nT:]), (1-GAM)*P0/(w*MG))
    pia = tb['power_input_attached']
    want_a = np.zeros((2*nT, nT))
    want_a[0, 0] = P0/(w[0]*MF)
    want_a[nT-1, nT-1] = P0/(w[nT-1]*MF)
    assert pia.shape == (2*nT, nT) and np.array_equal(pia, want_a)
    # the record keys (design item 4)
    assert d['attached_deposit'] == ATTACHED_DEPOSIT
    assert d['graphite_channel'] == GRAPHITE_CHANNEL
    assert d['cells_with_graphite'] == ib-ia
    assert 'salt only' in d['attachment'] and 'no share in graphite' in d['attachment']
    # channel derivatives: the graphite nu_sigma_f derivative per cell, masked
    cd = d['channel_derivatives_per_cm_K']
    import hashlib
    masked = a_g*nu*inside[None, :]
    rec = cd['nu_sigma_f']['graphite']
    assert rec['shape'] == [G, n]
    assert rec['min'] == float(masked.min()) and rec['max'] == float(masked.max())
    if isinstance(s, ns.CellSystem):
        sha = hashlib.sha256(np.ascontiguousarray(masked, dtype='<f8').tobytes()).hexdigest()
        assert rec['sha256'] == sha
    # no new key without a window
    tb0 = fb.thermal_block(s, model(tm(nodes='cells', window=None, u_h=u_h, tau_h=tau_h)), om)
    assert 'power_input_attached' not in tb0
    assert not any(k in tb0['record']['derived'] for k in DERIVED_KEYS)


def test_window_plant_residence_against_heat_loop():
    """With a window the plant's residence sum is checked against
    heat_loop_time_s (accepted), never the precursor loop (refused)."""
    s = fx.system_by_key(('tN1', 16))
    Wc = MF*25.0/62.5
    ok = fb.PlantReturn(**fx.plant_tP(3.25, Wc))
    th = tm(nodes='cells', window=(12.5, 75.0), u_h=25.0, tau_h=3.25, r_T=0.0, plant=ok)
    tb = fb.thermal_block(s, model(th), 0.5)
    pl = tb['record']['derived']['loop']['plant']
    assert pl['loop_time_s'] == 3.25 and pl['Wc_W_per_K'] == Wc
    bad = fb.PlantReturn(**fx.plant_tP(float(s.loop_time_s), Wc))
    th = tm(nodes='cells', window=(12.5, 75.0), u_h=25.0, tau_h=3.25, r_T=0.0, plant=bad)
    with pytest.raises(ValueError, match='heat_loop_time_s'):
        fb.thermal_block(s, model(th), 0.5)
    modes = [ns.fission_mode('f'), fb.inlet_temperature_mode('T')]
    dets = [ns.Detector('d')]
    th = tm(nodes='cells', window=(12.5, 75.0), u_h=25.0, tau_h=3.25, r_T=0.0, plant=ok)
    a = fb.kernel(s, model(th), modes, dets, (0.1, 1.0))
    b = fb.kernel(s, model(th), modes, dets, (0.1, 1.0), route='loop')
    assert C.rel(b['K'], a['K']) <= 1e-10 and C.rel(b['dT_outlet'], a['dT_outlet']) <= 1e-10


def test_window_describe_is_json():
    th = tm()
    json.dumps(th.describe())
    assert th.window_cm == WIN and isinstance(th.window_cm, tuple)
    assert dataclasses.replace(th, window_cm=None).window_cm is None
