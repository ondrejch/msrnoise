"""msrnoise.density_void: salt expansion
with leakage and removal in the feedback kernel.

Criteria (DE-0 to DE-8), each against a reference written in
tests/density_void_exact.py from the specification (leakage, law, and thermal rows), never from
msrnoise.density_void:

* DE-0 zero identities: SaltExpansion(0.0, S-mix) against
       ProductionChannels(0.0, 0.0) (every kernel array, byte for byte, and
       the channel arrays +0.0); SaltExpansion with D and scatter shares 0
       against feedback.density_channels (derivatives, B_T, every kernel
       array, reactivity_coefficients, byte for byte);
* DE-1 L'(D)[delta] against central differences of flowing.leakage
       (<= 1e-8), homogeneity L'(D)[D] = L(D) - L_bc (<= 4e-15), a smooth
       non-uniform base D (as (a));
* DE-2 B_T's salt columns against [A(+1 K in node j) - A(-1 K)] x0/2 of
       flowing.coupled_block_arrays with the expansion law: nodes 1 <= 1e-10,
       nodes 4 and 'cells' <= 1e-6 of the column's largest entry; graphite
       columns exactly zero; the precursor rows of dA exactly zero;
* DE-3 uniform-temperature reactivity against the stretched medium's exact
       k (flowing.critical_nu_sigma_f on rho L at rho u): tZ <= 1.5e-4,
       1.0e-5, 1.0e-6 (64, 256, 1024 cells), tZ2 <= 5.0e-4, 3.5e-5 (64,
       256); DE-3a the expanded FV system against the stretched one <= 1e-11;
* DE-4 (a) FX-D: the closed loop at nodes 1 against the exact loop algebra
       on F6 columns plus shooting responses for the leakage (and removal)
       parts, FX-1's rule (2e-2 where R_c est <= 2e-3, at least 100 judged
       group values); (b) the three rules of tests/test_feedback_routes.py with S-mix;
* DE-5 removal: B_T's salt column equals minus RemovalTerm's forcing within
       8.9e-16 of its largest entry;
* DE-6 refusals; DE-7 stagnant systems (leakage part exactly zero, analytic
       reactivity); DE-8 the reactivity split, reported.

Additions of the test (each named in its docstring): B_T against an
exact (step-free) reference of the expansion law at 1e-12 on every node choice
(DE-2x), a per-group share set on tN2 (S-mix2; kills a scatter share read
by the destination group), a 2-G system with self-scatter (the removal
derivative's diagonal stays zero), the channel arrays against the expansion law
formulas byte for byte, the kernel record's D and scatter keys (also with a
thermal window and attached cells), DE-2 on tZ2 at nodes 4 and 'cells' (a
right zero-flux face outside node 0), the leakage derivative on robin faces
and its refusal of an unknown face name, and the sign bits of the zero
channel.

Default leg: DE-0 on tZ 64, tN2 32 and C2; DE-3 with tZ2's exact alpha
pinned (recomputed in the full leg); DE-4a on tZ 512 at omega 0.1, 1 and
10 rad/s with r_T 1; DE-4b on tZ and tN2 at 16 cells, nodes 1. The full
leg (MSRNOISE_DV_FULL=1, cluster: about 2 min) adds DE-0 on C1-C4 and both
node choices everywhere, DE-3's tZ2 recomputation, DE-4a as the specification
states it (tZ 512 and tZ2 256, FX_OMEGA, r_T 0 and 1) and DE-4b with nodes
'cells'.
"""
from __future__ import annotations

import functools
import math
import os

import numpy as np
import pytest
import scipy.sparse as sp

from msrnoise import density_void as dv, feedback as fb, flowing, noise_sim as ns
from msrnoise.mesh import slab_1d

import density_void_exact as dx
import feedback_exact as fx

FULL = os.environ.get('MSRNOISE_DV_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_DV_FULL=1')

BV = dx.BETA_V
EPS = fx.EPS
OMEGAS = (1e-4, 1e-2, 1.0, 1e2)
FX_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0)
# DE-3 pins (exact doubles): tZ2's exact alpha from the stretched medium, k0
# (recomputed by test_de3_tz2_exact_pin in the full leg, 7 s per critical solve)
TZ2_ALPHA_EX = -6.91213304473706e-05
S_MIX2 = {'sigma_a': [0.8, 0.6], 'nu_sigma_f': [1.0, 0.7], 'D': [0.9, 0.5],
          'scatter': [0.3, 0.9]}


def same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def thermal(system, r_T=0.0, nodes=1):
    th = fx.thermal_params(system, r_T)
    return fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                           graphite_heat_capacity_J_per_K=th['Mg'],
                           conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                           loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                           nodes=nodes)


def model(system, channels, r_T=0.0, nodes=1):
    return fb.FeedbackModel(thermal(system, r_T, nodes), channels)


def expansion(shares, bv=BV):
    return dv.SaltExpansion(bv, dict(shares))


def nodes_arg(system, nodes):
    return nodes if nodes in (1, 'cells') else dx.node_edges(system.mesh, nodes)


def all_modes(system):
    modes = list(fx.fixture_modes(system))
    if system.kind == 'flowing':
        modes.append(fb.inlet_temperature_mode('T_in'))
    return modes


def kernel_arrays(out) -> dict:
    """Every array a kernel returns (numpy arrays and array-valued keys)."""
    res = {}
    for k, v in out.items():
        if isinstance(v, np.ndarray):
            res[k] = v
    return res


# ===========================================================================
# DE-0 zero identities
# ===========================================================================

DE0_SYSTEMS_DEFAULT = (('tZ', 64), ('tN2', 32), 'C2')
DE0_SYSTEMS_FULL = ('C1', 'C2', 'C3', 'C4', ('tZ', 64), ('tN2', 32))


def _id(k):
    return k if isinstance(k, str) else f'{k[0]}{k[1]}'


def _omegas(key):
    return fx.case(key)[1] if isinstance(key, str) else OMEGAS


def _de0_params():
    out = []
    for key in DE0_SYSTEMS_FULL:
        for nodes in (1, 'cells'):
            default = key in DE0_SYSTEMS_DEFAULT and (nodes == 1 or key == ('tZ', 64))
            marks = () if default else (full_only,)
            out.append(pytest.param(key, nodes, marks=marks, id=f'{_id(key)}-{nodes}'))
    return out


@pytest.mark.parametrize('key, nodes', _de0_params())
def test_de0b_zero_expansion_equals_zero_production(key, nodes):
    """DE-0(b): SaltExpansion(0.0, S-mix) is zero, and every array of
    feedback.kernel (K, K_open, temperatures, power, backward errors, flags,
    the states) is byte for byte that of ProductionChannels(0.0, 0.0), the
    fixture modes (the inlet mode on flowing systems) and detectors, the
    case's omega grid."""
    s = dx.system_by_key(key)
    z = expansion(dx.S_MIX, 0.0)
    assert z.is_zero
    w = _omegas(key)
    modes, dets = all_modes(s), fx.fixture_detectors(s)
    a = fb.kernel(s, model(s, z, 0.5, nodes), modes, dets, w, return_states=True)
    b = fb.kernel(s, model(s, fb.ProductionChannels(0.0, 0.0), 0.5, nodes), modes, dets, w,
                  return_states=True)
    ka, kb = kernel_arrays(a), kernel_arrays(b)
    assert set(ka) == set(kb)
    for k in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'power', 'backward_error',
              'thermal_backward_error', 'states'):
        assert k in ka, k
    for k in ka:
        assert same_bits(ka[k], kb[k]), k
    for k in ('thermal_above_omega_res', 'thermal_omega_res'):
        if a[k] is None or b[k] is None or isinstance(a[k], dict):
            assert a[k] == b[k], k
        else:
            assert same_bits(a[k], b[k]), k


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32), 'C1'], ids=_id)
def test_de0b_zero_channel_arrays_are_plus_zero(key):
    """DE-0(b), addition: the zero channel's arrays are +0.0 (no sign bit),
    of the shapes the specification states: derivatives (2, G) each,
    leakage_derivatives (2, G), removal_derivatives (2, G, G)."""
    s = dx.system_by_key(key)
    z = expansion(dx.S_MIX, 0.0)
    G = s.G
    dsa, dnf = z.derivatives(s)
    dD = z.leakage_derivatives(s)
    dS = z.removal_derivatives(s)
    for arr, shape in ((dsa, (2, G)), (dnf, (2, G)), (dD, (2, G)), (dS, (2, G, G))):
        assert same_bits(arr, np.zeros(shape))


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32), 'C2'], ids=_id)
def test_de0c_no_leakage_no_removal_equals_density_channels(key):
    """DE-0(c): SaltExpansion(2.0e-4, {sigma_a 0.8, nu_sigma_f 1.0, D 0,
    scatter 0}) against density_channels(2.0e-4, {sigma_a 0.8, nu_sigma_f
    1.0}): derivatives, B_T (nodes 1 and 'cells'), every kernel array and
    reactivity_coefficients, byte for byte, same process."""
    s = dx.system_by_key(key)
    e = expansion(dx.S_XS_ONLY)
    d = fb.density_channels(BV, {'sigma_a': 0.8, 'nu_sigma_f': 1.0}, s)
    for x, y in zip(e.derivatives(s), d.derivatives(s)):
        assert same_bits(x, y)
    w = _omegas(key)
    modes, dets = all_modes(s), fx.fixture_detectors(s)
    for nodes in (1, 'cells'):
        me, md = model(s, e, 0.5, nodes), model(s, d, 0.5, nodes)
        be = fb.augmented_block(s, me, 1.0)['B_T']
        bd = fb.augmented_block(s, md, 1.0)['B_T']
        assert same_bits(be.toarray(), bd.toarray())
        if nodes == 1:
            ka = kernel_arrays(fb.kernel(s, me, modes, dets, w, return_states=True))
            kb = kernel_arrays(fb.kernel(s, md, modes, dets, w, return_states=True))
            assert set(ka) == set(kb)
            for k in ka:
                assert same_bits(ka[k], kb[k]), k
    ra = fb.reactivity_coefficients(s, model(s, e))
    rb = fb.reactivity_coefficients(s, model(s, d))
    for k in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
        assert same_bits(ra[k], rb[k]), k
    if ra['k_table'] is not None:
        assert ra['k_table'] == rb['k_table']


# ===========================================================================
# Law arrays (addition) and the kernel record
# ===========================================================================

def self_scatter_system(n=32):
    """An addition: tN2's medium with self-scatter on the diagonal (0.01 and
    0.02 /cm), reflecting faces, loop 8 s, r = 1."""
    med, pre = fx.material('msr_2g_flowing')
    med = dict(med)
    med['scatter'] = [[0.01, 0.0], [8.3e-3, 0.02]]
    return ns.flowing_system(slab_1d(dx.L_CM, n), med, pre, 8.0, 1.0,
                             verified_band_rad_s=(0.1, 1e3), name=f'tN2s-{n}')


@pytest.mark.parametrize('which', ['tN2-mix', 'tN2-mix2', 'tN2s-mix2', 'tZ-mix', 'C3-mix2'])
def test_law_channel_arrays_against_the_law(which):
    """Addition: derivatives, leakage_derivatives, removal_derivatives byte
    for byte against the expansion law written here (-beta_V s_a,g sigma_a,g, -beta_V s_f,g
    nu_sigma_f,g, +beta_V s_D,g D_g, -beta_V s_S,h scatter[g, h] for g != h,
    the diagonal and row 1 (graphite) +0.0), on the critical values. tN2s
    has self-scatter (its diagonal stays zero); S-mix2 has per-group shares
    (the scatter share is read by the source group h)."""
    key, sk = which.split('-')
    s = self_scatter_system() if key == 'tN2s' else dx.system_by_key(
        {'tN2': ('tN2', 32), 'tZ': ('tZ', 64), 'C3': 'C3'}[key])
    shares = dx.S_MIX if sk == 'mix' else S_MIX2
    e = expansion(shares)
    G = s.G
    p = dx.medium_arrays(s)
    sh = {k: dx.share_vector(shares, k, G) for k in dv.SHARE_KEYS}
    dsa, dnf = e.derivatives(s)
    assert same_bits(dsa, np.array([-BV*sh['sigma_a']*s.group_values('sigma_a'), np.zeros(G)]))
    assert same_bits(dnf, np.array([-BV*sh['nu_sigma_f']*s.group_values('nu_sigma_f'),
                                    np.zeros(G)]))
    assert same_bits(e.leakage_derivatives(s), np.array([BV*sh['D']*p['D'], np.zeros(G)]))
    want = np.zeros((2, G, G))
    for g in range(G):
        for h in range(G):
            if g != h:
                want[0, g, h] = -BV*sh['scatter'][h]*p['scatter'][g, h]
    assert same_bits(e.removal_derivatives(s), want)


def test_law_kernel_and_reactivity_records_carry_d_and_scatter():
    """Addition: the kernel record's channel derivatives gain D and scatter
    (salt rows the law's, graphite rows zero) for a SaltExpansion only, and
    reactivity_coefficients' record the same; ProductionChannels' records
    have neither key."""
    s = dx.system_by_key(('tN2', 32))
    e = expansion(dx.S_MIX)
    ab = fb.augmented_block(s, model(s, e), 1.0)
    rec = ab['record']['derived']
    cd = _find_key(rec, 'channel_derivatives')
    assert cd is not None
    assert cd['D']['salt'] == e.leakage_derivatives(s)[0].tolist()
    assert cd['D']['graphite'] == [0.0, 0.0]
    assert cd['scatter']['salt'] == e.removal_derivatives(s)[0].tolist()
    # the layout note belongs to the windowed record only
    assert set(cd) == {'sigma_a', 'nu_sigma_f', 'D', 'scatter'}
    rc = fb.reactivity_coefficients(s, model(s, e))
    assert rc['record']['channel_derivatives_per_cm_K']['D'] == e.leakage_derivatives(s).tolist()
    assert set(rc['record']['channel_derivatives_per_cm_K']) == {'sigma_a', 'nu_sigma_f', 'D',
                                                                 'scatter'}
    ap = fb.augmented_block(s, model(s, fb.ProductionChannels(fx.ALPHA_S, 0.0)), 1.0)
    cp = _find_key(ap['record']['derived'], 'channel_derivatives')
    assert 'D' not in cp and 'scatter' not in cp
    rp = fb.reactivity_coefficients(s, model(s, fb.ProductionChannels(fx.ALPHA_S, 0.0)))
    assert 'D' not in rp['record']['channel_derivatives_per_cm_K']


WINDOW_CM = (25.0, 75.0)


def window_thermal(system, channels, nodes):
    """An addition: the thermal model of thermal() (r_T 0.5) with the
    separate heat transport (heat_speed_cm_s 40, heat_loop_time_s 3) and the
    thermal window (25, 75) cm on the 100 cm slab, so cells on both sides
    are attached (feedback's masked per-cell records)."""
    th = fx.thermal_params(system, 0.5)
    t = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                        graphite_heat_capacity_J_per_K=th['Mg'],
                        conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                        loop_return_fraction_T=0.5, sink_conductance_W_per_K=th['Ks'],
                        nodes=nodes, heat_speed_cm_s=40.0, heat_loop_time_s=3.0,
                        window_cm=WINDOW_CM)
    return fb.FeedbackModel(t, channels)


@pytest.mark.parametrize('key, sk', [(('tZ', 64), 'mix'), (('tN2', 32), 'mix2')],
                         ids=['tZ64-mix', 'tN232-mix2'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_law_window_records_carry_d_and_scatter(key, sk, nodes):
    """Addition: with a thermal window (25, 75) cm
    and attached cells, the per-cell (masked) channel record of the kernel
    (augmented_block's and kernel's derived record) and of
    reactivity_coefficients carry D and scatter as {salt, graphite}: salt
    rows the law's (leakage_derivatives[0], removal_derivatives[0], to the
    bit), graphite rows zero, the window's graphite channel and the per-cell
    sigma_a and nu_sigma_f kept. ProductionChannels and density_channels
    on the same window have neither key."""
    s = dx.system_by_key(key)
    shares = dx.S_MIX if sk == 'mix' else S_MIX2
    e = expansion(shares)
    G = s.G
    dD, dS = e.leakage_derivatives(s), e.removal_derivatives(s)
    m = window_thermal(s, e, nodes)
    recs = [fb.augmented_block(s, m, 1.0)['record']['derived']['channel_derivatives_per_cm_K'],
            fb.reactivity_coefficients(s, m)['record']['channel_derivatives_per_cm_K']]
    if nodes == 1:
        k = fb.kernel(s, m, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)], [1.0])
        recs.append(k['record']['derived']['channel_derivatives_per_cm_K'])
    for cd in recs:
        assert cd['per_cell'] is True
        assert set(cd) == {'per_cell', 'note', 'sigma_a', 'nu_sigma_f', 'graphite_channel',
                           'D', 'scatter', 'note_D_scatter'}
        assert isinstance(cd['note_D_scatter'], str)
        assert 'D' in cd['note_D_scatter'] and 'scatter' in cd['note_D_scatter']
        assert cd['graphite_channel'] == fb.WINDOW_GRAPHITE_CHANNEL
        assert set(cd['sigma_a']) == set(cd['nu_sigma_f']) == {'salt', 'graphite'}
        assert cd['D'] == {'salt': dD[0].tolist(), 'graphite': [0.0]*G}
        assert cd['scatter'] == {'salt': dS[0].tolist(), 'graphite': [[0.0]*G]*G}
        assert same_bits(np.array(cd['D']['salt']), dD[0])
        assert same_bits(np.array(cd['scatter']['salt']), dS[0])
        assert all(x > 0 for x in cd['D']['salt'])
    if G == 2:
        assert recs[0]['scatter']['salt'][1][0] < 0
    for ch in (fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G),
               fb.density_channels(BV, {'sigma_a': 0.8, 'nu_sigma_f': 1.0}, s)):
        mo = window_thermal(s, ch, nodes)
        for cd in (fb.augmented_block(s, mo, 1.0)['record']['derived'][
                       'channel_derivatives_per_cm_K'],
                   fb.reactivity_coefficients(s, mo)['record']['channel_derivatives_per_cm_K']):
            assert cd['per_cell'] is True
            assert set(cd) == {'per_cell', 'note', 'sigma_a', 'nu_sigma_f', 'graphite_channel'}


@pytest.mark.parametrize('key, sk', [(('tZ', 64), 'mix'), (('tN2', 32), 'mix2')],
                         ids=['tZ64-mix', 'tN232-mix2'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_law_window_reactivity_equals_no_window(key, sk, nodes):
    """Addition (kills W5: the D and scatter moves
    skipped when a window has attached cells). A uniform +-1 K is a static
    perturbation: the heat transport and the window do not enter k. The
    window changes only where the graphite channel acts, and a
    SaltExpansion's graphite derivatives are all zero, while the salt
    channel acts in every cell. So alpha_salt, alpha_graphite (+0.0) and k0
    with the window (25, 75) cm equal, bit for bit, those of the same
    thermal model without window_cm and those of the plain model (r_T 0, no
    heat transport); the no-window salt value is DE-3's (against the
    stretched exact k). The salt value also differs from the
    cross-section-only coefficient (D and scatter unmoved)."""
    s = dx.system_by_key(key)
    e = expansion(dx.S_MIX if sk == 'mix' else S_MIX2)
    th = fx.thermal_params(s, 0.5)
    nowin = fb.FeedbackModel(fb.ThermalModel(
        power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
        graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
        salt_power_fraction=th['gamma'], loop_return_fraction_T=0.5,
        sink_conductance_W_per_K=th['Ks'], nodes=nodes, heat_speed_cm_s=40.0,
        heat_loop_time_s=3.0), e)
    w = fb.reactivity_coefficients(s, window_thermal(s, e, nodes))
    for ref in (fb.reactivity_coefficients(s, nowin),
                fb.reactivity_coefficients(s, model(s, e, nodes=nodes))):
        for name in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
            assert w[name].hex() == ref[name].hex(), name
    assert w['alpha_graphite_per_K'] == 0.0
    assert math.copysign(1.0, w['alpha_graphite_per_K']) == 1.0
    # the cross-section-only coefficient: the same sigma_a, nu_sigma_f moves
    dsa, dnf = e.derivatives(s)
    xs = fb.reactivity_coefficients(s, model(s, fb.DerivativeChannels(
        sigma_a_salt_per_cm_K=dsa[0].tolist(), nu_sigma_f_salt_per_cm_K=dnf[0].tolist()),
        nodes=nodes))
    assert abs(w['alpha_salt_per_K']/xs['alpha_salt_per_K']-1.0) > 0.05


def _find_key(d, prefix):
    for k, v in d.items():
        if k.startswith(prefix):
            return v
    return None


# ===========================================================================
# DE-1 leakage derivative
# ===========================================================================

DE1_FACES = (('zero_flux', 'reflecting'), ('vacuum', 'zero_flux'), ('reflecting', 'reflecting'))
DE1_MESHES = {'u64': lambda: slab_1d(dx.L_CM, 64), 'g32': lambda: fx.graded_mesh(32, 1.05)}


def _direction(n, D):
    node = dx.node_of_cell(n, 4)
    return np.array([1.0, -0.5, 2.0, 0.25])[node]*D


def _base_D(n, kind):
    if kind == 'uniform':
        return np.full(n, 1.3)
    return 1.3*(1.0+0.1*np.sin(np.arange(n)))


@pytest.mark.parametrize('mesh_key', DE1_MESHES)
@pytest.mark.parametrize('faces', DE1_FACES, ids=lambda f: f'{f[0]}-{f[1]}')
@pytest.mark.parametrize('base', ['uniform', 'sin'])
def test_de1a_c_leakage_derivative_against_central_differences(mesh_key, faces, base,
                                                               record_property):
    """DE-1(a) (base D = 1.3) and (c) (D_i = 1.3 (1 + 0.1 sin i)):
    max|L'(D)[delta] - CD| <= 1e-8 max|L'(D)[delta]|, CD the central
    difference of flowing.leakage at D +- 1e-6 delta, delta = (1, -0.5, 2,
    0.25) x D on four equal-count nodes. Addition: the bracket form of dK
    (density_void_exact) within 1e-14."""
    mesh = DE1_MESHES[mesh_key]()
    n = mesh.n_cells
    D = _base_D(n, base)
    d = _direction(n, D)
    got = dv.leakage_derivative(mesh, D, d, *faces)
    assert sp.issparse(got)
    got = got.toarray()
    cd = dx.leakage_central_difference(mesh, D, d, *faces, 1e-6)
    scale = np.abs(got).max()
    r = np.abs(got-cd).max()/scale
    record_property('de1_rel', r)
    assert r <= 1e-8, r
    ref = dx.leakage_derivative_ref(mesh, D, d, *faces)
    assert np.abs(got-ref).max() <= 1e-14*scale


@pytest.mark.parametrize('mesh_key', DE1_MESHES)
@pytest.mark.parametrize('faces', DE1_FACES, ids=lambda f: f'{f[0]}-{f[1]}')
def test_de1b_homogeneity(mesh_key, faces, record_property):
    """DE-1(b): L'(D)[D] = L(D) - L_bc within 4e-15 max|L(D)|, L_bc the
    vacuum diagonal -g/dx_b (D-independent)."""
    mesh = DE1_MESHES[mesh_key]()
    D = np.full(mesh.n_cells, 1.3)
    got = dv.leakage_derivative(mesh, D, D, *faces).toarray()
    L = flowing.leakage(mesh, D, *faces).toarray()
    want = L-dx.vacuum_diagonal(mesh, *faces)
    r = np.abs(got-want).max()/np.abs(L).max()
    record_property('de1b_rel', r)
    assert r <= 4e-15, r


def test_de1_robin_faces_and_gamma_checks():
    """Addition: a robin face with its g contributes nothing (as reflecting);
    a robin face without g raises ValueError, as flowing.leakage does."""
    mesh = fx.graded_mesh(32, 1.05)
    D = _base_D(32, 'sin')
    d = _direction(32, D)
    a = dv.leakage_derivative(mesh, D, d, 'robin', 'zero_flux', gamma_left=0.4).toarray()
    b = dv.leakage_derivative(mesh, D, d, 'reflecting', 'zero_flux').toarray()
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        flowing.leakage(mesh, D, 'robin', 'zero_flux')
    with pytest.raises(ValueError):
        dv.leakage_derivative(mesh, D, d, 'robin', 'zero_flux')


@pytest.mark.parametrize('faces', [('Vacuum', 'reflecting'), ('reflecting', 'zeroflux'),
                                   ('periodic', 'periodic')], ids=lambda f: f'{f[0]}-{f[1]}')
def test_de1_unknown_face_name_refused(faces):
    """Addition: an unknown face name on either side
    raises ValueError naming the boundary, as flowing.leakage refuses it
    (never read as reflecting)."""
    mesh = slab_1d(dx.L_CM, 16)
    D = np.full(16, 1.3)
    with pytest.raises(ValueError):
        flowing.leakage(mesh, D, *faces)
    with pytest.raises(ValueError, match='boundary'):
        dv.leakage_derivative(mesh, D, _direction(16, D), *faces)


# ===========================================================================
# DE-2 B_T against the block's temperature derivative
# ===========================================================================

def _de2_params():
    out = []
    for key in (('tZ', 64), ('tN2', 32), ('tZg', 32)):
        for nodes in (1, 4, 'cells'):
            out.append(pytest.param(key, nodes, 'mix', id=f'{_id(key)}-{nodes}-mix'))
    # tZ2 (zero-flux faces at both ends) at several nodes: the right face's term lands
    # in the last node's column (at nodes 1 node[0] == node[-1])
    for nodes in (4, 'cells'):
        out.append(pytest.param(('tZ2', 64), nodes, 'mix', id=f'tZ264-{nodes}-mix'))
    for nodes in (1, 4):
        out.append(pytest.param(('tN2', 32), nodes, 'mix2', id=f'tN232-{nodes}-mix2'))
    out.append(pytest.param('tN2s', 4, 'mix2', id='tN2s32-4-mix2'))
    return out


def _de2_system(key):
    return self_scatter_system() if key == 'tN2s' else dx.system_by_key(key)


@functools.lru_cache(maxsize=None)
def _de2_case(key, nodes, sk):
    s = _de2_system(key)
    shares = dx.S_MIX if sk == 'mix' else S_MIX2
    ab = fb.augmented_block(s, model(s, expansion(shares), 0.0, nodes_arg(s, nodes)), 1.0)
    return s, shares, ab


@pytest.mark.parametrize('key, nodes, sk', _de2_params())
def test_de2_bt_against_block_central_difference(key, nodes, sk, record_property):
    """DE-2: column (salt, j) of B_T against [A(+1 K in node j) - A(-1 K in
    node j)] x0/2, A = flowing.coupled_block_arrays with the expansion law's
    per-cell arrays at omega 1 rad/s: nodes 1 <= 1e-10, nodes 4 and 'cells'
    <= 1e-6 of the column's largest entry; graphite columns exactly zero.
    Additions: S-mix2 (per-group shares) on tN2, the self-scatter tN2s, tZg
    (tZ on the graded 32-cell mesh: the face widths differ), and tZ2 at
    nodes 4 and 'cells' (a right zero-flux face whose node is not node 0)."""
    s, shares, ab = _de2_case(key, nodes, sk)
    nT = ab['n_nodes']
    BT = ab['B_T'].toarray()
    assert BT.shape == (s.n*(s.G+s.C), 2*nT)
    assert np.all(BT[:, nT:] == 0)
    cd = dx.bt_central_difference(s, BV, shares, nodes, 1.0)
    bound = 1e-10 if nodes == 1 else 1e-6
    worst = 0.0
    for j in range(nT):
        scale = np.abs(BT[:, j]).max()
        assert scale > 0
        worst = max(worst, np.abs(BT[:, j]-cd[:, j]).max()/scale)
    record_property('de2_worst', worst)
    assert worst <= bound, worst


@pytest.mark.parametrize('key, nodes, sk', _de2_params())
def test_de2x_bt_against_exact_reference(key, nodes, sk, record_property):
    """DE-2x (addition): B_T's salt columns against the step-free reference
    of the expansion law (cross sections by the block's affine dependence, leakage
    by the bracket form of dK) within 1e-12 of each column's largest entry,
    and the precursor rows equal to the law's fission births (they carry no
    leakage and no removal: with nu_sigma_f share 0 they are exactly 0)."""
    s, shares, ab = _de2_case(key, nodes, sk)
    nT = ab['n_nodes']
    BT = ab['B_T'].toarray()
    ref = dx.bt_reference(s, BV, shares, nodes, 1.0)
    worst = 0.0
    for j in range(nT):
        scale = np.abs(BT[:, j]).max()
        worst = max(worst, np.abs(BT[:, j]-ref[:, j]).max()/scale)
    record_property('de2x_worst', worst)
    assert worst <= 1e-12, worst


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32)], ids=_id)
def test_de2_precursor_rows_carry_no_leakage_or_removal(key):
    """DE-2 (the specified 'neutron rows only'): with sigma_a and nu_sigma_f
    shares 0 the salt columns of B_T are zero on every precursor row, and
    the precursor columns of dA (the law at +1 K minus at -1 K) are zero."""
    s = dx.system_by_key(key)
    sh = {'sigma_a': 0.0, 'nu_sigma_f': 0.0, 'D': 1.0, 'scatter': 1.0}
    for nodes in (1, 'cells'):
        BT = fb.augmented_block(s, model(s, expansion(sh), 0.0, nodes), 1.0)['B_T'].toarray()
        assert np.any(BT[:s.G*s.n] != 0)
        assert np.all(BT[s.G*s.n:] == 0)
    T = np.ones(s.n)
    dA = (dx.block_of(s, dx.expansion_arrays(s, BV, dx.S_MIX, T), 1.0)
          - dx.block_of(s, dx.expansion_arrays(s, BV, dx.S_MIX, -T), 1.0)).toarray()
    assert np.all(dA[:, s.G*s.n:] == 0)


# ===========================================================================
# DE-3 uniform-temperature reactivity
# ===========================================================================

DE3_BOUNDS = {('tZ', 64): 1.5e-4, ('tZ', 256): 1.0e-5, ('tZ', 1024): 1.0e-6,
              ('tZ2', 64): 5.0e-4, ('tZ2', 256): 3.5e-5}


@functools.lru_cache(maxsize=None)
def _alpha_ex(name):
    if name == 'tZ2':
        return TZ2_ALPHA_EX
    return dx.alpha_exact(dx.system_by_key((name, 64)))['alpha']


@pytest.mark.parametrize('key', list(DE3_BOUNDS), ids=_id)
def test_de3_reactivity_against_stretched_exact(key, record_property):
    """DE-3: reactivity_coefficients with SaltExpansion(2.0e-4, S-one)
    against alpha_ex = k0 (1/k(-1 K) - 1/k(+1 K))/2 of the stretched medium
    (flowing.critical_nu_sigma_f on rho L at rho u): |alpha_FV/alpha_ex - 1|
    within the specified bound per mesh. The graphite channel is exactly 0.
    Margins (reference machine): tZ 2.98x, 2.83x, 2.94x; tZ2 2.78x, 3.11x: the errors are
    the FV discretization (O(dx^2)), not roundoff."""
    s = dx.system_by_key(key)
    r = fb.reactivity_coefficients(s, model(s, expansion(dx.S_ONE)))
    a_ex = _alpha_ex(key[0])
    rel = abs(r['alpha_salt_per_K']/a_ex-1.0)
    record_property('de3_rel', rel)
    record_property('de3_alpha_fv', r['alpha_salt_per_K'])
    assert r['alpha_graphite_per_K'] == 0.0
    assert rel <= DE3_BOUNDS[key], rel


def test_de3_tz_exact_value():
    """DE-3 reference (the specified probe): tZ's exact alpha -9.9040597957e-6
    /K, to 1e-10 relative (the critical search's tolerance is 1e-13 on
    nu_sigma_f, the coefficient's step 2e-4)."""
    a = _alpha_ex('tZ')
    assert abs(a/-9.9040597957e-6-1.0) <= 1e-10


@full_only
def test_de3_tz2_exact_pin():
    """DE-3 (full leg): the pinned tZ2 alpha_ex recomputed from the stretched
    medium (three 2-G critical solves, about 21 s on the reference machine), within 1e-8
    relative of the pin (and of the specified probe -6.9121330447e-5)."""
    a = dx.alpha_exact(dx.tZ2(64))
    assert abs(a['alpha']/TZ2_ALPHA_EX-1.0) <= 1e-8
    assert abs(a['alpha']/-6.9121330447e-5-1.0) <= 1e-10
    assert abs(a['k0']-1.0) <= 1e-10


DE3A = [(('tZ', n), rho) for n in (64, 256, 1024) for rho in (1-BV, 1+BV, 0.9)] + \
       [(('tZ2', n), rho) for n in (64, 256) for rho in (1-BV, 1+BV, 0.9)]


@pytest.mark.parametrize('key, rho', DE3A, ids=lambda v: _id(v) if isinstance(v, tuple) else
                         f'{v!r}')
def test_de3a_stretch_identity(key, rho, record_property):
    """DE-3a (premise): k_FV of the expanded system (every salt cross section
    times rho, D/rho, length L, speed u) against the stretched one (the
    original medium on rho L, speed rho u, same cell count): <= 1e-11
    relative."""
    s = dx.system_by_key(key)
    n = s.n
    u = float(s.medium['u'])
    k_exp = dx.k_fv(s.mesh, s, rho, 1.0/rho, u)
    k_str = dx.k_fv(slab_1d(rho*dx.L_CM, n), s, 1.0, 1.0, rho*u)
    rel = abs(k_exp/k_str-1.0)
    record_property('de3a_rel', rel)
    assert rel <= 1e-11, rel


# ===========================================================================
# DE-4a FX-D, DE-4b comparison of the routes
# ===========================================================================

def fx_modes(system):
    return (ns.absorption_mode('abs', unit='1/cm'),
            ns.fission_mode('fis', groups=fx.all_groups(system.G)),
            fb.inlet_temperature_mode('inlet'))


FXD_CHANNELS = {'one': dx.S_ONE, 'leak': dx.S_LEAK}


def _fxd(key, omegas, r_values, record_property):
    s = dx.system_by_key(key)
    dets = [ns.Detector(f'g{g}', groups=g) for g in range(s.G)]
    worst, judged, rows = 0.0, 0, []
    for ck, sh in FXD_CHANNELS.items():
        for r in r_values:
            kr = fb.kernel(s, model(s, expansion(sh), r, 1), fx_modes(s), dets, omegas)
            for k, w in enumerate(omegas):
                for m, mode in enumerate(('abs', 'fis', 'inlet')):
                    ex = dx.fxd_exact(key, w, BV, sh, r, mode)
                    # the specification: the shooting route's sign and unit calibrated on the
                    # absorption column (reported; a sign or factor mismatch stops)
                    assert abs(ex['c']+1.0) <= 1e-3, ex['c']
                    K = kr['K'][k, :, m]
                    rel = np.abs(K-ex['K'])/np.abs(ex['K'])
                    ok = ex['R_c']*ex['est'] <= 2e-3
                    if ok.any():
                        judged += int(ok.sum())
                        worst = max(worst, float(rel[ok].max()))
                        rows.append((ck, r, w, mode, float(rel[ok].max())))
                        assert rel[ok].max() <= 2e-2, (key, ck, r, w, mode, rel)
    record_property('fxd_worst', worst)
    record_property('fxd_judged', judged)
    record_property('fxd_rows', rows)
    return worst, judged


def test_de4a_fxd_default_tz512():
    """DE-4a, default leg: FX-D on tZ 512, nodes 1, r_T 1, omega 0.1, 1 and
    10 rad/s, modes abs, fis, inlet, channels S-one and leakage-only;
    FX-1's rule (2e-2 where R_c est <= 2e-3). Worst on the reference machine 4.4e-3 (margin
    4.5x), an FV discretization error."""
    worst, judged = _fxd(('tZ', 512), (0.1, 1.0, 10.0), (1.0,), lambda *a: None)
    assert judged >= 18
    assert worst <= 2e-2


@full_only
@pytest.mark.parametrize('key', [('tZ', 512), ('tZ2', 256)], ids=_id)
def test_de4a_fxd_spec(key, record_property):
    """DE-4a as the specification states it (full leg): tZ 512 and tZ2 256, nodes 1,
    r_T 0 and 1, FX_OMEGA, modes abs, fis, inlet, channels S-one and
    leakage-only, at least 100 judged group values. Worst on the reference machine: tZ 512
    7.1e-3 (2.8x), tZ2 256 1.62e-2 (1.24x, omega 0.5 rad/s), the FV
    discretization error of the 2-G closed loop at 256 cells."""
    worst, judged = _fxd(key, FX_OMEGA, (0.0, 1.0), record_property)
    assert judged >= 100


def _rt_configs():
    out = []
    for name in ('tZ', 'tN2'):
        for nodes in (1, 'cells'):
            marks = () if nodes == 1 else (full_only,)
            out.append(pytest.param(name, nodes, marks=marks, id=f'{name}-{nodes}'))
    return out


@functools.lru_cache(maxsize=None)
def _rt_case(name, nodes):
    import mpmath
    s = fx.system_by_key((name, 16))
    fm = model(s, expansion(dx.S_MIX), 0.5, nodes)
    th = fx.thermal_params(s, 0.5)
    modes = tuple(all_modes(s))
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = fb.kernel(s, fm, modes, dets, OMEGAS, return_states=True)
    kL = fb.kernel(s, fm, modes, dets, OMEGAS, route='loop', return_states=True)
    N = s.n*(s.G+s.C)
    Gn = s.n*s.G
    per = []
    for k, w in enumerate(OMEGAS):
        ab = fb.augmented_block(s, fm, w, modes)
        zC, sols, be = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        rb = dx.route_b_expansion(s, th, BV, dx.S_MIX, nodes, modes, w)
        per.append(dict(zC=zC, KC=KC, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(fx.open_matrix(s, w)), kap_S=fx.kappa_1_dense(rb['S']),
                        rb=rb))
    return dict(N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes, dets=dets)


def _route_b_bound(p, m):
    rb = p['rb']
    xt = float(rb['XT_theta'][m].max())
    return fx.C_KAPPA*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)+p['kap_S']*xt)


@pytest.mark.parametrize('name, nodes', _rt_configs())
def test_de4b_rt1_three_rules(name, nodes, record_property):
    """DE-4b: the three rules of tests/test_feedback_routes.py on tZ and tN2 at 16 cells, r_T 0.5,
    RT_OMEGA, S-mix, the fixture modes (inlet on flowing) and detectors:
    route A against the 50-digit route C (state and kernel forms, 10
    kappa_1 eps), route B assembled here with the expansion's columns built
    from the expansion law (density_void_exact.route_b_expansion) and the module's
    route 'loop' under route B's bound."""
    c = _rt_case(name, nodes)
    N = c['N']
    wa = wb = wl = 0.0
    for k, w in enumerate(OMEGAS):
        p = c['per'][k]
        bound = fx.C_KAPPA*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            dA = c['kA']['states'][k, m, :N]
            r = np.abs(dA-dC).max()/(bound*np.abs(dC).max())
            wa = max(wa, r)
            assert r <= 1.0, ('A', w, m, r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                err = abs(c['kA']['K'][k, j, m]-p['KC'][j, m])
                assert err <= lim, ('A-K', w, m, j, err/lim)
            rb_bound = _route_b_bound(p, m)
            r = np.abs(p['rb']['dx'][m]-dC).max()/rb_bound
            wb = max(wb, r)
            assert r <= 1.0, ('B', w, m, r)
            r = np.abs(c['kL']['states'][k, m, :N]-dC).max()/rb_bound
            wl = max(wl, r)
            assert r <= 1.0, ('loop', w, m, r)
    record_property('rt_a_worst', wa)
    record_property('rt_b_worst', wb)
    record_property('rt_loop_worst', wl)


# ===========================================================================
# DE-5 removal, DE-7 stagnant, DE-8 split
# ===========================================================================

def test_de5_removal_equals_minus_removal_term():
    """DE-5: tN2 32, SaltExpansion(2.0e-4, {sigma_a 0, nu_sigma_f 0, D 0,
    scatter 1}), nodes 1: the salt column of B_T equals minus the forcing of
    noise_field.RemovalTerm(1, 0, 'relative', -2.0e-4) within 8.9e-16 of
    its largest entry; the precursor rows and the graphite column are 0."""
    from msrnoise import noise_field
    s = dx.system_by_key(('tN2', 32))
    BT = fb.augmented_block(s, model(s, expansion(dx.S_REMOVAL)), 1.0)['B_T'].toarray()
    b, _ = noise_field.RemovalTerm(1, 0, 'relative', -2.0e-4).forcing(s, 1.0)
    want = np.concatenate([(-b).ravel(), np.zeros(s.n*s.C)])
    scale = np.abs(want).max()
    assert scale > 0
    assert np.abs(BT[:, 0]-want).max() <= 8.9e-16*scale
    assert np.all(BT[:, 1] == 0)


@pytest.mark.parametrize('mesh_key', [16, 'graded32'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_de7_stagnant_leakage_part_exactly_zero(mesh_key, nodes):
    """DE-7: on the stagnant tS (1-G, reflecting, flat flux) the leakage part
    of B_T is exactly zero (shares D only: B_T has no nonzero entry), and
    reactivity_coefficients stays analytic, alpha_salt = -beta_V s_f +
    beta_V s_a (the leakage gives nothing; to a few ulp), alpha_graphite 0."""
    s = fx.tS(mesh_key)
    phi0 = np.asarray(s.phi0)
    assert np.all(phi0 == phi0.ravel()[0])
    BT = fb.augmented_block(s, model(s, expansion(dx.S_LEAK), 0.0, nodes), 1.0)['B_T']
    assert np.all(BT.toarray() == 0)
    r = fb.reactivity_coefficients(s, model(s, expansion(dx.S_MIX)))
    assert r['method'].startswith('analytic')
    want = -BV*1.0+BV*0.8
    assert abs(r["alpha_salt_per_K"]-want) <= 8*EPS*abs(want)
    assert r['alpha_graphite_per_K'] == 0.0


@pytest.mark.parametrize('key', [('tZ', 256), ('tZ2', 256), ('tN2', 256)], ids=_id)
def test_de8_reactivity_split_reported(key, record_property):
    """DE-8 (reported) with checks of its algebra: the split of the S-one
    reactivity into cross sections (sigma_a, nu_sigma_f), leakage (D) and
    removal (scatter); the parts add up to the whole within 1e-6 of the
    largest part (linear in beta_V up to the second-order terms of the
    central difference; tN2's whole, 4.1e-10 /K, is a near-cancellation of
    parts of order 1e-5); tZ's two parts are nearly equal (the specified probe:
    -4.952e-6 each), the 1-G removal part is exactly 0 and the 2-G leakage
    and removal parts are nonzero (2-G tZ2), the leakage part negative
    (expansion raises D)."""
    s = dx.system_by_key(key)
    parts = {}
    for name, sh in (('xs', {'sigma_a': 1.0, 'nu_sigma_f': 1.0, 'D': 0.0, 'scatter': 0.0}),
                     ('leakage', dx.S_LEAK), ('removal', dx.S_REMOVAL), ('all', dx.S_ONE)):
        parts[name] = fb.reactivity_coefficients(s, model(s, expansion(sh)))['alpha_salt_per_K']
    record_property('de8_split', parts)
    tot = parts['xs']+parts['leakage']+parts['removal']
    big = max(abs(parts[k]) for k in ('xs', 'leakage', 'removal'))
    assert abs(tot-parts['all']) <= 1e-6*big, (tot, parts)
    if s.G == 1:
        assert parts['removal'] == 0.0
    if key[0] == 'tZ':
        assert abs(parts['xs']/-4.952e-6-1.0) <= 1e-3
        assert abs(parts['leakage']/-4.952e-6-1.0) <= 1e-3
    if key[0] == 'tZ2':
        assert parts['leakage'] < 0 and parts['removal'] != 0.0


def test_de3_reactivity_moves_d_and_scatter_not_xs_only():
    """Addition (kills a k_of that ignores D or scatter): on tZ2 64 the
    leakage-only and the removal-only coefficients are not zero and differ
    from each other; on the reflecting tN2 the leakage-only coefficient is
    small (the specified 4.1e-10 /K at 256 cells, judged only in order: below
    1e-8) and the removal-only one is not."""
    s = dx.tZ2(64)
    a_leak = fb.reactivity_coefficients(s, model(s, expansion(dx.S_LEAK)))['alpha_salt_per_K']
    a_rem = fb.reactivity_coefficients(s, model(s, expansion(dx.S_REMOVAL)))['alpha_salt_per_K']
    assert a_leak < -1e-6 and abs(a_rem) > 1e-6 and a_leak != a_rem
    t = dx.system_by_key(('tN2', 32))
    a_leak = fb.reactivity_coefficients(t, model(t, expansion(dx.S_LEAK)))['alpha_salt_per_K']
    a_rem = fb.reactivity_coefficients(t, model(t, expansion(dx.S_REMOVAL)))['alpha_salt_per_K']
    assert abs(a_leak) < 1e-8 and abs(a_rem) > 1e-6


# ===========================================================================
# DE-6 refusals
# ===========================================================================

@pytest.mark.parametrize('bv', [math.nan, math.inf, -math.inf, 'x', None, 1j, True])
def test_de6_beta_v_not_finite_real(bv):
    """DE-6: a non-finite or non-real beta_V raises ValueError naming it."""
    with pytest.raises(ValueError, match='beta_V'):
        dv.SaltExpansion(bv, {'sigma_a': 1.0})


@pytest.mark.parametrize('shares, word', [
    ({'sigma_a': 1.5}, 'sigma_a'), ({'sigma_a': -0.1}, 'sigma_a'),
    ({'sigma_a': 1.0, 'D': 1.0000001}, 'D'), ({'sigma_a': 1.0, 'scatter': [0.5, -0.5]}, 'scatter'),
    ({'sigma_a': 1.0, 'nu_sigma_f': math.nan}, 'nu_sigma_f'),
    ({'sigma_a': 1.0, 'chi': 1.0}, 'unknown'), ({'nu_sigma_f': 1.0}, 'sigma_a'),
    ({'sigma_a': [[1.0]]}, 'sigma_a'), ([('sigma_a', 1.0)], 'shares')])
def test_de6_share_refusals(shares, word):
    """DE-6: a share outside [0, 1] or not finite, an unknown key, sigma_a
    missing, a 2-D share, shares not a dict: ValueError naming the cause."""
    with pytest.raises(ValueError, match=word):
        dv.SaltExpansion(BV, shares)


def test_de6_share_edges_accepted():
    """DE-6 boundary: shares exactly 0.0 and 1.0 are accepted."""
    e = dv.SaltExpansion(BV, {'sigma_a': 0.0, 'nu_sigma_f': 1.0, 'D': [0.0, 1.0]})
    assert not e.is_zero


@pytest.mark.parametrize('key', ['sigma_a', 'nu_sigma_f', 'D', 'scatter'])
def test_de6_share_wrong_length(key):
    """DE-6: a share of the wrong length raises ValueError naming the share
    when used on a system (3 values on the 2-G tN2; 2 on the 1-G tZ)."""
    sh = {'sigma_a': 1.0, key: [0.5, 0.5, 0.5]}
    e = dv.SaltExpansion(BV, sh)
    s = dx.system_by_key(('tN2', 32))
    with pytest.raises(ValueError, match=key):
        e.derivatives(s)
        e.leakage_derivatives(s)
        e.removal_derivatives(s)
    with pytest.raises(ValueError, match=key):
        fb.augmented_block(s, model(s, e), 1.0)
    t = dx.system_by_key(('tZ', 64))
    e2 = dv.SaltExpansion(BV, {'sigma_a': 1.0, key: [0.5, 0.5]})
    with pytest.raises(ValueError, match=key):
        fb.reactivity_coefficients(t, model(t, e2))


@functools.lru_cache(maxsize=None)
def _cell_system():
    from msrnoise import surrogate
    s = dx.system_by_key(('tZ', 32))
    p = dx.medium_arrays(s)
    n = 32

    def cells(a):
        return np.repeat(np.asarray(a, dtype=float)[:, None], n, axis=1)
    st = surrogate.lambda_mode(s.mesh, cells(p['D']), cells(p['v']), cells(p['sigma_a']),
                               cells(p['nu_sigma_f']), s.precursors, u=p['u'],
                               left=s.faces[0], right=s.faces[1], loop_time_s=s.loop_time_s,
                               return_fraction=s.return_fraction, refine=1)
    return ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name='tZ32-cells')


def test_de6_cell_system_refused():
    """DE-6: a per-cell system (noise_sim.CellSystem) refuses SaltExpansion
    in derivatives, the kernel and reactivity_coefficients, naming the
    per-cell system; production channels still work on it."""
    c = _cell_system()
    e = expansion(dx.S_MIX)
    with pytest.raises(ValueError, match='per-cell'):
        e.derivatives(c)
    with pytest.raises(ValueError, match='per-cell'):
        e.leakage_derivatives(c)
    with pytest.raises(ValueError, match='per-cell'):
        e.removal_derivatives(c)
    with pytest.raises(ValueError, match='per-cell'):
        fb.augmented_block(c, model(c, e), 1.0)
    with pytest.raises(ValueError, match='per-cell'):
        fb.reactivity_coefficients(c, model(c, e))
    fb.augmented_block(c, model(c, fb.ProductionChannels(fx.ALPHA_S, 0.0)), 1.0)


def test_de6_at_power_solve_accepts_expansion():
    """DE-6, at_power's handling of a SaltExpansion model: at_power.solve with a SaltExpansion(2.0e-4, S-mix) model at 8 MW
    returns a state with per-cell D and scatter, D the expansion law at the stored
    node salt temperatures (D_ref (1 + beta_V s_D T_j), within the Picard
    tolerance), and its record carries 'D_scatter'."""
    from msrnoise import at_power
    import at_power_exact as apx
    s = apx.ap_m(32)
    st = at_power.solve(s, model(s, expansion(dx.S_MIX)))
    assert st.D is not None and st.scatter is not None
    assert st.D.shape == (1, 32) and st.scatter.shape == (1, 1, 32)
    assert float(st.salt_K.max()) > 1.0
    D_law = 1.0*(1.0+BV*dx.S_MIX['D']*st.salt_K[st.partition['node_of_cell']])
    assert np.abs(st.D[0]-D_law).max() <= 1e-9
    assert st.record['D_scatter']['refine'] == 1


def test_de6_at_power_kernel_refuses_a_state_without_its_d_law():
    """DE-6: at_power.kernel on the state of production
    channels whose model is replaced by a SaltExpansion
    (dataclasses.replace; nonzero temperatures, no per-cell D) raises
    ValueError naming the cause (the state lacks the per-cell D and scatter
    of the model's laws); the kernel accepts the solved SaltExpansion
    state."""
    import dataclasses
    from msrnoise import at_power
    import at_power_exact as apx
    s = apx.ap_m(32)
    st = at_power.solve(s, model(s, fb.ProductionChannels(apx.ALPHA_S, apx.ALPHA_G)))
    bad = dataclasses.replace(st, feedback=model(s, expansion(dx.S_MIX)))
    modes, dets = [ns.absorption_mode('a')], [ns.Detector('d', groups=0)]
    with pytest.raises(ValueError, match='no per-cell D and scatter'):
        at_power.kernel(bad, modes, dets, [1.0])
    good = at_power.solve(s, model(s, expansion(dx.S_MIX)))
    k = at_power.kernel(good, modes, dets, [1.0])
    assert np.all(np.isfinite(k['K']))
    assert k['record']['accounting']['effects']['salt_temperature.density']['role'] == 'feedback'


def test_de6_time_domain_refuses_expansion():
    """DE-6: time_domain.from_noise_system with a SaltExpansion model raises
    ValueError naming salt expansion; with production channels it
    builds."""
    from msrnoise import time_domain
    s = dx.system_by_key(('tZ', 32))
    with pytest.raises(ValueError, match='SaltExpansion'):
        time_domain.from_noise_system(s, feedback=model(s, expansion(dx.S_MIX)))
    time_domain.from_noise_system(s, feedback=model(s, fb.ProductionChannels(fx.ALPHA_S, 0.0)))


def test_de6_feedback_model_accepts_expansion_only_among_new_objects():
    """DE-6 (the API): FeedbackModel accepts SaltExpansion, and still refuses
    any other object; describe() names the form and the specification."""
    s = dx.system_by_key(('tZ', 32))
    e = expansion(dx.S_MIX)
    m = model(s, e)
    assert m.channels is e
    d = e.describe()
    assert d['form'] == 'expansion' and d['beta_V_per_K'] == BV
    assert d['shares'] == {'sigma_a': 0.8, 'nu_sigma_f': 1.0, 'D': 0.9, 'scatter': 0.7}
    assert d['card'] == 'docs/METHODS.md, "Salt expansion"'
    with pytest.raises(ValueError):
        fb.FeedbackModel(thermal(s), object())
    d2 = dv.SaltExpansion(BV, {'sigma_a': 0.5}).describe()
    assert d2['shares'] == {'sigma_a': 0.5, 'nu_sigma_f': 1.0, 'D': 1.0, 'scatter': 1.0}
