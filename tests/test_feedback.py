"""msrnoise.feedback: temperature reactivity
feedback and the closed-loop noise kernel.

Criteria, each against a reference written in
tests/feedback_exact.py from the specification (the model definitions), never from
msrnoise.feedback:

* Z-1  zero limit, bitwise against noise_sim.kernel (C1-C4 and the three
       configs/noise systems, production and derivative zero forms, nodes 1
       and 'cells'; the inlet-temperature mode exactly 0);
* Z-2  route A forced through the augmented block at zero coefficients:
       ||dx_A - dx_open||_inf <= 10 kappa_1(A_aug) eps ||dx_open||_inf;
* PK-1 the stagnant tS (16, 64 and graded 32 cells), both node choices,
       every channel setting, against the point-kinetics reference in mpmath at 50 digits:
       |K - K_PK| <= 10 kappa_1(A_aug) eps |w|^T |dx_PK|, and the same
       relative rule on both temperatures and the power;
* PK-2 the point-kinetics reference with Q = 0 against analytical.g_uniform_1g, and the point-kinetics
       production-form closed forms against the mpmath solve, <= 1e-13;
* T-1  the thermal block driven by an exact cell-average power against the
       exact transport solution: e_512/e_1024 in [1.8, 2.2] where e_1024 >=
       1e-9, e_1024 <= 3e-2; nodes=1 against the closed-form 2 x 2 transfer,
       <= 1e-12;
* FX-1 nodes=1 closed loop on C2, C3, C4 and tZ (512 cells) against the
       exact loop algebra on F6 columns: max_g rel <= 2e-2 where R_c est <=
       2e-3;
* CAL-1 reactivity_coefficients: |alpha_FV/alpha - 1| <= 1e-6;
* B-1  componentwise backward error of every route-A solve of PK-1 (1e-12)
       and FX-1 (1e-10) against the augmented block;
* FL-1 thermal_above_omega_res equals the thermal flag; the noise_sim flags pass through;
* R-1  refusals.

C = 10, eps = 2^-52, kappa_1 = ||A||_1 ||A^-1||_1 of the matrix the route
factors from its dense double-precision inverse (specified constraints).

Additions of the test (each named in its docstring): Z-2's thermal
pass-through and a zero-coefficient PK-1 row (the short-circuit's
temperatures against the point-kinetics reference), T-1 on a graded refinement pair and on the inlet
input, CAL-1 on the 16-cell RT-1 fixtures (where |k0 - 1| is large enough
to tell rho = 1 - k0/k from 1 - 1/k) and the stagnant analytic path, FL-1 on
a graded critical system, the record's keys. Later additions:
PK-1's rule on the full
derivative form (sigma_a and nu_sigma_f terms), a fission-only derivative
channel, the density constructor and an absolute fission mode, with
explicit multi-cell node edges; the density constructor's the channel arrays and
its uniform-temperature reactivity; the is_zero rule per coefficient; the thermal flag
on explicit multi-cell nodes; the reported backward errors against the
exact Oettli-Prager measure; the inlet input on the graded T-1 pair; K and
K_open as separate arrays in Z-1. Further additions: the
density constructor's share refusals, and the zero short-circuit's thermal
backward error against the measure of its thermal solve in Z-1.

Default leg: every criterion, with Z-2 on every fifth case frequency (plus
the last) and T-1 on the 512/1024 pairs only. MSRNOISE_FB_FULL=1 runs Z-2 on
every case frequency and adds the 128- and 256-cell T-1 meshes (reported).
"""
from __future__ import annotations

import functools
import os

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from msrnoise import analytical, config, feedback as fb, noise_sim as ns
from msrnoise.mesh import slab_1d
from msrnoise.workflows import run_noise

import feedback_exact as fx

FULL = os.environ.get('MSRNOISE_FB_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_FB_FULL=1')

EPS = fx.EPS
C = fx.C_KAPPA


def make_feedback(system, channel, r_T=0.0, nodes=1):
    """A FeedbackModel with the AP-toy thermal values of the system."""
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'],
                         conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                         loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                         nodes=nodes)
    form, cs, cg = channel
    if form == 'production':
        ch = fb.ProductionChannels(alpha_salt_per_K=cs, alpha_graphite_per_K=cg)
    else:
        ch = fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg)
    return fb.FeedbackModel(thermal=tm, channels=ch)


def same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def state_of(mr, k):
    """noise_sim.mode_responses' state of mode k: (phi group-major, C)."""
    return np.concatenate([mr['delta_phi'][k].ravel(), mr['delta_c'][k].ravel()])


ZERO_PROD = ('production', 0.0, 0.0)
ZERO_DERIV = ('derivative', 0.0, 0.0)


# ===========================================================================
# Z-1 zero limit, bitwise
# ===========================================================================

Z1_SYSTEMS = ('C1', 'C2', 'C3', 'C4')+fx.NOISE_CONFIG_NAMES


@functools.lru_cache(maxsize=None)
def z1_inputs(name):
    """(system, modes, detectors, omega): the fixture modes and detectors at
    the case frequencies for C1-C4; a configs/noise system with its own
    modes, detectors and grid (as run_noise builds them)."""
    if name in fx.CASE_NAMES:
        system, omega = fx.case(name)
        return system, tuple(fx.fixture_modes(system)), tuple(fx.fixture_detectors(system)), omega
    c = config.load_noise_sim(fx.NOISE_CONFIGS/f'{name}.yaml')
    system = ns.system_from_case(c['base_case'])
    _, omega = config.noise_frequency_axes(c['frequency'])
    return (system, tuple(run_noise.build_modes(c)), tuple(run_noise.build_detectors(c)),
            np.asarray(omega))


@functools.lru_cache(maxsize=None)
def open_kernel(name):
    system, modes, dets, omega = z1_inputs(name)
    return ns.kernel(system, modes, dets, omega)


@pytest.mark.parametrize('nodes', (1, 'cells'))
@pytest.mark.parametrize('zero', (ZERO_PROD, ZERO_DERIV), ids=('production', 'derivative'))
@pytest.mark.parametrize('name', Z1_SYSTEMS)
def test_z1_zero_limit_is_noise_sim_bitwise(name, zero, nodes):
    """Z-1: with every coefficient exactly 0.0, feedback.kernel returns K,
    y0, backward_error, the band flags and the advected flags bitwise equal
    to noise_sim.kernel on the same modes, detectors and grid; an inlet
    mode (flowing systems, placed second among the modes) gives K exactly
    0. Also K_open is noise_sim's K bitwise."""
    system, modes, dets, omega = z1_inputs(name)
    ref = open_kernel(name)
    fm = make_feedback(system, zero, 0.0, nodes)
    assert fm.is_zero
    all_modes = list(modes)
    inlet = system.kind == 'flowing'
    if inlet:
        all_modes.insert(1, fb.inlet_temperature_mode('T_inlet'))
    got = fb.kernel(system, fm, all_modes, dets, omega)
    cols = [i for i, m in enumerate(all_modes) if isinstance(m, ns.Mode)]
    for key in ('omega_rad_s', 'f_hz', 'y0', 'below_verified_band', 'above_verified_band'):
        assert same_bits(got[key], ref[key]), key
    assert same_bits(np.take(got['K'], cols, axis=2), ref['K'])
    assert same_bits(np.take(got['K_open'], cols, axis=2), ref['K'])
    assert same_bits(np.take(got['backward_error'], cols, axis=1), ref['backward_error'])
    assert same_bits(np.take(got['advected_above_omega_res'], cols, axis=1),
                     ref['advected_above_omega_res'])
    if inlet:
        k_in = got['K'][:, :, 1]
        assert k_in.dtype == complex and np.all(k_in == 0)
        assert np.all(np.isfinite(got['dT_salt'][:, 1])) and np.any(got['dT_salt'][:, 1] != 0)
    assert got['record']['zero_short_circuit'] is True
    # K and K_open are separate arrays (with and without an
    # inlet mode), so an in-place edit of K leaves K_open noise_sim's K
    assert got['K'] is not got['K_open']
    assert not np.shares_memory(got['K'], got['K_open'])
    got['K'][...] = 1.0+1.0j
    assert same_bits(np.take(got['K_open'], cols, axis=2), ref['K'])


Z1_BE_CASES = (('C2', ZERO_PROD, 'cells', 0.5, (0.1, 10.0)),
               ('C1', ZERO_DERIV, 'cells', 0.0, (1e-4, 1.0)))


@pytest.mark.parametrize('cid,zero,nodes,r_T,omega', Z1_BE_CASES, ids=('C2', 'C1'))
def test_z1_short_circuit_thermal_backward_error(cid, zero, nodes, r_T, omega, record_property):
    """Addition: in the zero short-circuit the
    temperatures solve T(omega) theta = b_T,m + P X_m alone (closed loop), so
    thermal_backward_error is the componentwise (Oettli-Prager) backward
    error of the returned theta for that system: q_i = |T theta - r|_i /
    (|T||theta| + |r|)_i, r = b_T,m - coupling X_m, X_m the returned
    noise_sim state. T, coupling and b_T,m are taken from augmented_block
    (its T and coupling parts and the thermal rows of its rhs), X_m and
    theta from the returned states. Checks: (1) the reported value equals
    this measure evaluated in double, within rtol 1e-12 (the two
    evaluations differ only in the last bits of complex abs); (2) it lies
    within the double-evaluation rounding bound of the same measure
    evaluated exactly (feedback_exact.backward_error_exact, 50 digits);
    (3) every value is > 0 (nodes 'cells': a zero maximum needs all 2 n_T
    residual rows to evaluate to exactly 0), so a reported 0 fails (1). C2
    (r_T = 0.5, an inlet mode second) and the stagnant C1, every fixture
    mode."""
    s, _ = fx.case(cid)
    fm = make_feedback(s, zero, r_T, nodes)
    assert fm.is_zero
    modes = list(fx.fixture_modes(s))
    if s.kind == 'flowing':
        modes.insert(1, fb.inlet_temperature_mode('T_in'))
    kr = fb.kernel(s, fm, modes, [ns.Detector('d', groups=0)], omega, return_states=True)
    assert kr['record']['zero_short_circuit'] is True
    N = s.n*(s.G+s.C)
    want = np.empty((len(omega), len(modes)))
    worst = 0.0
    for k, w in enumerate(omega):
        ab = fb.augmented_block(s, fm, w, modes)
        assert ab['n_state'] == N and ab['T'].shape == (2*s.n, 2*s.n)
        T, P = ab['T'], ab['coupling']
        for m in range(len(modes)):
            x = np.ascontiguousarray(kr['states'][k, m, :N])
            th = np.ascontiguousarray(kr['states'][k, m, N:])
            r = ab['rhs'][m][N:]-P@x
            res = np.abs(T@th-r)
            den = np.abs(T)@np.abs(th)+np.abs(r)
            assert np.all(den > 0)
            want[k, m] = float(np.max(res/den))
            if k == 0:
                ex = fx.backward_error_exact(T, th, r, 0)
                d = abs(kr['thermal_backward_error'][k, m]-ex['all'])
                worst = max(worst, d/ex['bound_all'])
                assert d <= ex['bound_all'], (w, modes[m].name,
                                              kr['thermal_backward_error'][k, m], ex['all'])
    record_property('z1_thermal_be', want.tolist())
    record_property('z1_thermal_be_exact_worst_diff_over_bound', worst)
    assert np.all(want > 0), want
    np.testing.assert_allclose(kr['thermal_backward_error'], want, rtol=1e-12, atol=0)


# ===========================================================================
# Z-2 forced augmented route at zero
# ===========================================================================

def _z2_indices(n):
    idx = list(range(0, n, 5))
    if n-1 not in idx:
        idx.append(n-1)
    return idx if not FULL else list(range(n))


@pytest.mark.parametrize('cid', ('C1', 'C2', 'C3', 'C4'))
def test_z2_forced_augmented_route_at_zero(cid, record_property):
    """Z-2: route A forced through the augmented block (_force_augmented)
    with zero production coefficients, nodes=1, the fixture modes and the
    case frequencies (default: every fifth and the last; FULL: every one):
    ||dx_A - dx_open||_inf <= 10 kappa_1(A_aug) eps ||dx_open||_inf, dx_open
    from noise_sim.mode_responses. Addition: the forced route's
    temperatures against the zero short-circuit's (T theta = b_T + P X_m)
    under the same rule, relative to max |theta|."""
    system, omega = fx.case(cid)
    modes = fx.fixture_modes(system)
    dets = fx.fixture_detectors(system)
    fm = make_feedback(system, ZERO_PROD)
    idx = _z2_indices(omega.size)
    om = omega[idx]
    forced = fb.kernel(system, fm, modes, dets, om, _force_augmented=True, return_states=True)
    short = fb.kernel(system, fm, modes, dets, om, return_states=True)
    assert forced['record']['forced_augmented'] and not forced['record']['zero_short_circuit']
    N = system.n*(system.G+system.C)
    worst = 0.0
    for k, w in enumerate(om):
        mr = ns.mode_responses(system, modes, w)
        kap = fx.kappa_1(fb.augmented_block(system, fm, w)['matrix'])
        bound = C*kap*EPS
        for m in range(len(modes)):
            x0 = state_of(mr, m)
            xa = forced['states'][k, m, :N]
            r = np.abs(xa-x0).max()/(bound*np.abs(x0).max())
            worst = max(worst, r)
            assert r <= 1.0, (cid, w, m, r)
            t_f, t_s = forced['states'][k, m, N:], short['states'][k, m, N:]
            assert np.abs(t_f-t_s).max() <= bound*np.abs(t_s).max(), (cid, w, m)
    record_property('z2_worst_err_over_bound', worst)


# ===========================================================================
# PK-1, PK-2, B-1 (stagnant) and the zero-coefficient row
# ===========================================================================

PK_MESHES = (16, 64, 'graded32')
PK_OMEGA = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 1e2, 1e3)
PK_CHANNELS = {'prod_D10': fx.PROD_APTOY, 'prod_salt': fx.PROD_SALT,
               'prod_graphite': fx.PROD_GRAPHITE, 'deriv_abs': fx.DERIV_ABS,
               'zero': ZERO_PROD}


def pk_modes():
    return (ns.absorption_mode('abs_rel'), ns.fission_mode('fis_rel', groups=(1.0,)),
            ns.source_mode('src'))


def pk_detectors():
    return (ns.Detector('uni_abs', groups=0), ns.Detector('uni_own', normalization='own'))


def pk_mode_inputs(system):
    """The reference's normalized mode terms of the uniform modes: relative absorption
    a = sigma_a/nu_sigma_f, relative fission f = 1, source q = 1/(nu_sigma_f
    phi0)."""
    nu = float(system.medium['nu_sigma_f'])
    sa = float(system.medium['sigma_a'])
    phi0 = float(system.phi0[0, 0])
    return (dict(a=sa/nu), dict(f=1.0), dict(q=1.0/(nu*phi0)))


@functools.lru_cache(maxsize=None)
def pk_reference(channel, omega):
    s = fx.tS(16)
    med = s.medium
    th = fx.thermal_params(s)
    return tuple(fx.pk_lumped(omega, v=med['v'], nu_sigma_f=med['nu_sigma_f'],
                              precursors=s.precursors, th=th, channel=channel, mode=m)
                 for m in pk_mode_inputs(s))


@functools.lru_cache(maxsize=None)
def pk_run(mesh_key, nodes, ckey):
    """Route A on tS: the kernel (states), kappa_1(A_aug) and the B-1
    backward errors per omega and mode."""
    s = fx.tS(mesh_key)
    fm = make_feedback(s, PK_CHANNELS[ckey], 0.0, nodes)
    modes, dets = pk_modes(), pk_detectors()
    kr = fb.kernel(s, fm, modes, dets, PK_OMEGA, return_states=True)
    kap, be = [], []
    for k, w in enumerate(PK_OMEGA):
        ab = fb.augmented_block(s, fm, w, modes)
        kap.append(fx.kappa_1(ab['matrix']))
        be.append([fx.backward_error(ab['matrix'], kr['states'][k, m], ab['rhs'][m])
                   for m in range(len(modes))])
    return kr, np.array(kap), np.array(be)


def test_pk_fixture_is_the_point_kinetics_system():
    """The reference's preconditions on tS: uniform 1-G stagnant, sigma_a ==
    nu_sigma_f exactly, flat phi0 (unit production), one precursor family."""
    for key in PK_MESHES:
        s = fx.tS(key)
        assert s.kind == 'stagnant' and s.G == 1
        assert s.medium['sigma_a'] == s.medium['nu_sigma_f']
        assert np.all(s.phi0 == s.phi0[0, 0])
        assert abs(float(np.sum(s.medium['nu_sigma_f']*s.phi0*s.mesh.cell_widths))-1) < 1e-14
    assert fx.tS('graded32').mesh.cell_widths.max()/fx.tS('graded32').mesh.cell_widths.min() \
        == pytest.approx(1.05**31, rel=1e-12)


@pytest.mark.parametrize('ckey', tuple(PK_CHANNELS))
@pytest.mark.parametrize('nodes', (1, 'cells'))
@pytest.mark.parametrize('mesh_key', PK_MESHES)
def test_pk1_point_kinetics_with_lumped_feedback(mesh_key, nodes, ckey, record_property):
    """PK-1: route A on tS against the point-kinetics reference (mpmath, 50 digits) at the nine
    frequencies, uniform modes (relative absorption, relative fission,
    source) and uniform detectors (absolute, own): |K - K_PK| <= 10
    kappa_1(A_aug) eps |w|^T |dx_PK|; max_j |dT_j - dT_PK| <= 10 kappa_1
    eps max|dT_PK| for the salt and graphite temperatures of every node, and
    the same for the power dP/P0. The 'zero' channel row is an addition: the
    zero short-circuit's temperatures and power against the point-kinetics reference with Q = 0."""
    s = fx.tS(mesh_key)
    kr, kap, _ = pk_run(mesh_key, nodes, ckey)
    dets = pk_detectors()
    rows = [fx.detector_row(s, d) for d in dets]
    phi0 = float(s.phi0[0, 0])
    worst = 0.0
    for k, w in enumerate(PK_OMEGA):
        bound = C*kap[k]*EPS
        refs = pk_reference(PK_CHANNELS[ckey], w)
        for m, ref in enumerate(refs):
            p = fx.to_complex(ref['p'])
            dx_phi = np.full(s.n, phi0*p)
            for j, (d, wrow) in enumerate(zip(dets, rows)):
                K_pk = complex(wrow@dx_phi)
                lim = bound*float(np.abs(wrow)@np.abs(dx_phi))
                err = abs(kr['K'][k, j, m]-K_pk)
                worst = max(worst, err/lim)
                assert err <= lim, (mesh_key, nodes, ckey, w, m, d.name, err/lim)
            for key, out in (('T', kr['dT_salt'][k, m]), ('Gamma', kr['dT_graphite'][k, m])):
                t = fx.to_complex(ref[key])
                err = np.abs(out-t).max()
                worst = max(worst, err/(bound*abs(t)))
                assert err <= bound*abs(t), (mesh_key, nodes, ckey, w, m, key)
            pw = fx.to_complex(ref['power'])
            assert abs(kr['power'][k, m]-pw) <= bound*abs(pw), (mesh_key, nodes, ckey, w, m)
    record_property('pk1_worst_err_over_bound', worst)


@pytest.mark.parametrize('ckey', tuple(k for k in PK_CHANNELS if k != 'zero'))
@pytest.mark.parametrize('nodes', (1, 'cells'))
@pytest.mark.parametrize('mesh_key', PK_MESHES)
def test_b1_backward_error_stagnant(mesh_key, nodes, ckey, record_property):
    """B-1 (stagnant): the componentwise backward error of every route-A
    solve of PK-1 against the augmented block (matrix and right side from
    augmented_block) <= 1e-12; the kernel's own backward_error record agrees
    with that bound."""
    _, _, be = pk_run(mesh_key, nodes, ckey)
    kr = pk_run(mesh_key, nodes, ckey)[0]
    record_property('b1_stagnant_max', float(be.max()))
    assert be.max() <= 1e-12
    assert kr['backward_error'].max() <= 1e-12


@pytest.mark.parametrize('omega', PK_OMEGA)
def test_pk2_reference_sanity(omega):
    """PK-2: the point-kinetics reference with Q = 0 (no coefficient) against analytical.g_uniform_1g
    (an absolute absorption of 1/cm; the relative mode is sigma_a times it)
    <= 1e-13 relative; the production-form closed forms of the point-kinetics reference against the
    mpmath solve <= 1e-13 for the three production settings."""
    s = fx.tS(16)
    med, th = s.medium, fx.thermal_params(s)
    phi0 = float(s.phi0[0, 0])
    ref = fx.pk_lumped(omega, v=med['v'], nu_sigma_f=med['nu_sigma_f'], precursors=s.precursors,
                       th=th, channel=ZERO_PROD, mode=dict(a=med['sigma_a']/med['nu_sigma_f']))
    g = complex(analytical.g_uniform_1g(np.array([omega]), phi0, med['v'], med['nu_sigma_f'],
                                        s.precursors)[0])*med['sigma_a']
    assert abs(phi0*fx.to_complex(ref['p'])-g) <= 1e-13*abs(g)
    for ch in (fx.PROD_APTOY, fx.PROD_SALT, fx.PROD_GRAPHITE):
        pa, pf = fx.pk_closed_forms(omega, v=med['v'], nu_sigma_f=med['nu_sigma_f'],
                                    precursors=s.precursors, th=th, alpha_s=ch[1], alpha_g=ch[2])
        ra = fx.pk_lumped(omega, v=med['v'], nu_sigma_f=med['nu_sigma_f'],
                          precursors=s.precursors, th=th, channel=ch, mode=dict(a=1.0))['p']
        rf = fx.pk_lumped(omega, v=med['v'], nu_sigma_f=med['nu_sigma_f'],
                          precursors=s.precursors, th=th, channel=ch, mode=dict(f=1.0))['p']
        assert abs(complex(pa)-complex(ra)) <= 1e-13*abs(complex(ra))
        assert abs(complex(pf)-complex(rf)) <= 1e-13*abs(complex(rf))


# ===========================================================================
# T-1 thermal transport
# ===========================================================================

T1_OMEGA = (1e-4, 1e-2, 0.1, 0.5, 1.0)
T1_LOOPS = tuple((tau, r) for tau in (None, 0.0, 8.0) for r in (0.0, 0.5, 1.0))
T1_MESHES = ('u512', 'u1024', 'g512', 'g1024')+(('u128', 'u256') if FULL else ())


@functools.lru_cache(maxsize=None)
def t1_mesh(key):
    if key.startswith('u'):
        return slab_1d(fx.L_CM, int(key[1:]))
    g = fx.graded_mesh(512, 1.01)
    return g if key == 'g512' else fx.split_mesh(g)


def t1_system(mesh, loop):
    """A flowing NoiseSystem on the mesh (msr_1g_flowing, u = 20 cm/s; any
    positive phi0: the thermal block with zero channels does not read it)."""
    med, pre = fx.material('msr_1g_flowing')
    phi0 = np.full(mesh.n_cells, 1.0/(med['nu_sigma_f']*mesh.length))
    return ns.NoiseSystem('flowing', mesh, dict(med), list(pre), phi0, (0.1, 1e3), loop, 1.0,
                          name='T-1')


@functools.lru_cache(maxsize=None)
def t1_errors(key):
    """{(omega, tau, r_T, shape): (e_T, e_Gamma)} and the inlet input's
    {(omega, tau, r_T): e} on one mesh: e = max_j |T_FV,j - T_ex,j| /
    max_j |T_ex,j| against the exact cell averages."""
    mesh = t1_mesh(key)
    edges = np.concatenate([[0.0], np.cumsum(mesh.cell_widths)])
    pis = {sh: fx.node_power_fractions(edges, sh) for sh in fx.POWER_SHAPES}
    n = mesh.n_cells
    out, inl = {}, {}
    for w in T1_OMEGA:
        th = fx.thermal_params(t1_system(mesh, 8.0))
        pieces = {sh: fx.thermal_exact(edges, w, th, sh) for sh in fx.POWER_SHAPES}
        for tau, r in T1_LOOPS:
            s = t1_system(mesh, tau)
            fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'],
                                                  th['gamma'], r, nodes='cells'),
                                  fb.ProductionChannels(0.0, 0.0))
            tb = fb.thermal_block(s, fm, w)
            lu = splu(tb['matrix'])
            H = 0.0 if tau is None else r*np.exp(-1j*w*tau)
            for sh in fx.POWER_SHAPES:
                th_fv = lu.solve(tb['power_input']@pis[sh]+0j)
                T_ex, G_ex = fx.thermal_exact_averages(pieces[sh], H, pis[sh]/mesh.cell_widths)
                out[(w, tau, r, sh)] = (np.abs(th_fv[:n]-T_ex).max()/np.abs(T_ex).max(),
                                        np.abs(th_fv[n:]-G_ex).max()/np.abs(G_ex).max())
            # inlet input: T(0) = dT_in + H T(L), zero power
            hom, _, _, emL, _, _ = pieces['uniform']
            T_in = hom/(1-H*emL)
            th_fv = lu.solve(tb['inlet_input']+0j)
            inl[(w, tau, r)] = np.abs(th_fv[:n]-T_in).max()/np.abs(T_in).max()
    return out, inl


def _order_check(coarse, fine, label):
    judged = 0
    worst_fine, ratios = 0.0, []
    for key, (e_f, _) in fine.items():
        e_c = coarse[key][0]
        worst_fine = max(worst_fine, e_f)
        if e_f >= 1e-9:
            judged += 1
            ratios.append(e_c/e_f)
            assert 1.8 <= e_c/e_f <= 2.2, (label, key, e_c, e_f)
    return judged, worst_fine, ratios


def test_t1_uniform_order_and_accuracy(record_property):
    """T-1: the thermal block ('cells', zero channels) driven by the exact
    cell integrals of P0 pi(x) (uniform, 1 + x/L, cos(pi x/L)), r_T in {0,
    0.5, 1} on an open inlet, tau_L = 0 and 8 s, omega in {1e-4, 1e-2, 0.1,
    0.5, 1} rad/s, against the exact cell averages: e_512/e_1024 in [1.8,
    2.2] wherever e_1024 >= 1e-9, and e_1024 <= 3e-2."""
    e512, _ = t1_errors('u512')
    e1024, _ = t1_errors('u1024')
    judged, worst, ratios = _order_check(e512, e1024, 'uniform')
    assert worst <= 3e-2
    assert judged >= 100
    record_property('t1_e1024_max', worst)
    record_property('t1_ratio_range', (min(ratios), max(ratios)))


def test_t1_graded_refinement_order(record_property):
    """T-1 graded mesh (ratio 1.01, 512 cells). The specification gives the graded
    mesh no tolerance of its own; the test applies the specified order
    rule to its refinement (every cell halved): e_g512/e_g1024 in [1.8,
    2.2] wherever e_g1024 >= 1e-9 (fixed before any graded value was
    seen). Catches this error: a node weight read from the cell count."""
    e5, _ = t1_errors('g512')
    e10, _ = t1_errors('g1024')
    judged, worst, ratios = _order_check(e5, e10, 'graded')
    assert judged >= 100
    record_property('t1_graded_ratio_range', (min(ratios), max(ratios)))


def test_t1_inlet_input_transport(record_property):
    """Addition to T-1 (the specified T-1 drives the power input): the inlet
    input of thermal_block, zero power, against the exact T(x) = T(0)
    e^{-a x}, T(0) = dT_in/(1 - H e^{-a L}), under T-1's two rules
    (e_512/e_1024 in [1.8, 2.2] where e_1024 >= 1e-9; e_1024 <= 3e-2).
    Catches this error: an inlet entering the last node or without the node
    weight."""
    _, i512 = t1_errors('u512')
    _, i1024 = t1_errors('u1024')
    worst, ratios = 0.0, []
    for key, e_f in i1024.items():
        worst = max(worst, e_f)
        if e_f >= 1e-9:
            ratios.append(i512[key]/e_f)
            assert 1.8 <= i512[key]/e_f <= 2.2, key
    assert worst <= 3e-2 and len(ratios) >= 30
    record_property('t1_inlet_ratio_range', (min(ratios), max(ratios)))


@full_only
def test_t1_coarse_meshes_reported(record_property):
    """FULL: the 128- and 256-cell meshes of T-1's ladder, reported (the
    specification judges e_512/e_1024 only)."""
    e128, _ = t1_errors('u128')
    e256, _ = t1_errors('u256')
    e512, _ = t1_errors('u512')
    r1 = [e128[k][0]/e256[k][0] for k in e256 if e256[k][0] >= 1e-9]
    r2 = [e256[k][0]/e512[k][0] for k in e512 if e512[k][0] >= 1e-9]
    record_property('t1_ratio_128_256', (min(r1), max(r1)))
    record_property('t1_ratio_256_512', (min(r2), max(r2)))


@pytest.mark.parametrize('ckey', ('zero', 'prod_D10'))
@pytest.mark.parametrize('sys_key', ('C2', 'C4', ('tZ', 16), ('tO', 16), ('tS', 64)))
def test_t1_one_node_closed_form(sys_key, ckey):
    """T-1 nodes=1: the module's thermal block (solved here) against the
    closed-form 2 x 2 transfer, <= 1e-12 relative, for a unit node power
    fraction and (flowing) a unit inlet temperature; r_T in {0, 0.5, 1};
    with the AP-toy production channels the block carries the direct feedback
    power e_c = alpha_c (one node, unit production)."""
    s = fx.system_by_key(sys_key)
    ch = PK_CHANNELS[ckey]
    e_s, e_g = (ch[1], ch[2])
    for r in (0.0, 0.5, 1.0):
        fm = make_feedback(s, ch, r, 1)
        th = fx.thermal_params(s, r)
        for w in T1_OMEGA+(10.0,):
            tb = fb.thermal_block(s, fm, w)
            lu = splu(tb['matrix'])
            loop = s.kind == 'flowing' and s.loop_time_s is not None
            H = r*np.exp(-1j*w*s.loop_time_s) if loop else 0.0
            (Tp, Gp), (Ti, Gi) = fx.one_node_transfer(w, th, flowing=s.kind == 'flowing', H=H,
                                                      e_s=e_s, e_g=e_g)
            got = lu.solve(tb['power_input'][:, 0]+0j)
            assert abs(got[0]-Tp) <= 1e-12*abs(Tp) and abs(got[1]-Gp) <= 1e-12*abs(Gp)
            if s.kind == 'flowing':
                got = lu.solve(tb['inlet_input']+0j)
                assert abs(got[0]-Ti) <= 1e-12*abs(Ti) and abs(got[1]-Gi) <= 1e-12*abs(Gi)
            else:
                assert np.all(tb['inlet_input'] == 0)


# ===========================================================================
# FX-1 and B-1 (flowing)
# ===========================================================================

FX_SYSTEMS = ('C2', 'C3', 'C4', ('tZ', 512))
FX_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0)
FX_CHANNELS = (fx.PROD_APTOY, fx.DERIV_ABS)
FX_MODES = ('abs', 'fis', 'inlet')


def fx_modes(system):
    return (ns.absorption_mode('abs', unit='1/cm'),
            ns.fission_mode('fis', groups=fx.all_groups(system.G)),
            fb.inlet_temperature_mode('inlet'))


@functools.lru_cache(maxsize=None)
def fx_run(sys_key, channel, r_T):
    s = fx.system_by_key(sys_key)
    fm = make_feedback(s, channel, r_T, 1)
    dets = [ns.Detector(f'g{g}', groups=g) for g in range(s.G)]
    return fb.kernel(s, fm, fx_modes(s), dets, FX_OMEGA, return_states=True), fm


def _key_id(k):
    return k if isinstance(k, str) else f'{k[0]}{k[1]}'


@pytest.mark.parametrize('sys_key', FX_SYSTEMS, ids=_key_id)
def test_fx1_flowing_closed_loop_against_exact_loop_algebra(sys_key, record_property):
    """FX-1 (nodes=1): the FV closed loop against the exact kernel (the closed-loop system
    route B on F6 columns, the exact power functional, the closed-form
    one-node transfer), the AP-toy values with r_T in {0, 1}, production and
    absorption-only derivative channels, modes absorption (1/cm, group 0),
    relative fission (all groups) and inlet temperature, uniform absolute
    detectors per group: |K_FV,g - K_ex,g|/|K_ex,g| <= 2e-2 for every group
    whose R_c est <= 2e-3 (the specified max over groups, judged group by
    group); other groups are reported as reference not resolved. The
    open-loop FV error of the same pair is recorded."""
    worst, judged, unresolved, rows = 0.0, 0, [], []
    for ch in FX_CHANNELS:
        for r in (0.0, 1.0):
            kr, _ = fx_run(sys_key, ch, r)
            for k, w in enumerate(FX_OMEGA):
                for m, mode in enumerate(FX_MODES):
                    ex = fx.fx1_exact(sys_key, w, ch, r, mode)
                    K = kr['K'][k, :, m]
                    rel = np.abs(K-ex['K'])/np.abs(ex['K'])
                    ok = ex['R_c']*ex['est'] <= 2e-3
                    ol = (float((np.abs(kr['K_open'][k, :, m]-ex['K_m'])/np.abs(ex['K_m'])).max())
                          if mode != 'inlet' else None)
                    if not ok.all():
                        unresolved.append((ch[0], r, w, mode, ex['R_c'].tolist(), ex['est']))
                    if ok.any():
                        judged += int(ok.sum())
                        worst = max(worst, float(rel[ok].max()))
                        rows.append((ch[0], r, w, mode, float(rel[ok].max()), ol))
                        assert rel[ok].max() <= 2e-2, (sys_key, ch[0], r, w, mode, rel, ol)
    record_property('fx1_worst', worst)
    record_property('fx1_judged_groups', judged)
    record_property('fx1_unresolved', unresolved)
    record_property('fx1_rows', rows)
    assert judged >= 100


@pytest.mark.parametrize('sys_key', FX_SYSTEMS, ids=_key_id)
def test_b1_backward_error_flowing(sys_key, record_property):
    """B-1 (flowing): the componentwise backward error of every route-A
    solve of FX-1 against the augmented block <= 1e-10; the kernel's record
    agrees."""
    s = fx.system_by_key(sys_key)
    worst = 0.0
    for ch in FX_CHANNELS:
        for r in (0.0, 1.0):
            kr, fm = fx_run(sys_key, ch, r)
            for k, w in enumerate(FX_OMEGA):
                ab = fb.augmented_block(s, fm, w, fx_modes(s))
                for m in range(len(FX_MODES)):
                    be = fx.backward_error(ab['matrix'], kr['states'][k, m], ab['rhs'][m])
                    worst = max(worst, be)
                    assert be <= 1e-10, (sys_key, ch[0], r, w, m, be)
            assert kr['backward_error'].max() <= 1e-10
    record_property('b1_flowing_max', worst)


# ===========================================================================
# CAL-1 coefficients
# ===========================================================================

@pytest.mark.parametrize('sys_key', ('C2', 'C3', ('tZ', 512), ('tZ', 16), ('tN1', 16)),
                         ids=_key_id)
def test_cal1_reactivity_coefficients(sys_key, record_property):
    """CAL-1: reactivity_coefficients with the AP-toy production channels
    returns |alpha_FV/alpha - 1| <= 1e-6 per channel (C2, C3, tZ at 512
    cells). Addition: the 16-cell tZ and tN1 of RT-1, whose FV k0 lies
    2.8e-5 to 4.6e-5 from 1, so the reading rho(dT) = 1 - k(0)/k(dT) (the one
    used) is told from 1 - 1/k, whose central difference is
    alpha/k0. A channel of zero coefficient gives alpha exactly 0."""
    s = fx.system_by_key(sys_key)
    r = fb.reactivity_coefficients(s, make_feedback(s, fx.PROD_APTOY))
    es = r['alpha_salt_per_K']/fx.ALPHA_S-1
    eg = r['alpha_graphite_per_K']/fx.ALPHA_G-1
    record_property('cal1', dict(salt=es, graphite=eg, k0_minus_1=r['k0']-1))
    assert abs(es) <= 1e-6 and abs(eg) <= 1e-6
    r0 = fb.reactivity_coefficients(s, make_feedback(s, fx.PROD_SALT))
    assert r0['alpha_graphite_per_K'] == 0.0
    assert abs(r0['alpha_salt_per_K']/fx.ALPHA_S-1) <= 1e-6


def test_cal1_tells_the_relative_reading_apart():
    """The 16-cell fixtures of the CAL-1 addition are far enough from k = 1:
    |k0 - 1| > 1e-5 (so 1 - 1/k would miss alpha by more than 1e-6)."""
    for key in (('tZ', 16), ('tN1', 16)):
        s = fx.system_by_key(key)
        r = fb.reactivity_coefficients(s, make_feedback(s, fx.PROD_APTOY))
        assert abs(r['k0']-1) > 1e-5


def test_cal1_stagnant_is_analytic():
    """Stagnant tS: alpha = f/nu_sigma_f - a/sigma_a exactly (k =
    nu_sigma_f/sigma_a): the production channels give alpha, the
    absorption-only derivative form -a_c/sigma_a."""
    s = fx.tS(16)
    sa = float(s.medium['sigma_a'])
    r = fb.reactivity_coefficients(s, make_feedback(s, fx.PROD_APTOY))
    assert abs(r['alpha_salt_per_K']/fx.ALPHA_S-1) <= 1e-14
    assert abs(r['alpha_graphite_per_K']/fx.ALPHA_G-1) <= 1e-14
    r = fb.reactivity_coefficients(s, make_feedback(s, fx.DERIV_ABS))
    assert abs(r['alpha_salt_per_K']/(-fx.A_S/sa)-1) <= 1e-14
    assert abs(r['alpha_graphite_per_K']/(-fx.A_G/sa)-1) <= 1e-14


# ===========================================================================
# FL-1 flags
# ===========================================================================

def d7(u, dx_max, L, eps=2e-2):
    return float(np.sqrt(2.0*eps*u**2/(dx_max*L)))


@pytest.mark.parametrize('sys_key', FX_SYSTEMS, ids=_key_id)
def test_fl1_flags_on_fx1_systems(sys_key):
    """FL-1 on the FX-1 systems: nodes=1 gives thermal_above_omega_res None;
    nodes='cells' gives omega > omega_T of the thermal flag (dx_max = L/512); the band and
    advected flags of noise_sim pass through bitwise with nonzero
    coefficients (an advected mode included), and so does K_open."""
    s = fx.system_by_key(sys_key)
    kr, _ = fx_run(sys_key, fx.PROD_APTOY, 1.0)
    assert kr['thermal_above_omega_res'] is None and kr['thermal_omega_res'] is None
    modes = (ns.absorption_mode('abs'), ns.absorption_mode('adv', ns.advected()))
    dets = [ns.Detector('d', groups=0)]
    ref = ns.kernel(s, modes, dets, FX_OMEGA)
    for nodes in (1, 'cells'):
        got = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 1.0, nodes), modes, dets, FX_OMEGA)
        for key in ('below_verified_band', 'above_verified_band', 'advected_above_omega_res',
                    'y0'):
            assert same_bits(got[key], ref[key]), key
        assert same_bits(got['K_open'], ref['K'])
        assert got['advected_omega_res'] == ref['advected_omega_res']
        if nodes == 'cells':
            wT = d7(s.u, float(s.mesh.cell_widths.max()), float(s.mesh.length))
            assert np.array_equal(got['thermal_above_omega_res'], np.asarray(FX_OMEGA) > wT)
            assert got['thermal_omega_res']['omega_T_rad_s'] == pytest.approx(wT, rel=1e-14)
        else:
            assert got['thermal_above_omega_res'] is None


@pytest.mark.parametrize('key', T1_MESHES)
def test_fl1_flag_on_t1_systems(key):
    """FL-1 on the T-1 systems: thermal_omega_res = the thermal flag with dx_max the
    largest node (cell) length; the flags at the T-1 frequencies; None for
    nodes=1."""
    mesh = t1_mesh(key)
    s = t1_system(mesh, 8.0)
    th = fx.thermal_params(s)
    for nodes, want in (('cells', d7(s.u, float(mesh.cell_widths.max()), mesh.length)),
                        (1, None)):
        fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'],
                                              th['gamma'], nodes=nodes),
                              fb.ProductionChannels(0.0, 0.0))
        got = fb.thermal_omega_res(s, fm)
        if want is None:
            assert got is None
        else:
            assert got['omega_T_rad_s'] == pytest.approx(want, rel=1e-14)
            assert min(abs(w/want-1) for w in T1_OMEGA) > 1e-3      # flags decided far from it
            assert np.array_equal(np.asarray(T1_OMEGA) > got['omega_T_rad_s'],
                                  np.asarray(T1_OMEGA) > want)


def test_fl1_kernel_flags_on_critical_cells_systems():
    """FL-1 through kernel on critical 'cells' systems: tN1 (16 cells) and a
    graded 32-cell 1-G flowing slab (widths proportional to 1.05^i), where
    dx_max differs from dx_min and the frequencies straddle the thermal flag's omega_T;
    a stagnant system gives None."""
    med, pre = fx.material('msr_1g_flowing')
    graded = ns.flowing_system(fx.graded_mesh(32, 1.05), med, pre, 8.0, 1.0,
                               verified_band_rad_s=(0.1, 1e3))
    om = np.array([0.01, 0.1, 0.25, 1.0, 100.0])
    modes = (ns.absorption_mode('abs'),)
    for s in (fx.flowing_fixture('tN1', 16), graded):
        dets = [ns.Detector('d', groups=0)]
        got = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 0.5, 'cells'), modes, dets, om)
        wT = d7(s.u, float(s.mesh.cell_widths.max()), float(s.mesh.length))
        assert np.array_equal(got['thermal_above_omega_res'], om > wT)
        assert np.min(np.abs(om/wT-1)) > 0.05
    s = fx.tS(16)
    got = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 0.0, 'cells'), modes,
                    [ns.Detector('d', groups=0)], om)
    assert got['thermal_above_omega_res'] is None


# ===========================================================================
# R-1 refusals
# ===========================================================================

def _tm(**kw):
    base = dict(power_W=8e6, salt_heat_capacity_J_per_K=1.8e6,
                graphite_heat_capacity_J_per_K=6.444e6, conductance_W_per_K=3.6e4,
                salt_power_fraction=0.934)
    base.update(kw)
    return fb.ThermalModel(**base)


@pytest.mark.parametrize('kw, cause', [
    (dict(power_W=float('nan')), 'power_W'),
    (dict(power_W=float('inf')), 'power_W'),
    (dict(power_W=-1.0), 'power_W'),
    (dict(salt_heat_capacity_J_per_K=float('nan')), 'salt_heat_capacity'),
    (dict(salt_heat_capacity_J_per_K=0.0), 'salt_heat_capacity'),
    (dict(salt_heat_capacity_J_per_K=-1.0), 'salt_heat_capacity'),
    (dict(graphite_heat_capacity_J_per_K=float('inf')), 'graphite_heat_capacity'),
    (dict(graphite_heat_capacity_J_per_K=0.0), 'graphite_heat_capacity'),
    (dict(graphite_heat_capacity_J_per_K=-2.0), 'graphite_heat_capacity'),
    (dict(conductance_W_per_K=float('nan')), 'conductance'),
    (dict(conductance_W_per_K=-1.0), 'conductance'),
    (dict(salt_power_fraction=-0.01), 'salt_power_fraction'),
    (dict(salt_power_fraction=1.01), 'salt_power_fraction'),
    (dict(salt_power_fraction=float('nan')), 'salt_power_fraction'),
    (dict(loop_return_fraction_T=-0.5), 'loop_return_fraction_T'),
    (dict(loop_return_fraction_T=1.5), 'loop_return_fraction_T'),
    (dict(loop_return_fraction_T=float('inf')), 'loop_return_fraction_T'),
    (dict(sink_conductance_W_per_K=float('nan')), 'sink_conductance'),
    (dict(sink_conductance_W_per_K=-1.0), 'sink_conductance'),
    (dict(nodes=2), 'nodes'),
    (dict(nodes=0), 'nodes'),
    (dict(nodes='node'), 'nodes'),
    (dict(nodes=True), 'nodes'),
    (dict(nodes=[[0.0, 100.0]]), 'node edges'),
    (dict(nodes=[0.0]), 'node edges'),
    (dict(nodes=[0.0, 50.0, 50.0, 100.0]), 'increasing'),
    (dict(nodes=[0.0, 60.0, 40.0, 100.0]), 'increasing'),
    (dict(nodes=[0.0, float('nan'), 100.0]), 'finite'),
])
def test_r1_thermal_model_refusals(kw, cause):
    """R-1: non-finite or negative inputs, heat capacities <= 0, gamma or
    r_T outside [0, 1], nodes other than 1, 'cells' or increasing edges:
    ValueError naming the cause."""
    with pytest.raises(ValueError, match=cause):
        _tm(**kw)


def test_r1_channel_refusals():
    """R-1: non-finite channel values; a derivative-form array of the wrong
    group count (named at use)."""
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='alpha_salt_per_K'):
            fb.ProductionChannels(bad, 0.0)
        with pytest.raises(ValueError, match='alpha_graphite_per_K'):
            fb.ProductionChannels(0.0, bad)
        with pytest.raises(ValueError, match='sigma_a_salt_per_cm_K'):
            fb.DerivativeChannels(sigma_a_salt_per_cm_K=bad)
    s2 = fx.flowing_fixture('tN2', 16)
    th = fx.thermal_params(s2)
    tm = fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma'])
    for k in ('sigma_a_salt_per_cm_K', 'nu_sigma_f_graphite_per_cm_K'):
        fm = fb.FeedbackModel(tm, fb.DerivativeChannels(**{k: [1e-7, 1e-7, 1e-7]}))
        with pytest.raises(ValueError, match=k):
            fb.kernel(s2, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)], [1.0])
    s1 = fx.flowing_fixture('tN1', 16)
    th = fx.thermal_params(s1)
    fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma']),
                          fb.DerivativeChannels(sigma_a_salt_per_cm_K=[1e-7, 1e-7]))
    with pytest.raises(ValueError, match='sigma_a_salt_per_cm_K'):
        fb.kernel(s1, fm, [ns.absorption_mode('a')], [ns.Detector('d')], [1.0])


def test_r1_system_refusals():
    """R-1: a stagnant system without K_s > 0; an inlet-temperature mode on
    a stagnant system; node edges not on cell faces (or not spanning the
    slab); an unknown route; omega <= 0 (and non-finite) in kernel,
    thermal_block and augmented_block. Also a K_s on a flowing system (the
    module's documented refusal)."""
    st = fx.tS(16)
    dets = [ns.Detector('d', groups=0)]
    modes = [ns.absorption_mode('a')]
    for ks in (None, 0.0):
        fm = fb.FeedbackModel(_tm(sink_conductance_W_per_K=ks), fb.ProductionChannels(-1e-5, 0.0))
        with pytest.raises(ValueError, match='sink_conductance'):
            fb.kernel(st, fm, modes, dets, [1.0])
    fm_st = make_feedback(st, fx.PROD_APTOY)
    with pytest.raises(ValueError, match='inlet'):
        fb.kernel(st, fm_st, [fb.inlet_temperature_mode('Tin')], dets, [1.0])
    s = fx.flowing_fixture('tN1', 16)     # dx = 6.25 cm
    for edges, cause in (([0.0, 50.1, 100.0], 'cell face'), ([0.0, 50.0], 'end at L'),
                         ([6.25, 50.0, 100.0], 'start at 0')):
        fm = make_feedback(s, fx.PROD_APTOY, 0.0, edges)
        with pytest.raises(ValueError, match=cause):
            fb.kernel(s, fm, modes, dets, [1.0])
    fm = make_feedback(s, fx.PROD_APTOY)
    with pytest.raises(ValueError, match='route'):
        fb.kernel(s, fm, modes, dets, [1.0], route='direct')
    for bad in ([0.0], [-1.0], [1.0, -2.0], [float('nan')], [float('inf')]):
        with pytest.raises(ValueError, match='omega'):
            fb.kernel(s, fm, modes, dets, bad)
    for bad in (0.0, -1.0, float('nan')):
        with pytest.raises(ValueError, match='omega'):
            fb.thermal_block(s, fm, bad)
        with pytest.raises(ValueError, match='omega'):
            fb.augmented_block(s, fm, bad)
    th = fx.thermal_params(s)
    fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma'],
                                          sink_conductance_W_per_K=1.0),
                          fb.ProductionChannels(-1e-5, 0.0))
    with pytest.raises(ValueError, match='sink_conductance'):
        fb.kernel(s, fm, modes, dets, [1.0])


def test_explicit_node_edges_equal_the_named_partitions():
    """The node rule: explicit edges [0, L] are the lumped node and the cell faces are
    'cells' (bitwise kernels and temperatures)."""
    s = fx.flowing_fixture('tN1', 16)
    modes = (ns.absorption_mode('a'), fb.inlet_temperature_mode('Tin'))
    dets = [ns.Detector('d', groups=0)]
    faces = np.concatenate([[0.0], np.cumsum(s.mesh.cell_widths)])
    for named, edges in ((1, [0.0, 100.0]), ('cells', faces.tolist())):
        a = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 0.5, named), modes, dets, [0.1, 1.0])
        b = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 0.5, edges), modes, dets, [0.1, 1.0])
        for key in ('K', 'dT_salt', 'dT_graphite', 'power'):
            assert same_bits(a[key], b[key]), (named, key)


def test_kernel_record_and_outputs():
    """The result's record carries inputs, the thermal rows scaling, the route, the
    flags and the environment; dT_outlet is the last node's salt
    temperature; shapes per the specified closed-loop system."""
    s = fx.flowing_fixture('tN2', 16)
    modes = fx.fixture_modes(s)+[fb.inlet_temperature_mode('Tin')]
    dets = fx.fixture_detectors(s)
    om = [0.01, 1.0]
    kr = fb.kernel(s, make_feedback(s, fx.PROD_APTOY, 0.5, 'cells'), modes, dets, om)
    F, D, M, nT = len(om), len(dets), len(modes), s.n
    assert kr['K'].shape == (F, D, M) and kr['K_open'].shape == (F, D, M)
    assert kr['dT_salt'].shape == (F, M, nT) and kr['dT_graphite'].shape == (F, M, nT)
    assert kr['dT_outlet'].shape == (F, M) and kr['power'].shape == (F, M)
    assert same_bits(kr['dT_outlet'], np.ascontiguousarray(kr['dT_salt'][:, :, -1]))
    rec = kr['record']
    for key in ('inputs', 'route', 'flags', 'environment', 'derived'):
        assert key in rec, key
    assert rec['route'] == 'augmented'
    assert 'rate form' in rec['derived']['scaling']
    assert kr['feedback']['channels']['form'] == 'production'


def test_steady_flux_scaling_invariance():
    """Addition: the model is linear about phi0 and the power is a fraction
    of P0 = P(phi0), so with phi0 -> 2 phi0 (NoiseSystem.scaled) the
    responses to relative and 1/cm cross-section modes and to the inlet
    mode double, while 'own' kernels, temperatures and the power fraction
    are unchanged (route roundoff only: <= 1e-6 relative, against an O(1)
    change for a power map not divided by the steady production)."""
    s = fx.flowing_fixture('tN2', 16)
    s2 = s.scaled(2.0)
    modes = (ns.absorption_mode('abs_rel'), ns.fission_mode('fis', groups=(1.0, 1.0)),
             ns.absorption_mode('abs_win', ns.window(40.0, 60.0), unit='1/cm'),
             fb.inlet_temperature_mode('Tin'))
    dets = fx.fixture_detectors(s)
    om = [0.01, 1.0]
    fm = make_feedback(s, fx.PROD_APTOY, 0.5, 'cells')
    a = fb.kernel(s, fm, modes, dets, om)
    b = fb.kernel(s2, fm, modes, dets, om)

    def rel(x, y):
        return float(np.abs(x-y).max()/np.abs(y).max())
    for j, d in enumerate(dets):
        f = 1.0 if d.normalization == 'own' else 2.0
        assert rel(b['K'][:, j], f*a['K'][:, j]) <= 1e-6, d.name
    for key in ('dT_salt', 'dT_graphite', 'power'):
        assert rel(b[key], a[key]) <= 1e-6, key


# ===========================================================================
# Added later: derivative channels
# with fission terms, the density constructor, an absolute fission mode,
# explicit multi-cell nodes, the is_zero rule, the reported backward error
# and the graded inlet input
# ===========================================================================

BETA_V = 2.0e-4                  # 1/K, a salt volumetric expansion (test value)
SHARE_SA = 0.5                   # salt share of sigma_a; nu_sigma_f share default 1.0
# the full derivative form (a_s, a_g, f_s, f_g) in 1/(cm K): every term
# nonzero and the salt and graphite fission terms distinct
DERIV4_FULL = ('derivative4', 4.0e-7, 2.0e-7, -5.0e-7, -3.0e-7)
# fission-only derivative channel: f_c = alpha_c nu_sigma_f of tS (0.01/cm),
# the AP-toy production channels written in the derivative form
DERIV4_FIS = ('derivative4', 0.0, 0.0, -8.712e-7, -6.66e-7)
PKX_CHANNELS = ('deriv_full', 'deriv_fis', 'density')
# (mesh, nodes): explicit edges on cell faces, several cells per node
PKX_PARTITIONS = {'16-1': (16, 1), '16-cells': (16, 'cells'),
                  '16-edges': (16, (0.0, 25.0, 62.5, 100.0)),
                  'graded32-edges': ('graded32', (0, 9, 21, 32))}


def pkx_channel(system, ckey):
    """(FeedbackModel channels, the point-kinetics channel) of an addition:
    density_channels(beta_V, {'sigma_a': 0.5}) is, by the channel forms, the derivative
    form a_s = -beta_V s_sa sigma_a, f_s = -beta_V nu_sigma_f (share 1), no
    graphite terms."""
    if ckey == 'density':
        sa = float(system.medium['sigma_a'])
        nu = float(system.medium['nu_sigma_f'])
        ref = ('derivative4', -BETA_V*SHARE_SA*sa, 0.0, -BETA_V*1.0*nu, 0.0)
        return fb.density_channels(BETA_V, {'sigma_a': SHARE_SA}, system), ref
    ref = {'deriv_full': DERIV4_FULL, 'deriv_fis': DERIV4_FIS}[ckey]
    _, a_s, a_g, f_s, f_g = ref
    return fb.DerivativeChannels(sigma_a_salt_per_cm_K=a_s, sigma_a_graphite_per_cm_K=a_g,
                                 nu_sigma_f_salt_per_cm_K=f_s,
                                 nu_sigma_f_graphite_per_cm_K=f_g), ref


def pkx_modes():
    """PK-1's uniform modes plus an absolute fission mode (0.5 /cm in
    nu_sigma_f: f_mode = 0.5/nu_sigma_f in the point-kinetics reference)."""
    return pk_modes()+(ns.fission_mode('fis_abs', groups=(1.0,), unit='1/cm',
                                       coefficient=0.5),)


def pkx_mode_inputs(system):
    nu = float(system.medium['nu_sigma_f'])
    return pk_mode_inputs(system)+(dict(f=0.5/nu),)


def _edges_cm(mesh, nodes):
    """Explicit node edges in cm: given in cm, or as face indices (a tuple
    of ints) on a graded mesh."""
    if all(isinstance(e, int) for e in nodes):
        faces = np.concatenate([[0.0], np.cumsum(mesh.cell_widths)])
        return [float(faces[i]) for i in nodes]
    return list(nodes)


def pk_judge(s, kr, kap, refs, dets, label):
    """PK-1's rule (route A against the point-kinetics reference): |K - K_PK| <= 10 kappa_1 eps
    |w|^T |dx_PK| per detector and mode, max_j |dT_j - dT_PK| <= 10 kappa_1
    eps |dT_PK| for both temperatures, the same for the power. Returns the
    worst error over its bound."""
    rows = [fx.detector_row(s, d) for d in dets]
    phi0 = float(s.phi0[0, 0])
    worst = 0.0
    for k, w in enumerate(PK_OMEGA):
        bound = C*kap[k]*EPS
        for m, ref in enumerate(refs[k]):
            dx_phi = np.full(s.n, phi0*fx.to_complex(ref['p']))
            for j, (d, wrow) in enumerate(zip(dets, rows)):
                lim = bound*float(np.abs(wrow)@np.abs(dx_phi))
                err = abs(kr['K'][k, j, m]-complex(wrow@dx_phi))
                worst = max(worst, err/lim)
                assert err <= lim, (label, w, m, d.name, err/lim)
            for key, out in (('T', kr['dT_salt'][k, m]), ('Gamma', kr['dT_graphite'][k, m]),
                             ('power', kr['power'][k, m])):
                t = fx.to_complex(ref[key])
                err = float(np.abs(out-t).max())
                worst = max(worst, err/(bound*abs(t)))
                assert err <= bound*abs(t), (label, w, m, key, err/(bound*abs(t)))
    return worst


@pytest.mark.parametrize('ckey', PKX_CHANNELS)
@pytest.mark.parametrize('pkey', tuple(PKX_PARTITIONS))
def test_pk1_derivative_fission_density_and_absolute_fission(pkey, ckey, record_property):
    """Addition under PK-1's rule: route A on tS against the point-kinetics reference
    (mpmath, 50 digits) with derivative-form channels the specified fixtures do
    not carry: the full derivative form (sigma_a and nu_sigma_f terms, salt
    and graphite fission terms distinct), a fission-only derivative channel
    (not a zero feedback: no short-circuit) and the density constructor
    (channel forms: dX = -beta_V s_X X dT_s, beta_V = 2e-4/K, s_sa = 0.5, s_nu default
    1); modes PK-1's three plus absolute fission 0.5 /cm (its direct power
    0.5 phi0 per cm, the power rule); nodes 1, 'cells' and explicit edges of several
    cells (the point-kinetics reference holds on any partition of the uniform medium), graded 32
    cells with explicit edges. Also B-1's stagnant bound on these solves."""
    mesh_key, nodes = PKX_PARTITIONS[pkey]
    s = fx.tS(mesh_key)
    if nodes not in (1, 'cells'):
        nodes = _edges_cm(s.mesh, nodes)
    ch, ref_ch = pkx_channel(s, ckey)
    th = fx.thermal_params(s)
    fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma'],
                                          0.0, th['Ks'], nodes), ch)
    assert not fm.is_zero
    modes, dets = pkx_modes(), pk_detectors()
    kr = fb.kernel(s, fm, modes, dets, PK_OMEGA)
    assert kr['record']['zero_short_circuit'] is False
    kap = [fx.kappa_1(fb.augmented_block(s, fm, w)['matrix']) for w in PK_OMEGA]
    med = s.medium
    refs = [[fx.pk_lumped(w, v=med['v'], nu_sigma_f=med['nu_sigma_f'], precursors=s.precursors,
                          th=th, channel=ref_ch, mode=mi) for mi in pkx_mode_inputs(s)]
            for w in PK_OMEGA]
    worst = pk_judge(s, kr, kap, refs, dets, (pkey, ckey))
    record_property('pk1x_worst_err_over_bound', worst)
    assert kr['backward_error'].max() <= 1e-12


def test_density_channels_are_the_expansion_form():
    """The channel forms's density constructor on tN2 (2-G, sigma_a != nu_sigma_f in each
    group): dX_g = -beta_V s_X,g X_g per kelvin of salt, X_g the system's
    critical values, the nu_sigma_f share 1 by default, per-group shares
    accepted, no graphite terms; and DerivativeChannels.derivatives(system)
    returns (dsigma_a, dnu_sigma_f) with row 0 salt, row 1 graphite."""
    s = fx.flowing_fixture('tN2', 16)
    sa, nu = s.group_values('sigma_a'), s.group_values('nu_sigma_f')
    assert np.all(np.abs(sa/nu-1) > 0.1)
    for shares, s_sa, s_nu in (({'sigma_a': SHARE_SA}, np.full(2, SHARE_SA), np.ones(2)),
                               ({'sigma_a': [0.5, 0.25], 'nu_sigma_f': [1.0, 0.8]},
                                np.array([0.5, 0.25]), np.array([1.0, 0.8]))):
        ch = fb.density_channels(BETA_V, shares, s)
        np.testing.assert_allclose(ch.sigma_a_salt_per_cm_K, -BETA_V*s_sa*sa, rtol=1e-15, atol=0)
        np.testing.assert_allclose(ch.nu_sigma_f_salt_per_cm_K, -BETA_V*s_nu*nu, rtol=1e-15,
                                   atol=0)
        assert not np.any(ch.sigma_a_graphite_per_cm_K != 0)
        assert not np.any(ch.nu_sigma_f_graphite_per_cm_K != 0)
        assert np.all(ch.sigma_a_salt_per_cm_K < 0) and np.all(ch.nu_sigma_f_salt_per_cm_K < 0)
    vals = dict(sigma_a_salt_per_cm_K=[1e-7, 2e-7], sigma_a_graphite_per_cm_K=[3e-7, 4e-7],
                nu_sigma_f_salt_per_cm_K=[-5e-7, -6e-7],
                nu_sigma_f_graphite_per_cm_K=[-7e-7, -8e-7])
    dsa, dnf = fb.DerivativeChannels(**vals).derivatives(s)
    assert dsa.shape == (2, 2) and dnf.shape == (2, 2)
    assert np.array_equal(dsa, [vals['sigma_a_salt_per_cm_K'], vals['sigma_a_graphite_per_cm_K']])
    assert np.array_equal(dnf, [vals['nu_sigma_f_salt_per_cm_K'],
                                vals['nu_sigma_f_graphite_per_cm_K']])


def test_density_channels_uniform_temperature_reactivity():
    """The density constructor's uniform-temperature reactivity
    (reactivity_coefficients). Stagnant tS (k = nu_sigma_f/sigma_a): d ln
    k/dT = -beta_V (s_nu - s_sa) = -1e-4/K exactly (within 1e-14). Flowing
    tN2 (2-G, 16 cells) with s_sa = 0: a uniform dT scales nu_sigma_f by
    (1 - beta_V dT) in every group and cell, which multiplies k_FV by the
    same factor, so the central difference of rho = 1 - k0/k at +-1 K is
    -beta_V/(1 - beta_V^2), within CAL-1's 1e-6; the graphite channel has
    no term and gives exactly 0."""
    s = fx.tS(16)
    fm = fb.FeedbackModel(make_feedback(s, ZERO_PROD).thermal,
                          fb.density_channels(BETA_V, {'sigma_a': SHARE_SA}, s))
    r = fb.reactivity_coefficients(s, fm)
    want = -BETA_V*(1.0-SHARE_SA)
    assert abs(r['alpha_salt_per_K']/want-1) <= 1e-14
    assert r['alpha_graphite_per_K'] == 0.0
    s = fx.flowing_fixture('tN2', 16)
    fm = fb.FeedbackModel(make_feedback(s, ZERO_PROD).thermal,
                          fb.density_channels(BETA_V, {'sigma_a': 0.0}, s))
    r = fb.reactivity_coefficients(s, fm)
    want = -BETA_V/(1.0-BETA_V**2)
    assert abs(r['alpha_salt_per_K']/want-1) <= 1e-6, r['alpha_salt_per_K']
    assert r['alpha_graphite_per_K'] == 0.0


def test_density_channels_share_refusals():
    """Addition: the density constructor requires the
    sigma_a share (no default) and takes shares in [0, 1] only, scalar or
    per group, for sigma_a and nu_sigma_f alike: a missing sigma_a share
    (an empty mapping, or nu_sigma_f alone) and a share outside [0, 1]
    (above 1 by one ulp included, one group entry included) raise
    ValueError naming the share; the end points 0 and 1 are accepted (tN2,
    2-G)."""
    s = fx.flowing_fixture('tN2', 16)
    for shares in ({}, {'nu_sigma_f': 0.5}, {'nu_sigma_f': [1.0, 0.8]}):
        with pytest.raises(ValueError, match=r"shares\['sigma_a'\] is required"):
            fb.density_channels(BETA_V, shares, s)
    above = 1.0+2.0**-52
    for key, shares in (('sigma_a', {'sigma_a': 1.5}),
                        ('sigma_a', {'sigma_a': above}),
                        ('sigma_a', {'sigma_a': [0.5, above]}),
                        ('sigma_a', {'sigma_a': -0.1}),
                        ('nu_sigma_f', {'sigma_a': SHARE_SA, 'nu_sigma_f': 1.2}),
                        ('nu_sigma_f', {'sigma_a': SHARE_SA, 'nu_sigma_f': [above, 1.0]}),
                        ('nu_sigma_f', {'sigma_a': SHARE_SA, 'nu_sigma_f': -0.1})):
        with pytest.raises(ValueError, match=rf"shares\['{key}'\] must lie in \[0, 1\]"):
            fb.density_channels(BETA_V, shares, s)
    sa, nu = s.group_values('sigma_a'), s.group_values('nu_sigma_f')
    ch = fb.density_channels(BETA_V, {'sigma_a': [1.0, 0.0], 'nu_sigma_f': [0.0, 1.0]}, s)
    assert np.array_equal(ch.sigma_a_salt_per_cm_K, [-BETA_V*sa[0], 0.0])
    assert np.array_equal(ch.nu_sigma_f_salt_per_cm_K, [0.0, -BETA_V*nu[1]])


def test_is_zero_rule_per_coefficient():
    """The closed-loop system's zero short-circuit only when every reactivity coefficient is
    exactly 0.0 (-0.0 included): one nonzero coefficient of either form, a
    scalar or one nonzero group entry of a per-group array (any of the four
    derivative-form terms, fission terms included), is not zero, and
    kernel then runs the closed loop (tN2, 16 cells)."""
    zeros = [fb.ProductionChannels(0.0, 0.0), fb.ProductionChannels(-0.0, 0.0),
             fb.DerivativeChannels(),
             fb.DerivativeChannels(**{k: [0.0, -0.0] for k in fb.DerivativeChannels._KEYS})]
    for ch in zeros:
        assert ch.is_zero, ch
    nonzero = [fb.ProductionChannels(-1e-5, 0.0), fb.ProductionChannels(0.0, -1e-5)]
    for k in fb.DerivativeChannels._KEYS:
        nonzero.append(fb.DerivativeChannels(**{k: -8.712e-7}))
        nonzero.append(fb.DerivativeChannels(**{k: [0.0, -8.712e-7]}))
    s = fx.flowing_fixture('tN2', 16)
    th = fx.thermal_params(s, 0.5)
    tm = fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma'], 0.5)
    for ch in nonzero:
        assert not ch.is_zero, ch.describe()
        fm = fb.FeedbackModel(tm, ch)
        assert not fm.is_zero
        kr = fb.kernel(s, fm, [ns.fission_mode('f', groups=(1.0, 1.0))],
                       [ns.Detector('d', groups=0)], [0.01])
        assert kr['record']['zero_short_circuit'] is False, ch.describe()
    for ch in zeros[2:]:
        kr = fb.kernel(s, fb.FeedbackModel(tm, ch), [ns.fission_mode('f', groups=(1.0, 1.0))],
                       [ns.Detector('d', groups=0)], [0.01])
        assert kr['record']['zero_short_circuit'] is True


@functools.lru_cache(maxsize=None)
def graded_flowing():
    """The graded 32-cell critical 1-G flowing slab of FL-1's addition."""
    med, pre = fx.material('msr_1g_flowing')
    return ns.flowing_system(fx.graded_mesh(32, 1.05), med, pre, 8.0, 1.0,
                             verified_band_rad_s=(0.1, 1e3), name='graded32')


def test_fl1_flag_on_explicit_multi_cell_nodes():
    """FL-1 on explicit node edges of several cells each:
    the thermal flag's dx_max is the largest NODE length (l_j the sum of its cell
    widths), so on tN1 (16 cells of 6.25 cm, edges [0, 25, 50, 62.5, 100] cm:
    nodes of 25, 25, 12.5 and 37.5 cm) and on the graded 32-cell slab (edges
    on faces 0, 9, 21, 26, 32) omega_T and the kernel's flags follow the node
    lengths; the frequencies are far from omega_T (> 5 %) and the flags
    differ from those of the largest cell width (the test is not vacuous).
    The record's node lengths and weights w_j = l_j/L agree."""
    om = np.array([0.01, 0.1, 1.0])
    for s, edges in ((fx.flowing_fixture('tN1', 16), [0.0, 25.0, 50.0, 62.5, 100.0]),
                     (graded_flowing(), _edges_cm(graded_flowing().mesh, (0, 9, 21, 26, 32)))):
        faces = np.concatenate([[0.0], np.cumsum(s.mesh.cell_widths)])
        idx = [int(np.argmin(np.abs(faces-e))) for e in edges]
        lengths = np.array([float(np.sum(s.mesh.cell_widths[a:b])) for a, b in zip(idx, idx[1:])])
        assert np.all(np.diff(idx) >= 2)
        L = float(s.mesh.length)
        wT = d7(s.u, float(lengths.max()), L)
        w_cell = d7(s.u, float(s.mesh.cell_widths.max()), L)
        assert not np.array_equal(om > wT, om > w_cell)
        assert np.min(np.abs(om/wT-1)) > 0.05
        fm = make_feedback(s, fx.PROD_APTOY, 0.5, edges)
        res = fb.thermal_omega_res(s, fm)
        assert res['omega_T_rad_s'] == pytest.approx(wT, rel=1e-14)
        assert res['dx_max_cm'] == pytest.approx(float(lengths.max()), rel=1e-14)
        kr = fb.kernel(s, fm, (ns.absorption_mode('abs'),), [ns.Detector('d', groups=0)], om)
        assert np.array_equal(kr['thermal_above_omega_res'], om > wT)
        der = kr['record']['derived']
        np.testing.assert_allclose(der['node_lengths_cm'], lengths, rtol=1e-14, atol=0)
        np.testing.assert_allclose(der['node_weights'], lengths/L, rtol=1e-14, atol=0)


BE_SYSTEMS = ('C4', ('tN2', 64))
BE_OMEGA = (1e-4, 1e-3)


@pytest.mark.parametrize('sys_key', BE_SYSTEMS, ids=_key_id)
def test_reported_backward_error_is_the_exact_measure(sys_key, record_property):
    """Addition: kernel's backward_error and
    thermal_backward_error are the componentwise (Oettli-Prager) backward
    error of the returned state against the augmented block, over all rows
    and over the thermal rows. Reference: the same measure of the same
    double-precision state, matrix and right side evaluated exactly
    (feedback_exact.backward_error_exact, 50 digits); rule |reported - exact|
    <= the rounding bound of evaluating the measure in double (4
    gamma_{k+3} (1 + q) for a row of k entries). nodes=1, the AP-toy production
    channels, r_T = 1, modes absorption 1/cm, relative fission and inlet, at
    1e-4 and 1e-3 rad/s, both routes. The 'loop' route's states carry
    backward errors far above that bound (the cancellation in dx = X_m -
    X_T theta toward DC), so at least one exact value per system exceeds
    10x its bound over all rows, and over the thermal rows on C4 (a
    reported 0 fails there)."""
    s = fx.system_by_key(sys_key)
    fm = make_feedback(s, fx.PROD_APTOY, 1.0, 1)
    modes = fx_modes(s)
    dets = [ns.Detector('d', groups=0)]
    N = s.n*(s.G+s.C)
    big_all, big_th, worst = 0.0, 0.0, 0.0
    for route in ('augmented', 'loop'):
        kr = fb.kernel(s, fm, modes, dets, BE_OMEGA, route=route, return_states=True)
        for k, w in enumerate(BE_OMEGA):
            ab = fb.augmented_block(s, fm, w, modes)
            for m in range(len(modes)):
                ex = fx.backward_error_exact(ab['matrix'], kr['states'][k, m], ab['rhs'][m], N)
                d_all = abs(kr['backward_error'][k, m]-ex['all'])
                d_th = abs(kr['thermal_backward_error'][k, m]-ex['thermal'])
                worst = max(worst, d_all/ex['bound_all'], d_th/ex['bound_thermal'])
                assert d_all <= ex['bound_all'], (route, w, m, kr['backward_error'][k, m],
                                                  ex['all'])
                assert d_th <= ex['bound_thermal'], (route, w, m,
                                                     kr['thermal_backward_error'][k, m],
                                                     ex['thermal'])
                if route == 'loop':
                    big_all = max(big_all, ex['all']/ex['bound_all'])
                    big_th = max(big_th, ex['thermal']/ex['bound_thermal'])
    record_property('be_exact_worst_diff_over_bound', worst)
    record_property('be_loop_exact_over_bound', (big_all, big_th))
    assert big_all >= 10.0
    if sys_key == 'C4':
        assert big_th >= 10.0


def test_t1_inlet_input_graded(record_property):
    """Addition to T-1's inlet input: on the graded pair
    (512 cells, ratio 1.01, and every cell halved), where the first and last
    cell rates u/dx differ by 1.01^511, the inlet input against the exact T(x)
    = T(0) e^{-a x} under T-1's order rule (e_g512/e_g1024 in [1.8, 2.2] where
    e_g1024 >= 1e-9, at least 30 judged); and thermal_block's inlet_input is
    Wc/(w_0 M_f) = u/dx_0 on the first salt row and zero elsewhere (thermal rows,
    'cells'). The specification gives the graded mesh no accuracy bound of its own
    (as in test_t1_graded_refinement_order). This test first also applied
    T-1's uniform-mesh bound e_1024 <= 3e-2 to the graded pair; it failed
    there at 6.66e-2 (1 rad/s, tau_L = 8 s, r_T = 1; the graded 1024-cell
    mesh's largest cell is 0.498 cm against the uniform 0.098 cm, uniform
    2.41e-2 on the same configuration), with first-order convergence
    (ratios 1.936-2.000), so that bound is not judged here and e_g1024 is
    recorded."""
    _, i5 = t1_errors('g512')
    _, i10 = t1_errors('g1024')
    worst, ratios = 0.0, []
    for key, e_f in i10.items():
        worst = max(worst, e_f)
        if e_f >= 1e-9:
            ratios.append(i5[key]/e_f)
            assert 1.8 <= i5[key]/e_f <= 2.2, key
    assert len(ratios) >= 30
    record_property('t1_inlet_graded_ratio_range', (min(ratios), max(ratios)))
    record_property('t1_inlet_graded_e1024_max', worst)
    for key in ('g512', 'u512'):
        mesh = t1_mesh(key)
        s = t1_system(mesh, 8.0)
        th = fx.thermal_params(s)
        fm = fb.FeedbackModel(fb.ThermalModel(th['P0'], th['Mf'], th['Mg'], th['hA'],
                                              th['gamma'], 1.0, nodes='cells'),
                              fb.ProductionChannels(0.0, 0.0))
        inl = fb.thermal_block(s, fm, 1.0)['inlet_input']
        want = th['Wc']/(float(mesh.cell_widths[0])/mesh.length*th['Mf'])
        assert inl[0] == pytest.approx(want, rel=1e-14)
        assert inl[0] == pytest.approx(s.u/float(mesh.cell_widths[0]), rel=1e-14)
        assert np.all(inl[1:] == 0)
