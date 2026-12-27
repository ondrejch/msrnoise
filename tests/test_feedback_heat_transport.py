"""The separate heat transport of
feedback.ThermalModel (heat_speed_cm_s, heat_loop_time_s).

The salt temperature rides its own speed u_h and external loop time tau_h,
the precursors keep the system's u and loop_time_s: Wc = M_f u_h/L, the
flow rates Wc/(w_j M_f), tau_L = tau_h, the thermal flag's omega_T from u_h, a plant's
residence sum against tau_h. References are written here or taken from
tests/feedback_exact.py (route B assembled from noise_sim.mode_responses
and a thermal matrix written from the thermal rows, the 50-digit plant solve), never
from msrnoise.feedback.

* CR-0a  default (both fields None): every array and record of the paths
         of tests/fixtures/make_feedback_heat_transport_base.py (feedback.kernel on
         both routes, the zero short-circuit, the plant, decay heat,
         thermal_block, augmented_block, thermal_omega_res,
         reactivity_coefficients, the time_domain augmented system and
         discrete kernel, at_power.solve and at_power.kernel,
         run_noise.loop_return) bitwise equal to the base tree
         (tests/fixtures/feedback_heat_transport_base.json, keyed by the OpenBLAS
         core; skipped on a core without a record). Identity: the fields
         set to system.u and system.loop_time_s give every array of the
         same paths bitwise equal to the option off (every core), the
         records differ by the added keys only. The default Wc is M_f u/L
         (on tU, u = 17.3 cm/s, where M_f/(L/u) differs in the last bit).
* HT-1   two speeds by hand: tN1 (u = 20 cm/s, loop 8 s) with u_h = 25
         cm/s, tau_h = 3.25 s, M_f = 2e6 J/K: Wc = 5e5 W/K, flow rates
         0.25 /s (one node) and 4 /s (16 nodes), tau_L = 3.25 s, the
         derived record, the thermal rows and the inlet input, omega_T =
         sqrt(2 eps u_h^2/(dx L)) = 0.2 rad/s (0.16 at the precursor speed;
         the kernel's flag at 0.18 rad/s).
* HT-2   two-speed kernels on tN1, tN2 (2-G, D != 1) and tZ at 16 cells,
         both node choices and channel forms, both module routes, against
         route B assembled with Wc = M_f u_h/L and H = r_T exp(-i omega
         tau_h): states within C eps (kappa_1(Z) |z| + route B's bound);
         the same reference at the system's speed and loop is >= 10x that
         bound away (not vacuous). The kernel against the detector rows.
* HT-3   the zero short-circuit with the option: K bitwise noise_sim's,
         the temperatures against the two-speed thermal solve.
* HT-4   the plant with the option: its residence sum checked against
         tau_h (1e-9 tau_h, both ways; never against loop_time_s), its
         record (loop time, Wc), the kernel against route B with the test's
         50-digit H_T at Wc = M_f u_h/L.
* HT-5   refusals: one field alone; zero, negative, non-finite, bool,
         complex, string; a stagnant system, an open inlet (kernel,
         thermal_block, augmented_block, thermal_omega_res,
         reactivity_coefficients); decay heat (active or every fraction
         0.0); time_domain (both bases, augmented_system); at_power.solve,
         at_power.kernel and augmented_block on a state carrying the
         option; run_noise.loop_return. Each message names what is refused.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from msrnoise import (at_power, decay_heat as dh, feedback as fb, noise_sim as ns,
                      time_domain as td)
from msrnoise.workflows import run_noise

import feedback_exact as fx

HERE = Path(__file__).resolve().parent
EPS = fx.EPS
C = fx.C_KAPPA
U_H = 25.0                 # cm/s, the heat speed of HT-1..HT-4
TAU_H = 3.25               # s, the heat loop
MF = 2.0e+6                # J/K, HT-1's salt heat capacity
R_T = 0.9
THERMAL_KEYS = ('heat_speed_cm_s', 'heat_loop_time_s', 'heat_transport')
DERIVED_KEYS = ('heat_speed_cm_s', 'heat_loop_time_s', 'precursor_speed_cm_s',
                'precursor_loop_time_s')


@functools.lru_cache(maxsize=1)
def _gen():
    spec = importlib.util.spec_from_file_location(
        'make_feedback_heat_transport_base', HERE/'fixtures'/'make_feedback_heat_transport_base.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=2)
def _digests(heat_on: bool) -> dict:
    """The CR-0a digests of this tree, option off or at the identity."""
    return _gen().digests(heat=heat_on)


def tn(name: str, n: int = 16):
    return fx.system_by_key((name, n))


def thermal(system, *, r_T=R_T, nodes=1, Mf=None, plant=None, **heat):
    th = fx.thermal_params(system, r_T)
    return fb.ThermalModel(power_W=th['P0'],
                           salt_heat_capacity_J_per_K=(th['Mf'] if Mf is None else Mf),
                           graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                           salt_power_fraction=th['gamma'], loop_return_fraction_T=r_T,
                           sink_conductance_W_per_K=th['Ks'], nodes=nodes, plant=plant, **heat)


def channels(channel):
    form, cs, cg = channel
    return (fb.ProductionChannels(cs, cg) if form == 'production' else
            fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))


def model(system, channel=fx.PROD_APTOY, *, decay=None, **kw):
    return fb.FeedbackModel(thermal(system, **kw), channels(channel), decay_heat=decay)


def heat(u=U_H, tau=TAU_H) -> dict:
    return dict(heat_speed_cm_s=u, heat_loop_time_s=tau)


def modes_of(system) -> list:
    out = list(fx.fixture_modes(system))
    if system.kind == 'flowing':
        out.append(fb.inlet_temperature_mode('T_inlet'))
    return out


def _canon(obj) -> str:
    return json.dumps(_gen()._plain(obj), sort_keys=True)


# ===========================================================================
# the fields
# ===========================================================================

def test_fields_are_keyword_only_and_none_by_default():
    """The separate heat transport: two keyword fields, None by default; the option is off."""
    f = {x.name: x for x in dataclasses.fields(fb.ThermalModel)}
    for name in ('heat_speed_cm_s', 'heat_loop_time_s'):
        assert f[name].default is None and f[name].kw_only
    tm = thermal(tn('tN1'))
    assert tm.heat_speed_cm_s is None and tm.heat_loop_time_s is None
    assert tm.separate_heat_transport is False
    on = thermal(tn('tN1'), **heat())
    assert on.separate_heat_transport is True
    with pytest.raises(TypeError):
        fb.ThermalModel(8e6, MF, 6.444e6, 3.6e4, 0.934, 0.0, None, 1, None, U_H, TAU_H)


def test_values_are_stored_as_floats():
    """An int and numpy scalars are stored as Python floats of equal value."""
    tm = thermal(tn('tN1'), heat_speed_cm_s=25, heat_loop_time_s=np.float32(3.25))
    assert type(tm.heat_speed_cm_s) is float and tm.heat_speed_cm_s == 25.0
    assert type(tm.heat_loop_time_s) is float and tm.heat_loop_time_s == 3.25
    d = tm.describe()
    assert type(d['heat_speed_cm_s']) is float and type(d['heat_loop_time_s']) is float
    tm = thermal(tn('tN1'), heat_speed_cm_s=np.int64(7), heat_loop_time_s=np.float64(2.5))
    assert type(tm.heat_speed_cm_s) is float and tm.heat_speed_cm_s == 7.0


def test_replace_reruns_the_checks():
    """dataclasses.replace (as the calibration uses it) re-runs the checks: both fields set
    equals the direct construction; one field alone is refused."""
    base = thermal(tn('tN1'))
    on = dataclasses.replace(base, **heat())
    assert (on.heat_speed_cm_s, on.heat_loop_time_s) == (U_H, TAU_H)
    assert on.describe() == thermal(tn('tN1'), **heat()).describe()
    with pytest.raises(ValueError, match='set together'):
        dataclasses.replace(base, heat_speed_cm_s=U_H)
    off = dataclasses.replace(on, heat_speed_cm_s=None, heat_loop_time_s=None)
    assert off.describe() == base.describe()


BASE_THERMAL_KEYS = {'power_W', 'salt_heat_capacity_J_per_K', 'graphite_heat_capacity_J_per_K',
                     'conductance_W_per_K', 'salt_power_fraction', 'loop_return_fraction_T',
                     'sink_conductance_W_per_K', 'nodes', 'model'}
BASE_DERIVED_KEYS = {'n_nodes', 'node_edges_cm', 'node_lengths_cm', 'node_weights', 'Pi0',
                     'node_power_fraction', 'Wc_W_per_K', 'steady_core_rise_K', 'loop',
                     'rates_per_s', 'direct_power_per_K', 'channel_derivatives_per_cm_K',
                     'power_definition', 'scaling'}


@pytest.mark.parametrize('name', ('tS', 'tN1', 'tO'))
def test_default_adds_no_key(name):
    """Without the option describe() and every derived record keep their key
    sets (the base's); the model text is the thermal rows'."""
    s = tn(name)
    fm = model(s, nodes='cells')
    d = fm.thermal.describe()
    assert set(d) == BASE_THERMAL_KEYS
    assert d['model'] == ('D3: salt and graphite node temperatures, upwind salt '
                          'transport between nodes, loop as a pure delay with a '
                          'temperature return fraction')
    k = fb.kernel(s, fm, modes_of(s), [ns.Detector('u', groups=0)], (1.0,))
    assert set(k['record']['derived']) == BASE_DERIVED_KEYS
    assert set(k['record']['inputs']['thermal']) == BASE_THERMAL_KEYS
    assert set(k['feedback']['thermal']) == BASE_THERMAL_KEYS
    for blk in (fb.thermal_block(s, fm, 0.5), fb.augmented_block(s, fm, 0.5)):
        assert set(blk['record']['derived']) == BASE_DERIVED_KEYS
        assert set(blk['record']['inputs']['thermal']) == BASE_THERMAL_KEYS
    rc = fb.reactivity_coefficients(s, model(s))
    assert set(rc['record']['inputs']['thermal']) == BASE_THERMAL_KEYS


# ===========================================================================
# CR-0a: the default is the base, and the identity
# ===========================================================================

def test_off_default_is_the_base_bitwise():
    """CR-0a: every digest of the base record of this OpenBLAS core equals
    this tree's with both fields None. The record and feedback digests of the
    fixture were renewed for reworded texts only (its "renewed" entry)."""
    gen = _gen()
    rec = json.loads((HERE/'fixtures'/'feedback_heat_transport_base.json').read_text())
    assert rec['base_commit'] == 'before the separate heat transport'
    assert set(rec['records']) >= {'SkylakeX', 'Haswell'}
    cores = gen.blas_cores()
    if len(cores) != 1 or next(iter(cores)) not in rec['records']:
        pytest.skip(f'no CR-0a base record for OpenBLAS cores {sorted(map(str, cores))}')
    base = rec['records'][next(iter(cores))]
    now = _digests(False)
    assert set(now) == set(base)
    diff = sorted((k, f) for k in base for f in base[k] if now[k].get(f) != base[k][f])
    assert not diff, diff


def test_off_identity_arrays_bitwise():
    """CR-0a identity: with heat_speed_cm_s = system.u and heat_loop_time_s
    = system.loop_time_s every array of the CR-0a paths on the systems with
    a loop (tN1, tN2, tZ, tU, the plant, C2) equals the option off
    bitwise."""
    off = _digests(False)
    on = _digests(True)
    assert len(on) >= 90
    diff = []
    for k, d in on.items():
        assert set(d) == set(off[k])-{'record', 'feedback'}, k
        diff += [(k, f) for f in d if d[f] != off[k][f]]
    assert not diff, diff


def _strip(desc_thermal: dict, derived: dict | None, s) -> tuple[dict, dict | None]:
    """The option's keys removed after checking their values."""
    t = dict(desc_thermal)
    assert (t.pop('heat_speed_cm_s'), t.pop('heat_loop_time_s')) == (float(s.u),
                                                                     float(s.loop_time_s))
    assert isinstance(t.pop('heat_transport'), str)
    if derived is None:
        return t, None
    d = dict(derived)
    got = tuple(d.pop(k) for k in DERIVED_KEYS)
    assert got == (float(s.u), float(s.loop_time_s), float(s.u), float(s.loop_time_s))
    return t, d


@pytest.mark.parametrize('name', ('tN1', 'tU'))
def test_off_identity_records_differ_by_the_added_keys_only(name):
    """CR-0a identity: the records of kernel (both routes, the plant),
    thermal_block, augmented_block and reactivity_coefficients with the
    option at the system's values equal the option off after removing
    exactly the added keys (describe: heat_speed_cm_s, heat_loop_time_s,
    heat_transport; derived: those two and precursor_speed_cm_s,
    precursor_loop_time_s)."""
    s = fx.system_by_key((name, 16)) if name != 'tU' else _gen().tu_system(16)
    ident = dict(heat_speed_cm_s=s.u, heat_loop_time_s=s.loop_time_s)
    dets = fx.fixture_detectors(s)
    plant = fb.PlantReturn(**fx.plant_tP(float(s.loop_time_s), fx.WC))
    for kw in (dict(nodes='cells'), dict(nodes=1, r_T=0.0, plant=plant)):
        a, b = model(s, **kw), model(s, **kw, **ident)
        for route in fb.ROUTES:
            ka = fb.kernel(s, a, modes_of(s), dets, (1e-2, 1.0), route=route)
            kb = fb.kernel(s, b, modes_of(s), dets, (1e-2, 1.0), route=route)
            ra, rb = ka['record'], dict(kb['record'])
            th, der = _strip(rb['inputs']['thermal'], rb['derived'], s)
            rb['inputs'] = dict(rb['inputs'], thermal=th)
            rb['derived'] = der
            assert _canon(rb) == _canon(ra)
            fbd = dict(kb['feedback'], thermal=_strip(kb['feedback']['thermal'], None, s)[0])
            assert _canon(fbd) == _canon(ka['feedback'])
        for fn in (fb.thermal_block, fb.augmented_block):
            ra, rb = fn(s, a, 0.5)['record'], dict(fn(s, b, 0.5)['record'])
            th, der = _strip(rb['inputs']['thermal'], rb['derived'], s)
            rb['inputs'] = dict(rb['inputs'], thermal=th)
            rb['derived'] = der
            assert _canon(rb) == _canon(ra)
    ra = fb.reactivity_coefficients(s, model(s))
    rb = fb.reactivity_coefficients(s, model(s, **ident))
    assert (rb['alpha_salt_per_K'], rb['alpha_graphite_per_K'], rb['k0']) == (
        ra['alpha_salt_per_K'], ra['alpha_graphite_per_K'], ra['k0'])
    rec = dict(rb['record'])
    rec['inputs'] = dict(rec['inputs'], thermal=_strip(rec['inputs']['thermal'], None, s)[0])
    assert _canon(rec) == _canon(ra['record'])


def test_default_wc_is_mf_u_over_l():
    """The default Wc is M_f u/L bitwise (the specification: 'the default's
    expression'), on tU where M_f/(L/u) differs in its last bit (asserted, so the
    check is not vacuous); the flow rates are Wc/(w_j M_f)."""
    s = _gen().tu_system(16)
    L, u = float(s.mesh.length), float(s.u)
    found = 0
    for Mf in (fx.thermal_params(s)['Mf'], 1.234567e6, 2.0e6, 3.3e6):
        for nodes in (1, 'cells'):
            fm = model(s, nodes=nodes, Mf=Mf)
            der = fb.thermal_block(s, fm, 0.5)['record']['derived']
            assert der['Wc_W_per_K'] == Mf*u/L
            w = np.asarray(der['node_weights'])
            assert der['rates_per_s']['flow'] == (Mf*u/L/(w*Mf)).tolist()
        found += (Mf*u/L != Mf/(L/u))
    assert found >= 2


# ===========================================================================
# HT-1: two speeds by hand
# ===========================================================================

HT1_OMEGA = (1e-2, 0.18, 1.0)


@pytest.mark.parametrize('nodes, rate', ((1, 0.25), ('cells', 4.0)))
def test_ht1_derived_by_hand(nodes, rate):
    """HT-1: tN1 (u = 20 cm/s, loop 8 s, 100 cm) with u_h = 25 cm/s, tau_h
    = 3.25 s, M_f = 2e6 J/K: Wc = 2e6 x 25/100 = 5e5 W/K exactly; flow rate
    Wc/(w M_f) = 0.25 /s (one node, w = 1) and 4 /s = u_h/dx (16 nodes,
    w = 1/16); tau_L = 3.25 s, r_T kept; steady rise P0/Wc = 16 K; the
    derived record names both speeds and loops."""
    s = tn('tN1')
    assert (float(s.u), float(s.loop_time_s), float(s.mesh.length)) == (20.0, 8.0, 100.0)
    fm = model(s, nodes=nodes, Mf=MF, **heat())
    for der in (fb.thermal_block(s, fm, 0.5)['record']['derived'],
                fb.augmented_block(s, fm, 0.5)['record']['derived'],
                fb.kernel(s, fm, modes_of(s), [ns.Detector('u', groups=0)],
                          (1.0,))['record']['derived']):
        assert der['Wc_W_per_K'] == 5.0e+5
        assert der['rates_per_s']['flow'] == [rate]*(1 if nodes == 1 else 16)
        assert der['loop'] == dict(active=True, tau_L_s=3.25, r_T=R_T, note=None)
        assert der['steady_core_rise_K'] == 16.0
        assert der['heat_speed_cm_s'] == 25.0 and der['heat_loop_time_s'] == 3.25
        assert der['precursor_speed_cm_s'] == 20.0 and der['precursor_loop_time_s'] == 8.0
        assert der['rates_per_s']['exchange_salt'] == fx.HA/MF
    d = fm.thermal.describe()
    assert d['heat_speed_cm_s'] == 25.0 and d['heat_loop_time_s'] == 3.25
    assert 'heat_loop_time_s' in d['heat_transport'] and d['model'].startswith('D3')


@pytest.mark.parametrize('nodes, rate', ((1, 0.25), ('cells', 4.0)))
def test_ht1_thermal_rows_by_hand(nodes, rate):
    """HT-1: thermal_block with zero coefficients (no direct term): salt
    diagonal s + rate + hA/M_f per node, subdiagonal -rate, the loop entry
    -rate r_T exp(-i omega 3.25) at (first salt row, last salt column),
    the inlet input rate on the first salt row."""
    s = tn('tN1')
    fm = model(s, ('production', 0.0, 0.0), nodes=nodes, Mf=MF, **heat())
    nT = 1 if nodes == 1 else 16
    for w in HT1_OMEGA:
        tb = fb.thermal_block(s, fm, w)
        T = tb['matrix'].toarray()
        hf = fx.HA/MF
        assert tb['inlet_input'][0] == rate and not np.any(tb['inlet_input'][1:])
        loop = -rate*(R_T*np.exp(-1j*w*TAU_H))
        for j in range(nT):
            want = 1j*w+rate+hf+(loop if (j == 0 and nT == 1) else 0.0)
            assert abs(T[j, j]-want) <= 4*EPS*abs(want)
            if j > 0:
                assert T[j, j-1] == -rate
        if nT > 1:
            assert T[0, nT-1] == loop
            # not the precursor loop's entry (8 s)
            assert abs(T[0, nT-1]-(-rate*R_T*np.exp(-1j*w*8.0))) > 1e-2*rate*R_T


def test_ht1_omega_t_from_the_heat_speed():
    """HT-1: omega_T = sqrt(2 eps u_h^2/(dx L)) = sqrt(0.04 x 625/625) = 0.2
    rad/s on 16 nodes (0.16 at the precursor speed); u_cm_s = 25; the kernel's
    flag is False at 0.01 and 0.18 rad/s (0.18 lies between the two omega_T),
    True at 1 rad/s; one node: None."""
    s = tn('tN1')
    fm = model(s, nodes='cells', Mf=MF, **heat())
    for eps in (2e-2, 1e-3):
        res = fb.thermal_omega_res(s, fm, eps)
        assert res['u_cm_s'] == 25.0 and res['dx_max_cm'] == 6.25 and res['length_cm'] == 100.0
        want = math.sqrt(2.0*eps*25.0**2/(6.25*100.0))
        assert abs(res['omega_T_rad_s']-want) <= 2*EPS*want
    assert abs(fb.thermal_omega_res(s, fm)['omega_T_rad_s']-0.2) <= 4*EPS*0.2
    off = fb.thermal_omega_res(s, model(s, nodes='cells', Mf=MF))
    assert abs(off['omega_T_rad_s']-0.16) <= 4*EPS*0.16 and off['u_cm_s'] == 20.0
    k = fb.kernel(s, fm, modes_of(s), [ns.Detector('u', groups=0)], HT1_OMEGA)
    assert k['thermal_above_omega_res'].tolist() == [False, False, True]
    assert k['thermal_omega_res']['u_cm_s'] == 25.0
    assert k['record']['flags']['thermal_above_count'] == 1
    assert fb.thermal_omega_res(s, model(s, nodes=1, Mf=MF, **heat())) is None


# ===========================================================================
# HT-2, HT-3: two-speed kernels against route B written here
# ===========================================================================

HT2_OMEGA = (1e-4, 1e-2, 0.18, 1.0, 1e2)
HT2_CHANNELS = {'prod_D10': fx.PROD_APTOY, 'deriv_abs': fx.DERIV_ABS}
HT2_CONFIGS = [pytest.param(n, nd, ck, id=f'{n}-{nd}-{ck}')
               for n in ('tN1', 'tN2', 'tZ') for nd in (1, 'cells') for ck in HT2_CHANNELS]


def heat_th(s, r_T=R_T) -> dict:
    """The AP-toy values's totals with Wc = M_f u_h/L (the reference's thermal rows)."""
    th = fx.thermal_params(s, r_T)
    return dict(th, Wc=th['Mf']*U_H/float(s.mesh.length))


def _check_against_route_b(s, fm, channel, nodes, omega, H_of, th, *, th_sys=None, H_sys=None):
    """Every route's states and kernel against route B (fx.route_b with th
    and H_of(omega)). Returns (worst error over bound, the largest distance
    of the system-speed reference over the bound)."""
    modes = modes_of(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    N = s.n*(s.G+s.C)
    ks = {r: fb.kernel(s, fm, modes, dets, omega, route=r, return_states=True)
          for r in fb.ROUTES}
    worst, apart = 0.0, 0.0
    for i, w in enumerate(omega):
        rb = fx.route_b(s, th, channel, nodes, modes, w, H=H_of(w))
        ab = fb.augmented_block(s, fm, w, modes)
        kap_aug = fx.kappa_1(ab['matrix'])
        kap_A = fx.kappa_1(fx.open_matrix(s, w))
        kap_S = fx.kappa_1_dense(rb['S'])
        rv = None if th_sys is None else fx.route_b(s, th_sys, channel, nodes, modes, w, H=H_sys(w))
        for m in range(len(modes)):
            xt = float(rb['XT_theta'][m].max())
            zmax = float(np.abs(rb['dx'][m]).max())
            bnd = C*EPS*(kap_aug*zmax+kap_A*(float(np.abs(rb['X_m'][m]).max())+xt)+kap_S*xt)
            tmax = float(np.abs(rb['theta'][m]).max())
            tbnd = C*EPS*(kap_aug+kap_A+kap_S)*tmax
            for r, k in ks.items():
                z = k['states'][i, m]
                e = float(np.abs(z[:N]-rb['dx'][m]).max())/bnd
                et = float(np.abs(z[N:]-rb['theta'][m]).max())/tbnd
                worst = max(worst, e, et)
                assert e <= 1.0 and et <= 1.0, (r, w, modes[m].name, e, et)
                for j, row in enumerate(rows):
                    kref = row@rb['dx'][m][:row.size]
                    lim = bnd*float(np.abs(row).sum())+8*EPS*abs(kref)
                    ek = abs(k['K'][i, j, m]-kref)
                    assert ek <= lim, (r, w, modes[m].name, dets[j].name, ek/lim)
            if rv is not None:
                apart = max(apart, float(np.abs(rv['dx'][m]-rb['dx'][m]).max())/bnd,
                            float(np.abs(rv['theta'][m]-rb['theta'][m]).max())/tbnd)
    return worst, apart


@pytest.mark.parametrize('name, nodes, ckey', HT2_CONFIGS)
def test_ht2_two_speed_kernel_against_route_b(name, nodes, ckey, record_property):
    """HT-2: routes 'augmented' and 'loop' with u_h = 25 cm/s, tau_h = 3.25
    s (precursors at the system's 20 cm/s and loop) against route B
    assembled with Wc = M_f u_h/L and H = r_T exp(-i omega tau_h): states
    (dx and theta) within C eps (kappa_1(Z) |dx| + kappa_1(A)(|X_m| +
    |R||theta|) + kappa_1(S) |R||theta|), the kernel within that bound
    times the detector row's 1-norm; route B at the system's speed and
    loop lies at least 10 bounds away."""
    s = tn(name)
    ch = HT2_CHANNELS[ckey]
    fm = model(s, ch, nodes=nodes, **heat())
    th_sys = fx.thermal_params(s, R_T)
    worst, apart = _check_against_route_b(
        s, fm, ch, nodes, HT2_OMEGA, lambda w: R_T*np.exp(-1j*w*TAU_H), heat_th(s),
        th_sys=th_sys, H_sys=lambda w: R_T*np.exp(-1j*w*float(s.loop_time_s)))
    record_property('ht2_worst_over_bound', worst)
    record_property('ht2_system_speed_apart_over_bound', apart)
    assert apart >= 10.0, apart


@pytest.mark.parametrize('name', ('tN1', 'tZ'))
def test_ht3_zero_short_circuit_with_the_option(name):
    """HT-3 (the zero-coefficient identity with the option): every coefficient 0.0 gives
    noise_sim.kernel's K bitwise (the inlet mode 0) and the neutron states
    of noise_sim.mode_responses; the temperatures solve the two-speed
    thermal rows (route B with zero channels) within C kappa_1(T) eps."""
    s = tn(name)
    zero = ('production', 0.0, 0.0)
    modes = modes_of(s)
    dets = fx.fixture_detectors(s)
    N = s.n*(s.G+s.C)
    fm = model(s, zero, nodes='cells', **heat())
    k = fb.kernel(s, fm, modes, dets, HT2_OMEGA, return_states=True)
    assert k['record']['zero_short_circuit'] is True
    ref = ns.kernel(s, modes[:-1], dets, HT2_OMEGA)
    assert np.array_equal(k['K'][:, :, :-1], ref['K']) and not np.any(k['K'][:, :, -1])
    for i, w in enumerate(HT2_OMEGA):
        rb = fx.route_b(s, heat_th(s), zero, 'cells', modes, w,
                        H=R_T*np.exp(-1j*w*TAU_H))
        bound = C*EPS*fx.kappa_1_dense(rb['S'])
        for m in range(len(modes)):
            assert np.array_equal(k['states'][i, m, :N], rb['X_m'][m])
            t = rb['theta'][m]
            assert np.abs(k['states'][i, m, N:]-t).max() <= bound*np.abs(t).max(), (w, m)


# ===========================================================================
# HT-4: the plant with the option
# ===========================================================================

HT4_OMEGA = (1e-3, 0.18, 1.0)


def test_ht4_plant_against_route_b_with_the_heat_loop(record_property):
    """HT-4: tN1 (loop 8 s) with u_h = 25 cm/s, tau_h = 3.25 s and tP at
    3.25 s and Wc = M_f u_h/L: both routes against route B with the test's
    50-digit H_T(omega) at that Wc; the plant record carries tau_h and
    that Wc; H_T(0) the 50-digit one."""
    s = tn('tN1')
    th = heat_th(s, 0.0)
    kw = fx.plant_tP(TAU_H, th['Wc'])
    fm = model(s, nodes='cells', r_T=0.0, plant=fb.PlantReturn(**kw), **heat())
    worst, _ = _check_against_route_b(
        s, fm, fx.PROD_APTOY, 'cells', HT4_OMEGA,
        lambda w: fx.plant_reference(kw, w, th['Wc'])['H_T'], th)
    record_property('ht4_worst_over_bound', worst)
    rec = fb.thermal_block(s, fm, 0.5)['record']['derived']['loop']['plant']
    assert rec['loop_time_s'] == TAU_H and rec['Wc_W_per_K'] == th['Wc']
    assert abs(rec['residence_sum_s']-TAU_H) <= 4*EPS*TAU_H
    h0 = complex(rec['H_T_0']['real'], rec['H_T_0']['imag'])
    ref = fx.plant_reference(kw, 0.0, th['Wc'])['H_T']
    assert abs(h0-ref) <= 1e-12*abs(ref)


def _plant_run(s, tau_sum, u=U_H, tau_h=TAU_H):
    th = fx.thermal_params(s)
    Wc = th['Mf']*u/float(s.mesh.length)
    base = fx.plant_tP(tau_h, Wc)
    kw = dict(base, cold_leg_delay_s=base['cold_leg_delay_s']+(tau_sum-tau_h))
    fm = model(s, nodes=1, r_T=0.0, plant=fb.PlantReturn(**kw), **heat(u, tau_h))
    return fb.kernel(s, fm, (ns.absorption_mode('a', unit='1/cm'),),
                     [ns.Detector('g', groups=0)], (1.0,))


def test_ht4_plant_residence_against_the_heat_loop():
    """HT-4: with the option the plant residence sum is checked against
    heat_loop_time_s, within 1e-9 of it: on tN1 (loop 8 s) with tau_h = 1 s, a
    sum of 1 s and 1 s +- 3e-10 s (0.3 of the tolerance) is accepted, 1 s +-
    3e-9 s (3 times it; 0.375 of 1e-9 x 8 s) refused; a plant summing to the
    precursor loop 8 s is refused, naming heat_loop_time_s; without the option
    the 8 s plant is accepted."""
    s = tn('tN1')
    for off in (0.0, 3e-10, -3e-10):
        _plant_run(s, 1.0+off, tau_h=1.0)
    for off in (3e-9, -3e-9):
        with pytest.raises(ValueError, match='heat_loop_time_s'):
            _plant_run(s, 1.0+off, tau_h=1.0)
    with pytest.raises(ValueError, match='differs from heat_loop_time_s'):
        _plant_run(s, 8.0, tau_h=1.0)
    kw = fx.plant_tP(8.0, fx.thermal_params(s)['Wc'])
    fm = model(s, nodes=1, r_T=0.0, plant=fb.PlantReturn(**kw))
    fb.thermal_block(s, fm, 1.0)


# ===========================================================================
# HT-5: refusals
# ===========================================================================

@pytest.mark.parametrize('kw', (dict(heat_speed_cm_s=U_H), dict(heat_loop_time_s=TAU_H),
                                dict(heat_speed_cm_s=U_H, heat_loop_time_s=None),
                                dict(heat_speed_cm_s=None, heat_loop_time_s=TAU_H)),
                         ids=('speed', 'loop', 'loop-None', 'speed-None'))
def test_ht5_one_field_alone_is_refused(kw):
    with pytest.raises(ValueError, match=r'are set together or not at all, got'):
        thermal(tn('tN1'), **kw)


BAD_VALUES = (0.0, -0.0, -1.0, -1e-300, math.nan, math.inf, -math.inf, True, False, 1j,
              complex(2.0, 0.0), '25.0', b'1', [1.0])


@pytest.mark.parametrize('field', ('heat_speed_cm_s', 'heat_loop_time_s'))
@pytest.mark.parametrize('bad', BAD_VALUES, ids=repr)
def test_ht5_invalid_value_is_refused(field, bad):
    """Each field finite and > 0 (a zero is refused), real (bool, complex,
    strings refused)."""
    kw = heat()
    kw[field] = bad
    with pytest.raises(ValueError, match=field):
        thermal(tn('tN1'), **kw)


def test_ht5_smallest_positive_values_accepted():
    tm = thermal(tn('tN1'), heat_speed_cm_s=5e-324, heat_loop_time_s=5e-324)
    assert tm.heat_speed_cm_s == 5e-324 and tm.separate_heat_transport


def _calls(s, fm):
    return (lambda: fb.kernel(s, fm, (ns.absorption_mode('a'),), [ns.Detector('g', groups=0)],
                              (1.0,)),
            lambda: fb.kernel(s, fm, (ns.absorption_mode('a'),), [ns.Detector('g', groups=0)],
                              (1.0,), route='loop'),
            lambda: fb.thermal_block(s, fm, 1.0),
            lambda: fb.augmented_block(s, fm, 1.0),
            lambda: fb.thermal_omega_res(s, fm),
            lambda: fb.reactivity_coefficients(s, fm))


@pytest.mark.parametrize('nodes', (1, 'cells'))
def test_ht5_stagnant_system_refused(nodes):
    """A stagnant system (tS, with its sink) refuses the option in every
    feedback entry point."""
    s = tn('tS')
    fm = model(s, nodes=nodes, **heat())
    for call in _calls(s, fm):
        with pytest.raises(ValueError, match=r'separate heat transport .*needs a flowing system with a loop: a stagnant'):
            call()
    model(s, nodes=nodes)          # the same model without the option is fine
    fb.thermal_omega_res(s, model(s, nodes=nodes))


@pytest.mark.parametrize('nodes', (1, 'cells'))
def test_ht5_open_inlet_refused(nodes):
    """An open inlet (tO) refuses the option in every feedback entry point,
    thermal_omega_res included (which would otherwise give omega_T on 16
    nodes)."""
    s = tn('tO')
    fm = model(s, nodes=nodes, **heat())
    for call in _calls(s, fm):
        with pytest.raises(ValueError, match=r'separate heat transport .*needs a loop: the system has an open inlet'):
            call()
    assert fb.thermal_omega_res(s, model(s, nodes='cells'))['u_cm_s'] == 20.0


@pytest.mark.parametrize('fraction', (0.03, 0.0), ids=('active', 'zero'))
def test_ht5_decay_heat_refused(fraction):
    """Decay heat with the option is refused when the model is built, also with every
    power_fraction 0.0 (the separate heat transport: decay_heat not None)."""
    s = tn('tN1')
    dec = dh.DecayHeat((dh.HeatFamily('s1', 1.0, fraction, 'salt'),
                        dh.HeatFamily('f1', 0.0053, fraction, 'fixed')))
    with pytest.raises(ValueError, match=r'decay heat with a separate heat transport .*is refused'):
        fb.FeedbackModel(thermal(s, **heat()), channels(fx.PROD_APTOY), decay_heat=dec)
    fb.FeedbackModel(thermal(s), channels(fx.PROD_APTOY), decay_heat=dec)


@pytest.mark.parametrize('base', ('system', 'fv_critical'))
def test_ht5_time_domain_refused(base):
    """msrnoise.time_domain refuses the option (from_noise_system and
    augmented_system), the identity values included."""
    s = tn('tZ')
    for kw in (heat(), dict(heat_speed_cm_s=s.u, heat_loop_time_s=s.loop_time_s)):
        fm = model(s, nodes='cells', **kw)
        with pytest.raises(ValueError, match=r'time_domain refuses a feedback model with a separate heat transport'):
            td.from_noise_system(s, base=base, feedback=fm)
        plain = td.from_noise_system(s, base=base)
        with pytest.raises(ValueError, match=r'time_domain refuses a feedback model with a separate heat transport'):
            td.augmented_system(plain, feedback=fm)
    td.from_noise_system(s, base=base, feedback=model(s, nodes='cells'))


def test_ht5_at_power_refused():
    """at_power.solve refuses the option; at_power.kernel and
    at_power.augmented_block refuse a state that carries it (a state solved
    without it, the model then replaced)."""
    s = tn('tN1')
    for kw in (heat(), dict(heat_speed_cm_s=s.u, heat_loop_time_s=s.loop_time_s)):
        with pytest.raises(ValueError, match=r'at_power refuses a feedback model with a separate heat transport'):
            at_power.solve(s, model(s, nodes='cells', **kw))
    st = at_power.solve(s, model(s, nodes='cells'))
    modes = (ns.absorption_mode('a'), fb.inlet_temperature_mode('T'))
    dets = [ns.Detector('g', groups=0)]
    at_power.kernel(st, modes, dets, (1.0,))
    bad = dataclasses.replace(st, feedback=model(s, nodes='cells', **heat()))
    for call in (lambda: at_power.kernel(bad, modes, dets, (1.0,)),
                 lambda: at_power.kernel(bad, modes, dets, (1.0,), route='loop'),
                 lambda: at_power.augmented_block(bad, 1.0, modes)):
        with pytest.raises(ValueError, match=r'at_power refuses a feedback model with a separate heat transport'):
            call()


def test_ht5_run_noise_loop_return_refused():
    """run_noise.loop_return refuses the option (its H_T takes the system's
    loop time); without it, r_T exp(-i omega loop_time_s)."""
    s = tn('tZ')
    w = np.array([1e-2, 1.0])
    with pytest.raises(ValueError, match=r'run_noise has no separate heat transport'):
        run_noise.loop_return(s, model(s, **heat()), w)
    got = run_noise.loop_return(s, model(s), w)
    assert np.array_equal(got, R_T*np.exp(-1j*w*float(s.loop_time_s)))


def test_heat_transport_refusals_name_what_is_refused():
    """Every refusal message names the option and says what is refused."""
    s = tn('tN1')
    msgs = []
    for call in (lambda: thermal(s, heat_speed_cm_s=U_H),
                 lambda: thermal(s, heat_speed_cm_s=0.0, heat_loop_time_s=TAU_H),
                 lambda: fb.kernel(tn('tO'), model(tn('tO'), **heat()), (ns.absorption_mode('a'),),
                                   [ns.Detector('g', groups=0)], (1.0,)),
                 lambda: fb.thermal_block(tn('tS'), model(tn('tS'), **heat()), 1.0),
                 lambda: at_power.solve(s, model(s, **heat())),
                 lambda: td.from_noise_system(s, feedback=model(s, **heat())),
                 lambda: run_noise.loop_return(s, model(s, **heat()), [1.0])):
        with pytest.raises(ValueError) as e:
            call()
        msgs.append(str(e.value))
    said = ('are set together or not at all', 'must be finite and > 0', 'needs a loop',
            'needs a flowing system with a loop', 'at_power refuses', 'time_domain refuses',
            'run_noise has no separate heat transport')
    assert len(msgs) == len(said)
    for what, m in zip(said, msgs):
        assert what in m and 'heat_speed_cm_s' in m, m
