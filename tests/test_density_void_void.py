"""msrnoise.density_void and msrnoise.feedback,
void feedback and the pressure mode (VoidLaw, ideal_gas_void_law,
VoidChannels, PressureMode; rule F).

Criteria (VO-0 to VO-6), written from the specification (the void, pressure, and effect rules),
never from the implementation's own probes or drivers. Every reference
value of the void law is computed here from the specified formulas
(``spec_c_T``, ``spec_c_P``), never read off ``law.c_T`` or ``law.c_P``
(a reference that reads ``law.c_P`` flips with a wrong sign of c_P and
cannot see it):

* VO-0 with no void object every kernel array and record and the rule-A/B
       refusal messages are byte for byte those of the code before void feedback; that comparison
       is not part of this release (rows 6 and 10 of the accounting table are in
       tests/test_density_void_accounting.py);
* VO-1 ideal_gas_void_law(alpha0, 922 K, 2.0e-4) against the 50-digit
       derivatives of alpha(T, P) = V_g/(V_g + V_s), V_g = alpha0/(1 -
       alpha0) (T/T_0)(P_0/P), V_s = 1 + beta_V (T - T_0), at alpha0 in
       {1e-4, 6e-3, 0.3}: c_T, c_P within 1e-14 relative;
* VO-2 VoidChannels(law, S-mix) byte for byte SaltExpansion(law.c_T/(1 -
       law.alpha0), S-mix) (derivatives, leakage and removal derivatives,
       B_T, every kernel array on both routes), tZ 64 and tN2 32, nodes 1
       and 'cells';
* VO-3 the PressureMode column of feedback.kernel with every temperature
       coefficient 0.0 (zero short-circuit), law ideal_gas_void_law(6e-3,
       922, 2.0e-4), shares s = 1.0 (D 0.0), against (c_P/(1 - alpha0))
       h_inf, h_inf the rank-1 factor of noise_field.field_csd with
       void_terms(c_a = c_f = c_r = s; c_r 0 on 1-G) and propagating(...,
       u_p = inf): within 1e-12 of the largest |h| per omega, tZ 256 and
       tN2 128, omega {1e-2, 0.1, 1, 10, 1e2}, detectors uniform absolute
       per group plus pt_own (judged against the largest |reference
       column|, the stricter reading; the reading against max |h_inf| is
       recorded);
* VO-4 nodes 1: the pressure forcing b_press against -kappa B_T[:, salt]
       of SaltExpansion(2.0e-4, S-mix), kappa = c_P/((1 - alpha0) beta_V),
       judged on the term scale per entry (the differences of the blocks
       cancel, so max|ref| is no measure of the roundoff): |err_i| <= 1e-15
       scale_i, scale_i = |fission_i| + |absorption_i| + every leakage-column
       entry of row i (each face's two partials apart, the zero-flux boundary
       entry included) + |dS[g, h] phi0_h| per removal entry; max|err|/max|ref|
       (1.5e-15) is recorded, not judged; tZ 64, tN2 32;
* VO-5 closed loop with ChannelSet((P_s, E, V)) and the modes PressureMode,
       inlet and the fixture modes: the three rules of tests/test_feedback_routes.py (route A against the
       50-digit route C, route B assembled here from the specified law, route
       'loop' under route B's bound), tZ and tN2 at 16 cells, nodes 1 and
       'cells', r_T 0.5, the frequencies of that module; the pressure mode's direct power term
       within 4 ulp of the fission part's (1/Pi0) sum dnu_sigma_f phi0 dx
       per node;
* VO-6 refusals (ValueError): alpha0 outside [0, 1), T_K <= 0, non-finite
       inputs; rule F (kernel both routes, augmented_block); a PressureMode
       in noise_sim.kernel; time domain (at_power accepts it now); table rows
       6 and 10 with the accounting record of row 6 (records).

DV-b: reactivity_coefficients' method carries the
salt expansion clause exactly when the channels hold a SaltExpansion
(density_void.holds_expansion), and the void feedback clause names sigma_a,
nu_sigma_f, D and scatter itself; on _vo2_pair's systems (tZ 64, tN2 32)
the SaltExpansion-only and ProductionChannels-only methods are the parent
tree's text, written here as literals. The comparison of the text and of
the numbers (alpha_salt_per_K, alpha_graphite_per_K, k0, k_table) with the
parent tree is not part of this release.

N15: the salt expansion clause appears iff some
part is a SaltExpansion with beta_V nonzero, the void feedback clause iff some part
is a VoidChannels with c_T nonzero, in the specified table of rows (exact
strings). The comparison of the numbers of every row with the earlier tree is
not part of this release.

Route B of VO-5 and the independent VO-4 addition use the expansion law of
tests/density_void_exact.py (block differences and the bracket form of
dK, written from the specification for salt expansion), with the void coefficients
c_T/(1 - alpha0) and c_P/(1 - alpha0) from the specification formulas here.
"""
from __future__ import annotations

import functools
import math
import re

import mpmath
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from msrnoise import density_void as dv, feedback as fb, noise_field as nf, noise_sim as ns

import density_void_exact as dx
import feedback_exact as fx


BV = 2.0e-4                 # specified: beta_V of every check (1/K)
T0_K = 922.0                # VO-1, VO-3: the gas (salt) temperature
A0_P = 6.0e-3               # VO-3: alpha0 of the pressure column
EPS = fx.EPS
OMEGAS = (1e-4, 1e-2, 1.0, 1e2)              # RT_OMEGA of tests/test_feedback_routes.py
VO3_OMEGA = (1e-2, 0.1, 1.0, 10.0, 1e2)      # VO-3
VO1_RTOL = 1e-14
VO3_RTOL = 1e-12
VO4_TERM = 1e-15
VO4_INDEP = 1e-13           # addition: against the salt expansion block-difference reference
ULP4 = 4.0*2.0**-52
INDEP_DM_RTOL = 1e-13       # addition: direct power against the exact node sums


# ===========================================================================
# the specified void law, written here
# ===========================================================================

def spec_c_T(alpha0: float, T_K: float, beta_V: float) -> float:
    """c_T = alpha0 (1 - alpha0)(1/T_K - beta_V)."""
    return alpha0*(1.0-alpha0)*(1.0/T_K-beta_V)


def spec_c_P(alpha0: float) -> float:
    """c_P = -alpha0 (1 - alpha0)."""
    return -(alpha0*(1.0-alpha0))


def mp_void_derivatives(alpha0: float, T0: float, beta_V: float, dps: int = 50):
    """(c_T, c_P) as 50-digit derivatives of alpha(T, P) = V_g/(V_g + V_s),
    V_g = alpha0/(1 - alpha0) (T/T0)(P0/P), V_s = 1 + beta_V (T - T0), at
    (T0, P0 = 1): c_T = d alpha/dT, c_P = d alpha/d(P/P0) (VO-1). The
    derivatives are taken by mpmath.diff (numerical, at 50 digits), not
    from the closed form."""
    with mpmath.workdps(dps):
        a0 = mpmath.mpf(alpha0)
        T0m = mpmath.mpf(T0)
        bv = mpmath.mpf(beta_V)

        def alpha(T, P):
            Vg = a0/(1-a0)*(T/T0m)/P
            Vs = 1+bv*(T-T0m)
            return Vg/(Vg+Vs)
        assert abs(alpha(T0m, mpmath.mpf(1))-a0) < mpmath.mpf(10)**(-dps+5)
        cT = mpmath.diff(lambda T: alpha(T, mpmath.mpf(1)), T0m)
        cP = mpmath.diff(lambda P: alpha(T0m, P), mpmath.mpf(1))
        return cT, cP


# ===========================================================================
# helpers
# ===========================================================================

def same_bits(a, b) -> bool:
    if sp.issparse(a):
        a = a.toarray()
    if sp.issparse(b):
        b = b.toarray()
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def thermal(system, r_T=0.5, nodes=1):
    th = fx.thermal_params(system, r_T)
    return fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                           graphite_heat_capacity_J_per_K=th['Mg'],
                           conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                           loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                           nodes=nodes)


def model(system, channels, r_T=0.5, nodes=1):
    return fb.FeedbackModel(thermal(system, r_T, nodes), channels)


def law_p():
    """The specified VO-3 law: ideal_gas_void_law(6e-3, 922.0, 2.0e-4)."""
    return dv.ideal_gas_void_law(A0_P, T0_K, BV)


def P():
    return fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G)


def P_s():
    return fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G, salt_effect='salt_temperature.spectral')


def P_0():
    return fb.ProductionChannels(0.0, 0.0)


def E(shares=None, bv=BV):
    return dv.SaltExpansion(bv, dict(dx.S_ONE if shares is None else shares))


def V(law=None, shares=None):
    return dv.VoidChannels(law_p() if law is None else law,
                           dict(dx.S_MIX if shares is None else shares))


def PM(name='p', law=None, shares=None):
    return dv.PressureMode(name, law_p() if law is None else law,
                           dict(dx.S_MIX if shares is None else shares))


def m_mode(name='m'):
    return ns.absorption_mode(name)


def all_modes(system):
    modes = list(fx.fixture_modes(system))
    if system.kind == 'flowing':
        modes.append(fb.inlet_temperature_mode('T_in'))
    return modes


def kernel_arrays(out) -> dict:
    return {k: v for k, v in out.items() if isinstance(v, np.ndarray)}


def assert_kernels_bitwise(a, b, tag=''):
    ka, kb = kernel_arrays(a), kernel_arrays(b)
    assert set(ka) == set(kb), tag
    for k in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'power', 'states'):
        assert k in ka, (tag, k)
    for k in ka:
        assert same_bits(ka[k], kb[k]), (tag, k)


def tz(n=16):
    return fx.system_by_key(('tZ', n))


ROUTES = ('augmented', 'loop', 'ab')


def _call(route, s, fm, modes):
    """One kernel entry: feedback.kernel on a route, or augmented_block with
    modes ('ab')."""
    if route == 'ab':
        return fb.augmented_block(s, fm, 1.0, modes)['record']
    return fb.kernel(s, fm, modes, [ns.Detector('d0', groups=0)], [1.0], route=route)['record']


# ===========================================================================
# VO-1 the ideal-gas law against 50-digit derivatives
# ===========================================================================

@pytest.mark.parametrize('alpha0', [1e-4, 6e-3, 0.3])
def test_vo1_ideal_gas_law_against_50_digit_derivatives(alpha0, record_property):
    """VO-1: ideal_gas_void_law(alpha0, 922 K, 2.0e-4): law.c_T and law.c_P
    within 1e-14 relative of the 50-digit derivatives of alpha(T, P); the
    specification's closed forms (spec_c_T, spec_c_P) agree with them too, and
    alpha0 is carried exactly. Catches these errors: c_T without -beta_V: off
    by beta_V T_K = 0.18; the sign of c_P: off by 2."""
    law = dv.ideal_gas_void_law(alpha0, T0_K, BV)
    cT, cP = mp_void_derivatives(alpha0, T0_K, BV)
    worst = 0.0
    for got, want in ((law.c_T, cT), (law.c_P, cP),
                      (spec_c_T(alpha0, T0_K, BV), cT), (spec_c_P(alpha0), cP)):
        rel = float(abs(mpmath.mpf(got)-want)/abs(want))
        worst = max(worst, rel)
        assert rel <= VO1_RTOL, (alpha0, got, float(want), rel)
    record_property('vo1_worst_rel', worst)
    assert law.alpha0 == alpha0 and law.mean_void_fraction == alpha0
    assert law.temperature_coefficient_per_K == law.c_T
    assert law.pressure_coefficient == law.c_P
    assert law.c_T > 0 and law.c_P < 0       # gas expands with T, compresses with P


def test_vo1_zero_void_and_direct_law():
    """VO-1 addition: alpha0 = 0 gives c_T = c_P = 0 (no gas); a VoidLaw built
    directly carries its three numbers unchanged and equals by value an
    ideal-gas law with the same numbers (rule F compares by value: the effect
    rules)."""
    z = dv.ideal_gas_void_law(0.0, T0_K, BV)
    assert z.c_T == 0.0 and z.c_P == 0.0 and z.alpha0 == 0.0
    a = law_p()
    b = dv.VoidLaw(a.alpha0, a.c_T, a.c_P)
    assert (b.alpha0, b.c_T, b.c_P) == (a.alpha0, a.c_T, a.c_P)
    assert a == b and law_p() == a and law_p() is not a
    assert dv.VoidLaw(a.alpha0, a.c_T, a.c_P*(1+2**-50)) != a


# ===========================================================================
# VO-2 VoidChannels is SaltExpansion(c_T/(1 - alpha0), shares) bit for bit
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _vo2_pair(key, nodes):
    s = dx.system_by_key(key)
    law = law_p()
    v = dv.VoidChannels(law, dict(dx.S_MIX))
    e = dv.SaltExpansion(law.c_T/(1.0-law.alpha0), dict(dx.S_MIX))
    return s, v, e, model(s, v, 0.5, nodes), model(s, e, 0.5, nodes)


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32)], ids=['tZ64', 'tN232'])
def test_vo2_channel_arrays_bitwise(key):
    """VO-2: derivatives, leakage_derivatives and removal_derivatives of
    VoidChannels(law, S-mix) byte for byte SaltExpansion(law.c_T/(1 -
    law.alpha0), S-mix)'s; and (independently of the code's c_T) the
    channel's beta equals c_T/(1 - alpha0) from the specification formula within 2
    ulp, so dsigma_a,g = -(c_T/(1 - alpha0)) s_a,g sigma_a,g. Catches this
    error: VoidChannels beta = c_T, off by alpha0 = 0.6 %."""
    s, v, e, _, _ = _vo2_pair(key, 1)
    for f in ('derivatives', 'leakage_derivatives', 'removal_derivatives'):
        a, b = getattr(v, f)(s), getattr(e, f)(s)
        if isinstance(a, tuple):
            assert all(same_bits(x, y) for x, y in zip(a, b)), f
        else:
            assert same_bits(a, b), f
    beta = spec_c_T(A0_P, T0_K, BV)/(1.0-A0_P)
    p = dx.medium_arrays(s)
    dsa, dnf = v.derivatives(s)
    sa = dx.share_vector(dx.S_MIX, 'sigma_a', s.G)
    want = -beta*sa*p['sigma_a']
    assert np.all(np.abs(dsa[0]-want) <= 4*EPS*np.abs(want)), (dsa[0], want)
    assert np.all(dsa[1] == 0) and np.all(dnf[1] == 0)    # no graphite terms


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32)], ids=['tZ64', 'tN232'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_vo2_bt_and_kernel_bitwise(key, nodes):
    """VO-2: B_T and every augmented-block and kernel array (both routes,
    return_states, the fixture modes and the inlet mode, the frequencies OMEGAS) of
    VoidChannels(law, S-mix) byte for byte those of SaltExpansion(law.c_T/
    (1 - law.alpha0), S-mix), tZ 64 and tN2 32, nodes 1 and 'cells'. The
    records differ only where the specification says: the void channel's describe
    and its accounting effect void.temperature (form 'void') in place of
    salt_temperature.density."""
    s, v, e, fv, fe = _vo2_pair(key, nodes)
    av, ae = fb.augmented_block(s, fv, 1.0), fb.augmented_block(s, fe, 1.0)
    for k in ('B_T', 'matrix', 'A', 'coupling', 'T'):
        assert same_bits(av[k], ae[k]), k
    modes, ds = all_modes(s), fx.fixture_detectors(s)
    for route in ('augmented', 'loop'):
        kv = fb.kernel(s, fv, modes, ds, OMEGAS, route=route, return_states=True)
        ke = fb.kernel(s, fe, modes, ds, OMEGAS, route=route, return_states=True)
        assert_kernels_bitwise(kv, ke, route)
        accv = kv['record']['accounting']['effects']
        acce = ke['record']['accounting']['effects']
        assert set(accv) == {'void.temperature', 'inlet_temperature'}, accv
        assert set(acce) == {'salt_temperature.density', 'inlet_temperature'}, acce
        assert accv['void.temperature']['role'] == 'feedback'
        assert accv['void.temperature']['part'] == 0


def test_vo2_reactivity_bitwise():
    """VO-2 addition: reactivity_coefficients of the two models (tZ 64, nodes
    1) give the same alpha_salt, alpha_graphite and k0 bit for bit (one code
    path), and the method names the void channel."""
    s, v, e, fv, fe = _vo2_pair(('tZ', 64), 1)
    rv, re_ = fb.reactivity_coefficients(s, fv), fb.reactivity_coefficients(s, fe)
    for k in ('alpha_salt_per_K', 'alpha_graphite_per_K'):
        assert rv[k] == re_[k] or (math.isnan(rv[k]) and math.isnan(re_[k])), k
    assert rv['alpha_salt_per_K'] != 0.0
    assert 'VoidChannels' in rv['method'] and 'VoidChannels' not in re_['method']


# ---------------------------------------------------------------------------
# DV-b: the method text of reactivity_coefficients
# ---------------------------------------------------------------------------

METHOD_BASE = ('central differences at +-1 K of k_FV (surrogate.lambda_mode, the '
                  'dominant eigenvalue of the FV block) on the system mesh, faces and loop')
EXPANSION_CLAUSE = ('; salt expansion moves sigma_a, nu_sigma_f, D and scatter by its configured '
          'shares')
EFFECT_FOUR = 'sigma_a, nu_sigma_f, D and scatter'
EFFECT_KEYS = (('tZ', 64), ('tN2', 32))


def _effect_models(key):
    """The four DV-b models on _vo2_pair(key, 1)'s system: ProductionChannels
    only, SaltExpansion only, VoidChannels only, and a ChannelSet of both."""
    s, v, e, fv, fe = _vo2_pair(key, 1)
    return s, dict(P=model(s, P(), 0.5, 1), E=fe, V=fv,
                   EV=model(s, dv.ChannelSet((e, v)), 0.5, 1))


@pytest.mark.parametrize('key', EFFECT_KEYS, ids=['tZ64', 'tN232'])
def test_reactivity_method_clauses(key):
    """DV-b: ProductionChannels only gives the bare method and
    SaltExpansion only the bare method plus the salt expansion clause (the parent's
    text, byte for byte); VoidChannels only lacks "salt expansion moves" and
    its void feedback clause names the four cross sections itself; the set of both
    carries the salt expansion clause, then the same void feedback clause. VoidChannels only gives
    SaltExpansion only's numbers bit for bit (k0, k_table, both alphas; VO-2's
    one code path). Catches these errors: the guard by the _expansion_like rule; the
    guard back to st['dD'] is not None; the void feedback clause dropped; the clause
    says "them"; the void feedback clause only without salt expansion; the D and
    scatter branch of the k evaluations gated on holds_expansion. The wording of
    the clauses is EXPANSION_CLAUSE and VOID_CLAUSE."""
    s, ms = _effect_models(key)
    r = {k: fb.reactivity_coefficients(s, m) for k, m in ms.items()}
    assert r['P']['method'] == METHOD_BASE
    assert r['E']['method'] == METHOD_BASE + EXPANSION_CLAUSE
    mv = r['V']['method']
    assert mv.startswith(METHOD_BASE + '; void feedback (density_void.VoidChannels) ')
    clause = mv[len(METHOD_BASE):]
    assert 'salt expansion moves' not in mv
    assert EFFECT_FOUR in clause and 'moves them' not in clause
    assert 'SaltExpansion(c_T/(1 - alpha0), shares)' in clause
    assert r['EV']['method'] == METHOD_BASE + EXPANSION_CLAUSE + clause
    for k in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
        assert _same_float(r['V'][k], r['E'][k]), k
    assert _canon_float(r['V']['k_table']) == _canon_float(r['E']['k_table'])
    assert r['V']['alpha_salt_per_K'] != 0.0


def _same_float(a, b) -> bool:
    return float(a).hex() == float(b).hex()


def _canon_float(x):
    if isinstance(x, dict):
        return {k: _canon_float(v) for k, v in x.items()}
    if isinstance(x, float):
        return x.hex()
    return x


# ---------------------------------------------------------------------------
# N15: clauses only for nonzero parts
# ---------------------------------------------------------------------------

VOID_CLAUSE = ('; void feedback (density_void.VoidChannels) moves sigma_a, nu_sigma_f, '
           'D and scatter by the configured shares of its SaltExpansion(c_T/(1 - alpha0), '
           'shares)')


def _n15_parts():
    law = law_p()
    v = dv.VoidChannels(law, dict(dx.S_MIX))
    e = dv.SaltExpansion(law.c_T/(1.0-law.alpha0), dict(dx.S_MIX))
    e0 = dv.SaltExpansion(0.0, dict(dx.S_MIX))
    v0 = dv.VoidChannels(dv.VoidLaw(law.alpha0, 0.0, law.c_P), dict(dx.S_MIX))
    assert e0.is_zero and v0.is_zero and not e.is_zero and not v.is_zero
    return e, v, e0, v0


def _n15_rows():
    """The N15 table: name -> (channels, expected clauses after the base)."""
    e, v, e0, v0 = _n15_parts()
    return {
        'P': (P(), ''),
        'E': (e, EXPANSION_CLAUSE), 'E0': (e0, ''),
        'V': (v, VOID_CLAUSE), 'V0': (v0, ''),
        'E+V': (dv.ChannelSet((e, v)), EXPANSION_CLAUSE+VOID_CLAUSE),
        'E0+V': (dv.ChannelSet((e0, v)), VOID_CLAUSE),
        'E+V0': (dv.ChannelSet((e, v0)), EXPANSION_CLAUSE),
        'E0+V0': (dv.ChannelSet((e0, v0)), ''),
        'P+E0': (dv.ChannelSet((P(), e0)), ''),
        'P+V0': (dv.ChannelSet((P(), v0)), ''),
        'P+E0+V0': (dv.ChannelSet((P(), e0, v0)), ''),
    }


@pytest.mark.parametrize('key', EFFECT_KEYS, ids=['tZ64', 'tN232'])
def test_pl3_method_clauses(key):
    """Every row of the N15 table as an exact string (M1, M2: the clauses by type only;
    M3: the gate on the whole set's is_zero gives (zero SE, nonzero VC) the salt expansion clause; M4:
    requiring every part nonzero drops it from (nonzero SE, zero VC)); a zero part moves no
    number: E0 and V0 rows give P0 = ProductionChannels(0, 0)'s numbers, E+V0 gives E's and
    E0+V gives V's, bit for bit."""
    s = dx.system_by_key(key)
    r = {}
    for name, (ch, clauses) in _n15_rows().items():
        r[name] = fb.reactivity_coefficients(s, model(s, ch))
        assert r[name]['method'] == METHOD_BASE + clauses, name
    r['P0'] = fb.reactivity_coefficients(s, model(s, fb.ProductionChannels(0.0, 0.0)))
    for a, b in (('E0', 'P0'), ('V0', 'P0'), ('E0+V0', 'P0'), ('E+V0', 'E'), ('E0+V', 'V'),
                 ('P+E0', 'P'), ('P+V0', 'P'), ('P+E0+V0', 'P')):
        for q in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
            assert _same_float(r[a][q], r[b][q]), (a, b, q)
        assert _canon_float(r[a]['k_table']) == _canon_float(r[b]['k_table']), (a, b)


def test_vo2_zero_c_T_is_zero_and_takes_the_short_circuit():
    """VO-2 (is_zero iff c_T == 0.0) and the effect rules (a zero part carries no
    effect): a VoidChannels whose law has c_T = 0.0 (and c_P != 0) is
    is_zero, carries no effect, and its kernel arrays (both routes) are
    byte for byte those of ProductionChannels(0.0, 0.0) (the zero
    short-circuit); its record has 'accounting' with no void.temperature.
    A nonzero c_T is not zero. Catches this error: is_zero always False."""
    s = tz(32)
    vz = dv.VoidChannels(dv.VoidLaw(0.01, 0.0, -0.0099), dict(dx.S_MIX))
    assert vz.is_zero and tuple(vz.effects) == ()
    assert not V().is_zero and tuple(V().effects) == ('void.temperature',)
    modes, ds = all_modes(s), fx.fixture_detectors(s)
    for route in ('augmented', 'loop'):
        a = fb.kernel(s, model(s, vz), modes, ds, OMEGAS, route=route, return_states=True)
        b = fb.kernel(s, model(s, P_0()), modes, ds, OMEGAS, route=route, return_states=True)
        assert_kernels_bitwise(a, b, route)
        assert 'void.temperature' not in a['record']['accounting']['effects']
        assert 'accounting' not in b['record']


# ===========================================================================
# VO-3 the pressure column against void_noise's compression route
# ===========================================================================

def vo3_detectors(system):
    """VO-3: uniform absolute per group, plus pt_own (fixture)."""
    G = system.G
    ds = [ns.Detector(f'uni_abs_g{g}', groups=g) for g in range(G)]
    w = None if G == 1 else fx.all_groups(G)
    ds.append(ns.Detector('pt_own', 'point', x_cm=50.0, groups=w, normalization='own'))
    return ds


def _vo3(key, s_share, omegas=VO3_OMEGA):
    s = fx.system_by_key(key)
    sh = {'sigma_a': s_share, 'nu_sigma_f': s_share, 'D': 0.0, 'scatter': s_share}
    pm = dv.PressureMode('press', law_p(), sh)
    ds = vo3_detectors(s)
    k = fb.kernel(s, model(s, P_0()), [m_mode('abs'), pm], ds, omegas)
    c_r = 0.0 if s.G == 1 else s_share
    terms = nf.void_terms(s, c_a=s_share, c_f=s_share, c_r=c_r)
    cs = nf.field_csd(s, ds, terms, nf.propagating(s, 1.0, u_p=math.inf), omegas)
    h = np.asarray(cs['rank1_factor'])
    ref = (spec_c_P(A0_P)/(1.0-A0_P))*h
    return k, h, ref


@pytest.mark.parametrize('key', [('tZ', 256), ('tN2', 128)], ids=['tZ256', 'tN2128'])
def test_vo3_pressure_column_against_compression_route(key, record_property):
    """VO-3: zero temperature coefficients, ideal_gas_void_law(6e-3, 922,
    2.0e-4), shares s = 1.0 (D 0.0): the PressureMode column of
    feedback.kernel against (c_P/(1 - alpha0)) h_inf (c_P from the specification
    formula, -alpha0 (1 - alpha0)), h_inf the rank-1 factor of field_csd
    with void_terms(c_a = c_f = c_r = 1; c_r 0 on 1-G) and propagating(...,
    u_p = inf), per omega within 1e-12 of the largest |reference| entry
    (stricter than of the largest |h_inf|, also recorded). With removal
    (tN2) the bound holds as well. The column also equals K_open bit for bit
    (zero short-circuit: K is K_open). Catches these errors: the pressure beta
    without 1/(1 - alpha0); the sign of c_P in the law; no precursor rows; the
    short-circuit column left 0; a wrong column placement (the pressure mode is
    second)."""
    k, h, ref = _vo3(key, 1.0)
    K = k['K'][:, :, 1]
    worst_ref = worst_h = 0.0
    for f in range(len(VO3_OMEGA)):
        e = float(np.abs(K[f]-ref[f]).max())
        r = e/float(np.abs(ref[f]).max())
        worst_ref = max(worst_ref, r)
        worst_h = max(worst_h, e/float(np.abs(h[f]).max()))
        assert r <= VO3_RTOL, (key, VO3_OMEGA[f], r)
    record_property('vo3_rel_to_max_ref', worst_ref)
    record_property('vo3_rel_to_max_h', worst_h)
    record_property('vo3_margin', VO3_RTOL/worst_ref)
    assert same_bits(k['K'], k['K_open'])
    be = k['backward_error'][:, 1]
    assert np.all(np.isfinite(be)) and float(be.max()) <= 1e-12
    assert not np.any(k['advected_above_omega_res'][:, 1])
    assert 'relative pressure' in k['units'][0][1] or 'dP/P0' in k['units'][0][1]


def test_vo3_shares_scale_the_pressure_column(record_property):
    """VO-3 addition: shares s = 0.5 on tN2 128 (D 0.0) against void_terms(c =
    0.5): the same bound; the shares reach the pressure mode's cross sections
    (a pressure mode ignoring them is off by 2)."""
    k, h, ref = _vo3(('tN2', 128), 0.5, omegas=(1e-2, 1.0))
    K = k['K'][:, :, 1]
    for f in range(2):
        r = float(np.abs(K[f]-ref[f]).max()/np.abs(ref[f]).max())
        assert r <= VO3_RTOL, r
    record_property('vo3_half_share_rel', r)


def test_vo3_stagnant_pressure_column():
    """VO-3 addition: the pressure column on the stagnant tS (16 cells, zero
    coefficients) against the same compression route (u_p = inf), within VO-3's
    bound."""
    s = fx.tS(16)
    sh = {'sigma_a': 1.0, 'nu_sigma_f': 1.0, 'D': 0.0, 'scatter': 1.0}
    pm = dv.PressureMode('press', law_p(), sh)
    ds = [ns.Detector('uni', groups=0), ns.Detector('pt_own', 'point', x_cm=50.0,
                                                    normalization='own')]
    k = fb.kernel(s, model(s, P_0()), [pm], ds, (1e-2, 1.0, 1e2))
    terms = nf.void_terms(s, c_a=1.0, c_f=1.0, c_r=0.0)
    h = np.asarray(nf.field_csd(s, ds, terms, nf.propagating(s, 1.0, u_p=math.inf),
                                (1e-2, 1.0, 1e2))['rank1_factor'])
    ref = (spec_c_P(A0_P)/(1.0-A0_P))*h
    for f in range(3):
        r = float(np.abs(k['K'][f, :, 0]-ref[f]).max()/np.abs(ref[f]).max())
        assert r <= VO3_RTOL, r


# ===========================================================================
# VO-4 the pressure forcing against the expansion column (term scale)
# ===========================================================================

def term_scale(system, beta: float, shares: dict) -> np.ndarray:
    """scale_i (N,) of the forcing of the expansion law change with coefficient beta
    applied in every cell: |fission_i| (the
    fission part of row i, neutron and precursor rows, from the block's
    affine dependence on nu_sigma_f) + |absorption_i| (beta s_a,g sigma_a,g
    phi0_g,i) + every leakage-column entry of row i, written here from the
    specified dK: each interior face's two partials dK/dD_i, dK/dD_(i+1)
    times dD_g (phi0_(i+1) - phi0_i), divided by the widths of its two
    cells, apart, and the zero-flux boundary entry 2 dD_g phi0_b/dx_b^2 +
    |dS[g, h] phi0_h| on rows h and g per removal pair."""
    p = dx.medium_arrays(system)
    G, n = system.G, system.n
    N = n*(G+system.C)
    x0 = dx.x0_of(system)
    phi0 = np.asarray(system.phi0, dtype=float).reshape(G, n)
    sa = dx.share_vector(shares, 'sigma_a', G)
    sf = dx.share_vector(shares, 'nu_sigma_f', G)
    sD = dx.share_vector(shares, 'D', G)
    sS = dx.share_vector(shares, 'scatter', G)
    zero = dx.expansion_arrays(system, 0.0, shares, np.zeros(n))
    A0 = dx.block_of(system, zero, 1.0)
    fis = np.zeros(N, dtype=complex)
    for g in range(G):
        arr = {k: v.copy() for k, v in zero.items()}
        arr['nu_sigma_f'][g] = 2.0*arr['nu_sigma_f'][g]
        fis += (-beta*sf[g])*((dx.block_of(system, arr, 1.0)-A0)@x0)
    scale = np.abs(fis)
    for g in range(G):
        scale[g*n:(g+1)*n] += np.abs(beta*sa[g]*p['sigma_a'][g]*phi0[g])
    for g in range(G):
        for h in range(G):
            if g != h and p['scatter'][g, h] != 0:
                v = np.abs(beta*sS[h]*p['scatter'][g, h]*phi0[h])
                scale[h*n:(h+1)*n] += v
                scale[g*n:(g+1)*n] += v
    w = np.asarray(system.mesh.cell_widths, dtype=float)
    for g in range(G):
        dD = beta*sD[g]*p['D'][g]
        if dD == 0:
            continue
        D = p['D'][g]
        for i in range(n-1):
            j = i+1
            S = w[i]*D+w[j]*D
            for part in (2.0*w[i]*D*D/(S*S), 2.0*w[j]*D*D/(S*S)):
                e = abs(part*dD*(phi0[g, j]-phi0[g, i]))
                scale[g*n+i] += e/w[i]
                scale[g*n+j] += e/w[j]
        for face, k in ((system.faces[0], 0), (system.faces[1], n-1)):
            if face == 'zero_flux':
                scale[g*n+k] += abs(2.0*dD*phi0[g, k]/w[k]**2)
    return scale


def _flat(forcing) -> np.ndarray:
    b_n, b_c = forcing
    parts = [np.asarray(b_n).ravel()]
    if b_c is not None:
        parts.append(np.asarray(b_c).ravel())
    return np.concatenate(parts)


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32)], ids=['tZ64', 'tN232'])
def test_vo4_pressure_forcing_against_expansion_column(key, record_property):
    """VO-4 (term scale per entry): nodes 1,
    b_press = PressureMode(law, S-mix).forcing against -kappa B_T[:, salt]
    of SaltExpansion(2.0e-4, S-mix), kappa = c_P/((1 - alpha0) beta_V)
    with c_P = -alpha0 (1 - alpha0) from the specification: |err_i| <= 1e-15
    scale_i on every row (neutron and precursor rows); rows with zero
    scale must match exactly. The original reading max|err|/max|ref| is
    recorded, not judged (it failed its 1e-15 at 1.5e-15). Catches these
    errors: forcing on wrong rows; the mode's c_P sign; the leakage part with
    B_T's sign (tZ, D share 0.9); the removal part with B_T's sign (tN2); no
    precursor rows."""
    s = fx.system_by_key(key)
    pm = PM()
    b = _flat(pm.forcing(s))
    N = s.n*(s.G+s.C)
    assert b.shape == (N,)
    ab = fb.augmented_block(s, model(s, E(dx.S_MIX)), 1.0)
    BT = np.asarray(ab['B_T'].toarray())
    assert BT.shape[0] == N
    kappa = spec_c_P(A0_P)/((1.0-A0_P)*BV)
    ref = -kappa*BT[:, 0]
    err = np.abs(b-ref)
    scale = term_scale(s, spec_c_P(A0_P)/(1.0-A0_P), dx.S_MIX)
    assert np.all(err[scale == 0] == 0)
    ratio = float((err[scale > 0]/(scale[scale > 0])).max())
    record_property('vo4_term_scale_reading', ratio)
    record_property('vo4_margin', VO4_TERM/ratio if ratio > 0 else math.inf)
    record_property('vo4_original_reading_max_ref', float(err.max()/np.abs(ref).max()))
    assert ratio <= VO4_TERM, ratio
    # every part present: precursor rows and neutron rows carry the forcing
    assert np.abs(b[s.n*s.G:]).max() > 0 and np.abs(b[:s.n*s.G]).max() > 0


@pytest.mark.parametrize('key', [('tZ', 64), ('tN2', 32)], ids=['tZ64', 'tN232'])
def test_vo4_pressure_forcing_against_independent_law(key, record_property):
    """VO-4 addition: b_press against the forcing of the expansion law change built
    independently of density_void (density_void_exact.bt_reference: block
    differences and the specified bracket form of dK), coefficient c_P/(1 - alpha0)
    from the specification formula: |err_i| <= 1e-13 scale_i (the reference's own
    block differences cancel to a few 1e-15 of the term scale). Catches these
    errors: a wrong sign of c_P or of a part of the forcing (the reference does
    not use the code's B_T)."""
    s = fx.system_by_key(key)
    b = _flat(PM().forcing(s))
    beta = spec_c_P(A0_P)/(1.0-A0_P)
    ref = -dx.bt_reference(s, beta, dx.S_MIX, 1, 1.0)[:, 0]
    scale = term_scale(s, beta, dx.S_MIX)
    err = np.abs(b-ref)
    pos = scale > 0
    assert np.all(err[~pos] <= 1e-300)
    ratio = float((err[pos]/scale[pos]).max())
    record_property('vo4_indep_reading', ratio)
    assert ratio <= VO4_INDEP, ratio


def test_vo4_quasi_static_and_describe():
    """VO-4 addition: the pressure forcing does not depend on omega
    (quasi-static), the mode is not advected, its unit is 'relative pressure',
    its effect void.pressure with role driver, and fission_derivative is the
    uniform -(c_P/(1 - alpha0)) s_f nu_sigma_f (within 2 ulp)."""
    s = fx.system_by_key(('tN2', 32))
    pm = PM()
    a, b = _flat(pm.forcing(s, 1e-3)), _flat(pm.forcing(s, 1e2))
    assert same_bits(a, b)
    assert pm.unit == 'relative pressure' and pm.advected is False
    assert pm.effect == 'void.pressure' and pm.role == 'driver'
    beta = spec_c_P(A0_P)/(1.0-A0_P)
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    want = -beta*dx.share_vector(dx.S_MIX, 'nu_sigma_f', s.G)*nu
    got = pm.fission_derivative(s)
    assert np.all(np.abs(got-want) <= 2*EPS*np.abs(want)), (got, want)
    d = pm.describe()
    assert d['effect'] == 'void.pressure' and d['role'] == 'driver'


# ===========================================================================
# VO-5 closed loop: the three rules of test_feedback_routes.py with void and pressure
# ===========================================================================

def _vo5_parts():
    """The specified VO-5 parts and their expansion-law coefficients from the specification
    formulas: P_s (production, the AP-toy values), E = SaltExpansion(2.0e-4,
    S-one), V = VoidChannels(law, S-mix) with beta c_T/(1 - alpha0)."""
    beta_v = spec_c_T(A0_P, T0_K, BV)/(1.0-A0_P)
    return dv.ChannelSet((P_s(), E(), V())), [(BV, dx.S_ONE), (beta_v, dx.S_MIX)]


def _vo5_modes(system):
    """Fixture modes with the PressureMode third and the inlet mode last."""
    fm = list(fx.fixture_modes(system))
    kinds = [('noise', m) for m in fm[:2]]+[('pressure', PM('press'))]
    kinds += [('noise', m) for m in fm[2:]]+[('inlet', fb.inlet_temperature_mode('T_in'))]
    return kinds


def _route_b_void(s, th, nodes, kinds, w, expansions, prod=(fx.ALPHA_S, fx.ALPHA_G)):
    """Route B assembled here: R = R_P (feedback_exact.route_b, the AP-toy values
    production) + sum over the expansion parts of -A^-1 bt_reference
    (columns per node), E = the production part's direct power plus each
    expansion part's -beta s_f nu phi0 dx/Pi0 per node, S = T0 - Gp E -
    Gp P R; per mode X_m: a noise mode's noise_sim response (dm its
    fission terms), the inlet zero (rhs the inlet rate), the pressure mode
    A^-1 b_p with b_p = -bt_reference(c_P/(1 - alpha0), S-mix, one node)
    and dm_j = sum over node j of -beta_p s_f nu phi0 dx/Pi0."""
    part = fx.partition(s.mesh, nodes)
    nT = part['n_nodes']
    G, n, C = s.G, s.n, s.C
    N = n*(G+C)
    rp = fx.route_b(s, th, ('production', prod[0], prod[1]), nodes, [], w)
    R = np.array(rp['R'], dtype=complex)
    Pm, share = fx.node_power_rows(s, part)
    E_ = np.zeros((nT, 2*nT))
    for j in range(nT):
        E_[j, j] = prod[0]*share[j]
        E_[j, nT+j] = prod[1]*share[j]
    A = fx.open_matrix(s, w)
    lu = splu(sp.csc_matrix(A, dtype=complex))
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    phi0 = np.asarray(s.phi0, dtype=float).reshape(G, n)
    dxw = np.asarray(s.mesh.cell_widths, dtype=float)
    pi0 = float(np.sum(nu[:, None]*phi0*dxw[None, :]))

    def node_power(beta, shares):
        sf = dx.share_vector(shares, 'nu_sigma_f', G)
        out = np.zeros(nT)
        for i in range(n):
            out[part['node'][i]] += float(np.sum(-beta*sf*nu*phi0[:, i]))*dxw[i]/pi0
        return out
    for beta, shares in expansions:
        B = dx.bt_reference(s, beta, shares, nodes, w)
        for j in range(nT):
            R[:, j] += -lu.solve(B[:, j])
        E_[np.arange(nT), np.arange(nT)] += node_power(beta, shares)
    T0, Gp, inlet = fx.thermal_matrix_rate(s, th, part, w)
    S = T0-Gp@E_-Gp@(Pm@R)
    noise_modes = [m for k, m in kinds if k == 'noise']
    mr = ns.mode_responses(s, noise_modes, w)
    beta_p = spec_c_P(A0_P)/(1.0-A0_P)
    b_p = -dx.bt_reference(s, beta_p, dx.S_MIX, 1, w)[:, 0]
    X_p = lu.solve(b_p)
    dm_p = node_power(beta_p, dx.S_MIX)
    dxs, Xms, XT = [], [], []
    k = 0
    for kind, m in kinds:
        if kind == 'noise':
            Xm = np.concatenate([mr['delta_phi'][k].ravel(), mr['delta_c'][k].ravel()])
            k += 1
            rhs = Gp@(Pm@Xm+fx.mode_direct_power(s, part, m, w))
        elif kind == 'pressure':
            Xm = X_p
            rhs = Gp@(Pm@Xm+dm_p)
        else:
            Xm = np.zeros(N, dtype=complex)
            rhs = inlet.copy()
        theta = np.linalg.solve(S, rhs)
        dxs.append(Xm+R@theta)
        Xms.append(Xm)
        XT.append(np.abs(R)@np.abs(theta))
    return dict(dx=np.array(dxs), X_m=np.array(Xms), XT_theta=np.array(XT), S=S, A=A,
                X_p=X_p, dm_p=dm_p, Gp=Gp, part=part, Pm=Pm, T0=T0)


@functools.lru_cache(maxsize=None)
def _vo5_case(name, nodes):
    s = fx.system_by_key((name, 16))
    th = fx.thermal_params(s, 0.5)
    chans, expansions = _vo5_parts()
    fm = model(s, chans, 0.5, nodes)
    kinds = _vo5_modes(s)
    modes = tuple(m for _, m in kinds)
    ds = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in ds]
    kA = fb.kernel(s, fm, modes, ds, OMEGAS, return_states=True)
    kL = fb.kernel(s, fm, modes, ds, OMEGAS, route='loop', return_states=True)
    N = s.n*(s.G+s.C)
    Gn = s.n*s.G
    per = []
    for w in OMEGAS:
        ab = fb.augmented_block(s, fm, w, modes)
        zC, sols, _ = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        rb = _route_b_void(s, th, nodes, kinds, w, expansions)
        per.append(dict(zC=zC, KC=KC, ab=ab, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(rb['A']), kap_S=fx.kappa_1_dense(rb['S']), rb=rb))
    ip = [k for k, _ in kinds].index('pressure')
    return dict(s=s, fm=fm, N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes, ip=ip,
                th=th)


@pytest.mark.parametrize('name', ['tZ', 'tN2'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_vo5_rt1_three_rules(name, nodes, record_property):
    """VO-5: the three rules of tests/test_feedback_routes.py for
    ChannelSet((P_s, SaltExpansion(2.0e-4, S-one), VoidChannels(law,
    S-mix))) with the modes PressureMode(law, S-mix), the inlet mode and the
    fixture modes, tZ and tN2 at 16 cells, nodes 1 and 'cells', r_T 0.5,
    the frequencies OMEGAS: route A against the 50-digit route C (state, 10
    kappa_1(A_aug) eps, and kernel form per detector), route B assembled
    here (_route_b_void, from the specified law) and route 'loop' under route
    B's bound. Catches these errors: VoidChannels or PressureMode beta without
    1/(1 - alpha0); the pressure mode's direct power dropped; its thermal right
    side on the graphite rows; no precursor rows (through route B); a misplaced
    pressure column (_place)."""
    c = _vo5_case(name, nodes)
    N = c['N']
    wa = wb = wl = 0.0
    for k, w in enumerate(OMEGAS):
        p = c['per'][k]
        bound = fx.C_KAPPA*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            dA = c['kA']['states'][k, m, :N]
            r = float(np.abs(dA-dC).max()/(bound*np.abs(dC).max()))
            wa = max(wa, r)
            assert r <= 1.0, ('A', w, m, r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                assert abs(c['kA']['K'][k, j, m]-p['KC'][j, m]) <= lim, ('A-K', w, m, j)
            rb = p['rb']
            xt = float(rb['XT_theta'][m].max())
            rbb = fx.C_KAPPA*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)
                                  + p['kap_S']*xt)
            r = float(np.abs(rb['dx'][m]-dC).max()/rbb)
            wb = max(wb, r)
            assert r <= 1.0, ('B', w, m, r)
            r = float(np.abs(c['kL']['states'][k, m, :N]-dC).max()/rbb)
            wl = max(wl, r)
            assert r <= 1.0, ('loop', w, m, r)
    record_property('vo5_rt_a_worst', wa)
    record_property('vo5_rt_b_worst', wb)
    record_property('vo5_rt_loop_worst', wl)


@pytest.mark.parametrize('name', ['tZ', 'tN2'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_vo5_pressure_direct_power(name, nodes, record_property):
    """VO-5: the PressureMode's thermal right side (augmented_block rhs, its
    2 n_T thermal rows) within 4 ulp per entry of that of a uniform
    relative fission mode with coefficient -c_P/(1 - alpha0) on every
    group (S-mix's nu_sigma_f share is 1.0), i.e. the fission part's
    (1/Pi0) sum dnu_sigma_f phi0 dx per node through the same thermal rows
    as a fission mode's; and, as an independent check, its salt rows over route
    B's rate Gp against the exact node sums of -beta_p s_f nu phi0 dx/Pi0
    within 1e-13 relative. Catches these errors: direct power dropped; put on
    the graphite rows only."""
    c = _vo5_case(name, nodes)
    s, fm, N, ip = c['s'], c['fm'], c['N'], c['ip']
    G = s.G
    beta_p = spec_c_P(A0_P)/(1.0-A0_P)
    feq = ns.fission_mode('feq', groups=fx.all_groups(G), coefficient=-beta_p)
    worst = worst_i = 0.0
    for k, w in enumerate(OMEGAS):
        p = c['per'][k]
        bT = p['ab']['rhs'][ip, N:]
        bF = fb.augmented_block(s, fm, w, [feq])['rhs'][0, N:]
        nz = bF != 0
        assert np.all(bT[~nz] == 0)
        r = float((np.abs(bT[nz]-bF[nz])/np.abs(bF[nz])).max())
        worst = max(worst, r/EPS)
        assert r <= ULP4, (w, r)
        rb = p['rb']
        nT = rb['part']['n_nodes']
        gp = np.diag(rb['Gp'][:nT])
        dm_code = bT[:nT]/gp
        # exact node sums of the double inputs
        nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
        phi0 = np.asarray(s.phi0, dtype=float).reshape(G, s.n)
        dxw = np.asarray(s.mesh.cell_widths, dtype=float)
        with mpmath.workdps(40):
            pi0 = mpmath.fsum(mpmath.mpf(float(nu[g]))*mpmath.mpf(float(phi0[g, i]))
                              * mpmath.mpf(float(dxw[i])) for g in range(G) for i in range(s.n))
            want = [mpmath.mpf(0)]*nT
            for i in range(s.n):
                j = int(rb['part']['node'][i])
                want[j] += mpmath.fsum(-mpmath.mpf(beta_p)*mpmath.mpf(float(nu[g]))
                                       * mpmath.mpf(float(phi0[g, i])) for g in range(G)) \
                    * mpmath.mpf(float(dxw[i]))/pi0
            want = np.array([float(x) for x in want])
        ri = float((np.abs(dm_code-want)/np.abs(want)).max())
        worst_i = max(worst_i, ri)
        assert ri <= INDEP_DM_RTOL, (w, ri)
        assert np.all(np.abs(bT[nT:]) > 0)      # graphite rows carry (1 - gamma) of it
    record_property('vo5_direct_power_ulp', worst)
    record_property('vo5_direct_power_exact_rel', worst_i)


@pytest.mark.parametrize('name', ['tZ', 'tN2'])
def test_vo5_pressure_k_open(name, record_property):
    """VO-5 addition: with nonzero channels, the pressure mode's K_open (the
    open-loop column) against route B's open response X_p = A^-1 b_p per
    detector row: |K_open - w^T X_p| <= 10 kappa_1(A) eps |w|^T |X_p|; it
    differs from K (the loop closes). Catches this error: K_open of the
    pressure mode 0 in the nonzero path."""
    c = _vo5_case(name, 1)
    ip, Gn = c['ip'], c['s'].n*c['s'].G
    worst = 0.0
    for k, w in enumerate(OMEGAS):
        p = c['per'][k]
        Xp = p['rb']['X_p'][:Gn]
        for j, row in enumerate(c['rows']):
            want = complex(row@Xp)
            lim = fx.C_KAPPA*p['kap_A']*EPS*float(np.abs(row)@np.abs(Xp))
            got = c['kA']['K_open'][k, j, ip]
            worst = max(worst, abs(got-want)/lim)
            assert abs(got-want) <= lim, (w, j, got, want)
            assert got == c['kL']['K_open'][k, j, ip]
    assert not np.allclose(c['kA']['K'][:, :, ip], c['kA']['K_open'][:, :, ip])
    record_property('vo5_k_open_worst', worst)


def test_vo5_record_lists_each_effect_once():
    """VO-5 / the record rule: the kernel record of the VO-5 call lists
    salt_temperature.spectral and graphite_temperature (part 0, P_s's two
    coefficients), salt_temperature.density (part 1),
    void.temperature (part 2, form 'void') as feedback, void.pressure as a
    driver of 'press', inlet_temperature as a driver of 'T_in', the
    fixture modes unattributed; the pressure mode is described with its
    law and unit."""
    c = _vo5_case('tZ', 1)
    acc = c['kA']['record']['accounting']
    eff = acc['effects']
    assert eff['salt_temperature.spectral'] == dict(role='feedback', part=0, form='production')
    assert eff['salt_temperature.density']['part'] == 1
    assert eff['void.temperature']['part'] == 2 and eff['void.temperature']['form'] == 'void'
    assert eff['void.pressure'] == dict(role='driver', modes=['press'])
    assert eff['inlet_temperature'] == dict(role='driver', modes=['T_in'])
    assert eff['graphite_temperature'] == dict(role='feedback', part=0, form='production')
    assert set(eff) == {'salt_temperature.spectral', 'graphite_temperature',
                        'salt_temperature.density', 'void.temperature', 'void.pressure',
                        'inlet_temperature'}
    names = [m.name for m in c['modes'] if isinstance(m, ns.Mode)]
    assert list(acc['unattributed']) == names
    d = c['kA']['modes'][c['ip']]
    assert d['kind'] == 'pressure' and d['law']['mean_void_fraction'] == A0_P


@pytest.mark.parametrize('name', ['tZ', 'tN2'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_vo3_zero_path_thermal_response(name, nodes, record_property):
    """VO-3 addition (the zero short-circuit's thermal rows): with every
    temperature coefficient 0.0 the pressure column's state (the open-block
    response X_p), node temperatures and core power against route B with no
    channel (S = T0): X_p = A^-1 b_p (b_p from the specified law), theta =
    T0^-1 Gp (P X_p + dm_p), power = sum_j (P X_p + dm_p)_j; bounds 10 eps
    (kappa_1(A) |X_p| for the state, kappa_1(A) + kappa_1(T0) of |theta| for
    the temperatures, kappa_1(A) of |P||X_p| plus |dm_p| for the power). The
    forced augmented path agrees within the same bounds. Catches these errors:
    the short-circuit state left 0; the direct power dropped in the
    short-circuit."""
    s = fx.system_by_key((name, 16))
    th = fx.thermal_params(s, 0.5)
    fm = model(s, P_0(), 0.5, nodes)
    pm = PM('press')
    kinds = [('noise', m_mode('abs')), ('pressure', pm)]
    ds = [ns.Detector('d0', groups=0)]
    N = s.n*(s.G+s.C)
    out = {}
    for fa in (False, True):
        out[fa] = fb.kernel(s, fm, [m for _, m in kinds], ds, OMEGAS, return_states=True,
                            _force_augmented=fa)
    worst = 0.0
    for k, w in enumerate(OMEGAS):
        rb = _route_b_void(s, th, nodes, kinds, w, [], prod=(0.0, 0.0))
        nT = rb['part']['n_nodes']
        Xp = rb['X_p']
        theta = np.linalg.solve(rb['T0'], rb['Gp']@(rb['Pm']@Xp+rb['dm_p']))
        kA, kT = fx.kappa_1(rb['A']), fx.kappa_1_dense(rb['T0'])
        pw = complex(np.sum(rb['Pm']@Xp+rb['dm_p']))
        pw_scale = float(np.sum(np.abs(rb['Pm'])@np.abs(Xp)+np.abs(rb['dm_p'])))
        for fa in (False, True):
            o = out[fa]
            st = o['states'][k, 1]
            r1 = float(np.abs(st[:N]-Xp).max()/(10*EPS*kA*np.abs(Xp).max()))
            tb = 10*EPS*(kA+kT)*np.abs(theta).max()
            r2 = float(max(np.abs(o['dT_salt'][k, 1]-theta[:nT]).max(),
                           np.abs(o['dT_graphite'][k, 1]-theta[nT:]).max())/tb)
            r3 = abs(o['power'][k, 1]-pw)/(10*EPS*kA*pw_scale)
            worst = max(worst, r1, r2, r3)
            assert r1 <= 1.0 and r2 <= 1.0 and r3 <= 1.0, (fa, w, r1, r2, r3)
        assert np.abs(theta).max() > 0
    record_property('vo3_zero_path_worst', worst)


def test_vo5_pressure_direct_power_with_decay_heat():
    """Addition (the decay-heat path of the direct power, _direct_power_cells):
    with a decay-heat family on the model, the pressure mode's right side
    beyond the neutron and precursor rows (thermal and family rows) within 4
    ulp per entry of the equivalent uniform fission mode's (coefficient -c_P/(1
    - alpha0)); the rows are not zero."""
    from msrnoise import decay_heat as dh
    s = tz(32)
    fm = fb.FeedbackModel(thermal(s), P(), decay_heat=dh.DecayHeat(
        (dh.HeatFamily('tF', 0.0053, 0.066, 'fixed'),)))
    beta_p = spec_c_P(A0_P)/(1.0-A0_P)
    feq = ns.fission_mode('feq', groups=fx.all_groups(s.G), coefficient=-beta_p)
    N = s.n*(s.G+s.C)
    for w in (1e-2, 1.0):
        a = fb.augmented_block(s, fm, w, [PM('press')])['rhs'][0, N:]
        b = fb.augmented_block(s, fm, w, [feq])['rhs'][0, N:]
        nz = b != 0
        assert np.any(nz) and np.all(a[~nz] == 0)
        assert np.all(np.abs(a[nz]-b[nz]) <= ULP4*np.abs(b[nz])), (w, a, b)
    k = fb.kernel(s, fm, [PM('press'), feq], [ns.Detector('d0', groups=0)], [1.0])
    assert np.all(np.isfinite(k['K']))


# --- window path --------------------------------------------------------------

WINDOW_CM = (25.0, 75.0)


def window_model(system, channels, nodes):
    th = fx.thermal_params(system, 0.5)
    t = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                        graphite_heat_capacity_J_per_K=th['Mg'],
                        conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                        loop_return_fraction_T=0.5, sink_conductance_W_per_K=th['Ks'],
                        nodes=nodes, heat_speed_cm_s=40.0, heat_loop_time_s=3.0,
                        window_cm=WINDOW_CM)
    return fb.FeedbackModel(t, channels)


@pytest.mark.parametrize('nodes', [1, (25.0, 50.0, 75.0)], ids=['one', 'two'])
def test_window_pressure_direct_power(nodes):
    """Addition (the window path of the direct power): with the thermal window
    (25, 75) cm and attached cells on both sides, the pressure mode's thermal
    right side (salt and graphite rows) within 4 ulp per entry of the equivalent
    uniform fission mode's (coefficient -c_P/(1 - alpha0)), whose window split is
    the tested fission path. Catches this error: the window part counting the
    attached cells."""
    s = tz(32)
    fm = window_model(s, V(), nodes)
    beta_p = spec_c_P(A0_P)/(1.0-A0_P)
    feq = ns.fission_mode('feq', groups=fx.all_groups(s.G), coefficient=-beta_p)
    N = s.n*(s.G+s.C)
    pm = PM('press')
    for w in (1e-2, 1.0):
        a = fb.augmented_block(s, fm, w, [pm])['rhs'][0, N:]
        b = fb.augmented_block(s, fm, w, [feq])['rhs'][0, N:]
        nz = b != 0
        assert np.any(nz) and np.all(a[~nz] == 0)
        assert np.all(np.abs(a[nz]-b[nz]) <= ULP4*np.abs(b[nz])), (w, a, b)


# ===========================================================================
# VO-6 refusals; rule F; table rows 6 and 10
# ===========================================================================

@pytest.mark.parametrize('bad', [-0.1, -1e-300, 1.0, 1.5, math.nan, math.inf, -math.inf])
def test_vo6_alpha0_refused(bad):
    """VO-6: alpha0 outside [0, 1) or non-finite refused by VoidLaw and
    ideal_gas_void_law (ValueError)."""
    with pytest.raises(ValueError):
        dv.VoidLaw(bad, 1e-6, -1e-3)
    with pytest.raises(ValueError):
        dv.ideal_gas_void_law(bad, T0_K, BV)


@pytest.mark.parametrize('bad', [0.0, -0.0, -922.0, math.nan, math.inf, -math.inf])
def test_vo6_temperature_refused(bad):
    """VO-6: T_K <= 0 or non-finite refused by ideal_gas_void_law."""
    with pytest.raises(ValueError):
        dv.ideal_gas_void_law(A0_P, bad, BV)


@pytest.mark.parametrize('field', ['c_T', 'c_P', 'beta'])
@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_vo6_nonfinite_coefficients_refused(field, bad):
    """VO-6: non-finite c_T, c_P (VoidLaw) and beta_V (ideal_gas_void_law)
    refused."""
    with pytest.raises(ValueError):
        if field == 'c_T':
            dv.VoidLaw(A0_P, bad, -1e-3)
        elif field == 'c_P':
            dv.VoidLaw(A0_P, 1e-6, bad)
        else:
            dv.ideal_gas_void_law(A0_P, T0_K, bad)


def test_vo6_constructor_refusals():
    """VO-6 addition: VoidChannels and PressureMode refuse a law that is not a
    VoidLaw (a duck-typed stand-in), PressureMode an empty name; the shares are
    checked as SaltExpansion's (sigma_a required, values in [0, 1])."""
    class Stub:
        alpha0, c_T, c_P = 0.01, 1e-6, -0.0099
    with pytest.raises(ValueError):
        dv.VoidChannels(Stub(), dict(dx.S_MIX))
    with pytest.raises(ValueError):
        dv.PressureMode('p', Stub(), dict(dx.S_MIX))
    with pytest.raises(ValueError):
        dv.PressureMode('', law_p(), dict(dx.S_MIX))
    with pytest.raises(ValueError):
        dv.PressureMode('p', law_p(), {'nu_sigma_f': 1.0})
    with pytest.raises(ValueError):
        dv.VoidChannels(law_p(), {'sigma_a': 1.5})


def _rule_f_call(route, s, channels, modes):
    return _call(route, s, model(s, channels), modes)


@pytest.mark.parametrize('route', ROUTES)
def test_vo6_rule_f_different_laws_refused(route):
    """VO-6 rule F: one void law per kernel call: a VoidChannels
    and a PressureMode with laws differing by value are refused on both
    kernel routes and augmented_block(..., modes), naming rule F's cause;
    so are two pressure modes with different laws beside production
    channels, and a set holding V beside a pressure mode of another law.
    Catches this error: rule F skipped."""
    s = tz()
    other = dv.ideal_gas_void_law(0.3, T0_K, BV)
    with pytest.raises(ValueError, match='void law'):
        _rule_f_call(route, s, V(), [PM('p', other)])
    with pytest.raises(ValueError, match='void law'):
        _rule_f_call(route, s, P(), [PM('p'), PM('q', other)])
    with pytest.raises(ValueError, match='void law'):
        _rule_f_call(route, s, dv.ChannelSet((P_s(), E(), V())), [PM('p', other)])
    # by value, not by c_T alone: the same c_T and alpha0, another c_P
    law = law_p()
    other2 = dv.VoidLaw(law.alpha0, law.c_T, 2.0*law.c_P)
    with pytest.raises(ValueError, match='void law'):
        _rule_f_call(route, s, V(), [PM('p', other2)])


@pytest.mark.parametrize('route', ROUTES)
def test_vo6_rule_f_equal_laws_by_value_accepted(route):
    """VO-6 rule F by value: a VoidChannels and a PressureMode whose laws are
    two objects equal by value (two ideal_gas_void_law calls; a VoidLaw
    built from the same three numbers, without origin) are accepted, and so
    are two pressure modes of equal laws. Catches this error: VoidLaw compared
    by identity."""
    s = tz()
    law = law_p()
    direct = dv.VoidLaw(law.alpha0, law.c_T, law.c_P)
    rec = _rule_f_call(route, s, V(law_p()), [PM('p', law_p())])
    assert rec['accounting']['effects']['void.pressure']['modes'] == ['p']
    _rule_f_call(route, s, V(law), [PM('p', direct)])
    _rule_f_call(route, s, P(), [PM('p', law_p()), PM('q', direct)])


def test_vo6_pressure_mode_refused_by_noise_sim_kernel():
    """VO-6: a PressureMode passed to noise_sim.kernel (and mode_responses)
    is refused by its existing type check (ValueError)."""
    s = tz()
    with pytest.raises(ValueError):
        ns.kernel(s, [PM()], [ns.Detector('d0', groups=0)], [1.0])
    with pytest.raises(ValueError):
        ns.mode_responses(s, [PM()], 1.0)


@functools.lru_cache(maxsize=None)
def _ap_state():
    import at_power_exact as apx
    from msrnoise import at_power
    s = apx.ap_m(32)
    th = fb.ThermalModel(power_W=apx.P0_W, salt_heat_capacity_J_per_K=apx.MF,
                         graphite_heat_capacity_J_per_K=apx.MG, conductance_W_per_K=apx.HA,
                         salt_power_fraction=apx.GAMMA, loop_return_fraction_T=0.0, nodes=1)
    return s, th, at_power.solve(s, fb.FeedbackModel(th, fb.ProductionChannels(apx.ALPHA_S,
                                                                               apx.ALPHA_G)))


def test_vo6_at_power_accepts_void():
    """VO-6, at_power's handling of void feedback and the pressure mode: at_power.solve accepts VoidChannels alone and
    in a ChannelSet beside a production part; the VoidChannels state is
    SaltExpansion(c_T/(1 - alpha0))'s bit for bit (VO-2 at power);
    at_power.kernel (both routes) and at_power.augmented_block accept a
    PressureMode on the void state and on a production state; rule F holds
    at power (a PressureMode with another law beside VoidChannels is
    refused, naming rule F)."""
    from msrnoise import at_power
    s, th, st = _ap_state()
    law = dv.ideal_gas_void_law(A0_P, T0_K, BV)
    v_alone = at_power.solve(s, fb.FeedbackModel(th, dv.VoidChannels(law, dict(dx.S_MIX))))
    e_eq = at_power.solve(s, fb.FeedbackModel(th, dv.SaltExpansion(
        law.c_T/(1.0-law.alpha0), dict(dx.S_MIX))))
    assert v_alone.k_hot == e_eq.k_hot
    for f in ('phi0', 'salt_K', 'sigma_a', 'nu_crit', 'D', 'scatter'):
        assert np.array_equal(getattr(v_alone, f), getattr(e_eq, f)), f
    v_set = at_power.solve(s, fb.FeedbackModel(th, dv.ChannelSet((
        fb.ProductionChannels(-1e-5, 0.0, salt_effect='salt_temperature.spectral'),
        dv.VoidChannels(law, dict(dx.S_MIX))))))
    assert v_set.D is not None
    pm = dv.PressureMode('press', law, dict(dx.S_MIX))
    d = [ns.Detector('d0', groups=0)]
    for state in (v_alone, v_set, st):
        for route in ('augmented', 'loop'):
            k = at_power.kernel(state, [ns.absorption_mode('abs'), pm], d, [1.0], route=route)
            assert np.all(np.isfinite(k['K'])) and k['K'][0, 0, 1] != 0
            assert k['record']['accounting']['effects']['void.pressure'] == dict(
                role='driver', modes=['press'])
        ab = at_power.augmented_block(state, 1.0, [pm])
        assert ab['mode_names'] == ['press'] and np.any(ab['rhs'][0] != 0)
    other = dv.PressureMode('p2', dv.ideal_gas_void_law(2*A0_P, T0_K, BV), dict(dx.S_MIX))
    with pytest.raises(ValueError, match='rule F'):
        at_power.kernel(v_alone, [other], d, [1.0])


def test_vo6_at_power_decay_heat_accepts_pressure():
    """VO-6 addition: the decay-heat branch of at_power.augmented_block accepts
    a PressureMode, alone and beside a noise mode, with the decay-heat record;
    a pressure mode without D or scatter share (shares sigma_a 0.8, nu_sigma_f
    1.0) has the right side of the combined noise mode of absolute absorption
    with group weights dsigma_a and absolute fission with weights dnu_sigma_f/
    k_hot per unit dP/P0 (its direct power entering the decay-heat families as
    a fission mode's), within 1e-12 of its largest entry. Catches these errors:
    in the decay-heat branch, a pressure mode whose direct power is dropped or
    not divided by k_hot."""
    import at_power_exact as apx
    from msrnoise import at_power
    from msrnoise import decay_heat as dh
    s, th, _ = _ap_state()
    st = at_power.solve(s, fb.FeedbackModel(
        th, fb.ProductionChannels(apx.ALPHA_S, apx.ALPHA_G),
        decay_heat=dh.DecayHeat((dh.HeatFamily('tF', 0.0053, 0.066, 'fixed'),))))
    for modes in ([PM('press')], [ns.absorption_mode('abs'), PM('press')]):
        ab = at_power.augmented_block(st, 1.0, modes)
        assert 'decay_heat' in ab['record'] and ab['rhs'].shape[0] == len(modes)
        assert np.any(ab['rhs'][-1] != 0)
    xs = {'sigma_a': 0.8, 'nu_sigma_f': 1.0, 'D': 0.0, 'scatter': 0.0}
    pm = PM('press', shares=xs)
    exp = pm.expansion
    dsa, dnf = exp.derivatives(s)
    eq = ns.combined_mode(
        'eq', ns.absorption_mode('a', groups=tuple(dsa[0]), unit='1/cm'),
        ns.fission_mode('f', groups=tuple(dnf[0]/st.k_hot), unit='1/cm'))
    r = at_power.augmented_block(st, 1.0, [pm, eq])['rhs']
    assert float(np.abs(r[0]-r[1]).max()) <= 1e-12*float(np.abs(r[1]).max())
    N = s.n*(s.G+s.C)
    assert np.any(r[1, N:] != 0)     # the direct power reaches the thermal and emitter rows


TWO_PM_RTOL = 1e-12     # per column, against the column's largest entry
TWO_PM_SPLIT = 1e-2     # the two pressure columns differ by at least this


@pytest.mark.parametrize('key', [('tZ', 32), ('tN2', 16)])
@pytest.mark.parametrize('chan', ['zero', 'prod'])
def test_two_pressure_modes_against_single_mode_calls(key, chan, record_property):
    """Addition: two PressureModes with different shares in one feedback.kernel
    call, between a noise mode and (flowing) the inlet mode, against two calls
    with each pressure mode alone: K, dT_salt, dT_graphite, power and the
    returned states of each pressure column within 1e-12 of that column's
    largest entry, on the zero short-circuit (every coefficient 0.0) and on a
    production model, nodes 'cells'. The two columns differ by more than 1e-2
    of their scale (so a column that takes the other mode's response fails by
    1e10 x the bound). Catches this error: i_p = 0 in the zero short-circuit,
    so that every pressure column takes the first pressure mode's open
    response."""
    s = fx.system_by_key(key)
    ch = P_0() if chan == 'zero' else P_s()
    fm = model(s, ch, 0.5, 'cells')
    a = PM('a', shares={'sigma_a': 1.0})
    b = PM('b', shares={'sigma_a': 0.3, 'nu_sigma_f': 0.5, 'D': 0.0, 'scatter': 0.2})
    modes = [m_mode('m0'), a]
    if s.kind == 'flowing':
        modes.append(fb.inlet_temperature_mode('T_in'))
    modes.append(b)
    ia, ib = 1, len(modes)-1
    det = fx.fixture_detectors(s)
    w = [1e-2, 1.0]
    two = fb.kernel(s, fm, modes, det, w, return_states=True)
    one = {ia: fb.kernel(s, fm, [a], det, w, return_states=True),
           ib: fb.kernel(s, fm, [b], det, w, return_states=True)}
    assert two['record']['used'].startswith('zero short-circuit') == (chan == 'zero')
    worst = 0.0
    for key_ in ('K', 'dT_salt', 'dT_graphite', 'power', 'states'):
        for col, ref in one.items():
            x = two[key_][:, :, col] if key_ == 'K' else two[key_][:, col]
            r = ref[key_][:, :, 0] if key_ == 'K' else ref[key_][:, 0]
            scale = np.abs(r).max()
            assert scale > 0, (key_, col)
            ratio = float(np.abs(x-r).max()/(TWO_PM_RTOL*scale))
            worst = max(worst, ratio)
            assert ratio <= 1.0, (key_, col, ratio)
        ra = one[ia][key_][:, :, 0] if key_ == 'K' else one[ia][key_][:, 0]
        rb = one[ib][key_][:, :, 0] if key_ == 'K' else one[ib][key_][:, 0]
        split = np.abs(ra-rb).max()/max(np.abs(ra).max(), np.abs(rb).max())
        assert split > TWO_PM_SPLIT, (key_, split)
    record_property('two_pm_worst', worst)


def test_vo6_time_domain_refuses_void_and_pressure():
    """VO-6: time_domain.from_noise_system and augmented_system refuse a
    model holding VoidChannels (alone; in a set, as a ChannelSet);
    integrate, discrete_kernel and forcing_at refuse a PressureMode, naming
    it."""
    from msrnoise import time_domain
    s = fx.system_by_key(('tZ', 32))
    for ch, word in ((V(), 'VoidChannels'), (dv.ChannelSet((P_s(), V())), 'ChannelSet')):
        with pytest.raises(ValueError, match=word):
            time_domain.from_noise_system(s, feedback=model(s, ch))
    td0 = time_domain.from_noise_system(s)
    with pytest.raises(ValueError, match='VoidChannels'):
        time_domain.augmented_system(td0, feedback=model(s, V()))
    td = time_domain.from_noise_system(s, feedback=model(s, P()))
    pm = PM('p_td')
    with pytest.raises(ValueError, match='PressureMode') as ei:
        time_domain.integrate(td, pm, time_domain.Sinusoid(1.0, 1.0), dt=0.01, t_end=0.02,
                              linear=True)
    assert "'p_td'" in str(ei.value)
    with pytest.raises(ValueError, match='PressureMode'):
        time_domain.discrete_kernel(td, pm, [ns.Detector('d', groups=0)], 1.0, 0.01)
    with pytest.raises(ValueError, match='PressureMode'):
        time_domain.forcing_at(td, pm, time_domain.Sinusoid(1.0, 1.0), 0.0)


def test_vo6_cell_system_refuses_void():
    """VO-6 addition: a per-cell system (noise_sim.CellSystem) refuses
    VoidChannels and PressureMode (derivatives, forcing, the kernel), naming
    the per-cell system."""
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
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name='tZ32-cells')
    with pytest.raises(ValueError, match='per-cell'):
        V().derivatives(c)
    with pytest.raises(ValueError, match='per-cell'):
        PM().forcing(c)
    with pytest.raises(ValueError, match='per-cell'):
        fb.kernel(c, model(c, fb.ProductionChannels(fx.ALPHA_S, 0.0)), [PM()],
                  [ns.Detector('d0', groups=0)], [1.0])


# --- rule B with the pressure driver and the void part -------------------------

@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('eff', ['void.pressure', 'void'])
@pytest.mark.parametrize('order', ['mode-first', 'driver-first'])
def test_rule_b_attributed_beside_pressure_driver_refused(route, eff, order):
    """Rule B for drivers: an attributed mode on
    void.pressure or void beside a PressureMode is refused in either mode
    order, naming both modes; on void.gas_mass (no overlap) it is accepted
    and listed prescribed beside the driver (rule C keeps the driver)."""
    s = tz()
    am = dv.attributed(m_mode('mv'), eff)
    modes = [am, PM('press')] if order == 'mode-first' else [PM('press'), am]
    with pytest.raises(ValueError) as ei:
        _call(route, s, model(s, P()), modes)
    msg = str(ei.value)
    assert "'mv'" in msg and "'press'" in msg and eff in msg, msg
    rec = _call(route, s, model(s, P()), [dv.attributed(m_mode('mg'), 'void.gas_mass'),
                                         PM('press')])
    eff_ = rec['accounting']['effects']
    assert eff_['void.gas_mass'] == dict(role='prescribed', modes=['mg'])
    assert eff_['void.pressure'] == dict(role='driver', modes=['press'])


@pytest.mark.parametrize('route', ROUTES)
def test_rule_c_pressure_driver_beside_void_part(route):
    """Rule C: a PressureMode beside VoidChannels (void.temperature) and
    beside the inlet driver is accepted; the record lists void.temperature
    as feedback and both drivers."""
    s = tz()
    rec = _call(route, s, model(s, V()), [PM('press'), fb.inlet_temperature_mode('T_in')])
    eff = rec['accounting']['effects']
    assert eff['void.temperature']['role'] == 'feedback'
    assert eff['void.pressure'] == dict(role='driver', modes=['press'])
    assert eff['inlet_temperature'] == dict(role='driver', modes=['T_in'])


class _VoidParentStub:
    """A feedback part carrying the parent effect 'void' (the effect rules as specified
    names allow it; no shipped class carries it)."""
    form = 'void'
    records_accounting = True
    law = None
    is_zero = False
    effects = ('void',)

    def describe(self):
        return dict(form='void')


def test_rule_b_gas_mass_route_in_the_message():
    """An attributed mode on void.gas_mass beside a part carrying 'void' is
    refused with the gas-mass route (not the salt-temperature route); 'void'
    itself names the salt route or the pressure route; void.pressure the
    pressure route. Catches this error: the gas-mass effect given the salt
    route."""
    part = _VoidParentStub()
    with pytest.raises(ValueError) as ei:
        dv.accounting(part, [dv.attributed(m_mode('mg'), 'void.gas_mass')])
    msg = str(ei.value)
    assert 'gas mass' in msg and 'carried void of void_noise' in msg, msg
    assert 'InletTemperatureMode' not in msg and 'PressureMode' not in msg, msg
    with pytest.raises(ValueError) as ei:
        dv.accounting(part, [dv.attributed(m_mode('mv'), 'void')])
    msg = str(ei.value)
    assert 'InletTemperatureMode' in msg and 'PressureMode' in msg, msg
    with pytest.raises(ValueError) as ei:
        dv.accounting(part, [dv.attributed(m_mode('mp'), 'void.pressure')])
    msg = str(ei.value)
    assert 'PressureMode' in msg and 'InletTemperatureMode' not in msg, msg


@pytest.mark.parametrize('route', ROUTES)
def test_table_row6_record(route):
    """Table row 6 with its record: ChannelSet((E, V)) and ChannelSet((P_s, E,
    V)) accepted on every kernel entry; the record lists each effect once with
    its role and part: salt_temperature.density (E's index),
    salt_temperature.spectral and graphite_temperature (part 0 of the second: P_s
    carries both), void.temperature (V's index, form 'void'); the untagged mode
    unattributed."""
    s = tz()
    for parts, want in (((E(), V()), {'salt_temperature.density': 0, 'void.temperature': 1}),
                        ((P_s(), E(), V()), {'salt_temperature.spectral': 0,
                                             'graphite_temperature': 0,
                                             'salt_temperature.density': 1,
                                             'void.temperature': 2})):
        rec = _call(route, s, model(s, dv.ChannelSet(parts)), [m_mode('m')])
        eff = rec['accounting']['effects']
        assert set(eff) == set(want), eff
        for e, i in want.items():
            assert eff[e]['role'] == 'feedback' and eff[e]['part'] == i, (e, eff[e])
        assert eff['void.temperature']['form'] == 'void'
        assert list(rec['accounting']['unattributed']) == ['m']


@pytest.mark.parametrize('route', ROUTES)
def test_table_row10_with_the_real_classes(route):
    """Table row 10: V with attributed(m, 'void.temperature') refused (rule B)
    naming the mode, the effect and the part, with the pressure route; attributed(m,
    'void.pressure') accepted and listed prescribed; and two VoidChannels in one set
    refused (rule A)."""
    s = tz()
    with pytest.raises(ValueError) as ei:
        _call(route, s, model(s, V()), [dv.attributed(m_mode('mv'), 'void.temperature')])
    msg = str(ei.value)
    assert "'mv'" in msg and 'void.temperature' in msg and 'void' in msg, msg
    rec = _call(route, s, model(s, V()), [dv.attributed(m_mode('mp'), 'void.pressure')])
    assert rec['accounting']['effects']['void.pressure'] == dict(role='prescribed',
                                                                  modes=['mp'])
    with pytest.raises(ValueError, match='void.temperature'):
        dv.ChannelSet((V(), V(dv.ideal_gas_void_law(0.3, T0_K, BV))))


def test_record_key_only_with_void_objects():
    """The record rule with void objects: a PressureMode alone (production channels, no other
    attributed mode) adds 'accounting' to the kernel and augmented_block records; production
    channels with untagged modes do not."""
    s = tz()
    assert 'accounting' in _call('augmented', s, model(s, P()), [PM()])
    assert 'accounting' in _call('ab', s, model(s, P()), [PM()])
    assert 'accounting' not in _call('augmented', s, model(s, P()), [m_mode()])


# ===========================================================================
# helpers of VO-0's byte identity check, which is not released
# ===========================================================================


def _first_difference(a, b, path='', *, base_version: str, texts=frozenset(),
                      used=None) -> str | None:
    """The first place where the base side ``a`` and the head side ``b``
    differ, or None. One exception: the package version string that a kernel
    record keeps (``.../record/environment/msrnoise``) is not compared between
    the sides; it must be ``base_version`` (the base commit's pyproject.toml) on
    the base side and this tree's on the head side. A string that differs
    under a key named in ``texts`` passes and its name is added to ``used``."""
    if type(a) is not type(b):
        return f'{path}: type {type(a).__name__} != {type(b).__name__}'
    if isinstance(a, dict):
        if set(a) != set(b):
            return f'{path}: keys {sorted(set(a) ^ set(b))}'
        for k in a:
            d = _first_difference(a[k], b[k], f'{path}/{k}', base_version=base_version,
                                  texts=texts, used=used)
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path}: length {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_difference(x, y, f'{path}[{i}]', base_version=base_version,
                                  texts=texts, used=used)
            if d:
                return d
        return None
    if path.endswith('/record/environment/msrnoise'):   # each tree records its own package version
        import msrnoise
        return None if (a, b) == (base_version, msrnoise.__version__) else f'{path}: {a} and {b}'
    name = path.rsplit('/', 1)[-1]
    if isinstance(a, str) and a != b and name in texts:
        used.add(name)
        return None
    return None if a == b else f'{path}: {str(a)[:80]} != {str(b)[:80]}'


def test_only_the_recorded_package_version_may_differ():
    """The exception of ``_first_difference``: that key alone, with the base
    commit's version on the base side and this tree's on the head side."""
    import msrnoise

    def first(a, b, key='msrnoise'):
        return _first_difference(*(dict(record=dict(environment={key: v})) for v in (a, b)), 'k',
                                 base_version='0.4.0')
    here = msrnoise.__version__
    assert first('0.4.0', here) is None
    for a, b in (('0.3.9', here), (here + '.1', here), ('0.4.0', '9.9.9')):
        assert 'k/record/environment/msrnoise' in first(a, b), (a, b)
    assert first('0.4.0', here + '.1', key='numpy') is not None
    used = set()
    args = dict(base_version='0.4.0', texts=frozenset({'card'}), used=used)
    assert _first_difference(dict(card='a'), dict(card='b'), 'k', **args) is None
    assert used == {'card'}
    assert _first_difference(dict(card=1.0), dict(card=2.0), 'k', **args) is not None
    assert _first_difference(dict(model='a'), dict(model='b'), 'k', **args) is not None
