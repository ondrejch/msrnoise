"""The plant return: feedback.PlantReturn, the frequency-dependent
thermal loop return H_T(omega) of E1's reference plant.

References are written from the specification in tests/feedback_exact.py, never from
msrnoise.feedback: the plant-return rows in tank form (each fluid row times its
residence) solved at 50 digits (plant_reference), the PL-2 closed form
(plant_closed_form), the DC rows in exact rational arithmetic
(plant_dc_exact: H_T(0) of tP is 121/133), FX-1's exact loop algebra and
route B of tests/test_feedback_routes.py with the loop return replaced by the test's own H_T.

* PL-0  plant=None: the kernels, states, backward errors, records, augmented
        blocks and the time_domain augmented system bitwise equal to the
        base tree (tests/fixtures/feedback_plant_return_base.json, keyed by the
        OpenBLAS core; skipped on a core without a record); describe() and
        the derived record gain no key.
* PL-1  tP at tau_L 8 s and 16.73 s, eleven frequencies: H_T within 1e-12
        (omega <= 10 rad/s) and 1e-10 (100, 1000 rad/s) of the 50-digit
        solve. Additions: every lump (normwise, 1e-11), and variants against
        the full 8 x 8 at omega > 0: hA21 = hA22 = 0 with the primary hA > 0,
        hAr1 = hAr2 = 0, hA_air = 0, one conductance of each pair zero, and
        an asymmetric plant (every pair unequal; kills swapped indices).
* PL-2  closed forms at 1e-13 (omega <= 10, DC included): every hA zero,
        the same with tau_m = 0, and (addition) hA11 = hA12 = 0 alone.
* PL-3  DC of tP: Im H_T(0), 0 <= H_T(0) < 1, the heat balance, H_T(0) =
        121/133 (0.9097744360902256) and (addition) every DC lump against
        the exact rational solve; H_T(0) = 1 without heat removal (radiator
        coolant hA zero; secondary hA zero; air hA zero).
* PL-4  closed-loop kernel on C2 and tZ (512 cells), nodes = 1, the AP-toy values
        production channels, tP, FX-1's frequencies, modes and detectors,
        against FX-1's loop algebra with H_T (2e-2 where R_c est <= 2e-3).
* PL-5  routes on tN1 and tZ at 16 cells with tP, both node choices, both
        channel forms: route A against route C at 10 kappa_1 eps, route B
        (assembled here with the test's H_T) and the module's route 'loop'
        under route B's bound.
* PL-6  B-1's 1e-10 on every route-A solve of PL-4.
* PL-7  a plant of zero hA and shrunk lumps against r_T = 1 without a plant,
        C2 at 64 cells, omega <= 1 rad/s: within 1e-7.
* PL-8  refusals (each plant-return rule, field validation, time_domain) and the
        plant fields and H_T(0) in describe() and in the kernel's record.
"""
from __future__ import annotations

import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from msrnoise import feedback as fb, noise_sim as ns, time_domain as td

import feedback_exact as fx

EPS = fx.EPS
C = fx.C_KAPPA
HERE = Path(__file__).resolve().parent
PL1_OMEGA = (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 1.0, 10.0, 100.0, 1000.0)
LOW_OMEGA = tuple(w for w in PL1_OMEGA if w <= 10.0)
POS_OMEGA = tuple(w for w in PL1_OMEGA if w > 0.0)
TAUS = (8.0, 16.73)


def pl1_bound(w: float) -> float:
    return 1e-12 if w <= 10.0 else 1e-10


def plant_kw(tau: float, Wc: float = fx.WC, **over) -> dict:
    kw = fx.plant_tP(tau, Wc)
    kw.update(over)
    return kw


def make_plant(tau: float, Wc: float = fx.WC, **over) -> fb.PlantReturn:
    return fb.PlantReturn(**plant_kw(tau, Wc, **over))


def system_wc(system) -> float:
    """The AP-toy core heat-capacity rate of a flowing fixture, M_f u/L."""
    th = fx.thermal_params(system)
    return th['Mf']*float(system.u)/float(system.mesh.length)


def make_feedback(system, channel, nodes=1, *, plant=None, r_T=0.0):
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'],
                         conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                         loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                         nodes=nodes, plant=plant)
    form, cs, cg = channel
    ch = (fb.ProductionChannels(cs, cg) if form == 'production' else
          fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))
    return fb.FeedbackModel(tm, ch)


def _key_id(k):
    return k if isinstance(k, str) else f'{k[0]}{k[1]}'


# ===========================================================================
# PL-0: plant=None is the base, bitwise
# ===========================================================================

def _pl0_module():
    spec = importlib.util.spec_from_file_location(
        'make_feedback_plant_return_base', HERE/'fixtures'/'make_feedback_plant_return_base.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pl0_no_plant_is_the_base_bitwise():
    """PL-0: every digest of the base record of this OpenBLAS core (kernels
    on routes A and B, states, backward errors, the records' inputs and
    derived parts, augmented blocks, C2's kernel and the time_domain
    augmented system) equals this tree's without a plant."""
    gen = _pl0_module()
    rec = json.loads((HERE/'fixtures'/'feedback_plant_return_base.json').read_text())
    assert rec['base_commit'] == 'before the plant return'
    assert set(rec['records']) >= {'SkylakeX', 'Haswell'}
    cores = gen.blas_cores()
    if len(cores) != 1 or next(iter(cores)) not in rec['records']:
        pytest.skip(f'no PL-0 base record for OpenBLAS cores {sorted(map(str, cores))}')
    base = rec['records'][next(iter(cores))]
    now = gen.digests()
    assert set(now) == set(base)
    diff = sorted(k for k in base if now[k] != base[k])
    assert not diff, diff


def test_pl0_no_plant_adds_no_key():
    """PL-0: without a plant describe() has no 'plant' key and keeps the
    thermal model text; the derived loop record has no 'plant' key."""
    s = fx.system_by_key(('tZ', 16))
    fm = make_feedback(s, fx.PROD_APTOY, 1, r_T=0.5)
    d = fm.thermal.describe()
    assert 'plant' not in d
    assert d['model'] == ('D3: salt and graphite node temperatures, upwind salt '
                          'transport between nodes, loop as a pure delay with a '
                          'temperature return fraction')
    assert fm.thermal.plant is None
    k = fb.kernel(s, fm, (ns.absorption_mode('a', unit='1/cm'),), [ns.Detector('g', groups=0)],
                  (1.0,))
    assert 'plant' not in k['record']['inputs']['thermal']
    assert 'plant' not in k['record']['derived']['loop']
    assert 'plant' not in json.dumps(k['record']['derived'])


# ===========================================================================
# PL-1: H_T against the 50-digit solve
# ===========================================================================

@pytest.mark.parametrize('tau', TAUS)
def test_pl1_tP_against_50_digits(tau, record_property):
    """PL-1: |H - H_ref| <= 1e-12 |H_ref| (omega <= 10 rad/s), 1e-10 at 100
    and 1000 rad/s. Addition: every lump normwise within 1e-11."""
    p = make_plant(tau)
    worst, worst_lump = {}, 0.0
    for w in PL1_OMEGA:
        ref = fx.plant_reference(fx.plant_tP(tau), w, fx.WC)
        got = p.response(w, fx.WC)
        H = p.transfer(w, fx.WC)
        assert H == got['H_T']
        rel = abs(H-ref['H_T'])/abs(ref['H_T'])
        worst[w] = rel
        assert rel <= pl1_bound(w), (tau, w, rel)
        lump = (max(abs(got[k]-ref[k]) for k in fx.PLANT_UNKNOWNS)
                / max(abs(ref[k]) for k in fx.PLANT_UNKNOWNS))
        worst_lump = max(worst_lump, lump)
        assert lump <= 1e-11, (tau, w, lump)
    record_property('pl1_rel', worst)
    record_property('pl1_lump_worst', worst_lump)


PL1_VARIANTS = {
    # secondary side decoupled, primary hA > 0
    'hs0': dict(hx_secondary_hA_W_per_K=(0.0, 0.0)),
    # radiator coolant decoupled from the metal
    'hr0': dict(rad_coolant_hA_W_per_K=(0.0, 0.0)),
    'hair0': dict(rad_air_hA_W_per_K=0.0),
    'h11_0': dict(hx_primary_hA_W_per_K=(0.0, 0.5*fx.WC)),
    'h12_0': dict(hx_primary_hA_W_per_K=(0.5*fx.WC, 0.0)),
    'h21_0': dict(hx_secondary_hA_W_per_K=(0.0, 0.4*fx.WC)),
    'h22_0': dict(hx_secondary_hA_W_per_K=(0.4*fx.WC, 0.0)),
    'hr1_0': dict(rad_coolant_hA_W_per_K=(0.0, 0.3*fx.WC)),
    'hr2_0': dict(rad_coolant_hA_W_per_K=(0.3*fx.WC, 0.0)),
}


def asym_kw(tau: float) -> dict:
    """An asymmetric plant (every pair unequal; set by hand), primary transit
    tau_L."""
    t, Wc = float(tau), fx.WC
    return plant_kw(tau, mixing_s=0.10*t, hot_leg_delay_s=0.20*t, cold_leg_delay_s=0.56*t,
                    hx_primary_residence_s=(0.05*t, 0.09*t),
                    hx_primary_hA_W_per_K=(0.3*Wc, 0.7*Wc),
                    hx_metal_capacity_J_per_K=0.8*Wc,
                    hx_secondary_hA_W_per_K=(0.25*Wc, 0.55*Wc),
                    hx_secondary_residence_s=(0.04*t, 0.08*t),
                    secondary_capacity_rate_W_per_K=0.7*Wc,
                    secondary_hot_delay_s=0.25*t, secondary_cold_delay_s=0.55*t,
                    rad_coolant_residence_s=(0.15*t, 0.25*t),
                    rad_coolant_hA_W_per_K=(0.2*Wc, 0.4*Wc),
                    rad_metal_capacity_J_per_K=0.45*Wc,
                    rad_air_hA_W_per_K=0.35*Wc, air_capacity_rate_W_per_K=0.15*Wc)


@pytest.mark.parametrize('variant', tuple(PL1_VARIANTS)+('asym',))
def test_pl1_variants_against_the_full_8x8(variant, record_property):
    """Addition: plants with a zero conductance, and an asymmetric plant, at
    every omega > 0 of PL-1 against the full 8 x 8 solved at 50 digits
    (nonsingular at omega > 0), under PL-1's bounds; every lump normwise within
    1e-11."""
    tau = 16.73
    kw = asym_kw(tau) if variant == 'asym' else plant_kw(tau, **PL1_VARIANTS[variant])
    p = fb.PlantReturn(**kw)
    worst = 0.0
    for w in POS_OMEGA:
        ref = fx.plant_reference(kw, w, fx.WC)
        got = p.response(w, fx.WC)
        rel = abs(got['H_T']-ref['H_T'])/abs(ref['H_T'])
        worst = max(worst, rel/pl1_bound(w))
        assert rel <= pl1_bound(w), (variant, w, rel)
        # a lump the module leaves out of its solve is returned as 0, which
        # is also its value in the full 8 x 8 (an undriven lump)
        lump = (max(abs(got[k]-ref[k]) for k in fx.PLANT_UNKNOWNS)
                / max(abs(ref[k]) for k in fx.PLANT_UNKNOWNS))
        assert lump <= 1e-11, (variant, w, lump)
    record_property('pl1_variant_worst_over_bound', worst)


def test_pl1_asym_dc_exact():
    """Addition: the asymmetric plant at DC against the exact rational solve
    (conductances and capacity rates in units of Wc)."""
    kw = asym_kw(16.73)
    ratios = dict(hx_primary_hA_W_per_K=(Fraction(3, 10), Fraction(7, 10)),
                  hx_secondary_hA_W_per_K=(Fraction(1, 4), Fraction(11, 20)),
                  rad_coolant_hA_W_per_K=(Fraction(1, 5), Fraction(2, 5)),
                  secondary_capacity_rate_W_per_K=Fraction(7, 10),
                  rad_air_hA_W_per_K=Fraction(7, 20), air_capacity_rate_W_per_K=Fraction(3, 20))
    ex = fx.plant_dc_exact(ratios)
    got = fb.PlantReturn(**kw).response(0.0, fx.WC)
    for k in fx.PLANT_UNKNOWNS:
        assert abs(got[k]-float(ex[k])) <= 1e-13*float(ex[k]), (k, got[k], ex[k])
    assert abs(got['H_T']-float(ex['F2'])) <= 1e-13*float(ex['F2'])


# ===========================================================================
# PL-2: closed forms
# ===========================================================================

ZERO_HA = dict(hx_primary_hA_W_per_K=(0.0, 0.0), hx_secondary_hA_W_per_K=(0.0, 0.0),
               rad_coolant_hA_W_per_K=(0.0, 0.0), rad_air_hA_W_per_K=0.0)


def pl2_kw(variant: str, tau: float) -> dict:
    if variant == 'all_hA_zero':
        return plant_kw(tau, **ZERO_HA)
    if variant == 'all_hA_zero_tau_m_0':      # the mixing pot's residence moved to d1
        return plant_kw(tau, **ZERO_HA, mixing_s=0.0, hot_leg_delay_s=0.345*tau)
    if variant == 'primary_decoupled':        # addition: hA11 = hA12 = 0 alone
        return plant_kw(tau, hx_primary_hA_W_per_K=(0.0, 0.0))
    raise KeyError(variant)


@pytest.mark.parametrize('tau', TAUS)
@pytest.mark.parametrize('variant', ('all_hA_zero', 'all_hA_zero_tau_m_0', 'primary_decoupled'))
def test_pl2_closed_forms(variant, tau, record_property):
    """PL-2: H_T = exp(-s (d1 + d2))/((1 + s tau_m)(1 + s t11)(1 + s t12))
    within 1e-13 relative at the PL-1 frequencies up to 10 rad/s (DC
    included: H_T(0) = 1); with tau_m = 0 the mixing factor is 1. A
    closed form computed in double from the formula agrees too."""
    kw = pl2_kw(variant, tau)
    p = fb.PlantReturn(**kw)
    worst = 0.0
    for w in LOW_OMEGA:
        ref = fx.plant_closed_form(kw, w)
        H = p.transfer(w, fx.WC)
        rel = abs(H-ref)/abs(ref)
        worst = max(worst, rel)
        assert rel <= 1e-13, (variant, tau, w, rel)
        if variant == 'all_hA_zero_tau_m_0':
            s = 1j*w
            t11, t12 = kw['hx_primary_residence_s']
            direct = np.exp(-s*(kw['hot_leg_delay_s']+kw['cold_leg_delay_s']))/((1+s*t11)*(1+s*t12))
            assert abs(H-direct) <= 1e-13*abs(direct)
    assert p.transfer(0.0, fx.WC) == pytest.approx(1.0, rel=1e-15, abs=0)
    record_property('pl2_worst', worst)


# ===========================================================================
# PL-3: DC
# ===========================================================================

TP_RATIOS = dict(hx_primary_hA_W_per_K=(Fraction(1, 2), Fraction(1, 2)),
                 hx_secondary_hA_W_per_K=(Fraction(2, 5), Fraction(2, 5)),
                 rad_coolant_hA_W_per_K=(Fraction(3, 10), Fraction(3, 10)),
                 secondary_capacity_rate_W_per_K=Fraction(3, 5),
                 rad_air_hA_W_per_K=Fraction(1, 5), air_capacity_rate_W_per_K=Fraction(3, 10))


def test_pl3_tP_dc_value_is_121_over_133():
    """The specified H_T(0) of tP, 0.9097744360902256, is the exact rational
    121/133 of the DC rows (its heat balance: Wc (1 - H) = 12/133 Wc =
    hA_air (1 - q) ThR with q = 1/4, ThR = 80/133)."""
    ex = fx.plant_dc_exact(TP_RATIOS)
    assert ex['F2'] == Fraction(*fx.TP_H0)
    assert float(ex['F2']) == 0.9097744360902256
    assert ex['ThR'] == Fraction(80, 133)
    assert 1-ex['F2'] == Fraction(1, 5)*(1-Fraction(1, 4))*ex['ThR']


@pytest.mark.parametrize('tau', TAUS)
def test_pl3_dc(tau, record_property):
    """PL-3: |Im H_T(0)| <= 1e-14, 0 <= H_T(0) < 1, Wc (1 - H_T(0)) =
    hA_air (1 - q) ThR(0) within 1e-12 relative (q from the specification, the
    factor 2 included), H_T(0) = 0.9097744360902256 within 1e-12 relative.
    Addition: every lump at DC within 1e-13 of the exact rational solve, and
    PlantReturn.q = 1/4."""
    kw = fx.plant_tP(tau)
    p = fb.PlantReturn(**kw)
    r = p.response(0.0, fx.WC)
    H0 = r['H_T']
    assert abs(H0.imag) <= 1e-14
    assert 0.0 <= H0.real < 1.0
    hair, wair = kw['rad_air_hA_W_per_K'], kw['air_capacity_rate_W_per_K']
    q = 1.0/(1.0+2.0*wair/hair)
    assert p.q == pytest.approx(0.25, rel=1e-15)
    lhs = fx.WC*(1.0-H0.real)
    rhs = hair*(1.0-q)*r['ThR'].real
    hb = abs(lhs-rhs)/abs(rhs)
    assert hb <= 1e-12, hb
    assert abs(H0.real-0.9097744360902256) <= 1e-12*0.9097744360902256
    ex = fx.plant_dc_exact(TP_RATIOS)
    for k in fx.PLANT_UNKNOWNS:
        assert abs(r[k]-float(ex[k])) <= 1e-13*float(ex[k]), (k, r[k], ex[k])
    record_property('pl3_heat_balance_rel', hb)
    record_property('pl3_H0_rel', abs(H0.real-121/133)/(121/133))


@pytest.mark.parametrize('variant', ('hr0', 'hs0', 'hair0'))
def test_pl3_no_heat_removal_returns_unity_at_dc(variant):
    """Addition: with both radiator coolant hA zero,
    or both secondary hA zero, or the air hA zero, nothing removes heat: the
    exact DC rows give H_T(0) = 1; the module within 1e-14, real."""
    kw = plant_kw(16.73, **PL1_VARIANTS[variant])
    ratios = dict(TP_RATIOS)
    ratios.update({'hr0': dict(rad_coolant_hA_W_per_K=(Fraction(0), Fraction(0))),
                   'hs0': dict(hx_secondary_hA_W_per_K=(Fraction(0), Fraction(0))),
                   'hair0': dict(rad_air_hA_W_per_K=Fraction(0))}[variant])
    assert fx.plant_dc_exact(ratios)['F2'] == 1
    H0 = fb.PlantReturn(**kw).transfer(0.0, fx.WC)
    assert abs(H0-1.0) <= 1e-14, H0


def test_pl3_hs0_dc_against_reduced_50_digits():
    """Addition: hA21 = hA22 = 0 at DC against the 50-digit solve of the
    closed primary-and-tube rows {F1, F2, Th} (the full 8 x 8 is also
    nonsingular here: the secondary loop, cooled by the radiator, settles
    at 0); every lump of the module, the dropped ones included, within
    1e-14."""
    kw = plant_kw(16.73, **PL1_VARIANTS['hs0'])
    red = fx.plant_reference(kw, 0.0, fx.WC, keep=('F1', 'F2', 'Th'))
    full = fx.plant_reference(kw, 0.0, fx.WC)
    got = fb.PlantReturn(**kw).response(0.0, fx.WC)
    for k in fx.PLANT_UNKNOWNS:
        assert abs(red[k]-full[k]) <= 1e-15*abs(full['F1'])
        assert abs(got[k]-full[k]) <= 1e-14, k


# ===========================================================================
# PL-4 and PL-6: the closed-loop kernel against FX-1's loop algebra
# ===========================================================================

FX_SYSTEMS = ('C2', ('tZ', 512))
FX_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0)
FX_MODES = ('abs', 'fis', 'inlet')


def fx_modes(system):
    return (ns.absorption_mode('abs', unit='1/cm'),
            ns.fission_mode('fis', groups=fx.all_groups(system.G)),
            fb.inlet_temperature_mode('inlet'))


_PL4 = {}


def pl4_run(sys_key):
    if sys_key not in _PL4:
        s = fx.system_by_key(sys_key)
        kw = fx.plant_tP(float(s.loop_time_s), fx.WC)
        fm = make_feedback(s, fx.PROD_APTOY, 1, plant=fb.PlantReturn(**kw))
        dets = [ns.Detector(f'g{g}', groups=g) for g in range(s.G)]
        kr = fb.kernel(s, fm, fx_modes(s), dets, FX_OMEGA, return_states=True)
        _PL4[sys_key] = (s, kw, fm, kr)
    return _PL4[sys_key]


@pytest.mark.parametrize('sys_key', FX_SYSTEMS, ids=_key_id)
def test_pl4_closed_loop_kernel_against_exact_loop_algebra(sys_key, record_property):
    """PL-4: FX-1's exact kernel with r_T exp(-s tau_L) replaced by the
    test's own H_T (50 digits): max_g |K_FV,g - K_ex,g|/|K_ex,g| <= 2e-2
    wherever R_c est <= 2e-3; other pairs reported as reference not
    resolved. Addition: the kernel differs from the pure-delay r_T = 1 and
    r_T = 0 kernels by more than 50x the bound on at least one judged pair
    (the plant is on)."""
    s, kw, fm, kr = pl4_run(sys_key)
    Wc = system_wc(s)
    worst, judged, unresolved, rows, sep = 0.0, 0, [], [], 0.0
    for k, w in enumerate(FX_OMEGA):
        H = fx.plant_reference(kw, w, Wc)['H_T']
        for m, mode in enumerate(FX_MODES):
            ex = fx.fx1_exact(sys_key, w, fx.PROD_APTOY, 0.0, mode, H=H)
            K = kr['K'][k, :, m]
            rel = np.abs(K-ex['K'])/np.abs(ex['K'])
            ok = ex['R_c']*ex['est'] <= 2e-3
            if not ok.all():
                unresolved.append((w, mode, ex['R_c'].tolist(), ex['est']))
            if ok.any():
                judged += int(ok.sum())
                worst = max(worst, float(rel[ok].max()))
                rows.append((w, mode, float(rel[ok].max())))
                assert rel[ok].max() <= 2e-2, (sys_key, w, mode, rel)
                for r_T in (0.0, 1.0):
                    alt = fx.fx1_exact(sys_key, w, fx.PROD_APTOY, r_T, mode)
                    sep = max(sep, float((np.abs(alt['K']-ex['K'])/np.abs(ex['K']))[ok].min()))
    record_property('pl4_worst', worst)
    record_property('pl4_judged', judged)
    record_property('pl4_unresolved', unresolved)
    record_property('pl4_rows', rows)
    record_property('pl4_separation_from_pure_delay', sep)
    assert judged >= 20
    assert sep >= 1.0


@pytest.mark.parametrize('sys_key', FX_SYSTEMS, ids=_key_id)
def test_pl6_backward_error_of_route_a(sys_key, record_property):
    """PL-6: the componentwise backward error of every route-A solve of
    PL-4 against the augmented block <= 1e-10; the kernel's record agrees.
    Addition: the block's loop entry is -Wc/(w_0 M_f) H_T (the first salt
    row, last salt column; nodes = 1: the one salt row) at every omega."""
    s, kw, fm, kr = pl4_run(sys_key)
    N = s.n*(s.G+s.C)
    Wc = system_wc(s)
    th = fx.thermal_params(s)
    worst = 0.0
    for k, w in enumerate(FX_OMEGA):
        ab = fb.augmented_block(s, fm, w, fx_modes(s))
        for m in range(len(FX_MODES)):
            be = fx.backward_error(ab['matrix'], kr['states'][k, m], ab['rhs'][m])
            worst = max(worst, be)
            assert be <= 1e-10, (sys_key, w, m, be)
        H = fx.plant_reference(kw, w, Wc)['H_T']
        a = ab['matrix'].tocsr()
        # the salt row's diagonal holds s + Wc/M_f + ...; the loop entry is
        # -Wc/M_f H in the same (one-node) entry: subtract the r_T = 0 block
        ab0 = fb.augmented_block(s, make_feedback(s, fx.PROD_APTOY, 1), w)
        d = (a-ab0['matrix'].tocsr()).toarray()
        loop = -Wc/th['Mf']*H
        assert np.count_nonzero(d) == 1
        # nodes = 1: the entry sits on the salt diagonal, so the difference of
        # the two blocks carries the roundoff of that diagonal sum
        tol = 1e-13*abs(loop)+4*EPS*(abs(a[N, N])+abs(ab0['matrix'].tocsr()[N, N]))
        assert abs(d[N, N]-loop) <= tol, (w, d[N, N], loop)
    assert kr['backward_error'].max() <= 1e-10
    record_property('pl6_max', worst)


# ===========================================================================
# PL-5: routes at 16 cells
# ===========================================================================

RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)
RT_CHANNELS = {'prod_D10': fx.PROD_APTOY, 'deriv_abs': fx.DERIV_ABS}


def rt_modes(system):
    """The modes of tests/test_feedback_routes.py on a 1-G flowing system: the fixture modes, absolute
    fission (0.5 /cm), advected relative fission and the inlet mode."""
    modes = list(fx.fixture_modes(system))
    modes.append(ns.fission_mode('fis_abs', groups=fx.all_groups(system.G), unit='1/cm',
                                 coefficient=0.5))
    modes.append(ns.fission_mode('fis_adv', ns.advected(), groups=fx.all_groups(system.G)))
    modes.append(fb.inlet_temperature_mode('T_inlet'))
    return tuple(modes)


_RT = {}


def rt_case(name, nodes, ckey):
    key = (name, nodes, ckey)
    if key in _RT:
        return _RT[key]
    import mpmath
    s = fx.system_by_key((name, 16))
    ch = RT_CHANNELS[ckey]
    kw = fx.plant_tP(float(s.loop_time_s), fx.WC)
    fm = make_feedback(s, ch, nodes, plant=fb.PlantReturn(**kw))
    th = fx.thermal_params(s)
    Wc = system_wc(s)
    modes = rt_modes(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = fb.kernel(s, fm, modes, dets, RT_OMEGA, return_states=True)
    kL = fb.kernel(s, fm, modes, dets, RT_OMEGA, route='loop', return_states=True)
    N = s.n*(s.G+s.C)
    Gn = s.n*s.G
    per = []
    for w in RT_OMEGA:
        ab = fb.augmented_block(s, fm, w, modes)
        zC, sols, be = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        H = fx.plant_reference(kw, w, Wc)['H_T']
        rb = fx.route_b(s, th, ch, nodes, modes, w, H=H)
        per.append(dict(zC=zC, KC=KC, be_C=be, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(fx.open_matrix(s, w)), kap_S=fx.kappa_1_dense(rb['S']),
                        rb=rb))
    _RT[key] = dict(s=s, N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes, dets=dets)
    return _RT[key]


def _route_b_bound(p, m):
    rb = p['rb']
    xt = float(rb['XT_theta'][m].max())
    return C*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)+p['kap_S']*xt)


RT_CONFIGS = [pytest.param(n, nd, ck, id=f'{n}-{nd}-{ck}')
              for n in ('tN1', 'tZ') for nd in (1, 'cells') for ck in RT_CHANNELS]


@pytest.mark.parametrize('name, nodes, ckey', RT_CONFIGS)
def test_pl5_routes_against_50_digits(name, nodes, ckey, record_property):
    """PL-5: route A against route C (state and kernel forms) at 10
    kappa_1(A_aug) eps; route B, assembled here with the test's H_T, and
    the module's route 'loop' against route C under the route-B bound of tests/test_feedback_routes.py;
    route C's 50-digit certificate."""
    c = rt_case(name, nodes, ckey)
    N, wa, wb, wl = c['N'], 0.0, 0.0, 0.0
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        assert p['be_C'] <= 1e-40
        bound = C*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            r = np.abs(c['kA']['states'][k, m, :N]-dC).max()/(bound*np.abs(dC).max())
            wa = max(wa, r)
            assert r <= 1.0, ('A', w, c['modes'][m].name, r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                err = abs(c['kA']['K'][k, j, m]-p['KC'][j, m])
                wa = max(wa, err/lim)
                assert err <= lim, ('A kernel', w, c['modes'][m].name, err/lim)
            rbb = _route_b_bound(p, m)
            rb = np.abs(p['rb']['dx'][m]-dC).max()/rbb
            wb = max(wb, rb)
            assert rb <= 1.0, ('B', w, c['modes'][m].name, rb)
            rl = np.abs(c['kL']['states'][k, m, :N]-dC).max()/rbb
            wl = max(wl, rl)
            assert rl <= 1.0, ('loop', w, c['modes'][m].name, rl)
    record_property('pl5_route_a_worst_over_bound', wa)
    record_property('pl5_route_b_worst_over_bound', wb)
    record_property('pl5_loop_worst_over_bound', wl)


# ===========================================================================
# PL-7: the limit of a pure delay
# ===========================================================================

PL7_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 1.0)


def pl7_system():
    """C2 at 64 cells: msr_1g_flowing, 100 cm, reflecting faces, loop 8 s,
    return fraction 1 (C2's own medium, loop and faces; asserted)."""
    s = fx.flowing_fixture('tN1', 64)
    c2 = fx.system_by_key('C2')
    assert (s.loop_time_s, s.return_fraction, tuple(s.faces)) == (
        c2.loop_time_s, c2.return_fraction, tuple(c2.faces))
    assert s.mesh.length == c2.mesh.length and s.u == c2.u
    for key in ('sigma_a', 'nu_sigma_f'):
        assert np.array_equal(s.group_values(key), c2.group_values(key))
    for key in ('D', 'v', 'u'):
        assert np.array_equal(np.asarray(s.medium[key]), np.asarray(c2.medium[key]))
    return s


def pl7_plant(tau: float) -> fb.PlantReturn:
    t = 1e-6*tau
    d1 = 0.4*tau
    return make_plant(tau, **ZERO_HA, mixing_s=0.0, hot_leg_delay_s=d1,
                      hx_primary_residence_s=(t, t), cold_leg_delay_s=tau-d1-2*t)


@pytest.mark.parametrize('ckey', tuple(RT_CHANNELS))
def test_pl7_shrunk_plant_is_the_pure_delay(ckey, record_property):
    """PL-7: every hA 0, t11 = t12 = 1e-6 tau_L, tau_m = 0, d1 + d2 the rest
    of tau_L, against loop_return_fraction_T = 1 with no plant, C2 at 64
    cells, omega <= 1 rad/s, FX-1's modes and detectors: kernels within
    1e-7 relative (per detector and mode, against |K| of the pure delay)."""
    s = pl7_system()
    tau = float(s.loop_time_s)
    plant = pl7_plant(tau)
    assert abs(plant.residence_sum_s-tau) <= 1e-12*tau
    ch = RT_CHANNELS[ckey]
    dets = [ns.Detector(f'g{g}', groups=g) for g in range(s.G)]
    kp = fb.kernel(s, make_feedback(s, ch, 1, plant=plant), fx_modes(s), dets, PL7_OMEGA)
    k1 = fb.kernel(s, make_feedback(s, ch, 1, r_T=1.0), fx_modes(s), dets, PL7_OMEGA)
    rel = np.abs(kp['K']-k1['K'])/np.abs(k1['K'])
    record_property('pl7_max_rel', float(rel.max()))
    assert rel.max() <= 1e-7, rel.max()
    # the comparison is not vacuous: r_T = 0 differs by far more
    k0 = fb.kernel(s, make_feedback(s, ch, 1, r_T=0.0), fx_modes(s), dets, PL7_OMEGA)
    assert (np.abs(k0['K']-k1['K'])/np.abs(k1['K'])).max() >= 1e-3


# ===========================================================================
# PL-8: refusals and records
# ===========================================================================

def _loop_system(loop: float, n: int = 16):
    med, pre = fx.material('msr_1g_flowing')
    from msrnoise.mesh import slab_1d
    return ns.flowing_system(slab_1d(fx.L_CM, n), med, pre, loop, 1.0,
                             verified_band_rad_s=(0.1, 1e3), name=f'loop{loop}-{n}')


def _run(system, plant, **kw):
    fm = make_feedback(system, fx.PROD_APTOY, 1, plant=plant, **kw)
    return fb.kernel(system, fm, (ns.absorption_mode('a', unit='1/cm'),),
                     [ns.Detector('g', groups=0)], (1.0,))


@pytest.mark.parametrize('r_T', (0.5, 1.0, 1e-300))
def test_pl8_plant_needs_return_fraction_zero(r_T):
    with pytest.raises(ValueError, match='loop_return_fraction_T must be exactly 0.0'):
        make_feedback(fx.system_by_key(('tZ', 16)), fx.PROD_APTOY, 1,
                      plant=make_plant(2.0), r_T=r_T)


def test_pl8_plant_must_be_a_plant_return():
    with pytest.raises(ValueError, match='plant must be a PlantReturn or None'):
        make_feedback(fx.system_by_key(('tZ', 16)), fx.PROD_APTOY, 1, plant=fx.plant_tP(2.0))


def test_pl8_plant_on_stagnant_and_open_inlet_refused():
    with pytest.raises(ValueError, match='stagnant system has no loop'):
        _run(fx.system_by_key(('tS', 16)), make_plant(8.0))
    with pytest.raises(ValueError, match='open inlet'):
        _run(fx.system_by_key(('tO', 16)), make_plant(8.0))


def test_pl8_residence_rule():
    """tau_m + d1 + t11 + t12 + d2 = loop_time_s within 1e-9 loop_time_s (a
    relative rule): at tau_L = 16.73 s an offset of 5e-9 s (0.30 of the
    tolerance 1.673e-8 s) is accepted, 5e-8 s (3.0 of it) either way is
    refused; tP of another loop time is refused; the sum without the lumps
    (tau_m + d1 + d2 = 0.86 tau_L) would refuse tP itself."""
    s = _loop_system(16.73)
    base = fx.plant_tP(16.73)
    _run(s, make_plant(16.73))
    _run(s, make_plant(16.73, cold_leg_delay_s=base['cold_leg_delay_s']+5e-9))
    _run(s, make_plant(16.73, cold_leg_delay_s=base['cold_leg_delay_s']-5e-9))
    for off in (5e-8, -5e-8):
        with pytest.raises(ValueError, match='residence sum'):
            _run(s, make_plant(16.73, cold_leg_delay_s=base['cold_leg_delay_s']+off))
    with pytest.raises(ValueError, match='differs from the system loop_time_s'):
        _run(fx.system_by_key(('tZ', 16)), make_plant(8.0))
    p = make_plant(16.73)
    assert p.residence_sum_s == pytest.approx(16.73, rel=1e-15)


SCALAR_FIELDS = ('mixing_s', 'hot_leg_delay_s', 'cold_leg_delay_s', 'hx_metal_capacity_J_per_K',
                 'secondary_capacity_rate_W_per_K', 'secondary_hot_delay_s',
                 'secondary_cold_delay_s', 'rad_metal_capacity_J_per_K', 'rad_air_hA_W_per_K',
                 'air_capacity_rate_W_per_K')
PAIR_FIELDS = ('hx_primary_residence_s', 'hx_primary_hA_W_per_K', 'hx_secondary_hA_W_per_K',
               'hx_secondary_residence_s', 'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K')
POSITIVE_FIELDS = ('hx_primary_residence_s', 'hx_metal_capacity_J_per_K',
                   'hx_secondary_residence_s', 'secondary_capacity_rate_W_per_K',
                   'rad_coolant_residence_s', 'rad_metal_capacity_J_per_K',
                   'air_capacity_rate_W_per_K')


def test_pl8_field_list_is_the_specified_one():
    assert set(SCALAR_FIELDS+PAIR_FIELDS) == set(fx.PLANT_FIELDS)
    assert len(fx.PLANT_FIELDS) == 16


def _bad(field, slot, value):
    kw = fx.plant_tP(8.0)
    if field in PAIR_FIELDS:
        pair = list(kw[field])
        pair[slot] = value
        kw[field] = tuple(pair)
    else:
        kw[field] = value
    return kw


@pytest.mark.parametrize('field', SCALAR_FIELDS+PAIR_FIELDS)
def test_pl8_field_validation(field):
    """Every field: negative and non-finite values raise naming the field;
    zero raises for a residence, metal capacity or capacity rate (each pair
    slot) and is accepted elsewhere."""
    for slot in ((0, 1) if field in PAIR_FIELDS else (0,)):
        for v in (-1.0, -1e-300, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match=field):
                fb.PlantReturn(**_bad(field, slot, v))
        if field in POSITIVE_FIELDS:
            with pytest.raises(ValueError, match=f'{field}.*must be > 0'):
                fb.PlantReturn(**_bad(field, slot, 0.0))
        else:
            fb.PlantReturn(**_bad(field, slot, 0.0))


@pytest.mark.parametrize('field', PAIR_FIELDS)
def test_pl8_pair_shape(field):
    kw = fx.plant_tP(8.0)
    for bad in ((1.0,), (1.0, 2.0, 3.0), 1.0, 'ab'):
        kw2 = dict(kw)
        kw2[field] = bad
        with pytest.raises(ValueError, match=field):
            fb.PlantReturn(**kw2)


def test_pl8_response_arguments_and_non_finite():
    p = make_plant(8.0)
    with pytest.raises(ValueError, match='omega_rad_s'):
        p.transfer(-1.0, fx.WC)
    for wc in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match='Wc_W_per_K'):
            p.transfer(1.0, wc)
    # conductances that overflow against a tiny Wc: a non-finite system
    big = make_plant(8.0, hx_primary_hA_W_per_K=(1e308, 1e308))
    with pytest.raises(ValueError, match='plant return'):
        big.transfer(1.0, 1e-308)
    # every hA zero: the full system is singular at DC, the module's is not
    assert abs(make_plant(8.0, **ZERO_HA).transfer(0.0, fx.WC)-1.0) <= 1e-15


def test_pl8_non_finite_lump_refused(monkeypatch):
    """V9: a non-finite lump is refused even when H_T itself
    is finite. The dense solve is replaced by the true solution with the tube
    lump Th set to NaN (F2, hence H_T, untouched): ValueError, not a record."""
    p = make_plant(8.0)
    real_solve = np.linalg.solve

    def solve_with_nan_tube(a, b):
        x = np.array(real_solve(a, b), dtype=complex)
        assert x.size == 8                   # tP: every lump is in the solve
        x[2] = complex(math.nan, 0.0)        # Th (PLANT_UNKNOWNS order)
        return x
    monkeypatch.setattr(np.linalg, 'solve', solve_with_nan_tube)
    for w in (0.0, 1.0):
        with pytest.raises(ValueError, match='not finite'):
            p.response(w, fx.WC)
    monkeypatch.setattr(np.linalg, 'solve', real_solve)
    ref = fx.plant_reference(fx.plant_tP(8.0), 1.0, fx.WC)
    assert abs(p.transfer(1.0, fx.WC)-ref['H_T']) <= 1e-12*abs(ref['H_T'])


def test_pl8_recorded_q_without_air_conductance():
    """V3: with hA_air = 0 the air removes no heat and q is
    0 (the limit of q = 1/(1 + 2 W_air/hA_air) as hA_air -> 0); the
    property, describe() and the kernel's derived record all read 0.0, and
    with hA_air > 0 the specified value (tP: 1/(1 + 2 x 0.3/0.2) = 1/4)."""
    s = fx.system_by_key(('tZ', 16))
    p0 = make_plant(2.0, rad_air_hA_W_per_K=0.0)
    q_own = 0.0
    assert p0.q == q_own
    assert p0.describe()['q'] == q_own
    fm = make_feedback(s, fx.PROD_APTOY, 1, plant=p0)
    assert fm.thermal.describe()['plant']['q'] == q_own
    k = fb.kernel(s, fm, (ns.absorption_mode('a', unit='1/cm'),), [ns.Detector('g', groups=0)],
                  (1.0,))
    assert k['record']['inputs']['thermal']['plant']['q'] == q_own
    assert k['record']['derived']['loop']['plant']['q'] == q_own
    kw = fx.plant_tP(2.0)
    q_tP = 1.0/(1.0+2.0*kw['air_capacity_rate_W_per_K']/kw['rad_air_hA_W_per_K'])
    assert make_plant(2.0).q == q_tP == 0.25


def test_pl8_time_domain_refuses_a_plant():
    """time_domain refuses a feedback model with a plant, through
    from_noise_system(feedback=) and through augmented_system(feedback=);
    without a plant it builds."""
    s = fx.system_by_key(('tZ', 16))
    fm = make_feedback(s, fx.PROD_APTOY, 1, plant=make_plant(2.0))
    with pytest.raises(ValueError, match='refuses a feedback model with a plant'):
        td.from_noise_system(s, feedback=fm)
    plain = td.from_noise_system(s)
    with pytest.raises(ValueError, match='refuses a feedback model with a plant'):
        td.augmented_system(plain, fm)
    td.augmented_system(plain, make_feedback(s, fx.PROD_APTOY, 1, r_T=0.5))


def test_pl8_describe_and_derived_record():
    """describe() carries every plant field (pairs as lists), q and the
    residence sum; the kernel's inputs carry the same; the derived loop
    record carries H_T(0) (= transfer(0, Wc)), the lumps at DC, Wc, the
    residence sum and loop_time_s."""
    s = fx.system_by_key(('tZ', 16))
    kw = fx.plant_tP(2.0)
    p = fb.PlantReturn(**kw)
    fm = make_feedback(s, fx.PROD_APTOY, 1, plant=p)
    d = fm.thermal.describe()
    assert d['loop_return_fraction_T'] == 0.0
    for k in fx.PLANT_FIELDS:
        v = kw[k]
        assert d['plant'][k] == (list(v) if isinstance(v, tuple) else v), k
    assert d['plant']['q'] == p.q == 0.25
    assert d['plant']['residence_sum_s'] == p.residence_sum_s
    assert 'plant' in d['model'] or 'H_T' in d['model']
    k = fb.kernel(s, fm, (ns.absorption_mode('a', unit='1/cm'),), [ns.Detector('g', groups=0)],
                  (1.0,))
    assert k['record']['inputs']['thermal']['plant'] == d['plant']
    rec = k['record']['derived']['loop']['plant']
    Wc = system_wc(s)
    h0 = p.transfer(0.0, Wc)
    assert rec['H_T_0'] == dict(real=h0.real, imag=h0.imag)
    assert abs(rec['H_T_0']['real']-121/133) <= 1e-12
    assert rec['Wc_W_per_K'] == Wc
    assert rec['loop_time_s'] == 2.0 and rec['residence_sum_s'] == p.residence_sum_s
    assert set(rec['lumps_at_0']) == set(fx.PLANT_UNKNOWNS)
    json.dumps(k['record'])                       # serializable


def test_pl8_plant_kernel_differs_from_pure_delay_and_from_no_return():
    """At the kernel level: with tP the kernel is neither the r_T = 0 kernel
    nor the r_T = 1 kernel (tZ, 16 cells, 1 rad/s)."""
    s = fx.system_by_key(('tZ', 16))
    kp = _run(s, make_plant(2.0))['K']
    for r_T in (0.0, 1.0):
        fm = make_feedback(s, fx.PROD_APTOY, 1, r_T=r_T)
        kr = fb.kernel(s, fm, (ns.absorption_mode('a', unit='1/cm'),),
                       [ns.Detector('g', groups=0)], (1.0,))['K']
        assert (np.abs(kp-kr)/np.abs(kr)).max() >= 1e-3


# ===========================================================================
# run_noise.loop_return / temperature_spectra with a plant
# ===========================================================================

def test_run_noise_loop_return_refuses_a_plant():
    """loop_return is the pure delay r_T exp(-i omega tau_L); with a plant the
    return is feedback.kernel's PlantReturn, so run_noise refuses (message names
    the plant and feedback.kernel)."""
    from msrnoise.workflows import run_noise as rn
    s = _loop_system(8.0)
    fm = make_feedback(s, fx.PROD_APTOY, 1, plant=make_plant(8.0))
    assert fm.thermal.plant is not None
    with pytest.raises(ValueError, match=r'(?s)no plant return.*plant.*feedback\.kernel'):
        rn.loop_return(s, fm, np.array([0.1, 1.0]))


def test_run_noise_temperature_spectra_refuses_a_plant():
    from msrnoise.workflows import run_noise as rn
    s = _loop_system(8.0)
    fm = make_feedback(s, fx.PROD_APTOY, 1, plant=make_plant(8.0))
    modes = (ns.absorption_mode('a', unit='1/cm'),)
    kr = {'omega_rad_s': np.array([0.1, 1.0]), 'dT_outlet': np.ones((2, 1), dtype=complex)}
    with pytest.raises(ValueError, match=r'(?s)no plant return.*feedback\.kernel'):
        rn.temperature_spectra(s, fm, modes, kr, np.ones((2, 1, 1), dtype=complex))


def test_run_noise_loop_return_without_plant_is_unchanged():
    from msrnoise.workflows import run_noise as rn
    w = np.array([0.0, 0.1, 1.0, 7.3])
    for loop, r_T in ((8.0, 0.5), (16.73, 1.0)):
        s = _loop_system(loop)
        fm = make_feedback(s, fx.PROD_APTOY, 1, r_T=r_T)
        got = rn.loop_return(s, fm, w)
        assert np.array_equal(got, r_T*np.exp(-1j*w*loop))
        assert got.dtype == complex and got.shape == w.shape
    so = fx.system_by_key(('tO', 16))
    assert so.loop_time_s is None
    z = rn.loop_return(so, make_feedback(so, fx.PROD_APTOY, 1, r_T=0.5), w)
    assert z.shape == w.shape and z.dtype == complex and not z.any()
