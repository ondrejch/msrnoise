"""Decay heat in msrnoise.feedback and in the at-power state (card
TASK-20261111-01 P4, D5; DH-0..DH-7 but DH-2(b)).

References are the test's own, written from the card (D3, D5, the P4
criteria), never from msrnoise.decay_heat:

* tests/feedback_exact.py: the exact salt-carried field of a linear
  production (heat_salt_field, mpmath), its DC fractions under a uniform
  production (heat_steady_uniform), the fixed family's deposited share
  1 - f s/(lambda + s) (heat_fixed_factor), and route B and FX-1's loop
  algebra with that share on the node power input (power_factor=);
* the thermal energy balance of D3 summed over the nodes,
  s sum_j w_j (M_f T_j + M_g Gamma_j) + Wc (T_out - T_in) = P0 dP_dep/P0
  (the graphite exchange cancels), which ties deposited_power to the
  temperatures the closed loop returns;
* 50-digit solves of the module's own matrices (feedback_exact.mp_solve),
  judged by 10 kappa_1 eps (RT-1, AK-5; NRH 41);
* central differences of the nonlinear steady solve (AK-3a).

Toy families of the card: tF one fixed family (0.066, 0.0053 /s); tS3 salt
(0.03, 1 /s), (0.02, 0.1 /s), (0.015, 0.01 /s), the system's return
fraction. Fixture AP-M from tests/at_power_exact.py.

Additions of the test author (each named in its docstring): the linear-
production and open-inlet closed forms (DH-2a); the steady fractions of a
uniform production against their closed form and the open-inlet balance
(DH-3); the fixed-only identity deposited = a(s) power; the node split
with a fixed family's salt fraction gamma_k != gamma; the D3 thermal field of the state rebuilt from its deposition; the DC deposited
power against central differences; the committed family files; the
time_domain refusal at call time; record-binding re-judgments of the P4
records under 00runs/ (skipped when absent).

Default leg: everything. MSRNOISE_DH_FULL=1 adds FX-1 with the factor on
r_T = 1 as well, the routes on r_T = 0 for feedback.kernel, and DH-4 at
lambda = 1e5 beside 1e4 (reported).

DH-2(b) and the family-row checks live in tests/test_decay_heat_private.py, which is not released.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import mpmath
import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from scipy.sparse.linalg import splu

import at_power_exact as ex
import feedback_exact as fx
from path_probe import readable_dir, readable_file
from msrnoise import (at_power, decay_heat as dh, feedback as fb, noise_sim as ns,
                      time_domain as td)

FULL = os.environ.get('MSRNOISE_DH_FULL') == '1'
EPS = fx.EPS
C = fx.C_KAPPA
RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)          # tests/test_feedback_routes.py:57
BE_MAX = 1e-10                             # AK-5, tests/test_feedback.py:670
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'00runs'


# --- families ----------------------------------------------------------------------

def fam(name, lam, f, carrier, **kw):
    return dh.HeatFamily(name, lam, f, carrier, **kw)


def tF(**kw):
    return (fam('tF', 0.0053, 0.066, 'fixed', **kw),)


def tS3(**kw):
    return (fam('s1', 1.0, 0.03, 'salt', **kw), fam('s2', 0.1, 0.02, 'salt', **kw),
            fam('s3', 0.01, 0.015, 'salt', **kw))


def DH(*fams):
    return dh.DecayHeat(tuple(fams))


SETS = {'tF': lambda: DH(*tF()), 'tS3': lambda: DH(*tS3()),
        'tS3+tF': lambda: DH(*tS3(), *tF())}


def zero_set():
    """Every power_fraction exactly 0.0, salt and fixed families."""
    return DH(fam('z1', 1.0, 0.0, 'salt'), fam('z2', 0.01, 0.0, 'salt', return_fraction=0.5),
              fam('z3', 0.0053, 0.0, 'fixed'))


# --- systems and models ------------------------------------------------------------

def system_of(key):
    """('AP-M', n), ('AP-M-open', n), ('AP-M-r', n, r) (precursor and default
    family return fraction r), ('tN1', n), ('tZ', n), ('C2',)."""
    if key[0] == 'AP-M':
        return ex.ap_m(key[1])
    if key[0] == 'AP-M-open':
        return ex.ap_m(key[1], loop=False)
    if key[0] == 'AP-M-r':
        return ex.ap_m(key[1], return_fraction=key[2])
    if key[0] == 'C2':
        return fx.case('C2')[0]
    return fx.flowing_fixture(*key)


def salt_capacity(system) -> float:
    """M_f = Wc L/u (AP-M: Wc x 8.46 s)."""
    return fx.WC*float(system.mesh.length)/float(system.u)


def thermal(system, *, P0=ex.P0_W, nodes=1, r_T=0.0, hA=ex.HA, gamma=ex.GAMMA):
    return fb.ThermalModel(power_W=float(P0), salt_heat_capacity_J_per_K=salt_capacity(system),
                           graphite_heat_capacity_J_per_K=ex.MG, conductance_W_per_K=hA,
                           salt_power_fraction=gamma, loop_return_fraction_T=float(r_T),
                           nodes=nodes)


def channels(system, chan):
    """'M' AP-M's production channels; 'D' AP-D's density channels; or a
    feedback_exact channel tuple."""
    if chan == 'M':
        return fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G)
    if chan == 'D':
        return fb.density_channels(ex.BETA_V, {'sigma_a': ex.SHARE_SA,
                                               'nu_sigma_f': ex.SHARE_NF}, system)
    form, cs, cg = chan
    if form == 'production':
        return fb.ProductionChannels(cs, cg)
    return fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg)


def model(system, chan='M', decay=None, **th):
    return fb.FeedbackModel(thermal(system, **th), channels(system, chan), decay_heat=decay)


def rt_thermal(system, r_T, nodes, decay=None, chan=fx.PROD_D10):
    """RT-1's thermal values (feedback_exact.thermal_params: P0 8 MW, Wc 3.6e5)."""
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                         salt_power_fraction=th['gamma'], loop_return_fraction_T=r_T,
                         sink_conductance_W_per_K=th['Ks'], nodes=nodes)
    return fb.FeedbackModel(tm, channels(system, chan), decay_heat=decay), th


def kernel_modes(system):
    """Uniform relative absorption, uniform relative fission, window
    absorption (1/cm), advected relative fission (a complex direct power
    term), absolute fission 0.5 /cm, uniform source, inlet temperature."""
    G = system.G
    return (ns.absorption_mode('abs_rel'),
            ns.fission_mode('fis_rel', groups=fx.all_groups(G)),
            ns.absorption_mode('abs_win', ns.window(40.0, 60.0), unit='1/cm'),
            ns.fission_mode('fis_adv', ns.advected(), groups=fx.all_groups(G)),
            ns.fission_mode('fis_abs', groups=fx.all_groups(G), unit='1/cm', coefficient=0.5),
            ns.source_mode('src'),
            fb.inlet_temperature_mode('T_inlet'))


DETS = (ns.Detector('uni'), ns.Detector('win', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                                        normalization='own'))


@functools.lru_cache(maxsize=None)
def state(key, chan='M', set_name='tS3+tF', nodes=1, r_T=0.0, offset=0.0):
    s = system_of(key)
    decay = None if set_name is None else SETS[set_name]()
    return at_power.solve(s, model(s, chan, decay, nodes=nodes, r_T=r_T),
                          inlet_offset_K=offset)


def same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def arrays_of(d: dict, prefix='') -> dict:
    """Every ndarray (and float/complex scalar) of a result dict, nested
    dicts flattened (records excluded)."""
    out = {}
    for k, v in d.items():
        if k == 'record':
            continue
        if isinstance(v, np.ndarray):
            out[prefix+k] = v
        elif isinstance(v, dict):
            out.update(arrays_of(v, prefix+k+'.'))
    return out


def state_arrays(stt) -> dict:
    out = {}
    for f in dataclasses.fields(stt):
        v = getattr(stt, f.name)
        if isinstance(v, np.ndarray):
            out[f.name] = v
        elif isinstance(v, float):
            out[f.name] = np.array(v)
        elif isinstance(v, tuple) and f.name == 'history':
            out[f.name] = np.array(v, dtype=float)
    out.update({f'partition.{k}': v for k, v in stt.partition.items()
                if isinstance(v, np.ndarray)})
    return out


def rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a-b).max()/np.abs(b).max())


# =====================================================================================
# DH-0: unchanged without decay heat, bit for bit
# =====================================================================================

DH0_OMEGA = (1e-2, 1e-1, 1.0, 1e1, 1e2)    # AK-1's grid


@pytest.mark.parametrize('key', [('C2',), ('AP-M', 64)], ids=['C2', 'APM64'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_dh0_feedback_kernel_bitwise(key, nodes):
    """DH-0 (feedback.kernel): decay_heat=None and an all-zero DecayHeat
    (salt and fixed families) give every array of the no-decay-heat model
    bit for bit (both routes, return_states); no deposited_power key; the
    record says used=False."""
    s = system_of(key)
    modes = kernel_modes(s)
    ref = {}
    for decay in (None, 'zero'):
        m = model(s, 'M', None if decay is None else zero_set(), nodes=nodes, r_T=0.5)
        for route in ('augmented', 'loop'):
            out = fb.kernel(s, m, modes, DETS, DH0_OMEGA, route=route, return_states=True)
            assert 'deposited_power' not in out
            ref.setdefault(route, []).append(out)
            if decay == 'zero':
                assert out['record']['decay_heat']['used'] is False
            else:
                assert 'decay_heat' not in out['record']
    base_model = fb.FeedbackModel(thermal(s, nodes=nodes, r_T=0.5), channels(s, 'M'))
    for route, (a, b) in ref.items():
        c = fb.kernel(s, base_model, modes, DETS, DH0_OMEGA, route=route, return_states=True)
        aa, bb, cc = arrays_of(a), arrays_of(b), arrays_of(c)
        assert set(aa) == set(bb) == set(cc)
        for k in cc:
            assert same_bits(aa[k], cc[k]) and same_bits(bb[k], cc[k]), (route, k)


@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_dh0_at_power_bitwise(nodes):
    """DH-0 (at_power): the state (every array and float) and
    at_power.kernel (both routes, return_states) with decay_heat=None and
    with an all-zero DecayHeat equal the no-decay-heat model bit for bit;
    decay_heat_steady is None; augmented_block's matrix and rhs too."""
    s = system_of(('AP-M', 64))
    modes = kernel_modes(s)
    base = at_power.solve(s, fb.FeedbackModel(thermal(s, nodes=nodes, r_T=0.5),
                                              channels(s, 'M')))
    for decay in (None, zero_set()):
        st = at_power.solve(s, model(s, 'M', decay, nodes=nodes, r_T=0.5))
        assert st.decay_heat_steady is None
        a, b = state_arrays(st), state_arrays(base)
        assert set(a) == set(b)
        for k in b:
            assert same_bits(a[k], b[k]), k
        for route in ('augmented', 'loop'):
            ka = at_power.kernel(st, modes, DETS, DH0_OMEGA, route=route, return_states=True)
            kb = at_power.kernel(base, modes, DETS, DH0_OMEGA, route=route, return_states=True)
            assert 'deposited_power' not in ka
            aa, bb = arrays_of(ka), arrays_of(kb)
            assert set(aa) == set(bb)
            for k in bb:
                assert same_bits(aa[k], bb[k]), (route, k)
        ba = at_power.augmented_block(st, 0.1, modes)
        bb_ = at_power.augmented_block(base, 0.1, modes)
        assert (ba['matrix'] != bb_['matrix']).nnz == 0 and same_bits(ba['rhs'], bb_['rhs'])


# =====================================================================================
# DH-2: the salt family field
# =====================================================================================

DH2_LAMBDA = (1e-4, 1e-2, 1.0, 1e2)
DH2_OMEGA = (0.0, 1e-3, 0.1, 10.0)


def _dh2_cases():
    out = []
    for r in (1.0, 0.5):
        for lam in DH2_LAMBDA:
            for w in DH2_OMEGA:
                out.append((lam, w, r))
    return out


@pytest.mark.parametrize('prod', ['uniform', 'linear'])
def test_dh2a_salt_field_closed_form(prod, record_property):
    """DH-2(a): family_field of a uniform production f/L on AP-M (64 cells),
    lambda in {1e-4, 1e-2, 1, 1e2} /s, omega in {0, 1e-3, 0.1, 10} rad/s,
    return fractions 1 (the system's, None) and 0.5 (set on the family),
    against the closed form h = (f/a)(1 - E) + h_in E, h_in = r exp(-a
    tau_L) h(L): cell averages within 1e-12 of the largest, outlet h(L) and
    inlet h(0) likewise. Addition: a linear production (alpha + beta x),
    for which 'plug_linear' is exact as well (central slopes are exact on
    cell averages of a linear function), same bound."""
    s = system_of(('AP-M', 64))
    L, u = float(s.mesh.length), float(s.u)
    x = np.asarray(s.mesh.cell_centers, dtype=float)
    edges = np.concatenate([[0.0], np.cumsum(s.mesh.cell_widths)])
    f = 0.05
    alpha, beta = (f/L, 0.0) if prod == 'uniform' else (0.3*f/L, 1.4*f/L**2)
    worst = 0.0
    for lam, w, r in _dh2_cases():
        family = fam('h', lam, f, 'salt', return_fraction=(None if r == 1.0 else r))
        got = dh.family_field(s, family, alpha+beta*x, w)
        ref = fx.heat_salt_field(edges, u, lam, w, alpha, beta, loop_s=s.loop_time_s, r=r)
        scale = float(np.abs(ref['cell_average']).max())
        e = max(float(np.abs(got['cell_average']-ref['cell_average']).max()),
                abs(complex(got['outlet'])-ref['hL']), abs(complex(got['inlet'])-ref['h0']))/scale
        worst = max(worst, e)
        assert e <= 1e-12, (lam, w, r, e)
        assert got['carrier'] == 'salt' and got['return_fraction'] == r
    record_property('dh2a_worst', worst)


def test_dh2a_open_inlet_closed_form():
    """Addition (DH-2a on the open inlet): h(0) = 0 exactly, the cell
    averages against the closed form with H = 0, within 1e-12."""
    s = system_of(('AP-M-open', 64))
    L, u = float(s.mesh.length), float(s.u)
    edges = np.concatenate([[0.0], np.cumsum(s.mesh.cell_widths)])
    for lam in DH2_LAMBDA:
        for w in DH2_OMEGA:
            got = dh.family_field(s, fam('h', lam, 0.05, 'salt'), np.full(s.n, 0.05/L), w)
            ref = fx.heat_salt_field(edges, u, lam, w, 0.05/L, 0.0, loop_s=None, r=1.0)
            assert complex(got['inlet']) == 0
            assert rel(got['cell_average'], ref['cell_average']) <= 1e-12, (lam, w)


def test_dh2a_fixed_family_field():
    """Addition: a fixed family's field is production/(lambda + i omega)
    exactly, with no outlet or inlet."""
    s = system_of(('AP-M', 16))
    P = np.linspace(0.1, 1.0, s.n)
    for w in DH2_OMEGA:
        got = dh.family_field(s, tF()[0], P, w)
        assert got['outlet'] is None and got['inlet'] is None
        assert np.array_equal(got['cell_average'], P/(0.0053+1j*w))


# =====================================================================================
# DH-3: energy conservation at DC
# =====================================================================================

def _cell_fraction(s):
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    p = (nu[:, None]*s.phi0*dx[None, :]).sum(axis=0)
    return p/p.sum()


@pytest.mark.parametrize('set_name', ['tS3', 'tF', 'tS3+tF'])
@pytest.mark.parametrize('r', [1.0, 0.5])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_dh3_energy_balance(set_name, r, nodes, record_property):
    """DH-3: the system's own fission-power distribution (AP-M 64 cells,
    precursor and family return fraction r): c + l + d = 1 within 1e-12
    (|balance| and the recomputed sum); with r = 1, d = 0 exactly; a fixed
    family's core share is exactly f (deposited where it is born); the
    kernel's record carries the same steady deposition."""
    s = system_of(('AP-M', 64) if r == 1.0 else ('AP-M-r', 64, r))
    part = fx.partition(s.mesh, nodes)
    decay = SETS[set_name]()
    out = dh.steady(s, decay, _cell_fraction(s), part['node'], part['n_nodes'], ex.GAMMA)
    total = out['core']+out['loop']+out['discharged']
    assert abs(total-1.0) <= 1e-12 and abs(out['balance']) <= 1e-12
    assert abs(float(np.sum(out['q']))-out['core']) <= 1e-14
    if r == 1.0:
        assert out['discharged'] == 0.0
    for row in out['families']:
        if row['carrier'] == 'fixed':
            assert row['core'] == pytest.approx(row['power_fraction'], rel=1e-14, abs=0)
            assert row['loop'] == 0.0 and row['discharged'] == 0.0
        else:
            assert abs(row['core']+row['loop']+row['discharged']-row['power_fraction']) <= 1e-14
    kr = fb.kernel(s, model(s, 'M', decay, nodes=nodes), [ns.absorption_mode('a')],
                   [ns.Detector('u')], [1.0])
    ks = kr['record']['decay_heat']['steady']
    assert abs(ks['core']-out['core']) <= 1e-15 and abs(ks['balance']) <= 1e-12
    record_property('dh3', dict(core=out['core'], loop=out['loop'],
                                discharged=out['discharged'], balance=out['balance']))


def test_dh3_slow_limit_core_share(record_property):
    """DH-3 slow limit: one salt family with lambda = 1e-8 /s and r = 1 on
    AP-M (64 cells, its own production): the core share within 1e-6 of
    8.46/25.19 (core transit over circuit time)."""
    s = system_of(('AP-M', 64))
    out = dh.steady(s, DH(fam('slow', 1e-8, 0.05, 'salt')), _cell_fraction(s),
                    np.zeros(s.n, dtype=int), 1, ex.GAMMA)
    share = out['families'][0]['core']/0.05
    record_property('slow_share', share)
    assert abs(share-8.46/25.19) <= 1e-6
    assert abs(out['balance']) <= 1e-12


@pytest.mark.parametrize('key, r', [(('AP-M', 64), 1.0), (('AP-M', 64), 0.5),
                                    (('AP-M-open', 64), 1.0)],
                         ids=['loop-r1', 'loop-r0.5', 'open'])
def test_dh3_uniform_production_closed_form(key, r):
    """Addition: a uniform cell fraction (1/n, uniform cells) against
    feedback_exact.heat_steady_uniform per salt family (core, loop,
    discharged, outlet u h(L)), within 1e-12 of f; the open inlet has l = 0
    and d = u h(L); fixed families deposit f, the prompt part 1 - f_d."""
    s = system_of(key)
    L, u = float(s.mesh.length), float(s.u)
    fams = (fam('a', 1.0, 0.03, 'salt', return_fraction=(None if r == 1.0 else r)),
            fam('b', 1e-3, 0.02, 'salt', return_fraction=(None if r == 1.0 else r)),
            fam('c', 0.0053, 0.01, 'fixed'))
    out = dh.steady(s, DH(*fams), np.full(s.n, 1.0/s.n), np.zeros(s.n, dtype=int), 1, ex.GAMMA)
    assert out['prompt'][0] == pytest.approx(1.0-0.06, rel=1e-15)
    for row, f0 in zip(out['families'], fams):
        if f0.carrier == 'fixed':
            assert row['core'] == pytest.approx(f0.power_fraction, rel=1e-14)
            continue
        ref = fx.heat_steady_uniform(L, u, f0.decay_per_s, f0.power_fraction,
                                     loop_s=s.loop_time_s, r=r)
        for k, kk in (('core', 'core'), ('loop', 'loop'), ('discharged', 'discharged'),
                      ('outlet_u_h_L', 'outlet')):
            assert abs(row[k]-ref[kk]) <= 1e-12*f0.power_fraction, (f0.name, k, row[k], ref[kk])
        if s.loop_time_s is None:
            assert row['loop'] == 0.0 and row['discharged'] == row['outlet_u_h_L']
    assert abs(out['balance']) <= 1e-12


def test_dh3_node_split_with_family_salt_fraction():
    """Addition: the node deposition and its salt/graphite split by hand
    for fixed families: q_j = (1 - f_d) p_j + sum f_k p_j, q_salt =
    gamma (1 - f_d) p + sum gamma_k f_k p with gamma_k = 0.5 on one
    family and the thermal model's gamma on the other."""
    s = system_of(('AP-M', 16))
    p = _cell_fraction(s)
    part = fx.partition(s.mesh, 'cells')
    decay = DH(fam('a', 0.0053, 0.04, 'fixed', salt_power_fraction=0.5),
               fam('b', 0.1, 0.02, 'fixed'))
    out = dh.steady(s, decay, p, part['node'], part['n_nodes'], ex.GAMMA)
    qs = ex.GAMMA*0.94*p+0.5*0.04*p+ex.GAMMA*0.02*p
    qg = (1-ex.GAMMA)*0.94*p+0.5*0.04*p+(1-ex.GAMMA)*0.02*p
    assert rel(out['q'], p) <= 1e-15
    assert rel(out['q_salt'], qs) <= 1e-14 and rel(out['q_graphite'], qg) <= 1e-14


# =====================================================================================
# DH-1: one fixed family, the exact factor
# =====================================================================================

DH1_CONFIGS = [(name, nodes, ck) for name in ('tN1', 'tZ') for nodes in (1, 'cells')
               for ck in ('prod_D10', 'deriv_abs')]
DH1_CH = {'prod_D10': fx.PROD_D10, 'deriv_abs': fx.DERIV_ABS}


def rt_modes(system):
    return (*fx.fixture_modes(system),
            ns.fission_mode('fis_abs', groups=fx.all_groups(system.G), unit='1/cm',
                            coefficient=0.5),
            ns.fission_mode('fis_adv', ns.advected(), groups=fx.all_groups(system.G)),
            fb.inlet_temperature_mode('T_inlet'))


@functools.lru_cache(maxsize=None)
def dh1_case(name, nodes, ck, r_T=0.5):
    s = fx.system_by_key((name, 16))
    ch = DH1_CH[ck]
    fm, th = rt_thermal(s, r_T, nodes, DH(*tF()), ch)
    modes = rt_modes(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = fb.kernel(s, fm, modes, dets, RT_OMEGA, return_states=True)
    kL = fb.kernel(s, fm, modes, dets, RT_OMEGA, route='loop', return_states=True)
    N, Gn = s.n*(s.G+s.C), s.n*s.G
    per = []
    for w in RT_OMEGA:
        ab = fb.augmented_block(s, fm, w, modes)
        zC, sols, be = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        rb = fx.route_b(s, th, ch, nodes, modes, w,
                        power_factor=fx.heat_fixed_factor(0.066, 0.0053, w))
        per.append(dict(zC=zC, KC=KC, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(fx.open_matrix(s, w)),
                        kap_S=fx.kappa_1_dense(rb['S']), rb=rb, n_state=ab['n_state']))
    return dict(s=s, N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes, dets=dets)


def _route_b_bound(p, m):
    rb = p['rb']
    xt = float(rb['XT_theta'][m].max())
    return C*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)+p['kap_S']*xt)


@pytest.mark.parametrize('name, nodes, ck', DH1_CONFIGS)
def test_dh1_fixed_family_routes(name, nodes, ck, record_property):
    """DH-1 (RT-1 part): feedback.kernel with tF on tN1 and tZ (16 cells,
    r_T = 0.5, both node choices, both RT-1 channel forms) at RT_OMEGA.
    Route C is the 50-digit solve of the module's block (no emitter
    unknowns for a fixed family). Route A within 10 kappa_1(Z) eps (state
    and kernel forms, RT-1's first bound); route B assembled here with the
    node power input times 1 - f s/(lambda + s) within RT-1's route-B
    bound (the second); the module's route 'loop' under the same bound;
    backward error <= 1e-10."""
    c = dh1_case(name, nodes, ck)
    N = c['N']
    worst = dict(a=0.0, b=0.0, loop=0.0)
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        assert p['n_state'] == N and p['zC'].shape[1] == N+2*fx.partition(
            c['s'].mesh, nodes)['n_nodes']
        bound = C*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            r = np.abs(c['kA']['states'][k, m, :N]-dC).max()/(bound*np.abs(dC).max())
            worst['a'] = max(worst['a'], r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                worst['a'] = max(worst['a'], abs(c['kA']['K'][k, j, m]-p['KC'][j, m])/lim)
            bb = _route_b_bound(p, m)
            worst['b'] = max(worst['b'], np.abs(p['rb']['dx'][m]-dC).max()/bb)
            worst['loop'] = max(worst['loop'], np.abs(c['kL']['states'][k, m, :N]-dC).max()/bb)
        assert np.all(c['kA']['backward_error'][k] <= BE_MAX)
    record_property('dh1_worst_over_bound', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


SPLIT_FAMS = ((0.04, 0.0053, 0.3), (0.02, 0.5, None))     # (f, lambda, gamma_k)


@pytest.mark.parametrize('name', ['tN1', 'tZ'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_fixed_family_salt_graphite_split_route_b(name, nodes, record_property):
    """REV-61bf4be-01: two fixed families, one with salt_power_fraction 0.3
    (the thermal model's gamma = 0.934), the other with gamma; feedback.kernel
    (16 cells, r_T = 0.5, D10 production channels) against route B assembled
    here with the salt rows' power input times [gamma (1 - f_d) + sum gamma_k
    f lambda/(lambda + s)]/gamma and the graphite rows' times [(1 - gamma)(1 -
    f_d) + sum (1 - gamma_k) f lambda/(lambda + s)]/(1 - gamma)
    (feedback_exact.heat_fixed_split), within RT-1's route-B bound of the
    50-digit solve; route A within 10 kappa_1(Z) eps of it."""
    s = fx.system_by_key((name, 16))
    decay = DH(*[fam(f'f{i}', lam, f, 'fixed', salt_power_fraction=gk)
                 for i, (f, lam, gk) in enumerate(SPLIT_FAMS)])
    fm, th = rt_thermal(s, 0.5, nodes, decay)
    modes = rt_modes(s)
    kA = fb.kernel(s, fm, modes, DETS, RT_OMEGA, return_states=True)
    N = s.n*(s.G+s.C)
    worst = dict(a=0.0, b=0.0)
    for k, w in enumerate(RT_OMEGA):
        ab = fb.augmented_block(s, fm, w, modes)
        zC, _, _ = fx.mp_solve(ab['matrix'], ab['rhs'])
        rb = fx.route_b(s, th, fx.PROD_D10, nodes, modes, w,
                        power_factor=fx.heat_fixed_split(SPLIT_FAMS, th['gamma'], w))
        p = dict(rb=rb, kap_A=fx.kappa_1(fx.open_matrix(s, w)), kap_S=fx.kappa_1_dense(rb['S']))
        bound = C*fx.kappa_1(ab['matrix'])*EPS
        for m in range(len(modes)):
            dC = zC[m, :N]
            worst['b'] = max(worst['b'], np.abs(rb['dx'][m]-dC).max()/_route_b_bound(p, m))
            worst['a'] = max(worst['a'], np.abs(kA['states'][k, m, :N]-dC).max()/(
                bound*np.abs(dC).max()))
    record_property('split_worst_over_bound', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


FX_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0)


@functools.lru_cache(maxsize=None)
def dh1_fx_run(channel, r_T):
    s = fx.system_by_key('C2')
    fm, _ = rt_thermal(s, r_T, 1, DH(*tF()), channel)
    modes = (ns.absorption_mode('abs', unit='1/cm'),
             ns.fission_mode('fis', groups=fx.all_groups(s.G)),
             fb.inlet_temperature_mode('inlet'))
    dets = [ns.Detector(f'g{g}', groups=g) for g in range(s.G)]
    return fb.kernel(s, fm, modes, dets, FX_OMEGA), s


@pytest.mark.parametrize('r_T', [0.0, pytest.param(1.0, marks=pytest.mark.skipif(
    not FULL, reason='opt-in: MSRNOISE_DH_FULL=1'))])
def test_dh1_fx1_loop_algebra_with_factor(r_T, record_property):
    """DH-1 (FX-1 part): C2 (512 cells), nodes 1, tF, D10 production and
    absorption-only derivative channels, modes absorption, relative fission
    and inlet temperature, the nine FX-1 frequencies: |K_FV - K_ex|/|K_ex|
    <= 2e-2 for every group whose R_c est <= 2e-3, K_ex FX-1's exact loop
    algebra with every power term of the thermal rows times 1 - f s/(lambda
    + s). Default leg r_T = 0; r_T = 1 opt-in."""
    worst, judged = 0.0, 0
    s = fx.system_by_key('C2')
    assert s.n == 512
    for ch in (fx.PROD_D10, fx.DERIV_ABS):
        kr, _ = dh1_fx_run(ch, r_T)
        for k, w in enumerate(FX_OMEGA):
            for m, mode in enumerate(('abs', 'fis', 'inlet')):
                exk = fx.fx1_exact('C2', w, ch, r_T, mode,
                                   power_factor=fx.heat_fixed_factor(0.066, 0.0053, w))
                K = kr['K'][k, :, m]
                r = np.abs(K-exk['K'])/np.abs(exk['K'])
                ok = exk['R_c']*exk['est'] <= 2e-3
                if ok.any():
                    judged += int(ok.sum())
                    worst = max(worst, float(r[ok].max()))
                    assert r[ok].max() <= 2e-2, (ch[0], w, mode, r)
    record_property('dh1_fx_worst', worst)
    assert judged >= 40


# =====================================================================================
# the closed loop with decay heat: energy balance, family rows, fixed identity
# =====================================================================================

def _thermal_balance(k, s, tm, part, omega, modes):
    """|P0 dP_dep/P0 - [s sum_j w_j (M_f T_j + M_g Gamma_j) + Wc (T_out -
    T_in)]| over the sum of the magnitudes of the terms, worst over (F, M);
    T_in = r_T exp(-i omega tau_L) T_out (+ 1 K for the inlet mode)."""
    w = part['weights']
    Mf, Mg, P0 = tm.salt_heat_capacity_J_per_K, tm.graphite_heat_capacity_J_per_K, tm.power_W
    Wc = Mf*float(s.u)/float(s.mesh.length)
    worst = 0.0
    for i, om in enumerate(omega):
        H = (tm.loop_return_fraction_T*np.exp(-1j*om*s.loop_time_s)
             if s.loop_time_s is not None else 0.0)
        for m, mode in enumerate(modes):
            T, Gm = k['dT_salt'][i, m], k['dT_graphite'][i, m]
            t_in = H*T[-1]+(1.0 if isinstance(mode, fb.InletTemperatureMode) else 0.0)
            terms = np.concatenate([1j*om*w*Mf*T, 1j*om*w*Mg*Gm, [Wc*T[-1], -Wc*t_in]])
            lhs = P0*k['deposited_power'][i, m]
            worst = max(worst, abs(lhs-terms.sum())/(np.abs(terms).sum()+abs(lhs)))
    return worst


def _cell_power(s, nu, phi0, Pi0, d_nf, node, z, mode, w, dm_nu=None):
    """dp_i (n,) written from D2: sum_g [nu_g,i dphi_g,i + dnu_g,i(theta)
    phi0_g,i] dx_i/Pi0 + the mode's direct term; nu (G, n); d_nf (2, G, n)
    per kelvin (salt, graphite) as the state's rows use it."""
    G, n = s.G, s.n
    N = n*(G+s.C)
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    nT = int(node.max())+1
    dphi = z[:G*n].reshape(G, n)
    th = z[N:N+2*nT]
    Tc, Gc = th[:nT][node], th[nT:][node]
    dnu = d_nf[0]*Tc[None, :]+d_nf[1]*Gc[None, :]
    dp = ((nu*dphi+dnu*phi0)*dx[None, :]).sum(axis=0)/Pi0
    if isinstance(mode, ns.Mode):
        for t in mode.terms:
            if t.kind != 'fission':
                continue
            wg = np.ones(G) if t.groups is None else (
                np.eye(G)[t.groups] if isinstance(t.groups, int) else np.asarray(t.groups))
            scale = (nu if dm_nu is None else dm_nu) if t.unit == ns.RELATIVE else np.ones((G, n))
            shape = t.shape.cell_values(s, w)
            dp = dp+t.coefficient*((wg[:, None]*scale*phi0).sum(axis=0))*shape*dx/Pi0
    return dp


CL_OMEGA = (1e-3, 1e-1, 1.0, 10.0)


@pytest.mark.parametrize('kind', ['feedback', 'at_power'])
def test_fixed_only_deposited_is_factor_times_power(kind):
    """Addition: with fixed families only, deposited_power = [(1 - f_d) +
    sum f lambda/(lambda + s)] power exactly up to roundoff (1e-13), every
    mode and frequency; the states carry no emitter unknowns."""
    fams = (fam('a', 0.0053, 0.066, 'fixed'), fam('b', 0.5, 0.01, 'fixed'))
    if kind == 'feedback':
        s = system_of(('AP-M', 32))
        k = fb.kernel(s, model(s, 'M', DH(*fams), nodes='cells', r_T=0.5), kernel_modes(s),
                      DETS, CL_OMEGA, return_states=True)
        nT = s.n
    else:
        s = system_of(('AP-M', 32))
        st = at_power.solve(s, model(s, 'M', DH(*fams), nodes='cells', r_T=0.5))
        k = at_power.kernel(st, kernel_modes(s), DETS, CL_OMEGA, return_states=True)
        nT = s.n
    assert k['states'].shape[-1] == s.n*(s.G+s.C)+2*nT
    for i, w in enumerate(CL_OMEGA):
        a = 1.0-sum(f.power_fraction*1j*w/(f.decay_per_s+1j*w) for f in fams)
        assert np.abs(k['deposited_power'][i]-a*k['power'][i]).max() <= \
            1e-13*np.abs(k['power'][i]).max()


# =====================================================================================
# DH-4: the fast limit
# =====================================================================================

DH4_OMEGA = (1e-2, 0.1, 1.0, 10.0)


@functools.lru_cache(maxsize=None)
def dh4_kernels(kind, nodes, carrier, lam):
    s = system_of(('AP-M', 128))
    modes = (ns.absorption_mode('abs_rel'), ns.fission_mode('fis_rel'),
             fb.inlet_temperature_mode('T_inlet'))
    dets = (ns.Detector('uni'),)
    decay = None if carrier is None else DH(fam('fast', lam, 0.05, carrier))
    if kind == 'feedback':
        return fb.kernel(s, model(s, 'M', decay, nodes=nodes), modes, dets, DH4_OMEGA)
    st = state(('AP-M', 128), 'M', None, nodes, 0.0)
    if decay is not None:
        st = at_power.solve(s, model(s, 'M', decay, nodes=nodes))
    return at_power.kernel(st, modes, dets, DH4_OMEGA)


@pytest.mark.parametrize('kind', ['feedback', 'at_power'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
@pytest.mark.parametrize('carrier', ['salt', 'fixed'])
def test_dh4_fast_limit(kind, nodes, carrier, record_property):
    """DH-4: one family (0.05, 1e4 /s), salt and fixed, AP-M 128 cells,
    omega in {1e-2, 0.1, 1, 10}: K, power and dT_outlet within 2e-3
    relative of the no-decay-heat kernel (feedback.kernel on the system;
    at_power.kernel about the state with and without the family), per
    entry. MSRNOISE_DH_FULL=1 records lambda = 1e5 beside it."""
    base = dh4_kernels(kind, nodes, None, 0.0)
    got = dh4_kernels(kind, nodes, carrier, 1e4)
    worst = {}
    for key in ('K', 'power', 'dT_outlet'):
        worst[key] = float((np.abs(got[key]-base[key])/np.abs(base[key])).max())
    if FULL:
        g5 = dh4_kernels(kind, nodes, carrier, 1e5)
        worst['lambda_1e5'] = {key: float((np.abs(g5[key]-base[key])/np.abs(base[key])).max())
                               for key in ('K', 'power', 'dT_outlet')}
    record_property('dh4', worst)
    assert all(worst[k] <= 2e-3 for k in ('K', 'power', 'dT_outlet')), worst


# =====================================================================================
# DH-5: the at-power state with decay heat
# =====================================================================================

@pytest.mark.parametrize('set_name', ['tS3', 'tF', 'tS3+tF'])
@pytest.mark.parametrize('nodes', [1, 'cells'])
@pytest.mark.parametrize('r_T', [0.0, 0.5])
def test_dh5_salt_carries_out_the_deposited_power(set_name, nodes, r_T, record_property):
    """DH-5: AP-M (64 cells): Wc (T_out - T_in) = c P0 within 1e-12
    relative, c the core-deposited fraction; c + l + d = 1 within 1e-12.
    Additions: the state's deposition equals decay_heat.steady of the
    state's own fission-power distribution (nu_crit phi0, normalized) within
    1e-13; the D3 field rebuilt from it (T_j = T_{j-1} + P0 q_j/Wc, T_in =
    r_T T_out, Gamma_j = T_j + P0 q^g_j/(w_j hA)) within 1e-12 of the
    largest temperature; the record's watts."""
    st = state(('AP-M', 64), 'M', set_name, nodes, r_T)
    s = st.system
    d = st.decay_heat_steady
    P0, Wc = st.power_W, ex.WC
    c = d['core']
    heat = Wc*(float(st.outlet_K)-float(st.inlet_K))
    assert abs(heat/(c*P0)-1.0) <= 1e-12
    assert abs(d['core']+d['loop']+d['discharged']-1.0) <= 1e-12
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    prod = (np.asarray(st.nu_crit)*np.asarray(st.phi0)*dx[None, :]).sum(axis=0)
    part = fx.partition(s.mesh, nodes)
    again = dh.steady(s, st.feedback.decay_heat, prod/prod.sum(), part['node'],
                      part['n_nodes'], ex.GAMMA)
    for key in ('q', 'q_salt', 'q_graphite'):
        assert rel(d[key], again[key]) <= 1e-13, key
    q, qg = np.asarray(d['q']), np.asarray(d['q_graphite'])
    T = np.asarray(st.salt_K)
    t_in = r_T*T[-1]
    T_ref = t_in+np.cumsum(P0*q/Wc)
    G_ref = T_ref+P0*qg/(part['weights']*ex.HA)
    scale = float(np.abs(st.graphite_K).max())
    assert abs(float(st.inlet_K)-t_in) <= 1e-12*scale
    assert np.abs(T-T_ref).max() <= 1e-12*scale and \
        np.abs(np.asarray(st.graphite_K)-G_ref).max() <= 1e-12*scale
    rec = st.record['decay_heat']
    assert rec['used'] is True
    assert rec['deposited_W'] == pytest.approx(c*P0, rel=1e-15)
    assert rec['loop_released_W'] == pytest.approx(d['loop']*P0, rel=1e-15)
    record_property('dh5', dict(core=c, heat_rel=heat/(c*P0)-1.0, iterations=st.iterations))


def test_dh5_fixed_family_graphite_split_closed_form():
    """Addition: one fixed family with salt_power_fraction 0.5: q = p (the
    node fission power fraction, since 1 - f + f = 1) and q^g = (1 -
    gamma)(1 - f) p + 0.5 f p, written here; the state's graphite sits P0
    q^g/(w hA) above its salt."""
    s = system_of(('AP-M', 32))
    f = 0.066
    st = at_power.solve(s, model(s, 'M', DH(fam('g', 0.0053, f, 'fixed',
                                                  salt_power_fraction=0.5)), nodes='cells'))
    p = np.asarray(st.node_power_fraction)
    d = st.decay_heat_steady
    qg = (1-ex.GAMMA)*(1-f)*p+0.5*f*p
    assert rel(d['q'], p) <= 1e-14 and rel(d['q_graphite'], qg) <= 1e-14
    w = fx.partition(s.mesh, 'cells')['weights']
    dG = np.asarray(st.graphite_K)-np.asarray(st.salt_K)
    assert rel(dG, st.power_W*qg/(w*ex.HA)) <= 1e-12


@pytest.mark.parametrize('r_T', [0.0, 0.5], ids=['a-rT0', 'b-rT0.5'])
def test_dh5_ak3a_with_families(r_T, record_property):
    """DH-5 (AK-3a repeated with tS3 + tF): AP-M 128 cells, nodes per cell,
    the inlet mode at 1e-7 rad/s: Re power and Re dT_outlet within 1e-6
    relative of central differences (+-0.05 K of inlet offset) of
    control='power' solves at the state's k_hot; |Im| <= 1e-3 |Re|.
    Addition: Re deposited_power against the central difference of the
    deposited watts c P0, same bound (r_T = 0.5 also an addition)."""
    key = ('AP-M', 128)
    st = state(key, 'M', 'tS3+tF', 'cells', r_T)
    s = st.system
    mdl = model(s, 'M', SETS['tS3+tF'](), nodes='cells', r_T=r_T)
    k = at_power.kernel(st, [fb.inlet_temperature_mode('Tin')], [ns.Detector('u')], [1e-7])
    sol = {}
    for sgn in (+1, -1):
        sol[sgn] = at_power.solve(s, mdl, control='power', k_target=st.k_hot,
                                  power_bracket_W=(0.5*ex.P0_W, 1.5*ex.P0_W),
                                  inlet_offset_K=sgn*0.05)
    fd_P = (sol[1].power_W-sol[-1].power_W)/(0.1*st.power_W)
    fd_T = (sol[1].outlet_K-sol[-1].outlet_K)/0.1
    dep = [sol[g].record['decay_heat']['deposited_W'] for g in (1, -1)]
    fd_D = (dep[0]-dep[1])/(0.1*st.power_W)
    P, T = complex(k['power'][0, 0]), complex(k['dT_outlet'][0, 0])
    D = complex(k['deposited_power'][0, 0])
    out = dict(rel_power=abs(P.real-fd_P)/abs(fd_P), rel_T=abs(T.real-fd_T)/abs(fd_T),
               rel_dep=abs(D.real-fd_D)/abs(fd_D), im_power=abs(P.imag/P.real),
               im_T=abs(T.imag/T.real))
    record_property('ak3a_dh', out)
    assert out['rel_power'] <= 1e-6 and out['rel_T'] <= 1e-6 and out['rel_dep'] <= 1e-6, out
    assert out['im_power'] <= 1e-3 and out['im_T'] <= 1e-3, out


# =====================================================================================
# DH-6: routes and backward error as AK-5, with tS3 + tF
# =====================================================================================

def _schur_theta(Z, N, nT):
    """The dense Schur complement of the augmented matrix on the thermal
    unknowns (the matrix route 'loop' solves; its kappa_1 enters the
    bound)."""
    Zd = np.asarray(sp.csr_matrix(Z).toarray())
    idx_t = np.arange(N, N+2*nT)
    idx_x = np.setdiff1d(np.arange(Zd.shape[0]), idx_t)
    Zxx, Zxt = Zd[np.ix_(idx_x, idx_x)], Zd[np.ix_(idx_x, idx_t)]
    Ztx, Ztt = Zd[np.ix_(idx_t, idx_x)], Zd[np.ix_(idx_t, idx_t)]
    return Ztt-Ztx@np.linalg.solve(Zxx, Zxt)


def _routes_case(k_aug, k_loop, blocks, rows, n_modes, N, Gn, nT):
    worst = dict(dx=0.0, theta=0.0, e=0.0, K=0.0, loop=0.0, backward_error=0.0)
    for i, ab in enumerate(blocks):
        Z = ab['matrix']
        zC, sols, be = fx.mp_solve(Z, ab['rhs'])
        assert be <= 1e-40
        kap = fx.kappa_1(Z)
        bound = C*kap*EPS
        A = ab['A']
        lu = splu(sp.csc_matrix(A))
        kap_A = fx.kappa_1(A)
        kap_S = fx.kappa_1_dense(_schur_theta(Z, N, nT))
        X_T = lu.solve(ab['B_T'].toarray())
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn])) for m in range(n_modes)]
                           for row in rows])
        for m in range(n_modes):
            z, ref = k_aug['states'][i, m], zC[m]
            for part, sl in (('dx', slice(0, N)), ('theta', slice(N, N+2*nT)),
                             ('e', slice(N+2*nT, None))):
                r = ref[sl]
                if r.size == 0 or not np.any(r):
                    continue
                worst[part] = max(worst[part], float(np.abs(z[sl]-r).max())/(
                    bound*float(np.abs(r).max())))
            for j, row in enumerate(rows):
                lim = bound*float(np.abs(row)@np.abs(ref[:row.size]))
                if lim > 0:
                    worst['K'] = max(worst['K'], abs(k_aug['K'][i, j, m]-KC[j, m])/lim)
            X_m = lu.solve(ab['rhs'][m, :N])
            xt = float((np.abs(X_T)@np.abs(ref[N:N+2*nT])).max())
            lim = C*EPS*(kap_A*(float(np.abs(X_m).max())+xt)+kap_S*xt)
            err = float(np.abs(k_loop['states'][i, m, :N]-ref[:N]).max())
            worst['loop'] = max(worst['loop'], err/lim if lim > 0 else (0.0 if err == 0 else 9.9))
        worst['backward_error'] = max(worst['backward_error'],
                                      float(k_aug['backward_error'][i].max())/BE_MAX,
                                      float(k_aug['thermal_backward_error'][i].max())/BE_MAX)
    return worst


DH6_AP = [(chan, nodes, r) for chan in ('M', 'D') for nodes in (1, 'cells') for r in (0.0, 0.5)]


@pytest.mark.parametrize('chan, nodes, r_T', DH6_AP)
def test_dh6_at_power_routes(chan, nodes, r_T, record_property):
    """DH-6 (at_power, AK-5 with tS3 + tF): AP-M 16 cells, both channel
    sets, node choices and r_T in {0, 0.5}, RT_OMEGA: route A's dx, theta
    and emitter unknowns each within 10 kappa_1(Z) eps of their largest
    50-digit entry, K in the kernel form; route 'loop' under RT-1's route-B
    bound with kappa_1 of the Schur complement on theta; backward errors
    (all rows and thermal-plus-family rows) <= 1e-10."""
    st = state(('AP-M', 16), chan, 'tS3+tF', nodes, r_T)
    s = dataclasses.replace(st.system, phi0=st.phi0)
    modes = kernel_modes(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = at_power.kernel(st, modes, dets, RT_OMEGA, return_states=True)
    kL = at_power.kernel(st, modes, dets, RT_OMEGA, route='loop', return_states=True)
    assert kL['record']['route'] == 'loop'
    nT = fx.partition(s.mesh, nodes)['n_nodes']
    N = s.n*(s.G+s.C)
    blocks = [at_power.augmented_block(st, w, modes) for w in RT_OMEGA]
    assert all(b['n_emitter'] == 3*s.n for b in blocks)
    worst = _routes_case(kA, kL, blocks, rows, len(modes), N, s.n*s.G, nT)
    record_property('dh6', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


DH6_FB = [(name, nodes, r) for name in ('tN1', 'tZ') for nodes in (1, 'cells')
          for r in ((0.0, 0.5) if FULL else (0.5,))]


@pytest.mark.parametrize('name, nodes, r_T', DH6_FB)
def test_dh6_feedback_routes(name, nodes, r_T, record_property):
    """DH-6 (feedback.kernel, the same rules): tN1 and tZ at 16 cells with
    tS3 + tF, both node choices, r_T = 0.5 (0 opt-in), the D10 production
    channels."""
    s = fx.system_by_key((name, 16))
    fm, _ = rt_thermal(s, r_T, nodes, SETS['tS3+tF']())
    modes = rt_modes(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = fb.kernel(s, fm, modes, dets, RT_OMEGA, return_states=True)
    kL = fb.kernel(s, fm, modes, dets, RT_OMEGA, route='loop', return_states=True)
    nT = fx.partition(s.mesh, nodes)['n_nodes']
    N = s.n*(s.G+s.C)
    blocks = [fb.augmented_block(s, fm, w, modes) for w in RT_OMEGA]
    worst = _routes_case(kA, kL, blocks, rows, len(modes), N, s.n*s.G, nT)
    record_property('dh6_feedback', worst)
    assert all(v <= 1.0 for v in worst.values()), worst


# =====================================================================================
# DH-7: refusals
# =====================================================================================

@pytest.mark.parametrize('build, cause', [
    (lambda: DH(fam('a', 1.0, 0.5, 'salt'), fam('b', 0.1, 0.5, 'fixed')), 'f_d'),
    (lambda: DH(fam('a', 1.0, 1.0, 'fixed')), 'f_d'),
    (lambda: DH(fam('a', 1.0, 0.7, 'fixed'), fam('b', 0.1, 0.4, 'fixed')), 'f_d'),
    (lambda: fam('a', 1.0, -1e-3, 'fixed'), 'power_fraction'),
    (lambda: fam('a', -1.0, 0.1, 'fixed'), 'decay_per_s'),
    (lambda: fam('a', 0.0, 0.1, 'fixed'), 'decay_per_s'),
    (lambda: fam('a', float('nan'), 0.1, 'fixed'), 'decay_per_s'),
    (lambda: fam('a', 1.0, float('inf'), 'fixed'), 'power_fraction'),
    (lambda: fam('a', 1.0, float('nan'), 'salt'), 'power_fraction'),
    (lambda: fam('a', 1.0, 0.1, 'salt', return_fraction=1.5), 'return_fraction'),
    (lambda: fam('a', 1.0, 0.1, 'salt', return_fraction=-0.1), 'return_fraction'),
    (lambda: fam('a', 1.0, 0.1, 'salt', return_fraction=float('nan')), 'return_fraction'),
    (lambda: fam('a', 1.0, 0.1, 'salt', salt_power_fraction=1.2), 'salt_power_fraction'),
    (lambda: fam('a', 1.0, 0.1, 'fixed', return_fraction=0.5), 'fixed'),
    (lambda: fam('a', 1.0, 0.1, 'liquid'), 'carrier'),
    (lambda: fam('a', True, 0.1, 'fixed'), 'decay_per_s'),
    (lambda: DH(fam('a', 1.0, 0.1, 'fixed'), fam('a', 0.1, 0.1, 'salt')), 'unique'),
    (lambda: DH(), 'nonempty'),
], ids=lambda v: v if isinstance(v, str) else None)
def test_dh7_object_refusals(build, cause):
    """DH-7: f_d >= 1 (exactly 1 included), a negative or non-finite value,
    a return fraction out of [0, 1] or on a fixed family, an unknown
    carrier, duplicate names, no family: ValueError naming the cause."""
    with pytest.raises(ValueError, match=cause):
        build()


def test_dh7_fraction_just_below_one_is_accepted():
    """The f_d < 1 rule is strict at 1 only: 1 - 2^-52 is accepted."""
    assert DH(fam('a', 1.0, 1.0-2.0**-52, 'fixed')).total_fraction < 1.0


def test_dh7_salt_family_on_stagnant_system():
    """DH-7: a salt family on a stagnant system is refused by
    feedback.kernel, augmented_block and family_field; a fixed family is
    accepted there."""
    s = fx.tS(16)
    th = fx.thermal_params(s, 0.0)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                         salt_power_fraction=th['gamma'], sink_conductance_W_per_K=th['Ks'])
    ch = fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G)
    bad = fb.FeedbackModel(tm, ch, decay_heat=DH(*tS3()))
    with pytest.raises(ValueError, match='stagnant'):
        fb.kernel(s, bad, [ns.absorption_mode('a')], [ns.Detector('u')], [1.0])
    with pytest.raises(ValueError, match='stagnant'):
        fb.augmented_block(s, bad, 1.0)
    with pytest.raises(ValueError, match='stagnant'):
        dh.family_field(s, tS3()[0], np.ones(s.n), 1.0)
    ok = fb.FeedbackModel(tm, ch, decay_heat=DH(*tF()))
    k = fb.kernel(s, ok, [ns.absorption_mode('a')], [ns.Detector('u')], [1.0])
    assert np.isfinite(k['deposited_power']).all()


def test_dh7_time_domain_refuses_decay_heat():
    """DH-7: msrnoise.time_domain refuses a model with decay heat, at
    construction (from_noise_system) and at call time (augmented_system
    with the model as keyword) on a system built without one."""
    s = system_of(('AP-M', 16))
    m = model(s, 'M', DH(*tF()))
    with pytest.raises(ValueError, match='decay heat'):
        td.from_noise_system(s, base='fv_critical', feedback=m)
    tdsys = td.from_noise_system(s, base='fv_critical')
    with pytest.raises(ValueError, match='decay heat'):
        td.augmented_system(tdsys, feedback=m)
    assert td.augmented_system(tdsys, feedback=model(s, 'M')) is not None


def test_dh7_feedback_model_type():
    """A decay_heat that is not a DecayHeat is refused by FeedbackModel."""
    s = system_of(('AP-M', 16))
    with pytest.raises(ValueError, match='DecayHeat'):
        fb.FeedbackModel(thermal(s), channels(s, 'M'), decay_heat=tF())


def test_dh7_at_power_hA_zero_with_graphite_share():
    """at_power with hA = 0 and gamma = 1 refuses a family that deposits
    in the graphite (salt_power_fraction < 1) and accepts one with
    gamma_k = 1 (J6 of the implementer; the card's D3 rule for the prompt
    part applied to each family)."""
    s = system_of(('AP-M', 16))
    bad = model(s, 'M', DH(fam('g', 0.1, 0.05, 'fixed', salt_power_fraction=0.5)),
                hA=0.0, gamma=1.0)
    with pytest.raises(ValueError, match='graphite'):
        at_power.solve(s, bad)
    good = at_power.solve(s, model(s, 'M', DH(fam('g', 0.1, 0.05, 'fixed')), hA=0.0, gamma=1.0))
    assert np.array_equal(good.graphite_K, good.salt_K)


YAMLS = ('decay_heat_u235.yaml', 'decay_heat_u233.yaml')


def test_dh7_yaml_of_another_format(tmp_path):
    """DH-7: from_yaml refuses another format, a missing format, a family
    without a value, and a non-mapping file; a committed family file with
    its format replaced is refused."""
    src = yaml_text = (ROOT/'configs'/'feedback'/YAMLS[0]).read_text()
    assert yaml.safe_load(src)['format'] == 'msrnoise-decay-heat/1'
    bad = tmp_path/'other.yaml'
    bad.write_text(src.replace('msrnoise-decay-heat/1', 'msrnoise-decay-heat/2'))
    assert 'msrnoise-decay-heat/1' in yaml_text
    with pytest.raises(ValueError, match='format'):
        dh.from_yaml(bad, carrier='fixed')
    (tmp_path/'nofmt.yaml').write_text('families:\n- {name: a, decay_per_s: 1.0e-2, '
                                       'power_fraction: 1.0e-2}\n')
    with pytest.raises(ValueError, match='format'):
        dh.from_yaml(tmp_path/'nofmt.yaml', carrier='fixed')
    (tmp_path/'noval.yaml').write_text('format: msrnoise-decay-heat/1\nfamilies:\n'
                                       '- {name: a, decay_per_s: 1.0e-2}\n')
    with pytest.raises(ValueError, match='power_fraction'):
        dh.from_yaml(tmp_path/'noval.yaml', carrier='fixed')
    (tmp_path/'list.yaml').write_text('- 1\n- 2\n')
    with pytest.raises(ValueError, match='mapping'):
        dh.from_yaml(tmp_path/'list.yaml', carrier='fixed')
    with pytest.raises(ValueError, match='carrier'):
        dh.from_yaml(ROOT/'configs'/'feedback'/YAMLS[0], carrier='gas')


@pytest.mark.parametrize('name', YAMLS)
def test_committed_family_files(name):
    """Addition: the committed family files load with either carrier; f_d
    equals the file's own power_fraction_total within 1e-15 and the sum of
    its families; the source carries the file's sha256; a salt load takes
    the return fraction given."""
    path = ROOT/'configs'/'feedback'/name
    raw = path.read_bytes()
    d = yaml.safe_load(raw)
    x = dh.from_yaml(path, carrier='salt', return_fraction=0.5)
    assert len(x.families) == len(d['families'])
    assert all(f.carrier == 'salt' and f.return_fraction == 0.5 for f in x.families)
    tot = math.fsum(float(r['power_fraction']) for r in d['families'])
    assert abs(x.total_fraction-tot) <= 1e-15
    assert abs(x.total_fraction-float(d['power_fraction_total'])) <= 1e-15
    assert 0.0 < x.total_fraction < 1.0
    assert x.source['sha256'] == hashlib.sha256(raw).hexdigest()
    y = dh.from_yaml(path, carrier='fixed')
    assert all(f.carrier == 'fixed' and f.return_fraction is None for f in y.families)


def test_describe_and_records():
    """Addition: FeedbackModel.describe has a decay_heat key only when set;
    the kernel record names the families, the transport 'plug_linear' and
    the emitter unknown count (n per salt family)."""
    s = system_of(('AP-M', 16))
    assert 'decay_heat' not in model(s, 'M').describe()
    m = model(s, 'M', DH(*tS3(), *tF()))
    assert m.describe()['decay_heat']['total_fraction'] == pytest.approx(0.131, rel=1e-15)
    k = fb.kernel(s, m, [ns.absorption_mode('a')], [ns.Detector('u')], [1.0])
    r = k['record']['decay_heat']
    assert r['used'] is True and r['transport'] == 'plug_linear'
    assert r['n_emitter_unknowns'] == 3*s.n
    assert [f['name'] for f in r['families']] == ['s1', 's2', 's3', 'tF']


# =====================================================================================
# records of the phase (00runs/, gitignored): re-judged, skipped when absent
# =====================================================================================

P4_COMMIT = '81a7d545c01af334e8dfd805ca4fafbbb3f6f49b'
GATE_DIRS = ('p4-gates-native', 'p4-gates-owl-haswell')
RUNS_ENV = 'MSRNOISE_P4_RUNS'          # a 00runs root holding the P4 records


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@functools.lru_cache(maxsize=None)
def _runs_roots() -> tuple:
    """Candidate 00runs roots: $MSRNOISE_P4_RUNS, this tree's, the main
    checkout's (a linked worktree's records live there)."""
    cands = []
    if os.environ.get(RUNS_ENV):
        cands.append(Path(os.environ[RUNS_ENV]))
    cands.append(RUNS)
    try:
        out = subprocess.run(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                             cwd=ROOT, env=_clean_env(), capture_output=True, text=True,
                             timeout=30)
        if out.returncode == 0 and out.stdout.strip():
            cands.append(Path(out.stdout.strip()).parent/'00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    return tuple(cands)


def _need(rel_path: str) -> Path:
    """The first readable record path under a candidate 00runs root, else skip."""
    for root in _runs_roots():
        p = root/rel_path
        if readable_dir(p) or readable_file(p):
            return p
    pytest.skip(f'record not present: {rel_path} under {list(_runs_roots())}')


AP_RECORDS = 'at_power/2026-11-17'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('gdir', GATE_DIRS)
def test_record_p4_gates_rejudged(gdir, record_property):
    """Record binding: every gate file's sha256 matches its manifest, the
    manifest names commit 81a7d54 on a clean tree, and each stored value is
    re-judged against the card's bound here (DH-1 RT rows <= 1, FX worst
    <= 2e-2 with >= 100 judged groups; DH-2 7.2e-14-level worst <= 1e-12
    and <= 1e-13; DH-3 balance <= 1e-12, d = 0 exactly at r = 1, slow
    share within 1e-6 of 8.46/25.19 (recomputed); DH-4 <= 2e-3; DH-5
    <= 1e-12 and AK-3a <= 1e-6, Im <= 1e-3; DH-6 rows <= 1 and backward
    error <= 1e-10; DH-7 every case refused). The margins are recorded."""
    d = _need(f'{AP_RECORDS}/{gdir}')
    man = json.loads((d/'manifest.json').read_text())
    assert man['commit'] == P4_COMMIT and man['tree_dirty'] is False
    for name, h in man['files'].items():
        assert _sha(d/name) == h, name
    J = {p.stem: json.loads(p.read_text()) for p in d.glob('dh*.json')}
    margins = {}
    rt = J['dh1rt']
    for row in rt['rows']:
        for k in ('route_a_over_bound', 'route_b_over_bound', 'module_loop_over_route_b_bound'):
            assert row[k] <= 1.0
        assert row['backward_error_max'] <= BE_MAX
    margins['dh1rt'] = 1.0/max(rt['worst_route_a'], rt['worst_route_b'])
    assert J['dh1fx']['worst'] <= 2e-2 and J['dh1fx']['judged'] >= 100
    margins['dh1fx'] = 2e-2/J['dh1fx']['worst']
    assert J['dh2']['worst_a'] <= 1e-12 and J['dh2']['worst_b'] <= 1e-13
    margins['dh2a'] = 1e-12/J['dh2']['worst_a']
    d3 = J['dh3']
    assert d3['worst_balance'] <= 1e-12
    assert d3['slow_target'] == pytest.approx(8.46/25.19, rel=1e-15)
    assert abs(d3['slow_core_share']-8.46/25.19) <= 1e-6
    for row in d3['rows']:
        assert abs(row['core']+row['loop']+row['discharged']-1.0) <= 1e-12
        if row['return_fraction'] == 1.0:
            assert row['discharged'] == 0.0
    margins['dh3'] = 1e-12/max(d3['worst_balance'], 1e-300)
    for row in J['dh4']['rows']:
        assert max(row['K'], row['power'], row['dT_outlet']) <= 2e-3
    margins['dh4'] = 2e-3/J['dh4']['worst']
    d5 = J['dh5']
    assert d5['worst_balance'] <= 1e-12
    a = d5['ak3a']
    assert a['rel_power'] <= 1e-6 and a['rel_T'] <= 1e-6
    assert a['im_power'] <= 1e-3 and a['im_T'] <= 1e-3
    assert abs(a['power']-a['fd_power'])/abs(a['fd_power']) == pytest.approx(a['rel_power'],
                                                                              rel=1e-9)
    margins['dh5_ak3a'] = 1e-6/max(a['rel_power'], a['rel_T'])
    for key in ('dh6', 'dh6fb'):
        for row in J[key]['rows']:
            assert row['route_a_over_bound'] <= 1.0 and row['route_loop_over_bound'] <= 1.0
            assert row['backward_error_max'] <= BE_MAX
    assert all(row['refused'] for row in J['dh7']['rows'])
    record_property('margins', margins)
    roundoff = ('dh1rt', 'dh2a', 'dh3')         # roundoff-level gates: factor 10 (card)
    assert all(margins[k] >= 10.0 for k in roundoff), margins
    assert all(v > 1.0 for v in margins.values()), margins


def test_record_p4_gates_kernels_agree():
    """Record binding: the forced-Haswell owl leg against the native one,
    stored worst values within a factor of 10 of each other (both far
    from their bounds)."""
    n = _need(f'{AP_RECORDS}/{GATE_DIRS[0]}')
    h = _need(f'{AP_RECORDS}/{GATE_DIRS[1]}')
    jn = {p.stem: json.loads(p.read_text()) for p in n.glob('dh*.json')}
    jh = {p.stem: json.loads(p.read_text()) for p in h.glob('dh*.json')}
    pairs = [('dh1fx', 'worst'), ('dh2', 'worst_a'), ('dh4', 'worst'), ('dh6', 'worst_route_a'),
             ('dh6', 'worst_route_loop'), ('dh6fb', 'worst_route_a')]
    for f, k in pairs:
        a, b = jn[f][k], jh[f][k]
        assert b <= 10*a and a <= 10*b, (f, k, a, b)


def _npz_arrays(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_record_dh0a_byte_equal():
    """Record binding (DH-0 a): the three array files (base 58ee721,
    81a7d54 without decay heat, 81a7d54 with the all-zero set) have the
    manifest's sha256 and the same arrays bit for bit (296 of them)."""
    d = _need(f'{AP_RECORDS}/p4-dh0a')
    man = json.loads((d/'manifest.json').read_text())
    assert man['p4_commit'] == P4_COMMIT and man['base_commit'].startswith('58ee721')
    for name, hh in man['files'].items():
        assert _sha(d/name) == hh, name
    base = _npz_arrays(d/'base_58ee721.npz')
    assert len(base) == 296
    for other in ('p4_81a7d54_none.npz', 'p4_81a7d54_zero.npz'):
        o = _npz_arrays(d/other)
        assert set(o) == set(base)
        for k in base:
            assert same_bits(o[k], base[k]), (other, k)


def test_record_dh0b_p5c_unit_bitwise():
    """Record binding (DH-0 b): the P5c unit m1__235U__P8__rT0p5__N1024
    rerun at 81a7d54 equals the P5c record of 2026-11-09 array for array,
    bit for bit (17 arrays)."""
    unit = 'm1__235U__P8__rT0p5__N1024'
    a = _need(f'feedback/2026-11-17/atpower-dh0/{unit}/result.npz')
    b = _need(f'feedback/2026-11-09/p5c-run-M1024/{unit}/result.npz')
    A, B = _npz_arrays(a), _npz_arrays(b)
    assert set(A) == set(B) and len(A) == 17
    for k in B:
        assert same_bits(A[k], B[k]), k
