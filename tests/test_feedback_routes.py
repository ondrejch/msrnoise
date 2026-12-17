"""RT-1 of card TASK-20261027-03 P1: the closed-loop routes of
msrnoise.feedback against a 50-digit solve.

Fixtures tS, tN1, tN2 and tZ at 16 cells, nodes 1 and 'cells', r_T in {0,
0.5}, omega in {1e-4, 1e-2, 1, 1e2} rad/s, the D10 production channels and
the absorption-only derivative form, every fixture mode (the
inlet-temperature mode on flowing systems) and detector
(tests/feedback_exact.py).

* Route C: the double-precision augmented matrix and right sides of
  feedback.augmented_block solved in 50-digit arithmetic
  (feedback_exact.mp_solve).
* Route A (feedback.kernel, route 'augmented'): ||dx_A - dx_C||_inf <= 10
  kappa_1(A_aug) eps ||dx_C||_inf per mode, and the PK-1 kernel form |K_A -
  K_C| <= 10 kappa_1(A_aug) eps |w|^T |dx_C| per detector and mode (K_C =
  w^T dx_C in 50 digits).
* Route B, assembled here (feedback_exact.route_b) from
  noise_sim.mode_responses, one explicit-shape column per cell, and a
  thermal matrix written from D3: ||dx_B - dx_C||_inf <= 10 eps
  [kappa_1(A) (||X_m||_inf + || |X_T| |theta_C| ||_inf) + kappa_1(S) || |X_T|
  |theta_C| ||_inf], A the open-loop matrix noise_sim factors (the reduced
  operator on a stagnant system, coupled_block on a flowing one), S route
  B's dense thermal matrix. X_m and X_T are route B's double-precision
  columns (their relative error, about kappa_1(A) eps <= 4e-9 here, moves
  the bound by as little).

Additions of the test author: relative fission of group 1 alone on the 2-G
system (a group-weighted direct power term); absolute fission (0.5 /cm, every
group) on every system and advected relative fission on the flowing ones
(findings loop r1, REV-fea7d53-01: route B's own direct power of an
unscaled and of a complex-shape fission term); the module's own route 'loop'
under route B's bound (the module's loop algebra, not route B's assembly;
kills a sign error in dx = X_m - X_T theta); and the open-inlet fixture tO
(16 cells, r_T = 0.5 given and unused) under all three rules.

Default leg: r_T = 0.5 (tS: its single thermal model) for every system,
node choice, channel form and frequency, plus tO. MSRNOISE_FB_FULL=1 adds
r_T = 0.
"""
from __future__ import annotations

import functools
import os

import mpmath
import numpy as np
import pytest

from msrnoise import feedback as fb, noise_sim as ns

import feedback_exact as fx

FULL = os.environ.get('MSRNOISE_FB_FULL') == '1'

EPS = fx.EPS
C = fx.C_KAPPA
RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)
RT_CHANNELS = {'prod_D10': fx.PROD_D10, 'deriv_abs': fx.DERIV_ABS}


def _configs():
    out = []
    for name in ('tS', 'tN1', 'tN2', 'tZ', 'tO'):
        rts = (0.5,) if name in ('tS', 'tO') or not FULL else (0.0, 0.5)
        for nodes in (1, 'cells'):
            for ckey in RT_CHANNELS:
                for r in rts:
                    out.append(pytest.param(name, nodes, ckey, r,
                                            id=f'{name}-{nodes}-{ckey}-rT{r}'))
    return out


def make_feedback(system, channel, r_T, nodes):
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'],
                         conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                         loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                         nodes=nodes)
    form, cs, cg = channel
    ch = (fb.ProductionChannels(cs, cg) if form == 'production' else
          fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))
    return fb.FeedbackModel(tm, ch)


def rt_modes(system):
    """The fixture modes; on a 2-G system also relative fission of group 1
    alone (an addition: a group-weighted direct power term). Findings-loop
    additions (REV-fea7d53-01): absolute fission, 0.5 /cm in every group (a
    direct power not scaled by nu_sigma_f, with a coefficient), and on
    flowing systems advected relative fission (a complex shape exp(-i k
    x), so a complex direct power)."""
    modes = list(fx.fixture_modes(system))
    if system.G > 1:
        modes.append(ns.fission_mode('fis_g1', groups=1))
    modes.append(ns.fission_mode('fis_abs', groups=fx.all_groups(system.G), unit='1/cm',
                                 coefficient=0.5))
    if system.kind == 'flowing':
        modes.append(ns.fission_mode('fis_adv', ns.advected(), groups=fx.all_groups(system.G)))
        modes.append(fb.inlet_temperature_mode('T_inlet'))
    return tuple(modes)


@functools.lru_cache(maxsize=None)
def rt_case(name, nodes, ckey, r_T):
    """Every route of one configuration at the four frequencies."""
    s = fx.system_by_key((name, 16))
    ch = RT_CHANNELS[ckey]
    fm = make_feedback(s, ch, r_T, nodes)
    th = fx.thermal_params(s, r_T)
    modes = rt_modes(s)
    dets = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in dets]
    kA = fb.kernel(s, fm, modes, dets, RT_OMEGA, return_states=True)
    kL = fb.kernel(s, fm, modes, dets, RT_OMEGA, route='loop', return_states=True)
    N = s.n*(s.G+s.C)
    Gn = s.n*s.G
    per = []
    for k, w in enumerate(RT_OMEGA):
        ab = fb.augmented_block(s, fm, w, modes)
        assert ab['n_state'] == N
        zC, sols, be = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        rb = fx.route_b(s, th, ch, nodes, modes, w)
        per.append(dict(zC=zC, KC=KC, be_C=be, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(fx.open_matrix(s, w)), kap_S=fx.kappa_1_dense(rb['S']),
                        rb=rb))
    return dict(s=s, N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes, dets=dets)


def _route_b_bound(p, m):
    rb = p['rb']
    xt = float(rb['XT_theta'][m].max())
    return C*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)+p['kap_S']*xt)


@pytest.mark.parametrize('name, nodes, ckey, r_T', _configs())
def test_rt1_route_a_against_50_digits(name, nodes, ckey, r_T, record_property):
    """RT-1 route A: state and kernel forms against route C."""
    c = rt_case(name, nodes, ckey, r_T)
    N, worst = c['N'], 0.0
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        bound = C*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            dA = c['kA']['states'][k, m, :N]
            r = np.abs(dA-dC).max()/(bound*np.abs(dC).max())
            worst = max(worst, r)
            assert r <= 1.0, (w, c['modes'][m].name, r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                err = abs(c['kA']['K'][k, j, m]-p['KC'][j, m])
                worst = max(worst, err/lim)
                assert err <= lim, (w, c['modes'][m].name, c['dets'][j].name, err/lim)
    record_property('rt1_route_a_worst_over_bound', worst)


@pytest.mark.parametrize('name, nodes, ckey, r_T', _configs())
def test_rt1_route_b_against_50_digits(name, nodes, ckey, r_T, record_property):
    """RT-1 route B (assembled here) against route C under the card's
    first-order bound."""
    c = rt_case(name, nodes, ckey, r_T)
    N, worst = c['N'], 0.0
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        for m in range(len(c['modes'])):
            err = np.abs(p['rb']['dx'][m]-p['zC'][m, :N]).max()
            r = err/_route_b_bound(p, m)
            worst = max(worst, r)
            assert r <= 1.0, (w, c['modes'][m].name, r)
    record_property('rt1_route_b_worst_over_bound', worst)


@pytest.mark.parametrize('name, nodes, ckey, r_T', _configs())
def test_rt1_module_loop_route_under_route_b_bound(name, nodes, ckey, r_T, record_property):
    """Addition: the module's route 'loop' (one splu of the open-loop block,
    dense S) against route C under route B's bound (the bound of the same
    algebra, with route B's kappa_1(S) and columns)."""
    c = rt_case(name, nodes, ckey, r_T)
    N, worst = c['N'], 0.0
    assert c['kL']['record']['route'] == 'loop'
    for k, w in enumerate(RT_OMEGA):
        p = c['per'][k]
        for m in range(len(c['modes'])):
            err = np.abs(c['kL']['states'][k, m, :N]-p['zC'][m, :N]).max()
            r = err/_route_b_bound(p, m)
            worst = max(worst, r)
            assert r <= 1.0, (w, c['modes'][m].name, r)
    record_property('rt1_module_loop_worst_over_bound', worst)


def test_rt1_route_c_certificate():
    """Route C is a 50-digit solution: its componentwise backward error,
    evaluated at 50 digits, is <= 1e-40 on every configuration run (checked
    inside mp_solve; here the record of one flowing 2-G configuration)."""
    c = rt_case('tN2', 'cells', 'prod_D10', 0.5)
    assert max(p['be_C'] for p in c['per']) <= 1e-40
