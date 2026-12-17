"""TASK-20261025-06 P1: conservative velocity forcing and modulated loop
transit. Tests derived from the card's D1, D4 and D5 formulas only:
the independent reference is tests/propagating_exact.py extended with the
conservative interior term and the four inlet additions."""
from __future__ import annotations

import inspect
import math
import os

import numpy as np
import pytest

from msrnoise import flowing, mesh, perturbations, uinf
from msrnoise.transport import loop_transfer
import propagating_exact as pe

ZF = ('zero_flux', 'zero_flux')
RF = ('reflecting', 'reflecting')

# VF2 allowances in force (card criterion VF2; owner amendments 2026-10-25
# for the source_inlet scale and 2026-10-26 for the two values).  They are
# the numbers the card records: fields (cell averages and point values) 1e-9,
# source_c 3e-11 (was 1e-11), source_inlet 5e-12 of the D4 term scale (was
# 1e-12), and the unchanged 1e-12 of |du|/u max|C0| on an open inlet.  The
# measured raw values are recorded beside each check; for the two source
# components the 2026-10-26 amendment makes them roundoff bounds (0.92 and
# 0.77 of the allowances), exempt from VF12's <= 0.1 rule but reported.
VF2_TOL_FIELDS = 1e-9
VF2_TOL_SOURCE_C = 3e-11
VF2_TOL_SOURCE_INLET = 5e-12
VF2_TOL_OPEN_INLET = 1e-12

# REV-4bd9d92-02 (owner ruling 2026-10-26, "Judge at a supplied root"): VF2
# and every test sharing its root evaluate BOTH routes at one exactly
# supplied critical root, pinned here as literal doubles (the values a fresh
# msrnoise-independent root finder returns on this tree; _critical below
# recomputes dynamically and must agree with the pin to 1e-9 relative, so a
# BLAS-kernel drift shows up as a raised guard, not a silent move of the
# comparison point).  The ANE 90 medium is already pinned: its sigma_a is
# the literal 0.01 against the tuned nu_sigma_f.  The default (scan) root of
# MED1/PRE1 zero_flux sits 4.6e-14 (relative) above the pin; at the scan
# root the source_inlet deviation reaches 5.3e-12 of the D4 term scale while
# each route's q_in moves about 2.3e-11 (impl) / 1.8e-11 (ref) between the
# two roots.  Those default-root values are recorded and reported as the
# problem's conditioning (test_vf2_root_conditioning_med1_zf), never judged
# against the method-error allowance.
ROOT_MED1_ZF = 0.01043509701943956
ROOT_MED1_RF = 0.01244472518153486
ROOT_MED1_ZF_OPEN = 0.010419049092754292
ROOT_MED2_ZF = [0.0015383017853720965, 0.009229810712232578]
_ROOT_PIN_TOL = 1e-9           # fresh dynamic root vs the pin (relative)
_COND_DEV_ENV = 2e-10          # default-root source_inlet deviation, D4 scale
_COND_SENS_ENV = 5e-10         # per-route movement between the two roots

# Worst value over its own tolerance (the VF12 ratios), and the worst raw
# deviation beside it (reported at the bottom).
_WORST: dict[str, float] = {}
_RAW: dict[str, float] = {}
# Default-root conditioning measurements of test_vf2_root_conditioning_*
# (reported, asserted only against the generous envelopes above).
_CONDITIONING: dict[str, float] = {}


def _record(name: str, value: float, tol: float | None = None):
    """Record a worst raw value, and its ratio over `tol` when one is given."""
    value = float(value)
    _RAW[name] = max(_RAW.get(name, 0.0), value)
    if tol is not None:
        _WORST[name] = max(_WORST.get(name, 0.0), value/tol)

MED1 = dict(D=1.3, v=2.0e5, sigma_a=0.01, nu_sigma_f=0.0125, u=40.)
PRE1 = [{'beta': 0.0065, 'lambda': 0.08}]
L1, TAU1, R1 = 80., 3., 0.9

ANE90 = dict(D=0.33, v=1.7549e5, sigma_a=0.01,
             nu_sigma_f=1.0077448749802834e-2, u=50.)
ANE90_PRE = [{'beta': 0.0065, 'lambda': 0.1}]
ANE90_L, ANE90_TAU, ANE90_R = 300., 8., 1.0

_CRIT: dict = {}


def _lr(bc):
    return dict(left=bc[0], right=bc[1])


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    den = np.abs(b).max()
    if den == 0.:
        return float(np.abs(a).max())
    return float(np.abs(a-b).max()/den)


def _critical(med, pre, L, tau, r, bc):
    key = (repr(sorted(med.items())), repr(pre), L, tau, r, bc)
    if key not in _CRIT:
        guess = flowing.critical_sigma_a(med, pre, L, tau, r, **_lr(bc))
        guess = guess if np.isscalar(guess) else 1.0
        dyn = pe.critical(med, pre, L, tau, r, bc, guess=guess, rel=1e-6)
        pinned = (_CRIT_PINS.get((L, tau, r, bc))
                  if med == MED1 and pre == PRE1 else None)
        if pinned is not None:
            assert abs(dyn/pinned - 1.) <= _ROOT_PIN_TOL, (
                f'fresh dynamic root {dyn!r} disagrees with the pinned '
                f'literal {pinned!r} by more than {_ROOT_PIN_TOL:.0e} '
                'relative (REV-4bd9d92-02): the comparison point moved')
            dyn = pinned
        _CRIT[key] = dyn
    return _CRIT[key]


_CRIT_PINS = {(L1, TAU1, R1, ZF): ROOT_MED1_ZF,
              (L1, TAU1, R1, RF): ROOT_MED1_RF,
              (L1, None, 1.0, ZF): ROOT_MED1_ZF_OPEN}


def _slab(med, pre, L, tau, r, bc):
    sa = _critical(med, pre, L, tau, r, bc)
    m = dict(med, sigma_a=sa)
    return m, sa, pe.Slab(m, pre, L, tau, r, bc)


def _compare(r, ex, sl, n, L, du, u, tol=VF2_TOL_FIELDS):
    """Compare implementation dict r with independent reference ex.

    Fields (cell averages and point values of every phi_g and C_i) are held
    to `tol` (the card's 1e-9).  The two source components use the owner's
    amended allowances; source_inlet is judged on the D4 term scale
    max(|q_in_ref|, |du|/u max|C0|) with its raw relative value recorded
    beside the check (_RAW['VF2_source_inlet_raw']), and every check is
    also recorded as a ratio over its own allowance for the VF12 report.
    """
    e = np.linspace(0., L, n+1)
    cav = ex['cells'](e)
    G = 1 if r['phi'].ndim == 1 else r['phi'].shape[0]
    C = len(r['C'])
    devs = []
    # cell averages
    if G == 1:
        devs += [_rel(r['phi'], cav[0]), _rel(r['C'][0], cav[2])]
    else:
        devs += [_rel(r['phi'][g], cav[2*g]) for g in range(G)]
        devs += [_rel(r['C'][i], cav[2*G+i]) for i in range(C)]
    # point values, each against its component's own cell-average maximum
    pts = ex['at'](r['x'])
    if G == 1:
        devs += [np.abs(r['phi_x']-pts[0]).max()/np.abs(cav[0]).max(),
                 np.abs(r['C_x'][0]-pts[2]).max()/np.abs(cav[2]).max()]
    else:
        for g in range(G):
            devs.append(np.abs(r['phi_x'][g]-pts[2*g]).max()
                        / np.abs(cav[2*g]).max())
        for i in range(C):
            devs.append(np.abs(r['C_x'][i]-pts[2*G+i]).max()
                        / np.abs(cav[2*G+i]).max())
    worst = max(devs)
    _record('VF2_fields', worst, tol)
    assert worst <= tol, f'VF2 fields rel={worst:.2e} > {tol:.0e}'
    # source_c (owner amendment 2026-10-26: 3e-11)
    q, sc = ex['source_cells'](e)
    sc_dev = max(_rel(r['source_c'][i], sc[i]) for i in range(C))
    _record('VF2_source_c', sc_dev, VF2_TOL_SOURCE_C)
    assert sc_dev <= VF2_TOL_SOURCE_C, (
        f'VF2 source_c rel={sc_dev:.2e} > {VF2_TOL_SOURCE_C:.0e} '
        '(owner amendment 2026-10-26)')
    # source_inlet: absolute against the D4 term scale, and record the raw
    # relative value beside the check (owner decisions 2026-10-25/26).
    qin_impl = np.asarray(r['source_inlet'], dtype=complex)
    qin_ref = np.asarray(ex['source_inlet'], dtype=complex)
    z0 = sl.steady_points([0., L])
    C0_face = z0[2*G:2*G+C]
    scale_C0 = np.abs(C0_face).max()
    qin_scale = max(np.abs(qin_ref).max(), abs(du/u)*scale_C0)
    qin_diff = np.abs(qin_impl-qin_ref).max()
    qin_rel = qin_diff/qin_scale if qin_scale else qin_diff
    # REV-87fffdd-08 (nit 1): the raw relative value is |diff| / |q_in_ref|max,
    # independent of the D4 term scale; the scaled value is kept under the
    # 'VF2_source_inlet' name.  A zero denominator with a zero numerator is
    # 0.0, with a nonzero one infinity.
    ref_max = float(np.abs(qin_ref).max())
    if ref_max == 0.:
        raw_rel = 0.0 if qin_diff == 0. else float('inf')
    else:
        raw_rel = float(qin_diff/ref_max)
    _record('VF2_source_inlet_raw', raw_rel)
    _record('VF2_source_inlet', qin_rel, VF2_TOL_SOURCE_INLET)
    assert qin_diff <= VF2_TOL_SOURCE_INLET*qin_scale, (
        f'VF2 source_inlet rel={qin_rel:.2e} > '
        f'{VF2_TOL_SOURCE_INLET:.0e} of the D4 term scale '
        '(owner amendments 2026-10-25, 2026-10-26)')


def _call(med, pre, L, tau, r, bc, omega, forcing, k, velocity_form, loop_transit, n=40):
    m = mesh.slab_1d(L, n)
    x = np.array([0., L/3., L])
    r = flowing.propagating_reference_cell_averages(
        med, pre, m, omega, tau, r, forcing, k=k, x=x, sigma_a=med['sigma_a'],
        **_lr(bc), velocity_form=velocity_form, loop_transit=loop_transit)
    r['x'] = x
    return r


# -------------------------------------------------------------------- VF2

@pytest.mark.parametrize('bc, omega, k', [
    (ZF, 0.5, 'omega/u'), (ZF, 0.5, 0.), (ZF, 0.5, 0.031),
    (ZF, 3.0, 'omega/u'), (ZF, 3.0, 0.), (ZF, 3.0, 0.031),
    (RF, 0.5, 'omega/u'), (RF, 0.5, 0.), (RF, 0.5, 0.031),
    (RF, 3.0, 'omega/u'), (RF, 3.0, 0.), (RF, 3.0, 0.031),
])
def test_vf2_med1_pre1(bc, omega, k):
    """VF2 on MED1/PRE1: all four combinations (card product, REV-87fffdd-08
    nit 4: faces x omega x k completed to the full 2 x 2 x 3 = 12 cells)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, bc)
    k = omega/MED1['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        for lt in ('unmodulated', 'modulated'):
            r = _call(med, PRE1, L1, TAU1, R1, bc, omega, {'u': du}, k, vf, lt)
            ex = sl.propagating(omega, {'u': du}, k=k,
                                velocity_form=vf, loop_transit=lt)
            _compare(r, ex, sl, 40, L1, du, MED1['u'])


@pytest.mark.parametrize('omega, k', [
    (0.1, 'omega/u'), (0.1, 0.), (0.1, 0.031),
    (1.0, 'omega/u'), (1.0, 0.), (1.0, 0.031),
    (5.0, 'omega/u'), (5.0, 0.), (5.0, 0.031),
])
def test_vf2_ane90(omega, k):
    """VF2 on the ANE 90 slab: zero_flux, all four combinations (the card's
    full 3 x 3 k-product, REV-87fffdd-08 nit 4)."""
    med = dict(ANE90, sigma_a=ANE90['sigma_a'])
    sl = pe.Slab(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF)
    k = omega/ANE90['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        for lt in ('unmodulated', 'modulated'):
            r = _call(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF,
                      omega, {'u': du}, k, vf, lt)
            ex = sl.propagating(omega, {'u': du}, k=k,
                                velocity_form=vf, loop_transit=lt)
            _compare(r, ex, sl, 40, ANE90_L, du, ANE90['u'])


@pytest.mark.parametrize('omega, k', [
    (0.5, 'omega/u'), (0.5, 0.), (0.5, 0.031),
    (3.0, 'omega/u'), (3.0, 0.), (3.0, 0.031),
])
def test_vf2_open_inlet_unmodulated(omega, k):
    """Open inlet, unmodulated, both forms: 1e-9 agreement and tiny q_in
    (the card's open-inlet row: 6 (omega, k) cells, REV-87fffdd-08 nit 4)."""
    med, sa, sl = _slab(MED1, PRE1, L1, None, 1.0, ZF)
    k = omega/MED1['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        r = _call(med, PRE1, L1, None, 1.0, ZF, omega, {'u': du}, k, vf, 'unmodulated')
        ex = sl.propagating(omega, {'u': du}, k=k, velocity_form=vf,
                            loop_transit='unmodulated')
        _compare(r, ex, sl, 40, L1, du, MED1['u'])
        # Unchanged 1e-12 bound of |du|/u max|C0| (the owner's amendments
        # were not needed here: the measured value is 0.0 at the supplied
        # root and exactly zero on the default path, see below).
        bound = VF2_TOL_OPEN_INLET*(du/MED1['u']) \
            * np.abs(sl.steady_points([L1])[2]).max()
        val = np.abs(r['source_inlet']).max()
        _record('VF2_open_inlet', val, bound)
        assert val <= bound


@pytest.mark.parametrize('bc', [ZF, RF, ('zero_flux', 'reflecting')])
@pytest.mark.parametrize('omega, k', [
    (0.5, 'omega/u'), (0.5, 0.), (0.5, 0.031),
    (3.0, 'omega/u'), (3.0, 0.), (3.0, 0.031),
])
def test_vf2_open_inlet_default_path_exact_zero(bc, omega, k):
    """Open inlet on the DEFAULT sigma_a=None path (REV-4bd9d92-02, the
    defect of REV-f64318e-02): an open inlet has no loop, so the
    conservative q_in branch must not contribute at all and the
    implementation returns source_inlet exactly 0.0, not merely below the
    1e-12 bound.  On the tree before 851399e this call returned 2.1e-17
    from the closed-form branch, so an exact-zero assertion kills that
    regression; the supplied-sigma_a path of
    test_vf2_open_inlet_unmodulated does not (there the same 0.0 holds,
    but only the default path carried the defect)."""
    k = omega/MED1['u'] if k == 'omega/u' else float(k)
    for vf in ('advective', 'conservative'):
        r = flowing.propagating_reference_cell_averages(
            dict(MED1, sigma_a=ROOT_MED1_ZF_OPEN), PRE1,
            mesh.slab_1d(L1, 40), omega, None, 1.0, {'u': 0.8}, k=k,
            **_lr(bc), velocity_form=vf, loop_transit='unmodulated')
        qi = np.asarray(r['source_inlet'], dtype=complex)
        assert np.all(qi == 0.), (
            f'open inlet, default path, {vf}: source_inlet={qi!r} is not '
            'exactly zero (REV-f64318e-02)')


@pytest.mark.parametrize('omega, k', [
    (2.5, 'omega/u'), (2.5, 0.), (2.5, 0.031),
])
def test_vf2_med2_two_groups(omega, k):
    """VF2 on MED2/PRE2: two groups, two families, zero_flux.  The root is
    the pinned literal vector (REV-4bd9d92-02); the fresh scan must agree
    within _ROOT_PIN_TOL relative."""
    sa_vec = flowing.critical_sigma_a(MED2, PRE2, L2, TAU2, R2,
                                      left='zero_flux', right='zero_flux')
    fresh = list(sa_vec[1])
    for g, (f_val, pinned) in enumerate(zip(fresh, ROOT_MED2_ZF)):
        assert abs(float(f_val)/pinned - 1.) <= _ROOT_PIN_TOL, (
            f'MED2 group {g}: fresh scan root {f_val!r} disagrees with the '
            f'pinned literal {pinned!r} by more than {_ROOT_PIN_TOL:.0e} '
            'relative (REV-4bd9d92-02)')
    med = dict(MED2, sigma_a=list(ROOT_MED2_ZF))
    sl = pe.Slab(med, PRE2, L2, TAU2, R2, ZF)
    k = omega/med['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        for lt in ('unmodulated', 'modulated'):
            r = _call(med, PRE2, L2, TAU2, R2, ZF, omega, {'u': du}, k, vf, lt)
            ex = sl.propagating(omega, {'u': du}, k=k,
                                velocity_form=vf, loop_transit=lt)
            _compare(r, ex, sl, 40, L2, du, med['u'])


def _vf2_inlet_and_c(impl_medium, omega, k, vf, lt, sl):
    """One (omega, k, form, transit) evaluation of source_inlet (D4-scaled
    deviation of the two routes) and source_c (per-route movement against
    the pinned-root reference denominators), used only by the conditioning
    report."""
    r = _call(impl_medium, PRE1, L1, TAU1, R1, ZF, omega, {'u': 0.8}, k,
              vf, lt)
    ex = sl.propagating(omega, {'u': 0.8}, k=k, velocity_form=vf,
                        loop_transit=lt)
    qi = np.asarray(r['source_inlet'], dtype=complex)
    qr = np.asarray(ex['source_inlet'], dtype=complex)
    z0 = sl.steady_points([0., L1])
    scale = max(np.abs(qr).max(),
                abs(0.8/MED1['u'])*np.abs(z0[2:3]).max())
    e = np.linspace(0., L1, 41)
    _, sc = ex['source_cells'](e)
    return (float(np.abs(qi-qr).max()/scale), qi, qr, scale,
            [np.asarray(r['source_c'][i], dtype=complex) for i in
             range(len(PRE1))], [np.asarray(sc[i], dtype=complex)
                                 for i in range(len(PRE1))])


def test_vf2_root_conditioning_med1_zf():
    """REV-4bd9d92-02 (owner ruling 2026-10-26): VF2 judges the two routes
    at the pinned supplied root, where the source_inlet agreement is
    3.3e-13 of the D4 term scale (asserted by the VF2 tests).  This test
    measures, for the MED1/PRE1 zero_flux loop medium, the SAME comparison
    at the default (msrnoise scan) root — 4.6e-14 (relative) above the pin —
    and the per-route movement of q_in and source_c between the two roots.
    These are the conditioning of the ill-scaled near-critical harmonic
    problem (q_in ~ 1/(sigma_a - sigma_crit) sensitivity class), NOT a
    method error: they are asserted only against the generous envelopes
    _COND_DEV_ENV and _COND_SENS_ENV and reported for the record."""
    pinned = ROOT_MED1_ZF
    scan = float(flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1,
                                          left='zero_flux',
                                          right='zero_flux'))
    gap = abs(scan/pinned - 1.)
    _CONDITIONING['gap_rel'] = gap
    assert gap <= 1e-12, f'scan {scan!r} vs pin {pinned!r}: gap {gap:.2e}'
    dev_scan = sens_qi_impl = sens_qi_ref = 0.0
    sens_sc_impl = sens_sc_ref = 0.0
    for omega in (0.5, 3.0):
        for kk in ('omega/u', 0., 0.031):
            k = omega/MED1['u'] if kk == 'omega/u' else float(kk)
            for vf in ('conservative', 'advective'):
                for lt in ('unmodulated', 'modulated'):
                    d_p, qi_p, qr_p, scale_p, scp_i, scp_r = _vf2_inlet_and_c(
                        dict(MED1, sigma_a=pinned), omega, k, vf, lt,
                        _slab(MED1, PRE1, L1, TAU1, R1, ZF)[2])
                    d_s, qi_s, qr_s, scale_s, scs_i, scs_r = _vf2_inlet_and_c(
                        dict(MED1, sigma_a=scan), omega, k, vf, lt,
                        pe.Slab(dict(MED1, sigma_a=scan), PRE1, L1, TAU1,
                                R1, ZF))
                    dev_scan = max(dev_scan, d_s)
                    sens_qi_impl = max(sens_qi_impl,
                                       float(np.abs(qi_s-qi_p).max()/scale_p))
                    sens_qi_ref = max(sens_qi_ref,
                                      float(np.abs(qr_s-qr_p).max()/scale_p))
                    sens_sc_impl = max(
                        sens_sc_impl,
                        max(float(np.abs(scs_i[i]-scp_i[i]).max()
                                  / np.abs(scp_r[i]).max())
                            for i in range(len(PRE1))))
                    sens_sc_ref = max(
                        sens_sc_ref,
                        max(float(np.abs(scs_r[i]-scp_r[i]).max()
                                  / np.abs(scp_r[i]).max())
                            for i in range(len(PRE1))))
    _CONDITIONING['dev_at_scan'] = dev_scan
    _CONDITIONING['sens_q_in_impl'] = sens_qi_impl
    _CONDITIONING['sens_q_in_ref'] = sens_qi_ref
    _CONDITIONING['sens_source_c_impl'] = sens_sc_impl
    _CONDITIONING['sens_source_c_ref'] = sens_sc_ref
    print(f'VF2 conditioning MED1 ZF: gap={gap:.3e} dev@scan={dev_scan:.3e} '
          f'sens q_in impl={sens_qi_impl:.3e} ref={sens_qi_ref:.3e}; '
          f'sens source_c impl={sens_sc_impl:.3e} ref={sens_sc_ref:.3e}')
    assert dev_scan <= _COND_DEV_ENV, (
        f'default-root source_inlet deviation {dev_scan:.2e} exceeds the '
        f'conditioning envelope {_COND_DEV_ENV:.0e}: either the scan root '
        'moved closer to the pin (then this is real method error and the '
        'ruling must be revisited) or numerics regressed')
    for name, val in (('q_in impl', sens_qi_impl), ('q_in ref', sens_qi_ref),
                      ('source_c impl', sens_sc_impl),
                      ('source_c ref', sens_sc_ref)):
        assert val <= _COND_SENS_ENV, (
            f'{name} root-movement sensitivity {val:.2e} exceeds the '
            f'conditioning envelope {_COND_SENS_ENV:.0e}')


# -------------------------------------------------------------------- VF5

def _vf5_rel(med, pre, L, tau, r, bc, omega=1.0, du=0.8):
    """Max relative difference of (A, mod) and (P, mod) at k = 0: every
    phi_g, C_i, phi_x, C_x and source_inlet (D6)."""
    ra = _call(med, pre, L, tau, r, bc, omega, {'u': du}, 0.,
               'advective', 'modulated')
    rp = _call(med, pre, L, tau, r, bc, omega, {'u': du}, 0.,
               'conservative', 'modulated')
    G = 1 if ra['phi'].ndim == 1 else ra['phi'].shape[0]
    vals = ([_rel(ra['phi'], rp['phi'])] if G == 1 else
            [_rel(ra['phi'][g], rp['phi'][g]) for g in range(G)])
    vals += [_rel(ra['C'][i], rp['C'][i]) for i in range(len(ra['C']))]
    vals += [_rel(ra['phi_x'], rp['phi_x']), _rel(ra['C_x'], rp['C_x']),
             _rel(ra['source_inlet'], rp['source_inlet'])]
    return max(vals)


def _vf5_case(which):
    """(med, pre, L, tau, r, bc) of a VF2 medium at its critical sigma_a."""
    if which == 'MED1/PRE1':
        med, _, _ = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
        return med, PRE1, L1, TAU1, R1, ZF
    if which == 'ANE90':
        return (dict(ANE90, sigma_a=ANE90['sigma_a']), ANE90_PRE, ANE90_L,
                ANE90_TAU, ANE90_R, ZF)
    sa_vec = flowing.critical_sigma_a(MED2, PRE2, L2, TAU2, R2,
                                      left='zero_flux', right='zero_flux')
    return (dict(MED2, sigma_a=list(sa_vec[1])), PRE2, L2, TAU2, R2, ZF)


@pytest.mark.parametrize('which', ['MED1/PRE1', 'ANE90', 'MED2/PRE2'])
def test_vf5_modulated_forms_agree_at_k_zero(which):
    """(A,mod) and (P,mod) agree within 1e-13 at k = 0, omega = 1 rad/s, on
    every VF2 medium (MED1/PRE1; ANE 90; MED2/PRE2, the 2-G medium, every
    group and family: REV-87fffdd-04)."""
    med, pre, L, tau, r, bc = _vf5_case(which)
    rel = _vf5_rel(med, pre, L, tau, r, bc)
    _record('VF5', rel, 1e-13)
    assert rel <= 1e-13, f'VF5 {which} modulated k=0 rel={rel:.2e}'


def test_vf5_unmodulated_forms_differ_on_ane90():
    """(A,unmod) and (P,unmod) differ by > 1e-3 in phi on the ANE 90 slab."""
    med = dict(ANE90, sigma_a=ANE90['sigma_a'])
    ra = _call(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF,
               1.0, {'u': 0.8}, 0., 'advective', 'unmodulated')
    rp = _call(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF,
               1.0, {'u': 0.8}, 0., 'conservative', 'unmodulated')
    assert _rel(ra['phi'], rp['phi']) > 1e-3


# -------------------------------------------------------------------- VF10

# Two-region slab for the multi-region reference case below: a 50 cm break
# aligned with mesh.slab_1d(80, 40) cells (2 cm), one common salt speed.
MED1B = dict(D=0.8, v=1.6e5, sigma_a=0.008, nu_sigma_f=0.0095, u=40.)
XSPLIT = 50.


def test_vf10_refusals():
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    m = mesh.slab_1d(L1, 20)

    def base(**kw):
        d = dict(medium=med, precursors=PRE1, mesh=m, omega=1.0,
                 loop_time_s=TAU1, return_fraction=R1, forcing={'u': 0.8},
                 k=0.031, sigma_a=sa, left='zero_flux', right='zero_flux')
        d.update(kw)
        return d

    with pytest.raises(ValueError, match='velocity_form'):
        flowing.propagating_reference_cell_averages(**base(velocity_form='unknown'))

    with pytest.raises(ValueError, match='loop_transit'):
        flowing.propagating_reference_cell_averages(**base(loop_transit='unknown'))

    with pytest.raises(ValueError, match='loop_transit.*modulated.*loop'):
        flowing.propagating_reference_cell_averages(
            **base(loop_time_s=None, loop_transit='modulated'))

    with pytest.raises(ValueError, match='nonzero velocity amplitude'):
        flowing.propagating_reference_cell_averages(
            **base(forcing={'sigma_a': 1e-4}, velocity_form='conservative'))

    # source_inlet wrong length / non-finite
    src_n = np.zeros((1, m.n_cells), dtype=complex)
    src_c = [np.zeros(m.n_cells, dtype=complex)]
    with pytest.raises(ValueError, match='source_inlet.*shape'):
        flowing.solve_coupled(m, med, PRE1, 1.0, src_n, src_c, source_inlet=[0., 0.])
    with pytest.raises(ValueError, match='source_inlet.*finite'):
        flowing.solve_coupled(m, med, PRE1, 1.0, src_n, src_c, source_inlet=[np.inf])

    # uinf still refuses a velocity key (its signature uses loop_length and
    # nu_sigma_f_factor, not loop_time_s and sigma_a)
    with pytest.raises(ValueError, match='u'):
        uinf.propagating_reference_cell_averages(
            med, PRE1, m, 1.0, None, {'u': 0.8},
            k=0.031, nu_sigma_f_factor=1.0, left='zero_flux', right='zero_flux')


def test_vf10_generator_refusals():
    """VF10 (REV-87fffdd-03): velocity_forcing_fv's own refusals."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    m = mesh.slab_1d(L1, 40)
    steady = sl.steady_cells(_edges(m))
    base = dict(mesh=m, phi0=steady[0], C0=steady[2][None, :], delta_u=0.8,
                precursors=PRE1, u=MED1['u'], nu_sigma_f=MED1['nu_sigma_f'],
                k=0.031, omega=0.5, loop_time_s=TAU1, return_fraction=R1)
    with pytest.raises(ValueError, match='velocity_form'):
        perturbations.velocity_forcing_fv(**dict(base, velocity_form='unknown'))
    with pytest.raises(ValueError, match='loop_transit'):
        perturbations.velocity_forcing_fv(**dict(base, loop_transit='unknown'))
    with pytest.raises(ValueError, match='loop_transit.*modulated.*loop'):
        perturbations.velocity_forcing_fv(
            **dict(base, loop_time_s=None, loop_transit='modulated'))
    for vf, lt in (('conservative', 'unmodulated'),
                   ('advective', 'modulated'),
                   ('conservative', 'modulated')):
        with pytest.raises(ValueError, match='nonzero velocity amplitude'):
            perturbations.velocity_forcing_fv(
                **dict(base, delta_u=0., velocity_form=vf, loop_transit=lt))
    with pytest.raises(ValueError, match='k must be finite'):
        perturbations.velocity_forcing_fv(**dict(base, k=np.inf))
    with pytest.raises(ValueError, match='omega must be finite'):
        perturbations.velocity_forcing_fv(**dict(base, omega=np.nan))
    # The default path with delta_u = 0 stays a legitimate zero forcing.
    b_n, b_C, q_in = perturbations.velocity_forcing_fv(**dict(base, delta_u=0.))
    assert not np.any(b_n) and not np.any(b_C) and not np.any(q_in)


def test_vf10_arrays_solve_matches_solve_coupled():
    """VF10 (REV-87fffdd-03): solve_coupled_arrays takes source_inlet and
    returns the bytes of solve_coupled, on a gapped (non-uniform) mesh so a
    folding with dx_(n-1) on one of the two routes would show (M10)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    m = _gapped_mesh(L1, 32)
    edges = _edges(m)
    steady = sl.steady_cells(edges)
    phi0, C0 = steady[0], steady[2][None, :]
    omega, du = 2.0, 0.8
    k = omega/MED1['u']
    for vf, lt in (('advective', 'unmodulated'), ('conservative', 'unmodulated'),
                   ('advective', 'modulated'), ('conservative', 'modulated')):
        b_n, b_C, q_in = perturbations.velocity_forcing_fv(
            m, phi0, C0, du, PRE1, MED1['u'], MED1['nu_sigma_f'],
            k=k, omega=omega, loop_time_s=TAU1, return_fraction=R1,
            velocity_form=vf, loop_transit=lt)
        a = flowing.solve_coupled(
            m, med, PRE1, omega, TAU1, R1, source_n=b_n[0],
            source_c=list(b_C), source_inlet=q_in,
            left='zero_flux', right='zero_flux')
        b = flowing.solve_coupled_arrays(
            m, med['D'], med['v'], med['sigma_a'], med['nu_sigma_f'],
            med['u'], PRE1, omega=omega, loop_time_s=TAU1,
            loop_transfer_ratio=R1, source_n=b_n[0], source_c=list(b_C),
            source_inlet=q_in, left='zero_flux', right='zero_flux', groups=1)
        assert np.array_equal(a[0], b[0]), f'{vf}/{lt}: phi differs'
        assert np.array_equal(a[1][0], b[1][0]), f'{vf}/{lt}: C differs'


@pytest.mark.parametrize('name', ['solve_coupled', 'solve_coupled_arrays',
                                  'steady_source_cell_averages'])
def test_vf10_source_inlet_keyword_only(name):
    """VF10 (REV-f64318e-03, REV-002171d-01): source_inlet is keyword-only
    on the three solves that take it, so a positional argument cannot land
    on it (mutant K1: the `*,` before source_inlet removed)."""
    param = inspect.signature(getattr(flowing, name)).parameters['source_inlet']
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
        f'{name}: source_inlet is {param.kind}, not KEYWORD_ONLY')
    assert param.default is None, f'{name}: source_inlet default is not None'


def test_vf10_multiregion_non_default():
    """VF10 (REV-87fffdd-03): a two-region slab with the non-default
    (conservative, modulated) options, against the multi-region reference
    (Regions: the (P) interior term, the D4 inlet term, the D5 loop term).

    The critical scale comes from the reference's own single-shooting det
    (its own expm product); the implementation checks it independently and
    the response is compared cell by cell and at five points."""
    regs = [dict(x0=0., x1=XSPLIT, medium=MED1),
            dict(x0=XSPLIT, x1=L1, medium=MED1B)]
    parts = [(0., XSPLIT, MED1), (XSPLIT, L1, MED1B)]
    guess = flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1, regions=regs,
                                     left='zero_flux', right='zero_flux')
    # With `regions` the scan returns the root medium's absolute sigma_a;
    # the reference's critical_regions takes the common factor instead.
    f = pe.critical_regions(parts, PRE1, TAU1, R1, ZF,
                            guess=float(guess)/MED1['sigma_a'], rel=1e-6)
    sa = [MED1['sigma_a']*f]
    rg = pe.Regions([(0., XSPLIT, dict(MED1, sigma_a=MED1['sigma_a']*f)),
                     (XSPLIT, L1, dict(MED1B, sigma_a=MED1B['sigma_a']*f))],
                    PRE1, TAU1, R1, ZF)
    m = mesh.slab_1d(L1, 40)
    omega, du = 1.3, 0.8
    k = omega/MED1['u']
    x = [0., 13.7, XSPLIT, 63.1, L1]
    r = flowing.propagating_reference_cell_averages(
        MED1, PRE1, m, omega, TAU1, R1, {'u': du}, k=k, regions=regs,
        sigma_a=sa, x=x, velocity_form='conservative',
        loop_transit='modulated', left='zero_flux', right='zero_flux')
    r['x'] = x
    ex = rg.propagating(omega, {'u': du}, k=k, velocity_form='conservative',
                        loop_transit='modulated')
    _compare(r, ex, rg, 40, L1, du, MED1['u'])


# -------------------------------------------------------------------- VF3

def _qin_by_quadrature(sl, r_impl, omega, k, du, velocity_form):
    """D5 loop-ODE quadrature check for the modulated combinations."""
    dC_L = np.asarray(r_impl['C_x'], dtype=complex)[:, -1]
    return pe.loop_inlet_quadrature(sl, dC_L, omega, k, du, velocity_form)


@pytest.mark.parametrize('bc, omega, k', [
    (ZF, 0.5, 'omega/u'), (ZF, 0.5, 0.), (ZF, 3.0, 'omega/u'),
    (RF, 0.5, 'omega/u'), (RF, 3.0, 0.),
])
def test_vf3_med1_loop_quadrature(bc, omega, k):
    """VF3: modulated source_inlet matches the loop-ODE quadrature (D5)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, bc)
    k = omega/MED1['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        r = _call(med, PRE1, L1, TAU1, R1, bc, omega, {'u': du}, k, vf, 'modulated')
        q_quad = _qin_by_quadrature(sl, r, omega, k, du, vf)
        qin_impl = np.asarray(r['source_inlet'], dtype=complex)
        z0 = sl.steady_points([0., L1])
        scale_C0 = np.abs(z0[2:3]).max()
        scale = max(np.abs(q_quad).max(), abs(du/MED1['u'])*scale_C0)
        rel = np.abs(qin_impl-q_quad).max()/scale
        _record('VF3', rel, 1e-10)
        assert rel <= 1e-10, f'VF3 rel={rel:.2e}'


@pytest.mark.parametrize('omega, k', [
    (0.1, 'omega/u'), (0.1, 0.), (0.1, 0.031),
    (1.0, 'omega/u'), (1.0, 0.), (1.0, 0.031),
    (5.0, 'omega/u'), (5.0, 0.),
])
def test_vf3_ane90_loop_quadrature(omega, k):
    """VF3: modulated source_inlet matches the loop-ODE quadrature (D5)."""
    med = dict(ANE90, sigma_a=ANE90['sigma_a'])
    sl = pe.Slab(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF)
    k = omega/ANE90['u'] if k == 'omega/u' else float(k)
    du = 0.8
    for vf in ('advective', 'conservative'):
        r = _call(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF,
                  omega, {'u': du}, k, vf, 'modulated')
        q_quad = _qin_by_quadrature(sl, r, omega, k, du, vf)
        qin_impl = np.asarray(r['source_inlet'], dtype=complex)
        z0 = sl.steady_points([0., ANE90_L])
        scale_C0 = np.abs(z0[2:3]).max()
        scale = max(np.abs(q_quad).max(), abs(du/ANE90['u'])*scale_C0)
        rel = np.abs(qin_impl-q_quad).max()/scale
        _record('VF3', rel, 1e-10)
        assert rel <= 1e-10, f'VF3 rel={rel:.2e}'


# -------------------------------------------------------------------- VF4

MED2 = dict(D=[1.4, 0.9], v=[1.5e7, 3.0e5], sigma_a=[2.0e-3, 1.2e-2],
            nu_sigma_f=[1.5e-3, 1.9e-2], u=25.0, scatter=[[0., 0.], [1.1e-2, 0.]],
            chi_prompt=[0.97, 0.03])
PRE2 = [{'beta': [3.0e-3, 2.5e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]},
        {'beta': [1.0e-3, 1.5e-3], 'lambda': 0.6, 'chi': [1.0, 0.0]}]
L2, TAU2, R2 = 50., 4., 0.8


def _critical_factor(med, pre, L, tau, r, bc):
    """critical_sigma_a at fixed medium; returns the factor for multigroup."""
    out = flowing.critical_sigma_a(med, pre, L, tau, r, left=bc[0], right=bc[1])
    if isinstance(out, tuple):
        return float(out[0])
    return float(out)


def _static_worth(med, pre, L, tau, r, bc, x, omega, k, du_forcing, sigma_forcing,
                  loop_time_fixed=True):
    """R0 per group from two propagating responses (D10)."""
    m = mesh.slab_1d(L, 10)
    # Common critical sigma_a for the base speed u
    sa = flowing.critical_sigma_a(med, pre, L, tau, r, left=bc[0], right=bc[1])
    if isinstance(sa, tuple):
        sa = list(sa[1])
    medium = dict(med, sigma_a=sa)
    # Responses at omega and 2*omega
    R = []
    for w in (omega, 2*omega):
        r_u = flowing.propagating_reference_cell_averages(
            medium, pre, m, w, tau, r, du_forcing, k=k, x=[x], sigma_a=sa,
            left=bc[0], right=bc[1], velocity_form='advective',
            loop_transit='unmodulated' if loop_time_fixed else 'modulated')
        r_s = flowing.propagating_reference_cell_averages(
            medium, pre, m, w, tau, r, sigma_forcing, k=k, x=[x], sigma_a=sa,
            left=bc[0], right=bc[1], velocity_form='advective',
            loop_transit='unmodulated' if loop_time_fixed else 'modulated')
        phi_u = r_u['phi_x'] if r_u['phi_x'].ndim > 1 else r_u['phi_x'][None, :]
        phi_s = r_s['phi_x'] if r_s['phi_x'].ndim > 1 else r_s['phi_x'][None, :]
        R.append(phi_u / phi_s)
    R = np.asarray(R)  # (2, G)
    R0 = R[0].real + (R[0].real - R[1].real)/3.
    return R0


def _static_worth_combo(med, pre, L, tau, r, bc, x, omega, du_forcing, sigma_forcing,
                        velocity_form, loop_transit):
    """R0 per group for one (velocity_form, loop_transit) combination (D10)."""
    m = mesh.slab_1d(L, 10)
    sa = flowing.critical_sigma_a(med, pre, L, tau, r, left=bc[0], right=bc[1])
    if isinstance(sa, tuple):
        sa = list(sa[1])
    medium = dict(med, sigma_a=sa)
    R = []
    for w in (omega, 2*omega):
        r_u = flowing.propagating_reference_cell_averages(
            medium, pre, m, w, tau, r, du_forcing, k=0., x=[x], sigma_a=sa,
            left=bc[0], right=bc[1], velocity_form=velocity_form,
            loop_transit=loop_transit)
        # The absorption response is independent of the velocity options.
        r_s = flowing.propagating_reference_cell_averages(
            medium, pre, m, w, tau, r, sigma_forcing, k=0., x=[x], sigma_a=sa,
            left=bc[0], right=bc[1])
        phi_u = np.asarray(r_u['phi_x'][:, 0] if r_u['phi_x'].ndim > 1
                           else r_u['phi_x'], dtype=complex).ravel()
        phi_s = np.asarray(r_s['phi_x'][:, 0] if r_s['phi_x'].ndim > 1
                           else r_s['phi_x'], dtype=complex).ravel()
        R.append(phi_u / phi_s)
    R = np.asarray(R)  # (2, G)
    R0 = R[0].real + (R[0].real - R[1].real)/3.
    return R0, sa


def _edges(m):
    left = m.cell_centers - m.cell_widths/2
    return np.concatenate([left, [left[-1]+m.cell_widths[-1]]])


# VF9(d): a strongly graded mesh, the widths 1:2:4 repeated and scaled to L.
_GAPPED_BLOCKS = (32, 64, 128)


def _gapped_mesh(L, blocks, pattern=(1., 2., 4.)):
    """Mesh1D of `blocks` repeats of the widths pattern, scaled to length L
    (so dx_0 = L/(7 blocks) and dx_(n-1) = 4 dx_0)."""
    w = np.tile(np.asarray(pattern, float), blocks)
    w = w*(L/w.sum())
    return mesh.Mesh1D(np.cumsum(w)-w/2, w, L)


def _component_errors(sl, fv_phi, fv_C, exact):
    """Relative errors for phi (max over groups) and C (max over families)."""
    if sl.G == 1:
        return _rel(fv_phi, exact[0]), _rel(fv_C[0], exact[2])
    ephi = max(_rel(fv_phi[g], exact[2*g]) for g in range(sl.G))
    eC = max(_rel(fv_C[i], exact[2*sl.G+i]) for i in range(sl.C))
    return ephi, eC


def _fv_solve(sl, med, L, tau, ret, bc, omega, du, k, vf, lt, n):
    """FV solve driven by the implementation's own cell-averaged sources
    (REV-87fffdd-08 nit 3: source_n, source_c and source_inlet all come
    from propagating_reference_cell_averages; the test reference stays the
    comparison target, so a source-form bug in the implementation cannot
    cancel between driver and target)."""
    m = mesh.slab_1d(L, n)
    edges = _edges(m)
    forcing = {'u': du}
    ref = flowing.propagating_reference_cell_averages(
        med, sl.pre, m, omega, tau, ret, forcing, k=k, sigma_a=med['sigma_a'],
        left=bc[0], right=bc[1], velocity_form=vf, loop_transit=lt)
    ex = sl.propagating(omega, forcing, k=k, velocity_form=vf, loop_transit=lt)
    src_n = np.asarray(ref['source_n'])[0] if sl.G == 1 \
        else np.asarray(ref['source_n'])
    fv_phi, fv_C = flowing.solve_coupled(
        m, med, sl.pre, omega, tau, ret, source_n=src_n,
        source_c=list(ref['source_c']), source_inlet=ref['source_inlet'],
        left=bc[0], right=bc[1])
    exact = ex['cells'](edges)
    return fv_phi, fv_C, exact


def test_vf4_static_worth_ane90():
    """VF4: ANE 90 static worth identity, all four combinations."""
    med = dict(ANE90, sigma_a=0.01, nu_sigma_f=1.0077448749802834e-2)
    u, h = med['u'], 1e-4*med['u']
    for vf, lt in (('advective', 'unmodulated'), ('conservative', 'unmodulated'),
                   ('advective', 'modulated'), ('conservative', 'modulated')):
        loop_time_fixed = (lt == 'unmodulated')
        def tau_of(up):
            return ANE90_TAU if loop_time_fixed else ANE90_TAU*u/up
        sa_plus = flowing.critical_sigma_a(dict(med, u=u+h), ANE90_PRE,
                                           ANE90_L, tau_of(u+h), ANE90_R,
                                           left='zero_flux', right='zero_flux')
        sa_minus = flowing.critical_sigma_a(dict(med, u=u-h), ANE90_PRE,
                                            ANE90_L, tau_of(u-h), ANE90_R,
                                            left='zero_flux', right='zero_flux')
        T = -(sa_plus - sa_minus)/(2*h)
        for omega in (1e-4, 2e-4):
            R0, _ = _static_worth_combo(med, ANE90_PRE, ANE90_L, ANE90_TAU,
                                        ANE90_R, ZF, 150., omega,
                                        {'u': 1.0}, {'sigma_a': 1.0}, vf, lt)
            rel = abs(R0[0]-T)/abs(T)
            _record('VF4', rel, 1e-5)
            assert rel <= 1e-5, (vf, lt, omega, R0[0], T, rel)
            print(f'VF4 ANE90 {vf}/{lt} omega={omega}: R0={R0[0]:.6e} T={T:.6e} rel={rel:.2e}')


def test_vf4_static_worth_med2():
    """VF4: MED2/PRE2 static worth identity, all four combinations (per group)."""
    sa_vec = flowing.critical_sigma_a(MED2, PRE2, L2, TAU2, R2,
                                      left='zero_flux', right='zero_flux')
    sa = list(sa_vec[1])
    med = dict(MED2, sigma_a=sa)
    u, h = med['u'], 1e-4*med['u']
    for vf, lt in (('advective', 'unmodulated'), ('conservative', 'unmodulated'),
                   ('advective', 'modulated'), ('conservative', 'modulated')):
        loop_time_fixed = (lt == 'unmodulated')
        def tau_of(up):
            return TAU2 if loop_time_fixed else TAU2*u/up
        f_plus = _critical_factor(dict(med, u=u+h), PRE2, L2, tau_of(u+h), R2, ZF)
        f_minus = _critical_factor(dict(med, u=u-h), PRE2, L2, tau_of(u-h), R2, ZF)
        T = -(f_plus - f_minus)/(2*h)
        for omega in (1e-4, 2e-4):
            R0, _ = _static_worth_combo(med, PRE2, L2, TAU2, R2, ZF, 25.,
                                        omega, {'u': 1.0}, {'sigma_a': list(sa)},
                                        vf, lt)
            for g in range(2):
                rel = abs(R0[g]-T)/abs(T)
                _record('VF4', rel, 1e-5)
                assert rel <= 1e-5, (vf, lt, omega, g, R0[g], T, rel)
            print(f'VF4 MED2 {vf}/{lt} omega={omega}: R0={R0} T={T:.6e} rel={[abs(R0[g]-T)/abs(T) for g in range(2)]}')


# -------------------------------------------------------------------- VF6

@pytest.mark.parametrize('med, sl, omega', [
    (dict(ANE90, sigma_a=ANE90['sigma_a']),
     pe.Slab(dict(ANE90, sigma_a=ANE90['sigma_a']), ANE90_PRE, ANE90_L,
             ANE90_TAU, ANE90_R, ZF), 1.0),
    (_slab(MED1, PRE1, L1, TAU1, R1, ZF)[0],
     _slab(MED1, PRE1, L1, TAU1, R1, ZF)[2], 3.0),
])
@pytest.mark.parametrize('k', ['omega/u', 0., 0.031])
@pytest.mark.parametrize('vf, lt', [
    ('advective', 'unmodulated'), ('conservative', 'unmodulated'),
    ('advective', 'modulated'), ('conservative', 'modulated'),
])
def test_vf6_circuit_balance(med, sl, omega, k, vf, lt):
    """VF6: precursor balance over the circuit (D9).  REV-87fffdd-07: the
    core-side quantities (N_core, int b, dC(L-)) are taken from the
    implementation's own returned C, phi and C_x arrays of
    propagating_reference_cell_averages, not from the test reference, so the
    balance actually closes on the production arrays; V_core and the loop
    quantities stay test-side (the card's independent loop-ODE closed forms).
    Both steady states are unit-production normalized, so the two sides are
    on one scale."""
    if lt == 'modulated' and sl.tau is None:
        pytest.skip('modulated loop requires a loop')
    k = omega/sl.u if k == 'omega/u' else float(k)
    du = 0.8
    n = 40
    m = mesh.slab_1d(sl.L, n)
    dx = m.cell_widths
    r = flowing.propagating_reference_cell_averages(
        med, sl.pre, m, omega, sl.tau, sl.r, {'u': du}, k=k,
        sigma_a=med['sigma_a'], left='zero_flux', right='zero_flux',
        x=[0., sl.L], velocity_form=vf, loop_transit=lt)
    phi = np.atleast_2d(np.asarray(r['phi'], dtype=complex))
    C_resp = np.asarray(r['C'], dtype=complex)
    N_core = (C_resp*dx).sum(axis=1)
    int_b = np.zeros(sl.C, dtype=complex)
    for i in range(sl.C):
        for g in range(sl.G):
            int_b[i] += sl.beta[i, g]*sl.nsf[g]*np.sum(phi[g]*dx)
    V_core = (pe.advective_velocity_work_core(sl, du, k)
              if vf == 'advective' else np.zeros(sl.C, dtype=complex))
    dC_at_L = np.asarray(r['C_x'], dtype=complex)[:, -1]
    loop = pe.loop_response(sl, dC_at_L, omega, k, du, vf, lt)
    N_loop, dF_ell, V_loop = loop[:, 0], loop[:, 2], loop[:, 3]
    lhs = (sl.lam + 1j*omega)*(N_core + N_loop)
    rhs = int_b + V_core + V_loop - (1.0 - sl.r)*dF_ell
    for i in range(sl.C):
        scale = max(abs((sl.lam[i]+1j*omega)*N_core[i]), abs(int_b[i]),
                    abs(V_core[i]+V_loop[i]), abs((1.0-sl.r)*dF_ell[i]), 1e-30)
        rel = abs(lhs[i]-rhs[i])/scale
        _record('VF6', rel, 1e-9)
        assert rel <= 1e-9, f'VF6 {sl.L} {vf}/{lt} k={k} family {i} rel={rel:.2e}'


# -------------------------------------------------------------------- VF7

# The full 24-case grid, in the collection order (and with the node ids) of
# the three stacked parametrize decorators it replaces.
VF7_GRID = [(vf, lt, k, omega)
            for vf, lt in (('advective', 'unmodulated'), ('conservative', 'unmodulated'),
                           ('advective', 'modulated'), ('conservative', 'modulated'))
            for k in ('omega/u', 0.) for omega in (0.1, 1.0, 5.0)]


def _vf7_id(case):
    return '-'.join(str(v) for v in case)


# TASK-20261130-01 P4 (card rule 1): the default leg runs the strength-2
# covering subset (15 of 24), chosen greedily in collection order over the
# factors (vf, lt, k, omega) by scripts/test_trim.py grid-subset; every pair
# of factor levels is still met, omega = 5 rad/s on four cases. The nine
# left out had no unique arc and were the only killer of no frozen-sample
# mutant at base. MSRNOISE_TRIM_FULL=1 runs the whole grid, same node ids.
VF7_LEFT_OUT = ('conservative-unmodulated-0.0-1.0', 'conservative-unmodulated-0.0-5.0',
                'advective-modulated-0.0-1.0', 'advective-modulated-0.0-5.0',
                'conservative-modulated-omega/u-1.0', 'conservative-modulated-omega/u-5.0',
                'conservative-modulated-0.0-0.1', 'conservative-modulated-0.0-1.0',
                'conservative-modulated-0.0-5.0')
assert set(VF7_LEFT_OUT) <= {_vf7_id(c) for c in VF7_GRID}
VF7_CASES = (VF7_GRID if os.environ.get('MSRNOISE_TRIM_FULL') == '1'
             else [c for c in VF7_GRID if _vf7_id(c) not in VF7_LEFT_OUT])


@pytest.mark.parametrize('vf, lt, k, omega', VF7_CASES, ids=[_vf7_id(c) for c in VF7_CASES])
def test_vf7_fv_convergence(omega, k, vf, lt):
    """VF7: solve_coupled driven by exact sources converges >=0.9 order."""
    med = dict(ANE90, sigma_a=ANE90['sigma_a'])
    sl = pe.Slab(med, ANE90_PRE, ANE90_L, ANE90_TAU, ANE90_R, ZF)
    k = omega/med['u'] if k == 'omega/u' else float(k)
    du = 0.8
    n0 = 100*math.ceil(max(500, 600*omega**2)/100)
    errs = {}
    for n in (n0, 2*n0, 4*n0):
        fv_phi, fv_C, exact = _fv_solve(
            sl, med, ANE90_L, ANE90_TAU, ANE90_R, ZF, omega, du, k, vf, lt, n)
        errs[n] = _component_errors(sl, fv_phi, fv_C, exact)
    ns = sorted(errs)
    for i in range(len(ns)-1):
        for comp, label in ((0, 'phi'), (1, 'C')):
            order = math.log2(errs[ns[i]][comp]/errs[ns[i+1]][comp])
            assert order >= 0.9, f'VF7 omega={omega} {label} order={order:.2f}'


# -------------------------------------------------------------------- VF8

@pytest.mark.parametrize('vf, lt', [
    ('advective', 'unmodulated'), ('conservative', 'unmodulated'),
    ('advective', 'modulated'), ('conservative', 'modulated'),
])
def test_vf8_per_cell_expm_order(vf, lt):
    """VF8: steady_source_cell_averages is second-order in phi and C."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    omega, du = 2.0, 0.8
    k = omega/MED1['u']
    errs = {}
    for n in (100, 200, 400, 800):
        m = mesh.slab_1d(L1, n)
        edges = _edges(m)
        r = flowing.propagating_reference_cell_averages(
            med, PRE1, m, omega, TAU1, R1, {'u': du}, k=k,
            sigma_a=med['sigma_a'], left='zero_flux', right='zero_flux',
            velocity_form=vf, loop_transit=lt)
        ex = sl.propagating(omega, {'u': du}, k=k,
                            velocity_form=vf, loop_transit=lt)
        q, sc = ex['source_cells'](edges)
        src_n = q[0] if sl.G == 1 else q
        fv_phi, fv_C = flowing.steady_source_cell_averages(
            med, PRE1, L1, TAU1, R1, m, source_n=src_n, source_c=list(sc),
            source_inlet=r['source_inlet'], omega=omega,
            left='zero_flux', right='zero_flux')
        exact = ex['cells'](edges)
        errs[n] = _component_errors(sl, fv_phi, fv_C, exact)
    ns = sorted(errs)
    for i in range(len(ns)-1):
        for comp, label in ((0, 'phi'), (1, 'C')):
            order = math.log2(errs[ns[i]][comp]/errs[ns[i+1]][comp])
            assert 1.9 <= order <= 2.1, f'VF8 {label} order={order:.2f}'


# -------------------------------------------------------------------- VF9

def test_vf9a_generator_default_matches_velocity_forcing():
    """VF9(a): velocity_forcing_fv (A,unmod) equals velocity_forcing bit for bit."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    m = mesh.slab_1d(L1, 40)
    edges = _edges(m)
    steady = sl.steady_cells(edges)
    phi0, C0_all = steady[0], steady[2]
    C0 = C0_all[None, :]
    omega, du = 0.5, 0.8
    k = omega/MED1['u']
    b_n, b_C, q_in = perturbations.velocity_forcing_fv(
        m, phi0, C0, du, PRE1, MED1['u'], MED1['nu_sigma_f'],
        k=k, omega=omega, loop_time_s=TAU1, return_fraction=R1)
    b_n0, b_C0 = perturbations.velocity_forcing(
        phi0, C0, np.exp(-1j*k*m.cell_centers), du, PRE1,
        MED1['u'], MED1['nu_sigma_f'])
    assert np.array_equal(b_n, b_n0)
    assert np.array_equal(b_C, b_C0)
    assert np.array_equal(q_in, np.zeros_like(q_in))


@pytest.mark.parametrize('k', ['omega/u', 'zero', 'off'])
def test_vf9b_conservative_flux_form(k):
    """VF9(b): cell-0 total b_C + (u/dx_0) q_in equals the D7 flux form.
    REV-87fffdd-06: checked at k = omega/u ('omega/u', where kappa = 0),
    k = 0 ('zero', kappa = omega/u) and off-resonance k = 0.031 ('off',
    |kappa*ell| = 2.22 and |E(kappa)| = 96.8 cm != ell = 120 cm).  At k = omega/u
    the loop kernel degenerates, E(0) = ell, so a generator that used ell
    where it must use E(kappa) survives there and only; the two off-resonant
    values kill that mutant (verifier V1 of the base implementation)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    m = mesh.slab_1d(L1, 40)
    edges = _edges(m)
    steady = sl.steady_cells(edges)
    phi0, C0_all = steady[0], steady[2]
    C0 = C0_all[None, :]
    omega, du = 0.5, 0.8
    k = (omega/MED1['u'] if k == 'omega/u'
         else (0. if k == 'zero' else 0.031))
    for lt in ('unmodulated', 'modulated'):
        b_n, b_C, q_in = perturbations.velocity_forcing_fv(
            m, phi0, C0, du, PRE1, MED1['u'], MED1['nu_sigma_f'],
            k=k, omega=omega, loop_time_s=TAU1, return_fraction=R1,
            velocity_form='conservative', loop_transit=lt)
        total = b_C[0, 0] + (MED1['u']/m.cell_widths[0])*q_in[0]
        xfaces = np.concatenate([m.cell_centers-m.cell_widths/2, [m.length]])
        du_f = du*np.exp(-1j*k*xfaces)
        C0_in = R1*np.exp(-PRE1[0]['lambda']*TAU1)*C0[0, -1]
        if lt == 'unmodulated':
            H_omega = R1*np.exp(-(PRE1[0]['lambda']+1j*omega)*TAU1)
            G_in = H_omega*du_f[-1]*C0[0, -1]
        else:
            lam = PRE1[0]['lambda']
            s = lam+1j*omega
            ell = MED1['u']*TAU1
            kappa = omega/MED1['u'] - k
            E = np.expm1(1j*kappa*ell)/(1j*kappa) if abs(kappa*ell) > 1e-12 else ell
            G_in = (R1*du*(lam/MED1['u']+1j*k)*C0[0, -1]*np.exp(-1j*k*L1)
                    *np.exp(-s*TAU1)*E
                    + du*np.exp(-1j*k*(L1+ell))*C0_in)
        flux_total = -(du_f[1]*C0[0, 0] - G_in)/m.cell_widths[0]
        scale = max(abs(total), abs(flux_total), 1e-30)
        rel = abs(total-flux_total)/scale
        _record('VF9', rel, 1e-12)
        assert rel <= 1e-12, f'VF9b {lt} rel={rel:.2e}'


_VF9C_LADDERS = {
    # REV-87fffdd-06: k = omega/u keeps the committed 100-cell ladder; the
    # strictly-static pattern k = 0 is pre-asymptotic there (the conservative/
    # unmodulated first order measured 0.57 on 100 -> 200), so its ladder
    # starts at 400 cells, where every combination shows >= 0.92; the off-
    # resonance k = 0.031 converges at the same rate as the resonant case.
    # A generator replacing the loop kernel E(kappa) by ell (verifier V1)
    # moves the driven inlet and fails the k = 0 and k = 0.031 readings.
    'omega/u': (100, 200, 400, 800),
    'zero': (400, 800, 1600, 3200),
    'off': (100, 200, 400, 800),
}


@pytest.mark.parametrize('k', ['omega/u', 'zero', 'off'])
@pytest.mark.parametrize('vf, lt', [
    ('advective', 'unmodulated'), ('conservative', 'unmodulated'),
    ('advective', 'modulated'), ('conservative', 'modulated'),
])
def test_vf9c_generator_drives_fv(vf, lt, k):
    """VF9(c): generator + solve_coupled converges to the exact reference
    (mesh ladders per k, see _VF9C_LADDERS)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    omega, du = 2.0, 0.8
    ladder = _VF9C_LADDERS[k]
    k = (omega/MED1['u'] if k == 'omega/u'
         else (0. if k == 'zero' else 0.031))
    errs = {}
    for n in ladder:
        m = mesh.slab_1d(L1, n)
        edges = _edges(m)
        steady = sl.steady_cells(edges)
        phi0, C0_all = steady[0], steady[2]
        C0 = C0_all[None, :]
        b_n, b_C, q_in = perturbations.velocity_forcing_fv(
            m, phi0, C0, du, PRE1, MED1['u'], MED1['nu_sigma_f'],
            k=k, omega=omega, loop_time_s=TAU1, return_fraction=R1,
            velocity_form=vf, loop_transit=lt)
        fv_phi, fv_C = flowing.solve_coupled(
            m, med, PRE1, omega, TAU1, R1,
            source_n=b_n[0], source_c=list(b_C), source_inlet=q_in,
            left='zero_flux', right='zero_flux')
        ex = sl.propagating(omega, {'u': du}, k=k,
                            velocity_form=vf, loop_transit=lt)
        exact = ex['cells'](edges)
        errs[n] = _component_errors(sl, fv_phi, fv_C, exact)
    ns = sorted(errs)
    for i in range(len(ns)-1):
        for comp, label in ((0, 'phi'), (1, 'C')):
            order = math.log2(errs[ns[i]][comp]/errs[ns[i+1]][comp])
            assert order >= 0.9, f'VF9c {vf}/{lt} {label} order={order:.2f}'


def _vf9_gapped_orders(vf, lt, blocks=_GAPPED_BLOCKS):
    """Generator-driven FV errors and observed orders on the gapped mesh
    (VF9(d)): errs[blocks] = (phi, C) relative errors, orders[i] = the two
    orders between consecutive blocks, qmax = the largest |q_in| over the
    blocks (zero in the (advective, unmodulated) combination, which adds no
    inlet) so a caller can tell whether the inlet is exercised."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    omega, du = 2.0, 0.8
    k = omega/MED1['u']
    errs = {}
    qmax = 0.0
    for nb in blocks:
        m = _gapped_mesh(L1, nb)
        edges = _edges(m)
        steady = sl.steady_cells(edges)
        b_n, b_C, q_in = perturbations.velocity_forcing_fv(
            m, steady[0], steady[2][None, :], du, PRE1, MED1['u'],
            MED1['nu_sigma_f'], k=k, omega=omega, loop_time_s=TAU1,
            return_fraction=R1, velocity_form=vf, loop_transit=lt)
        qmax = max(qmax, float(np.abs(np.asarray(q_in)).max()))
        fv_phi, fv_C = flowing.solve_coupled(
            m, med, PRE1, omega, TAU1, R1, source_n=b_n[0],
            source_c=list(b_C), source_inlet=q_in,
            left='zero_flux', right='zero_flux')
        ex = sl.propagating(omega, {'u': du}, k=k,
                            velocity_form=vf, loop_transit=lt)
        errs[nb] = _component_errors(sl, fv_phi, fv_C, ex['cells'](edges))
    ns = sorted(errs)
    orders = [[math.log2(errs[ns[i]][j]/errs[ns[i+1]][j]) for j in (0, 1)]
              for i in range(len(ns)-1)]
    return errs, orders, qmax


@pytest.mark.parametrize('vf, lt', [
    ('advective', 'unmodulated'), ('conservative', 'unmodulated'),
    ('advective', 'modulated'), ('conservative', 'modulated'),
])
def test_vf9d_gapped_mesh_inlet_folding(vf, lt):
    """VF9(d) (REV-87fffdd-02, owner ruling 2026-10-26): on a non-uniform
    (gapped) mesh of 96/192/384 cells, where dx_(n-1) = 4 dx_0, the
    generator-driven solve keeps an observed order >= 0.9 in phi and C, so
    the inlet is folded as (u/dx_0) q_in.  Mutant M10, folding it with
    dx_(n-1), flattens both orders to about 0.01 and fails this test in the
    three combinations that carry an inlet.  The fourth, (advective,
    unmodulated), adds no inlet at all (q_in is exactly zero: the generator
    is asserted on it here), so M10 is a no-op there and the order alone
    says nothing; the assertion below keeps that reading honest instead of
    counting a vacuous pass."""
    errs, orders, qmax = _vf9_gapped_orders(vf, lt)
    if (vf, lt) == ('advective', 'unmodulated'):
        assert qmax == 0.0, f'VF9d expected no inlet here, q_in={qmax:.2e}'
    else:
        assert qmax > 0.0, f'VF9d {vf}/{lt} carries no inlet to exercise'
    for j, label in ((0, 'phi'), (1, 'C')):
        worst = min(o[j] for o in orders)
        assert worst >= 0.9, (
            f'VF9d {vf}/{lt} {label} order={worst:.2f} '
            f'(errors {[(b, errs[b][j]) for b in sorted(errs)]})')


# -------------------------------------------------------------------- VF11

def _patch_propagating_block(monkeypatch, mutant):
    orig = flowing._propagating_block
    def wrap(p, precursors, betas, dsa, dnsf, du, extra_c=0.0):
        B = orig(p, precursors, betas, dsa, dnsf, du, extra_c=0.0)
        if mutant == 'M2' and extra_c != 0.0:
            G, C = p['G'], len(precursors)
            for i in range(C):
                B[2*G+i, 2*G+i] -= extra_c
        return B
    monkeypatch.setattr(flowing, '_propagating_block', wrap)


def _patch_propagating_solve(monkeypatch, mutant):
    orig = flowing._propagating_solve
    def wrap(*args, **kwargs):
        sol = orig(*args, **kwargs)
        if sol is None:
            return sol
        regions, precursors = args[0], args[1]
        G, loop_time_s = args[4], args[5]
        return_fraction, omega, k, amps = args[6], args[8], args[9], args[10]
        velocity_form = kwargs.get('velocity_form', 'advective')
        loop_transit = kwargs.get('loop_transit', 'unmodulated')
        cons = velocity_form == 'conservative'
        mod = loop_transit == 'modulated'
        if not (cons or mod):
            return sol
        C = len(precursors)
        n = 2*G+C
        u = regions[0][2]['u']
        du = amps[2]
        nodes = sol['nodes']
        w0 = nodes[0, n:]
        wL = nodes[-1, n:]
        q = np.zeros(C, dtype=complex)
        if cons and not mod:
            for i, pr in enumerate(precursors):
                first = w0[2*G+i]
                last = wL[2*G+i]
                if mutant == 'M3':
                    q[i] = 0.0
                elif mutant == 'M4':
                    q[i] = -(du/u)*first
                elif mutant == 'M9':
                    hl0 = loop_transfer(0., pr['lambda'], loop_time_s, return_fraction)
                    q[i] = (du/u)*(hl0*last - first)
                else:
                    hl = loop_transfer(omega, pr['lambda'], loop_time_s, return_fraction)
                    q[i] = (du/u)*(hl*last - first)
        if mod:
            L = regions[-1][1]
            ell = u*loop_time_s
            kappa = omega/u - k
            e_loop = flowing._loop_e(kappa, ell)
            for i, pr in enumerate(precursors):
                lam = pr['lambda']
                first = w0[2*G+i]
                last = wL[2*G+i]
                dloop = np.exp(-(lam+1j*omega)*loop_time_s)
                e_loop_i = ell if mutant == 'M7' else e_loop
                last_i = last*(np.exp(1j*k*L) if mutant == 'M8' else 1.0)
                if cons:
                    lam_tot = lam/u + (1j*k if mutant != 'M5' else 0.0)
                else:
                    lam_tot = lam/u
                rfac = 1.0 if mutant == 'M6' else return_fraction
                q_loop = rfac*(du/u)*lam_tot*last_i*dloop*e_loop_i
                if cons and mutant != 'M12':
                    q_loop += (du/u)*(np.exp(-1j*k*(L+ell))-1.0)*first
                q[i] = q_loop
        sol['source_inlet'] = q
        return sol
    monkeypatch.setattr(flowing, '_propagating_solve', wrap)


def _patch_steady_source(monkeypatch):
    orig = flowing.steady_source_cell_averages
    def wrap(*args, **kwargs):
        kw = dict(kwargs)
        kw['source_inlet'] = None
        return orig(*args, **kw)
    monkeypatch.setattr(flowing, 'steady_source_cell_averages', wrap)


def _mutant_case(sl, med, omega, du, k, vf, lt):
    r = flowing.propagating_reference_cell_averages(
        med, sl.pre, mesh.slab_1d(sl.L, 40), omega, sl.tau, sl.r, {'u': du},
        k=k, sigma_a=med['sigma_a'], left='zero_flux', right='zero_flux',
        velocity_form=vf, loop_transit=lt)
    ex = sl.propagating(omega, {'u': du}, k=k,
                        velocity_form=vf, loop_transit=lt)
    edges = np.linspace(0., sl.L, 41)
    cav = ex['cells'](edges)
    rels = []
    if sl.G == 1:
        rels.append(_rel(r['phi'], cav[0]))
        rels.append(_rel(r['C'][0], cav[2]))
    else:
        for g in range(sl.G):
            rels.append(_rel(r['phi'][g], cav[2*g]))
        for i in range(sl.C):
            rels.append(_rel(r['C'][i], cav[2*sl.G+i]))
    rels.append(_rel(r['source_inlet'], ex['source_inlet']))
    return max(rels)


def _steady_source_mutant_case(sl, med, omega, du, k, vf, lt):
    m = mesh.slab_1d(sl.L, 40)
    edges = _edges(m)
    r = flowing.propagating_reference_cell_averages(
        med, sl.pre, m, omega, sl.tau, sl.r, {'u': du}, k=k,
        sigma_a=med['sigma_a'], left='zero_flux', right='zero_flux',
        velocity_form=vf, loop_transit=lt)
    ex = sl.propagating(omega, {'u': du}, k=k,
                        velocity_form=vf, loop_transit=lt)
    q, sc = ex['source_cells'](edges)
    src_n = q[0] if sl.G == 1 else q
    fv_phi, fv_C = flowing.steady_source_cell_averages(
        med, sl.pre, sl.L, sl.tau, sl.r, m, source_n=src_n, source_c=list(sc),
        source_inlet=r['source_inlet'], omega=omega,
        left='zero_flux', right='zero_flux')
    exact = ex['cells'](edges)
    return _component_errors(sl, fv_phi, fv_C, exact)


# VF11 mutant matrix (owner re-specifications 2026-10-26; REV-87fffdd-02).
#
# A source edit cannot live in the repository, so the committed module
# reproduces each mutation as a wrapper around the real API.  The matrix
# separates what each branch proves:
#
#   M1, M2   wrap the real flowing._propagating_block (the (P) interior
#            entry), i.e. the source's own block is mutated; killed by VF2.
#   M11      calls the real flowing.steady_source_cell_averages with
#            source_inlet=None (the source's own omission); killed by VF8
#            (its second-order convergence collapses to first order in the
#            three combinations that carry an inlet).
#   M10      wraps the real flowing.solve_coupled, scaling the inlet by
#            dx_0/dx_(n-1) (the effect of folding with the last cell width);
#            the gapped-mesh VF9(d) order then falls from about 1.0 to about
#            0.01 in the three combinations that carry an inlet.  Kept on the
#            owner's 2026-10-26 ruling, killed by a non-uniform mesh
#            carrying source_inlet.  (advective, unmodulated) adds no inlet
#            (q_in is exactly zero), so M10 is a no-op in that combination;
#            VF9(d) asserts the zero rather than reading its pass as a kill.
#   M13      scales the real returned source_inlet of
#            propagating_reference_cell_averages by 1 + 2^-40 on a
#            NON-DEFAULT call (conservative and modulated; owner
#            re-specification 2026-10-26, because the default path's q_in is
#            exactly zero).  VF5's k = 0 coincidence no longer holds
#            (2^-40 = 9.09e-13 > 1e-13).
#   M3-M9, M12  substitute a wrong q_in in a wrapper around the real
#            flowing._propagating_solve.  That proves the reference
#            comparison is sensitive to the observable, not that the source
#            line itself is covered; source-edit runs of the same mutations
#            (a scratch tree on PYTHONPATH) are the evidence of record for
#            those.
#
# M13 as first written (the default path's q_in multiplied by 1 + 2^-40) was
# a provable no-op; the owner's 2026-10-26 re-specification moved it to a
# non-default call, where the mutated quantity is observable.
#
# Observed on the committed tree (native SkylakeX, 2026-10-26), so no branch
# passes vacuously: M1 5.4e-1, M2 1.1, M3 1.0, M4 5.5e-1, M5 9.9e-1,
# M6 1.1e-1, M7 1.2, M8 1.9, M9 7.5e-1, M11 phi 1.1 / C 0.67, M12 2.7e-2
# (threshold 1e-9), M10 min order 0.009 (threshold 0.9), M13 VF5 rel
# 9.09e-13 (threshold 1e-13).
#
# Source-edit runs of the branches whose wrapper mutates a re-implementation
# (scratch copies of src/ on sys.path, 2026-10-26; the scope of each run is
# the committed test named): m10-src (dx_0 -> dx_(n-1) in solve_coupled and
# solve_coupled_arrays) fails 3 of 4 VF9(d) cases; m11-src
# (steady_source_cell_averages ignores source_inlet) fails 3 of 4 VF8 cases;
# m13-src (both q_in rows scaled by 1 + 2^-40 under conservative+modulated)
# fails all 3 VF5 cases.  The surviving case in each of the first two is
# (advective, unmodulated), where q_in is exactly zero.

def _patch_inlet_width(monkeypatch):
    """M10: fold q_in with dx_(n-1) instead of dx_0, on the real solve."""
    orig = flowing.solve_coupled

    def wrap(mesh_, *args, **kwargs):
        si = kwargs.get('source_inlet')
        if si is not None:
            kwargs['source_inlet'] = np.asarray(si, dtype=complex) \
                * (mesh_.cell_widths[0]/mesh_.cell_widths[-1])
        return orig(mesh_, *args, **kwargs)

    monkeypatch.setattr(flowing, 'solve_coupled', wrap)


def _patch_nondefault_inlet_scale(monkeypatch):
    """M13: scale the real returned source_inlet by 1 + 2^-40 on a
    non-default (conservative, modulated) call."""
    orig = flowing.propagating_reference_cell_averages

    def wrap(*args, **kwargs):
        r = orig(*args, **kwargs)
        if (kwargs.get('velocity_form', 'advective') == 'conservative'
                and kwargs.get('loop_transit', 'unmodulated') == 'modulated'):
            r = dict(r)
            r['source_inlet'] = np.asarray(r['source_inlet'], dtype=complex) \
                * (1. + 2.**-40)
        return r

    monkeypatch.setattr(flowing, 'propagating_reference_cell_averages', wrap)


@pytest.mark.parametrize('mutant', [
    'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11',
    'M12', 'M13',
])
def test_vf11_mutants_fail(monkeypatch, mutant):
    """VF11: every mutant of the matrix above fails a committed test (see
    the matrix comment for what each branch mutates and which test kills it;
    M10 is killed by the gapped-mesh VF9(d), M13 by VF5)."""
    med, sa, sl = _slab(MED1, PRE1, L1, TAU1, R1, ZF)
    omega, du = 0.5, 0.8
    survived = False
    try:
        if mutant in ('M1', 'M2'):
            _patch_propagating_block(monkeypatch, mutant)
            k = omega/MED1['u']
            rel = _mutant_case(sl, med, omega, du, k, 'conservative', 'modulated')
            survived = rel <= 1e-9
        elif mutant == 'M10':
            _patch_inlet_width(monkeypatch)
            errs, orders, _qmax = _vf9_gapped_orders(
                'conservative', 'modulated')
            survived = min(min(o) for o in orders) >= 0.9
        elif mutant == 'M11':
            _patch_steady_source(monkeypatch)
            rel = _steady_source_mutant_case(sl, med, omega, du, 0.031,
                                             'conservative', 'unmodulated')
            survived = rel[0] <= 1e-9 and rel[1] <= 1e-9
        elif mutant == 'M13':
            _patch_nondefault_inlet_scale(monkeypatch)
            rel = _vf5_rel(*_vf5_case('MED1/PRE1'))
            survived = rel <= 1e-13
        else:
            _patch_propagating_solve(monkeypatch, mutant)
            lt = 'unmodulated' if mutant in ('M3', 'M4', 'M9') else 'modulated'
            rel = _mutant_case(sl, med, omega, du, 0.031, 'conservative', lt)
            survived = rel <= 1e-9
    except Exception:
        # The mutated call itself failed; the tests that exercise it
        # (VF2/VF5/VF9) fail too, so the mutant is killed.
        return
    assert not survived, f'VF11 mutant {mutant} survived'


# -------------------------------------------------------------------- report

# The names VF12's <= 0.1 rule covers: VF2's field rows, VF4 and VF5.  (The
# two VF2 source components are reported only, exempt by the owner's
# 2026-10-26 amendment.)  Their values come from the VF2, VF4 and VF5 tests
# of this module, so this report asserts the rule only over what they record.
VF12_NAMES = ('VF2_fields', 'VF4', 'VF5')


def test_report_worst_deviations():
    """Emit the worst value over its tolerance per criterion and the worst
    raw deviation beside it (VF12, both kernel legs).

    The <= 0.1 rule of VF12 is asserted for VF2's field rows, VF4 and VF5.
    The two VF2 source components are roundoff bounds on the 2-G medium and
    are exempt by the owner's 2026-10-26 amendment: they are reported with
    their ratios (0.92 source_inlet, 0.77 source_c) and their raw values.

    `_WORST` is filled by the VF2, VF4 and VF5 tests of this module, so the
    rule can be asserted only when they have run.  Selected alone the report
    says that nothing was recorded and skips; it does not pass as if the
    deviations had been checked (REV-4bd9d92-01).
    """
    print('\nWORST_DEVIATIONS (value over its tolerance):', _WORST)
    print('RAW_DEVIATIONS:', _RAW)
    # REV-4bd9d92-02: default-root values and per-route root sensitivities
    # of the VF2 source comparison — the conditioning of the near-critical
    # problem, reported beside (never judged as) the method-error ratios.
    print('ROOT_CONDITIONING (default-root values and root sensitivities; '
          'VF2 itself judges at the supplied pinned root):', _CONDITIONING)
    if not _WORST:
        print('NOTHING RECORDED: no VF2, VF4 or VF5 test ran before this '
              'report, so both lines above are empty and no VF12 ratio is '
              'asserted.')
        pytest.skip(
            'nothing recorded: this test asserts the VF12 <= 0.1 rule over '
            'the VF2, VF4 and VF5 values, and none of them was recorded when '
            'it is selected without those tests.  Run the whole module '
            '(VF12)')
    missing = [name for name in VF12_NAMES if name not in _WORST]
    assert not missing, (
        f'VF12: {missing} of {list(VF12_NAMES)} were not recorded in this '
        f'run (recorded: {sorted(_WORST)}), so the <= 0.1 rule was not '
        f'asserted for them; run the whole module')
    for name in VF12_NAMES:
        assert _WORST[name] <= 0.1, (
            f'VF12 {name} ratio {_WORST[name]:.3f} > 0.1')

