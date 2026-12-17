"""TASK-20261003-01 P3, numerics: the exact propagating-perturbation forcing
(flowing.propagating_reference_cell_averages), the precursor source of
steady_source_cell_averages (source_c=), state_at_points,
perturbations.velocity_forcing and the literature phase / ripple helpers
(wrap_phase, phase_deviation, tc_check_phase, recirculation_frequency).

Independent references, written by the test author (no msrnoise code is
reproduced):
* tests/propagating_exact.py: eigen-mode closed forms of the documented
  flowing equations on one uniform region (undetermined coefficients for
  the modulated source exp(-i k x) z_s(x); the velocity source from the
  mode derivative of C0), its own criticality root (det of the steady
  transfer system, brentq) and point-source responses; checked here
  against its own superposition integral (Green's function times source,
  Gauss-Legendre) and against the P1 test author's mpmath root of ANE 90;
* the card's gates, restated: H0 k = 0 equals the harmonic reference
  (an in-phase uniform perturbation); H1 FV driven by the same continuous
  source (its exact cell averages) converges at observed order >= 0.9; H2
  the per-cell-source expm (steady_source_cell_averages with the exact
  source cell averages) converges to it at order about 2;
* rule T-C on phase panels (card, anchor rule T-C; ANE 90 phases in
  [-2 pi, 0), compared mod 2 pi); omega_k = 2 pi k u/(H + L) (lecture 8
  p. 27, ANE 90 p. 97: 0.449 k rad/s for Table 1).
Media at D != 1 (boundaries matter: zero_flux and reflecting faces).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import linalg as sla

from msrnoise import flowing, literature as lit, mesh, perturbations

import propagating_exact as pe
import exact_flowing as ef

ZF = ('zero_flux', 'zero_flux')
RF = ('reflecting', 'reflecting')
ZR = ('zero_flux', 'reflecting')
MED1 = dict(D=1.3, v=2.0e5, sigma_a=0.01, nu_sigma_f=0.0125, u=40.)
PRE1 = [{'beta': 0.0065, 'lambda': 0.08}]
L1, TAU1, R1 = 80., 3., 0.9
# two groups (prompt spectrum, downscatter), two families with their own spectra;
# thermal kappa L ~ 6 (a moderately stiff slab)
MED2 = dict(D=[1.4, 0.9], v=[1.5e7, 3.0e5], sigma_a=[2.0e-3, 1.2e-2],
            nu_sigma_f=[1.5e-3, 1.9e-2], u=25.0, scatter=[[0., 0.], [1.1e-2, 0.]],
            chi_prompt=[0.97, 0.03])
PRE2 = [{'beta': [3.0e-3, 2.5e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]},
        {'beta': [1.0e-3, 1.5e-3], 'lambda': 0.6, 'chi': [1.0, 0.0]}]
L2 = 50.
FORCINGS = {'A': {'sigma_a': 1.0e-4}, 'F': {'nu_sigma_f': 2.0e-4}, 'U': {'u': 0.8},
            'AFU': {'sigma_a': 1.0e-4, 'nu_sigma_f': -3.0e-4, 'u': 0.5}}


def _lr(bc):
    return dict(left=bc[0], right=bc[1])


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a-b).max()/np.abs(b).max())


_CRIT: dict = {}


def _critical(med, pre, L, tau, r, bc) -> float:
    """sigma_a critical by the test author's det root, started from msrnoise's
    root (only as a bracket centre: the converged root is a sign change of the
    test author's own determinant)."""
    key = (repr(sorted(med.items())), repr(pre), L, tau, r, bc)
    if key not in _CRIT:
        guess = flowing.critical_sigma_a(med, pre, L, tau, r, **_lr(bc))
        guess = guess if np.isscalar(guess) else 1.0
        _CRIT[key] = pe.critical(med, pre, L, tau, r, bc, guess=guess, rel=1e-6)
    return _CRIT[key]


def _slab(bc=ZF, med=MED1, pre=PRE1, L=L1, tau=TAU1, r=R1):
    sa = _critical(med, pre, L, tau, r, bc)
    m = dict(med, sigma_a=sa)
    return m, sa, pe.Slab(m, pre, L, tau, r, bc)


def _edges(n, L=L1):
    return np.linspace(0., L, n+1)


# ===================================================== the test author's reference

def test_reference_superposition_equals_undetermined_coefficients():
    """The particular-solution response equals the superposition integral
    int (x_n(x; x') q(x') + x_c(x; x') S_C(x')) dx' of the reference's own
    point-source responses (Gauss-Legendre, split at x' = x): two
    independent routes inside tests/propagating_exact.py."""
    xg, wg = np.polynomial.legendre.leggauss(80)
    for bc in (ZF, ZR):
        med, sa, sl = _slab(bc)
        for name in ('F', 'U'):
            w = 1.7
            ex = sl.propagating(w, FORCINGS[name])
            for x in (11.3, 47.0):
                tot = np.zeros(3, dtype=complex)
                for a, b in ((0., x), (x, L1)):
                    nodes = 0.5*(b-a)*xg+0.5*(a+b)
                    q, sc = ex['source_points'](nodes)
                    for xp, wt, qq, ss in zip(nodes, wg*0.5*(b-a), q[0], sc[0]):
                        rn = sl.point_source(w, xp, group=0)['at']([x])[:, 0]
                        rc = sl.point_source(w, xp, family=0)['at']([x])[:, 0]
                        tot += wt*(rn*qq+rc*ss)
                got = ex['at']([x])[:, 0]
                assert abs(got[0]-tot[0]) <= 1e-10*abs(got[0]), (bc, name, x)
                assert abs(got[2]-tot[2]) <= 1e-10*abs(got[2]), (bc, name, x)


def test_reference_root_matches_p1_mpmath_ane90():
    import json
    from pathlib import Path
    refs = json.loads((Path(__file__).parent/'fixtures'/'literature_p1_references.json')
                      .read_text())
    med = dict(D=0.33, v=1.7549e+5, sigma_a=0.01, nu_sigma_f=1007.74e-5, u=50.)
    nsf = pe.critical(med, [{'beta': 0.0065, 'lambda': 0.1}], 300., 8., 1., ZF,
                      key='nu_sigma_f', guess=1007.74e-5, rel=1e-5)
    assert nsf == pytest.approx(refs['b4_critical_nu_sigma_f'], rel=1e-13)


def test_reference_steady_state_is_the_positive_unit_production_fundamental():
    for bc in (ZF, RF, ZR):
        med, sa, sl = _slab(bc)
        x = np.linspace(0., L1, 401)
        z = sl.steady_points(x)
        assert np.abs(z.imag).max() <= 1e-12*np.abs(z.real).max()
        inner = slice(1 if bc[0] == 'zero_flux' else 0, -1 if bc[1] == 'zero_flux' else None)
        assert np.all(z[0, inner].real > 0)
        av = sl.steady_cells(_edges(400))
        assert MED1['nu_sigma_f']*np.sum(av[0].real)*L1/400 == pytest.approx(1.0, rel=1e-12)


# ===================================================== the exact propagating forcing

def _prop(med, sa, bc, w, forcing, n=40, x=(0., 13.7, L1), **kw):
    return flowing.propagating_reference_cell_averages(
        med, PRE1, mesh.slab_1d(L1, n), w, TAU1, R1, forcing, x=list(x), sigma_a=sa,
        **_lr(bc), **kw)


def _compare(r, ex, n=40, x=(0., 13.7, L1), tol=1e-9):
    e = _edges(n)
    cav = ex['cells'](e)
    assert _rel(r['phi'], cav[0]) <= tol
    assert _rel(r['C'][0], cav[2]) <= tol
    pts = ex['at'](list(x))
    assert np.abs(r['phi_x']-pts[0]).max() <= tol*np.abs(cav[0]).max()
    assert np.abs(r['C_x'][0]-pts[2]).max() <= tol*np.abs(cav[2]).max()
    q, sc = ex['source_cells'](e)
    assert r['source_n'].shape == (1, n)
    for got, want in ((r['source_n'][0], q[0]), (r['source_c'][0], sc[0])):
        scale = max(np.abs(want).max(), np.abs(q).max()*1e-30)
        if np.abs(want).max() == 0:
            assert np.abs(got).max() == 0
        else:
            assert np.abs(got-want).max() <= 1e-11*scale


@pytest.mark.parametrize('bc, name, w', [
    (ZF, 'A', 0.5), (ZF, 'A', 3.0), (ZF, 'F', 0.5), (ZF, 'F', 3.0),
    (ZF, 'U', 0.5), (ZF, 'U', 3.0), (ZF, 'AFU', 3.0),
    (RF, 'F', 1.2), (RF, 'U', 1.2), (ZR, 'AFU', 0.7)])
def test_propagating_reference_matches_the_independent_closed_form(bc, name, w):
    """Response cell averages, point values (both faces included) and the
    returned exact source cell averages (source_n on the neutron balance,
    source_c on the conservative precursor row, b_C, not divided by u) on
    both rows, k = omega/u by default (carried with the fuel), at u = 40
    cm/s and D = 1.3 cm. Measured agreement <= 3e-12."""
    med, sa, sl = _slab(bc)
    r = _prop(med, sa, bc, w, FORCINGS[name])
    ex = sl.propagating(w, FORCINGS[name])
    assert r['k'] == pytest.approx(w/MED1['u'], rel=1e-15)
    assert r['sigma_a'] == sa
    assert 0 <= r['error_estimate'] <= 1e-9
    _compare(r, ex)


def test_propagating_explicit_k_and_open_inlet():
    med, sa, sl = _slab(ZF)
    for k in (0.031, -0.05):
        r = _prop(med, sa, ZF, 2.0, FORCINGS['AFU'], k=k)
        assert r['k'] == k
        _compare(r, sl.propagating(2.0, FORCINGS['AFU'], k=k))
    # open inlet (loop_time_s None: C(0) = 0)
    sa_o = _critical(MED1, PRE1, L1, None, 1.0, ZF)
    med_o = dict(MED1, sigma_a=sa_o)
    r = flowing.propagating_reference_cell_averages(
        med_o, PRE1, mesh.slab_1d(L1, 40), 1.5, None, 1.0, FORCINGS['F'], x=[0., 30.],
        sigma_a=sa_o, **_lr(ZF))
    _compare(r, pe.Slab(med_o, PRE1, L1, None, 1.0, ZF).propagating(1.5, FORCINGS['F']),
             x=(0., 30.))


def test_propagating_default_scan_path_and_slow_speed():
    """Default path (sigma_a from critical_sigma_a) and a second fuel speed
    u = 7 cm/s (factors of u and u**2 in the precursor rows are visible)."""
    med = dict(MED1, u=7.0)
    sa = _critical(med, PRE1, L1, TAU1, R1, ZF)
    sl = pe.Slab(dict(med, sigma_a=sa), PRE1, L1, TAU1, R1, ZF)
    for name in ('F', 'U', 'AFU'):
        r = flowing.propagating_reference_cell_averages(
            med, PRE1, mesh.slab_1d(L1, 40), 0.9, TAU1, R1, FORCINGS[name],
            x=[0., 13.7, L1], **_lr(ZF))
        assert r['sigma_a'] == pytest.approx(sa, rel=1e-12)
        _compare(r, sl.propagating(0.9, FORCINGS[name]), tol=1e-8)


def test_propagating_two_groups_two_families():
    """G = 2 (prompt spectrum chi_prompt, downscatter), two families with
    their own delayed spectra, per-group amplitudes."""
    med, pre, L = MED2, PRE2, L2
    scale, sa = flowing.critical_sigma_a(med, pre, L, 4., 0.8, **_lr(ZF))   # (factor, sigma_a)
    # the test author's det root agrees; both sides use msrnoise's (bisected) root,
    # whose null state both methods resolve alike
    f = pe.critical(med, pre, L, 4., 0.8, ZF, guess=float(scale), rel=1e-6)
    assert f == pytest.approx(scale, rel=1e-9)
    sa = list(sa)
    m = dict(med, sigma_a=sa)
    sl = pe.Slab(m, pre, L, 4., 0.8, ZF)
    forcing = {'sigma_a': [5.0e-5, 2.0e-4], 'nu_sigma_f': [0.0, 6.0e-4], 'u': 0.3}
    r = flowing.propagating_reference_cell_averages(
        m, pre, mesh.slab_1d(L, 35), 2.5, 4., 0.8, forcing, x=[0., 20.], sigma_a=sa, **_lr(ZF))
    assert np.allclose(r['sigma_a'], sa, rtol=0, atol=0)
    ex = sl.propagating(2.5, forcing)
    e = _edges(35, L)
    cav = ex['cells'](e)
    assert r['phi'].shape == (2, 35) and len(r['C']) == 2
    for g in range(2):
        assert _rel(r['phi'][g], cav[2*g]) <= 1e-9
    for i in range(2):
        assert _rel(r['C'][i], cav[4+i]) <= 1e-9
    pts = ex['at']([0., 20.])
    for g in range(2):
        assert np.abs(r['phi_x'][g]-pts[2*g]).max() <= 1e-9*np.abs(cav[2*g]).max()
    q, sc = ex['source_cells'](e)
    np.testing.assert_allclose(r['source_n'], q, rtol=0, atol=1e-11*np.abs(q).max())
    for i in range(2):
        np.testing.assert_allclose(r['source_c'][i], sc[i], rtol=0,
                                   atol=1e-11*np.abs(sc[i]).max())


# ----------------------------------------------------------------- H0

@pytest.mark.parametrize('bc', [ZF, RF])
def test_h0_k_zero_equals_the_harmonic_reference(bc):
    """k = 0: an in-phase uniform absorption perturbation, the forcing of
    harmonic_reference_cell_averages (b_0 = -delta_sigma_a phi0_0, unit
    production). Measured 2e-13."""
    med, sa, _ = _slab(bc)
    m = mesh.slab_1d(L1, 40)
    for w in (0.3, 2.0, 20.0):
        h = flowing.harmonic_reference_cell_averages(med, PRE1, m, w, TAU1, R1, 1.0e-4,
                                                     sigma_a=sa, **_lr(bc))
        p = flowing.propagating_reference_cell_averages(med, PRE1, m, w, TAU1, R1,
                                                        {'sigma_a': 1.0e-4}, k=0.,
                                                        sigma_a=sa, **_lr(bc))
        assert _rel(p['phi'], h) <= 1e-11


def test_h0_two_groups_group0_absorption():
    med, pre, L = dict(MED2, chi_prompt=[1.0, 0.0]), PRE2, L2
    st = flowing.static_reference_cell_averages(med, pre, L, 4., 0.8, mesh.slab_1d(L, 35),
                                                **_lr(ZF))
    m = mesh.slab_1d(L, 35)
    h = flowing.harmonic_reference_cell_averages(med, pre, m, 1.5, 4., 0.8, 2.0e-4,
                                                 sigma_a=st['sigma_a'], **_lr(ZF))
    p = flowing.propagating_reference_cell_averages(med, pre, m, 1.5, 4., 0.8,
                                                    {'sigma_a': [2.0e-4, 0.0]}, k=0.,
                                                    sigma_a=st['sigma_a'], **_lr(ZF))
    for g in range(2):
        assert _rel(p['phi'][g], h[g]) <= 1e-11


# ----------------------------------------------------------------- H1, H2

MESHES = (100, 200, 400, 800)


@pytest.mark.parametrize('name', ['A', 'F', 'U'])
def test_h1_fv_converges_at_first_order_and_h2_per_cell_expm_at_second(name):
    """H1: flowing.solve_coupled driven by the exact cell averages of the
    continuous source (the test author's) converges to the exact response
    cell averages at observed order >= 0.9 on every refinement pair (phi
    and C; the upwind precursor row is first order); its input equals the
    reference's returned source_n / source_c (checked above). H2: the
    per-cell-source expm (steady_source_cell_averages, the same source
    cell averages piecewise constant) converges at order in [1.9, 2.1].
    omega = 2 rad/s, zero_flux faces, u = 40 cm/s, D = 1.3 cm. Measured:
    FV orders 1.0-1.8, expm 2.000."""
    med, sa, sl = _slab(ZF)
    w = 2.0
    ex = sl.propagating(w, FORCINGS[name])
    fv, cell = [], []
    for n in MESHES:
        m, e = mesh.slab_1d(L1, n), _edges(n)
        q, sc = ex['source_cells'](e)
        cav = ex['cells'](e)
        phi, C = flowing.solve_coupled(m, med, PRE1, w, TAU1, R1, source_n=q[0],
                                       source_c=[sc[0]], **_lr(ZF))
        fv.append((_rel(phi, cav[0]), _rel(C[0], cav[2])))
        ph2, C2 = flowing.steady_source_cell_averages(med, PRE1, L1, TAU1, R1, m,
                                                      source_n=q[0], omega=w,
                                                      source_c=[sc[0]], **_lr(ZF))
        cell.append((_rel(ph2, cav[0]), _rel(C2[0], cav[2])))
    fv, cell = np.array(fv), np.array(cell)
    o_fv = np.log2(fv[:-1]/fv[1:])
    o_cell = np.log2(cell[:-1]/cell[1:])
    assert np.all(o_fv >= 0.9), o_fv
    assert np.all((o_cell >= 1.9) & (o_cell <= 2.1)), o_cell
    assert fv[-1].max() <= 1e-2 and cell[-1].max() <= 1e-5


# ----------------------------------------------------------------- determinacy, refusals

@pytest.mark.parametrize('bc', [ZF, RF])
def test_propagating_refuses_an_undetermined_response(bc):
    """At omega = 1e-14 rad/s on a supplied root (no root_bracket, so the
    check runs at the same sigma_a) the near-singular dynamic system makes
    the solve with every segment halved differ by ~1e-2 (measured
    1.0e-2 and 5.0e-2): ValueError 'numerically undetermined'. At 1e-6
    rad/s the estimate is ~1e-8 and the response is returned."""
    sa = flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1, **_lr(bc))
    med = dict(MED1, sigma_a=sa)
    m = mesh.slab_1d(L1, 40)
    with pytest.raises(ValueError, match='numerically undetermined'):
        flowing.propagating_reference_cell_averages(med, PRE1, m, 1.0e-14, TAU1, R1,
                                                    {'sigma_a': 1.0e-4}, sigma_a=sa,
                                                    **_lr(bc))
    r = flowing.propagating_reference_cell_averages(med, PRE1, m, 1.0e-6, TAU1, R1,
                                                    {'sigma_a': 1.0e-4}, sigma_a=sa,
                                                    **_lr(bc))
    assert 0 < r['error_estimate'] <= 1e-6


@pytest.mark.parametrize('kw, match', [
    (dict(omega=0.0), 'omega must be finite and nonzero'),
    (dict(omega=math.nan), 'omega must be finite and nonzero'),
    (dict(omega=math.inf), 'omega must be finite and nonzero'),
    (dict(k=math.nan), 'k must be finite'),
    (dict(k=math.inf), 'k must be finite'),
    (dict(forcing={}), 'non-empty dict'),
    (dict(forcing=[('sigma_a', 1.0)]), 'non-empty dict'),
    (dict(forcing={'sigma_f': 1.0}), 'unknown forcing key'),
    (dict(forcing={'sigma_a': 0.0, 'u': 0.0}), 'every amplitude is zero'),
    (dict(forcing={'sigma_a': [1.0, 2.0]}), 'one value per group'),
    (dict(forcing={'nu_sigma_f': math.nan}), 'must be finite'),
    (dict(forcing={'u': 1j}), 'finite real scalar'),
    (dict(forcing={'u': math.inf}), 'finite real scalar'),
    (dict(forcing={'u': [1.0]}), 'finite real scalar'),
    (dict(x=[-1.0]), r'x must be finite points in \[0, 80\]'),
    (dict(x=[80.5]), r'x must be finite points'),
    (dict(x=[math.nan]), r'x must be finite points'),
])
def test_propagating_refusals(kw, match):
    med, sa, _ = _slab(ZF)
    args = dict(omega=1.0, forcing={'sigma_a': 1.0e-4})
    args.update({k: v for k, v in kw.items() if k in args})
    extra = {k: v for k, v in kw.items() if k not in ('omega', 'forcing')}
    with pytest.raises(ValueError, match=match):
        flowing.propagating_reference_cell_averages(med, PRE1, mesh.slab_1d(L1, 20),
                                                    args['omega'], TAU1, R1, args['forcing'],
                                                    sigma_a=sa, **_lr(ZF), **extra)


def test_propagating_refuses_a_non_critical_sigma_a():
    med, sa, _ = _slab(ZF)
    with pytest.raises(ValueError):
        flowing.propagating_reference_cell_averages(med, PRE1, mesh.slab_1d(L1, 20), 1.0,
                                                    TAU1, R1, {'sigma_a': 1.0e-4},
                                                    sigma_a=sa*1.01, **_lr(ZF))


# ===================================================== steady_source_cell_averages(source_c=)

@pytest.mark.parametrize('bc, w', [(ZF, 0.0), (ZF, 2.0), (RF, 0.7), (ZR, 0.0)])
def test_steady_source_precursor_source_against_the_closed_form(bc, w):
    """A uniform conservative precursor source (one scalar per family, plus a
    neutron source), any criticality (sigma_a = 0.012, subcritical), against
    the test author's constant-particular-solution closed form; the same
    source per cell (all cells equal) gives the same answer. Measured
    agreement <= 1e-12."""
    med = dict(MED1, sigma_a=0.012)
    m = mesh.slab_1d(L1, 32)
    sl = pe.Slab(med, PRE1, L1, TAU1, R1, bc)
    ex = sl.uniform_source(w, q=[0.3], sc=[2.0+0.5j])
    cav = ex['cells'](_edges(32))
    phi, C = flowing.steady_source_cell_averages(med, PRE1, L1, TAU1, R1, m, source_n=0.3,
                                                 omega=w, source_c=[2.0+0.5j], **_lr(bc))
    assert _rel(phi, cav[0]) <= 1e-10
    assert _rel(C[0], cav[2]) <= 1e-10
    phi2, C2 = flowing.steady_source_cell_averages(med, PRE1, L1, TAU1, R1, m,
                                                   source_n=np.full(32, 0.3), omega=w,
                                                   source_c=[np.full(32, 2.0+0.5j)], **_lr(bc))
    assert _rel(phi2, cav[0]) <= 1e-10 and _rel(C2[0], cav[2]) <= 1e-10
    # precursor source alone (no neutron source)
    ex0 = sl.uniform_source(w, sc=[1.0])
    cav0 = ex0['cells'](_edges(32))
    phi3, C3 = flowing.steady_source_cell_averages(med, PRE1, L1, TAU1, R1, m, omega=w,
                                                   source_c=np.array([1.0]), **_lr(bc))
    assert _rel(phi3, cav0[0]) <= 1e-10 and _rel(C3[0], cav0[2]) <= 1e-10


def test_steady_source_precursor_source_two_families_and_defaults():
    pre = [{'beta': 0.004, 'lambda': 0.05}, {'beta': 0.0025, 'lambda': 0.9}]
    med = dict(MED1, sigma_a=0.012)
    m = mesh.slab_1d(L1, 24)
    sl = pe.Slab(med, pre, L1, TAU1, R1, ZF)
    ex = sl.uniform_source(1.0, sc=[0.0, 3.0])
    cav = ex['cells'](_edges(24))
    phi, C = flowing.steady_source_cell_averages(med, pre, L1, TAU1, R1, m, omega=1.0,
                                                 source_c=[0.0, 3.0], **_lr(ZF))
    assert _rel(phi, cav[0]) <= 1e-10
    assert _rel(C[0], cav[2]) <= 1e-10 and _rel(C[1], cav[3]) <= 1e-10
    # a mixed layout: one family a scalar, the other per cell
    phi2, C2 = flowing.steady_source_cell_averages(med, pre, L1, TAU1, R1, m, omega=1.0,
                                                   source_c=[0.0, np.full(24, 3.0)], **_lr(ZF))
    assert _rel(phi2, cav[0]) <= 1e-10
    # source_c=None is the computation without the option, bit for bit
    a = flowing.steady_source_cell_averages(med, pre, L1, TAU1, R1, m, source_n=1.0,
                                            omega=1.0, **_lr(ZF))
    b = flowing.steady_source_cell_averages(med, pre, L1, TAU1, R1, m, source_n=1.0,
                                            omega=1.0, source_c=None, **_lr(ZF))
    assert np.asarray(a[0]).tobytes() == np.asarray(b[0]).tobytes()
    assert np.asarray(a[1]).tobytes() == np.asarray(b[1]).tobytes()


@pytest.mark.parametrize('sc, match', [
    ([1.0], 'has 1 entries for C = 2'),
    ([1.0, 2.0, 3.0], 'has 3 entries'),
    (5.0, 'must be a sequence of C = 2 entries'),
    ([1.0, np.ones(5)], r'source_c\[1\] of shape \(5,\)'),
    ([np.ones((2, 24)), 1.0], r'source_c\[0\] of shape'),
    ([1.0, math.nan], r'source_c\[1\] must be finite'),
])
def test_steady_source_precursor_source_refusals(sc, match):
    pre = [{'beta': 0.004, 'lambda': 0.05}, {'beta': 0.0025, 'lambda': 0.9}]
    with pytest.raises(ValueError, match=match):
        flowing.steady_source_cell_averages(dict(MED1, sigma_a=0.012), pre, L1, TAU1, R1,
                                            mesh.slab_1d(L1, 24), source_c=sc)


# ===================================================== state_at_points

def test_state_at_points_of_the_static_state():
    """The static reference's returned coefficient (the state at x = 0,
    unit production) propagated to points equals the test author's steady
    state (same normalization), phi, J and C, faces included."""
    for bc in (ZF, ZR):
        st = flowing.static_reference_cell_averages(MED1, PRE1, L1, TAU1, R1,
                                                    mesh.slab_1d(L1, 80), **_lr(bc))
        med = dict(MED1, sigma_a=st['sigma_a'])
        x = [0., 0.4, 17.3, 40., 79.9, L1]
        y = flowing.state_at_points(med, PRE1, L1, st['coefficient'], x)
        sl = pe.Slab(med, PRE1, L1, TAU1, R1, bc)
        z = sl.steady_points(x)
        scale = np.abs(z[0]).max()
        assert np.abs(y['phi']-z[0]).max() <= 1e-9*scale
        assert np.abs(y['J']-z[1]).max() <= 1e-9*np.abs(z[1]).max()
        assert np.abs(y['C'][0]-z[2]).max() <= 1e-9*np.abs(z[2]).max()
        assert y['phi'].shape == (6,) and y['C'].shape == (1, 6)


def test_state_at_points_harmonic_propagation_matches_expm():
    """At omega != 0, an arbitrary state at x = 0 propagated by the test
    author's own system matrix (scipy expm); two groups."""
    med = dict(D=[1.4, 0.45], v=[1.5e7, 3.0e5], sigma_a=[2.0e-3, 2.4e-2],
               nu_sigma_f=[1.5e-3, 3.4e-2], u=25.0, scatter=[[0., 0.], [1.1e-2, 0.]],
               chi_prompt=[0.97, 0.03])
    pre = [{'beta': [3.0e-3, 2.5e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]}]
    y0 = np.array([1.0, -0.2+0.1j, 0.3, 0.05, 2.0e-3j])
    x = [0., 3.0, 11.0]
    y = flowing.state_at_points(med, pre, 20., y0, x, omega=4.0)
    A = ef.system_matrix(med, pre, 1.0, 4.0)
    want = np.array([sla.expm(A*xx)@y0 for xx in x]).T
    for got, rows in ((y['phi'], [0, 2]), (y['J'], [1, 3]), (y['C'], [4])):
        np.testing.assert_allclose(got, want[rows], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('coef, x, match', [
    (np.ones(2), [1.0], 'coefficient must be the finite state at x = 0, length 3'),
    (np.array([1.0, math.nan, 0.0]), [1.0], 'coefficient must be the finite state'),
    (np.ones(3), [-0.1], r'x must be finite points in \[0, 80\]'),
    (np.ones(3), [81.0], r'x must be finite points'),
    (np.ones(3), [math.inf], r'x must be finite points'),
])
def test_state_at_points_refusals(coef, x, match):
    with pytest.raises(ValueError, match=match):
        flowing.state_at_points(MED1, PRE1, L1, coef, x)


# ===================================================== perturbations.velocity_forcing

def test_velocity_forcing_against_the_exact_steady_precursor_slope():
    """b_C = -du shape dC0/dx with dC0/dx the cell average of the exact slope,
    (C0(x_b) - C0(x_a))/dx from the test author's steady point values (not
    the balance velocity_forcing evaluates), for the exact cell averages of
    phi0 and C0; b_n = 0."""
    for bc in (ZF, RF):
        med, sa, sl = _slab(bc)
        n = 30
        e = _edges(n)
        av = sl.steady_cells(e)
        pts = sl.steady_points(e)
        slope = (pts[2, 1:]-pts[2, :-1])/np.diff(e)
        m = mesh.slab_1d(L1, n)
        shape = np.exp(-1j*0.04*m.cell_centers)
        bn, bc_ = perturbations.velocity_forcing(av[0].real, [av[2].real], shape, 0.8, PRE1,
                                                 MED1['u'], MED1['nu_sigma_f'])
        assert bn.shape == (1, n) and np.all(bn == 0)
        assert bc_.shape == (1, n) and np.iscomplexobj(bc_)
        want = -0.8*shape*slope.real
        assert np.abs(bc_[0]-want).max() <= 1e-10*np.abs(want).max()


def test_velocity_forcing_is_the_fv_upwind_difference():
    """At an FV steady state (source-driven, loop inlet) the slope is the
    upwind difference of the FV precursor row, (C_j - C_{j-1})/dx with
    C_{-1} = r exp(-lambda tau) C_{n-1}; two families, a per-group
    nu_sigma_f given (G, n)."""
    pre = [{'beta': 0.004, 'lambda': 0.05}, {'beta': 0.0025, 'lambda': 0.9}]
    med = dict(MED1, sigma_a=0.012)
    m = mesh.slab_1d(L1, 25)
    phi, C = flowing.solve_coupled(m, med, pre, 0.0, TAU1, R1, source_n=1.0, **_lr(ZF))
    phi, C = np.real(phi), [np.real(c) for c in C]
    shape = np.linspace(0.5, 1.5, 25)
    nsf = np.full((1, 25), MED1['nu_sigma_f'])
    bn, bcs = perturbations.velocity_forcing(phi, C, shape, -1.3, pre, MED1['u'], nsf)
    dx = L1/25
    for i, p in enumerate(pre):
        inlet = R1*math.exp(-p['lambda']*TAU1)*C[i][-1]
        prev = np.concatenate([[inlet], C[i][:-1]])
        want = 1.3*shape*(C[i]-prev)/dx
        assert np.abs(bcs[i]-want).max() <= 1e-9*np.abs(want).max()
    assert np.all(bn == 0)


def test_velocity_forcing_drives_the_fv_to_the_exact_u_response():
    """The FV solve driven by velocity_forcing on the exact steady cell
    averages and the cell-centre phase exp(-i k x_c) approaches the exact U
    response (first order with the sampled shape; 5 % at 400 cells is far
    above a sign or 1/u slip)."""
    med, sa, sl = _slab(ZF)
    w = 2.0
    n = 400
    e = _edges(n)
    av = sl.steady_cells(e)
    m = mesh.slab_1d(L1, n)
    shape = np.exp(-1j*w/MED1['u']*m.cell_centers)
    bn, bcs = perturbations.velocity_forcing(av[0].real, [av[2].real], shape, 0.8, PRE1,
                                             MED1['u'], MED1['nu_sigma_f'])
    phi, C = flowing.solve_coupled(m, med, PRE1, w, TAU1, R1, source_n=bn[0], source_c=bcs,
                                   **_lr(ZF))
    cav = sl.propagating(w, {'u': 0.8})['cells'](e)
    assert _rel(phi, cav[0]) <= 5e-2


@pytest.mark.parametrize('kw, match', [
    (dict(delta_u=math.nan), 'delta_u must be a finite real scalar'),
    (dict(delta_u=1j), 'delta_u must be a finite real scalar'),
    (dict(delta_u=[1.0]), 'delta_u must be a finite real scalar'),
    (dict(u=0.0), 'u must be a positive finite scalar'),
    (dict(u=-3.0), 'u must be a positive finite scalar'),
    (dict(u=math.inf), 'u must be a positive finite scalar'),
    (dict(C0=np.ones((2, 6))), r'C0 must be one finite per-cell array per family \(1, 6\)'),
    (dict(C0=[np.full(6, math.nan)]), 'C0 must be one finite'),
    (dict(nu_sigma_f=-1.0), 'nu_sigma_f must be finite and nonnegative'),
    (dict(nu_sigma_f=np.ones(4)), 'nu_sigma_f must be a scalar, one value per group'),
    (dict(shape=np.ones(5)), 'shape must be one finite value per cell'),
])
def test_velocity_forcing_refusals(kw, match):
    args = dict(phi0=np.ones(6), C0=[np.ones(6)], shape=np.ones(6), delta_u=1.0,
                precursors=PRE1, u=40.0, nu_sigma_f=0.01)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        perturbations.velocity_forcing(**args)


# ===================================================== literature helpers

def test_wrap_phase_into_the_display_range():
    tp = 2*math.pi
    for ph, want in ((0.0, -tp), (-0.5, -0.5), (1.0, 1.0-tp), (-7.0, -7.0+tp),
                     (-tp, -tp), (3*tp+0.25, 0.25-tp), (-tp-1e-3, -1e-3)):
        assert lit.wrap_phase(ph) == pytest.approx(want, abs=1e-12), ph
        assert -tp <= lit.wrap_phase(ph) < 0
    got = lit.wrap_phase(np.array([0.1, -0.1, 4.0]))
    np.testing.assert_allclose(got, [0.1-tp, -0.1, 4.0-tp], atol=1e-12)
    assert lit.wrap_phase(4.0, lo=-math.pi) == pytest.approx(4.0-tp, abs=1e-12)
    assert lit.wrap_phase(-4.0, lo=-math.pi) == pytest.approx(-4.0+tp, abs=1e-12)
    assert lit.wrap_phase(0.5, lo=0.0) == pytest.approx(0.5, abs=1e-12)
    assert lit.wrap_phase(-0.5, lo=0.0) == pytest.approx(tp-0.5, abs=1e-12)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match='finite'):
            lit.wrap_phase(bad)
    with pytest.raises(ValueError, match='finite'):
        lit.wrap_phase(0.0, lo=math.nan)


def test_phase_deviation_mod_2pi():
    tp = 2*math.pi
    for m, a, want in ((0.1, tp-0.1, 0.2), (-0.1, -tp+0.1, 0.2), (3.0, -3.0, tp-6.0),
                       (-4.0, -4.0+tp, 0.0), (1.0, 1.0+3*tp+0.3, 0.3), (0.0, math.pi, math.pi),
                       (-5.5, -0.5, tp-5.0)):
        d = lit.phase_deviation(m, a)
        assert d == pytest.approx(want, abs=1e-12), (m, a)
        assert 0 <= d <= math.pi
    assert lit.phase_deviation(math.nan, 1.0) == math.inf
    assert lit.phase_deviation(1.0, math.inf) == math.inf


def test_tc_check_phase():
    """Rule T-C on a phase panel: the linear allowance max(3 sigma, 0.03
    |anchor|) of the displayed anchor against the deviation mod 2 pi."""
    tp = 2*math.pi
    r = lit.tc_check_phase(-4.0+tp+0.1, -4.0, 0.01)
    assert r == {'passed': True, 'deviation': pytest.approx(0.1, abs=1e-12),
                 'allowance': pytest.approx(0.12, abs=1e-15)}
    r = lit.tc_check_phase(-4.0+0.13, -4.0, 0.01)
    assert r['passed'] is False and r['allowance'] == pytest.approx(0.12)
    r = lit.tc_check_phase(-0.3, -0.31, 0.05)                 # 3 sigma dominates
    assert r['passed'] is True and r['allowance'] == pytest.approx(0.15)
    r = lit.tc_check_phase(-6.2, 0.05-tp+tp, 0.001)          # across the wrap
    assert r['deviation'] == pytest.approx(tp-6.25, abs=1e-12)
    assert lit.tc_check_phase(math.nan, -1.0, 0.1)['passed'] is False


def test_recirculation_frequency():
    """omega_k = 2 pi k u/(H + L): ANE 90 Table 1 (u0 = 50 cm/s, 2a = 300
    cm, L = 400 cm) gives 0.449 k rad/s (p. 97)."""
    w1 = lit.recirculation_frequency(1, u=50.0, H=300.0, L=400.0)
    assert w1 == pytest.approx(2*math.pi*50/700, rel=1e-15)
    assert round(w1, 3) == 0.449
    assert lit.recirculation_frequency(3, u=50.0, H=300.0, L=400.0) == pytest.approx(3*w1)
    # lecture 8 Fig. 8.13 slab: H = 50, L = 100, u = 10 cm/s
    assert lit.recirculation_frequency(2, u=10.0, H=50.0, L=100.0) == pytest.approx(
        4*math.pi*10/150, rel=1e-15)
    assert lit.recirculation_frequency(1, u=5.0, H=20.0, L=0.0) == pytest.approx(math.pi/2)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match='k must be a positive integer'):
            lit.recirculation_frequency(bad, u=50.0, H=300.0, L=400.0)
    for kw in (dict(u=0.0, H=300.0, L=400.0), dict(u=50.0, H=-1.0, L=400.0),
               dict(u=50.0, H=300.0, L=-1.0), dict(u=math.nan, H=300.0, L=400.0)):
        with pytest.raises(ValueError):
            lit.recirculation_frequency(1, **kw)


# ===================================================== shipped results bitwise unchanged

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = '3df0bb7'          # the master P3 started from (contains TASK-20261004-01 and P2)


def _git(*args):
    """Read-only git in ROOT, GIT_* stripped from the environment; skips
    when git cannot run."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        return subprocess.run(['git', '-C', str(ROOT), *args], env=env, capture_output=True)
    except OSError as e:
        pytest.skip(f'git unavailable: {e}')


def _base_src(tmp_path, paths=('src',)) -> Path:
    """git archive BASE `paths` into tmp_path (read-only on the repository);
    skips outside a checkout whose HEAD contains BASE (an export, a
    shallow clone, a nested work tree)."""
    top = _git('rev-parse', '--show-toplevel')
    if top.returncode or not top.stdout.strip():
        pytest.skip('not a git work tree')
    if Path(top.stdout.decode().strip()).resolve() != ROOT.resolve():
        pytest.skip(f'{ROOT} is not the top level of its git work tree (a nested export)')
    if _git('merge-base', '--is-ancestor', BASE, 'HEAD').returncode != 0:
        pytest.skip(f'{BASE} is not an ancestor of HEAD in this checkout')
    if _git('cat-file', '-e', f'{BASE}:src/msrnoise/flowing.py').returncode != 0:
        pytest.skip(f'{BASE} holds no src/msrnoise in this repository')
    arc = _git('archive', BASE, *paths)
    assert arc.returncode == 0, arc.stderr
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arc.stdout, check=True)
    return base/'src'


def _here_src() -> Path:
    import msrnoise
    return Path(msrnoise.__file__).resolve().parents[1]


def _env(src: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['PYTHONPATH'] = str(src)
    return env


@pytest.mark.skipif(shutil.which('git') is None, reason='git unavailable')
def test_existing_numerics_bitwise_equal_to_base(tmp_path):
    """The computations P3's code passes through, called with the base's API
    (tests/fixtures/p3_base_workload.py: static, harmonic and source
    references, FV, shooting, criticality, point sources and Green's
    functions on reflecting, zero_flux and mixed faces, one and two groups;
    the existing perturbation sources; literature closed forms), equal bit
    for bit in two interpreters (same machine, kernel and threads)."""
    base = _base_src(tmp_path)
    script = ROOT/'tests'/'fixtures'/'p3_base_workload.py'
    outs = {}
    for key, src in (('base', base), ('new', _here_src())):
        out = tmp_path/f'{key}.npz'
        p = subprocess.run([sys.executable, str(script), str(out)], env=_env(src), cwd=tmp_path,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        outs[key] = np.load(out)
    a, b = outs['base'], outs['new']
    assert set(a.files) == set(b.files) and len(a.files) >= 190
    bad = [k for k in a.files if not (a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                      and a[k].tobytes() == b[k].tobytes())]
    assert not bad, bad


CASES = ('t1_infinite_medium_1g', 't1_flowing_slab_1g', 't1_loop_delay_1g', 't1_flowing_slab_2g')


@pytest.mark.skipif(os.environ.get('MSRNOISE_P3_WORKFLOWS') != '1' or shutil.which('git') is None,
                    reason='opt-in: MSRNOISE_P3_WORKFLOWS=1 (the four case workflows and '
                           'verify_review on the base and this tree, ~40 s)')
def test_shipped_workflows_bitwise_equal_to_base(tmp_path):
    """The card's every-phase rule: the four case workflows and verify_review
    give npz arrays equal bit for bit to the base except source_sha256;
    run_case manifests differ only in source_sha256, the npz sha256 and
    timestamp_utc (the thread count is the environment's, the same for both)."""
    base = _base_src(tmp_path, ('src', 'tests', 'configs'))   # verify_review runs its tests
    res = {}
    for key, src in (('base', base), ('new', _here_src())):
        for case in CASES:
            out = tmp_path/key/case
            p = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_case',
                                str(ROOT/'configs'/'cases'/f'{case}.yaml'), '--output-dir',
                                str(out)], env=_env(src), cwd=ROOT, capture_output=True, text=True)
            assert p.returncode == 0, (key, case, p.stderr)
            res[(key, case)] = out
        out = tmp_path/key/'review'
        p = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.verify_review',
                            '--output-dir', str(out)], env=_env(src), cwd=ROOT,
                           capture_output=True, text=True)
        assert p.returncode == 0, (key, p.stderr)
        res[(key, 'review')] = out
    for item in CASES+('review',):
        a, b = res[('base', item)], res[('new', item)]
        npzs = sorted(x.name for x in a.glob('*.npz'))
        assert npzs and npzs == sorted(x.name for x in b.glob('*.npz'))
        for name in npzs:
            za, zb = np.load(a/name), np.load(b/name)
            assert set(za.files) == set(zb.files)
            bad = [k for k in za.files if k != 'source_sha256' and not (
                za[k].dtype == zb[k].dtype and za[k].shape == zb[k].shape
                and za[k].tobytes() == zb[k].tobytes())]
            assert not bad, (item, name, bad)
        if item != 'review':
            import json
            ma = json.loads((a/'manifest.json').read_text())
            mb = json.loads((b/'manifest.json').read_text())

            def strip(m):
                m = dict(m)
                for k in ('source_sha256', 'timestamp_utc', 'artifacts_sha256', 'npz_sha256',
                          'artifact_sha256', 'wall_time_s'):
                    m.pop(k, None)
                return m
            assert strip(ma) == strip(mb), item
