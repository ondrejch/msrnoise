"""TASK-20261003-01 P3 repair (REV-906751b-01): three paths of the exact
propagating forcing (flowing.propagating_reference_cell_averages) that the
P3 suite left without a killing test.

* The prompt-fission row of the forcing block carries the delayed fraction
  of the FISSIONING group h, chi_p,g (1 - beta_h) dnu_sigma_f,h phi0_h
  (AGENTS.md, multigroup prompt fission). The P3 two-group set has equal
  per-group totals (4.0e-3 in both groups), on which the receiving group's
  beta_g gives the same block; here the totals are 4.0e-3 and 2.5e-3
  (verifier mutant V2).
* regions=: each region's own block (its chi_prompt, and its nu_sigma_f
  in the velocity term -du dC0/dx, dC0/dx = (sum_h beta_ih nu_sigma_f,h
  phi0_h - lambda_i C0_i)/u), its own steady matrices and its own fission
  production in the unit-production normalization (verifier mutant V7).
* A supplied critical sigma_a whose steady null state is a higher mode is
  refused ("not a positive fundamental mode"; verifier mutant V8).

Independent references, written by the test author (no msrnoise code is
reproduced): tests/propagating_exact.py, the eigen-mode closed form of the
documented equations (Slab, one uniform region; Regions, piecewise uniform,
the whole state continuous at each interface, J = +D phi'); the critical
scale of every region's sigma_a from the decimal transfer-matrix
determinant of tests/exact_flowing.py (slab_critical_scale, 40 digits;
msrnoise's root serves only as the walk's starting point); the higher
modes from the sign changes of the test author's own double-precision
determinant. Media at D != 1, zero_flux and reflecting faces, a loop
(tau, r) and an open inlet.
"""
from __future__ import annotations

import numpy as np
import pytest

from msrnoise import flowing, mesh

import exact_flowing as ef
import propagating_exact as pe

ZF = ('zero_flux', 'zero_flux')
RF = ('reflecting', 'reflecting')
ZR = ('zero_flux', 'reflecting')

# one group (as tests/test_literature_p3.py) and a second, less reactive medium
MED1 = dict(D=1.3, v=2.0e5, sigma_a=0.01, nu_sigma_f=0.0125, u=40.)
MEDR = dict(D=0.8, v=1.0e5, sigma_a=0.006, nu_sigma_f=0.004, u=40.)
PRE1 = [{'beta': 0.0065, 'lambda': 0.08}]
L1, X1, TAU1, R1 = 80., 50., 3., 0.9
# two groups; per-group delayed totals 4.0e-3 (fast) and 2.5e-3 (thermal)
MED2 = dict(D=[1.4, 0.9], v=[1.5e7, 3.0e5], sigma_a=[2.0e-3, 1.2e-2],
            nu_sigma_f=[1.5e-3, 1.9e-2], u=25.0, scatter=[[0., 0.], [1.1e-2, 0.]],
            chi_prompt=[0.97, 0.03])
MED2B = dict(D=[1.1, 0.6], v=[1.2e7, 2.5e5], sigma_a=[3.0e-3, 9.0e-3],
             nu_sigma_f=[1.0e-3, 1.2e-2], u=25.0, scatter=[[0., 0.], [9.0e-3, 0.]],
             chi_prompt=[0.8, 0.2])
PRE2U = [{'beta': [3.0e-3, 2.0e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]},
         {'beta': [1.0e-3, 0.5e-3], 'lambda': 0.6, 'chi': [1.0, 0.0]}]
L2, X2, TAU2, R2 = 50., 30., 4., 0.8

FORCINGS1 = {'A': {'sigma_a': 1.0e-4}, 'F': {'nu_sigma_f': 2.0e-4}, 'U': {'u': 0.8},
             'AFU': {'sigma_a': 1.0e-4, 'nu_sigma_f': -3.0e-4, 'u': 0.5}}
FORCINGS2 = {'AFU': {'sigma_a': [5.0e-5, 2.0e-4], 'nu_sigma_f': [2.0e-4, 6.0e-4], 'u': 0.3},
             'F': {'nu_sigma_f': [2.0e-4, 6.0e-4]}, 'U': {'u': 0.3}}
# measured on owl, native and Haswell kernels: responses (cell averages and points)
# <= 2.9e-11, returned sources <= 9.3e-12 (both limited by the two methods'
# null states); error estimates <= 3.5e-11
TOL = 1e-9


def _lr(bc):
    return dict(left=bc[0], right=bc[1])


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a-b).max()/np.abs(b).max())


_ROOTS: dict = {}


def _decimal_scale(parts, pre, tau, r, bc, guess) -> float:
    """The common sigma_a factor of every region and group at which the
    decimal steady determinant changes sign (40 digits), near guess."""
    key = (repr(parts), repr(pre), tau, r, bc)
    if key not in _ROOTS:
        _ROOTS[key] = float(ef.slab_critical_scale(parts, pre, tau, r, float(guess), prec=40,
                                                   rel=1e-6, bc=bc))
    return _ROOTS[key]


def _supplied(root: dict, f: float):
    """sigma_a supplied to msrnoise: f times the root medium's (scalar for one group)."""
    sa = np.asarray(root['sigma_a'], dtype=float)*f
    return float(sa) if sa.ndim == 0 else [float(s) for s in sa]


def _scaled(med: dict, root: dict, sigma_a) -> dict:
    """A region medium at the supplied root sigma_a: every region's sigma_a
    times sigma_a / sigma_a,root, per group (the documented criticality scale)."""
    scale = np.asarray(sigma_a, dtype=float)/np.asarray(root['sigma_a'], dtype=float)
    sa = np.asarray(med['sigma_a'], dtype=float)*scale
    return dict(med, sigma_a=(float(sa) if sa.ndim == 0 else [float(s) for s in sa]))


def _regions(med_a, med_b, x, L):
    """msrnoise regions=: med_a on [0, x], med_b on [x, L]."""
    return [dict(x0=0., x1=x, medium=med_a), dict(x0=x, x1=L, medium=med_b)]


def _compare(res, ex, edges, x, G: int, C: int, tol: float = TOL):
    """Every group's flux and every family's C (cell averages and points),
    and the returned exact source cell averages (source_n (G, n) on the
    neutron balance, source_c on the conservative precursor row)."""
    cav = ex['cells'](edges)
    pts = ex['at'](x)
    phi = np.atleast_2d(res['phi'])
    phx = np.atleast_2d(res['phi_x'])
    assert phi.shape == (G, len(edges)-1) and len(res['C']) == C
    for g in range(G):
        assert _rel(phi[g], cav[2*g]) <= tol, ('phi', g)
        assert np.abs(phx[g]-pts[2*g]).max() <= tol*np.abs(cav[2*g]).max(), ('phi_x', g)
    for i in range(C):
        assert _rel(res['C'][i], cav[2*G+i]) <= tol, ('C', i)
        assert np.abs(res['C_x'][i]-pts[2*G+i]).max() <= tol*np.abs(cav[2*G+i]).max(), ('C_x', i)
    q, sc = ex['source_cells'](edges)
    assert res['source_n'].shape == (G, len(edges)-1)
    for got, want in [(res['source_n'][g], q[g]) for g in range(G)] + \
            [(res['source_c'][i], sc[i]) for i in range(C)]:
        if np.abs(want).max() == 0:
            assert np.abs(got).max() == 0
        else:
            assert np.abs(got-want).max() <= tol*np.abs(want).max()


# ===================================================== the test author's reference

def test_regions_reference_reduces_to_the_one_region_slab():
    """Regions with the same medium on both sides of x = 50 cm equals the
    one-region eigen-mode Slab (the interface rows, the global wave
    exp(-i k x) and the piecewise production integral). Measured <= 8.3e-13
    (both kernels)."""
    sa = flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1, **_lr(ZF))
    m = dict(MED1, sigma_a=sa)
    sl = pe.Slab(m, PRE1, L1, TAU1, R1, ZF)
    rg = pe.Regions([(0., X1, m), (X1, L1, m)], PRE1, TAU1, R1, ZF)
    e = np.linspace(0., L1, 41)
    x = [0., 13.7, X1, 63.1, L1]
    assert _rel(rg.steady_cells(e), sl.steady_cells(e)) <= 1e-12
    assert _rel(rg.steady_points(x), sl.steady_points(x)) <= 1e-12
    for name in ('A', 'U', 'AFU'):
        a, b = sl.propagating(1.7, FORCINGS1[name]), rg.propagating(1.7, FORCINGS1[name])
        assert _rel(b['cells'](e), a['cells'](e)) <= 1e-10
        assert _rel(b['at'](x), a['at'](x)) <= 1e-10
        assert _rel(np.vstack(b['source_cells'](e)), np.vstack(a['source_cells'](e))) <= 1e-10


def test_regions_reference_two_region_steady_state():
    """The two-region roots: the test author's double-precision determinant
    agrees with the decimal one; at the root the steady state is the
    positive fundamental, continuous at the interface, with unit fission
    production over both regions."""
    parts = [(0., X1, MED1), (X1, L1, MEDR)]
    guess = flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1,
                                     regions=_regions(MED1, MEDR, X1, L1), **_lr(ZF))/MED1['sigma_a']
    f = _decimal_scale(parts, PRE1, TAU1, R1, ZF, guess)
    assert pe.critical_regions(parts, PRE1, TAU1, R1, ZF, guess=f, rel=1e-9) == \
        pytest.approx(f, rel=1e-13)
    sa = _supplied(MED1, f)
    rg = pe.Regions([(0., X1, _scaled(MED1, MED1, sa)), (X1, L1, _scaled(MEDR, MED1, sa))],
                    PRE1, TAU1, R1, ZF)
    z = rg.steady_points(np.linspace(0., L1, 401))
    assert np.abs(z.imag).max() <= 1e-12*np.abs(z.real).max()
    assert np.all(z[0, 1:-1].real > 0) and np.all(z[2].real > 0)
    st = rg.steady()
    left, right = (st['V'][r]@(st['c'][r]*np.exp(st['mu'][r]*(X1-st['ref'][r]))) for r in (0, 1))
    assert np.abs(left-right).max() <= 1e-13*np.abs(z).max()
    e = np.linspace(0., L1, 81)
    av = rg.steady_cells(e)[0].real
    prod = np.sum(np.where(e[:-1] < X1, MED1['nu_sigma_f'], MEDR['nu_sigma_f'])*av)*(L1/80)
    assert prod == pytest.approx(1.0, rel=1e-12)


# ===================================================== V2: the fissioning group's beta

@pytest.mark.parametrize('bc, tau, r', [(ZF, TAU2, R2), (ZF, None, 1.0), (RF, TAU2, R2)])
@pytest.mark.parametrize('w', [0.4, 2.5])
def test_propagating_two_groups_unequal_delayed_fractions(bc, tau, r, w):
    """G = 2, per-group delayed totals 4.0e-3 / 2.5e-3 (families with their
    own delayed spectra), per-group amplitudes in both groups and a speed
    perturbation, at a supplied decimal root; zero_flux and reflecting
    faces, loop and open inlet. Response, points and both returned source
    layouts against the eigen-mode closed form (measured <= 2.9e-11). The
    receiving group's beta_g in the prompt row moves the closed-form flux
    by 1.4e-3 to 1.8e-3 relative (REV-906751b-01, V2)."""
    guess = flowing.critical_sigma_a(MED2, PRE2U, L2, tau, r, **_lr(bc))[0]
    f = _decimal_scale([(0., L2, MED2)], PRE2U, tau, r, bc, guess)
    sa = _supplied(MED2, f)
    m = dict(MED2, sigma_a=sa)
    forcing = FORCINGS2['AFU']
    x = [0., 20., L2]
    res = flowing.propagating_reference_cell_averages(
        m, PRE2U, mesh.slab_1d(L2, 35), w, tau, r, forcing, x=x, sigma_a=sa, **_lr(bc))
    assert np.array_equal(res['sigma_a'], sa) and 0 <= res['error_estimate'] <= 1e-9
    ex = pe.Slab(m, PRE2U, L2, tau, r, bc).propagating(w, forcing)
    _compare(res, ex, np.linspace(0., L2, 36), x, 2, 2)


class _ReceivingBeta(pe.Slab):
    """The closed form with the RECEIVING group's beta in the prompt row,
    chi_p,g (1 - beta_g) sum_h dnsf_h phi0_h (wrong; used only to size the
    difference the V2 test must see)."""

    def _mode_forcing(self, dsa, dnsf, du, velocity_form='advective', k=0.):
        F = super()._mode_forcing(dsa, dnsf, du, velocity_form=velocity_form, k=k)
        st = self.steady()
        dn = pe._vec(dnsf, self.G)
        for j in range(self.n):
            phi = st['V'][[2*g for g in range(self.G)], j]*st['c'][j]
            for g in range(self.G):
                right = self.chi_p[g]*np.sum((1-self.btot)*dn*phi)
                wrong = self.chi_p[g]*(1-self.btot[g])*np.sum(dn*phi)
                F[2*g+1, j] += right-wrong
        return F


def test_unequal_delayed_fractions_are_visible():
    """The test set is not degenerate for V2: the per-group totals differ
    (4.0e-3, 2.5e-3), and the receiving group's beta moves the closed-form
    flux by >= 1e-5 relative in every group (measured 1.8e-3; 10^4 x TOL);
    on the P3 set PRE2 (equal totals) the two forms agree to roundoff."""
    btot = np.sum([p['beta'] for p in PRE2U], axis=0)
    assert abs(btot[0]-4.0e-3) <= 1e-18 and abs(btot[1]-2.5e-3) <= 1e-18
    guess = flowing.critical_sigma_a(MED2, PRE2U, L2, TAU2, R2, **_lr(ZF))[0]
    f = _decimal_scale([(0., L2, MED2)], PRE2U, TAU2, R2, ZF, guess)
    m = dict(MED2, sigma_a=_supplied(MED2, f))
    e = np.linspace(0., L2, 36)
    for w in (0.4, 2.5):
        right = pe.Slab(m, PRE2U, L2, TAU2, R2, ZF).propagating(w, FORCINGS2['AFU'])['cells'](e)
        wrong = _ReceivingBeta(m, PRE2U, L2, TAU2, R2, ZF).propagating(
            w, FORCINGS2['AFU'])['cells'](e)
        for g in range(2):
            assert _rel(wrong[2*g], right[2*g]) >= 1e-5
    pre_eq = [{'beta': [3.0e-3, 2.5e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]},
              {'beta': [1.0e-3, 1.5e-3], 'lambda': 0.6, 'chi': [1.0, 0.0]}]
    a = pe.Slab(m, pre_eq, L2, TAU2, R2, ZF)
    b = _ReceivingBeta(m, pre_eq, L2, TAU2, R2, ZF)
    F1, F2 = a._mode_forcing(0., [2.0e-4, 6.0e-4], 0.), b._mode_forcing(0., [2.0e-4, 6.0e-4], 0.)
    assert np.abs(F1-F2).max() <= 1e-14*np.abs(F1).max()


# ===================================================== V7: regions=

@pytest.mark.parametrize('name', ['A', 'F', 'U', 'AFU'])
@pytest.mark.parametrize('w', [0.7, 6.0])
def test_propagating_two_regions_one_group(name, w):
    """Fuel MED1 on [0, 50] cm, a less reactive medium (D = 0.8 cm, its own
    v, sigma_a, nu_sigma_f) on [50, 80] cm, zero_flux faces, 3 s loop,
    r = 0.9, at the decimal root supplied as sigma_a (every region's
    sigma_a scaled by the root medium's factor). Cell averages, points
    (the interface included) and the returned sources against the test
    author's piecewise eigen-mode solution. Measured <= 4e-12. The
    region-dependent parts of the forcing are the velocity term's
    nu_sigma_f (U, AFU), the steady state and the production integral."""
    parts = [(0., X1, MED1), (X1, L1, MEDR)]
    regs = _regions(MED1, MEDR, X1, L1)
    guess = flowing.critical_sigma_a(MED1, PRE1, L1, TAU1, R1, regions=regs,
                                     **_lr(ZF))/MED1['sigma_a']
    f = _decimal_scale(parts, PRE1, TAU1, R1, ZF, guess)
    sa = _supplied(MED1, f)
    x = [0., 13.7, X1, 63.1, L1]
    res = flowing.propagating_reference_cell_averages(
        MED1, PRE1, mesh.slab_1d(L1, 40), w, TAU1, R1, FORCINGS1[name], x=x, regions=regs,
        sigma_a=sa, **_lr(ZF))
    assert res['sigma_a'] == sa and 0 <= res['error_estimate'] <= 1e-9
    rg = pe.Regions([(0., X1, _scaled(MED1, MED1, sa)), (X1, L1, _scaled(MEDR, MED1, sa))],
                    PRE1, TAU1, R1, ZF)
    _compare(res, rg.propagating(w, FORCINGS1[name]), np.linspace(0., L1, 41), x, 1, 1)


@pytest.mark.parametrize('name', ['AFU', 'F', 'U'])
@pytest.mark.parametrize('w', [0.4, 2.5])
def test_propagating_two_regions_two_groups(name, w):
    """G = 2 on [0, 30] cm (MED2) and [30, 50] cm (MED2B: its own D, v,
    sigma_a, nu_sigma_f, downscatter and prompt spectrum chi_prompt =
    (0.8, 0.2) against (0.97, 0.03)), two families, unequal per-group
    delayed totals, a 4 s loop, r = 0.8, zero_flux faces. Measured <= 3e-11."""
    parts = [(0., X2, MED2), (X2, L2, MED2B)]
    regs = _regions(MED2, MED2B, X2, L2)
    guess = flowing.critical_sigma_a(MED2, PRE2U, L2, TAU2, R2, regions=regs, **_lr(ZF))[0]
    f = _decimal_scale(parts, PRE2U, TAU2, R2, ZF, guess)
    sa = _supplied(MED2, f)
    x = [0., 20., X2, L2]
    res = flowing.propagating_reference_cell_averages(
        MED2, PRE2U, mesh.slab_1d(L2, 25), w, TAU2, R2, FORCINGS2[name], x=x, regions=regs,
        sigma_a=sa, **_lr(ZF))
    assert 0 <= res['error_estimate'] <= 1e-9
    rg = pe.Regions([(0., X2, _scaled(MED2, MED2, sa)), (X2, L2, _scaled(MED2B, MED2, sa))],
                    PRE2U, TAU2, R2, ZF)
    _compare(res, rg.propagating(w, FORCINGS2[name]), np.linspace(0., L2, 26), x, 2, 2)


# ===================================================== V8: a supplied higher mode

# (faces, the critical sigma_a of the fundamental, of the higher modes) on
# MED1, L = 80 cm, 3 s loop, r = 0.9: every sign change of the test author's
# own steady determinant in sigma_a in [1e-4, 1.25e-2] (pe.det_roots, 1000
# cells, brentq; exact doubles as found on owl). The supplied values are
# these doubles; the test re-derives each as a sign change.
HIGHER = [
    (ZF, 0.01043509701943956, (0.004399821746830991,)),
    (RF, 0.01244472518153486, (0.010414145248452935, 0.004399749428672871)),
    (ZR, 0.011938665635098624, (0.007910487593694207,)),
]


@pytest.mark.parametrize('bc, fundamental, higher', HIGHER)
def test_propagating_refuses_a_supplied_higher_mode(bc, fundamental, higher):
    """The pinned roots are all the det roots there (re-found to 1e-12;
    each a det sign change within 1 -+ 1e-9). The largest has a positive
    flux and is accepted. Each lower one is critical for a mode whose
    flux changes sign (min/max of the eigen-mode flux below -0.9) and is
    refused, after the criticality and determinacy checks, which it passes:
    'not a positive fundamental mode'. Without that refusal the zero_flux
    mode-2 root 0.0043998 is returned (REV-906751b-01, V8)."""
    det = lambda s: pe._real_det(dict(MED1, sigma_a=s), PRE1, L1, TAU1, R1, bc)
    pinned = (fundamental,)+higher
    roots = pe.det_roots(det, 1e-4, 0.0125, 1000)
    assert len(roots) == len(pinned)
    for got, sa in zip(roots, pinned):
        assert got == pytest.approx(sa, rel=1e-12)
        assert det(sa*(1-1e-9))*det(sa*(1+1e-9)) < 0
    m = mesh.slab_1d(L1, 40)
    forcing = {'sigma_a': 1.0e-4, 'nu_sigma_f': 2.0e-4}
    xs = np.linspace(0., L1, 801)[1:-1]
    for k, sa in enumerate(pinned):
        z = pe.Slab(dict(MED1, sigma_a=sa), PRE1, L1, TAU1, R1, bc).steady_points(xs)[0].real
        ratio = z.min()/np.abs(z).max()
        if k == 0:
            assert ratio > 0
            r = flowing.propagating_reference_cell_averages(MED1, PRE1, m, 1.0, TAU1, R1,
                                                            forcing, sigma_a=sa, **_lr(bc))
            assert r['sigma_a'] == sa
            continue
        assert ratio < -0.9
        with pytest.raises(ValueError, match='not a positive fundamental mode'):
            flowing.propagating_reference_cell_averages(MED1, PRE1, m, 1.0, TAU1, R1,
                                                        forcing, sigma_a=sa, **_lr(bc))
