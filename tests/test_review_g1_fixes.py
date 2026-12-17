"""Regression tests for review.g1.md H1, M1, M4, M5, M7 and review.m1.md
(Makefile), task TASK-20261001-04.

Each test pins the physically correct behavior derived independently of the
implementation:

* H1: toy vacuum boundary with extrapolation distance d = 0.7105*D, i.e. the
  flux extrapolates linearly to zero a distance d outside each face
  (phi(0) - d*phi'(0) = 0, phi(L) + d*phi'(L) = 0), for any D.
* M1: a pattern frozen in salt moving at u, cos(k*(x - u*t)), has the complex
  amplitude exp(-i*k*x) under exp(+i*omega*t) with omega = k*u; a point
  downstream by dx lags by k*dx: cross-phase arg(Y(x+dx)*conj(Y(x))) = -k*dx.
* M4: the fundamental criticality root has a positive WHOLE profile; an
  energy-higher mode (positive fast, negative thermal flux) is not accepted.
  A precursor family with beta = 0 (or roundoff-level beta) holds no
  population (C_i == 0 exactly) and must not veto the fundamental.
* M5: a non-critical sigma_a has no steady state and must be rejected.
* M7: the delayed fraction limit is sum_i beta_ig < 1 for each group g.
* Makefile: `make case` writes to a fresh --output-dir; `make clean` never
  touches 00runs/.

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, mesh, operators, perturbations

import exact_flowing as exact      # tests/exact_flowing.py (independent truth)
from path_probe import readable_file

REPO_ROOT = Path(__file__).parents[1]
L = 100.
TAU = 8.


def _order(e1: float, e2: float) -> float:
    return float(np.log2(e1/e2))


# --------------------------------------------------------------------------
# H1: vacuum boundary, extrapolation distance 0.7105*D for D != 1.
# --------------------------------------------------------------------------

def _vacuum_slab_cell_averages(m, D: float, sigma_a: float, q: float = 1.):
    """Cell averages of the exact solution of D*phi'' - sigma_a*phi + q = 0 on
    [0, L] with linear extrapolation to zero at distance d = 0.7105*D outside
    each face: phi = Q*(1 - A*cosh(k*(x - L/2))), Q = q/sigma_a,
    k = sqrt(sigma_a/D); phi(0) = d*phi'(0) gives
    A = (1/d)/(k*sinh(k*L/2) + cosh(k*L/2)/d)."""
    d = 0.7105*D
    k = np.sqrt(sigma_a/D)
    Q = q/sigma_a
    A = (1./d)/(k*np.sinh(k*L/2) + np.cosh(k*L/2)/d)
    a = m.cell_centers - m.cell_widths/2
    b = a + m.cell_widths
    integ = (np.sinh(k*(b-L/2)) - np.sinh(k*(a-L/2)))/k
    return Q*((b-a) - A*integ)/(b-a)


def _rel_err(x, ref) -> float:
    return float(np.abs(np.asarray(x)-ref).max()/np.abs(ref).max())


def test_h1_vacuum_slab_d2_matches_analytic_first_order():
    med = dict(D=2., v=2e5, sigma_a=.02, nu_sigma_f=0., u=20.)
    pre = [{'beta': 0.0, 'lambda': .0784}]
    errs = []
    for n in (32, 64, 128, 256):
        m = mesh.slab_1d(L, n)
        phi, _ = flowing.solve_coupled(m, med, pre, 0., None, 1., source_n=1.,
                                       left='vacuum', right='vacuum')
        errs.append(_rel_err(phi, _vacuum_slab_cell_averages(m, 2., .02)))
    # First-order FV faces: ~1.5 % at n = 256. The pre-fix extrapolation
    # distance 0.7105*D**2 instead saturates at ~9 % (negative order).
    assert errs[-1] < .03
    for e1, e2 in zip(errs, errs[1:]):
        assert abs(_order(e1, e2) - 1.) < .3, errs


def test_h1_vacuum_two_group_decoupled_d1_d4():
    # No scattering, no delayed neutrons: two independent 1-G vacuum slabs.
    med = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.02, .03],
               nu_sigma_f=[0., 0.], u=20., scatter=[[0., 0.], [0., 0.]],
               chi_prompt=[1., 0.])
    pre = [{'beta': [0., 0.], 'chi': [1., 0.], 'lambda': .0784}]
    errs = []
    for n in (32, 64, 128, 256):
        m = mesh.slab_1d(L, n)
        phi, _ = flowing.solve_coupled(m, med, pre, 0., None, 1., source_n=1.,
                                       left='vacuum', right='vacuum')
        errs.append([_rel_err(phi[g], _vacuum_slab_cell_averages(m, D, sa))
                     for g, (D, sa) in enumerate(((1., .02), (4., .03)))])
    errs = np.array(errs)
    assert np.all(errs[-1] < .03), errs  # pre-fix group 1 (D = 4): ~30 %
    for g in range(2):
        for e1, e2 in zip(errs[:, g], errs[1:, g]):
            assert abs(_order(e1, e2) - 1.) < .3, errs


def test_h1_vacuum_d1_unchanged():
    # D = 1: d = 0.7105 under both the old and the corrected rule; the FV
    # result is the leakage() stencil, whose vacuum coefficient is 1/0.7105.
    med = dict(D=1., v=2e5, sigma_a=.02, nu_sigma_f=0., u=20.)
    pre = [{'beta': 0.0, 'lambda': .0784}]
    m = mesh.slab_1d(L, 64)
    blk = flowing.coupled_block(m, med, pre, 0., None, 1.,
                                left='vacuum', right='vacuum').toarray()
    ref = flowing.coupled_block(m, med, pre, 0., None, 1.).toarray()
    dx = m.cell_widths[0]
    diff = blk - ref
    expect = np.zeros_like(diff)
    expect[0, 0] = expect[m.n_cells-1, m.n_cells-1] = 1./(0.7105*dx)
    # Vacuum adds g/dx removal on each boundary cell; sign follows the block.
    assert np.allclose(np.abs(diff), np.abs(expect), rtol=1e-12, atol=0.)
    phi, _ = flowing.solve_coupled(m, med, pre, 0., None, 1., source_n=1.,
                                   left='vacuum', right='vacuum')
    assert _rel_err(phi, _vacuum_slab_cell_averages(m, 1., .02)) < .1


def test_h1_vacuum_boundary_coefficient_independent_of_d():
    # The coupled block's vacuum boundary term is g/dx with g = 1/0.7105 for
    # every D (extrapolation distance D/g = 0.7105*D).
    m = mesh.slab_1d(L, 16)
    pre = [{'beta': 0.0, 'lambda': .0784}]
    dx = m.cell_widths[0]
    for D in (.5, 2., 4.):
        med = dict(D=D, v=2e5, sigma_a=.02, nu_sigma_f=0., u=20.)
        vac = flowing.coupled_block(m, med, pre, 0., None, 1.,
                                    left='vacuum', right='vacuum').toarray()
        refl = flowing.coupled_block(m, med, pre, 0., None, 1.).toarray()
        for i in (0, m.n_cells-1):
            assert abs(abs(vac[i, i]-refl[i, i])*dx*0.7105 - 1.) < 1e-12, D


# --------------------------------------------------------------------------
# M1: advected (travelling) wave shape and its cross-phase.
# --------------------------------------------------------------------------

K_ADV, U_ADV = 2*np.pi/50., 20.


def _wrapped_phase_close(phase, expected, tol=1e-12) -> bool:
    return bool(np.all(np.abs(np.exp(1j*np.asarray(phase))
                              - np.exp(1j*np.asarray(expected))) < tol))


def test_m1_advected_wave_shape_is_travelling():
    m = mesh.slab_1d(L, 64)
    k, u = K_ADV, U_ADV
    shape = perturbations.advected_wave_shape(m, k, u, k*u)
    x = m.cell_centers
    np.testing.assert_allclose(shape, np.exp(-1j*k*x), rtol=0., atol=1e-14)
    omega = k*u
    for t in (0., .1, .37, 1.3):
        np.testing.assert_allclose(np.real(shape*np.exp(1j*omega*t)),
                                   np.cos(k*(x-u*t)), rtol=0., atol=1e-13)


def _cross_phase(y, i: int, j: int) -> float:
    """Phase of y_j relative to y_i, arg(y_j*conj(y_i)) (CSD convention
    S_ji = E[Y_j conj(Y_i)])."""
    return float(np.angle(y[j]*np.conj(y[i])))


def test_m1_source_cross_phase_is_minus_k_dx():
    m = mesh.slab_1d(L, 64)
    k, u = K_ADV, U_ADV
    shape = perturbations.advected_wave_shape(m, k, u, k*u)
    x = m.cell_centers
    phi0 = 1. + .5*np.cos(np.pi*x/L)          # positive, non-uniform
    phi0_2g = np.vstack([phi0, .3*phi0])
    pre = [{'beta': [.004, .003], 'chi': [.4, .6], 'lambda': .0784},
           {'beta': [.0025, .0015], 'chi': [.7, .3], 'lambda': .3}]
    b_abs = perturbations.absorption_source(phi0, shape, 1e-6)[0]
    b_td = perturbations.temperature_density_source(phi0, shape, 5., .002)[0]
    # chi_prompt with both entries nonzero, so both neutron rows carry the
    # travelling phase (TASK-20261004-01: required for G >= 2).
    b_n, b_c = perturbations.fission_forcing(phi0_2g, shape, 1e-5, pre, group=None,
                                             chi_prompt=[.6, .4])
    pairs = [(10, 11), (10, 20), (5, 40), (30, 33)]
    for y in (b_abs, b_td, b_n[0], b_n[1], b_c[0], b_c[1]):
        assert np.iscomplexobj(y)
        for i, j in pairs:
            dx = x[j]-x[i]
            assert _wrapped_phase_close(_cross_phase(y, i, j), -k*dx), (i, j)
        # Unit-modulus shape: magnitude is the real-shape magnitude.
        np.testing.assert_allclose(np.abs(y), np.abs(y[0])/phi0[0]*phi0,
                                   rtol=1e-12)


def test_m1_flux_response_cross_phase_is_minus_k_dx():
    # Deeply subcritical, no fission/precursors: the interior FV operator is
    # translation invariant and exp(-i k x) is its exact interior eigenvector,
    # so the flux response far from the walls (diffusion length ~3 cm) carries
    # the source's travelling phase: detector cross-phase -k*dx at omega = k*u.
    n = 128
    m = mesh.slab_1d(L, n)
    k, u = K_ADV, U_ADV
    omega = k*u
    med = dict(D=1., v=2.2e5, sigma_a=.1, nu_sigma_f=0., u=u)
    pre = [{'beta': 0.0, 'lambda': .0784}]
    shape = perturbations.advected_wave_shape(m, k, u, omega)
    b = perturbations.absorption_source(np.ones(n), shape, 1e-6)[0]
    phi, _ = flowing.solve_coupled(m, med, pre, omega, TAU, 1., source_n=b)
    x = m.cell_centers
    i, j = int(np.argmin(np.abs(x-40.))), int(np.argmin(np.abs(x-60.)))
    for jj in (j, i+3, i+17):
        dphase = _cross_phase(phi, i, jj)
        expect = -k*(x[jj]-x[i])
        assert abs(np.angle(np.exp(1j*(dphase-expect)))) < 1e-4, (jj, dphase, expect)


def test_m1_real_shapes_unchanged():
    m = mesh.slab_1d(L, 32)
    x = m.cell_centers
    phi0 = 1. + .5*np.cos(np.pi*x/L)
    shape = perturbations.cosine_mode(m, 2*np.pi/L)
    b = perturbations.absorption_source(phi0, shape, 1e-6)[0]
    assert np.array_equal(b, (-1e-6*np.asarray(shape, dtype=float)*phi0).astype(complex))
    bt = perturbations.temperature_density_source(phi0, shape, 5., .002)[0]
    assert np.array_equal(bt, (.002*5.*np.asarray(shape, dtype=float)*phi0).astype(complex))
    pre = [{'beta': .0065, 'lambda': .0784}]
    bn, bc = perturbations.fission_forcing(phi0, shape, 1e-5, pre)
    np.testing.assert_allclose(bn[0], (1-.0065)*1e-5*shape*phi0, rtol=1e-15)
    np.testing.assert_allclose(bc[0], .0065*1e-5*shape*phi0, rtol=1e-15)
    for y in (b, bt, bn, bc):
        assert np.all(np.imag(y) == 0.)


# --------------------------------------------------------------------------
# M4: whole-profile positivity of the fundamental mode.
# --------------------------------------------------------------------------
#
# Crafted 2-G reflecting medium. With one prompt fission spectrum
# (chi_prompt, TASK-20261004-01) and no precursors the steady fission
# operator has rank 1 and no positive energy-higher root exists: the product
# of the two flat roots is -(S01*nsf1 + S10*nsf2)/(sa*sa) < 0. The crafted
# medium therefore emits delayed neutrons into the THERMAL group (one
# family, beta [0, B], chi [0, 1]; prompt neutrons born fast, chi_prompt
# [1, 0]; no upscatter), which makes the steady fission rank 2. With
# tau = 0 and r = 1 every precursor returns undecayed, so the flat (B = 0)
# spatial mode is exact (C = beta.nsf.phi/lambda, flat), and the
# criticality scale f (sigma_a -> f*sigma_a) solves
#   (sa*f - a1)*(sa*f - a2) = (1 - B)*nsf2*S10,  a1 = nsf1 - S10, a2 = B*nsf2.
# The larger root f+ has a positive (phi1, phi2) null vector (fundamental);
# the smaller f- has phi2/phi1 = (sa*f- - a1)/((1 - B)*nsf2) < 0: an
# energy-higher mode whose fast flux can be oriented positive while the
# thermal flux is negative. With sa = 0.01, f+ ~ 5.03 lies outside the
# [0.25, 4] scan and f- ~ 1.96 inside it (the in-group crafted medium of
# 0.2.0 had the same structure with S01 in place of (1 - B)*nsf2).

_S10, _B = .01, .95
_NSF = (.06, .021)
_CRAFT_PRE = [{'beta': [0., _B], 'chi': [0., 1.], 'lambda': .0784}]


def _crafted(sa: float) -> dict:
    return dict(D=[1., 1.], v=[2.2e5, 1.1e4], sigma_a=[sa, sa],
                nu_sigma_f=list(_NSF), u=20., scatter=[[0., 0.], [_S10, 0.]],
                chi_prompt=[1., 0.])


def _crafted_roots(sa: float) -> tuple[float, float]:
    a1, a2 = _NSF[0]-_S10, _B*_NSF[1]
    b, c = -(a1+a2), a1*a2-(1.-_B)*_NSF[1]*_S10
    disc = np.sqrt(b*b-4*c)
    return (-b+disc)/2/sa, (-b-disc)/2/sa


def test_m4_crafted_roots_are_energy_modes():
    # Sanity of the construction itself (independent of the solver).
    fp, fm = _crafted_roots(.01)
    assert fp > 4. and .25 < fm < 4.
    a1, b = _NSF[0]-_S10, (1.-_B)*_NSF[1]
    assert (.01*fp-a1)/b > 0 > (.01*fm-a1)/b
    # Without the thermal-born delayed neutrons (B = 0: rank-1 fission,
    # every neutron born fast) the flat balance is x*(x + S10 - nsf1)
    # = nsf2*S10 in x = sa*f: the product of its roots is -nsf2*S10 < 0, so
    # no positive higher mode exists.
    x = np.roots([1., _S10-_NSF[0], -_NSF[1]*_S10])
    assert np.prod(x) < 0 and np.sum(x > 0) == 1


@pytest.mark.parametrize('pre, tau', [
    (_CRAFT_PRE, 0.), (_CRAFT_PRE, TAU), (_CRAFT_PRE, None),
    (_CRAFT_PRE+[{'beta': [0., 0.], 'chi': [1., 0.], 'lambda': .3}], 0.)])
def test_m4_critical_sigma_a_rejects_higher_energy_mode(pre, tau):
    # The only in-range root with a positive FAST profile is the energy-higher
    # mode f-; it must not be returned as the fundamental (also when an inert
    # zero-beta family, which the positivity check skips, is present).
    with pytest.raises(ValueError, match='no positive-fundamental'):
        flowing.critical_sigma_a(_crafted(.01), pre, L, tau, 1.)


def test_m4_references_reject_higher_energy_mode():
    med = _crafted(.01)
    _, fm = _crafted_roots(.01)
    sigma_a = np.array([.01, .01])*fm
    m = mesh.slab_1d(L, 40)
    # A supplied sigma_a: the refusal says so and points to the scan by
    # omitting sigma_a (TASK-20261002-01 P2), not "use the critical_sigma_a
    # fundamental root", the advice it gave whatever the cause.
    supplied = r'supplied sigma_a is not a positive fundamental mode.*omit sigma_a'
    for call in (
            lambda: flowing.static_reference_cell_averages(med, _CRAFT_PRE, L, 0., 1., m,
                                                           sigma_a=sigma_a),
            lambda: flowing.harmonic_reference_cell_averages(med, _CRAFT_PRE, m, .5, 0., 1.,
                                                             1e-6, sigma_a=sigma_a)):
        with pytest.raises(ValueError, match=supplied) as ei:
            call()
        assert 'use the critical_sigma_a' not in str(ei.value)


def test_m4_in_range_fundamental_still_selected():
    sa = .02
    fp, fm = _crafted_roots(sa)
    assert .25 < fm < fp < 4.
    # The flat mode is exact at any length: 1e-10 on 30 cm (measured
    # 1.1e-14 on the SkylakeX, Haswell, Zen and SandyBridge OpenBLAS
    # kernels); on 100 cm the conditioning bound 1e3*eps*exp(kappa*L), 1.4e-3
    # here (TASK-20261004-01 rule; measured 7.0e-12, 2.6e-10 on SandyBridge, which
    # exceeded the 1e-10 the first round applied there: REV-b861a6a round 1).
    for length in (30., L):
        f, sig = flowing.critical_sigma_a(_crafted(sa), _CRAFT_PRE, length, 0., 1.)
        gate = 1e-10 if length <= 30. else exact.conditioning_bound(
            [(0., length, _crafted(sa))], _CRAFT_PRE, (0.,), fp)
        assert abs(f-fp)/fp < gate, (length, abs(f-fp)/fp, gate)
        m = mesh.slab_1d(length, 40)
        st = flowing.static_reference_cell_averages(_crafted(sa), _CRAFT_PRE, length, 0.,
                                                    1., m, sigma_a=sig)
        for g in range(2):
            assert np.all(np.real(st['phi0'][g]) > 0)


# Known 2-G roots; the positivity fix must not move them. The in-group
# pre-fix (7b65240) values are gone with the in-group fission (0.2.0);
# since TASK-20261004-01 the expected roots are the decimal transfer-matrix
# truth (tests/exact_flowing.slab_critical_scale, 60 digits)
# of the same slabs with the prompt fission spectrum below (22 significant
# digits). Measured scan
# errors 2.5e-15, 1.6e-14, 3.0e-15 (kappa*L ~ 9.3).
_MG_CRIT = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
                nu_sigma_f=[.01, .01], u=20., scatter=[[0., .0005], [.004, 0.]],
                chi_prompt=[1., 0.])
_MG_CRIT_PRE = [{'beta': [.0065, .0065], 'chi': [.4, .6], 'lambda': .0784}]
_MED_2G = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
               nu_sigma_f=[.01, .012], u=20., scatter=[[0., .0005], [.004, 0.]],
               chi_prompt=[.7, .3])
_PRE_2G = [{'beta': [.004, .003], 'chi': [.4, .6], 'lambda': .0784},
           {'beta': [.0025, .0015], 'chi': [.7, .3], 'lambda': .3}]


@pytest.mark.parametrize('med, pre, tau, expected', [
    (_MG_CRIT, _MG_CRIT_PRE, TAU, '1.481945063338531253715'),
    (_MG_CRIT, _MG_CRIT_PRE, None, '1.480221904701161713178'),
    (_MED_2G, _PRE_2G, TAU, '1.214980758201458321119')])
def test_m4_known_two_group_roots_unchanged(med, pre, tau, expected):
    f, _ = flowing.critical_sigma_a(med, pre, L, tau, 1.)
    assert abs(f/float(expected)-1.) <= 1e-12


# --------------------------------------------------------------------------
# M5: a non-critical sigma_a has no steady state.
# --------------------------------------------------------------------------

_MED_1G = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
_PRE_1G = [{'beta': .0065, 'lambda': .0784}]


@pytest.mark.parametrize('med, pre', [(_MED_1G, _PRE_1G),
                                      (_MG_CRIT, _MG_CRIT_PRE)])
@pytest.mark.parametrize('tau', [TAU, None])
def test_m5_non_critical_sigma_a_rejected(med, pre, tau):
    crit = flowing.critical_sigma_a(med, pre, L, tau, 1.)
    sa = np.asarray(crit[1] if isinstance(crit, tuple) else crit, dtype=float)
    m = mesh.slab_1d(L, 32)
    for rel in (1e-3, -1e-3, 1e-2):
        bad = sa*(1.+rel)
        with pytest.raises(ValueError, match='critical'):
            flowing.static_reference_cell_averages(med, pre, L, tau, 1., m,
                                                   sigma_a=bad)
        with pytest.raises(ValueError, match='critical'):
            flowing.harmonic_reference_cell_averages(med, pre, m, .5, tau, 1.,
                                                     1e-6, sigma_a=bad)


@pytest.mark.parametrize('med, pre', [(_MED_1G, _PRE_1G),
                                      (_MG_CRIT, _MG_CRIT_PRE)])
def test_m5_tiny_offset_still_accepted(med, pre):
    crit = flowing.critical_sigma_a(med, pre, L, TAU, 1.)
    sa = np.asarray(crit[1] if isinstance(crit, tuple) else crit, dtype=float)
    m = mesh.slab_1d(L, 32)
    ref = flowing.static_reference_cell_averages(med, pre, L, TAU, 1., m,
                                                 sigma_a=sa)
    for rel in (1e-8, -1e-8):
        st = flowing.static_reference_cell_averages(med, pre, L, TAU, 1., m,
                                                    sigma_a=sa*(1.+rel))
        phi, phir = (np.atleast_2d(st['phi0']), np.atleast_2d(ref['phi0']))
        assert np.abs(phi-phir).max()/np.abs(phir).max() < 1e-4
        h = flowing.harmonic_reference_cell_averages(med, pre, m, .5, TAU, 1.,
                                                     1e-6, sigma_a=sa*(1.+rel))
        assert np.all(np.isfinite(np.asarray(h)))


# --------------------------------------------------------------------------
# M7: per-group delayed fraction limit.
# --------------------------------------------------------------------------

def _material(precursors: list[dict]) -> dict:
    """The shipped 2-G material (schema-valid) with its precursors replaced."""
    data = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
    data['precursors'] = precursors
    return data


_VALID_BETAS = [
    [{'beta': [.6, .6], 'chi': [.4, .6], 'lambda': .08}],
    [{'beta': [.4, .4], 'chi': [.4, .6], 'lambda': .08},
     {'beta': [.5, .5], 'chi': [.7, .3], 'lambda': .3}],
]
_INVALID_BETAS = [
    [{'beta': [.6, .1], 'chi': [.4, .6], 'lambda': .08},
     {'beta': [.5, .1], 'chi': [.7, .3], 'lambda': .3}],     # group 0: 1.1
    [{'beta': [.1, .5], 'chi': [.4, .6], 'lambda': .08},
     {'beta': [.1, .5], 'chi': [.7, .3], 'lambda': .3}],     # group 1: 1.0
    [{'beta': .5, 'chi': [.4, .6], 'lambda': .08},
     {'beta': .5, 'chi': [.7, .3], 'lambda': .3}],           # scalar: 1.0 each
    [{'beta': [.6, 0.], 'chi': [.4, .6], 'lambda': .08},
     {'beta': [.6, 0.], 'chi': [.7, .3], 'lambda': .3}],     # group 0: 1.2
]


@pytest.mark.parametrize('pre', _VALID_BETAS)
def test_m7_per_group_beta_accepted(pre):
    operators.check_precursors(pre)
    config.validate(_material(pre), 'material_set')
    m = mesh.slab_1d(L, 8)
    blk = flowing.coupled_block(m, _material(pre)['medium'], pre, .5, TAU, 1.)
    assert np.all(np.isfinite(blk.toarray()))


@pytest.mark.parametrize('pre', _INVALID_BETAS)
def test_m7_group_beta_sum_at_least_one_rejected(pre):
    with pytest.raises(ValueError):
        operators.check_precursors(pre)
    with pytest.raises(config.ConfigError, match=r'sum\(beta\)'):
        config.validate(_material(pre), 'material_set')


def test_m7_one_group_limit_unchanged():
    operators.check_precursors([{'beta': .6, 'lambda': .08},
                                {'beta': .39, 'lambda': .3}])
    with pytest.raises(ValueError):
        operators.check_precursors([{'beta': .6, 'lambda': .08},
                                    {'beta': .4, 'lambda': .3}])


# --------------------------------------------------------------------------
# Makefile (review.m1.md).
# --------------------------------------------------------------------------

_MAKEFILE = REPO_ROOT / 'Makefile'
_need_make = pytest.mark.skipif(shutil.which('make') is None
                                or not readable_file(_MAKEFILE),
                                reason='make or Makefile unavailable (absent or unreadable)')


def _make_dry(*args: str) -> str:
    r = subprocess.run(['make', '-n', '-f', str(_MAKEFILE), *args],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


@_need_make
def test_makefile_case_passes_output_dir():
    out = _make_dry('case', 'CASE=x', 'OUT=y')
    cmds = [ln for ln in out.splitlines() if 'run_case' in ln]
    assert len(cmds) == 1, out
    toks = cmds[0].split()
    assert toks[toks.index('msrnoise.workflows.run_case')+1] == 'x'
    assert '--output-dir' in toks and toks[toks.index('--output-dir')+1] == 'y'


@_need_make
def test_makefile_case_default_output_dir_is_fresh_under_00runs():
    out = _make_dry('case')
    toks = [ln for ln in out.splitlines() if 'run_case' in ln][0].split()
    dest = toks[toks.index('--output-dir')+1]
    assert dest.startswith('00runs/') and dest.rstrip('/') != '00runs/cases'


@_need_make
def test_makefile_clean_never_references_00runs():
    out = _make_dry('clean')
    assert out.strip(), 'clean recipe is empty'
    assert '00runs' not in out.replace('-path ./00runs -prune', ''), out


@_need_make
def test_makefile_clean_keeps_00runs_in_scratch_copy(tmp_path):
    work = tmp_path / 'repo'
    work.mkdir()
    shutil.copy(_MAKEFILE, work / 'Makefile')
    keep = [work/'00runs'/'cases'/'run1'/'manifest.json',
            work/'00runs'/'tmp'/'other-session'/'x.npz',
            work/'00runs'/'review_evidence'/'manifest.json',
            work/'00runs'/'cases'/'__pycache__'/'keep.pyc']
    gone = [work/'src'/'pkg'/'__pycache__'/'a.pyc',
            work/'.pytest_cache'/'v'/'x', work/'build'/'lib'/'y',
            work/'src'/'pkg.egg-info'/'PKG-INFO']
    for p in keep+gone:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x')
    r = subprocess.run(['make', 'clean'], cwd=work, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    for p in keep:
        assert p.exists(), p
    for p in gone:
        assert not p.exists(), p


# --------------------------------------------------------------------------
# M4 follow-up: a precursor family without a population must not veto the
# fundamental.
# --------------------------------------------------------------------------
#
# C_i's only source is sum_g beta_ig*nu_sigma_f_g*phi_g. With beta_i = 0 the
# family is source-free with lambda_i > 0 and a homogeneous inlet/loop
# condition, so C_i == 0 exactly: it does not feed the neutron balance, and
# the critical root, the flux and the other families' C equal those of the
# problem without it. Its computed C is roundoff of arbitrary sign, many
# orders below the carrying family's amplitude (a physical population with
# beta ~ 1e-3 would be O(1) relative). A tiny nonzero beta (1e-20) carries a
# physical C ~ 1e-20 relative, below roundoff as well, and moves the root by
# O(1e-20): it must be accepted like beta = 0.

# |C_inert|/|C_carry| bound: roundoff measures ~3e-12 on these media.
_INERT_RATIO = 1e-9


def _scalar_root(crit) -> float:
    return float(crit[0] if isinstance(crit, tuple) else crit)


def _assert_inert_family(med: dict, pre: list[dict], inert: int, tau):
    """pre[inert] has beta ~ 0; the other families carry the population."""
    carry = [q for i, q in enumerate(pre) if i != inert]
    crit_ref = flowing.critical_sigma_a(med, carry, L, tau, 1.)
    crit = flowing.critical_sigma_a(med, pre, L, tau, 1.)
    f_ref, f = _scalar_root(crit_ref), _scalar_root(crit)
    assert abs(f-f_ref) <= 1e-12*abs(f_ref)
    sa = crit[1] if isinstance(crit, tuple) else crit
    sa_ref = crit_ref[1] if isinstance(crit_ref, tuple) else crit_ref
    m = mesh.slab_1d(L, 32)
    st = flowing.static_reference_cell_averages(med, pre, L, tau, 1., m,
                                                sigma_a=sa)
    ref = flowing.static_reference_cell_averages(med, carry, L, tau, 1., m,
                                                 sigma_a=sa_ref)
    phi = np.atleast_2d(np.asarray(st['phi0']))
    phir = np.atleast_2d(np.asarray(ref['phi0']))
    assert np.all(np.real(phi) > 0)
    assert np.abs(phi-phir).max()/np.abs(phir).max() < 1e-10
    others = [i for i in range(len(pre)) if i != inert]
    peak = max(np.abs(st['C0'][i]).max() for i in others)
    assert peak > 0
    assert np.abs(st['C0'][inert]).max() <= _INERT_RATIO*peak
    for i, cr in zip(others, ref['C0']):
        assert np.abs(st['C0'][i]-cr).max()/np.abs(cr).max() < 1e-9


@pytest.mark.parametrize('tau', [TAU, None])
def test_m4_zero_beta_family_does_not_block_fundamental(tau):
    m = mesh.slab_1d(L, 32)
    pre = [{'beta': .0065, 'lambda': .0784}, {'beta': 0.0, 'lambda': .3}]
    st = flowing.static_reference_cell_averages(_MED_1G, pre, L, tau, 1., m)
    assert np.all(np.real(st['phi0']) > 0)
    # The zero-beta family holds no population (roundoff-level C), and the
    # root, flux and carrying family equal the single-family problem.
    root = flowing.critical_sigma_a(_MED_1G, pre[:1], L, tau, 1.)
    assert abs(st['sigma_a']-root) <= 1e-12*root
    assert (np.abs(st['C0'][1]).max()
            <= _INERT_RATIO*np.abs(st['C0'][0]).max())
    _assert_inert_family(_MED_1G, pre, 1, tau)


_INERT_CASES = [
    pytest.param(_MED_1G, _PRE_1G+[{'beta': 1e-20, 'lambda': .3}], 1,
                 id='1g-tiny'),
    pytest.param(_MG_CRIT,
                 _MG_CRIT_PRE+[{'beta': [1e-20, 1e-20], 'chi': [.7, .3],
                                'lambda': .3}], 1, id='2g-tiny'),
    pytest.param(_MG_CRIT,
                 _MG_CRIT_PRE+[{'beta': [1e-20, 0.], 'chi': [.7, .3],
                                'lambda': .3}], 1, id='2g-tiny-one-group'),
    pytest.param(_MG_CRIT,
                 [{'beta': [0., 0.], 'chi': [.7, .3], 'lambda': .3}]
                 + _MG_CRIT_PRE, 0, id='2g-zero-first'),
]


@pytest.mark.parametrize('med, pre, inert', _INERT_CASES)
@pytest.mark.parametrize('tau', [TAU, None])
def test_m4_tiny_or_zero_beta_family_accepted(med, pre, inert, tau):
    # A roundoff-level family alongside a normal one is accepted: the
    # multi-group root scan still finds the fundamental, the default (root
    # finding) reference path succeeds, and the family is inert.
    m = mesh.slab_1d(L, 32)
    st = flowing.static_reference_cell_averages(med, pre, L, tau, 1., m)
    assert np.all(np.real(np.atleast_2d(np.asarray(st['phi0']))) > 0)
    h = flowing.harmonic_reference_cell_averages(med, pre, m, .5, tau, 1.,
                                                 1e-6)
    assert np.all(np.isfinite(np.asarray(h)))
    _assert_inert_family(med, pre, inert, tau)


# --------------------------------------------------------------------------
# Round 2 (review r1): REV-76dadfa-01, REV-7a958b6-01, REV-372c637-01,
# REV-7a958b6-02.
# --------------------------------------------------------------------------
#
# * REV-76dadfa-01: the shipped 2-G material on a long open-inlet slab
#   (L >= 300 cm on the in-group medium of 0.2.0; 140-150 cm, kappa*L
#   23-25, on the TASK-20261004-01 medium) has a regular positive
#   fundamental mode. Its precursors vanish at the inlet by the boundary
#   condition, so their computed values there are roundoff whose size grows
#   with the multi-group null-space conditioning; a fixed relative precursor
#   sign tolerance rejected this valid root. The fundamental must be found,
#   at the decimal transfer-matrix truth to within the conditioning bound
#   1e3*eps*exp(kappa*L) (tests/exact_flowing; 2.6e-3 at 140 cm, 1.4e-2 at
#   150 cm; measured scan errors 2.4e-8 to 4.4e-8), and the references must
#   accept it.
# * REV-7a958b6-01: criticality is a property of sigma_a, not of the
#   boundary system's conditioning (which degrades like exp(kappa*L)). A
#   sigma_a 1e-3 (or 100 %) off a critical_sigma_a root has no steady state
#   on any slab length; one 1e-6 or 1e-8 off is critical to that accuracy.
# * REV-372c637-01: a physically small family (beta = 1e-6, a population
#   ~1e-4 of the dominant one) alongside a normal one is an ordinary
#   precursor family; it must not block the fundamental.
# * REV-7a958b6-02: leakage() on a vacuum face uses the documented vacuum
#   coefficient g = 1/0.7105 when no g is given; a robin face has no default.

_LONG_SLAB_N = 32
_NOT_CRITICAL = 'sigma_a is not critical'


def _shipped_2g() -> tuple[dict, list[dict]]:
    data = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
    return data['medium'], data['precursors']


def _case(name: str) -> tuple[dict, list[dict]]:
    return (_MED_1G, _PRE_1G) if name == '1g' else _shipped_2g()


_ROOTS: dict = {}


def _root(name: str, length: float, tau) -> tuple[float, np.ndarray]:
    """critical_sigma_a (scale or 1-G sigma_a, per-group sigma_a array),
    computed once per (case, length, tau): the long looped 2-G scan is the
    slowest call here (~2.5 s)."""
    key = (name, length, tau)
    if key not in _ROOTS:
        med, pre = _case(name)
        crit = flowing.critical_sigma_a(med, pre, length, tau, 1.)
        if isinstance(crit, tuple):
            _ROOTS[key] = (float(crit[0]), np.asarray(crit[1], dtype=float))
        else:
            _ROOTS[key] = (float(crit), np.atleast_1d(float(crit)))
    f, sa = _ROOTS[key]
    return f, sa.copy()


def _sigma(name: str, sa: np.ndarray):
    return float(sa[0]) if name == '1g' else sa


# Decimal transfer-matrix truth (tests/exact_flowing, 60 digits, quoted to
# 22) of the shipped 2-G material (TASK-20261004-01) on long slabs. (The
# in-group medium's pre-fix 7b65240 values at 300-400 cm are gone: those
# slabs are beyond this medium's resolvable length, ~170 cm.)
_SHIPPED_LONG_ROOTS = [
    pytest.param(140., None, '1.029794716718407141705', id='L140-open'),
    pytest.param(150., None, '1.029874470046429445082', id='L150-open'),
    pytest.param(140., TAU, '1.031305685065398482867', id='L140-loop'),
    pytest.param(150., TAU, '1.031411468042566276898', id='L150-loop'),
]


def _long_bound(length: float) -> float:
    med, pre = _shipped_2g()
    return exact.conditioning_bound([(0., length, med)], pre, (0.,), 1.03)


@pytest.mark.parametrize('length, tau, expected', _SHIPPED_LONG_ROOTS)
def test_rev76_shipped_2g_long_slab_fundamental_root(length, tau, expected):
    f, sa = _root('2g', length, tau)
    # measured 2.4e-8 to 4.4e-8 against the bound (REV-b861a6a-05: printed)
    assert abs(f/float(expected)-1.) <= _long_bound(length), \
        (f/float(expected)-1., _long_bound(length))
    med, _ = _shipped_2g()
    np.testing.assert_allclose(sa, np.asarray(med['sigma_a'])*f, rtol=1e-15)


@pytest.mark.parametrize('length, tau, expected', _SHIPPED_LONG_ROOTS)
def test_rev76_shipped_2g_long_slab_references_positive(length, tau, expected):
    med, pre = _shipped_2g()
    _, sa = _root('2g', length, tau)
    m = mesh.slab_1d(length, _LONG_SLAB_N)
    st = flowing.static_reference_cell_averages(med, pre, length, tau, 1., m,
                                                sigma_a=sa)
    phi = np.asarray(st['phi0'])
    assert phi.shape == (2, _LONG_SLAB_N)
    assert np.all(np.isfinite(phi)) and np.all(np.real(phi) > 0)
    assert np.all(np.isfinite(np.asarray(st['C0'])))
    np.testing.assert_allclose(st['sigma_a'], sa, rtol=1e-15)
    if tau is None:
        # The default (root-finding) path is the one that failed closed: it
        # returns the scan root.
        st_d = flowing.static_reference_cell_averages(med, pre, length, tau,
                                                      1., m)
        np.testing.assert_allclose(st_d['sigma_a'], sa, rtol=1e-15)
        assert np.all(np.real(np.asarray(st_d['phi0'])) > 0)
    h = flowing.harmonic_reference_cell_averages(med, pre, m, .5, tau, 1.,
                                                 1e-6, sigma_a=sa)
    h = np.asarray(h)
    assert h.shape == (2, _LONG_SLAB_N)
    assert np.all(np.isfinite(h)) and np.abs(h).max() > 0


# Long slabs: 1-G 200 and 400 cm; 2-G (TASK-20261004-01 medium, resolvable
# to ~170 cm) 100 and 150 cm (kappa*L 17 and 25; the in-group medium's 200
# and 400 cm had kappa*L 12 and 24).
_LONG_CRIT_CASES = [pytest.param(name, length, tau,
                                 id=f'{name}-L{length:.0f}-'
                                    f'{"open" if tau is None else "loop"}')
                    for name, lengths in (('1g', (200., 400.)), ('2g', (100., 150.)))
                    for length in lengths for tau in (None, TAU)]


@pytest.mark.parametrize('name, length, tau', _LONG_CRIT_CASES)
def test_rev7a_long_slab_non_critical_sigma_a_rejected(name, length, tau):
    # +-1e-3 (the card offsets) and +100 % (sigma_a doubled: accepted by the
    # pre-repair singular-value rule on long slabs, review r1) are not
    # critical; the error is the criticality one, not the positivity one.
    med, pre = _case(name)
    _, sa = _root(name, length, tau)
    m = mesh.slab_1d(length, _LONG_SLAB_N)
    for rel in (1e-3, -1e-3, 1.):
        bad = _sigma(name, sa*(1.+rel))
        with pytest.raises(ValueError, match=_NOT_CRITICAL):
            flowing.static_reference_cell_averages(med, pre, length, tau, 1.,
                                                   m, sigma_a=bad)
        with pytest.raises(ValueError, match=_NOT_CRITICAL):
            flowing.harmonic_reference_cell_averages(med, pre, m, .5, tau, 1.,
                                                     1e-6, sigma_a=bad)


@pytest.mark.parametrize('name, length, tau', _LONG_CRIT_CASES)
def test_rev7a_long_slab_near_critical_sigma_a_accepted(name, length, tau):
    # A near-critical sigma_a is accepted and gives (to O(offset)) the
    # at-root steady state and response. Measured deviations at 1e-6:
    # flux <= ~8e-5, harmonic <= ~5e-4 relative (abs-max denominators).
    med, pre = _case(name)
    _, sa = _root(name, length, tau)
    m = mesh.slab_1d(length, _LONG_SLAB_N)
    ref = flowing.static_reference_cell_averages(med, pre, length, tau, 1., m,
                                                 sigma_a=_sigma(name, sa))
    phir = np.atleast_2d(np.asarray(ref['phi0']))
    hr = np.asarray(flowing.harmonic_reference_cell_averages(
        med, pre, m, .5, tau, 1., 1e-6, sigma_a=_sigma(name, sa)))
    for rel in (1e-6, -1e-6, 1e-8):
        s = _sigma(name, sa*(1.+rel))
        st = flowing.static_reference_cell_averages(med, pre, length, tau, 1.,
                                                    m, sigma_a=s)
        phi = np.atleast_2d(np.asarray(st['phi0']))
        assert np.all(np.real(phi) > 0)
        assert np.abs(phi-phir).max()/np.abs(phir).max() < 1e-3
        h = np.asarray(flowing.harmonic_reference_cell_averages(
            med, pre, m, .5, tau, 1., 1e-6, sigma_a=s))
        assert np.all(np.isfinite(h))
        assert np.abs(h-hr).max()/np.abs(hr).max() < 5e-3


# Physically small family (beta = 1e-6) next to a normal one; pinned 1-G
# roots are the pre-fix (7b65240) values of the same multi-family problems,
# the 2-G ones (TASK-20261004-01 medium) the decimal transfer-matrix truth
# (tests/exact_flowing), gated by the conditioning bound at L >= 100 cm
# (3.5e-6 at 100 cm, 1.4e-2 at 150 cm; measured 5e-11 and 9e-8).
_SMALL_1G = [{'beta': .004, 'lambda': .0784}, {'beta': 0.0, 'lambda': .3},
             {'beta': 1e-6, 'lambda': 1.2}]
_SMALL_BETA_CASES = [
    pytest.param('1g', _SMALL_1G, 100., None, 0.009966893057899578,
                 id='1g-L100-open'),
    pytest.param('1g', _SMALL_1G, 100., TAU, 0.009975867446051126,
                 id='1g-L100-loop'),
    pytest.param('2g', [{'beta': [1e-6, 1e-6], 'chi': [.7, .3],
                         'lambda': .3}], 100., TAU, 1.0307992634459282,
                 id='2g-L100-loop'),
    pytest.param('2g', [{'beta': [1e-6, 1e-6], 'chi': [1., 0.],
                         'lambda': .0124}], 150., None, 1.0298735734394398,
                 id='2g-L150-open'),
]


@pytest.mark.parametrize('name, pre, length, tau, expected', _SMALL_BETA_CASES)
def test_rev372_small_physical_beta_family_keeps_fundamental(name, pre, length,
                                                            tau, expected):
    if name == '1g':
        med = _MED_1G
    else:
        med, shipped = _shipped_2g()
        pre = shipped + pre        # the shipped family plus the small one
    crit = flowing.critical_sigma_a(med, pre, length, tau, 1.)
    f = _scalar_root(crit)
    tol = 1e-12 if name == '1g' else exact.conditioning_bound(
        [(0., length, med)], pre, (0.,), 1.03)
    assert abs(f-expected) <= tol*abs(expected), (f/expected-1., tol)
    sa = crit[1] if isinstance(crit, tuple) else crit
    m = mesh.slab_1d(length, _LONG_SLAB_N)
    st = flowing.static_reference_cell_averages(med, pre, length, tau, 1., m,
                                                sigma_a=sa)
    phi = np.atleast_2d(np.asarray(st['phi0']))
    assert np.all(np.real(phi) > 0)
    # The small family carries a real but small population: nonzero, far
    # below the dominant family's.
    small, dom = np.abs(st['C0'][-1]).max(), np.abs(st['C0'][0]).max()
    assert 0 < small < 1e-2*dom


def test_rev7a02_leakage_vacuum_default_is_vacuum_coefficient():
    m = mesh.slab_1d(50., 10)
    D = np.linspace(.8, 2.5, 10)
    g = 1./0.7105
    for left, right in (('vacuum', 'vacuum'), ('vacuum', 'reflecting'),
                        ('reflecting', 'vacuum')):
        a = flowing.leakage(m, D, left, right).toarray()
        b = flowing.leakage(m, D, left, right, gamma_left=g,
                            gamma_right=g).toarray()
        assert np.array_equal(a, b)
    # Independently: each vacuum face removes g*phi/dx from its boundary
    # cell relative to the reflecting operator.
    r = flowing.leakage(m, D).toarray()
    v = flowing.leakage(m, D, 'vacuum', 'vacuum').toarray()
    dx = m.cell_widths
    expected = r.copy()
    expected[0, 0] -= g/dx[0]
    expected[-1, -1] -= g/dx[-1]
    np.testing.assert_allclose(v, expected, rtol=1e-15, atol=0)


def test_rev7a02_leakage_robin_requires_gamma():
    m = mesh.slab_1d(50., 10)
    D = np.linspace(.8, 2.5, 10)
    with pytest.raises(ValueError, match='robin'):
        flowing.leakage(m, D, 'robin', 'reflecting')
    with pytest.raises(ValueError, match='robin'):
        flowing.leakage(m, D, 'reflecting', 'robin')
    with pytest.raises(ValueError, match='robin'):
        flowing.leakage(m, D, 'robin', 'robin', gamma_left=.3)
    # An explicit robin g is used as given.
    r = flowing.leakage(m, D).toarray()
    a = flowing.leakage(m, D, 'robin', 'robin', gamma_left=.3,
                        gamma_right=.7).toarray()
    dx = m.cell_widths
    expected = r.copy()
    expected[0, 0] -= .3/dx[0]
    expected[-1, -1] -= .7/dx[-1]
    np.testing.assert_allclose(a, expected, rtol=1e-15, atol=0)


# --------------------------------------------------------------------------
# Review r2 (round 3): steady null-state determinacy
# --------------------------------------------------------------------------
#
# * REV-ca089e6-01: on a long multi-group slab the single-shooting steady
#   null state is roundoff-dominated. The det sign can still bracket a root,
#   but the returned flux shape is then wrong (shape spread ~1e-2 at 500 cm
#   and ~0.4 at 600 cm in review r2). Such a state must be refused with a
#   ValueError that says it is undetermined, on the default path, for a
#   supplied near-root sigma_a, and in the harmonic reference; the scan must
#   not return such a root. 1-G stays determined to L = 1000 cm.
#   Since REV-27e1ed8-01 (TASK-20261002-01) the guard MEASURES the error of
#   each returned state (estimate = 1.25 x its difference from a
#   multiple-shooting solve, refused above 1e-3): decisions are per state,
#   not a length envelope, and the former "accepted to 460 cm, refused from
#   465 cm" pins are gone. The estimate and the decisions are checked
#   against a long-double truth in test_solver_limits.py (test_rev27_*).
#   Pinned here are only decisions far from the tolerance (estimate <= 1/3
#   or >= 3x of it at the pinned root; 140-150 cm: test_rev76_*), and, near
#   it, what must hold either way: a scan that returns a root returns the
#   truth to within the conditioning bound, a refusal says 'undetermined',
#   and a refused steady state refuses the harmonic reference too
#   (TASK-20261004-01 medium; the in-group medium's pins at 450-600 cm are
#   gone).
# * REV-ca089e6-02: on the default path sigma_a WAS omitted and IS the scan
#   root, so a criticality failure there must not tell the caller to "omit
#   sigma_a".

_UNDETERMINED = 'undetermined'
_TAU20 = 20.

# Supplied roots of the shipped 2-G material (TASK-20261004-01 medium): the
# decimal transfer-matrix truth (tests/exact_flowing) rounded to doubles.
# (The in-group medium's pre-repair 27e1ed8^ scan roots at 450-500 cm are
# gone: this medium is resolvable to ~170 cm.) They are det-sign roots, so
# as a supplied sigma_a they pass the 1e-5 criticality gate and reach the
# determinacy check. Measured estimates at 32 cells, steady / harmonic at
# 0.5 rad/s (at 1 OpenBLAS thread): 150 open 1.6e-5 / 9.6e-5 and 8 s
# 5.9e-5 / 2.7e-5, 160 8 s 5.8e-5 / 7.0e-5 (accept: 3x and more below
# 1e-3); 160 open 1.6e-4 / 1.5e-3, 165 open 3.8e-4 / 1.4e-3, 165 8 s
# 5.5e-4 / 3.3e-4, 170 8 s 3.5e-4 / 2.2e-3, 175 open 1.5e-3 / 2.9e-2
# (either: near the tolerance in one check); 190 open 3.6e-2 / 1.6e-2
# (refuse: 36x above). The scan returns at 150 and 160 cm (roots 2e-8 to
# 3e-7 off the truth) and refuses at 170 cm 8 s, 175 and 190 cm.
_PRE_REPAIR_2G_ROOTS = [
    pytest.param(150., None, 1.0298744700464295, 'accept', id='L150-open'),
    pytest.param(150., TAU, 1.0314114680425663, 'accept', id='L150-loop'),
    pytest.param(160., None, 1.029951976786321, 'either', id='L160-open'),
    pytest.param(160., TAU, 1.0315105053559033, 'accept', id='L160-loop'),
    pytest.param(165., None, 1.0299899012109033, 'either', id='L165-open'),
    pytest.param(165., TAU, 1.0315576871909808, 'either', id='L165-loop'),
    pytest.param(170., TAU, 1.0316034047049796, 'either', id='L170-loop'),
    pytest.param(175., None, 1.0300641193676068, 'either', id='L175-open'),
    pytest.param(190., None, 1.0301714521656355, 'refuse', id='L190-open'),
]


def _decide(call) -> tuple[bool, object]:
    """(accepted, result) of a reference call; a refusal must be the
    determinacy one (not 'not critical', not the positivity error)."""
    try:
        return True, call()
    except ValueError as exc:
        assert _UNDETERMINED in str(exc), str(exc)
        return False, None


@pytest.mark.parametrize('length, tau, root, expect', _PRE_REPAIR_2G_ROOTS)
def test_revca_2g_scan_root_unchanged_or_refused(length, tau, root, expect):
    med, pre = _shipped_2g()
    returned, crit = _decide(lambda: flowing.critical_sigma_a(med, pre, length,
                                                              tau, 1.))
    if returned:
        # The returned root is the truth to within the conditioning bound
        # (1.4e-2 at 150 cm; measured 2e-8 to 3e-7).
        f, sa = crit
        assert abs(f/root-1.) <= _long_bound(length), (f/root-1., _long_bound(length))
        np.testing.assert_allclose(sa, np.asarray(med['sigma_a'])*f, rtol=1e-15)
    assert returned or expect != 'accept'
    assert not returned or expect != 'refuse'


@pytest.mark.parametrize('length, tau, root, expect', _PRE_REPAIR_2G_ROOTS)
def test_revca_2g_references_decide_per_state(length, tau, root, expect):
    med, pre = _shipped_2g()
    m = mesh.slab_1d(length, _LONG_SLAB_N)
    sa = np.asarray(med['sigma_a'], dtype=float)*root
    ok_s, st = _decide(lambda: flowing.static_reference_cell_averages(
        med, pre, length, tau, 1., m, sigma_a=sa))
    ok_h, h = _decide(lambda: flowing.harmonic_reference_cell_averages(
        med, pre, m, .5, tau, 1., 1e-6, sigma_a=sa))
    # One steady state, one steady determinacy check: a refused steady state
    # refuses the harmonic reference too. The harmonic reference also checks
    # its dynamic response (REV-05b9d3d-02), which on this medium can be the
    # binding check near the resolvable length (160 cm open: steady 1.6e-4,
    # harmonic 1.5e-3), so an accepted steady state need not give an
    # accepted response; where both are accepted far from the tolerance
    # ('accept') both must be.
    assert ok_s or not ok_h
    assert (ok_s and ok_h) or expect != 'accept'
    assert not (ok_s or ok_h) or expect != 'refuse'
    if ok_s:
        phi = np.asarray(st['phi0'])
        assert phi.shape == (2, _LONG_SLAB_N)
        assert np.all(np.isfinite(phi)) and np.all(np.real(phi) > 0)
    if ok_h:
        h = np.asarray(h)
        assert np.all(np.isfinite(h)) and np.abs(h).max() > 0
    if tau is None:
        # Default path (the open-inlet scan is cheap): a returned state is
        # the supplied-root state (same root); a refusal is undetermined.
        ok_d, st_d = _decide(lambda: flowing.static_reference_cell_averages(
            med, pre, length, tau, 1., m))
        if ok_d:
            # the scan root's state (the scan root is within the
            # conditioning bound of this supplied root)
            np.testing.assert_allclose(st_d['sigma_a'], sa, rtol=_long_bound(length))
            assert np.all(np.real(np.asarray(st_d['phi0'])) > 0)
        assert ok_d or expect != 'accept'
        assert not ok_d or expect != 'refuse'


def test_revca_2g_scan_returns_no_root_at_220cm():
    # kappa*L = 36 on the TASK-20261004-01 medium (the in-group medium's
    # 600 cm, where 27e1ed8^ returned 1.2208647358459346 with a shape wrong
    # by 0.1-0.5).
    med, pre = _shipped_2g()
    with pytest.raises(ValueError, match=_UNDETERMINED):
        flowing.critical_sigma_a(med, pre, 220., _TAU20, 1.)


# L = 220 cm: a few supplied values on a +-2e-4 grid about the decimal
# truth (tests/exact_flowing: 1.03037228928700489 open, 1.03091055388996033
# with the 20 s loop). The det sign is roundoff there, so which gate fires
# (criticality or determinacy) is platform-dependent; no state may be
# returned (measured: open all undetermined, loop all not critical).
_L220_GRID = [
    pytest.param(None, 1.0303722892870049, (-2.05e-4, -1e-4, -5e-5, -2.5e-5, 0.,
                                            2.5e-5), id='open'),
    pytest.param(_TAU20, 1.0309105538899603, (-1.7e-4, -4e-5, 0., 2.5e-5, 8e-5),
                 id='loop20'),
]


@pytest.mark.parametrize('tau, f0, rels', _L220_GRID)
def test_revca_2g_220cm_supplied_grid_all_refused(tau, f0, rels):
    med, pre = _shipped_2g()
    m = mesh.slab_1d(220., _LONG_SLAB_N)
    sa0 = np.asarray(med['sigma_a'], dtype=float)*f0
    refused = f'{_UNDETERMINED}|{_NOT_CRITICAL}'
    for rel in rels:
        sa = sa0*(1.+rel)
        with pytest.raises(ValueError, match=refused):
            flowing.static_reference_cell_averages(med, pre, 220., tau, 1., m,
                                                   sigma_a=sa)
        with pytest.raises(ValueError, match=refused):
            flowing.harmonic_reference_cell_averages(med, pre, m, .5, tau, 1.,
                                                     1e-6, sigma_a=sa)


@pytest.mark.parametrize('tau, expected', [
    pytest.param(None, 0.009974691112501167, id='open'),
    pytest.param(TAU, 0.009991318308380868, id='loop'),
])
def test_revca_1g_default_path_accepted_at_1000cm(tau, expected):
    # 1-G stays determined (review r2: shape spread <= 3e-15 to 1000 cm);
    # roots are the pre-repair values.
    m = mesh.slab_1d(1000., _LONG_SLAB_N)
    st = flowing.static_reference_cell_averages(_MED_1G, _PRE_1G, 1000., tau,
                                                1., m)
    assert abs(float(st['sigma_a'])-expected) <= 1e-12*expected
    phi = np.asarray(st['phi0'])
    assert phi.shape == (_LONG_SLAB_N,)
    assert np.all(np.isfinite(phi)) and np.all(np.real(phi) > 0)
    h = np.asarray(flowing.harmonic_reference_cell_averages(
        _MED_1G, _PRE_1G, m, .5, tau, 1., 1e-6))
    assert np.all(np.isfinite(h)) and np.abs(h).max() > 0


@pytest.mark.parametrize('name', ['1g', '2g'])
def test_revca02_default_path_criticality_message(monkeypatch, name):
    # Force a non-critical scan result (1e-3 off the root) into the default
    # path. The failure is the scan root's, not the caller's: no "omit
    # sigma_a" advice, and the message says the root is not resolvable. A
    # supplied sigma_a keeps the caller-facing 'not critical' error.
    med, pre = _case(name)
    f, sa = _root(name, 100., None)
    bad_sa = sa*(1.+1e-3)
    bad = float(bad_sa[0]) if name == '1g' else (f*(1.+1e-3), bad_sa)
    m = mesh.slab_1d(100., _LONG_SLAB_N)
    with monkeypatch.context() as mp:
        mp.setattr(flowing, 'critical_sigma_a', lambda *a, **k: bad)
        calls = (
            lambda: flowing.static_reference_cell_averages(med, pre, 100.,
                                                           None, 1., m),
            lambda: flowing.harmonic_reference_cell_averages(
                med, pre, m, .5, None, 1., 1e-6))
        for call in calls:
            with pytest.raises(ValueError) as ei:
                call()
            msg = str(ei.value)
            assert 'omit sigma_a' not in msg
            assert 'not resolvable' in msg
    with pytest.raises(ValueError, match=_NOT_CRITICAL):
        flowing.static_reference_cell_averages(med, pre, 100., None, 1., m,
                                               sigma_a=_sigma(name, bad_sa))
