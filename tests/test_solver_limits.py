"""Regression tests for TASK-20261002-01 P1: solver limitations M2, M3, M6,
M8, M9, M10 (review.g1.md) and the measured null-state error estimate
(REV-27e1ed8-01).

Each test pins behavior derived from the card and the physics, independently
of the implementation:

* M3: a non-fissile reflector region (nu_sigma_f = 0, and a group with
  sigma_a = 0) is a valid region. The critical fundamental has a positive
  flux in every group and cell, the reflector included; production
  normalization sums nu_sigma_f(x)*phi over the LOCAL nu_sigma_f (zero in the
  reflector); with no fission source there, precursors carried into the
  reflector only decay along the flow, C(x + dx) = C(x)*exp(-lambda*dx/u)
  (exact), and the first-order upwind FV balance
  u*(C_k - C_{k-1})/dx = -(lambda + i*omega)*C_k gives
  C_k/C_{k-1} = 1/(1 + (lambda + i*omega)*dx/u). FV, the expm reference and
  the multiple-shooting reference agree on the same source-driven problem.
  A medium with no fission anywhere has no critical fundamental.
* M2: one salt speed. At a speed jump the conservative condition is
  continuity of the precursor flux u*C, which the expm reference (state
  carried continuously) does not impose: differing region speeds raise.
* M6: with G == n_cells >= 2 a 1-D length-n array reads both as one value
  per group and as one per cell; it must be rejected with a request for an
  explicit (G, n) array. Unambiguous inputs keep their meaning.
* M8: the 2-G case gate covers every group: max over groups of the
  per-frequency relative error |G_num,g - G_expm,g|/|G_expm,g| (absolute
  denominators); group 0 is the fast (perturbed-group) transfer function.
* M9/M10: configuration errors surface as ConfigError at load.
* REV-27e1ed8-01: the returned steady null state is checked against an
  independent long-double (x87, eps 1.1e-19) multiple-shooting solve
  written here from the documented equations (no msrnoise numerics), at the
  long-double critical root. Accepted states must be accurate, inaccurate
  ones refused, and the estimate must bound the true error within 3x. The
  error is PER GROUP (each group relative to its own maximum after one
  common normalization), the guard's documented metric since 84c3448: a
  state accurate overall but with a thermal shape error above 1e-3 of the
  thermal maximum is refused.
* REV-05b9d3d-01: on stiff media (thermal diffusion length ~0.1 cm) the
  check must not share single shooting's roundoff growth: a garbage state
  is refused by the scan and both references, against a closed-form flat
  fundamental and a long-double truth on stiffness-aware segments; accurate
  stiff states are accepted with an estimate that bounds their error.
* REV-05b9d3d-02: the harmonic reference's dynamic solve is checked per
  group against a complex long-double truth: refused at 1e3 rad/s on long
  slabs (and where only the thermal response, ~23x below the fast one, is
  wrong), accepted and accurate at low omega.
* REV-bf047fb-01: the steady and harmonic checks compare cells at most
  about 10 cm apart, the first and last always; a cell whose left edge
  falls one ulp below a region boundary is integrated in its own region.

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, mesh, mpact, shooting
from msrnoise.workflows import run_case

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
pytestmark = pytest.mark.kernel_sensitive

# P3a.2 margin record (TASK-20261024-02 P3a; additive only): at every
# assertion comparing a computed float with a tolerance, threshold or pinned
# value, the test records record_property('margin:<test>:<k>', value) and
# record_property('limit:<test>:<k>', limit). k numbers the in-scope
# assertion sites of the test function in source order from 1 (np.testing
# assert_allclose calls count as assertion sites); value is the compared
# quantity as a Python float (worst over the test's own loop); limit is the
# constant compared with (a literal, module constant or pinned table entry);
# where the assertion compares against a computed bound err <= tol*scale,
# value = err/scale and limit = tol. No assertion, constant, parametrize,
# skip/skipif or fixture-scope line changes.

REPO_ROOT = Path(__file__).parents[1]
LD = np.longdouble

# Shipped 2-G material (configs/materials/msr_2g_flowing.yaml; the
# physically ordered toy medium of TASK-20261004-01: prompt and delayed
# neutrons born fast, removal 0 -> 1 only; test_shipped_2g_material_is_fuel
# pins it against the YAML).
_SCAT = [[0., 0.], [8.3e-3, 0.]]
FUEL = dict(D=[1.45, .85], v=[1.8e7, 4e5], sigma_a=[2e-3, 1.73e-2],
            nu_sigma_f=[1e-3, 2.02e-2], u=20., scatter=_SCAT, chi_prompt=[1., 0.])
PRE = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': .0784}]
CHI_P = [1., 0.]                   # every 2-G medium here: born fast


def test_shipped_2g_material_is_fuel():
    data = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
    assert data['medium'] == FUEL
    assert data['precursors'] == PRE


def _rel(x, ref) -> float:
    x, ref = np.asarray(x), np.asarray(ref)
    return float(np.abs(x-ref).max()/np.abs(ref).max())


def _bound(regions: list[dict], omega: float, pre=None) -> float:
    """Conditioning bound 1e3*eps*exp(sum_r kappa_r L_r) of two exact
    double-precision solvers (TASK-20261004-01, post-results rule), kappa_r
    = max |Re eig| of region r's system matrix (the documented equations,
    _ld_matrix; the regions' sigma_a as given) at omega."""
    pre = PRE if pre is None else pre
    kl = sum(_ld_rate(_ld_matrix(r['medium'], pre, 1., omega))*(r['x1']-r['x0'])
             for r in regions)
    return 1e3*2.**-52*float(np.exp(kl))


# ==========================================================================
# M3: zero-fission and zero-absorption (reflector) regions
# ==========================================================================

# Graphite-like reflector: no fission, no fast absorption, the fuel's
# scattering matrix (the FV arrays API takes one uniform scatter) and speeds;
# a non-fissile region carries a prompt fission spectrum too (required for
# G >= 2, no per-region default).
REFL = dict(D=[1.3, .9], v=[1.8e7, 4e5], sigma_a=[0., 4e-4],
            nu_sigma_f=[0., 0.], u=20., scatter=_SCAT, chi_prompt=[1., 0.])
L_R, X_F = 100., 60.               # fuel [0, 60] cm, reflector [60, 100] cm


def _reflected(f: float = 1.) -> list[dict]:
    """Fuel then reflector along the flow, sigma_a of both scaled by f."""
    def sc(med):
        return dict(med, sigma_a=[f*s for s in med['sigma_a']])
    return [dict(x0=0., x1=X_F, medium=sc(FUEL)),
            dict(x0=X_F, x1=L_R, medium=sc(REFL))]


def _reflected_cells(n: int, f: float = 1.) -> tuple:
    """(D, v, sigma_a, nu_sigma_f) as explicit (G, n) arrays."""
    x = mesh.slab_1d(L_R, n).cell_centers
    fuel = x < X_F

    def gn(key):
        return np.vstack([np.where(fuel, FUEL[key][g], REFL[key][g])
                          for g in range(2)])
    return gn('D'), gn('v'), f*gn('sigma_a'), gn('nu_sigma_f')


@pytest.mark.parametrize('tau', [None, 8.], ids=['open', 'loop'])
def test_m3_reflector_critical_state(tau, record_property):
    n = 50
    m = mesh.slab_1d(L_R, n)
    crit = flowing.critical_sigma_a(FUEL, PRE, L_R, tau, 1.,
                                    regions=_reflected())
    assert isinstance(crit, tuple)
    f, sa = crit
    np.testing.assert_allclose(sa, np.asarray(FUEL['sigma_a'])*f, rtol=1e-15)
    record_property('margin:test_m3_reflector_critical_state:1',
                    float(_rel(sa, np.asarray(FUEL['sigma_a'])*f)))
    record_property('limit:test_m3_reflector_critical_state:1', float(1e-15))
    # 40 cm of the 100 cm slab is non-fissile: the critical common scale
    # lies below the bare-fuel slab's (1.0295 open, 1.0308 with the 8 s
    # loop at 100 cm: test_chi_prompt R3), above nominal (measured 1.0127
    # open, 1.0138 loop).
    assert 1. < f < 1.0294
    record_property('margin:test_m3_reflector_critical_state:2', float(f))
    record_property('limit:test_m3_reflector_critical_state:2', float(1.0294))
    st = flowing.static_reference_cell_averages(FUEL, PRE, L_R, tau, 1., m,
                                                regions=_reflected())
    np.testing.assert_allclose(st['sigma_a'], sa, rtol=1e-15)
    record_property('margin:test_m3_reflector_critical_state:3',
                    float(_rel(st['sigma_a'], sa)))
    record_property('limit:test_m3_reflector_critical_state:3', float(1e-15))
    phi = np.real(np.asarray(st['phi0']))
    C = np.real(np.asarray(st['C0']))
    x = m.cell_centers
    refl = x > X_F
    # Positive fundamental in every group and cell, reflector included.
    assert phi.shape == (2, n) and np.all(phi > 0)
    assert np.all(phi[:, refl] > 0)
    # Unit production with the LOCAL nu_sigma_f (zero in the reflector).
    nsf = np.asarray(FUEL['nu_sigma_f'])[:, None]
    nsf_local = np.where(refl, 0., nsf)
    prod = float(np.sum(nsf_local*phi*m.cell_widths))
    assert abs(prod-1.) < 1e-12
    record_property('margin:test_m3_reflector_critical_state:4',
                    float(abs(prod-1.)))
    record_property('limit:test_m3_reflector_critical_state:4', float(1e-12))
    nsf_fuel_everywhere = float(np.sum(nsf*phi*m.cell_widths))
    assert nsf_fuel_everywhere > 1.1     # the reflector flux is not counted
    record_property('margin:test_m3_reflector_critical_state:5',
                    float(nsf_fuel_everywhere))
    record_property('limit:test_m3_reflector_critical_state:5', float(1.1))
    # No precursor source in the reflector: exact decay along the flow
    # between neighbouring cell averages (uniform mesh), C > 0.
    assert C.shape == (1, n) and np.all(C > 0)
    dx = m.cell_widths[0]
    k = np.flatnonzero(refl)
    ratio = C[0, k[1:]]/C[0, k[:-1]]
    np.testing.assert_allclose(ratio, np.exp(-.0784*dx/20.), rtol=1e-10)
    record_property('margin:test_m3_reflector_critical_state:6',
                    float(_rel(ratio, np.exp(-.0784*dx/20.))))
    record_property('limit:test_m3_reflector_critical_state:6', float(1e-10))
    # In the fuel the precursors are produced, not only decaying.
    kf = np.flatnonzero(~refl)
    assert np.any(C[0, kf[1:]]/C[0, kf[:-1]] > np.exp(-.0784*dx/20.)*(1+1e-3))
    record_property('margin:test_m3_reflector_critical_state:7',
                    float(np.min((C[0, kf[1:]]/C[0, kf[:-1]])
                                 / np.exp(-.0784*dx/20.))))
    record_property('limit:test_m3_reflector_critical_state:7', float(1.001))


def test_m3_reflector_harmonic_reference_and_fv_dynamic_response(record_property):
    # Dynamic check at the critical state, inside the case band: the FV
    # forced response (fast-group absorption forcing -phi0_fast, as in
    # run_case) against the expm harmonic reference, volume-averaged.
    # Measured (TASK-20261004-01 medium): n = 100 -> 200, errors 1.6e-2 ->
    # 5.6e-3 (open inlet, 1 rad/s) and 2.0e-2 -> 1.0e-2 (8 s loop); 8.0e-3
    # -> 2.0e-3 and 6.3e-3 -> 1.5e-3 at 10 rad/s.
    _p3a_worst_1 = 0.0
    for tau in (None, 8.):
        crit = flowing.critical_sigma_a(FUEL, PRE, L_R, tau, 1.,
                                        regions=_reflected())
        errs = []
        for n in (100, 200):
            m = mesh.slab_1d(L_R, n)
            st = flowing.static_reference_cell_averages(
                FUEL, PRE, L_R, tau, 1., m, regions=_reflected(), sigma_a=crit[1])
            phi0 = np.real(np.asarray(st['phi0']))
            D, v, sa, nsf = _reflected_cells(n, crit[0])
            src = np.zeros((2, n), dtype=complex)
            src[0] = -phi0[0]
            e = []
            for w in (1., 10.):
                pf, _ = flowing.solve_coupled_arrays(m, D, v, sa, nsf, 20., PRE,
                                                     w, tau, 1., _SCAT,
                                                     source_n=src, chi_prompt=CHI_P)
                ref = np.asarray(flowing.harmonic_reference_cell_averages(
                    FUEL, PRE, m, w, tau, 1., 1., regions=_reflected(),
                    sigma_a=crit[1]))
                assert ref.shape == (2, n) and np.all(np.isfinite(ref))
                g_fv = np.asarray(pf) @ m.cell_widths
                g_ex = ref @ m.cell_widths
                e.append(float(np.max(np.abs(g_fv-g_ex)/np.abs(g_ex))))
            errs.append(e)
        errs = np.array(errs)
        assert np.all(errs[1] < 1.5e-2), errs
        assert np.all(errs[1] < errs[0]), errs
        _p3a_worst_1 = max(_p3a_worst_1, float(errs[1].max()))
    record_property('margin:test_m3_reflector_harmonic_reference_and_fv_dynamic_response:1',
                    float(_p3a_worst_1))
    record_property('limit:test_m3_reflector_harmonic_reference_and_fv_dynamic_response:1',
                    float(1.5e-2))


@pytest.mark.parametrize('tau', [None, 8.], ids=['open', 'loop'])
@pytest.mark.parametrize('omega', [0., 1.])
def test_m3_reflector_source_driven_fv_expm_shooting(tau, omega, record_property):
    # Subcritical (sigma_a x 1.2; critical is ~1.013) per-group uniform
    # source [1, 0.5]. expm (single composite) and multiple shooting are two
    # exact solvers: they agree to roundoff, gated by the conditioning bound
    # 1e3*eps*exp(sum_r kappa_r L_r) of TASK-20261004-01 (kappa_r the
    # fastest spatial rate of region r, _ld_rate of the documented system;
    # measured <= 2.0e-10 against a bound of 1.8e-7). FV is second order in
    # the diffusion and first order in the upwind precursors: measured
    # errors 3.6e-3 / 9.6e-4 / 2.5e-4 / 6.4e-5 at 50 / 100 / 200 / 400
    # cells (open, steady), orders 1.8 to 2.0.
    f = 1.2
    q = [1., .5]
    errs = []
    _p3a_worst_1 = 0.0
    for n in (50, 100, 200):
        m = mesh.slab_1d(L_R, n)
        D, v, sa, nsf = _reflected_cells(n, f)
        pf, cf = flowing.solve_coupled_arrays(m, D, v, sa, nsf, 20., PRE, omega,
                                              tau, 1., _SCAT, source_n=q,
                                              chi_prompt=CHI_P)
        R = _reflected(f)
        ref, cref = flowing.steady_source_cell_averages(
            R[0]['medium'], PRE, L_R, tau, 1., m, source_n=q, regions=R,
            omega=omega)
        sh = shooting.harmonic_source_cell_averages(
            R[0]['medium'], PRE, L_R, m, omega, tau, 1., q, regions=R,
            n_segments=10)
        assert _rel(sh, ref) < _bound(R, omega)
        _p3a_worst_1 = max(_p3a_worst_1, float(_rel(sh, ref)/_bound(R, omega)))
        assert np.all(np.real(np.asarray(ref)) > 0)
        errs.append((_rel(pf, ref), _rel(cf, cref)))
    errs = np.array(errs)
    record_property('margin:test_m3_reflector_source_driven_fv_expm_shooting:1',
                    float(_p3a_worst_1))
    record_property('limit:test_m3_reflector_source_driven_fv_expm_shooting:1',
                    float(1.0))
    # FV vs expm: flux 2.5e-4 to 3.2e-4 at 200 cells (orders 1.8 to 2.0),
    # precursors first order (0.87 to 0.98).
    assert errs[-1, 0] < 6e-4, errs
    record_property('margin:test_m3_reflector_source_driven_fv_expm_shooting:2',
                    float(errs[-1, 0]))
    record_property('limit:test_m3_reflector_source_driven_fv_expm_shooting:2',
                    float(6e-4))
    assert np.all(np.log2(errs[:-1, 0]/errs[1:, 0]) > .9), errs
    record_property('margin:test_m3_reflector_source_driven_fv_expm_shooting:3',
                    float(np.log2(errs[:-1, 0]/errs[1:, 0]).min()))
    record_property('limit:test_m3_reflector_source_driven_fv_expm_shooting:3',
                    float(.9))
    assert np.all(np.log2(errs[:-1, 1]/errs[1:, 1]) > .75), errs
    record_property('margin:test_m3_reflector_source_driven_fv_expm_shooting:4',
                    float(np.log2(errs[:-1, 1]/errs[1:, 1]).min()))
    record_property('limit:test_m3_reflector_source_driven_fv_expm_shooting:4',
                    float(.75))


@pytest.mark.parametrize('omega', [0., 1.])
def test_m3_reflector_fv_precursors_only_decay(omega, record_property):
    # FV upwind balance in a reflector cell (no production):
    # u*(C_k - C_{k-1})/dx = -(lambda + i*omega)*C_k.
    n = 50
    m = mesh.slab_1d(L_R, n)
    D, v, sa, nsf = _reflected_cells(n, 1.2)
    _, cf = flowing.solve_coupled_arrays(m, D, v, sa, nsf, 20., PRE, omega,
                                         8., 1., _SCAT, source_n=[1., .5],
                                         chi_prompt=CHI_P)
    c = np.asarray(cf[0])
    k = np.flatnonzero(m.cell_centers > X_F)
    dx = m.cell_widths[0]
    expected = 1./(1.+(.0784+1j*omega)*dx/20.)
    np.testing.assert_allclose(c[k]/c[k-1], expected, rtol=1e-10)
    record_property('margin:test_m3_reflector_fv_precursors_only_decay:1',
                    float(_rel(c[k]/c[k-1], expected)))
    record_property('limit:test_m3_reflector_fv_precursors_only_decay:1',
                    float(1e-10))


def test_m3_one_group_reflector(record_property):
    med = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
    refl = dict(D=1.3, v=2.2e5, sigma_a=0., nu_sigma_f=0., u=20.)
    pre = [{'beta': .0064, 'lambda': .0784}]
    regions = [dict(x0=0., x1=X_F, medium=med), dict(x0=X_F, x1=L_R, medium=refl)]
    m = mesh.slab_1d(L_R, 50)
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for tau in (None, 8.):
        st = flowing.static_reference_cell_averages(med, pre, L_R, tau, 1., m,
                                                    regions=regions)
        sa = float(st['sigma_a'])
        assert 0. < sa < .01
        _p3a_worst_1 = max(_p3a_worst_1, float(sa))
        phi = np.real(np.asarray(st['phi0']))
        assert phi.shape == (50,) and np.all(phi > 0)
        refl_cells = m.cell_centers > X_F
        prod = float(np.sum(np.where(refl_cells, 0., .01)*phi*m.cell_widths))
        assert abs(prod-1.) < 1e-12
        _p3a_worst_2 = max(_p3a_worst_2, float(abs(prod-1.)))
        # Source-driven: expm vs shooting with the zero-absorption reflector.
        reg_s = [dict(x0=0., x1=X_F, medium=dict(med, sigma_a=1.2*sa)),
                 dict(x0=X_F, x1=L_R, medium=refl)]
        ref, _ = flowing.steady_source_cell_averages(reg_s[0]['medium'], pre,
                                                     L_R, tau, 1., m, 1.,
                                                     regions=reg_s)
        sh = shooting.harmonic_source_cell_averages(reg_s[0]['medium'], pre,
                                                    L_R, m, 0., tau, 1., 1.,
                                                    regions=reg_s, n_segments=10)
        assert _rel(sh, ref) < 1e-10
        _p3a_worst_3 = max(_p3a_worst_3, float(_rel(sh, ref)))
    record_property('margin:test_m3_one_group_reflector:1', float(_p3a_worst_1))
    record_property('limit:test_m3_one_group_reflector:1', float(.01))
    record_property('margin:test_m3_one_group_reflector:2', float(_p3a_worst_2))
    record_property('limit:test_m3_one_group_reflector:2', float(1e-12))
    record_property('margin:test_m3_one_group_reflector:3', float(_p3a_worst_3))
    record_property('limit:test_m3_one_group_reflector:3', float(1e-10))


_NO_FISSION = 'fission'


def test_m3_no_fission_anywhere_refused():
    m = mesh.slab_1d(L_R, 20)
    bare = dict(FUEL, nu_sigma_f=[0., 0.])
    regions = [dict(x0=0., x1=X_F, medium=bare), dict(x0=X_F, x1=L_R, medium=REFL)]
    for kw in (dict(), dict(regions=regions)):
        with pytest.raises(ValueError, match=_NO_FISSION):
            flowing.critical_sigma_a(bare, PRE, L_R, 8., 1., **kw)
        with pytest.raises(ValueError, match=_NO_FISSION):
            flowing.static_reference_cell_averages(bare, PRE, L_R, 8., 1., m,
                                                   sigma_a=FUEL['sigma_a'], **kw)
        with pytest.raises(ValueError, match=_NO_FISSION):
            flowing.harmonic_reference_cell_averages(bare, PRE, m, 1., 8., 1.,
                                                     1., sigma_a=FUEL['sigma_a'],
                                                     **kw)
    one = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=0., u=20.)
    with pytest.raises(ValueError, match=_NO_FISSION):
        flowing.critical_sigma_a(one, [{'beta': .0064, 'lambda': .0784}],
                                 L_R, None, 1.)


def test_m3_negative_coefficients_still_rejected():
    for key in ('sigma_a', 'nu_sigma_f'):
        bad = dict(FUEL, **{key: [-1e-3, 1e-2]})
        with pytest.raises(ValueError, match='nonnegative'):
            flowing.critical_sigma_a(bad, PRE, L_R, 8., 1.)
    for key in ('D', 'v'):
        bad = dict(FUEL, **{key: [0., 1.]})
        with pytest.raises(ValueError, match='positive'):
            flowing.critical_sigma_a(bad, PRE, L_R, 8., 1.)


def test_m3_absorbing_group_must_absorb_in_root_medium():
    # The criticality scale is read off the root medium's sigma_a: a root
    # medium without fast absorption cannot scale a fuel that absorbs fast.
    regions = [dict(x0=0., x1=X_F, medium=FUEL), dict(x0=X_F, x1=L_R, medium=REFL)]
    with pytest.raises(ValueError, match='root medium'):
        flowing.critical_sigma_a(REFL, PRE, L_R, 8., 1., regions=regions)


def _reflector_basis(n: int = 20, tau=8.) -> mpact.BasisState:
    m = mesh.slab_1d(L_R, n)
    st = flowing.static_reference_cell_averages(FUEL, PRE, L_R, tau, 1., m,
                                                regions=_reflected())
    D, v, sa, nsf = _reflected_cells(n, float(st['sigma_a'][0]/FUEL['sigma_a'][0]))
    return mpact.BasisState(m, D, v, sa, nsf, 20., np.asarray(_SCAT),
                            np.real(np.asarray(st['phi0'])), PRE, chi_prompt=CHI_P)


def test_m3_mpact_basis_with_reflector_cells(record_property):
    b = _reflector_basis()
    assert np.any(b.nu_sigma_f == 0.) and np.any(b.sigma_a == 0.)
    k = mpact.noise_kernel(b, [1.], 8., 1.)
    assert np.all(np.isfinite(k['kernel']))
    # Kernel column j is the direct FV solve with the one-cell source.
    n, j = b.mesh.n_cells, 15                 # a reflector cell
    src = np.zeros((2, n), dtype=complex)
    src[0, j] = -b.phi0[0, j]
    phi, _ = flowing.solve_coupled_arrays(b.mesh, b.D, b.v, b.sigma_a,
                                          b.nu_sigma_f, 20., PRE, 1., 8., 1.,
                                          b.scatter, source_n=src,
                                          chi_prompt=b.chi_prompt)
    assert _rel(k['kernel'][0, j], phi[0]) < 1e-12
    record_property('margin:test_m3_mpact_basis_with_reflector_cells:1',
                    float(_rel(k['kernel'][0, j], phi[0])))
    record_property('limit:test_m3_mpact_basis_with_reflector_cells:1',
                    float(1e-12))
    with pytest.raises(ValueError, match=_NO_FISSION):
        mpact.BasisState(b.mesh, b.D, b.v, b.sigma_a, 0.*b.nu_sigma_f, 20.,
                         b.scatter, b.phi0, PRE, chi_prompt=CHI_P)
    with pytest.raises(ValueError, match='nonnegative'):
        mpact.BasisState(b.mesh, b.D, b.v, -b.sigma_a, b.nu_sigma_f, 20.,
                         b.scatter, b.phi0, PRE, chi_prompt=CHI_P)


# ==========================================================================
# M2: one salt speed
# ==========================================================================

_UC = r'u\*C'


@pytest.mark.parametrize('u1, u2, u_root', [(20., 25., 20.), (25., 25., 20.)],
                         ids=['region-differs', 'root-differs'])
def test_m2_differing_salt_speed_raises(u1, u2, u_root):
    # Two fissile regions. region-differs: the second region moves faster.
    # root-differs: both regions at 25 cm/s, the root medium (whose scalar u
    # the FV block takes) at 20 cm/s.
    regions = [dict(x0=0., x1=X_F, medium=dict(FUEL, u=u1)),
               dict(x0=X_F, x1=L_R, medium=dict(ZONE2, u=u2))]
    root = dict(FUEL, u=u_root)
    m = mesh.slab_1d(L_R, 20)
    calls = [
        lambda: flowing.critical_sigma_a(root, PRE, L_R, 8., 1., regions=regions),
        lambda: flowing.static_reference_cell_averages(
            root, PRE, L_R, 8., 1., m, sigma_a=FUEL['sigma_a'], regions=regions),
        lambda: flowing.harmonic_reference_cell_averages(
            root, PRE, m, 1., 8., 1., 1., sigma_a=FUEL['sigma_a'],
            regions=regions),
        lambda: flowing.steady_source_cell_averages(root, PRE, L_R, 8., 1., m,
                                                    1., regions=regions),
        lambda: shooting.harmonic_source_cell_averages(root, PRE, L_R, m, 1., 8.,
                                                       1., 1., regions=regions,
                                                       n_segments=10),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=_UC) as ei:
            call()
        assert 'continuity' in str(ei.value)


def test_m2_equal_speeds_accepted():
    regions = _reflected(1.2)
    m = mesh.slab_1d(L_R, 20)
    ref, _ = flowing.steady_source_cell_averages(regions[0]['medium'], PRE, L_R,
                                                 8., 1., m, 1., regions=regions)
    assert np.all(np.isfinite(np.asarray(ref)))


# ==========================================================================
# M6: G == n_cells
# ==========================================================================

_AMBIG = r'ambiguous.*\(G, n\)'
MED_2G = dict(D=[1.5, 4.], v=[2.2e5, 1.1e4], sigma_a=[.0065, .024],
              nu_sigma_f=[.01, .01], u=20., scatter=_SCAT, chi_prompt=[1., 0.])


def _gn(vals, n: int) -> np.ndarray:
    return np.repeat(np.asarray(vals, dtype=float)[:, None], n, axis=1)


@pytest.mark.parametrize('key', ['v', 'sigma_a', 'nu_sigma_f'])
def test_m6_ambiguous_medium_array_rejected(key):
    # 2 groups on 2 cells, D explicit (G, n): a 1-D length-2 coefficient is
    # per group or per cell.
    m = mesh.slab_1d(10., 2)
    arrays = {k: _gn(MED_2G[k], 2) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    arrays[key] = np.asarray(MED_2G[key], dtype=float)
    with pytest.raises(ValueError, match=_AMBIG):
        flowing.coupled_block_arrays(m, arrays['D'], arrays['v'],
                                     arrays['sigma_a'], arrays['nu_sigma_f'],
                                     20., PRE, .5, 8., 1., _SCAT,
                                     chi_prompt=_gn(CHI_P, 2))


@pytest.mark.parametrize('scatter, pre', [
    (_SCAT, []),                                        # 2 x 2 scatter
    (None, [{'beta': [.0064, .0064], 'chi': [.4, .6], 'lambda': .0784}]),
], ids=['scatter', 'precursor-beta-chi'])
def test_m6_ambiguous_group_count_rejected(scatter, pre):
    # A 1-D D of length n = 2 next to a 2 x 2 scatter (or length-2 beta/chi)
    # reads as 2 groups or as 1 group per cell.
    m = mesh.slab_1d(10., 2)
    with pytest.raises(ValueError, match='ambiguous'):
        flowing.coupled_block_arrays(m, [1.5, 4.], 2.2e5, .0065, .01, 20.,
                                     pre, .5, 8., 1., scatter)


def test_m6_ambiguous_sources_rejected():
    m = mesh.slab_1d(10., 2)
    src = [1., .25]
    with pytest.raises(ValueError, match=_AMBIG):
        flowing.solve_coupled(m, MED_2G, PRE, .5, 8., 1., source_n=src)
    a = {k: _gn(MED_2G[k], 2) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    with pytest.raises(ValueError, match=_AMBIG):
        flowing.solve_coupled_arrays(m, a['D'], a['v'], a['sigma_a'],
                                     a['nu_sigma_f'], 20., PRE, .5, 8., 1.,
                                     _SCAT, source_n=src, chi_prompt=_gn(CHI_P, 2))
    with pytest.raises(ValueError, match=_AMBIG):
        flowing.steady_source_cell_averages(MED_2G, PRE, 10., 8., 1., m,
                                            source_n=src)
    with pytest.raises(ValueError, match=_AMBIG):
        shooting.harmonic_source_cell_averages(MED_2G, PRE, 10., m, .5, 8., 1.,
                                               src)


def test_m6_two_groups_on_two_cells_work(record_property):
    # coupled_block passes the medium's group count: 2 groups on 2 cells is
    # the same block as the explicit (G, n) arrays API.
    m = mesh.slab_1d(10., 2)
    blk = flowing.coupled_block(m, MED_2G, PRE, .5, 8., 1.)
    a = {k: _gn(MED_2G[k], 2) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    ref = flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'],
                                       a['nu_sigma_f'], 20., PRE, .5, 8., 1.,
                                       _SCAT, groups=2, chi_prompt=CHI_P)
    assert blk.shape == (6, 6)
    np.testing.assert_array_equal(blk.toarray(), ref.toarray())
    # Physics: with a uniform per-group source, reflecting faces and a
    # lossless instantaneous loop (tau = 0, r = 1) the solution is flat, so
    # 2 cells must reproduce the 7-cell (G != n) solution cell for cell.
    q = np.array([1., .25])
    phi2, c2 = flowing.solve_coupled(m, MED_2G, PRE, 0., 0., 1.,
                                     source_n=_gn(q, 2))
    phi7, c7 = flowing.solve_coupled(mesh.slab_1d(10., 7), MED_2G, PRE, 0., 0.,
                                     1., source_n=q)
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for g in range(2):
        np.testing.assert_allclose(phi2[g], np.full(2, np.asarray(phi7[g])[0]),
                                   rtol=1e-12)
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(_rel(phi2[g], np.full(2, np.asarray(phi7[g])[0]))))
        np.testing.assert_allclose(phi7[g], np.full(7, np.asarray(phi7[g])[0]),
                                   rtol=1e-12)
        _p3a_worst_2 = max(_p3a_worst_2,
                           float(_rel(phi7[g], np.full(7, np.asarray(phi7[g])[0]))))
    record_property('margin:test_m6_two_groups_on_two_cells_work:1',
                    float(_p3a_worst_1))
    record_property('limit:test_m6_two_groups_on_two_cells_work:1', float(1e-12))
    record_property('margin:test_m6_two_groups_on_two_cells_work:2',
                    float(_p3a_worst_2))
    record_property('limit:test_m6_two_groups_on_two_cells_work:2', float(1e-12))
    np.testing.assert_allclose(c2[0], np.full(2, np.asarray(c7[0])[0]), rtol=1e-12)
    record_property('margin:test_m6_two_groups_on_two_cells_work:3',
                    float(_rel(c2[0], np.full(2, np.asarray(c7[0])[0]))))
    record_property('limit:test_m6_two_groups_on_two_cells_work:3', float(1e-12))
    # The expm reference with the explicit (G, n) source agrees.
    ref, _ = flowing.steady_source_cell_averages(MED_2G, PRE, 10., 0., 1., m,
                                                 source_n=_gn(q, 2))
    assert _rel(np.asarray(phi2), np.asarray(ref)) < 1e-10
    record_property('margin:test_m6_two_groups_on_two_cells_work:4',
                    float(_rel(np.asarray(phi2), np.asarray(ref))))
    record_property('limit:test_m6_two_groups_on_two_cells_work:4', float(1e-10))


def test_m6_unambiguous_inputs_unchanged():
    # G != n: per-group 1-D, per-cell 1-D and explicit (G, n) are the same
    # input, bitwise; scalars broadcast. 1-G: per cell (n) == (1, n).
    n = 9
    m = mesh.slab_1d(30., n)
    a = {k: _gn(MED_2G[k], n) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    ref = flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'],
                                       a['nu_sigma_f'], 20., PRE, .5, 8., 1.,
                                       _SCAT, chi_prompt=_gn(CHI_P, n)).toarray()
    per_group = flowing.coupled_block_arrays(m, a['D'], MED_2G['v'],
                                             MED_2G['sigma_a'],
                                             MED_2G['nu_sigma_f'], 20., PRE, .5,
                                             8., 1., _SCAT, chi_prompt=CHI_P).toarray()
    np.testing.assert_array_equal(per_group, ref)
    np.testing.assert_array_equal(
        flowing.coupled_block(m, MED_2G, PRE, .5, 8., 1.).toarray(), ref)
    # 1-D per-cell sigma_a applies to every group (G = 2 from the 2-D D).
    sa_cells = np.linspace(.006, .009, n)
    got = flowing.coupled_block_arrays(m, a['D'], a['v'], sa_cells,
                                       a['nu_sigma_f'], 20., PRE, .5, 8., 1.,
                                       _SCAT, chi_prompt=CHI_P).toarray()
    want = flowing.coupled_block_arrays(m, a['D'], a['v'],
                                        np.vstack([sa_cells, sa_cells]),
                                        a['nu_sigma_f'], 20., PRE, .5, 8., 1.,
                                        _SCAT, chi_prompt=CHI_P).toarray()
    np.testing.assert_array_equal(got, want)
    # 1-G: D per cell (length n) == (1, n).
    pre1 = [{'beta': .0064, 'lambda': .0784}]
    d1 = np.linspace(.8, 2.5, n)
    b1 = flowing.coupled_block_arrays(m, d1, 2.2e5, .012, .01, 20., pre1, .5,
                                      8., 1.).toarray()
    b2 = flowing.coupled_block_arrays(m, d1[None, :], 2.2e5, .012, .01, 20.,
                                      pre1, .5, 8., 1.).toarray()
    np.testing.assert_array_equal(b2, b1)


def test_m6_groups_argument():
    # groups= states G: equal to the inferred count where that is
    # unambiguous; with it, 2 groups on 2 cells take (G, n) or scalars.
    n = 9
    m = mesh.slab_1d(30., n)
    a = {k: _gn(MED_2G[k], n) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    args = (20., PRE, .5, 8., 1., _SCAT)
    ref = flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'],
                                       a['nu_sigma_f'], *args,
                                       chi_prompt=CHI_P).toarray()
    got = flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'],
                                       a['nu_sigma_f'], *args, groups=2,
                                       chi_prompt=CHI_P).toarray()
    np.testing.assert_array_equal(got, ref)
    pre1 = [{'beta': .0064, 'lambda': .0784}]
    d1 = np.linspace(.8, 2.5, n)
    b1 = flowing.coupled_block_arrays(m, d1, 2.2e5, .012, .01, 20., pre1, .5,
                                      8., 1.).toarray()
    b2 = flowing.coupled_block_arrays(m, d1, 2.2e5, .012, .01, 20., pre1, .5,
                                      8., 1., groups=1).toarray()
    np.testing.assert_array_equal(b2, b1)
    m2 = mesh.slab_1d(10., 2)
    a2 = {k: _gn(MED_2G[k], 2) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    blk = flowing.coupled_block_arrays(m2, a2['D'], 2.2e5, .0065, .01, *args,
                                       groups=2, chi_prompt=CHI_P)
    assert blk.shape == (6, 6)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match='groups'):
            flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'],
                                         a['nu_sigma_f'], *args, groups=bad,
                                         chi_prompt=CHI_P)


# ==========================================================================
# M8: the 2-G case gates every group
# ==========================================================================

def _small_2g_case(tmp_path: Path, n_cells: int = 128, rtol: str = '5.0e-2') -> Path:
    """t1_flowing_slab_2g with a coarser mesh and 5 frequencies (runtime)."""
    geo = tmp_path/'geo.yaml'
    geo.write_text('name: slab_small\ntype: slab_1d\nunits:\n  length_cm: cm\n'
                   f'length_cm: 100.0\nn_cells: {n_cells}\nbc: reflecting\n')
    case = tmp_path/'case.yaml'
    cfg = REPO_ROOT/'configs'
    case.write_text(f"""name: small_2g
material: '{cfg/'materials'/'msr_2g_flowing.yaml'}'
geometry: '{geo}'
detector: '{cfg/'detectors'/'uniform.yaml'}'
flowing:
  loop_time_s: 8.0
  return_fraction: 1.0
noise_case:
  frequency:
    unit: rad/s
    min: 1.0e-1
    max: 1.0e+3
    n_points: 5
    spacing: log
  perturbation:
    type: sigma_a_modulation
    units:
      delta_sigma_a: 1/cm
    delta_sigma_a: 1.0e-10
outputs:
  format: npz
  dir: '{tmp_path/'unused'}'
verification:
  rtol: {rtol}
  max_backward_error: 1.0e-10
""")
    return case


def test_m8_per_group_errors_in_artifacts(tmp_path, record_property):
    r = run_case.run(_small_2g_case(tmp_path))
    manifest = json.loads(run_case.write_outputs(r, tmp_path/'out').read_text())
    z = np.load(tmp_path/'out'/'transfer_function.npz')
    num, ex = z['g_num_by_group'], z['g_exact_by_group']
    assert num.shape == ex.shape == (5, 2)
    # Group 0 is the fast (perturbed) group: the case transfer function.
    for col, fast in ((num, 'g_num'), (ex, 'g_exact'),
                      (z['relative_error_by_group'], 'relative_error'),
                      (z['phase_error_rad_by_group'], 'phase_error_rad')):
        np.testing.assert_array_equal(col[:, 0], z[fast])
    # Per-group detector projections of the FV and expm responses.
    np.testing.assert_allclose(
        num[:, 1], z['transfer_phi'][:, 1, :] @ z['cell_widths_cm']/100.,
        rtol=1e-12)
    record_property('margin:test_m8_per_group_errors_in_artifacts:1',
                    float(_rel(num[:, 1],
                               z['transfer_phi'][:, 1, :] @ z['cell_widths_cm']/100.)))
    record_property('limit:test_m8_per_group_errors_in_artifacts:1', float(1e-12))
    # Per-frequency relative error with absolute denominators; the gate is
    # the maximum over groups and frequencies.
    rel = np.abs(num-ex)/np.abs(ex)
    np.testing.assert_allclose(z['relative_error_by_group'], rel, rtol=1e-14)
    record_property('margin:test_m8_per_group_errors_in_artifacts:2',
                    float(_rel(z['relative_error_by_group'], rel)))
    record_property('limit:test_m8_per_group_errors_in_artifacts:2', float(1e-14))
    assert manifest['max_rel_err'] == pytest.approx(rel.max(), rel=1e-14)
    record_property('margin:test_m8_per_group_errors_in_artifacts:3',
                    float(abs(manifest['max_rel_err']/rel.max()-1)))
    record_property('limit:test_m8_per_group_errors_in_artifacts:3', float(1e-14))
    assert r['max_rel_err'] == manifest['max_rel_err']
    np.testing.assert_allclose(manifest['flowing']['max_rel_err_by_group'],
                               rel.max(axis=0), rtol=1e-14)
    record_property('margin:test_m8_per_group_errors_in_artifacts:4',
                    float(_rel(manifest['flowing']['max_rel_err_by_group'],
                               rel.max(axis=0))))
    record_property('limit:test_m8_per_group_errors_in_artifacts:4', float(1e-14))
    # At least as strict as the abs-max-denominator error of every group.
    absmax = np.abs(num-ex).max(axis=0)/np.abs(ex).max(axis=0)
    assert np.all(rel.max(axis=0) >= absmax)
    assert manifest['max_phase_error_rad'] == pytest.approx(
        float(z['phase_error_rad_by_group'].max()), rel=1e-14)
    record_property('margin:test_m8_per_group_errors_in_artifacts:5',
                    float(abs(manifest['max_phase_error_rad']
                              / float(z['phase_error_rad_by_group'].max())-1)))
    record_property('limit:test_m8_per_group_errors_in_artifacts:5', float(1e-14))
    assert len(manifest['flowing']['max_phase_error_rad_by_group']) == 2
    assert 'every group' in manifest['flowing']['gate']
    assert manifest['verification_passed'] is True


def test_m8_gate_fails_on_thermal_group_alone(tmp_path, monkeypatch, record_property):
    # Corrupt the thermal-group expm reference by 25 %: the fast-group
    # transfer function is untouched, so only an every-group gate fails.
    orig = flowing.harmonic_reference_cell_averages

    def thermal_off(*args, **kwargs):
        ref = [np.asarray(g) for g in orig(*args, **kwargs)]
        ref[1] = 1.25*ref[1]
        return ref
    monkeypatch.setattr(flowing, 'harmonic_reference_cell_averages', thermal_off)
    r = run_case.run(_small_2g_case(tmp_path))
    assert float(r['relative_error'].max()) < 5e-2         # fast group passes
    record_property('margin:test_m8_gate_fails_on_thermal_group_alone:1',
                    float(r['relative_error'].max()))
    record_property('limit:test_m8_gate_fails_on_thermal_group_alone:1',
                    float(5e-2))
    assert r['max_rel_err'] == pytest.approx(.2, abs=.03)  # |1 - 1/1.25|
    record_property('margin:test_m8_gate_fails_on_thermal_group_alone:2',
                    float(abs(r['max_rel_err']-.2)))
    record_property('limit:test_m8_gate_fails_on_thermal_group_alone:2',
                    float(.03))
    assert not run_case.gate_passed(r)


# ==========================================================================
# M9 / M10: configuration errors at load
# ==========================================================================

_MAT_HEAD = ('units: {D: cm, v: cm/s, sigma_a: 1/cm, nu_sigma_f: 1/cm, u: cm/s, '
             'beta: dimensionless, lambda: 1/s}\n')


def _write_case(tmp_path: Path, material: str, flowing_block: str = '',
                verification: bool = True) -> Path:
    mat = tmp_path/'mat.yaml'
    mat.write_text(material)
    cfg = REPO_ROOT/'configs'
    text = (f"name: probe\nmaterial: '{mat}'\n"
            f"geometry: '{cfg/'geometries'/'slab_1d_uniform.yaml'}'\n"
            f"detector: '{cfg/'detectors'/'uniform.yaml'}'\n" + flowing_block +
            "noise_case:\n  frequency: {unit: rad/s, min: 1.0e-1, max: 1.0e+1, "
            "n_points: 3, spacing: log}\n  perturbation: {type: sigma_a_modulation, "
            "units: {delta_sigma_a: 1/cm}, delta_sigma_a: 1.0e-10}\n"
            f"outputs: {{format: npz, dir: '{tmp_path/'out'}'}}\n")
    if verification:
        text += 'verification: {rtol: 2.0e-2, max_backward_error: 1.0e-10}\n'
    case = tmp_path/'case.yaml'
    case.write_text(text)
    return case


_MAT_2G_STAGNANT = ('name: m2g\ngroups: 2\n' + _MAT_HEAD +
                    'medium: {D: [1.0, 4.0], v: [2.2e+5, 1.1e+4], '
                    'sigma_a: [5.0e-3, 1.9e-2], nu_sigma_f: [1.0e-2, 1.0e-2], '
                    'u: 0.0, scatter: [[0.0, 5.0e-4], [4.0e-3, 0.0]], '
                    'chi_prompt: [1.0, 0.0]}\n'
                    'precursors: [{beta: [6.4e-3, 6.4e-3], chi: [0.4, 0.6], '
                    'lambda: 0.0784}]\n')
_MAT_1G_LIST = ('name: m1l\ngroups: 1\n' + _MAT_HEAD +
                'medium: {D: [1.0], v: 2.2e+5, sigma_a: 1.0e-2, '
                'nu_sigma_f: 1.0e-2, u: 0.0}\n'
                'precursors: [{beta: 6.4e-3, lambda: 0.0784}]\n')
_MAT_1G_BETA_LIST = ('name: m1b\ngroups: 1\n' + _MAT_HEAD +
                     'medium: {D: 1.0, v: 2.2e+5, sigma_a: 1.0e-2, '
                     'nu_sigma_f: 1.0e-2, u: 0.0}\n'
                     'precursors: [{beta: [6.4e-3], lambda: 0.0784}]\n')


@pytest.mark.parametrize('material', [_MAT_2G_STAGNANT, _MAT_1G_LIST,
                                      _MAT_1G_BETA_LIST],
                         ids=['2-group', 'list-D', 'list-beta'])
def test_m9_stagnant_case_needs_one_group_scalars(tmp_path, material):
    with pytest.raises(config.ConfigError, match='stagnant'):
        config.load_case(_write_case(tmp_path, material))


def test_m9_stagnant_scalar_one_group_still_loads(tmp_path):
    mat = _MAT_1G_BETA_LIST.replace('beta: [6.4e-3]', 'beta: 6.4e-3')
    case = config.load_case(_write_case(tmp_path, mat))
    assert case.get('flowing') is None


def test_m10_flowing_case_requires_verification(tmp_path):
    mat = (REPO_ROOT/'configs'/'materials'/'msr_1g_flowing.yaml').read_text()
    flow = 'flowing: {loop_time_s: 8.0, return_fraction: 1.0}\n'
    with pytest.raises(config.ConfigError, match='verification'):
        config.load_case(_write_case(tmp_path, mat, flow, verification=False))
    case = config.load_case(_write_case(tmp_path, mat, flow, verification=True))
    assert case['verification'] == {'rtol': 2e-2, 'max_backward_error': 1e-10}


@pytest.mark.parametrize('name', ['t1_infinite_medium_1g', 't1_flowing_slab_1g',
                                  't1_flowing_slab_2g', 't1_loop_delay_1g'])
def test_m9_m10_shipped_cases_load(name):
    path = REPO_ROOT/'configs'/'cases'/f'{name}.yaml'
    case = config.load_case(path)
    assert 'verification' in config.load_yaml(path)   # stated explicitly
    assert case['verification'] == config.load_yaml(path)['verification']


# ==========================================================================
# REV-27e1ed8-01: the null-state error estimate against a long-double truth
# ==========================================================================
#
# Truth. The steady null state of the documented ODE system (flowing module
# docstring; state (phi_g, J_g, C_i), J = +D phi'):
#   phi_g' = J_g/D_g,
#   J_g'   = (sigma_a,g + outscatter_g - (1 - sum_i beta_ig)*nu_sigma_f,g) phi_g
#            - sum_{h != g} S[g, h] phi_h - sum_i lambda_i chi_ig C_i,
#   C_i'   = (sum_g beta_ig nu_sigma_f,g phi_g - lambda_i C_i)/u,
# with the prompt fission spectrum chi_p (TASK-20261004-01; medium
# chi_prompt, [1] for one group) the J_g' row reads
#   J_g'   = (sigma_a,g + outscatter_g) phi_g - sum_{h != g} S[g, h] phi_h
#            - chi_p,g sum_h (1 - sum_i beta_ih)*nu_sigma_f,h phi_h
#            - sum_i lambda_i chi_ig C_i,
# J_g(0) = J_g(L) = 0, C_i(0) = r*exp(-lambda_i*tau)*C_i(L) (0: open inlet),
# solved by multiple shooting on 5 cm segments entirely in x87 long double
# (eps 1.1e-19): Taylor scaling-and-squaring expm, sparse-aware Gaussian
# elimination with partial pivoting, inverse iteration for the null vector,
# exact cell averages by the augmented-matrix integral. The critical scale
# is solved in long double too (secant on the LU determinant): at a
# supplied double sigma_a off the root by delta there is no steady state,
# and "the" shape is defined only to O(delta/gap) (at 460 cm on the
# in-group medium of 0.2.0 a 7.8e-8
# offset moves the near-null state by a few 1e-5, the size of the errors
# measured there), so the truth is the exact fundamental.
# Measured: the truth is converged to double roundoff (10, 5 and 2.5 cm
# segments agree to 2.2e-16) and its residual is ~1e-20.

_TOL = 1e-3                        # flowing._NULL_TOL, the documented guard
_HSEG = 5.
# The truth needs extended precision (x87 long double on x86-64 Linux, the
# CI platform); where long double is plain double it is not a higher-
# accuracy reference.
_needs_ld = pytest.mark.skipif(np.finfo(LD).eps > 1e-18,
                               reason='long double is not extended precision')


def _ld_vec(val, G: int) -> np.ndarray:
    return np.broadcast_to(np.atleast_1d(np.asarray(val, dtype=float)),
                           (G,)).astype(LD)


def _ld_matrix(med: dict, pre: list[dict], f, omega: float = 0.) -> np.ndarray:
    """System matrix in long double; at omega != 0 the harmonic one in
    complex long double (exp(+i omega t): s = i*omega adds s/v_g to the
    removal and s to the precursor decay)."""
    D = np.atleast_1d(np.asarray(med['D'], dtype=float)).astype(LD)
    G = D.size
    sa = _ld_vec(med['sigma_a'], G)*LD(f)
    nsf = _ld_vec(med['nu_sigma_f'], G)
    S = (np.zeros((G, G), dtype=LD) if med.get('scatter') is None
         else np.asarray(med['scatter'], dtype=float).astype(LD))
    u = LD(float(med['u']))
    C = len(pre)
    dt = LD if omega == 0 else np.clongdouble
    s = LD(0) if omega == 0 else np.clongdouble(1j)*LD(float(omega))
    v = _ld_vec(med['v'], G)
    A = np.zeros((2*G+C, 2*G+C), dtype=dt)
    betas = [_ld_vec(p['beta'], G) for p in pre]
    chis = [_ld_vec(p.get('chi', 1.), G) for p in pre]
    lams = [LD(float(p['lambda'])) for p in pre]
    chi_p = _ld_vec(med.get('chi_prompt', 1.), G)
    prompt = [(LD(1)-sum((b[h] for b in betas), LD(0)))*nsf[h] for h in range(G)]
    for g in range(G):
        out = sum((S[h, g] for h in range(G) if h != g), LD(0))
        A[2*g, 2*g+1] = LD(1)/D[g]
        A[2*g+1, 2*g] = s/v[g]+sa[g]+out
        for h in range(G):
            if h != g:
                A[2*g+1, 2*h] = -S[g, h]
            A[2*g+1, 2*h] -= chi_p[g]*prompt[h]
        for i in range(C):
            A[2*g+1, 2*G+i] = -chis[i][g]*lams[i]
            A[2*G+i, 2*g] = betas[i][g]*nsf[g]/u
            A[2*G+i, 2*G+i] = -(lams[i]+s)/u
    return A


def _ld_rate(A: np.ndarray) -> float:
    """Fastest spatial rate max|Re eig(A)| (double; only sizes segments)."""
    return float(np.abs(np.linalg.eigvals(np.asarray(A, dtype=complex)).real).max())


def _ld_expm(A: np.ndarray) -> np.ndarray:
    nrm = float(np.abs(A).sum(axis=1).max())
    s = max(0, int(np.ceil(np.log2(nrm/.125)))) if nrm > 0 else 0
    X = A/LD(2)**s
    E = np.eye(A.shape[0], dtype=LD)
    term = E.copy()
    for k in range(1, 40):
        term = (term@X)/LD(k)
        E = E+term
        if np.abs(term).max() <= LD(1e-24)*np.abs(E).max():
            break
    for _ in range(s):
        E = E@E
    return E


class _LdLU:
    """Gaussian elimination with partial pivoting in long double (the block
    systems are sparse: only nonzero rows/columns are updated)."""

    def __init__(self, a: np.ndarray):
        a = a.copy()
        N = a.shape[0]
        perm = np.arange(N)
        tiny = LD(np.finfo(LD).eps)*np.abs(a).max()
        swaps = 0
        for k in range(N):
            p = k+int(np.argmax(np.abs(a[k:, k])))
            if p != k:
                a[[k, p]] = a[[p, k]]
                perm[[k, p]] = perm[[p, k]]
                swaps += 1
            if a[k, k] == 0:
                a[k, k] = tiny
            rows = k+1+np.flatnonzero(a[k+1:, k])
            if rows.size == 0:
                continue
            a[rows, k] /= a[k, k]
            cols = k+1+np.flatnonzero(a[k, k+1:])
            if cols.size:
                a[np.ix_(rows, cols)] -= np.outer(a[rows, k], a[k, cols])
        self.a, self.perm, self.N = a, perm, N
        d = np.diag(a)
        self.det = LD(-1 if swaps % 2 else 1)*np.prod(np.sign(d)) * \
            np.exp(np.sum(np.log(np.abs(d))))

    def solve(self, b: np.ndarray) -> np.ndarray:
        a = self.a
        y = b[self.perm].astype(np.result_type(a.dtype, b.dtype, LD))
        for i in range(self.N):
            nz = np.flatnonzero(a[i, :i])
            if nz.size:
                y[i] -= np.sum(a[i, nz]*y[nz])
        for i in range(self.N-1, -1, -1):
            nz = i+1+np.flatnonzero(a[i, i+1:])
            if nz.size:
                y[i] -= np.sum(a[i, nz]*y[nz])
            y[i] /= a[i, i]
        return y


def _ld_seg_count(x0: float, x1: float, rate: float, growth) -> int:
    """Segments of region [x0, x1]: at most _HSEG cm and, with growth, at
    most growth e-folds of the region's fastest mode (stiff media)."""
    h = _HSEG if growth is None else min(_HSEG, growth/max(rate, 1e-300))
    return max(1, int(np.ceil((x1-x0)/h)))


def _ld_system(regions, pre, f, tau, r, growth=None, counts=None):
    """Steady multiple-shooting system (long double); counts: segments per
    region (overrides _HSEG/growth)."""
    G = np.atleast_1d(regions[0][2]['D']).size
    n = 2*G+len(pre)
    amats, segs, trans = [], [], []
    for ri, (x0, x1, med) in enumerate(regions):
        A = _ld_matrix(med, pre, f)
        k = counts[ri] if counts is not None else \
            _ld_seg_count(x0, x1, _ld_rate(A), growth)
        h = (LD(x1)-LD(x0))/k
        amats.append(A)
        segs += [(ri, LD(x0)+j*h) for j in range(k)]
        trans.append(_ld_expm(A*h))
    nn = len(segs)+1
    big = np.zeros((n*nn, n*nn), dtype=LD)
    for g in range(G):
        big[g, 2*g+1] = 1
        big[G+g, (nn-1)*n+2*g+1] = 1
    for i, p in enumerate(pre):
        H = LD(0) if tau is None else \
            LD(r)*np.exp(-LD(float(p['lambda']))*LD(float(tau)))
        big[2*G+i, 2*G+i] = 1
        big[2*G+i, (nn-1)*n+2*G+i] = -H
    for j, (ri, _) in enumerate(segs):
        big[n*(j+1):n*(j+2), n*(j+1):n*(j+2)] = np.eye(n, dtype=LD)
        big[n*(j+1):n*(j+2), n*j:n*(j+1)] = -trans[ri]
    return big, amats, segs, G, n


def _ld_root(regions, pre, f0: float, tau, r, growth=None) -> LD:
    """Critical common sigma_a scale near f0 (secant on det, long double)."""
    def det(f):
        return _LdLU(_ld_system(regions, pre, f, tau, r, growth)[0]).det
    a, b = LD(f0), LD(f0)*(LD(1)+LD(1e-9))
    da, db = det(a), det(b)
    for _ in range(40):
        c = b-db*(b-a)/(db-da)
        if abs(c-b) <= LD(1e-18)*abs(b):
            return c
        a, da, b, db = b, db, c, det(c)
    raise AssertionError('long-double root did not converge')


class _LdState:
    """Long-double null state at scale f (multiple shooting)."""

    def __init__(self, regions, pre, f, tau, r, growth=None, counts=None):
        big, self.amats, self.segs, self.G, n = _ld_system(regions, pre, f,
                                                           tau, r, growth,
                                                           counts)
        lu = _LdLU(big)
        y = np.ones(big.shape[0], dtype=LD)
        for _ in range(3):
            y = lu.solve(y)
            y = y/np.sqrt(np.sum(y*y))
        self.residual = float(np.abs(big@y).max())
        self.Y = y.reshape(-1, n)
        self.regions, self.n = regions, n

    def _node(self, x: LD, region: int) -> int:
        return max(j for j, (rj, xs) in enumerate(self.segs)
                   if rj == region and xs <= x+LD(1e-9))

    def points(self, xs) -> np.ndarray:
        """Flux phi_g at points xs: (len(xs), G)."""
        out = []
        for x in xs:
            x = LD(float(x))
            ri = max(k for k, (x0, _, _) in enumerate(self.regions)
                     if LD(x0) <= x or k == 0)
            j = self._node(x, ri)
            z = _ld_expm(self.amats[ri]*(x-self.segs[j][1]))@self.Y[j]
            out.append([z[2*g] for g in range(self.G)])
        return np.asarray(out, dtype=float)

    def cell_averages(self, m) -> np.ndarray:
        """Exact cell averages of phi_g: (G, n_cells)."""
        G, n = self.G, self.n
        edges = np.append(m.cell_centers-m.cell_widths/2, m.length)
        out = np.empty((G, m.n_cells))
        for c in range(m.n_cells):
            xa, xb = LD(edges[c]), LD(edges[c+1])
            ri = next(k for k, (x0, x1, _) in enumerate(self.regions)
                      if LD(x0) <= (xa+xb)/2 <= LD(x1))
            j = self._node(xa, ri)
            A = self.amats[ri]
            z = _ld_expm(A*(xa-self.segs[j][1]))@self.Y[j]
            F = np.zeros((n+G, n+G), dtype=LD)
            F[:n, :n] = A
            for g in range(G):
                F[n+g, 2*g] = 1
            out[:, c] = np.asarray((_ld_expm(F*(xb-xa))[n:, :n]@z)/(xb-xa),
                                   dtype=float)
        return out


class _LdHarmonic:
    """Long-double (complex) harmonic response to the group-0 absorption
    forcing about the critical steady state, from the documented equations
    (harmonic_reference_cell_averages docstring): the steady null state
    phi0 (multiple shooting, _LdState) normalized to a unit fission
    production sum_g int nu_sigma_f,g phi0_g dx = 1 (exact segment
    integrals); the response z obeys z' = A(omega) z + B phi0 with B the
    +delta_sigma_a*phi0_0 term in the J_0 row (the source b_0 =
    -delta_sigma_a*phi0_0 enters J_0' with a minus sign), J_g(0) = J_g(L) = 0
    and C_i(0) = H_i C_i(L), H_i = r*exp(-(lambda_i + i*omega)*tau) (0: open
    inlet). Solved by multiple shooting in complex long double on segments
    of at most _HSEG cm and `growth` e-folds of the faster of A(omega) and
    A(0); cell averages by the augmented-matrix integral."""

    def __init__(self, regions, pre, f, tau, r, omega: float, dsa: float,
                 growth: float = 2.):
        G = np.atleast_1d(regions[0][2]['D']).size
        n = 2*G+len(pre)
        a0 = [_ld_matrix(med, pre, f) for _, _, med in regions]
        aw = [_ld_matrix(med, pre, f, omega) for _, _, med in regions]
        counts = [_ld_seg_count(x0, x1, max(_ld_rate(a), _ld_rate(b)), growth)
                  for (x0, x1, _), a, b in zip(regions, a0, aw)]
        st = _LdState(regions, pre, f, tau, r, counts=counts)
        hs = [(LD(x1)-LD(x0))/k for (x0, x1, _), k in zip(regions, counts)]
        prod = LD(0)
        for j, (ri, _) in enumerate(st.segs):
            nsf = _ld_vec(regions[ri][2]['nu_sigma_f'], G)
            W = np.zeros((n+1, n+1), dtype=LD)
            W[:n, :n] = a0[ri]
            for g in range(G):
                W[n, 2*g] = nsf[g]
            prod += (_ld_expm(W*hs[ri])@np.append(st.Y[j], LD(0)))[n]
        s = st.Y/prod
        self.P = []
        e11, e12 = [], []
        for ri in range(len(regions)):
            P = np.zeros((2*n, 2*n), dtype=np.clongdouble)
            P[:n, :n] = aw[ri]
            P[n:, n:] = a0[ri]
            P[1, n] = LD(float(dsa))
            E = _ld_expm(P*hs[ri])
            self.P.append(P)
            e11.append(E[:n, :n])
            e12.append(E[:n, n:])
        nn = len(st.segs)+1
        big = np.zeros((n*nn, n*nn), dtype=np.clongdouble)
        rhs = np.zeros(n*nn, dtype=np.clongdouble)
        for g in range(G):
            big[g, 2*g+1] = 1
            big[G+g, (nn-1)*n+2*g+1] = 1
        for i, p in enumerate(pre):
            H = 0 if tau is None else LD(r)*np.exp(
                -(LD(float(p['lambda']))+np.clongdouble(1j)*LD(float(omega)))
                * LD(float(tau)))
            big[2*G+i, 2*G+i] = 1
            big[2*G+i, (nn-1)*n+2*G+i] = -H
        for j, (ri, _) in enumerate(st.segs):
            big[n*(j+1):n*(j+2), n*(j+1):n*(j+2)] = np.eye(n)
            big[n*(j+1):n*(j+2), n*j:n*(j+1)] = -e11[ri]
            rhs[n*(j+1):n*(j+2)] = e12[ri]@s[j]
        y = _LdLU(big).solve(rhs).reshape(nn, n)
        self.Z = np.hstack([y, s.astype(np.clongdouble)])
        self.st, self.G, self.n, self.regions = st, G, n, regions

    def cell_averages(self, m) -> np.ndarray:
        """Exact cell averages of the response delta phi_g: (G, n_cells)."""
        G, n2 = self.G, 2*self.n
        edges = np.append(m.cell_centers-m.cell_widths/2, m.length)
        out = np.empty((G, m.n_cells), dtype=complex)
        for c in range(m.n_cells):
            xa, xb = LD(edges[c]), LD(edges[c+1])
            ri = next(k for k, (x0, x1, _) in enumerate(self.regions)
                      if LD(x0) <= (xa+xb)/2 <= LD(x1))
            j = self.st._node(xa, ri)
            P = self.P[ri]
            z = _ld_expm(P*(xa-self.st.segs[j][1]))@self.Z[j]
            F = np.zeros((n2+G, n2+G), dtype=np.clongdouble)
            F[:n2, :n2] = P
            for g in range(G):
                F[n2+g, 2*g] = 1
            out[:, c] = np.asarray((_ld_expm(F*(xb-xa))[n2:, :n2]@z)/(xb-xa),
                                   dtype=complex)
        return out


def _response_error(av, truth) -> tuple[float, float]:
    """(per-group, all-group) error of a harmonic response av (G, n) against
    truth: max |av_g - truth_g| over max |truth_g| per group, worst group;
    and over the one maximum of |truth| over all groups."""
    av, truth = np.asarray(av), np.asarray(truth)
    d = np.abs(av-truth)
    pg = max(d[g].max()/np.abs(truth[g]).max() for g in range(av.shape[0]))
    return float(pg), float(d.max()/np.abs(truth).max())


def _shape_error_all(a, truth) -> float:
    """Flux-shape error of a against truth over every entry: both
    normalized at the entry of the largest |a| (removes scale and sign),
    then one maximum over all groups. A group far below the others (a
    thermal flux at 1 % of the fast one) is held only to the others'
    accuracy by this metric."""
    a, truth = np.asarray(a), np.asarray(truth)
    i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    return float(np.abs(a/a[i]-truth/truth[i]).max())


def _shape_error(a, truth) -> float:
    """Per-group flux-shape error of a (G, points) against truth, the
    documented metric of the guard (flowing._shape_discrepancy): both are
    divided by ONE common factor, their entry at the largest |a| over all
    groups (removes scale and sign, keeps the groups' relative levels);
    then each group's largest difference is taken relative to that group's
    own largest normalized |truth|; the worst group counts. For 1-G it is
    _shape_error_all."""
    a, truth = np.asarray(a), np.asarray(truth)
    i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    an, tn = a/a[i], truth/truth[i]
    return float(max(np.abs(an[g]-tn[g]).max()/np.abs(tn[g]).max()
                     for g in range(a.shape[0])))


# Material sets of the card: shipped 2-G, a 6-family 2-G set with per-family
# chi, a two-zone 2-G set, a 2-G set without precursors.
SIX = [dict(beta=[b, b], chi=c, **{'lambda': lam}) for b, lam, c in zip(
    (2.15e-4, 1.424e-3, 1.274e-3, 2.568e-3, 7.48e-4, 2.73e-4),
    (.0124, .0305, .111, .301, 1.14, 3.01),
    ([1., 0.], [.9, .1], [.8, .2], [.7, .3], [.6, .4], [.5, .5]))]
# The second zone: the shipped fuel perturbed by 5-12 % (fission spectrum
# the same).
ZONE2 = dict(D=[1.3, .95], v=[1.8e7, 4e5], sigma_a=[2.2e-3, 1.8e-2],
             nu_sigma_f=[1.1e-3, 2.1e-2], u=20., scatter=[[0., 0.], [8.8e-3, 0.]],
             chi_prompt=[1., 0.])
_SETS = {'shipped': PRE, 'six': SIX, 'zone': PRE, 'noprec': []}


def _regions(name: str, length: float) -> list[tuple]:
    if name == 'zone':
        return [(0., length/2, FUEL), (length/2, length, ZONE2)]
    return [(0., length, FUEL)]


def _api_regions(name: str, length: float):
    return None if name != 'zone' else [
        dict(x0=x0, x1=x1, medium=med) for x0, x1, med in _regions(name, length)]


_LD_ROOTS: dict = {}


def _truth(name: str, length: float, tau, r, f0: float) -> tuple[float, _LdState]:
    """Long-double critical scale near f0 and the null state there (cached).
    The secant start f0 is a rough root (1e-8); the result must stay within
    1e-6 of it and be the positive fundamental."""
    key = (name, length, tau, r)
    if key not in _LD_ROOTS:
        reg = _regions(name, length)
        f = _ld_root(reg, _SETS[name], f0, tau, r)
        assert abs(float(f)/f0-1.) < 1e-6
        st = _LdState(reg, _SETS[name], f, tau, r)
        assert st.residual < 1e-15
        _LD_ROOTS[key] = (f, st)
    return _LD_ROOTS[key]


def _reference(name, length, tau, r, n, sigma_scale, default_path=False):
    """static_reference_cell_averages flux (G, n) at sigma_a*scale."""
    m = mesh.slab_1d(length, n)
    sa = None if default_path else np.asarray(FUEL['sigma_a'])*sigma_scale
    st = flowing.static_reference_cell_averages(FUEL, _SETS[name], length, tau,
                                                r, m, sigma_a=sa,
                                                regions=_api_regions(name, length))
    return m, np.real(np.atleast_2d(np.asarray(st['phi0'])))


def _spy(monkeypatch, name: str) -> list:
    calls: list = []
    orig = getattr(flowing, name)

    def spy(*args, **kwargs):
        e = orig(*args, **kwargs)
        calls.append((args, e))
        return e
    monkeypatch.setattr(flowing, name, spy)
    return calls


# (set, L, tau, r, cells, LD root start, supplied scale or None = LD root,
#  default path). Re-derived on the TASK-20261004-01 medium (kappa = 0.166
#  /cm: the measurable-error lengths moved from 450-500 cm to 160-165 cm).
#  True per-group errors 1.0e-4 to 3.3e-4; one supplied double root (the
#  165 cm 8 s scan root, 9.4e-7 off the long-double root) and one
#  default-path (scan) root, 1.1e-7 off. Measured estimate/true 1.19-1.25.
_ESTIMATE_CASES = [
    pytest.param('shipped', 160., None, 1., 40, 1.029951976786321, None, False,
                 id='shipped-L160-open-40'),
    pytest.param('shipped', 160., 20., .9, 400, 1.0303871641220366, None, False,
                 id='shipped-L160-loop20r.9-400'),
    pytest.param('shipped', 165., 8., 1., 32, 1.0315576871909808, 1.0315586549586082,
                 False, id='shipped-L165-loop8-32-scanroot'),
    pytest.param('shipped', 160., None, 1., 40, 1.029951976786321, None, True,
                 id='shipped-L160-open-40-default'),
    pytest.param('six', 160., None, 1., 40, 1.031357291911962, None, False,
                 id='six-L160-open-40'),
    pytest.param('zone', 165., 8., .9, 40, 1.029198664727961, None, False,
                 id='zone-L165-loop8r.9-40'),
    pytest.param('noprec', 160., None, 1., 40, 1.0344212246334734, None, False,
                 id='noprec-L160-open-40'),
]


@_needs_ld
@pytest.mark.parametrize('name, length, tau, r, n, f0, scale, default',
                         _ESTIMATE_CASES)
def test_rev27_estimate_bounds_true_error_within_3x(monkeypatch, name, length,
                                                    tau, r, n, f0, scale,
                                                    default, record_property):
    # The estimate of the returned cell averages must be at or above their
    # true per-group flux-shape error (vs the long-double fundamental) and
    # within 3x of it (measured 1.249-1.252), and be deterministic. The
    # guard is disabled so the estimate of a refused state is seen too.
    f, truth = _truth(name, length, tau, r, f0)
    monkeypatch.setattr(flowing, '_NULL_TOL', np.inf)
    calls = _spy(monkeypatch, '_cell_average_error')
    s = float(f) if scale is None else scale
    m, phi = _reference(name, length, tau, r, n, s, default)
    _, phi2 = _reference(name, length, tau, r, n, s, default)
    assert len(calls) == 2
    est = calls[0][1]
    assert calls[1][1] == est                       # deterministic
    np.testing.assert_array_equal(phi2, phi)
    true = _shape_error(phi, truth.cell_averages(m))
    assert 1e-6 < true < 1e-2                       # a measurable error
    record_property('margin:test_rev27_estimate_bounds_true_error_within_3x:1',
                    float(true))
    record_property('limit:test_rev27_estimate_bounds_true_error_within_3x:1',
                    float(1e-2))
    assert true <= est <= 3.*true, (est, true)
    record_property('margin:test_rev27_estimate_bounds_true_error_within_3x:2',
                    float(est/true))
    record_property('limit:test_rev27_estimate_bounds_true_error_within_3x:2',
                    float(3.0))


@_needs_ld
def test_rev27_truth_is_the_positive_fundamental(record_property):
    # Sanity of the reference itself: the long-double state at its root is
    # the positive fundamental (every group flux of one sign).
    _p3a_worst_1 = float('inf')
    for name, length, tau, r, f0 in (('shipped', 160., 20., .9, 1.0303871641220366),
                                     ('zone', 165., 8., .9, 1.029198664727961)):
        _, truth = _truth(name, length, tau, r, f0)
        av = truth.cell_averages(mesh.slab_1d(length, 40))
        av = av*np.sign(av[0, 0])
        assert np.all(av > 0)
        _p3a_worst_1 = min(_p3a_worst_1, float(np.min(av)))
    record_property('margin:test_rev27_truth_is_the_positive_fundamental:1',
                    float(_p3a_worst_1))
    record_property('limit:test_rev27_truth_is_the_positive_fundamental:1',
                    float(0.0))


# Decisions vs truth (public API; _NULL_TOL lifted only to read a refused
# state). With an estimate within [1, 3]x the true per-group error, a
# returned state is accurate in every group (true <= tol) and a refusal
# means true > tol/3; a state with true <= tol/3 is accepted and one with
# true > tol refused. Re-derived on the TASK-20261004-01 medium (the
# in-group medium's 440-520 cm cases are gone), every case 3x or more from
# the tolerance at its long-double root (exact double sigma_a), the
# accepted ones in the steady check and in the harmonic check at 0.5 rad/s
# (which the test also calls), measured at 1 and 4 OpenBLAS threads.
# Accepted (steady / harmonic estimate <= 3.3e-4): shipped 150 open
# 1.6e-5 / 9.5e-5, 150 8 s r .9 4.6e-5 / 7.9e-5; 6-family 150 open 400
# cells 3.1e-5 / 1.7e-4; no-precursor 125 open 7.1e-7 / 2.4e-5 (its
# harmonic estimate at 0.5 rad/s is above 3.3e-4 from 135 cm); two-zone
# 155 20 s r .9 1.1e-4 / 8.1e-5. Refused (steady estimate >= 3e-3):
# shipped 180 8 s 4.2e-3, 190 open 3.6e-2; 6-family 175 open 400 cells
# 4.8e-3; no-precursor 180 open 3.5e-3; two-zone 180 open 4.5e-3.
_DECISION_CASES = [
    pytest.param('shipped', 150., None, 1., 40, 1.0298744700464295, id='shipped-L150-open'),
    pytest.param('shipped', 150., 8., .9, 40, 1.0312019181119045, id='shipped-L150-loop8r.9'),
    pytest.param('shipped', 180., 8., 1., 40, 1.0316907029231344, id='shipped-L180-loop8'),
    pytest.param('shipped', 190., None, 1., 40, 1.0301714521656355, id='shipped-L190-open'),
    pytest.param('six', 150., None, 1., 400, 1.0312772853471257, id='six-L150-open-400'),
    pytest.param('six', 175., None, 1., 400, 1.0314679039032801, id='six-L175-open-400'),
    pytest.param('noprec', 125., None, 1., 40, 1.0344212246334734, id='noprec-L125-open'),
    pytest.param('noprec', 180., None, 1., 40, 1.0344212246334734, id='noprec-L180-open'),
    pytest.param('zone', 155., 20., .9, 40, 1.0281858914360698, id='zone-L155-loop20r.9'),
    pytest.param('zone', 180., None, 1., 40, 1.027958612842444, id='zone-L180-open'),
]


@_needs_ld
@pytest.mark.parametrize('name, length, tau, r, n, f0', _DECISION_CASES)
def test_rev27_decisions_follow_true_error(monkeypatch, name, length, tau, r,
                                           n, f0, record_property):
    f, truth = _truth(name, length, tau, r, f0)
    s = float(f)
    m = mesh.slab_1d(length, n)
    sa = np.asarray(FUEL['sigma_a'])*s
    pre, reg = _SETS[name], _api_regions(name, length)

    def static():
        st = flowing.static_reference_cell_averages(FUEL, pre, length, tau, r, m,
                                                    sigma_a=sa, regions=reg)
        return np.real(np.atleast_2d(np.asarray(st['phi0'])))

    def harmonic():
        return flowing.harmonic_reference_cell_averages(FUEL, pre, m, .5, tau, r,
                                                        1e-6, sigma_a=sa,
                                                        regions=reg)
    try:
        phi = static()
        accepted = True
    except ValueError as exc:
        assert 'undetermined' in str(exc)
        accepted = False
        with monkeypatch.context() as mp:
            mp.setattr(flowing, '_NULL_TOL', np.inf)
            phi = static()
    true = _shape_error(phi, truth.cell_averages(m))
    if accepted:
        assert np.all(phi > 0)
        assert true <= _TOL, true                   # accepted => accurate
        record_property('margin:test_rev27_decisions_follow_true_error:1',
                        float(true))
        record_property('limit:test_rev27_decisions_follow_true_error:1',
                        float(_TOL))
        assert np.all(np.isfinite(np.asarray(harmonic())))
    else:
        assert true > _TOL/3, true                  # refused => inaccurate
        record_property('margin:test_rev27_decisions_follow_true_error:2',
                        float(true))
        record_property('limit:test_rev27_decisions_follow_true_error:2',
                        float(_TOL/3))
        with pytest.raises(ValueError, match='undetermined'):
            harmonic()                              # same check, same state
    if true <= _TOL/3:
        assert accepted, true
    if true > _TOL:
        assert not accepted, true


# Scan: the probe states the positivity test judges (critical_sigma_a)
# carry the same kind of estimate, per group, against the true per-group
# error of the probe flux vs the long-double fundamental, for the probes
# within 1e-5 of the long-double root (the per-group rule itself is tested
# deterministically: test_per_group_check_refuses_injected_thermal_error).
# TASK-20261004-01 medium: the scan returns at 150 cm (shipped and
# 6-family, open inlet) and refuses the shipped medium at 185 cm, open
# inlet. Measured on the SkylakeX, Haswell, Zen and SandyBridge OpenBLAS
# kernels at 1, 2 and 4 threads, at the pinned D and with D moved by -3 to
# +3 ulp (REV-f283edb-01): the 150 cm roots lie within 2.0e-7 of the
# long-double ones, with probe estimate/true 1.003-1.32 (SandyBridge, -2
# ulp: 1.0034, its smallest; the [1, 3] bracket holds there but these are
# roundoff samples, not a margin; OPENBLAS_CORETYPE=Zen selects the Haswell
# kernel in this OpenBLAS build, so these are three distinct kernels). The
# refusing case was 178 cm until P2 (REV-67388e8-01): there the scan refused
# from -3 to +3 ulp but returned a root at D +6 ulp (SkylakeX, Haswell;
# also sigma_a +6 ulp) and D -4 ulp (SandyBridge), 2.0e-6 and 6.5e-6 off
# the long-double root. At 185 cm (decimal root 1.030136199798578,
# tests/exact_flowing) the scan refuses in all 25 samples on every kernel
# (D, or sigma_a, moved by -6 to +6 exact ulps; 1, 2 and 4 threads,
# 2026-10-05); whether a probe falls within the window (2-4 of the 25) is a
# roundoff sample, so the case asserts the refusal and only brackets the
# estimate of the probes that fall in the window (estimate/true 1.231-1.29
# in every sample). The case tests the estimate and a refusal robust to
# -6..6 ulps; it is not a factor-3 decision pin (the deciding probe
# estimates of the judged roots near the fundamental go down to 1.1e-3 over
# those samples; the factor-3 refusal pin is 190 cm, tests/test_record_2g).
# The first round's 160 cm (6-family) and 180 cm (no-precursor) cases
# depended on the kernel.
_PROBE_WINDOW = 1e-5


@_needs_ld
@pytest.mark.parametrize('name, length, f0, returns', [
    pytest.param('shipped', 150., 1.0298744700464295, True, id='shipped-L150-open'),
    pytest.param('shipped', 185., 1.030136199798578, False, id='shipped-L185-open'),
    pytest.param('six', 150., 1.0312772853471257, True, id='six-L150-open'),
])
def test_rev27_scan_probe_estimate_bounds_true_error(monkeypatch, name, length,
                                                     f0, returns, record_property):
    f, truth = _truth(name, length, None, 1., f0)
    calls = _spy(monkeypatch, '_null_state_error')
    if returns:
        crit = flowing.critical_sigma_a(FUEL, _SETS[name], length, None, 1.)
        assert abs(crit[0]/float(f)-1.) < 1e-6, crit[0]/float(f)-1.
        record_property('margin:test_rev27_scan_probe_estimate_bounds_true_error:1',
                        float(abs(crit[0]/float(f)-1.)))
        record_property('limit:test_rev27_scan_probe_estimate_bounds_true_error:1',
                        float(1e-6))
    else:
        with pytest.raises(ValueError, match='undetermined'):
            flowing.critical_sigma_a(FUEL, _SETS[name], length, None, 1.)
    near = [(args, e) for args, e in calls
            if abs(float(np.atleast_1d(args[7])[0])/float(f)-1.) < _PROBE_WINDOW]
    if returns:
        assert near                          # the returned root's own probes
    _p3a_worst_2 = 0.0
    for args, est in near:
        xs, states = args[8], np.asarray(args[9])
        flux = states[:, [0, 2]]
        true = _shape_error(flux.T, truth.points(xs).T)
        assert true <= est <= 3.*true, (est, true, len(xs),
                                        float(np.atleast_1d(args[7])[0])/float(f)-1.)
        _p3a_worst_2 = max(_p3a_worst_2, float(est/true))
    if near:
        record_property('margin:test_rev27_scan_probe_estimate_bounds_true_error:2',
                        float(_p3a_worst_2))
        record_property('limit:test_rev27_scan_probe_estimate_bounds_true_error:2',
                        float(3.0))


@_needs_ld
@pytest.mark.parametrize('tau', [None, 8.], ids=['open', 'loop'])
def test_rev27_one_group_control_at_1000cm(monkeypatch, tau, record_property):
    # 1-G is far inside the guard: estimate and true error are roundoff.
    med = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
    pre = [{'beta': .0064, 'lambda': .0784}]
    calls = _spy(monkeypatch, '_cell_average_error')
    m = mesh.slab_1d(1000., 32)
    st = flowing.static_reference_cell_averages(med, pre, 1000., tau, 1., m)
    est = calls[-1][1]
    reg = [(0., 1000., med)]
    f = _ld_root(reg, pre, float(st['sigma_a'])/.01, tau, 1.)
    truth = _LdState(reg, pre, f, tau, 1.)
    true = _shape_error(np.asarray(st['phi0'])[None, :], truth.cell_averages(m))
    assert est < 1e-9 and true < 1e-9, (est, true)
    record_property('margin:test_rev27_one_group_control_at_1000cm:1', float(est))
    record_property('limit:test_rev27_one_group_control_at_1000cm:1', float(1e-9))
    record_property('margin:test_rev27_one_group_control_at_1000cm:2', float(true))
    record_property('limit:test_rev27_one_group_control_at_1000cm:2', float(1e-9))


def test_rev27_refusal_message_does_not_claim_unresolved_shape():
    # The estimate is a measured difference, not a proof that the shape is
    # wrong: the message reports it without claiming "the flux shape is not
    # resolved".
    # Shipped 2-G at 190 cm, open inlet, at its long-double root (estimate
    # 3.6e-2 at 40 cells, test_rev27_decisions_follow_true_error).
    m = mesh.slab_1d(190., 32)
    sa = np.asarray(FUEL['sigma_a'])*1.0301714521656355
    with pytest.raises(ValueError, match='undetermined') as ei:
        flowing.static_reference_cell_averages(FUEL, PRE, 190., None, 1., m,
                                               sigma_a=sa)
    msg = str(ei.value)
    assert 'flux shape is not resolved' not in msg
    assert 'multiple-shooting' in msg and '1e-03' in msg


# ==========================================================================
# REV-05b9d3d-01: stiff media (the check's segments follow the stiffness)
# ==========================================================================
#
# 2-G, thermal D 0.03-0.3 cm and Sigma_a,th ~3.1 /cm at the root: the
# fastest spatial rate is sqrt(3.137/D_th) = 3.2-10.2 /cm, so single
# shooting grows roundoff by e^10 per cm at D_th 0.03. A check on fixed
# 10 cm segments grows it by e^102 inside one segment (and is single
# shooting itself whenever L <= 10 cm): both solves then carry the same
# growing-mode spike, agree, and 0d28a90 returned a "fundamental" with a
# thermal spike of 1e8 (review case below) or estimated an accurate state's
# error at 0.6-7 % of its size.
#
# Truth. Without precursors the fundamental is FLAT and closed form: every
# fission neutron is born fast (chi_prompt [1, 0], TASK-20261004-01) and the
# only scattering is fast to thermal (S[1, 0]), so the thermal balance gives
# phi_1/phi_0 = S[1, 0]/(sigma_a,1*f) and the fast balance
# sigma_a,0*f + S[1, 0] = nu_sigma_f,0 + nu_sigma_f,1*phi_1/phi_0 the
# quadratic sigma_a,0*sigma_a,1*f**2 + (S[1, 0] - nu_sigma_f,0)*sigma_a,1*f
# - nu_sigma_f,1*S[1, 0] = 0 (_flat_scale, its positive root; f = 3.137 at
# nu_sigma_f,1 = 0, 3.137 + 9.6e-9 at 1e-8).
# With a precursor family (beta [6.4e-3, 0], chi [1, 0], open inlet) the
# shape is not flat: the truth is the long-double multiple-shooting state on
# segments of at most 2 e-folds of the fastest mode (_ld_seg_count), which
# reproduces the closed form to < 1e-12 (measured 3e-14 at L = 20 cm).

def _stiff(d_th: float, nsf_th: float) -> dict:
    return dict(D=[1., d_th], v=[2.2e5, 1.1e4], sigma_a=[.01, 1.],
                nu_sigma_f=[.06137, nsf_th], u=20., scatter=[[0., 0.], [.03, 0.]],
                chi_prompt=[1., 0.])


def _flat_scale(med: dict) -> float:
    """Exact positive root of the flat no-precursor balance (comment
    above), in 40-digit decimal from the exact doubles."""
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        dd = decimal.Decimal
        sa0, sa1 = (dd(float(x)) for x in med['sigma_a'])
        n0, n1 = (dd(float(x)) for x in med['nu_sigma_f'])
        s10 = dd(float(med['scatter'][1][0]))
        a, b, c = sa0*sa1, (s10-n0)*sa1, -n1*s10
        return float((-b+(b*b-4*a*c).sqrt())/(2*a))


STIFF_PRE = [{'beta': [6.4e-3, 0.], 'chi': [1., 0.], 'lambda': .0784}]
_STIFF_GROWTH = 2.
_STIFF_N = 20


def _flat_truth(med: dict, n: int) -> np.ndarray:
    """Closed-form flat fundamental (no precursors): (G, n)."""
    f = _flat_scale(med)
    th = med['scatter'][1][0]/(med['sigma_a'][1]*f)
    return np.array([np.ones(n), np.full(n, th)])


def _stiff_truth(med: dict, pre: list[dict], length: float, f0: float):
    """(long-double root, state, cell averages (G, _STIFF_N)) on
    stiffness-aware segments."""
    reg = [(0., length, med)]
    f = _ld_root(reg, pre, f0, None, 1., growth=_STIFF_GROWTH)
    assert abs(float(f)/f0-1.) < 1e-6
    st = _LdState(reg, pre, f, None, 1., growth=_STIFF_GROWTH)
    assert st.residual < 1e-15
    return f, st, st.cell_averages(mesh.slab_1d(length, _STIFF_N))


@_needs_ld
@pytest.mark.parametrize('d_th, nsf_th, length', [(.03, 1e-8, 20.), (.03, 0., 10.),
                                                  (.1, 1e-8, 4.), (.03, 1e-8, 2.)])
def test_rev05_stiff_truth_matches_closed_form(d_th, nsf_th, length, record_property):
    # The long-double truth on stiffness-aware segments reproduces the exact
    # flat fundamental, and its root the closed-form scale.
    med = _stiff(d_th, nsf_th)
    f, _, av = _stiff_truth(med, [], length, 3.137)
    assert abs(float(f)/_flat_scale(med)-1.) < 1e-15
    record_property('margin:test_rev05_stiff_truth_matches_closed_form:1',
                    float(abs(float(f)/_flat_scale(med)-1.)))
    record_property('limit:test_rev05_stiff_truth_matches_closed_form:1',
                    float(1e-15))
    assert _shape_error(av, _flat_truth(med, _STIFF_N)) < 1e-12
    record_property('margin:test_rev05_stiff_truth_matches_closed_form:2',
                    float(_shape_error(av, _flat_truth(med, _STIFF_N))))
    record_property('limit:test_rev05_stiff_truth_matches_closed_form:2',
                    float(1e-12))


# (thermal D, thermal nu_sigma_f, precursors, L, LD root start). The review
# case (D_th 0.03, L = 20 cm: 0d28a90 returned f = 3.137 with a thermal flux
# rising to 1e8, estimate 2.2e-29); thermal nu_sigma_f = 0 (allowed since
# M3) at L = 10 cm, one fixed segment; a precursor family at L = 12 cm.
_STIFF_REFUSED = [
    pytest.param(.03, 1e-8, False, 20., 3.137, id='review-Dth.03-L20'),
    pytest.param(.03, 0., False, 10., 3.137, id='nsf0-Dth.03-L10'),
    pytest.param(.03, 1e-4, True, 12., 3.0987294488515804, id='prec-Dth.03-L12'),
]


@_needs_ld
@pytest.mark.parametrize('d_th, nsf_th, prec, length, f0', _STIFF_REFUSED)
def test_rev05_stiff_short_slab_refused(monkeypatch, d_th, nsf_th, prec, length,
                                        f0, record_property):
    med, pre = _stiff(d_th, nsf_th), (STIFF_PRE if prec else [])
    f, _, truth = _stiff_truth(med, pre, length, f0)
    m = mesh.slab_1d(length, _STIFF_N)
    # No root is returned (every det root's probe states are undetermined)
    # and the default paths fail the same way.
    with pytest.raises(ValueError, match='undetermined'):
        flowing.critical_sigma_a(med, pre, length, None, 1.)
    with pytest.raises(ValueError, match='undetermined'):
        flowing.static_reference_cell_averages(med, pre, length, None, 1., m)
    # At the exact (long-double) root: refused as undetermined, and the
    # refused state is garbage (not a near-tolerance call).
    sa = np.asarray(med['sigma_a'])*float(f)
    calls = _spy(monkeypatch, '_cell_average_error')
    with pytest.raises(ValueError, match='undetermined'):
        flowing.static_reference_cell_averages(med, pre, length, None, 1., m,
                                               sigma_a=sa)
    (args, est), = calls
    phi = np.real(np.array([np.asarray(p) for p in args[-1]]))
    assert _shape_error(phi, truth) > .1, _shape_error(phi, truth)
    record_property('margin:test_rev05_stiff_short_slab_refused:1',
                    float(_shape_error(phi, truth)))
    record_property('limit:test_rev05_stiff_short_slab_refused:1', float(.1))
    assert est > _TOL
    record_property('margin:test_rev05_stiff_short_slab_refused:2', float(est))
    record_property('limit:test_rev05_stiff_short_slab_refused:2', float(_TOL))
    with pytest.raises(ValueError, match='undetermined'):
        flowing.harmonic_reference_cell_averages(med, pre, m, 1., None, 1., 1e-6,
                                                 sigma_a=sa)


# Accurate stiff states (the same family; segments of at most 6 e-folds give
# 4-5 check segments where the fixed layout had one): accepted by the scan
# and the default path, accurate in every group, and the estimate bounds the
# true per-group error within [1, 3]x (measured 1.250; 0d28a90: 0.006-0.07x).
_STIFF_ACCEPTED = [
    pytest.param(.03, 1e-8, False, 2., 3.137, id='review-family-Dth.03-L2'),
    pytest.param(.1, 0., True, 5., 3.0981056089409162, id='prec-Dth.1-L5'),
    pytest.param(.3, 1e-4, True, 8., 3.0984294879933887, id='prec-Dth.3-L8'),
]


@_needs_ld
@pytest.mark.parametrize('d_th, nsf_th, prec, length, f0', _STIFF_ACCEPTED)
def test_rev05_stiff_accurate_state_accepted(monkeypatch, d_th, nsf_th, prec,
                                             length, f0, record_property):
    med, pre = _stiff(d_th, nsf_th), (STIFF_PRE if prec else [])
    f, st, truth = _stiff_truth(med, pre, length, f0)
    probe = _spy(monkeypatch, '_null_state_error')
    calls = _spy(monkeypatch, '_cell_average_error')
    m = mesh.slab_1d(length, _STIFF_N)
    out = flowing.static_reference_cell_averages(med, pre, length, None, 1., m)
    phi = np.real(np.asarray(out['phi0']))
    assert abs(out['sigma_a'][0]/(.01*float(f))-1.) < 1e-9
    record_property('margin:test_rev05_stiff_accurate_state_accepted:1',
                    float(abs(out['sigma_a'][0]/(.01*float(f))-1.)))
    record_property('limit:test_rev05_stiff_accurate_state_accepted:1',
                    float(1e-9))
    assert np.all(phi > 0)
    true = _shape_error(phi, truth)
    est = calls[-1][1]
    assert 1e-8 < true <= _TOL/3, true
    record_property('margin:test_rev05_stiff_accurate_state_accepted:2',
                    float(3.0*true))
    record_property('limit:test_rev05_stiff_accurate_state_accepted:2',
                    float(_TOL))
    assert true <= est <= 3.*true, (est, true)
    record_property('margin:test_rev05_stiff_accurate_state_accepted:3',
                    float(est/true))
    record_property('limit:test_rev05_stiff_accurate_state_accepted:3',
                    float(3.0))
    # the scan's probe states at the returned root
    near = [(a, e) for a, e in probe
            if abs(float(np.atleast_1d(a[7])[0])/float(f)-1.) < 1e-9]
    assert near
    _p3a_worst_4 = 0.0
    for a, e in near:
        flux = np.asarray(a[9])[:, [0, 2]].T
        tp = _shape_error(flux, st.points(a[8]).T)
        assert tp <= e <= 3.*tp, (e, tp)
        _p3a_worst_4 = max(_p3a_worst_4, float(e/tp))
    record_property('margin:test_rev05_stiff_accurate_state_accepted:4',
                    float(_p3a_worst_4))
    record_property('limit:test_rev05_stiff_accurate_state_accepted:4',
                    float(3.0))


# ==========================================================================
# 84c3448: the steady check is per group
# ==========================================================================
#
# A state accurate over all groups but whose thermal flux (1-29 % of the
# fast one) is wrong by more than 1e-3 of its own maximum must be refused.
# 0d28a90 and 9e43938 normalized by one maximum over all groups and accepted
# the stiff states (estimates 4.0e-4 and 1.7e-5 at 9e43938) and the
# in-group medium's two-zone 460 cm state. The TASK-20261004-01 medium has
# no such state 3x from the tolerance: its thermal flux is ~0.47 of the
# fast one, so its per-group and all-group errors differ by at most ~2.2x,
# and a refusal 3x from 1e-3 (estimate >= 3e-3) is never accurate overall.
# Its first-round replacement (two-zone, 170 cm, open inlet, 400 cells,
# estimate 1.63e-3) flipped with one ulp of sigma_a and on the SandyBridge
# kernel (REV-b861a6a-03) and is removed.
#
# The per-group rule is tested deterministically instead
# (test_per_group_check_refuses_injected_thermal_error, REV-f283edb-01):
# an accurate shipped state gets a known thermal-only error, and the
# steady, harmonic and scan-probe checks must refuse it although one
# maximum over all groups would accept it. The two stiff states below are
# kept as EXACT-DOUBLE REGRESSION PINS of real per-group refusals (the
# states 0d28a90 / 9e43938 accepted): their errors are roundoff samples.
# At these doubles they hold on the SkylakeX, Haswell, Zen and SandyBridge
# OpenBLAS kernels at 1 and 4 threads (estimate; true per-group; all-group
# error): stiff-Dth.3-L10 4.2e-2, 3.4e-2, 3.2e-4 (SandyBridge 2.5e-2,
# 2.0e-2, 1.9e-4); stiff-Dth.03-L3 3.7e-3, 3.0e-3, 2.9e-5 (SandyBridge
# 2.0e-3, 1.6e-3, 1.5e-5). They are NOT robust to ulp changes of sigma_a
# (1-3 ulp move the estimates 6-180x and some states are then accepted:
# REV-f283edb-01) and may need re-deriving on another BLAS. The round-1
# stiff-Dth.05-L4 pin is removed: a third roundoff sample adds nothing to
# the deterministic test.
_PER_GROUP_CASES = [
    pytest.param('stiff', 10., .3, 0., 20, 3.137, id='stiff-Dth.3-L10'),
    pytest.param('stiff', 3., .03, 1e-8, 20, 3.137, id='stiff-Dth.03-L3'),
]


@_needs_ld
@pytest.mark.parametrize('name, length, a, b, n, f0', _PER_GROUP_CASES)
def test_steady_check_is_per_group(monkeypatch, name, length, a, b, n, f0, record_property):
    m = mesh.slab_1d(length, n)
    assert name == 'stiff'
    med, pre, tau, r, reg = _stiff(a, b), [], None, 1., None
    f, _, truth = _stiff_truth(med, pre, length, f0)
    np.testing.assert_allclose(truth/truth[0, 0], _flat_truth(med, n), rtol=1e-12)
    record_property('margin:test_steady_check_is_per_group:1',
                    float(_rel(truth/truth[0, 0], _flat_truth(med, n))))
    record_property('limit:test_steady_check_is_per_group:1', float(1e-12))
    sa = np.asarray(med['sigma_a'])*float(f)
    calls = _spy(monkeypatch, '_cell_average_error')
    with pytest.raises(ValueError, match='undetermined') as ei:
        flowing.static_reference_cell_averages(med, pre, length, tau, r, m,
                                               sigma_a=sa, regions=reg)
    assert 'each group relative to its own flux maximum' in str(ei.value)
    (args, est), = calls
    phi = np.real(np.array([np.asarray(p) for p in args[-1]]))
    assert _shape_error_all(phi, truth) < _TOL          # accurate overall
    record_property('margin:test_steady_check_is_per_group:2',
                    float(_shape_error_all(phi, truth)))
    record_property('limit:test_steady_check_is_per_group:2', float(_TOL))
    true = _shape_error(phi, truth)
    assert true > _TOL, true                            # thermal is not
    record_property('margin:test_steady_check_is_per_group:3', float(true))
    record_property('limit:test_steady_check_is_per_group:3', float(_TOL))
    assert true <= est <= 3.*true, (est, true)
    record_property('margin:test_steady_check_is_per_group:4', float(est/true))
    record_property('limit:test_steady_check_is_per_group:4', float(3.0))
    with pytest.raises(ValueError, match='undetermined'):
        flowing.harmonic_reference_cell_averages(med, pre, m, 1., tau, r, 1e-6,
                                                 sigma_a=sa, regions=reg)


# Deterministic per-group rule (REV-f283edb-01). The accurate shipped state
# (60 cm, open inlet, 24 cells, its long-double critical scale; unperturbed
# estimates: steady 5e-13 to 1.2e-11, harmonic at 1 rad/s 8.6e-11 to
# 9.8e-10, scan probe 2.6e-12 to 2.0e-11, over the kernels and ulp changes
# below) gets a thermal-only
# error of eps = 1.2e-3 of the thermal maximum (a constant added to every
# thermal value: the fast maximum, the normalizing entry, is unchanged).
# Each check then reports 1.25*eps = 1.5e-3 (> 1e-3: refused), up to its
# roundoff (measured within 9.3e-7 relative; asserted to 1e-3) on the
# SkylakeX, Haswell, Zen and SandyBridge OpenBLAS kernels at 1 and 4
# threads and with sigma_a or D moved by -3 to +3 ulp; the
# same error relative to ONE maximum over all groups, the pre-84c3448
# rule, is 1.25*eps*max|thermal|/max|fast| = 7.0e-4 (thermal/fast 0.47:
# accepted). Half that error (eps = 6e-4) is accepted by the per-group
# check too (7.5e-4): the check measures the error, it does not refuse
# everything.
_INJECT = 1.2e-3


def _accurate_shipped_check(monkeypatch, kind: str):
    """(check function, its arguments but the values, the values: list of
    G arrays (steady, harmonic) or the (points, 2G+C) states (scan probe),
    the unperturbed estimate) of an accurate shipped 60 cm state."""
    m = mesh.slab_1d(60., 24)
    sa = np.asarray(FUEL['sigma_a'])*_HARM_F0[60.]
    name = {'steady': '_cell_average_error', 'harmonic': '_harmonic_error',
            'scan-probe': '_null_state_error'}[kind]
    calls = _spy(monkeypatch, name)
    if kind == 'steady':
        flowing.static_reference_cell_averages(FUEL, PRE, 60., None, 1., m, sigma_a=sa)
    elif kind == 'harmonic':
        flowing.harmonic_reference_cell_averages(FUEL, PRE, m, 1., None, 1., 1.,
                                                 sigma_a=sa)
    else:
        flowing.critical_sigma_a(FUEL, PRE, 60., None, 1.)
    args, est0 = calls[-1]
    monkeypatch.undo()
    return getattr(flowing, name), args[:-1], args[-1], est0


def _inject_thermal(kind: str, vals, eps: float):
    """vals with eps*max|thermal| added to every thermal value, and the
    thermal/fast ratio of the maxima."""
    if kind == 'scan-probe':
        st = np.array(vals, dtype=complex)
        th, fa = np.abs(st[:, 2]).max(), np.abs(st[:, 0]).max()
        st[:, 2] += eps*th
        return st, th/fa
    v2 = [np.array(v, dtype=complex) for v in vals]
    th, fa = np.abs(v2[1]).max(), np.abs(v2[0]).max()
    v2[1] = v2[1]+eps*th
    return v2, th/fa


@pytest.mark.parametrize('kind', ['steady', 'harmonic', 'scan-probe'])
def test_per_group_check_refuses_injected_thermal_error(monkeypatch, kind, record_property):
    fn, args, vals, est0 = _accurate_shipped_check(monkeypatch, kind)
    assert est0 < _EST0_MAX, est0                      # accurate before
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:1',
                    float(est0))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:1',
                    float(_EST0_MAX))
    bad, ratio = _inject_thermal(kind, vals, _INJECT)
    assert .3 < ratio < .7, ratio                      # thermal below fast
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:2',
                    float(ratio))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:2',
                    float(.7))
    est = fn(*args, bad)
    assert abs(est/(1.25*_INJECT)-1.) < 1e-3, est      # the injected error
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:3',
                    float(abs(est/(1.25*_INJECT)-1.)))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:3',
                    float(1e-3))
    assert est > _TOL, est                             # per group: refused
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:4',
                    float(est))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:4',
                    float(_TOL))
    assert est*ratio < _TOL, est*ratio                 # one maximum: accepted
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:5',
                    float(est*ratio))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:5',
                    float(_TOL))
    half, _ = _inject_thermal(kind, vals, _INJECT/2.)
    assert fn(*args, half) < _TOL                      # a smaller one: accepted
    record_property('margin:test_per_group_check_refuses_injected_thermal_error:6',
                    float(fn(*args, half)))
    record_property('limit:test_per_group_check_refuses_injected_thermal_error:6',
                    float(_TOL))


# ==========================================================================
# REV-05b9d3d-02: the harmonic reference's dynamic solve is checked
# ==========================================================================
#
# Shipped 2-G, open inlet, 40 cells. The dynamic single-shooting solve grows
# roundoff like exp(max Re kappa(omega)*L), and the thermal rate grows like
# sqrt(omega/(2 v D)): on the in-group medium the 1e3 rad/s response was
# wrong by 4e5 at L = 400 cm (no check before 9e43938; only a
# LinAlgWarning). The TASK-20261004-01 medium (thermal v 4e5 cm/s, D 0.85
# cm) keeps the thermal rate below the steady one up to ~1e4 rad/s, so its
# harmonic estimate follows the steady one to 1e3 rad/s (accepted to
# ~160 cm, as the steady state); the dynamic rate dominates at 1e5 rad/s
# (0.38 /cm), where the thermal response is 0.033x the fast one. The truth
# is _LdHarmonic (complex long double, 5 cm segments) at the long-double
# root. At L = 61 cm and 1e5 rad/s only the thermal response is wrong by
# more than 1e-3 of its own maximum (estimate 4.2e-3, true 3.4e-3, at 1 and
# 4 OpenBLAS threads): an all-group denominator (1.1e-4 x 1.25) would
# accept it. At 70 cm: 4.7e-2.
_HARM_F0 = {60.: 1.0290705616540643, 61.: 1.0290806121832294,
            70.: 1.0291698782206529, 100.: 1.0294523726546854}
_W_HIGH = 1e5                       # rad/s: beyond the case band, on purpose


def _harm_case(length: float, n: int = 40):
    f = _truth('shipped', length, None, 1., _HARM_F0[length])[0]
    m = mesh.slab_1d(length, n)
    sa = np.asarray(FUEL['sigma_a'])*float(f)

    def ref(omega):
        av = flowing.harmonic_reference_cell_averages(FUEL, PRE, m, omega, None,
                                                      1., 1., sigma_a=sa)
        return np.array([np.asarray(x) for x in av])

    def truth(omega):
        return _LdHarmonic([(0., length, FUEL)], PRE, f, None, 1., omega,
                           1.).cell_averages(m)
    return ref, truth


@_needs_ld
@pytest.mark.filterwarnings('ignore::scipy.linalg.LinAlgWarning')
def test_rev05_harmonic_truth_matches_reference_where_well_conditioned(record_property):
    # Validates the long-double harmonic truth against the reference where
    # single shooting is well conditioned (L = 60 cm: kappa*L ~ 10 at 1-1e3
    # rad/s): agreement to 1e-8 (measured <= 1.7e-10) at 1-1e3 rad/s.
    ref, truth = _harm_case(60.)
    _p3a_worst_1 = 0.0
    for omega in (1., 100., 1e3):
        assert _response_error(ref(omega), truth(omega))[0] < 1e-8
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(_response_error(ref(omega), truth(omega))[0]))
    record_property('margin:test_rev05_harmonic_truth_matches_reference_where_well_conditioned:1',
                    float(_p3a_worst_1))
    record_property('limit:test_rev05_harmonic_truth_matches_reference_where_well_conditioned:1',
                    float(1e-8))


@_needs_ld
@pytest.mark.filterwarnings('ignore::scipy.linalg.LinAlgWarning')
def test_rev05_harmonic_long_slab_refused_at_high_omega(monkeypatch, record_property):
    # The shipped 100 cm slab: its steady state is accepted (estimate
    # 3.9e-9); the 1e5 rad/s response is not.
    ref, truth = _harm_case(100.)
    with pytest.raises(ValueError,
                       match=r'harmonic response at omega = 100000 rad/s is '
                             r'numerically undetermined'):
        ref(_W_HIGH)
    calls = _spy(monkeypatch, '_harmonic_error')
    # Low omega on the same slab: accepted and accurate in every group
    # (measured 9.6e-8, 4.1e-8, 1.8e-8), estimate within [1, 3]x.
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for omega in (1., 10., 100.):
        pg, _ = _response_error(ref(omega), truth(omega))
        est = calls[-1][1]
        assert pg <= _TOL/3, (omega, pg)
        assert pg <= est <= 3.*pg, (omega, est, pg)
        _p3a_worst_1 = max(_p3a_worst_1, float(3.0*pg))
        _p3a_worst_2 = max(_p3a_worst_2, float(est/pg))
    record_property('margin:test_rev05_harmonic_long_slab_refused_at_high_omega:1',
                    float(_p3a_worst_1))
    record_property('limit:test_rev05_harmonic_long_slab_refused_at_high_omega:1',
                    float(_TOL))
    record_property('margin:test_rev05_harmonic_long_slab_refused_at_high_omega:2',
                    float(_p3a_worst_2))
    record_property('limit:test_rev05_harmonic_long_slab_refused_at_high_omega:2',
                    float(3.0))
    # The refused response is wrong by orders of magnitude (measured 1.4e4).
    monkeypatch.setattr(flowing, '_NULL_TOL', np.inf)
    pg, _ = _response_error(ref(_W_HIGH), truth(_W_HIGH))
    est = calls[-1][1]
    assert pg > 1e2, pg
    record_property('margin:test_rev05_harmonic_long_slab_refused_at_high_omega:3',
                    float(pg))
    record_property('limit:test_rev05_harmonic_long_slab_refused_at_high_omega:3',
                    float(1e2))
    assert pg <= est <= 3.*pg, (est, pg)
    record_property('margin:test_rev05_harmonic_long_slab_refused_at_high_omega:4',
                    float(est/pg))
    record_property('limit:test_rev05_harmonic_long_slab_refused_at_high_omega:4',
                    float(3.0))


@_needs_ld
@pytest.mark.filterwarnings('ignore::scipy.linalg.LinAlgWarning')
@pytest.mark.parametrize('length', [61., 70.])
def test_rev05_harmonic_check_is_per_group(monkeypatch, length, record_property):
    ref, truth = _harm_case(length)
    with pytest.raises(ValueError,
                       match=r'harmonic response at omega = 100000 rad/s is '
                             r'numerically undetermined') as ei:
        ref(_W_HIGH)
    assert "relative to each group's response maximum" in str(ei.value)
    calls = _spy(monkeypatch, '_harmonic_error')
    av = ref(10.)                                       # low omega: accepted
    assert _response_error(av, truth(10.))[0] < 1e-6
    record_property('margin:test_rev05_harmonic_check_is_per_group:1',
                    float(_response_error(av, truth(10.))[0]))
    record_property('limit:test_rev05_harmonic_check_is_per_group:1',
                    float(1e-6))
    monkeypatch.setattr(flowing, '_NULL_TOL', np.inf)
    t = truth(_W_HIGH)
    assert np.abs(t[1]).max() < .05*np.abs(t[0]).max()  # thermal ~30x below
    record_property('margin:test_rev05_harmonic_check_is_per_group:2',
                    float(np.abs(t[1]).max()/np.abs(t[0]).max()))
    record_property('limit:test_rev05_harmonic_check_is_per_group:2',
                    float(.05))
    pg, al = _response_error(ref(_W_HIGH), t)
    est = calls[-1][1]
    assert pg > 2.*_TOL, pg                     # estimate >= 3e-3 (pinned)
    record_property('margin:test_rev05_harmonic_check_is_per_group:3',
                    float(pg))
    record_property('limit:test_rev05_harmonic_check_is_per_group:3',
                    float(2.0*_TOL))
    assert est >= 3.*_TOL, est
    record_property('margin:test_rev05_harmonic_check_is_per_group:4',
                    float(est))
    record_property('limit:test_rev05_harmonic_check_is_per_group:4',
                    float(3.0*_TOL))
    assert pg <= est <= 3.*pg, (est, pg)
    record_property('margin:test_rev05_harmonic_check_is_per_group:5',
                    float(est/pg))
    record_property('limit:test_rev05_harmonic_check_is_per_group:5',
                    float(3.0))
    if length == 61.:
        assert al < _TOL/3, al                  # all-group: 1.1e-4
        record_property('margin:test_rev05_harmonic_check_is_per_group:6',
                        float(3.0*al))
        record_property('limit:test_rev05_harmonic_check_is_per_group:6',
                        float(_TOL))


# ==========================================================================
# The check gives up (inf estimate) and says so
# ==========================================================================

def test_rev05_layout_give_up_refused_with_named_inf_estimate(monkeypatch, record_property):
    # More than _MS_MAX_SEGS segments: no check, estimate inf, refused, and
    # the message says the estimate could not be computed (not a measured
    # error). Shipped 2-G, L = 100 cm: 10 segments of 10 cm.
    m = mesh.slab_1d(100., 40)
    sa = np.asarray(FUEL['sigma_a'])*_HARM_F0[100.]
    flowing.static_reference_cell_averages(FUEL, PRE, 100., None, 1., m, sigma_a=sa)
    monkeypatch.setattr(flowing, '_MS_MAX_SEGS', 3)
    calls = _spy(monkeypatch, '_cell_average_error')
    with pytest.raises(ValueError, match='undetermined') as ei:
        flowing.static_reference_cell_averages(FUEL, PRE, 100., None, 1., m,
                                               sigma_a=sa)
    assert calls[-1][1] == np.inf
    record_property('margin:test_rev05_layout_give_up_refused_with_named_inf_estimate:1',
                    float(calls[-1][1]))
    record_property('limit:test_rev05_layout_give_up_refused_with_named_inf_estimate:1',
                    float(np.inf))
    msg = str(ei.value)
    assert 'inf (not computable' in msg and 'over 3 segments' in msg
    with pytest.raises(ValueError, match='undetermined'):
        flowing.critical_sigma_a(FUEL, PRE, 100., None, 1.)


def test_rev05_harmonic_layout_give_up_named(monkeypatch, record_property):
    # L = 20 cm: the steady layout is 2 segments (10 cm cap); at 3e5 rad/s
    # the thermal rate (sqrt(omega/(2 v D)) ~0.66 /cm on the
    # TASK-20261004-01 medium) cuts the dynamic one to 3 (6 e-folds each).
    # With at most 2 the steady check runs and the harmonic one cannot:
    # refused with the inf estimate named.
    m = mesh.slab_1d(20., 20)
    f, sa = flowing.critical_sigma_a(FUEL, PRE, 20., None, 1.)
    av = flowing.harmonic_reference_cell_averages(FUEL, PRE, m, 3e5, None, 1., 1.,
                                                  sigma_a=sa)
    assert np.all(np.isfinite(np.asarray(av)))
    monkeypatch.setattr(flowing, '_MS_MAX_SEGS', 2)
    flowing.static_reference_cell_averages(FUEL, PRE, 20., None, 1., m, sigma_a=sa)
    calls = _spy(monkeypatch, '_harmonic_error')
    with pytest.raises(ValueError,
                       match=r'harmonic response at omega = 300000 rad/s is '
                             r'numerically undetermined') as ei:
        flowing.harmonic_reference_cell_averages(FUEL, PRE, m, 3e5, None, 1., 1.,
                                                 sigma_a=sa)
    assert calls[-1][1] == np.inf
    record_property('margin:test_rev05_harmonic_layout_give_up_named:1',
                    float(calls[-1][1]))
    record_property('limit:test_rev05_harmonic_layout_give_up_named:1',
                    float(np.inf))
    assert 'inf (not computable' in str(ei.value)


# ==========================================================================
# REV-bf047fb-01: which cells the checks compare, and in which region
# ==========================================================================
#
# Documented: cells about 10 cm apart, always the first and the last. A
# returned state that differs from the multiple-shooting solve only on a
# run of cells spanning more than 10 cm plus one cell, anywhere, or only
# on the first or the last cell, must be seen (estimate ~1.25e-2 for a
# 1e-2 offset); runs of 3 cells (7.5 cm) can fall between sampled cells.

def _offset_estimates(fn, args, vals, n: int, width: int) -> list[float]:
    """fn(*args[:-1], vals') for vals' = vals + 1e-2*max|vals_g| on cells
    [0], [n-1] and every interior run of `width` cells."""
    runs = [[0], [n-1]]+[list(range(s, s+width)) for s in range(1, n-width)]
    out = []
    for cells in runs:
        v2 = [np.array(v, dtype=complex) for v in vals]
        for g, v in enumerate(vals):
            v2[g][cells] += 1e-2*np.abs(v).max()
        out.append(fn(*args[:-1], v2))
    return out


# Shipped 2-G on 60 cm, 2.5 and 2.73 cm cells. The precondition: the
# unperturbed state is well determined, its estimate at least 1e3 below the
# 1e-3 tolerance (_EST0_MAX = 1e-6), so the injected 1e-2 offsets (estimate
# ~1.25e-2) are what the check sees. Measured unperturbed estimates (1 and
# 4 threads): steady 6.4e-12 / 8.0e-12 (24 / 22 cells; SandyBridge 3.2e-12
# / 3.5e-12), harmonic at 1 rad/s 8.7e-11 (SkylakeX), 6.27e-10 (Haswell,
# Zen), 6.28e-10 (SandyBridge): >= 1.6e3x below 1e-6. (The first round
# required 1e-10 and quoted 1.2e-12 for the harmonic estimate, which does
# not reproduce: REV-b861a6a-02.)
_EST0_MAX = 1e-3*_TOL


@pytest.mark.parametrize('n', [24, 22])
def test_revbf_steady_check_compares_cells_10cm_apart(monkeypatch, n, record_property):
    m = mesh.slab_1d(60., n)
    sa = np.asarray(FUEL['sigma_a'])*_HARM_F0[60.]
    calls = _spy(monkeypatch, '_cell_average_error')
    flowing.static_reference_cell_averages(FUEL, PRE, 60., None, 1., m, sigma_a=sa)
    (args, est0), = calls
    assert est0 < _EST0_MAX, est0
    record_property('margin:test_revbf_steady_check_compares_cells_10cm_apart:1',
                    float(est0))
    record_property('limit:test_revbf_steady_check_compares_cells_10cm_apart:1',
                    float(_EST0_MAX))
    width = int(np.ceil(10./m.cell_widths[0]))+1
    ests = _offset_estimates(flowing._cell_average_error, args, args[-1], n, width)
    assert min(ests) > _TOL, int(np.argmin(ests))
    record_property('margin:test_revbf_steady_check_compares_cells_10cm_apart:2',
                    float(min(ests)))
    record_property('limit:test_revbf_steady_check_compares_cells_10cm_apart:2',
                    float(_TOL))


def test_revbf_harmonic_check_compares_cells_10cm_apart(monkeypatch, record_property):
    m = mesh.slab_1d(60., 24)
    sa = np.asarray(FUEL['sigma_a'])*_HARM_F0[60.]
    calls = _spy(monkeypatch, '_harmonic_error')
    flowing.harmonic_reference_cell_averages(FUEL, PRE, m, 1., None, 1., 1.,
                                             sigma_a=sa)
    (args, est0), = calls
    assert est0 < _EST0_MAX, est0
    record_property('margin:test_revbf_harmonic_check_compares_cells_10cm_apart:1',
                    float(est0))
    record_property('limit:test_revbf_harmonic_check_compares_cells_10cm_apart:1',
                    float(_EST0_MAX))
    ests = _offset_estimates(flowing._harmonic_error, args, args[-1], 24, 5)
    assert min(ests) > _TOL, int(np.argmin(ests))
    record_property('margin:test_revbf_harmonic_check_compares_cells_10cm_apart:2',
                    float(min(ests)))
    record_property('limit:test_revbf_harmonic_check_compares_cells_10cm_apart:2',
                    float(_TOL))


@_needs_ld
def test_revbf_cell_edge_one_ulp_below_region_boundary(monkeypatch, record_property):
    # Fuel [0, 30], reflector [30, 90], 21 cells: cell 7's left edge
    # (7.5*90/21 - 45/21) is 30 - 3.6e-15, one ulp below the boundary
    # (non-binary-fraction edges), and the cell is compared (cells about
    # 10 cm apart: 0, 2, 4, 7, ...). It must be integrated with the
    # reflector's matrix from the reflector's first node; taking the node
    # (and region) at or left of the edge integrates it with the fuel's
    # matrix and refuses this accurate state (estimate 5e-2 to 0.46).
    L, xb, n = 90., 30., 21
    m = mesh.slab_1d(L, n)
    left = m.cell_centers-m.cell_widths/2
    assert left[7] < xb < left[7]+1e-12
    record_property('margin:test_revbf_cell_edge_one_ulp_below_region_boundary:1',
                    float(xb-left[7]))
    record_property('limit:test_revbf_cell_edge_one_ulp_below_region_boundary:1',
                    float(1e-12))
    reg = [(0., xb, FUEL), (xb, L, REFL)]
    regions = [dict(x0=x0, x1=x1, medium=med) for x0, x1, med in reg]
    f = _ld_root(reg, PRE, .9815618306793105, None, 1.)
    truth = _LdState(reg, PRE, f, None, 1.).cell_averages(m)
    sa = np.asarray(FUEL['sigma_a'])*float(f)
    calls = _spy(monkeypatch, '_cell_average_error')
    st = flowing.static_reference_cell_averages(FUEL, PRE, L, None, 1., m,
                                                sigma_a=sa, regions=regions)
    assert calls[-1][1] < 1e-9                          # measured 1.2e-13
    record_property('margin:test_revbf_cell_edge_one_ulp_below_region_boundary:2',
                    float(calls[-1][1]))
    record_property('limit:test_revbf_cell_edge_one_ulp_below_region_boundary:2',
                    float(1e-9))
    assert _shape_error(np.asarray(st['phi0']), truth) < 1e-9
    record_property('margin:test_revbf_cell_edge_one_ulp_below_region_boundary:3',
                    float(_shape_error(np.asarray(st['phi0']), truth)))
    record_property('limit:test_revbf_cell_edge_one_ulp_below_region_boundary:3',
                    float(1e-9))
    av = flowing.harmonic_reference_cell_averages(FUEL, PRE, m, 1., None, 1., 1.,
                                                  sigma_a=sa, regions=regions)
    assert np.all(np.isfinite(np.asarray(av)))
