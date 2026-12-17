"""TASK-20261003-01 P2: zero_flux faces (finite volume, matrix exponential,
shooting), nu_sigma_f criticality at fixed Sigma_a, Green's functions, and
the P2 gates as the owner redefined them on 2026-10-06 (card, execution
record: G3 at cell centres with the point source at the box-cell centre,
interpretation K1; G6a expm vs SSM with Richardson toward u -> 0, K2/K3;
G6b FV order; G5 on 640/1280/2560 cells with the roundoff-floor rule).

Independent references, written by the test author (no msrnoise code):
* tests/closed_forms_p2.py: B1 (lecture Eq. (8.85)), B2 (Eq. (8.80), the
  test author's own solution), the B2 response to a precursor point source,
  and the SSM 2013:04 two-group Green's matrix by diagonalization; checked
  here against the P1 test author's mpmath values
  (tests/fixtures/literature_p1_references.json: 40-digit B1/B2,
  300-digit B5 shooting, the 40-digit B4 root);
* tests/exact_flowing.py: the decimal (60-digit) transfer-matrix truths
  (criticality root, unit-production fundamental, harmonic response),
  extended by the test author with zero_flux faces (keyword bc);
* closed forms stated in the tests (the FV half-cell face matrix, the
  point-source jump conditions, a 1-group bare slab without precursors).

Preregistered gates (card; thresholds never changed here):
  G1 B4: nu_sigma_f in [1007.735, 1007.745) x 1e-5 /cm and
     Sigma_a,c(1007.735e-5) < 0.01 < Sigma_a,c(1007.745e-5);
  G2 expm vs B2: Richardson R = 2 G(2u) - G(u) toward u -> infinity,
     max_x |R - G_B2| / max_x |G_B2| <= 1e-6, 31 points, x0 = 0 and -30 cm
     (lit.), omega in {1e-2, 1, 1e2, 1e3};
  G3 FV vs B1 at cell centres (K1: point source at the box-cell centre):
     order >= 1.8 on 512/1024/2048, e2048 <= 1e-4, u_min = 1e-6 cm/s and
     the u_min/10 solve within 1e-6;
  G5 shooting vs expm <= 1e-12 (steady and harmonic, per group) and FV
     order >= 0.9 on 640/1280/2560 cells (pairs gated above 10 x the
     roundoff floor of tests/test_chi_prompt.py), 2-G shipped and 3-G;
  G6a expm vs SSM Eqs. (34)-(40): R = 2 G(u) - G(2u), u = 1e-3 cm/s,
     <= 1e-6 per component, four systems, omega in {0.1, 2, 10, 100},
     x0 = H/2 (31 points);
  G6b FV vs the point-source form (K1): order >= 1.8 per component on
     512/1024/2048 cells (errors reported, not gated).
The test author's choices, fixed in PROGRESS before any run: G2's u per
omega u_w = 10**ceil(log10(|lambda + i omega| T / sqrt(1e-7))) (the card's
residual rule (omega T/u)**2 <= 1e-7 with lambda kept: 1e6, 1e7, 1e9,
1e10 cm/s); G5 on the 100 cm slab of tests/test_chi_prompt.py (u = 20 cm/s,
8 s loop, r = 1, the same subcritical source problems) with zero_flux
faces at 0, 0.1, 1, 10 rad/s.

Metrics: per group / per component, np.abs(ref).max() denominators.
"""
from __future__ import annotations

import decimal
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, flowing, literature as lit, mesh, shooting
from msrnoise.config import ConfigError
from msrnoise.mesh import Mesh1D
from msrnoise.workflows import run_case

import closed_forms_p2 as cf
import exact_flowing as exact

ROOT = Path(__file__).resolve().parents[1]
REFS = json.loads((ROOT/'tests'/'fixtures'/'literature_p1_references.json').read_text())
ZF = dict(left='zero_flux', right='zero_flux')
BCZ = ('zero_flux', 'zero_flux')
U, TAU = 20., 8.

# lecture Table 8.1 (B1-B3) and ANE 90 Table 1 (B4), the P1 test author's reading
LD, LSA, LBETA, LLAM = 0.33, 0.01, 0.0065, 0.1
LPRE = [{'beta': LBETA, 'lambda': LLAM}]


def _mat(name):
    d = config.load_yaml(ROOT/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


MED1, PRE1 = _mat('msr_1g_flowing')
SHIP, SHIP_PRE = _mat('msr_2g_flowing')
# the 3-group set of tests/test_chi_prompt.py (prompt spectrum (0.7, 0.3, 0))
MED3 = dict(D=[2.0, 1.2, .8], v=[2e7, 5e6, 4e5], sigma_a=[1e-3, 3e-3, 1.5e-2],
            nu_sigma_f=[1e-3, 2e-3, 1.8e-2], u=U,
            scatter=[[0., 2e-4, 0.], [6e-3, 0., 1e-3], [5e-4, 9e-3, 0.]],
            chi_prompt=[.7, .3, 0.])
PRE3 = [{'beta': [5e-3, 6.5e-3, 8e-3], 'chi': [.5, .5, 0.], 'lambda': .08}]
# graphite-like reflector of the shipped fuel (tests/test_chi_prompt.py)
REFL2 = dict(D=[1.3, .9], v=[1.8e7, 4e5], sigma_a=[0., 4e-4], nu_sigma_f=[0., 0.],
             u=U, scatter=SHIP['scatter'], chi_prompt=[1., 0.])
SETS = {'1g': (MED1, PRE1), '2g': (SHIP, SHIP_PRE), '3g': (MED3, PRE3)}


def _rel(a, ref) -> float:
    """Worst group of max|a_g - ref_g| / max|ref_g|."""
    a, ref = np.atleast_2d(np.asarray(a)), np.atleast_2d(np.asarray(ref))
    return float(max(np.abs(a[g]-ref[g]).max()/np.abs(ref[g]).max()
                     for g in range(ref.shape[0])))


def _groups(x) -> np.ndarray:
    return np.atleast_2d(np.array([np.asarray(v) for v in x]) if isinstance(x, list)
                         else np.asarray(x))


def _scale(crit) -> float:
    """Common sigma_a factor of a critical_sigma_a result, 1-group: sigma_a."""
    return float(crit[0]) if isinstance(crit, tuple) else float(crit)


def _f_of(med, crit) -> float:
    return _scale(crit) if isinstance(crit, tuple) else float(crit)/float(
        np.atleast_1d(med['sigma_a'])[0])


# ==========================================================================
# the references themselves
# ==========================================================================

def test_closed_forms_match_the_p1_extended_precision_values():
    # B1 / B2 (grad2) at 40 digits and B5 (D form) by 300-digit shooting
    systems = {'large': (300., 400.), 'small': (50., 100.)}
    w1 = w2 = 0.
    for row in REFS['green_grad2']:
        H, L = systems[row['system']]
        n1 = LSA+LD*(math.pi/H)**2
        n2 = REFS[f"b2_critical_nu_sigma_f_{row['system']}"]
        x, x0, w = row['x']+H/2, row['x0']+H/2, row['omega']
        g1 = cf.b1_green_grad2(x, x0, w, H=H, D=LD, sigma_a=LSA, nu_sigma_f=n1,
                               beta=LBETA, lam=LLAM, v=100/(LBETA*n1))
        g2 = cf.b2_green_grad2(x, x0, w, H=H, L=L, D=LD, sigma_a=LSA, nu_sigma_f=n2,
                               beta=LBETA, lam=LLAM, v=100/(LBETA*n2))
        w1 = max(w1, abs(g1-complex(*row['b1']))/abs(complex(*row['b1'])))
        w2 = max(w2, abs(g2-complex(*row['b2']))/abs(complex(*row['b2'])))
    assert w1 <= 1e-11 and w2 <= 1e-10, (w1, w2)      # measured 4.4e-13, 4.4e-12
    w5 = 0.
    for row in REFS['b5_green_D']:
        G = cf.b5_green_D(row['z'], row['z0'], row['omega'], cf.T9[row['system']])
        ref = np.array([[complex(*c) for c in r] for r in row['G']])
        for j in range(2):
            w5 = max(w5, np.abs(G[:, j]-ref[:, j]).max()/np.abs(ref[:, j]).max())
    assert w5 <= 1e-11, w5                            # measured 6.5e-14
    for s, k in REFS['b5_k'].items():
        assert cf.b5_k(cf.T9[s]) == pytest.approx(k, rel=1e-14)


def test_closed_form_kernel_solves_its_equation():
    # g'' - mu g = delta, g(0) = g(H) = 0, by second differences off the
    # source point and the derivative jump at it; W'' - mu W = 1.
    H, x0 = 7.0, 2.6
    for mu in (-.31+.02j, .8-.4j, 25.+3j, -(math.pi/H)**2*.5):
        h = 1e-4
        x = np.array([.7, 1.9, 4.2, 6.3])
        gpp = (cf.kernel(x+h, x0, mu, H)-2*cf.kernel(x, x0, mu, H)+cf.kernel(x-h, x0, mu, H))/h**2
        np.testing.assert_allclose(gpp, mu*cf.kernel(x, x0, mu, H), rtol=1e-5)
        jump = ((cf.kernel(x0+h, x0, mu, H)-cf.kernel(x0, x0, mu, H))
                - (cf.kernel(x0, x0, mu, H)-cf.kernel(x0-h, x0, mu, H)))/h
        assert abs(jump-1) <= 1e-3
        assert abs(cf.kernel(0., x0, mu, H)) == 0 and abs(cf.kernel(H, x0, mu, H)) <= 1e-15
        Wpp = (cf.unit_response(x+h, mu, H)-2*cf.unit_response(x, mu, H)
               + cf.unit_response(x-h, mu, H))/h**2
        np.testing.assert_allclose(Wpp-mu*cf.unit_response(x, mu, H), 1., rtol=1e-5)
        xs = np.linspace(0, H, 20001)
        Ws = cf.unit_response(xs, mu, H)
        trap = (Ws[1:]+Ws[:-1]).sum()*(xs[1]-xs[0])/2
        assert abs(trap/cf.unit_response_integral(mu, H)-1) <= 1e-6


def test_decimal_zero_flux_truth_against_closed_forms():
    # The test author's zero_flux extension of exact_flowing: a 1-group
    # bare slab without precursors is critical at sigma_a = nu_sigma_f -
    # D (pi/L)^2 with phi ~ sin(pi x/L); with a reflecting left face, at
    # D (pi/(2L))^2 (cos). Decimal roots to 1e-40.
    L = 40.
    med = dict(D=1.3, v=2e5, sigma_a=1e-2, nu_sigma_f=1.2e-2, u=U)
    for bc, B in ((BCZ, math.pi/L), (('reflecting', 'zero_flux'), math.pi/(2*L)),
                  (('zero_flux', 'reflecting'), math.pi/(2*L))):
        f0 = (1.2e-2-1.3*B*B)/1e-2
        fund = exact.slab_fundamental([(0., L, med)], [], None, 1., f0, bc=bc)
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            pi = Decimal('3.14159265358979323846264338327950288419716939937510582097494')
            k = pi/Decimal(repr(L)) if bc == BCZ else pi/(2*Decimal(repr(L)))
            want = (Decimal(1.2e-2)-Decimal(1.3)*k*k)/Decimal(1e-2)
            assert abs(fund['f']/want-1) < Decimal('1e-40'), bc
        assert fund['positive'] and fund['bc'] == bc
        cells = np.array(exact.slab_steady_cells(fund, 8))[0]
        e = np.linspace(0., L, 9)
        if bc[0] == 'reflecting':                 # cos(B x): J(0) = 0, phi(L) = 0
            want = (np.sin(B*e[1:])-np.sin(B*e[:-1]))/B/(L/8)
        else:                                     # sin(B x): phi(0) = 0
            want = (np.cos(B*e[:-1])-np.cos(B*e[1:]))/B/(L/8)
        want = want/(1.2e-2*want.sum()*L/8)       # unit production
        np.testing.assert_allclose(cells, want, rtol=1e-13)
    # a higher mode is not "positive" (sin(2 pi x/L))
    f2 = (1.2e-2-1.3*(2*math.pi/L)**2)/1e-2
    assert not exact.slab_fundamental([(0., L, med)], [], None, 1., f2, bc=BCZ,
                                      rel=1e-4)['positive']


# ==========================================================================
# finite volume: the zero_flux face (half-cell current J = 2 D phi_b/dx)
# ==========================================================================

_GRADED = np.array([.4, 1.1, .7, 2.3, .9, .5])
_GD = np.array([1.7, .45, 2.2, .8, 3.1, 1.25])     # D differs from cell to cell


def _graded_mesh() -> Mesh1D:
    return Mesh1D(np.cumsum(_GRADED)-_GRADED/2, _GRADED, float(_GRADED.sum()))


@pytest.mark.parametrize('left, right', [('zero_flux', 'zero_flux'), ('zero_flux', 'reflecting'),
                                         ('reflecting', 'zero_flux')])
def test_leakage_zero_flux_face_is_the_half_cell_current(left, right):
    # The face value 0 a half cell from the boundary cell's centre: J(0) =
    # +2 D_0 phi_0/dx_0 and J(L) = -2 D_n phi_n/dx_n, so the boundary cell
    # loses 2 D_b/dx_b^2 (its own D and width; graded mesh, D != 1 and
    # different in the neighbour) and nothing else changes.
    m = _graded_mesh()
    ref = flowing.leakage(m, _GD).toarray()
    got = flowing.leakage(m, _GD, left, right).toarray()
    want = np.zeros_like(ref)
    if left == 'zero_flux':
        want[0, 0] = -2*_GD[0]/_GRADED[0]**2
    if right == 'zero_flux':
        want[-1, -1] = -2*_GD[-1]/_GRADED[-1]**2
    np.testing.assert_allclose(got-ref, want, rtol=1e-15, atol=0)
    # gamma is ignored on a zero_flux face
    np.testing.assert_array_equal(
        flowing.leakage(m, _GD, left, right, gamma_left=3., gamma_right=5.).toarray(), got)
    # one face at a time: the other face's row is the reflecting one
    assert np.array_equal(got[1:-1], ref[1:-1])


def test_leakage_zero_flux_differs_from_a_full_cell_and_from_vacuum():
    m = _graded_mesh()
    z = flowing.leakage(m, _GD, 'zero_flux', 'zero_flux').toarray()
    v = flowing.leakage(m, _GD, 'vacuum', 'vacuum').toarray()
    r = flowing.leakage(m, _GD, 'robin', 'robin', gamma_left=2*_GD[0]/_GRADED[0],
                        gamma_right=2*_GD[-1]/_GRADED[-1]).toarray()
    # the documented equivalence: robin with g = 2 D_b/dx_b on each face
    np.testing.assert_allclose(z, r, rtol=1e-15, atol=0)
    assert not np.allclose(z, v)


@pytest.mark.parametrize('name', ['1g', '2g', '3g'])
def test_coupled_block_and_solves_carry_the_zero_flux_faces(name):
    med, pre = SETS[name]
    G = np.atleast_1d(med['D']).size
    m = mesh.slab_1d(50., 10)
    n = m.n_cells
    for left, right in (('zero_flux', 'zero_flux'), ('zero_flux', 'reflecting'),
                        ('reflecting', 'zero_flux')):
        ref = flowing.coupled_block(m, med, pre, .7, TAU, 1.).toarray()
        got = flowing.coupled_block(m, med, pre, .7, TAU, 1., left=left, right=right).toarray()
        want = np.zeros_like(ref)
        D = np.atleast_1d(np.asarray(med['D'], dtype=float))
        dx = 5.
        for g in range(G):            # neutron rows are -leakage + ...: + 2 D_g/dx^2
            if left == 'zero_flux':
                want[g*n, g*n] = 2*D[g]/dx**2
            if right == 'zero_flux':
                want[g*n+n-1, g*n+n-1] = 2*D[g]/dx**2
        np.testing.assert_allclose(got-ref, want, rtol=0, atol=1e-15*np.abs(ref).max())
        # coupled_block_arrays with explicit (G, n) arrays: the same block
        cells = {k: np.repeat(np.atleast_1d(np.asarray(med[k], float))[:, None], n, axis=1)
                 for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
        chi = np.atleast_1d(np.asarray(med.get('chi_prompt', [1.]), float))
        arr = flowing.coupled_block_arrays(
            m, cells['D'], cells['v'], cells['sigma_a'], cells['nu_sigma_f'], U, pre, .7,
            TAU, 1., med.get('scatter'), left=left, right=right, groups=G,
            chi_prompt=np.repeat(chi[:, None], n, axis=1)).toarray()
        np.testing.assert_array_equal(arr, got)
        q = [1., .5, .25][:G]
        phi, C = flowing.solve_coupled(m, med, pre, .7, TAU, 1., source_n=q, left=left,
                                       right=right)
        b = np.zeros(got.shape[0], dtype=complex)
        for g in range(G):
            b[g*n:(g+1)*n] = q[g]
        x = np.linalg.solve(got, b)
        np.testing.assert_allclose(_groups(phi if G > 1 else [phi]),
                                   x[:G*n].reshape(G, n), rtol=1e-12)
        phi2, _ = flowing.solve_coupled_arrays(
            m, cells['D'], cells['v'], cells['sigma_a'], cells['nu_sigma_f'], U, pre, .7,
            TAU, 1., med.get('scatter'), source_n=q, left=left, right=right, groups=G,
            chi_prompt=np.repeat(chi[:, None], n, axis=1))
        np.testing.assert_allclose(_groups(phi2 if G > 1 else [phi2]),
                                   x[:G*n].reshape(G, n), rtol=1e-12)


def test_fv_zero_flux_diffusion_is_second_order_against_a_closed_form():
    # One group, no precursors, uniform source q on a zero-flux slab:
    # -D phi'' + s phi = q, phi = (q/s) (1 - cosh(k (x - L/2))/cosh(k L/2)),
    # k = sqrt(s/D), cell averages exactly. D = 2.7 cm (not 1).
    L, Dd, sa = 30., 2.7, .02
    k = math.sqrt(sa/Dd)
    med = dict(D=Dd, v=1e5, sigma_a=sa, nu_sigma_f=0., u=U)
    errs = []
    for n in (64, 128, 256):
        m = mesh.slab_1d(L, n)
        e = np.linspace(0., L, n+1)
        exact_av = (1/sa)*(1-(np.sinh(k*(e[1:]-L/2))-np.sinh(k*(e[:-1]-L/2)))
                           / (k*np.cosh(k*L/2))/(L/n))
        phi, _ = flowing.solve_coupled(m, med, [], 0., None, 1., source_n=1., **ZF)
        errs.append(np.abs(np.real(phi)-exact_av).max()/np.abs(exact_av).max())
    orders = np.log2(np.array(errs[:-1])/np.array(errs[1:]))
    assert np.all(orders >= 1.9), (errs, orders)


# ==========================================================================
# matrix exponential, scans, references, shooting: zero_flux faces
# ==========================================================================

def _expm_entries(face: dict) -> dict:
    """Every matrix-exponential / shooting entry with faces `face`."""
    m = mesh.slab_1d(60., 6)
    return {
        'critical_sigma_a': lambda: flowing.critical_sigma_a(MED1, PRE1, 60., TAU, 1., **face),
        'critical_nu_sigma_f': lambda: flowing.critical_nu_sigma_f(MED1, PRE1, 60., TAU, 1.,
                                                                   **face),
        'static_reference': lambda: flowing.static_reference_cell_averages(
            MED1, PRE1, 60., TAU, 1., m, **face),
        'harmonic_reference': lambda: flowing.harmonic_reference_cell_averages(
            MED1, PRE1, m, .5, TAU, 1., 1e-6, **face),
        'steady_source': lambda: flowing.steady_source_cell_averages(
            MED1, PRE1, 60., TAU, 1., m, source_n=1., omega=.5, **face),
        'shooting': lambda: shooting.harmonic_source_cell_averages(
            MED1, PRE1, 60., m, .5, TAU, 1., 1., **face),
        'point_source_response': lambda: flowing.point_source_response(
            MED1, PRE1, 60., TAU, 1., [10.], 30., .5, group=0, **face),
        'green_function': lambda: flowing.green_function(
            MED1, PRE1, 60., TAU, 1., [10.], 30., .5, form='D', group=0, **face),
    }


@pytest.mark.parametrize('face', [dict(left='vacuum'), dict(right='vacuum'),
                                  dict(left='robin'), dict(right='robin'),
                                  dict(left='robin', right='zero_flux'),
                                  dict(left='dirichlet')],
                         ids=['vacuum-left', 'vacuum-right', 'robin-left', 'robin-right',
                              'robin-zf', 'unknown'])
@pytest.mark.parametrize('entry', list(_expm_entries({})))
def test_expm_entries_refuse_finite_volume_only_faces(entry, face):
    # vacuum and robin exist on the finite-volume side only: the exact
    # machinery refuses them instead of treating them as reflecting
    with pytest.raises(ValueError, match='boundary'):
        _expm_entries(face)[entry]()


@pytest.mark.parametrize('entry', list(_expm_entries({})))
def test_expm_entries_default_to_reflecting(entry):
    fn = {'critical_sigma_a': flowing.critical_sigma_a,
          'critical_nu_sigma_f': flowing.critical_nu_sigma_f,
          'static_reference': flowing.static_reference_cell_averages,
          'harmonic_reference': flowing.harmonic_reference_cell_averages,
          'steady_source': flowing.steady_source_cell_averages,
          'shooting': shooting.harmonic_source_cell_averages,
          'point_source_response': flowing.point_source_response,
          'green_function': flowing.green_function}[entry]
    sig = inspect.signature(fn)
    assert sig.parameters['left'].default == 'reflecting'
    assert sig.parameters['right'].default == 'reflecting'
    a = _expm_entries({})[entry]()
    b = _expm_entries(dict(left='reflecting', right='reflecting'))[entry]()
    z = _expm_entries(ZF)[entry]()

    def flat(r):
        if isinstance(r, dict):
            return np.concatenate([np.ravel(np.asarray(_groups(v) if isinstance(v, list)
                                                       else v, dtype=complex))
                                   for k, v in sorted(r.items()) if v is not None])
        if isinstance(r, tuple):
            return np.concatenate([np.ravel(np.asarray(_groups(v) if isinstance(v, list)
                                                       else v, dtype=complex)) for v in r])
        return np.ravel(np.asarray(_groups(r) if isinstance(r, list) else r, dtype=complex))
    assert flat(a).tobytes() == flat(b).tobytes()
    assert not np.allclose(flat(z), flat(a))


@pytest.mark.parametrize('face', [dict(left='zero_flux', right='zero_flux'),
                                  dict(left='zero_flux'), dict(right='zero_flux')],
                         ids=['both', 'left', 'right'])
def test_fv_entries_default_and_explicit_faces(face):
    m = mesh.slab_1d(40., 8)
    for med, pre in ((MED1, PRE1), (SHIP, SHIP_PRE)):
        a = flowing.coupled_block(m, med, pre, .3, TAU, 1.).toarray()
        b = flowing.coupled_block(m, med, pre, .3, TAU, 1., left='reflecting',
                                  right='reflecting').toarray()
        z = flowing.coupled_block(m, med, pre, .3, TAU, 1., **face).toarray()
        assert np.array_equal(a, b) and not np.array_equal(a, z)
    for fn in (flowing.coupled_block, flowing.coupled_block_arrays, flowing.solve_coupled,
               flowing.solve_coupled_arrays, flowing.leakage, flowing.fv_green_function):
        sig = inspect.signature(fn)
        assert sig.parameters['left'].default == 'reflecting', fn
        assert sig.parameters['right'].default == 'reflecting', fn


# --- criticality on zero_flux slabs against the decimal truth -------------

_CRIT_CASES = [pytest.param(name, tau, bc, id=f'{name}-{tau}-{bc[0][0]}{bc[1][0]}')
               for name in ('1g', '2g', '3g') for tau in (TAU, None)
               for bc in (BCZ, ('zero_flux', 'reflecting'), ('reflecting', 'zero_flux'))]


def _crit_gate(regs, pre, f, omegas=(0.,)) -> float:
    # the TASK-20261004-01 rule on a 100 cm slab (conditioning bound), and
    # never below 1e-12: the scan's own root tolerance tol = 1e-13 is in
    # units of nu_sigma_f/sigma_a (measured here 1.6e-14 .. 5.5e-13)
    return max(1e-12, exact.conditioning_bound(regs, pre, omegas, f))


@pytest.mark.parametrize('name, tau, bc', _CRIT_CASES)
def test_zero_flux_criticality_root_matches_decimal_truth(name, tau, bc):
    med, pre = SETS[name]
    L = 100.
    crit = flowing.critical_sigma_a(med, pre, L, tau, 1., left=bc[0], right=bc[1])
    f = _f_of(med, crit)
    fund = exact.slab_fundamental([(0., L, med)], pre, tau, 1., f, bc=bc)
    assert fund['positive'], 'the decimal state at the root is the fundamental'
    assert abs(Decimal(f)/fund['f']-1) <= Decimal(_crit_gate([(0., L, med)], pre, f))
    # the face matters: the reflecting root is a different one
    refl = _f_of(med, flowing.critical_sigma_a(med, pre, L, tau, 1.))
    assert abs(refl/f-1) > 1e-3


_WALK_CASES = ([pytest.param(L, BCZ, id=f'L{L:g}-zz') for L in (33., 36., 38., 40.)]
               # one zero_flux face leaks too (REV-258da33-02, the verifier's
               # V3: leaky only with both faces): half the bare-slab buckling
               + [pytest.param(L, bc, id=f'L{L:g}-{bc[0][0]}{bc[1][0]}')
                  for L in (17., 18., 19., 20.)
                  for bc in (('zero_flux', 'reflecting'), ('reflecting', 'zero_flux'))])


@pytest.mark.parametrize('L, bc', _WALK_CASES)
@pytest.mark.parametrize('tau', [None, TAU])
def test_one_group_walk_reaches_a_leaky_fundamental_below_the_grid(L, bc, tau):
    # A short slab with a zero_flux face leaks so much that the critical
    # sigma_a is below 0.4 nu_sigma_f (the grid's lower end) and below
    # (1 - beta) min(nu_sigma_f/sigma_a) (the walk's lower bound without
    # leakage): the walk must search down to sigma_a = 0 whenever a face
    # is zero_flux, one face or both.
    sa = flowing.critical_sigma_a(MED1, PRE1, L, tau, 1., left=bc[0], right=bc[1])
    assert 0 < sa < .4*MED1['nu_sigma_f']*(1-PRE1[0]['beta'])
    f = sa/MED1['sigma_a']
    fund = exact.slab_fundamental([(0., L, MED1)], PRE1, tau, 1., f, bc=bc)
    assert fund['positive']
    # absolute in units of nu_sigma_f/sigma_a (= 1 here): the scan's tol
    assert abs(Decimal(f)-fund['f']) <= Decimal('1e-12')     # measured <= 4e-14


def test_zero_flux_criticality_with_a_reflector_region():
    L, xb = 100., 60.
    regions = [dict(x0=0., x1=xb, medium=SHIP), dict(x0=xb, x1=L, medium=REFL2)]
    for bc in (BCZ, ('reflecting', 'zero_flux')):
        crit = flowing.critical_sigma_a(SHIP, SHIP_PRE, L, TAU, 1., regions=regions,
                                        left=bc[0], right=bc[1])
        f = _scale(crit)
        regs = [(0., xb, SHIP), (xb, L, REFL2)]
        fund = exact.slab_fundamental(regs, SHIP_PRE, TAU, 1., f, bc=bc)
        assert fund['positive']
        assert abs(Decimal(f)/fund['f']-1) <= Decimal(_crit_gate(regs, SHIP_PRE, f))
        st = flowing.static_reference_cell_averages(SHIP, SHIP_PRE, L, TAU, 1.,
                                                    mesh.slab_1d(L, 20), regions=regions,
                                                    left=bc[0], right=bc[1])
        truth = np.array(exact.slab_steady_cells(fund, 20))
        assert _rel(np.real(_groups(st['phi0'])), truth) <= _crit_gate(regs, SHIP_PRE, f)


@pytest.fixture(scope='module')
def zf_truths():
    """Decimal fundamentals of the 100 cm zero_flux sets (cached)."""
    cache = {}

    def get(name, tau):
        if (name, tau) not in cache:
            med, pre = SETS[name]
            m = mesh.slab_1d(100., 40)
            st = flowing.static_reference_cell_averages(med, pre, 100., tau, 1., m, **ZF)
            f = float(np.atleast_1d(st['sigma_a'])[0]/np.atleast_1d(med['sigma_a'])[0])
            fund = exact.slab_fundamental([(0., 100., med)], pre, tau, 1., f, bc=BCZ)
            cache[(name, tau)] = (st, f, fund)
        return cache[(name, tau)]
    return get


@pytest.mark.parametrize('name', ['1g', '2g', '3g'])
@pytest.mark.parametrize('tau', [TAU, None])
def test_zero_flux_static_reference_matches_decimal_fundamental(zf_truths, name, tau):
    st, f, fund = zf_truths(name, tau)
    med, pre = SETS[name]
    phi0 = np.real(_groups(st['phi0']))
    assert np.all(phi0 > 0)                    # positive fundamental in every group
    truth = np.array(exact.slab_steady_cells(fund, 40))
    assert _rel(phi0, truth) <= _crit_gate([(0., 100., med)], pre, f)   # measured <= 7.1e-10
    # unit production (the references' normalization)
    nsf = np.atleast_1d(med['nu_sigma_f'])
    assert abs(sum(nsf[g]*phi0[g].sum()*2.5 for g in range(phi0.shape[0]))-1) <= 1e-12
    # the zero_flux state is not the reflecting one
    refl = flowing.static_reference_cell_averages(med, pre, 100., tau, 1., mesh.slab_1d(100., 40))
    assert _rel(np.real(_groups(refl['phi0'])), phi0) > 1e-2


@pytest.mark.parametrize('name', ['1g', '2g', '3g'])
@pytest.mark.parametrize('tau', [TAU, None])
def test_zero_flux_harmonic_reference_matches_decimal_response(zf_truths, name, tau):
    # 1e-6: the double scan root's offset from the decimal root, amplified
    # near DC (G ~ 1/omega at criticality); measured <= 2.5e-8 (2-G, open
    # inlet, 0.1 rad/s), <= 3e-9 from 1 rad/s.
    st, f, fund = zf_truths(name, tau)
    med, pre = SETS[name]
    m = mesh.slab_1d(100., 40)
    for w in ((.1, 1., 10.) if name != '3g' else (1.,)):
        h = flowing.harmonic_reference_cell_averages(med, pre, m, w, tau, 1., 1.0,
                                                     sigma_a=st['sigma_a'],
                                                     root_bracket=st['root_bracket'], **ZF)
        truth = np.array(exact.slab_harmonic_cells(fund, 40, w))
        assert _rel(_groups(h), truth) <= 1e-6, (name, tau, w)


def test_zero_flux_harmonic_default_path_equals_root_aware_path():
    # sigma_a omitted: the reference scans with the same faces
    m = mesh.slab_1d(100., 20)
    st = flowing.static_reference_cell_averages(SHIP, SHIP_PRE, 100., TAU, 1., m, **ZF)
    a = flowing.harmonic_reference_cell_averages(SHIP, SHIP_PRE, m, 1., TAU, 1., 1., **ZF)
    b = flowing.harmonic_reference_cell_averages(SHIP, SHIP_PRE, m, 1., TAU, 1., 1.,
                                                 sigma_a=st['sigma_a'], **ZF)
    assert _rel(_groups(a), _groups(b)) <= 1e-9


def test_zero_flux_supplied_higher_mode_is_refused_as_not_positive():
    # mode 2 of the 1-G zero_flux slab (decimal root near the bare-slab
    # estimate (nu_sigma_f (1 - beta) - D (2 pi/L)^2)/sigma_a)
    L = 100.
    guess = (MED1['nu_sigma_f']*(1-PRE1[0]['beta'])-MED1['D']*(2*math.pi/L)**2)/MED1['sigma_a']
    f2 = exact.slab_critical_scale([(0., L, MED1)], PRE1, TAU, 1., guess, rel=1e-4, bc=BCZ)
    fund2 = exact.slab_fundamental([(0., L, MED1)], PRE1, TAU, 1., float(f2), bc=BCZ, rel=1e-5)
    assert not fund2['positive']
    f1 = _f_of(MED1, flowing.critical_sigma_a(MED1, PRE1, L, TAU, 1., **ZF))
    assert float(f2) < f1
    with pytest.raises(ValueError, match='not a positive fundamental'):
        flowing.static_reference_cell_averages(MED1, PRE1, L, TAU, 1., mesh.slab_1d(L, 20),
                                               sigma_a=float(f2)*MED1['sigma_a'], **ZF)
    with pytest.raises(ValueError, match='not a positive fundamental'):
        flowing.harmonic_reference_cell_averages(MED1, PRE1, mesh.slab_1d(L, 20), 1., TAU, 1.,
                                                 1., sigma_a=float(f2)*MED1['sigma_a'], **ZF)


# --- determinacy checks: unchanged constants, refusals on zero_flux slabs ---

def test_determinacy_constants_unchanged():
    assert flowing._NULL_TOL == 1e-3 and flowing._NULL_EST_FACTOR == 1.25
    assert flowing._MS_SEG == 10.0 and flowing._MS_GROWTH == 6.0
    assert flowing._MS_MAX_SEGS == 20000 and flowing._MS_DENSE_MAX == 1024
    assert flowing._CRIT_RTOL == 1e-5 and flowing._MS_ROOT_RTOL == 1e-13
    assert flowing._SIGN_BRACKETS == (1e-12, 1e-10, 1e-8, 1e-6)


def test_zero_flux_long_slab_is_refused_as_undetermined():
    # shipped 2-G, 8 s loop, zero_flux: 190 cm has no determined root
    # (measured: 166 undetermined roots), so the scan refuses
    with pytest.raises(ValueError, match='numerically undetermined'):
        flowing.critical_sigma_a(SHIP, SHIP_PRE, 190., TAU, 1., **ZF)


def test_zero_flux_harmonic_check_refuses_an_undetermined_response():
    # 175 cm: the static state is determined; the 1e3 rad/s response is not
    # (estimate 5.7e-3 against _NULL_TOL 1e-3), 10 rad/s is
    L = 175.
    m = mesh.slab_1d(L, 40)
    st = flowing.static_reference_cell_averages(SHIP, SHIP_PRE, L, TAU, 1., m, **ZF)
    kw = dict(sigma_a=st['sigma_a'], root_bracket=st['root_bracket'], **ZF)
    flowing.harmonic_reference_cell_averages(SHIP, SHIP_PRE, m, 10., TAU, 1., 1., **kw)
    with pytest.raises(ValueError, match='harmonic response at omega = 1000 rad/s is '
                                         'numerically undetermined'):
        flowing.harmonic_reference_cell_averages(SHIP, SHIP_PRE, m, 1e3, TAU, 1., 1., **kw)


def test_zero_flux_determinacy_estimate_tracks_the_true_error(zf_truths):
    # the check's estimate (1.25 x the multiple-shooting discrepancy, run
    # with the same faces) is small on a determined zero_flux state and at
    # least of the order of the true error
    st, f, fund = zf_truths('2g', TAU)
    G = 2
    betas, chis = flowing._precursor_arrays(SHIP_PRE, G)
    reg = flowing._region_tables(None, 100., G, SHIP)
    scale = np.asarray(st['sigma_a'])/np.asarray(SHIP['sigma_a'])
    m = mesh.slab_1d(100., 40)
    phi0 = np.real(_groups(st['phi0']))
    est = flowing._cell_average_error(reg, SHIP_PRE, betas, chis, G, TAU, 1., scale, m,
                                      phi0, bc=BCZ)
    true = _rel(phi0, np.array(exact.slab_steady_cells(fund, 40)))
    assert est <= 1e-6 and est >= .1*true, (est, true)
    # with reflecting faces the multiple-shooting solve is another problem:
    # the estimate is O(1) and the state would be refused
    est_r = flowing._cell_average_error(reg, SHIP_PRE, betas, chis, G, TAU, 1., scale, m, phi0)
    assert est_r > flowing._NULL_TOL


# --- positivity on zero_flux faces: interior probes and the outward slope ---

def _one_group_null(tau=None, L=100.):
    sa = flowing.critical_sigma_a(MED1, PRE1, L, tau, 1., **ZF)
    betas, chis = flowing._precursor_arrays(PRE1, 1)
    reg = flowing._region_tables(None, L, 1, MED1)
    scale = np.array([sa/MED1['sigma_a']])
    m, _ = flowing._steady_system(reg, PRE1, betas, chis, 1, tau, 1., scale, bc=BCZ)
    coef = flowing._steady_null_coefficients(m)
    s, pos = flowing._fundamental_sign(reg, coef, PRE1, betas, chis, L, 1, scale=scale, bc=BCZ)
    assert pos
    return reg, betas, chis, scale, coef*s, L


def _probes(reg, c, betas, chis, L, scale, pre=PRE1):
    return flowing._probe_states(reg, np.concatenate([c, flowing._affinite_state([])]), pre,
                                 0., betas, chis, None, [], L, scale=scale)


def test_interior_probe_rows_and_face_slopes():
    assert flowing._interior(BCZ) == slice(1, -1)
    assert flowing._interior(('zero_flux', 'reflecting')) == slice(1, None)
    assert flowing._interior(('reflecting', 'zero_flux')) == slice(0, -1)
    assert flowing._interior(flowing._REFLECTING) == slice(0, None)
    st = np.zeros((401, 5))
    st[0, 1], st[0, 3], st[-1, 1], st[-1, 3] = 2., -3., -5., 7.   # J_g at the faces
    np.testing.assert_array_equal(flowing._face_slopes(st, BCZ, 2), [2., -3., 5., -7.])
    np.testing.assert_array_equal(flowing._face_slopes(st, ('reflecting', 'zero_flux'), 2),
                                  [5., -7.])
    assert flowing._face_slopes(st, flowing._REFLECTING, 2).size == 0


def test_face_probe_flux_is_not_judged_on_a_zero_flux_face():
    # The probe 1e-12 cm from a zero_flux face carries the pinned flux,
    # whose computed sign is roundoff: a fundamental whose phi(0) is a tiny
    # negative number is still the positive fundamental.
    reg, betas, chis, scale, c, L = _one_group_null()
    st = _probes(reg, c, betas, chis, L, scale)
    c3 = c.copy()
    c3[0] = -1e-6*abs(st[1, 0])
    assert _probes(reg, c3, betas, chis, L, scale)[0, 0] < 0
    assert flowing._fundamental_sign(reg, c3, PRE1, betas, chis, L, 1, scale=scale,
                                     bc=BCZ) == (1.0, True)
    # with reflecting faces every probe counts (here: orientation flips,
    # not positive)
    assert flowing._fundamental_sign(reg, c3, PRE1, betas, chis, L, 1,
                                     scale=scale)[1] is False


def test_negative_outward_slope_is_not_positive_even_with_positive_interior():
    # phi(0) = 0, J(0) = -eps < 0 and C(0) < 0: the flux dips below zero
    # over a sliver narrower than the probe spacing and is positive at every
    # interior probe; only the face slope sees the negative lobe.
    reg, betas, chis, scale, c, L = _one_group_null()
    c14 = np.array([0., -1e-9*abs(c[1]), -abs(c[1])], dtype=complex)
    st = _probes(reg, c14, betas, chis, L, scale)
    assert st[1:-1, 0].real.min() > 0 and st[0, 1].real < 0
    assert flowing._fundamental_sign(reg, c14, PRE1, betas, chis, L, 1, scale=scale,
                                     bc=BCZ) == (1.0, False)
    # the fundamental itself: outward slopes positive at both faces
    # (J(0) > 0, J(L) < 0), accepted
    st_f = _probes(reg, c, betas, chis, L, scale)
    assert st_f[-1, 1].real < 0 and st_f[0, 1].real > 0
    assert flowing._fundamental_sign(reg, c, PRE1, betas, chis, L, 1, scale=scale,
                                     bc=BCZ) == (1.0, True)


def test_two_group_zero_flux_fundamental_rises_from_both_faces(zf_truths):
    st, f, fund = zf_truths('2g', TAU)
    G = 2
    betas, chis = flowing._precursor_arrays(SHIP_PRE, G)
    reg = flowing._region_tables(None, 100., G, SHIP)
    scale = np.asarray(st['sigma_a'])/np.asarray(SHIP['sigma_a'])
    m, _ = flowing._steady_system(reg, SHIP_PRE, betas, chis, G, TAU, 1., scale, bc=BCZ)
    coef = flowing._steady_null_coefficients(m)
    s, pos = flowing._fundamental_sign(reg, coef, SHIP_PRE, betas, chis, 100., G,
                                       scale=scale, bc=BCZ)
    assert pos
    pr = _probes(reg, coef*s, betas, chis, 100., scale, pre=SHIP_PRE)
    assert np.all(pr[0, [1, 3]].real > 0) and np.all(pr[-1, [1, 3]].real < 0)
    # the reversed state (every slope inward) is oriented back and accepted
    assert flowing._fundamental_sign(reg, -coef*s, SHIP_PRE, betas, chis, 100., G,
                                     scale=scale, bc=BCZ) == (-1.0, True)


def _fake_nodes(face_flux: float, left_slope: float, right_slope: float, nn: int = 11):
    """A monkeypatch of flowing._ms_steady_nodes for _ms_negative_lobe:
    node states (phi, J, C) of a positive interior state with the given
    face fluxes and slopes; refine 2 interleaves extra nodes and differs by
    1e-12 (the layout roundoff); the residual is 1e-16 at the root and 1 at
    every bracket end (the singular point is bracketed by the first h)."""
    calls = []

    def fake(regions, precursors, betas, chis, G, loop_time_s, return_fraction, scale,
             rates=None, info=None, refine=1, bc=flowing._REFLECTING):
        calls.append((float(np.atleast_1d(scale)[0]), refine, bc))
        root = abs(float(np.atleast_1d(scale)[0])-1.) < 1e-14
        x = np.linspace(0., 1., (nn-1)*refine+1)
        y = np.zeros((x.size, 3), dtype=complex)
        y[:, 0] = np.sin(np.pi*x)+(1e-12 if refine == 2 else 0.)
        y[0, 0] = y[-1, 0] = face_flux
        y[0, 1], y[-1, 1] = left_slope, -right_slope
        y[:, 2] = 1.
        if info is not None:
            info['residual'] = 1e-16 if root else 1.
        return dict(amat=None, rates=None, segs=None, hs=None, y=y)
    return fake, calls


@pytest.mark.parametrize('face_flux, left, right, bc, expect', [
    (-1e-3, 1., 1., BCZ, False),           # pinned face flux not judged; slopes positive
    (-1e-3, 1., 1., flowing._REFLECTING, True),   # reflecting: a negative face node counts
    (0., -1e-3, 1., BCZ, True),            # a negative outward slope at the left face
    (0., 1., -1e-3, BCZ, True),            # ... at the right face
    (0., -1e-3, -1e-3, ('reflecting', 'reflecting'), False),  # slopes not judged there
    (-1e-3, 1., -1e-3, ('zero_flux', 'reflecting'), True),     # right face node judged
])
def test_ms_negative_lobe_judges_zero_flux_faces_by_their_slope(monkeypatch, face_flux,
                                                                left, right, bc, expect):
    fake, calls = _fake_nodes(face_flux, left, right)
    monkeypatch.setattr(flowing, '_ms_steady_nodes', fake)
    got = flowing._ms_negative_lobe(None, [], None, None, 1, None, 1., 1., bc=bc)
    assert got is expect
    assert {c[2] for c in calls} == {tuple(bc)}


# ==========================================================================
# nu_sigma_f criticality at fixed Sigma_a; gate G1 (B4, ANE 90 Table 1)
# ==========================================================================

B4_MED = dict(D=0.33, v=1.7549e5, sigma_a=0.01, nu_sigma_f=1007.74e-5, u=50.)


def test_g1_b4_critical_nu_sigma_f_in_the_published_band():
    nsf = flowing.critical_nu_sigma_f(B4_MED, LPRE, 300., 8., 1., **ZF)
    assert isinstance(nsf, float)
    assert 1007.735e-5 <= nsf < 1007.745e-5, nsf
    # the test author's own root: P1's 40-digit characteristic-cubic root
    assert abs(nsf/REFS['b4_critical_nu_sigma_f']-1) <= 1e-12        # measured 4e-15
    # the same root from a far start (the secant/brentq bracket)
    far = flowing.critical_nu_sigma_f(dict(B4_MED, nu_sigma_f=0.02), LPRE, 300., 8., 1., **ZF)
    assert abs(far/nsf-1) <= 1e-12
    # Sigma_a fixed: the result is critical at sigma_a = 0.01 itself
    sa = flowing.critical_sigma_a(dict(B4_MED, nu_sigma_f=nsf), LPRE, 300., 8., 1., **ZF)
    assert abs(sa/0.01-1) <= 1e-12


def test_g1_b4_band_edges_bracket_the_published_absorption():
    for q, below in ((1007.735e-5, True), (1007.745e-5, False)):
        med = dict(B4_MED, nu_sigma_f=q)
        sa = flowing.critical_sigma_a(med, LPRE, 300., 8., 1., **ZF)
        assert (sa < 0.01) is below and sa != 0.01, (q, sa)
        # the test author's decimal transfer-matrix root (zero_flux faces)
        truth = exact.slab_critical_scale([(0., 300., med)], LPRE, 8., 1., sa/0.01, bc=BCZ)
        assert abs(Decimal(sa/0.01)/truth-1) <= Decimal('1e-12')       # measured <= 2e-14
        assert (truth < 1) is below
    # P1's 40-digit Sigma_a at the printed nu_sigma_f lies between them
    s = REFS['b4_critical_sigma_a_at_printed_nu_sigma_f']
    got = flowing.critical_sigma_a(dict(B4_MED, nu_sigma_f=1007.74e-5), LPRE, 300., 8., 1.,
                                   **ZF)
    assert abs(got/s-1) <= 1e-12


def test_critical_nu_sigma_f_multigroup_scales_every_group():
    # shipped 2-G on a 100 cm zero_flux slab: (s, nu_sigma_f * s); the
    # scaled medium is critical at its own sigma_a (scale 1)
    s, nsf = flowing.critical_nu_sigma_f(SHIP, SHIP_PRE, 100., TAU, 1., **ZF)
    np.testing.assert_allclose(nsf, np.asarray(SHIP['nu_sigma_f'])*s, rtol=1e-15)
    med = dict(SHIP, nu_sigma_f=list(nsf))
    f = _scale(flowing.critical_sigma_a(med, SHIP_PRE, 100., TAU, 1., **ZF))
    assert abs(f-1) <= 1e-11
    truth = exact.slab_critical_scale([(0., 100., med)], SHIP_PRE, TAU, 1., 1., bc=BCZ)
    assert abs(truth-1) <= Decimal(_crit_gate([(0., 100., med)], SHIP_PRE, 1.))
    # leakage: more fission than with reflecting faces
    s_r, _ = flowing.critical_nu_sigma_f(SHIP, SHIP_PRE, 100., TAU, 1.)
    assert s > s_r*1.05


def test_critical_nu_sigma_f_scales_regions_and_keeps_sigma_a():
    L = 100.
    regions = [dict(x0=0., x1=60., medium=MED1),
               dict(x0=60., x1=L, medium=dict(MED1, nu_sigma_f=.5e-2))]
    q = flowing.critical_nu_sigma_f(MED1, PRE1, L, None, 1., regions=regions, **ZF)
    s = q/MED1['nu_sigma_f']
    regs = [(0., 60., dict(MED1, nu_sigma_f=MED1['nu_sigma_f']*s)),
            (60., L, dict(MED1, nu_sigma_f=.5e-2*s))]
    truth = exact.slab_critical_scale(regs, PRE1, None, 1., 1., bc=BCZ)
    assert abs(truth-1) <= Decimal('1e-12')


# ==========================================================================
# Green's functions: API, normalizations, jump conditions
# ==========================================================================

def test_green_forms_are_explicit():
    assert flowing.GREEN_FORMS == ('grad2', 'D')
    with pytest.raises(TypeError):
        flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 30., 1., group=0)
    with pytest.raises(TypeError):
        flowing.fv_green_function(mesh.slab_1d(60., 6), MED1, PRE1, 1., TAU, 1., 2, group=0)
    for bad in ('Dform', 'grad', None):
        with pytest.raises(ValueError, match='form'):
            flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 30., 1., form=bad,
                                   group=0)
        with pytest.raises(ValueError, match='form'):
            flowing.fv_green_function(mesh.slab_1d(60., 6), MED1, PRE1, 1., TAU, 1., 2,
                                      form=bad, group=0)


def test_source_kind_and_position_refusals():
    m = mesh.slab_1d(60., 6)
    for kw in ({}, dict(group=0, family=0), dict(group=1), dict(family=1),
               dict(group=True), dict(group=.5)):
        with pytest.raises(ValueError):
            flowing.point_source_response(MED1, PRE1, 60., TAU, 1., [1.], 30., **kw)
        with pytest.raises(ValueError):
            flowing.box_source(m, 2, 1, 1, **kw)
    for x0 in (0., 60., -1., 61., math.nan):
        with pytest.raises(ValueError, match='x0'):
            flowing.point_source_response(MED1, PRE1, 60., TAU, 1., [1.], x0, group=0)
    with pytest.raises(ValueError):
        flowing.point_source_response(MED1, PRE1, 60., TAU, 1., [61.], 30., group=0)
    for cell in (-1, 6, 2.5, True):
        with pytest.raises(ValueError):
            flowing.box_source(m, cell, 1, 1, group=0)


def test_cell_index_assigns_faces_to_the_right_cell():
    m = mesh.slab_1d(300., 4)                     # faces at 75, 150, 225
    assert [flowing.cell_index(m, x) for x in (0., 74.9, 75., 150., 224.99, 225., 299., 300.)] \
        == [0, 0, 1, 2, 2, 3, 3, 3]
    g = _graded_mesh()
    e = np.concatenate([[0.], np.cumsum(_GRADED)])
    for i in range(1, 6):
        assert flowing.cell_index(g, float(e[i])) == i
        assert flowing.cell_index(g, float(e[i])-1e-9) == i-1
    for x in (-1e-9, 300.0001, math.inf):
        with pytest.raises(ValueError):
            flowing.cell_index(m, x)


def test_box_source_is_a_unit_strength_density():
    g = _graded_mesh()
    sn, sc = flowing.box_source(g, 3, 2, 1, group=1, strength=2.-1j)
    assert sc is None and sn.shape == (2, 6)
    want = np.zeros((2, 6), dtype=complex)
    want[1, 3] = (2.-1j)/_GRADED[3]
    np.testing.assert_array_equal(sn, want)
    assert (sn[1]*_GRADED).sum() == pytest.approx(2.-1j, rel=1e-15)
    sn, sc = flowing.box_source(g, 0, 2, 3, family=2)
    assert sn is None and len(sc) == 3
    np.testing.assert_array_equal(sc[2], np.eye(6)[0]/_GRADED[0])
    assert not sc[0].any() and not sc[1].any()


@pytest.mark.parametrize('omega', [0., 3.])
def test_point_source_jump_conditions(omega):
    # neutron source in group j: [J_j] = -S (J = +D phi'), phi continuous;
    # precursor source in family i: [C_i] = +S/u, phi and J continuous.
    # Shipped 2-G (D = 1.45, 0.85; u = 20 cm/s), a loop, zero_flux faces.
    L, x0, h, S = 100., 37.3, 1e-9, .7+.2j
    xs = [x0-h, x0+h]
    for j in range(2):
        r = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., xs, x0, omega, group=j,
                                          strength=S, **ZF)
        J, phi = np.asarray(r['J']), np.asarray(r['phi'])
        for g in range(2):
            want = -S if g == j else 0.
            assert abs((J[g, 1]-J[g, 0])-want) <= 1e-9*abs(S), (j, g)
            assert abs(phi[g, 1]-phi[g, 0]) <= 1e-9*np.abs(phi).max()
        assert abs(r['C'][0, 1]-r['C'][0, 0]) <= 1e-9*np.abs(r['C']).max()
    r = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., xs, x0, omega, family=0,
                                      strength=S, **ZF)
    assert abs((r['C'][0, 1]-r['C'][0, 0])-S/SHIP['u']) <= 1e-9*abs(S/SHIP['u'])
    J, phi = np.asarray(r['J']), np.asarray(r['phi'])
    for g in range(2):
        assert abs(J[g, 1]-J[g, 0]) <= 1e-9*np.abs(J).max()
        assert abs(phi[g, 1]-phi[g, 0]) <= 1e-9*np.abs(phi).max()
    # zero_flux faces: phi(0) = phi(L) = 0
    r = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., [0., L], x0, omega, group=0,
                                      **ZF)
    assert np.abs(np.asarray(r['phi'])).max() <= 1e-12*np.abs(
        flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., [x0], x0, omega,
                                      group=0, **ZF)['phi']).max()


def test_point_source_strength_is_linear_and_j_is_d_phi_prime():
    L, x0 = 100., 61.
    xs = np.array([10., 40., 61., 80.])
    a = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., xs, x0, 2., group=1, **ZF)
    b = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., xs, x0, 2., group=1,
                                      strength=-2.5j, **ZF)
    np.testing.assert_allclose(np.asarray(b['phi']), -2.5j*np.asarray(a['phi']), rtol=1e-13)
    h = 1e-5
    for x in (10., 80.):
        p = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., [x-h, x+h], x0, 2.,
                                          group=1, **ZF)
        q = flowing.point_source_response(SHIP, SHIP_PRE, L, TAU, 1., [x], x0, 2., group=1,
                                          **ZF)
        dphi = (np.asarray(p['phi'])[:, 1]-np.asarray(p['phi'])[:, 0])/(2*h)
        np.testing.assert_allclose(np.asarray(q['J'])[:, 0], np.asarray(SHIP['D'])*dphi,
                                   rtol=1e-6)


@pytest.mark.parametrize('name', ['1g', '2g'])
def test_green_normalizations_both_solvers(name):
    # D form: G_D = -response; grad2: a neutron column j times D_j at x0,
    # a precursor column unchanged (D != 1 in every group)
    med, pre = SETS[name]
    G = np.atleast_1d(med['D']).size
    D = np.atleast_1d(np.asarray(med['D'], dtype=float))
    L, x0 = 100., 41.
    xs = np.linspace(0., L, 9)
    m = mesh.slab_1d(L, 50)
    c = flowing.cell_index(m, x0)
    for w in (0., 2.):
        for j in range(G):
            r = flowing.point_source_response(med, pre, L, TAU, 1., xs, x0, w, group=j, **ZF)
            gd = flowing.green_function(med, pre, L, TAU, 1., xs, x0, w, form='D', group=j, **ZF)
            g2 = flowing.green_function(med, pre, L, TAU, 1., xs, x0, w, form='grad2', group=j,
                                        **ZF)
            np.testing.assert_array_equal(np.asarray(gd['phi']), -np.asarray(r['phi']))
            np.testing.assert_allclose(np.asarray(g2['phi']), D[j]*np.asarray(gd['phi']),
                                       rtol=1e-15)
            np.testing.assert_allclose(np.asarray(g2['C']), D[j]*np.asarray(gd['C']), rtol=1e-15)
            fd = flowing.fv_green_function(m, med, pre, w, TAU, 1., c, form='D', group=j, **ZF)
            f2 = flowing.fv_green_function(m, med, pre, w, TAU, 1., c, form='grad2', group=j,
                                           **ZF)
            sn, sc = flowing.box_source(m, c, G, len(pre), group=j)
            phi, C = flowing.solve_coupled(m, med, pre, w, TAU, 1., source_n=sn, source_c=sc,
                                           **ZF)
            np.testing.assert_array_equal(np.asarray(fd['phi']), -np.asarray(phi))
            np.testing.assert_allclose(np.asarray(f2['phi']), D[j]*np.asarray(fd['phi']),
                                       rtol=1e-15)
            np.testing.assert_allclose(np.asarray(f2['C']), D[j]*np.asarray(fd['C']), rtol=1e-15)
        rp = flowing.point_source_response(med, pre, L, TAU, 1., xs, x0, w, family=0, **ZF)
        for form in ('D', 'grad2'):
            g = flowing.green_function(med, pre, L, TAU, 1., xs, x0, w, form=form, family=0, **ZF)
            np.testing.assert_array_equal(np.asarray(g['phi']), -np.asarray(rp['phi']))
            np.testing.assert_array_equal(np.asarray(g['C']), -np.asarray(rp['C']))
            fv = flowing.fv_green_function(m, med, pre, w, TAU, 1., c, form=form, family=0, **ZF)
            sn, sc = flowing.box_source(m, c, G, len(pre), family=0)
            phi, C = flowing.solve_coupled(m, med, pre, w, TAU, 1., source_n=sn, source_c=sc,
                                           **ZF)
            np.testing.assert_array_equal(np.asarray(fv['phi']), -np.asarray(phi))


def test_grad2_refused_on_a_region_interface():
    regions = [dict(x0=0., x1=40., medium=MED1), dict(x0=40., x1=60., medium=dict(MED1, D=2.))]
    with pytest.raises(ValueError, match='interface'):
        flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 40., 1., form='grad2', group=0,
                               regions=regions)
    g = flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 40., 1., form='D', group=0,
                               regions=regions)
    assert np.all(np.isfinite(g['phi']))
    # inside the second region grad2 uses that region's D = 2
    a = flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 50., 1., form='D', group=0,
                               regions=regions)['phi']
    b = flowing.green_function(MED1, PRE1, 60., TAU, 1., [10.], 50., 1., form='grad2', group=0,
                               regions=regions)['phi']
    np.testing.assert_allclose(b, 2.*np.asarray(a), rtol=1e-15)


# ==========================================================================
# gate G2: expm (zero_flux, large u, Richardson in 1/u) vs B2
# ==========================================================================

B2_H, B2_L = 300., 400.
B2_NSF = REFS['b2_critical_nu_sigma_f_large']          # P1's 40-digit (8.25) root
B2_V = 100/(LBETA*B2_NSF)
G2_OMEGAS = (1e-2, 1., 1e2, 1e3)
X31 = np.linspace(0., B2_H, 31)


def _g2_u(w: float) -> float:
    """u per omega: (|lambda + i omega| T/u)^2 <= 1e-7, rounded up to a decade."""
    return 10.**math.ceil(math.log10(abs(LLAM+1j*w)*(B2_H+B2_L)/math.sqrt(1e-7)))


def _b2_expm(u, x, x0, w, form='grad2', **kw):
    kw = kw or dict(group=0)
    med = dict(D=LD, v=B2_V, sigma_a=LSA, nu_sigma_f=B2_NSF, u=u)
    return np.asarray(flowing.green_function(med, LPRE, B2_H, B2_L/u, 1., x, x0, w, form=form,
                                             **kw, **ZF)['phi'])


@pytest.mark.parametrize('w', G2_OMEGAS)
@pytest.mark.parametrize('x0_lit', [0., -30.])
def test_g2_expm_large_u_richardson_matches_b2(w, x0_lit):
    x0 = x0_lit+B2_H/2
    u = _g2_u(w)
    assert [_g2_u(v) for v in G2_OMEGAS] == [1e6, 1e7, 1e9, 1e10]
    ref = cf.b2_green_grad2(X31, x0, w, H=B2_H, L=B2_L, D=LD, sigma_a=LSA, nu_sigma_f=B2_NSF,
                            beta=LBETA, lam=LLAM, v=B2_V)
    g1, g2 = _b2_expm(u, X31, x0, w), _b2_expm(2*u, X31, x0, w)
    R = 2*g2-g1
    den = np.abs(ref).max()
    err = np.abs(R-ref).max()/den
    assert err <= 1e-6, err                                     # gate; measured <= 1e-8
    # the extrapolation removes a resolved O(1/u) term: the raw solve is
    # further off than the extrapolated one wherever that term dominates
    raw = np.abs(g1-ref).max()/den
    assert raw <= 1e-4
    # D form = grad2 / D (one group)
    np.testing.assert_allclose(_b2_expm(u, X31, x0, w, form='D'), g1/LD, rtol=1e-15)


@pytest.mark.parametrize('w', G2_OMEGAS)
def test_expm_precursor_point_source_matches_the_u_infinity_closed_form(w):
    # a precursor-row source raises the circulating precursor density by
    # S/((lambda + s) T) whatever x0 is (closed_forms_p2); the same
    # Richardson rule as G2, the same 1e-6 (measured <= 1.3e-8)
    u = _g2_u(w)
    ref = cf.b2_precursor_source_response(X31, w, H=B2_H, L=B2_L, D=LD, sigma_a=LSA,
                                          nu_sigma_f=B2_NSF, beta=LBETA, lam=LLAM, v=B2_V)
    for x0 in (150., 75.):
        r = [np.asarray(flowing.point_source_response(
            dict(D=LD, v=B2_V, sigma_a=LSA, nu_sigma_f=B2_NSF, u=uu), LPRE, B2_H, B2_L/uu, 1.,
            X31, x0, w, family=0, **ZF)['phi']) for uu in (u, 2*u)]
        R = 2*r[1]-r[0]
        assert np.abs(R-ref).max()/np.abs(ref).max() <= 1e-6, (w, x0)
        for form in ('grad2', 'D'):        # a precursor column is the same in both forms
            g = _b2_expm(u, X31, x0, w, form=form, family=0)
            np.testing.assert_array_equal(g, -r[0])


# ==========================================================================
# gate G3: FV (zero_flux, u_min, open inlet) vs B1 at cell centres (K1)
# ==========================================================================

B1_NSF = LSA+LD*(math.pi/B2_H)**2
B1_V = 100/(LBETA*B1_NSF)
U_MIN = 1e-6


def _b1_fv(n, w, x0, u=U_MIN, form='grad2'):
    m = mesh.slab_1d(B2_H, n)
    c = flowing.cell_index(m, x0)
    med = dict(D=LD, v=B1_V, sigma_a=LSA, nu_sigma_f=B1_NSF, u=u)
    g = np.asarray(flowing.fv_green_function(m, med, LPRE, w, None, 1., c, form=form, group=0,
                                             **ZF)['phi'])
    return m, m.cell_centers[c], g


@pytest.mark.parametrize('w', G2_OMEGAS)
@pytest.mark.parametrize('x0_lit', [0., -30.])
def test_g3_fv_converges_to_b1_at_second_order(w, x0_lit):
    x0 = x0_lit+B2_H/2
    errs = []
    for n in (512, 1024, 2048):
        m, xc, g = _b1_fv(n, w, x0)
        if x0_lit == 0.:          # K1: x0 on a face (even n): the cell to its right
            assert xc == pytest.approx(x0+m.cell_widths[0]/2, rel=1e-15)
        ref = cf.b1_green_grad2(m.cell_centers, xc, w, H=B2_H, D=LD, sigma_a=LSA,
                                nu_sigma_f=B1_NSF, beta=LBETA, lam=LLAM, v=B1_V)
        errs.append(np.abs(g-ref).max()/np.abs(ref).max())
    orders = np.log2(np.array(errs[:-1])/np.array(errs[1:]))
    assert np.all(orders >= 1.8), (errs, orders)              # measured 1.990-2.000
    assert errs[-1] <= 1e-4, errs                             # measured <= 5.3e-6
    _, _, g10 = _b1_fv(2048, w, x0, u=U_MIN/10)
    du = np.abs(g10-g).max()/np.abs(ref).max()
    assert du <= 1e-6, du                                     # measured <= 6.5e-8
    np.testing.assert_allclose(_b1_fv(2048, w, x0, form='D')[2], g/LD, rtol=1e-15)


# ==========================================================================
# gates G6a / G6b: two groups, static fuel, SSM 2013:04 Table 9
# ==========================================================================

G6_OMEGAS = (.1, 2., 10., 100.)
G6_U = 1e-3            # K3: the smallest round u within _MS_MAX_SEGS on every system


@pytest.fixture(scope='module')
def g6a_records():
    out = {}
    for name, p in cf.T9.items():
        H = p['H']
        xs = np.linspace(0., H, 31)
        for w in G6_OMEGAS:
            ref = cf.b5_green_D(xs, H/2, w, p)                 # (31, i, j)
            got = {}
            for u in (G6_U, 2*G6_U):
                med, pre = cf.msr_medium_2g(p, u)
                got[u] = np.stack([np.asarray(flowing.green_function(
                    med, pre, H, None, 1., xs, H/2, w, form='D', group=j, **ZF)['phi']).T
                    for j in range(2)], axis=-1)
            out[(name, w)] = (ref, got[G6_U], got[2*G6_U], xs)
    return out


@pytest.mark.parametrize('name', list(cf.T9))
@pytest.mark.parametrize('w', G6_OMEGAS)
def test_g6a_expm_matches_ssm_with_richardson_toward_static_fuel(g6a_records, name, w):
    ref, g1, g2, _ = g6a_records[(name, w)]
    R = 2*g1-g2                                                # K2: toward u -> 0
    for i in range(2):
        for j in range(2):
            den = np.abs(ref[:, i, j]).max()
            err = np.abs(R[:, i, j]-ref[:, i, j]).max()/den
            assert err <= 1e-6, (name, w, i, j, err)          # gate; measured <= 4.2e-8


def test_g6a_richardson_direction_and_grad2_columns(g6a_records):
    # K2: the extrapolation toward the reference's limit (u -> 0) improves
    # on the raw u = 1e-3 solve, the opposite direction does not
    ref, g1, g2, xs = g6a_records[('CANDU', .1)]
    den = np.abs(ref).max(axis=0)
    raw = (np.abs(g1-ref).max(axis=0)/den).max()
    good = (np.abs(2*g1-g2-ref).max(axis=0)/den).max()
    wrong = (np.abs(2*g2-g1-ref).max(axis=0)/den).max()
    assert good < raw/100 and wrong > raw
    # grad2 columns are the D-form columns times D_j (D1 = 1.4068, D2 = 0.8696)
    p = cf.T9['PWR']
    med, pre = cf.msr_medium_2g(p, G6_U)
    for j, Dj in enumerate((p['D1'], p['D2'])):
        a = flowing.green_function(med, pre, p['H'], None, 1., xs[:5], p['H']/2, 2., form='D',
                                   group=j, **ZF)['phi']
        b = flowing.green_function(med, pre, p['H'], None, 1., xs[:5], p['H']/2, 2.,
                                   form='grad2', group=j, **ZF)['phi']
        np.testing.assert_allclose(b, Dj*np.asarray(a), rtol=1e-15)


@pytest.mark.parametrize('name', list(cf.T9))
@pytest.mark.parametrize('w', G6_OMEGAS)
def test_g6b_fv_converges_to_ssm_at_second_order(name, w):
    p = cf.T9[name]
    H = p['H']
    errs = []
    for n in (512, 1024, 2048):
        m = mesh.slab_1d(H, n)
        c = flowing.cell_index(m, H/2)
        xc = m.cell_centers[c]
        med, pre = cf.msr_medium_2g(p, U_MIN)
        ref = cf.b5_green_D(m.cell_centers, xc, w, p)
        e = np.zeros((2, 2))
        for j in range(2):
            g = np.asarray(flowing.fv_green_function(m, med, pre, w, None, 1., c, form='D',
                                                     group=j, **ZF)['phi'])
            for i in range(2):
                e[i, j] = np.abs(g[i]-ref[:, i, j]).max()/np.abs(ref[:, i, j]).max()
        errs.append(e)
    errs = np.array(errs)
    orders = np.log2(errs[:-1]/errs[1:])
    assert np.all(orders >= 1.8), (name, w, orders)            # measured 1.940-1.999
    # reported, not gated: e2048 (MOX G22 1.9e-3 the largest); a sanity
    # bound only, far above the measured values
    assert errs[-1].max() <= 1e-2


# ==========================================================================
# precursor-row point sources on the FV side
# ==========================================================================

@pytest.mark.parametrize('w', [0., 1.])
def test_fv_precursor_box_source_converges_to_the_expm_point_source(w):
    # u = 20 cm/s, 8 s loop, zero_flux, x0 = 37 cm: first order (upwind
    # carries the precursor jump S/u at x0); meshes resolve the advected
    # wave at 1 rad/s (n >= 5 (omega L/u)^2 = 125)
    L = 100.
    med = dict(D=1.0, v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=U)
    errs = []
    for n in (256, 512, 1024):
        m = mesh.slab_1d(L, n)
        c = flowing.cell_index(m, 37.)
        fv = np.asarray(flowing.fv_green_function(m, med, PRE1, w, TAU, 1., c, form='D',
                                                  family=0, **ZF)['phi'])
        ex = np.asarray(flowing.green_function(med, PRE1, L, TAU, 1., m.cell_centers,
                                               m.cell_centers[c], w, form='D', family=0,
                                               **ZF)['phi'])
        errs.append(np.abs(fv-ex).max()/np.abs(ex).max())
    orders = np.log2(np.array(errs[:-1])/np.array(errs[1:]))
    assert np.all(orders >= .9), (errs, orders)               # measured 0.975-1.001
    assert errs[-1] <= 2e-2


# ==========================================================================
# gate G5 / the two-group triangle on zero_flux slabs (2-G shipped, 3-G)
# ==========================================================================

def _scaled(med, f):
    return dict(med, sigma_a=[f*x for x in med['sigma_a']])


TRI = {'shipped': (_scaled(SHIP, 1.1), SHIP_PRE), '3g': (_scaled(MED3, 1.15), PRE3)}
TRI_OMEGAS = (0., .1, 1., 10., 100., 1e3)


def _q(G):
    return [1., .5, .25][:G]


def _tri_expm(name, L, m, w):
    med, pre = TRI[name]
    return _groups(flowing.steady_source_cell_averages(med, pre, L, TAU, 1., m,
                                                       source_n=_q(len(med['D'])), omega=w,
                                                       **ZF)[0])


def _tri_shoot(name, L, m, w):
    med, pre = TRI[name]
    return _groups(shooting.harmonic_source_cell_averages(med, pre, L, m, w, TAU, 1.,
                                                          _q(len(med['D'])), **ZF))


@pytest.mark.parametrize('name', list(TRI))
@pytest.mark.parametrize('w', TRI_OMEGAS)
def test_g5_shooting_matches_expm_on_zero_flux_slabs(name, w):
    # 1e-12 on the short slab (30 cm; 20 cm at 1e3 rad/s, as
    # tests/test_chi_prompt.py); measured <= 2.0e-13
    L = 20. if w >= 1e3 else 30.
    m = mesh.slab_1d(L, 20)
    e, s = _tri_expm(name, L, m, w), _tri_shoot(name, L, m, w)
    assert _rel(s, e) <= 1e-12, (name, w, _rel(s, e))
    # the faces are zero_flux in both: not the reflecting answer
    med, pre = TRI[name]
    r = _groups(flowing.steady_source_cell_averages(med, pre, L, TAU, 1., m,
                                                    source_n=_q(len(med['D'])), omega=w)[0])
    assert _rel(e, r) > .5
    # 100 cm: the conditioning bound (measured 7.6e-11 .. 8.0e-9)
    m = mesh.slab_1d(100., 20)
    gate = exact.conditioning_bound([(0., 100., med)], pre, (0., w))
    assert _rel(_tri_shoot(name, 100., m, w), _tri_expm(name, 100., m, w)) <= gate


@pytest.mark.parametrize('left, right', [('zero_flux', 'reflecting'), ('reflecting', 'zero_flux')])
def test_shooting_matches_expm_with_one_zero_flux_face(left, right):
    med, pre = TRI['shipped']
    m = mesh.slab_1d(30., 15)
    for w in (0., 5.):
        e = _groups(flowing.steady_source_cell_averages(med, pre, 30., TAU, 1., m,
                                                        source_n=[1., .5], omega=w, left=left,
                                                        right=right)[0])
        s = _groups(shooting.harmonic_source_cell_averages(med, pre, 30., m, w, TAU, 1.,
                                                           [1., .5], left=left, right=right))
        assert _rel(s, e) <= 1e-12


_FLOOR_FACTOR = 10.
G5_MESHES = (640, 1280, 2560)


def _coarse(phi, n, nc=40):
    return phi.reshape(phi.shape[0], nc, n//nc).mean(axis=2)


def _diff(a, b, ref):
    return float(max(np.abs(a[g]-b[g]).max()/np.abs(ref[g]).max() for g in range(ref.shape[0])))


def _fv_system(name, n, w, perturb):
    from scipy.sparse import csc_matrix
    med, pre = TRI[name]
    G = len(med['D'])
    m = mesh.slab_1d(100., n)
    cells = {k: np.repeat(np.asarray(med[k], float)[:, None], n, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    if perturb:
        rng = np.random.default_rng(20261006)
        for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            cells[k] = cells[k]*(1.+2.**-52*rng.choice([-1., 1.], cells[k].shape))
    A = csc_matrix(flowing.coupled_block_arrays(
        m, cells['D'], cells['v'], cells['sigma_a'], cells['nu_sigma_f'], U, pre, w, TAU, 1.,
        med['scatter'], chi_prompt=cells['chi_prompt'], **ZF))
    b = np.zeros(A.shape[0], dtype=complex)
    for g, qg in enumerate(_q(G)):
        b[g*n:(g+1)*n] = qg
    return A, b


def _g5_order_record(name, w):
    """FV on 640/1280/2560 cells against expm and shooting (40 coarse cells),
    with the roundoff floor of tests/test_chi_prompt.py: three solves that
    differ from the FV solution only in roundoff (SuperLU orderings
    MMD_AT_PLUS_A and MMD_ATA, and one-ulp perturbed coefficients), and the
    references' own disagreement."""
    from scipy.sparse.linalg import splu, spsolve
    med, pre = TRI[name]
    G = len(med['D'])
    mc = mesh.slab_1d(100., 40)
    refs = (_tri_expm(name, 100., mc, w), _tri_shoot(name, 100., mc, w))
    ref_floor = _rel(refs[1], refs[0])
    errs, floors = [], []
    for n in G5_MESHES:
        phi, _ = flowing.solve_coupled(mesh.slab_1d(100., n), med, pre, w, TAU, 1.,
                                       source_n=_q(G), **ZF)
        av = _coarse(_groups(phi), n)
        errs.append([_rel(av, r) for r in refs])
        A, b = _fv_system(name, n, w, False)
        xs = [splu(A, permc_spec=pc).solve(b) for pc in ('MMD_AT_PLUS_A', 'MMD_ATA')]
        xs.append(spsolve(*_fv_system(name, n, w, True)))
        alt = [_diff(_coarse(np.array([x[g*n:(g+1)*n] for g in range(G)]), n), av, refs[0])
               for x in xs]
        floors.append(max(alt+[ref_floor]))
    errs, floors = np.array(errs), np.array(floors)
    orders = np.log2(errs[:-1]/errs[1:])
    gated = [bool(errs[k+1].min() >= _FLOOR_FACTOR*floors[k+1]) for k in range(2)]
    return dict(errs=errs, floors=floors, orders=orders, gated=gated)


@pytest.mark.parametrize('name', list(TRI))
@pytest.mark.parametrize('w', [0., .1, 1., 10.])
def test_g5_fv_converges_on_zero_flux_slabs(name, w):
    rec = _g5_order_record(name, w)
    assert any(rec['gated']), rec                  # never vacuous (measured: every pair gated)
    for k, gated in enumerate(rec['gated']):
        if gated:
            assert np.all(rec['orders'][k] >= .9), rec       # measured >= 0.958


# ==========================================================================
# literature.b2_static_state and literature.box_cell_average
# ==========================================================================

def test_b2_static_state_is_the_unit_integral_cosine_and_solves_8_20():
    H, L = B2_H, B2_L
    a = H/2
    x = np.linspace(-a, a, 2001)
    phi, C0 = lit.b2_static_state(x, H=H, L=L, D=LD, sigma_a=LSA, nu_sigma_f=B2_NSF,
                                  beta=LBETA, lam=LLAM)
    B = math.sqrt(((1-LBETA)*B2_NSF-LSA)/LD)
    shape = np.cos(B*x)-math.cos(B*a)
    want = shape/(2*math.sin(B*a)/B-2*a*math.cos(B*a))
    np.testing.assert_allclose(phi, want, rtol=1e-12, atol=1e-15)
    assert C0 == pytest.approx(LBETA*B2_NSF/(LLAM*(L+H)), rel=1e-15)
    # (8.20) at the critical nu_sigma_f: D phi'' + ((1 - beta) nsf - Sigma_a)
    # phi + lambda C0 = 0 with phi'' = -B^2 A cos(Bx) (exact derivative)
    A = 1/(2*math.sin(B*a)/B-2*a*math.cos(B*a))
    res = LD*(-B*B*A*np.cos(B*x))+((1-LBETA)*B2_NSF-LSA)*phi+LLAM*C0
    assert np.abs(res).max() <= 1e-9*LLAM*C0
    assert abs(phi[0]) <= 1e-15 and abs(phi[-1]) <= 1e-15
    # the expm zero_flux static state at large u approaches it (C0 uniform)
    u = 1e7
    med = dict(D=LD, v=B2_V, sigma_a=LSA, nu_sigma_f=B2_NSF, u=u)
    m = mesh.slab_1d(H, 30)
    q = flowing.critical_nu_sigma_f(med, LPRE, H, L/u, 1., **ZF)
    assert abs(q/B2_NSF-1) <= 1e-6
    st = flowing.static_reference_cell_averages(dict(med, nu_sigma_f=q), LPRE, H, L/u, 1., m,
                                                **ZF)
    e = np.linspace(-a, a, 31)
    av = ((np.sin(B*e[1:])-np.sin(B*e[:-1]))/B-math.cos(B*a)*10.)*A/10.
    p0 = np.real(np.asarray(st['phi0']))
    np.testing.assert_allclose(p0/(p0.sum()*10.), av, rtol=1e-5)
    c0 = np.real(np.asarray(st['C0'][0]))/(p0.sum()*10.)
    np.testing.assert_allclose(c0, C0, rtol=1e-5)


def _bilinear(x, x0, H=9.):
    return np.minimum(x, x0)*(H-np.maximum(x, x0))/H


def test_box_cell_average_is_exact_for_a_kinked_polynomial_kernel():
    # k(x, x0) = x< (H - x>)/H (the -G'' = delta kernel): each smooth piece
    # is a polynomial, so Gauss-Legendre on the split pieces is exact; the
    # reference integrates the same double integral in closed form.
    from scipy.integrate import quad

    def inner(x0, a, b):            # the x integral split at the kink x = x0
        mid = min(max(x0, a), b)
        return (quad(lambda x: _bilinear(x, x0), a, mid, epsabs=1e-15, epsrel=1e-13)[0]
                + quad(lambda x: _bilinear(x, x0), mid, b, epsabs=1e-15, epsrel=1e-13)[0])
    edges = np.array([0., .7, 2., 3.1, 5.5, 9.])
    for box in ((2., 3.1), (1.2, 4.0), (.3, .5)):
        got = lit.box_cell_average(_bilinear, edges, box)
        for i in range(edges.size-1):
            a, b = edges[i], edges[i+1]
            cuts = sorted({box[0], box[1]} | {e for e in (a, b) if box[0] < e < box[1]})
            val = sum(quad(lambda x0: inner(x0, a, b), lo, hi, epsabs=1e-15, epsrel=1e-13)[0]
                      for lo, hi in zip(cuts[:-1], cuts[1:]))
            want = val/((box[1]-box[0])*(b-a))
            assert got[i] == pytest.approx(want, rel=1e-11, abs=1e-14), (box, i)
    # trailing dimensions (a 2 x 2 kernel) and refusals
    k2 = lambda x, x0: np.stack([np.stack([_bilinear(x, x0), 2*_bilinear(x, x0)], -1),  # noqa: E731
                                 np.stack([0*x, -_bilinear(x, x0)], -1)], -2)
    got2 = lit.box_cell_average(k2, edges, (2., 3.1))
    assert got2.shape == (5, 2, 2)
    base = lit.box_cell_average(_bilinear, edges, (2., 3.1))
    np.testing.assert_allclose(got2[:, 0, 1], 2*base, rtol=1e-14)
    np.testing.assert_allclose(got2[:, 1, 1], -base, rtol=1e-14)
    for bad_edges, box in (([0., 1., 1., 2.], (0., 1.)), ([[0., 1.]], (0., 1.)),
                           ([0., 1., 2.], (1., 1.)), ([0., 1., 2.], (1.5, 1.)),
                           ([0., math.nan, 2.], (0., 1.))):
        with pytest.raises(ValueError):
            lit.box_cell_average(_bilinear, bad_edges, box)


# ==========================================================================
# configuration and the case workflow
# ==========================================================================

def _case_files(tmp_path, bc, material='msr_1g_flowing', flowing_section=True,
                n_cells=256, n_points=3):
    geo = tmp_path/'geo.yaml'
    geo.write_text(yaml.safe_dump(dict(name='slab_zf', type='slab_1d',
                                       units={'length_cm': 'cm'}, length_cm=100.0,
                                       n_cells=n_cells, bc=bc)))
    case = dict(name=f'zf_{material}', material=str(ROOT/'configs'/'materials'/f'{material}.yaml'),
                geometry=str(geo), detector=str(ROOT/'configs'/'detectors'/'uniform.yaml'),
                noise_case=dict(frequency=dict(unit='rad/s', min=1.0e-1, max=1.0e+3,
                                               n_points=n_points, spacing='log'),
                                perturbation=dict(type='sigma_a_modulation',
                                                  units={'delta_sigma_a': '1/cm'},
                                                  delta_sigma_a=1.0e-10)),
                outputs=dict(format='npz', dir=str(tmp_path/'out')))
    if flowing_section:
        case['flowing'] = dict(loop_time_s=8.0, return_fraction=1.0)
        case['verification'] = dict(rtol=2.0e-2, max_backward_error=1.0e-10)
    else:
        case['verification'] = dict(rtol=1.0e-8, max_backward_error=1.0e-12)
    path = tmp_path/'case.yaml'
    path.write_text(yaml.safe_dump(case, sort_keys=False))
    return path


def test_schema_accepts_zero_flux_and_refuses_finite_volume_faces(tmp_path):
    c = config.load_case(_case_files(tmp_path, 'zero_flux'))
    assert c['geometry']['config']['bc'] == 'zero_flux'
    assert c['resolved_config']['geometry']['bc'] == 'zero_flux'
    for bad in ('vacuum', 'robin', 'zero-flux', 'dirichlet'):
        d = tmp_path/bad
        d.mkdir()
        with pytest.raises(ConfigError):
            config.load_case(_case_files(d, bad))


def test_stagnant_case_with_zero_flux_is_a_config_error(tmp_path, capsys):
    path = _case_files(tmp_path, 'zero_flux', material='msr_1g_baseline',
                       flowing_section=False)
    with pytest.raises(ConfigError, match='stagnant'):
        config.load_case(path)
    assert run_case.main([str(path), '--output-dir', str(tmp_path/'o')]) == 2
    assert 'case failed' in capsys.readouterr().err
    assert not (tmp_path/'o'/'manifest.json').exists()
    # the same stagnant case with reflecting faces loads
    d = tmp_path/'refl'
    d.mkdir()
    config.load_case(_case_files(d, 'reflecting', material='msr_1g_baseline',
                                 flowing_section=False))


def test_shipped_cases_and_geometries_stay_reflecting():
    for p in sorted((ROOT/'configs'/'geometries').glob('*.yaml')):
        assert config.load_yaml(p)['bc'] == 'reflecting', p
    for p in sorted((ROOT/'configs'/'cases').glob('*.yaml')):
        assert config.load_case(p)['geometry']['config']['bc'] == 'reflecting', p


@pytest.mark.parametrize('material', ['msr_1g_flowing', 'msr_2g_flowing'])
def test_run_case_passes_zero_flux_to_fv_and_expm(tmp_path, material):
    path = _case_files(tmp_path, 'zero_flux', material=material)
    r = run_case.run(path)
    case = config.load_case(path)
    med, pre = case['material']['config']['medium'], case['material']['config']['precursors']
    m = mesh.slab_1d(100., 256)
    st = flowing.static_reference_cell_averages(med, pre, 100., 8., 1., m, **ZF)
    np.testing.assert_array_equal(np.atleast_1d(r['critical_sigma_a']),
                                  np.atleast_1d(st['sigma_a']))
    # not the reflecting slab's critical sigma_a
    assert not np.allclose(np.atleast_1d(r['critical_sigma_a']),
                           np.atleast_1d(flowing.static_reference_cell_averages(
                               med, pre, 100., 8., 1., m)['sigma_a']))
    G = np.atleast_1d(med['D']).size
    medc = dict(med, sigma_a=st['sigma_a'])
    phi0 = np.real(_groups(st['phi0']))
    w = r['omega'][1]
    src = -1.0*phi0[0] if G == 1 else np.vstack([-1.0*phi0[0], np.zeros_like(phi0[0])])
    phi, _ = flowing.solve_coupled(m, medc, pre, w, 8., 1., source_n=src, **ZF)
    fv = _groups(phi if G > 1 else [phi])
    np.testing.assert_allclose(np.atleast_2d(r['transfer_phi'][1]), fv, rtol=1e-10,
                               atol=1e-12*np.abs(fv).max())
    ref = _groups(flowing.harmonic_reference_cell_averages(
        med, pre, m, w, 8., 1., 1.0, sigma_a=st['sigma_a'], root_bracket=st['root_bracket'],
        **ZF))
    np.testing.assert_allclose(r['g_exact_by_group'][1], ref.mean(axis=1), rtol=1e-12)
    assert run_case.gate_passed(r)                  # measured max_rel_err 1.2e-2, 1.3e-2
    assert r['max_rel_err'] <= 2e-2


# ==========================================================================
# reflecting results bitwise unchanged against the TASK-20261004-01 base
# ==========================================================================

BASE = '35c3eaa'   # the TASK-20261004-01 merge (252fe9e before the 2026-10-06 history rewrite)


def _git(*args):
    """Read-only git in ROOT, GIT_* stripped from the environment (as
    tests/test_measure_2g_record.py); skips when git cannot run."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        return subprocess.run(['git', '-C', str(ROOT), *args], env=env, capture_output=True)
    except OSError as e:
        pytest.skip(f'git unavailable: {e}')


def _require_base_checkout() -> None:
    """Skip unless ROOT is itself the top level of a git work tree (not an
    export nested inside another repository's work tree, where git would
    resolve the enclosing repository: REV-258da33-01) whose HEAD contains
    BASE and whose BASE tree holds src/msrnoise (a shallow clone or a
    tarball skips)."""
    top = _git('rev-parse', '--show-toplevel')
    if top.returncode or not top.stdout.strip():
        pytest.skip('not a git work tree')
    if Path(top.stdout.decode().strip()).resolve() != ROOT.resolve():
        pytest.skip(f'{ROOT} is not the top level of its git work tree (a nested export)')
    if _git('merge-base', '--is-ancestor', BASE, 'HEAD').returncode != 0:
        pytest.skip(f'{BASE} is not an ancestor of HEAD in this checkout (shallow clone?)')
    if _git('cat-file', '-e', f'{BASE}:src/msrnoise/flowing.py').returncode != 0:
        pytest.skip(f'{BASE} holds no src/msrnoise in this repository')


@pytest.mark.skipif(shutil.which('git') is None, reason='git unavailable')
def test_reflecting_results_bitwise_equal_to_base(tmp_path):
    # The base tree (git archive, read-only) and the tree under test run
    # the same reflecting-face workload in two interpreters; every array
    # must be equal bit for bit (same machine, kernel and thread count).
    _require_base_checkout()
    arc = _git('archive', BASE, 'src')
    assert arc.returncode == 0, arc.stderr
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arc.stdout, check=True)
    script = ROOT/'tests'/'fixtures'/'p2_reflecting_workload.py'
    import msrnoise
    here = Path(msrnoise.__file__).resolve().parents[1]
    outs = {}
    for key, src, extra in (('base', base/'src', []), ('new', here, []),
                            ('new_old_rule', here, ['--old-face-rule'])):
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        env['PYTHONPATH'] = str(src)
        out = tmp_path/f'{key}.npz'
        p = subprocess.run([sys.executable, str(script), str(out)]+extra, env=env, cwd=tmp_path,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        outs[key] = np.load(out)
    a = outs['base']

    def differing(b):
        assert set(a.files) == set(b.files) and len(a.files) >= 80
        return [k for k in a.files if not (a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                           and a[k].tobytes() == b[k].tobytes())]

    # TASK-20261201-01 R4b2-1: the workload's graded leakage operators (widths 1, 2, 3, 2,
    # 1 and D differing at every face) take the series face conductance at the head; under
    # the old face rule (patched in) every array is the base's bit for bit, as before
    # (original check: differing(new) == [] on every key)
    assert not differing(outs['new_old_rule']), differing(outs['new_old_rule'])
    assert differing(outs['new']) == R4B21_FIRING_KEYS, differing(outs['new'])


# the workload's keys whose operators have a face where both the widths and D differ
R4B21_FIRING_KEYS = ['leakage_refl', 'leakage_vac', 'leakage_robin', 'leakage_mixed']
