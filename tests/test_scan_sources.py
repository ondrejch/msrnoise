"""Regression tests for TASK-20261002-01 P2: the 1-group criticality scan
selects the positive fundamental (REV-d8e23da-02, REV-b96676b-01), one
neutron-source layout rule for every solver (REV-d8e23da-03,
REV-05b9d3d-03), an exact det zero on a multi-group grid point is a root
(REV-05b9d3d-04), the refusal messages, and the scan's 10 cm probe stage
(REV-0be25a1-01).

Each test pins behavior derived from the card and the physics, against
references written here without msrnoise numerics:

* The fundamental of a 1-group slab is the LARGEST critical sigma_a and the
  only steady mode with a positive flux. Two independent references:
  - a finite-volume eigenproblem written here (_fv_scale): cell-centred
    diffusion with harmonic-mean face D and reflecting faces; precursors
    carried along the flow with the exact exponential solution of
    u*C' = beta*nu_sigma_f*phi - lambda*C for the cell's flux (inlet
    C(0) = H*C(L), H = r*exp(-lambda*tau), H = 0 for an open inlet), whose
    cell average gives the delayed source. The critical scale f solves
    K phi = f*diag(sigma_a) phi; K + c*I is nonnegative and irreducible, so
    its largest real eigenvalue has a positive eigenvector (Perron). Second
    order in dx: two meshes and Richardson extrapolation give the
    continuum value (measured 2e-12 from a finer pair);
  - a closed form for two equal-D regions without precursors between
    reflecting faces (_two_region_root): phi = cos(B1 x) and
    cos(B2 (L - x)) (cosh for B^2 < 0), continuity of phi and D phi' at the
    interface, B_r^2 = (nu_sigma_f,r - sigma_a)/D. The fundamental has
    B*len < pi/2 in the more reactive region.
  The scan used to return a higher mode when a 0.3 % grid cell held the
  fundamental and mode 1 (D = 0.3 cm, L = 500 cm, shipped beta, open inlet:
  -6.8e-3; beta = 4e-5 at L = 600/1000 cm: -1.1e-2/-4.0e-3) and when a
  region more reactive than the root medium put the fundamental above the
  root's nu_sigma_f (factor 1.0001: +5.03e-5, returned -6.12e-3; factor
  1.2: +0.195, returned -3.9e-3, 17 % below the fundamental). A
  non-fissile root medium has the fuel-as-root scale (it used to raise).
  A root whose null state is numerically undetermined is refused, as in
  the multi-group scan.
* A flux tail far below the maximum (a weakly fissile half 500 cm long)
  is computed to the state's absolute accuracy only: the scan returns the
  fundamental (closed form), and the references refuse it as not positive
  with a message for the scan's own root, distinct from the one for a
  supplied sigma_a; neither sends the user back to the scan root.
* Source layouts (flowing.solve_coupled, solve_coupled_arrays,
  steady_source_cell_averages, shooting.harmonic_source_cell_averages):
  a scalar or one-element array; one value per group (1-D, length
  G != n); one per cell (1-D, length n, 1 group only); a (G, n) array.
  Each equals its explicit (G, n) form. Everything else raises ValueError
  naming the fix (pass (G, n)): G == n ambiguous, a 1-D length-n source
  with G >= 2 (expm and shooting used to apply it to every group), a
  transposed (n, G) array named as transposed (with G >= 2 the FV solve
  used to read it by size, as (G, n): a large flux error), a 1-group
  (n, 1) column included (one rule for every solver: at 445a54c the FV
  solves gave it the (1, n) result bit for bit, and expm and shooting
  raised), a flat length n*G array (FV used to read it as (G, n)), 3-D, a
  (G, 1) column and wrong lengths.
* A flat 2-G fundamental without precursors whose scale is a grid point
  of the multi-group scan has det exactly 0 there (the fast row is exactly
  singular: sigma_a*f + out-scatter - nu_sigma_f = 0 in floating point and
  nothing feeds the fast group); the scan used to miss it.
* The scan (1-group and multi-group) checks a root's probe states against
  the multiple-shooting solve at x = 0, L/4, L/2, 3L/4, L, then at points
  at most 10 cm apart: a state wrong only between the five points is
  refused.
* Roots do not depend on the OpenBLAS thread count (1 vs 8, subprocesses).

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la
from scipy.optimize import brentq

from msrnoise import flowing, mesh, shooting

NU = .01
U = 20.
PRE1 = [{'beta': .0064, 'lambda': .0784}]           # shipped 1-G family
TINY = [{'beta': 4e-5, 'lambda': .0784}]
SIX = [dict(beta=b, **{'lambda': lam}) for b, lam in zip(
    [.000215, .001424, .001274, .002568, .000748, .000273],
    [.0124, .0305, .111, .301, 1.14, 3.01])]
SHIP = dict(D=1., v=2.2e5, sigma_a=1e-2, nu_sigma_f=1e-2, u=U)

# Messages (fragments) of the two not-positive refusals and of the
# undetermined scan refusal.
_SCAN_NOT_POSITIVE = r'critical_sigma_a scan root is not positive'
_SUPPLIED_NOT_POSITIVE = r'supplied sigma_a is not a positive fundamental mode'
_OLD_ADVICE = 'use the critical_sigma_a'


def _med(D: float = 1., sigma_a: float = .01, nu: float = NU) -> dict:
    return dict(D=D, v=2.2e5, sigma_a=sigma_a, nu_sigma_f=nu, u=U)


def _rel(x, ref) -> float:
    x, ref = np.asarray(x), np.asarray(ref)
    return float(np.abs(x-ref).max()/np.abs(ref).max())


# --------------------------------------------------------------------------
# Independent references
# --------------------------------------------------------------------------

def _fv_matrix(D, sa, nu, pre, tau, r, length):
    """(K, sigma_a) of the FV eigenproblem K phi = f*diag(sigma_a) phi on n
    equal cells (D, sa, nu per cell; see the module docstring)."""
    D, sa, nu = (np.asarray(a, dtype=float) for a in (D, sa, nu))
    n = D.size
    dx = length/n
    K = np.zeros((n, n))
    for k in range(n-1):
        c = 2.*D[k]*D[k+1]/(D[k]+D[k+1])/dx**2
        K[k, k] -= c
        K[k+1, k+1] -= c
        K[k, k+1] += c
        K[k+1, k] += c
    K += np.diag((1.-sum(p['beta'] for p in pre))*nu)
    for p in pre:
        lam = p['lambda']
        a = np.exp(-lam*dx/U)
        H = 0. if tau is None else r*np.exp(-lam*tau)
        eq = np.diag(p['beta']*nu/lam)       # local equilibrium C = beta*nu*phi/lambda
        # Edge values C_k (k = 0..n) as rows of phi: C_k = a*C_{k-1} +
        # (1 - a)*eq_k, C_0 = H*C_n.
        w = a**(n-1-np.arange(n))*(1.-a)
        out = (w @ eq)/(1.-H*a**n)
        edge = np.zeros((n+1, n))
        edge[0] = H*out
        for k in range(n):
            edge[k+1] = a*edge[k]+(1.-a)*eq[k]
        avg = eq+(edge[:n]-eq)*(1.-a)/(lam*dx/U)
        K += lam*avg
    return K, sa


def _fv_fundamental(cells, pre, tau, r, length, n):
    """Largest real critical scale f and its (oriented) eigenvector."""
    x = (np.arange(n)+.5)*length/n
    K, sa = _fv_matrix(*cells(x), pre, tau, r, length)
    w, v = la.eig(K, np.diag(sa))
    w = np.where(np.isfinite(w), w, -np.inf)
    i = int(np.argmax(w.real))
    assert abs(w[i].imag) <= 1e-12*abs(w[i].real)
    phi = np.real(v[:, i])
    return float(w[i].real), phi*np.sign(phi[np.argmax(np.abs(phi))])


def _fv_scale(cells, pre, tau, r, length, n: int = 100) -> tuple[float, float]:
    """Richardson-extrapolated FV fundamental scale from n and 2n cells,
    and the mesh difference f(2n) - f(n). The eigenvectors are positive."""
    f1, p1 = _fv_fundamental(cells, pre, tau, r, length, n)
    f2, p2 = _fv_fundamental(cells, pre, tau, r, length, 2*n)
    assert p1.min() > 0 and p2.min() > 0
    return f2+(f2-f1)/3., f2-f1


def _uniform(D: float, sa: float = .01, nu: float = NU):
    return lambda x: (np.full(x.size, D), np.full(x.size, sa), np.full(x.size, nu))


def _log_deriv(b2: float, x: float) -> float:
    """phi'/phi at distance x from a reflecting face, toward the face
    (phi = cos(B x) or cosh(kappa x)): -B tan(B x), or kappa tanh(kappa x)."""
    if b2 > 0:
        b = np.sqrt(b2)
        return -b*np.tan(b*x)
    k = np.sqrt(-b2)
    return k*np.tanh(k*x)


def _two_region_root(D: float, nu1: float, nu2: float, a: float, b: float) -> float:
    """Closed-form fundamental sigma_a of [0, a] (nu1) + [a, a+b] (nu2),
    equal D, no precursors, reflecting faces (a == b here, so the less
    reactive region has no tan pole in the bracket)."""
    def g(s):
        return _log_deriv((nu1-s)/D, a)+_log_deriv((nu2-s)/D, b)
    hi_nu, span = (nu1, a) if nu1 >= nu2 else (nu2, b)
    lo = hi_nu-D*(np.pi/(2.*span))**2*(1.-1e-9)   # B*span just below pi/2
    hi = hi_nu*(1.-1e-15)
    assert g(lo) < 0 < g(hi)
    return float(brentq(g, lo, hi, xtol=1e-20, rtol=1e-15, maxiter=500))


def _first_order_loss(beta: float, lam: float, length: float) -> float:
    """First-order (flat-flux) relative sigma_a offset of a uniform 1-G
    slab with an open inlet: -(beta/a)*(1 - e^-a), a = lambda*L/u."""
    a = lam*length/U
    return float(-(beta/a)*(1.-np.exp(-a)))


# ==========================================================================
# REV-d8e23da-02: the 1-G scan finds the fundamental sharing a grid cell
# with mode 1
# ==========================================================================

# (D, L, precursors, loop_time_s, return_fraction, 445a54c root - FV
# fundamental, relative). The first four were higher modes before; the last
# two are controls (grid roots, unchanged).
UNIFORM = [
    (.3, 500., PRE1, None, 1., -6.8e-3),
    (.3, 1000., SIX, None, 1., -2.1e-3),
    (1., 600., TINY, None, 1., -1.1e-2),
    (1., 1000., TINY, None, 1., -4.0e-3),
    (1., 1000., PRE1, None, 1., 0.),
    (1., 100., PRE1, 8., 1., 0.),
]
UNIFORM_IDS = ['D.3-L500-shipped-open', 'D.3-L1000-six-open', 'D1-L600-beta4e-5-open',
               'D1-L1000-beta4e-5-open', 'control-D1-L1000-open', 'control-D1-L100-loop8']


@pytest.mark.parametrize('D,length,pre,tau,r,old', UNIFORM, ids=UNIFORM_IDS)
def test_uniform_1g_scan_returns_fv_fundamental(D, length, pre, tau, r, old):
    root = flowing.critical_sigma_a(_med(D), pre, length, tau, r)
    f_fv, dmesh = _fv_scale(_uniform(D), pre, tau, r, length)
    assert abs(dmesh) < 1e-6                       # the FV pair is converged
    # Measured |root/sigma_a - f_fv| <= 5.1e-10 (six families; <= 2.3e-12
    # otherwise); mode 1 lies D*(pi/L)**2/nu >= 3e-4 below the fundamental.
    assert abs(root/.01-f_fv) <= 3e-9, (root/.01, f_fv)
    assert 3e-9 < 1e-4*D*(np.pi/length)**2/NU and (old == 0. or 3e-9 < 1e-4*abs(old))
    # The default static reference accepts the root: positive, determined.
    st = flowing.static_reference_cell_averages(_med(D), pre, length, tau, r,
                                                mesh.slab_1d(length, 32))
    assert st['sigma_a'] == root
    phi = np.real(np.asarray(st['phi0']))
    assert phi.min() > 0


@pytest.mark.parametrize('length', [600., 1000.])
def test_small_delayed_loss_fundamental_matches_first_order(length):
    # beta = 4e-5, open inlet: the fundamental lies 1.54e-5 (600 cm) and
    # 1.008e-5 (1000 cm) below nu_sigma_f, just beyond the +-1e-5 endpoint
    # window and in the top 0.3 % grid cell with mode 1 (2.7e-3 and 9.9e-4
    # below nu_sigma_f); the
    # flat-flux first-order offset anchors it (second-order term
    # ~offset/gap, measured 2.1e-3 and 7.7e-3 relative). 445a54c returned
    # mode 1 or higher (-1.1e-2, -4.0e-3).
    root = flowing.critical_sigma_a(_med(), TINY, length, None, 1.)
    rel = (root-NU)/NU
    want = _first_order_loss(4e-5, .0784, length)
    assert abs(rel-want) <= 2e-2*abs(want), (rel, want)


@pytest.mark.parametrize('length,tau', [(9900., 0.), (7000., 0.)])
def test_undetermined_1g_root_refused(length, tau):
    # Shipped beta returned to the inlet undecayed (tau = 0, r = 1): no
    # delayed loss, the fundamental is flat at nu_sigma_f, but beyond
    # 30-50 m the computed null states are undetermined. 445a54c returned a
    # root anyway (+3.7e-14 at 9900 cm, a -4.3e-2 higher mode at 7000 cm);
    # the scan now refuses, as the multi-group scan does, and names the
    # length. The references refuse such a state too (estimate >= 1.1).
    with pytest.raises(ValueError, match='undetermined') as ei:
        flowing.critical_sigma_a(_med(), PRE1, length, tau, 1.)
    msg = str(ei.value)
    assert f'L = {length:g} cm' in msg and 'not resolved' in msg
    with pytest.raises(ValueError, match='undetermined'):
        flowing.static_reference_cell_averages(_med(), PRE1, length, tau, 1.,
                                               mesh.slab_1d(length, 16),
                                               sigma_a=NU)


# ==========================================================================
# REV-b96676b-01: region sets more reactive than the root medium; a
# non-fissile root medium
# ==========================================================================

def _halves(length: float, fac: float, D: float = 1., sa: float = .0084) -> list[dict]:
    return [dict(x0=0., x1=length/2, medium=_med(D, sa)),
            dict(x0=length/2, x1=length, medium=_med(D, sa, NU*fac))]


# (L, factor of the second half's nu_sigma_f, loop_time_s, fundamental
# relative to nu_sigma_f, 445a54c root relative to nu_sigma_f: higher
# modes, 0.6 % to 17 % below the fundamental)
REGIONS = [
    (400., 1.0001, None, 5.0333e-5, -6.12e-3),
    (1000., 1.0001, 8., 5.2079e-5, -9.39e-4),
    (400., 1.2, None, .19501, -3.9e-3),
    (100., 1.2, None, .15503, -.0456),
    (1000., 1.2, 8., .19910, -1.2e-3),
]


@pytest.mark.parametrize('length,fac,tau,want,old', REGIONS,
                         ids=['L400-f1.0001-open', 'L1000-f1.0001-loop8', 'L400-f1.2-open',
                              'L100-f1.2-open', 'L1000-f1.2-loop8'])
def test_regions_fundamental_above_root_nu_sigma_f(length, fac, tau, want, old):
    reg = _halves(length, fac)
    root = flowing.critical_sigma_a(reg[0]['medium'], [], length, tau, 1., regions=reg)
    exact = _two_region_root(1., NU, NU*fac, length/2, length/2)
    assert abs(exact/NU-1.-want) <= 1e-4*want           # the stated value
    # Measured |root - exact| <= 4.2e-14 relative.
    assert abs(root-exact) <= 1e-12*exact, ((root-exact)/exact)
    st = flowing.static_reference_cell_averages(reg[0]['medium'], [], length, tau, 1.,
                                                mesh.slab_1d(length, 24), regions=reg)
    assert st['sigma_a'] == root
    assert np.real(np.asarray(st['phi0'])).min() > 0


def test_regions_fundamental_with_precursors_matches_fv():
    # L = 400 cm, second half nu_sigma_f x 1.2, shipped family, 8 s loop
    # r = 0.9: no closed form; the FV fundamental (measured 2.6e-9 off).
    # 445a54c returned -0.17 below it.
    length, fac = 400., 1.2
    reg = _halves(length, fac)
    root = flowing.critical_sigma_a(reg[0]['medium'], PRE1, length, 8., .9, regions=reg)

    def cells(x):
        return (np.ones(x.size), np.full(x.size, .0084),
                np.where(x > length/2, NU*fac, NU))
    f_fv, _ = _fv_scale(cells, PRE1, 8., .9, length)
    assert abs(root/.0084-f_fv) <= 2e-8*f_fv, (root/.0084, f_fv)
    assert abs(root/NU-1.19019) < 1e-5


# Non-fissile root medium: reflector [0, x_f], fuel [x_f, L] (or reversed).
_FUEL1 = _med(1., .01, .012)
_REFL1 = _med(1.3, .004, 0.)


@pytest.mark.parametrize('order,tau', [('refl-first', None), ('refl-first', 8.),
                                       ('fuel-first', None)])
def test_non_fissile_root_medium_scale_equals_fuel_root(order, tau):
    length, xr = 100., 40.
    if order == 'refl-first':
        reg = [dict(x0=0., x1=xr, medium=_REFL1), dict(x0=xr, x1=length, medium=_FUEL1)]
    else:
        reg = [dict(x0=0., x1=length-xr, medium=_FUEL1),
               dict(x0=length-xr, x1=length, medium=_REFL1)]
    f_fuel = flowing.critical_sigma_a(_FUEL1, PRE1, length, tau, 1., regions=reg)/.01
    # 445a54c: "the root medium must be fissile".
    f_refl = flowing.critical_sigma_a(_REFL1, PRE1, length, tau, 1., regions=reg)/.004
    assert abs(f_refl-f_fuel) <= 1e-12*f_fuel           # measured <= 2.8e-14

    def cells(x):
        fuel = (x > xr) if order == 'refl-first' else (x < length-xr)
        return (np.where(fuel, 1., 1.3), np.where(fuel, .01, .004),
                np.where(fuel, .012, 0.))
    f_fv, _ = _fv_scale(cells, PRE1, tau, 1., length)
    assert abs(f_refl-f_fv) <= 5e-9*f_fv                 # measured 6.5e-10
    # The static reference gives the same state for either root medium.
    m = mesh.slab_1d(length, 50)
    a = flowing.static_reference_cell_averages(_FUEL1, PRE1, length, tau, 1., m, regions=reg)
    b = flowing.static_reference_cell_averages(_REFL1, PRE1, length, tau, 1., m, regions=reg)
    assert abs(b['sigma_a']/.004-a['sigma_a']/.01) <= 1e-12*f_fuel
    assert _rel(np.real(b['phi0']), np.real(a['phi0'])) < 1e-12
    assert np.real(np.asarray(b['phi0'])).min() > 0


def test_fissile_region_without_absorption():
    # A fissile region with sigma_a = 0 leaves the common scale unbounded
    # (f*0 = 0): when the grid over the root medium gives no positive
    # fundamental, the scan raises naming the region and the reason
    # (445a54c returned sigma_a = 0.00895, a higher mode). A weak one whose
    # grid root is positive is still returned.
    fuel = _med()
    reg = [dict(x0=0., x1=90., medium=fuel),
           dict(x0=90., x1=100., medium=_med(1., 0., .001))]
    with pytest.raises(ValueError, match=r'\[90, 100\] is fissile without absorption'):
        flowing.critical_sigma_a(fuel, PRE1, 100., None, 1., regions=reg)
    reg = [dict(x0=0., x1=190., medium=fuel),
           dict(x0=190., x1=200., medium=_med(1., 0., .0005))]
    root = flowing.critical_sigma_a(fuel, PRE1, 200., None, 1., regions=reg)

    def cells(x):
        hot = x > 190.
        return (np.ones(x.size), np.where(hot, 0., .01), np.where(hot, .0005, NU))
    f_fv, _ = _fv_scale(cells, PRE1, None, 1., 200.)
    assert abs(root/.01-f_fv) <= 1e-8, (root/.01, f_fv)   # measured 2.6e-10


def test_walk_treats_exact_zero_det_as_root():
    # The 1-G walk (_scan_1g) brackets a root at a walk point where det is
    # exactly 0, as the multi-group grid does. Synthetic det: exactly 0 on
    # the common scales [0.993, 0.997], f - 0.995 elsewhere; one region with
    # nu_sigma_f/sigma_a = 1 bounds the walk to [(1 - beta_T), 1]*(1 -+ 1e-5),
    # so walk points fall in the zero band but none below it: only the exact
    # zero reveals the root.
    regions = [(0., 100., dict(nu_sigma_f=np.array([1.]), sigma_a=np.array([1.])))]

    def det(f: float) -> float:
        return 0. if abs(f-.995) <= .002 else f-.995

    f = flowing._scan_1g(det, lambda f: 'positive', regions, .0064, 1e-13, 1., 100., [])
    assert abs(f-.995) <= .002


# ==========================================================================
# The unresolved flux tail: scan returns the fundamental; the references
# refuse it with the scan-root message
# ==========================================================================

def _tail_regions() -> list[dict]:
    return [dict(x0=0., x1=500., medium=SHIP),
            dict(x0=500., x1=1000., medium=dict(SHIP, nu_sigma_f=.008))]


def test_unresolved_tail_root_is_the_fundamental_and_refused_with_scan_message():
    # Shipped medium on [0, 500] cm, nu_sigma_f x 0.8 on [500, 1000] cm, no
    # precursors, open inlet. The flux in the second half falls like
    # exp(-22) of its maximum, below the state's accuracy, so its sign is
    # roundoff. The root is the 445a54c grid root (bit for bit
    # 0.009990957870475686 on the reference platform; the tolerance leaves
    # platform roundoff) and the closed-form fundamental.
    reg = _tail_regions()
    root = flowing.critical_sigma_a(SHIP, [], 1000., None, 1., regions=reg)
    assert abs(root-0.009990957870475686) <= 1e-12*root
    exact = _two_region_root(1., NU, .008, 500., 500.)
    assert abs(root-exact) <= 1e-12*exact               # measured 3e-14
    m = mesh.slab_1d(1000., 24)
    calls = (
        lambda **k: flowing.static_reference_cell_averages(SHIP, [], 1000., None, 1., m,
                                                           regions=reg, **k),
        lambda **k: flowing.harmonic_reference_cell_averages(SHIP, [], m, .5, None, 1.,
                                                             1e-6, regions=reg, **k))
    for call in calls:
        with pytest.raises(ValueError, match=_SCAN_NOT_POSITIVE) as ei:
            call()
        msg = str(ei.value)
        assert _OLD_ADVICE not in msg and 'omit sigma_a' not in msg
        assert 'roundoff' in msg
        with pytest.raises(ValueError, match=_SUPPLIED_NOT_POSITIVE) as ei:
            call(sigma_a=root)
        msg = str(ei.value)
        assert _OLD_ADVICE not in msg and 'omit sigma_a' in msg


# ==========================================================================
# Refusal messages
# ==========================================================================

def test_supplied_higher_mode_message():
    # sigma_a = nu_sigma_f - D*(pi/L)**2 is exactly critical for spatial
    # mode 1 (cos(pi x/L)) of a bare uniform slab without precursors: the
    # references refuse it with the supplied-sigma_a message.
    length = 100.
    sa1 = NU-(np.pi/length)**2
    m = mesh.slab_1d(length, 20)
    for call in (
            lambda: flowing.static_reference_cell_averages(_med(), [], length, None, 1., m,
                                                           sigma_a=sa1),
            lambda: flowing.harmonic_reference_cell_averages(_med(), [], m, .5, None, 1.,
                                                             1e-6, sigma_a=sa1)):
        with pytest.raises(ValueError, match=_SUPPLIED_NOT_POSITIVE) as ei:
            call()
        msg = str(ei.value)
        assert _OLD_ADVICE not in msg and 'omit sigma_a' in msg


def test_default_path_messages(monkeypatch):
    # The default path (no sigma_a) states the failure as the scan root's:
    # a not-positive root gets the scan-root message, not the supplied one,
    # and a root outside its criticality window names the two causes
    # (roundoff, or a second root inside the window).
    length = 100.
    mode1 = NU-(np.pi/length)**2
    m = mesh.slab_1d(length, 20)
    calls = (
        lambda: flowing.static_reference_cell_averages(_med(), [], length, None, 1., m),
        lambda: flowing.harmonic_reference_cell_averages(_med(), [], m, .5, None, 1., 1e-6))
    monkeypatch.setattr(flowing, 'critical_sigma_a', lambda *a, **k: mode1)
    for call in calls:
        with pytest.raises(ValueError, match=_SCAN_NOT_POSITIVE) as ei:
            call()
        msg = str(ei.value)
        assert _OLD_ADVICE not in msg and 'omit sigma_a' not in msg
    monkeypatch.setattr(flowing, 'critical_sigma_a', lambda *a, **k: mode1*(1.+1e-3))
    for call in calls:
        with pytest.raises(ValueError, match='fails the criticality check') as ei:
            call()
        msg = str(ei.value)
        assert 'second root' in msg and 'omit sigma_a' not in msg


# ==========================================================================
# REV-05b9d3d-04: an exact det zero on a multi-group grid point is a root
# ==========================================================================

_GRID = np.linspace(.25, 4., 1501)      # the multi-group scan grid (documented)


def _flat_2g(fg: float, sa1: float, s21: float) -> dict:
    """2-G medium whose flat fundamental (no leakage, no precursors, thermal
    group without fission, prompt fission neutrons born fast) is at the
    common scale fg: fast balance fg*sa1 + s21 = nu1, so nu1 is built as
    that sum."""
    return dict(D=[1., 1.], v=[2.2e5, 1.1e4], sigma_a=[sa1, .02],
                nu_sigma_f=[fg*sa1+s21, 0.], u=U, scatter=[[0., 0.], [s21, 0.]],
                chi_prompt=[1., 0.])


@pytest.mark.parametrize('i', [0, 322, 1152, 1499, 1500])
@pytest.mark.parametrize('sa1,s21', [(.01, .01), (.008, .004)])
def test_exact_zero_det_on_grid_point_is_a_root(i, sa1, s21):
    fg = float(_GRID[i])
    med = _flat_2g(fg, sa1, s21)
    # Premise: det of the steady boundary system is exactly zero at fg.
    reg = flowing._region_tables(None, 20., 2, med)
    b, c = flowing._precursor_arrays([], 2)
    m, _ = flowing._steady_system(reg, [], b, c, 2, None, 1., fg)
    assert float(np.linalg.det(m).real) == 0.
    f, sa = flowing.critical_sigma_a(med, [], 20., None, 1.)   # 445a54c raised
    assert abs(f-fg) <= 1e-13                  # the bisection width (absolute)
    np.testing.assert_allclose(sa, np.array([sa1, .02])*f, rtol=1e-15)
    # The flat closed form: phi_th/phi_fast = s21/(f*sigma_a,th).
    st = flowing.static_reference_cell_averages(med, [], 20., None, 1., mesh.slab_1d(20., 10))
    phi = np.real(np.asarray(st['phi0']))
    assert phi.min() > 0
    for g in range(2):
        assert np.ptp(phi[g]) <= 1e-12*phi[g].max()
    assert abs(phi[1].mean()/phi[0].mean()-s21/(fg*.02)) <= 1e-12*s21/(fg*.02)


# ==========================================================================
# REV-d8e23da-03, REV-05b9d3d-03: one source layout rule for every solver
# ==========================================================================

_PRE_G = {1: PRE1, 2: [{'beta': [.0064, .0064], 'chi': [.4, .6], 'lambda': .0784}]}
_MED_G = {1: _med(1., .012),
          2: dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[6e-3, 2.3e-2],
                  nu_sigma_f=[1e-2, 1e-2], u=U, scatter=[[0., 5e-4], [4e-3, 0.]],
                  chi_prompt=[1., 0.])}
SOLVERS = ['solve_coupled', 'solve_coupled_arrays', 'steady_source', 'shooting']


def _solve(solver: str, G: int, n: int, source) -> np.ndarray:
    """(G, n) complex flux response at omega = 0.5 rad/s, 8 s loop."""
    length = 10.*n
    m = mesh.slab_1d(length, n)
    med, pre = _MED_G[G], _PRE_G[G]
    if solver == 'solve_coupled':
        out = flowing.solve_coupled(m, med, pre, .5, 8., 1., source_n=source)[0]
    elif solver == 'solve_coupled_arrays':
        p = flowing._group_arrays(med)
        a = {k: np.repeat(np.asarray(p[k], dtype=float)[:, None], n, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
        out = flowing.solve_coupled_arrays(m, a['D'], a['v'], a['sigma_a'],
                                           a['nu_sigma_f'], U, pre, .5, 8., 1.,
                                           p['scatter'], source_n=source, groups=G,
                                           chi_prompt=p['chi_prompt'])[0]
    elif solver == 'steady_source':
        out = flowing.steady_source_cell_averages(med, pre, length, 8., 1., m,
                                                  source_n=source, omega=.5)[0]
    else:
        out = shooting.harmonic_source_cell_averages(med, pre, length, m, .5, 8., 1.,
                                                     source)
    out = np.asarray(out, dtype=complex).reshape(G, n)
    assert np.all(np.isfinite(out))
    return out


def _accepted(G: int, n: int) -> list[tuple[str, object, np.ndarray]]:
    """(name, source, explicit (G, n) equivalent) of every accepted layout."""
    q = np.linspace(.5, 1.5, G*n).reshape(G, n)+.1j*np.linspace(-1., 1., G*n).reshape(G, n)
    full = lambda v: np.full((G, n), v, dtype=complex)       # noqa: E731
    out = [('scalar', 1.5, full(1.5)), ('complex-scalar', 1.5-.25j, full(1.5-.25j)),
           ('one-element-1d', [1.5], full(1.5)), ('one-element-2d', [[1.5]], full(1.5)),
           ('one-element-3d', np.full((1, 1, 1), 1.5), full(1.5)), ('G-by-n', q, q)]
    if G >= 2 and G != n:
        pg = np.linspace(1., .25, G)
        out.append(('per-group', pg, np.repeat(pg[:, None], n, axis=1).astype(complex)))
    if G == 1 and n >= 2:
        out.append(('per-cell', q[0], q))
    return out


def _rejected(G: int, n: int) -> list[tuple[str, object, str]]:
    """(name, source, message regex) of rejected layouts."""
    rng = np.linspace(.5, 1.5, G*n)
    out = [('wrong-length', np.ones(3), 'does not fit'),
           ('empty', np.zeros(0), 'does not fit')]
    if n >= 2:
        out.append(('3-d', rng.reshape(G, n, 1), r'shape \(%d, %d, 1\) does not fit' % (G, n)))
        if n != G:
            out.append(('transposed', rng.reshape(G, n).T.copy(),
                        r'is \(n, G\), transposed: pass \(G, n\) = \(%d, %d\)' % (G, n)))
    if G >= 2 and n >= 2:
        out.append(('flat-nG', rng, 'flat length-n\\*G array is not accepted'))
        out.append(('G-by-1', np.ones((G, 1)), r'shape \(%d, 1\) does not fit' % G))
        if n == G:
            out.append(('ambiguous', np.linspace(1., .25, n), 'ambiguous'))
        else:
            out.append(('per-cell-multigroup', np.linspace(1., .25, n),
                        r'one value per cell, which holds for 1 group only'))
    return out


_SHAPES = [(1, 5), (2, 5), (2, 2), (2, 1), (1, 1)]


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('G,n', _SHAPES, ids=[f'G{g}-n{n}' for g, n in _SHAPES])
def test_source_layouts_accepted_equal_explicit_g_by_n(solver, G, n):
    ref_scalar = None
    for name, src, explicit in _accepted(G, n):
        got = _solve(solver, G, n, src)
        want = _solve(solver, G, n, explicit)
        if solver.startswith('solve_coupled'):
            # FV: the same right-hand side, bitwise.
            np.testing.assert_array_equal(got, want, err_msg=name)
        else:
            # expm/shooting take uniform sources through the region
            # composite and per-cell ones through the marched cells.
            assert _rel(got, want) < 1e-10, (name, _rel(got, want))
        if name == 'scalar':
            ref_scalar = got
        elif name.startswith('one-element'):
            np.testing.assert_array_equal(got, ref_scalar, err_msg=name)


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('G,n', _SHAPES, ids=[f'G{g}-n{n}' for g, n in _SHAPES])
def test_source_layouts_rejected_with_fix_named(solver, G, n):
    for name, src, pattern in _rejected(G, n):
        with pytest.raises(ValueError, match=pattern) as ei:
            _solve(solver, G, n, src)
        # Every refusal says how to fix it.
        assert '(G, n)' in str(ei.value) and 'pass' in str(ei.value), name


def test_transposed_source_was_a_large_error():
    # Why the transposed layout must raise: read by its size as (G, n) it
    # is a different source (2 groups on 5 cells), not a roundoff change.
    q = np.vstack([np.linspace(1., 2., 5), np.linspace(.1, .3, 5)])
    want = _solve('solve_coupled', 2, 5, q)
    misread = _solve('solve_coupled', 2, 5, q.T.copy().reshape(2, 5))
    assert _rel(misread, want) > .1                # measured 0.45
    for solver in SOLVERS:
        with pytest.raises(ValueError, match='transposed'):
            _solve(solver, 2, 5, q.T)


@pytest.mark.parametrize('solver', ['steady_source', 'shooting'])
def test_per_cell_source_with_two_groups_no_longer_applied_to_every_group(solver):
    # expm and shooting used to apply a 1-D length-n source with G = 2 to
    # every group; the FV solve raised. All raise now; the per-cell source
    # for every group is the explicit (G, n) array.
    q = np.linspace(.5, 1.5, 5)
    with pytest.raises(ValueError, match='1 group only'):
        _solve(solver, 2, 5, q)
    both = _solve(solver, 2, 5, np.vstack([q, q]))
    other = _solve('shooting' if solver == 'steady_source' else 'steady_source', 2, 5,
                   np.vstack([q, q]))
    assert _rel(both, other) < 1e-10               # both exact: the same problem


# ==========================================================================
# REV-0be25a1-01: the scan's second probe stage (points <= 10 cm apart)
# ==========================================================================

_FUEL2 = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[5e-3, 1.9e-2],
              nu_sigma_f=[1e-2, 1e-2], u=U, scatter=[[0., 5e-4], [4e-3, 0.]],
              chi_prompt=[1., 0.])
_PRE2 = [{'beta': [6.4e-3, 6.4e-3], 'chi': [.4, .6], 'lambda': .0784}]
_STAGE_CASES = [(SHIP, PRE1, 100.), (_FUEL2, _PRE2, 100.), (SHIP, PRE1, 250.)]
_STAGE_IDS = ['1g-L100', '2g-L100', '1g-L250']


@pytest.mark.parametrize('med,pre,length', _STAGE_CASES, ids=_STAGE_IDS)
def test_scan_checks_five_points_then_points_10cm_apart(monkeypatch, med, pre, length):
    orig = flowing._null_state_error
    seen: list[np.ndarray] = []

    def spy(*args):
        seen.append(np.array(args[-2], dtype=float))
        return orig(*args)

    monkeypatch.setattr(flowing, '_null_state_error', spy)
    flowing.critical_sigma_a(med, pre, length, 8., 1.)
    quick = np.array([0., .25, .5, .75, 1.])*length
    stage1 = [x for x in seen if x.size == 5]
    assert stage1 and all(np.allclose(x, quick, atol=1e-9) for x in stage1)
    stage2 = [x for x in seen if x.size > 5]
    assert stage2                            # the 10 cm stage ran
    for x in stage2:
        assert np.diff(x).max() <= 10.+1e-9
        assert abs(x[0]) <= 1e-9 and abs(x[-1]-length) <= 1e-9
        assert all(np.abs(x-q).min() <= 1e-9 for q in quick)


@pytest.mark.parametrize('med,pre,length', _STAGE_CASES[:2], ids=_STAGE_IDS[:2])
def test_state_wrong_only_between_the_five_points_is_refused(monkeypatch, med, pre, length):
    # Control: the root is found.
    flowing.critical_sigma_a(med, pre, length, 8., 1.)
    # A flux error 2e-2*sin(4 pi x/L)**2, zero at x = 0, L/4, L/2, 3L/4, L,
    # in the single-shooting states the positivity test judges: the five
    # points cannot see it, the 10 cm stage must (estimate ~2e-2 > 1e-3).
    orig = flowing._state_at
    G = flowing._group_arrays(med)['G']

    def bent(regions, x, *args, **kw):
        z = np.array(orig(regions, x, *args, **kw), dtype=complex)
        z[[2*g for g in range(G)]] *= 1.+2e-2*np.sin(4.*np.pi*x/length)**2
        return z

    monkeypatch.setattr(flowing, '_state_at', bent)
    with pytest.raises(ValueError, match='undetermined'):
        flowing.critical_sigma_a(med, pre, length, 8., 1.)


# ==========================================================================
# Thread independence (1 vs 8 OpenBLAS threads)
# ==========================================================================

_THREAD_SCRIPT = r'''
import json, numpy as np
from msrnoise import flowing
NU = .01
def med(D=1., sa=.01, nu=NU): return dict(D=D, v=2.2e5, sigma_a=sa, nu_sigma_f=nu, u=20.)
pre = [{'beta': .0064, 'lambda': .0784}]
out = [flowing.critical_sigma_a(med(.3), pre, 500., None, 1.)]
reg = [dict(x0=0., x1=200., medium=med(1., .0084)), dict(x0=200., x1=400., medium=med(1., .0084, .012))]
out.append(flowing.critical_sigma_a(reg[0]['medium'], [], 400., None, 1., regions=reg))
reg = [dict(x0=0., x1=500., medium=med()), dict(x0=500., x1=1000., medium=med(1., .01, .008))]
out.append(flowing.critical_sigma_a(med(), [], 1000., None, 1., regions=reg))
f2 = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[5e-3, 1.9e-2], nu_sigma_f=[1e-2, 1e-2], u=20.,
          scatter=[[0., 5e-4], [4e-3, 0.]], chi_prompt=[1., 0.])
out.append(flowing.critical_sigma_a(f2, [{'beta': [.0064, .0064], 'chi': [.4, .6], 'lambda': .0784}],
                                    100., 8., 1.)[0])
print(json.dumps([float(v).hex() for v in out]))
'''


def test_roots_independent_of_blas_threads(tmp_path):
    src = str(Path(flowing.__file__).parents[1])
    runs = []
    for threads in ('1', '8'):
        env = dict(os.environ, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads,
                   PYTHONPATH=os.pathsep.join(
                       [src]+[p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]),
                   TMPDIR=str(tmp_path))
        res = subprocess.run([sys.executable, '-c', _THREAD_SCRIPT], env=env, check=True,
                             capture_output=True, text=True, timeout=300)
        runs.append(json.loads(res.stdout.strip().splitlines()[-1]))
    assert runs[0] == runs[1]
    # And the in-process values (whatever this process's thread count).
    assert runs[0][0] == float(flowing.critical_sigma_a(_med(.3), PRE1, 500., None, 1.)).hex()
