"""Regression tests for TASK-20261002-01 P2 r3 (REV-d0f0f8e-01): the 1-group
scan and a pair of top roots closer than its final cell, which it can miss.

The walk of _scan_1g sees a root only as a det sign change between
neighbouring scales. Two roots closer than its final cell (about _CRIT_RTOL
relative) are found only when a cell edge of the final pass falls between
them; otherwise they show no sign change at any refinement and are not
found (REV-0b40355-01: of the pairs with a split below the final cell, 37
of 101 were found on the P2 r120v set, 31 of 117 on pf2, 4 of 19 on pfp;
TASK-20261011-01 B49). Two equally
reactive parts of a slab, decoupled by thick absorbers, make such a pair
(by mirror symmetry, or by accident). The next root down can be the local
fundamental of a less reactive part. Its negative lobes in the pair's parts
then lie below the single-shooting state's estimated error, so the margin
test of sign_class leaves it 'unresolved'. At 5417e53 the scan returned it
as "the largest root found", and the default references could accept it.
At 03a4362 sign_class judges such a state again on the multiple-shooting
node states at both ends of a bracket f(1 -+ h) of that system's own
singular point, against a local layout-roundoff estimate
(_ms_negative_lobe, _SIGN_BRACKETS). A resolved lobe makes the root
'negative' (a higher mode), and the scan raises.

What is pinned:

* Bug cases (each raises now; 5417e53 returned mode 2):
  - the r2 verifier's mirror reproducer, fuel | absorber | fuel | absorber
    | fuel without precursors (two equal outer fuels by symmetry);
  - its asymmetric variant (pair split 5.49e-7: exact roots 1.17631309705
    and 1.17631245149);
  - a face-localized pair: A | absorber | A'' tuned to A | absorber
    (kappa*d = 30) | weaker fuel at the face. Its lobes, -8.5e-15 of the
    maximum, lie below a single global multiple-shooting error estimate
    (the r2 prototype's 1e3*eps floor);
  - two precursor variants. One is a weak-coupling mirror (decay length
    u/lambda = 5 cm across absorbers of kappa*d = 15 at unit scale). The
    other is a face-localized pair with a loop, whose bracket needs
    h = 1e-6: the residual there is flat for h <= 1e-8.
  Each judged root is identified as mode 2 by an independent reference:
  - for precursor-free slabs, its exact state has two nodes (Sturm), so two
    roots lie above it;
  - with precursors, two FV roots lie above it.
* Guards against over-refusal. These pass at 5417e53 too: the fix must
  keep them.
  - Precursor, open-inlet fundamentals whose single-shooting sign is
    unresolved, and whose multiple-shooting state at the lower end of the
    bracket carries the systematic negative region. That region is linear
    in the root offset and changes sign at the singular point. A rule that
    judges the lower end alone, or either end, or f alone, refuses them.
    They are still returned.
  - A near pair (split ~1e-6, weak coupling, closed loop) whose returned
    top root has a positive multiple-shooting state.
* The re-judgment rule itself, clause by clause, on synthetic node states
  (a fake _ms_steady_nodes): which bracket is used, both ends negative,
  the local roundoff with its neighbours, no judgment without a bracket or
  when a solve fails; and its magnitudes (REV-42e7257-01): the 2x residual
  factor, the 1.25 factor on rho, and the normalization of both bracket
  ends at the node of the largest |flux| at f.
* The default static and harmonic references refuse a pair case that both
  accepted at 5417e53 (cell averages down to -5.8e-7 of the maximum).
* The former KNOWN LIMIT REV-03a4362-01 (a strict xfail until
  TASK-20261007-04): with precursors, the scan returned mode 2 when the
  less reactive part lies at the outlet face beyond a thick absorber (the
  r3 verifier's pfp row 120); its lobes, -2.85e-14 of the maximum, are
  below what the multiple-shooting re-solve resolves. Since de33100 the
  unresolved return is checked against an independent finite-volume
  Perron root (flowing._fv_perron_scale_1g), which puts the fundamental
  3.8 % of the upper bound above it: the scan raises "a root lies above",
  and so do both default references. The old root's identity (mode 2) is
  kept as asserted history. The guards below now also assert that the
  check ran once and accepted (the check's own tests are in
  test_scan_dominance.py).

Independent references, no msrnoise numerics:
* _x_*: an exact transfer-matrix solution in 110-digit decimal arithmetic
  for precursor-free 1-group slabs with reflecting faces. It uses the state
  (phi, J = D phi'), with phi' = J/D and J' = (f sigma_a - nu_sigma_f) phi.
  Each region contributes a cosh/sinh or cos/sin matrix. The
  characteristic function is J(L) from (phi, J)(0) = (1, 0). In every slab
  used here sigma_a > 0 in every region, so this is a regular
  Sturm-Liouville problem in -f with weight sigma_a: the state of the k-th
  root counted from the largest (k = 0, 1, ...) has exactly k nodes.
  Self-checked
  against the closed forms (the uniform slab's modes, the fuel | absorber
  slab).
* _xp_*: the same with precursor families and an open inlet, the state
  (phi, J, C_1, ..., C_F), one matrix exponential per region (Taylor series
  with scaling and squaring, 110 digits). Self-checked against _x_* without
  families, a stagnant equilibrium carried unchanged, and the precursor
  decay in an absorber. No Sturm count with precursors: it gives a root
  and the sign of its state.
* _vc_roots (test_scan_selection): a vertex-centred FV reference with
  precursors; Perron-Frobenius makes its largest real root the
  fundamental.

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

import math
import os
import re
from decimal import Decimal, localcontext

import numpy as np
import pytest

from msrnoise import flowing
from test_scan_selection import (_NOT_RESOLVED, _aligned_mesh, _fa_closed_form, _FA, _med,
                                 _spy_scan, _vc_roots)

_HIGHER = 'have a determined steady null state with a negative flux lobe (higher spatial modes)'
_ABOVE = 'the fundamental, the largest root, lies above them'


# --------------------------------------------------------------------------
# Independent reference: exact transfer matrices in decimal arithmetic
# --------------------------------------------------------------------------

_PREC = 110
_PI = Decimal('3.14159265358979323846264338327950288419716939937510582097494459230781'
              '640628620899862803482534211706798214808651328230664709384460955058223'
              '172535940812848111745028410270193852110555964462294895493038196')


def _dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(repr(float(x)))


def _x_sin_cos(x: Decimal) -> tuple[Decimal, Decimal]:
    """sin x, cos x by Taylor series after reduction to [-pi, pi]."""
    r = x-(x/(2*_PI)).to_integral_value()*2*_PI
    r2, eps = r*r, Decimal(10)**(-_PREC-5)
    s = t = r
    k = 1
    while abs(t) > eps:
        t = -t*r2/((k+1)*(k+2))
        k += 2
        s += t
    c = t = Decimal(1)
    k = 0
    while abs(t) > eps:
        t = -t*r2/((k+1)*(k+2))
        k += 2
        c += t
    return s, c


def _x_step(D, sa, nsf, f, h, phi, J):
    """(phi, J) carried over h cm of one region at the common scale f."""
    k2 = (f*sa-nsf)/D
    if k2 > 0:
        kap = k2.sqrt()
        e = (kap*h).exp()
        ch, sh = (e+1/e)/2, (e-1/e)/2
        return phi*ch+J*sh/(D*kap), phi*D*kap*sh+J*ch
    if k2 < 0:
        B = (-k2).sqrt()
        s, c = _x_sin_cos(B*h)
        return phi*c+J*s/(D*B), -phi*D*B*s+J*c
    return phi+J*h/D, J


def _x_char(regs, f) -> Decimal:
    """J(L) from (phi, J)(0) = (1, 0); zero at a root f (reflecting
    faces). regs: (x0, x1, D, sigma_a, nu_sigma_f)."""
    with localcontext() as ctx:
        ctx.prec = _PREC
        f, phi, J = _dec(f), Decimal(1), Decimal(0)
        for x0, x1, D, sa, nsf in regs:
            phi, J = _x_step(_dec(D), _dec(sa), _dec(nsf), f, _dec(x1)-_dec(x0), phi, J)
        return +J


def _x_root(regs, f_near: float) -> Decimal:
    """The exact root nearest f_near. It is bracketed by f_near*(1 -+ 10^-e)
    for e = 13, 12, ..., 4 (the first bracket with a sign change), then
    bisected to 1e-95 relative."""
    with localcontext() as ctx:
        ctx.prec = _PREC
        f0 = _dec(f_near)
        for e in range(13, 3, -1):
            lo, hi = f0*(1-Decimal(10)**-e), f0*(1+Decimal(10)**-e)
            glo = _x_char(regs, lo)
            if (glo < 0) != (_x_char(regs, hi) < 0):
                break
        else:
            raise AssertionError(f'no exact root near {f_near!r}')
        while hi-lo > f0*Decimal(10)**-95:
            mid = (lo+hi)/2
            gm = _x_char(regs, mid)
            if (gm < 0) == (glo < 0):
                lo, glo = mid, gm
            else:
                hi = mid
        return (lo+hi)/2


def _x_flux(regs, f: Decimal, xs) -> list:
    """Exact phi at the sorted points xs, for (phi, J)(0) = (1, 0)."""
    with localcontext() as ctx:
        ctx.prec = _PREC
        out, i = [], 0
        phi, J = Decimal(1), Decimal(0)
        for x0, x1, D, sa, nsf in regs:
            D, sa, nsf, a, b = (_dec(v) for v in (D, sa, nsf, x0, x1))
            while i < len(xs) and _dec(xs[i]) <= b:
                out.append(_x_step(D, sa, nsf, f, _dec(xs[i])-a, phi, J)[0])
                i += 1
            phi, J = _x_step(D, sa, nsf, f, b-a, phi, J)
        return out


def _x_mode(regs, f_near: float) -> tuple[Decimal, int, float]:
    """(exact root nearest f_near, its mode index = node count of its state
    on 801 points, min/max of that state oriented by its largest |phi|)."""
    f = _x_root(regs, f_near)
    xs = np.linspace(1e-9, regs[-1][1]-1e-9, 801)
    phi = _x_flux(regs, f, xs)
    signs = [v > 0 for v in phi if v != 0]
    nodes = sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b)
    top = max(phi, key=abs)
    return f, nodes, float(min(v/top for v in phi))


# With precursor families and an open inlet (C_i(0) = 0), the 1-group state
# is z = (phi, J, C_1, ..., C_F), z' = A z in each region:
#   phi' = J/D,
#   J'   = (f sigma_a - (1 - beta_T) nu_sigma_f) phi - sum_i lambda_i C_i,
#   C_i' = (beta_i nu_sigma_f phi - lambda_i C_i)/u
# (prompt fission plus the decay of precursors that drift with the salt at
# u). Reflecting faces and the open inlet leave z(0) = (1, 0, 0, ...) (up
# to scale), and the characteristic function is J(L). expm(A h) is a Taylor
# series after scaling to a norm <= 1/2, then squared back. There is no
# Sturm count with precursors (the operator is not self-adjoint): the mode
# of a root is read from the FV reference's ordering, and its state's sign
# from this one.

def _xp_mul(a: list, b: list) -> list:
    return [[sum((a[i][k]*b[k][j] for k in range(len(b))), Decimal(0))
             for j in range(len(b[0]))] for i in range(len(a))]


def _xp_expm(M: list) -> list:
    n = len(M)
    nrm, s = max(sum(abs(v) for v in row) for row in M), 0
    while nrm > Decimal('0.5'):
        nrm, s = nrm/2, s+1
    T = E = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
    Ms = [[v/Decimal(2)**s for v in row] for row in M]
    k, eps = 0, Decimal(10)**(-_PREC-5)
    while max(abs(v) for row in T for v in row) >= eps:
        k += 1
        T = [[v/k for v in row] for row in _xp_mul(T, Ms)]
        E = [[e+t for e, t in zip(er, tr)] for er, tr in zip(E, T)]
    for _ in range(s):
        E = _xp_mul(E, E)
    return E


def _xp_march(regs, fams, u, f, z, sub: float | None = None) -> tuple[list, list]:
    """(z(L), phi at x = 0 and after every step) from z(0) = z at the common
    scale f, in steps of at most sub cm per region (None: whole regions)."""
    with localcontext() as ctx:
        ctx.prec = _PREC
        f, u = _dec(f), _dec(u)
        fams = [(_dec(b), _dec(lam)) for b, lam in fams]
        bt = sum((b for b, _ in fams), Decimal(0))
        z, phis = [_dec(v) for v in z], [_dec(z[0])]
        for x0, x1, D, sa, nsf in regs:
            D, sa, nsf = _dec(D), _dec(sa), _dec(nsf)
            A = [[Decimal(0)]*len(z) for _ in z]
            A[0][1], A[1][0] = 1/D, f*sa-(1-bt)*nsf
            for i, (b, lam) in enumerate(fams):
                A[1][2+i], A[2+i][0], A[2+i][2+i] = -lam, b*nsf/u, -lam/u
            m = 1 if sub is None else max(1, math.ceil((x1-x0)/sub))
            h = (_dec(x1)-_dec(x0))/m
            E = _xp_expm([[v*h for v in row] for row in A])
            for _ in range(m):
                z = [sum((e*w for e, w in zip(row, z)), Decimal(0)) for row in E]
                phis.append(z[0])
        return z, phis


def _xp_char(regs, fams, u, f) -> Decimal:
    """J(L) from z(0) = (1, 0, 0, ...): zero at a root f."""
    return _xp_march(regs, fams, u, f, [1, 0]+[0]*len(fams))[0][1]


def _xp_root(regs, fams, u, f_near: float) -> Decimal:
    """The exact root nearest f_near: bracketed by f_near*(1 -+ 10^-e) for
    e = 13, 12, ..., 6 (the first bracket with a sign change), then bisected
    to 1e-40 relative."""
    with localcontext() as ctx:
        ctx.prec = _PREC
        f0 = _dec(f_near)
        for e in range(13, 5, -1):
            lo, hi = f0*(1-Decimal(10)**-e), f0*(1+Decimal(10)**-e)
            glo = _xp_char(regs, fams, u, lo)
            if (glo < 0) != (_xp_char(regs, fams, u, hi) < 0):
                break
        else:
            raise AssertionError(f'no exact root near {f_near!r}')
        while hi-lo > f0*Decimal(10)**-40:
            mid = (lo+hi)/2
            gm = _xp_char(regs, fams, u, mid)
            if (gm < 0) == (glo < 0):
                lo, glo = mid, gm
            else:
                hi = mid
        return (lo+hi)/2


def _xp_mode(regs, fams, u, f_near: float) -> tuple[Decimal, float]:
    """(exact root nearest f_near, min/max of its state's flux at steps of
    at most 2 cm, oriented by its largest |phi|)."""
    f = _xp_root(regs, fams, u, f_near)
    _, phi = _xp_march(regs, fams, u, f, [1, 0]+[0]*len(fams), sub=2.)
    top = max(phi, key=abs)
    return f, float(min(v/top for v in phi))


def test_exact_reference_matches_closed_forms():
    # Uniform slab, reflecting faces: f_k = (nu_sigma_f - D (k pi/L)^2)/sigma_a
    # with k nodes (measured agreement <= 2e-16, the float rounding of f_k).
    regs = [(0., 300., 1., .01, .012)]
    for k in (1, 2, 3):
        fk = (.012-(k*math.pi/300.)**2)/.01
        f, nodes, _ = _x_mode(regs, fk*(1.+3e-12))
        assert abs(float(f)/fk-1.) <= 1e-15 and nodes == k, (k, float(f), fk, nodes)
    # fuel | absorber: the closed form's fundamental and min/max
    # cos(B a)/cosh(kappa d) = 2.16e-7, no node (measured 0 and 1.5e-14).
    p = _FA
    regs = [(0., p['a'], p['Df'], p['saf'], p['nsf']),
            (p['a'], p['a']+p['d'], p['Da'], p['saa'], 0.)]
    f_cf, ratio = _fa_closed_form()
    f, nodes, mm = _x_mode(regs, f_cf)
    assert abs(float(f)/f_cf-1.) <= 1e-15 and nodes == 0
    assert abs(mm/ratio-1.) <= 1e-12, (mm, ratio)


def test_exact_precursor_reference_self_checks():
    # Without families, J(L) equals the closed-form transfer matrices' value
    # at three scales about the asymmetric pair (measured <= 6.3e-105
    # relative).
    regs = _pair_regs(b=113.69, Db=1.3)
    for f in (1.1, 1.1763125, 1.19):
        a, b = _x_char(regs, f), _xp_char(regs, [], 20., f)
        assert abs(a-b) <= Decimal(10)**-80*abs(a), (f, a, b)
    with localcontext() as ctx:
        ctx.prec = _PREC
        # The stagnant equilibrium of a uniform fuel, (phi, J, C_i) = (1, 0,
        # beta_i nu_sigma_f/lambda_i) at f = nu_sigma_f/sigma_a, is carried
        # unchanged: J' needs the prompt factor 1 - beta_T and -lambda_i C_i,
        # C_i' the source +beta_i nu_sigma_f phi (measured 2.7e-106).
        fams, nsf, sa = [(.0064, .0784), (.02, 3.)], Decimal('.012'), Decimal('.01')
        z0 = [Decimal(1), Decimal(0)]+[_dec(b)*nsf/_dec(lam) for b, lam in fams]
        z, _ = _xp_march([(0., 150., 1.3, .01, .012)], fams, 7., nsf/sa, z0)
        assert max(abs(a-b) for a, b in zip(z, z0)) <= Decimal(10)**-90, z
        # In an absorber (no precursor source), C_i decays as
        # exp(-lambda_i x/u) along the flow: u and lambda_i in C_i'
        # (measured <= 6.8e-108 relative).
        z, _ = _xp_march([(0., 80., 1., .03, 0.)], fams, 7., Decimal(1), [0, 0, 1, 1])
        for c, (_, lam) in zip(z[2:], fams):
            want = (-_dec(lam)*80/7).exp()
            assert abs(c-want) <= Decimal(10)**-90*want, (c, want)


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------

_FUEL, _ABS = (1., .01, .012), (2., .1, 0.)


def _pair_regs(d: float = 67., lc: float = 110., b: float = 100., Db: float = 1.) -> list:
    """The r2 verifier's fuel [0, 100] | absorber (d, kappa*d = 15 at d = 67)
    | fuel (lc) | absorber (d) | fuel (b cm, D = Db)."""
    x = np.cumsum([0., 100., d, lc, d, b]).tolist()
    return [(x[0], x[1], *_FUEL), (x[1], x[2], *_ABS), (x[2], x[3], *_FUEL),
            (x[3], x[4], *_ABS), (x[4], x[5], Db, *_FUEL[1:])]


# (regs, precursor families, u, loop_time_s, return_fraction, root medium)
_CASES = {
    # the r2 verifier's repro_pair.py: the outer fuels' pair at 1.176312424
    # (symmetric and antisymmetric states, closer than the final cell);
    # 5417e53 returned the middle fuel's mode 2, 1.124339445, and both
    # default references accepted it.
    'mirror': (_pair_regs(), [], 20., None, 1., 0),
    # repro_asym.py: the right fuel D = 1.3, 113.69 cm, tuned to the left
    # fuel's local fundamental (exact roots 1.17631309705 and 1.17631245149,
    # split 5.49e-7: _x_root here and the r3 verifier's exact_pf);
    # 5417e53 returned mode 2.
    'asym': (_pair_regs(b=113.69, Db=1.3), [], 20., None, 1., 0),
    # the implementer's contrived row 16: A | absorber (kappa*d = 16) | A''
    # (D 1.3, length tuned to A's local fundamental) | absorber (kappa*d =
    # 30) | weaker fuel X at the right face. Mode 2 is X's local
    # fundamental, with lobes of -8.5e-15 of the maximum in A and A''.
    'face': ([(0.0, 100.0, 1.0, 0.01, 0.012),
              (100.0, 165.98288790738582, 2.0, 0.1, 0.0),
              (165.98288790738582, 393.3597150416552, 1.3, 0.01, 0.012),
              (393.3597150416552, 517.0776298680036, 2.0, 0.1, 0.0),
              (517.0776298680036, 617.0776298680036, 1.0, 0.01, 0.0118)],
             [], 20., None, 1., 0),
    # the implementer's acaw row 366, the weak-coupling precursor mirror: A
    # | absorber (kappa*d = 15) | C (150 cm) | absorber | A, beta 1e-3,
    # lambda 1 /s, u = 5 cm/s, open inlet; 5417e53 returned mode 2 and the
    # static reference accepted it.
    'mirror-precursors': ([(0.0, 100.0, 1.0, 0.01, 0.012),
                           (100.0, 167.08203932499367, 1.0, 0.05, 0.0),
                           (167.08203932499367, 317.0820393249937, 1.0, 0.01, 0.012),
                           (317.0820393249937, 384.16407864998735, 1.0, 0.05, 0.0),
                           (384.16407864998735, 484.16407864998735, 1.0, 0.01, 0.012)],
                          [(.001, 1.)], 5., None, 1., 0),
    # the implementer's contr2 row 44: a face-localized pair with
    # precursors and a loop (tau = 8 s, r = 0.9), root medium A''; the
    # second absorber has kappa*d = 44.9. The single-shooting det root lies
    # between 1e-8 and 1e-6 (relative) off the multiple-shooting singular
    # point, so only h = 1e-6 brackets it. 5417e53 returned mode 2.
    'face-precursors': ([(0.0, 100.0, 1.0, 0.01, 0.012),
                         (100.0, 179.07406966533648, 2.0, 0.05, 0.0),
                         (179.07406966533648, 429.3734555301494, 1.5902980709225554, 0.01, 0.012),
                         (429.3734555301494, 691.7967114832852, 2.0, 0.05, 0.0),
                         (691.7967114832852, 821.9760174064753, 1.451418908039015, 0.01,
                          0.011884511563879853)],
                        [(4e-05, 3.)], 5., 8., .9, 2),
}


def _setup(name: str):
    regs, fams, u, tau, r, root = _CASES[name]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, u)) for x0, x1, D, sa, nsf in regs]
    pre = [dict(beta=b, **{'lambda': lam}) for b, lam in fams]
    return regs, fams, u, tau, r, regions, pre, regions[root]['medium']


def _tables(regions, rm, pre, length: float):
    reg = flowing._region_tables(regions, length, 1, rm)
    betas, chis = flowing._precursor_arrays(pre, 1)
    return reg, betas, chis


def _single_shooting_sign(regions, rm, pre, length, tau, r, f) -> tuple[float, float]:
    """(estimated error, min/max) of the single-shooting probe state at f,
    oriented by its largest |flux|: sign_class's margin test."""
    reg, betas, chis = _tables(regions, rm, pre, length)
    m, _ = flowing._steady_system(reg, pre, betas, chis, 1, tau, r, f)
    z0 = np.concatenate([flowing._steady_null_coefficients(m), flowing._affinite_state([])])
    st = flowing._probe_states(reg, z0, pre, 0., betas, chis, None, [], length, scale=f)
    err = flowing._null_state_error(reg, pre, betas, chis, 1, tau, r, f,
                                    flowing._probe_x(length), st)
    phi = np.real(st[:, 0])
    phi = phi*np.sign(phi[int(np.argmax(np.abs(phi)))])
    return float(err), float(phi.min()/np.abs(phi).max())


def _ms_nodes(regions, rm, pre, length, tau, r, f) -> tuple[np.ndarray, float]:
    """Multiple-shooting node fluxes at f (real part) and the residual."""
    reg, betas, chis = _tables(regions, rm, pre, length)
    info: dict = {}
    y = flowing._ms_steady_nodes(reg, pre, betas, chis, 1, tau, r, f, info=info)['y']
    return np.real(y[:, 0]), float(info['residual'])


def _judged(log) -> list:
    """Every root the scan judged (grid root and walk), largest first."""
    return sorted(log['refused']+log['walk'], reverse=True)


def _spy_check(monkeypatch) -> list:
    """Record every call of critical_sigma_a's dominance check
    (flowing._fv_perron_scale_1g): (args, kwargs, its result dict or the
    ValueError it raised)."""
    calls: list = []
    orig = flowing._fv_perron_scale_1g

    def spy(*args, **kw):
        try:
            res = orig(*args, **kw)
        except ValueError as e:
            calls.append((args, kw, e))
            raise
        calls.append((args, kw, res))
        return res
    monkeypatch.setattr(flowing, '_fv_perron_scale_1g', spy)
    return calls


# ==========================================================================
# REV-d0f0f8e-01: a pair closer than the final cell; mode 2 below it
# ==========================================================================

@pytest.mark.parametrize('name', ['mirror', 'asym', 'face'])
def test_pair_without_precursors_raises_and_mode_2_is_negative(monkeypatch, name):
    regs, _, _, tau, r, regions, pre, rm = _setup(name)
    length, sa0 = regs[-1][1], rm['sigma_a']
    log = _spy_scan(monkeypatch)
    with pytest.raises(ValueError, match='no positive-fundamental criticality root') as ei:
        flowing.critical_sigma_a(rm, pre, length, tau, r, regions=regions)
    msg = str(ei.value)
    # The scan judged one root, the grid root, and found nothing above it:
    # the pair is invisible to the walk. It is classed a higher mode.
    judged = _judged(log)
    assert len(judged) == 1 and judged[0][1] == 'negative', judged
    f = judged[0][0]
    assert f'up to sigma_a = {f*sa0:.10g} {_HIGHER}: {_ABOVE}' in msg, msg
    assert _NOT_RESOLVED not in msg
    # Exact reference: f is the root of a state with two nodes (Sturm: two
    # roots lie above it), i.e. mode 2 (measured agreement 2.2e-14 and
    # 3.3e-14; exact lobes -1.54e-8 and -8.5e-15 of the maximum).
    fx, nodes, mm = _x_mode(regs, f)
    assert abs(f/float(fx)-1.) <= 1e-12, (f, float(fx))
    assert nodes == 2
    assert mm < 0.
    # The single-shooting margin test cannot resolve its sign: the computed
    # minimum lies within the estimated error (mirror: +2.5e-8 against
    # 4.4e-5, the wrong sign; face: -8.5e-15 against 4.3e-13). So does the
    # exact lobe.
    err, ss = _single_shooting_sign(regions, rm, pre, length, tau, r, f)
    assert err <= flowing._NULL_TOL
    assert -err <= ss <= err and -mm <= err, (err, ss, mm)
    # The multiple-shooting re-judgment resolves the lobe.
    reg, betas, chis = _tables(regions, rm, pre, length)
    assert flowing._ms_negative_lobe(reg, pre, betas, chis, 1, tau, r, f) is True


@pytest.mark.parametrize('name', ['mirror-precursors', 'face-precursors'])
def test_pair_with_precursors_raises_and_mode_2_is_negative(monkeypatch, name):
    regs, fams, u, tau, r, regions, pre, rm = _setup(name)
    length, sa0 = regs[-1][1], rm['sigma_a']
    log = _spy_scan(monkeypatch)
    with pytest.raises(ValueError, match='no positive-fundamental criticality root') as ei:
        flowing.critical_sigma_a(rm, pre, length, tau, r, regions=regions)
    msg = str(ei.value)
    judged = _judged(log)
    assert len(judged) == 1 and judged[0][1] == 'negative', judged
    f = judged[0][0]
    assert f'up to sigma_a = {f*sa0:.10g} {_HIGHER}: {_ABOVE}' in msg, msg
    # FV reference: f is the third root (measured 6.5e-9 and 1.4e-7 relative;
    # mesh differences <= 6.7e-6). Two roots lie above it, 1.4 % and 0.7 %
    # above f: a pair whose FV split (<= 6e-7) is within the FV error.
    ref, dmesh = _vc_roots(regs, fams, u, tau, r, k=4)
    assert np.abs(dmesh[:3]).max() < 1e-5
    assert abs(f-ref[2]) <= 1e-6*ref[0], (f, ref)
    assert ref[1]-f > 5e-3*ref[0] and ref[0]-ref[1] < flowing._CRIT_RTOL*ref[0], ref
    err, ss = _single_shooting_sign(regions, rm, pre, length, tau, r, f)
    assert err <= flowing._NULL_TOL and -err <= ss <= err, (err, ss)
    reg, betas, chis = _tables(regions, rm, pre, length)
    assert flowing._ms_negative_lobe(reg, pre, betas, chis, 1, tau, r, f) is True
    if name == 'face-precursors':
        # The multiple-shooting residual is flat about f for h <= 1e-8: only
        # h = 1e-6 of _SIGN_BRACKETS brackets the singular point (measured
        # residuals 6.5e-11 at f, >= 6.1e-11 at 1e-8, >= 3.8e-10 at 1e-6).
        _, res = _ms_nodes(regions, rm, pre, length, tau, r, f)
        ends = {h: min(_ms_nodes(regions, rm, pre, length, tau, r, f*(1.+s*h))[1]
                       for s in (-1., 1.)) for h in flowing._SIGN_BRACKETS}
        assert [h for h, e in ends.items() if e >= 2.*res] == [1e-6], (res, ends)


def test_default_references_refuse_the_pair_case():
    # The r2 verifier's mirror slab with a 150 cm middle fuel: 5417e53
    # returned mode 2 (1.158466515; the pair at 1.1763124) and both default
    # references accepted it, the static one with cell averages down to
    # -5.8e-7 of the maximum. Both now raise the scan's error.
    regs = _pair_regs(lc=150.)
    length = regs[-1][1]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf)) for x0, x1, D, sa, nsf in regs]
    rm = regions[0]['medium']
    mm = _aligned_mesh(regs)
    with pytest.raises(ValueError, match=re.escape(_HIGHER)):
        flowing.static_reference_cell_averages(rm, [], length, None, 1., mm, regions=regions)
    with pytest.raises(ValueError, match=re.escape(_HIGHER)):
        flowing.harmonic_reference_cell_averages(rm, [], mm, 1., None, 1., 1e-6, regions=regions)


# ==========================================================================
# The former known limit (REV-03a4362-01): with precursors, mode 2 of a less
# reactive part downstream of an invisible pair was returned until de33100;
# the dominance check now refuses it
# ==========================================================================

# The r3 verifier's pfp row 120: fuel A | absorber (kappa*d = 14.9) | fuel B
# | absorber (kappa*d = 27.8) | a less reactive fuel C (D = 0.5 cm) at the
# outlet face; one family (beta 4e-5, lambda 0.08 /s), u = 100 cm/s, open
# inlet, root medium B. Its own 80-digit transfer-matrix solution
# (exact_prec): the fundamental 1.1562862524 (positive, min/max 7.9e-7),
# mode 1 1.1562843077 (lobe -0.58 in A; the pair split is 1.68e-6) and mode
# 2 1.11123113691072, whose state has lobes of -2.85e-14 of its maximum in A
# and B.
_LIMIT_REGS = [(0.0, 130.23378864133485, 1.3, 0.005, 0.005952054103887604),
               (130.23378864133485, 216.46669412266698, 1.0, 0.03, 0.0),
               (216.46669412266698, 476.93427140533623, 1.3, 0.005, 0.005952054103887604),
               (476.93427140533623, 637.4686751848883, 1.0, 0.03, 0.0),
               (637.4686751848883, 690.5750792869908, 0.5, 0.005, 0.005952054103887604)]
_LIMIT_FAMS, _LIMIT_U, _LIMIT_ROOT = [(4e-05, 0.08)], 100., 2
_LIMIT_MODE_2 = Decimal('1.11123113691072')     # the verifier's exact_prec value
_LIMIT_FUNDAMENTAL = 1.1562862524               # its exact fundamental, 10 digits
_ABOVE_CHECK = 'a root lies above: the fundamental is not separated'


def test_former_known_limit_mode_2_below_an_invisible_pair_now_raises(monkeypatch):
    """REV-03a4362-01, a strict xfail of the known limit until de33100
    (TASK-20261007-04 converted it; the intent, that no caller gets this
    lower mode as the fundamental, is kept, and the old root's identity is
    asserted as history).

    The slab above (_LIMIT_REGS): its fundamental and mode 1 lie 4 % above
    mode 2, split by 1.68e-6, inside one cell of the walk's final pass
    (3e-3/8^3 = 5.9e-6), so the walk sees no det sign change there. The
    grid root, mode 2 (the local fundamental of the less reactive part C at
    the outlet face), has an unresolved single-shooting sign, and the
    multiple-shooting re-judgment cannot resolve its lobes either (-2.85e-14
    of the maximum, against node states uncertain at ~1e-12). From 445a54c
    to b57263d it was returned as the largest root found, and both default
    references refused it as not positive.

    Since de33100 that unresolved return is checked against the Perron root
    of an independent finite-volume discretization: it puts the fundamental
    3.8 % of the upper bound above the root found, within 3.8e-9 (relative)
    of the exact fundamental, and the scan raises "a root lies above: the
    fundamental is not separated". Asserted: that refusal and its estimate
    (within 1e-5*top of the decimal fundamental, whose state is positive);
    as history, that the root found is the documented mode 2 (exact state
    with negative lobes) and that an FV reference puts two roots 3.9 %
    above it; and that both default references raise the scan's error.

    Runtime: the scan walks to its final cell with no root found (13,216
    steady systems; 2.5 s, up to 16 s under load); the decimal states take
    about 0.5 s each, the FV reference 0.1 s. The references reuse the
    scan's error: critical_sigma_a is replaced by a stub raising it (the
    scan is deterministic), so each reference runs its default path to the
    scan without a second and third scan (MSRNOISE_DOMINANCE_FULL=1 runs
    them on the real scan as well)."""
    regs, fams, u = _LIMIT_REGS, _LIMIT_FAMS, _LIMIT_U
    length = regs[-1][1]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, u)) for x0, x1, D, sa, nsf in regs]
    pre = [dict(beta=b, **{'lambda': lam}) for b, lam in fams]
    rm = regions[_LIMIT_ROOT]['medium']
    sa0, nsf0 = rm['sigma_a'], rm['nu_sigma_f']
    log = _spy_scan(monkeypatch)
    checks = _spy_check(monkeypatch)
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(rm, pre, length, None, 1., regions=regions)
    msg = str(ei.value)
    assert msg.startswith('no positive-fundamental criticality root (1 group): '), msg
    assert _ABOVE_CHECK in msg, msg
    # ---- history: the root found is the documented mode 2 ----
    # The grid root is judged 'unresolved', and the walk finds no root above
    # it. It is a root: the grid bisects to width = tol*nu_sigma_f/sigma_a
    # (critical_sigma_a's default tol = 1e-13; 1.19e-13 here), and _scan_1g
    # takes roots within 4*width as one root (measured 4.5e-14). It is the
    # documented root (measured 4.2e-15 from the verifier's exact_prec value,
    # given to 15 digits), and its exact state has negative lobes (measured
    # -2.85e-14 of the maximum), far below the single-shooting error.
    assert [c for _, c in log['refused']] == ['unresolved'] and log['walk'] == [], log
    f = log['refused'][0][0]
    assert f'the largest root found, sigma_a = {f*sa0:.10g}, has a determined steady null ' \
           'state whose flux sign is not resolved' in msg, msg
    width = 1e-13*nsf0/sa0
    fx, mm = _xp_mode(regs, fams, u, f)
    assert abs(f-float(fx)) <= 4.*width, (f, fx)
    assert abs(fx-_LIMIT_MODE_2) <= Decimal('1e-14'), fx
    assert -1e-13 < mm < -1e-14, mm
    # ---- the dominance check ----
    # It ran once and resolved (mesh difference 3.5e-6 of top): its estimate
    # lies 3.8e-2 of top above the root found and within 3.8e-9 of top of
    # the exact fundamental, whose state is positive (min/max 7.9e-7); the
    # message's sigma_a carries it (10 digits).
    assert len(checks) == 1 and isinstance(checks[0][2], dict), checks
    res = checks[0][2]
    top = res['top']
    assert res['mesh_difference'] <= flowing._DOM_RES
    f0, mm0 = _xp_mode(regs, fams, u, _LIMIT_FUNDAMENTAL)
    assert mm0 > 1e-7, mm0
    assert abs(res['scale']-float(f0)) <= 1e-7*top, (res['scale'], f0)
    m = re.search(r'puts it at sigma_a = ([0-9.eE+-]+), offset', msg)
    assert m and abs(float(m.group(1))/sa0-float(f0)) <= 1e-5*top, msg
    assert res['scale']-f >= 3e-2*top
    # FV reference (independent discretization, Perron ordering): the exact
    # mode-2 root is the third root (measured 1.2e-8 relative; mesh
    # differences <= 1.0e-5); the top two lie 3.9 % above it and are closer
    # than _CRIT_RTOL to each other (FV split 1.7e-6).
    ref, dmesh = _vc_roots(regs, fams, u, None, 1., k=4)
    assert np.abs(dmesh[:3]).max() < 2e-5
    assert abs(float(fx)-ref[2]) <= 1e-7*ref[0], (fx, ref)
    assert ref[1]-f >= 1e-2*ref[0], (f, ref)
    assert ref[0]-ref[1] < flowing._CRIT_RTOL*ref[0], ref
    assert abs(ref[0]-float(f0)) <= 1e-6*ref[0]
    # ---- both default references raise the scan's error ----
    grid = _aligned_mesh(regs)
    calls = (lambda: flowing.static_reference_cell_averages(rm, pre, length, None, 1., grid,
                                                            regions=regions),
             lambda: flowing.harmonic_reference_cell_averages(rm, pre, grid, 1., None, 1., 1e-6,
                                                              regions=regions))
    if os.environ.get('MSRNOISE_DOMINANCE_FULL') == '1':
        for call in calls:
            with pytest.raises(ValueError) as ei:
                call()
            assert str(ei.value) == msg, str(ei.value)
    seen = []

    def scan_raises(*args, **kw):
        seen.append(args)
        raise ValueError(msg)
    monkeypatch.setattr(flowing, 'critical_sigma_a', scan_raises)
    for call in calls:
        with pytest.raises(ValueError) as ei:
            call()
        assert str(ei.value) == msg, str(ei.value)
    assert len(seen) == 2 and all(a[0] is rm and a[1] is pre and abs(a[2]-length) <= 1e-9
                                  and a[3] is None and a[4] == 1. and a[5] is regions
                                  for a in seen), seen


# ==========================================================================
# Guards: fundamentals the re-judgment must not refuse
# ==========================================================================

_GUARDS = {
    # the implementer's tail row 274: reflector | thin absorber | fuel,
    # root medium the absorber (non-fissile: the walk only), open inlet.
    'tail274': ([(0.0, 481.17080708798267, 0.6574204583336001, 0.009889014231459957, 0.0),
                 (481.17080708798267, 493.14881667969996, 1.200997847740789,
                  0.1928458092881574, 0.0),
                 (493.14881667969996, 721.2570133712188, 0.9060257231032647,
                  0.003393867898127801, 0.003986011836180693)],
                [(0.0064, 0.09897031745864136)], 20., None, 1., 1),
    # tail2 row 56: weak fuel | absorber | fuel, root medium the fuel (grid
    # root), open inlet, u = 100 cm/s. Its multiple-shooting state is
    # negative at f itself (-8.6e-13 of the maximum): the r2 prototype, one
    # solve with a global error estimate, refused it.
    'tail2-56': ([(0.0, 283.96184352097106, 1.7193684729958085, 0.00039416877621719303,
                   0.00027025588184136426),
                  (283.96184352097106, 365.1021676100929, 0.897040869062206,
                   0.08127897102444513, 0.0),
                  (365.1021676100929, 562.7889300216877, 1.184007353735823,
                   0.02165249633730808, 0.027707663454366753)],
                 [(0.0064, 0.041516096822944076)], 100., None, 1., 2),
    # harsh row 124: absorber | two reflectors | weak fuel, root medium a
    # reflector (the walk only), two families, open inlet.
    'harsh124': ([(0.0, 211.558, 0.5991081960885535, 0.055270824959524976, 0.0),
                  (211.558, 229.512, 2.8678079850499287, 0.0003736952076214079, 0.0),
                  (229.512, 259.533, 1.796168351695689, 0.0010949715793474029, 0.0),
                  (259.533, 400.0, 2.392233428853184, 0.01772885074198733, 0.01132631701144343)],
                 [(0.0064, 0.039152584894602), (0.001, 0.8084766340343884)], 20., None, 1., 1),
}

# lower bound on -(min/max) of the multiple-shooting node flux at f(1 - 1e-12)
# (measured -6.1e-14, -2.3e-11, -5.9e-15)
_GUARD_LOBE = {'tail274': 1e-14, 'tail2-56': 5e-12, 'harsh124': 1e-15}


@pytest.mark.parametrize('name', list(_GUARDS))
def test_precursor_fundamental_with_systematic_ms_negative_region_is_returned(monkeypatch, name):
    regs, fams, u, tau, r, root = _GUARDS[name]
    length = regs[-1][1]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, u)) for x0, x1, D, sa, nsf in regs]
    pre = [dict(beta=b, **{'lambda': lam}) for b, lam in fams]
    rm = regions[root]['medium']
    log = _spy_scan(monkeypatch)
    checks = _spy_check(monkeypatch)
    f = flowing.critical_sigma_a(rm, pre, length, tau, r, regions=regions)/rm['sigma_a']
    # The dominance check (TASK-20261007-04) ran once on this unresolved
    # return and accepted it: resolved, its estimate within 1e-8 of top of
    # the root (measured 2.3e-10, 1.4e-10 and 1.1e-9), far inside _DOM_TOL.
    assert len(checks) == 1 and isinstance(checks[0][2], dict), checks
    res = checks[0][2]
    assert res['mesh_difference'] <= flowing._DOM_RES
    assert abs(res['scale']-f) <= 1e-8*res['top'], (res['scale'], f)
    # FV reference: the returned root is the fundamental (measured 2.3e-10 to
    # 4.6e-10 relative), well separated from mode 1 (>= 2.1 %).
    ref, dmesh = _vc_roots(regs, fams, u, tau, r, k=2)
    assert abs(dmesh[0]) < 1e-5
    assert abs(f-ref[0]) <= 1e-8*ref[0], (f, ref)
    assert ref[0]-ref[1] > 1.5e-2*ref[0]
    # Its single-shooting sign is unresolved, and the re-judgment found no
    # lobe: the root is returned as the largest root found.
    judged = _judged(log)
    assert abs(judged[0][0]-f) <= 1e-15*f and judged[0][1] == 'unresolved', judged
    # Premise: below the multiple-shooting singular point (h = 1e-12
    # brackets it: residuals >= 2x the one at f) the node state has a
    # negative region; above it, none.
    v, res = _ms_nodes(regions, rm, pre, length, tau, r, f)
    p = int(np.argmax(np.abs(v)))
    (lo, res_lo), (hi, res_hi) = (_ms_nodes(regions, rm, pre, length, tau, r, f*(1.+s))
                                  for s in (-1e-12, 1e-12))
    assert min(res_lo, res_hi) >= 2.*res
    assert (lo/lo[p]).min() < -_GUARD_LOBE[name] and (hi/hi[p]).min() > 0., \
        ((lo/lo[p]).min(), (hi/hi[p]).min())


def test_near_pair_with_positive_ms_state_is_returned(monkeypatch):
    # The implementer's acaw row 157: the weak-coupling mirror (beta 0.0064,
    # lambda 3 /s, u = 5 cm/s, closed loop tau = 0, r = 1; middle fuel 110
    # cm). The outer fuels' pair is split ~1e-6, which the FV reference
    # cannot resolve (mesh differences 2.8e-6). The grid root is mode 2,
    # now 'negative' (5417e53: 'unresolved'). The walk then finds the
    # pair's top root. Its single-shooting sign is unresolved, and the
    # re-judgment finds no bracketing h: the residual is flat about f, and
    # at h = 1e-6 the lower end reaches the pair's other root. So the root
    # stays unresolved. Its multiple-shooting state is positive at every
    # node (min/max 8.5e-10), and it is returned, as at 5417e53.
    regs = [(0.0, 100.0, 1.0, 0.01, 0.012),
            (100.0, 162.60990336999413, 1.0, 0.05, 0.0),
            (162.60990336999413, 272.60990336999413, 1.0, 0.01, 0.012),
            (272.60990336999413, 335.21980673998826, 1.0, 0.05, 0.0),
            (335.21980673998826, 435.21980673998826, 1.0, 0.01, 0.012)]
    fams, u, tau, r = [(.0064, 3.)], 5., 0., 1.
    length = regs[-1][1]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, u)) for x0, x1, D, sa, nsf in regs]
    pre = [dict(beta=b, **{'lambda': lam}) for b, lam in fams]
    rm = regions[0]['medium']
    log = _spy_scan(monkeypatch)
    checks = _spy_check(monkeypatch)
    f = flowing.critical_sigma_a(rm, pre, length, tau, r, regions=regions)/rm['sigma_a']
    # The dominance check ran once and accepted: its estimate lies 1.7e-6
    # of top below the root (measured; the FV does not resolve the pair
    # either, mesh difference 2.0e-6), far inside _DOM_TOL.
    assert len(checks) == 1 and isinstance(checks[0][2], dict), checks
    res = checks[0][2]
    assert res['mesh_difference'] <= flowing._DOM_RES
    assert abs(res['scale']-f) <= 5e-6*res['top'], (res['scale'], f)
    ref, dmesh = _vc_roots(regs, fams, u, tau, r, k=3)
    assert np.abs(dmesh).max() < 2e-5
    # the pair (FV split 8e-7) holds f within the FV error (measured 9.3e-7)
    assert abs(f-ref[0]) <= 3e-6*ref[0] and ref[0]-ref[1] < 3e-6*ref[0], (f, ref)
    judged = _judged(log)
    assert [c for _, c in judged] == ['unresolved', 'negative'], judged
    assert abs(judged[0][0]-f) <= 1e-15*f and abs(judged[1][0]-ref[2]) <= 1e-6*ref[0], (judged, ref)
    v, _ = _ms_nodes(regions, rm, pre, length, tau, r, f)
    v = v/v[int(np.argmax(np.abs(v)))]
    assert v.min() > 1e-10, v.min()


# ==========================================================================
# The re-judgment rule itself (_ms_negative_lobe), on synthetic node states
# ==========================================================================
#
# The docstring's contract, checked one clause at a time with a fake
# _ms_steady_nodes. The fake gives the node fluxes at a scale s as
#   base + e*S + e^2*S2,  e = s/fs - 1,
# with fs the multiple-shooting system's singular point. That is the state's
# measured behaviour: a term linear in the offset, and other modes mixing in
# at larger offsets. The solve with every segment halved (refine = 2) adds
# eta at the shared nodes (layout roundoff). The residual is c*|e| plus a
# per-scale extra, so the V can be noisy.
#
# The rule: the first h of _SIGN_BRACKETS whose residuals at s = f(1 -+ h)
# are BOTH >= 2x the residual at f is used. Every solve is normalized at the
# node of the largest |flux| at f. A node negative at BOTH ends by more than
# rho flags a lobe. rho = 1.25 x (_NULL_EST_FACTOR) the largest layout
# difference of the node and its two neighbours. There is no judgment
# (False) when no h brackets or a solve fails.

_N = 7
_BASE = [1e-15, .2, .6, 1., .6, .2, 1e-15]      # a positive state, deep face tails
_ETA = [1e-17, 1e-17, 1e-17, 0., 1e-17, 1e-17, 1e-17]


def _fake_nodes(monkeypatch, *, fs=1., base=_BASE, S=(1., 0, 0, 0, 0, 0, 0), S2=None,
                eta=_ETA, c=1e-4, floor=1e-18, extra=None, fail=()):
    offsets = [0.]+[s*h for h in flowing._SIGN_BRACKETS for s in (-1., 1.)]
    extra = extra or {}

    def fake(regions, precursors, betas, chis, G, loop_time_s, return_fraction, scale,
             rates=None, info=None, refine=1):
        key = min(offsets, key=lambda o: abs(scale-(1.+o)))   # f = 1
        if key in fail:
            return dict(y=None)
        e = scale/fs-1.
        v = np.asarray(base, float)+e*np.asarray(S, float)
        if S2 is not None:
            v = v+e*e*np.asarray(S2, float)
        y = np.zeros(((_N-1)*refine+1, 2))
        y[::refine, 0] = v+(np.asarray(eta, float) if refine == 2 else 0.)
        if refine == 2:
            y[1::2, 0] = .5*(y[:-1:2, 0]+y[2::2, 0])
        info['residual'] = c*abs(e)+floor+extra.get(key, 0.)
        return dict(y=y)

    monkeypatch.setattr(flowing, '_ms_steady_nodes', fake)


def _lobe_at(k: int, value: float) -> list:
    b = list(_BASE)
    b[k] = value
    return b


_RULE_CASES = [
    # (id, fake keywords, expected)
    # A resolved lobe at both ends: a higher mode.
    ('lobe', dict(base=_lobe_at(2, -1e-9)), True),
    # The systematic term, negative below the singular point only (the
    # guards' pattern): not a lobe. A rule judging the lower end alone, or
    # either end, would flag it.
    ('systematic-below', dict(), False),
    # The same term negative above it: a rule judging the upper end alone
    # would flag it.
    ('systematic-above', dict(S=(-1., 0, 0, 0, 0, 0, 0)), False),
    # The computed root lies 1e-14 below the singular point, so the state
    # at f itself is negative (-9e-15) at node 0. A rule judging f alone
    # would flag it.
    ('negative-at-f', dict(fs=1.+1e-14), False),
    # The singular point lies 3e-11 above f. At h = 1e-12 the residuals
    # are 3.1e-15 and 2.9e-15 against 3e-15 at f, not 2x, so h = 1e-12 does
    # not bracket. Both its ends lie below fs, both negative. h = 1e-10
    # brackets. A rule taking h = 1e-12 regardless would flag it.
    ('bracket-beyond-1e-12', dict(fs=1.+3e-11, floor=0.), False),
    # As above with a noisy V at h = 1e-12: lower end 6.1e-15 (>= 2x),
    # upper end 3.5e-15 (>= 1x, < 2x). A rule wanting only one end at 2x,
    # or both at 1x, would judge at h = 1e-12 and flag it.
    ('noisy-v', dict(fs=1.+3e-11, floor=0., extra={-1e-12: 3e-15, 1e-12: 6e-16}), False),
    # Other modes mix in at large offsets: node 6 at both ends of h = 1e-6
    # is 1e-15 - 1e-8. The first bracketing h, 1e-12, sees no lobe. A rule
    # using h = 1e-6 alone would flag it.
    ('curvature-at-1e-6', dict(S2=(0, 0, 0, 0, 0, 0, -1e4)), False),
    # A lobe of -2e-12 against layout differences of 1e-12 (rho = 1.25e-12):
    # resolved. A rho 1e3 times larger would miss it.
    ('lobe-above-rho', dict(base=_lobe_at(2, -2e-12), eta=[1e-12]*3+[0.]+[1e-12]*3), True),
    # A lobe of -1e-12 against the same rho: not resolved. Without the layout
    # roundoff (rho = tiny, or both solves on one layout) it would be.
    ('lobe-within-rho', dict(base=_lobe_at(2, -1e-12), eta=[1e-12]*3+[0.]+[1e-12]*3), False),
    # The lobe's own node agrees to 1e-17, but its neighbour differs by
    # 4e-12, so rho = 5e-12 > 3e-12. Without the neighbours it would be
    # resolved.
    ('neighbour-roundoff', dict(base=_lobe_at(2, -3e-12),
                                eta=[1e-17, 4e-12, 1e-17, 0., 1e-17, 1e-17, 1e-17]), False),
    # No h brackets (flat residual): no judgment, even with a lobe.
    ('no-bracket', dict(base=_lobe_at(2, -1e-9), c=0., floor=1e-12), False),
    # A solve at the bracket ends fails: no judgment, even with a lobe.
    ('solve-fails', dict(base=_lobe_at(2, -1e-9), fail=(-1e-12, 1e-12)), False),
    # REV-42e7257-01, the rule's magnitudes:
    # At h = 1e-12 the residuals are 2.5x the one at f (2.5e-16 against
    # 1e-16): >= 2x, so h = 1e-12 brackets and sees no lobe (node 0 = 1e-15
    # - 1e-18). A rule asking 4x would go on to h = 1e-10, where other modes
    # mixing in make node 0 -9e-15 at both ends, and flag it.
    ('bracket-at-2.5x', dict(S=(0.,)*_N, S2=(-1e6, 0, 0, 0, 0, 0, 0), c=1.5e-4, floor=1e-16),
     False),
    # A lobe of -1.1e-12 against layout differences of 1e-12: within rho =
    # 1.25e-12. Without the 1.25 factor (rho = 1e-12) it would be resolved.
    ('lobe-within-1.25-rho', dict(base=_lobe_at(2, -1.1e-12), eta=[1e-12]*3+[0.]+[1e-12]*3),
     False),
    # A resolved lobe, while the systematic term makes node 0 three times
    # the maximum at the bracket ends, -3 below the singular point and +3
    # above. Normalized at the maximum node at f, the lobe is negative at
    # both ends. Normalizing each end at its own largest |flux| would flip
    # the lower end and hide it.
    ('lobe-under-large-systematic-term', dict(base=_lobe_at(2, -1e-9),
                                              S=(3e12, 0, 0, 0, 0, 0, 0)), True),
]


@pytest.mark.parametrize('kw,want', [c[1:] for c in _RULE_CASES], ids=[c[0] for c in _RULE_CASES])
def test_ms_negative_lobe_rule(monkeypatch, kw, want):
    _fake_nodes(monkeypatch, **kw)
    assert flowing._ms_negative_lobe(None, [], None, None, 1, None, 1., 1.) is want
