"""Tests for TASK-20261007-04 P1: the independent finite-volume dominance
check of the 1-group scan's unresolved return.

critical_sigma_a (one group) returns a root whose flux sign is unresolved
only as "the largest root found". Below a top pair closer than the walk's
final cell such a root can be a lower mode (REV-03a4362-01). Since de33100
that return is checked against the Perron root f_R of a vertex-centred
finite-volume pencil M(f) = K + f S of the same steady problem
(flowing._fv_perron_scale_1g): accept iff the check is resolved (mesh
difference e <= _DOM_RES) and |f_r - f_R| <= _DOM_TOL*top, else ValueError
with one of three decision clauses. The check never changes a returned
value and never runs on a certified root.

What is tested (card T1-T5, gates G6, G7, G11):

* T1, accuracy against truths that are not the product's FV: closed forms
  (a uniform reflecting slab without delayed loss, nu_sigma_f/sigma_a; bare
  zero_flux slabs, (nu_sigma_f - D B^2)/sigma_a; the fuel | absorber slab
  of test_scan_selection) and the decimal transfer-matrix reference below
  (families, loops with r < 1, zero_flux faces). Gate: |f_R - f_true| <=
  2e-6*top and <= 0.2*e*top + 1e-11*top. The returned dict is also checked
  against the card's specification (top, the Richardson value, e, the
  level, the unknowns of the card's mesh).
* A near-pair record (acawi row 14): there the Richardson value is 0.40 e
  off the fundamental (pre-asymptotic: the pair's split is below the
  discretization error), outside the 0.2 e rule but within e and 2e-6*top.
* The precursor weights, the pencil's entries and the M-matrix predicate
  (T5) against independent arithmetic: decimal closed forms of w0, w1;
  every pencil entry against the card's formulas; _fv_m_matrix against
  decimal leading principal minors and dense generalized eigenvalues,
  including scales below the second root where det M > 0 but M is not an
  M-matrix (a last-pivot-only predicate accepts them).
* The bisection's bracket and width, the check's refusals (one group only,
  the Z-matrix guard, the unknown cap, the halvings, no root in the
  bracket), and the decision rule (_dominance_refusal) clause by clause,
  with offsets relative to top on a small-scale slab (f* ~ 0.08 top).
* T2, the wiring in critical_sigma_a on real slabs whose root is returned
  unresolved: the fuel | absorber slab and a small-scale zero_flux slab with
  a looped family, both with the 401-point error estimate inflated (as in
  test_scan_selection.test_positive_needs_flux_above_its_error); the check
  monkeypatched to +-0.9 and +-1.1 _DOM_TOL; spies: called exactly once on
  an unresolved return (grid or walk root), never on a certified grid or
  walk root; a returned double without a recorded class is checked.
* T3, regressions: the r3 verifier's pf2 rows 2, 7 and 65 raise "a root
  lies above", with the FV sigma_a within 1e-5*top of the decimal
  fundamental (the REV-03a4362-01 slab itself is in test_scan_pairs).
* T4, guards: tail2i rows 21, 272, 295 (the largest accepted offsets, the
  scan root's own error) and acawi row 14 (a near pair with a loop) are
  returned as exact doubles, with the check run once and accepting.
* Opt-in (MSRNOISE_DOMINANCE_FULL=1, and the gitignored r3 records under
  00runs/; skipped when absent): all 78 wrong returns of the r3 sets raise
  "a root lies above", the FV sigma_a within 1e-5*top of that verifier's
  FV fundamental.

Independent reference (_dx_*), no msrnoise numerics: exact transfer
matrices in decimal arithmetic (90 digits) for z = (phi, J = D phi', C_1,
..., C_F):
  phi' = J/D,  J' = (f sigma_a - (1 - beta_T) nu_sigma_f) phi - sum_i
  lambda_i C_i,  C_i' = (beta_i nu_sigma_f phi - lambda_i C_i)/u,
one Taylor-series matrix exponential per region (scaled to a norm <= 1/4,
squared back). Reflecting face J = 0, zero_flux face phi = 0, inlet C_i(0)
= H_i C_i(L) with H_i = r exp(-lambda_i tau) (0 for an open inlet). The
inlet rows are solved for C(0) given the left face's state, and the
characteristic function is the right face's J (reflecting) or phi
(zero_flux). Roots by Illinois regula falsi to 1e-45 relative. A root is
identified as the fundamental by its state: positive at every interior
point (1 cm steps) and rising from a zero_flux face, the unique positive
steady state (Krein-Rutman). Self-checked against the closed forms, the
fuel | absorber closed form, test_scan_pairs._xp_char (110 digits, open
inlet) and the full boundary determinant (loops).

Comparison metrics use np.abs(ref).max()-type denominators or the scan's
upper bound top (AGENTS.md).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from msrnoise import flowing
from test_scan_pairs import (_LIMIT_FAMS, _LIMIT_REGS, _LIMIT_ROOT, _LIMIT_U, _spy_check,
                             _xp_char)
from path_probe import readable_dir
from test_scan_selection import _FA, _fa_closed_form, _med, _spy_scan

FULL = os.environ.get('MSRNOISE_DOMINANCE_FULL') == '1'

_PREFIX = 'no positive-fundamental criticality root (1 group): '
_ABOVE = 'a root lies above: the fundamental is not separated'
_BELOW = 'the largest root found lies above the discrete fundamental: not confirmed'
_UNRES = 'the independent check could not be resolved: not confirmed'
_NOT_RESOLVED_CHECK = 'the finite-volume dominance check is not resolved: '
# The card's preregistered tolerance and resolution (pinned against the
# module in test_dominance_constants; the decision tests use these values,
# not the module's, so that a changed constant fails them too).
_TOL, _RES = 1e-4, 2.5e-5


# --------------------------------------------------------------------------
# Slabs
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Slab:
    regs: tuple                     # (x0, x1, D, sigma_a, nu_sigma_f) per region
    fams: tuple = ()                # (beta, lambda) per family
    u: float = 20.
    tau: float | None = None        # loop time; None: open inlet
    r: float = 1.                   # return fraction
    root: int = 0                   # root medium: index of a region
    left: str = 'reflecting'
    right: str = 'reflecting'

    @property
    def length(self) -> float:
        return self.regs[-1][1]

    def regions(self) -> list[dict]:
        return [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, self.u))
                for x0, x1, D, sa, nsf in self.regs]

    def precursors(self) -> list[dict]:
        return [dict(beta=b, **{'lambda': lam}) for b, lam in self.fams]

    def call(self, fn, **kw):
        """fn(root medium, precursors, L, tau, r, regions=, left=, right=)."""
        regions = self.regions()
        return fn(regions[self.root]['medium'], self.precursors(), self.length, self.tau,
                  self.r, regions=regions, left=self.left, right=self.right, **kw)

    @property
    def sa0(self) -> float:
        return self.regs[self.root][3]

    @property
    def top(self) -> float:
        """The scan's upper bound: max nu_sigma_f/sigma_a times 1 + _CRIT_RTOL."""
        return max(nsf/sa for *_, sa, nsf in self.regs if sa > 0)*(1.+flowing._CRIT_RTOL)


def _row(regs, fams, u, tau, r, root, left='reflecting', right='reflecting') -> _Slab:
    return _Slab(tuple(tuple(x) for x in regs), tuple(tuple(x) for x in fams), u, tau, r,
                 root, left, right)


# --------------------------------------------------------------------------
# Independent reference: exact transfer matrices in decimal arithmetic
# --------------------------------------------------------------------------

_DPREC = 90
_DPI = Decimal('3.14159265358979323846264338327950288419716939937510582097494459230781'
               '6406286208998628034825342117067982148086513282306647')


def _d(x) -> Decimal:
    """The exact value of a double (a Decimal passes unchanged)."""
    return x if isinstance(x, Decimal) else Decimal(float(x))


def _dx_mul(a: list, b: list) -> list:
    return [[sum((a[i][k]*b[k][j] for k in range(len(b))), Decimal(0))
             for j in range(len(b[0]))] for i in range(len(a))]


def _dx_vec(a: list, v: list) -> list:
    return [sum((x*y for x, y in zip(row, v)), Decimal(0)) for row in a]


def _dx_expm(M: list) -> list:
    """exp(M): M halved s times to a max row sum <= 1/4, the Taylor series to
    10^-(_DPREC+8), then squared s times."""
    n = len(M)
    norm, s = max(sum(abs(v) for v in row) for row in M), 0
    while norm > Decimal('0.25'):
        norm, s = norm/2, s+1
    X = [[v/(Decimal(2)**s) for v in row] for row in M]
    E = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
    T = [row[:] for row in E]
    tiny, k = Decimal(10)**(-_DPREC-8), 0
    while True:
        k += 1
        T = [[v/k for v in row] for row in _dx_mul(T, X)]
        E = [[e+t for e, t in zip(er, tr)] for er, tr in zip(E, T)]
        if max(abs(v) for row in T for v in row) < tiny:
            break
    for _ in range(s):
        E = _dx_mul(E, E)
    return E


def _dx_gen(slab: _Slab, f: Decimal, D: Decimal, sa: Decimal, nsf: Decimal) -> list:
    """The generator A of z' = A z in one region at the common scale f."""
    fams = [(_d(b), _d(lam)) for b, lam in slab.fams]
    u, n = _d(slab.u), 2+len(fams)
    bt = sum((b for b, _ in fams), Decimal(0))
    A = [[Decimal(0)]*n for _ in range(n)]
    A[0][1] = 1/D
    A[1][0] = f*sa-(1-bt)*nsf
    for i, (b, lam) in enumerate(fams):
        A[1][2+i] = -lam
        A[2+i][0] = b*nsf/u
        A[2+i][2+i] = -lam/u
    return A


def _dx_returns(slab: _Slab) -> list:
    """H_i = r exp(-lambda_i tau) per family; 0 for an open inlet."""
    if slab.tau is None:
        return [Decimal(0)]*len(slab.fams)
    return [_d(slab.r)*(-_d(lam)*_d(slab.tau)).exp() for _, lam in slab.fams]


def _dx_solve(A: list, b: list) -> list:
    """Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [row[:]+[v] for row, v in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        for i in range(c+1, n):
            q = M[i][c]/M[c][c]
            M[i] = [x-q*y for x, y in zip(M[i], M[c])]
    x = [Decimal(0)]*n
    for i in range(n-1, -1, -1):
        x[i] = (M[i][n]-sum((M[i][j]*x[j] for j in range(i+1, n)), Decimal(0)))/M[i][i]
    return x


def _dx_transfer(slab: _Slab, f) -> list:
    n = 2+len(slab.fams)
    T = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
    for x0, x1, D, sa, nsf in slab.regs:
        A = _dx_gen(slab, _d(f), _d(D), _d(sa), _d(nsf))
        h = _d(x1)-_d(x0)
        T = _dx_mul(_dx_expm([[v*h for v in row] for row in A]), T)
    return T


def _dx_start(slab: _Slab, T: list) -> list:
    """z(0): (1, 0) on a reflecting left face, (0, 1) on a zero_flux one, and
    C(0) from the inlet rows C_i(0) - H_i (T z(0))_{C_i} = 0."""
    F = len(slab.fams)
    b = [Decimal(1), Decimal(0)] if slab.left == 'reflecting' else [Decimal(0), Decimal(1)]
    H = _dx_returns(slab)
    if F == 0 or all(h == 0 for h in H):
        return b+[Decimal(0)]*F
    A = [[Decimal(int(i == j))-H[i]*T[2+i][2+j] for j in range(F)] for i in range(F)]
    rhs = [H[i]*(T[2+i][0]*b[0]+T[2+i][1]*b[1]) for i in range(F)]
    return b+_dx_solve(A, rhs)


def _dx_char(slab: _Slab, f) -> Decimal:
    """The right face's J (reflecting) or phi (zero_flux) of the state that
    meets the left face and the inlet: zero at a root f."""
    with localcontext() as ctx:
        ctx.prec = _DPREC
        T = _dx_transfer(slab, f)
        zL = _dx_vec(T, _dx_start(slab, T))
        return +(zL[1] if slab.right == 'reflecting' else zL[0])


def _dx_boundary_det(slab: _Slab, f) -> Decimal:
    """det of the full (2+F) boundary system [left face; inlet rows; right
    face] acting on z(0): an independent assembly of the same conditions."""
    with localcontext() as ctx:
        ctx.prec = _DPREC
        T = _dx_transfer(slab, f)
        n, F = len(T), len(slab.fams)
        H = _dx_returns(slab)
        rows = [[Decimal(int(j == (1 if slab.left == 'reflecting' else 0))) for j in range(n)]]
        rows += [[Decimal(int(j == 2+i))-H[i]*T[2+i][j] for j in range(n)] for i in range(F)]
        rows.append(T[1] if slab.right == 'reflecting' else T[0])
        M = [r[:] for r in rows]
        det = Decimal(1)
        for c in range(n):
            p = max(range(c, n), key=lambda i: abs(M[i][c]))
            if M[p][c] == 0:
                return Decimal(0)
            if p != c:
                M[c], M[p] = M[p], M[c]
                det = -det
            det *= M[c][c]
            for i in range(c+1, n):
                q = M[i][c]/M[c][c]
                M[i] = [x-q*y for x, y in zip(M[i], M[c])]
        return +det


def _dx_root(slab: _Slab, seed: float, rel: str = '1e-45') -> Decimal:
    """The exact root nearest seed: the first bracket seed*(1 -+ 10^-k), k =
    12, ..., 4, with a sign change, then Illinois regula falsi to rel."""
    with localcontext() as ctx:
        ctx.prec = _DPREC
        s, rel = _d(seed), Decimal(rel)
        for k in range(12, 3, -1):
            a, b = s*(1-Decimal(10)**-k), s*(1+Decimal(10)**-k)
            ga, gb = _dx_char(slab, a), _dx_char(slab, b)
            if (ga < 0) != (gb < 0):
                break
        else:
            raise AssertionError(f'no exact root near {seed!r}')
        side = 0
        while b-a > rel*s:
            c = (a*gb-b*ga)/(gb-ga)
            if not a < c < b:
                c = (a+b)/2
            gc = _dx_char(slab, c)
            if gc == 0:
                return c
            if (gc < 0) == (ga < 0):
                a, ga = c, gc
                if side == -1:
                    gb /= 2
                side = -1
            else:
                b, gb = c, gc
                if side == 1:
                    ga /= 2
                side = 1
        return (a+b)/2


def _dx_state(slab: _Slab, f, step: float = 1.) -> tuple[list, list]:
    """(phi, J) of the null state at f: at x = 0 and after every step of at
    most step cm (the last point is x = L)."""
    with localcontext() as ctx:
        ctx.prec = _DPREC
        f = _d(f)
        z = _dx_start(slab, _dx_transfer(slab, f))
        phi, J = [z[0]], [z[1]]
        for x0, x1, D, sa, nsf in slab.regs:
            m = max(1, math.ceil((x1-x0)/step))
            h = (_d(x1)-_d(x0))/m
            E = _dx_expm([[v*h for v in row] for row in _dx_gen(slab, f, _d(D), _d(sa), _d(nsf))])
            for _ in range(m):
                z = _dx_vec(E, z)
                phi.append(z[0])
                J.append(z[1])
        return phi, J


def _dx_positivity(slab: _Slab, f) -> float:
    """min over the interior points of phi/max|phi| (the state oriented by
    its largest |phi|), and of the outward slopes at zero_flux faces
    relative to max|J|: > 0 for the fundamental (the only positive steady
    state), < 0 for a higher mode."""
    phi, J = _dx_state(slab, f)
    top = max(phi, key=abs)
    s = 1 if top > 0 else -1
    lo = 1 if slab.left == 'zero_flux' else 0
    hi = len(phi)-1 if slab.right == 'zero_flux' else len(phi)
    out = min(v/top for v in phi[lo:hi])
    jmax = max(abs(v) for v in J)
    if slab.left == 'zero_flux':
        out = min(out, s*J[0]/jmax)
    if slab.right == 'zero_flux':
        out = min(out, -s*J[-1]/jmax)
    return float(out)


def _dx_fundamental(slab: _Slab, seed: float) -> float:
    """The exact fundamental near seed, as a float, after checking that its
    state is positive."""
    f = _dx_root(slab, seed)
    pos = _dx_positivity(slab, f)
    assert pos > 0., (slab, seed, float(f), pos)
    return float(f)


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------

_FA_SLAB = _Slab(((0., _FA['a'], _FA['Df'], _FA['saf'], _FA['nsf']),
                  (_FA['a'], _FA['a']+_FA['d'], _FA['Da'], _FA['saa'], 0.)))
_LIMIT = _row(_LIMIT_REGS, _LIMIT_FAMS, _LIMIT_U, None, 1., _LIMIT_ROOT)
_SHIPPED_FAM = ((.0064, .0784),)

# The small-scale slab: fuel | strong absorber, reflecting | zero_flux, one
# family (beta 0.02) on a loop (tau = 2 s, r = 0.5). f* = 0.0953 = 0.079*top.
_ZSP = _Slab(((0., 9.4, 1., .01, .012), (9.4, 29.4, .5, .5, 0.)), ((.02, .0784),), 20., 2., .5,
             0, 'reflecting', 'zero_flux')

# The r3 verifier's rows (TASK-20261002-01 P2 r3, <set>_cfg.json, copied as
# literals): (slab, the sigma_a critical_sigma_a returned at 42e7257 and at
# b57263d (tail2i, acawi; for pf2 its common scale f), the exact
# fundamental's scale to 12 digits as the decimal seed).
_TAIL2I = {
    21: (_row([(0.0, 249.45073133505952, 1.6449317876953833, 0.006127835188456113,
                0.005675260521854017),
               (249.45073133505952, 583.0068263661339, 1.753065776715549, 0.014264952610432329,
                0.0),
               (583.0068263661339, 632.4204438009608, 0.6703256647658014, 0.004125973872523686,
                0.004716635575172404)],
              [(0.001, 0.14216953033071417)], 5., 2.3411390783566577, 0.6390644323755328, 1),
         0.01430919109346922, 1.003092398425),
    272: (_row([(0.0, 148.53908400410216, 1.0930365706581022, 0.0009061955404407263,
                 0.0004259105690856658),
                (148.53908400410216, 320.4303757893748, 1.7095764565891305, 0.0670123005369051,
                 0.0),
                (320.4303757893748, 523.2025192877554, 0.66607805483845, 0.00426571013695737,
                 0.004541127399950337)],
               [(4e-05, 0.08339312946146997), (4e-05, 0.04431557930316516),
                (4e-05, 0.045785667415126005)], 5., 0.0, 1.0, 2),
          0.00450167940526917, 1.055312359645),
    295: (_row([(0.0, 272.8051805495596, 0.6685401358503715, 0.001013008058253646,
                 0.0005608840423551833),
                (272.8051805495596, 486.19633995859806, 1.5053640354958502, 0.02179530051508353,
                 0.0),
                (486.19633995859806, 589.9347606166053, 0.9295576036992035, 0.006961684135945314,
                 0.008572089423283203)],
               [(0.02, 0.05373727156864117)], 100., 17.698878781206965, 0.3760569641382119, 2),
          0.008210526209391797, 1.179397228852),
}
# acawi row 14: A | absorber | C | absorber | A (the weak-coupling mirror),
# beta 0.0064, lambda 3 /s, u = 5 cm/s, loop tau = 8 s, r = 0.9. The exact
# fundamental 1.1771112544 and mode 1 1.1771103059 are 8.1e-7 apart.
_ACAWI14 = (_row([(0.0, 100.0, 1.0, 0.01, 0.012), (100.0, 153.66563145999496, 1.0, 0.05, 0.0),
                  (153.66563145999496, 263.665631459995, 1.0, 0.01, 0.012),
                  (263.665631459995, 317.3312629199899, 1.0, 0.05, 0.0),
                  (317.3312629199899, 417.3312629199899, 1.0, 0.01, 0.012)],
                 [(0.0064, 3.0)], 5., 8.0, 0.9, 0),
            0.011771112543833624, 1.177111254383)
_PF2 = {
    2: (_row([(0.0, 90.33375299385895, 1.0, 0.01, 0.01120211087767621),
              (90.33375299385895, 122.72482935432981, 1.0, 0.1, 0.0),
              (122.72482935432981, 374.6952375894857, 2.0, 0.01, 0.01120211087767621),
              (374.6952375894857, 467.5095353043992, 1.0, 0.1, 0.0),
              (467.5095353043992, 515.373767217803, 0.5, 0.01, 0.01120211087767621)],
             [(0.0004, 0.0124)], 100., None, 1., 3),
        1.0691939990605048, 1.091459382218),
    7: (_row([(0.0, 142.07990321856352, 1.0, 0.005, 0.006192524885464186),
              (142.07990321856352, 253.2233020376513, 2.0, 0.05, 0.0),
              (253.2233020376513, 651.7296520163861, 2.0, 0.005, 0.006192524885464186),
              (651.7296520163861, 845.672489608166, 2.0, 0.05, 0.0),
              (845.672489608166, 961.3673734506403, 2.0, 0.005, 0.006192524885464186)],
             [(0.001, 0.0124)], 500., None, 1., 4),
        1.1704436479374367, 1.213784215964),
    65: (_row([(0.0, 138.6082123710396, 1.3, 0.01, 0.01144726573875843),
               (138.6082123710396, 213.02204360893475, 2.0, 0.05, 0.0),
               (213.02204360893475, 554.5651033992397, 2.0, 0.01, 0.01144726573875843),
               (554.5651033992397, 727.4208801317745, 2.0, 0.05, 0.0),
               (727.4208801317745, 773.2396657774565, 0.5, 0.01, 0.01144726573875843)],
              [(0.0001, 0.08)], 500., None, 1., 1),
         1.0895450178356223, 1.128812974308),
}


def _closed_flat(slab: _Slab) -> Decimal:
    (_, _, _, sa, nsf), = slab.regs
    return _d(nsf)/_d(sa)


def _closed_bare(slab: _Slab) -> Decimal:
    """(nu_sigma_f - D B^2)/sigma_a, B = pi/L (both faces zero_flux) or
    pi/(2L) (one)."""
    (_, L, D, sa, nsf), = slab.regs
    with localcontext() as ctx:
        ctx.prec = _DPREC
        n = (slab.left == 'zero_flux')+(slab.right == 'zero_flux')
        B = _DPI/_d(L)/(1 if n == 2 else 2)
        return (_d(nsf)-_d(D)*B*B)/_d(sa)


# T1 truth cases: name -> (slab, truth kind, decimal seed or None). The
# level is 1 everywhere (one halving resolves; pinned in the test).
_T1 = {
    # closed forms
    'flat-open': (_Slab(((0., 150., 1.3, .01, .012),)), 'flat', None),
    'flat-loop': (_Slab(((0., 150., 1.3, .01, .012),), ((.0064, .0784), (.02, 3.)), 20., 0., 1.),
                  'flat', None),
    'zf-zf': (_Slab(((0., 34., 1.3, .01, .012),), (), 20., None, 1., 0, 'zero_flux', 'zero_flux'),
              'bare', None),
    'r-zf': (_Slab(((0., 100., 1.3, .01, .012),), (), 20., None, 1., 0, 'reflecting', 'zero_flux'),
             'bare', None),
    'zf-r': (_Slab(((0., 100., 1.3, .01, .012),), (), 20., None, 1., 0, 'zero_flux', 'reflecting'),
             'bare', None),
    'fuel-absorber': (_FA_SLAB, 'fa', None),
    # decimal transfer matrices
    'shipped-open': (_Slab(((0., 100., 1., .01, .01),), _SHIPPED_FAM), 'decimal', 0.9947018414),
    'rev-03a4362-01': (_LIMIT, 'decimal', 1.1562862524),
    'two-region-loop': (_Slab(((0., 120., 1.3, .01, .012), (120., 200., .7, .002, 0.)),
                              _SHIPPED_FAM, 20., 5., .9), 'decimal', 1.181201692214),
    'zf-zf-family': (_Slab(((0., 100., 1.3, .01, .012),), _SHIPPED_FAM, 20., None, 1., 0,
                           'zero_flux', 'zero_flux'), 'decimal', 1.065122865532),
    'zf-two-region-family': (_Slab(((0., 80., 1.3, .01, .012), (80., 130., .7, .004, 0.)),
                                   _SHIPPED_FAM, 20., None, 1., 0, 'zero_flux', 'reflecting'),
                             'decimal', 1.066400797118),
    'small-scale-loop': (_ZSP, 'decimal', 0.09528420280),
    'tail2i-21': (_TAIL2I[21][0], 'decimal', _TAIL2I[21][2]),
}


def _truth(name: str) -> float:
    slab, kind, seed = _T1[name]
    if kind == 'flat':
        return float(_closed_flat(slab))
    if kind == 'bare':
        return float(_closed_bare(slab))
    if kind == 'fa':
        return _fa_closed_form()[0]
    return _dx_fundamental(slab, seed)


def _card_unknowns(slab: _Slab, levels: int) -> int:
    """Unknowns of the card's mesh at level k: m_r = max(4, ceil(_DOM_NODES
    l_r/L), ceil(_DOM_PER_LD l_r sqrt(top sigma_a,r/D_r))) intervals (the
    last term where sigma_a,r > 0), every interval halved k times; (1 + F)
    unknowns per node, less one per zero_flux face."""
    top, L = slab.top, slab.length
    m = 0
    for x0, x1, D, sa, _ in slab.regs:
        span = x1-x0
        mr = max(4, math.ceil(400*span/L))
        if sa > 0:
            mr = max(mr, math.ceil(8.0*span*math.sqrt(top*sa/D)))
        m += mr*2**levels
    faces = (slab.left == 'zero_flux')+(slab.right == 'zero_flux')
    return (1+len(slab.fams))*(m+1)-faces


# ==========================================================================
# The decimal reference
# ==========================================================================

def test_decimal_reference_self_checks():
    # Closed forms (measured agreement: exact at 90 digits).
    for name in ('flat-open', 'flat-loop', 'zf-zf', 'r-zf', 'zf-r'):
        slab, kind, _ = _T1[name]
        want = _closed_flat(slab) if kind == 'flat' else _closed_bare(slab)
        got = _dx_root(slab, float(want)*(1.+1e-13))
        assert abs(got/want-1) <= Decimal('1e-35'), (name, got, want)
        assert _dx_positivity(slab, got) > 0.
    # fuel | absorber: the closed form of test_scan_selection (brentq, 1e-15)
    # and its flux minimum cos(B a)/cosh(kappa d) (measured: equal as
    # doubles, and 1.5e-14 relative).
    f_cf, ratio = _fa_closed_form()
    f = _dx_root(_FA_SLAB, f_cf)
    assert abs(float(f)/f_cf-1.) <= 1e-14, (f, f_cf)
    phi, _ = _dx_state(_FA_SLAB, f)
    assert abs(float(min(phi)/max(phi))/ratio-1.) <= 1e-12
    # test_scan_pairs._xp_char (110 digits, its own Taylor exponential) on the
    # REV-03a4362-01 slab with its family, open inlet, with the inputs read
    # as _xp_char reads them (the shortest decimal repr of each double; the
    # exact binary values differ by ~1e-17, which this stiff slab amplifies
    # to ~1e-14 in J(L)); measured <= 2.1e-78 relative.
    def rep(x):
        return Decimal(repr(float(x)))
    dec = _Slab(tuple(tuple(rep(v) for v in g) for g in _LIMIT_REGS),
                tuple(tuple(rep(v) for v in q) for q in _LIMIT_FAMS), rep(_LIMIT_U))
    for f in (1.10, 1.1562862524, 1.19):
        a, b = _dx_char(dec, rep(f)), _xp_char(_LIMIT_REGS, _LIMIT_FAMS, _LIMIT_U, f)
        assert abs(a-b) <= Decimal('1e-75')*abs(b), (f, a, b)
    # Loops: r = 0 is an open inlet exactly; the full boundary determinant
    # vanishes at the root of the eliminated characteristic function, and
    # changes sign there (measured |det(f*)| / |det(f*(1 -+ 1e-9))| <=
    # 1.5e-57).
    loop = _T1['two-region-loop'][0]
    open_ = _Slab(loop.regs, loop.fams, loop.u, None)
    for f in (1.0, 1.18):
        assert _dx_char(_Slab(loop.regs, loop.fams, loop.u, 5., 0.), f) == _dx_char(open_, f)
    for slab, seed in ((loop, 1.181201692214), (_TAIL2I[295][0], _TAIL2I[295][2]),
                       (_ZSP, 0.09528420280)):
        x = _dx_root(slab, seed)
        with localcontext() as ctx:
            ctx.prec = _DPREC
            lo, at, hi = (_dx_boundary_det(slab, x*(1+s)) for s in (Decimal('-1e-9'), 0,
                                                                     Decimal('1e-9')))
        assert (lo < 0) != (hi < 0) and abs(at) <= Decimal('1e-30')*min(abs(lo), abs(hi)), \
            (slab, lo, at, hi)
        # the loop matters: no root of the open-inlet slab within 5e-5
        # (relative; its FV root lies 1.2e-3, 1.2e-4 and 1.5e-3 below)
        op = _Slab(slab.regs, slab.fams, slab.u, None, 1., slab.root, slab.left, slab.right)
        assert (_dx_char(op, x*(1-Decimal('5e-5'))) < 0) == (_dx_char(op, x*(1+Decimal('5e-5'))) < 0)


# ==========================================================================
# Constants (the card's preregistered values)
# ==========================================================================

def test_dominance_constants():
    assert flowing._DOM_TOL == 1e-4
    assert flowing._DOM_RES == 2.5e-5
    assert flowing._DOM_NODES == 400
    assert flowing._DOM_PER_LD == 8.0
    assert flowing._DOM_HALVINGS == 3
    assert flowing._DOM_MAX_UNKNOWNS == 200000
    assert flowing._DOM_BISECT_RTOL == 1e-12
    # the walk's final cell, quoted by the "above" message
    assert f'{flowing._SCAN_CELL/flowing._SCAN_REFINE**3:.1e}' == '5.9e-06'


# ==========================================================================
# T1: accuracy against closed forms and decimal truths
# ==========================================================================

@pytest.mark.parametrize('name', list(_T1))
def test_fv_perron_scale_accuracy_and_spec(name):
    slab = _T1[name][0]
    res = slab.call(flowing._fv_perron_scale_1g)
    top, e, fR = res['top'], res['mesh_difference'], res['scale']
    f_true = _truth(name)
    # The card's gate G6 (measured |f_R - f_true| <= 2.3e-8*top and <= 0.002 e
    # on every case; f_k alone is 0.333 e off, the first-order value 0.67 e).
    err = abs(fR-f_true)
    assert err <= 2e-6*top, (name, fR, f_true, err/top)
    assert err <= 0.2*e*top+1e-11*top, (name, fR, f_true, err/top, e)
    # The returned dict, as specified: top is the scan's upper bound; level
    # 1 resolves (e <= _DOM_RES; measured e <= 1.45e-5); f_R is the
    # Richardson value of the last two levels and e their difference
    # relative to top; the unknowns are those of the card's mesh.
    assert top == slab.top
    assert res['levels'] == 1 and len(res['scales']) == 2
    s = res['scales']
    assert fR == (4.*s[-1]-s[-2])/3.
    assert e == abs(s[-1]-s[-2])/top and e <= _RES
    assert res['unknowns'] == _card_unknowns(slab, 1)


def test_accuracy_cases_cover_the_extrapolation():
    # At least one truth case has e >= 3e-6*top, so that f_k alone (0.33 e
    # off), first-order extrapolation (0.67 e) or no halving (e = 0, f_0 off
    # by 1.3 e) fail the 0.2 e gate by a margin (card T1; measured e =
    # 3.6e-6 on zf-zf, 3.5e-6 on rev-03a4362-01, 1.45e-5 on tail2i-21). On
    # the small-scale slabs e/f_R exceeds _DOM_RES while e/top does not:
    # there an e relative to f_R needs another level.
    es = {n: _T1[n][0].call(flowing._fv_perron_scale_1g) for n in
          ('zf-zf', 'rev-03a4362-01', 'tail2i-21', 'small-scale-loop')}
    assert min(r['mesh_difference'] for r in es.values()) >= 3e-6
    for n in ('zf-zf', 'small-scale-loop'):
        r = es[n]
        assert r['scale'] < 0.1*r['top']
        assert r['mesh_difference'] <= _RES < r['mesh_difference']*r['top']/r['scale']


def test_near_pair_accuracy_record():
    # acawi row 14: the exact fundamental 1.1771112544 and mode 1
    # 1.1771103059 are 8.1e-7 apart, below the discretization error at levels
    # 0 and 1 (e = 1.96e-6). There the level errors are not yet second order
    # (measured -3.41e-6, -1.45e-6, -5.79e-7, -1.45e-7 of top at levels 0-3:
    # ratios 2.4, 2.5, 4.0), and f_R lies 7.9e-7*top = 0.40 e below the
    # fundamental: outside the 0.2 e rule of the T1 cases, within e and
    # 2e-6*top, and far inside _DOM_TOL. (The check accepts the scan root.)
    slab, _, seed = _ACAWI14
    res = slab.call(flowing._fv_perron_scale_1g)
    f_true = _dx_fundamental(slab, seed)
    err = abs(res['scale']-f_true)
    assert err <= 2e-6*res['top'] and err <= res['mesh_difference']*res['top'], \
        (res['scale'], f_true, err/res['top'], res['mesh_difference'])
    if FULL:
        # Under refinement the pencil's Perron root converges to the
        # fundamental, second order once below the split (levels 3-4:
        # Richardson error measured 6e-13 of top).
        reg, betas, chis, counts0 = _pencil_inputs(slab)
        fs = []
        for k in (3, 4):
            K, S = flowing._fv_pencil(reg, slab.precursors(), betas, chis, slab.tau, slab.r,
                                      [m*2**k for m in counts0])
            fs.append(flowing._fv_perron_root(K, S, slab.top))
        assert abs((4.*fs[1]-fs[0])/3.-f_true) <= 1e-10*slab.top


# ==========================================================================
# The precursor weights and the pencil's entries
# ==========================================================================

def _dx_weights(a: float) -> tuple[Decimal, Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = 60
        a = _d(a)
        e = (-a).exp()
        return e, (1-e-a*e)/(a*a), (a-1+e)/(a*a)


def test_precursor_weights_against_decimal_closed_forms():
    # The exact integral of C' = (s(x) - lambda C)/u across one interval for
    # a source s linear on it: w0 (upstream node) and w1 (downstream node),
    # both branches (series below a = 1e-3), relative error <= 1e-12
    # (measured <= 1.9e-13, near the branch point).
    a = np.array([1e-9, 3e-7, 2e-5, 9.99e-4, np.nextafter(1e-3, 0.), 1e-3, 1.0001e-3, 2e-3,
                  .03, .37, 1., 4.2, 11., 47.])
    e, w0, w1 = flowing._fv_weights(a)
    for k, x in enumerate(a):
        de, d0, d1 = _dx_weights(float(x))
        assert abs(e[k]-float(de)) <= 1e-15*float(de)
        assert abs(w0[k]/float(d0)-1.) <= 1e-12, (x, w0[k], d0)
        assert abs(w1[k]/float(d1)-1.) <= 1e-12, (x, w1[k], d1)
        assert 0. < w0[k] < w1[k]               # the downstream node weighs more
    # the series limit: w0 = w1 = 1/2 at a -> 0
    assert abs(w0[0]-.5) <= 1e-9 and abs(w1[0]-.5) <= 1e-9


def _pencil_inputs(slab: _Slab):
    regions = slab.regions()
    reg = flowing._region_tables(regions, slab.length, 1, regions[slab.root]['medium'])
    betas, chis = flowing._precursor_arrays(slab.precursors(), 1)
    return reg, betas, chis, flowing._fv_counts(reg, slab.length, slab.top)


# Two regions with different D, sigma_a, nu_sigma_f; a slow family (a <
# 1e-3: the series) and a fast one (a ~ 1: the closed form); a loop with r
# < 1; a zero_flux right face.
_SPEC = _Slab(((0., 6., 1.3, .011, .012), (6., 10., .7, .05, .003)),
              ((.004, .0784), (.002, 100.)), 200., 1.9, .55, 0, 'reflecting', 'zero_flux')


@pytest.mark.parametrize('right', ['zero_flux', 'reflecting'])
def test_pencil_entries_match_the_card(right):
    # Every entry of (K, S) against the card's formulas, assembled here with
    # decimal weights: unknowns per node k = 0..N interleaved (phi_k, C_1,k,
    # C_2,k); flux row k: 3-point -(D phi')' with interval D, -(1 -
    # beta_T)(nu_sigma_f V)_k phi_k, -lambda_i V_k C_i,k, and S = (sigma_a
    # V)_k on the diagonal, lumped volumes (w V)_k = (w_{k-1} h_{k-1} + w_k
    # h_k)/2; row of C_i,k+1: C_i,k+1 - e^{-a} C_i,k - (beta_i nu_sigma_f,k
    # h_k/u)(w0 phi_k + w1 phi_k+1), a = lambda_i h_k/u; row of C_i,0: C_i,0 -
    # H_i C_i,N, H_i = r exp(-lambda_i tau); a zero_flux face removes its
    # node's phi (row and column).
    slab = _Slab(_SPEC.regs, _SPEC.fams, _SPEC.u, _SPEC.tau, _SPEC.r, 0, 'reflecting', right)
    reg, betas, chis, _ = _pencil_inputs(slab)
    counts = [3, 2]
    K, S = flowing._fv_pencil(reg, slab.precursors(), betas, chis, slab.tau, slab.r, counts,
                              (slab.left, slab.right))
    K, S = np.asarray(K.todense()), np.asarray(S.todense())
    xs = np.concatenate([np.linspace(0., 6., 4), np.linspace(6., 10., 3)[1:]])
    h = np.diff(xs)
    reg_of = [0, 0, 0, 1, 1]
    D, sa, nsf = (np.array([slab.regs[g][j] for g in reg_of]) for j in (2, 3, 4))
    N, F = h.size, len(slab.fams)
    nb = 1+F
    W = np.zeros((nb*(N+1), nb*(N+1)))
    Sw = np.zeros_like(W)

    def vol(w):
        v = np.zeros(N+1)
        v[:-1] += w*h/2
        v[1:] += w*h/2
        return v

    V, Vsa, Vnsf = vol(np.ones(N)), vol(sa), vol(nsf)
    bt = sum(b for b, _ in slab.fams)
    for k in range(N+1):
        p = nb*k
        Sw[p, p] = Vsa[k]
        W[p, p] -= (1.-bt)*Vnsf[k]
        for j in (k-1, k):                       # the intervals at node k
            if 0 <= j < N:
                other = nb*(j+1) if j == k else nb*j     # the interval's other node
                W[p, p] += D[j]/h[j]
                W[p, other] -= D[j]/h[j]
        for i, (_, lam) in enumerate(slab.fams):
            W[p, p+1+i] -= lam*V[k]
    for i, (beta, lam) in enumerate(slab.fams):
        H = slab.r*math.exp(-lam*slab.tau)
        W[1+i, 1+i] += 1.
        W[1+i, nb*N+1+i] -= H
        for k in range(N):
            ew, w0, w1 = (float(v) for v in _dx_weights(lam*h[k]/slab.u))
            g = beta*nsf[k]*h[k]/slab.u
            row = nb*(k+1)+1+i
            W[row, row] += 1.
            W[row, nb*k+1+i] -= ew
            W[row, nb*k] -= g*w0
            W[row, nb*(k+1)] -= g*w1
    keep = np.ones(nb*(N+1), dtype=bool)
    if right == 'zero_flux':
        keep[nb*N] = False
    W, Sw = W[np.ix_(keep, keep)], Sw[np.ix_(keep, keep)]
    assert K.shape == W.shape == S.shape
    # premise: both branches of the weights occur (slow a < 1e-3 < fast a)
    a = [lam*h.min()/slab.u for _, lam in slab.fams] + [lam*h.max()/slab.u for _, lam in slab.fams]
    assert min(a) < 1e-3 < max(a)
    # entry by entry, relative to the entry (zero where the card has none;
    # measured <= 5.3e-15)
    bad = np.argwhere(np.abs(K-W) > 1e-12*np.abs(W))
    assert bad.size == 0, [(tuple(b), K[tuple(b)], W[tuple(b)]) for b in bad]
    assert np.all(np.abs(S-Sw) <= 1e-15*np.abs(Sw))
    off = K-np.diag(np.diag(K))
    assert off.max() <= 0.                       # a Z-matrix
    assert np.all(np.diag(S) >= 0.) and np.count_nonzero(S-np.diag(np.diag(S))) == 0


# ==========================================================================
# T5: the M-matrix predicate
# ==========================================================================

# Small pencils (<= 40 unknowns): one region; two regions with a loop corner
# (C_i,0 - H C_i,N couples the first and last nodes); two families, a loop
# and a zero_flux face; two zero_flux faces, open inlet.
_T5 = {
    'one-region': (_Slab(((0., 60., 1.3, .01, .012),), _SHIPPED_FAM), [6]),
    'loop-corner': (_Slab(((0., 50., 1.3, .01, .012), (50., 80., .7, .05, 0.)), _SHIPPED_FAM,
                          20., 3., .9), [5, 4]),
    'zf-loop-2fam': (_Slab(((0., 50., 1.3, .01, .012), (50., 80., .7, .05, 0.)),
                           ((.0064, .0784), (.02, 3.)), 2., 3., .9, 0, 'reflecting', 'zero_flux'),
                     [4, 3]),
    'zf-zf': (_Slab(((0., 40., 1.3, .01, .012),), ((.01, .5),), 5., None, 1., 0,
                    'zero_flux', 'zero_flux'), [8]),
}


def _dx_pivots(M: np.ndarray) -> list:
    """Pivots of the LU factorization without pivoting, in decimal from the
    exact double entries (ratios of consecutive leading principal minors);
    None from the first zero pivot on."""
    with localcontext() as ctx:
        ctx.prec = 60
        A = [[_d(x) for x in row] for row in M]
        n, out = len(A), []
        for k in range(n):
            p = A[k][k]
            out.append(p)
            if p == 0:
                return out+[None]*(n-k-1)
            for i in range(k+1, n):
                if A[i][k] != 0:
                    q = A[i][k]/p
                    A[i] = [a-q*b for a, b in zip(A[i], A[k])]
        return out


def _real_roots(K: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Real finite generalized eigenvalues f of (K + f S) v = 0, largest first
    (dense QZ)."""
    al, be = sla.eig(-K, S, right=False, homogeneous_eigvals=True)
    fin = np.abs(be) > 1e-12*np.abs(al)
    lam = al[fin]/be[fin]
    return np.sort(lam[np.abs(lam.imag) <= 1e-9*np.abs(lam)].real)[::-1]


@pytest.mark.parametrize('name', list(_T5))
def test_m_matrix_predicate_against_minors_and_dense_root(name):
    slab, counts = _T5[name]
    reg, betas, chis, _ = _pencil_inputs(slab)
    Ks, Ss = flowing._fv_pencil(reg, slab.precursors(), betas, chis, slab.tau, slab.r, counts,
                                (slab.left, slab.right))
    K, S = np.asarray(Ks.todense()), np.asarray(Ss.todense())
    assert K.shape[0] <= 40
    roots = _real_roots(K, S)
    fd, f2 = roots[0], roots[1]
    assert 0. < fd and f2 < fd
    # Perron: the largest real root is the switch point of the predicate.
    assert flowing._fv_m_matrix(Ks, Ss, fd*(1.+1e-6)) is True
    assert flowing._fv_m_matrix(Ks, Ss, fd*(1.-1e-6)) is False
    # On a grid away from fd: the predicate equals "every leading principal
    # minor > 0" (decimal) and the sign of f - fd.
    last_only = []
    for f in np.linspace(min(0., f2-.3*fd), 1.3*fd, 131):
        if abs(f/fd-1.) < 1e-3:
            continue
        piv = _dx_pivots(K+f*S)
        if None in piv or min(abs(p) for p in piv) < Decimal('1e-9')*_d(np.abs(K).max()):
            continue
        minors = all(p > 0 for p in piv)
        got = flowing._fv_m_matrix(Ks, Ss, f)
        assert got is minors and got is bool(f > fd), (name, f, fd, got, minors)
        if f < f2 and piv[-1] > 0 and not minors:
            # det M(f) > 0 can hold below the second root (an even count of
            # negative pivots), with the last pivot positive: M(f) is not
            # an M-matrix, and a last-pivot-only predicate would accept it
            last_only.append(f)
    assert last_only, name


def test_m_matrix_predicate_permutation_and_singular():
    # A zero leading pivot makes SuperLU exchange rows (perm_r not the
    # identity): False, whatever the pivots after the exchange (here 1, 1:
    # a test of U's diagonal alone would accept [[0, 1], [1, 1]]).
    K = sp.csc_matrix(np.array([[0., 1.], [1., 1.]]))
    Z = sp.csc_matrix((2, 2))
    assert flowing._fv_m_matrix(K, Z, 0.) is False
    # An exactly singular Z-matrix (RuntimeError in SuperLU): False.
    K = sp.csc_matrix(np.array([[1., -1.], [-1., 1.]]))
    assert flowing._fv_m_matrix(K, Z, 0.) is False
    # The diagonal S enters as f*S.
    S = sp.csc_matrix(np.eye(2))
    assert flowing._fv_m_matrix(K, S, 1e-9) is True and flowing._fv_m_matrix(K, S, -1e-9) is False


# ==========================================================================
# The bisection (_fv_perron_root)
# ==========================================================================

def _fake_predicate(monkeypatch, switch: float, calls: list):
    def fake(K, S, f):
        calls.append(float(f))
        return bool(f > switch)
    monkeypatch.setattr(flowing, '_fv_m_matrix', fake)


@pytest.mark.parametrize('switch', [0.7123456789, 1.00005])
def test_perron_bisection_bracket_and_width(monkeypatch, switch):
    # Bisection over [0, top*(1 + _DOM_TOL)] to a width <= _DOM_BISECT_RTOL*
    # top; the midpoint of the last bracket is within half that width of the
    # switch point. A switch in (top, top*(1 + _DOM_TOL)] is found.
    calls: list = []
    _fake_predicate(monkeypatch, switch, calls)
    top = 1.
    f = flowing._fv_perron_root(None, None, top)
    assert calls[:2] == [0., top*(1.+_TOL)]
    assert abs(f-switch) <= 0.5*flowing._DOM_BISECT_RTOL*top*(1.+1e-9), (f, switch)
    assert len(calls) <= 2+math.ceil(math.log2((1.+1e-4)/1e-12))


@pytest.mark.parametrize('switch', [-1., 1.0002])
def test_perron_bisection_without_root_in_bracket(monkeypatch, switch):
    # True at 0 (switch below 0) or False at the upper end (above
    # top*(1 + _DOM_TOL)): no discrete root in the bracket, None.
    calls: list = []
    _fake_predicate(monkeypatch, switch, calls)
    assert flowing._fv_perron_root(None, None, 1.) is None
    assert len(calls) <= 2


def test_perron_root_just_above_top_on_a_real_pencil():
    # The fuel | absorber pencil at level 0: its Perron root f_h, then the
    # same pencil with top set 5e-5 below f_h: the root is still found (the
    # bracket ends at top*(1 + _DOM_TOL)), to the bisection width.
    reg, betas, chis, counts0 = _pencil_inputs(_FA_SLAB)
    K, S = flowing._fv_pencil(reg, [], betas, chis, None, 1., counts0)
    fh = flowing._fv_perron_root(K, S, _FA_SLAB.top)
    top = fh*(1.-5e-5)
    f = flowing._fv_perron_root(K, S, top)
    assert f is not None and abs(f-fh) <= 1e-10*top, (f, fh)


# ==========================================================================
# _fv_perron_scale_1g: refusals and levels
# ==========================================================================

def test_check_refuses_more_than_one_group():
    med = dict(D=[1.4, .4], v=[1e7, 2.2e5], sigma_a=[.002, .03], nu_sigma_f=[.001, .035],
               u=20., chi_prompt=[1., 0.], scatter=[[0., 0.], [.02, 0.]])
    with pytest.raises(ValueError, match='1-group only'):
        flowing._fv_perron_scale_1g(med, [], 100., None, 1.)


@pytest.mark.parametrize('fam', [(-1e-3, .08), (.0064, -.05)], ids=['negative-beta',
                                                                    'negative-lambda'])
def test_check_z_matrix_guard(fam, monkeypatch):
    # A negative beta (or decay constant, open inlet) makes a positive
    # off-diagonal entry: the pencil is not a Z-matrix, the M-matrix
    # criterion does not apply, and the check is not resolved (it never
    # decides by the predicate). Since TASK-20261123-02 P1 (N6) the check
    # validates its precursors first, as critical_sigma_a does, so such data
    # is refused before any pencil is built; the guard stays behind that
    # validation and is reached here with the precursor check stubbed out.
    slab = _Slab(((0., 100., 1.3, .01, .012),), (fam,))
    with pytest.raises(ValueError) as ei:
        slab.call(flowing._fv_perron_scale_1g)
    assert str(ei.value) == 'finite nonnegative beta and positive lambda required'
    monkeypatch.setattr(flowing, 'check_precursors', lambda precursors: None)
    with pytest.raises(ValueError) as ei:
        slab.call(flowing._fv_perron_scale_1g)
    msg = str(ei.value)
    assert msg.startswith(_NOT_RESOLVED_CHECK) and 'is not a Z-matrix' in msg, msg


def test_check_refuses_fissile_region_without_absorption():
    slab = _Slab(((0., 50., 1.3, .01, .012), (50., 80., 1., 0., .002)))
    with pytest.raises(ValueError, match='fissile without absorption'):
        slab.call(flowing._fv_perron_scale_1g)


@pytest.mark.parametrize('cap,level', [(300, 0), (500, 1)])
def test_check_unknown_cap(monkeypatch, cap, level):
    # The fuel | absorber mesh has 402 unknowns at level 0 and 803 at level 1.
    assert _card_unknowns(_FA_SLAB, 0) == 402 and _card_unknowns(_FA_SLAB, 1) == 803
    monkeypatch.setattr(flowing, '_DOM_MAX_UNKNOWNS', cap)
    with pytest.raises(ValueError) as ei:
        _FA_SLAB.call(flowing._fv_perron_scale_1g)
    msg = str(ei.value)
    assert msg.startswith(_NOT_RESOLVED_CHECK)
    assert f'its level-{level} mesh needs {_card_unknowns(_FA_SLAB, level)} unknowns, above ' \
           f'the cap of {cap}' in msg, msg


def _spy_levels(monkeypatch) -> list:
    """The interval counts of every pencil the check assembles."""
    seen: list = []
    orig = flowing._fv_pencil

    def spy(reg, precursors, betas, chis, loop_time_s, return_fraction, counts, *a, **k):
        seen.append(list(counts))
        return orig(reg, precursors, betas, chis, loop_time_s, return_fraction, counts, *a, **k)
    monkeypatch.setattr(flowing, '_fv_pencil', spy)
    return seen


def test_check_unresolved_after_three_halvings(monkeypatch):
    # With no level resolved, levels 0..3 (_DOM_HALVINGS) are computed, each
    # halving every interval, and the check is not resolved.
    seen = _spy_levels(monkeypatch)
    monkeypatch.setattr(flowing, '_DOM_RES', 1e-300)
    with pytest.raises(ValueError) as ei:
        _FA_SLAB.call(flowing._fv_perron_scale_1g)
    msg = str(ei.value)
    assert msg.startswith(_NOT_RESOLVED_CHECK) and 'after 3 halvings' in msg, msg
    c0 = seen[0]
    assert seen == [[m*2**k for m in c0] for k in range(4)], seen


def test_check_second_level(monkeypatch):
    # With _DOM_RES between the level-2 and level-1 mesh differences (fuel |
    # absorber: 5.4e-7 and 2.2e-6), the check uses level 2: f_R = (4 f_2 -
    # f_1)/3, still accurate (measured 8.2e-11*top off the closed form).
    seen = _spy_levels(monkeypatch)
    monkeypatch.setattr(flowing, '_DOM_RES', 1e-6)
    res = _FA_SLAB.call(flowing._fv_perron_scale_1g)
    s = res['scales']
    assert res['levels'] == 2 and len(s) == 3 and len(seen) == 3
    assert res['scale'] == (4.*s[2]-s[1])/3.
    assert res['mesh_difference'] == abs(s[2]-s[1])/res['top']
    assert abs(s[1]-s[0])/res['top'] > 1e-6 >= res['mesh_difference']
    assert res['unknowns'] == _card_unknowns(_FA_SLAB, 2)
    f_true = _fa_closed_form()[0]
    assert abs(res['scale']-f_true) <= 0.2*res['mesh_difference']*res['top']


def test_check_no_root_in_bracket(monkeypatch):
    monkeypatch.setattr(flowing, '_fv_m_matrix', lambda K, S, f: False)
    with pytest.raises(ValueError) as ei:
        _FA_SLAB.call(flowing._fv_perron_scale_1g)
    msg = str(ei.value)
    assert msg.startswith(_NOT_RESOLVED_CHECK) and 'has no Perron root' in msg, msg


# ==========================================================================
# The decision rule (_dominance_refusal)
# ==========================================================================

# A small-scale configuration: f_r = 0.1 against top = 1.2, so offsets of
# 0.9 _DOM_TOL*top are 1.1e-3 of f_R (a rule relative to f_R would refuse).
_TOP, _FR, _SA0 = 1.2, .1, .01


def _res(delta: float, e: float = 3e-6) -> dict:
    return dict(scale=_FR+delta*_TOP, mesh_difference=e, top=_TOP, levels=1,
                scales=[_FR, _FR], unknowns=1000)


@pytest.mark.parametrize('delta', [.9, -.9, 0.])
def test_decision_accepts_within_tolerance_of_top(delta):
    assert flowing._dominance_refusal(_FR, _SA0, _res(delta*_TOL)) is None


def _check_head(msg: str, f_r: float, sa0: float):
    assert msg.startswith(_PREFIX), msg
    assert f'sigma_a = {f_r*sa0:.10g}' in msg and 'flux sign is not resolved' in msg, msg


# The walk's final cell handed to the decision (TASK-20261123-02 P1, N9):
# None (a walk that ran every pass: 3e-3/8**3 = 5.9e-06), the cell of a
# walk the 20000-cell cap ended after its third pass (3e-3/64) and after its
# second (3e-3/8), the values _scan_1g records (test_ocr01_s1_numerics).
_FINAL_CELLS = {'uncapped': (None, '5.9e-06'), 'pass-3': (3e-3/64, '4.7e-05'),
                'pass-2': (3e-3/8, '3.8e-04')}


@pytest.mark.parametrize('cell', sorted(_FINAL_CELLS)+['walk'])
@pytest.mark.parametrize('delta,clause', [(1.1, _ABOVE), (-1.1, _BELOW), (30., _ABOVE),
                                          (-30., _BELOW)])
def test_decision_refuses_outside_tolerance(delta, clause, cell):
    res = _res(delta*_TOL)
    if cell == 'walk':
        # a real walk's record: one det root at 0.5 of the bounds [0, top],
        # classified unresolved; the cap ends the walk after its third pass
        f = flowing._scan_1g(lambda x: x-.5, lambda x: 'unresolved',
                             [(0., 100., dict(nu_sigma_f=np.array([1.]),
                                              sigma_a=np.array([1.])))],
                             0., 1e-13, 1., 100., [], leaky=True)
        final_cell, text = f.final_cell, f'{f.final_cell:.1e}'
        assert text == _FINAL_CELLS['pass-3'][1]
    else:
        final_cell, text = _FINAL_CELLS[cell]
    msg = flowing._dominance_refusal(_FR, _SA0, res, final_cell=final_cell)
    assert msg is not None
    _check_head(msg, _FR, _SA0)
    assert clause in msg and (_BELOW if clause == _ABOVE else _ABOVE) not in msg, msg
    assert _UNRES not in msg
    # the estimate: its sigma_a, its offset relative to top, its mesh difference
    assert f'sigma_a = {res["scale"]*_SA0:.10g}' in msg
    assert f'offset {(res["scale"]-_FR)/_TOP:.1e}' in msg
    assert f'mesh difference {res["mesh_difference"]:.1e}' in msg
    assert f'sigma_a = {_TOP*_SA0:.10g}' in msg
    if clause == _ABOVE:
        if final_cell is not None:
            assert f'{final_cell:.1e}' == text
        assert f'closer than its final cell of {text} (relative)' in msg, msg
        assert all(t not in msg for _, t in _FINAL_CELLS.values() if t != text), msg
    else:
        assert 'not confirmed as the fundamental' in msg, msg


@pytest.mark.parametrize('case', ['mesh-difference', 'raised', 'nan'])
def test_decision_unresolved(case):
    if case == 'mesh-difference':
        # resolved offset, but e = 1.1 _DOM_RES
        msg = flowing._dominance_refusal(_FR, _SA0, _res(0., 1.1*_RES))
        assert f'its mesh difference {1.1*_RES:.1e}' in msg, msg
    elif case == 'raised':
        msg = flowing._dominance_refusal(_FR, _SA0, None, 'the reason given')
        assert '(the reason given)' in msg, msg
    else:
        msg = flowing._dominance_refusal(_FR, _SA0, _res(float('nan')))
    assert msg is not None
    _check_head(msg, _FR, _SA0)
    assert _UNRES in msg and 'not confirmed as the fundamental' in msg, msg
    assert _ABOVE not in msg and _BELOW not in msg


# ==========================================================================
# T2: the check in critical_sigma_a, on real unresolved returns
# ==========================================================================

def _spy_walk(monkeypatch) -> dict:
    """test_scan_selection._spy_scan, also for a zero_flux slab (whose scan
    passes leaky=True): the refused grid roots and every root the walk
    classifies, with its class."""
    log: dict = {'called': False, 'refused': [], 'walk': []}
    orig = flowing._scan_1g

    def spy(det_at, classify, *args, **kw):
        log['called'] = True
        log['refused'] = [(float(f), c) for f, c, _ in args[-1]]

        def wrapped(f):
            c = classify(f)
            log['walk'].append((float(f), c))
            return c
        return orig(det_at, wrapped, *args, **kw)
    monkeypatch.setattr(flowing, '_scan_1g', spy)
    return log


def _inflate(monkeypatch, k: float, bc=('reflecting', 'reflecting')) -> list:
    """sign_class's 401-point error estimate set to k times the state's
    smallest interior flux over its maximum (still determined): a positive
    root becomes 'unresolved', returned as the largest root found. Returns
    the (true estimate, ratio) pairs seen."""
    orig = flowing._null_state_error
    seen: list = []

    def inflated(*a, **kw):
        e = orig(*a, **kw)
        if len(a[-2]) == 401:
            phi = np.real(a[-1][:, 0])
            phi = phi*np.sign(phi[int(np.argmax(np.abs(phi)))])
            ratio = float(phi[flowing._interior(bc)].min()/np.abs(phi).max())
            seen.append((e, ratio))
            assert 0. < k*ratio <= flowing._NULL_TOL and e < 1e-3*ratio
            return k*ratio
        return e
    monkeypatch.setattr(flowing, '_null_state_error', inflated)
    return seen


def _fa_args():
    s = _FA_SLAB
    regions = s.regions()
    return (regions[0]['medium'], [], s.length, None, 1.), dict(regions=regions)


@pytest.mark.parametrize('k', [1.5, 2.])
def test_check_runs_once_on_unresolved_grid_root_and_accepts(monkeypatch, k):
    # The fuel | absorber slab (closed form): with the estimate inflated, its
    # grid root is refused 'unresolved' and the walk returns it as the
    # largest root found (test_positive_needs_flux_above_its_error). The
    # check runs once, with critical_sigma_a's arguments, accepts (measured
    # offset 1.3e-9*top) and the root is returned bit for bit.
    args, kw = _fa_args()
    checks = _spy_check(monkeypatch)
    want = flowing.critical_sigma_a(*args, **kw)
    assert abs(want/_FA['saf']-_fa_closed_form()[0]) <= 1e-12
    assert checks == []                         # the certified grid root: no check
    _inflate(monkeypatch, k)
    log = _spy_scan(monkeypatch)
    got = flowing.critical_sigma_a(*args, **kw)
    assert got == want
    assert len(log['refused']) == 1 and log['refused'][0][1] == 'unresolved'
    assert log['refused'][0][0]*_FA['saf'] == want
    assert len(checks) == 1
    (a, kwc, res), = checks
    assert a[0] is args[0] and a[1] == [] and a[2] == args[2] and a[3] is None and a[4] == 1.
    assert kwc == dict(regions=kw['regions'], left='reflecting', right='reflecting')
    assert abs(res['scale']-want/_FA['saf']) <= 1e-8*res['top']


def _patch_check(monkeypatch, res0: dict, f_r: float, delta: float | None = None,
                 e: float | None = None, raise_msg: str | None = None) -> list:
    calls: list = []

    def fake(*a, **kw):
        calls.append(1)
        if raise_msg is not None:
            raise ValueError(raise_msg)
        out = dict(res0)
        if delta is not None:
            out['scale'] = f_r+delta*res0['top']
        if e is not None:
            out['mesh_difference'] = e
        return out
    monkeypatch.setattr(flowing, '_fv_perron_scale_1g', fake)
    return calls


def test_decision_in_critical_sigma_a(monkeypatch):
    # T2 on the fuel | absorber slab's unresolved return: the check
    # monkeypatched to f_r + delta*top. +-0.9 _DOM_TOL: accepted, the same
    # double as unpatched; +1.1: "a root lies above"; -1.1: "below"; e = 1.1
    # _DOM_RES: unresolved; the check raising: unresolved, with its reason.
    args, kw = _fa_args()
    want = flowing.critical_sigma_a(*args, **kw)
    f_r = want/_FA['saf']
    res0 = _FA_SLAB.call(flowing._fv_perron_scale_1g)
    _inflate(monkeypatch, 1.5)
    tol = _TOL
    for delta in (.9*tol, -.9*tol):
        calls = _patch_check(monkeypatch, res0, f_r, delta=delta)
        assert flowing.critical_sigma_a(*args, **kw) == want and calls == [1]
    for delta, clause in ((1.1*tol, _ABOVE), (-1.1*tol, _BELOW)):
        calls = _patch_check(monkeypatch, res0, f_r, delta=delta)
        with pytest.raises(ValueError) as ei:
            flowing.critical_sigma_a(*args, **kw)
        msg = str(ei.value)
        _check_head(msg, f_r, _FA['saf'])
        assert clause in msg and calls == [1], msg
        assert f'sigma_a = {(f_r+delta*res0["top"])*_FA["saf"]:.10g}' in msg
    calls = _patch_check(monkeypatch, res0, f_r, delta=0., e=1.1*_RES)
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(*args, **kw)
    assert _UNRES in str(ei.value) and calls == [1]
    calls = _patch_check(monkeypatch, res0, f_r, raise_msg='the check could not finish')
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(*args, **kw)
    msg = str(ei.value)
    _check_head(msg, f_r, _FA['saf'])
    assert _UNRES in msg and '(the check could not finish)' in msg and calls == [1], msg


def test_unresolved_check_through_the_cap(monkeypatch):
    # The real check (no stub) refusing as not resolved, here by a cap of 500
    # unknowns, makes critical_sigma_a raise; it does not return the root.
    args, kw = _fa_args()
    _inflate(monkeypatch, 1.5)
    monkeypatch.setattr(flowing, '_DOM_MAX_UNKNOWNS', 500)
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(*args, **kw)
    msg = str(ei.value)
    assert msg.startswith(_PREFIX) and _UNRES in msg and 'above the cap of 500' in msg, msg


def test_small_scale_zero_flux_loop_slab(monkeypatch):
    # The small-scale slab (reflecting | zero_flux, f* = 0.0953 = 0.079*top,
    # a family on a loop with r = 0.5). Unmodified, the walk certifies its
    # root (no grid root: f* lies below the grid) and the check does not
    # run. Inflated, the same root is returned unresolved: the check runs
    # once, with the zero_flux face, the loop and the regions, and accepts
    # (measured offset 4.2e-10*top; on the reflecting faces, the open inlet
    # or the root medium alone it would refuse). Then the check patched to
    # f_r + 0.9 _DOM_TOL*top, 1.1e-3 of f_R: accepted (the offsets are
    # relative to top).
    checks = _spy_check(monkeypatch)
    log = _spy_walk(monkeypatch)
    want = _ZSP.call(flowing.critical_sigma_a)
    assert log['called'] and log['refused'] == [] and len(log['walk']) == 1
    f_r, cls = log['walk'][0]
    assert cls == 'positive' and f_r*_ZSP.sa0 == want
    assert checks == []
    f_true = _dx_fundamental(_ZSP, 0.09528420280)
    assert abs(f_r-f_true) <= 1e-10*_ZSP.top
    _inflate(monkeypatch, 2., (_ZSP.left, _ZSP.right))
    log = _spy_walk(monkeypatch)
    assert _ZSP.call(flowing.critical_sigma_a) == want
    assert log['walk'] == [(f_r, 'unresolved')]         # the same double
    assert len(checks) == 1
    a, kwc, res = checks[0]
    assert a[3] == _ZSP.tau and a[4] == _ZSP.r and kwc['left'] == 'reflecting' \
        and kwc['right'] == 'zero_flux' and len(kwc['regions']) == 2
    assert abs(res['scale']-f_r) <= 1e-8*res['top'] and res['scale'] < .1*res['top']
    assert abs(res['scale']-f_true) <= 1e-8*res['top']
    calls = _patch_check(monkeypatch, res, f_r, delta=.9*_TOL)
    assert _ZSP.call(flowing.critical_sigma_a) == want and calls == [1]


@pytest.mark.parametrize('negated', [False, True])
def test_unresolved_tail_root_is_checked_and_accepted(monkeypatch, negated):
    # The deep-tail slab of test_scan_selection and test_scan_sources
    # (shipped medium on [0, 500] cm, nu_sigma_f x 0.8 on [500, 1000] cm, no
    # precursors, open inlet): its grid root, the fundamental with a tail
    # below the state's accuracy, is returned unresolved, with the null
    # vector's sign either way (test_root_independent_of_null_vector_sign).
    # The check runs once and accepts it (measured offset 4.6e-12*top, e =
    # 2.2e-8): the same double as before, 0.009990957870475686 (closed form
    # to 3e-14).
    tail = _Slab(((0., 500., 1., .01, .01), (500., 1000., 1., .01, .008)))
    if negated:
        orig = flowing._steady_null_coefficients
        monkeypatch.setattr(flowing, '_steady_null_coefficients', lambda m: -orig(m))
    checks = _spy_check(monkeypatch)
    log = _spy_scan(monkeypatch)
    root = tail.call(flowing.critical_sigma_a)
    assert abs(root-0.009990957870475686) <= 1e-12*root
    assert [c for _, c in log['refused']] == ['unresolved'] and log['walk'] == []
    assert len(checks) == 1
    res = checks[0][2]
    assert res['mesh_difference'] <= _RES
    assert abs(res['scale']-root/.01) <= 1e-9*res['top']


def test_check_never_runs_on_certified_grid_root(monkeypatch):
    # The shipped 1-G loop case (t1_flowing_slab_1g: L = 100 cm, D = 1,
    # tau = 8 s, r = 1): its grid root is certified positive and returned at
    # once: neither the walk nor the check runs.
    checks = _spy_check(monkeypatch)
    log = _spy_scan(monkeypatch)
    med = _med(1., .01, .01)
    sa = flowing.critical_sigma_a(med, [dict(beta=.0064, **{'lambda': .0784})], 100., 8., 1.)
    assert 0.0099 < sa < 0.01
    assert not log['called'] and checks == []


def test_returned_root_without_recorded_class_is_checked(monkeypatch):
    # A double _scan_1g returns without having classified it (here a stub;
    # the root medium is the absorber, so no grid root is judged first) is
    # treated as unresolved: checked, and returned only when the check
    # agrees. The fuel | absorber fundamental passes; 3 % below it, "above".
    s = _FA_SLAB
    regions = s.regions()
    absorber = regions[1]['medium']
    f_true = _fa_closed_form()[0]
    checks = _spy_check(monkeypatch)
    for f, clause in ((f_true, None), (0.97*f_true, _ABOVE)):
        monkeypatch.setattr(flowing, '_scan_1g', lambda det_at, classify, *a, _f=f, **k: _f)
        checks.clear()
        if clause is None:
            assert flowing.critical_sigma_a(absorber, [], s.length, None, 1.,
                                            regions=regions) == float(f*_FA['saa'])
        else:
            with pytest.raises(ValueError, match=re.escape(clause)):
                flowing.critical_sigma_a(absorber, [], s.length, None, 1., regions=regions)
        assert len(checks) == 1


# ==========================================================================
# T3: regressions, the r3 verifier's pf2 rows (mode 2 returned until de33100)
# ==========================================================================

def _fv_sigma_a(msg: str) -> float:
    m = re.search(r'puts it at sigma_a = ([0-9.eE+-]+), offset', msg)
    assert m, msg
    return float(m.group(1))


@pytest.mark.parametrize('row', [2, 7, 65])
def test_pf2_rows_raise_a_root_lies_above(monkeypatch, row):
    # A | absorber | B | absorber | C at the outlet face, one family, open
    # inlet: the fundamental and mode 1 of the A-B pair lie closer than the
    # walk's final cell; the scan's largest root found, whose flux sign is
    # unresolved, is mode 2 (C's local fundamental: its exact state has a
    # negative lobe). At 42e7257 and b57263d it was returned (the double
    # below); now the check puts the fundamental 2.0-3.5 % of top above it,
    # within 1.2e-8*top of the exact fundamental (measured), and the scan
    # raises "a root lies above". Row 7's root is the refused grid root,
    # returned again by the walk; rows 2 and 65 are walk roots.
    slab, old, seed = _PF2[row]
    checks = _spy_check(monkeypatch)
    log = _spy_scan(monkeypatch)
    with pytest.raises(ValueError) as ei:
        slab.call(flowing.critical_sigma_a)
    msg = str(ei.value)
    _check_head(msg, old, slab.sa0)
    assert _ABOVE in msg, msg
    judged = sorted(log['refused']+log['walk'], reverse=True)
    assert abs(judged[0][0]-old) <= 1e-12*old and judged[0][1] == 'unresolved', judged
    if row == 7:
        assert log['refused'] == [(judged[0][0], 'unresolved')] and log['walk'] == []
    else:
        assert log['refused'] == []
    assert len(checks) == 1 and isinstance(checks[0][2], dict)
    res = checks[0][2]
    top = res['top']
    f_true = _dx_fundamental(slab, seed)
    assert abs(_fv_sigma_a(msg)/slab.sa0-f_true) <= 1e-5*top
    assert abs(res['scale']-f_true) <= 2e-6*top
    assert res['scale']-old >= 1e-2*top
    # history: the old root is a lower mode (its exact state has a negative
    # lobe; measured down to -1e-14 of the maximum in A and B)
    assert _dx_positivity(slab, _dx_root(slab, old)) < 0.


# ==========================================================================
# T4: accepted unresolved fundamentals, pinned
# ==========================================================================

_T4 = {f'tail2i-{k}': v for k, v in _TAIL2I.items()}
_T4['acawi-14'] = _ACAWI14


@pytest.mark.parametrize('name', list(_T4))
def test_unresolved_fundamentals_are_returned_and_checked(monkeypatch, name):
    # The largest offsets of an accepted unresolved return on the r3 sets
    # (tail2i rows 21, 272, 295: the scan root itself lies 7.7e-6, 5.0e-6 and
    # 7.6e-6 of top off the exact fundamental, within _CRIT_RTOL: its own
    # double-precision error on these stiff slabs, not the check's) and a
    # near pair on a loop (acawi row 14). Each returns the same double as
    # at b57263d; the check runs once and accepts.
    slab, want, seed = _T4[name]
    checks = _spy_check(monkeypatch)
    got = slab.call(flowing.critical_sigma_a)
    assert got == want, (got, want)
    assert len(checks) == 1
    res = checks[0][2]
    f_r, top = got/slab.sa0, res['top']
    assert res['mesh_difference'] <= _RES
    assert abs(res['scale']-f_r) <= _TOL*top
    f_true = _dx_fundamental(slab, seed)
    assert abs(res['scale']-f_true) <= 2e-6*top
    if name.startswith('tail2i'):
        # the offset is the scan root's: >= 4e-6*top (so a tolerance of 1e-6
        # would refuse these fundamentals), while f_R is within 1e-7*top
        # (measured 2.3e-8, 2.3e-10 and 2.6e-9)
        assert abs(f_r-f_true) >= 4e-6*top and abs(res['scale']-f_r) >= 4e-6*top
        assert abs(res['scale']-f_true) <= 1e-7*top


# ==========================================================================
# Opt-in: all 78 wrong returns of the r3 sets (gitignored records)
# ==========================================================================

_R3 = Path(__file__).resolve().parents[1]/'00runs'/'tmp'/'TASK-20261002-01'/'P2'/'verifier'/'3'


def _r3_wrong_rows() -> list:
    """(set, id, cfg, recorded root, that verifier's FV fundamental) of every
    pfp, pf2 and r120v row whose recorded return lies >= 1e-3 (relative)
    below that verifier's FV fundamental."""
    rows = []
    for s in ('pfp', 'pf2', 'r120v'):
        cfg = {c['id']: c for c in json.loads((_R3/f'{s}_cfg.json').read_text())}
        new = {d['id']: d for d in map(json.loads, (_R3/f'{s}_new.jsonl').read_text().splitlines())}
        ref = {d['id']: d for d in map(json.loads, (_R3/f'{s}_ref.jsonl').read_text().splitlines())}
        for i, d in new.items():
            if 'f' in d and i in ref and 'roots' in ref[i] and \
                    ref[i]['roots'][0]-d['f'] >= 1e-3*ref[i]['roots'][0]:
                rows.append((s, i, cfg[i], d['f'], ref[i]['roots'][0]))
    return sorted(rows, key=lambda r: (r[0], r[1]))


@pytest.mark.skipif(not FULL or not readable_dir(_R3),
                    reason='opt-in (MSRNOISE_DOMINANCE_FULL=1) and needs the gitignored r3 '
                           'records under 00runs/ (absent or unreadable here)')
def test_r3_wrong_returns_all_raise():
    rows = _r3_wrong_rows()
    assert len(rows) == 78 and sum(r[0] == 'r120v' for r in rows) == 61 \
        and sum(r[0] == 'pf2' for r in rows) == 16
    bad = []
    for s, i, c, old, fv in rows:
        slab = _row([(g['x0'], g['x1'], g['D'], g['sa'], g['nsf']) for g in c['regs']],
                    c['fams'], c['u'], c['tau'], c['r'], c['root'])
        try:
            slab.call(flowing.critical_sigma_a)
            bad.append((s, i, 'returned'))
            continue
        except ValueError as e:
            msg = str(e)
        if _ABOVE not in msg or abs(_fv_sigma_a(msg)/slab.sa0-fv) > 1e-5*slab.top:
            bad.append((s, i, msg[-300:]))
    assert not bad, bad
