"""Regression tests for TASK-20261002-01 P2 r2 (REV-fb456c8-01): the rules by
which the 1-group criticality scan selects, or refuses, a root
(REV-df52d9d-01, REV-df52d9d-02), and the det sign helpers
(REV-df52d9d-03). P2 r3 (REV-f3da321-01) adds the margin's size (k = 1.5)
and the 401-point determinacy check of sign_class. The pair cases of
REV-d0f0f8e-01 are in test_scan_pairs.py.

Each test pins a rule derived from the review and the physics:

* A root whose state is unresolved (its smallest flux lies within the
  state's estimated error of zero) is returned only when it is the largest
  root found. Above it there can be neither a higher mode (the fundamental
  would lie higher still) nor an undetermined root (it can be the
  fundamental). A certified positive root is the fundamental whatever lies
  above it, and of several unresolved roots the largest is taken. These
  rules are driven through _scan_1g with a synthetic det whose roots are
  0.99, 0.95 and 0.90, and a classifier set by the test.
* A root is certified positive only when its flux exceeds err*max|phi| at
  every probe point. Below that its sign is roundoff ('unresolved'). The
  test inflates _null_state_error on a fuel | absorber slab whose closed
  form gives the flux minimum, min/max = cos(B a)/cosh(kappa d).
* The class of a state does not depend on the arbitrary sign of the SVD
  null vector: it is oriented by its largest |flux|.
* fuel | thick absorber | fuel slabs (the r1 verifier's reproducers,
  round parameters, and decoupled row 99 with the right or the left fuel as
  root medium) have their fundamental in the more reactive fuel, with an
  undetermined computed state, and the local fundamental of the less
  reactive fuel below it. At 0346f83 the scan returned a lower root: mode
  3 of row 0 and mode 1 of row 99 (root medium A) as unresolved roots
  below undetermined ones, and, with root medium B, the B-localized mode 1
  grid root certified positive although its flux minimum, about 4.6e-13 of
  the maximum, lies below the state's error of about 6.6e-12. The default
  static and harmonic references accepted the last (row 99, root B) and
  refused the others as "not positive", calling them the largest root
  found. Now the scan raises "the largest roots found are not resolved",
  and so do both references. Every root the scan judged is checked
  against an independent reference written here (_vc_roots below).
* The det sign tests compare signs instead of forming products. Products
  of dets underflow to +-0 (hiding a sign change), overflow with a
  RuntimeWarning, and 0*inf is NaN.

The independent reference (_vc_roots) is a vertex-centred finite-volume
discretization with no msrnoise numerics:
- nodes on every region interface, lumped (half-cell) node volumes, and
  face currents D_k (phi_{k+1} - phi_k)/h_k;
- reflecting faces;
- precursors carried along the flow by the trapezoidal rule,
  u (C_{k+1} - C_k) + lambda h_k (C_k + C_{k+1})/2
  = beta nu_sigma_f,k h_k (phi_k + phi_{k+1})/2, with C_0 = H C_N
  (H = r exp(-lambda tau); 0 for an open inlet);
- the generalized eigenproblem A phi = f diag(sigma_a V) phi for the
  common sigma_a scale f, solved for the roots nearest a shift above every
  nu_sigma_f/sigma_a by sparse shift-invert Arnoldi.

With lambda h < 2u the precursor map is nonnegative. The reduced operator
diag(sigma_a V)^-1 A is then Metzler and irreducible, so its rightmost
eigenvalue is real and simple and has the only positive eigenvector
(Perron-Frobenius): the largest real root is the fundamental. It is second
order in h; Richardson extrapolation over h and h/2 is used. Self-checks:
the closed form of a fuel | absorber slab without precursors, and the flat
root nu_sigma_f/sigma_a of a uniform slab whose precursors all return
undecayed (tau = 0, r = 1).

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from msrnoise import flowing, mesh

_NOT_RESOLVED = 'the largest roots found are not resolved'
_UNRESOLVED_PART = 'flux sign is not resolved'


def _med(D: float, sa: float, nsf: float, u: float = 20.) -> dict:
    return dict(D=D, v=2.2e5, sigma_a=sa, nu_sigma_f=nsf, u=u)


# --------------------------------------------------------------------------
# Independent reference: vertex-centred FV, sparse shift-invert
# --------------------------------------------------------------------------

def _vc_mesh(regs, n: int, per_ld: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (region interfaces included) and the region of each cell:
    about n cells over the slab, at least per_ld cells per diffusion length
    sqrt(D/sigma_a) of each region."""
    length = regs[-1][1]
    xs, cell = [0.], []
    for k, (x0, x1, D, sa, _) in enumerate(regs):
        m = max(4, math.ceil(n*(x1-x0)/length),
                math.ceil((x1-x0)*per_ld/math.sqrt(D/sa)) if sa > 0 else 0)
        xs.extend(np.linspace(x0, x1, m+1)[1:].tolist())
        cell.extend([k]*m)
    return np.array(xs), np.array(cell)


def _vc_pencil(regs, fams, u, tau, r, xs, cell) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Sparse (A, B) of A z = f B z, z = (phi, C_1, ..., C_F) at the nodes
    (see the module docstring)."""
    N = xs.size-1
    P = N+1
    h = np.diff(xs)
    i = np.arange(N)
    D, sa, nsf = (np.array([regs[c][j] for c in cell]) for j in (2, 3, 4))

    def half(w):            # lumped node integrals of a per-cell quantity
        return np.bincount(i, w*h/2, P)+np.bincount(i+1, w*h/2, P)

    V, Vsa, Vnsf = half(np.ones(N)), half(sa), half(nsf)
    rows, cols, vals = [], [], []

    def add(r_, c_, v_):
        rows.append(np.atleast_1d(r_))
        cols.append(np.atleast_1d(c_))
        vals.append(np.atleast_1d(np.asarray(v_, dtype=float)))

    c = D/h
    add(i, i, -c)
    add(i+1, i+1, -c)
    add(i, i+1, c)
    add(i+1, i, c)
    add(np.arange(P), np.arange(P), (1.-sum(b for b, _ in fams))*Vnsf)
    for q, (beta, lam) in enumerate(fams):
        assert lam*h.max() < 2.*u          # nonnegative precursor map
        o = P*(q+1)
        add(np.arange(P), o+np.arange(P), lam*V)
        add(o+i, o+i+1, u+lam*h/2)
        add(o+i, o+i, lam*h/2-u)
        add(o+i, i, -beta*nsf*h/2)
        add(o+i, i+1, -beta*nsf*h/2)
        H = 0. if tau is None else r*math.exp(-lam*tau)
        add([o+N, o+N], [o, o+N], [1., -H])
    n = P*(len(fams)+1)
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n))
    B = sp.csc_matrix((Vsa, (np.arange(P), np.arange(P))), shape=(n, n))
    return A, B


def _vc_top(regs, fams, u, tau, r, xs, cell, k: int) -> np.ndarray:
    """The k largest real roots f on one mesh, by shift-invert Arnoldi from
    a shift above every nu_sigma_f/sigma_a (the fundamental is the nearest
    root to it; every real root above the k-th real one found is nearer
    than it)."""
    A, B = _vc_pencil(regs, fams, u, tau, r, xs, cell)
    sigma = 1.01*max(nsf/sa for *_, sa, nsf in regs if sa > 0)
    lu = spla.splu((A-sigma*B).tocsc())
    op = spla.LinearOperator(A.shape, matvec=lambda x: lu.solve(B @ x), dtype=float)
    nu = spla.eigs(op, k=3*k, which='LM', return_eigenvectors=False, tol=0,
                   v0=np.ones(A.shape[0]))
    lam = sigma+1./nu
    real = np.sort(lam[np.abs(lam.imag) <= 1e-9*np.abs(lam)].real)[::-1]
    assert real.size >= k
    # Perron: the rightmost root is real.
    assert real[0] >= lam.real.max()-1e-12*real[0]
    return real[:k]


def _vc_roots(regs, fams, u, tau, r, k: int = 4, n: int = 800,
              per_ld: float = 8.) -> tuple[np.ndarray, np.ndarray]:
    """Richardson-extrapolated k largest roots (common sigma_a scale) from
    the mesh and its halving, and the mesh difference."""
    xs, cell = _vc_mesh(regs, n, per_ld)
    f1 = _vc_top(regs, fams, u, tau, r, xs, cell, k)
    x2 = np.empty(2*xs.size-1)
    x2[0::2] = xs
    x2[1::2] = .5*(xs[:-1]+xs[1:])
    f2 = _vc_top(regs, fams, u, tau, r, x2, np.repeat(cell, 2), k)
    return f2+(f2-f1)/3., f2-f1


# fuel | absorber slab with a closed form (no precursors, reflecting faces):
# phi = cos(B x) on [0, a], K cosh(kappa (L - x)) on [a, L], continuity of
# phi and D phi' at a. min/max = phi(L)/phi(0) = cos(B a)/cosh(kappa d).
_FA = dict(Df=1.2, saf=.01, nsf=.012, a=100., Da=.8, saa=.05, d=50.)


def _fa_regions() -> list[dict]:
    p = _FA
    return [dict(x0=0., x1=p['a'], medium=_med(p['Df'], p['saf'], p['nsf'])),
            dict(x0=p['a'], x1=p['a']+p['d'], medium=_med(p['Da'], p['saa'], 0.))]


def _fa_closed_form() -> tuple[float, float]:
    """(fundamental common scale, flux min/max) of _FA."""
    p = _FA

    def parts(f):
        return np.sqrt((p['nsf']-f*p['saf'])/p['Df']), np.sqrt(f*p['saa']/p['Da'])

    def g(f):
        B, kap = parts(f)
        return p['Df']*B*np.tan(B*p['a'])-p['Da']*kap*np.tanh(kap*p['d'])

    lo = (p['nsf']-p['Df']*(np.pi/(2.*p['a']))**2*(1.-1e-9))/p['saf']   # B a just below pi/2
    hi = p['nsf']/p['saf']*(1.-1e-15)
    assert g(lo) > 0 > g(hi)
    f = float(brentq(g, lo, hi, xtol=1e-16, rtol=1e-15, maxiter=500))
    B, kap = parts(f)
    return f, float(np.cos(B*p['a'])/np.cosh(kap*p['d']))


def test_reference_matches_closed_forms():
    # The reference's fundamental against the fuel | absorber closed form
    # (measured 8.7e-11 relative; mesh difference 6.6e-7), and the flat root
    # of a uniform slab with every precursor returned undecayed (exact;
    # measured 4.6e-13).
    f_exact, _ = _fa_closed_form()
    p = _FA
    regs = [(0., p['a'], p['Df'], p['saf'], p['nsf']),
            (p['a'], p['a']+p['d'], p['Da'], p['saa'], 0.)]
    f, dmesh = _vc_roots(regs, [], 20., None, 1., k=2)
    assert abs(f[0]-f_exact) <= 1e-8*f_exact, (f[0], f_exact)
    assert abs(dmesh[0]) < 1e-5
    regs = [(0., 300., 1., .01, .012)]
    f, _ = _vc_roots(regs, [(.0064, .0784), (.02, .3)], 20., 0., 1., k=2)
    assert abs(f[0]-1.2) <= 1e-10


# ==========================================================================
# REV-df52d9d-01: an unresolved root is returned only as the largest root
# found (synthetic det through _scan_1g)
# ==========================================================================

_SYN_REGIONS = [(0., 100., dict(nu_sigma_f=np.array([1.]), sigma_a=np.array([1.])))]
_SYN_ROOTS = (.99, .95, .90)


def _syn_det(f: float) -> float:
    return (f-.99)*(f-.95)*(f-.90)


def _syn_scan(classes: dict, refused=(), det=_syn_det, calls=None) -> float:
    """_scan_1g over common scales [(1 - 0.2)(1 - 1e-5), 1 + 1e-5] (one
    region, nu_sigma_f/sigma_a = 1, beta_T = 0.2, sa0 = 1), classes {root:
    class} for the walk, refused [(root, class)] as grid roots already
    judged. The roots the walk classifies are appended to calls, in order."""
    calls = [] if calls is None else calls

    def classify(f):
        root = min(_SYN_ROOTS, key=lambda x: abs(x-f))
        assert abs(root-f) <= 1e-12
        calls.append(root)
        return classes[root]

    ref = [(f, c, f+1e-12) for f, c in refused]
    return flowing._scan_1g(det, classify, _SYN_REGIONS, .2, 1e-13, 1., 100., ref)


# (id, walk classes, refused grid roots, expected root or error fragments,
# expected walk classifications)
_RULES = [
    # The walk meets an undetermined root (it can be the fundamental) and
    # then the unresolved one: refused. 0346f83 returned 0.95 (REV-df52d9d-01:
    # fuel | absorber | fuel, the fundamental and modes 1 and 2 undetermined,
    # mode 3 returned).
    ('undetermined-above-unresolved', {.99: 'undetermined', .95: 'unresolved'}, [],
     (_NOT_RESOLVED, '1 root(s) up to sigma_a = 0.95, below the largest root found'),
     [.99, .95]),
    # The same with the undetermined root as the grid root.
    ('undetermined-grid-root-above-unresolved', {.95: 'unresolved'}, [(.99, 'undetermined')],
     (_NOT_RESOLVED, '1 root(s) up to sigma_a = 0.95, below the largest root found'),
     [.95]),
    # A higher mode above the unresolved grid root: the fundamental lies
    # above the higher mode, so 0.95 is not it.
    ('higher-above-unresolved', {.99: 'negative'}, [(.95, 'unresolved')],
     ('1 root(s) up to sigma_a = 0.99 have a determined steady null state with a '
      'negative flux lobe', '1 root(s) up to sigma_a = 0.95, below the largest root found'),
     [.99]),
    # The unresolved root is the largest found: returned, whatever lies below.
    ('unresolved-alone', {.99: 'unresolved'}, [], .99, [.99]),
    ('unresolved-above-higher', {.99: 'unresolved'}, [(.95, 'negative')], .99, [.99]),
    ('unresolved-above-undetermined', {.99: 'unresolved'}, [(.95, 'undetermined')], .99, [.99]),
    # Of several unresolved roots, the largest.
    ('largest-of-unresolved', {.99: 'unresolved'}, [(.90, 'unresolved')], .99, [.99]),
    # A certified positive root is the fundamental, whatever lies above it.
    ('positive-below-undetermined', {.99: 'undetermined', .95: 'positive'}, [], .95,
     [.99, .95]),
]


@pytest.mark.parametrize('classes,refused,want,walk', [r[1:] for r in _RULES],
                         ids=[r[0] for r in _RULES])
def test_unresolved_root_only_as_the_largest_root_found(classes, refused, want, walk):
    # The walk runs downward and stops at its first determined root, so it
    # never classifies the roots below that one (0.90 has no class here).
    calls: list = []
    if isinstance(want, float):
        f = _syn_scan(classes, refused, calls=calls)
        assert abs(f-want) <= 1e-12, (f, want)
    else:
        with pytest.raises(ValueError, match='no positive-fundamental criticality root') as ei:
            _syn_scan(classes, refused, calls=calls)
        msg = str(ei.value)
        for frag in want:
            assert frag in msg, (frag, msg)
    assert calls == walk


# ==========================================================================
# REV-df52d9d-02: certified positive needs the flux above err*max|phi|
# ==========================================================================

def _spy_scan(monkeypatch) -> dict:
    """Record what critical_sigma_a hands to _scan_1g: the refused grid
    roots and every root the walk classifies, with its class."""
    log: dict = {'called': False, 'refused': [], 'walk': []}
    orig = flowing._scan_1g

    def spy(det_at, classify, *args):
        log['called'] = True
        log['refused'] = [(float(f), c) for f, c, _ in args[-1]]

        def wrapped(f):
            c = classify(f)
            log['walk'].append((float(f), c))
            return c
        return orig(det_at, wrapped, *args)

    monkeypatch.setattr(flowing, '_scan_1g', spy)
    return log


@pytest.mark.parametrize('k,cls', [(.5, 'positive'), (1.5, 'unresolved'), (2., 'unresolved')])
def test_positive_needs_flux_above_its_error(monkeypatch, k, cls):
    # The fuel | absorber slab's fundamental has a positive flux with
    # min/max = cos(B a)/cosh(kappa d) = 2.16e-7 (closed form) and an
    # estimated error of 7.1e-12 at the 401 probe points. Its grid root is
    # certified positive and returned as is. With the 401-point estimate
    # set to k*min/max (still determined, <= _NULL_TOL), the root is
    # certified for k = 0.5. For k = 1.5 and 2 the flux minimum, above
    # zero, lies within the error: the root is unresolved, not certified,
    # and handed to the walk, which returns it as the largest root found
    # (bit for bit the same root). k = 1.5 pins the margin's size: a margin
    # of c*err with c < 2/3 would certify it (REV-f3da321-01, mutant n07:
    # c = 1/2; k = 2 sits exactly at that mutant's boundary).
    f_exact, ratio = _fa_closed_form()
    assert 1e-7 < ratio < 1e-6 and 2.*ratio <= flowing._NULL_TOL
    reg = _fa_regions()
    args = (reg[0]['medium'], [], _FA['a']+_FA['d'], None, 1.)
    want = flowing.critical_sigma_a(*args, regions=reg)
    assert abs(want/_FA['saf']-f_exact) <= 1e-12*f_exact      # measured 3e-14
    orig = flowing._null_state_error
    true_err = []

    def inflated(*a):
        e = orig(*a)
        if len(a[-2]) == 401:                 # sign_class's estimate
            true_err.append(e)
            return k*ratio
        return e

    monkeypatch.setattr(flowing, '_null_state_error', inflated)
    log = _spy_scan(monkeypatch)
    got = flowing.critical_sigma_a(*args, regions=reg)
    assert got == want
    assert true_err and max(true_err) < 1e-3*ratio          # premise: measured 3e-5
    if cls == 'positive':
        assert not log['called']
    else:
        assert log['called']
        assert len(log['refused']) == 1 and log['refused'][0][1] == 'unresolved'
        assert log['refused'][0][0]*_FA['saf'] == want
        assert all(c == 'unresolved' for _, c in log['walk'])


def test_state_judged_only_when_its_401_point_estimate_is_determined(monkeypatch):
    # REV-f3da321-01 (mutant n10). sign_class judges a state's sign only
    # when the estimated error at all 401 probe points is <= _NULL_TOL,
    # after the staged checks (x = 0, L/4, L/2, 3L/4, L, then probe points
    # at most _MS_SEG apart) passed. Here the staged estimates keep their
    # true values (measured <= 5.3e-12) and the 401-point estimate is set
    # to 2*_NULL_TOL. The grid root of the fuel | absorber slab is then
    # undetermined. The walk meets the same root and the lower modes, all
    # undetermined, and stops, so the scan raises "not resolved". If that
    # check were skipped, the state would be judged with a margin of 2e-3
    # of its maximum. Its minimum, 2.16e-7 of the maximum, lies within that
    # margin, so the root would be unresolved and returned as the largest
    # root found.
    #
    # The estimate is set here because natural cases are fragile. Natural
    # cases exist: on the r3 implementer's harsh, decoupled, tail and tail2
    # sets (2434 judged roots), 3 states pass the staged checks but fail the
    # 401-point estimate.
    # - Harsh row 80: two roots of a 1500 cm slab with 45 undetermined
    #   roots.
    # - tail2 row 62: mode 1 (exact reference: one node) of a fuel |
    #   absorber | reflector slab. Its staged estimate is 7.6e-5 = 1.25 *
    #   2^-14 and its 401-point estimate 1.22e-3 = 1.25 * 2^-10.
    # Mutant n10 changes only their class (tail2 row 62: 'negative', its
    # true class) and the refusal message, not the decision. Both estimates
    # are quanta of the single-shooting cancellation, so another BLAS kernel
    # or CPU can halve them. A natural pin would test roundoff.
    reg = _fa_regions()
    args = (reg[0]['medium'], [], _FA['a']+_FA['d'], None, 1.)
    f_exact, ratio = _fa_closed_form()
    orig = flowing._null_state_error
    staged = []

    def inflated(*a):
        if len(a[-2]) == 401:                 # sign_class's estimate
            return 2.*flowing._NULL_TOL
        e = orig(*a)
        staged.append((len(a[-2]), e))
        return e

    monkeypatch.setattr(flowing, '_null_state_error', inflated)
    log = _spy_scan(monkeypatch)
    with pytest.raises(ValueError, match=_NOT_RESOLVED) as ei:
        flowing.critical_sigma_a(*args, regions=reg)
    # premise: both staged checks ran (5 points, then 20: every 26th probe
    # point, 9.75 cm apart, and the five) and passed by far
    assert {n for n, _ in staged} == {5, 20}
    assert max(e for _, e in staged) < 1e-9
    assert len(log['refused']) == 1 and log['refused'][0][1] == 'undetermined'
    f = log['refused'][0][0]
    assert abs(f-f_exact) <= 1e-12*f_exact
    assert all(c == 'undetermined' for _, c in log['walk'])
    assert f'and {f*_FA["saf"]:.6g} have a numerically undetermined' in str(ei.value)
    assert ratio < 2.*flowing._NULL_TOL       # premise: the margin would hold the minimum


# ==========================================================================
# The class does not depend on the sign of the SVD null vector
# ==========================================================================

_SHIP = _med(1., 1e-2, 1e-2)
_TAIL = [dict(x0=0., x1=500., medium=_SHIP),
         dict(x0=500., x1=1000., medium=dict(_SHIP, nu_sigma_f=.008))]


@pytest.mark.parametrize('case', ['grid-positive', 'unresolved-tail'])
def test_root_independent_of_null_vector_sign(monkeypatch, case):
    # The state is oriented by its largest |flux| before it is classed.
    # Negating the null vector (an SVD's sign is arbitrary) leaves the root
    # unchanged bit for bit: a certified positive grid root (the fuel |
    # absorber slab) and a root whose tail is unresolved (the weakly fissile
    # half; returned as the largest root found). Unoriented, a negated
    # fundamental reads as a negative lobe, i.e. a higher mode.
    if case == 'grid-positive':
        reg = _fa_regions()
        args = (reg[0]['medium'], [], _FA['a']+_FA['d'], None, 1.)
        exact = _fa_closed_form()[0]*_FA['saf']
    else:
        reg = _TAIL
        args = (_SHIP, [], 1000., None, 1.)
        exact = 0.009990957870475686       # 445a54c grid root; closed form to 3e-14
    want = flowing.critical_sigma_a(*args, regions=reg)
    assert abs(want-exact) <= 1e-12*exact
    orig = flowing._steady_null_coefficients
    monkeypatch.setattr(flowing, '_steady_null_coefficients', lambda m: -orig(m))
    assert flowing.critical_sigma_a(*args, regions=reg) == want


# ==========================================================================
# REV-df52d9d-01/-02: fuel | thick absorber | fuel slabs
# ==========================================================================

# (x0, x1, D, sigma_a, nu_sigma_f) per region; the r1 verifier's
# repro_cfg.json rows. Row 0: round parameters (the r1 F1 reproducer).
# Row 1: decoupled row 99 at six significant digits.
_DECOUPLED = {
    'row0': dict(regs=[(0., 120., .6, .0156, .0157), (120., 400., 1.2, .056, 0.),
                       (400., 435., .9, .0032, .0038)],
                 fams=[(.0064, .08)], u=100.),
    'row99': dict(regs=[(0., 138.19, 1.98713, .012929, .0156636),
                        (138.19, 386.64, 1.56892, .0158853, 0.),
                        (386.64, 719.86, 1.97318, .0173998, .0198953)],
                  fams=[(.001, .113668)], u=20.),
}

def _aligned_mesh(regs, per_region: int = 8) -> mesh.Mesh1D:
    """Equal cells within each region, cell faces on the region interfaces
    (the references require it)."""
    edges = np.concatenate([np.linspace(x0, x1, per_region+1)[:-1] for x0, x1, *_ in regs]
                           + [[regs[-1][1]]])
    w = np.diff(edges)
    return mesh.Mesh1D(edges[:-1]+w/2, w, float(edges[-1]))


# (row, root medium index, reference mode index of the unresolved root,
# what 0346f83 did)
_DEC_CASES = [
    # 0346f83 classed the fundamental (grid root) and modes 1 and 2 as
    # undetermined and returned mode 3 (0.72473 vs 0.99388) as unresolved;
    # both default references refused it as "not positive", calling it the
    # largest root found.
    ('row0', 2, 3),
    # 0346f83 certified the B-localized mode 1 (grid root, 1.14049 vs
    # 1.19370) positive; both default references accepted it.
    ('row99', 2, 1),
    # The fundamental is the (undetermined) grid root; 0346f83's walk
    # returned mode 1 below it as unresolved (references as for row 0).
    ('row99', 0, 1),
]


@pytest.mark.parametrize('row,root,mode', _DEC_CASES,
                         ids=['row0-rootB', 'row99-rootB', 'row99-rootA'])
def test_decoupled_slab_scan_refuses_and_judged_roots_are_reference_modes(
        monkeypatch, row, root, mode):
    c = _DECOUPLED[row]
    regs = c['regs']
    length = regs[-1][1]
    regions = [dict(x0=x0, x1=x1, medium=_med(D, sa, nsf, c['u']))
               for x0, x1, D, sa, nsf in regs]
    pre = [dict(beta=b, **{'lambda': lam}) for b, lam in c['fams']]
    rm = regions[root]['medium']
    sa0 = rm['sigma_a']
    ref, dmesh = _vc_roots(regs, c['fams'], c['u'], None, 1., k=4)
    # The reference is converged (mesh difference <= 7.4e-5 over the four
    # modes, <= 2.3e-6 for the fundamental) and its modes are separated by
    # >= 1.6 % of the fundamental.
    assert np.abs(dmesh).max() < 2e-4 and abs(dmesh[0]) < 1e-5
    assert np.diff(ref).max() < -1.5e-2*ref[0]

    log = _spy_scan(monkeypatch)
    with pytest.raises(ValueError, match=_NOT_RESOLVED) as ei:
        flowing.critical_sigma_a(rm, pre, length, None, 1., regions=regions)
    msg = str(ei.value)
    judged = sorted(log['refused']+log['walk'], reverse=True)
    roots = np.array([f for f, _ in judged])
    classes = [cl for _, cl in judged]
    # The scan judged the reference's top modes in order, missing none
    # (measured agreement <= 5.1e-8 relative to the fundamental).
    assert roots.size == mode+1
    assert np.abs(roots-ref[:mode+1]).max() <= 1e-6*ref[0], (roots, ref)
    # None is certified positive. The largest, the fundamental, is
    # undetermined; the lowest, a higher mode, is unresolved and refused.
    assert 'positive' not in classes
    assert classes[0] == 'undetermined' and classes[-1] == 'unresolved'
    assert classes.count('unresolved') == 1
    undet = [f for f, cl in judged if cl == 'undetermined']
    assert f'between {min(undet)*sa0:.6g} and {max(undet)*sa0:.6g} have a numerically ' \
           'undetermined' in msg
    assert f'up to sigma_a = {roots[-1]*sa0:.10g}, below the largest root found' in msg
    assert _UNRESOLVED_PART in msg
    if (row, root) == ('row99', 2):
        # The B-localized mode 1 is the grid root. Its computed flux is
        # positive on the probe grid (the 0346f83 certificate) but its
        # minimum lies within the state's error, so it is unresolved.
        f1 = log['refused'][0][0]
        assert log['refused'] == [(f1, 'unresolved')] and abs(f1-ref[1]) <= 1e-6*ref[0]
        reg = flowing._region_tables(regions, length, 1, rm)
        betas, chis = flowing._precursor_arrays(pre, 1)
        m, _ = flowing._steady_system(reg, pre, betas, chis, 1, None, 1., f1)
        coef = flowing._steady_null_coefficients(m)
        assert flowing._fundamental_sign(reg, coef, pre, betas, chis, length, 1,
                                         scale=f1)[1]
    # The default static and harmonic references refuse with the scan's
    # error (region-aligned mesh: with it, 0346f83's references accepted
    # row 99 with root B).
    mm = _aligned_mesh(regs)
    with pytest.raises(ValueError, match=_NOT_RESOLVED):
        flowing.static_reference_cell_averages(rm, pre, length, None, 1., mm,
                                               regions=regions)
    with pytest.raises(ValueError, match=_NOT_RESOLVED):
        flowing.harmonic_reference_cell_averages(rm, pre, mm, 1., None, 1., 1e-6,
                                                 regions=regions)


# ==========================================================================
# REV-df52d9d-03: det sign tests compare signs
# ==========================================================================

def test_det_sign_helpers():
    o, b = flowing._opposite, flowing._brackets
    inf, nan = float('inf'), float('nan')
    # The products these replace: 1e-200*-1e-200 underflows to -0.0 (no
    # sign change seen), 1e-200*1e-200 to 0.0 (a zero seen), 0*inf is NaN.
    assert not (1e-200*-1e-200 < 0) and (1e-200*1e-200 <= 0) and math.isnan(0.*inf)
    assert o(1e-200, -1e-200) and o(-1e-200, 1e-200)
    assert o(1e200, -1e200) and o(inf, -inf) and o(-5e-324, 5e-324)
    assert not o(1e-200, 1e-200) and not o(-1e-200, -1e-200) and not o(inf, inf)
    assert not o(0., 1.) and not o(-1., 0.) and not o(0., 0.) and not o(0., -inf)
    assert b(1e-200, -1e-200) and b(-1e-200, 1e-200)
    assert not b(1e-200, 1e-200) and not b(-1e-200, -1e-200)
    assert b(0., inf) and b(inf, 0.) and b(0., -inf) and b(-inf, 0.)
    assert b(0., 1.) and b(-1., 0.) and b(0., 0.) and b(-0., 0.)
    for x in (1., -1., 0., 1e-200, inf, -inf, nan):
        assert not o(nan, x) and not o(x, nan)
        assert not b(nan, x) and not b(x, nan)


@pytest.mark.parametrize('scale', [1e-200, 1e200])
def test_grid_bracket_with_extreme_dets(scale):
    # det = scale*(f - 0.9): a product of two dets underflows (1e-200: the
    # sign change was missed and the grid gave no bracket) or overflows
    # (1e200: a RuntimeWarning). Either way the cell holding 0.9 brackets
    # it, with no warning.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        br = flowing._grid_bracket_1g(lambda f: scale*(f-.9), 1., 1.)
    assert br is not None
    lo, hi = br
    assert lo <= .9 <= hi and hi-lo <= .0031


def test_walk_finds_root_of_tiny_det():
    # The walk's sign test on dets ~1e-202: the product underflows to -0.0.
    f = _syn_scan({.95: 'positive'}, det=lambda f: 1e-200*(f-.95))
    assert abs(f-.95) <= 1e-12


def test_bisection_keeps_exact_zero_against_inf():
    # det exactly 0 at the lower end and +inf inside: the bracket converges
    # to the exact zero (0*inf = NaN moved the bisection away from it).
    f, lo, hi = flowing._bisect_det(lambda f: 0. if f == .5 else float('inf'),
                                    .5, 1., 0., 1e-9)
    assert lo == .5 and hi-lo < 1e-9 and abs(f-.5) < 1e-9


def test_no_overflow_warning_on_stiff_slab():
    # Fuel [0, 100] cm and a 600 cm absorber (sigma_a = 0.3 /cm, kappa*d ~
    # 330): the grid dets reach ~1e155, so their products overflow. 0346f83
    # warned "overflow encountered in scalar multiply" six times. The scan
    # still refuses (the absorber's states are undetermined), now silently.
    fuel, absorber = _med(1., .01, .012), _med(1., .3, 0.)
    regions = [dict(x0=0., x1=100., medium=fuel), dict(x0=100., x1=700., medium=absorber)]
    reg = flowing._region_tables(regions, 700., 1, fuel)
    betas, chis = flowing._precursor_arrays([], 1)
    dets = [abs(float(np.linalg.det(flowing._steady_system(reg, [], betas, chis, 1, None, 1.,
                                                           s)[0]).real))
            for s in np.linspace(.48, 1.2, 201)]
    assert max(dets) > 1.4e154                     # premise: the products overflow
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match=_NOT_RESOLVED):
            flowing.critical_sigma_a(fuel, [], 700., None, 1., regions=regions)
