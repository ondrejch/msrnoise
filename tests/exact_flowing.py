"""Independent exact references for the multigroup flowing-fuel equations
with a prompt fission spectrum (TASK-20261004-01). Test helper, not a test
module; no msrnoise code is imported or reproduced.

The equations are the documented ones (exp(+i omega t), s = i*omega,
beta_h = sum_i beta_ih, J = +D phi'):

    phi_g' = J_g/D_g
    J_g'   = (s/v_g + sigma_a,g + out_g) phi_g - sum_{h != g} S[g, h] phi_h
             - chi_p,g sum_h (1 - beta_h) nu_sigma_f,h phi_h
             - sum_i chi_ig lambda_i C_i                      (- q_g)
    C_i'   = (sum_h beta_ih nu_sigma_f,h phi_h - (lambda_i + s) C_i)/u

with S[g, h] the rate from h into g, out_g = sum_{h != g} S[h, g], reflecting
faces J_g(0) = J_g(L) = 0 and the loop C_i(0) = r exp(-lambda_i tau) C_i(L)
(open inlet: C_i(0) = 0). The finite-slab solvers also take zero_flux faces,
phi_g = 0 on that face (keyword bc = (left, right); TASK-20261003-01 P2, the
test author's extension; default reflecting, whose arithmetic is unchanged).

* Infinite medium / flat mode (reflecting uniform slab, tau = 0, r = 1:
  every precursor returns undecayed, so a uniform source or fundamental is
  flat): exact rational arithmetic (fractions.Fraction, complex numbers as
  pairs) on the exact binary values of the double inputs. `flat_matrix`,
  `flat_critical_scale` (the largest root of det M(f) = 0 whose null flux
  is positive; 2-G a quadratic, solved in closed form), `flat_spectrum`,
  `flat_response` (the infinite-medium transfer function).
* Finite slab, steady state: a transfer-matrix (single shooting) solve in
  stdlib decimal at >= 50 digits. `slab_critical_scale` returns the common
  sigma_a scale f at which det of the boundary system vanishes, bracketed
  and bisected in decimal; the decimal precision absorbs the exp(kappa L)
  growth that limits a double-precision solve.
"""
from __future__ import annotations

import decimal
from fractions import Fraction

D_ = decimal.Decimal


# ---------------------------------------------------------------------------
# medium normalization (exact)
# ---------------------------------------------------------------------------

def _vec(val, G: int) -> list:
    if isinstance(val, (int, float)):
        return [float(val)]*G
    out = [float(x) for x in val]
    if len(out) == 1:
        out = out*G
    if len(out) != G:
        raise ValueError('length mismatch')
    return out


def medium_data(med: dict, pre: list[dict]) -> dict:
    """Exact Fractions of a medium dict and its precursor families."""
    D = med['D']
    G = 1 if isinstance(D, (int, float)) else len(D)
    F = Fraction
    out = dict(G=G, C=len(pre))
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
        out[k] = [F(x) for x in _vec(med[k], G)]
    S = med.get('scatter')
    out['S'] = [[F(0)]*G for _ in range(G)] if S is None else \
        [[F(float(S[g][h])) for h in range(G)] for g in range(G)]
    out['chi_p'] = [F(x) for x in _vec(med.get('chi_prompt', 1.), G)]
    out['u'] = F(float(med['u']))
    out['beta'] = [[F(x) for x in _vec(p['beta'], G)] for p in pre]
    out['chi'] = [[F(x) for x in _vec(p.get('chi', 1.), G)] for p in pre]
    out['lam'] = [F(float(p['lambda'])) for p in pre]
    out['btot'] = [sum((b[h] for b in out['beta']), F(0)) for h in range(G)]
    return out


# ---------------------------------------------------------------------------
# exact complex rationals
# ---------------------------------------------------------------------------

class CQ:
    """Complex rational re + i*im (Fractions)."""
    __slots__ = ('re', 'im')

    def __init__(self, re, im=0):
        self.re, self.im = Fraction(re), Fraction(im)

    def __add__(self, o):
        o = _cq(o)
        return CQ(self.re+o.re, self.im+o.im)
    __radd__ = __add__

    def __sub__(self, o):
        o = _cq(o)
        return CQ(self.re-o.re, self.im-o.im)

    def __rsub__(self, o):
        return _cq(o)-self

    def __neg__(self):
        return CQ(-self.re, -self.im)

    def __mul__(self, o):
        o = _cq(o)
        return CQ(self.re*o.re-self.im*o.im, self.re*o.im+self.im*o.re)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _cq(o)
        d = o.re*o.re+o.im*o.im
        return CQ((self.re*o.re+self.im*o.im)/d, (self.im*o.re-self.re*o.im)/d)

    def __rtruediv__(self, o):
        return _cq(o)/self

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def __complex__(self):
        return complex(float(self.re), float(self.im))


def _cq(x) -> CQ:
    return x if isinstance(x, CQ) else CQ(x)


def solve_exact(A: list, b: list) -> list:
    """Gaussian elimination in exact (complex) rationals."""
    n = len(A)
    M = [[_cq(A[i][j]) for j in range(n)]+[_cq(b[i])] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if not M[i][k].is_zero())
        M[k], M[p] = M[p], M[k]
        for i in range(k+1, n):
            if not M[i][k].is_zero():
                fac = M[i][k]/M[k][k]
                M[i] = [M[i][j]-fac*M[k][j] for j in range(n+1)]
    x = [CQ(0)]*n
    for i in range(n-1, -1, -1):
        acc = M[i][n]
        for j in range(i+1, n):
            acc = acc-M[i][j]*x[j]
        x[i] = acc/M[i][i]
    return x


# ---------------------------------------------------------------------------
# infinite medium / flat mode
# ---------------------------------------------------------------------------

def flat_matrix(d: dict, f, omega=0.) -> list:
    """M(s) phi = q of the flat (infinite-medium) problem, precursors
    eliminated (C_i = sum_h beta_ih nsf_h phi_h/(lambda_i + s)); sigma_a
    scaled by f (a Fraction, or anything Fraction accepts)."""
    G = d['G']
    f = Fraction(f)
    s = CQ(0, Fraction(float(omega)))
    M = [[CQ(0)]*G for _ in range(G)]
    for g in range(G):
        out = sum((d['S'][h][g] for h in range(G) if h != g), Fraction(0))
        M[g][g] = M[g][g]+s/d['v'][g]+f*d['sigma_a'][g]+out
        for h in range(G):
            if h != g:
                M[g][h] = M[g][h]-d['S'][g][h]
            M[g][h] = M[g][h]-d['chi_p'][g]*(1-d['btot'][h])*d['nu_sigma_f'][h]
            for i in range(d['C']):
                M[g][h] = M[g][h]-d['chi'][i][g]*d['lam'][i]*d['beta'][i][h] * \
                    d['nu_sigma_f'][h]/(s+d['lam'][i])
    return M


def _det_exact(M: list):
    n = len(M)
    A = [[_cq(x) for x in row] for row in M]
    det = CQ(1)
    for k in range(n):
        p = next((i for i in range(k, n) if not A[i][k].is_zero()), None)
        if p is None:
            return CQ(0)
        if p != k:
            A[k], A[p] = A[p], A[k]
            det = -det
        det = det*A[k][k]
        for i in range(k+1, n):
            if not A[i][k].is_zero():
                fac = A[i][k]/A[k][k]
                A[i] = [A[i][j]-fac*A[k][j] for j in range(n)]
    return det


def _null_vector(M: list) -> list:
    """Null vector of a (numerically, in Fractions approximately) singular
    real G x G matrix: solve the first G-1 rows with phi_0 = 1."""
    G = len(M)
    if G == 1:
        return [Fraction(1)]
    A = [[M[i][j].re for j in range(1, G)] for i in range(G-1)]
    b = [-M[i][0].re for i in range(G-1)]
    x = solve_exact(A, b)
    return [Fraction(1)]+[xi.re for xi in x]


def flat_det(d: dict, f) -> Fraction:
    return _det_exact(flat_matrix(d, f)).re


def flat_det_poly(d: dict) -> list:
    """Exact coefficients c_0..c_G of det M(f) = sum_k c_k f**k (sigma_a
    enters the diagonal linearly, so det is a degree-G polynomial),
    interpolated from G + 1 exact samples."""
    G = d['G']
    xs = [Fraction(k) for k in range(G+1)]
    ys = [flat_det(d, x) for x in xs]
    V = [[x**k for k in range(G+1)] for x in xs]
    return [c.re for c in solve_exact(V, ys)]


def flat_critical_scale(d: dict, prec: int = 60, lo=Fraction(1, 4),
                        hi=Fraction(4)) -> D_:
    """Largest root f in [lo, hi] of det M(f) = 0 whose null flux is
    positive, as a Decimal. det M(f) is an exact polynomial (flat_det_poly);
    2-G: the quadratic formula; otherwise sign changes on a 4000-point
    exact grid, bisected in decimal."""
    c = flat_det_poly(d)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        cd = [_dec(x) for x in c]
        if d['G'] == 2:
            A, B, Cc = cd[2], cd[1], cd[0]
            disc = (B*B-4*A*Cc).sqrt()
            roots = sorted([(-B+disc)/(2*A), (-B-disc)/(2*A)], reverse=True)
        else:
            def poly(x):
                acc = D_(0)
                for ck in reversed(cd):
                    acc = acc*x+ck
                return acc
            grid = [_dec(lo+(hi-lo)*Fraction(k, 4000)) for k in range(4001)]
            vals = [poly(x) for x in grid]
            roots = []
            for k in range(len(grid)-1, 0, -1):
                a, b, fa = grid[k-1], grid[k], vals[k-1]
                if fa == 0:
                    roots.append(a)
                    continue
                if fa*vals[k] > 0:
                    continue
                for _ in range(4*prec):
                    m = (a+b)/2
                    fm = poly(m)
                    if (fm < 0) == (fa < 0):
                        a, fa = m, fm
                    else:
                        b = m
                roots.append((a+b)/2)
        for r in roots:
            if _dec(lo) <= r <= _dec(hi) and flat_positive(d, Fraction(r)):
                return +r
    raise AssertionError('no positive flat fundamental')


def flat_positive(d: dict, f) -> bool:
    v = _null_vector(flat_matrix(d, Fraction(f)))
    return all(x > 0 for x in v) or all(x < 0 for x in v)


def flat_spectrum(d: dict, f) -> list:
    """Null flux (phi_g/phi_0) of M(f) at the critical scale f."""
    return _null_vector(flat_matrix(d, Fraction(f)))


def flat_response(d: dict, f, omega: float, q: list) -> list:
    """Exact infinite-medium (flat) response phi = M(i omega)^-1 q, complex
    rationals converted to Python complex."""
    x = solve_exact(flat_matrix(d, Fraction(f), omega), [Fraction(float(v)) for v in q])
    return [complex(xi) for xi in x]


# ---------------------------------------------------------------------------
# finite slab, steady: decimal transfer matrix
# ---------------------------------------------------------------------------

def _dec(x: Fraction) -> D_:
    return D_(x.numerator)/D_(x.denominator)


def _steady_matrix(d: dict, f: D_) -> list:
    """Steady system matrix (state phi_g, J_g, C_i) in Decimal."""
    G, C = d['G'], d['C']
    n = 2*G+C
    A = [[D_(0)]*n for _ in range(n)]
    dec = _dec
    for g in range(G):
        A[2*g][2*g+1] = 1/dec(d['D'][g])
        out = sum((d['S'][h][g] for h in range(G) if h != g), Fraction(0))
        A[2*g+1][2*g] = f*dec(d['sigma_a'][g])+dec(out)
        for h in range(G):
            if h != g:
                A[2*g+1][2*h] -= dec(d['S'][g][h])
            A[2*g+1][2*h] -= dec(d['chi_p'][g]*(1-d['btot'][h])*d['nu_sigma_f'][h])
        for i in range(C):
            A[2*g+1][2*G+i] = -dec(d['chi'][i][g]*d['lam'][i])
            A[2*G+i][2*g] = dec(d['beta'][i][g]*d['nu_sigma_f'][g]/d['u'])
    for i in range(C):
        A[2*G+i][2*G+i] = -dec(d['lam'][i]/d['u'])
    return A


def _matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum((A[i][k]*B[k][j] for k in range(m)), D_(0)) for j in range(p)]
            for i in range(n)]


def _expm(A: list, t: D_) -> list:
    n = len(A)
    X = [[a*t for a in row] for row in A]
    nrm = max(sum(abs(x) for x in row) for row in X)
    k = 0
    while nrm > D_('0.25'):
        nrm /= 2
        k += 1
    sc = D_(2)**k
    X = [[x/sc for x in row] for row in X]
    E = [[D_(1) if i == j else D_(0) for j in range(n)] for i in range(n)]
    term = [row[:] for row in E]
    eps = D_(10)**(-(decimal.getcontext().prec+5))
    for m in range(1, 400):
        term = [[x/m for x in row] for row in _matmul(term, X)]
        E = [[E[i][j]+term[i][j] for j in range(n)] for i in range(n)]
        if max(abs(x) for row in term for x in row) <= eps:
            break
    for _ in range(k):
        E = _matmul(E, E)
    return E


def _det_dec(M: list) -> D_:
    n = len(M)
    A = [row[:] for row in M]
    det = D_(1)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(A[i][k]))
        if A[p][k] == 0:
            return D_(0)
        if p != k:
            A[k], A[p] = A[p], A[k]
            det = -det
        det *= A[k][k]
        for i in range(k+1, n):
            fac = A[i][k]/A[k][k]
            A[i] = [A[i][j]-fac*A[k][j] for j in range(n)]
    return det


REFLECTING = ('reflecting', 'reflecting')


def _face_columns(bc, G: int, C: int) -> list:
    """Free components of y(0): phi_g on a reflecting left face (J_g(0) =
    0), J_g on a zero_flux one (phi_g(0) = 0) (TASK-20261003-01 P2), then
    C_i."""
    if bc[0] not in ('reflecting', 'zero_flux') or bc[1] not in ('reflecting', 'zero_flux'):
        raise ValueError(f'faces must be reflecting or zero_flux, got {bc!r}')
    return ([2*g if bc[0] == 'reflecting' else 2*g+1 for g in range(G)]
            + [2*G+i for i in range(C)])


def _face_row(bc, g: int) -> int:
    """Component fixed to zero at x = L: J_g (reflecting) or phi_g (zero_flux)."""
    return 2*g+1 if bc[1] == 'reflecting' else 2*g


def slab_det(regions: list, pre: list[dict], f: D_, tau, r, bc=REFLECTING) -> D_:
    """det of the steady boundary system at sigma_a scale f. regions:
    [(x0, x1, medium dict)] in flow order (one salt speed); unknowns
    phi_g(0) and C_i(0) (J_g(0) = 0); conditions J_g(L) = 0 and
    C_i(0) - H_i C_i(L) = 0. bc = (left, right): a zero_flux face fixes
    phi_g instead of J_g there (the free unknown at x = 0 is then J_g(0))."""
    datas = [medium_data(med, pre) for _, _, med in regions]
    G, C = datas[0]['G'], datas[0]['C']
    n = 2*G+C
    T = [[D_(1) if i == j else D_(0) for j in range(n)] for i in range(n)]
    for (x0, x1, _), d in zip(regions, datas):
        T = _matmul(_expm(_steady_matrix(d, f), _dec(Fraction(x1)-Fraction(x0))), T)
    cols = _face_columns(bc, G, C)
    rows = []
    for g in range(G):
        rows.append([T[_face_row(bc, g)][c] for c in cols])
    for i, p in enumerate(pre):
        H = D_(0) if tau is None else _dec(Fraction(float(r))) * \
            (-_dec(Fraction(float(p['lambda'])))*_dec(Fraction(float(tau)))).exp()
        row = [-H*T[2*G+i][c] for c in cols]
        row[G+i] += 1
        rows.append(row)
    return _det_dec(rows)


def slab_critical_scale(regions: list, pre: list[dict], tau, r, f0: float,
                        prec: int = 60, rel: float = 1e-3,
                        downward: bool = False, bc=REFLECTING) -> D_:
    """Root of slab_det in f near f0. A sign change is bracketed by walking
    out from f0 in steps of rel*f0 (both directions alternately; with
    downward=True only down, so that started above the fundamental, the
    largest root, the walk brackets the fundamental), then refined by the
    Illinois (modified regula falsi) iteration in decimal to
    10**-(prec-10) relative. Steps of rel = 1e-3 are far below the
    separation of the fundamental from the next spatial mode on the slabs
    used here (O(1e-1) in f). bc: the faces (slab_det)."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        f0d = D_(repr(float(f0)))
        step = D_(repr(float(rel)))*f0d

        def det(x):
            return slab_det(regions, pre, x, tau, r, bc=bc)
        dc = det(f0d)
        if dc == 0:
            return +f0d
        a = b = None
        for k in range(1, 2000):
            for sgn in ((-1,) if downward else (1, -1)):
                x = f0d+sgn*k*step
                dx = det(x)
                if dx == 0:
                    return +x
                if (dx < 0) != (dc < 0):
                    prev = f0d+sgn*(k-1)*step
                    a, b = (prev, x) if sgn > 0 else (x, prev)
                    break
            if a is not None:
                break
        if a is None:
            raise AssertionError('no sign change near f0')
        fa, fb = det(a), det(b)
        tol = D_(10)**(-(prec-10))
        side = 0
        for _ in range(400):
            c = (a*fb-b*fa)/(fb-fa)
            fc = det(c)
            if fc == 0 or (b-a) <= tol*abs(c):
                return c
            if (fc < 0) == (fb < 0):
                b, fb = c, fc
                if side == -1:
                    fa /= 2
                side = -1
            else:
                a, fa = c, fc
                if side == 1:
                    fb /= 2
                side = 1
            if abs(b-a) <= tol*abs(c):
                return c
        raise AssertionError('decimal root did not converge')


# ---------------------------------------------------------------------------
# conditioning bound (TASK-20261004-01 post-results rule)
# ---------------------------------------------------------------------------

def system_matrix(med: dict, pre: list[dict], f: float = 1., omega: float = 0.):
    """The documented system matrix (state phi_g, J_g, C_i; J = +D phi') in
    double complex precision, sigma_a scaled by f."""
    import numpy as np
    d = medium_data(med, pre)
    G, C = d['G'], d['C']
    n = 2*G+C
    s = 1j*float(omega)
    fl = float
    A = np.zeros((n, n), dtype=complex)
    for g in range(G):
        A[2*g, 2*g+1] = 1./fl(d['D'][g])
        out = sum(fl(d['S'][h][g]) for h in range(G) if h != g)
        A[2*g+1, 2*g] = s/fl(d['v'][g])+f*fl(d['sigma_a'][g])+out
        for h in range(G):
            if h != g:
                A[2*g+1, 2*h] -= fl(d['S'][g][h])
            A[2*g+1, 2*h] -= fl(d['chi_p'][g]*(1-d['btot'][h])*d['nu_sigma_f'][h])
        for i in range(C):
            A[2*g+1, 2*G+i] = -fl(d['chi'][i][g]*d['lam'][i])
            A[2*G+i, 2*g] = fl(d['beta'][i][g]*d['nu_sigma_f'][g]/d['u'])
    for i in range(C):
        A[2*G+i, 2*G+i] = -(fl(d['lam'][i])+s)/fl(d['u'])
    return A


def kappa(med: dict, pre: list[dict], omegas=(0.,), f: float = 1.) -> float:
    """max over omegas of max |Re eig| of the system matrix (1/cm)."""
    import numpy as np
    return max(float(np.abs(np.linalg.eigvals(system_matrix(med, pre, f, w)).real).max())
               for w in omegas)


def conditioning_bound(regions: list, pre: list[dict], omegas=(0.,), f: float = 1.,
                       C: float = 1e3) -> float:
    """C*eps*exp(sum_r kappa_r L_r), eps = 2**-52, kappa_r = max over
    omegas of max |Re eig A_r(omega)|: the gate of two exact double-precision
    solves (single shooting, expm composite, det-sign roots) on slabs of
    100 cm and longer (TASK-20261004-01 post-results rule, C = 1e3).
    regions: [(x0, x1, medium)]."""
    import math
    kl = sum(kappa(med, pre, omegas, f)*(x1-x0) for x0, x1, med in regions)
    return C*2.**-52*math.exp(kl)


# ---------------------------------------------------------------------------
# finite slab: steady fundamental and harmonic response in decimal
# (TASK-20261004-01 P3 test-author; the truth of the root-aware tests)
# ---------------------------------------------------------------------------
#
# The same single-shooting transfer matrix as slab_det, carried further: the
# null state at the decimal root, its exact cell averages on a uniform mesh,
# and the harmonic response to a modulation delta_sigma_a(t) of one group's
# absorption about that state. Linearizing (sigma_a + delta) (phi0 + dphi)
# in J_g' = (s/v_g + sigma_a,g + ...) phi_g - ... - q_g puts
# + delta*phi0_g(x) on the J_g row: the response y = (dphi_g, dJ_g, dC_i)
# obeys y' = A(omega) y + B y0 with B[J_g, phi_g] = delta, y0 the steady
# state (y0' = A(0) y0), J_g(0) = J_g(L) = 0 and C_i(0) = H_i C_i(L),
# H_i = r exp(-(lambda_i + i omega) tau) (0 for an open inlet). The steady
# state is oriented and scaled to a unit fission production integral,
# sum_g int nu_sigma_f,g phi0_g dx = +1 (positive for a positive fundamental).
# Complex arithmetic by the real embedding y = yr + i yi: with
# A(omega) = A(0) + i W, the real state (yr, yi, y0) obeys
#   yr' = A0 yr - W yi + B y0,  yi' = W yr + A0 yi,  y0' = A0 y0,
# so every step is a real Decimal matrix exponential (_expm). Exact cell
# averages: expm([[P, 0], [E, 0]] dx) has the integral of E exp(P t) over
# [0, dx] as its lower-left block (E selects the averaged components).


def _vec_dec(x) -> D_:
    return _dec(Fraction(float(x)))


def _dyn_imag(d: dict, omega) -> list:
    """W = Im A(omega): omega/v_g on (J_g, phi_g), -omega/u on (C_i, C_i)."""
    G, C = d['G'], d['C']
    n = 2*G+C
    w = _vec_dec(omega)
    W = [[D_(0)]*n for _ in range(n)]
    for g in range(G):
        W[2*g+1][2*g] = w/_dec(d['v'][g])
    for i in range(C):
        W[2*G+i][2*G+i] = -w/_dec(d['u'])
    return W


def _block(rows: list) -> list:
    """Assemble a block matrix from a list of block rows (lists of
    equally tall Decimal matrices; None is a zero block of the right size)."""
    out = []
    widths = []
    for brow in rows:
        for j, b in enumerate(brow):
            if b is not None:
                while len(widths) <= j:
                    widths.append(None)
                widths[j] = len(b[0])
    for brow in rows:
        h = next(len(b) for b in brow if b is not None)
        for i in range(h):
            line = []
            for j, b in enumerate(brow):
                line += (b[i] if b is not None else [D_(0)]*widths[j])
            out.append(line)
    return out


def _solve_dec(A: list, b: list) -> list:
    """Gaussian elimination with partial pivoting in Decimal."""
    n = len(A)
    M = [list(A[i])+[b[i]] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(M[i][k]))
        if M[p][k] == 0:
            raise AssertionError('singular system')
        M[k], M[p] = M[p], M[k]
        for i in range(k+1, n):
            fac = M[i][k]/M[k][k]
            if fac:
                M[i] = [M[i][j]-fac*M[k][j] for j in range(n+1)]
    x = [D_(0)]*n
    for i in range(n-1, -1, -1):
        acc = M[i][n]
        for j in range(i+1, n):
            acc -= M[i][j]*x[j]
        x[i] = acc/M[i][i]
    return x


def _null_dec(M: list) -> list:
    """Null vector of a numerically singular square Decimal matrix: complete
    pivoting; the last (smallest) pivot is dropped and its variable set to 1."""
    n = len(M)
    A = [row[:] for row in M]
    cols = list(range(n))
    for k in range(n-1):
        bi, bj = max(((i, j) for i in range(k, n) for j in range(k, n)),
                     key=lambda ij: abs(A[ij[0]][ij[1]]))
        A[k], A[bi] = A[bi], A[k]
        for row in A:
            row[k], row[bj] = row[bj], row[k]
        cols[k], cols[bj] = cols[bj], cols[k]
        for i in range(k+1, n):
            fac = A[i][k]/A[k][k]
            if fac:
                A[i] = [A[i][j]-fac*A[k][j] for j in range(n)]
    y = [D_(0)]*n
    y[n-1] = D_(1)
    for k in range(n-2, -1, -1):
        acc = D_(0)
        for j in range(k+1, n):
            acc += A[k][j]*y[j]
        y[k] = -acc/A[k][k]
    x = [D_(0)]*n
    for k in range(n):
        x[cols[k]] = y[k]
    return x


def _matvec(A: list, x: list) -> list:
    return [sum((a*b for a, b in zip(row, x)), D_(0)) for row in A]


def _h_loop(pre: list[dict], tau, r, omega) -> list:
    """(Re H_i, Im H_i) per family, H_i = r exp(-(lambda_i + i omega) tau)."""
    out = []
    for p in pre:
        if tau is None:
            out.append((D_(0), D_(0)))
            continue
        mag = _vec_dec(r)*(-_vec_dec(p['lambda'])*_vec_dec(tau)).exp()
        th = _vec_dec(omega)*_vec_dec(tau)
        rot = _expm([[D_(0), -th], [th, D_(0)]], D_(1))     # [[cos, -sin], [sin, cos]]
        out.append((mag*rot[0][0], -mag*rot[1][0]))
    return out


def _pieces(regions: list, n_cells: int) -> tuple:
    """The uniform mesh of n_cells over [0, L] cut at the region boundaries
    (exact binary values of the doubles given): per cell, its pieces
    (region index, length) in flow order, so that cell averages and the
    transition over [0, L] use one geometry (a boundary that is not on a
    cell edge, e.g. 0.4*132 = 52.800000000000004, splits that cell exactly).
    Returns (dx, cells) with cells a list of [(region, length Fraction)]."""
    L = Fraction(float(regions[-1][1]))
    bounds = [(Fraction(float(x0)), Fraction(float(x1))) for x0, x1, _ in regions]
    cells = []
    for c in range(n_cells):
        a, b = L*c/n_cells, L*(c+1)/n_cells
        pieces = []
        for k, (x0, x1) in enumerate(bounds):
            lo, hi = max(a, x0), min(b, x1)
            if hi > lo:
                pieces.append((k, hi-lo))
        cells.append(pieces)
    return L/n_cells, cells


class _Propagator:
    """expm(F_r*h) of one augmented matrix per region, cached by length."""

    def __init__(self, mats: list):
        self.mats = mats
        self.cache = {}

    def __call__(self, r: int, h: Fraction) -> list:
        key = (r, h)
        if key not in self.cache:
            self.cache[key] = _expm(self.mats[r], _dec(h))
        return self.cache[key]


def _march(prop: _Propagator, cells: list, dim: int, x0: list) -> tuple:
    """March the augmented state [x; q] (q the running integrals of the
    selected components, reset per cell) over the cells: returns the
    per-cell integrals and the transition matrix over [0, L] (dim x dim)
    applied to x0 (the end state)."""
    x = list(x0)
    ints = []
    for pieces in cells:
        acc = None
        for r, h in pieces:
            E = prop(r, h)
            q = [sum((E[i][j]*x[j] for j in range(dim)), D_(0)) for i in range(dim, len(E))]
            acc = q if acc is None else [s+t for s, t in zip(acc, q)]
            x = [sum((E[i][j]*x[j] for j in range(dim)), D_(0)) for i in range(dim)]
        ints.append(acc)
    return ints, x


def _transition(prop: _Propagator, cells: list, dim: int) -> list:
    """dim x dim transition over [0, L] through the same pieces."""
    T = [[D_(1) if i == j else D_(0) for j in range(dim)] for i in range(dim)]
    for pieces in cells:
        for r, h in pieces:
            E = prop(r, h)
            T = _matmul([row[:dim] for row in E[:dim]], T)
    return T


def _augmented(P: list, sel: list) -> list:
    """[[P, 0], [sel, 0]]: expm of it carries the integral of sel*exp(P t)."""
    k = len(sel)
    return _block([[P, None], [sel, [[D_(0)]*k for _ in range(k)]]])


def slab_fundamental(regions: list, pre: list[dict], tau, r, f0: float,
                     prec: int = 60, bc=REFLECTING, rel: float = 1e-3) -> dict:
    """The decimal fundamental near the double scale f0: the root f of
    slab_det (slab_critical_scale), the null state y0 at x = 0 (phi_g, J_g = 0,
    C_i) scaled to a unit fission production integral, and whether its flux
    is positive in every group at 161 points (it must be: the fundamental).
    Returns dict(f, y0, positive, prec, regions, pre, tau, r, bc).
    bc: the faces (slab_det); on a zero_flux face the flux is zero, so the
    face point is left out of the 161 and the outward slope is required
    instead (J_g(0) > 0 on the left, J_g(L) < 0 on the right, every group).
    rel: slab_critical_scale's bracketing step (a smaller one resolves a
    root near another, e.g. a higher mode's)."""
    f = slab_critical_scale(regions, pre, tau, r, f0, prec=prec, bc=bc, rel=rel)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        datas = [medium_data(med, pre) for _, _, med in regions]
        G, C = datas[0]['G'], datas[0]['C']
        n = 2*G+C
        A0 = [_steady_matrix(d, f) for d in datas]
        T = [[D_(1) if i == j else D_(0) for j in range(n)] for i in range(n)]
        for (x0, x1, _), a in zip(regions, A0):
            T = _matmul(_expm(a, _dec(Fraction(float(x1))-Fraction(float(x0)))), T)
        cols = _face_columns(bc, G, C)
        rows = [[T[_face_row(bc, g)][c] for c in cols] for g in range(G)]
        for i, (hr, _) in enumerate(_h_loop(pre, tau, r, 0.)):
            row = [-hr*T[2*G+i][c] for c in cols]
            row[G+i] += 1
            rows.append(row)
        v = _null_dec(rows)
        y0 = [D_(0)]*n
        for k, c in enumerate(cols):
            y0[c] = v[k]
        # production integral, region by region (exact integral of nsf . phi)
        prod = D_(0)
        y = y0
        for (x0, x1, _), a, d in zip(regions, A0, datas):
            h = _dec(Fraction(float(x1))-Fraction(float(x0)))
            w = [D_(0)]*n
            for g in range(G):
                w[2*g] = _dec(d['nu_sigma_f'][g])
            E = _expm(_augmented(a, [w]), h)
            prod += sum((E[n][j]*y[j] for j in range(n)), D_(0))
            y = [sum((E[i][j]*y[j] for j in range(n)), D_(0)) for i in range(n)]
        y0 = [x/prod for x in y0]
        # positivity on 161 points (states propagated region by region: the
        # region's first point from its left edge, then in steps of L/160)
        L = Fraction(float(regions[-1][1]))
        step = L/160
        positive = True
        y = y0
        for (x0, x1, _), a in zip(regions, A0):
            fx0, fx1 = Fraction(float(x0)), Fraction(float(x1))
            xs = [L*k/160 for k in range(161) if fx0 <= L*k/160 <= fx1]
            if xs:
                s = _matvec(_expm(a, _dec(xs[0]-fx0)), y)
                E = _expm(a, _dec(step))
                for xk in xs:
                    face = ((xk == 0 and bc[0] == 'zero_flux')
                            or (xk == L and bc[1] == 'zero_flux'))
                    if face:          # phi = 0 there: the outward slope instead
                        sgn = 1 if xk == 0 else -1
                        positive &= all(sgn*s[2*g+1] > 0 for g in range(G))
                    else:
                        positive &= all(s[2*g] > 0 for g in range(G))
                    s = _matvec(E, s)
            y = _matvec(_expm(a, _dec(fx1-fx0)), y)
    return dict(f=f, y0=y0, positive=positive, prec=prec, regions=regions, pre=pre,
                tau=tau, r=r, bc=tuple(bc))


def slab_steady_cells(fund: dict, n_cells: int) -> list:
    """(G, n_cells) floats: exact cell averages of the unit-production
    fundamental's group fluxes on a uniform mesh."""
    regions, pre = fund['regions'], fund['pre']
    with decimal.localcontext() as ctx:
        ctx.prec = fund['prec']
        dx, cells = _pieces(regions, n_cells)
        datas = [medium_data(med, pre) for _, _, med in regions]
        G, C = datas[0]['G'], datas[0]['C']
        n = 2*G+C
        sel = [[D_(1) if j == 2*g else D_(0) for j in range(n)] for g in range(G)]
        prop = _Propagator([_augmented(_steady_matrix(d, fund['f']), sel) for d in datas])
        ints, _ = _march(prop, cells, n, fund['y0'])
        return [[float(q[g]/_dec(dx)) for q in ints] for g in range(G)]


def slab_harmonic_cells(fund: dict, n_cells: int, omega: float, group: int = 0,
                        delta: float = 1.) -> list:
    """(G, n_cells) complex: exact cell averages of the response of every
    group's flux to delta_sigma_a = delta in `group` (the forcing
    -delta*phi0_group on that group's neutron balance) at omega (rad/s,
    exp(+i omega t)) about the unit-production fundamental (see above)."""
    regions, pre, tau, r = fund['regions'], fund['pre'], fund['tau'], fund['r']
    with decimal.localcontext() as ctx:
        ctx.prec = fund['prec']
        dx, cells = _pieces(regions, n_cells)
        datas = [medium_data(med, pre) for _, _, med in regions]
        G, C = datas[0]['G'], datas[0]['C']
        n = 2*G+C
        Z = [[D_(0)]*n for _ in range(n)]
        B = [row[:] for row in Z]
        B[2*group+1][2*group] = _vec_dec(delta)
        sel = []
        for g in range(G):                       # Re phi_g, Im phi_g
            sel.append([D_(1) if j == 2*g else D_(0) for j in range(3*n)])
            sel.append([D_(1) if j == n+2*g else D_(0) for j in range(3*n)])
        mats = []
        for d in datas:
            a0 = _steady_matrix(d, fund['f'])
            W = _dyn_imag(d, omega)
            mW = [[-x for x in row] for row in W]
            mats.append(_augmented(_block([[a0, mW, B], [W, a0, Z], [Z, Z, a0]]), sel))
        prop = _Propagator(mats)
        T = _transition(prop, cells, 3*n)
        # unknowns X(0)[:2n] = (yr(0), yi(0)); X(0)[2n:] = y0 (given)
        y0 = fund['y0']
        H = _h_loop(pre, tau, r, omega)

        def row_of(i):                          # T[i] split: unknown part, known part
            return T[i][:2*n], sum((T[i][2*n+j]*y0[j] for j in range(n)), D_(0))
        bc = fund.get('bc', REFLECTING)
        left = [1 if bc[0] == 'reflecting' else 0]*G   # J_g (1) or phi_g (0)
        A, b = [], []
        for part in (0, n):                     # J_g(0) = 0 or phi_g(0) = 0 (re, im)
            for g in range(G):
                A.append([D_(1) if j == part+2*g+left[g] else D_(0) for j in range(2*n)])
                b.append(D_(0))
        for part in (0, n):                     # J_g(L) = 0 or phi_g(L) = 0 (re, im)
            for g in range(G):
                u, c = row_of(part+_face_row(bc, g))
                A.append(u)
                b.append(-c)
        for i, (hr, hi) in enumerate(H):        # C_i(0) - H_i C_i(L) = 0
            ur, cr = row_of(2*G+i)
            ui, ci = row_of(n+2*G+i)
            # real part: yr_c(0) - (hr*Cr(L) - hi*Ci(L)) = 0
            row = [-(hr*x-hi*y) for x, y in zip(ur, ui)]
            row[2*G+i] += 1
            A.append(row)
            b.append(hr*cr-hi*ci)
            # imaginary part: yi_c(0) - (hr*Ci(L) + hi*Cr(L)) = 0
            row = [-(hr*y+hi*x) for x, y in zip(ur, ui)]
            row[n+2*G+i] += 1
            A.append(row)
            b.append(hr*ci+hi*cr)
        X = _solve_dec(A, b)+list(y0)
        ints, _ = _march(prop, cells, 3*n, X)
        ddx = _dec(dx)
        return [[complex(float(q[2*g]/ddx), float(q[2*g+1]/ddx)) for q in ints]
                for g in range(G)]


# ---------------------------------------------------------------------------
# point values and component cell averages of the steady fundamental
# (TASK-20261023-01 P1 repair, the test author's addition; the functions
# above are unchanged)
# ---------------------------------------------------------------------------

def slab_steady_points(fund: dict, xs) -> list:
    """(len(xs), 2G + C) floats: the unit-production fundamental's state
    (phi_1, J_1, ..., phi_G, J_G, C_1, ..., C_C) at the points xs (in
    [0, L], exact binary values of the doubles given), propagated from y0
    at x = 0 region by region (expm in decimal at the fundamental's
    precision)."""
    regions, pre = fund['regions'], fund['pre']
    with decimal.localcontext() as ctx:
        ctx.prec = fund['prec']
        datas = [medium_data(med, pre) for _, _, med in regions]
        A0 = [_steady_matrix(d, fund['f']) for d in datas]
        bounds = [(Fraction(float(x0)), Fraction(float(x1))) for x0, x1, _ in regions]
        starts = []                    # the state at each region's left edge
        y = list(fund['y0'])
        for (x0, x1), a in zip(bounds, A0):
            starts.append(y)
            y = _matvec(_expm(a, _dec(x1-x0)), y)
        out = []
        for x in xs:
            fx = Fraction(float(x))
            k = next((i for i, (x0, x1) in enumerate(bounds) if x0 <= fx <= x1), None)
            if k is None:
                raise ValueError(f'point {x!r} outside [0, L]')
            dx = fx-bounds[k][0]
            s = starts[k] if dx == 0 else _matvec(_expm(A0[k], _dec(dx)), starts[k])
            out.append([float(v) for v in s])
        return out


def slab_steady_component_cells(fund: dict, n_cells: int, comps) -> list:
    """(len(comps), n_cells) floats: exact cell averages of the
    unit-production fundamental's state components comps (indices into
    (phi_1, J_1, ..., phi_G, J_G, C_1, ..., C_C)) on a uniform mesh; with
    comps = (0, 2, ..., 2G - 2) the values of slab_steady_cells."""
    regions, pre = fund['regions'], fund['pre']
    with decimal.localcontext() as ctx:
        ctx.prec = fund['prec']
        dx, cells = _pieces(regions, n_cells)
        datas = [medium_data(med, pre) for _, _, med in regions]
        G, C = datas[0]['G'], datas[0]['C']
        n = 2*G+C
        sel = [[D_(1) if j == int(c) else D_(0) for j in range(n)] for c in comps]
        prop = _Propagator([_augmented(_steady_matrix(d, fund['f']), sel) for d in datas])
        ints, _ = _march(prop, cells, n, fund['y0'])
        return [[float(q[k]/_dec(dx)) for q in ints] for k in range(len(comps))]
