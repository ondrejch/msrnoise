"""Independent extended-precision truths of the infinite-fuel-speed
(u = infinity) flowing slab, for the TASK-20261003-01 P4c-U tests
(tests/test_uinf.py; the module under test is msrnoise.uinf). Test helper,
not a test module; written by the P4c-U test author from the card (addendum
"P4c addendum - the u = infinity method after P4b", U.0.5 and U.4) and the
documented msrnoise equations. No msrnoise or numpy code is imported or
reproduced, and none of the planner's or implementer's scripts.

The truths need mpmath. The suite does not import this module: it reads the
values computed here from tests/fixtures/uinf_references.json, written by
tests/fixtures/make_uinf_references.py (run it with any python that has
mpmath, e.g. the test environment, which has it since mpmath joined the
``test`` extra on 2026-10-31; the P1/P4b precedent).

Model (msrnoise notation; x in [0, L]; exp(+i omega t), s = i omega;
J = +D phi'; G groups, families i = 1..C):

    J' = M(s) phi - Q - q delta(x - x0) + sigma(x),
    M(s)[g, g] = s/v_g + sigma_a,g + sum_{h != g} S[h, g]
                 - chi_p,g (1 - beta_g) F_g,
    M(s)[g, h] = -S[g, h] - chi_p,g (1 - beta_h) F_h          (h != g),
    Q_g = sum_i chi_ig lambda_i C_i     (uniform: the circuit is mixed),
    (lambda_i + s) T C_i = sum_h beta_ih (F_h int_0^L phi_h dx
                                          + dF_h int_0^L phi0_h e^{-ikx} dx),

with S[g, h] the scatter from h into g, F = f nu_sigma_f (f the common
nu_sigma_f factor), beta_h = sum_i beta_ih, T = L + loop_length. An open
inlet (loop_length None) has C = 0 and keeps the (1 - beta_h) in M. The
point source is the jump [J_group] = -q at x0; the propagating forcing
dSigma_a exp(-i k x), dnu_sigma_f exp(-i k x) about the steady state phi0
(unit fission production sum_g F_g int phi0_g = 1) is
sigma(x) = (diag(dSigma_a) - chi_p ((1 - beta) * dF)^T) phi0(x) e^{-ikx}.

Method (neither msrnoise's multiple shooting of the augmented state
(phi, J, I, K) nor any state-matrix exponential): with N = D^-1 M(s) the
neutron equation phi'' = N phi - D^-1 Q (a uniform source) has the exact
transfer

    phi(x) = Cf phi(xa) + Sf D^-1 J(xa) - Pf D^-1 Q,
    J(x)   = M Sf phi(xa) + D Cf D^-1 J(xa) - D Sf D^-1 Q,
    int_xa^x phi = Sf phi(xa) + Pf D^-1 J(xa) - Rf D^-1 Q,

xi = x - xa, Cf = cosh(sqrt(N) xi), Sf = sinh(sqrt(N) xi)/sqrt(N),
Pf = (Cf - 1)/N, Rf = (Sf - xi)/N: entire functions of N (no branch, no
pole), evaluated on N's eigen-decomposition (mpmath.eig) at 160 digits
(the S021 fast slab spans e^217). The unknowns (phi(0), J(0), C) solve
the face rows, the closures (and for a point source the jump), so the
steady determinant is an entire, continuous function of f: its roots are
bracketed on a fine geometric grid and refined (Illinois) to 1e-45. The
steady state is the SVD null vector at the root. The propagating forcing
is carried by the exact particular solution: phi0 is a sum of
exponentials e^{+-kappa_j x} (kappa_j^2 the eigenvalues of N(0)) and a
constant, so each term b e^{nu x} of sigma (nu = +-kappa_j - i k, or -i k)
has the particular solution (D nu^2 - M(s))^-1 b e^{nu x}.
Self-checks (generator): the ODE residual by numerical differentiation
(mpmath.diff), the integral by quadrature (mpmath.quad), the faces, the
jump and the closures, and the same truths at 200 digits.
"""
from __future__ import annotations

try:                                    # pragma: no cover - environment dependent
    import mpmath as mp
except ImportError:                     # the suite reads the JSON fixture instead
    mp = None

DPS = 160
SCAN_DPS = 130


def _need():
    if mp is None:
        raise ImportError('exact_uinf needs mpmath (the suite reads '
                          'tests/fixtures/uinf_references.json instead)')


def _m(x):
    """mpf of a double (exact), a decimal string or an int."""
    return mp.mpf(x) if not isinstance(x, mp.mpf) else x


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

class Slab:
    """A uniform u = infinity slab. Every input is a double (taken exactly),
    a decimal string or an int. families: dicts beta (per group), chi (per
    group), lam. loop None: open inlet."""

    def __init__(self, *, D, v, sigma_a, nu_sigma_f, scatter, chi_prompt,
                 families, L, loop, left, right):
        _need()
        self.G = len(D)
        self.D = [_m(d) for d in D]
        self.v = [_m(x) for x in v]
        self.sa = [_m(x) for x in sigma_a]
        self.nsf = [_m(x) for x in nu_sigma_f]
        self.S = [[_m(x) for x in row] for row in scatter]
        self.chi_p = [_m(x) for x in chi_prompt]
        allf = [dict(beta=[_m(b) for b in f['beta']], chi=[_m(c) for c in f['chi']],
                     lam=_m(f['lam'])) for f in families]
        self.beta_h = [sum((f['beta'][h] for f in allf), mp.mpf(0)) for h in range(self.G)]
        self.L = _m(L)
        self.open = loop is None
        self.T = None if loop is None else self.L+_m(loop)
        self.fams = [] if loop is None else allf
        self.nC = len(self.fams)
        if left not in ('zero_flux', 'reflecting') or right not in ('zero_flux', 'reflecting'):
            raise ValueError('faces: zero_flux or reflecting')
        self.left, self.right = left, right

    # -- operators ----------------------------------------------------------

    def ops(self, f, s):
        G = self.G
        f = _m(f) if not isinstance(f, (mp.mpf, mp.mpc)) else f
        F = [f*n for n in self.nsf]
        M = mp.matrix(G, G)
        for g in range(G):
            out = sum((self.S[h][g] for h in range(G) if h != g), mp.mpf(0))
            M[g, g] = s/self.v[g]+self.sa[g]+out
            for h in range(G):
                if h != g:
                    M[g, h] -= self.S[g][h]
                M[g, h] -= self.chi_p[g]*(1-self.beta_h[h])*F[h]
        N = mp.matrix(G, G)
        for g in range(G):
            for h in range(G):
                N[g, h] = M[g, h]/self.D[g]
        if G == 1:
            q, V = [N[0, 0]], mp.matrix([[1]])
        else:
            q, V = mp.eig(N)
        Vi = mp.inverse(V)
        return dict(f=f, s=s, F=F, M=M, N=N, q=list(q), V=V, Vi=Vi)

    def _funcs(self, o, xi):
        """Cf, Sf, Pf, Rf at xi (G x G)."""
        cs = [_scalar(q, xi) for q in o['q']]
        V, Vi = o['V'], o['Vi']
        out = []
        for k in range(4):
            out.append(V*mp.diag([c[k] for c in cs])*Vi)
        return out

    def _nz(self) -> int:
        return 2*self.G+self.nC+1

    def _start(self):
        """Affine (phi, J) at x = 0 in the unknowns z = (phi(0), J(0), C, 1)."""
        G, nz = self.G, self._nz()
        P, J = mp.matrix(G, nz), mp.matrix(G, nz)
        for g in range(G):
            P[g, g] = 1
            J[g, G+g] = 1
        return P, J

    def _qa(self):
        """The uniform delayed source Q (G x nz) in the unknowns."""
        G, nz = self.G, self._nz()
        Q = mp.matrix(G, nz)
        for i, fam in enumerate(self.fams):
            for g in range(G):
                Q[g, 2*G+i] = fam['chi'][g]*fam['lam']
        return Q

    def _step(self, o, P, J, xi):
        """Affine (phi, J, int phi) at xa + xi from (phi, J) at xa."""
        Cf, Sf, Pf, Rf = self._funcs(o, xi)
        Dinv = mp.diag([1/d for d in self.D])
        Dm = mp.diag(self.D)
        DJ = Dinv*J
        DQ = Dinv*self._qa()
        phi = Cf*P+Sf*DJ-Pf*DQ
        Jn = o['M']*Sf*P+Dm*Cf*DJ-Dm*Sf*DQ
        I = Sf*P+Pf*DJ-Rf*DQ
        return phi, Jn, I

    def _closure_rows(self, o, I_L):
        """(lambda_i + s) T C_i - sum_h beta_ih F_h int phi_h (affine rows)."""
        G, nz = self.G, self._nz()
        rows = []
        for i, fam in enumerate(self.fams):
            r = mp.matrix(1, nz)
            r[0, 2*G+i] = (fam['lam']+o['s'])*self.T
            for h in range(G):
                for c in range(nz):
                    r[0, c] -= fam['beta'][h]*o['F'][h]*I_L[h, c]
            rows.append(r)
        return rows

    @staticmethod
    def _stack(rows):
        nz = rows[0].cols
        A = mp.matrix(len(rows), nz)
        for i, r in enumerate(rows):
            for c in range(nz):
                A[i, c] = r[0, c] if r.rows == 1 else r[c]
        return A

    @staticmethod
    def _row(A, i):
        r = mp.matrix(1, A.cols)
        for c in range(A.cols):
            r[0, c] = A[i, c]
        return r

    # -- the steady problem -------------------------------------------------

    def steady_matrix(self, f):
        o = self.ops(f, mp.mpf(0))
        P0, J0 = self._start()
        PL, JL, IL = self._step(o, P0, J0, self.L)
        rows = []
        for g in range(self.G):
            rows.append(self._row(P0 if self.left == 'zero_flux' else J0, g))
        for g in range(self.G):
            rows.append(self._row(PL if self.right == 'zero_flux' else JL, g))
        rows += self._closure_rows(o, IL)
        A = self._stack(rows)
        n = A.rows
        B = mp.matrix(n, n)
        for i in range(n):
            for c in range(n):
                B[i, c] = mp.re(A[i, c])       # the steady system is real
        return o, B, IL

    def det(self, f):
        _, B, _ = self.steady_matrix(f)
        return mp.re(mp.det(B))

    def roots(self, lo, hi, n_grid, count, rtol='1e-45'):
        """The first `count` sign changes of det in the factor f on the
        geometric grid lo..hi (n_grid cells, SCAN_DPS digits), refined
        (Illinois) at the ambient precision."""
        found = []
        dps = mp.mp.dps
        with mp.workdps(SCAN_DPS):
            r = (_m(hi)/_m(lo))**(mp.mpf(1)/n_grid)
            a, fa = _m(lo), self.det(_m(lo))
            for k in range(1, n_grid+1):
                b = _m(lo)*r**k
                fb = self.det(b)
                if fa == 0:
                    found.append((a, a))
                elif fa*fb < 0:
                    found.append((a, b))
                if len(found) >= count:
                    break
                a, fa = b, fb
        out = []
        with mp.workdps(dps):
            for a, b in found:
                if a == b:
                    out.append(a)
                    continue
                out.append(_illinois(self.det, a, b, _m(rtol)))
        return out

    def state(self, f):
        """The steady null state at f, unit fission production."""
        o, B, IL = self.steady_matrix(f)
        U, Sv, Vt = mp.svd_r(B)
        n = B.rows
        z = mp.matrix(self._nz(), 1)
        for c in range(n):
            z[c] = Vt[n-1, c]
        z[n] = 0
        prod = mp.mpf(0)
        for h in range(self.G):
            prod += o['F'][h]*sum(IL[h, c]*z[c] for c in range(self._nz()))
        for c in range(self._nz()):
            z[c] = z[c]/prod
        return Steady(self, o, z, Sv)


class Steady:
    """The normalized steady state of a Slab at factor f."""

    def __init__(self, slab: Slab, o, z, sv):
        self.slab, self.o, self.z, self.sv = slab, o, z, sv
        self.P0, self.J0 = slab._start()

    def _eval(self, A):
        return [sum(A[g, c]*self.z[c] for c in range(self.z.rows)) for g in range(A.rows)]

    def at(self, x):
        """(phi (G), J (G)) at x."""
        P, J, _ = self.slab._step(self.o, self.P0, self.J0, _m(x))
        return [mp.re(v) for v in self._eval(P)], [mp.re(v) for v in self._eval(J)]

    def integral(self, x):
        _, _, I = self.slab._step(self.o, self.P0, self.J0, _m(x))
        return [mp.re(v) for v in self._eval(I)]

    def cell(self, xa, xb):
        a, b = self.integral(xa), self.integral(xb)
        w = _m(xb)-_m(xa)
        return [(b[g]-a[g])/w for g in range(self.slab.G)]

    def C(self):
        G = self.slab.G
        return [mp.re(self.z[2*G+i]) for i in range(self.slab.nC)]

    def production(self):
        I = self.integral(self.slab.L)
        return sum(self.o['F'][h]*I[h] for h in range(self.slab.G))

    def lobes(self, n=2000):
        """Per group (min, max) of phi over n+1 interior points, the state
        divided by its entry of largest |phi| over all groups."""
        L = self.slab.L
        xs = [L*k/n for k in range(1, n)]
        vals = [self.at(x)[0] for x in xs]
        G = self.slab.G
        piv = max((v[g] for v in vals for g in range(G)), key=abs)
        return [(min(v[g]/piv for v in vals), max(v[g]/piv for v in vals))
                for g in range(G)]

    def positive(self, n=2000) -> bool:
        lob = self.lobes(n)
        return all(lo > 0 for lo, _ in lob)

    def modal(self):
        """phi0(x) = sum_m vec_m e^{e_m x}: list of (exponent, vector)."""
        sl, o, z = self.slab, self.o, self.z
        G = sl.G
        a0 = mp.matrix([z[g] for g in range(G)])
        j0 = mp.matrix([z[G+g] for g in range(G)])
        Q = sl._qa()
        q0 = mp.matrix([sum(Q[g, c]*z[c] for c in range(z.rows)) for g in range(G)])
        Dinv = mp.diag([1/d for d in sl.D])
        u = o['Vi']*a0
        w = o['Vi']*(Dinv*j0)
        y = o['Vi']*(Dinv*q0)
        terms = []
        const = mp.matrix(G, 1)
        for j in range(G):
            kap = mp.sqrt(o['q'][j])
            vec = mp.matrix([o['V'][g, j] for g in range(G)])
            plus = u[j]/2+w[j]/(2*kap)-y[j]/(2*kap**2)
            minus = u[j]/2-w[j]/(2*kap)-y[j]/(2*kap**2)
            terms.append((kap, vec*plus))
            terms.append((-kap, vec*minus))
            const += vec*(y[j]/kap**2)
        terms.append((mp.mpf(0), const))
        return terms


def _scalar(q, xi):
    """cosh(z), sinh(z)/sqrt(q), (cosh z - 1)/q, (sinh(z)/sqrt(q) - xi)/q,
    z = sqrt(q) xi (even in sqrt(q): no branch)."""
    xi = _m(xi)
    z2 = q*xi*xi
    if abs(z2) < mp.mpf('1e-12'):
        c = s = p = r = mp.mpf(0)
        t = mp.mpf(1)
        for k in range(0, 30):
            c += t/mp.factorial(2*k)
            s += t/mp.factorial(2*k+1)
            p += t/mp.factorial(2*k+2)
            r += t/mp.factorial(2*k+3)
            t *= z2
        return c, xi*s, xi*xi*p, xi**3*r
    z = mp.sqrt(z2)
    ch = mp.cosh(z)
    shz = mp.sinh(z)/z
    return ch, xi*shz, (ch-1)/q, xi*(shz-1)/q


def _illinois(fun, a, b, rtol):
    fa, fb = fun(a), fun(b)
    for _ in range(400):
        c = (a*fb-b*fa)/(fb-fa)
        fc = fun(c)
        if fc == 0:
            return c
        if fc*fb < 0:
            a, fa = b, fb
        else:
            fa = fa/2
        b, fb = c, fc
        if abs(b-a) < rtol*abs(b):
            return b
    raise RuntimeError('Illinois did not converge')


# ---------------------------------------------------------------------------
# point sources
# ---------------------------------------------------------------------------

class PointSource:
    """The response to strength*delta(x - x0) in group `group` at s."""

    def __init__(self, slab: Slab, f, omega, x0, group: int, strength=1):
        G, nz = slab.G, slab._nz()
        self.slab = slab
        s = mp.mpc(0, _m(omega))
        o = slab.ops(_m(f), s)
        self.o, self.x0 = o, _m(x0)
        P0, J0 = slab._start()
        P1, J1, I1 = slab._step(o, P0, J0, self.x0)
        J1 = J1.copy()
        J1[group, nz-1] -= _m(strength)
        P2, J2, I2 = slab._step(o, P1, J1, slab.L-self.x0)
        IL = I1+I2
        rows = [slab._row(P0 if slab.left == 'zero_flux' else J0, g) for g in range(G)]
        rows += [slab._row(P2 if slab.right == 'zero_flux' else J2, g) for g in range(G)]
        rows += slab._closure_rows(o, IL)
        A = slab._stack(rows)
        n = A.rows
        B = mp.matrix(n, n)
        rhs = mp.matrix(n, 1)
        for i in range(n):
            for c in range(n):
                B[i, c] = A[i, c]
            rhs[i] = -A[i, n]
        zn = mp.lu_solve(B, rhs)
        self.z = mp.matrix(nz, 1)
        for c in range(n):
            self.z[c] = zn[c]
        self.z[n] = 1
        self.P0, self.J0, self.P1, self.J1, self.IL = P0, J0, P1, J1, IL

    def _ev(self, A):
        return [sum(A[g, c]*self.z[c] for c in range(self.z.rows)) for g in range(A.rows)]

    def at(self, x):
        """(phi, J) at x; x >= x0 is downstream (msrnoise's convention)."""
        x = _m(x)
        if x < self.x0:
            P, J, _ = self.slab._step(self.o, self.P0, self.J0, x)
        else:
            P, J, _ = self.slab._step(self.o, self.P1, self.J1, x-self.x0)
        return self._ev(P), self._ev(J)

    def integral(self, x):
        x = _m(x)
        if x <= self.x0:
            return self._ev(self.slab._step(self.o, self.P0, self.J0, x)[2])
        I1 = self._ev(self.slab._step(self.o, self.P0, self.J0, self.x0)[2])
        I2 = self._ev(self.slab._step(self.o, self.P1, self.J1, x-self.x0)[2])
        return [a+b for a, b in zip(I1, I2)]

    def C(self):
        G = self.slab.G
        return [self.z[2*G+i] for i in range(self.slab.nC)]


# ---------------------------------------------------------------------------
# propagating forcing
# ---------------------------------------------------------------------------

def _expint(nu, x):
    """int_0^x e^{nu t} dt."""
    if nu == 0:
        return _m(x)
    return mp.expm1(nu*x)/nu


class Propagating:
    """The response to dSigma_a e^{-ikx}, dnu_sigma_f e^{-ikx} (absolute
    amplitudes, per group) about the steady state `st` at omega.

    dyn_factor: the nu_sigma_f factor of the dynamic operator M(s) alone
    (default None: the steady state's own factor, the model of record; a
    value like 1 + 2**-32 gives the dynamic-only sensitivity of the
    near-critical guard's S, with the steady state, the forcing and the
    A_0 - i k I block unchanged)."""

    def __init__(self, st: Steady, omega, k, dsa, dnsf, dyn_factor=None):
        slab = st.slab
        G, nz = slab.G, slab._nz()
        self.slab, self.st = slab, st
        s = mp.mpc(0, _m(omega))
        k = _m(k)
        o = slab.ops(st.o['f'] if dyn_factor is None else _m(dyn_factor), s)
        self.o = o
        dsa = [_m(x) for x in dsa]
        dF = [_m(x) for x in dnsf]
        Bf = mp.matrix(G, G)
        for g in range(G):
            Bf[g, g] += dsa[g]
            for h in range(G):
                Bf[g, h] -= slab.chi_p[g]*(1-slab.beta_h[h])*dF[h]
        self.Bf, self.k = Bf, k
        Dm = mp.diag(slab.D)
        terms = []                       # phi0 e^{-ikx} = sum vec e^{nu x}
        for e, vec in st.modal():
            terms.append((e-mp.mpc(0, 1)*k, vec))
        self.terms = terms
        part = []                        # particular: w e^{nu x}
        for nu, vec in terms:
            Am = Dm*nu**2-o['M']
            part.append((nu, mp.lu_solve(Am, Bf*vec)))
        self.part = part
        L = slab.L
        P0, J0 = slab._start()
        PL, JL, IL = slab._step(o, P0, J0, L)
        pp0, jp0 = self._p(0)
        ppL, jpL = self._p(L)
        ipL = self._pint(L)
        rows = []
        for side, P, J, pp, jp in (('left', P0, J0, pp0, jp0), ('right', PL, JL, ppL, jpL)):
            bc = slab.left if side == 'left' else slab.right
            for g in range(G):
                r = slab._row(P if bc == 'zero_flux' else J, g)
                r[0, nz-1] += pp[g] if bc == 'zero_flux' else jp[g]
                rows.append(r)
        # closures: the hom integral plus the particular one plus the forcing's
        f0 = [sum(vec[h]*_expint(nu, L) for nu, vec in terms) for h in range(G)]
        crow = slab._closure_rows(o, IL)
        for i, fam in enumerate(slab.fams):
            r = crow[i]
            for h in range(G):
                r[0, nz-1] -= fam['beta'][h]*(o['F'][h]*ipL[h]+dF[h]*f0[h])
            rows.append(r)
        A = slab._stack(rows)
        n = A.rows
        B = mp.matrix(n, n)
        rhs = mp.matrix(n, 1)
        for i in range(n):
            for c in range(n):
                B[i, c] = A[i, c]
            rhs[i] = -A[i, n]
        zn = mp.lu_solve(B, rhs)
        self.z = mp.matrix(nz, 1)
        for c in range(n):
            self.z[c] = zn[c]
        self.z[n] = 1
        self.P0, self.J0 = P0, J0

    def _p(self, x):
        x = _m(x)
        G = self.slab.G
        ph = [sum(w[g]*mp.exp(nu*x) for nu, w in self.part) for g in range(G)]
        j = [sum(self.slab.D[g]*nu*w[g]*mp.exp(nu*x) for nu, w in self.part) for g in range(G)]
        return ph, j

    def _pint(self, x):
        G = self.slab.G
        return [sum(w[g]*_expint(nu, _m(x)) for nu, w in self.part) for g in range(G)]

    def _ev(self, A):
        return [sum(A[g, c]*self.z[c] for c in range(self.z.rows)) for g in range(A.rows)]

    def at(self, x):
        P, J, _ = self.slab._step(self.o, self.P0, self.J0, _m(x))
        pp, jp = self._p(x)
        return ([a+b for a, b in zip(self._ev(P), pp)],
                [a+b for a, b in zip(self._ev(J), jp)])

    def integral(self, x):
        _, _, I = self.slab._step(self.o, self.P0, self.J0, _m(x))
        return [a+b for a, b in zip(self._ev(I), self._pint(x))]

    def cell(self, xa, xb):
        a, b = self.integral(xa), self.integral(xb)
        w = _m(xb)-_m(xa)
        return [(b[g]-a[g])/w for g in range(self.slab.G)]

    def C(self):
        G = self.slab.G
        return [self.z[2*G+i] for i in range(self.slab.nC)]


# ---------------------------------------------------------------------------
# self-checks (the generator records them)
# ---------------------------------------------------------------------------

def ode_residual(slab: Slab, o, at, xs, delayed, source=None):
    """max over xs and groups of |D phi'' - (M phi - Q + source(x))| /
    max|M phi|, phi'' by mpmath.diff of at(x)[0] (numerical, extended
    precision); delayed: the uniform Q vector; source(x): the forcing."""
    G = slab.G
    worst = mp.mpf(0)
    for x in xs:
        x = _m(x)
        phi = at(x)[0]
        d2 = [mp.diff(lambda t, g=g: at(t)[0][g], x, 2) for g in range(G)]
        Mphi = [sum(o['M'][g, h]*phi[h] for h in range(G)) for g in range(G)]
        src = source(x) if source is not None else [0]*G
        scale = max(abs(v) for v in Mphi)+max(abs(v) for v in delayed)
        for g in range(G):
            r = slab.D[g]*d2[g]-(Mphi[g]-delayed[g]+src[g])
            worst = max(worst, abs(r)/scale)
    return worst


def current_residual(slab: Slab, at, xs):
    """max |J - D phi'| / max|J| (phi' by mpmath.diff)."""
    G = slab.G
    worst = mp.mpf(0)
    for x in xs:
        x = _m(x)
        phi, J = at(x)
        d1 = [mp.diff(lambda t, g=g: at(t)[0][g], x, 1) for g in range(G)]
        scale = max(abs(v) for v in J)
        for g in range(G):
            worst = max(worst, abs(J[g]-slab.D[g]*d1[g])/scale)
    return worst
