"""Independent extended-precision truths for the two-group molten-salt slab
of Jonsson & Pazsit, ANE 38:1238-1251 (2011) ("S021"), for the
TASK-20261003-01 P4b tests (the multiple-shooting steady path). Test helper,
not a test module; written by the P4b test author from the card, the paper
and the documented msrnoise equations. No msrnoise or numpy code is
imported or reproduced.

The truths need mpmath. The default suite does not compute them: it reads
the values computed here from tests/fixtures/ms_2g_references.json, written by
tests/fixtures/make_ms_2g_references.py (run it with any python that has
mpmath, e.g. the test environment, which has it since mpmath joined the
``test`` extra on 2026-10-31; the P1 precedent). The S021 table and the
medium builders at the top import without mpmath.

Model (S021 Eq. (1), p. 1239, restated in msrnoise notation; x in [0, H],
the paper's x + a; exp(+i omega t), s = i omega; J = +D phi'; state
y = (phi1, J1, phi2, J2, C)):

    J1' = T1 phi1 - (1 - beta) F phi2 - lambda C,    T1 = f sa1 + SR + s/v1
    J2' = T2 phi2 - SR phi1,                          T2 = f sa2 + s/v2
    C'  = (beta F phi2 - (lambda + s) C)/u,           phi_g' = J_g/D_g

with Sigma_1 = sa1 + SR (S021's removal notation; msrnoise's sigma_a[0] is
Sigma_1 - Sigma_R and its scatter[1][0] = Sigma_R), sa2 = Sigma_2, F the
thermal nu_sigma_f (no fast fission; every neutron, prompt and delayed, born
fast), f the common sigma_a factor of msrnoise's criticality scan (sa1, sa2
scaled; the removal SR is not), faces zero flux (phi_g = 0) or reflecting
(J_g = 0), inlet C(0) = r exp(-(lambda + s) tau) C(H), tau = L/u (S021:
r = 1). Without the precursor family (precursors=False) every fission
neutron is prompt: the J1 row reads T1 phi1 - F phi2 and C is absent.

Methods (none is msrnoise's matrix exponential of the state matrix, nor its
multiple shooting):

* modes: y = v exp(kappa x) with the explicit eigenvector (phi2 = 1,
  phi1 = (T2 - D2 kappa^2)/SR, J_g = D_g kappa phi_g,
  C = beta F/(u kappa + lambda + s)); kappa a root of the characteristic
  polynomial (eliminating phi1 and C, times SR (u kappa + lambda + s))
      P(kappa) = (D1 kappa^2 - T1)(T2 - D2 kappa^2)(u kappa + lambda + s)
                 + SR F [(1 - beta)(u kappa + lambda + s) + lambda beta],
  a quintic (a quartic without precursors), by mpmath.polyroots and
  Newton polishing;
* criticality roots (in F at f = 1, or in f at a fixed F): the determinant
  of the single-shooting boundary system on the transfer matrix
  T = V diag(exp(kappa H)) V^-1, at 160 digits (the slab spans up to e^220,
  96 of them), which is continuous in the parameters (independent of the
  mode order), bracketed on a grid and refined by the Illinois iteration;
* states: every mode anchored at the end of its interval toward which it
  decays (|exp| <= 1), so the boundary systems are well conditioned at 60
  digits; the null vector of the anchored steady boundary system (SVD),
  scaled to a unit fission production integral F int phi2 dx = 1; point
  values and exact cell averages (closed-form integrals of the
  exponentials);
* u = infinity (S021 Eqs. (12)-(18), p. 1240, re-derived here): uniform
  precursors C = beta F int phi2/(lambda T), T = H + L, so group 1 sees the
  uniform delayed source S = lambda C; symmetric about the centre,
  phi = A cos(mu y) e_mu + B cosh(nu y)/cosh(nu a) e_nu + S g p (y = x - a,
  a = H/2), with -mu^2 and nu^2 the roots in q of
  (D1 q - T1)(T2 - D2 q) + SR (1 - beta) F = 0, e = (1, SR/(T2 - D2 q)),
  g p the constant particular solution; the zero-flux rows at y = a and
  the consistency S = (beta F/T) int phi2 give a 3 x 3 determinant in F;
* point sources: the same anchored modes at s = i omega on [0, x0] and
  [x0, H], the jump [J_group] = -1 (a unit source density in that group)
  at x0, every other component continuous; a 10 x 10 solve.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# S021 Table 1, p. 1240 (thorium-fuelled MSR at 550 C, a BWR at BOC, a high
# conversion U-loaded fast core), transcribed by the P4b test author from
# the paper; Sigma_1 = Sigma_a1 + Sigma_R (p. 1239), Sigma_2 = Sigma_a2
# (Table 2, p. 1241: Sigma_R/Sigma_a2 = 1.14, 0.25, 0.030). No nu_sigma_f:
# criticality fixes it (p. 1242).
# ---------------------------------------------------------------------------

S021 = {
    'thorium': dict(H='300', L='400', D1='0.90485', D2='0.76445', S1='0.004806',
                    S2='0.003384', SR='0.003857', beta='0.003036', lam='0.0649',
                    v1='1.6090570e8', v2='5.57344430e6'),
    'bwr': dict(H='365.76', L='400', D1='1.7362', D2='0.39860', S1='0.0221249',
                S2='0.0552976', SR='0.013782', beta='0.00576', lam='0.0846',
                v1='1.38308e9', v2='1.09342e6'),
    'fast': dict(H='300', L='400', D1='1.4719', D2='0.53642', S1='0.016835',
                 S2='0.28178', SR='0.0082208', beta='0.004', lam='0.086',
                 v1='5.0806e7', v2='2.8216e5'),
}
SYSTEMS = ('thorium', 'bwr', 'fast')


def doubles(name: str) -> dict:
    """The S021 parameters as the doubles msrnoise is given, with
    sa1 = Sigma_1 - Sigma_R evaluated in double (msrnoise's sigma_a[0])."""
    t = {k: float(v) for k, v in S021[name].items()}
    t['sa1'] = t['S1']-t['SR']
    t['sa2'] = t['S2']
    return t


def s021_medium(name: str, u: float, nsf: float, f: float = 1.0) -> dict:
    """msrnoise medium dict of system `name` (mapping S21-map of the card):
    D, v per group, sigma_a = f (Sigma_1 - Sigma_R, Sigma_2), nu_sigma_f
    = (0, nsf), scatter[1][0] = Sigma_R (fast to thermal), chi_prompt (1, 0)."""
    t = doubles(name)
    sa = [t['sa1'], t['sa2']] if f == 1.0 else [t['sa1']*f, t['sa2']*f]
    return dict(D=[t['D1'], t['D2']], v=[t['v1'], t['v2']], sigma_a=sa,
                nu_sigma_f=[0., float(nsf)], u=float(u),
                scatter=[[0., 0.], [t['SR'], 0.]], chi_prompt=[1., 0.])


def s021_precursors(name: str) -> list[dict]:
    """The one family: beta in both groups (the fast value multiplies
    nu_sigma_f,1 = 0), born fast."""
    t = doubles(name)
    return [{'beta': [t['beta'], t['beta']], 'chi': [1., 0.], 'lambda': t['lam']}]


def loop_time(name: str, u: float) -> float:
    """tau_L = L/u in double, the value the tests pass as loop_time_s."""
    return doubles(name)['L']/float(u)


def points(name: str, n: int = 31) -> list[float]:
    """n points k H/(n - 1), k = 0..n-1, in double (faces included)."""
    H = doubles(name)['H']
    return [k*H/(n-1) for k in range(n)]


# ---------------------------------------------------------------------------
# extended-precision truths (mpmath)
# ---------------------------------------------------------------------------

try:                                    # pragma: no cover - environment dependent
    import mpmath as mp
except ImportError:                     # the suite reads the JSON fixture instead
    mp = None

HI_DPS = 160        # determinant scans (single-shooting transfer matrix)
DPS = 60            # anchored states and point sources


def _need():
    if mp is None:
        raise RuntimeError('tests/exact_ms_2g.py truths need mpmath')


def params(name: str, u, *, tau='loop', r: float = 1.0,
           bc=('zero_flux', 'zero_flux'), precursors: bool = True,
           H: float | None = None) -> dict:
    """The model parameters as exact binary values of the doubles msrnoise
    sees. u None: the u = infinity model (uinf_* functions). tau: 'loop'
    (L/u in double, S021's loop), None (open inlet) or a loop time (s).
    H: another slab length (the loop L kept)."""
    _need()
    t = doubles(name)
    if H is not None:
        t['H'] = float(H)
    m = mp.mpf
    if tau == 'loop':
        tau = None if u is None else loop_time(name, u)
    return dict(name=name, D1=m(t['D1']), D2=m(t['D2']), v1=m(t['v1']), v2=m(t['v2']),
                sa1=m(t['sa1']), sa2=m(t['sa2']), SR=m(t['SR']), beta=m(t['beta']),
                lam=m(t['lam']), H=m(t['H']), L=m(t['L']),
                u=None if u is None else m(float(u)),
                tau=None if tau is None else m(float(tau)), r=m(float(r)),
                bc=tuple(bc), C=1 if precursors else 0)


def _totals(p: dict, f, s):
    return f*p['sa1']+p['SR']+s/p['v1'], f*p['sa2']+s/p['v2']


def char_poly(p: dict, F, f, s) -> list:
    """Coefficients (highest power first) of P(kappa) (module docstring)."""
    T1, T2 = _totals(p, f, s)
    D1, D2, SR = p['D1'], p['D2'], p['SR']
    a4, a2, a0 = -D1*D2, D1*T2+D2*T1, -T1*T2        # (D1 k^2 - T1)(T2 - D2 k^2)
    if not p['C']:
        return [a4, 0, a2, 0, a0+SR*F]
    u, w, b = p['u'], p['lam']+s, p['beta']
    return [a4*u, a4*w, a2*u, a2*w, a0*u+SR*F*(1-b)*u, a0*w+SR*F*((1-b)*w+p['lam']*b)]


def system_matrix(p: dict, F, f, s):
    """The state matrix (for residual checks only)."""
    T1, T2 = _totals(p, f, s)
    n = 4+p['C']
    A = mp.zeros(n, n)
    A[0, 1] = 1/p['D1']
    A[2, 3] = 1/p['D2']
    A[1, 0] = T1
    A[1, 2] = -(1-p['beta'])*F if p['C'] else -F
    A[3, 2] = T2
    A[3, 0] = -p['SR']
    if p['C']:
        A[1, 4] = -p['lam']
        A[4, 2] = p['beta']*F/p['u']
        A[4, 4] = -(p['lam']+s)/p['u']
    return A


def modes(p: dict, F, f, s) -> list:
    """[(kappa, v)]: the roots of P (polished by Newton) and their explicit
    eigenvectors (module docstring)."""
    c = char_poly(p, F, f, s)
    deg = len(c)-1
    roots = mp.polyroots(c, maxsteps=400, extraprec=4*mp.mp.prec)
    dc = [ci*(deg-i) for i, ci in enumerate(c[:-1])]
    out = []
    T1, T2 = _totals(p, f, s)
    for k in roots:
        k = mp.mpc(k)
        for _ in range(8):
            d = mp.polyval(dc, k)
            if d == 0:
                break
            k = k-mp.polyval(c, k)/d
        a1 = (T2-p['D2']*k*k)/p['SR']
        v = [a1, p['D1']*k*a1, mp.mpf(1), p['D2']*k]
        if p['C']:
            v.append(p['beta']*F/(p['u']*k+p['lam']+s))
        out.append((k, v))
    return out


def check_modes(p: dict, F, f, s) -> float:
    """Largest relative residual |A v - kappa v|/(|A| |v|) of modes()."""
    A = system_matrix(p, F, f, s)
    nA = mp.mnorm(A, 1)
    worst = mp.mpf(0)
    for k, v in modes(p, F, f, s):
        vv = mp.matrix(v)
        res = A*vv-k*vv
        worst = max(worst, mp.norm(res)/(nA*mp.norm(vv)))
    return worst


def _loop_h(p: dict, s):
    if p['C'] == 0 or p['tau'] is None:
        return mp.mpf(0)
    return p['r']*mp.exp(-(p['lam']+s)*p['tau'])


def _face(side: str, g: int) -> int:
    """Component fixed to zero on a face: phi_g (zero_flux) or J_g."""
    return 2*g if side == 'zero_flux' else 2*g+1


# ---------------------------------------------------------------- determinant

def ss_det(p: dict, F, f, s=0):
    """det of the single-shooting steady boundary system (free unknowns at
    x = 0: J_g on a zero_flux face, phi_g on a reflecting one, and C; rows:
    the right-face components of T y(0) and C(0) - h C(H)), at HI_DPS
    digits, more when the slab spans more than e^(HI_DPS - 60)/2 (the
    precision is raised to 60 + 2 log10(e) max|Re kappa| H digits); real
    for s = 0. Its overall sign is fixed by the row order (no mode-order
    dependence)."""
    with mp.workdps(30):
        rate = max(abs(mp.re(k)) for k, _ in modes(p, mp.mpf(F), mp.mpf(f), s))
    dps = max(HI_DPS, int(60+2*rate*p['H']/mp.log(10)))
    with mp.workdps(dps):
        F, f = mp.mpf(F), mp.mpf(f)
        ms = modes(p, F, f, s)
        n = 4+p['C']
        V = mp.matrix(n, n)
        E = mp.matrix(n, n)
        for j, (k, v) in enumerate(ms):
            for i in range(n):
                V[i, j] = v[i]
            E[j, j] = mp.exp(k*p['H'])
        T = V*E*mp.inverse(V)
        left, right = p['bc']
        free = [2*g+1 if left == 'zero_flux' else 2*g for g in range(2)]
        free += [4] if p['C'] else []
        rows = [[T[_face(right, g), c] for c in free] for g in range(2)]
        if p['C']:
            h = _loop_h(p, s)
            rows.append([(1 if c == 4 else 0)-h*T[4, c] for c in free])
        d = mp.det(mp.matrix(rows))
        return mp.re(d) if s == 0 else d


def _illinois(fun, a, b, fa, fb, rtol):
    """Root of a real function bracketed by [a, b] (fa, fb of opposite
    signs) to |b - a| <= rtol |root| (Illinois; a bisection step whenever
    one end has stayed for 4 steps)."""
    side, stay = 0, 0
    for _ in range(2000):
        if abs(b-a) <= rtol*abs(a+b)/2:
            return (a+b)/2
        if stay >= 4:
            c = (a+b)/2
            stay = 0
        else:
            c = (a*fb-b*fa)/(fb-fa)
            if not (min(a, b) < c < max(a, b)):
                c = (a+b)/2
        fc = fun(c)
        if fc == 0:
            return c
        if (fc < 0) == (fb < 0):
            b, fb = c, fc
            if side == -1:
                fa /= 2
                stay += 1
            else:
                stay = 0
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb /= 2
                stay += 1
            else:
                stay = 0
            side = 1
    raise AssertionError('Illinois iteration did not converge')


def bare_F0(p: dict):
    """The no-flow, all-neutrons-prompt critical F of the bare zero-flux
    slab, (D1 B^2 + Sigma_1)(D2 B^2 + Sigma_2)/SR, B = pi/H: the fundamental
    F at any u lies in [F0, F0/(1 - beta)] (delayed neutrons partly lost)."""
    B2 = (mp.pi/p['H'])**2
    return (p['D1']*B2+p['sa1']+p['SR'])*(p['D2']*B2+p['sa2'])/p['SR']


def critical_F(p: dict, n_grid: int = 60, rtol=None) -> dict:
    """The fundamental's critical F at f = 1 (zero-flux faces): the only
    sign change of ss_det in [0.999 F0, 1.001 F0/(1 - beta)] (asserted; a
    grid of n_grid cells), refined to rtol (default 10^-(HI_DPS - 110)).
    Returns dict(F, changes)."""
    with mp.workdps(HI_DPS):
        F0 = bare_F0(p)
        lo = F0*mp.mpf('0.999')
        hi = F0/(1-p['beta'])*mp.mpf('1.001') if p['C'] else F0*mp.mpf('1.001')
        xs = [lo+(hi-lo)*k/n_grid for k in range(n_grid+1)]
        vals = [ss_det(p, x, 1) for x in xs]
        ch = [k for k in range(n_grid) if vals[k] == 0 or (vals[k] < 0) != (vals[k+1] < 0)]
        if len(ch) != 1:
            raise AssertionError(f'{len(ch)} sign changes of the det in the F window')
        k = ch[0]
        if vals[k] == 0:
            return dict(F=xs[k], changes=1)
        tol = rtol if rtol is not None else mp.mpf(10)**(-(HI_DPS-110))
        root = _illinois(lambda x: ss_det(p, x, 1), xs[k], xs[k+1], vals[k], vals[k+1], tol)
        return dict(F=+root, changes=1)


def roots_in_f(p: dict, F, lo=0.25, hi=4.0, n_grid: int = 3000, rtol=None) -> list:
    """Every sign change (and exact zero) of ss_det(F, f) for f on a uniform
    grid of n_grid cells in [lo, hi], refined; descending (largest first)."""
    with mp.workdps(HI_DPS):
        lo, hi = mp.mpf(lo), mp.mpf(hi)
        xs = [lo+(hi-lo)*k/n_grid for k in range(n_grid+1)]
        vals = [ss_det(p, F, x) for x in xs]
        tol = rtol if rtol is not None else mp.mpf(10)**(-40)
        out = []
        for k in range(n_grid):
            if vals[k] == 0:
                out.append(xs[k])
            elif (vals[k] < 0) != (vals[k+1] < 0):
                out.append(_illinois(lambda x: ss_det(p, F, x), xs[k], xs[k+1],
                                     vals[k], vals[k+1], tol))
        if vals[-1] == 0:
            out.append(xs[-1])
        return sorted(out, reverse=True)


# ---------------------------------------------------------------- anchored states

def _anchored(p: dict, F, f, s, a, b) -> list:
    """[(kappa, v, x_ref)] on [a, b]: x_ref = b for Re kappa > 0, else a."""
    return [(k, v, b if mp.re(k) > 0 else a) for k, v in modes(p, F, f, s)]


def _eval(ml: list, coef: list, x) -> list:
    n = len(ml[0][1])
    y = [mp.mpc(0)]*n
    for (k, v, xr), c in zip(ml, coef):
        e = c*mp.exp(k*(x-xr))
        for i in range(n):
            y[i] += v[i]*e
    return y


def _int_exp(k, x0, x1, xr):
    """int_x0^x1 exp(k (x - xr)) dx (exact; series for |k (x1 - x0)| tiny)."""
    d = x1-x0
    z = k*d
    if abs(z) < mp.mpf(10)**(-(mp.mp.dps//3)):
        g = d*(1+z/2+z*z/6+z**3/24)
    else:
        g = mp.expm1(z)/k
    return mp.exp(k*(x0-xr))*g


def _avg(ml: list, coef: list, x0, x1) -> list:
    n = len(ml[0][1])
    y = [mp.mpc(0)]*n
    for (k, v, xr), c in zip(ml, coef):
        e = c*_int_exp(k, x0, x1, xr)
        for i in range(n):
            y[i] += v[i]*e
    return [yi/(x1-x0) for yi in y]


def _null(M):
    """Null vector of a numerically singular complex matrix (smallest right
    singular vector); returns (vector, relative residual)."""
    U, S, Vh = mp.svd_c(M)
    n = M.cols
    c = [mp.conj(Vh[n-1, j]) for j in range(n)]
    res = mp.norm(M*mp.matrix(c))/(mp.mnorm(M, 1)*mp.norm(mp.matrix(c)))
    return c, res


class Steady:
    """The steady state of p at (F, f) (critical there: the anchored boundary
    system is singular to the precision of F), unit fission production."""

    def __init__(self, p: dict, F, f=1):
        _need()
        self.p = p
        with mp.workdps(DPS):
            self.F, self.f = mp.mpf(F), mp.mpf(f)
            H = p['H']
            ml = _anchored(p, self.F, self.f, 0, 0, H)
            n = 4+p['C']
            M = mp.matrix(n, n)
            left, right = p['bc']
            for j, (k, v, xr) in enumerate(ml):
                e0, eH = mp.exp(k*(0-xr)), mp.exp(k*(H-xr))
                for g in range(2):
                    M[g, j] = v[_face(left, g)]*e0
                    M[2+g, j] = v[_face(right, g)]*eH
                if p['C']:
                    M[4, j] = v[4]*e0-_loop_h(p, 0)*v[4]*eH
            c, self.residual = _null(M)
            prod = self.F*sum((cj*v[2]*_int_exp(k, 0, H, xr)
                               for (k, v, xr), cj in zip(ml, c)), mp.mpc(0))
            self.coef = [cj/prod for cj in c]
            self.ml = ml

    def at(self, x) -> list:
        """(phi1, J1, phi2, J2[, C]) at x (real parts; the imaginary parts
        are roundoff of the null vector, see imag_at)."""
        with mp.workdps(DPS):
            return [mp.re(y) for y in _eval(self.ml, self.coef, mp.mpf(x))]

    def imag_at(self, x):
        with mp.workdps(DPS):
            return max(abs(mp.im(y)) for y in _eval(self.ml, self.coef, mp.mpf(x)))

    def cell(self, x0, x1) -> list:
        with mp.workdps(DPS):
            return [mp.re(y) for y in _avg(self.ml, self.coef, mp.mpf(x0), mp.mpf(x1))]

    def production(self):
        with mp.workdps(DPS):
            H = self.p['H']
            return mp.re(self.F*sum((cj*v[2]*_int_exp(k, 0, H, xr)
                                     for (k, v, xr), cj in zip(self.ml, self.coef)),
                                    mp.mpc(0)))

    def lobes(self, n: int = 1200) -> dict:
        """min/max of each group's flux over n + 1 points (faces included),
        and the outward face slopes (J_g(0), -J_g(H)) relative to max|J_g|."""
        H = self.p['H']
        ys = [self.at(H*k/n) for k in range(n+1)]
        out = {}
        for g in range(2):
            ph = [y[2*g] for y in ys]
            J = [y[2*g+1] for y in ys]
            big = max(abs(v) for v in ph)
            out[g] = dict(min_rel=min(ph)/big, max_rel=max(ph)/big,
                          slope0=J[0]/max(abs(v) for v in J),
                          slopeH=-J[-1]/max(abs(v) for v in J))
        return out

    def positive(self, n: int = 1200) -> bool:
        """Every group's flux > 0 at the n - 1 interior points (and at a
        reflecting face), and the outward slope > 0 on a zero-flux face."""
        lob = self.lobes(n)
        H = self.p['H']
        ok = True
        for g in range(2):
            ph = [self.at(H*k/n)[2*g] for k in range(1, n)]
            ok &= min(ph) > 0
            if self.p['bc'][0] == 'zero_flux':
                ok &= lob[g]['slope0'] > 0
            if self.p['bc'][1] == 'zero_flux':
                ok &= lob[g]['slopeH'] > 0
        return bool(ok)


# ---------------------------------------------------------------- u = infinity

def _uinf_parts(p: dict, F):
    T1, T2 = _totals(p, 1, 0)
    D1, D2, SR, b = p['D1'], p['D2'], p['SR'], p['beta']
    Fp = (1-b)*F
    bq = D1*T2+D2*T1
    disc = mp.sqrt(bq*bq-4*D1*D2*(T1*T2-SR*Fp))
    qm, qp = (bq-disc)/(2*D1*D2), (bq+disc)/(2*D1*D2)
    if not (qm < 0 < qp):
        raise AssertionError('no cos/cosh pair: the prompt infinite medium is not supercritical')
    mu, nu = mp.sqrt(-qm), mp.sqrt(qp)
    cmu, cnu = SR/(T2+D2*mu*mu), SR/(T2-D2*nu*nu)
    g = T2/(T1*T2-SR*Fp)                   # phi1 particular per unit S
    a = p['H']/2
    Ttot = p['H']+p['L']
    return dict(mu=mu, nu=nu, cmu=cmu, cnu=cnu, g=g, gr=g*SR/T2, a=a, T=Ttot, T1=T1, T2=T2)


def uinf_det(p: dict, F):
    """det of the u = infinity rows (module docstring) in (A, B', S),
    B' the coefficient of cosh(nu y)/cosh(nu a)."""
    q = _uinf_parts(p, F)
    a, mu, nu = q['a'], q['mu'], q['nu']
    k = p['beta']*F/q['T']
    M = mp.matrix([[mp.cos(mu*a), 1, q['g']],
                   [q['cmu']*mp.cos(mu*a), q['cnu'], q['gr']],
                   [k*q['cmu']*2*mp.sin(mu*a)/mu, k*q['cnu']*2*mp.tanh(nu*a)/nu,
                    k*2*a*q['gr']-1]])
    return mp.det(M)


def uinf_critical_F(p: dict, n_grid: int = 60) -> object:
    """The u = infinity fundamental's F: the only sign change of uinf_det
    in [0.999 F0, 1.001 F0/(1 - beta)] (asserted), refined to 1e-50."""
    with mp.workdps(DPS+20):
        F0 = bare_F0(p)
        T1, T2 = _totals(p, 1, 0)
        # the cos branch needs a prompt-supercritical infinite medium,
        # SR (1 - beta) F > T1 T2 (the fundamental lies above that F)
        lo = max(F0*mp.mpf('0.999'), T1*T2/(p['SR']*(1-p['beta']))*(1+mp.mpf(10)**-30))
        hi = F0/(1-p['beta'])*mp.mpf('1.001')
        xs = [lo+(hi-lo)*k/n_grid for k in range(n_grid+1)]
        vals = [uinf_det(p, x) for x in xs]
        ch = [k for k in range(n_grid) if (vals[k] < 0) != (vals[k+1] < 0)]
        if len(ch) != 1:
            raise AssertionError(f'{len(ch)} sign changes of the u = inf det')
        k = ch[0]
        return +_illinois(lambda x: uinf_det(p, x), xs[k], xs[k+1], vals[k], vals[k+1],
                          mp.mpf(10)**-50)


def eq19_derived(p: dict, F):
    """The card's (planner's) derived form of S021 Eq. (19), P4.0 (a
    cross-check of uinf_det, written from the card's text): cos(mu a)
    [-F (1 - beta) c_mu (1 + mu^2/nu^2) + Sigma_1 (1 + mu^2 c_mu/(nu^2 c_nu))]
    + (beta F/T) c_mu [(2/mu) sin(mu a) - 2a cos(mu a) + ((2/nu) sinh(nu a)
    - 2a cosh(nu a)) (mu^2/nu^2) cos(mu a)/cosh(nu a)]."""
    q = _uinf_parts(p, F)
    a, mu, nu, cmu, cnu = q['a'], q['mu'], q['nu'], q['cmu'], q['cnu']
    b, S1 = p['beta'], q['T1']
    r2 = mu*mu/(nu*nu)
    return (mp.cos(mu*a)*(-F*(1-b)*cmu*(1+r2)+S1*(1+mu*mu*cmu/(nu*nu*cnu)))
            + b*F/q['T']*cmu*(2/mu*mp.sin(mu*a)-2*a*mp.cos(mu*a)
                              + (2/nu*mp.tanh(nu*a)-2*a)*r2*mp.cos(mu*a)))


class UinfSteady:
    """The u = infinity state at F (the critical value), unit production:
    then S = beta/T (F int phi2 = 1 with S = (beta F/T) int phi2)."""

    def __init__(self, p: dict, F):
        _need()
        self.p = p
        with mp.workdps(DPS):
            self.F = mp.mpf(F)
            q = _uinf_parts(p, self.F)
            self.q = q
            S = p['beta']/q['T']
            ca = mp.cos(q['mu']*q['a'])
            M = mp.matrix([[ca, 1], [q['cmu']*ca, q['cnu']]])
            A, B = mp.lu_solve(M, mp.matrix([-q['g']*S, -q['gr']*S]))
            self.A, self.B, self.S = A, B, S

    def at(self, x) -> list:
        """(phi1, J1, phi2, J2, C) at x in [0, H]."""
        with mp.workdps(DPS):
            q, y = self.q, mp.mpf(x)-self.q['a']
            mu, nu, a = q['mu'], q['nu'], q['a']
            cs, sn = mp.cos(mu*y), mp.sin(mu*y)
            ch = mp.cosh(nu*y)/mp.cosh(nu*a)
            sh = mp.sinh(nu*y)/mp.cosh(nu*a)
            A, B, S = self.A, self.B, self.S
            p1 = A*cs+B*ch+q['g']*S
            p2 = A*q['cmu']*cs+B*q['cnu']*ch+q['gr']*S
            d1 = -A*mu*sn+B*nu*sh
            d2 = -A*q['cmu']*mu*sn+B*q['cnu']*nu*sh
            return [p1, self.p['D1']*d1, p2, self.p['D2']*d2, S/self.p['lam']]

    def cell(self, x0, x1) -> list:
        """Exact averages of (phi1, phi2, C) over [x0, x1]."""
        with mp.workdps(DPS):
            q = self.q
            mu, nu, a = q['mu'], q['nu'], q['a']
            y0, y1 = mp.mpf(x0)-a, mp.mpf(x1)-a
            dx = y1-y0
            ic = (mp.sin(mu*y1)-mp.sin(mu*y0))/mu
            ih = (mp.sinh(nu*y1)-mp.sinh(nu*y0))/(nu*mp.cosh(nu*a))
            A, B, S = self.A, self.B, self.S
            return [(A*ic+B*ih)/dx+q['g']*S, (A*q['cmu']*ic+B*q['cnu']*ih)/dx+q['gr']*S,
                    S/self.p['lam']]

    def production(self):
        with mp.workdps(DPS):
            q = self.q
            mu, nu, a = q['mu'], q['nu'], q['a']
            i2 = (self.A*q['cmu']*2*mp.sin(mu*a)/mu+self.B*q['cnu']*2*mp.tanh(nu*a)/nu
                  + 2*a*q['gr']*self.S)
            return self.F*i2


# ---------------------------------------------------------------- point sources

def point_source(p: dict, F, f, omega, x0, group: int, xs) -> list:
    """Response to a unit point source density in `group` at x0 (jump
    [J_group] = -1) at omega: [(phi1, J1, phi2, J2[, C]) at each x in xs]
    (complex), x == x0 the downstream state (after the jump)."""
    _need()
    with mp.workdps(DPS):
        F, f, s = mp.mpf(F), mp.mpf(f), mp.mpc(0, float(omega))
        H, x0 = p['H'], mp.mpf(x0)
        L_ = _anchored(p, F, f, s, 0, x0)
        R_ = _anchored(p, F, f, s, x0, H)
        n = 4+p['C']
        M = mp.zeros(2*n, 2*n)
        rhs = mp.zeros(2*n, 1)
        left, right = p['bc']
        h = _loop_h(p, s)
        for j, (k, v, xr) in enumerate(L_):
            e0, ex = mp.exp(k*(0-xr)), mp.exp(k*(x0-xr))
            for g in range(2):
                M[g, j] = v[_face(left, g)]*e0
            if p['C']:
                M[4, j] = v[4]*e0
            for i in range(n):
                M[n+i, j] = -v[i]*ex
        for j, (k, v, xr) in enumerate(R_):
            ex, eH = mp.exp(k*(x0-xr)), mp.exp(k*(H-xr))
            for g in range(2):
                M[2+g, n+j] = v[_face(right, g)]*eH
            if p['C']:
                M[4, n+j] = -h*v[4]*eH
            for i in range(n):
                M[n+i, n+j] = v[i]*ex
        rhs[n+2*group+1] = -1
        sol = mp.lu_solve(M, rhs)
        cl = [sol[j] for j in range(n)]
        cr = [sol[n+j] for j in range(n)]
        out = []
        for x in xs:
            x = mp.mpf(x)
            out.append(_eval(L_, cl, x) if x < x0 else _eval(R_, cr, x))
        return out
