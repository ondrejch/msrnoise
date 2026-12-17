"""Gates G1.1-G1.9 of card TASK-20261012-03 P1 (space-resolved responses on
1-D slabs: zero-flux noise systems, detector rows, the importance solve,
the ex-core face current and the batched Green's map, msrnoise.noise_field),
with G1.7 as decided by the owner after the results: each route (the
noise_field adjoint kernel and noise_sim.kernel) is gated against a 50-digit
exact solution of the same FV system (2026-10-12), with the condition-scaled
bound e <= C kappa(omega) eps, C = 10 (2026-10-13; the 2026-10-12 bounds,
1e-11 for omega >= 0.01 rad/s and 1e-8 below, failed on the flowing cases and
are only reported, as is the route-against-route value).

References, derived here and not read from the code under test:

* G1.2: flowing.harmonic_reference_cell_averages (expm, the same zero_flux
  faces and the same critical sigma_a, root bracket passed), volume-averaged
  per group.
* G1.3: -flowing.fv_green_function(..., form='D') column by column (one
  spsolve per box source).
* G1.4, G1.6: flowing.point_source_response (multiple shooting) at the cell
  centres, x0 the source cell's centre (rule K1); its J at x = 0 and x = L
  gives the exact outward currents J(0) and -J(L) (J = +D phi').
* G1.7: the FV system written out here from its definition (cell blocks of
  the neutron rows: s/v + sigma_a + out-scatter - chi_p (1 - beta) nu_sigma_f,
  the harmonic-mean diffusion couplings D/(c dx), the zero_flux half-cell
  term 2 D/dx^2, scatter and prompt fission -scatter - chi_p (1 - beta_h)
  nu_sigma_f,h, delayed emission -chi_i lambda_i C_i; precursor rows
  -beta nu_sigma_f phi + (lambda + s + u/dx) C - (u/dx) C_upwind, the loop
  corner -(u/dx_0) r exp(-(lambda + s) tau) C_n; the stagnant block with
  u = 0 and no corner), every double input read exactly as a decimal, solved
  in Python decimal arithmetic at 50 significant digits (stdlib, so it runs
  in CI: block Thomas with partial pivoting inside the cell blocks, the loop
  corner by Sherman-Morrison-Woodbury, componentwise backward error of the
  decimal solution checked below 1e-40). The forcing (absorption -delta
  shape phi0_g; fission chi_p,g (1 - beta_h) delta_h shape phi0_h and
  beta_ih delta_h shape phi0_h; source), the shapes (uniform, window
  overlap, advected exp(-i omega x_c/u), explicit), the detector rows
  (volume average, window overlap average, point cell, 2 D_g/dx_b face
  current), y0 = r phi0 and E(omega) = gain exp(-i omega delay)/(1 + i omega
  tau) are written out here too. The stagnant seed's uniform mode has the
  closed form dphi = -phi0/(s/v + sigma_a - nu_sigma_f + nu_sigma_f
  sum_i beta_i s/(lambda_i + s)) (the reflecting FV Laplacian annihilates a
  constant), evaluated in decimal as well. The decimal solver was checked
  once, outside the suite, against mpmath 1.2.1 lu_solve at 60 digits on a
  16-cell 2-G loop system (5.4e-49 relative).
* G1.8: the static-fuel bare-slab Green's function written here,
  phi(x) = sin(B x<) sin(B (H - x>))/(D B sin(B H)),
  D B^2 = nu_sigma_f (1 - beta s/(lambda + s)) - sigma_a - s/v (the
  msrnoise response to a unit point source, -G_D), besides
  -literature.b1_green(form='D'), which the card names.

Metrics: e(x, ref) = max|x - ref|/max|ref| (abs-max denominators), per group
for fields, per detector for kernels. Default suite: subsets that exercise
every gate and kill every listed mutant; MSRNOISE_ST_P1_FULL=1 runs the
card's full grids (Omega_A, Omega_A3, C8, F_x0, every source cell of G1.3).
"""
from __future__ import annotations

import functools
import os
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from msrnoise import config, flowing, literature, noise_field as nf, noise_sim as ns, operators
from msrnoise.mesh import Mesh1D, slab_1d
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
MAT_DIR = ROOT/'configs'/'materials'
NOISE_DIR = ROOT/'configs'/'noise'
FULL = os.environ.get('MSRNOISE_ST_P1_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P1_FULL=1')

L = 100.0
OMEGA_A = np.array([10.0**(-1+k/4) for k in range(21)])     # 0.1 .. 1e4 rad/s
OMEGA_A3 = OMEGA_A[:17]                                       # 0.1 .. 1e3 rad/s
F_X0 = (0.1, 0.31, 0.5, 0.9)
MATS = ('msr_1g_flowing', 'msr_2g_flowing')
C8 = tuple((m, f, loop) for m in MATS for f in ('reflecting', 'zero_flux')
           for loop in (8.0, None))
ZF4 = tuple(c for c in C8 if c[1] == 'zero_flux')
# mixed faces (not in C8): they see a left/right swap that C8 cannot
MIXED = (('msr_2g_flowing', ('zero_flux', 'reflecting'), 8.0),
         ('msr_1g_flowing', ('reflecting', 'zero_flux'), None))


def _id(c):
    m, f, loop = c
    f = f if isinstance(f, str) else '-'.join(f)
    return f"{m[4:6]}-{f}-{'loop' if loop else 'open'}"


def _e(x, ref) -> float:
    x, ref = np.asarray(x), np.asarray(ref)
    return float(np.abs(x-ref).max()/np.abs(ref).max())


@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(MAT_DIR/f'{name}.yaml')
    return d['medium'], d['precursors']


def _faces(f):
    return (f, f) if isinstance(f, str) else tuple(f)


@functools.lru_cache(maxsize=None)
def _critical(name, f, loop):
    """The default scan's critical sigma_a and root bracket (mesh-independent;
    the cell averages are not used)."""
    med, pre = _material(name)
    left, right = _faces(f)
    st = flowing.static_reference_cell_averages(med, pre, L, loop, 1.0, slab_1d(L, 64),
                                                left=left, right=right)
    return st['sigma_a'], st['root_bracket']


def _critical_medium(name, f, loop):
    med, pre = _material(name)
    return dict(med, sigma_a=_critical(name, f, loop)[0]), pre


@functools.lru_cache(maxsize=None)
def _system(name, f, loop, n):
    med, pre = _material(name)
    left, right = _faces(f)
    return ns.flowing_system(slab_1d(L, n), med, pre, loop, 1.0,
                             verified_band_rad_s=(0.1, 1e3), left=left, right=right,
                             name=_id((name, f, loop)))


def _G(name):
    return 1 if name == 'msr_1g_flowing' else 2


def _x0_cells(m):
    return [flowing.cell_index(m, f*L) for f in F_X0]


# ===========================================================================
# 50-digit exact FV solution (Python decimal; G1.7)
# ===========================================================================

PREC = 50
ZERO = (Decimal(0), Decimal(0))
ONE = (Decimal(1), Decimal(0))


def _cd(z):
    z = complex(z)
    return (Decimal(float(z.real)), Decimal(float(z.imag)))


def _cadd(a, b):
    return (a[0]+b[0], a[1]+b[1])


def _csub(a, b):
    return (a[0]-b[0], a[1]-b[1])


def _cmul(a, b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])


def _cdiv(a, b):
    den = b[0]*b[0]+b[1]*b[1]
    return ((a[0]*b[0]+a[1]*b[1])/den, (a[1]*b[0]-a[0]*b[1])/den)


def _cabs(a):
    return (a[0]*a[0]+a[1]*a[1]).sqrt()


def _cfloat(a) -> complex:
    return complex(float(a[0]), float(a[1]))


@functools.lru_cache(maxsize=None)
def _pi_at(prec):
    """pi to prec digits (the decimal module's recipe)."""
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.prec += 4
        lasts, t, s, n, na, d, da = 0, Decimal(3), Decimal(3), 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n+na, na+8
            d, da = d+da, da+32
            t = (t*n)/d
            s += t
    return s


def _pi():
    """pi at the working precision."""
    with localcontext() as ctx:
        return +_pi_at(ctx.prec+4)


def _cexp(z):
    """exp(re + i im) with cos and sin by Taylor series after reduction of im
    to [-pi, pi]."""
    with localcontext() as ctx:
        ctx.prec += 10
        x = z[1]
        two_pi = 2*_pi()
        x = x-two_pi*(x/two_pi).to_integral_value()
        x2 = x*x
        c, term, k = Decimal(0), Decimal(1), 0
        while c+term != c:
            c += term
            term = -term*x2/((2*k+1)*(2*k+2))
            k += 1
        s, term, k = Decimal(0), x, 0
        while s+term != s:
            s += term
            term = -term*x2/((2*k+2)*(2*k+3))
            k += 1
        e = z[0].exp()
        out = (e*c, e*s)
    return (+out[0], +out[1])


def _solve_small(M, Y):
    """M X = Y for a small dense complex block (partial pivoting)."""
    b = len(M)
    A = [list(M[i])+list(Y[i]) for i in range(b)]
    w = len(A[0])
    for col in range(b):
        p = max(range(col, b), key=lambda r: A[r][col][0]**2+A[r][col][1]**2)
        A[col], A[p] = A[p], A[col]
        inv = _cdiv(ONE, A[col][col])
        A[col] = [_cmul(inv, a) for a in A[col]]
        for r in range(b):
            f = A[r][col]
            if r != col and (f[0] != 0 or f[1] != 0):
                A[r] = [_csub(A[r][j], _cmul(f, A[col][j])) for j in range(w)]
    return [row[b:] for row in A]


def _per_group(x, G):
    try:
        vals = [float(t) for t in x]
    except TypeError:
        vals = [float(x)]
    return vals*G if len(vals) == 1 else vals


def fv_spec(system) -> dict:
    """The data of the system's FV block as exact decimals."""
    G, med, dec = system.G, system.medium, (lambda t: Decimal(float(t)))
    stagnant = system.kind == 'stagnant'
    sc = med.get('scatter')
    return dict(
        G=G, C=len(system.precursors), dx=[dec(h) for h in system.mesh.cell_widths],
        faces=tuple(system.faces),
        D=[dec(t) for t in _per_group(med['D'], G)],
        v=[dec(t) for t in _per_group(med['v'], G)],
        sa=[dec(t) for t in _per_group(med['sigma_a'], G)],
        nsf=[dec(t) for t in _per_group(med['nu_sigma_f'], G)],
        u=Decimal(0) if stagnant else dec(med['u']),
        loop=None if stagnant or system.loop_time_s is None else dec(system.loop_time_s),
        r=dec(system.return_fraction),
        chi_p=[Decimal(1)] if G == 1 else [dec(t) for t in med['chi_prompt']],
        scatter=[[Decimal(0)]*G for _ in range(G)] if sc is None
        else [[dec(sc[g][h]) for h in range(G)] for g in range(G)],
        lam=[dec(p['lambda']) for p in system.precursors],
        beta=[[dec(t) for t in _per_group(p['beta'], G)] for p in system.precursors],
        chi_d=[[Decimal(1)] if G == 1 else [dec(t) for t in p['chi']]
               for p in system.precursors])


def _blocks(spec, omega):
    """(Ad, Al, Au, corner): the cell blocks (unknowns phi_1..phi_G,
    C_1..C_C of one cell), the diagonal couplings to the cells i - 1 and
    i + 1, and the loop corner of each family (row C_i of cell 0, column
    C_i of cell n - 1)."""
    G, C, dx, D = spec['G'], spec['C'], spec['dx'], spec['D']
    n, b = len(dx), G+C
    s = (Decimal(0), Decimal(float(omega)))
    B = [sum(spec['beta'][c][g] for c in range(C)) for g in range(G)]
    outsc = [sum(spec['scatter'][h][g] for h in range(G) if h != g) for g in range(G)]
    cdist = [(dx[i]+dx[i+1])/2 for i in range(n-1)]
    Dif = [2*D[g]*D[g]/(D[g]+D[g]) for g in range(G)]          # harmonic mean
    Ad, Al, Au = [], [], []
    for i in range(n):
        M = [[ZERO]*b for _ in range(b)]
        for g in range(G):
            leak = Decimal(0)
            if i > 0:
                leak += Dif[g]/cdist[i-1]/dx[i]
            if i < n-1:
                leak += Dif[g]/cdist[i]/dx[i]
            if i == 0 and spec['faces'][0] == 'zero_flux':
                leak += 2*D[g]/dx[0]/dx[0]
            if i == n-1 and spec['faces'][1] == 'zero_flux':
                leak += 2*D[g]/dx[n-1]/dx[n-1]
            M[g][g] = (spec['sa'][g]+outsc[g]-spec['chi_p'][g]*(1-B[g])*spec['nsf'][g]+leak,
                       s[1]/spec['v'][g])
            for h in range(G):
                if h != g:
                    M[g][h] = (-spec['scatter'][g][h]-spec['chi_p'][g]*(1-B[h])*spec['nsf'][h],
                               Decimal(0))
            for c in range(C):
                M[g][G+c] = (-spec['chi_d'][c][g]*spec['lam'][c], Decimal(0))
        for c in range(C):
            for g in range(G):
                M[G+c][g] = (-spec['beta'][c][g]*spec['nsf'][g], Decimal(0))
            M[G+c][G+c] = (spec['lam'][c]+spec['u']/dx[i], s[1])
        Ad.append(M)
        lo, up = [ZERO]*b, [ZERO]*b
        if i > 0:
            for g in range(G):
                lo[g] = (-Dif[g]/cdist[i-1]/dx[i], Decimal(0))
            for c in range(C):
                lo[G+c] = (-spec['u']/dx[i], Decimal(0))
        if i < n-1:
            for g in range(G):
                up[g] = (-Dif[g]/cdist[i]/dx[i], Decimal(0))
        Al.append(lo)
        Au.append(up)
    corner = [ZERO]*C
    if spec['loop'] is not None:
        for c in range(C):
            h = _cexp((-spec['lam'][c]*spec['loop'], -s[1]*spec['loop']))
            f = -spec['u']/dx[0]*spec['r']
            corner[c] = (f*h[0], f*h[1])
    return Ad, Al, Au, corner


def _thomas(Ad, Al, Au, R):
    n, b, k = len(Ad), len(Ad[0]), len(R[0][0])
    X, Y = [], []
    for i in range(n):
        M = [list(r) for r in Ad[i]]
        rhs = [list(r) for r in R[i]]
        if i > 0:
            for r in range(b):
                a = Al[i][r]
                if a[0] != 0 or a[1] != 0:
                    M[r] = [_csub(M[r][j], _cmul(a, X[i-1][r][j])) for j in range(b)]
                    rhs[r] = [_csub(rhs[r][j], _cmul(a, Y[i-1][r][j])) for j in range(k)]
        sol = _solve_small(M, [[Au[i][r] if r == j else ZERO for j in range(b)]+rhs[r]
                               for r in range(b)])
        X.append([row[:b] for row in sol])
        Y.append([row[b:] for row in sol])
    x = [None]*n
    x[n-1] = Y[n-1]
    for i in range(n-2, -1, -1):
        xi = []
        for r in range(b):
            row = []
            for j in range(k):
                acc = Y[i][r][j]
                for q in range(b):
                    a = X[i][r][q]
                    if a[0] != 0 or a[1] != 0:
                        acc = _csub(acc, _cmul(a, x[i+1][q][j]))
                row.append(acc)
            xi.append(row)
        x[i] = xi
    return x


def exact_solve(spec, omega, rhs):
    """x = A^{-1} b (each column of rhs: [n][b] complex decimal pairs) at
    PREC digits; returns ([n][b][k], componentwise backward error)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        Ad, Al, Au, corner = _blocks(spec, omega)
        n, b, G, C, k = len(Ad), len(Ad[0]), spec['G'], spec['C'], len(rhs)
        use = any(c[0] != 0 or c[1] != 0 for c in corner)
        cols = k+(C if use else 0)
        R = [[[ZERO]*cols for _ in range(b)] for _ in range(n)]
        for j, col in enumerate(rhs):
            for i in range(n):
                for r in range(b):
                    R[i][r][j] = col[i][r]
        if use:
            for c in range(C):
                R[0][G+c][k+c] = corner[c]
        z = _thomas(Ad, Al, Au, R)
        x = z
        if use:          # A = T + U V^T: U = corner columns at cell 0, V picks cell n - 1
            S = [[_cadd(ONE if a == c else ZERO, z[n-1][G+a][k+c]) for c in range(C)]
                 for a in range(C)]
            W = _solve_small(S, [[z[n-1][G+c][j] for j in range(k)] for c in range(C)])
            x = []
            for i in range(n):
                xi = []
                for r in range(b):
                    row = []
                    for j in range(k):
                        acc = z[i][r][j]
                        for c in range(C):
                            acc = _csub(acc, _cmul(z[i][r][k+c], W[c][j]))
                        row.append(acc)
                    xi.append(row)
                x.append(xi)
        worst = Decimal(0)
        for j in range(k):
            for i in range(n):
                for r in range(b):
                    terms = [_cmul(Ad[i][r][q], x[i][q][j]) for q in range(b)]
                    if i > 0:
                        terms.append(_cmul(Al[i][r], x[i-1][r][j]))
                    if i < n-1:
                        terms.append(_cmul(Au[i][r], x[i+1][r][j]))
                    if i == 0 and r >= G and use:
                        terms.append(_cmul(corner[r-G], x[n-1][r][j]))
                    acc = ZERO
                    for t in terms:
                        acc = _cadd(acc, t)
                    den = sum((_cabs(t) for t in terms), Decimal(0))+_cabs(rhs[j][i][r])
                    if den > 0:
                        worst = max(worst, _cabs(_csub(acc, rhs[j][i][r]))/den)
    return x, worst


def _weights(groups, G):
    if groups is None:
        return [1.0]
    if isinstance(groups, int):
        return [1.0 if g == groups else 0.0 for g in range(G)]
    return [float(t) for t in groups]


def _edges(spec):
    e = [Decimal(0)]
    for h in spec['dx']:
        e.append(e[-1]+h)
    return e


def _overlap(spec, a, b):
    e, a, b = _edges(spec), Decimal(float(a)), Decimal(float(b))
    return [max(Decimal(0), min(e[i+1], b)-max(e[i], a)) for i in range(len(spec['dx']))]


def _shape(spec, shape, system, omega):
    n = len(spec['dx'])
    if shape.kind == 'uniform':
        return [ONE]*n
    if shape.kind == 'window':
        ov = _overlap(spec, shape.x_lo_cm, shape.x_hi_cm)
        return [(ov[i]/spec['dx'][i], Decimal(0)) for i in range(n)]
    if shape.kind == 'advected':
        e = _edges(spec)
        return [_cexp((Decimal(0), -Decimal(float(omega))*((e[i]+e[i+1])/2)/spec['u']))
                for i in range(n)]
    if shape.kind == 'explicit':
        return [_cd(t) for t in shape.values]
    raise NotImplementedError(shape.kind)


def exact_forcing(spec, system, mode, omega):
    """[n][G + C] decimal forcing of a noise_sim.Mode (sum of its terms)."""
    G, C, n = spec['G'], spec['C'], len(spec['dx'])
    phi0 = [[Decimal(float(system.phi0[g, i])) for i in range(n)] for g in range(G)]
    out = [[ZERO]*(G+C) for _ in range(n)]
    for t in mode.terms:
        w = [Decimal(v) for v in _weights(t.groups, G)]
        coef = Decimal(t.coefficient)
        sh = _shape(spec, t.shape, system, omega)
        for i in range(n):
            if t.kind == 'source':
                for g in range(G):
                    out[i][g] = _cadd(out[i][g], (coef*w[g]*sh[i][0], coef*w[g]*sh[i][1]))
            elif t.kind == 'absorption':
                for g in range(G):
                    sc = spec['sa'][g] if t.unit == ns.RELATIVE else Decimal(1)
                    f = -coef*w[g]*sc*phi0[g][i]
                    out[i][g] = _cadd(out[i][g], (f*sh[i][0], f*sh[i][1]))
            else:
                delta = [coef*w[h]*(spec['nsf'][h] if t.unit == ns.RELATIVE else 1)
                         for h in range(G)]
                B = [sum(spec['beta'][c][h] for c in range(C)) for h in range(G)]
                prompt = sum(((1-B[h])*delta[h]*phi0[h][i] for h in range(G)), Decimal(0))
                for g in range(G):
                    f = spec['chi_p'][g]*prompt
                    out[i][g] = _cadd(out[i][g], (f*sh[i][0], f*sh[i][1]))
                for c in range(C):
                    f = sum((spec['beta'][c][h]*delta[h]*phi0[h][i] for h in range(G)),
                            Decimal(0))
                    out[i][G+c] = _cadd(out[i][G+c], (f*sh[i][0], f*sh[i][1]))
    return out


def exact_row(spec, detector):
    """[G][n] decimal detector row (no normalization or electronics)."""
    G, n = spec['G'], len(spec['dx'])
    w = [Decimal(v) for v in _weights(detector.groups, G)]
    if isinstance(detector, nf.FaceCurrent):
        b = 0 if detector.face == 'left' else n-1
        sp_ = [[Decimal(0)]*n for _ in range(G)]
        for g in range(G):
            sp_[g][b] = w[g]*2*spec['D'][g]/spec['dx'][b]
        return sp_
    if detector.kind == 'uniform':
        tot = sum(spec['dx'], Decimal(0))
        f = [h/tot for h in spec['dx']]
    elif detector.kind == 'window':
        ov = _overlap(spec, detector.x_lo_cm, detector.x_hi_cm)
        tot = sum(ov, Decimal(0))
        f = [o/tot for o in ov]
    else:
        e, x = _edges(spec), Decimal(float(detector.x_cm))
        k = min(max(i for i in range(n) if e[i] <= x), n-1)
        f = [Decimal(1) if i == k else Decimal(0) for i in range(n)]
    return [[w[g]*f[i] for i in range(n)] for g in range(G)]


def exact_kernel(system, modes, detectors, omega):
    """(K (D, M) complex at the 50-digit exact FV solution, backward error)."""
    spec = fv_spec(system)
    G, n = spec['G'], len(spec['dx'])
    with localcontext() as ctx:
        ctx.prec = PREC
        rhs = [exact_forcing(spec, system, m, omega) for m in modes]
    x, be = exact_solve(spec, omega, rhs)
    K = np.empty((len(detectors), len(modes)), dtype=complex)
    with localcontext() as ctx:
        ctx.prec = PREC
        for d, det in enumerate(detectors):
            row = exact_row(spec, det)
            y0 = sum((row[g][i]*Decimal(float(system.phi0[g, i])) for g in range(G)
                      for i in range(n)), Decimal(0))
            fac = ONE if det.normalization == 'absolute' else (1/y0, Decimal(0))
            if det.electronics is not None:
                el = det.electronics
                wd = Decimal(float(omega))
                num = _cexp((Decimal(0), -wd*Decimal(el.get('delay_s', 0.0))))
                num = (Decimal(el.get('gain', 1.0))*num[0], Decimal(el.get('gain', 1.0))*num[1])
                fac = _cmul(fac, _cdiv(num, (Decimal(1), wd*Decimal(el.get('time_constant_s',
                                                                             0.0)))))
            for j in range(len(modes)):
                acc = ZERO
                for g in range(G):
                    for i in range(n):
                        if row[g][i] != 0:
                            xg = x[i][g][j]
                            acc = (acc[0]+row[g][i]*xg[0], acc[1]+row[g][i]*xg[1])
                K[d, j] = _cfloat(_cmul(fac, acc))
    return K, float(be)


def stagnant_uniform_exact(system, omega) -> complex:
    """Closed form of the stagnant seed's uniform absorption mode (1/cm) seen
    by the uniform detector: -phi0/(s/v + sigma_a - nu_sigma_f
    + nu_sigma_f sum_i beta_i s/(lambda_i + s)), in decimal."""
    med = system.medium
    with localcontext() as ctx:
        ctx.prec = PREC
        s = (Decimal(0), Decimal(float(omega)))
        nsf = Decimal(float(med['nu_sigma_f']))
        den = (Decimal(float(med['sigma_a']))-nsf, s[1]/Decimal(float(med['v'])))
        for p in system.precursors:
            t = _cdiv(_cmul((nsf*Decimal(float(p['beta'])), Decimal(0)), s),
                      (Decimal(float(p['lambda'])), s[1]))
            den = _cadd(den, t)
        phi0 = Decimal(float(system.phi0[0, 0]))
        return _cfloat(_cdiv((-phi0, Decimal(0)), den))


# ===========================================================================
# G1.1 defaults unchanged; faces of a system
# ===========================================================================

def test_g11_default_faces_and_describe():
    """A default flowing system is reflecting on both faces and describes
    itself with boundary='reflecting' exactly as before P1 (manifests
    bitwise); a zero-flux or mixed system reports both faces."""
    s = _system('msr_1g_flowing', 'reflecting', 8.0, 64)
    assert s.faces == ('reflecting', 'reflecting') and s.reflecting
    assert s.describe()['boundary'] == 'reflecting'
    med, pre = _material('msr_1g_flowing')
    d = ns.flowing_system(slab_1d(L, 64), med, pre, 8.0, 1.0, verified_band_rad_s=(0.1, 1e3))
    assert d.faces == ('reflecting', 'reflecting')
    assert d.describe()['boundary'] == 'reflecting'
    z = _system('msr_1g_flowing', 'zero_flux', 8.0, 64)
    assert z.describe()['boundary'] == {'left': 'zero_flux', 'right': 'zero_flux'}
    mx = _system('msr_2g_flowing', ('zero_flux', 'reflecting'), 8.0, 64)
    assert mx.faces == ('zero_flux', 'reflecting') and not mx.reflecting
    assert mx.describe()['boundary'] == {'left': 'zero_flux', 'right': 'reflecting'}
    case = config.load_case(ROOT/'configs'/'cases'/'t1_infinite_medium_1g.yaml')
    st = ns.system_from_case(case)
    assert st.faces == ('reflecting', 'reflecting')
    assert st.describe()['boundary'] == 'reflecting'


@pytest.mark.parametrize('c', C8+MIXED, ids=_id)
def test_g11_system_state_is_the_static_reference_of_its_faces(c):
    """flowing_system takes sigma_a and phi0 from the static reference with
    its own faces (bit for bit)."""
    name, f, loop = c
    med, pre = _material(name)
    left, right = _faces(f)
    m = slab_1d(L, 64)
    s = _system(name, f, loop, 64)
    st = flowing.static_reference_cell_averages(med, pre, L, loop, 1.0, m, left=left,
                                                right=right)
    assert np.array_equal(np.asarray(s.medium['sigma_a']), np.asarray(st['sigma_a']))
    assert np.array_equal(s.phi0, np.atleast_2d(np.real(np.asarray(st['phi0']))))
    assert s.faces == (left, right)


# ===========================================================================
# G1.2 zero-flux noise systems against the expm harmonic reference
# ===========================================================================

def _g12_errors(name, f, loop, omegas, n=512):
    """e per (omega, group): noise_sim.kernel (uniform fast absorption in
    1/cm, one uniform absolute detector per group) against the volume
    average of harmonic_reference_cell_averages with the same faces and
    sigma_a."""
    med, pre = _material(name)
    left, right = _faces(f)
    s = _system(name, f, loop, n)
    G = s.G
    sa, bracket = _critical(name, f, loop)
    assert np.array_equal(np.asarray(s.medium['sigma_a']), np.asarray(sa))
    mode = ns.absorption_mode('A_fast', ns.uniform(), groups=0, unit='1/cm')
    dets = [ns.Detector(f'g{g}', 'uniform', groups=g) for g in range(G)]
    K = ns.kernel(s, [mode], dets, omegas)['K'][:, :, 0]
    dx = s.mesh.cell_widths
    err = np.empty((len(omegas), G))
    for k, w in enumerate(omegas):
        ref = flowing.harmonic_reference_cell_averages(
            med, pre, s.mesh, w, loop, 1.0, 1.0, sigma_a=sa, root_bracket=bracket,
            left=left, right=right)
        ref = np.atleast_2d(np.array(ref))
        avg = (ref*dx).sum(axis=1)/dx.sum()
        err[k] = np.abs(K[k]-avg)/np.abs(avg)
    return err


G12_OMEGA_IDX = (0, 4, 8, 12, 16)           # 0.1, 1, 10, 100, 1000 rad/s
# Worst e over Omega_A3 per configuration (at the omega shown, in the default
# subset too), measured on owl: native / OPENBLAS_CORETYPE=Haswell
#   1g zero_flux loop  6.194039893089785e-03 / 6.194039893085142e-03 (1 rad/s)
#   1g zero_flux open  1.3419747834270374e-02 / 1.3419747834257407e-02 (0.1 rad/s)
#   2g zero_flux loop  6.672420921497237e-03 / 6.672422125640064e-03 (1 rad/s)
#   2g zero_flux open  1.8437143858469073e-02 / 1.8437159411758323e-02 (0.1 rad/s)
# The last is 0.92 of the bound (the card's preregistered 2e-2 stays): the FV
# discretization error near the 1/omega pole; the kernels differ by 8.4e-7 of
# it (the reference's dynamic solve), hence the pins' 1e-5.
G12_WORST = {('msr_1g_flowing', 'zero_flux', 8.0): 6.1940399e-3,
             ('msr_1g_flowing', 'zero_flux', None): 1.34197478e-2,
             ('msr_2g_flowing', 'zero_flux', 8.0): 6.6724215e-3,
             ('msr_2g_flowing', 'zero_flux', None): 1.8437151e-2}


@pytest.mark.parametrize('c', ZF4, ids=_id)
def test_g12_zero_flux_kernel_vs_harmonic_reference(c):
    """Gate G1.2: e <= 2e-2 per group at every omega of Omega_A3 (default:
    five points of it, with the worst point of every configuration, 0.1 or
    1 rad/s; the full grid under MSRNOISE_ST_P1_FULL=1); the worst values are
    pinned (G12_WORST)."""
    idx = range(17) if FULL else G12_OMEGA_IDX
    err = _g12_errors(*c, OMEGA_A3[list(idx)])
    assert np.all(np.isfinite(err))
    assert err.max() <= 2e-2, (c, err.max())
    if c in G12_WORST:
        assert err.max() == pytest.approx(G12_WORST[c], rel=1e-5)


@pytest.mark.parametrize('c', MIXED, ids=_id)
def test_mixed_faces_kernel_vs_harmonic_reference(c):
    """Not a card gate: a system with different faces (left zero_flux, right
    reflecting, and the reverse) against the harmonic reference with the
    same faces, e <= 2e-2 per group (a left/right swap anywhere in the
    system's static call or its FV solves fails)."""
    err = _g12_errors(*c, OMEGA_A3[[0, 8, 16]])
    assert err.max() <= 2e-2, (c, err.max())


# ===========================================================================
# G1.3 batched Green's map = -fv_green_function(form='D')
# ===========================================================================

G13_OMEGA = (0.1, 10.0, 1e3, 1e4)


def _g13_errors(name, f, loop, cells=None, n=256):
    medc, pre = _critical_medium(name, f, loop)
    left, right = _faces(f)
    m = slab_1d(L, n)
    G = _G(name)
    cells = list(range(n)) if cells is None else list(cells)
    worst = 0.0
    for w in G13_OMEGA:
        M = nf.green_map(m, medc, pre, w, loop, 1.0, left=left, right=right,
                         source_cells=cells)
        assert M.shape == (G, n, G, len(cells))
        for h in range(G):
            for j, k in enumerate(cells):
                ref = -np.atleast_2d(flowing.fv_green_function(
                    m, medc, pre, w, loop, 1.0, k, form='D', group=h, left=left,
                    right=right)['phi'])
                for g in range(G):
                    worst = max(worst, _e(M[g, :, h, j], ref[g]))
    return worst


@pytest.mark.parametrize('c', C8+MIXED, ids=_id)
def test_g13_green_map_equals_fv_green_function(c):
    """Gate G1.3: every column (source cell k, group h) of green_map equals
    -fv_green_function(form='D') to e <= 1e-12 per group, n = 256, omega in
    {0.1, 10, 1e3, 1e4} rad/s (default: eight source cells, both edges and
    the F_x0 cells; every cell under MSRNOISE_ST_P1_FULL=1). The mixed-face
    configurations are an addition (a left/right swap). Measured on every
    cell: 0 (bit for bit; owl, native and Haswell)."""
    m = slab_1d(L, 256)
    cells = None if FULL else sorted({0, 1, 128, 254, 255, *_x0_cells(m)})
    assert _g13_errors(*c, cells=cells) <= 1e-12


def test_g13_default_cells_order_and_subset():
    """source_cells selects and orders the columns; the default is every
    cell in order."""
    medc, pre = _critical_medium('msr_2g_flowing', 'zero_flux', 8.0)
    m = slab_1d(L, 32)
    full = nf.green_map(m, medc, pre, 3.0, 8.0, 1.0, left='zero_flux', right='zero_flux')
    sub = nf.green_map(m, medc, pre, 3.0, 8.0, 1.0, left='zero_flux', right='zero_flux',
                       source_cells=[17, 3])
    assert full.shape == (2, 32, 2, 32)
    np.testing.assert_allclose(sub, full[:, :, :, [17, 3]], rtol=1e-13, atol=0)
    chunked = nf.green_map(m, medc, pre, 3.0, 8.0, 1.0, left='zero_flux', right='zero_flux',
                           chunk=5)
    np.testing.assert_allclose(chunked, full, rtol=1e-13, atol=0)


@pytest.mark.parametrize('c', (('msr_2g_flowing', 'zero_flux', 8.0),
                               ('msr_1g_flowing', 'reflecting', None)), ids=_id)
def test_g13_whole_map_equals_fv_green_function(c):
    """G1.3 on the whole default map (every source cell, 32 cells): M[g, i,
    h, k] is the response in cell i to the source in cell k (the flow makes
    the map unsymmetric, so a transposed map fails)."""
    name, f, loop = c
    medc, pre = _critical_medium(name, f, loop)
    m = slab_1d(L, 32)
    G = _G(name)
    for w in (0.1, 50.0):
        M = nf.green_map(m, medc, pre, w, loop, 1.0, left=f, right=f)
        A = M[0, :, 0, :]
        assert _e(A, A.T) > 1e-9          # far above the comparison's 1e-12
        for h in range(G):
            for k in range(32):
                ref = -np.atleast_2d(flowing.fv_green_function(
                    m, medc, pre, w, loop, 1.0, k, form='D', group=h, left=f,
                    right=f)['phi'])
                for g in range(G):
                    assert _e(M[g, :, h, k], ref[g]) <= 1e-12


# ===========================================================================
# G1.4 map against the exact point-source response; G1.6 face currents
# ===========================================================================

def _g14_error(name, f, loop, n, w):
    """max over F_x0 and (g, h) of e per group: green_map (cell averages)
    against point_source_response at the cell centres, x0 = the source
    cell's centre."""
    medc, pre = _critical_medium(name, f, loop)
    left, right = _faces(f)
    m = slab_1d(L, n)
    G = _G(name)
    cells = _x0_cells(m)
    M = nf.green_map(m, medc, pre, w, loop, 1.0, left=left, right=right, source_cells=cells)
    worst = 0.0
    for j, k in enumerate(cells):
        for h in range(G):
            r = flowing.point_source_response(medc, pre, L, loop, 1.0, m.cell_centers,
                                              float(m.cell_centers[k]), w, group=h,
                                              left=left, right=right)
            ref = np.atleast_2d(r['phi'])
            for g in range(G):
                worst = max(worst, _e(M[g, :, h, j], ref[g]))
    return worst


@pytest.mark.parametrize('c', C8, ids=_id)
def test_g14_green_map_vs_exact(c):
    """Gate G1.4: e <= 2e-2 at n = 1024 on Omega_A, F_x0, every (g, h);
    e(1024) < e(256) at every omega; log4(e(256)/e(1024)) >= 1.8 at
    omega in {1e3, 10^3.5, 1e4} (default: 0.1, 1, 1e3, 10^3.5 and 1e4
    rad/s, with the worst point of every configuration, 0.1 or 1 rad/s; the
    full Omega_A under MSRNOISE_ST_P1_FULL=1). Measured (owl, native and
    Haswell, the same to the digits shown): at most 8.2161e-3 (2-G, zero
    flux, open inlet, 0.1 rad/s); orders 1.9990-2.0009 at 1e3, 10^3.5 and
    1e4 rad/s; files 00runs/tmp/TASK-20261012-03/P1/test-author/3/probe/
    values_native.json and .../test-author/1/probe/values_haswell.json)."""
    idx = range(21) if FULL else (0, 4, 16, 18, 20)
    for k in idx:
        w = OMEGA_A[k]
        e1024 = _g14_error(*c, 1024, w)
        e256 = _g14_error(*c, 256, w)
        assert e1024 <= 2e-2, (c, w, e1024)
        assert e1024 < e256, (c, w, e256, e1024)
        if k in (16, 18, 20):          # 1e3, 10^3.5, 1e4 rad/s
            assert np.log(e256/e1024)/np.log(4) >= 1.8, (c, w, e256, e1024)


def _face_modes(m, G):
    """Unit-strength box sources (density 1/dx) at the F_x0 cells, every
    group, as noise_sim source modes (n/(cm^3 s))."""
    modes, where = [], []
    for j, k in enumerate(_x0_cells(m)):
        v = np.zeros(m.n_cells)
        v[k] = 1.0/m.cell_widths[k]
        for h in range(G):
            modes.append(ns.source_mode(f's{j}_{h}', ns.explicit(v), groups=h))
            where.append((k, h))
    return modes, where


def _g16_errors(name, loop, n, omegas):
    """e per (omega, face, g, h) over F_x0: the FV face current (FaceCurrent
    rows through noise_field.kernel) against J(0) and -J(L) of
    point_source_response."""
    s = _system(name, 'zero_flux', loop, n)
    medc, pre = s.medium, s.precursors
    m, G = s.mesh, s.G
    modes, where = _face_modes(m, G)
    dets = [nf.FaceCurrent(f'{face}{g}', face, groups=g)
            for face in ('left', 'right') for g in range(G)]
    K = nf.kernel(s, modes, dets, omegas)['K']
    err = np.zeros((len(omegas), 2, G, G))
    for q, w in enumerate(omegas):
        ex = np.zeros((2, G, len(modes)), dtype=complex)
        for j, (k, h) in enumerate(where):
            r = flowing.point_source_response(medc, pre, L, loop, 1.0, [0.0, L],
                                              float(m.cell_centers[k]), w, group=h,
                                              left='zero_flux', right='zero_flux')
            J = np.atleast_2d(r['J'])
            ex[0, :, j] = J[:, 0]
            ex[1, :, j] = -J[:, 1]
        for a in range(2):
            for g in range(G):
                for h in range(G):
                    cols = [j for j, (_, hh) in enumerate(where) if hh == h]
                    err[q, a, g, h] = _e(K[q, a*G+g, cols], ex[a, g, cols])
    return err


@pytest.mark.parametrize('c', ZF4, ids=_id)
def test_g16_face_current_vs_exact(c):
    """Gate G1.6: e <= 2e-2 at n = 1024 on Omega_A (zero-flux half of C8,
    F_x0, every (g, h), both faces) and log4(e(256)/e(1024)) >= 1.8 at
    omega >= 1e3 rad/s (default: 0.1, 1, 10 and every omega >= 1e3; the full
    Omega_A under MSRNOISE_ST_P1_FULL=1). The exact outward currents also
    fix the sign of the right face and the factor 2 D_g/dx_b (D_g = 1.45,
    0.85 on the 2-G medium). Measured (owl, native and Haswell, the same to
    the digits shown): at most 8.2164e-3 (2-G, open inlet, 0.1 rad/s); orders
    1.9999-2.0064 at omega >= 1e3 rad/s (the 2-G configurations 2.0024-2.0064,
    the 1-G ones 1.9999-2.0006), 1.9978 or more for each face and (g, h)
    alone (files 00runs/tmp/TASK-20261012-03/P1/test-author/3/probe/
    values_native.json and .../test-author/1/probe/values_haswell.json)."""
    name, _, loop = c
    idx = list(range(21)) if FULL else [0, 4, 8, 16, 17, 18, 19, 20]
    w = OMEGA_A[idx]
    e1024 = _g16_errors(name, loop, 1024, w)
    assert e1024.max() <= 2e-2, (c, e1024.max())
    hi = [q for q, k in enumerate(idx) if k >= 16]
    e256 = _g16_errors(name, loop, 256, w[hi])
    worst1024 = e1024[hi].reshape(len(hi), -1).max(axis=1)
    worst256 = e256.reshape(len(hi), -1).max(axis=1)
    order = np.log(worst256/worst1024)/np.log(4)
    assert np.all(order >= 1.8), (c, order)


# ===========================================================================
# G1.5 adjoint = forward
# ===========================================================================

def d1d(G, zero_flux):
    """D_1D: windows [z - 1, z + 1] cm, z = 15..90 cm, both face currents on
    zero-flux systems; group weights (1) for 1-G, (1, 1) and (1, 0) for 2-G;
    absolute and own."""
    weights = [(1.0,)] if G == 1 else [(1.0, 1.0), (1.0, 0.0)]
    dets = []
    for norm in ('absolute', 'own'):
        for wi, w in enumerate(weights):
            for z in (15, 30, 45, 60, 75, 90):
                dets.append(ns.Detector(f'w{z}_{wi}_{norm}', 'window', x_lo_cm=z-1.0,
                                        x_hi_cm=z+1.0, groups=w, normalization=norm))
            if zero_flux:
                for face in ('left', 'right'):
                    dets.append(nf.FaceCurrent(f'{face}_{wi}_{norm}', face, groups=w,
                                               normalization=norm))
    return dets


def _cell_elements(m, G, cells, kinds=('absorption',)):
    modes = []
    for kind in kinds:
        for g in range(G):
            for k in cells:
                v = np.zeros(m.n_cells)
                v[k] = 1.0
                modes.append(ns.Mode(f'{kind[0]}{g}_{k}', (ns.Term(
                    kind, ns.explicit(v), groups=g, unit='1/cm'),)))
    return modes


def _adjoint_vs_forward(s, modes, dets, omegas):
    ka = nf.kernel(s, modes, dets, omegas, method='adjoint')
    kf = nf.kernel(s, modes, dets, omegas, method='forward')
    assert ka['method'] == 'adjoint' and kf['method'] == 'forward'
    assert ka['backward_error_axes'] == ('f', 'detector')
    assert kf['backward_error_axes'] == ('f', 'mode')
    assert ka['K'].shape == kf['K'].shape == (len(omegas), len(dets), len(modes))
    num = np.abs(ka['K']-kf['K']).max(axis=2)
    den = np.abs(kf['K']).max(axis=2)
    return num/den                                             # (F, D)


@pytest.mark.parametrize('c', C8, ids=_id)
def test_g15_adjoint_equals_forward(c):
    """Gate G1.5: kernel(method='adjoint') against method='forward' for D_1D
    and unit cell elements of absorption (1/cm) in every group: e <= 1e-10
    per detector and omega, n = 512, Omega_A (default: 0.1, 10, 1e3, 1e4
    rad/s and ten cells per group; every cell and omega under
    MSRNOISE_ST_P1_FULL=1). Fission elements are added (their b_C rows).
    Measured on the full grid (owl, native): at most 7.33e-13 (1-G, zero
    flux, open inlet)."""
    name, f, loop = c
    s = _system(name, f, loop, 512)
    cells = range(512) if FULL else (0, 1, 79, 158, 255, 256, 400, 460, 510, 511)
    modes = _cell_elements(s.mesh, s.G, cells, kinds=('absorption', 'fission'))
    omegas = OMEGA_A if FULL else OMEGA_A[[0, 8, 16, 20]]
    e = _adjoint_vs_forward(s, modes, d1d(s.G, f == 'zero_flux'), omegas)
    assert np.all(np.isfinite(e)) and e.max() <= 1e-10, (c, e.max())


@pytest.mark.parametrize('c', MIXED, ids=_id)
def test_adjoint_equals_forward_mixed_faces(c):
    """Not a card gate: G1.5 on the mixed-face systems (the adjoint's block
    and the forward solve must use the same left and right faces)."""
    name, f, loop = c
    s = _system(name, f, loop, 128)
    modes = _cell_elements(s.mesh, s.G, (0, 40, 127), kinds=('absorption', 'fission'))
    zf = [face for face, kind in zip(('left', 'right'), _faces(f)) if kind == 'zero_flux']
    dets = [ns.Detector('w', 'window', x_lo_cm=20.0, x_hi_cm=30.0,
                        groups=(1.0,)*s.G)]+[nf.FaceCurrent(f'J{face}', face, groups=(1.0,)*s.G)
                                             for face in zf]
    e = _adjoint_vs_forward(s, modes, dets, OMEGA_A[[0, 12, 20]])
    assert e.max() <= 1e-10


# ---------------------------------------------------------------------------
# return fraction r != 1 and a graded mesh (not card gates; review r1,
# REV-03f955e-02: every C8 system has r = 1 and a uniform slab_1d mesh)
# ---------------------------------------------------------------------------

R09 = 0.9


@functools.lru_cache(maxsize=None)
def _graded(n, ratio, reverse=False):
    """A geometrically graded Mesh1D on [0, L]: widths in ratio `ratio`
    from the left face cell to the right one (reversed: from right to
    left), so the two face cells have different widths."""
    w = (ratio**(1.0/(n-1)))**np.arange(n)
    w = w*(L/w.sum())
    if reverse:
        w = w[::-1].copy()
    return Mesh1D(np.cumsum(w)-w/2, w, L)


@functools.lru_cache(maxsize=None)
def _system_on(mesh_key, r):
    """2-G, zero flux on both faces, 8 s loop, return fraction r, on the
    mesh named by mesh_key (('uniform', n) or ('graded', n, ratio,
    reverse))."""
    med, pre = _material('msr_2g_flowing')
    m = slab_1d(L, mesh_key[1]) if mesh_key[0] == 'uniform' else _graded(*mesh_key[1:])
    return ns.flowing_system(m, med, pre, 8.0, r, verified_band_rad_s=(0.1, 1e3),
                             left='zero_flux', right='zero_flux', name=str(mesh_key))


def _map_vs_fv_green(s, omegas, cells):
    """Worst e per group of green_map's columns against
    -fv_green_function(form='D') with the system's loop, return fraction
    and faces (one spsolve per box source)."""
    m, worst = s.mesh, 0.0
    for w in omegas:
        M = nf.green_map(m, s.medium, s.precursors, w, s.loop_time_s, s.return_fraction,
                         left=s.faces[0], right=s.faces[1], source_cells=cells)
        for h in range(s.G):
            for j, k in enumerate(cells):
                ref = -np.atleast_2d(flowing.fv_green_function(
                    m, s.medium, s.precursors, w, s.loop_time_s, s.return_fraction, k,
                    form='D', group=h, left=s.faces[0], right=s.faces[1])['phi'])
                for g in range(s.G):
                    worst = max(worst, _e(M[g, :, h, j], ref[g]))
    return worst


def test_return_fraction_below_one():
    """r = 0.9 (2-G, zero flux, 8 s loop): the system's state is the static
    reference's at r = 0.9; adjoint = forward (G1.5's 1e-10) for D_1D and
    cell elements; the adjoint kernel against the 50-digit exact FV
    solution (G1.7's C kappa eps; the decimal block reads r itself);
    green_map = -fv_green_function at r = 0.9 (G1.3's 1e-12); green_map
    against point_source_response(return_fraction=0.9) at n = 512 (G1.4's
    2e-2; measured 1.4e-3 at 0.1 rad/s). The return fraction is visible:
    the r = 0.9 and r = 1 maps differ by 5.7e-2 at 0.1 rad/s (1.8e-7 at 10
    rad/s), so the low frequency is the one that sees it."""
    med, pre = _material('msr_2g_flowing')
    s = _system_on(('uniform', 128), R09)
    assert s.return_fraction == R09
    st = flowing.static_reference_cell_averages(med, pre, L, 8.0, R09, s.mesh,
                                                left='zero_flux', right='zero_flux')
    assert np.array_equal(np.asarray(s.medium['sigma_a']), np.asarray(st['sigma_a']))
    assert not np.array_equal(np.asarray(s.medium['sigma_a']),
                              np.asarray(_critical('msr_2g_flowing', 'zero_flux', 8.0)[0]))
    cells = (0, 1, 31, 64, 115, 126, 127)
    modes = _cell_elements(s.mesh, 2, cells, kinds=('absorption', 'fission'))
    e = _adjoint_vs_forward(s, modes, d1d(2, True), OMEGA_A[[0, 4, 8, 20]])
    assert e.max() <= 1e-10, e.max()
    # adjoint against the exact FV solution of the r = 0.9 block
    dets = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 1.0)),
            nf.FaceCurrent('Jr', 'right', groups=(1.0, 0.0), normalization='own')]
    mo = [ns.absorption_mode('a', groups=0), ns.fission_mode('f', ns.window(40.0, 60.0), groups=1)]
    for w in (0.1, 1.0):
        K = nf.kernel(s, mo, dets, [w])['K'][0]
        ref, be = exact_kernel(s, mo, dets, w)
        assert be <= 1e-40
        kap = kappa_1(nf.system_block(s, w), transpose=True)
        e_ex = np.abs(K-ref).max(axis=1)/np.abs(ref).max(axis=1)
        assert np.all(e_ex <= G17_C*kap*EPS), (w, e_ex, kap)
    assert _map_vs_fv_green(s, (0.1, 10.0), range(128)) <= 1e-12
    m = s.mesh
    M9 = nf.green_map(m, s.medium, pre, 0.1, 8.0, R09, left='zero_flux', right='zero_flux',
                      source_cells=[31, 64])
    M1 = nf.green_map(m, s.medium, pre, 0.1, 8.0, 1.0, left='zero_flux', right='zero_flux',
                      source_cells=[31, 64])
    assert _e(M1, M9) > 1e-3
    # against the exact point-source response at r = 0.9, n = 512
    m5 = slab_1d(L, 512)
    cells5 = _x0_cells(m5)
    for w in (0.1, 10.0, 1e3):
        M = nf.green_map(m5, s.medium, pre, w, 8.0, R09, left='zero_flux', right='zero_flux',
                         source_cells=cells5)
        for j, k in enumerate(cells5):
            for h in range(2):
                ref = flowing.point_source_response(
                    s.medium, pre, L, 8.0, R09, m5.cell_centers, float(m5.cell_centers[k]), w,
                    group=h, left='zero_flux', right='zero_flux')['phi']
                for g in range(2):
                    assert _e(M[g, :, h, j], ref[g]) <= 2e-2, (w, k, g, h)


@pytest.mark.parametrize('reverse', (False, True), ids=('coarse-right', 'coarse-left'))
def test_graded_mesh(reverse):
    """A graded mesh (widths in ratio 3 from one face cell to the other;
    256 cells: 0.2145 and 0.6435 cm at the faces) on the 2-G, zero-flux,
    8 s loop system:
    1. green_map = -fv_green_function (1e-12) on every cell of a 64-cell
       graded mesh and on cells of the 256-cell one (the box density is
       1/dx_k of each source cell);
    2. the face-current rows are 2 D_g w_g/dx_b with dx_b the width of each
       face's own cell (D_g = 1.45, 0.85), zero elsewhere;
    3. the face-current kernel equals 2 D_g phi_g,b/dx_b of the
       fv_green_function solution of each box source (1e-12);
    4. adjoint = forward (1e-10);
    5. the face currents and the map against point_source_response (the
       G1.6 and G1.4 bound 2e-2; measured 3.5e-3 at most, 0.1 rad/s)."""
    med, pre = _material('msr_2g_flowing')
    s64 = _system_on(('graded', 64, 3.0, reverse), 1.0)
    assert _map_vs_fv_green(s64, (0.1, 1e3), range(64)) <= 1e-12
    s = _system_on(('graded', 256, 3.0, reverse), 1.0)
    m = s.mesh
    dx = m.cell_widths
    assert abs(max(dx[0], dx[-1])/min(dx[0], dx[-1])-3.0) <= 1e-9
    cells = sorted({0, 1, 100, 254, 255, *_x0_cells(m)})
    assert _map_vs_fv_green(s, (0.1, 1e3), cells) <= 1e-12
    D, wts = (1.45, 0.85), (1.0, 0.5)
    for face, b in (('left', 0), ('right', 255)):
        row = nf.detector_row(s, nf.FaceCurrent('J', face, groups=wts))
        expect = np.zeros(2*256)
        for g in range(2):
            expect[g*256+b] = wts[g]*2*D[g]/dx[b]
        np.testing.assert_allclose(row, expect, rtol=1e-15, atol=0)
    modes, where = _face_modes(m, 2)
    dets = [nf.FaceCurrent(f'{face}{g}', face, groups=g)
            for face in ('left', 'right') for g in range(2)]
    omegas = (0.1, 10.0, 1e3)
    K = nf.kernel(s, modes, dets, omegas)['K']
    for q, w in enumerate(omegas):
        fv = np.zeros((4, len(modes)), dtype=complex)
        ex = np.zeros((4, len(modes)), dtype=complex)
        for j, (k, h) in enumerate(where):
            phi = -np.atleast_2d(flowing.fv_green_function(
                m, s.medium, pre, w, 8.0, 1.0, k, form='D', group=h, left='zero_flux',
                right='zero_flux')['phi'])
            J = np.atleast_2d(flowing.point_source_response(
                s.medium, pre, L, 8.0, 1.0, [0.0, L], float(m.cell_centers[k]), w, group=h,
                left='zero_flux', right='zero_flux')['J'])
            for g in range(2):
                fv[g, j] = 2*D[g]*phi[g, 0]/dx[0]
                fv[2+g, j] = 2*D[g]*phi[g, -1]/dx[-1]
                ex[g, j], ex[2+g, j] = J[g, 0], -J[g, 1]
        for d in range(4):
            assert _e(K[q, d], fv[d]) <= 1e-12, (w, d)
            assert _e(K[q, d], ex[d]) <= 2e-2, (w, d)
        M = nf.green_map(m, s.medium, pre, w, 8.0, 1.0, left='zero_flux', right='zero_flux',
                         source_cells=_x0_cells(m))
        for j, k in enumerate(_x0_cells(m)):
            for h in range(2):
                ref = flowing.point_source_response(
                    s.medium, pre, L, 8.0, 1.0, m.cell_centers, float(m.cell_centers[k]), w,
                    group=h, left='zero_flux', right='zero_flux')['phi']
                for g in range(2):
                    assert _e(M[g, :, h, j], ref[g]) <= 2e-2, (w, k, g, h)
    el = _cell_elements(m, 2, (0, 77, 255), kinds=('absorption', 'fission'))
    det = [ns.Detector('w', 'window', x_lo_cm=10.0, x_hi_cm=13.0, groups=(1.0, 1.0)),
           nf.FaceCurrent('Jl', 'left', groups=(1.0, 0.2)),
           nf.FaceCurrent('Jr', 'right', groups=(0.3, 1.0), normalization='own')]
    assert _adjoint_vs_forward(s, el, det, OMEGA_A[[0, 12, 20]]).max() <= 1e-10


def test_importance_is_the_transposed_solve():
    """importance(): y_d = A^{-T} r_d (transpose, not conjugate transpose):
    A^T y = r to roundoff, K = E N y^T b equals the forward kernel, and the
    neutron/precursor views are the full-block layout."""
    s = _system('msr_2g_flowing', 'zero_flux', 8.0, 128)
    dets = [ns.Detector('w', 'window', x_lo_cm=40.0, x_hi_cm=60.0, groups=(1.0, 0.5)),
            nf.FaceCurrent('Jr', 'right', groups=(1.0, 0.0))]
    w = 0.7
    imp = nf.importance(s, dets, w)
    A = nf.system_block(s, w)
    N = A.shape[0]
    assert N == 128*3 and imp['importance'].shape == (2, N)
    for d in range(2):
        r = np.zeros(N)
        r[:256] = nf.detector_row(s, dets[d])
        y = imp['importance'][d]
        assert np.abs(A.T@y-r).max() <= 1e-12*(abs(A).T@np.abs(y)).max()
        assert np.abs(A.conj().T@y-r).max() > 1e-6*np.abs(r).max()
    np.testing.assert_array_equal(imp['neutron'], imp['importance'][:, :256].reshape(2, 2, 128))
    np.testing.assert_array_equal(imp['precursor'], imp['importance'][:, 256:].reshape(2, 1, 128))
    modes = _cell_elements(s.mesh, 2, (5, 64), kinds=('absorption', 'fission'))
    kf = nf.kernel(s, modes, dets, [w], method='forward')['K'][0]
    B = np.zeros((N, len(modes)), dtype=complex)
    for j, mo in enumerate(modes):
        b_n, b_c = mo.forcing(s, w)
        B[:256, j] = b_n.ravel()
        if b_c is not None:
            B[256:, j] = np.asarray(b_c).ravel()
    np.testing.assert_allclose(imp['importance']@B, kf, rtol=1e-11, atol=0)
    assert np.all(imp['backward_error'] <= 1e-13)
    np.testing.assert_allclose(imp['y0'], [nf.detector_row(s, d)@s.phi0.ravel() for d in dets],
                               rtol=1e-15)


def test_stagnant_importance_uses_the_full_block():
    """A stagnant system's importance lives on operators.noise_block (phi and
    the precursors), and its adjoint kernel equals the forward one."""
    case = config.load_case(ROOT/'configs'/'cases'/'t1_infinite_medium_1g.yaml')
    s = ns.system_from_case(case)
    dets = [ns.Detector('core', 'uniform'), ns.Detector('w', 'window', x_lo_cm=10.0,
                                                        x_hi_cm=40.0, normalization='own')]
    imp = nf.importance(s, dets, 0.5)
    assert imp['importance'].shape == (2, 64*(1+len(s.precursors)))
    modes = [ns.absorption_mode('a', ns.gaussian(30.0, 5.0)),
             ns.fission_mode('f', ns.window(50.0, 70.0))]
    e = _adjoint_vs_forward(s, modes, dets, [1e-2, 0.5, 30.0])
    assert e.max() <= 1e-10


# ===========================================================================
# detector rows (in-core functionals, face currents, own, electronics)
# ===========================================================================

def _own_functional(m, kind, a=None, b=None, x=None):
    """The in-core functional as cell weights, derived here: volume average,
    window overlap average, point cell."""
    edges = np.concatenate([[0.0], np.cumsum(m.cell_widths)])
    if kind == 'uniform':
        return m.cell_widths/m.cell_widths.sum()
    if kind == 'window':
        ov = np.clip(np.minimum(edges[1:], b)-np.maximum(edges[:-1], a), 0.0, None)
        return ov/ov.sum()
    e = np.zeros(m.n_cells)
    e[min(int(np.searchsorted(edges, x, side='right'))-1, m.n_cells-1)] = 1.0
    return e


@pytest.mark.parametrize('weights', [(1.0, 0.0), (0.0, 1.0), (0.3, 1.7)])
def test_detector_rows_are_the_functionals(weights):
    """detector_row: the functional of each detector kind in each group's
    block, times that group's weight; FaceCurrent: 2 D_g w_g/dx_b at the
    face cell (D_g = 1.45, 0.85), zero elsewhere."""
    s = _system('msr_2g_flowing', 'zero_flux', 8.0, 64)
    m, n = s.mesh, 64
    cases = [(ns.Detector('u', 'uniform', groups=weights), ('uniform',)),
             (ns.Detector('w', 'window', x_lo_cm=12.3, x_hi_cm=47.1, groups=weights),
              ('window', 12.3, 47.1)),
             (ns.Detector('p', 'point', x_cm=33.3, groups=weights), ('point', None, None, 33.3))]
    for det, spec in cases:
        row = nf.detector_row(s, det)
        f = _own_functional(m, *spec)
        expect = np.concatenate([weights[g]*f for g in range(2)])
        np.testing.assert_allclose(row, expect, rtol=1e-14, atol=1e-300)
        rng = np.random.default_rng(3)
        field = rng.standard_normal((1, 2, n))+1j*rng.standard_normal((1, 2, n))
        np.testing.assert_allclose(row@field[0].ravel(), det.apply(s, field)[0], rtol=1e-13)
    D, dx = (1.45, 0.85), m.cell_widths
    for face, b in (('left', 0), ('right', n-1)):
        row = nf.detector_row(s, nf.FaceCurrent('J', face, groups=weights))
        expect = np.zeros(2*n)
        for g in range(2):
            expect[g*n+b] = weights[g]*2*D[g]/dx[b]
        np.testing.assert_allclose(row, expect, rtol=1e-15, atol=0)


def test_face_current_own_and_electronics():
    """FaceCurrent 'own' divides by J0 = r phi0 (derived here from phi0),
    electronics multiply by gain exp(-i omega delay)/(1 + i omega tau)
    (delay_s > 0: a lag); an in-core detector with a delay too."""
    s = _system('msr_1g_flowing', 'zero_flux', None, 128)
    mode = ns.absorption_mode('a', ns.window(20.0, 50.0))
    el = dict(gain=2.5, time_constant_s=1e-3, delay_s=2e-3)
    dets = [nf.FaceCurrent('Jl', 'left'), nf.FaceCurrent('Jl_own', 'left', normalization='own'),
            nf.FaceCurrent('Jl_el', 'left', electronics=el),
            ns.Detector('w', 'window', x_lo_cm=60.0, x_hi_cm=80.0),
            ns.Detector('w_el', 'window', x_lo_cm=60.0, x_hi_cm=80.0, electronics=el),
            nf.FaceCurrent('Jr_own', 'right', normalization='own')]
    w = np.array([0.3, 30.0, 700.0])
    for method in ('adjoint', 'forward'):
        K = nf.kernel(s, [mode], dets, w, method=method)['K'][:, :, 0]
        J0l = 2*1.0*s.phi0[0, 0]/s.mesh.cell_widths[0]
        J0r = 2*1.0*s.phi0[0, -1]/s.mesh.cell_widths[-1]
        np.testing.assert_allclose(K[:, 1], K[:, 0]/J0l, rtol=1e-13)
        E = 2.5*np.exp(-1j*w*2e-3)/(1+1j*w*1e-3)
        np.testing.assert_allclose(K[:, 2], K[:, 0]*E, rtol=1e-13)
        np.testing.assert_allclose(K[:, 4], K[:, 3]*E, rtol=1e-13)
        assert np.all(np.abs(np.angle(K[:, 2]/K[:, 0])-np.angle(E)) < 1e-12)
        # right-face own: J0 > 0 (outward), the same sign convention as the left face
        assert J0r > 0
        ks = nf.kernel(s, [mode], [nf.FaceCurrent('Jr', 'right')], w, method=method)['K'][:, 0, 0]
        np.testing.assert_allclose(K[:, 5], ks/J0r, rtol=1e-13)
    kr = nf.kernel(s, [mode], dets, w)
    assert [d['y0'] for d in kr['detectors']][:2] == pytest.approx([J0l, J0l], rel=1e-15)
    assert kr['detectors'][0]['cell'] == 0 and kr['detectors'][5]['cell'] == 127


def test_own_uses_each_detectors_y0():
    """'own' divides each detector by its own steady value y0 (derived here
    from phi0), detectors with different y0 in one call."""
    s = _system('msr_1g_flowing', 'reflecting', 8.0, 128)
    m = s.mesh
    mode = ns.absorption_mode('a')
    a = [ns.Detector(f'a{z}', 'window', x_lo_cm=z, x_hi_cm=z+10.0) for z in (0.0, 45.0, 90.0)]
    o = [ns.Detector(f'o{z}', 'window', x_lo_cm=z, x_hi_cm=z+10.0, normalization='own')
         for z in (0.0, 45.0, 90.0)]
    w = [0.2, 20.0]
    for method in ('adjoint', 'forward'):
        K = nf.kernel(s, [mode], a+o, w, method=method)['K'][:, :, 0]
        for j, z in enumerate((0.0, 45.0, 90.0)):
            y0 = _own_functional(m, 'window', z, z+10.0)@s.phi0[0]
            np.testing.assert_allclose(K[:, 3+j], K[:, j]/y0, rtol=1e-13)
    y0s = [_own_functional(m, 'window', z, z+10.0)@s.phi0[0] for z in (0.0, 45.0, 90.0)]
    assert max(y0s)/min(y0s) > 1+1e-9


def test_absolute_window_matches_noise_sim():
    """An absolute window detector and a point detector through noise_field
    (both routes) equal noise_sim.kernel's own functionals."""
    s = _system('msr_2g_flowing', 'reflecting', 8.0, 256)
    modes = [ns.absorption_mode('a', groups=0), ns.fission_mode('f', ns.window(10.0, 30.0),
                                                                groups=1)]
    dets = [ns.Detector('w', 'window', x_lo_cm=33.0, x_hi_cm=71.0, groups=(1.0, 0.25)),
            ns.Detector('p', 'point', x_cm=80.0, groups=1),
            ns.Detector('u', 'uniform', groups=(0.0, 1.0), normalization='own')]
    w = [0.1, 5.0, 400.0]
    ref = ns.kernel(s, modes, dets, w)['K']
    for method in ('adjoint', 'forward'):
        assert _e(nf.kernel(s, modes, dets, w, method=method)['K'], ref) <= 1e-11


# ===========================================================================
# G1.7 consistency with noise_sim; each route against the 50-digit exact FV
# ===========================================================================

NOISE_CASES = ('n1_stagnant_seed_1g', 'flowing_slab_1g_windows', 'flowing_slab_2g_groups')


@functools.lru_cache(maxsize=None)
def _noise_case(name):
    case = config.load_noise_sim(NOISE_DIR/f'{name}.yaml')
    system = ns.system_from_case(case['base_case'])
    _, omega = config.noise_frequency_axes(case['frequency'])
    return system, tuple(run_noise.build_modes(case)), tuple(run_noise.build_detectors(case)), omega


@functools.lru_cache(maxsize=None)
def _routes(name):
    s, modes, dets, omega = _noise_case(name)
    return (ns.kernel(s, modes, dets, omega)['K'],
            nf.kernel(s, modes, dets, omega, method='forward')['K'],
            nf.kernel(s, modes, dets, omega, method='adjoint')['K'])


def _per_omega(x, ref):
    """e per (omega, detector): max over modes |x - ref| / max over modes |ref|."""
    return np.abs(x-ref).max(axis=2)/np.abs(ref).max(axis=2)


@pytest.mark.parametrize('name', NOISE_CASES)
def test_g17_forward_equals_noise_sim(name):
    """Gate G1.7 (forward): kernel(method='forward') against noise_sim.kernel,
    e <= 1e-12 per detector at every omega of the case's grid."""
    k_ns, k_fw, _ = _routes(name)
    e = _per_omega(k_fw, k_ns)
    assert e.max() <= 1e-12, (name, e.max())


EXACT_IDX = {'n1_stagnant_seed_1g': None,                     # closed form: whole grid
             'flowing_slab_1g_windows': (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50),
             'flowing_slab_2g_groups': (0, 5, 10, 15, 20, 25, 30, 35, 40)}
ROUTES = ('adjoint', 'noise_sim')

# G1.7, owner decision 2026-10-13 (post-results; it replaces the 2026-10-12
# rule "each route against the exact solution, e <= 1e-11 for omega >= 0.01
# rad/s and <= 1e-8 below", which both routes failed on the two flowing cases:
# up to 6.81e-10 on flowing_slab_1g_windows at 0.01 rad/s and 6.32e-11 on
# flowing_slab_2g_groups at 0.989 rad/s, common to both routes, from the
# rounding of the block's entries to doubles near the critical pole): every
# case and both routes against the 50-digit exact FV solution with
# e <= C kappa(omega) eps. Fixed before any kappa was evaluated (scratch
# PROGRESS.md of attempt 2): C = 10 (the owner's suggestion), eps =
# numpy.finfo(float).eps = 2^-52, and kappa the 1-norm condition number of the
# matrix each route solves, per case and omega: the adjoint route factors
# A = noise_field.system_block and solves A^T y = r, kappa_1(A^T) =
# ||A||_inf ||A^-1||_inf; noise_sim.kernel solves A x = b with
# flowing.coupled_block (flowing) or operators.noise_operator_reduced
# (stagnant), kappa_1(A) = ||A||_1 ||A^-1||_1. ||A|| exactly from the
# entries, ||A^-1|| exactly from the dense inverse splu(A).solve(I) (its
# relative error, about kappa eps, is far below C). Not
# scipy.sparse.linalg.onenormest: a lower-bound estimate drawing random +-1
# columns from the global numpy RNG (not reproducible).
G17_C = 10.0
EPS = float(np.finfo(float).eps)


def _route_matrix(system, route, w):
    """(the sparse matrix the route factors, True when it solves with the
    transpose)."""
    if route == 'adjoint':
        return nf.system_block(system, w), True
    if system.kind == 'stagnant':
        return operators.noise_operator_reduced(system.mesh, system.medium,
                                                system.precursors, w), False
    return flowing.coupled_block(system.mesh, system.medium, system.precursors, w,
                                 system.loop_time_s, system.return_fraction,
                                 left=system.faces[0], right=system.faces[1]), False


def kappa_1(a, transpose=False) -> float:
    """kappa_1 of a, or of a^T (= the inf-norm condition number of a):
    ||a|| exact from the entries, ||a^-1|| exact from the dense inverse."""
    a = a.tocsc()
    inv = splu(a).solve(np.eye(a.shape[0], dtype=complex))
    axis = 1 if transpose else 0               # inf-norm: rows; 1-norm: columns
    norm_a = float(np.asarray(abs(a).sum(axis=axis)).max())
    return norm_a*float(np.abs(inv).sum(axis=axis).max())


@functools.lru_cache(maxsize=None)
def _kappa(name, route, k):
    s, _, _, omega = _noise_case(name)
    return kappa_1(*_route_matrix(s, route, omega[k]))


@functools.lru_cache(maxsize=None)
def _exact_at(name, k):
    """K (D, M) at the 50-digit exact FV solution at the grid's omega[k]."""
    s, modes, dets, omega = _noise_case(name)
    if name == 'n1_stagnant_seed_1g':
        return np.array([[stagnant_uniform_exact(s, omega[k])]])
    K, be = exact_kernel(s, modes, dets, omega[k])
    assert be <= 1e-40
    return K


def _g17_idx(name):
    omega = _noise_case(name)[3]
    if name == 'n1_stagnant_seed_1g' or FULL:
        return list(range(omega.size))
    return list(EXACT_IDX[name])


@pytest.mark.parametrize('name', NOISE_CASES)
@pytest.mark.parametrize('route', ROUTES)
def test_g17_each_route_vs_exact_fv(name, route, record_property):
    """Gate G1.7 (owner decision 2026-10-13, post-results): the adjoint
    kernel and noise_sim.kernel each against the 50-digit exact solution of
    the same FV system, e <= C kappa(omega) eps per detector at every omega
    (C = 10, eps = 2^-52, kappa the 1-norm condition number of the matrix
    the route solves; see above). Default: the stagnant seed's whole grid
    (its closed form), every fifth omega of the flowing grids; every omega
    under MSRNOISE_ST_P1_FULL=1. The largest e/(kappa eps) is recorded
    (record_property). Measured on the full grids (owl, native; Haswell
    gives the same omega and detector, the ratios within 4.3e-5 relative on
    the stagnant seed's noise_sim route, 0.147853 against 0.147847, and
    within 2.2e-6 elsewhere): adjoint / noise_sim, the largest e/(kappa eps)
    and where: stagnant seed 0.2177 (0.708 rad/s) / 0.1479 (0.414 rad/s);
    1-G windows 0.0500 (12.6 rad/s) / 0.0526 (0.126 rad/s); 2-G groups
    0.0154 / 0.0210 (0.989 rad/s): the largest, 0.21773, is a factor of 45.9
    below C. kappa spans 2.8e4-4.2e7 and
    5.0e2-2.0e7 (stagnant, full and reduced block), 3.4e5-9.4e7 and
    3.4e5-6.7e7 (1-G windows), 2.0e6-3.7e7 and 1.6e6-2.5e7 (2-G groups), so
    C kappa eps reaches 2.1e-7 at the lowest frequencies: the gate resolves
    errors above that level there (G1.5 and the forward gate resolve smaller
    ones)."""
    s, modes, dets, omega = _noise_case(name)
    if name == 'n1_stagnant_seed_1g':
        assert [m.terms[0].shape.kind for m in modes] == ['uniform']
        assert [d.kind for d in dets] == ['uniform'] and dets[0].normalization == 'absolute'
    k_ns, _, k_ad = _routes(name)
    K = k_ad if route == 'adjoint' else k_ns
    idx = _g17_idx(name)
    ref = np.array([_exact_at(name, k) for k in idx])
    kap = np.array([_kappa(name, route, k) for k in idx])
    assert np.all(np.isfinite(kap)) and np.all(kap >= 1)
    e = _per_omega(K[idx], ref)                                 # (F, D)
    ratio = e/(kap[:, None]*EPS)
    q = np.unravel_index(np.argmax(ratio), ratio.shape)
    record_property('max_e_over_kappa_eps', float(ratio.max()))
    record_property('at_omega_rad_s', float(omega[idx][q[0]]))
    record_property('detector', dets[q[1]].name)
    record_property('kappa_range', (float(kap.min()), float(kap.max())))
    assert np.all(e <= G17_C*kap[:, None]*EPS), (name, route, ratio.max(), omega[idx][q[0]])


def test_g17_reported_old_rule_and_route_vs_route(record_property):
    """Reported, not gated (owner decisions 2026-10-12 and 2026-10-13): the
    adjoint kernel against noise_sim.kernel (route against route), and each
    route's e against the superseded rule (1e-11 for omega >= 0.01 rad/s,
    1e-8 below), on the gate's grid points. Measured (attempt 1, owl, both
    kernels): route against route 1.078e-11 at 0.01259 rad/s on the stagnant
    seed, <= 7.4e-15 on the flowing cases; the old rule passes on the
    stagnant seed (adjoint 6.446e-12, noise_sim 4.337e-12 at 0.01259 rad/s;
    8.04e-10 and 5.41e-10 at 1e-4 rad/s) and fails on the flowing ones (up
    to 6.814e-10 at 0.01 rad/s and 6.318e-11 at 0.989 rad/s, both routes; 38
    of 51 and 30 of 41 grid points fail it). Measured route against route on
    the whole grids, the larger of the two kernels: 1.344e-9 (stagnant, at
    1e-4 rad/s), 7.4e-15 and 6.2e-15 (flowing). Only finiteness is
    asserted."""
    for name in NOISE_CASES:
        k_ns, _, k_ad = _routes(name)
        rr = _per_omega(k_ad, k_ns)
        record_property(f'{name}:route_vs_route_max', float(rr.max()))
        omega = _noise_case(name)[3]
        idx = _g17_idx(name)
        ref = np.array([_exact_at(name, k) for k in idx])
        old = np.where(omega[idx] >= 0.01, 1e-11, 1e-8)[:, None]
        for route, K in (('adjoint', k_ad), ('noise_sim', k_ns)):
            e = _per_omega(K[idx], ref)
            hi = omega[idx] >= 0.01
            record_property(f'{name}:{route}:max_e_omega_ge_0.01',
                            float(e[hi].max()) if hi.any() else None)
            record_property(f'{name}:{route}:max_e_omega_lt_0.01',
                            float(e[~hi].max()) if (~hi).any() else None)
            record_property(f'{name}:{route}:old_rule_points_failing',
                            int(np.sum(np.any(e > old, axis=1))))
            assert np.all(np.isfinite(e))
        assert np.all(np.isfinite(rr))


def test_g17_stagnant_exact_fv_solver_equals_closed_form():
    """The 50-digit solver of the stagnant block (operators.noise_block's
    system, 64 cells) reproduces the closed form of the uniform mode, a
    check of the exact reference itself."""
    s, modes, dets, omega = _noise_case('n1_stagnant_seed_1g')
    for w in (omega[0], omega[18], omega[-1]):
        K, be = exact_kernel(s, modes, dets, w)
        assert be <= 1e-40
        c = stagnant_uniform_exact(s, w)
        assert abs(K[0, 0]-c) <= 1e-15*abs(c)


@pytest.mark.parametrize('c', (('msr_2g_flowing', 'zero_flux', 8.0),
                               ('msr_1g_flowing', ('zero_flux', 'reflecting'), None),
                               'n1_stagnant_seed_1g', 'flowing_slab_2g_groups'),
                         ids=lambda c: c if isinstance(c, str) else _id(c))
def test_exact_fv_assembly_is_the_systems_block(c):
    """The decimal assembly is the system's FV block (flowing.coupled_block,
    or operators.noise_block for the stagnant seed): the same nonzero
    pattern and every nonzero entry within 2 ulp (relative 4.5e-16), so
    G1.7's reference solves the same system, its entries exact."""
    s = _noise_case(c)[0] if isinstance(c, str) else _system(*c, 16)
    spec = fv_spec(s)
    n, G, C = s.n, s.G, s.C
    for w in (1e-3, 2.7, 900.0):
        with localcontext() as ctx:
            ctx.prec = PREC
            Ad, Al, Au, corner = _blocks(spec, w)
        A = nf.system_block(s, w).tocsr()
        A.eliminate_zeros()
        E = {}
        for i in range(n):
            for r in range(G+C):
                for q in range(G+C):
                    E[(r*n+i, q*n+i)] = Ad[i][r][q]
                if i > 0:
                    E[(r*n+i, r*n+i-1)] = Al[i][r]
                if i < n-1:
                    E[(r*n+i, r*n+i+1)] = Au[i][r]
        for cc in range(C):
            E[((G+cc)*n, (G+cc)*n+n-1)] = corner[cc]
        E = {k: _cfloat(v) for k, v in E.items() if v[0] != 0 or v[1] != 0}
        rows, cols = A.nonzero()
        assert set(zip(rows.tolist(), cols.tolist())) == set(E)
        for (r, q), v in E.items():
            assert abs(A[r, q]-v) <= 4.5e-16*abs(v), (r, q, A[r, q], v)


# ===========================================================================
# G1.8 static-fuel limit and symmetry
# ===========================================================================

def _b1_own(x, x0, w, *, H, D, sigma_a, nu_sigma_f, beta, lam, v):
    s = 1j*w
    B = np.sqrt((nu_sigma_f*(1-beta*s/(lam+s))-sigma_a-s/v)/D+0j)
    lo, hi = np.minimum(x, x0), np.maximum(x, x0)
    return np.sin(B*lo)*np.sin(B*(H-hi))/(D*B*np.sin(B*H))


def _g18(w, n=1024, all_cells=False):
    med, pre = _material('msr_1g_flowing')
    H, D, nsf = 100.0, float(med['D']), float(med['nu_sigma_f'])
    sa = nsf-D*(np.pi/H)**2
    med = dict(med, u=1e-8, sigma_a=sa)
    m = slab_1d(H, n)
    cells = _x0_cells(m)
    M = nf.green_map(m, med, pre, w, None, 1.0, left='zero_flux', right='zero_flux',
                     source_cells=None if all_cells else cells)
    kw = dict(H=H, D=D, sigma_a=sa, nu_sigma_f=nsf, beta=float(pre[0]['beta']),
              lam=float(pre[0]['lambda']), v=float(med['v']))
    e_lit = e_own = 0.0
    for j, k in enumerate(cells):
        col = M[0, :, 0, k if all_cells else j]
        x, x0 = m.cell_centers, float(m.cell_centers[k])
        lit = -literature.b1_green(x-50.0, x0-50.0, w, form='D', **kw)
        own = _b1_own(x, x0, w, **kw)
        e_lit = max(e_lit, _e(col, lit))
        e_own = max(e_own, _e(col, own))
        assert _e(lit, own) <= 1e-12
    sym = None
    if all_cells:
        A = M[0, :, 0, :]
        sym = float(np.abs(A-A.T).max()/np.abs(A).max())
    return e_lit, e_own, sym


@pytest.mark.parametrize('k', range(21) if FULL else (0, 8, 20))
def test_g18_static_fuel_limit(k):
    """Gate G1.8: 1-G msr_1g_flowing medium, u = 1e-8 cm/s, zero flux, open
    inlet, sigma_a = nu_sigma_f - D (pi/H)^2 supplied: green_map at n = 1024
    against -b1_green(form='D') (and this file's own closed form) e <= 2e-3
    at the F_x0 sources; M[i, k] symmetric to 1e-6 of max|M| (default: 0.1,
    10 and 1e4 rad/s; Omega_A under MSRNOISE_ST_P1_FULL=1). Measured (owl,
    both kernels): e at most 5.42e-5 (1e4 rad/s), symmetry 7.98e-11."""
    e_lit, e_own, sym = _g18(OMEGA_A[k], all_cells=True)
    assert e_lit <= 2e-3 and e_own <= 2e-3, (OMEGA_A[k], e_lit, e_own)
    assert sym <= 1e-6, (OMEGA_A[k], sym)


# ===========================================================================
# G1.9 refusals
# ===========================================================================

def test_g19_refusals():
    med, pre = _material('msr_1g_flowing')
    m = slab_1d(L, 64)
    refl = _system('msr_1g_flowing', 'reflecting', 8.0, 64)
    zf = _system('msr_1g_flowing', 'zero_flux', 8.0, 64)
    mode = ns.absorption_mode('a')
    # a face current on a reflecting face (kernel, importance, row)
    for face in ('left', 'right'):
        with pytest.raises(ValueError, match='zero_flux'):
            nf.kernel(refl, [mode], [nf.FaceCurrent('J', face)], [1.0])
        with pytest.raises(ValueError, match='zero_flux'):
            nf.importance(refl, [nf.FaceCurrent('J', face)], 1.0)
    mx = _system('msr_2g_flowing', ('zero_flux', 'reflecting'), 8.0, 64)
    with pytest.raises(ValueError, match='zero_flux'):
        nf.detector_row(mx, nf.FaceCurrent('J', 'right', groups=0))
    nf.detector_row(mx, nf.FaceCurrent('J', 'left', groups=0))
    # vacuum or robin faces in a system, a map, or a NoiseSystem
    for bad in ('vacuum', 'robin'):
        for left, right in ((bad, 'reflecting'), ('zero_flux', bad)):
            with pytest.raises(ValueError, match='vacuum and robin'):
                ns.flowing_system(m, med, pre, 8.0, 1.0, verified_band_rad_s=(0.1, 1e3),
                                  left=left, right=right)
            with pytest.raises(ValueError, match='vacuum and robin'):
                nf.green_map(m, med, pre, 1.0, 8.0, 1.0, left=left, right=right)
            with pytest.raises(ValueError, match='vacuum and robin'):
                ns.NoiseSystem('flowing', m, refl.medium, pre, refl.phi0, (0.1, 1e3), 8.0, 1.0,
                               faces=(left, right))
    # a stagnant system with zero-flux faces
    case = config.load_case(ROOT/'configs'/'cases'/'t1_infinite_medium_1g.yaml')
    st = ns.system_from_case(case)
    for faces in (('zero_flux', 'zero_flux'), ('zero_flux', 'reflecting'),
                  ('reflecting', 'zero_flux')):
        with pytest.raises(ValueError, match='stagnant'):
            ns.NoiseSystem('stagnant', st.mesh, st.medium, st.precursors, st.phi0,
                           st.verified_band_rad_s, faces=faces)
    # unknown face names
    for bad in ('reflective', 'zero-flux', 'periodic', ''):
        with pytest.raises(ValueError, match='unknown'):
            ns.flowing_system(m, med, pre, 8.0, 1.0, verified_band_rad_s=(0.1, 1e3), left=bad)
        with pytest.raises(ValueError, match='unknown'):
            nf.green_map(m, med, pre, 1.0, 8.0, 1.0, left='zero_flux', right=bad)
    with pytest.raises(ValueError):
        nf.FaceCurrent('J', 'top')
    with pytest.raises(ValueError):
        ns.NoiseSystem('flowing', m, refl.medium, pre, refl.phi0, (0.1, 1e3), 8.0, 1.0,
                       faces=('zero_flux',))
    # a detector outside the mesh
    for det in (ns.Detector('p', 'point', x_cm=100.5),
                ns.Detector('w', 'window', x_lo_cm=90.0, x_hi_cm=101.0)):
        with pytest.raises(ValueError):
            nf.detector_row(refl, det)
        with pytest.raises(ValueError):
            nf.kernel(refl, [mode], [det], [1.0])
    # a source cell outside the mesh
    for bad in ([-1], [64], [0, 64], [3.0], [True], []):
        with pytest.raises(ValueError, match='source.cell'):
            nf.green_map(m, refl.medium, pre, 1.0, 8.0, 1.0, left='reflecting',
                         right='reflecting', source_cells=bad)
    # 'own' with y0 <= 0: a negative weight (y0 < 0) and a zero steady flux (y0 = 0)
    neg = nf.FaceCurrent('Jneg', 'left', groups=(-1.0,), normalization='own')
    with pytest.raises(ValueError, match='not positive'):
        nf.kernel(zf, [mode], [neg], [1.0])
    with pytest.raises(ValueError, match='not positive'):
        nf.importance(zf, [neg], 1.0)
    phi0 = refl.phi0.copy()
    phi0[0, :8] = 0.0
    hole = ns.NoiseSystem('flowing', m, refl.medium, pre, phi0, (0.1, 1e3), 8.0, 1.0)
    dz = ns.Detector('z', 'window', x_lo_cm=0.0, x_hi_cm=12.5, normalization='own')
    assert nf.detector_row(hole, dz)@hole.phi0.ravel() == 0.0
    with pytest.raises(ValueError, match='not positive'):
        nf.kernel(hole, [mode], [dz], [1.0])
    for method in ('adjoint', 'forward'):
        nf.kernel(hole, [mode], [ns.Detector('z', 'window', x_lo_cm=0.0, x_hi_cm=12.5)],
                  [1.0], method=method)
    with pytest.raises(ValueError, match='method'):
        nf.kernel(refl, [mode], [ns.Detector('u')], [1.0], method='hermitian')
