"""Independent references of the lambda-mode refinement (test helper, not
a test module): the steady (omega = 0) pencil A(f) = A0 + f B of the
per-cell FV lambda-mode with a loop, assembled
here as sparse triplets from the documented equations (no msrnoise
assembly: neither ``flowing.coupled_block_arrays`` nor
``surrogate._fission_block``); an extended-precision bordered iteration on
it; a 30-digit mpmath check of that iteration; and the two criticality
measures of ``noise_sim.cell_system`` written from the specification (lambda-mode refinement design
item 3 and 4).

The equations (state order phi_0..phi_G-1, C_0..C_C-1, each n cells;
scatter S[g, h, i] the rate h -> g in cell i, out_g,i = sum_{h != g}
S[h, g, i]; beta_h = sum_k beta_kh; chi_p[g, i] per cell; f = 1/k):

  neutron row (g, i):
      (sigma_a + out) phi_g,i + Lk_g(phi_g)_i - sum_{h != g} S[g, h, i] phi_h,i
      - sum_k chi_d[k, g] lambda_k C_k,i
      - f chi_p[g, i] sum_h (1 - beta_h) ns_h,i phi_h,i
  precursor row (k, i):
      (lambda_k + u/dx_i) C_k,i - (u/dx_i) C_k,i-1 - f sum_h beta_kh ns_h,i phi_h,i,
      C_k,-1 = r exp(-lambda_k tau) C_k,n-1 (a loop), 0 (open inlet)

Lk: interior face (i, i+1) conductance 2 D_i D_i+1/(D_i + D_i+1) over the
centre distance, or, where both the widths and D differ (exact float !=;
the series face rule), 2 D_i D_i+1/(dx_i D_i+1 + dx_i+1 D_i),
divided by the cell width; a zero_flux face 2 D_b/dx_b
over dx_b; a reflecting face none.

The reference eigenpair: a power iteration on -A0^-1 B for a start,
then ``ITERS`` bordered Newton steps on (x, f) with the production row c
(ns dx on the flux rows, 0 on the precursor rows) fixed, x and f carried in
``np.longdouble``, the residual A0 x + f B x summed in ``np.longdouble``
and the correction from a double ``splu`` of the bordered matrix
[[A0 + f B, B x], [c^T, 0]]. Valid when the last two relative corrections
are <= ``VALID_CORRECTION`` (1e-14).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

ITERS = 8
VALID_CORRECTION = 1e-14
POWER_ITERS = 80
LONGDOUBLE_EPS_MAX = 1.1e-19


def longdouble_ok() -> bool:
    """x86 80-bit extended precision (eps 2^-63 = 1.08e-19) or better."""
    return float(np.finfo(np.longdouble).eps) <= LONGDOUBLE_EPS_MAX


def centres(widths) -> np.ndarray:
    w = np.asarray(widths, dtype=float)
    return np.cumsum(w) - 0.5*w


def _family_arrays(precursors, G: int):
    C = len(precursors)
    beta = np.array([np.broadcast_to(np.asarray(p['beta'], float), (G,))
                     for p in precursors], dtype=float).reshape(C, G)
    chi_d = np.array([np.broadcast_to(np.asarray(p.get('chi', [1.0]+[0.0]*(G-1)), float), (G,))
                      for p in precursors], dtype=float).reshape(C, G)
    lam = np.array([float(p['lambda']) for p in precursors])
    return beta, chi_d, lam


def pencil(widths, D, sigma_a, nu_sigma_f, chi_p, scatter, precursors, *, u: float,
           left: str, right: str, loop_time_s, return_fraction: float = 1.0, centers=None):
    """(A0, B) of the steady pencil as scipy csr matrices (float64), arrays
    (G, n), scatter (G, G, n) [to, from, cell], chi_p (G, n); centers (n,)
    the cell centres of the mesh (input geometry; default the running sum of
    the widths)."""
    w = np.asarray(widths, dtype=float)
    n = w.size
    D, sa, ns, chi_p = (np.asarray(a, dtype=float) for a in (D, sigma_a, nu_sigma_f, chi_p))
    G = D.shape[0]
    S = np.asarray(scatter, dtype=float)
    beta, chi_d, lam = _family_arrays(precursors, G)
    C = beta.shape[0]
    beta_h = beta.sum(axis=0)
    x = centres(w) if centers is None else np.asarray(centers, dtype=float)
    N = n*(G+C)
    idx = np.arange(n)
    A_r, A_c, A_v, B_r, B_c, B_v = [], [], [], [], [], []

    def put(r, c, v, which):
        r = np.asarray(r)
        v = np.broadcast_to(np.asarray(v, dtype=float), r.shape)
        if which == 'A':
            A_r.append(r), A_c.append(np.asarray(c)), A_v.append(np.array(v))
        else:
            B_r.append(r), B_c.append(np.asarray(c)), B_v.append(np.array(v))

    def face(kind, Db, dxb):
        if kind == 'reflecting':
            return 0.0
        if kind == 'zero_flux':
            return 2.0*Db/dxb/dxb
        raise ValueError(kind)

    for g in range(G):
        o = g*n
        Dg = D[g]
        cond = 2.0*Dg[:-1]*Dg[1:]/(Dg[:-1]+Dg[1:])/np.diff(x)
        # series face rule: where both the widths and D differ
        # (exact float !=) the two half-cell resistances in series
        fire = (w[:-1] != w[1:]) & (Dg[:-1] != Dg[1:])
        cond[fire] = (2.0*Dg[:-1]*Dg[1:]/(w[:-1]*Dg[1:]+w[1:]*Dg[:-1]))[fire]
        out = np.zeros(n)
        for h in range(G):
            if h != g:
                out = out + S[h, g, :]
        # the leakage diagonal first, then the removal (one rounding order of
        # the documented sum; the entries are the same equations either way)
        lk = np.zeros(n)
        lk[:-1] += cond/w[:-1]
        lk[1:] += cond/w[1:]
        lk[0] += face(left, Dg[0], w[0])
        lk[-1] += face(right, Dg[-1], w[-1])
        diag = (sa[g] + out) + lk
        put(o+idx, o+idx, diag, 'A')
        put(o+idx[:-1], o+idx[1:], -cond/w[:-1], 'A')
        put(o+idx[1:], o+idx[:-1], -cond/w[1:], 'A')
        for h in range(G):
            if h != g:
                put(o+idx, h*n+idx, -S[g, h], 'A')
            put(o+idx, h*n+idx, -chi_p[g]*(1.0-beta_h[h])*ns[h], 'B')
        for k in range(C):
            put(o+idx, (G+k)*n+idx, -chi_d[k, g]*lam[k], 'A')
    rate = float(u)/w
    for k in range(C):
        o = (G+k)*n
        put(o+idx, o+idx, lam[k]+rate, 'A')
        put(o+idx[1:], o+idx[:-1], -rate[1:], 'A')
        if loop_time_s is not None:
            H = float(return_fraction)*np.exp(-lam[k]*float(loop_time_s))
            put(np.array([o]), np.array([o+n-1]), -rate[0]*H, 'A')
        for h in range(G):
            put(o+idx, h*n+idx, -beta[k, h]*ns[h], 'B')

    def mk(r, c, v):
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                             shape=(N, N))
    return mk(A_r, A_c, A_v), mk(B_r, B_c, B_v)


def production_row(widths, nu_sigma_f, N: int) -> np.ndarray:
    """c: ns dx on the flux rows, 0 on the precursor rows."""
    ns = np.asarray(nu_sigma_f, dtype=float)
    c = np.zeros(N)
    c[:ns.size] = (ns*np.asarray(widths, dtype=float)[None, :]).ravel()
    return c


def matvec_ld(M: sp.csr_matrix, x) -> np.ndarray:
    """M x with the products and the row sums in np.longdouble."""
    M = sp.csr_matrix(M)
    prod = M.data.astype(np.longdouble)*np.asarray(x, dtype=np.longdouble)[M.indices]
    starts = M.indptr[:-1]
    out = np.zeros(M.shape[0], dtype=np.longdouble)
    nz = np.diff(M.indptr) > 0
    out[nz] = np.add.reduceat(prod, starts[nz])
    return out


def reference_eigenpair(A0, B, c: np.ndarray, nG: int, *, iters: int = ITERS) -> dict:
    """The extended-precision eigenpair of A0 x + f B x = 0 (module
    docstring). Returns k, x (float64, unit critical production
    sum (c/k) phi = 1), the relative corrections, valid, and the
    phi > 0 check."""
    A0 = sp.csr_matrix(A0)
    B = sp.csr_matrix(B)
    N = A0.shape[0]
    lu0 = splu(sp.csc_matrix(A0))
    x = np.ones(N)
    k = 1.0
    for _ in range(POWER_ITERS):
        y = -lu0.solve(B@x)
        k = float(c@y)/float(c@x)
        x = y/float(c@y)
    x_ld = np.asarray(x, dtype=np.longdouble)
    x_ld = x_ld/np.sum(np.asarray(c, dtype=np.longdouble)*x_ld)
    f_ld = np.longdouble(1.0)/np.longdouble(k)
    c_ld = np.asarray(c, dtype=np.longdouble)
    cx, cf = [], []
    for _ in range(iters):
        r = matvec_ld(A0, x_ld) + f_ld*matvec_ld(B, x_ld)
        xd, fd = x_ld.astype(float), float(f_ld)
        Bx = B@xd
        J = sp.bmat([[A0+fd*B, sp.csr_matrix(Bx[:, None])],
                     [sp.csr_matrix(np.asarray(c, dtype=float)[None, :]), None]], format='csc')
        rhs = np.concatenate([-r.astype(float), [float(np.longdouble(1.0)-np.sum(c_ld*x_ld))]])
        z = splu(J).solve(rhs)
        x_ld = x_ld + z[:N].astype(np.longdouble)
        f_ld = f_ld + np.longdouble(z[N])
        cx.append(float(np.abs(z[:N]).max()/np.abs(x_ld.astype(float)).max()))
        cf.append(float(abs(z[N])/abs(float(f_ld))))
    k_ld = np.longdouble(1.0)/f_ld
    x_ld = x_ld/(np.sum(c_ld*x_ld)/k_ld)          # unit critical production
    valid = all(max(a, b) <= VALID_CORRECTION for a, b in zip(cx[-2:], cf[-2:]))
    xf = x_ld.astype(float)
    return dict(k=float(k_ld), x=xf, x_ld=x_ld, f_ld=f_ld, corrections_x=cx,
                corrections_f=cf, valid=valid, positive=bool(np.all(xf[:nG] > 0)))


def block_errors(x, x_ref, n: int, G: int, C: int) -> dict:
    """max |x - x_ref| over the block's max |x_ref|, per flux group and per
    precursor family."""
    x = np.asarray(x, dtype=float).reshape(G+C, n)
    xr = np.asarray(x_ref, dtype=float).reshape(G+C, n)
    out = {}
    for b in range(G+C):
        den = float(np.abs(xr[b]).max())
        out[('phi', b) if b < G else ('C', b-G)] = float(np.abs(x[b]-xr[b]).max())/den
    return out


# ----------------------------------------------------- mpmath (check of the reference)
def mp_eigenpair(A0, B, c, k0: float, x0, *, dps: int = 30, steps: int = 3) -> dict:
    """Dense bordered (simplified) Newton at dps digits from (x0, 1/k0): the
    bordered matrix is factored once at the start (mpmath caches the LU of
    the matrix object), the residual A0 x + f B x is evaluated at dps
    digits every step. Returns k, x (mp values as float lists) and the
    final relative residual."""
    import mpmath as mp
    with mp.workdps(dps):
        A0d = np.asarray(sp.csr_matrix(A0).toarray(), dtype=float)
        Bd = np.asarray(sp.csr_matrix(B).toarray(), dtype=float)
        N = A0d.shape[0]
        Am = mp.matrix(A0d.tolist())
        Bm = mp.matrix(Bd.tolist())
        cm = [mp.mpf(float(v)) for v in c]
        x = mp.matrix([mp.mpf(float(v)) for v in x0])
        s = mp.fsum(cm[i]*x[i] for i in range(N))
        x = x/s
        f = mp.mpf(1)/mp.mpf(float(k0))
        Bx = Bm*x
        J = mp.matrix(N+1, N+1)
        for i in range(N):
            for j in range(N):
                J[i, j] = Am[i, j]+f*Bm[i, j]
            J[i, N] = Bx[i]
            J[N, i] = cm[i]
        res = None
        for _ in range(steps):
            r = Am*x+f*(Bm*x)
            rhs = mp.matrix([-r[i] for i in range(N)]+[1-mp.fsum(cm[i]*x[i] for i in range(N))])
            z = mp.lu_solve(J, rhs)
            for i in range(N):
                x[i] += z[i]
            f += z[N]
        r = Am*x+f*(Bm*x)
        scale = max(abs(v) for v in (Am*x))
        res = float(max(abs(v) for v in r)/scale)
        k = 1/f
        prod = mp.fsum(cm[i]*x[i] for i in range(N))/k
        x = x/prod
        return dict(k=k, x=[x[i] for i in range(N)], k_float=float(k),
                    x_float=np.array([float(x[i]) for i in range(N)]), residual=res)


# ------------------------------------------------ the criticality measures
def measures(A_crit, B, k: float, x0) -> tuple[float, float]:
    """(ratio, cw) by the formula of noise_sim.cell_system (lambda-mode refinement design
    items 3, 4): ratio = ||A_crit x0|| / ||-B x0/k|| (max norms);
    cw = max_i |A_crit x0|_i / (|A_crit| |x0|)_i, 0/0 as 0, x/0 as inf.
    Plain numpy in the order of that formula (so a bitwise comparison is
    meaningful on the same matrices)."""
    x0 = np.asarray(x0, dtype=float)
    r = A_crit@x0
    fis = -(B@x0)/k
    den = float(np.abs(fis).max())
    ratio = float(np.abs(r).max())/den if den > 0 else float('inf')
    num = np.abs(r)
    cden = abs(A_crit)@np.abs(x0)
    q = np.empty_like(num)
    for i in range(num.size):
        if cden[i] > 0:
            q[i] = num[i]/cden[i]
        else:
            q[i] = np.inf if num[i] > 0 else 0.0
    return ratio, float(q.max())


def cw_exact(A_rows, x) -> Fraction | float:
    """The componentwise backward error of x for a small dense matrix, in
    exact rational arithmetic (fractions.Fraction of the float64 entries):
    max_i |sum_j A_ij x_j| / sum_j |A_ij| |x_j|, 0/0 as 0, x/0 as inf."""
    best = Fraction(0)
    for row in A_rows:
        num = abs(sum(Fraction(float(a))*Fraction(float(v)) for a, v in zip(row, x)))
        den = sum(abs(Fraction(float(a)))*abs(Fraction(float(v))) for a, v in zip(row, x))
        if den == 0:
            if num != 0:
                return float('inf')
            continue
        best = max(best, num/den)
    return best


# ------------------------------------------------------- synthetic fixtures
# TS-1-F (a flowing test state) and its variants TS-1-Fc and
# TS-1-Fb (tests/test_noise_sim_cells.py, per-cell systems): reflector 0-20 | core 20-60
# | reflector 60-80 cm, u = 170.027/9.4 cm/s, loop 10 s.
CORE = dict(D=[1.4, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 6.0e-2],
            nu_sigma_f=[3.0e-3, 9.0e-2], scatter=[[0.0, 0.0], [2.0e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
CORE_B = dict(CORE, chi_prompt=[0.96, 0.04])
REFL = dict(D=[1.3, 0.16], v=[1.8e7, 3.0e5], sigma_a=[5.0e-4, 2.0e-2],
            nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 1.0e-4], [3.2e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
ONE_FAMILY = (dict(beta=[6.5e-3, 6.5e-3], chi=[0.9, 0.1], **{'lambda': 0.08}),)
MSRE_FAMILIES = (dict(beta=[2.5e-4, 2.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
       dict(beta=[2.0e-3, 2.0e-3], chi=[1.0, 0.0], **{'lambda': 0.3}),
       dict(beta=[3.0e-3, 3.0e-3], chi=[1.0, 0.0], **{'lambda': 3.0}))
PBF = (dict(beta=[2.5e-4, 3.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
       dict(beta=[2.0e-3, 1.2e-3], chi=[0.9, 0.1], **{'lambda': 0.3}),
       dict(beta=[3.0e-3, 4.4e-3], chi=[1.0, 0.0], **{'lambda': 3.0}))
U_TS = 170.027/9.4
TAU_TS = 10.0
L_TS = 80.0
TS = {
    'TS-1-F': (((0.0, 20.0, REFL), (20.0, 60.0, CORE), (60.0, 80.0, REFL)), MSRE_FAMILIES, 1.0,
               ('zero_flux', 'zero_flux')),
    'TS-1-Fc': (((0.0, 20.0, REFL), (20.0, 40.0, CORE), (40.0, 60.0, CORE_B),
                 (60.0, 80.0, REFL)), ONE_FAMILY, 0.5, ('zero_flux', 'reflecting')),
    'TS-1-Fb': (((0.0, 20.0, REFL), (20.0, 40.0, CORE_B), (40.0, 60.0, CORE),
                 (60.0, 80.0, REFL)), PBF, 1.0, ('zero_flux', 'zero_flux')),
}


def ts_case(key: str, n: int = 40) -> dict:
    """lambda_mode inputs of a TS fixture on n uniform cells, with its loop."""
    layers, fam, r, faces = TS[key]
    w = np.full(n, L_TS/n)
    x = centres(w)
    out = dict(widths=w, centers=x)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        a = np.empty((2, n))
        for lo, hi, mat in layers:
            sel = (x > lo) & (x < hi)
            a[:, sel] = np.asarray(mat[k], dtype=float)[:, None]
        out[k] = a
    S = np.empty((2, 2, n))
    for lo, hi, mat in layers:
        sel = (x > lo) & (x < hi)
        S[:, :, sel] = np.asarray(mat['scatter'], dtype=float)[:, :, None]
    out['precursors'] = [dict(p) for p in fam]
    out['kwargs'] = dict(u=U_TS, scatter=S, chi_prompt=out['chi_prompt'], groups=2,
                         left=faces[0], right=faces[1], loop_time_s=TAU_TS,
                         return_fraction=r)
    return out


def uniform_case(G: int, left: str, right: str, loop: bool, n: int = 40) -> dict:
    """A uniform slab of 100 cm (D != 1), 1-G or 2-G (CORE's data)."""
    w = np.full(n, 100.0/n)
    if G == 1:
        med = dict(D=[1.3], v=[2.2e5], sigma_a=[1.2e-2], nu_sigma_f=[1.35e-2])
        fam = [dict(beta=[6.5e-3], chi=[1.0], **{'lambda': 0.08})]
        kw = dict(scatter=None, chi_prompt=None, groups=1)
    else:
        med = {k: CORE[k] for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
        fam = [dict(beta=[2.5e-3, 2.5e-3], chi=[0.9, 0.1], **{'lambda': 0.08}),
               dict(beta=[3.5e-3, 3.0e-3], chi=[1.0, 0.0], **{'lambda': 1.2})]
        S = np.repeat(np.asarray(CORE['scatter'], float)[:, :, None], n, axis=2)
        chi = np.repeat(np.asarray(CORE_B['chi_prompt'], float)[:, None], n, axis=1)
        kw = dict(scatter=S, chi_prompt=chi, groups=2)
    out = dict(widths=w, centers=centres(w), precursors=fam)
    for k, v in med.items():
        out[k] = np.repeat(np.asarray(v, float)[:, None], n, axis=1)
    kw.update(u=20.0, left=left, right=right, loop_time_s=5.0 if loop else None,
              return_fraction=1.0 if loop else 1.0)
    out['kwargs'] = kw
    return out


def fixture_cases() -> dict:
    """The synthetic states of the fixtures (name -> lambda_mode inputs)."""
    cases = {'TS-1-F-n40': ts_case('TS-1-F', 40), 'TS-1-Fc-n40': ts_case('TS-1-Fc', 40)}
    for G in (1, 2):
        for faces in (('reflecting', 'reflecting'), ('zero_flux', 'zero_flux'),
                      ('zero_flux', 'reflecting')):
            for loop in (True, False):
                name = f'uniform-{G}g-{faces[0]}-{faces[1]}-{"loop" if loop else "open"}'
                cases[name] = uniform_case(G, faces[0], faces[1], loop)
    return cases
