"""Independent references for TASK-20261015-01 P4a (test helper, not a test
module): the FV steady/harmonic block with a per-cell scatter, assembled
densely from the documented discretization, its fission part, the dense
lambda-mode, a power iteration on the eliminated-precursor pencil and an
mpmath transfer-matrix criticality of a precursor-free multi-region slab.
No msrnoise assembly or solver code is called here (``msrnoise.mesh`` is
not imported either: the meshes are plain width arrays).

The FV equations (exp(+i omega t), s = i omega; cell i of width dx_i,
centre x_i; scatter S[g, h, i] the rate h -> g in cell i, out_g,i =
sum_{h != g} S[h, g, i]; beta_h = sum_k beta_kh; per-cell chi_p[g, i]):

  neutron row (g, i):
      (s/v + sigma_a + out) phi_g,i + Lk_g(phi_g)_i
      - sum_{h != g} S[g, h, i] phi_h,i
      - f chi_p[g, i] sum_h (1 - beta_h) ns_h,i phi_h,i
      - sum_k chi_d[k, g] lambda_k C_k,i
  precursor row (k, i):
      (lambda_k + s + u/dx_i) C_k,i - (u/dx_i) C_k,i-1
      - f sum_h beta_kh ns_h,i phi_h,i,          C_k,-1 = H_k C_k,n-1

with Lk the conservative leakage: interior face (i, i+1) conductance
Dh/c, Dh = 2 D_i D_i+1/(D_i + D_i+1), c = x_i+1 - x_i, divided by the
cell width; where both the widths and D differ (exact float !=; card
TASK-20261201-01 R4b2-1) the two half-cell resistances in series instead,
K = 2 D_i D_i+1/(dx_i D_i+1 + dx_i+1 D_i) (``face_conductance``); faces: reflecting none, zero_flux 2 D_b/dx_b over dx_b,
vacuum g = 1/0.7105 (every D) over dx_b, robin its gamma over dx_b.
H_k = r exp(-(lambda_k + s) tau) for a loop, 0 for the open inlet.
f = 1 gives the coupled block; A(f) = A0 + f B.
"""
from __future__ import annotations

import numpy as np

VACUUM_G = 1.0/0.7105


def centres(widths) -> np.ndarray:
    w = np.asarray(widths, dtype=float)
    return np.cumsum(w) - 0.5*w


def face_conductance(widths, D, x=None) -> np.ndarray:
    """(n-1,) interior-face conductance of one group (per unit area): the
    harmonic mean over the centre distance, Dh/(x_i+1 - x_i), or, where both
    the widths and D differ (exact float !=; card TASK-20261201-01 R4b2-1),
    K = 2 D_i D_i+1/(dx_i D_i+1 + dx_i+1 D_i). Row i takes it over dx_i, row
    i + 1 over dx_i+1."""
    w = np.asarray(widths, dtype=float)
    D = np.asarray(D, dtype=float)
    x = centres(w) if x is None else np.asarray(x, dtype=float)
    out = 2.0*D[:-1]*D[1:]/(D[:-1]+D[1:])/np.diff(x)
    fire = (w[:-1] != w[1:]) & (D[:-1] != D[1:])
    K = 2.0*D[:-1]*D[1:]/(w[:-1]*D[1:]+w[1:]*D[:-1])
    out[fire] = K[fire]
    return out


def _face_term(face: str, D_b: float, dx_b: float, gamma) -> float:
    if face == 'reflecting':
        return 0.0
    if face == 'zero_flux':
        return 2.0*D_b/dx_b/dx_b
    if face == 'vacuum':
        return VACUUM_G/dx_b
    if face == 'robin':
        return float(gamma)/dx_b
    raise ValueError(face)


def leakage_dense(widths, D, left: str, right: str, gamma_left=None,
                  gamma_right=None) -> np.ndarray:
    """Dense loss operator Lk (positive diagonal) of one group, per-cell D."""
    w = np.asarray(widths, dtype=float)
    D = np.asarray(D, dtype=float)
    n = w.size
    cf = face_conductance(w, D)
    Lk = np.zeros((n, n))
    for i in range(n-1):
        cond = cf[i]
        Lk[i, i] += cond/w[i]
        Lk[i, i+1] -= cond/w[i]
        Lk[i+1, i+1] += cond/w[i+1]
        Lk[i+1, i] -= cond/w[i+1]
    Lk[0, 0] += _face_term(left, D[0], w[0], gamma_left)
    Lk[-1, -1] += _face_term(right, D[-1], w[-1], gamma_right)
    return Lk


def _gamma(g, G: int, k: int):
    if g is None:
        return None
    g = np.atleast_1d(np.asarray(g, dtype=float))
    return float(g[0] if g.size == 1 else g[k])


def blocks(widths, D, v, sigma_a, nu_sigma_f, chi_p, scatter, precursors, *,
           u: float, omega: float = 0.0, left: str = 'reflecting',
           right: str = 'reflecting', gamma_left=None, gamma_right=None,
           loop_time_s=None, return_fraction: float = 1.0):
    """(A0, B) dense complex, state order (phi_0..phi_G-1, C_0..C_C-1) per
    cell: A0 without fission, B the part linear in nu_sigma_f. Arrays
    (G, n); scatter (G, G, n) [to, from, cell]; chi_p (G, n)."""
    w = np.asarray(widths, dtype=float)
    n = w.size
    D, v, sa, ns, chi_p = (np.asarray(a, dtype=float) for a in (D, v, sigma_a,
                                                                 nu_sigma_f, chi_p))
    S = np.asarray(scatter, dtype=float)
    G = D.shape[0]
    C = len(precursors)
    beta = np.array([np.broadcast_to(np.asarray(p['beta'], float), (G,))
                     for p in precursors]).reshape(C, G)
    chi_d = np.array([np.broadcast_to(np.asarray(p.get('chi', 1.0), float), (G,))
                      for p in precursors]).reshape(C, G)
    lam = np.array([float(p['lambda']) for p in precursors])
    beta_h = beta.sum(axis=0)
    s = 1j*omega
    N = n*(G+C)
    A0 = np.zeros((N, N), dtype=complex)
    B = np.zeros((N, N), dtype=complex)
    idx = np.arange(n)

    def blk(M, a, b):
        return M[a*n:(a+1)*n, b*n:(b+1)*n]

    for g in range(G):
        out = np.array([sum(S[h, g, i] for h in range(G) if h != g) for i in range(n)])
        Agg = blk(A0, g, g)
        Agg += leakage_dense(w, D[g], left, right, _gamma(gamma_left, G, g),
                             _gamma(gamma_right, G, g))
        Agg[idx, idx] += s/v[g] + sa[g] + out
        for h in range(G):
            if h != g:
                blk(A0, g, h)[idx, idx] -= S[g, h]
            blk(B, g, h)[idx, idx] -= chi_p[g]*(1.0-beta_h[h])*ns[h]
        for k in range(C):
            blk(A0, g, G+k)[idx, idx] -= chi_d[k, g]*lam[k]
    for k in range(C):
        Akk = blk(A0, G+k, G+k)
        rate = u/w
        Akk[idx, idx] += lam[k] + s + rate
        Akk[idx[1:], idx[:-1]] -= rate[1:]
        if loop_time_s is not None:
            H = return_fraction*np.exp(-(lam[k]+s)*loop_time_s)
            Akk[0, n-1] -= rate[0]*H
        for h in range(G):
            blk(B, G+k, h)[idx, idx] -= beta[k, h]*ns[h]
    return A0, B


def dense_lambda_mode(A0, B, nG: int):
    """Every eigenvalue of -A0^-1 B (largest modulus first), the dominant
    right eigenvector x (flux entry of largest modulus = +1) and the left
    one y (A0^T y = -(1/k) B^T y ... scaled the same way)."""
    M = -np.linalg.solve(A0, B)
    w, V = np.linalg.eig(M)
    o = np.argsort(-np.abs(w), kind='stable')
    w, V = w[o], V[:, o]
    x = V[:, 0]
    x = (x/x[np.argmax(np.abs(x[:nG]))]).real
    MT = -np.linalg.solve(A0.T, B.T)
    wa, Va = np.linalg.eig(MT)
    oa = np.argsort(-np.abs(wa), kind='stable')
    y = Va[:, oa[0]]
    y = (y/y[np.argmax(np.abs(y[:nG]))]).real
    return w, x, wa[oa[0]], y


def power_k(A0, B, nG: int, iters: int = 400, tol: float = 1e-15):
    """Dominant eigenvalue of -A0^-1 B by power iteration on the sparse
    matrices A0 and B (scipy splu of A0: a factorization, not msrnoise
    code); returns (k, x) with x at unit flux maximum."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    lu = splu(sp.csc_matrix(A0))
    Bs = sp.csr_matrix(B)
    x = np.ones(A0.shape[0])
    k = 0.0
    for _ in range(iters):
        y = -lu.solve(Bs@x)
        k_new = float(np.abs(y[:nG]).max()/np.abs(x[:nG]).max())
        x = y/np.abs(y[:nG]).max()
        if abs(k_new-k) <= tol*k_new:
            k = k_new
            break
        k = k_new
    return k, x


def sparse_blocks(widths, D, v, sigma_a, nu_sigma_f, chi_p, scatter, precursors, *,
                  u: float, left: str, right: str):
    """The steady (omega = 0) A0 and B of ``blocks`` as real scipy sparse
    matrices, for large n (same equations; COO triplets)."""
    import scipy.sparse as sp
    w = np.asarray(widths, dtype=float)
    n = w.size
    D, v, sa, ns, chi_p = (np.asarray(a, dtype=float) for a in (D, v, sigma_a,
                                                                 nu_sigma_f, chi_p))
    S = np.asarray(scatter, dtype=float)
    G = D.shape[0]
    C = len(precursors)
    beta = np.array([np.asarray(p['beta'], float) for p in precursors]).reshape(C, G)
    chi_d = np.array([np.asarray(p['chi'], float) for p in precursors]).reshape(C, G)
    lam = np.array([float(p['lambda']) for p in precursors])
    beta_h = beta.sum(axis=0)
    x = centres(w)
    N = n*(G+C)
    ra, ca, va = [], [], []
    rb, cb, vb = [], [], []
    idx = np.arange(n)

    def put(r, c, val, which):
        (ra if which == 'A' else rb).append(r)
        (ca if which == 'A' else cb).append(c)
        (va if which == 'A' else vb).append(np.broadcast_to(val, np.shape(r)).astype(float))

    for g in range(G):
        o = g*n
        Dg = D[g]
        cond = face_conductance(w, Dg, x)
        diag = sa[g] + (S[:, g, :].sum(axis=0) - S[g, g, :])
        diag = diag.copy()
        diag[:-1] += cond/w[:-1]
        diag[1:] += cond/w[1:]
        diag[0] += _face_term(left, Dg[0], w[0], None)
        diag[-1] += _face_term(right, Dg[-1], w[-1], None)
        put(o+idx, o+idx, diag, 'A')
        put(o+idx[:-1], o+idx[1:], -cond/w[:-1], 'A')
        put(o+idx[1:], o+idx[:-1], -cond/w[1:], 'A')
        for h in range(G):
            if h != g:
                put(o+idx, h*n+idx, -S[g, h], 'A')
            put(o+idx, h*n+idx, -chi_p[g]*(1.0-beta_h[h])*ns[h], 'B')
        for k in range(C):
            put(o+idx, (G+k)*n+idx, -chi_d[k, g]*lam[k], 'A')
    for k in range(C):
        o = (G+k)*n
        rate = u/w
        put(o+idx, o+idx, lam[k]+rate, 'A')
        put(o+idx[1:], o+idx[:-1], -rate[1:], 'A')
        for h in range(G):
            put(o+idx, h*n+idx, -beta[k, h]*ns[h], 'B')
    A0 = sp.csc_matrix((np.concatenate(va), (np.concatenate(ra), np.concatenate(ca))),
                       shape=(N, N))
    B = sp.csc_matrix((np.concatenate(vb), (np.concatenate(rb), np.concatenate(cb))),
                      shape=(N, N))
    return A0, B


def critical_s_regions(regions, chi_tot, *, dps: int = 40, lo: float = 0.3,
                       hi: float = 3.0, cells: int = 400) -> float:
    """Precursor-free multi-region slab, zero-flux faces at both ends: the
    smallest common nu_sigma_f factor s > 0 at which the 2G x 2G boundary
    system of the exact transfer matrix is singular (the fundamental, the
    largest k = 1/s), in mpmath at ``dps`` digits. regions: list of
    (thickness, dict(D, sigma_a, nu_sigma_f, scatter[to][from])); chi_tot
    (G,) the spectrum of every fission neutron. State (phi_g, J_g),
    J = -D phi': phi_g' = -J_g/D_g, J_g' = -(R(s) phi)_g with
    R = diag(sigma_a + out) - S_offdiag - s chi_tot ns^T."""
    import mpmath as mp
    G = len(chi_tot)

    def det(s):
        T = mp.eye(2*G)
        for thick, m in regions:
            M = mp.zeros(2*G, 2*G)
            S = m['scatter']
            for g in range(G):
                out = sum(mp.mpf(S[h][g]) for h in range(G) if h != g)
                M[2*g, 2*g+1] = -1/mp.mpf(m['D'][g])
                for h in range(G):
                    r = -s*mp.mpf(chi_tot[g])*mp.mpf(m['nu_sigma_f'][h])
                    if h == g:
                        r += mp.mpf(m['sigma_a'][g]) + out
                    else:
                        r -= mp.mpf(S[g][h])
                    M[2*g+1, 2*h] = -r
            T = mp.expm(M*mp.mpf(thick))*T
        sub = mp.matrix(G, G)
        for a in range(G):
            for b in range(G):
                sub[a, b] = T[2*a, 2*b+1]
        return mp.det(sub)

    grid = np.linspace(lo, hi, cells+1)
    with mp.workdps(dps):                   # local precision: mpmath's global stays as is
        prev = det(mp.mpf(grid[0]))
        for a, b in zip(grid[:-1], grid[1:]):
            cur = det(mp.mpf(b))
            if prev == 0:
                return float(a)
            if mp.sign(prev) != mp.sign(cur):
                root = mp.findroot(det, (mp.mpf(a), mp.mpf(b)), solver='anderson')
                return float(root)
            prev = cur
    raise ValueError('no root in the scan window')


def _region_matrix(m, s: float, chi_tot) -> np.ndarray:
    """The 2G x 2G ODE matrix of ``critical_s_regions`` in double precision."""
    G = len(chi_tot)
    S = np.asarray(m['scatter'], dtype=float)
    M = np.zeros((2*G, 2*G))
    for g in range(G):
        out = sum(S[h, g] for h in range(G) if h != g)
        M[2*g, 2*g+1] = -1.0/m['D'][g]
        for h in range(G):
            r = -s*chi_tot[g]*m['nu_sigma_f'][h]
            r += (m['sigma_a'][g] + out) if h == g else -S[g, h]
            M[2*g+1, 2*h] = -r
    return M


def critical_s_regions_ms(regions, chi_tot, *, seg_cm: float = 2.5, lo: float = 0.3,
                          hi: float = 3.0, cells: int = 270) -> float:
    """``critical_s_regions`` in double precision by multiple shooting: each
    region cut into segments of at most seg_cm, the node states (2G each)
    tied by the segment transitions expm(M h) (scipy.linalg.expm) and the
    zero-flux rows phi_g = 0 at both faces; the root is where the sign of
    det of that square system changes (numpy slogdet), scanned upward
    from lo in ``cells`` cells and bisected to the last bit."""
    from scipy.linalg import expm
    G = len(chi_tot)
    n = 2*G
    pieces = []
    for thick, m in regions:
        k = max(1, int(np.ceil(thick/seg_cm)))
        pieces += [(thick/k, m)]*k

    def sign(s: float) -> float:
        T = [expm(_region_matrix(m, s, chi_tot)*h) for h, m in pieces]
        nn = len(T)+1
        A = np.zeros((n*nn, n*nn))
        r = 0
        for g in range(G):
            A[r, 2*g] = 1.0
            r += 1
        for j, Tj in enumerate(T):
            A[r:r+n, j*n:(j+1)*n] = Tj
            A[r:r+n, (j+1)*n:(j+2)*n] = -np.eye(n)
            r += n
        for g in range(G):
            A[r, (nn-1)*n+2*g] = 1.0
            r += 1
        sg_, _ = np.linalg.slogdet(A)
        return float(sg_)

    grid = np.linspace(lo, hi, cells+1)
    prev = sign(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        cur = sign(b)
        if cur == 0.0:
            return float(b)
        if cur != prev:
            fa = prev
            while True:
                mid = 0.5*(a+b)
                if mid <= a or mid >= b:
                    return float(0.5*(a+b))
                fm = sign(mid)
                if fm == 0.0:
                    return float(mid)
                if fm == fa:
                    a = mid
                else:
                    b = mid
        prev = cur
    raise ValueError('no root in the scan window')
