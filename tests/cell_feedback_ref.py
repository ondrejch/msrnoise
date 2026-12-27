"""Independent references for per-cell systems (``noise_sim.CellSystem``) and
the thermal window of ``feedback.ThermalModel``: a test helper, not a test
module.

Written from the specification (node and window rules) and the documented equations of
msrnoise.feedback (its module docstring), never from its code: no
msrnoise module is imported here. The FV neutron and precursor block comes
from ``tests/fv_percell_ref.blocks`` (the test's own dense per-cell
assembly of the static comparison); everything else is written here:

* the node map (as the docstring of msrnoise.feedback defines it; with a window, the specified window rule): node edges
  on cell faces, node j holds the cells whose centres lie in [x_j,
  x_j+1]; with a window [a, b] the cells below a belong to node 0 and the
  cells above b to the last node; l_j the summed widths of the cells
  inside [a, b] of node j, w_j = l_j / sum_k l_k;
* the attachment of the cells outside the window (the salt attachment rule): an attached cell's whole fission power
  (neutron part, channel part, a mode's direct part) goes to its end
  node's salt at P0 per unit power fraction (rate form P0/(w_j M_f)), no
  share to graphite; its graphite channel is zero and its salt channel
  reads the end node's T. ``attachment='end_node'`` keeps the simpler window rule (the
  attached cells split by gamma and both channels read the end node), for
  the tests that show the reference sees the difference;
* the production channels per cell: dnu_sigma_f,g,i = nu_sigma_f,g,i
  (alpha_s T_j + alpha_g Gamma_j), j the node of cell i (alpha_g only
  inside the window, salt attachment); their forcing on
  the neutron rows chi_p,g,i sum_h (1 - beta_h) dnu_h,i phi0_h,i and on
  the precursor rows sum_h beta_kh dnu_h,i phi0_h,i;
* the power: dP_j/P0 = (1/Pi0) sum_{i in N_j} sum_g [nu_g,i dphi_g,i
  + dnu_g,i phi0_g,i] dx_i, Pi0 = sum_i sum_g nu_g,i phi0_g,i dx_i;
* the thermal rows in rate form (salt rows divided by w_j M_f,
  graphite rows by w_j M_g), Wc = M_f u_h / W (W = b - a with a window,
  else L), loop T_-1 = r_T exp(-s tau) T_last + dT_in;
* the closed loop, z = (dx, T, Gamma), assembled dense;
* the mode right-hand sides (noise_sim's module docstring: absorption
  -delta shape phi0_g, fission as the channels, a source, the inlet
  temperature) and the detector functionals (uniform, window, point);
* the jump reference R-J of the salt attachment CF-3 (``jump_closed_loop``): no node
  map for the attached cells; one thermal node per window cell (upwind,
  the thermal rows), the below cells' power raising node 0's inflow (Wc T_in = Wc r_T
  exp(-s tau) T_out + P0 p_below), the above cells' power raising the
  outlet (T_out = T_last + P0 p_above/Wc), the below cells' salt channel
  reading T_0 and the above cells' T_out, no graphite outside the window;
* a high-precision solve of the assembled double system: LAPACK LU in
  double, residuals in numpy ``clongdouble`` (64-bit significand on x86-64)
  and the iterate kept in ``clongdouble``, so its error is far below the
  10 kappa_1 eps of the near-critical roundoff rule; kappa_1 from the dense double inverse.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

import fv_percell_ref as R

EPS = 2.0**-52
C_KAPPA = 10.0                      # the near-critical roundoff rule: C kappa_1 eps, C = 10


# ===========================================================================
# meshes, shapes and the node map
# ===========================================================================

def faces_of(widths) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.asarray(widths, dtype=float))])


def overlap_fraction(widths, x_lo: float, x_hi: float) -> np.ndarray:
    """Each cell's fraction inside [x_lo, x_hi] (the window shape)."""
    f = faces_of(widths)
    w = np.asarray(widths, dtype=float)
    cut = np.clip(np.minimum(f[1:], x_hi)-np.maximum(f[:-1], x_lo), 0.0, None)
    return cut/w


def node_map(widths, edges, window=None) -> dict:
    """The node of every cell, the node lengths and weights (with a
    window [a, b]: cells below a in node 0, above b in the last
    node). edges: node edges in cm (from 0 to L, or from a to b)."""
    w = np.asarray(widths, dtype=float)
    x = R.centres(w)
    e = np.asarray(edges, dtype=float)
    a, b = (float(e[0]), float(e[-1])) if window is None else map(float, window)
    nT = e.size-1
    node = np.searchsorted(e, x, side='right')-1
    node = np.clip(node, 0, nT-1)
    inside = (x > a) & (x < b)
    lengths = np.array([w[inside & (node == j)].sum() for j in range(nT)])
    return dict(node=node.astype(int), lengths=lengths, weights=lengths/lengths.sum(),
                n_nodes=nT, inside=inside, W=b-a, below=int(np.sum(x < a)),
                above=int(np.sum(x > b)))


# ===========================================================================
# the system
# ===========================================================================

def precursor_arrays(prec, G: int):
    C = len(prec)
    beta = np.array([np.broadcast_to(np.asarray(p['beta'], float), (G,))
                     for p in prec]).reshape(C, G)
    chi_d = np.array([np.broadcast_to(np.asarray(p.get('chi', 1.0), float), (G,))
                      for p in prec]).reshape(C, G)
    lam = np.array([float(p['lambda']) for p in prec])
    return beta, chi_d, lam


def open_block(sd: dict, omega: float) -> np.ndarray:
    """Dense A(omega) of the critical per-cell system sd (keys w, D, v, sa,
    ns (critical), chi, S, prec, u, left, right, loop, r)."""
    A0, B = R.blocks(sd['w'], sd['D'], sd['v'], sd['sa'], sd['ns'], sd['chi'], sd['S'],
                     [dict(p) for p in sd['prec']], u=sd['u'], omega=omega,
                     left=sd['left'], right=sd['right'], loop_time_s=sd['loop'],
                     return_fraction=sd['r'])
    return A0+B


def fission_rhs(sd: dict, delta) -> tuple[np.ndarray, np.ndarray]:
    """(b (N,), per-cell power fraction (n,)) of a nu_sigma_f change
    delta (G, n) (already multiplied by the shape), about phi0."""
    phi0 = np.asarray(sd['phi0'], dtype=float)
    G, n = phi0.shape
    beta, _, _ = precursor_arrays(sd['prec'], G)
    C = beta.shape[0]
    d = np.asarray(delta)
    pert = d*phi0                                   # (G, n)
    b = np.zeros(n*(G+C), dtype=complex)
    prompt = ((1.0-beta.sum(axis=0))[:, None]*pert).sum(axis=0)      # (n,)
    for g in range(G):
        b[g*n:(g+1)*n] = sd['chi'][g]*prompt
    for k in range(C):
        b[(G+k)*n:(G+k+1)*n] = (beta[k][:, None]*pert).sum(axis=0)
    w = np.asarray(sd['w'], dtype=float)
    return b, pert.sum(axis=0)*w/pi0(sd)


def pi0(sd: dict) -> float:
    return float((np.asarray(sd['ns'])*np.asarray(sd['phi0'])*np.asarray(sd['w'])).sum())


def mode_rhs(sd: dict, mode: tuple) -> dict:
    """The forcing of a mode spec: ('abs', g, shape (n,), coef (n,)),
    ('fis', shape (n,), coef (G, n)), ('src', g, shape (n,)), ('inlet',).
    Returns b (N,), dm (n,) the direct power fraction per cell, inlet."""
    phi0 = np.asarray(sd['phi0'], dtype=float)
    G, n = phi0.shape
    C = len(sd['prec'])
    N = n*(G+C)
    b = np.zeros(N, dtype=complex)
    dm = np.zeros(n, dtype=complex)
    inlet = 0.0
    kind = mode[0]
    if kind == 'abs':
        _, g, shape, coef = mode
        b[g*n:(g+1)*n] = -np.asarray(coef)*np.asarray(shape)*phi0[g]
    elif kind == 'fis':
        _, shape, coef = mode
        b, dm = fission_rhs(sd, np.asarray(coef)*np.asarray(shape)[None, :])
    elif kind == 'src':
        _, g, shape = mode
        b[g*n:(g+1)*n] = shape
    elif kind == 'inlet':
        inlet = 1.0
    else:
        raise ValueError(kind)
    return dict(b=b, dm=dm, inlet=inlet)


def augmented(sd: dict, th: dict, omega: float, *, attachment: str = 'salt') -> dict:
    """The dense closed-loop system of the closed loop at omega, rate form.

    th: P0, Mf, Mg, hA, gamma, r_T, u_h, tau (loop time of the heat; None
    for an open inlet), edges, window (None or (a, b)), alpha_s, alpha_g.
    attachment: 'salt' (salt attachment: the attached cells' power in the end
    node's salt, no graphite channel outside the window) or 'end_node' (the
    simpler window rule, kept to show the difference). Returns Z, the node map, Wc, the power rows (q,
    n_T x M: the node's whole fission power fraction; q_w, q_a: its window
    and attached cells' parts) and the rate-form scale of each thermal row."""
    if attachment not in ('salt', 'end_node'):
        raise ValueError(attachment)
    phi0 = np.asarray(sd['phi0'], dtype=float)
    G, n = phi0.shape
    C = len(sd['prec'])
    N = n*(G+C)
    w = np.asarray(sd['w'], dtype=float)
    nm = node_map(w, th['edges'], th.get('window'))
    nT, node, wt = nm['n_nodes'], nm['node'], nm['weights']
    inside = nm['inside'] if attachment == 'salt' else np.ones(n, dtype=bool)
    s = 1j*omega
    P0, Mf, Mg, hA, gam = th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma']
    Wc = Mf*th['u_h']/nm['W']
    Pi = pi0(sd)
    ns = np.asarray(sd['ns'], dtype=float)
    M = N+2*nT
    Z = np.zeros((M, M), dtype=complex)
    Z[:N, :N] = open_block(sd, omega)
    # production channels: theta_(c, j) forces like a fission change
    alphas = (th['alpha_s'], th['alpha_g'])
    qw = np.zeros((nT, M), dtype=complex)           # dP_j/P0 of node j's window cells
    qa = np.zeros((nT, M), dtype=complex)           # ... of its attached cells
    for c in range(2):
        for j in range(nT):
            col = N+c*nT+j
            sel = (node == j) & (inside if c == 1 else True)
            b, cells = fission_rhs(sd, alphas[c]*ns*sel.astype(float)[None, :])
            Z[:N, col] -= b                         # A dx = b_m + sum f theta
            qw[j, col] += cells[inside].sum()
            qa[j, col] += cells[~inside].sum()
    for g in range(G):
        for i in range(n):
            (qw if inside[i] else qa)[node[i], g*n+i] += ns[g, i]*w[i]/Pi
    # thermal rows (physical, then rate form)
    for j in range(nT):
        rs, rg = N+j, N+nT+j
        Z[rs, N+j] += s*wt[j]*Mf+Wc+wt[j]*hA
        Z[rs, N+nT+j] -= wt[j]*hA
        if j > 0:
            Z[rs, N+j-1] -= Wc
        Z[rs] -= gam*P0*qw[j]+P0*qa[j]
        Z[rg, N+nT+j] += s*wt[j]*Mg+wt[j]*hA
        Z[rg, N+j] -= wt[j]*hA
        Z[rg] -= (1.0-gam)*P0*qw[j]
    if th['tau'] is not None:
        Z[N, N+nT-1] -= Wc*th['r_T']*np.exp(-s*th['tau'])
    scale = np.concatenate([np.ones(N), wt*Mf, wt*Mg])
    Z = Z/scale[:, None]
    return dict(Z=Z, nm=nm, Wc=Wc, q=qw+qa, q_w=qw, q_a=qa, inside=inside, scale=scale, N=N,
                nT=nT, M=M, Pi0=Pi)


def augmented_rhs(sd: dict, th: dict, aug: dict, mode: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(r (M,), dm per node (n_T,)) of a mode in the rate form of augmented
    (the window cells' direct power split by gamma, the attached cells' in
    the end node's salt)."""
    f = mode_rhs(sd, mode)
    N, nT, M = aug['N'], aug['nT'], aug['M']
    node, inside = aug['nm']['node'], aug['inside']
    dmw = np.array([f['dm'][(node == j) & inside].sum() for j in range(nT)])
    dma = np.array([f['dm'][(node == j) & ~inside].sum() for j in range(nT)])
    r = np.zeros(M, dtype=complex)
    r[:N] = f['b']
    r[N:N+nT] = th['gamma']*th['P0']*dmw+th['P0']*dma
    r[N+nT:] = (1.0-th['gamma'])*th['P0']*dmw
    r[N] += aug['Wc']*f['inlet']
    return r/aug['scale'], dmw+dma


# ===========================================================================
# the jump reference R-J (salt attachment, CF-3): no node map for attached cells
# ===========================================================================

def window_faces(widths, window) -> tuple[int, int]:
    """(ia, ib): the cell faces at a and b (cells ia..ib-1 are inside)."""
    f = faces_of(widths)
    tol = 1e-9*f[-1]
    out = []
    for x in window:
        k = int(np.argmin(np.abs(f-float(x))))
        if abs(f[k]-float(x)) > tol:
            raise ValueError(f'{x} is not a cell face')
        out.append(k)
    return out[0], out[1]


def jump_closed_loop(sd: dict, th: dict, omega: float) -> dict:
    """The dense closed loop of the msrnoise.feedback definitions with one thermal node per
    window cell and one algebraic outlet unknown T_out (salt attachment, CF-3).

    th as augmented (edges unused: the nodes are the window cells). z =
    (dx (N), T_0..T_{nW-1}, Gamma_0..Gamma_{nW-1}, T_out). Rows (physical,
    then rate form: salt rows over w_j M_f, graphite over w_j M_g, the
    outlet row over Wc):
      salt j:  s w_j M_f T_j + Wc (T_j - T_{j-1}) + w_j hA (T_j - Gamma_j)
               = gamma P0 p_j,   T_{-1} = r_T e^{-s tau} T_out
               + P0 p_below/Wc (+ dT_in),
      graphite j: s w_j M_g Gamma_j + w_j hA (Gamma_j - T_j)
               = (1 - gamma) P0 p_j,
      outlet:  Wc T_out = Wc T_{nW-1} + P0 p_above,
    w_j = dx_j/(b - a), Wc = M_f u_h/(b - a), p the per-cell production
    fraction (nu dphi + dnu(reading) phi0) dx/Pi0 (+ a mode's direct
    part), the reading of a window cell (T_j, Gamma_j), of a below cell
    (T_0, none), of an above cell (T_out, none)."""
    phi0 = np.asarray(sd['phi0'], dtype=float)
    G, n = phi0.shape
    C = len(sd['prec'])
    N = n*(G+C)
    w = np.asarray(sd['w'], dtype=float)
    a, b = map(float, th['window'])
    ia, ib = window_faces(w, (a, b))
    nW = ib-ia
    W = b-a
    wt = w[ia:ib]/W
    s = 1j*omega
    P0, Mf, Mg, hA, gam = th['P0'], th['Mf'], th['Mg'], th['hA'], th['gamma']
    Wc = Mf*th['u_h']/W
    Pi = pi0(sd)
    ns = np.asarray(sd['ns'], dtype=float)
    iT, iG, iO = N, N+nW, N+2*nW
    M = N+2*nW+1
    Z = np.zeros((M, M), dtype=complex)
    Z[:N, :N] = open_block(sd, omega)
    # per-cell production rows qc (n, M): dP_i/P0 as a row on z
    qc = np.zeros((n, M), dtype=complex)
    for g in range(G):
        qc[np.arange(n), g*n+np.arange(n)] += ns[g]*w/Pi
    salt_col = np.where(np.arange(n) < ia, iT, np.where(np.arange(n) >= ib, iO,
                                                         iT+np.arange(n)-ia))
    for c, alpha in enumerate((th['alpha_s'], th['alpha_g'])):
        bfull, cells = fission_rhs(sd, alpha*ns)          # local per cell
        for i in range(n):
            if c == 0:
                col = salt_col[i]
            elif ia <= i < ib:
                col = iG+i-ia
            else:
                continue                                    # no graphite outside
            rows = np.arange(G+C)*n+i
            Z[rows, col] -= bfull[rows]
            qc[i, col] += cells[i]
    for j in range(nW):
        rs, rg = iT+j, iG+j
        Z[rs, iT+j] += s*wt[j]*Mf+Wc+wt[j]*hA
        Z[rs, iG+j] -= wt[j]*hA
        if j > 0:
            Z[rs, iT+j-1] -= Wc
        Z[rs] -= gam*P0*qc[ia+j]
        Z[rg, iG+j] += s*wt[j]*Mg+wt[j]*hA
        Z[rg, iT+j] -= wt[j]*hA
        Z[rg] -= (1.0-gam)*P0*qc[ia+j]
    # node 0's inflow: the loop's return of T_out and the below cells' power
    if th['tau'] is not None:
        Z[iT, iO] -= Wc*th['r_T']*np.exp(-s*th['tau'])
    Z[iT] -= P0*qc[:ia].sum(axis=0)
    # the outlet: T_out = T_last + P0 p_above/Wc
    Z[iO, iO] += Wc
    Z[iO, iT+nW-1] -= Wc
    Z[iO] -= P0*qc[ib:].sum(axis=0)
    scale = np.concatenate([np.ones(N), wt*Mf, wt*Mg, [Wc]])
    return dict(Z=Z/scale[:, None], scale=scale, qc=qc, N=N, nW=nW, M=M, ia=ia, ib=ib, Wc=Wc,
                Pi0=Pi, iT=iT, iG=iG, iO=iO)


def jump_rhs(sd: dict, th: dict, jr: dict, mode: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(r (M,), dm per cell (n,)) of a mode in jump_closed_loop's rate form."""
    f = mode_rhs(sd, mode)
    N, ia, ib, iT, iG, iO = jr['N'], jr['ia'], jr['ib'], jr['iT'], jr['iG'], jr['iO']
    nW = ib-ia
    P0, gam = th['P0'], th['gamma']
    dm = f['dm']
    r = np.zeros(jr['M'], dtype=complex)
    r[:N] = f['b']
    r[iT:iT+nW] = gam*P0*dm[ia:ib]
    r[iG:iG+nW] = (1.0-gam)*P0*dm[ia:ib]
    r[iT] += P0*dm[:ia].sum()+jr['Wc']*f['inlet']
    r[iO] = P0*dm[ib:].sum()
    return r/jr['scale'], dm


def jump_outputs(sd: dict, jr: dict, z: np.ndarray, dm: np.ndarray, dets=()) -> dict:
    """Detector values, the whole power fraction, T, Gamma and T_out of a
    solved jump_closed_loop."""
    G, n = np.asarray(sd['phi0']).shape
    dphi = z[:G*n].reshape(G, n)
    K = [detector_value(sd, d, dphi) for d in dets]
    nW = jr['nW']
    return dict(K=np.array(K), power=complex((jr['qc']@z).sum()+dm.sum()),
                dT_salt=z[jr['iT']:jr['iT']+nW], dT_graphite=z[jr['iG']:jr['iG']+nW],
                T_out=z[jr['iO']])


# ===========================================================================
# solves and outputs
# ===========================================================================

def solve_hp(Z: np.ndarray, r: np.ndarray, steps: int = 4) -> np.ndarray:
    """x with Z x = r to far below double roundoff: LU in double, the
    residual and the iterate in clongdouble."""
    lu = sla.lu_factor(Z)
    Zl = Z.astype(np.clongdouble)
    rl = np.asarray(r).astype(np.clongdouble)
    x = sla.lu_solve(lu, np.asarray(r, dtype=complex)).astype(np.clongdouble)
    for _ in range(steps):
        res = rl-Zl@x
        x = x+sla.lu_solve(lu, res.astype(complex)).astype(np.clongdouble)
    return x.astype(complex)


def kappa_1(Z: np.ndarray) -> float:
    return float(np.abs(Z).sum(axis=0).max()*np.abs(np.linalg.inv(Z)).sum(axis=0).max())


def detector_value(sd: dict, det: tuple, field) -> complex:
    """A detector functional of a flux field (G, n): ('uniform', weights),
    ('window', x_lo, x_hi, weights), ('point', x, weights); weights (G,)."""
    w = np.asarray(sd['w'], dtype=float)
    f = np.asarray(field)
    kind, wg = det[0], np.asarray(det[-1], dtype=float)
    if kind == 'uniform':
        per = (f*w[None, :]).sum(axis=1)/w.sum()
    elif kind == 'window':
        ov = overlap_fraction(w, det[1], det[2])*w
        per = (f*ov[None, :]).sum(axis=1)/ov.sum()
    else:
        fc = faces_of(w)
        i = min(int(np.searchsorted(fc[1:], det[1]+1e-12*fc[-1], side='right')), w.size-1)
        per = f[:, i]
    return complex((wg*per).sum())


def outputs(sd: dict, th: dict, aug: dict, z: np.ndarray, dmj: np.ndarray, dets) -> dict:
    """The kernel's outputs of a solved z: detector values (absolute or
    own: ('own', det) divides by the det's value of phi0), dT_salt,
    dT_graphite, dT_outlet, power (dP/P0 of the whole slab)."""
    G, n = np.asarray(sd['phi0']).shape
    N, nT = aug['N'], aug['nT']
    dphi = z[:G*n].reshape(G, n)
    K = []
    for d in dets:
        if d[0] == 'own':
            K.append(detector_value(sd, d[1], dphi)/detector_value(sd, d[1], sd['phi0']).real)
        else:
            K.append(detector_value(sd, d, dphi))
    T, Gm = z[N:N+nT], z[N+nT:]
    power = complex((aug['q']@z).sum()+dmj.sum())
    return dict(K=np.array(K), dT_salt=T, dT_graphite=Gm, dT_outlet=T[-1], power=power)
