"""Independent references for msrnoise.density_void (salt expansion with
leakage and removal).

Written from the specification (the design, the salt expansion acceptance DE-0 to DE-8), not
from msrnoise.density_void, which this module never imports. It imports
tests/feedback_exact.py read-only (fixtures tZ, tN2, the AP-toy thermal
values, F6 and the loop algebra's conventions). It holds:

* the fixture tZ2 (msr_2g_flowing, 100 cm, zero-flux faces at both ends,
  loop 8.0 s, return 1.0) and the share sets S-mix, S-one;
* the leakage derivative L'(D)[delta] written densely from the specified
  bracket form of dK, and central differences of flowing.leakage;
* the expansion law as per-cell arrays at a per-cell salt temperature, and the
  open-loop block of those arrays (flowing.coupled_block_arrays);
* the exact uniform-temperature reactivity of the stretched medium (DE-3:
  every salt cross section times rho and D/rho on length L at speed u is the
  original medium on rho L at speed rho u), from flowing.critical_nu_sigma_f;
* the exact closed-loop kernel of FX-D (DE-4a): F6 columns for the cross
  sections, the segmented multiple-shooting response
  (shooting.harmonic_source_cell_averages) to the exact cell averages of
  D_g phi0_g'' (from the steady balance on static_reference_cell_averages)
  for the leakage part, and to the removal's source for the scatter part,
  calibrated in sign and unit on the absorption column, then the one-node
  loop algebra of FX-1 with a general channel column;
* route B of tests/test_feedback_routes.py (DE-4b) with the channel columns -A^-1 (dA/dtheta_j) x0
  built here from the expansion law (the cross-section parts exactly, by the
  affine dependence of the block; the leakage part from the bracket form).

Conventions: exp(+i omega t). B_T theta = (dA/dtheta) x0, A the open-loop
block of flowing.coupled_block_arrays (which carries minus the leakage
operator); the open-loop response to the per-kelvin change of a channel is
R_c = -A^-1 B_T,c.
"""
from __future__ import annotations

import functools

import mpmath
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from msrnoise import flowing, noise_sim as ns, shooting
from msrnoise.mesh import Mesh1D, slab_1d

import feedback_exact as fx

BETA_V = 2.0e-4                    # specified: beta_V of every check (1/K)
S_MIX = {'sigma_a': 0.8, 'nu_sigma_f': 1.0, 'D': 0.9, 'scatter': 0.7}
S_ONE = {'sigma_a': 1.0, 'nu_sigma_f': 1.0, 'D': 1.0, 'scatter': 1.0}
S_LEAK = {'sigma_a': 0.0, 'nu_sigma_f': 0.0, 'D': 1.0, 'scatter': 0.0}
S_REMOVAL = {'sigma_a': 0.0, 'nu_sigma_f': 0.0, 'D': 0.0, 'scatter': 1.0}
S_XS_ONLY = {'sigma_a': 0.8, 'nu_sigma_f': 1.0, 'D': 0.0, 'scatter': 0.0}
L_CM = fx.L_CM


# ===========================================================================
# fixtures
# ===========================================================================

@functools.lru_cache(maxsize=None)
def tZ2(n: int):
    """tZ2 of the specification: msr_2g_flowing, 100 cm, zero-flux faces at both ends,
    loop 8.0 s, return 1.0."""
    med, pre = fx.material('msr_2g_flowing')
    return ns.flowing_system(slab_1d(L_CM, n), med, pre, 8.0, 1.0,
                             verified_band_rad_s=(0.1, 1e3), name=f'tZ2-{n}',
                             left='zero_flux', right='zero_flux')


@functools.lru_cache(maxsize=None)
def tZg(n: int = 32):
    """An addition: tZ's medium, faces and loop (msr_1g_flowing, left
    zero_flux, right reflecting, loop 2 s, r = 0.9) on the graded mesh of
    feedback_exact (widths proportional to 1.05^i, 100 cm), where the face
    conductance's two forms have different partial derivatives."""
    med, pre = fx.material('msr_1g_flowing')
    return ns.flowing_system(fx.graded_mesh(n, 1.05), med, pre, 2.0, 0.9,
                             verified_band_rad_s=(0.1, 1e3), name=f'tZg-{n}',
                             left='zero_flux', right='reflecting')


def system_by_key(key):
    """feedback_exact's keys plus ('tZ2', n) and ('tZg', n)."""
    if isinstance(key, tuple) and key[0] == 'tZ2':
        return tZ2(key[1])
    if isinstance(key, tuple) and key[0] == 'tZg':
        return tZg(key[1])
    return fx.system_by_key(key)


def node_of_cell(n: int, nodes) -> np.ndarray:
    """1 -> one node; 'cells' -> one per cell; an int k -> k equal-count nodes
    (on the uniform meshes used here, the equal-length nodes of feedback)."""
    if nodes == 1:
        return np.zeros(n, dtype=int)
    if nodes == 'cells':
        return np.arange(n)
    k = int(nodes)
    assert n % k == 0
    return np.repeat(np.arange(k), n//k)


def node_edges(mesh: Mesh1D, k: int) -> tuple:
    """The face positions of k equal-count nodes (the thermal model's
    nodes argument)."""
    n = mesh.n_cells
    faces = np.concatenate([[0.0], np.cumsum(np.asarray(mesh.cell_widths, dtype=float))])
    return tuple(float(faces[i]) for i in range(0, n+1, n//k))


# ===========================================================================
# The leakage derivative, written from the specification's bracket form
# ===========================================================================

def leakage_derivative_ref(mesh: Mesh1D, D, delta, left: str, right: str) -> np.ndarray:
    """Dense L'(D)[delta]: at each interior face (i, j = i + 1)

        dK = 2 [(delta_i D_j + D_i delta_j)(dx_i D_j + dx_j D_i)
                - D_i D_j (dx_i delta_j + dx_j delta_i)]/(dx_i D_j + dx_j D_i)^2,

    entries dK/dx_i (row i, column j) and dK/dx_j (row j, column i),
    diagonal minus both; a zero-flux face diag -= 2 delta_b/dx_b^2;
    reflecting, vacuum and robin faces nothing."""
    D = np.asarray(D, dtype=float)
    d = np.asarray(delta, dtype=float)
    dx = np.asarray(mesh.cell_widths, dtype=float)
    n = mesh.n_cells
    out = np.zeros((n, n))
    for i in range(n-1):
        j = i+1
        S = dx[i]*D[j]+dx[j]*D[i]
        dK = 2.0*((d[i]*D[j]+D[i]*d[j])*S-D[i]*D[j]*(dx[i]*d[j]+dx[j]*d[i]))/(S*S)
        out[i, j] += dK/dx[i]
        out[j, i] += dK/dx[j]
        out[i, i] -= dK/dx[i]
        out[j, j] -= dK/dx[j]
    if left == 'zero_flux':
        out[0, 0] -= 2.0*d[0]/dx[0]**2
    if right == 'zero_flux':
        out[-1, -1] -= 2.0*d[-1]/dx[-1]**2
    return out


def leakage_central_difference(mesh: Mesh1D, D, delta, left: str, right: str,
                               eps: float) -> np.ndarray:
    """[L(D + eps delta) - L(D - eps delta)]/(2 eps), L = flowing.leakage."""
    D = np.asarray(D, dtype=float)
    d = np.asarray(delta, dtype=float)
    Lp = flowing.leakage(mesh, D+eps*d, left, right).toarray()
    Lm = flowing.leakage(mesh, D-eps*d, left, right).toarray()
    return (Lp-Lm)/(2.0*eps)


def vacuum_diagonal(mesh: Mesh1D, left: str, right: str) -> np.ndarray:
    """L_bc: the part of flowing.leakage that does not depend on D, the
    vacuum faces' -g/dx_b, g = 1/0.7105 (dense)."""
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    out = np.zeros((n, n))
    g = 1.0/0.7105
    if left == 'vacuum':
        out[0, 0] -= g/dx[0]
    if right == 'vacuum':
        out[-1, -1] -= g/dx[-1]
    return out


# ===========================================================================
# The law as per-cell arrays, and the open-loop block of those arrays
# ===========================================================================

def medium_arrays(system) -> dict:
    """The system's critical medium per group: D, v, sigma_a, nu_sigma_f
    (G,), scatter (G, G) [to, from] (zeros without one), chi_prompt, u."""
    m = system.medium
    G = system.G

    def arr(k):
        return np.atleast_1d(np.asarray(m[k], dtype=float)).copy()
    S = m.get('scatter')
    S = np.zeros((G, G)) if S is None else np.asarray(S, dtype=float).copy()
    chi = m.get('chi_prompt')
    chi = np.ones(1) if chi is None else np.asarray(chi, dtype=float)
    return dict(D=arr('D'), v=arr('v'), sigma_a=arr('sigma_a'), nu_sigma_f=arr('nu_sigma_f'),
                scatter=S, chi_prompt=chi, u=float(m['u']), G=G)


def share_vector(shares: dict, key: str, G: int) -> np.ndarray:
    v = shares.get(key, 1.0)
    a = np.asarray(v, dtype=float)
    return np.full(G, float(a)) if a.ndim == 0 else a.copy()


def expansion_arrays(system, beta_V: float, shares: dict, T) -> dict:
    """The expansion law at the per-cell salt temperature T (n,) (K): per-cell
    (G, n) D, sigma_a, nu_sigma_f and (G, G, n) scatter,
    X(T) = X (1 - beta_V s_X T) for the cross sections, D (1 + beta_V s_D T),
    scatter[g, h] (1 - beta_V s_S,h T) for g != h (the diagonal unchanged)."""
    p = medium_arrays(system)
    G, n = system.G, system.n
    T = np.asarray(T, dtype=float)
    sa = share_vector(shares, 'sigma_a', G)
    sf = share_vector(shares, 'nu_sigma_f', G)
    sD = share_vector(shares, 'D', G)
    sS = share_vector(shares, 'scatter', G)
    out = dict(D=p['D'][:, None]*(1.0+beta_V*sD[:, None]*T[None, :]),
               sigma_a=p['sigma_a'][:, None]*(1.0-beta_V*sa[:, None]*T[None, :]),
               nu_sigma_f=p['nu_sigma_f'][:, None]*(1.0-beta_V*sf[:, None]*T[None, :]))
    S = np.repeat(p['scatter'][:, :, None], n, axis=2)
    for g in range(G):
        for h in range(G):
            if g != h:
                S[g, h] = p['scatter'][g, h]*(1.0-beta_V*sS[h]*T)
    out['scatter'] = S
    return out


def block_of(system, arrays: dict, omega: float) -> sp.csc_matrix:
    """flowing.coupled_block_arrays of per-cell arrays on the system's mesh,
    v, u, precursors, chi_prompt, loop and faces."""
    p = medium_arrays(system)
    G, n = system.G, system.n
    v = np.repeat(p['v'][:, None], n, axis=1)
    return flowing.coupled_block_arrays(
        system.mesh, arrays['D'], v, arrays['sigma_a'], arrays['nu_sigma_f'], p['u'],
        system.precursors, omega, system.loop_time_s, system.return_fraction,
        scatter=arrays['scatter'], left=system.faces[0], right=system.faces[1],
        groups=G, chi_prompt=(p['chi_prompt'] if G > 1 else None))


def x0_of(system) -> np.ndarray:
    """(phi0, 0): the system's steady flux and zero precursors (dA has no
    precursor columns, asserted by the tests, so C0 does not enter)."""
    phi0 = np.asarray(system.phi0, dtype=float)
    return np.concatenate([phi0.ravel(), np.zeros(system.n*system.C)])


def bt_central_difference(system, beta_V: float, shares: dict, nodes, omega: float,
                          step_K: float = 1.0) -> np.ndarray:
    """(N, n_T) salt columns [A(+step in node j) - A(-step in node j)] x0/(2 step)."""
    n = system.n
    node = node_of_cell(n, nodes)
    nT = int(node.max())+1
    x0 = x0_of(system)
    out = np.zeros((x0.size, nT), dtype=complex)
    for j in range(nT):
        T = np.where(node == j, step_K, 0.0)
        Ap = block_of(system, expansion_arrays(system, beta_V, shares, T), omega)
        Am = block_of(system, expansion_arrays(system, beta_V, shares, -T), omega)
        out[:, j] = ((Ap-Am)@x0)/(2.0*step_K)
    return out


def bt_reference(system, beta_V: float, shares: dict, nodes, omega: float) -> np.ndarray:
    """(N, n_T) salt columns (dA/dtheta_j) x0 without a temperature step:
    the cross-section, fission and scatter parts from the block's affine
    dependence on them (A(X + X) - A(X), X the per-cell critical values of
    node j, scaled by the law's derivative: no cancellation against the
    leakage entries beyond eps of the block), the leakage part from the
    bracket form, -L'(D_g)[dD_g 1_{N_j}] phi0_g (the block carries minus the
    leakage; the sign is checked against the block by the tests)."""
    p = medium_arrays(system)
    G, n = system.G, system.n
    node = node_of_cell(n, nodes)
    nT = int(node.max())+1
    x0 = x0_of(system)
    phi0 = np.asarray(system.phi0, dtype=float).reshape(G, n)
    sa = share_vector(shares, 'sigma_a', G)
    sf = share_vector(shares, 'nu_sigma_f', G)
    sD = share_vector(shares, 'D', G)
    sS = share_vector(shares, 'scatter', G)
    zero = expansion_arrays(system, 0.0, shares, np.zeros(n))
    A0 = block_of(system, zero, omega)
    out = np.zeros((x0.size, nT), dtype=complex)
    for j in range(nT):
        m = (node == j).astype(float)
        col = np.zeros(x0.size, dtype=complex)
        # A is affine in sigma_a,g and nu_sigma_f,g: A(X_g -> 2 X_g on node j) - A0 is
        # dA/dX_g [X_g 1_Nj], scaled by the law's -beta_V s_X,g
        for key, sh in (('sigma_a', sa), ('nu_sigma_f', sf)):
            for g in range(G):
                arr_g = {k: v.copy() for k, v in zero.items()}
                arr_g[key][g] = arr_g[key][g]+arr_g[key][g]*m
                dAg = block_of(system, arr_g, omega)-A0
                col += (-beta_V*sh[g])*(dAg@x0)
        for g in range(G):
            for h in range(G):
                if g != h and p['scatter'][g, h] != 0:
                    arr = {k: v.copy() for k, v in zero.items()}
                    arr['scatter'][g, h] = arr['scatter'][g, h]*(1.0+m)
                    dA = block_of(system, arr, omega)-A0
                    col += (-beta_V*sS[h])*(dA@x0)
        for g in range(G):
            if sD[g] == 0:
                continue
            Dg = np.full(n, p['D'][g])
            Lp = leakage_derivative_ref(system.mesh, Dg, beta_V*sD[g]*p['D'][g]*m,
                                        system.faces[0], system.faces[1])
            col[g*n:(g+1)*n] += -(Lp@phi0[g])
        out[:, j] = col
    return out


# ===========================================================================
# DE-3: the exact reactivity of the stretched medium
# ===========================================================================

def k_stretched(system, T: float, beta_V: float = BETA_V) -> float:
    """k of the system's critical medium (every share 1) at a uniform salt
    temperature T: the original medium on length rho L at speed rho u, rho =
    1 - beta_V T, the system's faces and loop; k = nu_sigma_f/critical
    nu_sigma_f (1-G), 1/s (2-G, the common factor)."""
    rho = 1.0-beta_V*T
    med = dict(system.medium)
    med['u'] = rho*float(med['u'])
    out = flowing.critical_nu_sigma_f(med, system.precursors, rho*float(system.mesh.length),
                                      system.loop_time_s, system.return_fraction,
                                      left=system.faces[0], right=system.faces[1])
    if system.G == 1:
        return float(np.asarray(system.medium['nu_sigma_f'], dtype=float))/float(out)
    return 1.0/float(out[0])


def alpha_exact(system, beta_V: float = BETA_V) -> dict:
    """alpha_ex = k0 (1/k(-1 K) - 1/k(+1 K))/2 of the stretched medium."""
    k0, kp, km = (k_stretched(system, t, beta_V) for t in (0.0, 1.0, -1.0))
    return dict(alpha=k0*(1.0/km-1.0/kp)/2.0, k0=k0, kp=kp, km=km)


def k_fv(mesh: Mesh1D, system, scale_xs: float, scale_D: float, u: float) -> float:
    """k_FV (surrogate.lambda_mode) of the system's critical medium with
    every salt cross section (sigma_a, nu_sigma_f, scatter) times scale_xs
    and D times scale_D, on mesh, at speed u, the system's faces and loop."""
    from msrnoise import surrogate
    p = medium_arrays(system)
    G, n = system.G, mesh.n_cells

    def cells(a):
        return np.repeat(np.asarray(a, dtype=float)[:, None], n, axis=1)
    s = surrogate.lambda_mode(mesh, cells(p['D']*scale_D), cells(p['v']),
                              cells(p['sigma_a']*scale_xs), cells(p['nu_sigma_f']*scale_xs),
                              system.precursors, u=u, scatter=p['scatter']*scale_xs,
                              chi_prompt=(p['chi_prompt'] if G > 1 else None), groups=G,
                              left=system.faces[0], right=system.faces[1],
                              loop_time_s=system.loop_time_s,
                              return_fraction=system.return_fraction)
    return float(s.k)


# ===========================================================================
# DE-4a: FX-D, the exact closed loop at nodes = 1
# ===========================================================================

@functools.lru_cache(maxsize=None)
def f6(key, omega: float, kind: str):
    """F6 (flowing.propagating_reference_cell_averages, k = 0, the critical
    sigma_a supplied) for 'sa<g>' (sigma_a 1/cm in group g) or 'nu_all' (a
    unit relative fission change in every group). (phi (G, n), estimate)."""
    s = system_by_key(key)
    G = s.G
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    if kind.startswith('sa'):
        g = int(kind[2:])
        e = [0.0]*G
        e[g] = 1.0
        forcing = {'sigma_a': e} if G > 1 else {'sigma_a': 1.0}
    else:
        forcing = {'nu_sigma_f': nu.tolist()} if G > 1 else {'nu_sigma_f': float(nu[0])}
    out = flowing.propagating_reference_cell_averages(
        s.medium, s.precursors, s.mesh, omega, s.loop_time_s, s.return_fraction, forcing,
        k=0.0, sigma_a=s.medium['sigma_a'], left=s.faces[0], right=s.faces[1])
    return np.asarray(out['phi'], dtype=complex).reshape(G, s.n), float(out['error_estimate'])


@functools.lru_cache(maxsize=None)
def static_exact(key) -> dict:
    """Exact cell averages phi0 (G, n), C0 (C, n) at the critical sigma_a,
    normalized to unit production sum_g nu_g phi0_g dx = 1, and the exact
    cell averages of D_g phi0_g'' from the steady balance

        D_g phi0_g'' = (sigma_a,g + out_g) phi0_g - sum_(h != g) S[g, h] phi0_h
                       - chi_p,g sum_h (1 - beta_h) nu_h phi0_h
                       - sum_i chi_i,g lambda_i C0_i,

    out_g = sum_(g' != g) S[g', g], beta_h = sum_i beta_ih."""
    s = system_by_key(key)
    G, n = s.G, s.n
    p = medium_arrays(s)
    r = flowing.static_reference_cell_averages(
        s.medium, s.precursors, float(s.mesh.length), s.loop_time_s, s.return_fraction,
        s.mesh, sigma_a=s.medium['sigma_a'], left=s.faces[0], right=s.faces[1])
    phi = np.asarray(r['phi0']).reshape(G, n)
    C0 = np.asarray(r['C0']).reshape(len(s.precursors), n)
    assert np.all(np.imag(phi) == 0) and np.all(np.imag(C0) == 0)
    phi, C0 = np.real(phi).astype(float), np.real(C0).astype(float)
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    norm = float(np.sum(p['nu_sigma_f'][:, None]*phi*dx[None, :]))
    phi, C0 = phi/norm, C0/norm
    S = p['scatter']
    beta_h = np.zeros(G)
    for pr in s.precursors:
        beta_h += np.broadcast_to(np.asarray(pr['beta'], dtype=float), (G,))
    prompt = np.sum(((1.0-beta_h)*p['nu_sigma_f'])[:, None]*phi, axis=0)
    chi_p = p['chi_prompt'] if G > 1 else np.ones(1)
    Dphi2 = np.zeros((G, n))
    for g in range(G):
        out_g = sum(S[gp, g] for gp in range(G) if gp != g)
        val = (p['sigma_a'][g]+out_g)*phi[g]
        val = val-sum(S[g, h]*phi[h] for h in range(G) if h != g)
        val = val-chi_p[g]*prompt
        for i, pr in enumerate(s.precursors):
            chi_i = np.asarray(pr.get('chi', [1.0]*G), dtype=float).reshape(-1)
            chi_i = np.broadcast_to(chi_i, (G,))
            val = val-chi_i[g]*float(pr['lambda'])*C0[i]
        Dphi2[g] = val
    return dict(phi0=phi, C0=C0, Dphi2=Dphi2)


@functools.lru_cache(maxsize=None)
def shoot(key, omega: float, source: tuple) -> np.ndarray:
    """shooting.harmonic_source_cell_averages to a per-cell source (G, n)
    given as a tuple of tuples (hashable). Returns (G, n) complex."""
    s = system_by_key(key)
    q = np.array(source, dtype=complex)
    out = shooting.harmonic_source_cell_averages(
        s.medium, s.precursors, float(s.mesh.length), s.mesh, omega, s.loop_time_s,
        s.return_fraction, q, left=s.faces[0], right=s.faces[1])
    return np.array([np.asarray(o, dtype=complex) for o in out]).reshape(s.G, s.n)


def _tup(a) -> tuple:
    return tuple(tuple(complex(v) for v in row) for row in np.asarray(a))


def shoot_calibration(key, omega: float) -> complex:
    """The factor c with shoot(phi0) = c F6(sigma_a 1/cm in every group)
    (least squares over every entry): the shooting route's sign and unit
    for a source that stands for an absorption change, DE-4a."""
    s = system_by_key(key)
    phi0 = static_exact(key)['phi0']
    sh = shoot(key, float(omega), _tup(phi0))
    ref = sum(f6(key, float(omega), f'sa{g}')[0] for g in range(s.G))
    return complex(np.vdot(ref.ravel(), sh.ravel())/np.vdot(ref.ravel(), ref.ravel()))


def channel_column_exact(key, omega: float, beta_V: float, shares: dict) -> dict:
    """The exact open-loop response (G, n) per kelvin of uniform salt
    temperature to the expansion law: the cross-section parts from F6 (sigma_a per
    group, nu_sigma_f relative), the leakage part from the shooting response
    to -dD_g/D_g (D_g phi0_g'')_avg, the removal part to the source of
    dS[g, h] (absorption-like dS phi0_h on row h, -dS phi0_h on row g),
    each over the calibration c (DE-4a). Returns column, est (the F6
    estimates' max), c, the parts."""
    s = system_by_key(key)
    G, n = s.G, s.n
    p = medium_arrays(s)
    sa = share_vector(shares, 'sigma_a', G)
    sf = share_vector(shares, 'nu_sigma_f', G)
    sD = share_vector(shares, 'D', G)
    sS = share_vector(shares, 'scatter', G)
    ests = []
    xs = np.zeros((G, n), dtype=complex)
    for g in range(G):
        if sa[g] != 0:
            phi, e = f6(key, float(omega), f'sa{g}')
            xs += -beta_V*sa[g]*p['sigma_a'][g]*phi
            ests.append(e)
    if np.any(sf != 0):
        assert np.all(sf == sf[0]), 'FX-D uses a scalar nu_sigma_f share'
        phi, e = f6(key, float(omega), 'nu_all')
        xs += -beta_V*sf[0]*phi
        ests.append(e)
    c = shoot_calibration(key, omega)
    st = static_exact(key)
    leak = np.zeros((G, n), dtype=complex)
    if np.any(sD != 0):
        q = np.zeros((G, n))
        for g in range(G):
            q[g] = -(beta_V*sD[g])*st['Dphi2'][g]          # -dD_g/D_g (D_g phi0_g'')
        leak = shoot(key, float(omega), _tup(q))/c
    rem = np.zeros((G, n), dtype=complex)
    if np.any(sS != 0) and G > 1:
        q = np.zeros((G, n))
        for g in range(G):
            for h in range(G):
                if g != h and p['scatter'][g, h] != 0:
                    dS = -beta_V*sS[h]*p['scatter'][g, h]
                    q[h] += dS*st['phi0'][h]
                    q[g] -= dS*st['phi0'][h]
        if np.any(q != 0):
            rem = shoot(key, float(omega), _tup(q))/c
    return dict(column=xs+leak+rem, est=max(ests) if ests else 0.0, c=c, xs=xs, leak=leak,
                rem=rem)


def fxd_exact(key, omega: float, beta_V: float, shares: dict, r_T: float, mode: str) -> dict:
    """FX-D: the exact closed-loop kernel at nodes = 1 on the uniform absolute
    detectors of every group, FX-1's one-node loop algebra
    (feedback_exact.fx1_exact) with the salt column of channel_column_exact,
    no graphite column, and the direct feedback power e_s = -beta_V s_f
    (the production change dnu = -beta_V s_f nu over the unit production).
    mode 'abs' (sigma_a 1/cm, group 0), 'fis' (relative fission, every
    group), 'inlet'. Returns K, K_m, est, R_c (cancellation ratio)."""
    s = system_by_key(key)
    G, n = s.G, s.n
    th = fx.thermal_params(s, r_T)
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    L = float(s.mesh.length)
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    sf = share_vector(shares, 'nu_sigma_f', G)
    ch = channel_column_exact(key, omega, beta_V, shares)
    used = [ch['est']]
    if mode == 'abs':
        R_m, e = f6(key, float(omega), 'sa0')
        used.append(e)
    elif mode == 'fis':
        R_m, e = f6(key, float(omega), 'nu_all')
        used.append(e)
    else:
        R_m = np.zeros((G, n), dtype=complex)
    Rc = ch['column']

    def power(phi):
        return complex(np.sum(nu[:, None]*phi*dx[None, :]))
    e_s = float(-beta_V*sf[0])
    dm = 1.0 if mode == 'fis' else 0.0
    H = r_T*np.exp(-1j*omega*s.loop_time_s) if s.loop_time_s is not None else 0.0
    with mpmath.workdps(fx.DPS):
        sm = mpmath.mpc(0, fx._mp(omega))
        P0_, Mf, Mg, hA, gam = (fx._mp(th[k]) for k in ('P0', 'Mf', 'Mg', 'hA', 'gamma'))
        Wc = fx._mp(th['Wc'])
        pr = mpmath.mpc(power(Rc))
        es = fx._mp(e_s)
        Hm = mpmath.mpc(complex(H))
        a11 = Mf*sm+Wc*(1-Hm)+hA-gam*P0_*(pr+es)
        a12 = -hA
        a21 = -hA-(1-gam)*P0_*(pr+es)
        a22 = Mg*sm+hA
        pm = mpmath.mpc(power(R_m))+fx._mp(dm)
        r1 = gam*P0_*pm+(Wc if mode == 'inlet' else 0)
        r2 = (1-gam)*P0_*pm
        det = a11*a22-a12*a21
        T = complex((r1*a22-a12*r2)/det)
    avg = (lambda phi: (phi*dx[None, :]).sum(axis=1)/L)     # noqa: E731
    K_m = avg(R_m)
    K_T = avg(Rc)*T
    K = K_m+K_T
    R = (np.abs(K_m)+np.abs(K_T))/np.abs(K)
    return dict(K=K, K_m=K_m, theta_salt=T, est=max(used), R_c=R, c=ch['c'])


# ===========================================================================
# DE-4b: route B (as in tests/test_feedback_routes.py) with the expansion's channel columns
# ===========================================================================

def route_b_expansion(system, th: dict, beta_V: float, shares: dict, nodes, modes,
                      omega: float) -> dict:
    """feedback_exact.route_b with the salt columns R_j = -A^-1 B_j, B_j =
    bt_reference (the expansion law, built here), no graphite column, and the
    direct feedback power of the production change dnu_g = -beta_V s_f,g
    nu_g on node j: E[j, j] = sum over node j of dnu phi0 dx/Pi0."""
    part = fx.partition(system.mesh, nodes) if nodes in (1, 'cells') else None
    assert part is not None
    nT = part['n_nodes']
    G, n, C = system.G, system.n, system.C
    N = n*(G+C)
    A = fx.open_matrix(system, omega)
    lu = splu(sp.csc_matrix(A, dtype=complex))
    B = bt_reference(system, beta_V, shares, nodes, omega)
    R = np.zeros((N, 2*nT), dtype=complex)
    for j in range(nT):
        R[:, j] = -lu.solve(B[:, j])
    P, share = fx.node_power_rows(system, part)
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    sf = share_vector(shares, 'nu_sigma_f', G)
    phi0 = np.asarray(system.phi0, dtype=float).reshape(G, n)
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    pi0 = float(np.sum(nu[:, None]*phi0*dx[None, :]))
    E = np.zeros((nT, 2*nT))
    for i in range(n):
        j = part['node'][i]
        E[j, j] += float(np.sum(-beta_V*sf*nu*phi0[:, i]))*dx[i]/pi0
    T0, Gp, inlet = fx.thermal_matrix_rate(system, th, part, omega)
    S = T0-Gp@E-Gp@(P@R)
    noise_modes = [m for m in modes if isinstance(m, ns.Mode)]
    mr = ns.mode_responses(system, noise_modes, omega) if noise_modes else None
    dxs, XT, Xms = [], [], []
    k = 0
    for m in modes:
        if isinstance(m, ns.Mode):
            Xm = np.concatenate([mr['delta_phi'][k].ravel(), mr['delta_c'][k].ravel()])
            k += 1
            rhs = Gp@(P@Xm+fx.mode_direct_power(system, part, m, omega))
        else:
            Xm = np.zeros(N, dtype=complex)
            rhs = inlet.copy()
        theta = np.linalg.solve(S, rhs)
        dxs.append(Xm+R@theta)
        Xms.append(Xm)
        XT.append(np.abs(R)@np.abs(theta))
    return dict(dx=np.array(dxs), X_m=np.array(Xms), XT_theta=np.array(XT), S=S, R=R)
