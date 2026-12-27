"""Independent references for msrnoise.at_power.

Written from the specification (fixture AP-M, AP-D, the state definitions, and SS-1..SS-7), not from
msrnoise.at_power, which this module never imports. It holds:

* the specified fixture AP-M (a slab with 235U delayed neutrons; its numbers: L = 170.027 cm, D = 1 cm,
  nu_sigma_f = 1e-2 /cm, v = 1/(2.4e-4 x 1e-2) cm/s, u = L/8.46 cm/s, six
  families of 235U (DECAY_CONSTANTS, YIELDS) scaled to beta 6.66e-3,
  zero-flux faces, loop 16.73 s, return fraction 1, sigma_a scanned
  critical by noise_sim.flowing_system) and the thermal numbers (Wc =
  3.6e5 W/K, M_f = Wc x 8.46 s, M_g = 6.444e6 J/K, hA = 3.6e4 W/K,
  gamma = 0.934, production channels -8.712e-5 and -6.66e-5 /K, 8 MW);
* fv_state: the fixed point on the FV lambda mode
  (surrogate.lambda_mode on the per-cell cross sections), written here
  with its own node partition, cross-section law, power fractions and
  thermal field; it iterates on the node power fractions (not on the
  temperatures, as the stopping rule does), starting from the isothermal flux, and stops
  at the roundoff floor, so it is the converged fixed point itself;
* exact_nodes: the exact node-wise state of SS-4: one region per thermal
  node (nu_sigma_f,j = nu_ref (1 + a_s T_j + a_g Gamma_j), sigma_a held at
  the system's critical value), the common factor s of
  flowing.critical_nu_sigma_f (regions=), the node power fractions as
  exact integrals of the regions' static_reference_cell_averages on a mesh
  whose cells are the nodes, iterated to its own fixed point; the analog
  of k_hot/k_iso is s_iso/s;
* the steady thermal field and its balances in closed form.

Temperatures are differences from the reference temperature (K).
"""
from __future__ import annotations

import functools

import numpy as np

from msrnoise import flowing, noise_sim as ns
from msrnoise.mesh import Mesh1D, slab_1d
from msrnoise.surrogate import lambda_mode

# delayed neutrons of thermal fission of 235U, ENDF/B-VII.1 (neutron/U235.h5, MT 18): decay constants
# (1/s), and yields per fission at the first energy point
DECAY_CONSTANTS = (0.013335999999999999, 0.032739, 0.12077999999999998,
                   0.30278, 0.8494900000000001, 2.853)
YIELDS = (0.0005548697507304625, 0.002864066899610035, 0.0027342870801430616,
          0.006130497204574581, 0.002513417297012594, 0.001052861767929265)

# --- fixture AP-M (fixed design) -----------------------------
L_CM = 170.027
CORE_TRANSIT_S = 8.46
U_CM_S = L_CM/CORE_TRANSIT_S
D_CM = 1.0
NU_SIGMA_F = 1.0e-2
GEN_TIME_S = 2.4e-4
V_CM_S = 1.0/(GEN_TIME_S*NU_SIGMA_F)
BETA_TOTAL = 6.66e-3
LOOP_S = 16.73
RETURN_FRACTION = 1.0
WC = 3.6e+5                    # W/K
MF = WC*CORE_TRANSIT_S         # J/K (Wc = M_f u/L)
MG = 6.444e+6                  # J/K
HA = 3.6e+4                    # W/K
GAMMA = 0.934
ALPHA_S = -8.712e-5            # 1/K
ALPHA_G = -6.66e-5             # 1/K
P0_W = 8.0e+6
BAND = (1.0e-1, 1.0e+3)
# AP-D: feedback.density_channels(2.0e-4, {'sigma_a': 0.5, 'nu_sigma_f': 1.0})
BETA_V = 2.0e-4
SHARE_SA = 0.5
SHARE_NF = 1.0

# Exact values for four equal nodes at 8 MW: node salt temperatures
F9_EXACT_SALT_K = (3.245619, 11.058787, 18.914326, 22.222222)
F9_S_ISO_OVER_S_MINUS_1 = -3.463574366e-3


def precursors() -> list[dict]:
    """The six families of 235U, yields scaled to sum 6.66e-3."""
    lam = [float(v) for v in DECAY_CONSTANTS]
    y = np.asarray(YIELDS, dtype=float)
    beta = y*(BETA_TOTAL/y.sum())
    return [{'beta': float(b), 'lambda': lv} for b, lv in zip(beta, lam)]


def medium(D: float = D_CM) -> dict:
    return dict(D=float(D), v=V_CM_S, sigma_a=NU_SIGMA_F, nu_sigma_f=NU_SIGMA_F, u=U_CM_S)


def graded_mesh(n: int, ratio: float, length: float = L_CM) -> Mesh1D:
    w = ratio**np.arange(n, dtype=float)
    w = w*(length/w.sum())
    return Mesh1D(np.cumsum(w)-w/2, w, length)


@functools.lru_cache(maxsize=None)
def ap_m(n: int, loop: bool = True, D: float = D_CM, grading: float | None = None,
         return_fraction: float = RETURN_FRACTION):
    """The AP-M noise_sim system on n cells (uniform, or widths
    proportional to grading**i); loop=False: open inlet; return_fraction:
    the precursor return fraction of the loop (the specified AP-M: 1)."""
    mesh = slab_1d(L_CM, int(n)) if grading is None else graded_mesh(int(n), grading)
    return ns.flowing_system(mesh, medium(D), precursors(),
                             LOOP_S if loop else None, float(return_fraction),
                             verified_band_rad_s=BAND,
                             name=f'AP-M-{n}{"" if loop else "-open"}-r{return_fraction}',
                             left='zero_flux', right='zero_flux')


# --- partition and cross sections ----------------------------------------------------------

def node_of_cell(system, nodes) -> tuple[np.ndarray, np.ndarray]:
    """(node index per cell, node weight = node length / L): nodes 1,
    'cells' or edges in cm on cell faces."""
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    n = dx.size
    if nodes == 1:
        node = np.zeros(n, dtype=int)
    elif nodes == 'cells':
        node = np.arange(n)
    else:
        centers = np.cumsum(dx)-dx/2
        node = np.searchsorted(np.asarray(nodes, dtype=float)[1:-1], centers)
    m = int(node.max())+1
    lengths = np.array([dx[node == j].sum() for j in range(m)])
    return node, lengths/float(system.mesh.length)


def equal_edges(m: int) -> tuple:
    return tuple(float(v) for v in np.linspace(0.0, L_CM, m+1))


def production_derivatives(system, alpha_s=ALPHA_S, alpha_g=ALPHA_G):
    """(d_sigma_a, d_nu_sigma_f), (2, G) each: row 0 salt, row 1 graphite."""
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    return np.zeros((2, system.G)), np.array([alpha_s*nu, alpha_g*nu])


def density_derivatives(system, beta_v=BETA_V, share_sa=SHARE_SA, share_nf=SHARE_NF):
    """AP-D: dX = -beta_V s_X X dT (salt only)."""
    sa = np.asarray(system.group_values('sigma_a'), dtype=float)
    nf = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    z = np.zeros(system.G)
    return np.array([-beta_v*share_sa*sa, z]), np.array([-beta_v*share_nf*nf, z])


def cross_sections(system, node, T, Gm, d_sa, d_nf):
    """Cross sections per cell (G, n)."""
    sa0 = np.asarray(system.group_values('sigma_a'), dtype=float)
    nf0 = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    Tc, Gc = np.asarray(T)[node], np.asarray(Gm)[node]
    sa = sa0[:, None]+np.outer(d_sa[0], Tc)+np.outer(d_sa[1], Gc)
    nf = nf0[:, None]+np.outer(d_nf[0], Tc)+np.outer(d_nf[1], Gc)
    return sa, nf


# --- thermal field ------------------------------------------------------------------------

def thermal_field(p, *, P0, Wc, hA, gamma, w, rho=0.0, offset=0.0):
    """(T_in, T_j, Gamma_j) for node power fractions p: the salt
    rises by P0 p_j/Wc across node j (the node value is its outlet value);
    the graphite node j (heat capacity share w_j) sits (1 - gamma) P0 p_j
    /(w_j hA) above its salt; the inlet T_in = rho T_out + offset."""
    p = np.asarray(p, dtype=float)
    rise = P0*float(p.sum())/Wc
    # T_in = rho (T_in + rise) + offset
    t_in = (rho*rise+offset)/(1.0-rho)
    T = np.empty(p.size)
    t = t_in
    for j in range(p.size):
        t = t+P0*p[j]/Wc
        T[j] = t
    Gm = T+(1.0-gamma)*P0*p/(np.asarray(w)*hA) if hA > 0 else T.copy()
    return t_in, T, Gm


def _eigen(system, sa, nf):
    p = flowing._group_arrays(system.medium)
    scatter = np.asarray(p['scatter'], dtype=float)
    return lambda_mode(system.mesh, p['D'], p['v'], sa, nf, list(system.precursors),
                       u=p['u'], scatter=(scatter if np.any(scatter) else None),
                       chi_prompt=p['chi_prompt'], groups=int(p['G']),
                       left=system.faces[0], right=system.faces[1],
                       loop_time_s=system.loop_time_s,
                       return_fraction=(system.return_fraction
                                        if system.loop_time_s is not None else 1.0))


def fv_state(system, nodes, *, P0=P0_W, Wc=WC, hA=HA, gamma=GAMMA, rho=0.0, offset=0.0,
             derivs=None, max_iter=100) -> dict:
    """The fixed point on the FV lambda mode, iterated on the node
    power fractions from the isothermal flux to the roundoff floor (the
    change of p stops falling, or is exactly 0)."""
    d_sa, d_nf = derivs if derivs is not None else production_derivatives(system)
    node, w = node_of_cell(system, nodes)
    m = w.size
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    sa0 = np.asarray(system.group_values('sigma_a'), dtype=float)
    nf0 = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    n = dx.size
    iso = _eigen(system, np.repeat(sa0[:, None], n, axis=1), np.repeat(nf0[:, None], n, axis=1))
    k_iso = float(iso.k)

    def powers(nu_crit, phi):
        prod = (nu_crit*phi*dx[None, :]).sum(axis=0)
        return np.bincount(node, weights=prod, minlength=m)/prod.sum()

    p = powers(nf0[:, None]/k_iso, np.asarray(iso.phi0, dtype=float))
    prev = np.inf
    hist = []
    out = None
    for _ in range(max_iter):
        t_in, T, Gm = thermal_field(p, P0=P0, Wc=Wc, hA=hA, gamma=gamma, w=w, rho=rho,
                                    offset=offset)
        sa, nf = cross_sections(system, node, T, Gm, d_sa, d_nf)
        eig = _eigen(system, sa, nf)
        k = float(eig.k)
        phi = np.asarray(eig.phi0, dtype=float)
        p_new = powers(nf/k, phi)
        ch = float(np.abs(p_new-p).max())
        hist.append(ch)
        out = dict(k=k, k_iso=k_iso, phi0=phi, phi0_iso=np.asarray(iso.phi0, dtype=float),
                   sigma_a=sa, nu_sigma_f=nf, nu_crit=nf/k, p=p_new, node=node, w=w)
        p = p_new
        if ch == 0.0 or (len(hist) > 3 and ch >= hist[-2]):
            break
    else:
        raise AssertionError(f'fv_state did not reach its roundoff floor: {hist}')
    t_in, T, Gm = thermal_field(p, P0=P0, Wc=Wc, hA=hA, gamma=gamma, w=w, rho=rho,
                                offset=offset)
    out.update(inlet=t_in, T=T, G=Gm, history=hist)
    return out


# --- SS-4: the exact node-wise state ---------------------------------------------

def _region_media(sigma_a, nu_nodes, D=D_CM):
    base = medium(D)
    return [dict(base, sigma_a=float(sigma_a), nu_sigma_f=float(v)) for v in nu_nodes]


def exact_nodes(m: int, *, P0=P0_W, alpha_s=ALPHA_S, alpha_g=ALPHA_G, tol_K=1e-9,
                max_iter=40, system=None) -> dict:
    """The exact node-wise state with m equal nodes (open thermal inlet,
    zero offset): Picard on the exact references, one region per node,
    sigma_a held at the AP-M critical sigma_a (system: any AP-M system;
    its sigma_a comes from the same scan for every mesh)."""
    system = system if system is not None else ap_m(64)
    sig = float(np.asarray(system.medium['sigma_a']).ravel()[0])
    pre = precursors()
    edges = np.linspace(0.0, L_CM, m+1)
    w = np.diff(edges)/L_CM
    node_mesh = Mesh1D((edges[:-1]+edges[1:])/2, np.diff(edges), L_CM)
    root = dict(medium(), sigma_a=sig, nu_sigma_f=NU_SIGMA_F)
    kw = dict(left='zero_flux', right='zero_flux')

    def solve(T, Gm):
        nu = NU_SIGMA_F*(1.0+alpha_s*np.asarray(T)+alpha_g*np.asarray(Gm))
        regs0 = [dict(x0=float(edges[j]), x1=float(edges[j+1]), medium=md)
                 for j, md in enumerate(_region_media(sig, nu))]
        nu_root = flowing.critical_nu_sigma_f(root, pre, L_CM, LOOP_S, RETURN_FRACTION,
                                              regions=regs0, **kw)
        s = float(nu_root)/NU_SIGMA_F
        regs = [dict(x0=float(edges[j]), x1=float(edges[j+1]), medium=md)
                for j, md in enumerate(_region_media(sig, nu*s))]
        st = flowing.static_reference_cell_averages(
            dict(root, nu_sigma_f=float(nu_root)), pre, L_CM, LOOP_S, RETURN_FRACTION,
            node_mesh, sigma_a=sig, regions=regs, **kw)
        phi = np.real(np.asarray(st['phi0'], dtype=complex)).ravel()
        prod = nu*s*phi*np.diff(edges)
        return s, prod/prod.sum()

    s_iso, _ = solve(np.zeros(m), np.zeros(m))
    T = np.zeros(m)
    Gm = np.zeros(m)
    hist = []
    for _ in range(max_iter):
        s, p = solve(T, Gm)
        _, Tn, Gn = thermal_field(p, P0=P0, Wc=WC, hA=HA, gamma=GAMMA, w=w)
        ch = float(max(np.abs(Tn-T).max(), np.abs(Gn-Gm).max()))
        hist.append(ch)
        T, Gm = Tn, Gn
        if ch <= tol_K:
            break
    else:
        raise AssertionError(f'exact_nodes did not converge: {hist}')
    return dict(s=s, s_iso=s_iso, ratio=s_iso/s, p=p, T=T, G=Gm, history=hist, edges=edges)
