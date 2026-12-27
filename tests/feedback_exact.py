"""Independent references for msrnoise.feedback.

Written from the specification (the model definitions and the first-kernel criteria), not from
msrnoise.feedback, which this module never imports. It holds:

* the fixtures of the specification (tS, tN1, tN2, tZ, tO, the shipped C1-C4, the AP-toy values
  thermal values, the channel settings, the fixture modes and detectors);
* the point-kinetics reference, point kinetics with lumped feedback, solved in mpmath at 50 digits,
  and its production-form closed forms (PK-1, PK-2);
* the exact salt-temperature transport of the thermal rows' continuum (graphite
  eliminated, T' = -a(omega) T + beta(omega) pi(x)), as exact cell averages
  in mpmath (T-1), and the closed-form 2 x 2 transfer of one node (T-1,
  FX-1);
* the F6 loop algebra of FX-1 (open-loop columns from
  flowing.propagating_reference_cell_averages, the exact power functional,
  the one-node thermal transfer);
* route B of RT-1, assembled from noise_sim.mode_responses (one
  explicit-shape column per cell) and a thermal matrix written here from the thermal rows;
* route C of RT-1, the double-precision augmented system solved in 50-digit
  arithmetic (mpmath residuals, corrections from a LAPACK LU, iterated until
  the correction is below 1e-45 of the solution; certified by the 50-digit
  componentwise backward error);
* kappa_1 = ||A||_1 ||A^-1||_1 from the dense double-precision inverse, and
  the componentwise (Oettli-Prager) backward error.

Conventions: exp(+i omega t), s = i omega. A cross-section change dX
forces the noise_sim state through b = -(dA) x0, so the open-loop response
to the per-kelvin cross-section change of a channel is R_c = A^-1 b_c =
-X_T,c (the closed-loop system's X_T = A^-1 B_T, B_T theta = (dA/dtheta) x0 theta); hence
dx = X_m + sum_c R_c theta_c.
"""
from __future__ import annotations

import functools
from pathlib import Path

import mpmath
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import yaml
from scipy.sparse.linalg import splu

from msrnoise import config, flowing, noise_sim as ns, operators
from msrnoise.mesh import Mesh1D, slab_1d
from msrnoise.noise import frequency_grid

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT/'configs'/'materials'
CASES = ROOT/'configs'/'cases'
NOISE_CONFIGS = ROOT/'configs'/'noise'

EPS = 2.0**-52            # specified: eps = 2^-52
C_KAPPA = 10.0            # specified: C = 10 in every C kappa_1 eps rule
DPS = 50                  # specified: 50-digit solves
L_CM = 100.0

# The AP-toy values (E1 Table I in SI)
P0 = 8.0e+6               # W
WC = 3.6e+5               # W/K (dT_core = 22.222 K)
MG = 6.444e+6             # J/K
HA = 3.6e+4               # W/K
GAMMA = 0.934
ALPHA_S = -8.712e-5       # 1/K
ALPHA_G = -6.66e-5        # 1/K
MF_STAGNANT = 1.8e+6      # J/K
KS_STAGNANT = 3.6e+5      # W/K
# derivative form, absorption only, every group (1/(cm K))
A_S = 8.712e-7
A_G = 6.66e-7

CASE_NAMES = {'C1': 't1_infinite_medium_1g', 'C2': 't1_flowing_slab_1g',
              'C3': 't1_flowing_slab_2g', 'C4': 't1_loop_delay_1g'}
NOISE_CONFIG_NAMES = ('n1_stagnant_seed_1g', 'flowing_slab_1g_windows',
                      'flowing_slab_2g_groups')

# channel settings of the fixtures: (form, salt, graphite)
PROD_APTOY = ('production', ALPHA_S, ALPHA_G)
PROD_SALT = ('production', ALPHA_S, 0.0)
PROD_GRAPHITE = ('production', 0.0, ALPHA_G)
DERIV_ABS = ('derivative', A_S, A_G)
CHANNEL_SETTINGS = (PROD_APTOY, PROD_SALT, PROD_GRAPHITE, DERIV_ABS)


# ===========================================================================
# fixtures
# ===========================================================================

@functools.lru_cache(maxsize=None)
def material(name: str):
    d = yaml.safe_load((MATERIALS/f'{name}.yaml').read_text())
    return d['medium'], d['precursors']


def graded_mesh(n: int, ratio: float, length: float = L_CM) -> Mesh1D:
    """Widths proportional to ratio**i, scaled to the length."""
    w = ratio**np.arange(n, dtype=float)
    w = w*(length/w.sum())
    return Mesh1D(np.cumsum(w)-w/2, w, length)


def split_mesh(mesh: Mesh1D) -> Mesh1D:
    """Every cell halved (the refinement of a graded mesh)."""
    w = np.repeat(np.asarray(mesh.cell_widths)/2, 2)
    return Mesh1D(np.cumsum(w)-w/2, w, mesh.length)


@functools.lru_cache(maxsize=None)
def tS(mesh_key):
    """noise_sim.stagnant_system from msr_1g_baseline, 100 cm: mesh_key an
    int (uniform cells) or 'graded32' (widths proportional to 1.05^i)."""
    med, pre = material('msr_1g_baseline')
    mesh = graded_mesh(32, 1.05) if mesh_key == 'graded32' else slab_1d(L_CM, int(mesh_key))
    return ns.stagnant_system(mesh, med, pre, verified_band_rad_s=(1e-4, 1e3),
                              name=f'tS-{mesh_key}')


@functools.lru_cache(maxsize=None)
def flowing_fixture(key: str, n: int):
    """tN1, tN2 (loop 8 s, r = 1, reflecting), tZ (1-G, left zero_flux,
    right reflecting, loop 2 s, r = 0.9), tO (1-G open inlet), 100 cm."""
    mat, loop, r, faces = {'tN1': ('msr_1g_flowing', 8.0, 1.0, ('reflecting', 'reflecting')),
                           'tN2': ('msr_2g_flowing', 8.0, 1.0, ('reflecting', 'reflecting')),
                           'tZ': ('msr_1g_flowing', 2.0, 0.9, ('zero_flux', 'reflecting')),
                           'tO': ('msr_1g_flowing', None, 1.0, ('reflecting', 'reflecting'))}[key]
    med, pre = material(mat)
    return ns.flowing_system(slab_1d(L_CM, n), med, pre, loop, r,
                             verified_band_rad_s=(0.1, 1e3), name=f'{key}-{n}',
                             left=faces[0], right=faces[1])


@functools.lru_cache(maxsize=None)
def case(cid: str):
    """(system, case omega grid) of a shipped case C1-C4."""
    c = config.load_case(CASES/f'{CASE_NAMES[cid]}.yaml')
    return ns.system_from_case(c), frequency_grid(c['noise_case']['config']['frequency'])


def system_by_key(key):
    """'C1'..'C4', ('tS', mesh_key), ('tN1'|'tN2'|'tZ'|'tO', n)."""
    if isinstance(key, str):
        return case(key)[0]
    if key[0] == 'tS':
        return tS(key[1])
    return flowing_fixture(*key)


def thermal_params(system, r_T: float = 0.0) -> dict:
    """The AP-toy totals for a system (M_f = Wc L/u on a flowing system)."""
    if system.kind == 'stagnant':
        return dict(P0=P0, Mf=MF_STAGNANT, Mg=MG, hA=HA, gamma=GAMMA, r_T=r_T,
                    Ks=KS_STAGNANT, Wc=0.0)
    L, u = float(system.mesh.length), float(system.u)
    return dict(P0=P0, Mf=WC*L/u, Mg=MG, hA=HA, gamma=GAMMA, r_T=r_T, Ks=None, Wc=WC)


def channel_derivatives(system, channel) -> tuple[np.ndarray, np.ndarray]:
    """(dsigma_a, dnu_sigma_f) per kelvin, arrays (2, G): row 0 salt, row 1
    graphite."""
    form, cs, cg = channel
    G = system.G
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    if form == 'production':
        return np.zeros((2, G)), np.array([cs*nu, cg*nu])
    return np.array([np.full(G, cs), np.full(G, cg)]), np.zeros((2, G))


def all_groups(G: int):
    return tuple([1.0]*G)


def fixture_modes(system) -> list:
    """The specified noise_sim fixture modes (the inlet-temperature mode is
    added by the tests): uniform relative absorption (group 0), uniform
    relative fission (all groups), window [40, 60] cm absolute absorption,
    advected relative absorption (flowing only), uniform source (group 0)."""
    G = system.G
    modes = [ns.absorption_mode('abs_rel'),
             ns.fission_mode('fis_rel', groups=all_groups(G)),
             ns.absorption_mode('abs_win', ns.window(40.0, 60.0), unit='1/cm')]
    if system.kind == 'flowing':
        modes.append(ns.absorption_mode('abs_adv', ns.advected()))
    modes.append(ns.source_mode('src'))
    return modes


def fixture_detectors(system) -> list:
    """Uniform absolute per group, uniform own, window [75, 100] own, point
    50 cm own (own detectors weigh every group by 1)."""
    G = system.G
    dets = [ns.Detector(f'uni_abs_g{g}', groups=g) for g in range(G)]
    w = None if G == 1 else all_groups(G)
    dets += [ns.Detector('uni_own', groups=w, normalization='own'),
             ns.Detector('win_own', 'window', x_lo_cm=75.0, x_hi_cm=100.0, groups=w,
                         normalization='own'),
             ns.Detector('pt_own', 'point', x_cm=50.0, groups=w, normalization='own')]
    return dets


# ===========================================================================
# linear algebra
# ===========================================================================

def kappa_1(a) -> float:
    """||a||_1 ||a^-1||_1, the inverse dense in double precision."""
    a = sp.csc_matrix(a, dtype=complex)
    inv = splu(a).solve(np.eye(a.shape[0], dtype=complex))
    return float(np.asarray(abs(a).sum(axis=0)).max())*float(np.abs(inv).sum(axis=0).max())


def kappa_1_dense(a) -> float:
    a = np.asarray(a, dtype=complex)
    return float(np.abs(a).sum(axis=0).max())*float(np.abs(np.linalg.inv(a)).sum(axis=0).max())


def backward_error(a, x, b) -> float:
    """Componentwise (Oettli-Prager): max_i |b - a x|_i/(|a||x| + |b|)_i."""
    a = sp.csr_matrix(a)
    x, b = np.asarray(x), np.asarray(b)
    den = abs(a)@np.abs(x)+np.abs(b)
    res = np.abs(a@x-b)
    q = np.divide(res, den, out=np.zeros_like(res), where=den > 0)
    return float(q.max())


U_ROUND = 2.0**-53        # unit roundoff of IEEE double


def _gamma(k: int) -> float:
    return k*U_ROUND/(1-k*U_ROUND)


def backward_error_exact(a, x, b, n_state: int, *, dps: int = DPS) -> dict:
    """The componentwise (Oettli-Prager) backward error of the double vector x
    for the double system a x = b, evaluated exactly: q_i = |b - a x|_i /
    (|a||x| + |b|)_i (0 where the denominator is 0), the residual and the
    denominator summed in dps-digit arithmetic (mpmath.fdot) from the exact
    double entries. Returns the largest q over all rows ('all') and over the
    rows i >= n_state ('thermal'), and for each the rounding bound of the same
    measure evaluated in double precision: a row of k stored entries has
    |fl(q_i) - q_i| <= 4 gamma_{k+3} (1 + q_i), gamma_k = k u/(1 - k u), u =
    2^-53 (complex products and sums, Higham, Accuracy and Stability of
    Numerical Algorithms, 2nd ed., sections 3.1 and 3.6: a complex inner
    product of length k errs by at most sqrt(2) gamma_{k+2} |a|^T|x|; the
    denominator's relative error is at most gamma_{k+3}), and the largest of
    them bounds the difference of the maxima ('bound_all', 'bound_thermal')."""
    a = sp.csr_matrix(a, dtype=complex)
    x = np.asarray(x, dtype=complex)
    b = np.asarray(b, dtype=complex)
    n = a.shape[0]
    q = np.zeros(n)
    k = np.diff(a.indptr)
    with mpmath.workdps(dps):
        xm = [mpmath.mpc(complex(v)) for v in x]
        xa = [abs(v) for v in xm]
        for i in range(n):
            lo, hi = a.indptr[i], a.indptr[i+1]
            vals = [mpmath.mpc(complex(v)) for v in a.data[lo:hi]]
            cols = a.indices[lo:hi].tolist()
            bi = mpmath.mpc(complex(b[i]))
            res = abs(bi-mpmath.fdot(vals, [xm[j] for j in cols]))
            den = mpmath.fdot([abs(v) for v in vals], [xa[j] for j in cols])+abs(bi)
            if den != 0:
                q[i] = float(res/den)
            else:
                assert res == 0
    bound = np.array([4.0*_gamma(int(ki)+3) for ki in k])*(1.0+q)
    return dict(all=float(q.max()), thermal=float(q[n_state:].max()),
                bound_all=float(bound.max()), bound_thermal=float(bound[n_state:].max()),
                q=q, bound=bound)


def open_matrix(system, omega):
    """The open-loop matrix a noise_sim route factors at omega:
    operators.noise_operator_reduced (stagnant, precursors eliminated) or
    flowing.coupled_block."""
    if system.kind == 'stagnant':
        return operators.noise_operator_reduced(system.mesh, system.medium, system.precursors,
                                                omega)
    return flowing.coupled_block(system.mesh, system.medium, system.precursors, omega,
                                 system.loop_time_s, system.return_fraction,
                                 left=system.faces[0], right=system.faces[1])


def mp_solve(a, rhs, *, dps: int = DPS, target: float = 1e-45, max_iter: int = 60):
    """50-digit solution of the double-precision system a z = r for every row
    r of rhs (M, n): the entries of a and r are exact in mpmath; the
    residual r - a z is evaluated in dps-digit arithmetic (mpmath.fdot) and
    the correction solved with a LAPACK LU of a (double), until the
    correction is below target of the solution; then the componentwise
    backward error of the 50-digit residual must be <= 1e-40 (asserted).
    Returns (Z (M, n) complex, the mpmath solutions, the largest backward
    error)."""
    a = sp.csr_matrix(a, dtype=complex)
    n = a.shape[0]
    rhs = np.atleast_2d(np.asarray(rhs, dtype=complex))
    lu = sla.lu_factor(a.toarray())
    out, sols, worst = [], [], 0.0
    with mpmath.workdps(dps):
        rows = []
        for i in range(n):
            lo, hi = a.indptr[i], a.indptr[i+1]
            rows.append(([mpmath.mpc(complex(v)) for v in a.data[lo:hi]],
                         a.indices[lo:hi].tolist(),
                         [mpmath.mpf(abs(complex(v))) for v in a.data[lo:hi]]))
        for r in rhs:
            b = [mpmath.mpc(complex(v)) for v in r]
            x = [mpmath.mpc(complex(v)) for v in sla.lu_solve(lu, r)]
            for _ in range(max_iter):
                res = [b[i]-mpmath.fdot(rows[i][0], [x[j] for j in rows[i][1]])
                       for i in range(n)]
                d = sla.lu_solve(lu, np.array([complex(v) for v in res]))
                x = [x[i]+mpmath.mpc(complex(d[i])) for i in range(n)]
                xmax = max(abs(v) for v in x)
                if float(np.abs(d).max()) <= target*float(xmax):
                    break
            else:
                raise AssertionError('50-digit refinement did not converge')
            be = mpmath.mpf(0)
            for i in range(n):
                vals, cols, absv = rows[i]
                ri = abs(b[i]-mpmath.fdot(vals, [x[j] for j in cols]))
                den = mpmath.fdot(absv, [abs(x[j]) for j in cols])+abs(b[i])
                if den != 0:
                    be = max(be, ri/den)
                elif ri != 0:
                    be = mpmath.inf
            assert be <= mpmath.mpf('1e-40'), f'50-digit backward error {be}'
            worst = max(worst, float(be))
            sols.append(x)
            out.append(np.array([complex(v) for v in x]))
    return np.array(out), sols, worst


# ===========================================================================
# detector rows (written here: the functionals of the specified detectors)
# ===========================================================================

def detector_row(system, det) -> np.ndarray:
    """w (G n,) with K = w^T phi (phi group-major, as the noise_sim state):
    uniform: dx_i/L; window: cell overlap/total overlap; point: the cell
    containing x (an interior face: the cell on its right); times the
    detector's group weights; 'own' divided by y0 = w^T phi0."""
    mesh = system.mesh
    dx = np.asarray(mesh.cell_widths, dtype=float)
    faces = np.concatenate([[0.0], np.cumsum(dx)])
    n, G = mesh.n_cells, system.G
    if det.kind == 'uniform':
        f = dx/dx.sum()
    elif det.kind == 'window':
        ov = np.clip(np.minimum(faces[1:], det.x_hi_cm)-np.maximum(faces[:-1], det.x_lo_cm),
                     0.0, None)
        f = ov/ov.sum()
    else:
        f = np.zeros(n)
        k = int(np.searchsorted(faces[1:], det.x_cm+1e-12*mesh.length, side='right'))
        f[min(k, n-1)] = 1.0
    if det.groups is None:
        gw = np.ones(1)
    elif isinstance(det.groups, int):
        gw = np.zeros(G)
        gw[det.groups] = 1.0
    else:
        gw = np.asarray(det.groups, dtype=float)
    w = np.concatenate([gw[g]*f for g in range(G)])
    if det.normalization == 'own':
        w = w/float(w@np.asarray(system.phi0, dtype=float).ravel())
    return w


# ===========================================================================
# Point kinetics with lumped feedback (mpmath, 50 digits)
# ===========================================================================

def _mp(x):
    return mpmath.mpf(float(x))


def pk_lumped(omega, *, v, nu_sigma_f, precursors, th: dict, channel, mode: dict):
    """The point-kinetics reference for the stagnant uniform 1-G system at s = i omega, mpmath at 50
    digits. channel: (form, salt, graphite) (the channel forms: 'production' alphas in 1/K,
    'derivative' the absorption-only a_s, a_g in 1/(cm K)), or
    ('derivative4', a_s, a_g, f_s, f_g), the full derivative form in 1/(cm
    K): f = f_mode + (f_s T + f_g Gamma)/nu_sigma_f, a = a_mode + (a_s T +
    a_g Gamma)/nu_sigma_f (the point-kinetics derivative-form terms); mode: dict(a=a_mode,
    f=f_mode, q=q_src/(nu_sigma_f phi0)). Returns p, c (list), T, Gamma and
    the power fraction dP/P0 = p + f (mpmath numbers)."""
    with mpmath.workdps(DPS):
        s = mpmath.mpc(0, _mp(omega))
        nu = _mp(nu_sigma_f)
        lam_ = [_mp(p['lambda']) for p in precursors]
        bet = [_mp(p['beta']) for p in precursors]
        beta = mpmath.fsum(bet)
        Lam = 1/(_mp(v)*nu)
        form = channel[0]
        if form == 'production':
            _, cs, cg = channel
            fs, fg, as_, ag = _mp(cs), _mp(cg), mpmath.mpf(0), mpmath.mpf(0)
        elif form == 'derivative':   # absorption only: a = (a_s T + a_g Gamma)/nu
            _, cs, cg = channel
            fs, fg, as_, ag = mpmath.mpf(0), mpmath.mpf(0), _mp(cs)/nu, _mp(cg)/nu
        elif form == 'derivative4':
            _, a_s, a_g, f_s, f_g = channel
            fs, fg, as_, ag = _mp(f_s)/nu, _mp(f_g)/nu, _mp(a_s)/nu, _mp(a_g)/nu
        else:
            raise ValueError(form)
        P0_, Mf, Mg = _mp(th['P0']), _mp(th['Mf']), _mp(th['Mg'])
        hA, gam, Ks = _mp(th['hA']), _mp(th['gamma']), _mp(th['Ks'])
        am, fm, qm = _mp(mode.get('a', 0.0)), _mp(mode.get('f', 0.0)), _mp(mode.get('q', 0.0))
        C = len(precursors)
        m = 3+C
        A = mpmath.matrix(m, m)
        b = mpmath.matrix(m, 1)
        iT, iG = 1+C, 2+C
        # neutron row: (s Lam + beta) p - sum lam c + a_fb - (1-beta) f_fb = -a_m + (1-beta) f_m + q
        A[0, 0] = s*Lam+beta
        for i in range(C):
            A[0, 1+i] = -lam_[i]
        A[0, iT] = as_-(1-beta)*fs
        A[0, iG] = ag-(1-beta)*fg
        b[0] = -am+(1-beta)*fm+qm
        for i in range(C):
            A[1+i, 1+i] = lam_[i]+s
            A[1+i, 0] = -bet[i]
            A[1+i, iT] = -bet[i]*fs
            A[1+i, iG] = -bet[i]*fg
            b[1+i] = bet[i]*fm
        A[iT, iT] = Mf*s+Ks+hA-gam*P0_*fs
        A[iT, iG] = -hA-gam*P0_*fg
        A[iT, 0] = -gam*P0_
        b[iT] = gam*P0_*fm
        A[iG, iG] = Mg*s+hA-(1-gam)*P0_*fg
        A[iG, iT] = -hA-(1-gam)*P0_*fs
        A[iG, 0] = -(1-gam)*P0_
        b[iG] = (1-gam)*P0_*fm
        x = mpmath.lu_solve(A, b)
        p, T, Gm = x[0], x[iT], x[iG]
        f = fm+fs*T+fg*Gm
        return dict(p=p, c=[x[1+i] for i in range(C)], T=T, Gamma=Gm, power=p+f, f=f,
                    a=am+as_*T+ag*Gm)


def pk_closed_forms(omega, *, v, nu_sigma_f, precursors, th: dict, alpha_s, alpha_g):
    """The point-kinetics production-form closed forms: (p/a_mode, p/f_mode) =
    (-(1 - Q)/((1 - Q) D - N Q), N/((1 - Q) D - N Q))."""
    with mpmath.workdps(DPS):
        s = mpmath.mpc(0, _mp(omega))
        nu = _mp(nu_sigma_f)
        Lam = 1/(_mp(v)*nu)
        frac = mpmath.fsum(_mp(p['beta'])*s/(_mp(p['lambda'])+s) for p in precursors)
        D = s*Lam+frac
        N = 1-frac
        P0_, Mf, Mg = _mp(th['P0']), _mp(th['Mf']), _mp(th['Mg'])
        hA, gam, Ks = _mp(th['hA']), _mp(th['gamma']), _mp(th['Ks'])
        Mth = mpmath.matrix([[Mf*s+Ks+hA, -hA], [-hA, Mg*s+hA]])
        y = mpmath.lu_solve(Mth, mpmath.matrix([P0_*gam, P0_*(1-gam)]))
        Q = _mp(alpha_s)*y[0]+_mp(alpha_g)*y[1]
        den = (1-Q)*D-N*Q
        return -(1-Q)/den, N/den


def to_complex(x) -> complex:
    return complex(x)


# ===========================================================================
# node partitions (written here)
# ===========================================================================

def partition(mesh, nodes) -> dict:
    """node_of_cell, node lengths, weights w_j = l_j/L for nodes = 1 or
    'cells'."""
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    if nodes == 1:
        node = np.zeros(n, dtype=int)
    elif nodes == 'cells':
        node = np.arange(n)
    else:
        raise ValueError(nodes)
    nT = int(node.max())+1
    lengths = np.array([dx[node == j].sum() for j in range(nT)])
    return dict(node=node, n_nodes=nT, lengths=lengths, weights=lengths/float(mesh.length))


# ===========================================================================
# T-1: exact salt-temperature transport (graphite eliminated)
# ===========================================================================

POWER_SHAPES = ('uniform', 'linear', 'cosine')


def _shape_terms(shape: str, L):
    """pi(x) = sum c x^m exp(mu x): (c, m, mu) in mpmath; uniform 1/L,
    linear (1 + x/L)/L, cosine cos(pi x/L)/L."""
    if shape == 'uniform':
        return [(1/L, 0, mpmath.mpc(0))]
    if shape == 'linear':
        return [(1/L, 0, mpmath.mpc(0)), (1/L**2, 1, mpmath.mpc(0))]
    k = mpmath.mpc(0, mpmath.pi/L)
    return [(1/(2*L), 0, k), (1/(2*L), 0, -k)]


def node_power_fractions(edges, shape: str) -> np.ndarray:
    """Exact integrals of pi(x) over each cell (the prescribed node power
    fraction dP_j/P0 of a 'cells' partition)."""
    with mpmath.workdps(DPS):
        L = _mp(edges[-1])
        xs = [_mp(e) for e in edges]
        if shape == 'uniform':
            F = [x/L for x in xs]
        elif shape == 'linear':
            F = [(x+x**2/(2*L))/L for x in xs]
        else:
            F = [mpmath.sin(mpmath.pi*x/L)/mpmath.pi for x in xs]
        return np.array([float(F[i+1]-F[i]) for i in range(len(xs)-1)])


def _int_exp(mu, xa, xb):
    """int_xa^xb exp(mu x) dx."""
    if mu == 0:
        return xb-xa
    return (mpmath.exp(mu*xb)-mpmath.exp(mu*xa))/mu


def _int_x_exp(mu, xa, xb):
    """int_xa^xb x exp(mu x) dx."""
    if mu == 0:
        return (xb**2-xa**2)/2
    F = lambda x: mpmath.exp(mu*x)*(x/mu-1/mu**2)   # noqa: E731
    return F(xb)-F(xa)


def thermal_exact(edges, omega, th: dict, shape: str):
    """Exact cell averages of the salt temperature T(x) on the cells given
    by edges, for the continuum of the thermal rows (per length m_f = M_f/L, m_g =
    M_g/L, h = hA/L, flow Wc), driven by q(x) = P0 pi(x):

        m_f s T = gamma q - Wc T' - h (T - Gamma),   m_g s Gamma = (1 - gamma) q + h (T - Gamma)

    Gamma eliminated: T' = -a T + beta pi, a = (m_f s + h m_g s/(m_g s + h))/Wc,
    beta = P0 (gamma + h (1 - gamma)/(m_g s + h))/Wc. T(x) = T(0) e^{-a x} +
    Pp(x), Pp the particular solution with Pp(0) = 0. Returns (hom (n,), part
    (n,), Pp(L), e^{-a L}, graphite factors (g_q, g_T): Gamma_j = g_q
    pibar_j + g_T Tbar_j) as complex; the inlet T(0) = H T(L) gives T(0) =
    H Pp(L)/(1 - H e^{-a L})."""
    with mpmath.workdps(DPS):
        L = _mp(edges[-1])
        s = mpmath.mpc(0, _mp(omega))
        mf, mg, h = _mp(th['Mf'])/L, _mp(th['Mg'])/L, _mp(th['hA'])/L
        Wc, gam, P0_ = _mp(th['Wc']), _mp(th['gamma']), _mp(th['P0'])
        a = (mf*s+h*mg*s/(mg*s+h))/Wc
        beta = P0_*(gam+h*(1-gam)/(mg*s+h))/Wc
        xs = [_mp(e) for e in edges]
        terms = _shape_terms(shape, L)
        hom, part = [], []
        ema = [mpmath.exp(-a*x) for x in xs]
        for i in range(len(xs)-1):
            xa, xb = xs[i], xs[i+1]
            l = xb-xa
            hom.append((ema[i]-ema[i+1])/a/l)
            acc = mpmath.mpc(0)
            for c, m, mu in terms:
                kap = a+mu
                if m == 0:
                    # (e^{mu x} - e^{-a x})/kap
                    acc += c*(_int_exp(mu, xa, xb)-(ema[i]-ema[i+1])/a)/kap
                else:
                    # (x/kap - 1/kap^2) e^{mu x} + e^{-a x}/kap^2
                    acc += c*(_int_x_exp(mu, xa, xb)/kap-_int_exp(mu, xa, xb)/kap**2
                              + (ema[i]-ema[i+1])/a/kap**2)
            part.append(beta*acc/l)
        PL = mpmath.mpc(0)
        for c, m, mu in terms:
            kap = a+mu
            if m == 0:
                PL += c*(mpmath.exp(mu*L)-ema[-1])/kap
            else:
                PL += c*((L/kap-1/kap**2)*mpmath.exp(mu*L)+ema[-1]/kap**2)
        PL = beta*PL
        g_q = P0_*(1-gam)/(mg*s+h)
        g_T = h/(mg*s+h)
        return (np.array([complex(v) for v in hom]), np.array([complex(v) for v in part]),
                complex(PL), complex(ema[-1]), complex(g_q), complex(g_T))


def thermal_exact_averages(pieces, H: complex, pibar: np.ndarray):
    """(Tbar, Gammabar) from thermal_exact's pieces and the inlet factor H
    (0 for an open inlet, r_T exp(-i omega tau_L) on a loop); pibar the cell
    averages of pi."""
    hom, part, PL, emL, g_q, g_T = pieces
    T0 = H*PL/(1-H*emL)
    T = T0*hom+part
    return T, g_q*pibar+g_T*T


def one_node_transfer(omega, th: dict, *, flowing: bool, H: complex = 0.0,
                      e_s: float = 0.0, e_g: float = 0.0):
    """Closed-form 2 x 2 transfer of one node (mpmath): the salt and
    graphite responses (T, Gamma) to a unit node power fraction and to a
    unit inlet temperature, energy form

        (M_f s + Wc (1 - H) + hA - gamma P0 e_s) T - (hA + gamma P0 e_g) Gamma
            = gamma P0 p + Wc dT_in
        -(hA + (1 - gamma) P0 e_s) T + (M_g s + hA - (1 - gamma) P0 e_g) Gamma
            = (1 - gamma) P0 p

    (stagnant: Wc (1 - H) -> K_s); e_s, e_g the direct feedback power
    fraction per kelvin of the node. Returns ((T_p, G_p), (T_in, G_in))."""
    with mpmath.workdps(DPS):
        s = mpmath.mpc(0, _mp(omega))
        P0_, Mf, Mg = _mp(th['P0']), _mp(th['Mf']), _mp(th['Mg'])
        hA, gam = _mp(th['hA']), _mp(th['gamma'])
        es, eg = _mp(e_s), _mp(e_g)
        if flowing:
            out = _mp(th['Wc'])*(1-mpmath.mpc(complex(H)))
            win = _mp(th['Wc'])
        else:
            out, win = _mp(th['Ks']), mpmath.mpf(0)
        a11 = Mf*s+out+hA-gam*P0_*es
        a12 = -hA-gam*P0_*eg
        a21 = -hA-(1-gam)*P0_*es
        a22 = Mg*s+hA-(1-gam)*P0_*eg
        det = a11*a22-a12*a21

        def solve(r1, r2):
            return complex((r1*a22-a12*r2)/det), complex((a11*r2-a21*r1)/det)
        return solve(gam*P0_, (1-gam)*P0_), solve(win, mpmath.mpf(0))


# ===========================================================================
# FX-1: the exact loop algebra on F6 columns (nodes = 1)
# ===========================================================================

@functools.lru_cache(maxsize=None)
def f6_response(key, omega: float, kind: str):
    """F6 (flowing.propagating_reference_cell_averages, k = 0, the system's
    critical sigma_a supplied, its faces and loop) for the forcing kind
    'sa0' (sigma_a 1/cm in group 0), 'sa_all' (sigma_a 1/cm in every group)
    or 'nu_all' (nu_sigma_f,g = the group's own nu_sigma_f: a unit relative
    fission change). Returns (phi (G, n) complex, error_estimate)."""
    system = system_by_key(key)
    G = system.G
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    if kind == 'sa0':
        forcing = {'sigma_a': [1.0]+[0.0]*(G-1)} if G > 1 else {'sigma_a': 1.0}
    elif kind == 'sa_all':
        forcing = {'sigma_a': [1.0]*G} if G > 1 else {'sigma_a': 1.0}
    else:
        forcing = {'nu_sigma_f': nu.tolist()} if G > 1 else {'nu_sigma_f': float(nu[0])}
    out = flowing.propagating_reference_cell_averages(
        system.medium, system.precursors, system.mesh, omega, system.loop_time_s,
        system.return_fraction, forcing, k=0.0, sigma_a=system.medium['sigma_a'],
        left=system.faces[0], right=system.faces[1])
    phi = np.asarray(out['phi'], dtype=complex).reshape(G, system.n)
    return phi, float(out['error_estimate'])


def fx1_exact(key, omega: float, channel, r_T: float, mode: str, H=None, *,
              power_factor=None):
    """The exact closed-loop kernel of FX-1 at nodes = 1: K_ex (G,) on the
    uniform absolute detectors of every group, with the open-loop K_m (G,),
    the channel terms K_T,j theta_j (2, G), theta, est and the cancellation
    ratio R_c (G,). mode: 'abs' (absorption 1/cm group 0), 'fis' (relative
    fission all groups), 'inlet'. H (plant return, PL-4): the loop return in place
    of r_T exp(-i omega tau_L) (the plant's H_T(omega)); None keeps FX-1's.
    power_factor (decay heat, DH-1): the deposited share of the
    node power, a(s) = 1 - f s/(lambda + s) for one fixed decay-heat family
    (complex); it multiplies every power term of the thermal rows (the
    feedback's own and the mode's), never the inlet term; None: FX-1's."""
    system = system_by_key(key)
    G, n = system.G, system.n
    th = thermal_params(system, r_T)
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    L = float(system.mesh.length)
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    form, cs, cg = channel
    used = []

    def col(kind):
        phi, est = f6_response(key, float(omega), kind)
        used.append(est)
        return phi
    zero = np.zeros((G, n), dtype=complex)
    R_m = {'abs': lambda: col('sa0'), 'fis': lambda: col('nu_all'), 'inlet': lambda: zero}[mode]()
    unit = col('nu_all') if form == 'production' else col('sa_all')
    R_c = [cs*unit, cg*unit]
    # exact power functional (unit production: Pi0 = 1)
    def power(phi):
        return complex(np.sum(nu[:, None]*phi*dx[None, :]))
    e_s, e_g = (cs, cg) if form == 'production' else (0.0, 0.0)
    dm = 1.0 if mode == 'fis' else 0.0
    loop = system.loop_time_s is not None
    if H is None:
        H = r_T*np.exp(-1j*omega*system.loop_time_s) if loop else 0.0
    with mpmath.workdps(DPS):
        s = mpmath.mpc(0, _mp(omega))
        P0_, Mf, Mg, hA, gam = (_mp(th[k]) for k in ('P0', 'Mf', 'Mg', 'hA', 'gamma'))
        Wc = _mp(th['Wc'])
        pr = [mpmath.mpc(power(R_c[0])), mpmath.mpc(power(R_c[1]))]
        es, eg = _mp(e_s), _mp(e_g)
        Hm = mpmath.mpc(complex(H))
        if power_factor is not None:            # DH-1: deposited share of the power
            P0_ = P0_*mpmath.mpc(complex(power_factor))
        a11 = Mf*s+Wc*(1-Hm)+hA-gam*P0_*(pr[0]+es)
        a12 = -hA-gam*P0_*(pr[1]+eg)
        a21 = -hA-(1-gam)*P0_*(pr[0]+es)
        a22 = Mg*s+hA-(1-gam)*P0_*(pr[1]+eg)
        pm = mpmath.mpc(power(R_m))+_mp(dm)
        r1 = gam*P0_*pm+(Wc if mode == 'inlet' else 0)
        r2 = (1-gam)*P0_*pm
        det = a11*a22-a12*a21
        T = (r1*a22-a12*r2)/det
        Gm = (a11*r2-a21*r1)/det
        theta = np.array([complex(T), complex(Gm)])
    det_avg = lambda phi: (phi*dx[None, :]).sum(axis=1)/L      # noqa: E731
    K_m = det_avg(R_m)
    K_T = np.array([det_avg(R_c[0])*theta[0], det_avg(R_c[1])*theta[1]])
    K = K_m+K_T.sum(axis=0)
    R = (np.abs(K_m)+np.abs(K_T).sum(axis=0))/np.abs(K)
    return dict(K=K, K_m=K_m, K_T=K_T, theta=theta, est=max(used), R_c=R)


# ===========================================================================
# Route B (assembled here) and the thermal matrix of the thermal rows
# ===========================================================================

def thermal_matrix_rate(system, th: dict, part: dict, omega: float, H=None):
    """The thermal rows' rows in rate form (each salt row divided by w_j M_f, each
    graphite row by w_j M_g), unknowns (T_0..T_{n_T-1}, Gamma_0..): returns
    (T0 (2 n_T, 2 n_T) without the power terms, Gpow (2 n_T, n_T) the rate
    per unit node power fraction, inlet (2 n_T,) the rate per kelvin of
    inlet temperature). H (plant return, PL-5): the loop return in place of
    r_T exp(-i omega tau_L); None keeps the thermal rows'."""
    nT, w = part['n_nodes'], part['weights']
    s = 1j*omega
    Mf, Mg, hA, gam, p0 = th['Mf'], th['Mg'], th['hA'], th['gamma'], th['P0']
    T0 = np.zeros((2*nT, 2*nT), dtype=complex)
    Gp = np.zeros((2*nT, nT))
    inlet = np.zeros(2*nT, dtype=complex)
    for j in range(nT):
        cap_f, cap_g = w[j]*Mf, w[j]*Mg
        if system.kind == 'flowing':
            T0[j, j] = s+(th['Wc']+w[j]*hA)/cap_f
            if j > 0:
                T0[j, j-1] = -th['Wc']/cap_f
        else:
            T0[j, j] = s+(w[j]*th['Ks']+w[j]*hA)/cap_f
        T0[j, nT+j] = -w[j]*hA/cap_f
        T0[nT+j, nT+j] = s+w[j]*hA/cap_g
        T0[nT+j, j] = -w[j]*hA/cap_g
        Gp[j, j] = gam*p0/cap_f
        Gp[nT+j, j] = (1-gam)*p0/cap_g
    if system.kind == 'flowing':
        cap0 = w[0]*Mf
        if system.loop_time_s is not None:
            if H is None:
                H = th['r_T']*np.exp(-1j*omega*system.loop_time_s)
            T0[0, nT-1] += -th['Wc']*H/cap0
        inlet[0] = th['Wc']/cap0
    return T0, Gp, inlet


def node_power_rows(system, part: dict) -> tuple[np.ndarray, np.ndarray]:
    """(P (n_T, N): dP_j/P0 per unit dx, phi entries only; Pi_j/Pi0 the node
    share of the steady production)."""
    G, n, C = system.G, system.n, system.C
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    phi0 = np.asarray(system.phi0, dtype=float)
    pi0 = float(np.sum(nu[:, None]*phi0*dx[None, :]))
    P = np.zeros((part['n_nodes'], n*(G+C)))
    share = np.zeros(part['n_nodes'])
    for g in range(G):
        for i in range(n):
            j = part['node'][i]
            P[j, g*n+i] = nu[g]*dx[i]/pi0
            share[j] += nu[g]*phi0[g, i]*dx[i]/pi0
    return P, share


def mode_direct_power(system, part: dict, mode, omega) -> np.ndarray:
    """dm_j: the direct power fraction of a mode's fission terms per node."""
    out = np.zeros(part['n_nodes'], dtype=complex)
    if not isinstance(mode, ns.Mode):
        return out
    G, n = system.G, system.n
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    nu = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    phi0 = np.asarray(system.phi0, dtype=float)
    pi0 = float(np.sum(nu[:, None]*phi0*dx[None, :]))
    for t in mode.terms:
        if t.kind != 'fission':
            continue
        if isinstance(t.groups, int):
            gw = np.zeros(G)
            gw[t.groups] = 1.0
        else:
            gw = np.asarray(t.groups, dtype=float)
        scale = nu if t.unit == 'relative' else np.ones(G)
        shp = t.shape.cell_values(system, omega)
        for i in range(n):
            out[part['node'][i]] += sum(t.coefficient*gw[g]*scale[g]*phi0[g, i]
                                        for g in range(G))*shp[i]*dx[i]/pi0
    return out


def per_cell_columns(system, omega: float, kind: str) -> np.ndarray:
    """Open-loop responses (n, N) to a unit per-cell change, one explicit
    shape per cell through noise_sim.mode_responses: kind 'nu' (relative
    nu_sigma_f in every group) or 'sa' (sigma_a 1/cm in every group)."""
    G, n = system.G, system.n
    modes = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        if kind == 'nu':
            modes.append(ns.fission_mode(f'c{i}', ns.explicit(e), groups=all_groups(G)))
        else:
            modes.append(ns.absorption_mode(f'c{i}', ns.explicit(e), groups=all_groups(G),
                                            unit='1/cm'))
    r = ns.mode_responses(system, modes, omega)
    return np.concatenate([r['delta_phi'].reshape(n, -1), r['delta_c'].reshape(n, -1)], axis=1)


def route_b(system, th: dict, channel, nodes, modes, omega: float, H=None, *,
            power_factor=None) -> dict:
    """Route B assembled here: X_m from noise_sim.mode_responses (zero
    for the inlet mode, given as the string 'inlet'), the channel columns
    R_c (N, n_T) from one explicit-shape column per cell, the rate-form
    thermal matrix written here, S = T0 - Gpow E - Gpow P R (dense, the
    direct feedback power E included), theta = S^-1 (Gpow (P X_m + dm) +
    inlet), dx = X_m + R theta. Returns dx (M, N), theta (M, 2 n_T), X_m,
    the absolute channel term |R||theta| (M, N), S. H: the loop return
    passed to thermal_matrix_rate (plant return; None: r_T exp(-i omega tau_L)).
    power_factor (decay heat, DH-1): the node power input Gpow
    multiplied by it (one fixed decay-heat family: 1 - f s/(lambda + s));
    a pair (salt, graphite) multiplies the salt rows and the graphite rows
    separately (a family whose salt share differs from gamma:
    heat_fixed_split); None leaves Gpow as the thermal rows writes it."""
    part = partition(system.mesh, nodes)
    nT = part['n_nodes']
    G, n, C = system.G, system.n, system.C
    N = n*(G+C)
    form, cs, cg = channel
    cols = per_cell_columns(system, omega, 'nu' if form == 'production' else 'sa')
    R = np.zeros((N, 2*nT), dtype=complex)
    for i in range(n):
        j = part['node'][i]
        R[:, j] += cs*cols[i]
        R[:, nT+j] += cg*cols[i]
    P, share = node_power_rows(system, part)
    E = np.zeros((nT, 2*nT))
    if form == 'production':
        for j in range(nT):
            E[j, j] = cs*share[j]
            E[j, nT+j] = cg*share[j]
    T0, Gp, inlet = thermal_matrix_rate(system, th, part, omega, H)
    if isinstance(power_factor, tuple):          # decay heat: salt and graphite rows apart
        Gp = Gp.astype(complex)
        Gp[:nT] *= complex(power_factor[0])
        Gp[nT:] *= complex(power_factor[1])
    elif power_factor is not None:               # DH-1: deposited share of the power
        Gp = Gp*complex(power_factor)
    S = T0-Gp@E-Gp@(P@R)
    noise_modes = [m for m in modes if isinstance(m, ns.Mode)]
    mr = ns.mode_responses(system, noise_modes, omega) if noise_modes else None
    dxs, thetas, Xms, XT = [], [], [], []
    k = 0
    for m in modes:
        if isinstance(m, ns.Mode):
            Xm = np.concatenate([mr['delta_phi'][k].ravel(), mr['delta_c'][k].ravel()])
            k += 1
            rhs = Gp@(P@Xm+mode_direct_power(system, part, m, omega))
        else:
            Xm = np.zeros(N, dtype=complex)
            rhs = inlet.copy()
        theta = np.linalg.solve(S, rhs)
        dxs.append(Xm+R@theta)
        thetas.append(theta)
        Xms.append(Xm)
        XT.append(np.abs(R)@np.abs(theta))
    return dict(dx=np.array(dxs), theta=np.array(thetas), X_m=np.array(Xms),
                XT_theta=np.array(XT), S=S, R=R, part=part)


# ===========================================================================
# The plant return H_T(omega), written from the specification
# ===========================================================================
#
# Unknowns (core-outlet deviation 1, s = i omega): primary lumps F1, F2, tube
# Th, secondary lumps S1, S2, radiator coolant lumps R1, R2, radiator metal
# ThR. Each fluid row below is the specified rate-form row multiplied by the
# lump's residence (tank form: residence times the rate form), the metal
# rows are the specified, unchanged:
#
#   (1 + s t11 + hA11/Wc) F1 - (hA11/Wc) Th = exp(-s d1)/(1 + s tau_m)
#   (1 + s t12) F2 - (1 - hA12/Wc) F1 - (hA12/Wc) Th = 0
#   (MC_T s + hA11 + hA12 + hA21 + hA22) Th - (hA11 + hA12) F1 - (hA21 + hA22) S1 = 0
#   (1 + s t21 + hA21/W2) S1 - (hA21/W2) Th - exp(-s d4) R2 = 0
#   (1 + s t22) S2 - (1 - hA22/W2) S1 - (hA22/W2) Th = 0
#   (1 + s tr1 + hAr1/W2) R1 - (hAr1/W2) ThR - exp(-s d3) S2 = 0
#   (1 + s tr2) R2 - (1 - hAr2/W2) R1 - (hAr2/W2) ThR = 0
#   (MC_R s + hAr1 + hAr2 + hA_air (1 - q)) ThR - (hAr1 + hAr2) R1 = 0,
#       q = 1/(1 + 2 W_air/hA_air)
#   H_T = exp(-s d2) F2

PLANT_UNKNOWNS = ('F1', 'F2', 'Th', 'S1', 'S2', 'R1', 'R2', 'ThR')
#: the field names of the specified plant-return list (feedback.PlantReturn's keywords)
PLANT_FIELDS = ('mixing_s', 'hot_leg_delay_s', 'cold_leg_delay_s', 'hx_primary_residence_s',
                'hx_primary_hA_W_per_K', 'hx_metal_capacity_J_per_K',
                'hx_secondary_hA_W_per_K', 'hx_secondary_residence_s',
                'secondary_capacity_rate_W_per_K', 'secondary_hot_delay_s',
                'secondary_cold_delay_s', 'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K',
                'rad_metal_capacity_J_per_K', 'rad_air_hA_W_per_K', 'air_capacity_rate_W_per_K')
#: H_T(0) of tP: the exact rational DC solve (plant_dc_exact) gives 121/133
TP_H0 = (121, 133)


def plant_tP(tau_L: float, Wc: float = WC) -> dict:
    """The specified toy plant tP (set by hand, not MSRE data) for a loop time
    tau_L (s) and a core heat-capacity rate Wc (W/K), as PlantReturn
    keywords. Its primary transit tau_m + d1 + t11 + t12 + d2 is
    (0.12 + 0.225 + 0.07 + 0.07 + 0.515) tau_L = tau_L."""
    t = float(tau_L)
    return dict(mixing_s=0.12*t, hot_leg_delay_s=0.225*t, cold_leg_delay_s=0.515*t,
                hx_primary_residence_s=(0.07*t, 0.07*t),
                hx_primary_hA_W_per_K=(0.5*Wc, 0.5*Wc),
                hx_metal_capacity_J_per_K=0.5*Wc*1.0,
                hx_secondary_hA_W_per_K=(0.4*Wc, 0.4*Wc),
                hx_secondary_residence_s=(0.06*t, 0.06*t),
                secondary_capacity_rate_W_per_K=0.6*Wc,
                secondary_hot_delay_s=0.3*t, secondary_cold_delay_s=0.5*t,
                rad_coolant_residence_s=(0.2*t, 0.2*t),
                rad_coolant_hA_W_per_K=(0.3*Wc, 0.3*Wc),
                rad_metal_capacity_J_per_K=0.3*Wc*1.0,
                rad_air_hA_W_per_K=0.2*Wc, air_capacity_rate_W_per_K=0.3*Wc)


def _plant_rows(p: dict, s, Wc, mp: bool):
    """The tank-form rows of the comment above: ({row: {unknown: coef}},
    {row: right side}); s, Wc and every value exact mpmath numbers when mp,
    else Python floats/complex."""
    cv = (lambda x: mpmath.mpf(float(x))) if mp else float     # noqa: E731
    ex = mpmath.exp if mp else (lambda z: complex(np.exp(z)))  # noqa: E731
    tm, d1 = cv(p['mixing_s']), cv(p['hot_leg_delay_s'])
    t11, t12 = (cv(v) for v in p['hx_primary_residence_s'])
    h11, h12 = (cv(v) for v in p['hx_primary_hA_W_per_K'])
    mct = cv(p['hx_metal_capacity_J_per_K'])
    h21, h22 = (cv(v) for v in p['hx_secondary_hA_W_per_K'])
    t21, t22 = (cv(v) for v in p['hx_secondary_residence_s'])
    W2 = cv(p['secondary_capacity_rate_W_per_K'])
    d3, d4 = cv(p['secondary_hot_delay_s']), cv(p['secondary_cold_delay_s'])
    tr1, tr2 = (cv(v) for v in p['rad_coolant_residence_s'])
    hr1, hr2 = (cv(v) for v in p['rad_coolant_hA_W_per_K'])
    mcr, hair = cv(p['rad_metal_capacity_J_per_K']), cv(p['rad_air_hA_W_per_K'])
    wair = cv(p['air_capacity_rate_W_per_K'])
    one_minus_q = (2*wair/hair)/(1+2*wair/hair) if hair != 0 else 1      # 1 - q
    rows = {
        'F1': {'F1': 1+s*t11+h11/Wc, 'Th': -h11/Wc},
        'F2': {'F2': 1+s*t12, 'F1': -(1-h12/Wc), 'Th': -h12/Wc},
        'Th': {'Th': mct*s+h11+h12+h21+h22, 'F1': -(h11+h12), 'S1': -(h21+h22)},
        'S1': {'S1': 1+s*t21+h21/W2, 'Th': -h21/W2, 'R2': -ex(-s*d4)},
        'S2': {'S2': 1+s*t22, 'S1': -(1-h22/W2), 'Th': -h22/W2},
        'R1': {'R1': 1+s*tr1+hr1/W2, 'ThR': -hr1/W2, 'S2': -ex(-s*d3)},
        'R2': {'R2': 1+s*tr2, 'R1': -(1-hr2/W2), 'ThR': -hr2/W2},
        'ThR': {'ThR': mcr*s+hr1+hr2+hair*one_minus_q, 'R1': -(hr1+hr2)},
    }
    rhs = {k: 0 for k in rows}
    rhs['F1'] = ex(-s*d1)/(1+s*tm)
    return rows, rhs


def plant_reference(p: dict, omega: float, Wc: float, keep=PLANT_UNKNOWNS,
                    *, dps: int = DPS) -> dict:
    """50-digit solve of the plant return (tank form) at omega for the PlantReturn
    keywords p and Wc: every lump (complex) and H_T = exp(-i omega d2) F2.
    keep: the unknowns solved (default all eight). A smaller set must be
    closed (no kept row has a nonzero coefficient on a dropped unknown;
    asserted); the dropped lumps are not driven and returned as 0. Used
    where the full system is singular (a decoupled lump without heat
    removal at DC)."""
    with mpmath.workdps(dps):
        s = mpmath.mpc(0, mpmath.mpf(float(omega)))
        rows, rhs = _plant_rows(p, s, mpmath.mpf(float(Wc)), True)
        keep = tuple(keep)
        for r in keep:
            for c, v in rows[r].items():
                assert c in keep or v == 0, f'kept row {r} couples to dropped {c}'
        A = mpmath.matrix(len(keep), len(keep))
        b = mpmath.matrix(len(keep), 1)
        for i, r in enumerate(keep):
            for c, v in rows[r].items():
                if c in keep:
                    A[i, keep.index(c)] += v
            b[i] = rhs[r]
        x = mpmath.lu_solve(A, b)
        out = {k: 0j for k in PLANT_UNKNOWNS}
        for i, r in enumerate(keep):
            out[r] = complex(x[i])
        H = mpmath.exp(-s*mpmath.mpf(float(p['cold_leg_delay_s'])))*x[keep.index('F2')]
        out['H_T'] = complex(H)
    return out


def plant_closed_form(p: dict, omega: float, *, dps: int = DPS) -> complex:
    """PL-2: with every hA zero (or hA11 = hA12 = 0: the primary decoupled
    from the tube), H_T = exp(-s (d1 + d2))/((1 + s tau_m)(1 + s t11)(1 + s
    t12)) at 50 digits."""
    with mpmath.workdps(dps):
        s = mpmath.mpc(0, mpmath.mpf(float(omega)))
        f = lambda k: mpmath.mpf(float(p[k]))                       # noqa: E731
        t11, t12 = (mpmath.mpf(float(v)) for v in p['hx_primary_residence_s'])
        H = (mpmath.exp(-s*(f('hot_leg_delay_s')+f('cold_leg_delay_s')))
             / ((1+s*f('mixing_s'))*(1+s*t11)*(1+s*t12)))
        return complex(H)


def plant_dc_exact(p_ratio: dict):
    """The DC rows of the plant return in exact rational arithmetic (fractions.Fraction),
    every conductance and capacity rate given in units of Wc (residences and
    delays drop out at s = 0): returns {lump: Fraction} with H_T(0) = F2."""
    from fractions import Fraction as Fr
    g = {k: (tuple(Fr(v) for v in val) if isinstance(val, tuple) else Fr(val))
         for k, val in p_ratio.items()}
    h11, h12 = g['hx_primary_hA_W_per_K']
    h21, h22 = g['hx_secondary_hA_W_per_K']
    hr1, hr2 = g['rad_coolant_hA_W_per_K']
    W2, hair, wair = (g['secondary_capacity_rate_W_per_K'], g['rad_air_hA_W_per_K'],
                      g['air_capacity_rate_W_per_K'])
    q = 1/(1+2*wair/hair) if hair != 0 else Fr(0)
    rows = {'F1': {'F1': 1+h11, 'Th': -h11},
            'F2': {'F2': Fr(1), 'F1': -(1-h12), 'Th': -h12},
            'Th': {'Th': h11+h12+h21+h22, 'F1': -(h11+h12), 'S1': -(h21+h22)},
            'S1': {'S1': 1+h21/W2, 'Th': -h21/W2, 'R2': Fr(-1)},
            'S2': {'S2': Fr(1), 'S1': -(1-h22/W2), 'Th': -h22/W2},
            'R1': {'R1': 1+hr1/W2, 'ThR': -hr1/W2, 'S2': Fr(-1)},
            'R2': {'R2': Fr(1), 'R1': -(1-hr2/W2), 'ThR': -hr2/W2},
            'ThR': {'ThR': hr1+hr2+hair*(1-q), 'R1': -(hr1+hr2)}}
    names = list(PLANT_UNKNOWNS)
    M = [[rows[r].get(c, Fr(0)) for c in names]+[Fr(1) if r == 'F1' else Fr(0)]
         for r in names]
    n = len(names)
    for c in range(n):                       # Gauss-Jordan, exact
        piv = next(k for k in range(c, n) if M[k][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        for k in range(n):
            if k != c and M[k][c] != 0:
                f = M[k][c]/M[c][c]
                M[k] = [x-f*y for x, y in zip(M[k], M[c])]
    return {names[k]: M[k][n]/M[k][k] for k in range(n)}


# ===========================================================================
# Decay-heat families, written from the specification
# ===========================================================================
#
# Family k with decay constant lambda and power fraction f; h the stored heat
# per unit P0 (J/cm per W of fission power), s = i omega, a = lambda + s:
#
#   salt:  u h' + a h = q(x),  h(0) = H h(L),  H = r exp(-a tau_L) (open: 0)
#   fixed: a h = q(x)
#
# q the family's production f pi (per cm). For a linear q = alpha + beta x
# the particular solution is h_p = (alpha + beta x)/a - beta u/a^2, so
# h = h_p + (h(0) - h_p(0)) E(x), E = exp(-a x/u), and the loop condition
# gives h(0) = H (h_p(L) - h_p(0) E_L)/(1 - H E_L). The deposited power is
# lambda int h; at DC the outlet carries u h(L), of which (1 - exp(-lambda
# tau_L)) decays in the loop and exp(-lambda tau_L) (1 - r) is discharged.


def heat_fixed_factor(f: float, lam: float, omega: float) -> complex:
    """The deposited share of the node power with one fixed family:
    (1 - f) + f lambda/(lambda + s) = 1 - f s/(lambda + s)."""
    s = 1j*float(omega)
    return complex(1.0-f*s/(lam+s))


def heat_fixed_split(fams, gamma: float, omega: float) -> tuple:
    """(salt, graphite) factors of the thermal rows node power input with fixed
    families (f, lambda, gamma_k) (gamma_k None: gamma), relative to the thermal rows'
    gamma and 1 - gamma: salt [gamma (1 - f_d) + sum gamma_k f lambda/(lambda
    + s)]/gamma, graphite [(1 - gamma)(1 - f_d) + sum (1 - gamma_k) f
    lambda/(lambda + s)]/(1 - gamma)."""
    s = 1j*float(omega)
    fd = sum(f for f, _, _ in fams)
    salt = gamma*(1.0-fd)
    graph = (1.0-gamma)*(1.0-fd)
    for f, lam, gk in fams:
        g = gamma if gk is None else gk
        d = f*lam/(lam+s)
        salt += g*d
        graph += (1.0-g)*d
    return complex(salt/gamma), complex(graph/(1.0-gamma))


def heat_salt_field(edges, u: float, lam: float, omega: float, alpha, beta, *,
                    loop_s, r: float, dps: int = 40) -> dict:
    """The exact salt-carried field of a linear production q = alpha + beta x
    (per cm; complex allowed) on cells with the given edges (cm), in mpmath:
    cell averages (n,), h(0), h(L), and int_0^L h dx."""
    with mpmath.workdps(dps):
        s = mpmath.mpc(0, _mp(omega))
        a = _mp(lam)+s
        U = _mp(u)
        al, be = mpmath.mpc(complex(alpha)), mpmath.mpc(complex(beta))
        e = [_mp(v) for v in edges]
        L = e[-1]-e[0]

        def hp(x):
            return (al+be*x)/a-be*U/a**2

        def int_hp(xa, xb):
            return (al*(xb-xa)+be*(xb**2-xa**2)/2)/a-be*U/a**2*(xb-xa)
        EL = mpmath.exp(-a*L/U)
        H = (mpmath.mpf(0) if loop_s is None else
             _mp(r)*mpmath.exp(-a*_mp(loop_s)))
        h0 = H*(hp(L)-hp(0)*EL)/(1-H*EL)
        c0 = h0-hp(0)

        def int_h(xa, xb):
            return int_hp(xa, xb)+c0*(U/a)*(mpmath.exp(-a*xa/U)-mpmath.exp(-a*xb/U))
        avg = [int_h(e[i], e[i+1])/(e[i+1]-e[i]) for i in range(len(e)-1)]
        hL = hp(L)+c0*EL
        tot = int_h(e[0], e[-1])
        return dict(cell_average=np.array([complex(v) for v in avg]), h0=complex(h0),
                    hL=complex(hL), integral=complex(tot))


def heat_steady_uniform(L: float, u: float, lam: float, f: float, *, loop_s, r: float,
                        dps: int = 40) -> dict:
    """DC fractions of one salt family under a uniform production f/L:
    core c = lambda int h, loop l = u h(L) (1 - exp(-lambda tau_L)),
    discharged d = u h(L) exp(-lambda tau_L) (1 - r); open inlet: l = 0,
    d = u h(L) (all outlet heat leaves)."""
    fld = heat_salt_field([0.0, L], u, lam, 0.0, f/L, 0.0, loop_s=loop_s, r=r, dps=dps)
    with mpmath.workdps(dps):
        lamm, U = _mp(lam), _mp(u)
        hL = mpmath.mpc(fld['hL']).real
        c = lamm*mpmath.mpc(fld['integral']).real
        if loop_s is None:
            l, d = mpmath.mpf(0), U*hL
        else:
            dec = mpmath.exp(-lamm*_mp(loop_s))
            l, d = U*hL*(1-dec), U*hL*dec*(1-_mp(r))
        return dict(core=float(c), loop=float(l), discharged=float(d), outlet=float(U*hL))
