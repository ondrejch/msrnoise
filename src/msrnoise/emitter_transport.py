"""Salt-carried emitter transport.

The field N of an emitter family (decay constant lambda, return fraction r)
made at a prescribed production P(x) in a 1-D noise system and carried by the
salt at speed u, at one angular frequency omega >= 0 (harmonic exp(+i omega
t)): (lambda + i omega) N + u dN/dx = P in a flowing system, with the inlet
value H e_out, H = r exp(-(lambda + i omega) tau_L) for a loop of transit
time tau_L (0 for an open inlet); N = P/(lambda + i omega) in a stagnant
one. Three transports: 'plug_linear' (the default; the exact cell transfer
of a linearly reconstructed production, solved by the cancellation-free
cyclic recursion ``_Cyclic``), 'plug' (the exact transfer of a cellwise
constant production) and 'upwind' (the precursors' first-order rows,
:func:`msrnoise.transport.precursor_operator`).

Public names: :class:`EmitterFamily`, :func:`emitter_response`,
:func:`slope_operator`, ``TRANSPORTS`` and ``PLUG_KINDS``; ``_Block`` (one
emitter's rows at one omega) is the building block of the kernels that carry
salt-borne emitters, the decay-heat families of :mod:`msrnoise.decay_heat`
among them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import noise_sim
from . import transport as ptransport
from .mesh import Mesh1D

TRANSPORTS = ('plug_linear', 'plug', 'upwind')
PLUG_KINDS = ('plug_linear', 'plug')

_PHI_SERIES_RADIUS = 1.0        # |z| below which phi1 and phi2 use their series
_PHI_TERMS = 24                 # |z|^24/26! < 3e-27 on |z| < 1


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _name(v, what: str) -> str:
    if not isinstance(v, str) or not v:
        raise ValueError(f'{what} must be a nonempty string')
    return v


def _real(v, what: str) -> float:
    if isinstance(v, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f'{what} must be a real number, got {v!r}')
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a real number, got {v!r}') from None
    if not np.isfinite(f):
        raise ValueError(f'{what} must be finite, got {v!r}')
    return f


def _positive(v, what: str) -> float:
    f = _real(v, what)
    if not f > 0:
        raise ValueError(f'{what} must be > 0, got {v!r}')
    return f


def _array(v, what: str, *, nonnegative: bool, ndim=None) -> np.ndarray:
    a = np.asarray(v)
    if np.iscomplexobj(a) or a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise ValueError(f'{what} must be real numbers')
    a = np.array(a, dtype=float)
    if ndim is not None and a.ndim not in ((ndim,) if isinstance(ndim, int) else ndim):
        raise ValueError(f'{what} must be a {ndim}-D array, got shape {a.shape}')
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f'{what} must be nonempty and finite')
    if nonnegative and np.any(a < 0):
        raise ValueError(f'{what} must be nonnegative')
    a.setflags(write=False)
    return a


def _per(a: np.ndarray | None, n: int, default: float, what: str) -> np.ndarray:
    """A stored scalar or 1-D array as one value per item (n,)."""
    if a is None:
        return np.full(n, default)
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f'{what} has {a.size} values for {n} (one per item, or a scalar)')
    return np.array(a, dtype=float)


def _series(z: np.ndarray, first: int) -> np.ndarray:
    """sum_{j >= 0} (-z)^j/(j + first)! by Horner."""
    c = [1.0/math.factorial(j+first) for j in range(_PHI_TERMS+1)]
    t = -z
    acc = np.full(z.shape, c[-1], dtype=complex)
    for cj in reversed(c[:-1]):
        acc = acc*t+cj
    return acc


def _phi1(z) -> np.ndarray:
    """phi1(z) = (1 - e^-z)/z (Re z >= 0), its series where |z| < 1."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < _PHI_SERIES_RADIUS
    out[small] = _series(z[small], 1)
    zb = z[~small]
    out[~small] = -np.expm1(-zb)/zb
    return out


def _phi2(z) -> np.ndarray:
    """phi2(z) = (z - 1 + e^-z)/z^2 = (1 - phi1(z))/z (Re z >= 0), its series
    where |z| < 1."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < _PHI_SERIES_RADIUS
    out[small] = _series(z[small], 2)
    zb = z[~small]
    out[~small] = (1.0+np.expm1(-zb)/zb)/zb
    return out


_CHI_SERIES_RADIUS = 2.0        # |z| below which chi1 and chi2 use their series
_CHI_TERMS = 34                 # 2^34 34/(2 36!) < 3e-32
_CHI_COEF = {1: [-j/(2.0*math.factorial(j+2)) for j in range(_CHI_TERMS+1)],
             2: [-(j+1)/(2.0*math.factorial(j+3)) for j in range(_CHI_TERMS+1)]}


def _chi(z, m: int) -> np.ndarray:
    """chi1(z) = phi2 - phi1/2 = sum_j -(j/2) (-z)^j/(j+2)! (O(z): z/12) and
    chi2(z) = phi3 - phi2/2 = sum_j -((j+1)/2) (-z)^j/(j+3)! (-1/12 at 0),
    phi_m(z) = sum_j (-z)^j/(j+m)!: the linear-production terms of the
    'plug_linear' transfer; series by Horner where |z| < 2, else from phi1,
    phi2 and phi3 = (1/2 - phi2)/z."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < _CHI_SERIES_RADIUS
    c = _CHI_COEF[m]
    zs = z[small]
    acc = np.full(zs.shape, c[-1], dtype=complex)
    for cj in reversed(c[:-1]):
        acc = acc*(-zs)+cj
    out[small] = acc
    zb = z[~small]
    p1, p2 = _phi1(zb), _phi2(zb)
    out[~small] = p2-0.5*p1 if m == 1 else (0.5-p2)/zb-0.5*p2
    return out


def slope_operator(mesh: Mesh1D):
    """R (n, n) sparse csr: the cell slopes s = R Pbar of the 'plug_linear'
    reconstruction, central (Pbar_{i+1} - Pbar_{i-1})/(x_{i+1} - x_{i-1})
    inside, one-sided in the end cells, zero for one cell."""
    n = mesh.n_cells
    x = mesh.cell_centers
    if n == 1:
        return sp.csr_matrix((1, 1))
    rows, cols, vals = [], [], []
    for i in range(n):
        lo, hi = (0, 1) if i == 0 else (n-2, n-1) if i == n-1 else (i-1, i+1)
        d = 1.0/(x[hi]-x[lo])
        rows += [i, i]
        cols += [lo, hi]
        vals += [-d, d]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


@dataclass(frozen=True, eq=False)
class EmitterFamily:
    """An emitter family carried by the salt: decay constant decay_per_s
    (> 0); per_fission Yf and per_capture Yc (G,) (or scalars, every group),
    atoms made per fission / capture in group h (real, signed allowed: the
    exponential terms of a decay chain); photons (B,) photons per decay in
    each bin (>= 0); return_fraction r in [0, 1] (flowing systems only;
    None: the system's)."""
    name: str
    decay_per_s: float
    per_fission: object
    per_capture: object
    photons: np.ndarray
    return_fraction: float | None = None

    def __post_init__(self):
        _name(self.name, 'emitter family name')
        object.__setattr__(self, 'decay_per_s',
                           _positive(self.decay_per_s, f'family {self.name!r} decay_per_s'))
        for key in ('per_fission', 'per_capture'):
            object.__setattr__(self, key, _array(getattr(self, key), f'family {self.name!r} {key}',
                                                 nonnegative=False, ndim=(0, 1)))
        object.__setattr__(self, 'photons', _array(self.photons, f'family {self.name!r} photons',
                                                   nonnegative=True, ndim=1))
        if self.return_fraction is not None:
            r = _real(self.return_fraction, f'family {self.name!r} return_fraction')
            if not 0 <= r <= 1:
                raise ValueError(f'family {self.name!r} return_fraction must lie in [0, 1]')
            object.__setattr__(self, 'return_fraction', r)

    def yields(self, G: int) -> tuple[np.ndarray, np.ndarray]:
        """(Yf (G,), Yc (G,))."""
        return (_per(self.per_fission, G, 0.0, f'family {self.name!r} per_fission'),
                _per(self.per_capture, G, 0.0, f'family {self.name!r} per_capture'))

    def describe(self) -> dict:
        return dict(name=self.name, decay_per_s=self.decay_per_s,
                    half_life_s=math.log(2.0)/self.decay_per_s,
                    per_fission=self.per_fission.tolist(), per_capture=self.per_capture.tolist(),
                    photons=self.photons.tolist(), return_fraction=self.return_fraction)


def _check_system(system) -> None:
    if not isinstance(system, noise_sim.NoiseSystem):
        raise ValueError('system must be a noise_sim.NoiseSystem')


# ---------------------------------------------------------------------------
# emitter transport
# ---------------------------------------------------------------------------

def _return_fraction(system: noise_sim.NoiseSystem, family: EmitterFamily | None) -> float:
    r = None if family is None else family.return_fraction
    if system.kind != 'flowing':
        if r is not None:
            raise ValueError(f'family {family.name!r}: a return fraction is set on a '
                             'stagnant system (no loop)')
        return 1.0
    return system.return_fraction if r is None else r


class _Block:
    """One emitter's rows at one omega: op e = forcing(P); Nbar =
    cell_average(e, P). 'plug': forcing tau phi1 P, Nbar = phi1 e_{i-1} +
    tau phi2 P; 'plug_linear': plus the linear-production terms tau dx chi1
    s and tau dx chi2 s, s = R P (slope_operator); 'upwind' and stagnant:
    forcing P, Nbar = e."""

    def __init__(self, system: noise_sim.NoiseSystem, decay: float, r: float, w: float,
                 scheme: str):
        n = system.n
        self.kind = 'stagnant' if system.kind != 'flowing' else scheme
        self.decay = decay
        a = decay+1j*w
        self.a = a
        self.R = None
        if self.kind == 'stagnant':
            self.H = 0j
            self.op = sp.diags([np.full(n, a)], [0], shape=(n, n), format='csc')
            self.scale = np.ones(n)
            return
        mesh, u = system.mesh, system.u
        tl = system.loop_time_s
        self.r, self.tl = r, tl
        self.H = 0j if tl is None else complex(ptransport.loop_transfer(w, decay, tl, r))
        if self.kind == 'upwind':
            self.op = ptransport.precursor_operator(mesh, u, decay, w, tl, r)
            self.scale = np.ones(n)
            return
        dx = mesh.cell_widths
        tau = dx/u
        z = a*dx/u
        self.tau = tau
        self.p1 = _phi1(z)
        self.p2 = _phi2(z)
        T = np.exp(-z)
        rows = list(range(n))+list(range(1, n))
        cols = list(range(n))+list(range(n-1))
        vals = [1.0+0j]*n+list(-T[1:])
        if self.H != 0:
            rows.append(0)
            cols.append(n-1)
            vals.append(-T[0]*self.H)
        self.op = sp.csc_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(n, n))
        self.scale = tau*self.p1
        if self.kind == 'plug_linear':
            self.R = slope_operator(mesh)
            self.lin_s = tau*dx*_chi(z, 1)
            self.lin_q = tau*dx*_chi(z, 2)
            self.T = T

    def solver(self):
        """An object with solve(b, trans='N' | 'T') for the rows op: splu(op)
        for 'plug', 'upwind' and stagnant rows (plain LU
        solves); the cancellation-free cyclic recursion _Cyclic for
        'plug_linear'."""
        return _Cyclic(self) if self.kind == 'plug_linear' else splu(self.op)

    @property
    def avg_p(self) -> np.ndarray | None:
        """Coefficient of the cell production in Nbar ('plug', 'plug_linear')."""
        return self.tau*self.p2 if self.kind in PLUG_KINDS else None

    def forcing(self, P: np.ndarray) -> np.ndarray:
        """The right-hand side of the rows, op e = forcing(P), P (n,) or (n, k)."""
        sc = self.scale if P.ndim == 1 else self.scale[:, None]
        if self.R is None:
            return sc*P
        ls = self.lin_s if P.ndim == 1 else self.lin_s[:, None]
        return sc*P+ls*(self.R@P)

    def forcing_matrix(self):
        """forcing as a sparse (n, n) matrix (the coupling block per unit q)."""
        if self.R is None:
            return sp.diags([self.scale], [0], format='csr')
        return (sp.diags([self.scale], [0])+sp.diags([self.lin_s], [0])@self.R).tocsr()

    def cell_average(self, e: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Nbar from the unknowns e (n, ...) and the production P (n, ...)."""
        if self.kind not in PLUG_KINDS:
            return e
        prev = np.empty_like(e)
        prev[1:] = e[:-1]
        prev[0] = self.H*e[-1]
        ap, p1 = self.avg_p, self.p1
        if e.ndim > 1:
            ap, p1 = ap[:, None], p1[:, None]
        if self.R is None:
            return ap*P+p1*prev
        lq = self.lin_q if e.ndim == 1 else self.lin_q[:, None]
        return ap*P+lq*(self.R@P)+p1*prev

    def row_x(self, g: np.ndarray) -> np.ndarray | None:
        """The coefficient of the cell production in sum_i g_i Nbar_i (plug
        kinds; None otherwise)."""
        if self.kind not in PLUG_KINDS:
            return None
        if self.R is None:
            return g*self.avg_p
        return g*self.avg_p+self.R.T@(g*self.lin_q)

    def row_e(self, g: np.ndarray) -> np.ndarray:
        """rho on e of the functional sum_i g_i Nbar_i."""
        if self.kind not in PLUG_KINDS:
            return np.asarray(g, dtype=complex)
        v = g*self.p1
        out = np.zeros(g.shape, dtype=complex)
        out[:-1] = v[1:]
        out[-1] += self.H*v[0]
        return out


class _Cyclic:
    """Exact solves of the plug rows e_i - T_i e_{i-1} = f_i, e_{-1} = H
    e_{n-1}, and of their transpose, by recursion with a cancellation-free
    loop return: e = e^p + P_i e_{-1},
    e^p the open-inlet recursion, P_i = prod_{j <= i} T_j (the rounded T_i),
    e_{-1} = H e^p_{n-1}/den, den = 1 - r exp(-a (tau_L + sum tau)) = (1 - r) - r
    expm1(-a (tau_L + sum tau)). splu of the cyclic rows forms den from n
    rounded factors T_i (absolute error ~ n eps; 6.5e-13 relative at lambda
    T = 9.0e-3 on 128 cells, 4.4e-12 on 1024).

    The running sum of the tau_i carries a rounding error (none where the
    tau_i are short binary numbers) that 1/den amplifies near a harmonic of
    the circuit for a long-lived family. Where |a| |error|/|den| exceeds
    CLOSURE_RTOL, den takes the correctly rounded sum (math.fsum); elsewhere
    the running sum stays, so stored results keep their last bits."""

    CLOSURE_RTOL = 1e-9

    def __init__(self, blk: '_Block'):
        self.T = blk.T
        tau = blk.tau
        a = blk.a
        total = float(np.cumsum(tau)[-1])
        # prefix and suffix products of the rounded T_i themselves, so that the
        # forward and the transposed solve stay consistent (an exp of the
        # cumulated sums carries a phase error ~ |a| L/u eps, which a
        # cancelling outlet amplifies); only den uses the exact sum
        self.P = np.cumprod(self.T)                                    # prod_{j <= i} T_j
        self.Q = np.append(np.cumprod(self.T[::-1])[::-1][1:], 1.0)  # prod_{j > i} T_j
        self.closed = blk.tl is not None and blk.H != 0
        if self.closed:
            self.H = blk.H
            self.den = (1.0-blk.r)-blk.r*np.expm1(-a*(blk.tl+total))
            exact = math.fsum(tau.tolist())
            if abs(a)*abs(exact-total) > self.CLOSURE_RTOL*abs(self.den):
                self.den = (1.0-blk.r)-blk.r*np.expm1(-a*(blk.tl+exact))

    def solve(self, b, trans: str = 'N') -> np.ndarray:
        b = np.asarray(b, dtype=complex)
        one = b.ndim == 1
        f = b[:, None] if one else b
        n = f.shape[0]
        T = self.T
        y = np.empty(f.shape, dtype=complex)
        if trans == 'N':
            acc = np.zeros(f.shape[1], dtype=complex)
            for i in range(n):
                acc = T[i]*acc+f[i]
                y[i] = acc
            if self.closed:
                y = y+self.P[:, None]*(self.H*y[-1]/self.den)[None, :]
        else:
            acc = np.zeros(f.shape[1], dtype=complex)
            y[-1] = 0.0
            for i in range(n-2, -1, -1):
                acc = f[i]+T[i+1]*acc
                y[i] = acc
            s_ = f[-1].copy()
            if self.closed:
                s_ = (f[-1]+T[0]*self.H*y[0])/self.den
            y = y+self.Q[:, None]*s_[None, :]
        return y[:, 0] if one else y


def emitter_response(system: noise_sim.NoiseSystem, family: EmitterFamily, production,
                     omega: float, *, transport: str = 'plug_linear') -> dict:
    """The emitter field of a prescribed production (n,) (atoms cm^-3 s^-1,
    real or complex, given as cell averages: constant in each cell for
    'plug', linearly reconstructed for 'plug_linear') at omega >= 0:
    cell_average Nbar (n,), inlet (the inlet value H e_out; None on a
    stagnant system), outlet (plug kinds: the outlet edge e_{n-1}; 'upwind':
    the last cell average; None stagnant), edges (plug kinds: the outlet-edge
    values e_i; 'upwind': the donor-cell face values = the cell averages;
    None stagnant), operator (the emitter rows, sparse: 'upwind' is
    transport.precursor_operator(mesh, u, lambda, omega, tau_L, r) itself)
    and transport. 'upwind' solves with transport.solve_precursor; 'plug'
    with one splu of its rows; 'plug_linear' with the cancellation-free
    cyclic recursion _Cyclic; stagnant Nbar = P/(lambda + i
    omega)."""
    noise_sim.refuse_cell_system(system, 'gamma_noise.emitter_response')
    _check_system(system)
    if not isinstance(family, EmitterFamily):
        raise ValueError('family must be an EmitterFamily')
    if transport not in TRANSPORTS:
        raise ValueError(f'transport must be one of {TRANSPORTS}, got {transport!r}')
    w = _real(omega, 'omega')
    if w < 0:
        raise ValueError('omega must be >= 0')
    r = _return_fraction(system, family)
    P = np.asarray(production)
    P = np.array(P, dtype=complex)
    if P.shape != (system.n,) or not np.all(np.isfinite(P)):
        raise ValueError(f'production must be finite with one value per cell ({system.n})')
    lam = family.decay_per_s
    blk = _Block(system, lam, r, w, transport)
    out = dict(transport=transport, operator=blk.op)
    if blk.kind == 'stagnant':
        out.update(cell_average=P/(lam+1j*w), inlet=None, outlet=None, edges=None)
        return out
    if blk.kind == 'upwind':
        nbar = ptransport.solve_precursor(system.mesh, system.u, lam, w, P,
                                          system.loop_time_s, r)
        out.update(cell_average=nbar, outlet=nbar[-1], inlet=blk.H*nbar[-1],
                   edges=nbar.copy())
        return out
    e = blk.solver().solve(blk.forcing(P))
    out.update(cell_average=blk.cell_average(e, P), outlet=e[-1], inlet=blk.H*e[-1],
               edges=e)
    return out
