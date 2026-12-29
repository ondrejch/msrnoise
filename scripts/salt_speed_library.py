"""The model and the fit of scripts/salt_speed_model.py: cylinder, detectors, response to moving bubbles, posterior.

Bubbles that move upward with speed u make the pattern ``exp(-i omega z/u)``; ``m(omega, u)`` is the response of the
detectors to it. With source level S and detector noise ``S_e`` the Fourier coefficients of a record have the covariance
``S m m^H + diag(S_e)``. The fit assumes one speed, with flat priors of ln u and ln S on fixed ranges. Units: cm, s, and
rad/s; time convention: exp(+i omega t).
"""
from __future__ import annotations

import math
import sys

import numpy as np
import scipy.optimize
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline, PchipInterpolator

from msrnoise import modal, noise_field, synthesis
from msrnoise.mesh import slab_1d

disk_speed = sys.modules[__name__]             # this module, for functions with an argument named like a function

# ---- the cylinder, its detectors and channels, the records, and the ranges of the fit ----
MEDIA_KEYS, MEDIA_IDS = ('1g', '2g'), {'1g': 'msr_1g_flowing', '2g': 'msr_2g_flowing'}      # one and two groups
RADIUS_CM, HEIGHT_CM = 75.0, 100.0
LOOP_TIME_S, RETURN_FRACTION = 8.0, 1.0        # of the fuel outside the cylinder
VERIFIED_BAND_RAD_S, FACES = (0.1, 1.0e+3), ('zero_flux', 'zero_flux')
MODELS, MODEL_CELLS = ('fit', 'data'), {'fit': 1024, 'data': 2048}
N_AZIMUTH, N_AXIAL, STANDOFF_CM = 8, 6, 30.0
N_DETECTORS = N_AZIMUTH*N_AXIAL
EXCORE_WEIGHTS = {'1g': None, '2g': (1.0, 0.0)}             # the detectors see the fast flux only
CHANNELS = ((67.5, 0.0, 1.0), (60.0, 135.0, 1.0), (37.5, 270.0, 1.0))   # place of the axis (cm, degrees), radius (cm)
CHANNEL_NAMES, N_CHANNELS = ('C1', 'C2', 'C3'), 3
VOID_TERMS = dict(c_f=0.0, c_r=0.0)            # bubbles change only the absorption
FS_HZ, N_SAMPLES, BIN_RANGE = 500.0, 2**18, (9, 2285)       # record; first and last frequency used
N_BLOCKS = 20                                  # bands, with these numbers of frequencies
BLOCK_L = (1, 3, 5, 5, 8, 10, 14, 18, 24, 32, 43, 57, 76, 102, 135, 181, 241, 321, 429, 572)
OMEGA_REF_RAD_S, U_REF_CM_S, S_REF_IN, NOISE_EPS = 0.3, 20.0, 1.0, 1.0e-2     # the noise is 1 % of the power there
U_BOUNDS_CM_S, S_BOUNDS = (10.0, 40.0), (0.1, 10.0)
LNU_LO, LNU_HI = math.log(U_BOUNDS_CM_S[0]), math.log(U_BOUNDS_CM_S[1])
LNS_LO, LNS_HI = math.log(S_BOUNDS[0]), math.log(S_BOUNDS[1])
U_PANELS, S_PANELS, REFINED_U_PANELS, REFINED_S_PANELS, NODES_PER_PANEL = 1388, 924, 2776, 1848, 4
COVERAGE_LEVEL = 0.9

# ---- kernels, tables, and integration ----
LOW_PAIRS = 40                                 # modes calculated at 286 frequencies, the others at 20
LOW_FIRST_BIN, LOW_RAW_MAX, LOW_COUNT = 8, 1.5, 286
LOW_CHAIN = (0.098, 0.03, 0.02, 27.5)          # start, least step, relative step, end (rad/s)
U_NODES, S_NODES = 192, 32                     # Chebyshev nodes in 1/u and in ln S
TABLE_U = {'fit': (10.0, 40.0), 'data': (10.0, 60.0)}       # cm/s; the second bubble class reaches 60
_ROWS, _GRID_ROWS, SPLIT_NODES = 32, 256, 4
FINE_PANELS, FINE_SPLIT = 100, 8               # the last panels in ln u, each cut in 8
END_PANELS = 4                                 # panels at each end that are halved, so many times:
HALVINGS_U_LOW, HALVINGS_U_HIGH, HALVINGS_S = 17, 14, 20
LAYER_STEP_U, LAYER_STEP_S, LAYER_REACH, LAYER_MAX = 2.0e-5, 1.0e-4, 30.0, 1.0e-2


# ---- cylinder and detectors ----
def _medium_key(medium_key: str) -> str:
    if medium_key not in MEDIA_KEYS:
        raise ValueError(f'medium_key must be one of {MEDIA_KEYS}, got {medium_key!r}')
    return medium_key


def _model(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f'model must be one of {MODELS}, got {model!r}')
    return model


def media(medium_key: str) -> tuple:
    """Material data and precursor families of one or two neutron groups."""
    spec = noise_field.C8_MEDIA[MEDIA_IDS[_medium_key(medium_key)]]
    return dict(spec['medium']), [dict(p) for p in spec['precursors']]


def make_disk(medium_key: str, model: str, n_cells: int | None = None) -> 'modal.DiskSystem':
    """The critical cylinder with flowing fuel, on the axial mesh of the fit or on the finer one of the records."""
    m = _model(model)
    n = MODEL_CELLS[m] if n_cells is None else int(n_cells)
    med, pre = media(medium_key)
    return modal.disk_system(RADIUS_CM, slab_1d(HEIGHT_CM, n), med, pre, LOOP_TIME_S,
                             RETURN_FRACTION, verified_band_rad_s=VERIFIED_BAND_RAD_S,
                             left=FACES[0], right=FACES[1], name=f'cylinder-{medium_key}-{model}')


def detectors(medium_key: str) -> tuple:
    """The 48 detectors: 8 columns around the cylinder, 6 heights each, 30 cm outside the wall."""
    return modal.standoff_array(HEIGHT_CM, N_AZIMUTH, N_AXIAL, STANDOFF_CM,
                                groups=EXCORE_WEIGHTS[_medium_key(medium_key)],
                                normalization='own')


def channel_shapes() -> list:
    """The three channels."""
    return [modal.disk_channel(r, t, a) for r, t, a in CHANNELS]


def terms(dsys) -> tuple:
    """The change of absorption by bubbles in the static flux."""
    return noise_field.void_terms(dsys.fundamental, **VOID_TERMS)


def block_omegas() -> np.ndarray:
    """The 20 band frequencies ``10^(b/8 - 1)`` rad/s."""
    return np.array([10.0**(b/8.0 - 1.0) for b in range(N_BLOCKS)])


def geometry(dsys) -> 'FactorGeometry':
    """The cells of the whole height."""
    return FactorGeometry(dsys.fundamental)


def node_factors(K: np.ndarray, geom: 'FactorGeometry', omegas, u) -> np.ndarray:
    """The response ``m (speeds, frequencies, detectors)`` for the kernels ``K (frequencies, detectors, cells)``."""
    return factor_m(np.asarray(K), geom, np.asarray(omegas, dtype=float), u)


def reference_diag(K_ref: np.ndarray, geom: 'FactorGeometry') -> np.ndarray:
    """The power of the three channels together at each detector, at 0.3 rad/s, 20 cm/s, and level 1."""
    K = np.asarray(K_ref)
    if K.ndim != 3 or K.shape[0] != N_CHANNELS:
        raise ValueError(f'K_ref must be ({N_CHANNELS}, D, n), got {K.shape}')
    out = np.zeros(K.shape[1])
    for c in range(N_CHANNELS):
        m = node_factors(K[c][None], geom, [OMEGA_REF_RAD_S], [U_REF_CM_S])[0, 0]
        out = out + S_REF_IN*(m.real**2 + m.imag**2)
    return out


def noise(y0, s_ref_diag) -> tuple:
    """The noise of the detectors, ``S_e``: 1 % of the reference power (:func:`noise_rule`)."""
    return noise_rule(y0, s_ref_diag, NOISE_EPS)


def rules(refined: bool = False) -> tuple:
    """Integration rules in ln u and ln S with equal panels: 1388 and 924, or twice as many."""
    pu, ps = ((REFINED_U_PANELS, REFINED_S_PANELS) if refined else (U_PANELS, S_PANELS))
    return (composite_rule(LNU_LO, LNU_HI, pu, NODES_PER_PANEL),
            composite_rule(LNS_LO, LNS_HI, ps, NODES_PER_PANEL))


# ---- response to bubbles that move, noise, and sums ----
class FactorGeometry:
    """Midpoints, lengths, and shares of the cells that a pattern moving upward passes."""

    def __init__(self, system=None, *, xm=None, length=None, ratio=None):
        if system is not None:
            cov = noise_field.propagating(system, 1.0, u_p=U_REF_CM_S, ell=None)
            i = cov.cells
            if i.size != cov.n_cells:
                raise ValueError('the whole-slab window must hold every cell')
            xm = 0.5*(cov.alpha[i] + cov.beta[i])
            length = cov.cell_length[i]
            ratio = length/cov.widths[i]
        self.xm = np.ascontiguousarray(np.asarray(xm, dtype=float))
        self.length = np.ascontiguousarray(np.asarray(length, dtype=float))
        self.ratio = np.ascontiguousarray(np.asarray(ratio, dtype=float))
        n = self.xm.size
        if self.xm.ndim != 1 or self.length.shape != (n,) or self.ratio.shape != (n,):
            raise ValueError('xm, length and ratio must be equal 1-D arrays')
        if not (np.all(np.isfinite(self.xm)) and np.all(self.length > 0)
                and np.all(np.isfinite(self.ratio))):
            raise ValueError('the factor geometry must be finite with positive lengths')
        # a uniform mesh has one cell length (one sinc per speed) and ratio 1:
        # the same values element by element, so the same bits, at less cost
        self._one_length = (float(self.length[0])
                            if np.all(self.length == self.length[0]) else None)
        self._unit_ratio = bool(np.all(self.ratio == 1.0))

    @property
    def n_cells(self) -> int:
        return int(self.xm.size)

    def factors(self, omega: float, u) -> np.ndarray:
        """The pattern ``exp(-i k x)``, ``k = omega/u``, averaged over the cells: ``(cells, speeds)``."""
        uu = np.atleast_1d(np.asarray(u, dtype=float))
        if uu.ndim != 1 or not np.all(np.isfinite(uu)) or np.any(uu <= 0):
            raise ValueError('u must be finite and positive')
        k = float(omega)/uu                                   # (U,)
        phase = np.exp((-1j*k)[None, :]*self.xm[:, None])
        if not self._unit_ratio:
            phase = phase*self.ratio[:, None]
        if self._one_length is not None:
            return phase*noise_field._sinc((0.5*k)*self._one_length)[None, :]
        return phase*noise_field._sinc((0.5*k)[None, :]*self.length[:, None])


def factor_m(kernels: np.ndarray, geom: FactorGeometry, omegas, u,
             out: np.ndarray | None = None) -> np.ndarray:
    """The response ``m (speeds, frequencies, detectors)``: kernel times pattern; written to ``out`` if given."""
    K = kernels
    om = np.asarray(omegas, dtype=float)
    uu = np.atleast_1d(np.asarray(u, dtype=float))
    if K.ndim != 3 or K.shape[0] != om.size or K.shape[2] != geom.n_cells:
        raise ValueError(f'kernels {K.shape} do not match {om.size} omegas and '
                         f'{geom.n_cells} cells')
    if out is None:
        out = np.empty((uu.size, om.size, K.shape[1]), dtype=complex)
    elif out.shape != (uu.size, om.size, K.shape[1]):
        raise ValueError(f'out has shape {out.shape}, not {(uu.size, om.size, K.shape[1])}')
    elif out.dtype != np.complex128:
        raise ValueError(f'out must be complex128, got {out.dtype}')
    for j in range(om.size):
        W = geom.factors(float(om[j]), uu)                 # (n, U)
        out[:, j, :] = (np.asarray(K[j]) @ W).T
    return out


def noise_rule(y0, s_ref_diag, eps: float = NOISE_EPS) -> tuple:
    """``(kappa, S_e)``: ``S_e = kappa/|y0|``, ``y0`` the static reading, is in the median ``eps`` of the power."""
    y = np.abs(np.asarray(y0, dtype=float))
    s = np.asarray(s_ref_diag, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not (np.all(np.isfinite(y))
                                                 and np.all(np.isfinite(s))):
        raise ValueError('y0 and S_ref must be equal finite 1-D arrays')
    if np.any(y == 0) or np.any(s <= 0):
        raise ValueError('y0 must be nonzero and S_ref positive')
    kappa = float(eps)/float(np.median(1.0/(y*s)))
    se = kappa/y
    if not (math.isfinite(kappa) and kappa > 0 and np.all(np.isfinite(se))
            and np.all(se > 0)):
        raise ValueError(f'the noise rule gives kappa = {kappa!r}: not finite positive')
    return kappa, se


def check_noise(se) -> np.ndarray:
    se = np.asarray(se, dtype=float)
    if se.ndim != 1 or not np.all(np.isfinite(se)) or np.any(se <= 0):
        raise ValueError('S_e must be a finite positive 1-D diagonal')
    return se


def composite_rule(lo: float, hi: float, panels: int, nodes: int = NODES_PER_PANEL) -> dict:
    """Gauss-Legendre nodes and weights in equal panels on [lo, hi]."""
    lo, hi = float(lo), float(hi)
    panels, nodes = int(panels), int(nodes)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi) or panels < 1 or nodes < 1:
        raise ValueError('a composite rule needs lo < hi (finite), panels and nodes >= 1')
    h = (hi - lo)/panels
    x, v = leggauss(nodes)
    xs = lo + (np.arange(panels)[:, None] + (x[None, :] + 1.0)/2.0)*h
    w = np.broadcast_to((v[None, :]*0.5)*h, (panels, nodes))
    edges = lo + h*np.arange(panels + 1)
    return dict(x=xs.reshape(-1).copy(), w=w.reshape(-1).copy(), h=h, edges=edges,
                panels=panels, nodes=nodes, lo=lo, hi=hi)


def _cdf_edges(mass: np.ndarray, rule: dict, norm: float) -> np.ndarray:
    pm = np.asarray(mass, dtype=float).reshape(rule['panels'], rule['nodes']).sum(axis=1)
    return np.concatenate([[0.0], np.cumsum(pm)])/norm


def _median_mid(edges: np.ndarray, cdf: np.ndarray) -> float:
    p = int(np.searchsorted(cdf, 0.5, side='right')) - 1
    p = min(max(p, 0), edges.size - 2)
    return 0.5*(float(edges[p]) + float(edges[p + 1]))


def _moments(mass: np.ndarray, x: np.ndarray, norm: float) -> tuple:
    mean = math.fsum(mass*x)/norm
    var = math.fsum(mass*(x - mean)**2)/norm
    return mean, math.sqrt(max(var, 0.0))


def _width90(edges: np.ndarray, cdf: np.ndarray) -> float:
    """The width of the central 90 % interval, rounded outward to panel edges."""
    return u_interval_width(edges, cdf, COVERAGE_LEVEL)


def u_score(v_u: float) -> float:
    """The score ``|2 v - 1|``."""
    return abs(2.0*float(v_u) - 1.0)


def u_interval_width(edges: np.ndarray, cdf: np.ndarray, q: float) -> float:
    """The width of the central interval of probability ``q``, between the panel edges just outside it."""
    e = np.asarray(edges, dtype=float)
    f = np.asarray(cdf, dtype=float)
    if e.shape != f.shape or e.ndim != 1 or e.size < 2:
        raise ValueError('edges and cdf must be equal 1-D arrays of >= 2 values')
    q = float(q)
    lo_ok = np.flatnonzero(f <= (1.0 - q)/2.0)
    hi_ok = np.flatnonzero(f >= (1.0 + q)/2.0)
    lo = e[lo_ok[-1]] if lo_ok.size else e[0]
    hi = e[hi_ok[0]] if hi_ok.size else e[-1]
    return float(hi - lo)


# ---- kernels at every frequency, tables, and the posterior distribution ----
def bin_omegas() -> np.ndarray:
    """The frequencies (rad/s) of a record of 524 s that are used: numbers 9 to 2285."""
    lo, hi = BIN_RANGE
    om = synthesis.fft_grid(FS_HZ, N_SAMPLES)['omega_rad_s']
    return np.asarray(om[lo:hi + 1], dtype=float)


def low_omegas() -> np.ndarray:
    """The 286 frequencies of the first modes: those of a record to 1.5 rad/s, steps of about 2 %, the bands, and
    0.3 rad/s, which sets the noise."""
    df = 2.0*math.pi*FS_HZ/N_SAMPLES
    raw = df*np.arange(LOW_FIRST_BIN, int(LOW_RAW_MAX/df) + 1)
    start, step, rel, top = LOW_CHAIN
    chain = [start]
    while chain[-1] < top:
        chain.append(chain[-1] + max(step, rel*chain[-1]))
    chain = np.array(chain)
    w = np.unique(np.concatenate([raw, chain[chain > LOW_RAW_MAX + 0.01],
                                  block_omegas(), [OMEGA_REF_RAD_S]]))
    if w.size != LOW_COUNT:
        raise ValueError(f'the K_low set holds {w.size} frequencies, not {LOW_COUNT}')
    return w


def hybrid_kernels(w_low, K_low, w_block, K_block, omegas) -> np.ndarray:
    """A spline in omega of the first modes, ``K_low``, plus one in ln omega of the others, ``K_block - K_low``."""
    w_low, w_block = np.asarray(w_low, dtype=float), np.asarray(w_block, dtype=float)
    om = np.atleast_1d(np.asarray(omegas, dtype=float))
    K_low, K_block = np.asarray(K_low), np.asarray(K_block)
    at = np.array([int(np.argmin(np.abs(w_low - w))) for w in w_block])
    if np.any(np.abs(w_low[at]/w_block - 1.0) > 1.0e-12):
        raise ValueError('a block frequency is not in the K_low set')
    if om.min() < w_low[0] or om.max() > w_low[-1]:
        raise ValueError('omegas outside the K_low set')
    rest = K_block - K_low[at]
    return CubicSpline(w_low, K_low)(om) + CubicSpline(np.log(w_block), rest)(np.log(om))


def chebyshev(n: int, lo: float, hi: float) -> tuple:
    """Chebyshev nodes of the first kind on [lo, hi] and their barycentric weights."""
    k = np.arange(int(n))
    t = (2*k + 1)*math.pi/(2*int(n))
    return 0.5*(lo + hi) + 0.5*(hi - lo)*np.cos(t), (-1.0)**k*np.sin(t)


def interpolation(x, nodes, weights) -> np.ndarray:
    """The matrix ``A (|x|, n)`` with ``f(x) = A f(nodes)`` (barycentric formula)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    d = x[:, None] - nodes[None, :]
    hit = d == 0
    A = weights/np.where(hit, 1.0, d)
    A /= A.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    A[rows] = hit[rows]
    return A


def differentiation(nodes, weights) -> np.ndarray:
    """The matrix ``D (n, n)`` with ``f'(nodes) = D f(nodes)``."""
    n = nodes.size
    D = np.zeros((n, n))
    for i in range(n):
        o = np.arange(n) != i
        D[i, o] = weights[o]/weights[i]/(nodes[i] - nodes[o])
        D[i, i] = -math.fsum(D[i, o].tolist())
    return D


class FactorTable:
    """Response ``z = m/sqrt(S_e)`` to bubbles in one channel, at nodes in 1/u: ``(frequencies, nodes, detectors)``."""

    def __init__(self, omegas, se, u_range=TABLE_U['fit'], nodes: int = U_NODES, z=None):
        self.omega = np.asarray(omegas, dtype=float)
        self.se = check_noise(se)
        self.root = np.sqrt(self.se)
        self.u_range = tuple(float(u) for u in u_range)
        self.v, self.wv = chebyshev(nodes, 1.0/self.u_range[1], 1.0/self.u_range[0])
        shape = (self.omega.size, int(nodes), self.se.size)
        self.z = np.empty(shape, dtype=complex) if z is None else z
        if self.z.shape != shape or self.z.dtype != np.complex128:
            raise ValueError(f'z must be a complex128 {shape} array')

    def fill(self, j: int, K_j, geom) -> None:
        """The nodes of frequency ``j`` from its kernel ``K_j (detectors, cells)``."""
        m = np.asarray(K_j) @ geom.factors(float(self.omega[j]), 1.0/self.v)       # (D, n)
        self.z[j] = (m/self.root[:, None]).T

    def rows(self, u) -> np.ndarray:
        """The interpolation matrix for speeds ``u``; a speed outside the table is refused."""
        uu = np.atleast_1d(np.asarray(u, dtype=float))
        lo, hi = self.u_range
        if not (np.all(np.isfinite(uu)) and np.all(uu >= lo*(1.0 - 1.0e-12))
                and np.all(uu <= hi*(1.0 + 1.0e-12))):
            raise ValueError(f'a speed outside the table [{lo}, {hi}] cm/s')
        return interpolation(1.0/uu, self.v, self.wv)

    def whitened(self, u: float) -> np.ndarray:
        """``z (frequencies, detectors)`` at one speed."""
        return np.einsum('k,jkd->jd', self.rows([u])[0], self.z)

    def factor(self, u: float) -> np.ndarray:
        """The response ``m (frequencies, detectors)`` at one speed, not divided by the noise."""
        return self.whitened(u)*self.root[None, :]

    def power(self) -> np.ndarray:
        """``|z_j|^2 (frequencies, nodes)``."""
        return (self.z.real**2 + self.z.imag**2).sum(axis=2)

    def project(self, y) -> np.ndarray:
        """``z^H y`` at the nodes, for coefficients ``y (frequencies, detectors[, K])``."""
        y = np.asarray(y, dtype=complex)
        if y.shape[:2] != (self.omega.size, self.se.size) or y.ndim not in (2, 3):
            raise ValueError(f'y must be ({self.omega.size}, {self.se.size}[, K]), got {y.shape}')
        Y = y if y.ndim == 3 else y[:, :, None]
        out = np.conj(np.matmul(self.z, np.conj(Y)))
        return out if y.ndim == 3 else out[:, :, 0]


def split_panel(rule: dict, x_star: float) -> dict:
    """The panel of ``rule`` that holds ``x_star``, cut there; ``full`` panels lie below it."""
    x_star = float(x_star)
    if not rule['lo'] <= x_star <= rule['hi']:
        raise ValueError(f'{x_star!r} is outside the prior support [{rule["lo"]}, {rule["hi"]}]')
    edges = np.asarray(rule['edges'], dtype=float)
    full = int(np.count_nonzero(edges[1:] <= x_star))
    if full >= rule['panels'] or x_star <= edges[full]:
        return dict(x=np.empty(0), w=np.empty(0), below=0, full=full, rest=full)
    t, v = np.polynomial.legendre.leggauss(SPLIT_NODES)
    lo, hi = float(edges[full]), float(edges[full + 1])
    x = [0.5*(b - a)*t + 0.5*(a + b) for a, b in ((lo, x_star), (x_star, hi))]
    w = [0.5*(b - a)*v for a, b in ((lo, x_star), (x_star, hi))]
    return dict(x=np.concatenate(x), w=np.concatenate(w), below=SPLIT_NODES, full=full,
                rest=full + 1)


def _split(edges: list, k: int) -> list:
    """Every panel cut in ``k`` equal ones."""
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.append(a)
        out += [a + (b - a)*j/k for j in range(1, k)]
    return out + [edges[-1]]


def _graded_end(edges: list, halvings: int) -> list:
    """The last 4 panels replaced by panels that are halved ``halvings`` times toward the end, each cut in 2."""
    n = END_PANELS
    b, tail = edges[-1], edges[-1 - n:]
    H = b - tail[0]
    ends = [tail[0], tail[2], tail[3]] + [b - H*2.0**-k for k in range(3, halvings + 1)] + [b]
    out = []
    for i, (p, q) in enumerate(zip(ends[:-1], ends[1:])):
        out += [p, tail[1] if i == 0 else 0.5*(p + q)]
    return edges[:-1 - n] + out + [b]


def _graded(edges: list, low: int, high: int) -> list:
    """Panels halved toward both ends: ``low`` times at the lower and ``high`` times at the upper end."""
    lower = _graded_end([-e for e in reversed(edges)], low)
    return _graded_end([-e for e in reversed(lower)], high)


def _panel_rule(edges: list, lo: float, hi: float) -> dict:
    """Gauss-Legendre nodes and weights, 4 in every one of the given panels."""
    n = NODES_PER_PANEL
    t, v = np.polynomial.legendre.leggauss(n)
    e = np.array(edges, dtype=float)
    a, h = e[:-1, None], np.diff(e)[:, None]
    return dict(x=(a + 0.5*(t + 1.0)*h).ravel(), w=(0.5*v*h).ravel(), edges=e, panels=e.size - 1,
                nodes=n, lo=lo, hi=hi)


def graded_rules(refined: bool = False) -> tuple:
    """2146 and 1000 panels in ln u and ln S, smaller toward the ends, 4 nodes each; ``refined``, twice as many."""
    ru, rs = rules(False)
    eu, es = ([float(e) for e in q['edges']] for q in (ru, rs))
    eu = eu[:-1 - FINE_PANELS] + _split(eu[-1 - FINE_PANELS:], FINE_SPLIT)
    out = []
    for q, e, low, high in ((ru, eu, HALVINGS_U_LOW, HALVINGS_U_HIGH), (rs, es, HALVINGS_S, HALVINGS_S)):
        e = _graded(e, low, high)
        out.append(_panel_rule(_split(e, 2) if refined else e, q['lo'], q['hi']))
    return tuple(out)


def split_pit(mass, rule: dict, part: dict, part_mass) -> float:
    """The probability below the true value, from the whole panels and the two sides of the panel cut there."""
    n, k = rule['nodes'], part['below']
    below = math.fsum(mass[:part['full']*n]) + math.fsum(part_mass[:k])
    above = math.fsum(mass[part['rest']*n:]) + math.fsum(part_mass[k:])
    if not (math.isfinite(below + above) and below + above > 0):
        raise ValueError('the posterior normalizer is not finite positive')
    return below/(below + above)


def interpolated_median(edges, cdf) -> float:
    """The median of a distribution function known at ``edges``, by monotone cubic interpolation."""
    edges, cdf = np.asarray(edges, dtype=float), np.asarray(cdf, dtype=float)
    p = min(max(int(np.searchsorted(cdf, 0.5, side='right')) - 1, 0), edges.size - 2)
    a, b = max(p - 3, 0), min(p + 5, edges.size)
    g = PchipInterpolator(edges[a:b], cdf[a:b])
    lo, hi = float(edges[p]), float(edges[p + 1])
    if not float(g(lo)) < 0.5 < float(g(hi)):
        return lo if float(g(lo)) >= 0.5 else hi
    return float(scipy.optimize.brentq(lambda x: float(g(x)) - 0.5, lo, hi, xtol=1.0e-14))


def layer_values(l_end, step: float, l, rule: dict, side: int):
    """Test of the integration where the largest log-likelihood lies at the lower or upper end (``side`` -1 or 1) of a
    range. ``l_end``: the log-likelihood at 0 to 3 times ``step`` from the end; ``l``: at the nodes. Returned: the
    slope g there, curvature/g^2, third derivative/g^3, and the integral, standard deviation, and median near the end
    over those of an exponential; ``None`` if the fall is not nearly exponential."""
    l0, l1, l2, l3 = (float(v) for v in l_end)
    d1, d2, d3 = l1 - l0, l2 - 2.0*l1 + l0, l3 - 3.0*l2 + 3.0*l1 - l0
    g, c, t = -(d1 - d2/2.0 + d3/3.0)/step, -(d2 - d3)/step**2, d3/step**3
    if g == 0.0 or not all(math.isfinite(v) for v in (g, c, t)):
        return None
    eps, tau = abs(c)/g**2, abs(t)/abs(g)**3
    if not eps + tau <= LAYER_MAX:
        return None
    edges, n, k = np.asarray(rule['edges']), rule['nodes'], rule['panels']
    end = float(edges[-1] if side > 0 else edges[0])
    m = min(int(np.count_nonzero(np.abs(edges - end) < LAYER_REACH/abs(g))), k)     # panels
    a, b = (k - m, k) if side > 0 else (0, m)
    part = dict(edges=edges[a:b + 1], panels=m, nodes=n)
    f = np.exp(np.asarray(l, dtype=float)[a*n:b*n] - l0)*np.asarray(rule['w'])[a*n:b*n]
    total = math.fsum(f)
    if not (math.isfinite(total) and total > 0):
        raise ValueError('the layer at an end is not finite positive')
    _mean, sd = _moments(f, np.asarray(rule['x'])[a*n:b*n], total)
    med = interpolated_median(part['edges'], _cdf_edges(f, part, total))
    return g, eps, tau, total*abs(g), sd*abs(g), abs(end - med)*abs(g)/math.log(2.0)


def posterior(grid, rule_u: dict, rule_s: dict, part_u: dict, part_s: dict, grid_u, grid_s,
              to_s=None, detail: bool = False) -> dict:
    """The posterior distribution of ln u and ln S under flat priors. ``grid``: the log-likelihood at the nodes in ln u
    and, through ``to_s``, in ln S; ``part_u``, ``part_s``: the panels cut at the true values, with ``grid_u``,
    ``grid_s`` there. Returned: the probabilities ``v_u``, ``v_S`` below the true values, the score ``e_u``, medians,
    and widths."""
    wu, ws = np.asarray(rule_u['w']), np.asarray(rule_s['w'])
    grid = np.asarray(grid, dtype=float)
    columns = ws.size if to_s is None else to_s.shape[0]
    if grid.shape != (wu.size, columns):
        raise ValueError(f'grid must be ({wu.size}, {columns}), got {grid.shape}')
    row_mass, col_mass, shifts, peak = [], [], [], None
    for lo in range(0, wu.size, _GRID_ROWS):
        like = grid[lo:lo + _GRID_ROWS]
        like = like if to_s is None else like @ to_s
        top = float(like.max())
        if not math.isfinite(top) or not math.isfinite(float(like.min())):
            raise ValueError('the likelihood is not finite')
        if peak is None or top > peak[0]:
            i, k = np.unravel_index(int(np.argmax(like)), like.shape)
            peak = (top, lo + int(i), int(k))
        e = np.exp(like - top)
        w = wu[lo:lo + _GRID_ROWS]
        row_mass.append((e @ ws)*w)
        col_mass.append((w @ e)*ws)
        shifts.append(top)
    shift = peak[0]
    f = [math.exp(s - shift) for s in shifts]
    mu_u = np.concatenate([a*m for a, m in zip(f, row_mass)])
    mu_s = np.array([a*m for a, m in zip(f, col_mass)]).sum(axis=0)
    pu = pg = np.empty(0)
    if part_u['x'].size:
        g = np.asarray(grid_u, dtype=float)
        pu = (np.exp((g if to_s is None else g @ to_s) - shift) @ ws)*part_u['w']
    if part_s['x'].size:
        pg = (wu @ np.exp(np.asarray(grid_s, dtype=float) - shift))*part_s['w']
    v_u = split_pit(mu_u, rule_u, part_u, pu)
    v_s = split_pit(mu_s, rule_s, part_s, pg)
    nu, ns = math.fsum(mu_u), math.fsum(mu_s)
    fu, fs = _cdf_edges(mu_u, rule_u, nu), _cdf_edges(mu_s, rule_s, ns)
    mean_u, sd_u = _moments(mu_u, rule_u['x'], nu)
    _mean_s, sd_s = _moments(mu_s, rule_s['x'], ns)
    more = {} if not detail else dict(share_u=float(mu_u.max())/nu, share_s=float(mu_s.max())/ns,
                                      peak=peak[1:])
    return dict(v_u=v_u, v_S=v_s, e_u=u_score(v_u), u_cdf_edges=fu, s_cdf_edges=fs,
                lnu_median=_median_mid(rule_u['edges'], fu),
                lnu_median_fine=interpolated_median(rule_u['edges'], fu),
                lnu_mean=mean_u, lnu_sd=sd_u, lnu_w90=_width90(rule_u['edges'], fu),
                lns_sd=sd_s, map_u=math.exp(float(rule_u['x'][peak[1]])),
                map_s=math.exp(float(rule_s['x'][peak[2]])), **more)


class BinPosterior:
    """The posterior distribution of one speed and one level from all frequencies. ``rules``: a function of ``refined``
    that gives the two integration rules. ``arrays``: the part of the likelihood that no record changes."""

    def __init__(self, table: FactorTable, arrays: dict | None = None, rules=None):
        self.table = table
        self.checked = rules is not None
        self.rules = {r: (disk_speed.rules if rules is None else rules)(r) for r in (False, True)}
        self.lns, ws = chebyshev(S_NODES, LNS_LO, LNS_HI)
        self.s = np.array([math.exp(v) for v in self.lns])
        self._ws = ws
        self.A = {r: table.rows(np.exp(q[0]['x'])) for r, q in self.rules.items()}
        self.B = {r: interpolation(q[1]['x'], self.lns, ws).T for r, q in self.rules.items()}
        self.arrays = arrays or {}
        self._power = None

    def shapes(self, refined: bool) -> tuple:
        n = self.rules[refined][0]['x'].size
        return (n, self.table.omega.size), (n, S_NODES)

    def fill(self, refined: bool, lo: int, hi: int) -> None:
        """Rows ``lo`` to ``hi`` of the tabulated part."""
        a, logdet = self.arrays[refined]
        a[lo:hi], logdet[lo:hi] = self._determinant(self.A[refined][lo:hi])

    def _determinant(self, A) -> tuple:
        if self._power is None:
            self._power = self.table.power()
        a = np.maximum(A @ self._power.T, 0.0)
        out = np.empty((a.shape[0], S_NODES))
        for lo in range(0, a.shape[0], _ROWS):
            for k, s in enumerate(self.s):
                out[lo:lo + _ROWS, k] = np.log1p(s*a[lo:lo + _ROWS]).sum(axis=1)
        return a, out

    def ready(self, refined: bool) -> None:
        if refined not in self.arrays:
            self.arrays[refined] = tuple(np.empty(s) for s in self.shapes(refined))
            self.fill(refined, 0, self.shapes(refined)[0][0])

    def _coarse(self, A, a, logdet, b, expected) -> np.ndarray:
        """The log-likelihood at the nodes in ln S; with ``expected``, a true level, its mean over records."""
        br, bi = np.ascontiguousarray(b.real.T), np.ascontiguousarray(b.imag.T)
        out = np.empty((A.shape[0], S_NODES))
        t = np.empty((_ROWS, a.shape[1]))
        for lo in range(0, A.shape[0], _ROWS):
            hi = min(lo + _ROWS, A.shape[0])
            p = (A[lo:hi] @ br)**2 + (A[lo:hi] @ bi)**2
            ai, ti = a[lo:hi], t[:hi - lo]
            if expected is not None:
                p = float(expected)*p + ai
            for k, s in enumerate(self.s):
                np.multiply(ai, s, out=ti)
                ti += 1.0
                np.divide(p, ti, out=ti)
                out[lo:hi, k] = s*ti.sum(axis=1)
        return out - logdet

    def project(self, Y) -> np.ndarray:
        """The projections ``z^H y`` of the coefficients ``Y (frequencies, detectors)``."""
        return self.table.project(np.asarray(Y)/self.table.root[None, :])

    def grid(self, b, refined: bool = False, expected=None, rows=None) -> np.ndarray:
        """The log-likelihood at the nodes in ln u (or at the slice ``rows`` of them) and the 32 nodes in ln S."""
        self.ready(refined)
        rows = slice(None) if rows is None else rows
        a, logdet = self.arrays[refined]
        return self._coarse(self.A[refined][rows], a[rows], logdet[rows], b, expected)

    def posterior(self, b, lnu_star: float, lns_star: float, refined: bool = False,
                  expected=None, grid=None, detail: bool = False) -> dict:
        """The posterior distribution (function :func:`posterior`) from the projections ``b``."""
        ru, rs = self.rules[refined]
        part_u, part_s = split_panel(ru, lnu_star), split_panel(rs, lns_star)
        grid = self.grid(b, refined, expected) if grid is None else grid
        gu = gs = None
        if part_u['x'].size:
            A = self.table.rows(np.exp(part_u['x']))
            gu = self._coarse(A, *self._determinant(A), b, expected)
        if part_s['x'].size:
            gs = grid @ interpolation(part_s['x'], self.lns, self._ws).T
        return posterior(grid, ru, rs, part_u, part_s, gu, gs, self.B[refined], detail)

    def end_layers(self, b, grid, peak) -> dict:
        """``at_u``, ``at_s``: -1 or 1 if the largest likelihood lies at the lower or upper end, else 0."""
        (ru, rs), (i, k) = self.rules[False], peak
        out = {}
        for name, rule, at, step in (('u', ru, i, LAYER_STEP_U), ('s', rs, k, LAYER_STEP_S)):
            side = -1 if at == 0 else 1 if at == rule['x'].size - 1 else 0
            v = None
            if side:
                end = float(rule['edges'][-1 if side > 0 else 0])
                x = end - side*step*np.arange(4)
                if name == 'u':
                    A = self.table.rows(np.exp(x))
                    l_end = self._coarse(A, *self._determinant(A), b, None) @ self.B[False][:, k]
                    l = grid @ self.B[False][:, k]
                else:
                    l_end = interpolation(x, self.lns, self._ws) @ grid[i]
                    l = grid[i] @ self.B[False]
                v = layer_values(l_end, step, l, rule, side)
            out.update({f'at_{name}': side, f'layer_{name}': np.array(v or (0.0,)*6),
                        f'layer_{name}_judged': int(v is not None)})
        return out

    def evaluate(self, Y, lnu_star: float, lns_star: float, refined: bool = False) -> dict:
        """The results for one record and, if ``refined``, their differences from the rule with panels half as wide."""
        b = self.project(Y)
        if self.checked:
            grid = self.grid(b)
            q = self.posterior(b, lnu_star, lns_star, grid=grid, detail=True)
            q.update(self.end_layers(b, grid, q.pop('peak')))
        else:
            q = self.posterior(b, lnu_star, lns_star)
        q.update(dv_u=math.nan, dv_S=math.nan, dF_max=math.nan)
        if refined:
            r = self.posterior(b, lnu_star, lns_star, True)
            q.update(dv_u=r['v_u'] - q['v_u'], dv_S=r['v_S'] - q['v_S'],
                     dF_max=max(float(np.abs(q[k] - r[k][::2]).max())
                                for k in ('u_cdf_edges', 's_cdf_edges')))
        if self.checked:
            q.update({f'd_{k}': q[a] - r[a] if refined else math.nan for k, a in (
                ('lnu_median', 'lnu_median_fine'), ('lnu_mean', 'lnu_mean'), ('lnu_sd', 'lnu_sd'),
                ('lns_sd', 'lns_sd'))})
        return q
