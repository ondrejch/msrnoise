#!/usr/bin/env python3
"""Coverage of salt-speed intervals inferred from the neutron noise of bubbles: model, records, fits, and check.

A bare cylinder of flowing fuel holds one vertical channel with bubbles. They disturb the absorption while they move
up, and 48 detectors outside the wall record the noise. For one or two neutron groups and three places of the channel
(data sets 1g-C1 to 2g-C3) the script calculates:

  kernels    the response of every detector to an absorber at each height, on the mesh of the fit and on a finer one;
  records    simulated Fourier coefficients of 524 s with one bubble speed, or with a second, larger class of bubbles
             that moves faster than the salt by a slip of 1 to 20 cm/s;
  fits       the posterior distribution of the salt speed if one bubble speed is assumed, its central 90 % interval,
             and a conformal interval whose width is set on records with one speed;
  check      a test for a second speed in the same record, with 5 % false alarms on records with one speed;
  limit      no test with 5 % false alarms at every speed and level finds a larger share of the records with two speeds;
  precision  the Cramer-Rao standard error of the speed, also with an unknown source spectrum or a background.

    python scripts/salt_speed_model.py run --out out/speed --quick --jobs 4
    python scripts/salt_speed_model.py run --out out/speed-1g-C3 --only 1g-C3 --jobs 8

The full mode has the meshes, mode sums, and numbers of records of the paper "Coverage of salt-speed intervals inferred
from bubble-induced neutron noise in a molten salt reactor model", but other random numbers. It takes about 27 hours of
processor time and at most 5 GB of memory plus 1.2 GB for every process. The quick mode (1g-C2, two slips, fewer
records, coarse meshes, 40 transverse modes) shows how the calculation works. It takes about 20 minutes of processor
time and at most 2 GB plus 0.5 GB for every process. Its model is coarse: at 20 cm/s the standard error of the speed
differs from the full one by 2.6 %, but the response of the detectors by 5 to 12 % up to 1.8 rad/s and by 25 % or more
above 2.4 rad/s.

Each data set gives <data set>.json with counts and the values per record; settings.json, written last, holds versions,
seeds, and times. The time convention is exp(+i omega t); speeds are in cm/s, frequencies in rad/s. The script needs
Linux. An existing output directory is refused. Exit code 0: written; 2: wrong input or an error.
"""
import os

if __name__ == '__main__':
    for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_name, '1')                   # --jobs sets the number of processes instead

import argparse
import json
import math
import mmap
import multiprocessing
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import scipy.optimize

from msrnoise import __version__, modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import salt_speed_library as disk_bins         # one file under two names: bins and fit,
import salt_speed_library as disk_speed        # and cylinder, detectors, and noise

MEDIA, CHANNELS, MODELS = disk_speed.MEDIA_KEYS, disk_speed.CHANNEL_NAMES, disk_speed.MODELS
DATASETS = tuple(f'{m}-{c}' for m in MEDIA for c in CHANNELS)
FIXED = (20.0, 1.0)                            # speed and level of the records at a fixed speed
DIAMETERS_CM, NUMBERS = (0.05, 0.08), (0.6, 0.4)            # the two bubble classes; the first moves with the salt
SLIPS = {f'slip-{v}': float(v) for v in (1, 2, 5, 10, 20)}  # of the second class, cm/s
LAWS = ('calibration', 'control', 'fixed', *SLIPS, 'averaged')
SEED, USES = 20261228, ('truth', 'record')     # spawn key: branch, data set, law, record, use
BRANCHES = dict(quick=1, full=2, development=9)
FULL = dict(cells=dict(fit=1024, data=2048), pairs=dict(fit=2037, data=4079), tail=True, datasets=DATASETS,
            records=dict(calibration=1999, control=1000, fixed=200, **dict.fromkeys(SLIPS, 500), averaged=400))
QUICK = dict(cells=dict(fit=256, data=512), pairs=dict(fit=40, data=40), tail=False, datasets=('1g-C2',),
             records={'calibration': 199, 'control': 100, 'slip-1': 100, 'slip-5': 100})
AVERAGED = ('C3',)                             # channels fitted once more with a spectrum averaged over 20 bands
MEMORY_GB = dict(full=(5.0, 1.2), quick=(2.0, 0.5))          # of all together, and of each process
LONG_SUM = 1000                                # modes
CGROUPS = Path('/sys/fs/cgroup')
LIMIT_STRIDE = 5                               # every fifth record's speed and level gets a limit
SENTENCES = (
    'All records are simulated and Gaussian, from the same linear model as the fit: those of the sets fixed and '
    'averaged on its mesh, all others on one twice as fine. The analyst knows the noise, the detectors, and the reactor '
    'exactly, and the source is white.',
    'The fitted speed is limited to 10 to 40 cm/s and the level to 0.1 to 10, by choice, while the second bubble class '
    'moves at up to 60 cm/s. At the end of the range an interval is narrow because the range ends.',
    'On a plant the check would also respond to every other misfit, and an alarm does not name its cause.',
    'The paper and this run use different random records, so their counts differ.')

# Settings of the check, the limit, and the standard errors.
CHECK = dict(level=0.05, least_information=1.0e-3)          # speeds with less left are too near the fitted one
TABLES = dict(band_edges_rad_s=[0.25, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 10.0, 27.4],
    detectors=dict(string_azimuth=dict(C1=0, C2=3, C3=6), single_k=2),
    background=dict(factors=[0.1, 1.0], omega_rad_s=0.5),   # power over the signal's at this frequency
    spread=dict(relative_sd=[0.05, 0.1], cut_sd=3.0, classes=41), lengths=[1, 4, 16, 64], length_slip='slip-2',
    fit_bounds=dict(u_cm_s=[10.0, 40.0], s=[0.1, 10.0]))
BANDS = (4, 10, 18, 32, 56, 100, 178, 316, 562, 1001)       # frequencies in ten bands
RING, SETS = 6, ('all', 'string', 'one')       # detectors per column, 6 a + k; sets of detectors
LEAST_LEFT = 1.0e-10                           # of the information on ln u: less is "undetermined"
TAIL_PERIOD, TAIL_END = 100.0, 50.0            # in standard deviations: the step is 2 pi over the period
TAIL_LOG = -30.0                               # the characteristic function is cut below exp(-30)
TAIL_STEPS, SCAN_BINS = 200000, 16             # most steps; frequencies per block of the check's products
SMALL_WEIGHT = 1.0e-10                         # of the largest: such terms count by their mean


# ---- precision of the speed ----
def detector_sets(channel: int, D: int = disk_speed.N_DETECTORS) -> dict:
    """All detectors, the column of six at the channel's azimuth, and one detector of it."""
    a, k = TABLES['detectors']['string_azimuth'][CHANNELS[channel]], TABLES['detectors']['single_k']
    string = np.arange(RING*a, RING*(a + 1))
    if string[-1] >= D:
        raise ValueError('the string is not among the detectors')
    return dict(all=np.arange(D), string=string, one=string[k:k + 1])


def products(z, dz, sets: dict) -> dict:
    """Per set of detectors ``(z^H z, z^H z', z'^H z')`` at every frequency, ``z' = dz/dln u``."""
    out = {}
    for name, d in sets.items():
        a, b = z[:, d], dz[:, d]
        out[name] = ((a.real**2 + a.imag**2).sum(axis=1), (a.conj()*b).sum(axis=1), (b.real**2 + b.imag**2).sum(axis=1))
    return out


def table_factor(tab, u: float) -> tuple:
    """``(z, dz/dln u)``, ``(J, D)`` each, from a factor table."""
    w = tab.rows([u])[0]
    dw = w @ disk_bins.differentiation(tab.v, tab.wv)          # d/dv, v = 1/u: dv/dln u = -v
    return np.einsum('k,jkd->jd', w, tab.z), np.einsum('k,jkd->jd', -dw/float(u), tab.z)


def bands(n: int) -> np.ndarray:
    """The band (0..9) of the first ``n`` frequencies."""
    return np.repeat(np.arange(len(BANDS)), BANDS)[:n]


def indicators(label) -> np.ndarray:
    return (np.asarray(label)[:, None] == np.arange(int(np.max(label)) + 1)[None, :]).astype(float)


def level_model(name: str, omega, s: float, a_all) -> tuple:
    """``(c, X)``: the coefficient of ``z z^H`` in the covariance and its derivatives in the free parameters of the
    level: one level, a polynomial in ln omega, or ten bands beside a white background with the signal's pattern."""
    c = np.full(omega.size, float(s))
    if name == 'one level':
        return c, np.ones((omega.size, 1))
    if name.startswith('degree'):
        x = np.log(omega/omega[0])
        x = 2.0*x/x[-1] - 1.0
        return c, float(s)*np.polynomial.legendre.legvander(x, int(name[6:]))
    j = int(np.argmin(np.abs(omega - TABLES['background']['omega_rad_s'])))
    power = float(name[10:])*float(s)*float(a_all[j])           # white: the same at every frequency
    return c + power/a_all, np.column_stack([np.ones(omega.size), indicators(bands(omega.size))/a_all[:, None]])


def standard_error(q: tuple, keep, s: float, c, X) -> float:
    """The Cramer-Rao standard error of ln u with free parameters of the level, for the covariance ``1 + c z z^H``
    whose part ``s z z^H`` moves with the speed; ``q`` from :func:`products`."""
    a, g, h = (v[keep] for v in q)
    c, X = c[keep], X[keep]
    d = 1.0 + c*a
    zz, zd = a/d, g/d
    dd = h - c*(g.real**2 + g.imag**2)/d
    uu = 2.0*s*s*((zd*zd).real + zz*dd)
    ul, ll = 2.0*s*zz*zd.real, zz*zz                           # against the derivative z z^H
    X = X[:, np.any(X != 0.0, axis=0)]
    return remaining_error(uu, X.T @ (ll[:, None]*X), X.T @ ul)


def remaining_error(uu, nn, un) -> float:
    """The standard error of ln u from its information ``uu`` per frequency, that of the free parameters ``nn``, and the
    cross terms ``un``; ``inf`` where almost nothing is left."""
    e = 1.0/np.sqrt(np.diag(nn))
    lam, V = np.linalg.eigh(nn*np.outer(e, e))
    on = lam > 1.0e-13*lam[-1]
    y = (V.T @ (e*un))[on]
    total = math.fsum(uu.tolist())
    left = total - math.fsum((y*y/lam[on]).tolist())
    return 1.0/math.sqrt(left) if left > LEAST_LEFT*total else math.inf


def independent_terms(z, dz, share, s: float, power: float) -> tuple:
    """Per frequency the information of ln u, the signal's level, and the background's level for the covariance
    ``D + s z z^H``, ``D = 1 + power diag(share)``: a background that is independent between detectors."""
    D = 1.0 + power*share
    v, w = z/D, dz/D
    size = v.real**2 + v.imag**2
    a, g = (D*size).sum(axis=1), (z.conj()*w).sum(axis=1)
    d = 1.0 + s*a
    zz, zd = a/d, g/d                                          # z^H M z, z^H M z', M the inverse CSD
    dd = (dz.conj()*w).sum(axis=1).real - s*(g.real**2 + g.imag**2)/d
    Mz, Md = v/d[:, None], w - s*zd[:, None]*v
    b = s*size/d[:, None]                                      # M = 1/D - s v v^H/d
    bb = ((share*(1.0/D - b))**2).sum(axis=1) + (share*b).sum(axis=1)**2 - ((share*b)**2).sum(axis=1)
    return (2.0*s*s*((zd*zd).real + zz*dd), 2.0*s*zz*zd.real, zz*zz,
            2.0*s*(share*(Mz.conj()*Md).real).sum(axis=1), (share*(Mz.real**2 + Mz.imag**2)).sum(axis=1), bb)


def background_tables(omega, z, dz, s: float, sets: dict) -> dict:
    """Standard errors ``(edges, sets, factors)`` beside a background with the signal's detector pattern and a
    ``known`` level, and beside an ``independent`` one with a free level per band; the signal's level is free."""
    edges, factors, J = TABLES['band_edges_rad_s'], TABLES['background']['factors'], omega.size
    q, a_all = products(z, dz, sets), (z.real**2 + z.imag**2).sum(axis=1)
    at = a_all[int(np.argmin(np.abs(omega - TABLES['background']['omega_rad_s'])))]
    share, of_band = (z.real**2 + z.imag**2)/a_all[:, None], indicators(bands(J))
    out = {k: np.empty((len(edges), len(SETS), len(factors))) for k in ('known', 'independent')}
    for f, name in enumerate(f'background{x:g}' for x in factors):
        c, _X = level_model(name, omega, s, a_all)
        for k, key in enumerate(SETS):
            d = sets[key]
            uu, ul, ll, ub, lb, bb = independent_terms(z[:, d], dz[:, d], share[:, d], s, factors[f]*s*at)
            for i, e in enumerate(edges):
                on = omega <= e
                out['known'][i, k, f] = standard_error(q[key], on, s, c, np.ones((J, 1)))
                B = of_band[on][:, np.any(of_band[on] != 0.0, axis=0)]
                cross = B.T @ lb[on]
                nn = np.block([[ll[on].sum(), cross], [cross[:, None], np.diag(B.T @ bb[on])]])
                out['independent'][i, k, f] = remaining_error(uu[on], nn, np.append(ul[on].sum(), B.T @ ub[on]))
    return out


# ---- the closest one-speed law and the limit for any test ----
class OneSpeed:
    """The Kullback-Leibler divergence of the one-speed laws ``1 + S z(u) z(u)^H`` of a fit table from the law
    ``1 + A A^H``, with ``a = |z|^2`` and ``q = |A^H z|^2`` interpolated in 1/u."""
    def __init__(self, tab, power, q, constant: float):
        self.v, self.wv = tab.v, tab.wv
        self.D = disk_bins.differentiation(tab.v, tab.wv)
        self.power, self.q, self.constant = power, q, float(constant)
        b = TABLES['fit_bounds']
        self.lo = np.log([b['u_cm_s'][0], b['s'][0]])
        self.hi = np.log([b['u_cm_s'][1], b['s'][1]])

    def value(self, x) -> tuple:
        """The divergence and its gradient at ``x = (ln u, ln S)``."""
        v, s = math.exp(-float(x[0])), math.exp(float(x[1]))
        w = disk_bins.interpolation([v], self.v, self.wv)[0]
        dw = -v*(w @ self.D)
        a, q, da, dq = self.power @ w, self.q @ w, self.power @ dw, self.q @ dw
        d = 1.0 + s*a
        p = (a + q)/d
        f = self.constant + float(np.sum(np.log1p(s*a) - s*p))
        return f, np.array([float(np.sum(s*s*p*da/d - s*dq/d)), float(np.sum(s*(a - p)/d))])

    def polish(self, x) -> tuple:
        """Newton steps; a variable at a bound is held while the slope points out."""
        f, g = self.value(x)
        for _ in range(30):
            free = ~(((x <= self.lo) & (g > 0)) | ((x >= self.hi) & (g < 0)))
            if not free.any():
                break
            H = np.empty((2, 2))
            for i in range(2):
                e = np.zeros(2)
                e[i] = 1.0e-5
                H[i] = (self.value(x + e)[1] - self.value(x - e)[1])/2.0e-5
            H = 0.5*(H + H.T)[np.ix_(free, free)]
            if np.linalg.eigvalsh(H)[0] <= 0:
                break
            step = np.zeros(2)
            step[free] = -np.linalg.solve(H, g[free])
            t = 1.0
            while t > 1.0e-6:
                new = np.clip(x + t*step, self.lo, self.hi)
                fn, gn = self.value(new)
                if fn <= f + 1.0e-13*max(1.0, abs(self.constant)):
                    break
                t *= 0.5
            else:
                break
            done = float(np.abs(new - x).max()) <= 1.0e-10
            x, f, g = new, fn, gn
            if done:
                break
        return x, f

    def closest(self, starts, s: float) -> dict:
        """The least divergence from the starting speeds at the level ``s``."""
        best = None
        for u in starts:
            x0 = np.clip(np.array([math.log(u), math.log(s)]), self.lo, self.hi)
            r = scipy.optimize.minimize(self.value, x0, jac=True, method='L-BFGS-B', bounds=list(zip(self.lo, self.hi)),
                                        options=dict(maxiter=300, ftol=1.0e-15, gtol=1.0e-10))
            x, f = self.polish(np.clip(r.x, self.lo, self.hi))
            if best is None or f < best[1]:
                best = (x, f)
        x, f = best
        return dict(u=math.exp(float(x[0])), s=math.exp(float(x[1])), kl=f,
                    at_bound=int(np.any((x <= self.lo) | (x >= self.hi))))


def truth_products(tab, A) -> tuple:
    """``(q, constant)`` of :class:`OneSpeed` for the factors ``A (J, D, C)`` and the nodes ``tab (J, n, D)``."""
    b = np.matmul(tab.conj(), A)
    e = A.real**2 + A.imag**2
    G = np.eye(A.shape[2]) + np.matmul(A.conj().transpose(0, 2, 1), A)
    return (b.real**2 + b.imag**2).sum(axis=2), \
        math.fsum((e.sum(axis=(1, 2)) - np.linalg.slogdet(G)[1]).tolist())


def reduced(z0, s0: float, A) -> tuple:
    """Both laws, ``1 + a a^H`` and ``1 + B B^H``, in the space of their factors; elsewhere they are equal."""
    r = np.concatenate([math.sqrt(s0)*z0[:, :, None], A], axis=2)
    if r.shape[2] < r.shape[1]:
        r = np.linalg.qr(r, mode='r')
    return r[:, :, :1], r[:, :, 1:]


def ratios(z0, s0: float, A) -> np.ndarray:
    """The eigenvalues of the inverse one-speed covariance times the true one at every frequency."""
    a, B = reduced(z0, s0, A)
    n = (a.real**2 + a.imag**2).sum(axis=1)[:, 0]
    k = np.divide(1.0 - 1.0/np.sqrt(1.0 + n), n, out=np.zeros_like(n), where=n > 0)
    I = np.eye(a.shape[1])
    root = I - k[:, None, None]*np.matmul(a, a.conj().transpose(0, 2, 1))
    C = np.matmul(root, B)
    M = np.matmul(root, root) + np.matmul(C, C.conj().transpose(0, 2, 1))
    return np.linalg.eigvalsh(M).ravel()


class ExponentialSum:
    """``sum w E`` over ``copies`` independent sets of unit exponentials ``E``: its tail by inversion of the
    characteristic function on a midpoint rule within ``TAIL_END`` standard deviations, and 0 or 1 beyond."""
    def __init__(self, w, copies: int = 1):
        w = np.asarray(w, dtype=float)
        self.mean = copies*math.fsum(w.tolist())
        self.sd = math.sqrt(copies*math.fsum((w*w).tolist()))
        if self.sd == 0.0:
            return
        w = w[np.abs(w) > SMALL_WEIGHT*np.abs(w).max()]
        x = w/self.sd
        end = 1.0
        while 0.5*copies*float(np.log1p((x*end)**2).sum()) < -TAIL_LOG:
            end *= 1.25
        self.h = 2.0*math.pi/TAIL_PERIOD
        n = int(math.ceil(end/self.h))
        if n > TAIL_STEPS:
            raise ValueError('the characteristic function decays too slowly')
        self.t = (np.arange(n) + 0.5)*self.h
        log = np.empty(n, dtype=complex)
        for lo in range(0, n, 64):
            tx = np.multiply.outer(self.t[lo:lo + 64], x)
            log[lo:lo + 64] = -0.5*np.log1p(tx*tx).sum(axis=1) + 1j*(np.arctan(tx) - tx).sum(axis=1)
        self.phi = np.exp(copies*log)

    def tail(self, q: float) -> float:
        """``P(Q > q)``."""
        x = (float(q) - self.mean)/self.sd
        if abs(x) >= TAIL_END:
            return 0.0 if x > 0 else 1.0
        v = self.phi*np.exp(-1j*self.t*x)
        return 0.5 + math.fsum((v.imag/self.t).tolist())*self.h/math.pi

    def threshold(self, level: float) -> float:
        """``q`` with ``P(Q > q) = level``."""
        r = scipy.optimize.brentq(lambda x: self.tail(self.mean + x*self.sd) - level, -40.0, 40.0, xtol=1.0e-12)
        return self.mean + r*self.sd


# ---- bubble classes and the check for a second speed ----
def class_factors(tab, speeds) -> np.ndarray:
    """``z (J, D, |speeds|)`` of a table at several speeds."""
    z = np.matmul(tab.rows(speeds), np.ascontiguousarray(tab.z).view(float)).view(complex)
    return z.transpose(0, 2, 1)


def spread_classes(u: float, relative_sd: float) -> tuple:
    """``(speeds, weights)`` of a normal distribution of speeds, cut at 3 standard deviations."""
    t = TABLES['spread']
    x = np.linspace(-t['cut_sd'], t['cut_sd'], t['classes'])
    w = np.exp(-0.5*x*x)
    return u*(1.0 + relative_sd*x), w/math.fsum(w.tolist())


def node_products(nodes, e, y, dz) -> tuple:
    """Per frequency and node, for unit vectors ``e`` and vectors ``y``, ``z'`` orthogonal to them: ``c = e^H z_k`` and,
    with the rest ``p = z_k - c e``, ``p^H y``, ``p^H z'``, ``|p|^2``."""
    J, n, _D = nodes.shape
    c, hy, hd, rest = (np.empty((J, n), dtype=t) for t in (complex, complex, complex, float))
    for lo in range(0, J, SCAN_BINS):
        on = slice(lo, lo + SCAN_BINS)
        c[on] = np.matmul(nodes[on], e[on].conj()[:, :, None])[:, :, 0]
        p = nodes[on] - c[on][:, :, None]*e[on][:, None, :]
        h = np.matmul(p, np.stack([y[on], dz[on]], axis=2).conj()).conj()
        hy[on], hd[on] = h[:, :, 0], h[:, :, 1]
        rest[on] = np.einsum('jkd,jkd->jk', p.real, p.real) + np.einsum('jkd,jkd->jk', p.imag, p.imag)
    return c, hy, hd, rest


def scan_statistic(nodes, z, dz, y, s: float) -> dict:
    """The standardized score ``t`` of a small added level at each node speed ``u_k`` (factors ``nodes (J, n, D)``), the
    fitted speed and level removed. ``z``, ``z' = dz/dln u``: at the fitted speed; ``y``: the record over the noise;
    ``s``: the fitted level. With ``M = (1 + s z z^H)^-1`` a score is ``y^H M D M y - tr(M D)`` and an information
    ``tr(M D_a M D_b)``."""
    a = (z.real**2 + z.imag**2).sum(axis=1)
    d, root = 1.0 + s*a, np.sqrt(a)
    e = z/root[:, None]
    b, g = (e.conj()*y).sum(axis=1), (e.conj()*dz).sum(axis=1)
    yr, dr = y - b[:, None]*e, dz - g[:, None]*e
    x, xd = root*b/d, (dr.conj()*yr).sum(axis=1) + g.conj()*b/d                       # z^H M y, z'^H M y
    w, wd = a/d, root*g/d                                                             # z^H M z, z^H M z'
    wdd = (dr.real**2 + dr.imag**2).sum(axis=1) + (g.real**2 + g.imag**2)/d           # z'^H M z'
    score = s*np.array([(x.real**2 + x.imag**2 - w).sum(), 2.0*((xd.conj()*x).real - wd.real).sum()])
    ss, su, uu = (w*w).sum(), 2.0*(w*wd.real).sum(), 2.0*((wd*wd).real + w*wdd).sum()
    F = s*s*np.array([[ss, su], [su, uu]])
    c, hy, hd, rest = node_products(nodes, e, yr, dr)
    along = c.conj()/d[:, None]                               # z_k^H M e
    xk = hy + along*b[:, None]                                # z_k^H M y
    ck, cd = along*root[:, None], hd + along*g[:, None]       # z_k^H M z, z_k^H M z'
    wk = rest + (c.real**2 + c.imag**2)/d[:, None]            # z_k^H M z_k
    sk, own = (xk.real**2 + xk.imag**2 - wk).sum(axis=0), (wk*wk).sum(axis=0)
    cross = s*np.array([(ck.real**2 + ck.imag**2).sum(axis=0), 2.0*(cd.real*ck.real + cd.imag*ck.imag).sum(axis=0)])
    r = 1.0/np.sqrt(np.diag(F))
    V = r[:, None]*np.linalg.solve(F*np.outer(r, r), r[:, None]*cross)
    remains = own - (cross*V).sum(axis=0)
    left = remains/own
    kept = left >= CHECK['least_information']
    t = np.full(own.size, math.nan)
    t[kept] = (sk - score @ V)[kept]/np.sqrt(remains[kept])
    return dict(t=t, left=left, kept=kept, information=F)


def power(mu, copies: int = 1) -> float:
    """The share of records under the law with the eigenvalues ``mu`` that the likelihood ratio finds at 5 % false
    alarms, for a record ``copies`` times as long."""
    x = mu - 1.0
    null = ExponentialSum(x/mu, copies)
    if null.sd == 0.0:
        return CHECK['level']
    return float(np.clip(ExponentialSum(x, copies).tail(null.threshold(CHECK['level'])), 0.0, 1.0))


def nearest(fit, A, starts, s: float) -> dict:
    """The one-speed law of the fit model that is closest to the law with the factors ``A``."""
    lo, hi = TABLES['fit_bounds']['u_cm_s']
    return OneSpeed(fit, fit.power(), *truth_products(fit.z, A)).closest([min(max(v, lo), hi) for v in starts], s)


def limits(fit, data, speeds, levels, starts, lengths=(1,)) -> list:
    """The limit for any test at each record length, for bubble classes of these speeds and levels."""
    A = class_factors(data, speeds)*np.sqrt(levels)
    p = nearest(fit, A, starts, math.fsum(levels))
    mu = ratios(fit.whitened(p['u']), p['s'], A)
    return [power(mu, k) for k in lengths]


def precision(fit, data, channel: int) -> dict:
    """Standard errors of ln u at 20 cm/s and level 1, shifts by a spread of speeds, and limits for longer records."""
    (u, s), omega, sets = FIXED, fit.omega, detector_sets(channel)
    z, dz = table_factor(fit, u)
    q, edges, factors = products(z, dz, sets), TABLES['band_edges_rad_s'], TABLES['background']['factors']

    def error(model: str, detectors: str = 'all', edge: float = math.inf) -> float:
        return standard_error(q[detectors], omega <= edge, s, *level_model(model, omega, s, q['all'][0]))
    full, beside, spread = error('one level'), background_tables(omega, z, dz, s, sets), []
    for relative in TABLES['spread']['relative_sd']:
        speeds, weights = spread_classes(u, relative)
        p = nearest(fit, class_factors(data, speeds)*np.sqrt(s*weights), [u, u*(1.0 - relative), u*(1.0 + relative)], s)
        spread.append(dict(relative_sd=relative, fitted_u=p['u'], shift_in_standard_errors=math.log(p['u']/u)/full))
    speeds, shares = two_classes(u, SLIPS[TABLES['length_slip']])
    return dict(
        u=u, s=s, standard_error=full, band_edges_rad_s=edges, by_band_edge=[error('one level', edge=e) for e in edges],
        six_detectors=error('one level', 'string'), one_detector=error('one level', 'one'),
        smooth_spectrum=error('degree3'), spread=spread,
        background=dict(power=factors, unknown=[error(f'background{f:g}') for f in factors],
                        known=beside['known'][-1, 0].tolist(), independent=beside['independent'][-1, 0].tolist()),
        longer_records=dict(slip=SLIPS[TABLES['length_slip']], lengths=TABLES['lengths'], limit=limits(
            fit, data, speeds, s*shares, [u, float(shares @ speeds), speeds[1]], TABLES['lengths'])))


# ---- truths and records ----
def generator(branch: str, dataset: str, law: str, record: int, use: str) -> np.random.Generator:
    key = (BRANCHES[branch], DATASETS.index(dataset), LAWS.index(law), record, USES.index(use))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED, spawn_key=key)))


def draw_truth(branch: str, dataset: str, law: str, record: int) -> dict:
    """Salt speed and level, ln u and ln S uniform over the fitted ranges, or the fixed pair."""
    g, d = generator(branch, dataset, law, record, 'truth'), disk_speed
    lnu, lns = float(g.uniform(d.LNU_LO, d.LNU_HI)), float(g.uniform(d.LNS_LO, d.LNS_HI))
    if law == 'fixed':
        lnu, lns = (math.log(v) for v in FIXED)
    return dict(lnu=lnu, lns=lns, u=math.exp(lnu), s=math.exp(lns))


def two_classes(u: float, slip: float) -> tuple:
    """``(speeds, shares)`` of the two bubble classes at the salt speed ``u``: a class of n bubbles per second with the
    diameter d has a share of the level proportional to n (d^3/speed)^2."""
    speeds = np.array([u, u + slip])
    weight = np.array(NUMBERS)*(np.array(DIAMETERS_CM)**3/speeds)**2
    return speeds, weight/weight.sum()


def classes(law: str, truth: dict) -> tuple:
    """``(speeds, levels)`` of the bubble classes of a record."""
    if law in SLIPS:
        speeds, shares = two_classes(truth['u'], SLIPS[law])
        return speeds, truth['s']*shares
    return np.array([truth['u']]), np.array([truth['s']])


def draw_coefficients(z, levels, g: np.random.Generator) -> np.ndarray:
    """Fourier coefficients over the detector noise, ``y (J, D) = sum_c sqrt(S_c) z_c g_c + e``, with the factors
    ``z (J, D, C)`` and complex normal ``g``, ``e`` of variance 1: the covariance is ``1 + sum_c S_c z_c z_c^H``."""
    J, D, C = z.shape
    n = g.standard_normal((J, C + D, 2)).view(complex)[:, :, 0]*math.sqrt(0.5)
    return np.einsum('jdc,jc->jd', z*np.sqrt(levels), n[:, :C]) + n[:, C:]


def fit_record(posterior, Y, truth: dict, check: bool = True) -> dict:
    """One record ``Y (J, D)``: ``v``, the posterior probability of a speed below the true one, the conformal ``score``
    ``|2 v - 1|``, the fit, the posterior median and standard deviation of ln u, and the value ``T`` of the check: the
    largest standardized gain of a little signal at another speed, at the fitted speed and level."""
    q = posterior.evaluate(Y, truth['lnu'], truth['lns'])
    row = dict(v=q['v_u'], v_level=q['v_S'], score=q['e_u'], fit_u=q['map_u'], fit_s=q['map_s'], at_u=q['at_u'],
               at_s=q['at_s'], median_lnu=q['lnu_median_fine'], sd_lnu=q['lnu_sd'])
    if check:
        fit = posterior.table
        row['T'] = float(np.nanmax(scan_statistic(fit.z, *table_factor(fit, q['map_u']), Y/fit.root, q['map_s'])['t']))
    return row


# ---- kernels and tables, in shared memory ----

STATE: dict = {}          # model: cylinder, detectors, geometry, kernels, noise; of one medium at a time
DATA: dict = {}           # tables and posteriors of one data set at a time


def shared(shape, dtype=complex) -> np.ndarray:
    """An array that worker processes started later can fill."""
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.frombuffer(mmap.mmap(-1, size), dtype=dtype).reshape(shape)


def parallel(task, jobs: list, processes: int) -> list:
    if processes == 1 or len(jobs) == 1:
        return [task(*job) for job in jobs]
    with ProcessPoolExecutor(min(processes, len(jobs)), multiprocessing.get_context('fork')) as pool:
        return list(pool.map(task, *zip(*jobs)))


def _kernel(model: str, part: str, i: int, pairs: int, tail: bool) -> None:
    """One frequency. For a long mode sum, four calls with 12 detectors each, sorted by height, need a third of the
    memory of one call with all 48 and give the same bits."""
    st, D = STATE[model], len(STATE[model]['detectors'])
    for on in np.array_split(sorted(range(D), key=lambda d: d % RING), min(4, D) if pairs > LONG_SUM else 1):
        st[part][i][:, on] = modal.disk_element_kernels(
            st['disk'], [st['detectors'][d] for d in on], disk_speed.terms(st['disk']), disk_speed.channel_shapes(),
            float(st[f'omega_{part}'][i]), n_modes=pairs, kummer=tail)


def build_kernels(medium: str, plan: dict, processes: int) -> None:
    """Both models of a medium: the first 40 modes at 286 frequencies (``low``), the full sum at the centers of 20 bands
    and at 0.3 rad/s (``full``), and the detector noise, 1 % of the signal at 0.3 rad/s."""
    STATE.clear()
    DATA.clear()
    jobs = []
    for model in reversed(MODELS):
        n = plan['cells'][model]
        disk = disk_speed.make_disk(medium, model, n)
        low, full = disk_bins.low_omegas(), np.append(disk_speed.block_omegas(), disk_speed.OMEGA_REF_RAD_S)
        shape = (len(CHANNELS), disk_speed.N_DETECTORS, n)
        STATE[model] = dict(disk=disk, detectors=disk_speed.detectors(medium), geometry=disk_speed.geometry(disk),
                            omega_low=low, low=shared((low.size, *shape)),
                            omega_full=full, full=shared((full.size, *shape)))
        jobs += [(model, 'full', i, plan['pairs'][model], plan['tail']) for i in range(full.size)]
        jobs += [(model, 'low', i, disk_bins.LOW_PAIRS, False) for i in range(low.size)]
    parallel(_kernel, jobs, processes)
    for st in STATE.values():
        y0 = np.asarray(modal.disk_static_readings(st['disk'], st['detectors']), dtype=float)
        st['noise'] = disk_speed.noise(y0, disk_speed.reference_diag(st['full'][-1], st['geometry']))[1]


def kernels_at(model: str, channel: int, omegas) -> np.ndarray:
    """``K (|omegas|, D, cells)``: ``low`` and the smooth rest of ``full``, each interpolated by a cubic spline."""
    st = STATE[model]
    return np.stack([disk_bins.hybrid_kernels(st['omega_low'], st['low'][:, channel, d], st['omega_full'][:-1],
                                              st['full'][:-1, channel, d], omegas)
                     for d in range(disk_speed.N_DETECTORS)], axis=1)


def _fill_table(model: str, channel: int, lo: int, hi: int) -> None:
    table = DATA[model]
    for j, K in zip(range(lo, hi), kernels_at(model, channel, table.omega[lo:hi])):
        table.fill(j, K, STATE[model]['geometry'])


def _fill_posterior(name: str, lo: int, hi: int) -> None:
    DATA[name].fill(False, lo, hi)


def build_tables(channel: int, averaged: bool, processes: int) -> None:
    """The factors of both models at every frequency and 192 speeds, and the arrays of the posterior."""
    DATA.clear()
    omega = disk_bins.bin_omegas()
    for model in MODELS:
        z = shared((omega.size, disk_bins.U_NODES, disk_speed.N_DETECTORS))
        DATA[model] = disk_bins.FactorTable(omega, STATE[model]['noise'], disk_bins.TABLE_U[model], z=z)
    parts = [(lo, min(lo + 64, omega.size)) for lo in range(0, omega.size, 64)]
    parallel(_fill_table, [(m, channel, *part) for m in MODELS for part in parts], processes)
    fits = dict(posterior=DATA['fit'])
    if averaged:                                            # every frequency of a band gets the factor of its center
        st = STATE['fit']
        band = disk_bins.FactorTable(st['omega_full'][:-1], st['noise'])
        for b in range(disk_speed.N_BLOCKS):
            band.fill(b, st['full'][b, channel], st['geometry'])
        fits['averaged'] = disk_bins.FactorTable(omega, st['noise'], z=np.repeat(band.z, disk_speed.BLOCK_L, axis=0))
    for name, table in fits.items():
        q = DATA[name] = disk_bins.BinPosterior(table, rules=disk_bins.graded_rules)
        q.arrays[False] = tuple(shared(v, float) for v in q.shapes(False))
        n = q.shapes(False)[0][0]
        parallel(_fill_posterior, [(name, lo, min(lo + 512, n)) for lo in range(0, n, 512)], processes)


def signals() -> dict:
    """The signal of all three channels at 20 cm/s and level 1, median over the detectors: at the frequency that sets
    the noise, at 0.2344 Hz, and its mean over 0.5 to 2 Hz."""
    omegas = np.concatenate([[disk_speed.OMEGA_REF_RAD_S, 0.2344*2.0*math.pi], np.linspace(math.pi, 4.0*math.pi, 200)])
    total = 0.0
    for c in range(len(CHANNELS)):
        m = np.stack([K @ STATE['fit']['geometry'].factors(float(w), FIXED[0])[:, 0]
                      for w, K in zip(omegas, kernels_at('fit', c, omegas))])
        total = total + m.real**2 + m.imag**2
    return {'at_0.3_rad_s': float(np.median(total[0])), 'at_0.2344_hz': float(np.median(total[1])),
            'mean_0.5_to_2_hz': float(np.median(total[2:].mean(axis=0)))}


# ---- one data set ----
def _record(branch: str, dataset: str, law: str, r: int) -> dict:
    truth = draw_truth(branch, dataset, law, r)
    speeds, levels = classes(law, truth)
    source = DATA['fit' if law in ('fixed', 'averaged') else 'data']
    y = draw_coefficients(class_factors(source, speeds), levels, generator(branch, dataset, law, r, 'record'))
    row = fit_record(DATA['averaged' if law == 'averaged' else 'posterior'], y*source.root, truth, law != 'averaged')
    more = dict(second_u=float(speeds[1]), second_share=float(levels[1]/truth['s'])) if law in SLIPS else {}
    return dict(u=truth['u'], s=truth['s'], **more, **row)


def _limit(branch: str, dataset: str, law: str, r: int) -> float:
    truth = draw_truth(branch, dataset, law, r)
    speeds, levels = classes(law, truth)
    starts = [truth['u'], float(levels @ speeds)/truth['s'], float(speeds[-1])]
    return limits(DATA['fit'], DATA['data'], speeds, levels, starts)[0]


def rank(values, tail: int) -> float:
    """The value of rank ``ceil((1 - tail/100)(n + 1))`` of ``n``: with 1999 values 1800 at 10 % and 1900 at 5 %."""
    return float(np.sort(values)[-((tail - 100)*(len(values) + 1)//100) - 1])


def covers(v) -> np.ndarray:
    """The central 90 % interval holds the true salt speed."""
    return (v >= 0.05) & (v <= 0.95)


def case_counts(q: dict, thresholds: dict, keep=True) -> dict:
    """Counts over the records ``keep`` of a set (default: all)."""
    holds, found = covers(q['v']), q['T'] > thresholds['check']
    rows = dict(records=q['v'] >= 0.0, covered=holds, conformal=q['score'] <= thresholds['conformal'],
                interval_not_above=q['v'] >= 0.05, found=found, wrong=~holds, unseen=~holds & ~found, not_found=~found,
                covered_after=holds & ~found, at_highest_u=q['at_u'] == 1, at_lowest_u=q['at_u'] == -1,
                at_highest_s=q['at_s'] == 1, at_lowest_s=q['at_s'] == -1)
    return {k: int(np.count_nonzero(v & keep)) for k, v in rows.items()}


def values(law: str, q: dict) -> dict:
    """The values per record that are kept. A standard deviation is given for one bubble speed only and nowhere at a
    limit of the fitted range, where the posterior is narrow because the range ends."""
    out = {k: v.tolist() for k, v in q.items() if k not in ('v_level', 'sd_lnu')}
    if law in ('control', 'fixed'):
        out['sd_lnu'] = [float(v) if a == b == 0 else None for v, a, b in zip(q['sd_lnu'], q['at_u'], q['at_s'])]
    return out


def run_dataset(name: str, plan: dict, branch: str, processes: int) -> dict:
    """Records, fits, check, limits, and standard errors of one data set; the kernels of its medium are in place."""
    channel = CHANNELS.index(name.split('-')[1])
    records = {k: n for k, n in plan['records'].items() if k != 'averaged' or CHANNELS[channel] in AVERAGED}
    build_tables(channel, 'averaged' in records, processes)
    sets, out = {}, dict(dataset=name, seed=[SEED, BRANCHES[branch]], sentences=SENTENCES)
    for law, n in records.items():
        rows = parallel(_record, [(branch, name, law, r) for r in range(n)], processes)
        sets[law] = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    thresholds = dict(conformal=rank(sets['calibration']['score'], 10), check=rank(sets['calibration']['T'], 5))
    out.update(thresholds=thresholds, sets={})
    for law, q in sets.items():
        case = dict(counts=case_counts(q, thresholds) if 'T' in q else
                    dict(records=q['v'].size, covered=int(covers(q['v']).sum())))
        if law == 'control':
            case['counts']['resolved'] = int(np.count_nonzero(q['sd_lnu'] <= 0.05))
        if law in SLIPS:
            within = q['second_u'] <= disk_speed.U_BOUNDS_CM_S[1]
            case['counts_second_class_within_range'] = case_counts(q, thresholds, within)
            if SLIPS[law] <= 2.0:
                apart = np.log(q['second_u']/q['u'])/q['sd_lnu']
                case['median_distance_of_classes_in_sd'] = float(np.median(apart[within])) if within.any() else None
        if law in SLIPS or law == 'control':
            jobs = [(branch, name, law, r) for r in range(0, q['v'].size, LIMIT_STRIDE)]
            case.update(limit_stride=LIMIT_STRIDE, limit=parallel(_limit, jobs, processes))
        out['sets'][law] = dict(case, values=values(law, q))
    fit, low = DATA['fit'], DATA['fit'].omega <= 6.0
    out.update(precision=precision(fit, DATA['data'], channel), signal_over_noise=dict(omega=fit.omega[low].tolist(),
        **{f'u{u:g}': (np.abs(fit.whitened(u)[low])**2).sum(axis=1).tolist() for u in (20.0, 25.0)}))
    return out


# ---- command line ----
def memory_at_hand() -> float:
    """Free memory of the machine in GB, or what the limit of a control group (a container, a batch job) leaves."""
    known = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    free = [int(known['MemAvailable'].split()[0])*1024]
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, kinds, place = line.split(':', 2)
        if kinds in ('', 'memory') or 'memory' in kinds.split(','):
            root, group = (CGROUPS/'memory' if kinds else CGROUPS), place.lstrip('/')
            names = ('limit_in_bytes', 'usage_in_bytes', 'stat') if kinds else ('max', 'current', 'stat')
            for folder in (root/group, *(root/group).parents):
                try:
                    limit, used, stat = ((folder/f'memory.{v}').read_text() for v in names)
                    files = dict(line.split() for line in stat.splitlines()).get('inactive_file', 0)
                    free.append(int(limit) - int(used) + int(files))
                except (OSError, ValueError):               # no such group from here, or no limit ("max")
                    pass
    return max(min(free), 0)/1.0e+9


def default_jobs(mode: str) -> int:
    """One process per processor, or as many as the memory allows."""
    base, each = MEMORY_GB[mode]
    return max(1, min(len(os.sched_getaffinity(0)), int((memory_at_hand() - base)/each)))


def usage() -> tuple:
    """Processor time in s of this process and its finished workers, and the largest memory of one of them in GB."""
    q = [resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(v.ru_utime + v.ru_stime for v in q), max(v.ru_maxrss for v in q)*1024.0/1.0e+9


def write_json(path: Path, doc: dict) -> None:
    """One line per member; a number that is not finite is refused."""
    lines = [f'{json.dumps(k)}: {json.dumps(v, allow_nan=False)}' for k, v in doc.items()]
    with path.open('x') as f:
        f.write('{\n' + ',\n'.join(lines) + '\n}\n')


def run(out: Path, plan: dict, branch: str, datasets, processes: int) -> None:
    """Every data set of ``datasets``, medium by medium."""
    out.mkdir(parents=True)
    start, times = time.time(), {}

    def timed(name: str, function, *args):
        t0, c0 = time.time(), usage()[0]
        value = function(*args)
        times[name] = dict(cpu_s=round(usage()[0] - c0, 1), wall_s=round(time.time() - t0, 1))
        print(f'{name}: {times[name]["wall_s"]:.0f} s', flush=True)
        return value
    for medium in MEDIA:
        names = [d for d in DATASETS if d in datasets and d.startswith(medium)]
        if names:
            timed(f'kernels {medium}', build_kernels, medium, plan, processes)
            size = signals()
        for name in names:
            doc = timed(name, run_dataset, name, plan, branch, processes)
            write_json(out/f'{name}.json', dict(doc, mode=branch, signal_of_all_channels=size))
    write_json(out/'settings.json', dict(
        mode=branch, seed=SEED, branch=BRANCHES[branch], datasets=[d for d in DATASETS if d in datasets],
        plan={k: v for k, v in plan.items() if k != 'datasets'}, sentences=SENTENCES, processes=processes, times=times,
        cpu_s=round(usage()[0], 1), wall_s=round(time.time() - start, 1), largest_process_gb=round(usage()[1], 2),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      msrnoise=__version__)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run', help='build the model, draw and fit the records, and write the results')
    p.add_argument('--out', type=Path, required=True, metavar='DIR', help='a new directory')
    p.add_argument('--quick', action='store_true', help='the small version: 1g-C2, two slips, fewer records')
    p.add_argument('--only', nargs='+', choices=DATASETS, metavar='DATASET', help=f'some of {", ".join(DATASETS)}')
    p.add_argument('--jobs', type=int, metavar='N',
                   help='processes; the default is one per processor, or fewer if the memory is short')
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error('--jobs needs a number above 0')
    plan, branch = (QUICK, 'quick') if args.quick else (FULL, 'full')
    try:
        run(args.out, plan, branch, args.only or plan['datasets'], args.jobs or default_jobs(branch))
    except BrokenProcessPool:
        print('error: the system ended one of the processes, most likely because the memory ran out; use a smaller '
              '--jobs', file=sys.stderr)
        return 2
    except Exception as exc:                                # noqa: BLE001
        print(f'error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(f'written: {args.out}\n' + '\n'.join(SENTENCES))
    return 0


if __name__ == '__main__':
    sys.exit(main())
