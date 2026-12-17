"""TASK-20261012-04 P5: precursor transport on TFM bins (:mod:`msrnoise.tfm.flow`),
the flowing TFM operator (``TFMOperator.from_arrays(..., flow=)``) and the
manufactured flowing 1-G TFM (:class:`msrnoise.tfm.manufactured.
ManufacturedFlowTFM`), criteria FL0-FL8 of the card.

Every reference is built here from the card's definitions, not taken from the
implementation:

* **Plug channel (FL1, FL2, FL6).** A precursor created uniformly in residence
  time in bin j (time theta already spent in it, uniform on [0, t_j]) is in a
  downstream bin k during [c - theta, c - theta + t_k], c = t_j + sum_{j<i<k}
  t_i, so its emission there is ``int lambda e^{-a t} w(t) dt`` with the
  trapezoid weight ``w(t) = |[0, t_j] cap [c - t, c + t_k - t]| / t_j`` (own bin:
  ``(t_j - t)/t_j`` on [0, t_j]); ``a = lambda + i omega``. The integrals are
  ``scipy.integrate.quad`` with the QAWO ``cos``/``sin`` weights (epsabs
  1e-14). A loop (pure delay tau_L, return fraction r) adds the passes n >= 1,
  shifted by (n - 1) T_circ with weight r^n: the geometric factor ``r/(1 - r
  e^{-a T_circ})`` on the first-return window. ``E(0) - E(s)`` comes from the
  same windows with the cancellation-free factor ``1 - e^{-i omega t} = 2
  sin^2(omega t/2) + i sin(omega t)``, ``dE/ds(0)`` from ``-int t lambda
  e^{-lambda t} w(t) dt``; the out-of-model fraction is ``S_j (1 - r
  e^{-lambda tau_L})/(1 - r e^{-lambda T_circ})``, ``S_j = e^{-lambda
  after_j} phi1(lambda t_j)`` the survival to the outlet.
* **mixed_cells (FL1, FL3).** The upwind chain written as a dense count
  balance ``(a + 1/t_i) N_i - N_{i-1}/t_{i-1} = creation``, the loop entry
  ``-r e^{-a tau_L} N_{n-1}/t_{n-1}`` in row 0, inverted: ``E = lambda U^-1``;
  its difference by the resolvent identity.
* **Default MSRE network N0/N1 (FL1, FL5, FL6, D6).** A renewal closed form at
  the downcomer inlet: every path segment is a plug bin (factor e^{-a t},
  emission ``lambda t phi1(a t)``, created inside: ``lambda t phi2(a t)`` and
  ``phi1(a t)``), a well-mixed head (``v_k lambda tau/(1 + a tau)``, exit
  ``1/(1 + a tau)``), or a plug compartment (``v_k lambda tau phi1(a tau)``,
  exit ``e^{-a tau}``); the ring choice weights f_i = V_ring,i/V_core; ``E[:,
  d] = first[:, d] + R_d reg/(1 - Phi)``. Volumes: a synthetic set on the C2
  (and C1) bin layout of the card (D2), not derived from the deck.
* **FL5 (owner's post-results restatement, 2026-10-13).** With every time
  scaled by eps, ``E_eps[d', d] = int lambda e^{-a t} P_1(X_{t/eps} in d') dt
  = pi_d' lambda/a + eps lambda Z[d', d] + O(eps^2)``, with ``pi_d' =
  V_d'/V_circuit`` and Z the deviation matrix ``int_0^inf (P_d(X_tau in d') -
  pi_d') dtau`` of the unscaled flow. By regeneration at the downcomer inlet
  (cycle T, ``m1 = E[T] = tau_circ``, ``m2 = E[T^2] = m1^2 + tau_LH^2 +
  tau_UH^2`` for exponential head residences): ``Z = F_d - pi ER_d +
  Z_reg``, ``Z_reg = r0 m2/(2 m1^2) - r1/m1`` with ``r0[d'] = E[time in d' per
  cycle]``, ``r1[d'] = E[int_0^T tau 1(X_tau in d') dtau]``, F_d the expected
  time in d' before the first regeneration and ER_d its expected time. So the
  absolute coefficient is ``lambda Z`` (independent of s), the relative one
  ``a Z/pi``.
* **FL3.** An own dense FV block (own reflecting Laplacian, own upwind rows and
  loop entry), its own k_flow (Perron root of ``A^-1 [(1 - beta) + sum_f
  beta_f lambda_f U_f(0)^-1] nu_Sigma_f`` written for the births) and steady
  flux at unit birth rate, the right-hand sides of the card (fission forcing,
  closure-B absorption, births source) and the observables written out. It
  equals ``flowing.coupled_block`` to roundoff (checked).
* **FL4.** ``flowing.harmonic_reference_cell_averages`` on its own critical
  sigma_a; the TFM flux per cell from the closure-B mode and one
  ``FluxDetector`` per cell, divided by sigma_a, the cell width and the
  steady production per unit birth (the reference has unit production).
* **FL6.** Complex steps (h = 1e-8 rad/s) of the network's E and of the own
  assemblies, split into flight (kernel) and delay (emission) parts.
* **FL0.** A stagnant network against the static operator at the 61
  reporting omega; ``flow=None`` against the P5 base commit c8ec0cf, bit for
  bit, in subprocesses (skipped where that commit is absent, e.g. a depth-1
  CI checkout).

Opt-in: ``MSRNOISE_TFM_FLOW_COST=1`` runs the FL8 cost report (N0 on C2, 6
families, 61 omega, 4 threads; wall time printed, not gated). Nothing here
needs ``00runs/``.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from msrnoise import config, flowing, tfm, transport
from msrnoise.mesh import Mesh1D, slab_1d
from msrnoise.tfm import flow
from msrnoise.tfm import manufactured as mf
from msrnoise.tfm.layout import TFMDataError

from p8a_refine import UNREFINED_SHIM, u2_arrays

ROOT = Path(__file__).resolve().parents[1]
FLOW_MATERIAL = ROOT/'configs'/'materials'/'msr_1g_flowing.yaml'
V5_MATERIAL = ROOT/'configs'/'materials'/'msr_1g_baseline.yaml'
V5_GEOMETRY = ROOT/'configs'/'geometries'/'slab_1d_uniform.yaml'
BASE_COMMIT = 'c8ec0cf'          # the P5 base (card execution record)
LAM6 = (0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01)       # six decay constants [1/s]
FL2_LAMBDA = (0.0124, 3.0)
FL2_OMEGA = (1e-3, 1e-1, 1e1, 1e3)
H_STEP = 1e-8                    # complex step [rad/s] (card FL6)
GRADED = np.array([1.0, 2.5, 0.7, 4.0, 1.6, 3.2, 0.9, 2.2, 5.0, 1.4, 2.8, 0.6])   # cm
MED_K13 = {'D': 1.3, 'v': 2.2e5, 'sigma_a': 1.2e-2, 'nu_sigma_f': 1.56e-2, 'u': 15.0}
PREC_2 = [{'beta': 0.0021, 'lambda': 0.0124}, {'beta': 0.0043, 'lambda': 0.305}]


def _rel_absmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def _rel_point(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.max(np.abs(got - ref) / np.abs(ref)))


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


# ============================================================ own references

def phi1(z):
    """(1 - e^-z)/z: series below |z| = 0.5, expm1 above (complex-step safe)."""
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    sm = np.abs(z) < 0.5
    zs = z[sm]
    out[sm] = sum((-zs) ** k / math.factorial(k + 1) for k in range(30))
    zl = z[~sm]
    out[~sm] = -np.expm1(-zl) / zl
    return out


def phi2(z):
    """(z - 1 + e^-z)/z^2: series below |z| = 0.5, expm1 above."""
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    sm = np.abs(z) < 0.5
    zs = z[sm]
    out[sm] = sum((-zs) ** k / math.factorial(k + 2) for k in range(30))
    zl = z[~sm]
    out[~sm] = (zl + np.expm1(-zl)) / (zl * zl)
    return out


def _quad_c(f, t0, t1, om, mode):
    """int_{t0}^{t1} f(t) g(t) dt for g = e^{-i om t} ('E'), 1 - e^{-i om t}
    ('D', cancellation-free) or 1 ('R': real f)."""
    kw = {'epsabs': 1e-14, 'epsrel': 1e-13, 'limit': 400}
    if t1 <= t0:
        return 0j
    if mode == 'R' or om == 0.0:
        if mode == 'D':
            return 0j
        return complex(quad(f, t0, t1, **kw)[0])
    if mode == 'E':
        re = quad(f, t0, t1, weight='cos', wvar=om, **kw)[0]
        im = quad(f, t0, t1, weight='sin', wvar=om, **kw)[0]
        return complex(re, -im)
    # 'D': f (1 - cos + i sin): direct (relative tolerance only) where omega t
    # is small, the QAWO weights otherwise
    if om * t1 < 1.0:
        kd = {'epsabs': 0.0, 'epsrel': 1e-13, 'limit': 400}
        re = quad(lambda t: f(t) * 2.0 * math.sin(0.5 * om * t) ** 2, t0, t1, **kd)[0]
        im = quad(lambda t: f(t) * math.sin(om * t), t0, t1, **kd)[0]
        return complex(re, im)
    re = quad(f, t0, t1, **kw)[0] - quad(f, t0, t1, weight='cos', wvar=om, **kw)[0]
    im = quad(f, t0, t1, weight='sin', wvar=om, **kw)[0]
    return complex(re, im)


def _window(lam, om, tj, c, tk, mode):
    """(1/tj) int_0^tj dtheta int_{c - theta}^{c - theta + tk} lam e^{-lam t} g(t)
    dt: the trapezoid weight w(t) = |[0, tj] cap [c - t, c + tk - t]| / tj on
    its linear pieces. mode 'E', 'D' (see _quad_c) or 'T' (-int t lam e^{-lam
    t} w dt, the s-derivative at 0)."""
    def w(t):
        return max(0.0, min(tj, c + tk - t) - max(0.0, c - t)) / tj
    pts = sorted({max(0.0, p) for p in (c - tj, c - tj + tk, c, c + tk)})
    out = 0j
    for t0, t1 in zip(pts[:-1], pts[1:]):
        w0, w1 = w(t0), w(t1)
        sl = (w1 - w0) / (t1 - t0)
        if mode == 'T':
            out -= _quad_c(lambda t: t * lam * math.exp(-lam * t) * (w0 + sl * (t - t0)),
                           t0, t1, 0.0, 'R')
        else:
            out += _quad_c(lambda t: lam * math.exp(-lam * t) * (w0 + sl * (t - t0)),
                           t0, t1, om, mode)
    return out


def _own_window(lam, om, tj, mode):
    """Emission in the creation bin: weight (tj - t)/tj on [0, tj]."""
    if mode == 'T':
        return -_quad_c(lambda t: t * lam * math.exp(-lam * t) * (tj - t) / tj, 0.0, tj,
                        0.0, 'R')
    return _quad_c(lambda t: lam * math.exp(-lam * t) * (tj - t) / tj, 0.0, tj, om, mode)


class PlugQuad:
    """One plug channel (bins 0..m-1 along the flow, transit times t), closed by
    a loop (tau_L, r) or open (loop None): E(s), E(0) - E(s), dE/ds(0) and the
    out-of-model fraction from the windows (module docstring)."""

    def __init__(self, times, loop=None, r=1.0):
        self.t = np.asarray(times, dtype=float)
        self.m = self.t.size
        self.before = np.concatenate([[0.0], np.cumsum(self.t)[:-1]])
        self.T = float(self.t.sum())
        self.loop, self.r = loop, float(r)

    def _passes(self, lam, om, mode):
        m, t = self.m, self.t
        first = np.zeros((m, m), dtype=complex)
        ret = np.zeros((m, m), dtype=complex)
        for j in range(m):
            after = self.T - self.before[j] - t[j]
            for k in range(m):
                if k == j:
                    first[k, j] = _own_window(lam, om, t[j], mode)
                elif k > j:
                    first[k, j] = _window(lam, om, t[j], self.before[k] - self.before[j], t[k],
                                          mode)
                if self.loop is not None:
                    c1 = t[j] + after + self.loop + self.before[k]
                    ret[k, j] = _window(lam, om, t[j], c1, t[k], 'E' if mode == 'D' else mode)
        return first, ret

    def _g(self, lam, s):
        if self.loop is None:
            return 0j
        a = lam + s
        r, tc = self.r, self.T + self.loop
        return r / ((1.0 - r) - r * np.expm1(-a * tc))

    def emission(self, lam, om):
        first, ret = self._passes(lam, om, 'E')
        return first + self._g(lam, 1j * om) * ret

    def difference(self, lam, om):
        """E(0) - E(s) without cancellation: the pass-0 windows and the
        first-return windows with 1 - e^{-i omega t}, and g(0) - g(s) =
        r^2 e^{-lambda T} (1 - e^{-s T})/((1 - r e^{-lambda T})(1 - r e^{-a T}))."""
        first, ret_s = self._passes(lam, om, 'D')       # ret_s: the return window at s
        if self.loop is None:
            return first
        m, t = self.m, self.t
        dret = np.zeros((m, m), dtype=complex)
        for j in range(m):
            after = self.T - self.before[j] - t[j]
            for k in range(m):
                c1 = t[j] + after + self.loop + self.before[k]
                dret[k, j] = _window(lam, om, t[j], c1, t[k], 'D')
        r, tc, s = self.r, self.T + self.loop, 1j * om
        g0, gs = self._g(lam, 0.0), self._g(lam, s)
        dg = r * r * math.exp(-lam * tc) * (-np.expm1(-s * tc)) / (
            ((1.0 - r) - r * math.expm1(-lam * tc)) * ((1.0 - r) - r * np.expm1(-(lam + s) * tc)))
        return first + g0 * dret + dg * ret_s

    def derivative(self, lam):
        first, ret = self._passes(lam, 0.0, 'T')
        if self.loop is None:
            return first.real
        _, ret0 = self._passes(lam, 0.0, 'E')
        r, tc = self.r, self.T + self.loop
        den = (1.0 - r) - r * math.expm1(-lam * tc)
        g0 = r / den
        dg = -r * r * tc * math.exp(-lam * tc) / den ** 2
        return (first + g0 * ret + dg * ret0).real

    def out_of_model(self, lam):
        after = self.T - self.before - self.t
        surv = np.exp(-lam * after) * phi1(lam * self.t).real
        if self.loop is None:
            return surv
        r = self.r
        return surv * (1.0 - r * math.exp(-lam * self.loop)) / (
            1.0 - r * math.exp(-lam * (self.T + self.loop)))


class UpwindChain:
    """The mixed_cells chain as a dense count balance (module docstring)."""

    def __init__(self, times, loop=None, r=1.0):
        self.t = np.asarray(times, dtype=float)
        self.n = self.t.size
        self.loop, self.r = loop, float(r)

    def U(self, lam, s):
        n, t, a = self.n, self.t, lam + s
        u = np.zeros((n, n), dtype=complex)
        for i in range(n):
            u[i, i] = a + 1.0 / t[i]
            if i:
                u[i, i - 1] = -1.0 / t[i - 1]
        if self.loop is not None:
            u[0, n - 1] -= self.r * np.exp(-a * self.loop) / t[n - 1]
        return u

    def emission(self, lam, s):
        return lam * np.linalg.inv(self.U(lam, s))

    def difference(self, lam, s):
        """lam (U(0)^-1 - U(s)^-1) = lam U(0)^-1 (U(s) - U(0)) U(s)^-1, with
        U(s) - U(0) = s I + the loop entry's change (cancellation-free)."""
        du = s * np.eye(self.n, dtype=complex)
        if self.loop is not None:
            du[0, self.n - 1] += (self.r / self.t[-1]) * math.exp(-lam * self.loop) * (
                -np.expm1(-s * self.loop))
        u0inv = np.linalg.inv(self.U(lam, 0.0))
        return lam * u0inv @ du @ np.linalg.inv(self.U(lam, s))

    def derivative(self, lam):
        du = np.eye(self.n)
        if self.loop is not None:
            du[0, self.n - 1] += (self.r * self.loop / self.t[-1]) * math.exp(-lam * self.loop)
        u0inv = np.linalg.inv(self.U(lam, 0.0).real)
        return -lam * u0inv @ du @ u0inv

    def out_of_model(self, lam):
        p = 1.0 / (1.0 + lam * self.t)
        surv = np.array([np.prod(p[j:]) for j in range(self.n)])
        if self.loop is None:
            return surv
        r = self.r
        return surv * (1.0 - r * math.exp(-lam * self.loop)) / (
            1.0 - r * math.exp(-lam * self.loop) * np.prod(p))


# --------------------------------------------------------------- the MSRE net

C2_R = np.array([0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.485, 71.12, 73.66])
C1_R = np.array([0.0, 14.0, 28.0, 42.0, 56.0, 70.485, 71.12, 73.66])


def _c2_z():
    core = 170.027 * np.arange(21) / 20.0
    return np.concatenate([[-25.0, -18.75, -12.5, -6.25], core,
                           [176.27025, 182.5135, 188.75675, 195.0]])


def synthetic_volumes(layout='C2', seed=20261013):
    """Salt volumes on the card's C2 or C1 bins (D2: flat d = ir + nr iz, the
    core rings, the can, the downcomer; the heads below and above): annulus
    volumes times synthetic salt fractions (core rings about 0.22, varying by
    bin; the outer ring 0.30; the can dry in the core layers; the downcomer
    full; the heads 0.6-1.0, an outer corner of each dry). Not the deck's."""
    rng = np.random.default_rng(seed)
    if layout == 'C2':
        r, z, nl, nu = C2_R, _c2_z(), 4, 4
    else:
        z2 = _c2_z()
        z = np.concatenate([z2[[0, 2, 4]], z2[6:25:2], z2[[26, 28]]])
        r, nl, nu = C1_R, 2, 2
    nr, nz = r.size - 1, z.size - 1
    nc = nr - 2
    frac = np.zeros((nz, nr))
    for iz in range(nz):
        if nl <= iz < nz - nu:
            frac[iz, :nc] = 0.22 * (1.0 + 0.15 * rng.uniform(-1.0, 1.0, nc))
            frac[iz, nc - 1] = 0.30
            frac[iz, nr - 1] = 1.0
        else:
            frac[iz] = rng.uniform(0.6, 1.0, nr)
    frac[0, nr - 3:] = 0.0
    frac[nz - 1, nr - 2:] = 0.0
    vol = frac * (np.pi * np.diff(r ** 2))[None, :] * np.diff(z)[:, None]
    return vol.ravel(), {'nr': nr, 'nz': nz, 'nc': nc, 'nl': nl, 'nu': nu}


class MSRERef:
    """Renewal closed form of the card's D6 network (module docstring)."""

    def __init__(self, vol, lay, heads='mixed', tau_core=8.4, tau_circ=25.2, r=1.0):
        vol = np.asarray(vol, dtype=float)
        nr, nz, nc, nl, nu = (lay[k] for k in ('nr', 'nz', 'nc', 'nl', 'nu'))
        v2 = vol.reshape(nz, nr)
        core = list(range(nl, nz - nu))
        self.n, self.heads, self.r = vol.size, heads, float(r)
        self.rings = [[i + nr * iz for iz in core] for i in range(nc)]
        self.dc = [nr - 1 + nr * iz for iz in reversed(core)]          # flow -z
        self.lh = [ir + nr * iz for iz in range(nl) for ir in range(nr) if v2[iz, ir] > 0]
        self.uh = [ir + nr * iz for iz in range(nz - nu, nz) for ir in range(nr)
                   if v2[iz, ir] > 0]
        vr = np.array([vol[b].sum() for b in self.rings])
        self.Q = vr.sum() / tau_core
        self.f = vr / vr.sum()
        self.t = np.zeros(self.n)
        for i, b in enumerate(self.rings):
            self.t[b] = tau_core * vol[b] / vr[i]
        self.t[self.dc] = vol[self.dc] / self.Q
        self.tdc = float(self.t[self.dc].sum())
        self.tlh = float(vol[self.lh].sum() / self.Q)
        self.tuh = float(vol[self.uh].sum() / self.Q)
        self.tcore, self.tcirc = float(tau_core), float(tau_circ)
        self.tL = self.tcirc - (self.tdc + self.tlh + self.tcore + self.tuh)
        self.vlh = vol[self.lh] / vol[self.lh].sum()
        self.vuh = vol[self.uh] / vol[self.uh].sum()
        self.bins = np.array(sorted(self.dc + self.lh + self.uh + sum(self.rings, [])))
        self.vol = vol

    def _head(self, lam, a, tau, weights, created):
        """(emission per head bin, exit factor) of a unit entering the head
        (created=False) or created in it."""
        if self.heads == 'mixed':
            p = 1.0 / (1.0 + a * tau)
            return weights * lam * tau * p, p
        z = np.atleast_1d(a * tau)
        if created:
            return weights * lam * tau * phi2(z)[0], phi1(z)[0]
        return weights * lam * tau * phi1(z)[0], np.exp(-a * tau)

    def _seq(self, lam, a, bins):
        """A plug sequence: emission per bin of a unit entering it (ent), the
        entering -> leaving factor (thru), the emission W[k, j] of a unit
        created uniformly in residence time in bin j (own lam t_j phi2,
        downstream phi1(a t_j) e^{-a (B_k - B_{j+1})} lam t_k phi1(a t_k)) and
        its leaving factor out_j = phi1(a t_j) e^{-a (B_m - B_{j+1})}."""
        t = self.t[bins]
        m = t.size
        z = a * t
        p1, p2 = phi1(z), phi2(z)
        b = np.concatenate([[0.0], np.cumsum(t)])
        em = lam * t * p1
        ent = np.exp(-a * b[:-1]) * em
        low = np.tril(np.ones((m, m), dtype=bool), -1)
        gap = np.where(low, b[:-1][:, None] - b[1:][None, :], 0.0)
        w = np.where(low, p1[None, :] * np.exp(-a * gap) * em[:, None], 0.0)
        w[np.diag_indices(m)] = lam * t * p2
        out = p1 * np.exp(-a * (b[-1] - b[1:]))
        return ent, np.exp(-a * b[-1]), w, out

    def _assemble(self, lam, a):
        """(E, Phi, R, reg): the columns' first passes plus R_d reg/(1 - Phi)."""
        n = self.n
        loopf = self.r * np.exp(-a * self.tL)
        uh_in, uh_cr = (self._head(lam, a, self.tuh, self.vuh, c) for c in (False, True))
        lh_in, lh_cr = (self._head(lam, a, self.tlh, self.vlh, c) for c in (False, True))
        e_uh = np.zeros(n, dtype=complex)                  # a unit entering the upper head
        e_uh[self.uh] = uh_in[0]
        r_uh = uh_in[1] * loopf
        e_rg = np.zeros(n, dtype=complex)                  # a unit leaving the lower head
        r_rg = 0j
        seqs = []
        for i, bins in enumerate(self.rings):
            ent, thru, w, out = self._seq(lam, a, bins)
            seqs.append((bins, w, out))
            e_rg[bins] += self.f[i] * ent
            r_rg += self.f[i] * thru
        e_rg += r_rg * e_uh
        r_rg = r_rg * r_uh
        e_lh = np.zeros(n, dtype=complex)                  # a unit entering the lower head
        e_lh[self.lh] = lh_in[0]
        e_lh += lh_in[1] * e_rg
        r_lh = lh_in[1] * r_rg
        ent, thru, wdc, outdc = self._seq(lam, a, self.dc)
        reg = np.zeros(n, dtype=complex)                   # a unit entering the downcomer
        reg[self.dc] = ent
        reg += thru * e_lh
        phi = thru * r_lh
        e = np.zeros((n, n), dtype=complex)
        rr = np.zeros(n, dtype=complex)
        dc = np.asarray(self.dc)
        e[np.ix_(dc, dc)] = wdc
        e[:, dc] += np.outer(e_lh, outdc)
        rr[dc] = outdc * r_lh
        lh = np.asarray(self.lh)
        e[np.ix_(lh, lh)] = np.outer(lh_cr[0], np.ones(lh.size))
        e[:, lh] += lh_cr[1] * e_rg[:, None]
        rr[lh] = lh_cr[1] * r_rg
        for bins, w, out in seqs:
            bb = np.asarray(bins)
            e[np.ix_(bb, bb)] = w
            e[:, bb] += np.outer(e_uh, out)
            rr[bb] = out * r_uh
        uh = np.asarray(self.uh)
        e[np.ix_(uh, uh)] = np.outer(uh_cr[0], np.ones(uh.size))
        rr[uh] = uh_cr[1] * loopf
        e += np.outer(reg, rr) / (1.0 - phi)
        return e, phi, rr, loopf

    def emission(self, lam, s):
        return self._assemble(lam, lam + s)[0]

    def out_of_model(self, lam):
        """Decay in the loop or loss by r: U_d (1 - r e^{-lam tau_L})/(1 - Phi),
        U_d = R_d/(r e^{-lam tau_L}) the survival from creation to the loop
        entry; NaN outside the network."""
        _, phi, rr, loopf = self._assemble(lam, lam + 0j)
        out = np.full(self.n, np.nan)
        out[self.bins] = np.real(rr[self.bins] / loopf * (1.0 - loopf) / (1.0 - phi))
        return out

    def deviation(self):
        """(Z, pi): the deviation matrix of the unscaled N0 flow (mixed heads,
        r = 1) by regeneration at the downcomer inlet, and the stationary
        occupancy pi = V/V_circuit (module docstring)."""
        assert self.heads == 'mixed' and self.r == 1.0
        n, t = self.n, self.t
        m1 = self.tcirc
        m2 = m1 ** 2 + self.tlh ** 2 + self.tuh ** 2
        r0, r1 = np.zeros(n), np.zeros(n)
        A = 0.0
        for b in self.dc:
            r0[b], r1[b] = t[b], t[b] * A + t[b] ** 2 / 2.0
            A += t[b]
        r0[self.lh] = self.vlh * self.tlh
        r1[self.lh] = self.vlh * (self.tdc * self.tlh + self.tlh ** 2)
        for i, bins in enumerate(self.rings):
            A = self.tdc + self.tlh
            for b in bins:
                r0[b] += self.f[i] * t[b]
                r1[b] += self.f[i] * (t[b] * A + t[b] ** 2 / 2.0)
                A += t[b]
        a_uh = self.tdc + self.tlh + self.tcore
        r0[self.uh] = self.vuh * self.tuh
        r1[self.uh] = self.vuh * (a_uh * self.tuh + self.tuh ** 2)
        pi = r0 / m1
        zreg = r0 * m2 / (2.0 * m1 ** 2) - r1 / m1

        def heads_and_rings(F, rings=True):
            if rings:
                F[self.lh] += self.vlh * self.tlh
                for i, bins in enumerate(self.rings):
                    F[bins] += self.f[i] * t[bins]
            F[self.uh] += self.vuh * self.tuh
        z = np.zeros((n, n))
        for j, b in enumerate(self.dc):
            F = np.zeros(n)
            F[b] = t[b] / 2.0
            F[self.dc[j + 1:]] = t[self.dc[j + 1:]]
            heads_and_rings(F)
            er = t[b] / 2.0 + t[self.dc[j + 1:]].sum() + self.tlh + self.tcore + self.tuh + self.tL
            z[:, b] = F - pi * er + zreg
        for b in self.lh:
            F = np.zeros(n)
            heads_and_rings(F)
            z[:, b] = F - pi * (self.tlh + self.tcore + self.tuh + self.tL) + zreg
        for bins in self.rings:
            for j, b in enumerate(bins):
                F = np.zeros(n)
                F[b] = t[b] / 2.0
                F[bins[j + 1:]] = t[bins[j + 1:]]
                heads_and_rings(F, rings=False)
                er = t[b] / 2.0 + t[bins[j + 1:]].sum() + self.tuh + self.tL
                z[:, b] = F - pi * er + zreg
        for b in self.uh:
            F = np.zeros(n)
            heads_and_rings(F, rings=False)
            z[:, b] = F - pi * (self.tuh + self.tL) + zreg
        return z, pi


@pytest.fixture(scope='module')
def c2():
    vol, lay = synthetic_volumes('C2')
    return vol, lay


@pytest.fixture(scope='module')
def c1():
    vol, lay = synthetic_volumes('C1')
    return vol, lay


# ----------------------------------------------------------- generic network

def general_spec():
    """A network of every kind: plug 'a' -> mixed 'b' (0.6) and plug
    compartment 'c' (0.4); 'b' -> mixed_cells 'm'; 'c' -> loop (0.7) and exit
    (0.3); 'm' -> loop; loop (4 s, r = 0.8) -> 'a'; bin 7 stagnant; bin 10
    outside the network."""
    vol = np.array([1.0, 2.0, 1.5, 3.0, 1.0, 2.5, 0.5, 1.2, 0.8, 1.1, 0.0])
    regions = [{'id': 'a', 'kind': 'plug', 'bins': [0, 1, 2], 'times_s': [0.5, 1.0, 0.7]},
               {'id': 'b', 'kind': 'mixed', 'bins': [3, 4], 'residence_s': 2.0},
               {'id': 'c', 'kind': 'plug_compartment', 'bins': [5, 6], 'residence_s': 1.5},
               {'id': 's', 'kind': 'stagnant', 'bins': [7]},
               {'id': 'm', 'kind': 'mixed_cells', 'bins': [8, 9], 'times_s': [0.3, 0.6]}]
    conn = [{'from': 'a', 'to': 'b', 'fraction': 0.6}, {'from': 'a', 'to': 'c', 'fraction': 0.4},
            {'from': 'b', 'to': 'm', 'fraction': 1.0},
            {'from': 'c', 'to': 'loop', 'fraction': 0.7}, {'from': 'c', 'to': 'exit',
                                                            'fraction': 0.3},
            {'from': 'm', 'to': 'loop', 'fraction': 1.0},
            {'from': 'loop', 'to': 'a', 'fraction': 1.0}]
    return vol, regions, conn, {'time_s': 4.0, 'return_fraction': 0.8}


def general_reference(lam, s):
    """E(s) of general_spec from own element formulas and a dense solve of
    the inlet fluxes J = C (T o J) + C o (np.linalg.solve; not the
    implementation's elimination). Returns (E, L at s = 0 if s == 0)."""
    vol, regions, conn, loop = general_spec()
    n = vol.size
    a = lam + s
    nodes = ['a', 'b', 'c', 'm', 'loop']
    ix = {k: i for i, k in enumerate(nodes)}
    nn = len(nodes)
    W = np.zeros((n, n), dtype=complex)
    P = np.zeros((n, nn), dtype=complex)
    O = np.zeros((nn, n), dtype=complex)
    T = np.zeros(nn, dtype=complex)
    # plug 'a'
    ta = np.array([0.5, 1.0, 0.7])
    ba = [0, 1, 2]
    za = a * ta
    p1, p2 = phi1(za), phi2(za)
    for j in range(3):
        W[ba[j], ba[j]] = lam * ta[j] * p2[j]
        L = p1[j]
        for k in range(j + 1, 3):
            W[ba[k], ba[j]] = L * lam * ta[k] * p1[k]
            L = L * np.exp(-a * ta[k])
        O[ix['a'], ba[j]] = L
    L = 1.0 + 0j
    for k in range(3):
        P[ba[k], ix['a']] = L * lam * ta[k] * p1[k]
        L = L * np.exp(-a * ta[k])
    T[ix['a']] = L
    # mixed 'b' (memoryless: creation = inlet)
    vb = vol[[3, 4]] / vol[[3, 4]].sum()
    pb = 1.0 / (1.0 + a * 2.0)
    for j in (3, 4):
        W[[3, 4], j] = vb * lam * 2.0 * pb
        O[ix['b'], j] = pb
    P[[3, 4], ix['b']] = vb * lam * 2.0 * pb
    T[ix['b']] = pb
    # plug compartment 'c'
    vc = vol[[5, 6]] / vol[[5, 6]].sum()
    zc = np.atleast_1d(a * 1.5)
    for j in (5, 6):
        W[[5, 6], j] = vc * lam * 1.5 * phi2(zc)[0]
        O[ix['c'], j] = phi1(zc)[0]
    P[[5, 6], ix['c']] = vc * lam * 1.5 * phi1(zc)[0]
    T[ix['c']] = np.exp(-a * 1.5)
    # mixed_cells 'm' (memoryless cells: the inlet acts as creation in the first)
    tm = np.array([0.3, 0.6])
    em = UpwindChain(tm).emission(lam, s)
    pm = 1.0 / (1.0 + a * tm)
    W[np.ix_([8, 9], [8, 9])] = em
    O[ix['m'], 8] = pm[0] * pm[1]
    O[ix['m'], 9] = pm[1]
    P[[8, 9], ix['m']] = em[:, 0]
    T[ix['m']] = pm[0] * pm[1]
    # stagnant bin 7
    W[7, 7] = lam / a
    T[ix['loop']] = loop['return_fraction'] * np.exp(-a * loop['time_s'])
    C = np.zeros((nn, nn))
    ex = np.zeros(nn)
    for c in conn:
        if c['to'] == 'exit':
            ex[ix[c['from']]] += c['fraction']
        else:
            C[ix[c['to']], ix[c['from']]] += c['fraction']
    J = np.linalg.solve(np.eye(nn) - C * T[None, :], C @ O)
    E = W + P @ J
    out = None
    if s == 0:
        outflow = O + T[:, None] * J
        out = ex @ outflow + (1.0 - T[ix['loop']]) * J[ix['loop']]
        out[7] = 0.0
        out[10] = np.nan
        out = out.real
    return E, out


def general_network():
    vol, regions, conn, loop = general_spec()
    return flow.FlowNetwork(vol.size, regions, conn, loop, volumes=vol, label='general')


# ================================================================ elementary

@pytest.mark.parametrize('z', [0.0, 1e-9, 0.3 - 0.2j, 1.9, 1.999 + 0.05j, 2.0, 2.0001,
                               3.5 + 4.0j, 40.0, 0.02 + 250.0j, -0.5 + 1.0j])
def test_phi_functions_against_their_integral_representations(z):
    """phi_m(z) = int_0^1 (1 - x)^(m - 1) e^{-z x} dx / (m - 1)!, phi_m' =
    -int x (...) on both sides of the series/closed-form switch |z| = 2
    (quad with the QAWO weights of Im z): within 1e-12 relative."""
    zr, zi = float(np.real(z)), float(np.imag(z))

    def rep(m, deriv=False):
        def f(x):
            v = (1.0 - x) ** (m - 1) * math.exp(-zr * x) / math.factorial(m - 1)
            return -x * v if deriv else v
        kw = {'epsabs': 0.0, 'epsrel': 1e-13, 'limit': 400}
        if zi == 0.0:
            return complex(quad(f, 0, 1, **kw)[0])
        return complex(quad(f, 0, 1, weight='cos', wvar=zi, **kw)[0],
                       -quad(f, 0, 1, weight='sin', wvar=zi, **kw)[0])
    for fn, m, d in ((flow.phi1, 1, False), (flow.phi2, 2, False), (flow.dphi1, 1, True),
                     (flow.dphi2, 2, True)):
        got = complex(np.atleast_1d(fn(np.array([z])))[0])
        want = rep(m, d)
        assert abs(got - want) <= 1e-12 * abs(want), (fn.__name__, z, got, want)


@pytest.mark.parametrize('z0, w', [(0.3, 1e-9j), (0.3, 1e-3 + 2e-3j), (1.2, 0.5j), (1.4, 0.7),
                                   (1.6, 1e-10j), (2.5, 1e-7 - 3e-7j), (3.0, 40.0j),
                                   (0.01, 2.5j), (12.0, 1e-12j)])
def test_phi_difference_is_cancellation_free(z0, w):
    """phi_m(z0) - phi_m(z0 + w) = int_0^1 (1 - x)^(m-1) e^{-z0 x} (1 -
    e^{-w x}) dx / (m-1)! with 1 - e^{-w x} = -expm1(-w x) (no cancellation):
    within 1e-12 relative in every branch of flow.phi_difference."""
    def rep(m):
        def f(x, part):
            v = ((1.0 - x) ** (m - 1) * np.exp(-z0 * x) * (-np.expm1(-w * x))
                 / math.factorial(m - 1))
            return v.real if part == 0 else v.imag
        kw = {'epsabs': 0.0, 'epsrel': 1e-13, 'limit': 400}
        return complex(quad(f, 0, 1, args=(0,), **kw)[0], quad(f, 0, 1, args=(1,), **kw)[0])
    for m in (1, 2):
        got = complex(np.asarray(flow.phi_difference(m, z0, w))[()])
        want = rep(m)
        assert abs(got - want) <= 1e-12 * abs(want), (m, z0, w, got, want)


# ===================================================================== FL1

FL1_TIMES = 0.05 + 0.45 * np.random.default_rng(1).uniform(size=20)       # 20 bins [s]


@pytest.mark.parametrize('loop, r', [(10.0, 1.0), (10.0, 0.5), (None, 1.0)])
@pytest.mark.parametrize('kind', ['plug', 'mixed_cells'])
def test_fl1_channel_conservation_and_out_of_model(kind, loop, r):
    """FL1 on a 20-bin channel (plug and mixed_cells) with a 10 s loop (r = 1
    and 0.5) and with an open inlet: sum_d' E_f(0)[d', d] + L_f(d) = 1 within
    1e-13 for every bin and the six decay constants, E_f(0) >= 0; L_f equals
    the own closed form (survival to the outlet times (1 - r e^{-lambda
    tau_L})/(1 - r e^{-lambda T_circ})) and E_f(0) the own reference (plug:
    quadrature; mixed_cells: the dense upwind inverse) within 1e-13."""
    net = flow.channel_network(FL1_TIMES, kind=kind, loop_time_s=loop, return_fraction=r)
    ref = PlugQuad(FL1_TIMES, loop, r) if kind == 'plug' else UpwindChain(FL1_TIMES, loop, r)
    for lam in LAM6:
        e0 = net.emission(lam, 0.0)
        ell = net.out_of_model(lam)
        assert np.isrealobj(e0) and e0.min() >= 0.0
        assert np.abs(e0.sum(axis=0) + ell - 1.0).max() <= 1e-13, lam
        cons = net.conservation(lam)
        assert cons['max_abs_defect'] <= 1e-13 and cons['min_E0'] >= 0.0
        assert np.abs(ell - ref.out_of_model(lam)).max() <= 1e-13, lam
        want = ref.emission(lam, 0.0) if kind == 'plug' else ref.emission(lam, 0.0).real
        assert np.abs(e0 - want).max() <= 1e-13 * max(1.0, np.abs(want).max()), lam


@pytest.mark.parametrize('layout', ['C2', 'C1'])
@pytest.mark.parametrize('heads', ['mixed', 'plug_compartment'])
def test_fl1_msre_network_conservation(layout, heads, c2, c1):
    """FL1 on the default network N0 (and N1, plug-compartment heads) on
    synthetic C2- and C1-shaped volume sets: conservation within 1e-13 over
    every network bin, E(0) >= 0, L_f equal to the renewal closed form within
    1e-13 (only the loop loses: every path closes through it), columns of
    bins outside the network zero and their L NaN."""
    vol, lay = c2 if layout == 'C2' else c1
    net = flow.msre_network(vol, layout, heads=heads)
    ref = MSRERef(vol, lay, heads)
    assert np.array_equal(np.flatnonzero(net.covered), ref.bins)
    off = np.setdiff1d(np.arange(vol.size), ref.bins)
    for lam in LAM6:
        e0 = net.emission(lam, 0.0)
        ell = net.out_of_model(lam)
        cov = net.covered
        assert e0.min() >= 0.0
        assert np.abs(e0[:, cov].sum(axis=0) + ell[cov] - 1.0).max() <= 1e-13, lam
        assert net.conservation(lam)['max_abs_defect'] <= 1e-13
        assert np.abs(ell[cov] - ref.out_of_model(lam)[cov]).max() <= 1e-13, lam
        assert np.all(np.isnan(ell[off])) and not e0[:, off].any() and not e0[off].any()


def test_fl1_general_network_of_every_kind():
    """FL1 and the transfer on a network holding every region kind, a split,
    an exit fraction, a stagnant bin, a bin outside the network and a loop with
    r = 0.8: E(s) against the own element formulas and a dense inlet solve
    within 1e-13 relative (s = 0, i 1e-3, i, 1e2 i), conservation within
    1e-13, L against the own outflow balance, E(0) >= 0; the stagnant bin
    emits in itself only (lambda/(lambda + s))."""
    net = general_network()
    for lam in (0.0124, 0.0784, 3.01):
        for om in (0.0, 1e-3, 1.0, 1e2):
            e = net.emission(lam, 1j * om if om else 0.0)
            want, ell = general_reference(lam, 1j * om if om else 0.0)
            assert _rel_absmax(e, want) <= 1e-13, (lam, om)
            assert e[7, 7] == pytest.approx(lam / (lam + 1j * om), rel=1e-15, abs=0)
            assert not np.delete(e[:, 7], 7).any() and not np.delete(e[7], 7).any()
            if om == 0.0:
                got = net.out_of_model(lam)
                assert np.abs(got[:10] - ell[:10]).max() <= 1e-13 and np.isnan(got[10])
                assert e.min() >= 0.0
                assert net.conservation(lam)['max_abs_defect'] <= 1e-13


# ===================================================================== FL2

FL2_TIMES = 0.1 + 0.4 * np.random.default_rng(3).uniform(size=20)


@pytest.mark.parametrize('loop, r', [(None, 1.0), (10.0, 1.0), (10.0, 0.5)])
def test_fl2_plug_transfer_against_quadrature(loop, r):
    """FL2: the plug channel's E_f(s) (20 bins, graded times, open or with a 10
    s loop, r = 1 and 0.5) against scipy quad of lambda exp(-(lambda + s) t)
    over the residence windows (epsabs 1e-14): within 1e-10 of max|E| at omega
    in {1e-3, 1e-1, 1e1, 1e3} rad/s and lambda in {0.0124, 3.0} /s. The bins
    reach both branches of phi1/phi2 (|a t| from 1e-3 to 5e2)."""
    net = flow.channel_network(FL2_TIMES, kind='plug', loop_time_s=loop, return_fraction=r)
    ref = PlugQuad(FL2_TIMES, loop, r)
    z = np.abs(np.outer([0.0124 + 1e-3j, 3.0 + 1e3j], FL2_TIMES))
    assert z.min() < 2.0 < z.max()
    for lam in FL2_LAMBDA:
        for om in FL2_OMEGA:
            assert _rel_absmax(net.emission(lam, 1j * om), ref.emission(lam, om)) <= 1e-10, \
                (lam, om)


@pytest.mark.parametrize('loop, r', [(None, 1.0), (12.0, 1.0), (12.0, 0.4)])
def test_fl2_uniform_creation_against_uniform_source_exact(loop, r):
    """FL2: uniform creation density S in one plug channel on graded cells
    (speed 7 cm/s, transit dx/u per cell): the cell-average precursor density
    C_k = (E(s) (S vol))_k / (lambda vol_k) against
    transport.uniform_source_exact within 1e-12 (abs-max and pointwise), open
    inlet and loop (r = 1, 0.4)."""
    w = np.array([3.0, 5.0, 2.0, 4.0, 6.0, 2.5, 3.5, 1.5, 0.5, 4.5])
    mesh = Mesh1D(np.cumsum(w) - w / 2, w, float(w.sum()))
    u, src = 7.0, 0.7 - 0.2j
    net = flow.channel_network(w / u, kind='plug', loop_time_s=loop, return_fraction=r, volumes=w)
    for lam in FL2_LAMBDA + (0.0784,):
        for om in FL2_OMEGA:
            c = net.emission(lam, 1j * om) @ (src * w) / (lam * w)
            want = transport.uniform_source_exact(mesh, u, lam, om, src, loop, r)['cell_average']
            assert _rel_absmax(c, want) <= 1e-12, (lam, om)
            assert _rel_point(c, want) <= 1e-12, (lam, om)


@pytest.mark.parametrize('loop, r', [(None, 1.0), (10.0, 1.0), (10.0, 0.5)])
def test_mixed_cells_transfer_is_the_upwind_scheme(loop, r):
    """mixed_cells on graded times equals the dense inverse of the upwind
    count balance (transport.precursor_operator's scheme) within 1e-13 at s =
    i omega over 1e-3..1e3 rad/s."""
    t = FL2_TIMES[:12]
    net = flow.channel_network(t, kind='mixed_cells', loop_time_s=loop, return_fraction=r)
    ref = UpwindChain(t, loop, r)
    for lam in (0.0124, 0.0784, 3.0):
        for om in (1e-3, 1e-1, 1e1, 1e3):
            assert _rel_absmax(net.emission(lam, 1j * om), ref.emission(lam, 1j * om)) <= 1e-13


@pytest.mark.parametrize('kind, loop, r', [('plug', 10.0, 1.0), ('plug', None, 1.0),
                                           ('plug', 10.0, 0.5), ('mixed_cells', 10.0, 1.0),
                                           ('mixed_cells', None, 1.0)])
def test_emission_difference_is_cancellation_free(kind, loop, r):
    """E(0) - E(s) (the solver's dA) against the own cancellation-free
    references (plug: windows with 1 - e^{-i omega t} = 2 sin^2 + i sin;
    mixed_cells: the resolvent identity) within 1e-12 of its own max, from
    1e-9 to 1e3 rad/s: at 1e-9 rad/s a plain subtraction keeps no digit.
    emission_pair returns (E(s), the difference)."""
    t = FL2_TIMES[:8]
    net = flow.channel_network(t, kind=kind, loop_time_s=loop, return_fraction=r)
    ref = PlugQuad(t, loop, r) if kind == 'plug' else UpwindChain(t, loop, r)
    for lam in FL2_LAMBDA:
        for om in (1e-9, 1e-6, 1e-3, 1.0, 1e3):
            got = net.emission_difference(lam, 1j * om)
            want = ref.difference(lam, om) if kind == 'plug' else ref.difference(lam, 1j * om)
            assert _rel_absmax(got, want) <= 1e-12, (lam, om)
            e, d = net.emission_pair(lam, 1j * om)
            assert np.array_equal(d, got) and np.array_equal(e, net.emission(lam, 1j * om))
    assert not net.emission_difference(0.0124, 0.0).any()


def test_emission_difference_on_the_general_and_msre_networks(c2):
    """E(0) - E(s) of the general network and of N0 on C2 against the own
    closed forms subtracted at 1e-2..1e2 rad/s (where the subtraction keeps
    about 12 digits): within 1e-10 of max|E(0) - E(s)|."""
    vol, lay = c2
    pairs = [(general_network(), lambda lam, s: general_reference(lam, s)[0]),
             (flow.msre_network(vol, 'C2'), MSRERef(vol, lay).emission)]
    for net, ref in pairs:
        for lam in (0.0124, 3.01):
            e0 = ref(lam, 0.0)
            for om in (1e-2, 1.0, 1e2):
                want = e0 - ref(lam, 1j * om)
                assert _rel_absmax(net.emission_difference(lam, 1j * om), want) <= 1e-10


# =============================================================== MSRE (D6)

@pytest.mark.parametrize('layout', ['C2', 'C1'])
@pytest.mark.parametrize('heads', ['mixed', 'plug_compartment'])
def test_msre_network_transfer_against_the_renewal_closed_form(layout, heads, c2, c1):
    """N0 (well-mixed heads) and N1 (plug-compartment heads) on synthetic C2
    and C1 volume sets against the renewal closed form (module docstring) at
    s = 0, 1e-3 i, i and 1e2 i: within 1e-12 of max|E|. Tests the per-bin
    plug times (core: tau_core V_bin/V_ring; downcomer: V_bin/Q, flowing -z),
    the head residences V_head/Q with emission by salt volume, the ring split
    V_ring/V_core, the loop time and recirculation to all orders."""
    vol, lay = c2 if layout == 'C2' else c1
    net = flow.msre_network(vol, layout, heads=heads)
    ref = MSRERef(vol, lay, heads)
    for lam in (0.0124, 0.0784, 3.01):
        for om in (0.0, 1e-3, 1.0, 1e2):
            s = 1j * om if om else 0.0
            assert _rel_absmax(net.emission(lam, s), ref.emission(lam, s)) <= 1e-12, (lam, om)


def test_msre_network_d6_parameters(c2):
    """D6 by hand: Q = V_core/8.4 s; tau_dc, tau_LH, tau_UH = V/Q; tau_L =
    25.2 - (tau_dc + tau_LH + 8.4 + tau_UH) > 0; the regions (downcomer from
    the top core layer down, rings bottom-up, heads every salted bin of their
    layers), their times, the lower-head split V_ring/V_core, return fraction
    1, the network label N0/N1, the circuit volume Q x 25.2 s; times scale
    with tau_core and tau_circuit."""
    vol, lay = c2
    ref = MSRERef(vol, lay)
    for heads, label in (('mixed', 'N0'), ('plug_compartment', 'N1')):
        net = flow.msre_network(vol, 'C2', heads=heads)
        m = net.meta
        assert m['network'] == label and net.label == f'MSRE {label}'
        assert m['flow_rate_cm3_s'] == pytest.approx(ref.Q, rel=1e-15)
        for key, want in (('tau_downcomer_s', ref.tdc), ('tau_lower_head_s', ref.tlh),
                          ('tau_upper_head_s', ref.tuh), ('tau_loop_s', ref.tL)):
            assert m[key] == pytest.approx(want, rel=1e-13), key
        assert ref.tL > 0
        assert m['volume_circuit_cm3'] == pytest.approx(ref.Q * 25.2, rel=1e-15)
        rec = net.record()
        reg = {g['id']: g for g in rec['regions']}
        assert reg['downcomer']['bins'] == ref.dc and reg['downcomer']['kind'] == 'plug'
        assert np.allclose(reg['downcomer']['times_s'], ref.t[ref.dc], rtol=1e-15, atol=0)
        for i, bins in enumerate(ref.rings):
            assert reg[f'ring_{i}']['bins'] == bins
            assert reg[f'ring_{i}']['transit_time_s'] == pytest.approx(8.4, rel=1e-14)
        assert reg['lower_head']['bins'] == ref.lh and reg['upper_head']['bins'] == ref.uh
        assert reg['lower_head']['kind'] == heads
        assert reg['upper_head']['residence_s'] == pytest.approx(ref.tuh, rel=1e-14)
        split = {c['to']: c['fraction'] for c in rec['connections'] if c['from'] == 'lower_head'}
        assert np.allclose([split[f'ring_{i}'] for i in range(lay['nc'])], ref.f, rtol=1e-15,
                           atol=0)
        assert rec['loop'] == {'time_s': pytest.approx(ref.tL, rel=1e-13), 'return_fraction': 1.0}
        times = net.circuit_time()
        assert sum(times[k] for k in ('downcomer', 'lower_head', 'ring_0', 'upper_head', 'loop')) \
            == pytest.approx(25.2, rel=1e-14)
    fast = flow.msre_network(vol, 'C2', tau_core_s=8.4e-6, tau_circuit_s=25.2e-6)
    assert fast.meta['tau_loop_s'] == pytest.approx(ref.tL * 1e-6, rel=1e-9)


# ===================================================================== FL5

FL5_OMEGA = (1e-3, 1e-2, 1e-1, 1.0)
FL5_SCALES = (1e-6, 1e-8, 1e-10)


@pytest.fixture(scope='module')
def fl5(c2):
    vol, lay = c2
    ref = MSRERef(vol, lay)
    z, pi = ref.deviation()
    out = {}
    nb = ref.bins
    for lam in LAM6:
        for om in FL5_OMEGA:
            s = 1j * om
            lim = pi[nb][:, None] * (lam / (lam + s)) * np.ones((1, nb.size))
            for eps in FL5_SCALES:
                net = flow.msre_network(vol, 'C2', tau_core_s=8.4 * eps, tau_circuit_s=25.2 * eps)
                out[lam, om, eps] = net.emission(lam, s)[np.ix_(nb, nb)] - lim
            out[lam, om, 'lim'] = lim
    return {'dev': out, 'Z': z[np.ix_(nb, nb)], 'pi': pi[nb], 'ref': ref, 'vol': vol}


def test_fl5_limit_occupancy_is_the_salt_volume_share(fl5):
    """The well-mixed limit's weights pi_d' = V_d'/V_circuit (V_circuit = Q x
    25.2 s): the regeneration occupancy r0/m1 equals them, and they sum to 1 -
    tau_L/tau_circ (the loop holds the rest)."""
    ref, pi = fl5['ref'], fl5['pi']
    assert np.abs(pi / (fl5['vol'][ref.bins] / (ref.Q * ref.tcirc)) - 1.0).max() <= 1e-13
    assert pi.sum() == pytest.approx(1.0 - ref.tL / ref.tcirc, rel=1e-14)


def test_fl5_first_order_convergence_to_the_well_mixed_limit(fl5):
    """FL5 as restated by the owner after the results (2026-10-13): with every
    time of N0 scaled by eps = 1e-6, 1e-8, 1e-10 the deviation from the
    well-mixed closed form E = (V_d'/V_circuit) lambda/(lambda + s) is eps x
    the analytic first-pass coefficient lambda Z[d', d] (Z derived here by
    regeneration, module docstring): coefficient within 1 % (abs-max over the
    network bins) at every scale, six decay constants, omega in 1e-3..1 rad/s,
    and the observed order of the deviation between consecutive scales in
    [0.99, 1.01]."""
    dev, z = fl5['dev'], fl5['Z']
    worst = 0.0
    for lam in LAM6:
        c = lam * z
        for om in FL5_OMEGA:
            norms = []
            for eps in FL5_SCALES:
                d = dev[lam, om, eps]
                err = np.abs(d / eps - c).max() / np.abs(c).max()
                worst = max(worst, err)
                assert err <= 1e-2, (lam, om, eps, err)
                norms.append(np.abs(d).max())
            for a_, b_ in zip(norms[:-1], norms[1:]):
                order = math.log10(a_ / b_) / 2.0
                assert 0.99 <= order <= 1.01, (lam, om, order)
    assert worst <= 1e-3          # measured 2.4e-5 (owl): the 1 % gate holds with margin


def test_fl5_limit_at_the_smallest_scale_and_the_original_criterion(fl5):
    """FL5's limit itself at eps = 1e-10 within 1e-6 relative, pointwise, at
    every network bin, decay constant and omega in 1e-3..1 rad/s; its value is
    the analytic eps |a Z/pi| to 1e-3 (deterministic, not roundoff: the largest,
    8.7e-7 at lambda = 3.01, omega = 1 on this set, comes from the innermost
    ring's first pass, so this limit holds by a factor of 1.15 only). The
    original FL5 (1e-4 relative at eps = 1e-6, the preregistered value)
    fails on this set as recorded (pointwise 8.3e-3 at lambda = 3.01, omega
    = 1e-3)."""
    dev, z, pi = fl5['dev'], fl5['Z'], fl5['pi']
    for lam in LAM6:
        for om in FL5_OMEGA:
            lim = dev[lam, om, 'lim']
            rel = np.abs(dev[lam, om, 1e-10] / lim).max()
            pred = 1e-10 * np.abs((lam + 1j * om) * z / pi[:, None]).max()
            assert rel <= 1e-6, (lam, om, rel)
            assert rel == pytest.approx(pred, rel=1e-3)
    assert np.abs(dev[3.01, 1e-3, 1e-6] / dev[3.01, 1e-3, 'lim']).max() > 1e-4


# ===================================================================== FL6

def _complex_step(fn, h=H_STEP):
    return np.imag(fn(1j * h)) / h


@pytest.mark.parametrize('which', ['plug_loop', 'plug_open', 'cells_loop', 'general', 'N0', 'N1'])
def test_fl6_emission_derivative(which, c2):
    """FL6: dE_f/ds(0) (analytic) against a complex step of the network's E
    (h = 1e-8 rad/s) within 1e-10 of max|E'|, and against the own references'
    derivatives (plug: -int t lambda e^{-lambda t} w(t) dt with the loop's
    geometric factor differentiated; mixed_cells: -lambda U^-1 U' U^-1; the
    general network and N0/N1: a complex step of the own closed forms)."""
    vol, lay = c2
    t = FL2_TIMES[:10]
    nets = {'plug_loop': (flow.channel_network(t, loop_time_s=10.0, return_fraction=0.5),
                          PlugQuad(t, 10.0, 0.5).derivative),
            'plug_open': (flow.channel_network(t), PlugQuad(t).derivative),
            'cells_loop': (flow.channel_network(t, kind='mixed_cells', loop_time_s=10.0),
                           UpwindChain(t, 10.0).derivative),
            'general': (general_network(),
                        lambda lam: _complex_step(lambda s: general_reference(lam, s)[0])),
            'N0': (flow.msre_network(vol, 'C2'),
                   lambda lam: _complex_step(lambda s: MSRERef(vol, lay).emission(lam, s))),
            'N1': (flow.msre_network(vol, 'C2', heads='plug_compartment'),
                   lambda lam: _complex_step(
                       lambda s: MSRERef(vol, lay, 'plug_compartment').emission(lam, s)))}
    net, own = nets[which]
    for lam in FL2_LAMBDA:
        d = net.emission_derivative(lam)
        assert np.isrealobj(d)
        assert _rel_absmax(d, _complex_step(lambda s: net.emission(lam, s))) <= 1e-10, lam
        assert _rel_absmax(d, own(lam)) <= 1e-10, lam


# ============================================================ FL3 (V9a)

def lap_reflecting(widths, D):
    """FV div(D grad), reflecting ends: face flux D (phi_i+1 - phi_i)/h_i over
    the centre distance h_i, divided by each cell's own width."""
    w = np.asarray(widths, dtype=float)
    n = w.size
    lap = np.zeros((n, n))
    for i in range(n - 1):
        c = D / (0.5 * (w[i] + w[i + 1]))
        lap[i, i] -= c / w[i]
        lap[i, i + 1] += c / w[i]
        lap[i + 1, i + 1] -= c / w[i + 1]
        lap[i + 1, i] += c / w[i + 1]
    return lap


class FlowFV:
    """Own dense FV of the flowing 1-G reflecting slab (module docstring):
    neutron rows (s/v + Sigma_a - L - (1 - beta) nu_Sigma_f/k) phi - sum_f
    lambda_f C_f, precursor rows -beta_f nu_Sigma_f/k phi + U_f(s) C_f with the
    upwind rows (rates u/w_i) and the loop entry -(u/w_0) r e^{-a tau_L}
    C_{n-1}. k_flow and the steady flux at unit birth rate are its own."""

    def __init__(self, widths, medium, precursors, loop=None, r=1.0):
        self.w = np.asarray(widths, dtype=float)
        n = self.n = self.w.size
        self.D, self.v, self.sa, self.nsf, self.u = (float(medium[k]) for k in
                                                     ('D', 'v', 'sigma_a', 'nu_sigma_f', 'u'))
        self.beta = np.array([float(p['beta']) for p in precursors])
        self.lam = np.array([float(p['lambda']) for p in precursors])
        self.bt = float(self.beta.sum())
        self.loop, self.r = loop, float(r)
        self.L = lap_reflecting(self.w, self.D)
        self.A = self.sa * np.eye(n) - self.L
        # births per cell b obey b = [(1 - beta) I + sum_f beta_f E_f(0)] P b / k with
        # P = nu_Sigma_f vol A^-1 vol^-1 and E_f(0) = lambda_f vol U_f(0)^-1 vol^-1
        p = self.nsf * self.w[:, None] * np.linalg.inv(self.A) / self.w[None, :]
        b = (1.0 - self.bt) * np.eye(n)
        for bf, lf in zip(self.beta, self.lam):
            b = b + bf * lf * self.w[:, None] * np.linalg.inv(self.U(lf, 0.0).real) \
                / self.w[None, :]
        ev, vec = np.linalg.eig(b @ p)
        i = int(np.argmax(ev.real))
        self.k = float(ev[i].real)
        x0 = np.abs(vec[:, i].real)
        self.x0 = x0 / x0.sum()                       # births per cell, unit birth rate
        self.phi0 = np.linalg.solve(self.A, self.x0 / self.w)
        self.nsfc = self.nsf / self.k

    def U(self, lam, s):
        n, a = self.n, lam + s
        rate = self.u / self.w
        m = np.zeros((n, n), dtype=complex)
        for i in range(n):
            m[i, i] = a + rate[i]
            if i:
                m[i, i - 1] = -rate[i]
        if self.loop is not None:
            m[0, n - 1] -= rate[0] * self.r * np.exp(-a * self.loop)
        return m

    def block(self, om):
        n, c, s = self.n, self.lam.size, 1j * om
        m = np.zeros((n * (1 + c), n * (1 + c)), dtype=complex)
        m[:n, :n] = (s / self.v + self.sa - (1.0 - self.bt) * self.nsfc) * np.eye(n) - self.L
        for f in range(c):
            sl = slice(n * (1 + f), n * (2 + f))
            m[:n, sl] = -self.lam[f] * np.eye(n)
            m[sl, :n] = -self.beta[f] * self.nsfc * np.eye(n)
            m[sl, sl] = self.U(self.lam[f], s)
        return m


def _region_mask(n, region):
    m = np.zeros(n)
    m[np.arange(n) if region is None else np.asarray(region)] = 1.0
    return m


def fl3_specs(n):
    q1, half = list(range(n // 4)), list(range(n // 2, n))
    shape = np.linspace(1.0, 2.0, n) * (1.0 + 0.3j)
    modes = [('nu', None, 'all'), ('nu', q1, 'all'), ('nu', half, 'delayed'),
             ('nu', None, 'prompt'), ('abs', None, None), ('abs', half, None),
             ('src', None, None), ('src', q1, None), ('src', None, shape)]
    dets = [('births', None, 'absolute'), ('births', q1, 'absolute'), ('births', half, 'own'),
            ('production', None, 'absolute'), ('production', half, 'own'),
            ('flux', None, 'absolute'), ('flux', q1, 'absolute'), ('flux', half, 'own')]
    return modes, dets


def fl3_tfm_objects(model, mspecs, dspecs):
    modes, dets = [], []
    for kind, region, extra in mspecs:
        if kind == 'nu':
            modes.append(tfm.ProductionScalingMode(extra, region=region))
        elif kind == 'abs':
            modes.append(tfm.AbsorptionMode(region=region, one_group=True))
        elif extra is None:
            modes.append(tfm.SourceMode(region=region))
        else:
            modes.append(tfm.SourceMode(region=region, shape=extra))
    for kind, region, norm in dspecs:
        dets.append(mf.FluxDetector(model, region=region, normalize=norm) if kind == 'flux'
                    else tfm.Detector(kind, region=region, normalize=norm))
    return modes, dets


def fl3_reference(ref, omega, mspecs, dspecs, grouping='pooled'):
    """K_FV[omega, det, mode] of the own FV (module docstring): nu modes b_n =
    (1 - beta) dnsf w phi0 (types all/prompt), b_C,f = beta_f dnsf w phi0
    (all/delayed), dnsf = nu_Sigma_f/k, extra production = the scaled types'
    share x dnsf w phi0; closure B b_n = -Sigma_a w phi0; source b_n = q/vol
    with q the prompt-born steady births (sum 1; total births for 'blind') or
    the given shape. births = ((1 - beta) dnsf phi + sum lambda C) vol + the
    mode's own births; production = (dnsf phi) vol + extra; flux = phi vol;
    'own' divides by the steady value."""
    n, c = ref.n, ref.lam.size
    phi0, nsfc = ref.phi0, ref.nsfc
    q_prompt = (1.0 - ref.bt) * nsfc * phi0 * ref.w
    q_default = ref.x0 if grouping == 'blind' else q_prompt / q_prompt.sum()
    rhs, own_b, own_p = [], [], []
    for kind, region, extra in mspecs:
        wv = _region_mask(n, region)
        bn = np.zeros(n, dtype=complex)
        bc = np.zeros((c, n), dtype=complex)
        ob = np.zeros(n, dtype=complex)
        op_ = np.zeros(n, dtype=complex)
        if kind == 'nu':
            pert = nsfc * wv * phi0
            if extra in ('all', 'prompt'):
                bn = (1.0 - ref.bt) * pert + 0j
            if extra in ('all', 'delayed'):
                bc = np.array([bf * pert for bf in ref.beta], dtype=complex)
            share = {'all': 1.0, 'prompt': 1.0 - ref.bt, 'delayed': ref.bt}[extra]
            op_ = share * pert + 0j
            ob = bn.copy()
        elif kind == 'abs':
            bn = -ref.sa * wv * phi0 + 0j
        else:
            q = q_default if extra is None else np.asarray(extra)
            bn = (q * wv) / ref.w + 0j
            ob = bn.copy()
        rhs.append(np.concatenate([bn, bc.ravel()]))
        own_b.append(ob)
        own_p.append(op_)
    rhs = np.array(rhs).T
    st_b, st_p, st_f = ref.x0, nsfc * phi0 * ref.w, phi0 * ref.w
    out = np.empty((len(omega), len(dspecs), len(mspecs)), dtype=complex)
    for wi, om in enumerate(omega):
        x = np.linalg.solve(ref.block(om), rhs)
        for mi in range(len(mspecs)):
            phi, cc = x[:n, mi], x[n:, mi].reshape(c, n)
            births = ((1.0 - ref.bt) * nsfc * phi + ref.lam @ cc) * ref.w + own_b[mi] * ref.w
            prod = nsfc * phi * ref.w + own_p[mi] * ref.w
            dens = {'births': (births, st_b), 'production': (prod, st_p),
                    'flux': (phi * ref.w, st_f)}
            for di, (kind, region, norm) in enumerate(dspecs):
                mask = _region_mask(n, region)
                val, steady = dens[kind]
                out[wi, di, mi] = mask @ val / (mask @ steady if norm == 'own' else 1.0)
    return out


FL3_OMEGA = tfm.REPORTING_OMEGA[tfm.REPORTING_OMEGA <= 1e3]


def _v9_model(loop, r, transport='mixed_cells', n=64, length=100.0):
    mat = config.load_yaml(FLOW_MATERIAL)
    mesh = slab_1d(length, n)
    return mf.ManufacturedFlowTFM(mesh, mat['medium'], mat['precursors'], loop_time_s=loop,
                                  return_fraction=r, transport=transport), mat


@pytest.fixture(scope='module', params=[(40.0, 1.0), (None, 1.0)], ids=['loop40', 'open'])
def v9a(request):
    loop, r = request.param
    model, mat = _v9_model(loop, r)
    ref = FlowFV(model.mesh.cell_widths, mat['medium'], mat['precursors'], loop, r)
    mspecs, dspecs = fl3_specs(model.n)
    return {'model': model, 'ref': ref, 'mspecs': mspecs, 'dspecs': dspecs, 'loop': loop,
            'r': r, 'mat': mat, 'want': fl3_reference(ref, FL3_OMEGA, mspecs, dspecs)}


def test_fl3_own_fv_block_is_flowing_coupled_block(v9a):
    """The own FV block equals flowing.coupled_block (nu_Sigma_f/k_flow, the
    loop or open inlet) to 1e-15 of its largest entry, and the own steady
    state is the manufactured model's: k_flow within 1e-13, births per cell
    and the steady flux within 1e-12 relative (two eigensolvers)."""
    model, ref = v9a['model'], v9a['ref']
    medc = dict(v9a['mat']['medium'], nu_sigma_f=ref.nsfc)
    for om in (1e-2, 1.0, 1e3):
        blk = np.asarray(flowing.coupled_block(model.mesh, medc, v9a['mat']['precursors'], om,
                                               v9a['loop'], v9a['r']).toarray())
        assert _rel_absmax(ref.block(om), blk) <= 1e-15
    assert model.k == pytest.approx(ref.k, rel=1e-13, abs=0)
    assert _rel_absmax(model.x0, ref.x0) <= 1e-12
    assert _rel_absmax(model.phi0, ref.phi0) <= 1e-12
    assert model.nu_sigma_f_critical == pytest.approx(ref.nsfc, rel=1e-13, abs=0)


def test_fl3_card_right_hand_sides_and_solve_coupled(v9a):
    """The right-hand sides written out for the own FV are the card's:
    perturbations.fission_forcing (nu mode, delta = nu_Sigma_f/k_flow, a
    regional shape) and perturbations.absorption_source (closure B, delta =
    Sigma_a) give them to 1e-15; flowing.solve_coupled with them equals the
    own dense solve within 1e-9, 1e-10 and 1e-12 at 1e-2, 1 and 1e3 rad/s
    (the near-critical solve amplifies roundoff towards DC: measured 2e-11,
    1.2e-12 and 4e-15 at most on owl, native and Haswell)."""
    from msrnoise import perturbations
    model, ref, mat = v9a['model'], v9a['ref'], v9a['mat']
    n = ref.n
    w = _region_mask(n, list(range(n // 4)))
    pert = ref.nsfc * w * ref.phi0
    bn, bc = perturbations.fission_forcing(ref.phi0, w, ref.nsfc, mat['precursors'])
    scale = np.abs(pert).max()
    assert np.abs(bn[0] - (1.0 - ref.bt) * pert).max() <= 1e-15 * scale
    assert np.abs(np.asarray(bc) - np.array([b * pert for b in ref.beta])).max() <= 1e-15 * scale
    ba = perturbations.absorption_source(ref.phi0, w, ref.sa)
    assert np.abs(ba[0] + ref.sa * w * ref.phi0).max() <= 1e-15 * np.abs(ref.sa * ref.phi0).max()
    medc = dict(mat['medium'], nu_sigma_f=ref.nsfc)
    for om, tol in ((1e-2, 1e-9), (1.0, 1e-10), (1e3, 1e-12)):
        phi, cc = flowing.solve_coupled(model.mesh, medc, mat['precursors'], om, v9a['loop'],
                                        v9a['r'], source_n=bn, source_c=bc)
        x = np.linalg.solve(ref.block(om), np.concatenate([bn[0], np.asarray(bc).ravel()]))
        assert _rel_absmax(phi, x[:n]) <= tol, om
        assert _rel_absmax(np.concatenate([np.ravel(c) for c in cc]), x[n:]) <= tol, om

def test_fl3_v9a_identity_exact_tfm_equals_the_flowing_fv_block(v9a):
    """FL3 (V9a): ManufacturedFlowTFM with mixed_cells on the FV mesh
    (msr_1g_flowing, 100 cm, 64 cells, reflecting; loop 40 s, r = 1, and an
    open inlet): births, production and flux detectors (absolute, regional,
    own) for the nu (all, regional, delayed-only, prompt-only), closure-B
    absorption (uniform, regional) and source (default, regional, complex
    shape) modes against the own FV: max pointwise relative error <= 1e-9 at
    the 51 reporting omega in [1e-2, 1e3] rad/s; backward error <= 1e-12.
    The model's own FV reference (fv_response, the gate's) equals it too."""
    model = v9a['model']
    modes, dets = fl3_tfm_objects(model, v9a['mspecs'], v9a['dspecs'])
    r = tfm.solve(model.operator('pooled', 'exact'), FL3_OMEGA, modes, dets)
    assert _rel_point(r.K, v9a['want']) <= 1e-9
    assert r.backward_error.max() <= 1e-12
    fv = model.fv_response(FL3_OMEGA, modes, dets)
    assert _rel_point(fv['K'], v9a['want']) <= 1e-9
    assert fv['backward_error'].max() <= 1e-13
    assert fv['medium']['nu_sigma_f'] == pytest.approx(v9a['ref'].nsfc, rel=1e-13, abs=0)


@pytest.mark.parametrize('loop, r', [(3.0, 0.6), (None, 1.0)])
def test_fl3_graded_noncritical_two_families_every_grouping(loop, r):
    """FL3 where a missing factor shows: graded 12 cells, D = 1.3 cm, k_static
    = 1.3, two families, u = 15 cm/s, a 3 s loop with r = 0.6 and an open
    inlet; groupings pooled, family and blind (the blind source default is
    the total births): pointwise <= 1e-9 at the reporting omega <= 1e3; the
    model's fv_response for each grouping too."""
    mesh = Mesh1D(np.cumsum(GRADED) - GRADED / 2, GRADED, float(GRADED.sum()))
    model = mf.ManufacturedFlowTFM(mesh, MED_K13, PREC_2, loop_time_s=loop, return_fraction=r)
    ref = FlowFV(GRADED, MED_K13, PREC_2, loop, r)
    assert model.k == pytest.approx(ref.k, rel=1e-13, abs=0)
    assert abs(ref.k / 1.3 - 1.0) > 1e-3                    # flow is visible in k
    mspecs, dspecs = fl3_specs(model.n)
    for grouping in ('pooled', 'family', 'blind'):
        want = fl3_reference(ref, FL3_OMEGA, mspecs, dspecs, grouping)
        modes, dets = fl3_tfm_objects(model, mspecs, dspecs)
        res = tfm.solve(model.operator(grouping, 'exact'), FL3_OMEGA, modes, dets)
        assert _rel_point(res.K, want) <= 1e-9, grouping
        fv = model.fv_response(FL3_OMEGA, modes, dets, grouping=grouping)
        assert _rel_point(fv['K'], want) <= 1e-9, grouping


# ------------------------------------------- own assembly of the flowing K

class OwnFlowK:
    """K_flow(s) of a manufactured flowing model on the pooled states (both
    groups on every cell): rows of the prompt-born group (1 - beta) P(s), of
    the delayed-born group sum_f beta_f E_f(s) P(s), every column of both
    groups, divided by k; P(s) = nu_Sigma_f vol (s/v + A)^-1 vol^-1 from the
    own Laplacian; E_f from the own chain (mixed_cells) or the quadrature
    (plug). 'flight' freezes E at 0, 'delay' freezes P at 0."""

    def __init__(self, widths, medium, precursors, loop, r, transport):
        self.w = np.asarray(widths, dtype=float)
        n = self.n = self.w.size
        self.v, self.nsf = float(medium['v']), float(medium['nu_sigma_f'])
        self.A = float(medium['sigma_a']) * np.eye(n) - lap_reflecting(self.w, medium['D'])
        self.beta = np.array([float(p['beta']) for p in precursors])
        self.lam = np.array([float(p['lambda']) for p in precursors])
        times = self.w / float(medium['u'])
        self.chain = (UpwindChain(times, loop, r) if transport == 'mixed_cells'
                      else PlugQuad(times, loop, r))
        self.transport = transport
        self._e = {}
        self.k = None
        k0 = self.matrix(0.0)
        ev, vr = np.linalg.eig(k0.real)
        i = int(np.argmax(ev.real))
        self.k = float(ev[i].real)
        el, vl = np.linalg.eig(k0.real.T)
        j = int(np.argmax(el.real))
        x0 = np.abs(vr[:, i].real)
        self.x0 = x0 / x0.sum()
        psi = np.abs(vl[:, j].real)
        self.psi = psi / (psi @ self.x0)

    def P(self, s):
        return self.nsf * self.w[:, None] * np.linalg.inv(s / self.v * np.eye(self.n) + self.A) \
            / self.w[None, :]

    def E(self, f, s):
        key = (f, complex(s))
        if key not in self._e:
            lam = self.lam[f]
            self._e[key] = (self.chain.emission(lam, s) if self.transport == 'mixed_cells'
                            else self.chain.emission(lam, complex(s).imag))
        return self._e[key]

    def matrix(self, s, part='all'):
        ps = self.P(s) if part != 'delay' else self.P(0.0)
        top = (1.0 - self.beta.sum()) * ps if part != 'delay' else np.zeros((self.n, self.n))
        bot = sum(self.beta[f] * (self.E(f, s) if part != 'flight' else self.E(f, 0.0)) @ ps
                  for f in range(self.lam.size))
        col = np.vstack([top, bot])
        out = np.hstack([col, col])
        return out if self.k is None else out / self.k


@pytest.fixture(scope='module', params=['mixed_cells', 'plug'])
def graded_flow(request):
    mesh = Mesh1D(np.cumsum(GRADED) - GRADED / 2, GRADED, float(GRADED.sum()))
    model = mf.ManufacturedFlowTFM(mesh, MED_K13, PREC_2, loop_time_s=3.0, return_fraction=0.6,
                                   transport=request.param)
    own = OwnFlowK(GRADED, MED_K13, PREC_2, 3.0, 0.6, request.param)
    return model, model.operator('pooled', 'exact'), own


def test_flowing_operator_equals_the_own_assembly(graded_flow):
    """The flowing operator's K(s), K_times, dA(s) and dA_times against the own
    assembly K_flow = (1/k)[(1 - beta) P; sum_f beta_f E_f P] (graded D = 1.3
    slab, loop 3 s, r = 0.6; mixed_cells and plug): K within 1e-13 of max|K|
    over 1e-3..1e4 rad/s; dA(s) = K(0) - K(s) within 1e-12 of max|dA| down to
    1e-6 rad/s, built cancellation-free here ((E(0) - E(s)) P(0) + E(s) (P(0)
    - P(s)), P(0) - P(s) = nu_Sigma_f vol R(s) (s/v) A^-1 vol^-1); k_flow,
    x0, psi from the own Perron pair; emit(f, s) = E_f(s) on the delayed
    states and H(s) the emission operators."""
    model, op, own = graded_flow
    n = own.n
    assert op.n_states == 2 * n
    assert np.array_equal(op.state_group, np.repeat([0, 1], n))
    assert np.array_equal(op.state_bin, np.tile(np.arange(n), 2))
    assert op.k == pytest.approx(own.k, rel=1e-13, abs=0)
    assert _rel_absmax(op.x0, own.x0) <= 1e-12 and _rel_absmax(op.psi, own.psi) <= 1e-12
    rng = np.random.default_rng(5)
    x = rng.normal(size=2 * n) + 1j * rng.normal(size=2 * n)
    for om in (1e-3, 1e-1, 1e1, 1e4):
        s = 1j * om
        want = own.matrix(s)
        assert _rel_absmax(op.K(s), want) <= 1e-13, om
        assert _rel_absmax(op.K_times(s, x), want @ x) <= 1e-13, om
    for om in (1e-6, 1e-3, 1.0, 1e3):
        s = 1j * om
        if own.transport == 'mixed_cells':
            de = [own.chain.difference(lam, s) for lam in own.lam]
        else:
            de = [own.chain.difference(lam, om) for lam in own.lam]
        R = np.linalg.inv(s / own.v * np.eye(n) + own.A)
        dp = own.nsf * own.w[:, None] * (R @ ((s / own.v) * np.linalg.inv(own.A))) / own.w[None, :]
        top = (1.0 - own.beta.sum()) * dp
        bot = sum(own.beta[f] * (de[f] @ own.P(0.0) + own.E(f, s) @ dp)
                  for f in range(own.lam.size))
        col = np.vstack([top, bot])
        want = np.hstack([col, col]) / own.k
        assert _rel_absmax(op.dA(s), want) <= 1e-12, om
        assert _rel_absmax(op.dA_times(s, x), want @ x) <= 1e-12, om
    h = op.H(0.5j)
    assert h.dtype == object and h[0] == 1.0
    v = np.zeros(2 * n, dtype=complex)
    v[n:] = x[n:]
    for f in (1, 2):
        got = op.emit(f, 0.5j, v)
        assert np.allclose(got[:n], 0.0, atol=0) and np.array_equal(h[f] * v, got)
        assert _rel_absmax(got[n:], own.E(f - 1, 0.5j) @ x[n:]) <= 1e-13
    assert np.array_equal(op.emit(0, 0.5j, x), x)
    with pytest.raises(TypeError, match='emission operator'):
        h[1] * 2.0
    with pytest.raises(ValueError, match='outside the states'):
        op.emit(1, 0.5j, x)
    for what in ('HF', 'D'):
        with pytest.raises(ValueError, match='not defined on a flowing operator'):
            op.entry_values(0.5j, what)


def _own_k1_parts(own, op=None):
    """(K1_flight, K1_delay) of the own assembly: the flight part a complex
    step (h = 1e-8 rad/s) of (1/k)[(1 - beta) P(s); sum_f beta_f E_f(0) P(s)]
    (E frozen at 0), the delay part (1/k)[0; -sum_f beta_f E_f'(0) P(0)] with
    the own references' E_f' (and, given op, also a complex step of the
    network's E: the split of the card's FL6)."""
    k1f = -_complex_step(lambda s: own.matrix(s, 'flight'))
    n = own.n
    rows = np.zeros((2 * n, n))
    rows_cs = np.zeros((2 * n, n))
    p0 = own.P(0.0).real
    for f in range(own.lam.size):
        rows[n:] -= own.beta[f] * own.chain.derivative(own.lam[f]) @ p0
        if op is not None:
            net = op.flow
            rows_cs[n:] -= own.beta[f] * _complex_step(
                lambda s: net.emission(own.lam[f], s)) @ p0
    k1d = np.hstack([rows, rows]) / own.k
    return k1f, k1d, (np.hstack([rows_cs, rows_cs]) / own.k if op is not None else None)


def test_fl6_flowing_k1_and_residue_split_by_part(graded_flow):
    """FL6: the flowing K1 = -dK/ds(0) against the own assembly split by part,
    flight (E frozen at 0; complex step, h = 1e-8 rad/s) and delay (P frozen
    at 0; the own references' dE/ds, and a complex step of the network's E):
    K1 within 1e-10 of max|K1|; parameters()['operator']: the flight part
    Lambda_c = psi^T K1_flight x0, the delay part psi^T K1_delay x0 (and per
    family), the residue their sum, beta_f = psi^T [beta_f E_f(0) P(0)] x0 / k
    (card D8), each within 1e-10 relative on the own Perron pair; 'flow':
    k_flow, k_static (= 1.3) and drho_circ = (1/k_flow - 1/k_static) x 1e5
    pcm; the static block on the static pair (beta = sum beta_f)."""
    model, op, own = graded_flow
    k1f, k1d, k1d_cs = _own_k1_parts(own, op)
    assert _rel_absmax(k1d_cs, k1d) <= 1e-10
    assert _rel_absmax(op.K1(), k1f + k1d) <= 1e-10
    par = op.parameters()
    po = par['operator']
    psi, x0 = own.psi, own.x0
    assert po['Lambda_c_s'] == pytest.approx(psi @ k1f @ x0, rel=1e-10, abs=0)
    assert po['delay_part_s'] == pytest.approx(psi @ k1d @ x0, rel=1e-10, abs=0)
    assert po['residue_s'] == pytest.approx(psi @ (k1f + k1d) @ x0, rel=1e-10, abs=0)
    n = own.n
    for f in range(2):
        rows = np.zeros((2 * n, n))
        rows[n:] = own.beta[f] * own.E(f, 0.0).real @ own.P(0.0).real
        beta_f = psi @ np.hstack([rows, rows]) @ x0 / own.k
        assert po['beta_by_family'][f] == pytest.approx(beta_f, rel=1e-10, abs=0)
        part = np.zeros((2 * n, n))
        part[n:] = own.beta[f] * (-own.chain.derivative(own.lam[f])) @ own.P(0.0).real
        assert po['delay_part_by_family_s'][f] == pytest.approx(
            psi @ np.hstack([part, part]) @ x0 / own.k, rel=1e-10, abs=0)
    assert par['flow']['k_flow'] == pytest.approx(own.k, rel=1e-13, abs=0)
    assert par['flow']['k_static'] == pytest.approx(1.3, rel=1e-13, abs=0)
    assert op.k_static == pytest.approx(1.3, rel=1e-13, abs=0)
    assert par['flow']['drho_circ_pcm'] == pytest.approx((1 / own.k - 1 / 1.3) * 1e5, rel=1e-10)
    assert par['flow']['drho_circ_pcm'] > 100.0             # precursors lost in the loop
    assert par['static']['beta'] == pytest.approx(sum(p['beta'] for p in PREC_2), rel=1e-12)
    rec = op.record()
    assert rec['applicability'] == 'msr_flowing_fuel_model'
    assert rec['flow']['drho_circ_pcm'] == par['flow']['drho_circ_pcm']
    assert rec['flow']['conservation_max_abs_defect'] <= 1e-13
    assert [a['id'] for a in rec['flow']['approximations']] == [
        'in_bin_birth_shape', 'in_bin_precursor_creation', 'delayed_born_spectrum_by_family',
        'born_type_independence', 'neutron_transport_in_a_moving_medium', 'the_flow_model',
        'zero_power']
    sp = op.static_products()
    assert _rel_absmax(sp['births_per_bin'], x0[:n] + x0[n:]) <= 1e-12
    em = np.stack([own.beta[f] * own.E(f, 0.0).real @ own.P(0.0).real @ (x0[:n] + x0[n:])
                   for f in range(2)]) / own.k
    assert _rel_absmax(sp['delayed_emission_by_family_per_bin'], em) <= 1e-12


def synthetic3(seed=11):
    """A 3-bin born-type system, two families, consistent exponential moments
    (M1 = M0 T, M2 = 2 M0 T^2 per element)."""
    rng = np.random.default_rng(seed)
    n, c = 3, 2
    beta = np.array([0.0025, 0.004])
    w = np.concatenate([[1.0 - beta.sum()], beta])
    nu = w[:, None, None] * rng.uniform(0.3, 1.0, (c + 1, n, n))
    de = nu[..., None] * beta * rng.uniform(0.6, 1.4, (c + 1, n, n, c))
    t = rng.uniform(5e-5, 2e-4, (n, n))
    pr = (nu - de.sum(axis=3)).sum(axis=0)
    dl = de.sum(axis=0)
    pm = np.stack([pr, pr * t, 2.0 * pr * t * t])
    dm = np.stack([dl, dl * t[..., None], 2.0 * dl * (t * t)[..., None]])
    return nu, de, np.array([0.0124, 1.1]), tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))


def test_fl6_k1_on_a_synthetic_flowing_system():
    """FL6 on a 3-bin synthetic export (two_moment kernels, two families) with
    a plug -> mixed -> loop network: K1 against a complex step of the
    operator's own K(s) within 1e-10, and the residue against psi^T K1 x0."""
    nu, de, lam, mom = synthetic3()
    net = flow.FlowNetwork(3, [{'id': 'p', 'kind': 'plug', 'bins': [0, 1], 'times_s': [0.7, 1.3]},
                               {'id': 'm', 'kind': 'mixed', 'bins': [2], 'residence_s': 2.0}],
                           [{'from': 'p', 'to': 'm', 'fraction': 1.0},
                            {'from': 'm', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'p', 'fraction': 1.0}],
                           {'time_s': 5.0, 'return_fraction': 0.9}, volumes=np.ones(3))
    for grouping in ('pooled', 'family'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, flow=net)
        k1 = -_complex_step(lambda s: op.K(s))
        assert _rel_absmax(op.K1(), k1) <= 1e-10
        po = op.parameters()['operator']
        assert po['residue_s'] == pytest.approx(op.psi @ k1 @ op.x0, rel=1e-10, abs=0)


# ============================================================ FL4 (V9b)

FL4_OMEGA = (0.1, 1.0, 10.0)
FL4_CASES = {'msr_1g_open': (None, None, 1.0), 'msr_1g_loop40': (None, 40.0, 1.0),
             'D13_loop_r07': ({'D': 1.3, 'v': 2.2e5, 'sigma_a': 1.0e-2, 'nu_sigma_f': 1.0e-2,
                               'u': 30.0}, 10.0, 0.7)}


@pytest.fixture(scope='module', params=list(FL4_CASES))
def fl4(request):
    medium, loop, r = FL4_CASES[request.param]
    mat = config.load_yaml(FLOW_MATERIAL)
    med = dict(mat['medium']) if medium is None else dict(medium)
    prec = mat['precursors'] if medium is None else PREC_2
    length = 100.0
    crit = flowing.critical_sigma_a(med, prec, length, loop, r)
    sa = float(np.atleast_1d(crit[1] if isinstance(crit, tuple) else crit)[0])
    out = {}
    for n in (32, 64, 128):
        mesh = slab_1d(length, n)
        model = mf.ManufacturedFlowTFM(mesh, dict(med, sigma_a=sa), prec, loop_time_s=loop,
                                       return_fraction=r, transport='plug')
        op = model.operator('pooled', 'exact')
        dets = [mf.FluxDetector(model, region=[d]) for d in range(n)]
        res = tfm.solve(op, FL4_OMEGA, [tfm.AbsorptionMode(one_group=True)], dets)
        prod = tfm.Detector('production').steady(op)
        # P0 by hand: every birth is absorbed (reflecting slab), the production
        # per birth is nu_Sigma_f/(k Sigma_a)
        assert prod == pytest.approx(med['nu_sigma_f'] / (op.k * sa), rel=1e-12)
        tfm_phi = res.K[:, :, 0] / (sa * mesh.cell_widths[None, :] * prod)
        ref = np.array([flowing.harmonic_reference_cell_averages(med, prec, mesh, om, loop, r, 1.0,
                                                                 sigma_a=sa) for om in FL4_OMEGA])
        afr = model.absorption_flux_response(FL4_OMEGA)
        out[n] = {'err': np.abs(tfm_phi - ref).max(axis=1) / np.abs(ref).max(axis=1),
                  'k': op.k, 'afr': _rel_absmax(afr['delta_phi'], tfm_phi), 'ref': ref,
                  'tfm': tfm_phi}
    return out


def test_fl4_v9b_plug_tfm_converges_at_second_order_to_the_expm_reference(fl4):
    """FL4 (V9b): the plug manufactured TFM against
    flowing.harmonic_reference_cell_averages for a uniform delta sigma_a, both
    on the reference's critical sigma_a (the TFM built on it), flux cell
    averages at unit steady production (the TFM's per-birth response over its
    steady production per birth), 32/64/128 cells, omega in {0.1, 1, 10}
    rad/s: e_128 <= 1e-3 and both observed orders log2(e_32/e_64),
    log2(e_64/e_128) in [1.5, 2.5] at every omega (no e_128 below 1e-8 here,
    so every order is judged). Cases: msr_1g_flowing open and with the 40 s
    loop, and D = 1.3 cm, u = 30 cm/s, two families, a 10 s loop with r =
    0.7. The model's absorption_flux_response is this conversion; the TFM's
    k_flow converges to 1 at the reference's root."""
    e = {n: fl4[n]['err'] for n in (32, 64, 128)}
    assert np.all(e[128] <= 1e-3) and np.all(e[128] > 1e-8)
    for o in (np.log2(e[32] / e[64]), np.log2(e[64] / e[128])):
        assert np.all((o >= 1.5) & (o <= 2.5)), o
    for n in (32, 64, 128):
        assert fl4[n]['afr'] <= 1e-15
    dk = [abs(fl4[n]['k'] - 1.0) for n in (32, 64, 128)]
    assert dk[0] > dk[1] > dk[2] and dk[2] <= 1e-8


# ===================================================================== FL0

def _v5_model():
    return mf.from_config(config.load_yaml(V5_MATERIAL), config.load_yaml(V5_GEOMETRY))


def _static_and_stagnant(nu, de, lam, mom, vol=None, **kw):
    st = tfm.TFMOperator.from_arrays(nu, de, lam, mom, **kw)
    n = nu.shape[1]
    fl = tfm.TFMOperator.from_arrays(nu, de, lam, mom,
                                     flow=flow.stagnant_network(n, volumes=vol), **kw)
    return st, fl


@pytest.mark.parametrize('system', ['v5', 'synthetic3'])
def test_fl0_stagnant_network_gives_the_static_operator(system):
    """FL0: a stagnant network (E_f = H_f I) gives K within 1e-15 of max|K| of
    the static operator at all 61 reporting omega, on V5 (exact kernels,
    pooled, family and blind) and on a synthetic 3-bin system (two_moment);
    dA within 1e-13 of max|dA| (its O(s) entries carry their own roundoff),
    K1 within 1e-14; k_flow within 1e-14 and k_static = the static k; the
    Perron vectors (K_flow(0) is summed in another order: 1.5e-14 apart on
    the Haswell kernel) and the operator parameters within 1e-12;
    drho_circ = 0 to roundoff."""
    if system == 'v5':
        model = _v5_model()
        cases = [dict(grouping=g, kernel_policy='exact', exact_kernels=model.exact_field())
                 for g in ('pooled', 'family', 'blind')]
        args = (model.nu_bt, model.de_bt, model.lam, model.moment_set())
        vol = model.vol
    else:
        args = synthetic3()
        cases = [dict(grouping=g) for g in ('pooled', 'family')]
        vol = None
    for kw in cases:
        st, fl = _static_and_stagnant(*args, vol=vol, **kw)
        assert fl.k == pytest.approx(st.k, rel=1e-14) and fl.k_static == st.k
        assert np.abs(fl.x0 - st.x0).max() <= 1e-12 and np.abs(fl.psi - st.psi).max() <= 1e-12
        for om in tfm.REPORTING_OMEGA:
            ks = st.K(1j * om)
            assert np.abs(fl.K(1j * om) - ks).max() <= 1e-15 * np.abs(ks).max(), (kw, om)
            ds = st.dA(1j * om)
            assert np.abs(fl.dA(1j * om) - ds).max() <= 1e-13 * np.abs(ds).max(), (kw, om)
        assert _rel_absmax(fl.K1(), st.K1()) <= 1e-14
        ps, pf = st.parameters()['operator'], fl.parameters()['operator']
        for key in ('beta', 'Lambda_c_s', 'delay_part_s', 'residue_s'):
            assert pf[key] == pytest.approx(ps[key], rel=1e-12), key
        assert np.allclose(pf['beta_by_family'], ps['beta_by_family'], rtol=1e-12, atol=0)
        assert abs(fl.parameters()['flow']['drho_circ_pcm']) <= 1e-9
        assert fl.record()['flow']['no_column_share'] == 0.0


def test_partially_stagnant_network_emits_in_place_where_stagnant():
    """A network whose stagnant region covers part of the bins: E_f is
    lambda/(lambda + s) on the diagonal there and zero off it, and the
    flowing bins carry the channel transfer."""
    net = flow.FlowNetwork(5, [{'id': 's', 'kind': 'stagnant', 'bins': [0, 4]},
                               {'id': 'c', 'kind': 'plug', 'bins': [1, 2, 3],
                                'times_s': [0.4, 0.2, 0.9]}],
                           [{'from': 'c', 'to': 'exit', 'fraction': 1.0}], volumes=np.ones(5))
    ref = PlugQuad([0.4, 0.2, 0.9])
    for lam in FL2_LAMBDA:
        for om in (0.0, 1.0):
            e = net.emission(lam, 1j * om if om else 0.0)
            assert e[0, 0] == pytest.approx(lam / (lam + 1j * om), rel=1e-15)
            assert e[4, 4] == pytest.approx(lam / (lam + 1j * om), rel=1e-15)
            assert not np.delete(e[:, 0], 0).any() and not np.delete(e[:, 4], 4).any()
            assert _rel_absmax(e[1:4, 1:4], ref.emission(lam, om)) <= 1e-12
        d = net.emission_derivative(lam)
        assert d[0, 0] == pytest.approx(-1.0 / lam, rel=1e-15)
        assert net.out_of_model(lam)[0] == 0.0


_BASE_SCRIPT = r'''
import json, sys
import numpy as np
from msrnoise import config, tfm
from msrnoise.tfm import manufactured as mf
root, out = sys.argv[1], sys.argv[2]
model = mf.from_config(config.load_yaml(root + '/configs/materials/msr_1g_baseline.yaml'),
                       config.load_yaml(root + '/configs/geometries/slab_1d_uniform.yaml'))
om = tfm.REPORTING_OMEGA
arrays = {}
n = model.n
for g in ('pooled', 'family', 'blind'):
    op = model.operator(g, 'exact')
    arrays[g + '_k'] = np.array([op.k])
    arrays[g + '_x0'] = op.x0
    arrays[g + '_psi'] = op.psi
    arrays[g + '_K'] = np.stack([op.K(1j * w) for w in om[::5]])
    arrays[g + '_dA'] = np.stack([op.dA(1j * w) for w in om[::5]])
    arrays[g + '_H'] = op.H(0.3j)
    arrays[g + '_K1'] = op.K1()
    arrays[g + '_par'] = np.array(json.dumps(op.parameters(), sort_keys=True, default=repr))
    arrays[g + '_rec'] = np.array(json.dumps(op.record(), sort_keys=True, default=repr))
    modes = [tfm.ProductionScalingMode(), tfm.AbsorptionMode(one_group=True), tfm.SourceMode(),
             tfm.ProductionScalingMode('delayed', region=list(range(16)))]
    dets = [tfm.Detector('births'), tfm.Detector('production', region=list(range(48, 64))),
            mf.FluxDetector(model, normalize='own')]
    r = tfm.solve(op, om, modes, dets)
    arrays[g + '_resp'] = r.K
    arrays[g + '_be'] = r.backward_error
arrays['model_rec'] = np.array(json.dumps(model.record(), sort_keys=True, default=repr))
# the static consumers that refuse a flowing operator (REV-af4497a-01): realize and WP5
from msrnoise.mesh import slab_1d
from msrnoise.tfm import wp5
m8 = mf.ManufacturedTFM(slab_1d(100.0, 8), model.medium, model.precursors)
op8 = m8.operator('pooled', 'exponential')
rm = [tfm.SourceMode(), tfm.ProductionScalingMode()]
rd = [tfm.Detector('births'), tfm.Detector('production')]
arrays['realize_fr'] = tfm.realize(op8, rm, rd).frequency_response(om[::6])
op5 = model.operator('pooled', 'two_moment')
for name, opw in (('v5', op5), ('m8', op8)):
    arrays[name + '_rapid'] = np.array(json.dumps(wp5.rapid_scalars(opw), sort_keys=True,
                                                  default=repr))
    blk = wp5.operator_blocks(opw)
    for key in ('A_pp', 'A_pd', 'A_dp', 'A_dd'):
        arrays[name + '_' + key] = blk[key]
    slow = wp5.rapid_slow_operator(opw)
    arrays[name + '_slow'] = tfm.solve(slow, om[::6], rm, rd).K
    arrays[name + '_overflow'] = np.array(json.dumps(
        wp5.overflow_sensitivity(opw, None, (0.1, 0.1 * 10 ** 0.1)), sort_keys=True, default=repr))
ev = wp5.evaluate_replica(op8, om[::12], [tfm.SourceMode()], [tfm.Detector('births')])
arrays['m8_eval'] = np.array(json.dumps(ev, sort_keys=True, default=repr))
rng = np.random.default_rng(11)
c = 2
beta = np.array([0.0025, 0.004])
w = np.concatenate([[1.0 - beta.sum()], beta])
nu = w[:, None, None] * rng.uniform(0.3, 1.0, (c + 1, 3, 3))
de = nu[..., None] * beta * rng.uniform(0.6, 1.4, (c + 1, 3, 3, c))
t = rng.uniform(5e-5, 2e-4, (3, 3))
pr = (nu - de.sum(axis=3)).sum(axis=0)
dl = de.sum(axis=0)
pm = np.stack([pr, pr * t, 2.0 * pr * t * t])
dm = np.stack([dl, dl * t[..., None], 2.0 * dl * (t * t)[..., None]])
mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
for g in ('pooled', 'family'):
    op = tfm.TFMOperator.from_arrays(nu, de, np.array([0.0124, 1.1]), mom, grouping=g)
    arrays['syn_' + g + '_K'] = np.stack([op.K(1j * w) for w in om])
    arrays['syn_' + g + '_dA'] = np.stack([op.dA(1j * w) for w in om])
    arrays['syn_' + g + '_K1'] = op.K1()
    arrays['syn_' + g + '_par'] = np.array(json.dumps(op.parameters(), sort_keys=True,
                                                      default=repr))
    arrays['syn_' + g + '_resp'] = tfm.solve(op, om).K
np.savez(out, **arrays)
'''


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _base_tree(dest: Path):
    """Export BASE_COMMIT's src/ into dest (git archive), or None when git or
    the commit is unavailable (a depth-1 checkout)."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=_git_env())
        if p.returncode != 0:
            return None
        tar = dest/'base.tar'
        with open(tar, 'wb') as fh:
            p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE_COMMIT, 'src'],
                               stdout=fh, timeout=120, env=_git_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'/'src'


def test_fl0_flow_none_is_bitwise_the_base_commit(tmp_path):
    """FL0: flow=None takes the pre-P5 code path bit for bit. The V5 operator
    (pooled, family, blind: k, x0, psi, K(s), dA(s), H(s), K1, parameters,
    record, a solve over the 61 reporting omega), the V5 model record, a
    synthetic 3-bin system (two_moment), and the consumers that now refuse a
    flowing operator (REV-af4497a-01) on static ones: the realization's
    frequency response (8-cell slab, exponential kernels) and every WP5 entry
    point (rapid_scalars, operator_blocks, a rapid_slow_operator solve,
    overflow_sensitivity; evaluate_replica on the 8-cell slab), computed by
    the base commit c8ec0cf and by this tree, each in a subprocess with the
    same environment, are identical array for array. Skipped where c8ec0cf
    is not in the history.

    Retargeted at TASK-20261012-04 P8a (Q40): the identity is checked on
    this tree with P8a's Perron refinement switched off (p8a_refine), array
    for array as before; this tree as shipped is held to the card's U2
    bounds against that run: K, responses, the realization's and the slow
    operator's K within K-relative 5e-12, backward errors <= 1e-12, k, x0,
    psi, dA, H, K1 and the operator blocks within 1e-12 relative, the JSON
    records equal in structure, strings and booleans (P8a's 'refine'
    records aside)."""
    base = _base_tree(tmp_path)
    if base is None:
        pytest.skip(f'{BASE_COMMIT} unavailable (git missing or a shallow checkout)')
    import msrnoise
    here = Path(msrnoise.__file__).resolve().parents[1]
    outs = {}
    for name, path, pre in (('base', base, ''), ('tip', here, UNREFINED_SHIM),
                            ('refined', here, '')):
        out = tmp_path/f'{name}.npz'
        env = _clean_env(PYTHONPATH=str(path))
        p = subprocess.run([sys.executable, '-c', pre + _BASE_SCRIPT, str(ROOT), str(out)],
                           env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        outs[name] = np.load(out)
    a, b = outs['base'], outs['tip']
    assert set(a.files) == set(b.files)
    diff = [k for k in a.files if not np.array_equal(a[k], b[k])]
    assert diff == []

    def kind(key):
        tail = key.rsplit('_', 1)[-1]
        if key == 'realize_fr' or tail in ('K', 'resp', 'slow'):
            return 'K'
        if tail == 'be':
            return 'be'
        if tail in ('k', 'x0', 'psi', 'dA', 'H', 'K1', 'pp', 'pd', 'dp', 'dd'):
            return 'param'
        return 'report'

    u2_arrays(dict(outs['refined']), dict(b), n_omega=None, ignore=(), kind=kind)


# ===================================================================== FL7

@pytest.mark.parametrize('bad', [-1.0, 0.0, np.inf, -np.inf, np.nan])
def test_fl7_refuses_negative_zero_and_non_finite_times(bad):
    """FL7: a transit time (plug, mixed_cells), a residence (mixed,
    plug_compartment) or a loop time that is negative or not finite raises
    ValueError; zero is refused for regions and allowed for the loop."""
    vol = np.ones(3)
    for kind in ('plug', 'mixed_cells'):
        with pytest.raises(ValueError, match='times must be'):
            flow.FlowNetwork(3, [{'id': 'c', 'kind': kind, 'bins': [0, 1, 2],
                                  'times_s': [0.5, bad, 0.5]}],
                             [{'from': 'c', 'to': 'exit', 'fraction': 1.0}], volumes=vol)
    for kind in ('mixed', 'plug_compartment'):
        with pytest.raises(ValueError, match='times must be'):
            flow.FlowNetwork(3, [{'id': 'h', 'kind': kind, 'bins': [0, 1, 2],
                                  'residence_s': bad}],
                             [{'from': 'h', 'to': 'exit', 'fraction': 1.0}], volumes=vol)
    loop_conn = [{'from': 'c', 'to': 'loop', 'fraction': 1.0},
                 {'from': 'loop', 'to': 'c', 'fraction': 1.0}]
    region = [{'id': 'c', 'kind': 'plug', 'bins': [0, 1, 2], 'times_s': [0.5, 0.5, 0.5]}]
    if bad == 0.0:
        net = flow.FlowNetwork(3, region, loop_conn, {'time_s': 0.0, 'return_fraction': 0.5},
                               volumes=vol)
        assert net.conservation(0.08)['max_abs_defect'] <= 1e-13
    else:
        with pytest.raises(ValueError, match='times must be'):
            flow.FlowNetwork(3, region, loop_conn, {'time_s': bad, 'return_fraction': 1.0},
                             volumes=vol)
    with pytest.raises(ValueError, match='positive finite'):
        flow.channel_network([0.5, 0.5]).emission(bad if bad != 0.0 else -0.0, 0.0)


@pytest.mark.parametrize('total, ok', [(1.0 + 2e-12, False), (1.0 - 2e-12, False),
                                       (1.0 + 1e-9, False), (1.0 - 1e-6, False),
                                       (1.0 + 4e-13, True), (1.0 - 4e-13, True)])
def test_fl7_refuses_fractions_off_one_by_more_than_1e_12(total, ok):
    """FL7: the outlet fractions of a region (and of the loop) must sum to 1
    within 1e-12: 1 -+ 2e-12, 1 + 1e-9 and 1 - 1e-6 are refused, 1 -+ 4e-13
    accepted (FRACTION_TOL = 1e-12)."""
    assert flow.FRACTION_TOL == 1e-12
    vol = np.ones(4)
    regions = [{'id': 'a', 'kind': 'plug', 'bins': [0, 1], 'times_s': [0.5, 0.5]},
               {'id': 'b', 'kind': 'mixed', 'bins': [2, 3], 'residence_s': 1.0}]
    for which in ('a', 'loop'):
        fa = total - 0.25 if which == 'a' else 0.75
        fl = total if which == 'loop' else 1.0
        conn = [{'from': 'a', 'to': 'b', 'fraction': 0.25}, {'from': 'a', 'to': 'loop',
                                                              'fraction': fa},
                {'from': 'b', 'to': 'exit', 'fraction': 1.0},
                {'from': 'loop', 'to': 'a', 'fraction': fl}]
        if ok:
            flow.FlowNetwork(4, regions, conn, {'time_s': 1.0, 'return_fraction': 1.0},
                             volumes=vol)
        else:
            with pytest.raises(ValueError, match='sum to|fraction must be'):
                flow.FlowNetwork(4, regions, conn, {'time_s': 1.0, 'return_fraction': 1.0},
                                 volumes=vol)


def test_fl7_refuses_network_bins_without_salt_and_msre_stops(c2):
    """FL7: a network bin without salt is a TFMDataError for every region kind
    (stagnant included); msre_network stops on a dry core or downcomer bin,
    salt in the can ring of a core layer, a head without salt and a
    non-positive loop time (card D6); a bin outside the network may be dry."""
    for kind, extra in (('plug', {'times_s': [0.5, 0.5]}), ('mixed_cells', {'times_s': [0.5, 0.5]}),
                        ('mixed', {'residence_s': 1.0}), ('plug_compartment', {'residence_s': 1.0}),
                        ('stagnant', {})):
        conn = [] if kind == 'stagnant' else [{'from': 'r', 'to': 'exit', 'fraction': 1.0}]
        with pytest.raises(TFMDataError, match='without salt'):
            flow.FlowNetwork(3, [dict({'id': 'r', 'kind': kind, 'bins': [0, 1]}, **extra)], conn,
                             volumes=[1.0, 0.0, 1.0])
    flow.FlowNetwork(3, [{'id': 'r', 'kind': 'plug', 'bins': [0, 1], 'times_s': [0.5, 0.5]}],
                     [{'from': 'r', 'to': 'exit', 'fraction': 1.0}], volumes=[1.0, 1.0, 0.0])
    vol, lay = c2
    nr = lay['nr']
    for edit, match in ((lambda v: v.__setitem__(3 + nr * 10, 0.0), 'without salt'),
                        (lambda v: v.__setitem__(nr - 1 + nr * 7, 0.0), 'without salt'),
                        (lambda v: v.__setitem__(nr - 2 + nr * 12, 5.0), 'can ring'),
                        (lambda v: v.__setitem__(slice(0, 4 * nr), 0.0), 'no salt')):
        bad = vol.copy()
        edit(bad)
        with pytest.raises(TFMDataError, match=match):
            flow.msre_network(bad, 'C2')
    with pytest.raises(TFMDataError, match='not positive'):
        flow.msre_network(vol, 'C2', tau_circuit_s=10.0)


def _no_column_system(t_last):
    """4 bins, bin 3 holds salt and no production (no birth state): rank-one
    production a_d c_b with a_3 = 0, two families; a plug channel through
    bins 0..3 closed by a 2 s loop (r = 1). Precursors emitted in bin 3 have
    no delayed-born state."""
    beta = np.array([0.003, 0.0035])
    w = np.concatenate([[1.0 - beta.sum()], beta])
    a_ = np.array([1.0, 1.4, 0.8, 0.0])
    c_ = np.array([0.9, 1.1, 1.0, 0.0])
    ac = np.outer(a_, c_)
    nu = w[:, None, None] * ac[None]
    de = nu[..., None] * beta
    tt = 1e-4
    pm0 = (1.0 - beta.sum()) * ac
    pm = np.stack([pm0, pm0 * tt, 2 * pm0 * tt * tt])
    dm0 = ac[..., None] * beta
    dm = np.stack([dm0, dm0 * tt, 2 * dm0 * tt * tt])
    mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
    lam = np.array([0.08, 0.9])
    times = [1.0, 1.0, 1.0, t_last]
    net = flow.channel_network(times, kind='plug', loop_time_s=2.0)
    # own share: creation of family f in d is proportional to beta_f a_d; its
    # in-model emission E_f(0) (beta_f a); the part in bin 3 is dropped
    ref = PlugQuad(times, 2.0, 1.0)
    num = den = 0.0
    for bf, lf in zip(beta, lam):
        em = ref.emission(lf, 0.0).real @ (bf * a_)
        num += em[3]
        den += em.sum()
    return nu, de, lam, mom, net, num / den


@pytest.mark.parametrize('t_last, refused', [(0.012, True), (2e-4, False)])
def test_fl7_no_column_share_refused_above_1e_3_and_recorded(t_last, refused):
    """FL7: emission into bins without an active delayed-born state is
    dropped; its share of the steady delayed emission is refused above
    NO_COLUMN_SHARE_MAX = 1e-3 (here 4.5e-3, a 12 ms bin) and recorded below
    it (7.5e-5, a 0.2 ms bin), equal to the own share (creation beta_f a_d,
    emission by the quadrature reference) within 1e-10 relative."""
    assert flow.NO_COLUMN_SHARE_MAX == 1e-3
    nu, de, lam, mom, net, share = _no_column_system(t_last)
    assert (1e-3 < share < 1e-2) if refused else (share < 1e-4)
    if refused:
        with pytest.raises(TFMDataError, match='without an active delayed-born state'):
            tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow=net)
        return
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow=net)
    assert 3 not in op.state_bin
    rec = op.record()['flow']
    assert rec['no_column_share'] == pytest.approx(share, rel=1e-10)
    assert rec['no_column_share_max'] == 1e-3
    assert op.static_products()['no_column_share'] == rec['no_column_share']


def test_flow_network_specification_refusals():
    """Spec errors (ValueError): no region, unknown kind or keys, a reserved
    or repeated id, bins empty, out of range, repeated or overlapping, times
    on a stagnant region, residence on a plug, one time per bin, unknown,
    duplicate or stagnant connections, a fraction outside [0, 1], loop keys
    and return fraction, a loop without inflow, wrong volumes; operator-level
    TFMDataError/TypeError: another bin count, a non-network flow, delayed
    production created outside the network."""
    v = np.ones(3)
    plug = {'id': 'p', 'kind': 'plug', 'bins': [0, 1], 'times_s': [0.5, 0.5]}
    exit_ = [{'from': 'p', 'to': 'exit', 'fraction': 1.0}]
    bad = [
        ([], exit_, None, 'at least one region'),
        ([dict(plug, kind='pipe')], exit_, None, 'kind'),
        ([dict(plug, speed=1.0)], exit_, None, 'unknown keys'),
        ([dict(plug, id='loop')], exit_, None, 'id must be'),
        ([plug, dict(plug, bins=[2], times_s=[0.5])], exit_, None, 'duplicate region id'),
        ([dict(plug, bins=[], times_s=[])], exit_, None, 'nonempty'),
        ([dict(plug, bins=[0, 3])], exit_, None, 'out of range'),
        ([dict(plug, bins=[1, 1])], exit_, None, 'repeated'),
        ([plug, {'id': 'q', 'kind': 'mixed', 'bins': [1, 2], 'residence_s': 1.0}],
         exit_ + [{'from': 'q', 'to': 'exit', 'fraction': 1.0}], None, 'overlap'),
        ([{'id': 's', 'kind': 'stagnant', 'bins': [0], 'times_s': [1.0]}], [], None,
         'takes no times'),
        ([dict(plug, residence_s=1.0)], exit_, None, 'give times_s'),
        ([dict(plug, times_s=[0.5])], exit_, None, 'one time per bin'),
        ([{'id': 'm', 'kind': 'mixed', 'bins': [0], 'times_s': [1.0]}],
         [{'from': 'm', 'to': 'exit', 'fraction': 1.0}], None, 'give residence_s'),
        ([plug], [{'from': 'x', 'to': 'exit', 'fraction': 1.0}], None, 'unknown node'),
        ([plug], [{'from': 'p', 'to': 'x', 'fraction': 1.0}], None, 'unknown node'),
        ([plug], exit_ * 2, None, 'duplicate connection'),
        ([plug], [{'from': 'p', 'to': 'exit', 'fraction': 1.5}], None, 'fraction must be'),
        ([plug], [{'from': 'p', 'to': 'exit', 'fraction': -0.1},
                  {'from': 'p', 'to': 'p', 'fraction': 1.1}], None, 'fraction must be'),
        ([plug, {'id': 's', 'kind': 'stagnant', 'bins': [2]}],
         exit_ + [{'from': 's', 'to': 'exit', 'fraction': 1.0}], None, 'no inlet or outlet'),
        ([plug], [{'from': 'p', 'to': 'exit', 'fraction': 1.0, 'x': 1}], None,
         "'from', 'to', 'fraction'"),
        ([plug], exit_ + [{'from': 'loop', 'to': 'p', 'fraction': 1.0}],
         {'time_s': 1.0, 'return_fraction': 1.0}, 'receives no flow'),
        ([plug], exit_, {'time_s': 1.0, 'r': 1.0}, 'loop must be'),
        ([plug], [{'from': 'p', 'to': 'loop', 'fraction': 1.0},
                  {'from': 'loop', 'to': 'p', 'fraction': 1.0}],
         {'time_s': 1.0, 'return_fraction': 1.2}, 'return_fraction'),
    ]
    for regions, conn, loop, match in bad:
        with pytest.raises(ValueError, match=match):
            flow.FlowNetwork(3, regions, conn, loop, volumes=v)
    with pytest.raises(ValueError, match='sum to'):           # an outlet with no connection
        flow.FlowNetwork(3, [plug], [], volumes=v)
    for vols in (np.ones(2), [1.0, -1.0, 1.0], [1.0, np.nan, 1.0]):
        with pytest.raises(ValueError, match='volumes'):
            flow.FlowNetwork(3, [plug], exit_, volumes=vols)
    with pytest.raises(ValueError, match='n_bins'):
        flow.FlowNetwork(0, [plug], exit_, volumes=[])
    nu, de, lam, mom = synthetic3()
    with pytest.raises(TFMDataError, match='bins'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow=flow.stagnant_network(4))
    with pytest.raises(TypeError, match='FlowNetwork'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow={'regions': []})
    part = flow.FlowNetwork(3, [plug], exit_, volumes=v)
    with pytest.raises(TFMDataError, match='outside the flow network'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow=part)


def test_manufactured_flow_model_refusals_and_records():
    """ManufacturedFlowTFM refuses u <= 0 or non-finite, an unknown transport,
    a negative loop time, a return fraction outside [0, 1]; fv_response is the
    mixed_cells identity only; kernel_form_report refuses a flowing model;
    the record carries k (flowing), k_static and drho_circ; the static
    manufactured TFM is untouched by the flow (k = nu_Sigma_f/Sigma_a)."""
    mat = config.load_yaml(FLOW_MATERIAL)
    mesh = slab_1d(100.0, 16)
    for bad, match in ((dict(mat['medium'], u=0.0), 'salt speed'),
                       (dict(mat['medium'], u=-1.0), 'u must be|salt speed'),
                       (dict(mat['medium'], u=np.inf), 'u must be|salt speed')):
        with pytest.raises(ValueError, match=match):
            mf.ManufacturedFlowTFM(mesh, bad, mat['precursors'])
    with pytest.raises(ValueError, match='transport'):
        mf.ManufacturedFlowTFM(mesh, mat['medium'], mat['precursors'], transport='upwind')
    with pytest.raises(ValueError, match='loop_time_s'):
        mf.ManufacturedFlowTFM(mesh, mat['medium'], mat['precursors'], loop_time_s=-1.0)
    with pytest.raises(ValueError, match='return_fraction'):
        mf.ManufacturedFlowTFM(mesh, mat['medium'], mat['precursors'], loop_time_s=1.0,
                               return_fraction=1.5)
    plug = mf.ManufacturedFlowTFM(mesh, mat['medium'], mat['precursors'], loop_time_s=40.0,
                                  transport='plug')
    with pytest.raises(ValueError, match="'mixed_cells' only"):
        plug.fv_response([1.0], [tfm.SourceMode()], [tfm.Detector('births')])
    with pytest.raises(ValueError, match='stagnant manufactured TFM only'):
        mf.kernel_form_report(plug, [1.0])
    rec = plug.record()
    assert rec['k'] == plug.k and rec['k_static'] == pytest.approx(1.0, rel=1e-15)
    assert rec['drho_circ_pcm'] == pytest.approx((1.0 / plug.k - 1.0) * 1e5, rel=1e-12)
    assert rec['drho_circ_pcm'] > 0.0
    op = plug.operator('pooled', 'exact')
    assert op.provenance['flow']['transport'] == 'plug'
    assert op.provenance['flow']['network_fingerprint'] == plug.network.fingerprint()
    assert op.k == pytest.approx(plug.k, rel=1e-13)


# ======================================== realize and WP5 refuse flow (REV-af4497a-01)

REFUSAL = 'not defined on a flowing operator'


@pytest.fixture(scope='module')
def refusal_ops():
    """Small operators for the refusals (exponential kernels, so that realize
    and WP5 would otherwise run): the static 8-cell V5-medium slab, the same
    arrays with a stagnant network, the flowing mixed_cells slab (40 s loop)
    in the pooled and family groupings, and a pooled flowing operator with
    two_moment kernels (realize refuses those kernels for its own reason)."""
    mat = config.load_yaml(V5_MATERIAL)
    fmat = config.load_yaml(FLOW_MATERIAL)
    mesh = slab_1d(100.0, 8)
    static = mf.ManufacturedTFM(mesh, mat['medium'], mat['precursors'])
    flowing = mf.ManufacturedFlowTFM(mesh, fmat['medium'], fmat['precursors'], loop_time_s=40.0)
    st = static.operator('pooled', 'exponential')
    stag = tfm.TFMOperator.from_arrays(
        static.nu_bt, static.de_bt, static.lam, static.moment_set(), grouping='pooled',
        kernel_policy='exponential', flow=flow.stagnant_network(static.n, volumes=static.vol))
    return {'static_model': static, 'flow_model': flowing, 'static': st, 'stagnant': stag,
            'flowing': flowing.operator('pooled', 'exponential'),
            'flowing_family': flowing.operator('family', 'exponential'),
            'flowing_two_moment': flowing.operator('pooled', 'two_moment')}


def _wp5_calls():
    from msrnoise.tfm import wp5
    src, births = [tfm.SourceMode()], [tfm.Detector('births')]
    return {'operator_blocks': lambda op: wp5.operator_blocks(op),
            'rapid_scalars': lambda op: wp5.rapid_scalars(op),
            'rapid_scalars_unchecked': lambda op: wp5.rapid_scalars(op, check=False),
            'rapid_slow_operator': lambda op: wp5.rapid_slow_operator(op, 1e-4),
            'overflow_sensitivity': lambda op: wp5.overflow_sensitivity(
                op, None, (0.1, 0.1 * 10 ** 0.1)),
            'evaluate_replica': lambda op: wp5.evaluate_replica(op, [1.0], src, births),
            'evaluate_replica_absorption': lambda op: wp5.evaluate_replica(
                op, [1.0], [tfm.AbsorptionMode(one_group=True)], births)}


@pytest.mark.parametrize('which', ['flowing', 'stagnant', 'flowing_family', 'flowing_two_moment'])
def test_realize_refuses_an_operator_built_with_a_flow_network(which, refusal_ops):
    """REV-af4497a-01: tfm.realize raises TFMDataError (the flow message) on
    an operator built with a flow network, a stagnant one included (the
    implementer's stated choice), before any other check: also with a
    detector whose own check would fail (a FluxDetector of another model)
    and with two_moment kernels, which realize refuses for being
    non-phase-type."""
    op = refusal_ops[which]
    with pytest.raises(TFMDataError, match=REFUSAL):
        tfm.realize(op)
    with pytest.raises(TFMDataError, match=REFUSAL):
        tfm.realize(op, [tfm.SourceMode()], [tfm.Detector('births'), tfm.Detector('production')])
    foreign = mf.FluxDetector(refusal_ops['static_model'])
    with pytest.raises(TFMDataError, match=REFUSAL):
        tfm.realize(op, [tfm.SourceMode()], [foreign])


@pytest.mark.parametrize('call', list(_wp5_calls()))
@pytest.mark.parametrize('which', ['flowing', 'stagnant', 'flowing_family'])
def test_wp5_entry_points_refuse_an_operator_built_with_a_flow_network(which, call, refusal_ops):
    """REV-af4497a-01: every WP5 entry point (operator_blocks, which takes
    derived operators too, rapid_scalars checked and unchecked,
    rapid_slow_operator, overflow_sensitivity, evaluate_replica) raises the
    flow TFMDataError on an operator built with a flow network, a stagnant
    one included, and first: a flowing family operator gets it, not the
    pooled-primary ValueError, and an absorption mode in evaluate_replica
    does not pre-empt it. Unrefused, rapid_scalars(check=True) stops only by
    chance (W1), so the message is matched."""
    with pytest.raises(TFMDataError, match=REFUSAL):
        _wp5_calls()[call](refusal_ops[which])


def test_static_operators_still_realize_and_give_the_wp5_scalars(refusal_ops):
    """The refusals key on the flow network only: on the static operator
    (flow=None) the realization equals tfm.solve within 1e-11 (two
    assemblies; 3.4e-14 measured), and rapid_scalars gives the uniform
    reflecting slab's closed forms (k = nu_Sigma_f/Sigma_a = 1, k_p = 1 -
    beta, beta^op = beta, l_eff = Lambda_c = 1/(v Sigma_a), alpha^op = (k_p
    - 1)/l_eff) within 1e-12; the other entry points run. Bitwise equality
    with c8ec0cf: test_fl0_flow_none_is_bitwise_the_base_commit."""
    from msrnoise.tfm import wp5
    op = refusal_ops['static']
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    om = np.array([1e-2, 1.0, 1e2])
    fr = tfm.realize(op, modes, dets).frequency_response(om)
    assert _rel_absmax(fr, tfm.solve(op, om, modes, dets).K) <= 1e-11
    med = refusal_ops['static_model'].medium
    beta = sum(p['beta'] for p in refusal_ops['static_model'].precursors)
    sc = wp5.rapid_scalars(op)['scalars']
    lt = 1.0 / (med['v'] * med['sigma_a'])
    for key, want in (('k', med['nu_sigma_f'] / med['sigma_a']), ('k_p', 1.0 - beta),
                      ('beta_op', beta), ('l_eff_s', lt), ('Lambda_c_op_s', lt),
                      ('alpha_op_per_s', -beta / lt)):
        assert sc[key] == pytest.approx(want, rel=1e-12), key
    for name, call in _wp5_calls().items():
        if name != 'evaluate_replica_absorption':
            call(op)


# ================================ fast circulation of a channel loop (REV-ea5fdf7-01)

def channel_loop_deviation(times, loop, kind):
    """(Z, pi) of a channel closed by a pure-delay loop (r = 1), by
    regeneration at the channel inlet (as MSRERef.deviation): mixed_cells
    cells have exponential residences (m2 = m1^2 + sum t_i^2, r1 = t B + t^2,
    creation memoryless), plug bins deterministic ones (m2 = m1^2, r1 = t B
    + t^2/2, creation uniform in residence time)."""
    t = np.asarray(times, dtype=float)
    n = t.size
    b = np.concatenate([[0.0], np.cumsum(t)[:-1]])
    m1 = float(t.sum() + loop)
    if kind == 'mixed_cells':
        m2, r1 = m1 ** 2 + float(np.sum(t ** 2)), t * b + t ** 2
    else:
        m2, r1 = m1 ** 2, t * b + t ** 2 / 2.0
    pi = t / m1
    zreg = t * m2 / (2.0 * m1 ** 2) - r1 / m1
    z = np.zeros((n, n))
    for j in range(n):
        f = np.where(np.arange(n) >= j, t, 0.0)
        if kind == 'mixed_cells':
            er = t[j:].sum() + loop
        else:
            f[j] = t[j] / 2.0
            er = t[j] / 2.0 + t[j + 1:].sum() + loop
        z[:, j] = f - pi * er + zreg
    return z, pi


CHANNEL_TIMES = 0.2 + np.random.default_rng(4).uniform(size=6)


@pytest.mark.parametrize('kind', ['mixed_cells', 'plug'])
def test_channel_loop_fast_circulation_is_first_order(kind):
    """The fast-circulation limit of a 6-bin channel with a 3 s loop, every
    time scaled by eps = 1e-6, 1e-8, 1e-10 (the FL5 construction on a
    mixed_cells and a plug loop): the deviation from (t_d'/T_circ)
    lambda/(lambda + s) is eps lambda Z (Z by regeneration) within 1 %
    (abs-max; measured at most 1.5e-4), for lambda = 0.0124 and 3.01 /s and
    omega = 1e-3, 1 rad/s. The cell losses 1 - T must be cancellation-free
    for this: with 1 - exp(-sum q) instead of -expm1(-sum q) the mixed_cells
    coefficient is off by 1.2e6 at 1e-10 (REV-ea5fdf7-01, V8)."""
    z, pi = channel_loop_deviation(CHANNEL_TIMES, 3.0, kind)
    for lam in (0.0124, 3.01):
        c = lam * z
        for om in (1e-3, 1.0):
            s = 1j * om
            lim = pi[:, None] * (lam / (lam + s)) * np.ones((1, pi.size))
            for eps in FL5_SCALES:
                net = flow.channel_network(CHANNEL_TIMES * eps, kind=kind, loop_time_s=3.0 * eps)
                d = net.emission(lam, s) - lim
                assert np.abs(d / eps - c).max() <= 1e-2 * np.abs(c).max(), (lam, om, eps)


# ======================================= no-column share at the flowing pair (V30)

def _share_system():
    """4 bins, non-separable production on bins 0-2 (bin 3 holds salt and no
    production, so no birth state), two families with beta = 0.03, 0.05, a
    plug channel through bins 0-3 (bin 3: 1 ms) closed by a 0.5 s loop:
    flow moves the delayed births, so the flowing and static Perron pairs
    give different creations and shares."""
    rng = np.random.default_rng(30)
    n = 4
    beta = np.array([0.03, 0.05])
    w = np.concatenate([[1.0 - beta.sum()], beta])
    p = np.zeros((n, n))
    p[:3, :3] = rng.uniform(0.2, 1.5, (3, 3))
    q = np.array([1.0, 0.6, 1.7, 0.0])
    nu = w[:, None, None] * (p * q[None, :])[None]
    de = nu[..., None] * beta
    tt = 1e-4
    pm0 = (nu - de.sum(axis=3)).sum(axis=0)
    dm0 = de.sum(axis=0)
    mom = tfm.MomentSet(np.stack([pm0, pm0 * tt, 2 * pm0 * tt * tt]),
                        np.stack([dm0, dm0 * tt, 2 * dm0 * tt * tt]), None)
    times = [1.0, 0.7, 1.3, 0.001]
    return nu, de, np.array([0.5, 3.0]), mom, times


def _own_share(nu, de, lam, times, flowing):
    """The share of the steady delayed emission landing in bins without a
    delayed-born state, from the card's definitions: G_i^(h)[d, b] = sum_{j in
    h} prod[i, j, d, b] / s_h[b] (pooled groups, states where s_g > 0), the
    Perron pair of K(0) with E_f(0) (flowing) or I (static) on the delayed
    rows, the creation Y_f = G_f x0 / k and the emission E_f(0) Y_f by the
    quadrature reference."""
    n, c = nu.shape[1], de.shape[3]
    prod = np.empty((c + 1, nu.shape[0], n, n))
    prod[0] = np.clip(nu - de.sum(axis=3), 0.0, None)
    for i in range(1, c + 1):
        prod[i] = de[..., i - 1]
    s = prod.sum(axis=(1, 3))
    s = s / s.sum()
    groups = [[0], list(range(1, c + 1))]
    sg = np.stack([s[g].sum(axis=0) for g in groups])
    act = [np.flatnonzero(sg[g] > 0) for g in range(2)]
    g_ = {(i, h): sum(prod[i, j] for j in groups[h]) / np.where(sg[h] > 0, sg[h], 1.0)[None, :]
          for i in range(c + 1) for h in range(2)}
    ref = PlugQuad(times, 0.5, 1.0)
    e0 = [ref.emission(lf, 0.0).real for lf in lam]
    off = [0, act[0].size, act[0].size + act[1].size]
    k_ = np.zeros((off[2], off[2]))
    for h in range(2):
        cols = slice(off[h], off[h + 1])
        k_[off[0]:off[1], cols] = g_[0, h][np.ix_(act[0], act[h])]
        acc = sum((e0[f - 1] if flowing else np.eye(n)) @ g_[f, h] for f in range(1, c + 1))
        k_[off[1]:off[2], cols] = acc[np.ix_(act[1], act[h])]
    ev, vec = np.linalg.eig(k_)
    i = int(np.argmax(ev.real))
    k = float(ev[i].real)
    x0 = np.abs(vec[:, i].real)
    x0 = x0 / x0.sum()
    num = den = 0.0
    for f in range(1, c + 1):
        y = sum(g_[f, h][:, act[h]] @ x0[off[h]:off[h + 1]] for h in range(2)) / k
        em = e0[f - 1] @ y
        num += float(em[np.setdiff1d(np.arange(n), act[1])].sum())
        den += float(em.sum())
    return num / den, k


def test_no_column_share_is_taken_at_the_flowing_perron_pair():
    """FL7 (card: the share at the flowing Perron pair) on a system where the
    pairs differ: the recorded no_column_share equals the own share at the
    flowing pair within 1e-10 relative (8e-14 measured), while the static
    pair's share differs by 3.7e-3 relative (REV-ea5fdf7-01, V30); k_flow
    and k_static are the own Perron roots."""
    nu, de, lam, mom, times = _share_system()
    net = flow.channel_network(times, kind='plug', loop_time_s=0.5)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, flow=net, kernel_policy='exponential')
    share_f, k_f = _own_share(nu, de, lam, times, True)
    share_s, k_s = _own_share(nu, de, lam, times, False)
    assert 3 not in op.state_bin and 0 < share_f < flow.NO_COLUMN_SHARE_MAX
    assert abs(share_f / share_s - 1.0) > 1e-3
    rec = op.record()['flow']
    assert rec['no_column_share'] == pytest.approx(share_f, rel=1e-10)
    assert op.k == pytest.approx(k_f, rel=1e-12) and op.k_static == pytest.approx(k_s, rel=1e-12)


# ===================================================================== FL8

_COST_SCRIPT = r'''
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import test_tfm_flow as T
from msrnoise import tfm
from msrnoise.tfm import flow
vol, lay = T.synthetic_volumes('C2')
t0 = time.perf_counter()
net = flow.msre_network(vol, 'C2')
for lam in T.LAM6:
    for w in tfm.REPORTING_OMEGA:
        net.emission(lam, 1j * w)
wall = time.perf_counter() - t0
print(json.dumps({'wall_s': wall, 'n_bins': 336, 'families': 6, 'omega': 61}))
'''


@pytest.mark.skipif(os.environ.get('MSRNOISE_TFM_FLOW_COST') != '1',
                    reason='FL8 cost report: opt-in (MSRNOISE_TFM_FLOW_COST=1)')
def test_fl8_cost_report():
    """FL8 (reported, not gated): E_f(s) of N0 on a C2-shaped set (336 bins,
    6 families) for the 61 reporting omega, in a child with 4 OpenBLAS/OMP
    threads; the wall time is printed."""
    env = _clean_env(OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    p = subprocess.run([sys.executable, '-c', _COST_SCRIPT, str(Path(__file__).parent)], env=env,
                       capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stderr[-3000:]
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    print(f"FL8: N0 on C2, 6 families x 61 omega, 4 threads: {rec['wall_s']:.2f} s")
    assert np.isfinite(rec['wall_s']) and rec['wall_s'] > 0
