"""Precursor transport on TFM bins: the emission operator of a prescribed
flow network (TASK-20261012-04 P5).

A static-fuel TFM emits the precursors made by a fission in bin d in bin d,
``H_f(s) = lambda_f/(lambda_f + s)``. With flowing fuel the precursor is
carried by the salt and decays somewhere along its path, in or out of the
modeled geometry. This module computes the **emission operator**

    E_f(s)[d', d] = int_0^inf lambda_f exp(-(lambda_f + s) t) P(x(t) in d' | created in d) dt,

the Laplace transform (``s = i omega``, convention ``exp(+i omega t)``), in
the time from creation to emission, of the probability density that a
family-f precursor created in bin d decays in bin d'. The TFM operator
(:mod:`msrnoise.tfm.operator`, ``flow=``) replaces ``H_f(s) delta(d', d)``
by it. A stagnant network gives ``E_f = H_f I``.

Network (:class:`FlowNetwork`): regions on the mesh bins, connections with
fixed split fractions and an optional external loop.

``plug``             bins ordered along the flow with per-bin transit times
                     tau_j; exact characteristic transfer, creation uniform
                     in residence time within a bin:
                     own bin ``lambda tau_j phi2(a tau_j)``, downstream bin k
                     ``phi1(a tau_j) exp(-a sum_{j<i<k} tau_i) lambda tau_k
                     phi1(a tau_k)``, outlet ``phi1(a tau_j) exp(-a sum_{i>j}
                     tau_i)``; ``a = lambda + s``, ``phi1(z) = (1 -
                     e^-z)/z``, ``phi2(z) = (z - 1 + e^-z)/z^2`` (series for
                     ``|z| < 2``, ``expm1`` forms above: cancellation-free).
``plug_compartment`` one residence time tau for the whole compartment (every
                     particle stays exactly tau), emission spread over its
                     bins by salt volume; created precursors uniform in
                     residence time.
``mixed``            one well-mixed compartment over its bins, mean
                     residence tau: emission ``v_k lambda tau/(1 + a tau)``,
                     outlet ``1/(1 + a tau)``, emission spread by salt volume
                     fraction ``v_k``.
``mixed_cells``      a first-order upwind chain of well-mixed cells with
                     residence ``tau_j`` (``dx_j/u`` on a FV mesh): the
                     ``transport.precursor_operator`` scheme, emission in k
                     of a precursor created in j ``prod_{i=j}^{k-1} 1/(1 + a
                     tau_i) lambda tau_k/(1 + a tau_k)``.
``stagnant``         no flow: ``E = H_f`` on the region's bins (zero-flow
                     networks, the static limit); no inlet or outlet.

Connections: every flowing region's outlet, and the loop's, is split over
targets (region inlets, ``'loop'`` or ``'exit'``, out of the model) with
fractions summing to 1 within :data:`FRACTION_TOL`. The loop is a pure delay
``tau_L`` with return fraction r (``transport.loop_transfer``: ``r exp(-a
tau_L)``) and no in-model emission. Recirculation is closed exactly: the
inlet fluxes solve ``M J = C o`` with ``M = I - C diag(T)`` (T the node
transfers inlet -> outlet), by Gaussian elimination without pivoting whose
pivots are formed from the node losses ``1 - T`` (written cancellation-
free) and the exits (M is column diagonally dominant; at s = 0 it is an
M-matrix, so ``E_f(0) >= 0`` exactly; the fast-circulation limit keeps
relative accuracy). ``E = W + P M^-1 C Q`` with W
the in-region emission, P inlet -> emission and Q creation -> outlet.

Outputs per decay constant: ``emission(lam, s)`` (n x n), the cancellation-
free difference ``emission_difference(lam, s) = E(0) - E(s)`` (telescoping
products of factor differences, O(s) near DC without subtraction), the
analytic ``emission_derivative(lam) = dE/ds(0)``, and the out-of-model
fraction ``out_of_model(lam)`` at s = 0 (exits plus loop losses, computed
from the outflows, not as ``1 - sum E``): ``sum_d' E(0)[d', d] + L(d) = 1``
for every network bin d (:meth:`FlowNetwork.conservation`).

:func:`msre_network` builds the default MSRE network N0 (card D6; Dulla et
al., ANE 31 (2004) 1709, p. 1723: core transit 8.4 s, total circulation
25.2 s) on an r-z mesh's bins from the salt volumes: one plug channel per
core ring (+z), one plug downcomer (-z), well-mixed (N0) or plug-compartment
(N1) heads, the loop closing the circuit.

Model statement (named in every flowing operator record,
:data:`FLOW_APPROXIMATIONS`): precursor transport is exact within the
prescribed flow; the neutron transfer is the static-fuel one.

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .kernels import log1p_c
from .layout import TFMDataError

KINDS = ('plug', 'plug_compartment', 'mixed', 'mixed_cells', 'stagnant')
PER_BIN_TIME_KINDS = ('plug', 'mixed_cells')        # times_s: one transit time per bin
RESIDENCE_KINDS = ('plug_compartment', 'mixed')     # residence_s: one time for the region
SPECIAL_NODES = ('loop', 'exit')
FRACTION_TOL = 1e-12          # connection fractions of a source must sum to 1 within this
NO_COLUMN_SHARE_MAX = 1e-3    # emission into bins without a delayed-born state: refused above
_SERIES_R = 2.0               # |z| below which phi_m and their derivatives use the series
_N_TERMS = 48                 # series terms (2^48/50! ~ 1e-50)
_DIFF_CLOSED = 1.5            # |z0| and |z0 + w| from which phi_difference uses the closed forms
_INV_FACT = [1.0 / math.factorial(k) for k in range(_N_TERMS + 4)]

# Dulla, Ravetto, Rostagno, ANE 31 (2004) 1709, p. 1723 (MOST MSRE-like hydraulics):
# docs/kb/sources/dulla-2004-ane31.md:110-117 (card K2)
DULLA_2004 = {'tau_core_s': 8.4, 'tau_plenum_s': 3.4, 'tau_loop_s': 10.0, 'tau_circuit_s': 25.2,
              'source': 'Dulla et al., ANE 31 (2004) 1709, p. 1723 (MOST MSRE-like): core 8.4 s, '
                        'each plenum 3.4 s, external loop 10.0 s, total 25.2 s'}
# card D2: the r-z meshes C2 (gate) and C1 (exchange); flat index d = ir + nr*iz
MSRE_LAYOUTS = {'C2': {'nr': 12, 'nz': 28, 'n_core_rings': 10, 'n_lower_layers': 4,
                       'n_upper_layers': 4},
                'C1': {'nr': 7, 'nz': 14, 'n_core_rings': 5, 'n_lower_layers': 2,
                       'n_upper_layers': 2}}
HEAD_KINDS = ('mixed', 'plug_compartment')        # N0, N1
FLOW_APPROXIMATIONS = (
    {'id': 'in_bin_birth_shape',
     'text': 'a TFM column is conditional on the static in-bin birth distribution of its born '
             'type; flow moves the delayed births within a bin',
     'bound': 'mesh refinement (C1 against C2) and eigen against uniform-in-fuel delayed-born '
              'columns'},
    {'id': 'in_bin_precursor_creation',
     'text': 'precursors are created uniformly in residence time within a plug bin (the true '
             'creation follows the fission density); mixed and mixed_cells bins are well mixed',
     'bound': 'second order in the bin length on smooth fields (manufactured plug against the '
              'expm reference); mesh refinement'},
    {'id': 'delayed_born_spectrum_by_family',
     'text': 'a pooled delayed-born column mixes the family spectra in their static proportions; '
             'flow changes the family mix per bin',
     'bound': 'the family grouping variant'},
    {'id': 'born_type_independence',
     'text': 'the production kernel does not depend on the born type of the birth',
     'bound': 'as for the static operator (TFM_NORMALIZATION_ORIENTATION 12.6)'},
    {'id': 'neutron_transport_in_a_moving_medium',
     'text': 'the frame effect of the salt speed on the neutron reaction rates is neglected '
             '(salt speed / thermal neutron speed ~ 1e-4)',
     'bound': 'not measured'},
    {'id': 'the_flow_model',
     'text': 'the prescribed network (region kinds, transit times, split fractions, loop delay '
             'and return fraction) is a model input',
     'bound': 'not verified; validated only against measured integral values'},
    {'id': 'zero_power',
     'text': 'no temperature or density feedback, no at-power state, no void',
     'bound': 'out of scope'})


# ------------------------------------------------------- elementary functions

def _arr(z):
    z = np.asarray(z)
    return z.astype(complex if np.iscomplexobj(z) else float)


def _series(z, m: int, deriv: bool = False):
    """phi_m(z) = sum_k (-z)^k/(k+m)! (or its derivative) by Horner."""
    x = -z
    if not deriv:
        acc = np.zeros_like(z) + _INV_FACT[_N_TERMS + m]
        for k in range(_N_TERMS - 1, -1, -1):
            acc = acc * x + _INV_FACT[k + m]
        return acc
    # d/dz sum_k c_k (-z)^k = -sum_{j>=0} (j+1) c_{j+1} (-z)^j
    acc = np.zeros_like(z) + _N_TERMS * _INV_FACT[_N_TERMS + m]
    for j in range(_N_TERMS - 2, -1, -1):
        acc = acc * x + (j + 1) * _INV_FACT[j + 1 + m]
    return -acc


def _split(z):
    z = _arr(z)
    small = np.abs(z) < _SERIES_R
    return z, small


def phi1(z):
    """phi1(z) = (1 - e^-z)/z (1 at 0), real or complex z, cancellation-free."""
    z, small = _split(z)
    out = np.empty_like(z)
    out[small] = _series(z[small], 1)
    zl = z[~small]
    out[~small] = -np.expm1(-zl) / zl
    return out


def phi2(z):
    """phi2(z) = (z - 1 + e^-z)/z^2 (1/2 at 0), cancellation-free (series for
    |z| < 2, (z + expm1(-z))/z^2 above)."""
    z, small = _split(z)
    out = np.empty_like(z)
    out[small] = _series(z[small], 2)
    zl = z[~small]
    out[~small] = (zl + np.expm1(-zl)) / (zl * zl)
    return out


def dphi1(z):
    """phi1'(z) = (z e^-z + expm1(-z))/z^2 (-1/2 at 0)."""
    z, small = _split(z)
    out = np.empty_like(z)
    out[small] = _series(z[small], 1, deriv=True)
    zl = z[~small]
    out[~small] = (zl * np.exp(-zl) + np.expm1(-zl)) / (zl * zl)
    return out


def dphi2(z):
    """phi2'(z) = -(2 z + (2 + z) expm1(-z))/z^3 (-1/6 at 0)."""
    z, small = _split(z)
    out = np.empty_like(z)
    out[small] = _series(z[small], 2, deriv=True)
    zl = z[~small]
    out[~small] = -(2.0 * zl + (2.0 + zl) * np.expm1(-zl)) / (zl * zl * zl)
    return out


def phi_difference(m: int, z0, w):
    """phi_m(z0) - phi_m(z1), z1 = z0 + w (m = 1, 2), without cancellation,
    in three branches:

    - the divided-difference series where |z0| < 2 and |z1| < 2;
    - otherwise the rearranged closed forms where |z0| >= 1.5 and
      |z1| >= 1.5 (they divide by z0 z1, so both ends stay away from 0);
    - otherwise the plain difference phi_m(z0) - phi_m(z1) through phi1 and
      phi2: one modulus is below 1.5 and the other at least 2, so |w| > 0.5
      and the difference does not cancel catastrophically. At z1 = 0 it
      gives the limits phi1(z0) - 1 = -z0 phi2(z0) and phi2(z0) - 1/2.

    On the harmonic axis (z0 = lambda tau > 0, w = s tau, Re s >= 0)
    |z1| >= |z0|, so the |z1| condition moves no pair there; off that axis it
    keeps z1 near 0 (e.g. s = -lambda on a bin with lambda tau >= 2) out of
    the closed forms."""
    if m not in (1, 2):
        raise ValueError('m must be 1 or 2')
    z0, w = np.broadcast_arrays(np.asarray(z0, dtype=complex), np.asarray(w, dtype=complex))
    z0, w = z0.copy(), w.copy()
    z1 = z0 + w
    out = np.empty_like(z0)
    ser = np.maximum(np.abs(z0), np.abs(z1)) < _SERIES_R
    closed = ~ser & (np.abs(z0) >= _DIFF_CLOSED) & (np.abs(z1) >= _DIFF_CLOSED)
    direct = ~ser & ~closed
    if ser.any():
        a, b, ww = z0[ser], z1[ser], w[ser]
        h = np.ones_like(a)
        ak = a.copy()
        acc = np.zeros_like(a)
        sign = -1.0
        for k in range(1, _N_TERMS + 1):
            # z1^k - z0^k = w h_k, h_1 = 1, h_{k+1} = z1 h_k + z0^k
            acc = acc + sign * h * _INV_FACT[k + m]
            h = b * h + ak
            ak = ak * a
            sign = -sign
        out[ser] = -ww * acc
    if direct.any():
        fn = phi1 if m == 1 else phi2
        out[direct] = fn(z0[direct]) - fn(z1[direct])
    if closed.any():
        a, b, ww = z0[closed], z1[closed], w[closed]
        psi0 = -np.expm1(-a)
        d1 = (ww * psi0 + a * np.exp(-a) * np.expm1(-ww)) / (a * b)
        if m == 1:
            out[closed] = d1
        else:
            out[closed] = (ww * (1.0 - phi1(a)) - a * d1) / (a * b)
    return out


def _exp_difference(lam, s, length):
    """exp(-lam L) - exp(-(lam + s) L) = exp(-lam L)(-expm1(-s L))."""
    return np.exp(-lam * length) * (-np.expm1(-s * length))


# ------------------------------------------------------------------ regions

class _Region:
    """A network region: bins (along the flow for plug and mixed_cells),
    per-bin times or one residence time, emission weights (salt volume
    fractions). values(lam, s) -> (W, O, I, T): in-region emission (k, j),
    creation -> outlet (j,), inlet -> emission (k,), inlet -> outlet;
    differences(lam, s) the same at s = 0 minus at s; derivatives(lam)
    d/ds at s = 0; delta(lam, s) = 1 - T (cancellation-free)."""

    def __init__(self, rid, kind, bins, times, weights):
        self.id, self.kind = rid, kind
        self.bins = np.asarray(bins, dtype=np.int64)
        self.m = int(self.bins.size)
        self.tau = np.asarray(times, dtype=float)
        self.v = None if weights is None else np.asarray(weights, dtype=float)

    @property
    def flowing(self) -> bool:
        return self.kind != 'stagnant'

    def total_time(self) -> float:
        if self.kind in PER_BIN_TIME_KINDS:
            return float(self.tau.sum())
        if self.kind in RESIDENCE_KINDS:
            return float(self.tau[0])
        return float('inf')

    def record(self) -> dict:
        out = {'id': self.id, 'kind': self.kind, 'n_bins': self.m, 'bins': self.bins.tolist()}
        if self.kind in PER_BIN_TIME_KINDS:
            out['times_s'] = self.tau.tolist()
            out['transit_time_s'] = float(self.tau.sum())
        elif self.kind in RESIDENCE_KINDS:
            out['residence_s'] = float(self.tau[0])
            out['emission_weights'] = self.v.tolist()
        return out


class _Stagnant(_Region):
    def values(self, lam, s):
        return np.diag(np.full(self.m, lam / (lam + s))), None, None, None

    def differences(self, lam, s):
        return np.diag(np.full(self.m, s / (lam + s))), None, None, None

    def derivatives(self, lam):
        return np.diag(np.full(self.m, -1.0 / lam)), None, None, None


class _Plug(_Region):
    def __init__(self, *args):
        super().__init__(*args)
        m, tau = self.m, self.tau
        csum = np.cumsum(tau)
        self.total = float(csum[-1])
        self.before = np.concatenate([[0.0], csum[:-1]])          # sum_{i<k} tau_i
        between = np.zeros((m, m))                                 # [k, j]: sum_{j<i<k} tau_i
        after = np.zeros(m)                                        # sum_{i>j} tau_i
        for j in range(m - 1):
            c = np.cumsum(tau[j + 1:])
            between[j + 2:, j] = c[:m - j - 2]
            after[j] = c[-1]
        self.between, self.after = between, after
        self.lower = np.tril(np.ones((m, m), dtype=bool), -1)      # k > j

    def _parts(self, lam, a):
        z = a * self.tau
        sig = phi1(z)                                  # survive the rest of the creation bin
        eps = lam * self.tau * sig                     # decay within a bin after entering it
        own = lam * self.tau * phi2(z)                 # decay within the creation bin
        return sig, eps, own

    def values(self, lam, s):
        a = lam + s
        sig, eps, own = self._parts(lam, a)
        e = np.exp(-a * self.between)
        w = np.where(self.lower, sig[None, :] * e * eps[:, None], 0.0)
        w[np.diag_indices(self.m)] = own
        o = sig * np.exp(-a * self.after)
        i = np.exp(-a * self.before) * eps
        return w, o, i, np.exp(-a * self.total)

    def delta(self, lam, s):
        return -np.expm1(-(lam + s) * self.total)

    def differences(self, lam, s):
        sig0, eps0, _ = self._parts(lam, lam)
        sig1, _, _ = self._parts(lam, lam + s)
        z0, w_ = lam * self.tau, s * self.tau
        dsig = phi_difference(1, z0, w_)
        deps = lam * self.tau * dsig
        down = lam * self.tau * phi_difference(2, z0, w_)
        e0 = np.exp(-lam * self.between)
        e1 = np.exp(-(lam + s) * self.between)
        de = e0 * (-np.expm1(-s * self.between))
        dw = np.where(self.lower, dsig[None, :] * e0 * eps0[:, None]
                      + sig1[None, :] * de * eps0[:, None]
                      + sig1[None, :] * e1 * deps[:, None], 0.0)
        dw[np.diag_indices(self.m)] = down
        ea0 = np.exp(-lam * self.after)
        do = dsig * ea0 + sig1 * _exp_difference(lam, s, self.after)
        eb1 = np.exp(-(lam + s) * self.before)
        di = _exp_difference(lam, s, self.before) * eps0 + eb1 * deps
        return dw, do, di, _exp_difference(lam, s, self.total)

    def derivatives(self, lam):
        tau = self.tau
        z0 = lam * tau
        sig0 = phi1(z0)
        eps0 = lam * tau * sig0
        dp1 = dphi1(z0)
        dsig = tau * dp1
        deps = lam * tau * tau * dp1
        e0 = np.exp(-lam * self.between)
        de = -self.between * e0
        dw = np.where(self.lower, dsig[None, :] * e0 * eps0[:, None]
                      + sig0[None, :] * de * eps0[:, None]
                      + sig0[None, :] * e0 * deps[:, None], 0.0)
        dw[np.diag_indices(self.m)] = lam * tau * tau * dphi2(z0)
        ea0 = np.exp(-lam * self.after)
        do = dsig * ea0 - sig0 * self.after * ea0
        eb0 = np.exp(-lam * self.before)
        di = -self.before * eb0 * eps0 + eb0 * deps
        return dw, do, di, -self.total * np.exp(-lam * self.total)


class _PlugCompartment(_Region):
    def values(self, lam, s):
        t = float(self.tau[0])
        z = np.atleast_1d((lam + s) * t)
        p1, p2 = phi1(z)[0], phi2(z)[0]
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * p2)
        return w, np.full(self.m, p1), self.v * (lam * t * p1), np.exp(-(lam + s) * t)

    def delta(self, lam, s):
        return -np.expm1(-(lam + s) * float(self.tau[0]))

    def differences(self, lam, s):
        t = float(self.tau[0])
        d1 = phi_difference(1, lam * t, s * t)[()]
        d2 = phi_difference(2, lam * t, s * t)[()]
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * d2)
        return w, np.full(self.m, d1, dtype=complex), self.v * (lam * t * d1), \
            _exp_difference(lam, s, t)

    def derivatives(self, lam):
        t = float(self.tau[0])
        z0 = lam * t
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * t * dphi2(np.atleast_1d(z0))[0])
        d1 = dphi1(np.atleast_1d(z0))[0]
        return w, np.full(self.m, t * d1), self.v * (lam * t * t * d1), -t * np.exp(-lam * t)


class _Mixed(_Region):
    def values(self, lam, s):
        t = float(self.tau[0])
        p = 1.0 / (1.0 + (lam + s) * t)
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * p)
        return w, np.full(self.m, p), self.v * (lam * t * p), p

    def delta(self, lam, s):
        a = lam + s
        t = float(self.tau[0])
        return a * t / (1.0 + a * t)

    def differences(self, lam, s):
        t = float(self.tau[0])
        p0 = 1.0 / (1.0 + lam * t)
        p1 = 1.0 / (1.0 + (lam + s) * t)
        dp = p0 * p1 * s * t
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * dp)
        return w, np.full(self.m, dp, dtype=complex), self.v * (lam * t * dp), dp

    def derivatives(self, lam):
        t = float(self.tau[0])
        p0 = 1.0 / (1.0 + lam * t)
        dp = -t * p0 * p0
        w = np.outer(self.v, np.ones(self.m)) * (lam * t * dp)
        return w, np.full(self.m, dp), self.v * (lam * t * dp), dp


class _MixedCells(_Region):
    def _range_products(self, p):
        """P[k, j] = prod_{i=j}^{k} p_i (k >= j), 0 above the diagonal."""
        m = self.m
        out = np.zeros((m, m), dtype=p.dtype)
        for j in range(m):
            out[j:, j] = np.cumprod(p[j:])
        return out

    def _range_sums(self, q):
        m = self.m
        out = np.zeros((m, m), dtype=q.dtype)
        for j in range(m):
            out[j:, j] = np.cumsum(q[j:])
        return out

    def _from_products(self, lam, pr):
        tau = self.tau
        w = lam * tau[:, None] * pr
        return w, pr[-1, :].copy(), lam * tau * pr[:, 0], pr[-1, 0]

    def values(self, lam, s):
        p = 1.0 / (1.0 + (lam + s) * self.tau)
        return self._from_products(lam, self._range_products(p))

    def delta(self, lam, s):
        a = lam + s
        q = log1p_c(a * self.tau) if np.iscomplexobj(a) else np.log1p(a * self.tau)
        return -np.expm1(-np.sum(q))

    def differences(self, lam, s):
        p0 = 1.0 / (1.0 + lam * self.tau)
        pr0 = self._range_products(p0)
        q = log1p_c(s * self.tau * p0)             # p_i(s)/p_i(0) = 1/(1 + s tau_i p_i(0))
        dpr = pr0 * (-np.expm1(-self._range_sums(q)))
        dpr = np.where(np.tril(np.ones((self.m, self.m), dtype=bool)), dpr, 0.0)
        return self._from_products(lam, dpr)

    def derivatives(self, lam):
        p0 = 1.0 / (1.0 + lam * self.tau)
        pr0 = self._range_products(p0)
        dpr = pr0 * self._range_sums(-self.tau * p0)
        return self._from_products(lam, dpr)


_REGION_CLASSES = {'plug': _Plug, 'plug_compartment': _PlugCompartment, 'mixed': _Mixed,
                   'mixed_cells': _MixedCells, 'stagnant': _Stagnant}


def _solve_circuit(m, loss, b):
    """Solve M X = B, M = I - C diag(T) on the network nodes, by Gaussian
    elimination without pivoting (M is column diagonally dominant) with
    every pivot formed from its column sum (the Grassmann-Taksar-Heyman
    form): the column sums of M are the node losses ``loss_k = delta_k +
    e_k T_k`` (delta = 1 - T, decay in transit or the loop's unreturned
    part, written cancellation-free; e the exit fraction; the fractions of
    a source taken to sum to 1 exactly), carried through the elimination as
    ``s_j <- s_j - (m_kj / m_kk) s_k``, and the pivot is ``m_kk = s_k -
    sum_{i>k} m_ik``. The small pivot that closes a nearly lossless circuit
    is then a sum of losses, not a difference of O(1) numbers (relative
    accuracy eps instead of eps/loss: the fast-circulation limit). At
    s = 0 (an M-matrix) every step adds nonnegative terms, so X >= 0 for
    B >= 0."""
    a = np.array(m, dtype=np.result_type(m, loss, b, float))
    x = np.array(b, dtype=a.dtype)
    sums = np.array(loss, dtype=a.dtype)
    n = a.shape[0]
    for k in range(n):
        piv = sums[k] - a[k + 1:, k].sum()
        if piv == 0:
            raise TFMDataError('flow network: singular recirculation system (a closed circuit '
                               'without decay or loss)')
        a[k, k] = piv
        for i in range(k + 1, n):
            f = a[i, k] / piv
            if f != 0:
                a[i, k + 1:] = a[i, k + 1:] - f * a[k, k + 1:]
                x[i] = x[i] - f * x[k]
        sums[k + 1:] = sums[k + 1:] - (a[k, k + 1:] / piv) * sums[k]
    for k in range(n - 1, -1, -1):
        rhs = x[k] - a[k, k + 1:] @ x[k + 1:] if k + 1 < n else x[k]
        x[k] = rhs / a[k, k]
    return x


def _finite_time(name, t, *, allow_zero=False):
    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)):
        raise ValueError(f'{name}: times must be finite')
    if np.any(t < 0) or (not allow_zero and np.any(t == 0)):
        raise ValueError(f'{name}: times must be ' + ('nonnegative' if allow_zero else 'positive'))
    return t


# ------------------------------------------------------------------ network

class FlowNetwork:
    """A prescribed precursor flow network on the bins of a TFM mesh.

    n_bins: the mesh bin count. volumes: (n_bins,) salt volume per bin
    (finite, >= 0); every network bin must hold salt (TFMDataError
    otherwise), and the ``mixed`` and ``plug_compartment`` regions spread
    their emission by it. regions: dicts ``{'id', 'kind', 'bins'}`` plus
    ``'times_s'`` (one positive transit time per bin, along the flow:
    ``plug``, ``mixed_cells``) or ``'residence_s'`` (one positive time:
    ``mixed``, ``plug_compartment``); ``stagnant`` takes neither. Regions do
    not overlap; ids are unique and not ``'loop'``/``'exit'``.
    connections: dicts ``{'from': region id | 'loop', 'to': region id |
    'loop' | 'exit', 'fraction': f}``; every flowing region's outlet and
    the loop's are split with fractions in [0, 1] (to roundoff:
    :data:`FRACTION_TOL`) summing to 1 within :data:`FRACTION_TOL`; a stagnant region has none. loop: None or
    ``{'time_s': tau_L >= 0, 'return_fraction': r in [0, 1]}`` (the
    ``transport.loop_transfer`` law ``r exp(-(lambda + s) tau_L)``); a loop
    needs an inflow and an outflow. Spec errors raise ValueError."""

    def __init__(self, n_bins: int, regions, connections=(), loop=None, *, volumes,
                 label: str | None = None, meta: dict | None = None):
        if isinstance(n_bins, bool) or int(n_bins) != n_bins or int(n_bins) < 1:
            raise ValueError('n_bins must be a positive integer')
        n = int(n_bins)
        self.n_bins = n
        vol = np.array(volumes, dtype=float)
        if vol.shape != (n,) or not np.all(np.isfinite(vol)) or np.any(vol < 0):
            raise ValueError(f'volumes must hold {n} finite nonnegative salt volumes')
        vol.flags.writeable = False
        self.volumes = vol
        self.label = label
        self.meta = dict(meta or {})
        regions = list(regions)
        if not regions:
            raise ValueError('a flow network needs at least one region')
        owner = np.full(n, -1, dtype=np.int64)
        self.regions = []
        ids = []
        for r, spec in enumerate(regions):
            spec = dict(spec)
            rid, kind = spec.get('id'), spec.get('kind')
            if not isinstance(rid, str) or not rid or rid in SPECIAL_NODES:
                raise ValueError(f'region {r}: id must be a nonempty string other than '
                                 f'{SPECIAL_NODES}')
            if rid in ids:
                raise ValueError(f'duplicate region id {rid!r}')
            ids.append(rid)
            if kind not in KINDS:
                raise ValueError(f'region {rid!r}: kind {kind!r} not in {KINDS}')
            extra = set(spec) - {'id', 'kind', 'bins', 'times_s', 'residence_s'}
            if extra:
                raise ValueError(f'region {rid!r}: unknown keys {sorted(extra)}')
            bins = np.asarray(spec.get('bins', []))
            if bins.ndim != 1 or bins.size == 0 or not np.issubdtype(bins.dtype, np.integer):
                raise ValueError(f'region {rid!r}: bins must be a nonempty list of bin indices')
            bins = bins.astype(np.int64)
            if bins.min() < 0 or bins.max() >= n:
                raise ValueError(f'region {rid!r}: bin index out of range [0, {n})')
            if np.unique(bins).size != bins.size:
                raise ValueError(f'region {rid!r}: repeated bins')
            clash = owner[bins] >= 0
            if clash.any():
                other = ids[int(owner[bins[clash][0]])]
                raise ValueError(f'regions {other!r} and {rid!r} overlap (bins '
                                 f'{bins[clash].tolist()})')
            owner[bins] = r
            dry = bins[vol[bins] <= 0]
            if dry.size:
                raise TFMDataError(f'region {rid!r}: network bins without salt {dry.tolist()}')
            weights = None
            if kind in PER_BIN_TIME_KINDS:
                if 'residence_s' in spec or 'times_s' not in spec:
                    raise ValueError(f'region {rid!r} ({kind}): give times_s, one transit time '
                                     'per bin along the flow')
                times = _finite_time(f'region {rid!r}', spec['times_s'])
                if times.shape != (bins.size,):
                    raise ValueError(f'region {rid!r}: times_s must hold one time per bin '
                                     f'({bins.size})')
            elif kind in RESIDENCE_KINDS:
                if 'times_s' in spec or 'residence_s' not in spec:
                    raise ValueError(f'region {rid!r} ({kind}): give residence_s, one time')
                times = _finite_time(f'region {rid!r}', np.atleast_1d(spec['residence_s']))
                if times.shape != (1,):
                    raise ValueError(f'region {rid!r}: residence_s must be one time')
                vb = vol[bins]
                weights = vb / vb.sum()
            else:
                if 'times_s' in spec or 'residence_s' in spec:
                    raise ValueError(f'region {rid!r}: a stagnant region takes no times')
                times = np.zeros(0)
            self.regions.append(_REGION_CLASSES[kind](rid, kind, bins, times, weights))
        self.owner = owner
        self.covered = owner >= 0
        self.covered.flags.writeable = False
        # ---- nodes: flowing regions, then the loop
        self.nodes = [g for g in self.regions if g.flowing]
        index = {g.id: k for k, g in enumerate(self.nodes)}
        self.loop = None
        if loop is not None:
            lp = dict(loop)
            extra = set(lp) - {'time_s', 'return_fraction'}
            if extra or 'time_s' not in lp:
                raise ValueError("loop must be {'time_s': tau_L, 'return_fraction': r}")
            t = float(_finite_time('loop', [lp['time_s']], allow_zero=True)[0])
            rf = float(lp.get('return_fraction', 1.0))
            if not np.isfinite(rf) or not 0.0 <= rf <= 1.0:
                raise ValueError('loop return_fraction must be in [0, 1]')
            self.loop = {'time_s': t, 'return_fraction': rf}
            index['loop'] = len(self.nodes)
        nn = len(index)
        self.n_nodes = nn
        self._index = index
        c = np.zeros((nn, nn))
        ex = np.zeros(nn)
        seen = set()
        sums = np.zeros(nn)
        stagnant_ids = {g.id for g in self.regions if not g.flowing}
        for spec in connections:
            spec = dict(spec)
            if set(spec) != {'from', 'to', 'fraction'}:
                raise ValueError("connections are {'from', 'to', 'fraction'} dicts")
            src, dst, f = spec['from'], spec['to'], spec['fraction']
            for name in (src, dst):
                if name in stagnant_ids:
                    raise ValueError(f'stagnant region {name!r} has no inlet or outlet')
            if src not in index:
                raise ValueError(f'connection from unknown node {src!r}')
            if dst != 'exit' and dst not in index:
                raise ValueError(f'connection to unknown node {dst!r}')
            if (src, dst) in seen:
                raise ValueError(f'duplicate connection {src!r} -> {dst!r}')
            seen.add((src, dst))
            f = float(f)
            if not np.isfinite(f) or not 0.0 <= f <= 1.0 + FRACTION_TOL:
                raise ValueError(f'connection {src!r} -> {dst!r}: fraction must be in [0, 1]')
            k = index[src]
            sums[k] += f
            if dst == 'exit':
                ex[k] += f
            else:
                c[index[dst], k] += f
        for name, k in index.items():
            if abs(sums[k] - 1.0) > FRACTION_TOL:
                raise ValueError(f'the outlet fractions of {name!r} sum to {sums[k]!r}, not 1 '
                                 f'(within {FRACTION_TOL:g})')
        if self.loop is not None and not c[index['loop'], :].any():
            raise ValueError('the loop receives no flow')
        self.C, self.exit = c, ex
        self._cache0 = {}

    # -------------------------------------------------------------- pieces
    def _node_values(self, lam, s):
        """Per node (W, O, I, T) at s and delta = 1 - T."""
        vals, deltas = [], []
        for g in self.nodes:
            vals.append(g.values(lam, s))
            deltas.append(g.delta(lam, s))
        if self.loop is not None:
            t, r = self.loop['time_s'], self.loop['return_fraction']
            a = lam + s
            vals.append((None, None, None, r * np.exp(-a * t)))
            deltas.append((1.0 - r) - r * np.expm1(-a * t))
        return vals, np.array(deltas)

    def _matrices(self, vals, dtype):
        """W (n, n) in-region, P (n, nodes) inlet -> emission, Q (nodes, n)
        creation -> outlet, T (nodes,)."""
        n, nn = self.n_bins, self.n_nodes
        w = np.zeros((n, n), dtype=dtype)
        p = np.zeros((n, nn), dtype=dtype)
        q = np.zeros((nn, n), dtype=dtype)
        t = np.zeros(nn, dtype=dtype)
        for k, (g, (wg, og, ig, tg)) in enumerate(zip(self.nodes, vals)):
            w[np.ix_(g.bins, g.bins)] = wg
            p[g.bins, k] = ig
            q[k, g.bins] = og
            t[k] = tg
        if self.loop is not None:
            t[-1] = vals[-1][3]
        return w, p, q, t

    def _stagnant(self, lam, s, which):
        """In-region emission of the stagnant regions (n, n), or None."""
        out = None
        for g in self.regions:
            if g.flowing:
                continue
            wg = getattr(g, which)(lam, s)[0] if which != 'derivatives' else g.derivatives(lam)[0]
            if out is None:
                out = np.zeros((self.n_bins, self.n_bins), dtype=wg.dtype)
            out[np.ix_(g.bins, g.bins)] = wg
        return out

    def _system(self, t, delta):
        """M = I - C diag(T) and the node losses delta + e T (its column sums
        for fractions summing to 1)."""
        return np.eye(self.n_nodes) - self.C * t[None, :], delta + self.exit * t

    def _check_lam(self, lam):
        lam = float(lam)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError('lam must be a positive finite decay constant')
        return lam

    def _state0(self, lam):
        """Cached s = 0 pieces: W, P, Q, T, delta, M, Y = M^-1 C (real)."""
        if lam not in self._cache0:
            vals, delta = self._node_values(lam, 0.0)
            w, p, q, t = self._matrices(vals, float)
            st = self._stagnant(lam, 0.0, 'values')
            if st is not None:
                w = w + st
            m, loss = self._system(t, delta)
            y = _solve_circuit(m, loss, self.C) if self.n_nodes else np.zeros((0, 0))
            self._cache0[lam] = {'W': w, 'P': p, 'Q': q, 'T': t, 'delta': delta, 'M': m,
                                 'loss': loss, 'Y': y, 'vals': vals}
        return self._cache0[lam]

    # ------------------------------------------------------------- public
    def emission(self, lam, s=0.0) -> np.ndarray:
        """E(s) (n_bins, n_bins), [d', d]: emission in d' per precursor created
        in d (Laplace weight exp(-s t)); real at s = 0, complex otherwise.
        Columns of bins outside the network are 0."""
        lam = self._check_lam(lam)
        s = complex(s)
        if s == 0:
            st = self._state0(lam)
            return st['W'] + (st['P'] @ st['Y']) @ st['Q']
        vals, delta = self._node_values(lam, s)
        w, p, q, t = self._matrices(vals, complex)
        stg = self._stagnant(lam, s, 'values')
        if stg is not None:
            w = w + stg
        y = _solve_circuit(*self._system(t, delta), self.C.astype(complex)) if self.n_nodes \
            else np.zeros((0, 0), dtype=complex)
        return w + (p @ y) @ q

    def emission_difference(self, lam, s) -> np.ndarray:
        """E(0) - E(s), cancellation-free (O(s) near DC): telescoping products
        of the factor differences and ``Y(0) - Y(s) = M(0)^-1 C diag(T(0) -
        T(s)) Y(s)``."""
        lam = self._check_lam(lam)
        s = complex(s)
        n = self.n_bins
        if s == 0:
            return np.zeros((n, n), dtype=complex)
        st = self._state0(lam)
        vals1, delta1 = self._node_values(lam, s)
        w1, p1, q1, t1 = self._matrices(vals1, complex)
        diffs = [g.differences(lam, s) for g in self.nodes]
        if self.loop is not None:
            t, r = self.loop['time_s'], self.loop['return_fraction']
            diffs.append((None, None, None, r * _exp_difference(lam, s, t)))
        dw, dp, dq, dt = self._matrices(diffs, complex)
        stg = self._stagnant(lam, s, 'differences')
        if stg is not None:
            dw = dw + stg
        if self.n_nodes:
            y1 = _solve_circuit(*self._system(t1, delta1), self.C.astype(complex))
            dy = _solve_circuit(st['M'], st['loss'], self.C * dt[None, :]) @ y1
            y0 = st['Y']
            out = dw + (dp @ y0) @ st['Q'] + (p1 @ dy) @ st['Q'] + (p1 @ y1) @ dq
        else:
            out = dw
        return out

    def emission_pair(self, lam, s):
        """(E(s), E(0) - E(s))."""
        return self.emission(lam, s), self.emission_difference(lam, s)

    def emission_derivative(self, lam) -> np.ndarray:
        """dE/ds at s = 0 (real, analytic): the product rule over the factors
        and ``dY = M(0)^-1 C diag(dT) Y(0)``."""
        lam = self._check_lam(lam)
        st = self._state0(lam)
        ders = [g.derivatives(lam) for g in self.nodes]
        if self.loop is not None:
            t, r = self.loop['time_s'], self.loop['return_fraction']
            ders.append((None, None, None, -t * r * np.exp(-lam * t)))
        dw, dp, dq, dt = self._matrices(ders, float)
        stg = self._stagnant(lam, 0.0, 'derivatives')
        if stg is not None:
            dw = dw + stg
        if not self.n_nodes:
            return dw
        dy = _solve_circuit(st['M'], st['loss'], self.C * dt[None, :]) @ st['Y']
        return dw + (dp @ st['Y']) @ st['Q'] + (st['P'] @ dy) @ st['Q'] + (st['P'] @ st['Y']) @ dq

    def out_of_model(self, lam) -> np.ndarray:
        """L(d) at s = 0: the fraction of the precursors created in d that
        decay out of the model (in the loop, or not returned by it) or leave
        through an exit; computed from the outflows (``Out = o + T J``,
        ``J = Y o``), not as 1 - sum E. NaN for bins outside the network."""
        lam = self._check_lam(lam)
        st = self._state0(lam)
        out = np.full(self.n_bins, np.nan)
        cov = self.covered
        if not self.n_nodes:
            out[cov] = 0.0
            return out
        j = st['Y'] @ st['Q']                        # inlet flux per node and creation bin
        outflow = st['Q'] + st['T'][:, None] * j
        lost = self.exit @ outflow
        if self.loop is not None:
            lost = lost + st['delta'][-1] * j[-1]
        out[cov] = lost[cov]
        return out

    def conservation(self, lam) -> dict:
        """sum_d' E(0)[d', d] + L(d) - 1 over the network bins and min E(0)."""
        e0 = self.emission(lam, 0.0)
        ell = self.out_of_model(lam)
        cov = self.covered
        dev = e0[:, cov].sum(axis=0) + ell[cov] - 1.0
        return {'max_abs_defect': float(np.max(np.abs(dev))), 'min_E0': float(e0.min()),
                'out_of_model_min': float(np.min(ell[cov])),
                'out_of_model_max': float(np.max(ell[cov]))}

    def circuit_time(self) -> dict:
        """Region transit/residence times and the loop time [s]."""
        out = {g.id: g.total_time() for g in self.nodes}
        if self.loop is not None:
            out['loop'] = self.loop['time_s']
        return out

    def fingerprint(self) -> str:
        payload = repr((self.n_bins, self.volumes.tobytes().hex(),
                        [(g.id, g.kind, g.bins.tolist(), g.tau.tolist()) for g in self.regions],
                        self.C.tolist(), self.exit.tolist(), self.loop))
        return hashlib.sha256(payload.encode()).hexdigest()

    def record(self) -> dict:
        conn = []
        names = {k: name for name, k in self._index.items()}
        for k in range(self.n_nodes):
            for t in range(self.n_nodes):
                if self.C[t, k] > 0:
                    conn.append({'from': names[k], 'to': names[t], 'fraction': float(self.C[t, k])})
            if self.exit[k] > 0:
                conn.append({'from': names[k], 'to': 'exit', 'fraction': float(self.exit[k])})
        return {'label': self.label, 'n_bins': self.n_bins,
                'n_network_bins': int(self.covered.sum()),
                'regions': [g.record() for g in self.regions], 'connections': conn,
                'loop': None if self.loop is None else dict(self.loop),
                'times_s': self.circuit_time(),
                'volumes_sha256': hashlib.sha256(self.volumes.tobytes()).hexdigest(),
                'fingerprint': self.fingerprint(), 'meta': self.meta,
                'definition': 'E_f(s)[d\', d] = int lambda_f exp(-(lambda_f + s) t) P(x(t) in d\' | '
                              'created in d) dt; recirculation closed exactly (Gaussian elimination '
                              'without pivoting); the loop is a pure delay with return fraction, '
                              'no in-model emission'}


# ---------------------------------------------------------------- builders

def stagnant_network(n_bins: int, bins=None, *, volumes=None, label='stagnant') -> FlowNetwork:
    """A zero-flow network: one stagnant region over ``bins`` (default all
    bins; volumes default 1 per bin). Its operator equals the static one."""
    n = int(n_bins)
    b = np.arange(n) if bins is None else np.asarray(bins, dtype=np.int64)
    vol = np.ones(n) if volumes is None else volumes
    return FlowNetwork(n, [{'id': 'stagnant', 'kind': 'stagnant', 'bins': b.tolist()}],
                       volumes=vol, label=label)


def channel_network(times_s, *, kind: str = 'plug', loop_time_s=None,
                    return_fraction: float = 1.0, volumes=None, n_bins=None, bins=None,
                    label=None) -> FlowNetwork:
    """One channel (``plug`` or ``mixed_cells``) through ``bins`` (default
    0..m-1, along the flow) with per-bin transit times, closed by a loop
    (``loop_time_s``, ``return_fraction``) or open (``loop_time_s=None``:
    the outlet leaves the model, transport's open inlet)."""
    if kind not in PER_BIN_TIME_KINDS:
        raise ValueError(f'kind must be one of {PER_BIN_TIME_KINDS}')
    t = np.asarray(times_s, dtype=float)
    b = np.arange(t.size) if bins is None else np.asarray(bins, dtype=np.int64)
    n = int(b.max()) + 1 if n_bins is None else int(n_bins)
    vol = np.ones(n) if volumes is None else volumes
    regions = [{'id': 'channel', 'kind': kind, 'bins': b.tolist(), 'times_s': t.tolist()}]
    if loop_time_s is None:
        conn = [{'from': 'channel', 'to': 'exit', 'fraction': 1.0}]
        loop = None
    else:
        conn = [{'from': 'channel', 'to': 'loop', 'fraction': 1.0},
                {'from': 'loop', 'to': 'channel', 'fraction': 1.0}]
        loop = {'time_s': float(loop_time_s), 'return_fraction': float(return_fraction)}
    return FlowNetwork(n, regions, conn, loop, volumes=vol, label=label or f'{kind} channel')


def _msre_source(tau_core_s: float, tau_circuit_s: float) -> str:
    """The attribution string of an MSRE network's times: Dulla's core and
    circuit times, cited, when both are Dulla's, else the times as given
    (9.4 s for the core is ORNL-TM-728, Table 5.4); in both branches the
    downcomer, head and loop times are derived from the volumes (Dulla's
    plenum and loop times are not used)."""
    if tau_core_s == DULLA_2004['tau_core_s'] and tau_circuit_s == DULLA_2004['tau_circuit_s']:
        return (f'core {tau_core_s:g} s and circuit {tau_circuit_s:g} s (Dulla et al., ANE 31 '
                '(2004) 1709, p. 1723, MOST MSRE-like); downcomer, head and external loop '
                'times from the salt volumes')
    core = (f'core {tau_core_s:g} s (ORNL-TM-728, Table 5.4)' if tau_core_s == 9.4
            else f'core {tau_core_s:g} s as given')
    return (f'{core}, circuit {tau_circuit_s:g} s as given; downcomer, head and external '
            f'loop times from the salt volumes (Dulla et al., ANE 31 (2004) 1709, p. 1723: '
            f'core {DULLA_2004["tau_core_s"]:g} s, circuit {DULLA_2004["tau_circuit_s"]:g} s)')


def msre_network(volumes, layout='C2', *, heads: str = 'mixed',
                 tau_core_s: float = DULLA_2004['tau_core_s'],
                 tau_circuit_s: float = DULLA_2004['tau_circuit_s'],
                 return_fraction: float = 1.0, label: str | None = None) -> FlowNetwork:
    """The default MSRE flow network N0 (card D6) on an r-z mesh's bins.

    volumes: salt volume per bin (flat index ``d = ir + nr iz``); layout:
    'C2', 'C1' (:data:`MSRE_LAYOUTS`) or a dict with ``nr``, ``nz``,
    ``n_core_rings``, ``n_lower_layers``, ``n_upper_layers`` (``nr =
    n_core_rings + 2``: core rings, the can, the downcomer). Core layers
    ``iz`` in ``[n_lower, nz - n_upper)``.

    * core: one plug channel per ring, +z, every ring with transit time
      tau_core; Q = V_core / tau_core, ring i carries V_ring,i / tau_core
      (per-bin time tau_core V_bin / V_ring,i);
    * downcomer: one plug channel (ring nr - 1, core layers), -z, per-bin
      time V_bin / Q;
    * lower and upper head (every bin of the head layers with salt): one
      compartment each, ``heads='mixed'`` (N0, mean residence V_head / Q)
      or ``'plug_compartment'`` (N1, residence exactly V_head / Q), emission
      by salt volume;
    * connections: loop -> downcomer top; downcomer bottom -> lower head;
      lower head -> ring i with fraction V_ring,i / V_core; rings -> upper
      head; upper head -> loop;
    * loop: pure delay tau_L = tau_circuit - (tau_dc + tau_LH + tau_core +
      tau_UH), return fraction r; tau_L <= 0 raises TFMDataError (the card's
      stop).

    The can ring must hold no salt in the core layers and every core and
    downcomer bin must hold salt (TFMDataError otherwise). ``meta`` records
    Q, the region times, the volumes and tau_L."""
    lay = dict(MSRE_LAYOUTS[layout]) if isinstance(layout, str) else dict(layout)
    try:
        nr, nz = int(lay['nr']), int(lay['nz'])
        nc, nl, nu = int(lay['n_core_rings']), int(lay['n_lower_layers']), int(lay['n_upper_layers'])
    except KeyError as exc:
        raise ValueError(f'layout misses {exc}') from None
    if heads not in HEAD_KINDS:
        raise ValueError(f'heads must be one of {HEAD_KINDS}')
    if nr != nc + 2 or nc < 1 or nl < 1 or nu < 1 or nz - nl - nu < 1:
        raise ValueError('layout needs nr = n_core_rings + 2 (rings, can, downcomer), at least '
                         'one core ring and one lower, upper and core layer')
    for name, t in (('tau_core_s', tau_core_s), ('tau_circuit_s', tau_circuit_s)):
        if not np.isfinite(t) or t <= 0:
            raise ValueError(f'{name} must be positive and finite')
    vol = np.asarray(volumes, dtype=float)
    if vol.shape != (nr * nz,) or not np.all(np.isfinite(vol)) or np.any(vol < 0):
        raise ValueError(f'volumes must hold nr * nz = {nr * nz} finite nonnegative values')
    v2 = vol.reshape(nz, nr)
    core = np.arange(nl, nz - nu)

    def flat(ir, iz):
        return int(ir + nr * iz)
    can = v2[core, nc]
    if np.any(can > 0):
        raise TFMDataError(f'the can ring (ir = {nc}) holds salt in core layers '
                           f'{core[can > 0].tolist()}')
    lower = [flat(ir, iz) for iz in range(nl) for ir in range(nr) if v2[iz, ir] > 0]
    upper = [flat(ir, iz) for iz in range(nz - nu, nz) for ir in range(nr) if v2[iz, ir] > 0]
    if not lower or not upper:
        raise TFMDataError('a head holds no salt')
    rings = [[flat(i, iz) for iz in core] for i in range(nc)]
    dc = [flat(nr - 1, iz) for iz in core[::-1]]
    for name, bins in [(f'ring_{i}', b) for i, b in enumerate(rings)] + [('downcomer', dc)]:
        dry = [b for b in bins if vol[b] <= 0]
        if dry:
            raise TFMDataError(f'{name}: plug bins without salt {dry}')
    v_ring = np.array([vol[b].sum() for b in rings])
    v_core = float(v_ring.sum())
    q = v_core / tau_core_s
    v_dc, v_lh, v_uh = float(vol[dc].sum()), float(vol[lower].sum()), float(vol[upper].sum())
    tau_dc, tau_lh, tau_uh = v_dc / q, v_lh / q, v_uh / q
    tau_l = tau_circuit_s - (tau_dc + tau_lh + tau_core_s + tau_uh)
    if not tau_l > 0:
        raise TFMDataError(f'the external loop time tau_L = {tau_l:.6g} s is not positive '
                           f'(circuit {tau_circuit_s} s; downcomer {tau_dc:.4g}, lower head '
                           f'{tau_lh:.4g}, core {tau_core_s}, upper head {tau_uh:.4g} s)')
    regions = [{'id': 'downcomer', 'kind': 'plug', 'bins': dc,
                'times_s': (vol[dc] / q).tolist()},
               {'id': 'lower_head', 'kind': heads, 'bins': lower, 'residence_s': tau_lh}]
    for i, b in enumerate(rings):
        regions.append({'id': f'ring_{i}', 'kind': 'plug', 'bins': b,
                        'times_s': (tau_core_s * vol[b] / v_ring[i]).tolist()})
    regions.append({'id': 'upper_head', 'kind': heads, 'bins': upper, 'residence_s': tau_uh})
    conn = [{'from': 'loop', 'to': 'downcomer', 'fraction': 1.0},
            {'from': 'downcomer', 'to': 'lower_head', 'fraction': 1.0}]
    conn += [{'from': 'lower_head', 'to': f'ring_{i}', 'fraction': float(v_ring[i] / v_core)}
             for i in range(nc)]
    conn += [{'from': f'ring_{i}', 'to': 'upper_head', 'fraction': 1.0} for i in range(nc)]
    conn.append({'from': 'upper_head', 'to': 'loop', 'fraction': 1.0})
    meta = {'network': 'N0' if heads == 'mixed' else 'N1', 'layout': lay,
            'flow_rate_cm3_s': q, 'tau_core_s': float(tau_core_s),
            'tau_circuit_s': float(tau_circuit_s), 'tau_downcomer_s': tau_dc,
            'tau_lower_head_s': tau_lh, 'tau_upper_head_s': tau_uh, 'tau_loop_s': tau_l,
            'return_fraction': float(return_fraction),
            'volume_core_cm3': v_core, 'volume_ring_cm3': v_ring.tolist(),
            'volume_downcomer_cm3': v_dc, 'volume_lower_head_cm3': v_lh,
            'volume_upper_head_cm3': v_uh, 'volume_circuit_cm3': q * tau_circuit_s,
            'source': _msre_source(tau_core_s, tau_circuit_s)}
    return FlowNetwork(nr * nz, regions, conn, {'time_s': tau_l, 'return_fraction': return_fraction},
                       volumes=vol, label=label or f"MSRE {meta['network']}", meta=meta)
