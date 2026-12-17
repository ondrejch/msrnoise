"""TFM-C P2a (msrnoise.tfm): born-type operator, element kernels and the
frequency-domain solver with the source mode.

Card TASK-20261002-02, phase P2a (V0a, V2, V3, the no-kernel fallback
sensitivity, the near-DC deflation path and the REV-20810df-01 warning).
Everything runs on synthetic data: random born-type arrays built here, and
synthetic exports, fixed-source kernels and gate records written by the P1
test helpers (``tests/test_tfm_c_p1.py``, imported by path) into pytest's
tmp_path. No OpenMC, no h5py, nothing committed as data.

Expected values are derived here, independently of the package:

* **Reference operator.** ``_RefSystem`` rebuilds the card formula
  ``K(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F_i[d, b](s)``
  with explicit loops: production by type (prompt = nu - sum_f delayed,
  clipped at 0), birth fractions, active states (group-major, bins
  ascending), ``G_i`` per production type, ``H_f = lambda_f/(lambda_f + s)``
  and its own kernel formulas (exponential ``1/(1 + sT)``; balanced-means H2
  for ``c2 >= 1``; ``(1 + s T c2)^(-1/c2)`` for ``0 < c2 < 1``; ``exp(-sT)``
  for ``|c2| <= 64 eps``), and the Perron pair from ``numpy.linalg.eig``.
* **V0a closed forms.** One bin, k = 1, ``F = 1/(1 + sT)``,
  ``D(s) = sT + sum_f beta_f s/(lambda_f + s)``: source mode births
  ``(1 + sT)/D`` and production ``1/D``. Under
  ``delayed_kernel='instantaneous'`` the births are
  ``1/(1 - (1 - beta) F - sum_f beta_f H_f)`` and the production detector,
  which measures production at the physical fission instant (P2b default,
  every type through F), gives ``F`` x births; the explicit
  ``delayed_production='kinetics'`` opt-in (the P2a definition, a TFM-B
  parity diagnostic) gives ``((1 - beta) F + beta)`` x births. The same
  forms hold on a **rank-one multi-bin** system (production ``w_i a_d w_j c_b``, one kernel
  for every element, k = sum(a) sum(c) != 1): ``K(s) = u(s) v^T`` with
  ``v^T u = F (1 - beta + sum_f beta_f H_f)``, so its source-mode response
  is the one-bin one. It gives exact references near DC on multi-state
  systems (deflated, plain and adjoint paths).
* **Kernel moments.** ``Im(1 - F(i w)) = w M1/M0 - O(w^3)`` and
  ``Re(1 - F(i w)) = w^2 M2/(2 M0) - O(w^4)`` at ``w t_max = 1e-8`` check the
  declared mean ``-F'(0)`` and second moment against the function itself and
  that ``1 - F`` is evaluated without cancellation (a plain ``1 - F`` loses
  the real part entirely there).
* **Binned transform.** ``exp(-i w t_mid) sin(x)/x`` with ``x = w dt/2``
  (``numpy.sinc``), summed per element; the tool's difference form
  ``tools/tfm_b.py binned_transfer_function``.
* **Tools parity.** ``tools/tfm_b_p3.py`` and ``tools/tfm_b.py`` imported by
  path (as ``tests/test_tfm_b_p3.py``) on the npz arrays of the same
  synthetic export, with one status-3 column (mesh A, family grouping) and a
  clipped negative prompt element injected on A and R1.

Test groups: V0a (one-bin closed forms incl. the 'kinetics' opt-in,
operator-level conjugate symmetry and rho(K(0)) = 1, omega <= 0 refused);
near-DC deflation (automatic, forced deflated and forced plain paths
against the rank-one closed form;
normalization 'none'); V2 (operator = card formula, Perron pair, residue by
complex step, both parameter conventions, Wielandt bound, forward = adjoint,
backward error incl. tiny delayed components, mpact layout vs a dense
inverse, scale invariance, k = sum M without status-3 columns, static
products, sparse LU / ARPACK path); kernels (two-moment fit and branches,
tau and kappa, F(0) = 1 / conjugate symmetry / |F| <= 1, declared moments vs
the function, gamma as c2 -> 0, binned_moment tilt and clipping, exact
field); V3 (tools parity on the synthetic export and on random arrays, P3
parameters, kinetics_matrix, binned transform); source mode and detectors;
moment sets (pooled shapes, R1 derived delayed moments); the no-kernel
fallback sensitivity on a synthetic binding; REV-20810df-01; the paths
the P2a review found unpinned (REV-25010ba-01: the tau factor on both sides
of 64 eps; REV-25010ba-02: total-moment fallback, the shape source's kappa
for derived moments, the tilt term on the overflow-free branch, the
Rayleigh-quotient Perron root, residue() under normalization 'none').

Tolerances are the card's (P2a criteria). Tighter ones make a design
choice observable: the automatic path at omega <= 1 rad/s on the
closed-form systems (<= 1e-13; measured <= 2e-15, a plain LU gives
6e-13 .. 4e-12 there). Looser ones are stated where the reference, not the
package, limits the accuracy (a dense inverse under critical normalization,
1e-11 from 1 rad/s up).

``test_v3_binned_transform_relative_accuracy_for_late_bin_mass`` checks V3
per-element <= 1e-14 where an element's mass sits in bins with
omega dt > 1e3, on a grid where that bound is not limited by the double
summation itself (see the comment there). It failed while
``kernels.sinhc`` formed sinh(x)/x as 1 + (sinh(x)/x - 1).
"""
from __future__ import annotations

import importlib.util
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import kernels as kn
from msrnoise.tfm import operator as tfm_op

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)
TAU = 64.0 * EPS


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p3 = _load('_tfm_b_p3_for_p2a', ROOT / 'tools' / 'tfm_b_p3.py')
B = p3.B                                   # the tfm_b instance the P3 tool uses
# P1 synthetic-export helpers (the module object only: no test names imported)
P1 = _load('_tfm_c_p1_helpers_for_p2a', ROOT / 'tests' / 'test_tfm_c_p1.py')

NF = 6
GROUPINGS = {'family': [[t] for t in range(NF + 1)], 'pooled': [[0], list(range(1, NF + 1))],
             'blind': [list(range(NF + 1))]}
BETA_F6 = 0.0065 * np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])
LAM6 = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])
FAMILIES = {1: (np.array([0.0065]), np.array([0.08])), 6: (BETA_F6, LAM6)}
T_GEN = 4.545e-4                     # msr_1g_baseline 1/(v Sigma_a) [s]
OMEGA_V0 = np.logspace(-3.0, 4.0, 71)


def _dense(a):
    return a if isinstance(a, np.ndarray) else a.toarray()


def _rel_absmax(got, ref, axis=None):
    """max |got - ref| / max |ref| (abs-max denominator; per omega with axis)."""
    got, ref = np.asarray(got), np.asarray(ref)
    if axis is None:
        return float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    den = np.abs(ref).max(axis=axis, keepdims=True)
    return float(np.max(np.abs(got - ref) / den))


# ================================================================ references

def ref_kernel(m0, m1, m2, s, form='two_moment'):
    """Independent element kernel F(s) (exponential / H2 / gamma / delay)."""
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    t = m1 / m0
    s = complex(s)
    if form == 'exponential':
        return 1.0 / (1.0 + s * t)
    c2 = m0 * m2 / (m1 * m1) - 1.0
    out = np.empty(t.shape, dtype=complex)
    h2 = c2 >= 1.0
    dl = np.abs(c2) <= TAU
    ga = ~h2 & ~dl & (c2 > 0)
    assert not np.any(c2 < -TAU)
    r = np.sqrt((c2[h2] - 1.0) / (c2[h2] + 1.0))
    p1 = 0.5 * (1.0 + r)
    p2 = 1.0 - p1
    t1, t2 = t[h2] / (2 * p1), t[h2] / (2 * p2)
    out[h2] = p1 / (1 + s * t1) + p2 / (1 + s * t2)
    out[ga] = (1.0 + s * t[ga] * c2[ga]) ** (-1.0 / c2[ga])
    out[dl] = np.exp(-s * t[dl])
    return out


class _RefSystem:
    """The card's operator, rebuilt independently from born-type arrays."""

    def __init__(self, nu, de, lam, mom=None, grouping='pooled'):
        self.nu, self.de, self.lam = np.asarray(nu, float), np.asarray(de, float), np.asarray(lam)
        self.mom = mom
        t, n = self.nu.shape[0], self.nu.shape[1]
        c = self.de.shape[3]
        self.n, self.c = n, c
        prod = np.zeros((c + 1, t, n, n))
        for j in range(t):
            for d in range(n):
                for b in range(n):
                    prod[0, j, d, b] = max(self.nu[j, d, b] - self.de[j, d, b].sum(), 0.0)
                    for f in range(c):
                        prod[f + 1, j, d, b] = self.de[j, d, b, f]
        self.prod = prod
        row = prod.sum(axis=(1, 3))                                   # (i, d)
        self.sum_M = float(row.sum())
        self.s = row / row.sum()
        groups = GROUPINGS[grouping] if c == NF else tfm.groupings(c)[grouping]
        self.groups = groups
        self.gof = {i: g for g, mem in enumerate(groups) for i in mem}
        sg = np.array([[self.s[mem, d].sum() for d in range(n)] for mem in groups])
        self.sg = sg
        self.states = [(g, d) for g in range(len(groups)) for d in range(n) if sg[g, d] > 0]
        pos = {st: k for k, st in enumerate(self.states)}
        nst = len(self.states)
        self.nst = nst
        self.G = np.zeros((c + 1, nst, nst))
        for i in range(c + 1):
            for (h, b), col in pos.items():
                for d in range(n):
                    key = (self.gof[i], d)
                    if key in pos:
                        self.G[i, pos[key], col] = prod[i][groups[h]][:, d, b].sum() / sg[h, b]
        k0 = self.G.sum(axis=0)
        w, vr = np.linalg.eig(k0)
        i = int(np.argmax(w.real))
        self.k = float(w[i].real)
        x = np.abs(vr[:, i].real)
        self.x0 = x / x.sum()
        wl, vl = np.linalg.eig(k0.T)
        y = np.abs(vl[:, int(np.argmax(wl.real))].real)
        self.psi = y / (y @ self.x0)
        self.sv = np.array([sg[g, d] for g, d in self.states])
        self.state_bin = np.array([d for _, d in self.states])
        self.state_group = np.array([g for g, _ in self.states])

    def element_field(self, fn):
        """(nst, nst) field of a per-mesh-element (n, n) array (dest, born):
        the element of state pair ((g, d), (h, b)) is (d, b) for every group
        pair (the born-type independence assumption)."""
        rows = self.state_bin
        return np.asarray(fn)[rows[:, None], rows[None, :]]

    def type_moments(self, i):
        m = self.mom.prompt if i == 0 else (self.mom.delayed[..., i - 1]
                                            if self.mom.delayed.ndim == 4 else self.mom.delayed)
        return m

    def F(self, i, s, form):
        if form == 'instantaneous':
            return np.ones((self.nst, self.nst), dtype=complex)
        m = self.type_moments(i)
        f = ref_kernel(m[0], m[1], m[2], s, form)
        return self.element_field(f)

    def T(self, i):
        m = self.type_moments(i)
        return self.element_field(m[1] / m[0])

    def H(self, s):
        return np.concatenate([[1.0 + 0j], self.lam / (self.lam + complex(s))])

    def K(self, s, form='two_moment', delayed_kernel='element', k_norm=None):
        k_norm = self.k if k_norm is None else k_norm
        hs = self.H(s)
        out = np.zeros((self.nst, self.nst), dtype=complex)
        for i in range(self.c + 1):
            fi = self.F(i, s, form if (i == 0 or delayed_kernel == 'element') else
                        'instantaneous')
            out += hs[i] * self.G[i] * fi
        return out / k_norm

    def beta_op(self):
        return np.array([self.psi @ self.G[f] @ self.x0 / self.k for f in range(1, self.c + 1)])

    def lambda_c(self, delayed_kernel='element'):
        acc = self.G[0] * self.T(0)
        for i in range(1, self.c + 1):
            if delayed_kernel == 'element':
                acc = acc + self.G[i] * self.T(i)
        return float(self.psi @ acc @ self.x0 / self.k)

    def bins(self, v):
        out = np.zeros(self.n, dtype=np.result_type(np.asarray(v).dtype, float))
        np.add.at(out, self.state_bin, v)
        return out


def _moments(rng, m0, c2_choices=(0.0, 0.3, 0.8, 1.0, 2.5, 7.0)):
    """Physical moments (3, ...) with mean times 1e-5 .. 1e-3 s and c2 drawn
    from c2_choices (0: pure delay; (0, 1): gamma; >= 1: H2)."""
    m0 = np.asarray(m0, dtype=float)
    tt = 10.0 ** rng.uniform(-5.0, -3.0, m0.shape)
    c2 = rng.choice(np.asarray(c2_choices, dtype=float), m0.shape)
    return np.stack([m0, m0 * tt, m0 * tt * tt * (1.0 + c2)])


def random_system(seed, n=5, k_target=1.37, status3=True, negative=True, consistent=False):
    """Random stationary born-type arrays (T = 7 born types, C = 6 families).

    status3: no production into bin 0 (no births there) while births in bin 0
    would produce: status-3 columns. negative: one raw prompt element
    nu - sum_f delayed < 0 (clipped). consistent: moment M0 equals the
    production of each type summed over born types (the P3 rows then follow
    from the element moments)."""
    rng = np.random.default_rng(seed)
    t = NF + 1
    beta_f = 0.0065 * rng.dirichlet(np.ones(NF))
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = w[:, None, None] * rng.uniform(0.2, 1.0, (t, n, n)) * (rng.uniform(size=(t, n, n)) > 0.3)
    nu[0] += 0.05 * w[0]
    de = nu[..., None] * beta_f * rng.uniform(0.5, 1.5, (t, n, n, NF))
    if status3:
        nu[:, 0, :] = 0.0
        de[:, 0, :, :] = 0.0
    if negative:
        nu[2, 3, n - 1] = 0.5 * w[2]
        de[2, 3, n - 1, :] = 0.4 * nu[2, 3, n - 1]
    f = k_target / nu.sum()
    nu, de = nu * f, de * f
    lam = np.sort(rng.uniform(0.01, 3.0, NF))
    if consistent:
        pr = np.clip(nu - de.sum(axis=3), 0.0, None).sum(axis=0)
        dl = de.sum(axis=0)
        pm = _moments(rng, np.where(pr > 0, pr, 1e-30))
        dm = np.stack([_moments(rng, np.where(dl[..., k] > 0, dl[..., k], 1e-30))
                       for k in range(NF)], axis=-1)
    else:
        pm = _moments(rng, rng.uniform(0.5, 1.5, (n, n)))
        dm = _moments(rng, rng.uniform(0.5, 1.5, (n, n, NF)))
    mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
    return nu, de, lam, mom


def one_bin(beta_f, T=T_GEN, c2=1.0):
    """One bin, k = 1: production per birth w_i w_j, w = (1 - beta, beta_f);
    kernel moments with mean T and c2 (c2 = 1: F = 1/(1 + sT) in every
    two-moment form)."""
    return rank_one(beta_f, np.array([1.0]), np.array([1.0]), T, c2)


def rank_one(beta_f, a, c, T=T_GEN, c2=1.0):
    """Separable production w_i a_d w_j c_b on n bins (k = sum a sum c) with
    one kernel (mean T, c2) on every element."""
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    ac = np.outer(a, c)
    nu = w[:, None, None] * ac[None]               # sum_i w_i = 1
    de = nu[..., None] * beta_f
    pm0 = (1.0 - beta_f.sum()) * ac
    pm = np.stack([pm0, pm0 * T, pm0 * T * T * (1 + c2)])
    dm0 = ac[..., None] * beta_f
    dm = np.stack([dm0, dm0 * T, dm0 * T * T * (1 + c2)])
    return nu, de, tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))


def closed_v0(beta_f, lam, T, s, delayed_kernel='element', delayed_production='fission'):
    """Source-mode births and production of the one-bin (rank-one) system.

    The production detector measures production at the physical fission
    instant (P2b default ``delayed_production='fission'``): every neutron
    born reaches its fission through the flight kernel F, so production =
    F x births under either delayed_kernel. The ``'kinetics'`` opt-in
    (TFM-B parity diagnostic) counts the delayed production at the birth
    instant under delayed_kernel='instantaneous': ((1 - beta) F + beta) x
    births. Under 'element' both are F x births = 1/D."""
    s = np.asarray(s)
    F = 1.0 / (1.0 + s * T)
    beta = beta_f.sum()
    if delayed_kernel == 'element':
        D = s * T + np.sum(beta_f * s[:, None] / (lam + s[:, None]), axis=1)
        return (1 + s * T) / D, 1.0 / D
    # 1 - (1 - beta) F - sum_f beta_f H_f without cancellation near DC
    den = (1 - beta) * s * T / (1 + s * T) + np.sum(beta_f * s[:, None] / (lam + s[:, None]),
                                                    axis=1)
    births = 1.0 / den
    if delayed_production == 'kinetics':
        return births, ((1 - beta) * F + beta) * births
    return births, F * births


# ======================================================================= V0a

@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v0a_one_bin_source_mode_closed_forms(C, grouping):
    """V0a: one bin, k = 1, F = 1/(1 + sT), Lambda = T: source-mode births
    (1 + s Lambda)/D and production 1/D to <= 1e-12 over 1e-3 .. 1e4 rad/s,
    for every two-moment form that reduces to F at c2 = 1, forward and
    adjoint. The delayed_kernel='instantaneous' switch changes the kinetics
    only: births 1/(1 - (1 - beta) F - sum_f beta_f H_f), and the default
    production detector (P2b: production at the physical fission instant,
    every type through F) gives F x births. Until P2b the production
    detector counted the delayed production at the birth instant there;
    that form is now the explicit 'kinetics' opt-in
    (test_v0a_kinetics_production_opt_in_closed_forms)."""
    bf, lam = FAMILIES[C]
    nu, de, mom = one_bin(bf)
    s = 1j * OMEGA_V0
    for policy in ('exponential', 'two_moment', 'gamma'):
        for dk in ('element', 'instantaneous'):
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                             kernel_policy=policy, delayed_kernel=dk)
            assert abs(op.k - 1.0) <= 1e-14
            eb, ep = closed_v0(bf, lam, T_GEN, s, dk)
            for adjoint in (False, True):
                r = tfm.solve(op, OMEGA_V0, adjoint=adjoint)
                assert r.K.shape == (OMEGA_V0.size, 2, 1)
                assert r.detectors == ['births', 'production'] and r.modes == ['source']
                assert r.extra['detector_info'][1]['delayed_production'] == 'fission'
                assert np.max(np.abs(r.K[:, 0, 0] / eb - 1)) <= 1e-12, (policy, dk, adjoint)
                assert np.max(np.abs(r.K[:, 1, 0] / ep - 1)) <= 1e-12, (policy, dk, adjoint)
                assert r.backward_error.max() <= 1e-12
            if dk == 'instantaneous':
                # the birth-instant form differs by beta (1 - F)/((1 - beta) F + beta)
                # relative, 2.95e-2 at 1e4 rad/s (the P2a behaviour, now opt-in only)
                _, ek = closed_v0(bf, lam, T_GEN, s, dk, 'kinetics')
                assert np.max(np.abs(r.K[:, 1, 0] / ek - 1)) > 1e-2


@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v0a_kinetics_production_opt_in_closed_forms(C, grouping):
    """The explicit opt-in Detector('production', delayed_production=
    'kinetics') (TFM-B parity diagnostic, the P2a definition): under
    delayed_kernel='instantaneous' the delayed production is counted at the
    birth instant, ((1 - beta) F + beta) x births (<= 1e-12); under 'element'
    it equals the default detector (1/D). Named production_kinetics and
    recorded as such."""
    bf, lam = FAMILIES[C]
    nu, de, mom = one_bin(bf)
    s = 1j * OMEGA_V0
    for policy in ('exponential', 'two_moment', 'gamma'):
        for dk in ('element', 'instantaneous'):
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                             kernel_policy=policy, delayed_kernel=dk)
            eb, ek = closed_v0(bf, lam, T_GEN, s, dk, 'kinetics')
            dets = [tfm.Detector('births'),
                    tfm.Detector('production', delayed_production='kinetics'),
                    tfm.Detector('production')]
            for adjoint in (False, True):
                r = tfm.solve(op, OMEGA_V0, detectors=dets, adjoint=adjoint)
                assert r.detectors == ['births', 'production_kinetics', 'production']
                info = r.extra['detector_info']
                assert [d['delayed_production'] for d in info] == [None, 'kinetics', 'fission']
                assert 'TFM-B parity' in info[1]['unit'] and 'fission instant' in info[2]['unit']
                assert np.max(np.abs(r.K[:, 0, 0] / eb - 1)) <= 1e-12, (policy, dk, adjoint)
                assert np.max(np.abs(r.K[:, 1, 0] / ek - 1)) <= 1e-12, (policy, dk, adjoint)
                if dk == 'element':
                    assert np.max(np.abs(r.K[:, 1, 0] / r.K[:, 2, 0] - 1)) <= 1e-14


@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v0a_operator_level_conjugate_symmetry_and_unit_perron_root(C, grouping):
    """V0a operator level: the internal assembly at s = -i omega is the
    conjugate of s = i omega (<= 1e-13) and rho(K_hat(0)) = 1 (<= 1e-13);
    the public solver still rejects omega <= 0."""
    bf, lam = FAMILIES[C]
    nu, de, mom = one_bin(bf)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
    for w in (1e-3, 0.1, 1.0, 37.0, 1e2, 1e4):
        kp, km = _dense(op.K(1j * w)), _dense(op.K(-1j * w))
        assert np.max(np.abs(km - np.conj(kp))) <= 1e-13 * np.max(np.abs(kp))
        ap, am = _dense(op.I_minus_K(1j * w)), _dense(op.I_minus_K(-1j * w))
        assert np.max(np.abs(am - np.conj(ap))) <= 1e-13 * np.max(np.abs(ap))
        assert np.max(np.abs(ap - (np.eye(op.n_states) - kp))) <= 1e-14
        if grouping == 'blind':
            # one state: 1 - K(s) = D(s)/(1 + sT), cancellation-free near DC
            s = 1j * w
            d = s * T_GEN + np.sum(bf * s / (lam + s))
            assert abs(ap[0, 0] / (d / (1 + s * T_GEN)) - 1) <= 1e-13
    rho = np.max(np.abs(np.linalg.eigvals(_dense(op.K(0.0)))))
    assert abs(rho - 1.0) <= 1e-13
    with pytest.raises(ValueError):
        tfm.solve(op, [0.0])
    with pytest.raises(ValueError):
        tfm.solve(op, [-1.0, 1.0])


@pytest.mark.parametrize('bad', [[0.0], [-1e-3], [1.0, 0.0], [np.nan], [np.inf], [],
                                 [[1.0, 2.0]]])
def test_public_api_rejects_nonpositive_or_nonfinite_omega(bad):
    nu, de, mom = one_bin(BETA_F6)
    op = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom)
    with pytest.raises(ValueError):
        tfm.check_omega(bad)
    with pytest.raises(ValueError):
        tfm.solve(op, bad)
    assert np.array_equal(tfm.check_omega(2.5), [2.5])


# ============================================= near-DC deflation (closed form)

RANK1_A = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
RANK1_C = 0.8 * np.array([0.3, 1.0, 2.0, 0.7, 1.2])


@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_near_dc_deflation_paths_on_rank_one_closed_form(C, grouping):
    """Multi-bin rank-one system (k = sum a sum c = 33.28): the source-mode
    response is the V0a closed form. Automatic path: <= 1e-12 everywhere and
    <= 1e-13 at omega <= 1 rad/s, deflated near DC (critical normalization).
    Forced deflation (deflate=True): <= 1e-12 at every omega. Forced plain LU
    (deflate=False): <= 1e-12 from 1 rad/s up (near DC its error is the
    criticality defect over |sigma|, not asserted). Forward and adjoint."""
    bf, lam = FAMILIES[C]
    nu, de, mom = rank_one(bf, RANK1_A, RANK1_C)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
    assert abs(op.k / (RANK1_A.sum() * RANK1_C.sum()) - 1) <= 1e-13
    eb, ep = closed_v0(bf, lam, T_GEN, 1j * OMEGA_V0)
    low = OMEGA_V0 <= 1.0
    for adjoint in (False, True):
        errs = {}
        for key, deflate in (('auto', None), ('deflated', True), ('plain', False)):
            r = tfm.solve(op, OMEGA_V0, adjoint=adjoint, deflate=deflate)
            errs[key] = np.maximum(np.abs(r.K[:, 0, 0] / eb - 1), np.abs(r.K[:, 1, 0] / ep - 1))
            nd = r.method['n_deflated']
            if key == 'deflated':
                assert nd == OMEGA_V0.size and r.extra['deflated'].all()
            elif key == 'plain':
                assert nd == 0 and not r.extra['deflated'].any()
            else:
                assert r.extra['deflated'][OMEGA_V0 <= 1e-2].all()     # near DC
                assert r.backward_error.max() <= 1e-12
        assert errs['auto'].max() <= 1e-12 and errs['auto'][low].max() <= 1e-13, adjoint
        assert errs['deflated'].max() <= 1e-12, adjoint
        assert errs['plain'][~low].max() <= 1e-12, adjoint


def test_normalization_none_never_deflates_and_matches_its_closed_form():
    """normalization='none' divides by 1 and never deflates: on the rank-one
    system the births response is 1/(1 - k F(1 - beta + sum beta_f H_f))."""
    bf, lam = BETA_F6, LAM6
    a, c = RANK1_A, RANK1_C / 40.0                       # k = 0.832, subcritical
    nu, de, mom = rank_one(bf, a, c)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='pooled',
                                     normalization='none')
    k = a.sum() * c.sum()
    assert op.k_norm == 1.0 and abs(op.k / k - 1) <= 1e-13
    assert abs(np.max(np.abs(np.linalg.eigvals(_dense(op.K0())))) / k - 1) <= 1e-13
    r = tfm.solve(op, OMEGA_V0)
    assert r.method['n_deflated'] == 0 and r.method['criticality_defect'] is None
    s = 1j * OMEGA_V0
    mu = k / (1 + s * T_GEN) * (1 - bf.sum() + np.sum(bf * lam / (lam + s[:, None]), axis=1))
    assert np.max(np.abs(r.K[:, 0, 0] * (1 - mu) - 1)) <= 1e-13


# ================================================================ V2 systems

V2_CASES = [(seed, kt, grouping) for seed in (0, 1, 2) for kt in (0.7, 1.37)
            for grouping in ('blind', 'pooled', 'family')]


def _v2_operator(seed, kt, grouping, **kw):
    nu, de, lam, mom = random_system(seed, n=5 + seed % 2, k_target=kt)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, **kw)
    return op, _RefSystem(nu, de, lam, mom, grouping), (nu, de, lam, mom)


@pytest.mark.parametrize('seed,kt,grouping', V2_CASES)
def test_v2_operator_equals_the_card_formula_and_perron_pair(seed, kt, grouping):
    """K(s) = (1/k) sum_i H_i G_i o F_i on the active states (k != 1, one
    status-3 bin, one clipped prompt element) equals the independent
    reconstruction at complex and real s (two_moment with H2, gamma and
    pure-delay elements; exponential; delayed_kernel switch); x0 >= 0 sums
    to 1, psi^T x0 = 1, k is the Perron root of K0 (sum M recorded beside
    it, not equal with status-3 columns)."""
    op, ref, _ = _v2_operator(seed, kt, grouping)
    assert op.n_states == ref.nst
    assert np.array_equal(op.state_bin, ref.state_bin)
    assert np.array_equal(op.state_group, ref.state_group)
    assert abs(op.k / ref.k - 1) <= 1e-12 and abs(op.k - 1) > 0.05
    assert abs(op.sum_M / ref.sum_M - 1) <= 1e-14
    assert op.k_over_sum_M_minus_1 == pytest.approx(op.k / op.sum_M - 1, abs=1e-15)
    assert abs(op.k_over_sum_M_minus_1) > 1e-6                     # status-3 columns
    assert (op.status == 3).any() and op.most_negative_prompt < 0
    assert np.max(np.abs(op.x0 - ref.x0)) <= 1e-12 and abs(op.x0.sum() - 1) <= 1e-14
    assert np.max(np.abs(op.psi - ref.psi)) <= 1e-12 * np.max(ref.psi)
    assert abs(op.psi @ op.x0 - 1) <= 1e-14 and op.x0.min() >= 0 and op.psi.min() >= 0
    assert _rel_absmax(_dense(op.K0()) * op.k, ref.G.sum(axis=0)) <= 4 * EPS
    for s in (1e-3j, 0.37 + 2j, 10j, 3.3e2j, 7e3j, 1e5j, 0.5, 40.0):
        assert _rel_absmax(_dense(op.K(s)), ref.K(s)) <= 1e-12, s
    nu, de, lam, mom = random_system(seed, n=5 + seed % 2, k_target=kt)
    ope = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                      kernel_policy='exponential', delayed_kernel='instantaneous')
    for s in (2e-2j, 5j, 1e3j, 3.0):
        assert _rel_absmax(_dense(ope.K(s)), ref.K(s, 'exponential', 'instantaneous')) <= 1e-12
    assert op.x0.flags.writeable is False and op.psi.flags.writeable is False


@pytest.mark.parametrize('seed,kt,grouping', V2_CASES)
def test_v2_low_frequency_residue_and_operator_parameters(seed, kt, grouping):
    """psi^T K1 x0 = Lambda_c^op + sum_f beta_f^op/lambda_f (<= 1e-10), with
    K1 = -dK/ds(0) by a complex step on the assembled K(i h), psi^T x0 = 1
    and delayed_kernel='element'; beta_f^op = psi^T G_f x0/k and Lambda_c^op =
    psi^T (sum_i G_i o T_i) x0/k equal the independent values (T_i = M1/M0,
    which the two-moment fit reproduces) to <= 1e-12; K1() and residue() agree."""
    op, ref, _ = _v2_operator(seed, kt, grouping)
    h = 1e-20
    k1 = -np.imag(_dense(op.K(1j * h))) / h
    lhs = float(op.psi @ k1 @ op.x0)
    p = op.parameters()['operator']
    rhs = p['Lambda_c_s'] + float(np.sum(np.asarray(p['beta_by_family']) / op.lam))
    assert abs(lhs / rhs - 1) <= 1e-10
    assert abs(p['delay_part_s'] / float(np.sum(ref.beta_op() / ref.lam)) - 1) <= 1e-12
    assert np.max(np.abs(np.asarray(p['beta_by_family']) / ref.beta_op() - 1)) <= 1e-12
    assert abs(p['beta'] / ref.beta_op().sum() - 1) <= 1e-12
    assert abs(p['Lambda_c_s'] / ref.lambda_c() - 1) <= 1e-12
    assert _rel_absmax(_dense(op.K1()), k1) <= 1e-12
    res = op.residue()
    assert abs(res['psi_K1_x0_s'] / rhs - 1) <= 1e-12
    assert abs((res['flight_part_s'] + res['delay_part_s']) / rhs - 1) <= 1e-12
    # the instantaneous delayed kernel removes the delayed flight time only
    opi, _, _ = _v2_operator(seed, kt, grouping, delayed_kernel='instantaneous')
    pi = opi.parameters()['operator']
    assert abs(pi['Lambda_c_s'] / ref.lambda_c('instantaneous') - 1) <= 1e-12
    assert np.max(np.abs(np.asarray(pi['beta_by_family']) / ref.beta_op() - 1)) <= 1e-12


@pytest.mark.parametrize('seed,kt,grouping', V2_CASES)
def test_v2_wielandt_bound(seed, kt, grouping):
    """rho(K_hat(i omega)) < 1 at sampled omega > 0, = 1 at omega = 0."""
    op, _, _ = _v2_operator(seed, kt, grouping)
    for w in np.logspace(-2, 4, 13):
        rho = np.max(np.abs(np.linalg.eigvals(_dense(op.K(1j * w)))))
        assert rho < 1.0, (w, rho)
    assert abs(np.max(np.abs(np.linalg.eigvals(_dense(op.K(0.0))))) - 1) <= 1e-13


@pytest.mark.parametrize('seed,kt,grouping', V2_CASES)
def test_v2_forward_equals_adjoint_with_small_backward_error(seed, kt, grouping):
    """Forward and adjoint solves agree to <= 1e-12 (per-omega abs-max) for
    regional and uniform sources on per-bin and total births/production
    detectors; componentwise backward error <= 1e-12. Automatic: adjoint when
    detectors are fewer than modes."""
    op, _, _ = _v2_operator(seed, kt, grouping)
    w = np.logspace(-3, 4, 15)
    modes = tfm.per_bin_sources(op) + [tfm.SourceMode()]
    dets = (tfm.per_bin_detectors(op, 'births') + tfm.per_bin_detectors(op, 'production')
            + [tfm.Detector('births'), tfm.Detector('production')])
    rf = tfm.solve(op, w, modes, dets, adjoint=False)
    ra = tfm.solve(op, w, modes, dets, adjoint=True)
    assert rf.method['solve'] == 'forward' and ra.method['solve'] == 'adjoint'
    assert _rel_absmax(ra.K, rf.K, axis=(1, 2)) <= 1e-12
    assert rf.backward_error.max() <= 1e-12 and ra.backward_error.max() <= 1e-12
    auto = tfm.solve(op, w[:3], modes, [tfm.Detector('births')])
    assert auto.method['solve'] == 'adjoint'
    assert tfm.solve(op, w[:3], [tfm.SourceMode()], dets).method['solve'] == 'forward'


@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v2_mpact_layout_matches_a_dense_inverse(grouping):
    """to_mpact_layout returns [omega, j, r] (j = mode, r = detector) equal to
    R (I - K)^-1 Q from a dense inverse on an asymmetric operator: <= 1e-12
    with normalization 'none' at every omega, <= 1e-11 under critical
    normalization from 1 rad/s up (a dense inverse is no reference near DC).
    Per-bin sources against per-bin births detectors (a square block: a
    missing transpose shows in the values)."""
    nu, de, lam, mom = random_system(4, n=5)
    w = np.logspace(-3, 4, 15)
    for norm, ws, tol in (('none', w, 1e-12), ('critical', w[w >= 1.0], 1e-11)):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         normalization=norm)
        k0 = _dense(op.K0())
        assert np.max(np.abs(k0 - k0.T)) > 1e-3 * np.max(np.abs(k0))       # asymmetric
        mo = tfm.per_bin_sources(op)
        dd = tfm.per_bin_detectors(op, 'births')
        assert len(mo) == len(dd)
        resp = tfm.solve(op, ws, mo, dd)
        mp = tfm.to_mpact_layout(resp)
        assert mp['axes'] == ('omega', 'j', 'r') and mp['axis_meaning'] == {'j': 'mode',
                                                                             'r': 'detector'}
        assert mp['j'] == resp.modes and mp['r'] == resp.detectors
        assert np.array_equal(mp['omega'], ws) and mp['kernel'].shape == (ws.size, len(mo), len(dd))
        assert np.array_equal(resp.to_mpact_layout()['kernel'], mp['kernel'])
        for wi, wv in enumerate(ws):
            s = 1j * wv
            inv = np.linalg.inv(np.eye(op.n_states) - _dense(op.K(s)))
            q = np.column_stack([m.vector(op, s) for m in mo])
            r = np.vstack([d.row(op, s) for d in dd])
            ref = r @ inv @ q                              # [detector, mode]
            assert _rel_absmax(resp.K[wi], ref) <= tol, (norm, wv)
            assert _rel_absmax(mp['kernel'][wi], ref.T) <= tol, (norm, wv)
            assert _rel_absmax(mp['kernel'][wi], ref) > 1e-3       # really transposed


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v2_scale_invariance_under_critical_normalization(seed, grouping):
    """Every M (production arrays and kernel moments) times c = 1.37 leaves
    the source-mode K(omega) on births and production unchanged to <= 1e-13
    (per-omega abs-max) under 'critical'; under 'none' K changes."""
    nu, de, lam, mom = random_system(seed, n=5 + seed % 2, k_target=(0.7, 1.37, 2.1)[seed])
    c = 1.37
    for dk in ('element', 'instantaneous'):
        r1 = tfm.solve(tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                                   delayed_kernel=dk), tfm.REPORTING_OMEGA)
        op2 = tfm.TFMOperator.from_arrays(nu * c, de * c, lam, mom.scaled(c), grouping=grouping,
                                          delayed_kernel=dk)
        r2 = tfm.solve(op2, tfm.REPORTING_OMEGA)
        assert _rel_absmax(r2.K, r1.K, axis=(1, 2)) <= 1e-13, dk
    w = np.array([1.0, 1e2])
    a = tfm.solve(tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                              normalization='none'), w)
    b = tfm.solve(tfm.TFMOperator.from_arrays(nu * c, de * c, lam, mom.scaled(c),
                                              grouping=grouping, normalization='none'), w)
    assert _rel_absmax(b.K, a.K, axis=(1, 2)) > 1e-3


def test_k_equals_sum_m_and_x0_the_birth_fraction_without_status3_columns():
    """Without status-3 columns K0 s = sum(M) s: k = sum M and x0 = the
    stationarity birth fraction (<= 1e-12; synthetic only). With them, the
    dropped production share is recorded and k differs from sum M."""
    for grouping in ('blind', 'pooled', 'family'):
        nu, de, lam, mom = random_system(7, n=6, status3=False)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        assert not (op.status == 3).any() and op.dropped_production_share == 0.0
        assert abs(op.k_over_sum_M_minus_1) <= 1e-12
        assert op.right_vs_birth_fraction_max_abs <= 1e-12
        ref = _RefSystem(nu, de, lam, mom, grouping)
        assert np.max(np.abs(op.x0 - ref.sv / ref.sv.sum())) <= 1e-12
        nu, de, lam, mom = random_system(7, n=6, status3=True)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        ref = _RefSystem(nu, de, lam, mom, grouping)
        dropped = sum(ref.prod[:, ref.groups[h]][:, :, :, b].sum()
                      for h in range(len(ref.groups)) for b in range(ref.n)
                      if ref.sg[h, b] == 0) / ref.sum_M
        assert dropped > 0 and abs(op.dropped_production_share / dropped - 1) <= 1e-12
        assert abs(op.k / op.sum_M - 1) > 1e-6
        assert op.record()['column_status_counts']['dropped'] == int((op.status == 3).sum()) > 0


def test_p3_and_operator_conventions_coincide_when_x0_is_the_birth_fraction():
    """With x0 proportional to the birth fraction (no status-3 column) and
    kernel means equal to the element means of the P3 rows (moment M0 = the
    production), Lambda_c^op = k Lambda_TFM and beta^op = beta^p3 (<= 1e-12),
    and the recorded differences say so; with status-3 columns they differ."""
    for grouping in ('blind', 'pooled', 'family'):
        nu, de, lam, mom = random_system(11, n=5, status3=False, consistent=True)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         kernel_policy='exponential')
        p = op.parameters()
        assert abs(p['operator']['Lambda_c_s'] / (op.k * p['p3']['Lambda_TFM_s']) - 1) <= 1e-12
        assert np.max(np.abs(np.asarray(p['operator']['beta_by_family'])
                             / np.asarray(p['p3']['beta_by_family']) - 1)) <= 1e-12
        d = p['difference']
        assert abs(d['Lambda_c_op_over_k_Lambda_TFM_minus_1']) <= 1e-12
        assert abs(d['beta_op_over_p3_minus_1']) <= 1e-12
        nu, de, lam, mom = random_system(11, n=5, status3=True, consistent=True)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         kernel_policy='exponential')
        d = op.parameters()['difference']
        p = op.parameters()
        assert d['beta_op_over_p3_minus_1'] == pytest.approx(
            p['operator']['beta'] / p['p3']['beta'] - 1, abs=1e-15)
        assert d['Lambda_c_op_over_k_Lambda_TFM_minus_1'] == pytest.approx(
            p['operator']['Lambda_c_s'] / (op.k * p['p3']['Lambda_TFM_s']) - 1, abs=1e-15)


def test_static_products_against_independent_values():
    """Static products at unit steady birth rate: births per bin (sum 1),
    production per type per bin Y_i0 = G_i x0/k (total sum 1 at
    criticality), fission source, delayed-born births and precursors
    C0_f = Y_f0/lambda_f."""
    nu, de, lam, mom = random_system(3, n=6)
    for grouping in ('pooled', 'family'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        ref = _RefSystem(nu, de, lam, mom, grouping)
        sp = op.static_products()
        assert sp['k'] == op.k and sp['sum_M'] == op.sum_M
        y = np.stack([ref.bins(ref.G[i] @ ref.x0 / ref.k) for i in range(NF + 1)])
        assert _rel_absmax(sp['births_per_bin'], ref.bins(ref.x0)) <= 1e-12
        assert abs(sp['births_per_bin'].sum() - 1) <= 1e-13
        assert _rel_absmax(sp['production_by_type_per_bin'], y) <= 1e-12
        assert _rel_absmax(sp['production_per_bin'], y.sum(axis=0)) <= 1e-12
        assert abs(sp['production_per_bin'].sum() - 1) <= 1e-12
        assert _rel_absmax(sp['fission_source'], y.sum(axis=0) / y.sum()) <= 1e-12
        assert _rel_absmax(sp['delayed_born_births_per_bin'], y[1:].sum(axis=0)) <= 1e-12
        assert _rel_absmax(sp['precursors_per_bin'], y[1:] / lam[:, None]) <= 1e-12
        assert sp['births_per_group_and_bin'].shape == (len(op.groups), op.n_bins)
        assert _rel_absmax(sp['births_per_group_and_bin'].sum(axis=0),
                           sp['births_per_bin']) <= 1e-14


def test_sparse_lu_and_arpack_paths_agree_with_dense(monkeypatch):
    """Above DENSE_MAX_STATES the operator is sparse (csr), the Perron pair
    comes from ARPACK and the solver uses splu (with the sparse column
    replacement and the conjugate-transpose solve): the same K(omega) as the
    dense path to <= 1e-12, automatic, deflated, forward and adjoint."""
    nu, de, lam, mom = random_system(1, n=6, k_target=1.37)
    w = np.logspace(-3, 4, 15)
    for grouping in ('pooled', 'family'):
        opd = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        with monkeypatch.context() as m:
            m.setattr(tfm_op, 'DENSE_MAX_STATES', 3)
            m.setattr(tfm_op, 'PERRON_DENSE_MAX', 3)
            ops = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        assert not ops.dense and ops.perron['method'] == 'arpack'
        assert not isinstance(ops.K(1j), np.ndarray)
        assert abs(ops.k / opd.k - 1) <= 1e-13 and np.max(np.abs(ops.x0 - opd.x0)) <= 1e-13
        modes = tfm.per_bin_sources(opd) + [tfm.SourceMode()]
        dets = tfm.per_bin_detectors(opd, 'births') + [tfm.Detector('production')]
        for adjoint in (False, True):
            for deflate in (None, True):
                rd = tfm.solve(opd, w, modes, dets, adjoint=adjoint, deflate=deflate)
                rs = tfm.solve(ops, w, modes, dets, adjoint=adjoint, deflate=deflate)
                assert rs.method['lu'] == 'sparse' and rd.method['lu'] == 'dense'
                assert _rel_absmax(rs.K, rd.K, axis=(1, 2)) <= 1e-12, (grouping, adjoint, deflate)
        rs = tfm.solve(ops, w, modes, dets)
        assert rs.backward_error.max() <= 1e-12


def test_refused_two_moment_elements_refuse_the_operator():
    """An element with c2 < -tau is refused by two_moment and the operator
    refuses to use it (never F = 1); exponential still builds."""
    nu, de, lam, mom = random_system(5, n=4)
    pm = mom.prompt.copy()
    pm[2, 2, 1] = pm[1, 2, 1] ** 2 / pm[0, 2, 1] * (1 - 1e-6)          # c2 = -1e-6
    bad = tfm.MomentSet(pm, mom.delayed, pm + mom.delayed.sum(axis=3))
    with pytest.raises(tfm.TFMDataError, match='refused'):
        tfm.TFMOperator.from_arrays(nu, de, lam, bad)
    tfm.TFMOperator.from_arrays(nu, de, lam, bad, kernel_policy='exponential')


def test_kernel_policy_parsing_and_requirements():
    assert tfm.parse_policy('binned_moment>two_moment') == ['binned_moment', 'two_moment']
    assert tfm.parse_policy(['exponential']) == ['exponential']
    for bad in ('binned_moment', 'two_moment>binned', 'nope', ''):
        with pytest.raises(ValueError):
            tfm.parse_policy(bad)
    nu, de, lam, mom = random_system(5, n=4)
    with pytest.raises(ValueError, match='fixed-source'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='binned>two_moment')
    with pytest.raises(ValueError):
        tfm.TFMOperator.from_arrays(nu, de, lam, None, kernel_policy='two_moment')
    for kw in ({'grouping': 'x'}, {'normalization': 'x'}, {'delayed_kernel': 'x'}):
        with pytest.raises(ValueError):
            tfm.TFMOperator.from_arrays(nu, de, lam, mom, **kw)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom)
    assert op.kernel_policy == 'two_moment' and op.delayed_kernel == 'element'
    assert op.normalization == 'critical' and op.shape_source == 'own'
    rec = op.record()
    assert rec['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
    assert rec['applicability'] == 'solid_fuel_workflow_verification'
    json.dumps(tfm.validate._jsonable(rec))
    sh = op.form_shares()
    assert sum(sh['share'].values()) == pytest.approx(1.0, abs=1e-14)


# ===================================================================== kernels

def _kernel_zoo(rng, n=400):
    m0 = rng.uniform(0.5, 2.0, n)
    tt = 10 ** rng.uniform(-6, -2, n)
    c2 = np.concatenate([rng.uniform(1.0, 60.0, n // 4), rng.uniform(1e-3, 1.0, n // 4),
                         10 ** rng.uniform(-12, -3, n // 4 - 10), np.zeros(10),
                         np.ones(n - 3 * (n // 4))])
    m1, m2 = m0 * tt, m0 * tt * tt * (1 + c2)
    edges = np.concatenate([[0.0], np.logspace(-8, -1, 71)])
    a = rng.uniform(0, 1, (60, 71)) * (rng.uniform(size=(60, 71)) > 0.4)
    a[:, 20] += 0.1
    a[:, -1] += 0.05
    w = a / a.sum(axis=1, keepdims=True)
    mid = 0.5 * (edges[:-1] + edges[1:])
    tgt = (w @ mid) * rng.uniform(0.95, 1.05, 60)
    tgt[:5] = (w @ mid)[:5] * 3.0                                    # infeasible: clipped
    return {'exponential': kn.exponential(m0, m1), 'gamma': kn.gamma(m0, m1, m2),
            'two_moment': kn.two_moment(m0, m1, m2),
            'binned': kn.binned(a, edges),
            'binned_moment': kn.binned_moment(a, edges, a.sum(1), a.sum(1) * tgt),
            'binned_shift': kn.binned_shift(a, edges, a.sum(1), a.sum(1) * tgt),
            'instantaneous': kn.Instantaneous(7),
            'exact': kn.ExactField(lambda s: 1.0 / (1.0 + s * np.full((3, 3), 2e-4))
                                   ).restrict(np.array([0, 1, 2]), np.array([2, 0, 1]))}, \
        (m0, m1, m2, c2), (a, edges, tgt)


def test_two_moment_fit_reproduces_m0_m2_and_branches():
    """two_moment: declared M0..M2 equal the input moments to <= 1e-12 on
    every branch (H2 for c2 >= 1, gamma for tau < c2 < 1, pure delay for
    |c2| <= tau); F(i w) equals the independent branch formula."""
    ks, (m0, m1, m2, c2), _ = _kernel_zoo(np.random.default_rng(5))
    k2 = ks['two_moment']
    dm = k2.declared_moments()
    for j, ref in enumerate((m0, m1, m2)):
        assert np.max(np.abs(dm[j] / ref - 1)) <= 1e-12, j
    br = k2.info()['branches']
    assert br['h2'] > 0 and br['gamma'] > 0 and br['delay'] >= 10 and br['refused'] == 0
    assert np.all(k2.branch[c2 >= 1.0 + 1e-9] == kn.H2)
    assert np.all(k2.branch[c2 == 0.0] == kn.DELAY) and k2.valid.all()
    for w in (1e-2, 3.0, 1e3, 1e6):
        assert np.max(np.abs(k2.F(1j * w) - ref_kernel(m0, m1, m2, 1j * w))) <= 1e-12
    # gamma everywhere: declared moments reproduce M0..M2 as well
    dg = ks['gamma'].declared_moments()
    for j, ref in enumerate((m0, m1, m2)):
        assert np.max(np.abs(dg[j] / ref - 1)) <= 1e-12, j
    assert ks['gamma'].info()['branches']['h2'] == 0


def test_pure_delay_and_refusal_branches_with_tau():
    """c2 = 0 and |c2| <= tau = 64 eps: pure delay exp(-sT) (never F = 1);
    c2 = -2 tau: refused (valid False); tau = 64 eps kappa for derived
    moments moves the boundary."""
    T = 1e-4
    for c2 in (0.0, -0.5 * TAU, 0.5 * TAU, -2 * TAU):
        k = kn.two_moment([1.0], [T], [T * T * (1 + c2)])
        if c2 < -TAU:
            assert k.branch[0] == kn.REFUSED and not k.valid[0] and k.flags['refused'][0]
            assert np.isnan(k.F(1j)[0])
        else:
            assert k.branch[0] == kn.DELAY and k.valid[0]
            for w in (1.0, 1e4, 3e5):
                assert abs(k.F(1j * w)[0] - np.exp(-1j * w * T)) <= 1e-15
            assert abs(k.F(1j * 1e4)[0] - 1) > 0.5
    kd = kn.two_moment([1.0], [T], [T * T * (1 - 2 * TAU)], kappa=[10.0])
    # 640 eps = 5 * 2**-45 is exact; a default pytest.approx (abs 1e-12) would
    # accept any tau below ~1e-12 (REV-25010ba-01)
    assert kd.branch[0] == kn.DELAY and kd.tau[0] == pytest.approx(640 * EPS, rel=1e-12, abs=0)
    kr = kn.two_moment([1.0], [T], [T * T * (1 - 20 * TAU)], kappa=[10.0])
    assert kr.branch[0] == kn.REFUSED
    gr = kn.gamma([1.0], [T], [T * T * (1 - 2 * TAU)])
    assert gr.branch[0] == kn.REFUSED and not gr.valid[0]


def test_tau_factor_is_64_eps_on_both_sides():
    """REV-25010ba-01: the boundary sits at 64 eps exactly. With T a power of
    two, M2 = T^2 (1 + c2) and c2 = M0 M2/M1^2 - 1 are exact, so c2 = -48 eps
    (inside 64 eps, outside 32 eps) must be the pure delay and c2 = -96 eps
    (outside 64 eps, inside 128 eps) must be refused, for tallied moments
    (kappa None) and, at kappa = 1, for derived ones; tau = 64 eps exactly,
    and 64 eps kappa with kappa = 3."""
    T = 2.0 ** -13
    for kappa in (None, [1.0]):
        inside = kn.two_moment([1.0], [T], [T * T * (1 - 48 * EPS)], kappa=kappa)
        outside = kn.two_moment([1.0], [T], [T * T * (1 - 96 * EPS)], kappa=kappa)
        assert inside.c2[0] == -48 * EPS and outside.c2[0] == -96 * EPS
        assert inside.tau[0] == 64 * EPS and outside.tau[0] == 64 * EPS
        assert inside.branch[0] == kn.DELAY and inside.valid[0]
        assert outside.branch[0] == kn.REFUSED and not outside.valid[0]
        assert kn.gamma([1.0], [T], [T * T * (1 - 96 * EPS)], kappa=kappa).branch[0] == \
            kn.REFUSED
    k3 = kn.two_moment([1.0, 1.0], [T, T], [T * T * (1 - 96 * EPS), T * T * (1 - 200 * EPS)],
                       kappa=[3.0, 3.0])
    assert np.array_equal(k3.tau, [192 * EPS, 192 * EPS])
    assert list(k3.branch) == [kn.DELAY, kn.REFUSED]
    assert np.array_equal(kn.tau_threshold(None, 2), [64 * EPS, 64 * EPS])


@pytest.mark.parametrize('form', ['exponential', 'gamma', 'two_moment', 'binned',
                                  'binned_moment', 'binned_shift', 'instantaneous', 'exact'])
def test_every_kernel_is_normalized_conjugate_symmetric_and_bounded(form):
    """F(0) = 1 exactly, F(-i w) = conj F(i w), |F(i w)| <= 1, and
    one_minus_F = 1 - F (<= 1e-14 absolute) over 1e-3 .. 1e8 rad/s."""
    ks, _, _ = _kernel_zoo(np.random.default_rng(6))
    k = ks[form]
    assert np.array_equal(k.F(0.0), np.ones(k.n)) and np.array_equal(k.one_minus_F(0.0),
                                                                      np.zeros(k.n))
    for w in np.logspace(-3, 8, 23):
        f = k.F(1j * w)
        assert np.max(np.abs(k.F(-1j * w) - np.conj(f))) <= 1e-15 * max(1.0, np.abs(f).max())
        assert np.max(np.abs(f)) <= 1.0 + 1e-15
        assert np.max(np.abs(k.one_minus_F(1j * w) - (1 - f))) <= 1e-14


@pytest.mark.parametrize('form', ['exponential', 'gamma', 'two_moment', 'binned',
                                  'binned_moment', 'binned_shift', 'exact'])
def test_declared_moments_are_the_kernel_moments_and_one_minus_f_is_cancellation_free(form):
    """Near DC (w t_max = 1e-8) Im(1 - F(i w)) = w mean and Re(1 - F(i w)) =
    w^2 E[tau^2]/2: the declared mean is -F'(0) (<= 1e-12) and the declared
    second moment is F''(0) (<= 1e-9), from one_minus_F. A plain 1 - F has
    no correct digit in that real part."""
    ks, _, _ = _kernel_zoo(np.random.default_rng(7))
    k = ks[form]
    mom = k.moments()
    if form in ('binned', 'binned_moment', 'binned_shift'):
        tmax = np.full(k.n, 0.1 + np.max(np.abs(getattr(k, 'shift', 0.0))))
    elif form == 'two_moment' or form == 'gamma':
        tmax = mom[2] / mom[1]                     # scale of the slow phase / tail
    else:
        tmax = mom[1]
    w = 1e-8 / tmax
    om = np.array([k.one_minus_F(1j * wi)[i] for i, wi in enumerate(w)])
    assert np.max(np.abs(om.imag / (w * mom[1]) - 1)) <= 1e-12
    if form != 'exact':
        assert np.max(np.abs(om.real / (0.5 * w * w * mom[2]) - 1)) <= 1e-9
    if k.weight is not None and form != 'exact':
        assert np.array_equal(k.declared_moments()[0], k.weight)


def test_gamma_is_stable_as_c2_goes_to_zero():
    """exp(-log1p(s T c2)/c2) with an accurate complex log1p: for c2 = 1e-9
    .. 1e-5 F equals the series exp(-sT + c2 (sT)^2/2 - c2^2 (sT)^3/3) to
    <= 1e-13 (numpy's complex log1p loses the real part there)."""
    T = 1e-4
    c2 = np.array([1e-9, 1e-7, 1e-5])
    k = kn.gamma(np.ones(3), np.full(3, T), T * T * (1 + c2))
    assert np.all(k.branch == kn.GAMMA)
    for w in (1e-2, 1.0, 1e2, 3e3):
        z = 1j * w * T
        ref = np.exp(-z + c2 * z * z / 2 - c2 ** 2 * z ** 3 / 3 + c2 ** 3 * z ** 4 / 4)
        assert np.max(np.abs(k.F(1j * w) / ref - 1)) <= 1e-13, w
    z = 1e-12 * (1 + 1j)
    assert abs(kn.log1p_c(z) / (z - z * z / 2) - 1) <= 1e-15


def test_binned_moment_hits_the_target_mean_and_flags_infeasible_elements():
    """The M1 tilt a (|a| <= 1, one per element) makes the declared mean the
    target M1/M0 to <= 1e-12 where feasible; elements that need |a| > 1 are
    clipped at |a| = 1, flagged, and declare the clipped kernel's own mean
    sum_j W_j (t_mid + a dt_j/6) and E[t^2] = sum_j W_j (t_mid^2 + dt^2/12 +
    a t_mid dt/3). binned_shift moves the raw histogram to the target mean."""
    ks, _, (a, edges, tgt) = _kernel_zoo(np.random.default_rng(8))
    km = ks['binned_moment']
    clipped = km.flags['clipped']
    assert clipped[:5].all() and (~clipped).sum() >= 30
    assert np.max(np.abs(km.mean[~clipped] / tgt[~clipped] - 1)) <= 1e-12
    assert np.all(np.abs(km.tilt) <= 1.0) and np.all(np.abs(km.tilt[clipped]) == 1.0)
    w = a / a.sum(axis=1, keepdims=True)
    lo, hi = edges[:-1], edges[1:]
    mid, dt = 0.5 * (lo + hi), hi - lo
    mean_ref = w @ mid + km.tilt * (w @ (dt / 6))
    m2_ref = w @ (mid ** 2 + dt ** 2 / 12) + km.tilt * (w @ (mid * dt / 3))
    assert np.max(np.abs(km.mean / mean_ref - 1)) <= 1e-13
    assert np.max(np.abs(km.moments()[2] / m2_ref - 1)) <= 1e-13
    # clipped: the mean falls short of the target on the side of the required tilt
    assert np.all((km.mean[clipped] - tgt[clipped]) * np.sign(km.tilt_required[clipped]) < 0)
    assert np.all(np.abs(km.tilt_required[clipped]) > 1) and np.all(km.mean[:5] < tgt[:5])
    assert km.info()['n_clipped'] == int(clipped.sum())
    assert km.info()['clipped_weight'] == pytest.approx(a.sum(axis=1)[clipped].sum())
    ksh = ks['binned_shift']
    assert np.max(np.abs(ksh.mean / tgt - 1)) <= 1e-12
    raw = ks['binned']
    for wv in (10.0, 1e3):
        assert np.max(np.abs(ksh.F(1j * wv) - raw.F(1j * wv) * np.exp(-1j * wv * ksh.shift))) \
            <= 1e-14


def test_exact_field_restricts_and_takes_its_mean_by_complex_step():
    T = np.array([[1e-4, 2e-4], [3e-4, 4e-4]])
    ex = kn.ExactField(lambda s: 1.0 / (1.0 + s * T))
    k = ex.restrict(np.array([1, 0]), np.array([0, 1]))
    assert np.allclose(k.mean, [3e-4, 2e-4], rtol=1e-14, atol=0)
    assert np.allclose(k.F(5j), 1 / (1 + 5j * np.array([3e-4, 2e-4])), rtol=1e-15, atol=0)


# ==================================================================== V3 tools

def _negative_prompt_rewrite(prefix, elem):
    """Rewrite a synthetic P3 export so one raw prompt element nu - sum_f
    delayed (born type t, dest d, born b) is negative: nu is lowered below
    the delayed production there; the P2 M0 and the derived arrays are
    recomputed as the exporters define them (the prompt score stays >= 0)."""
    t, d, b = elem

    def fn(arr):
        nu = arr[f'{prefix}bt_nu_fission_mean']
        de = arr[f'{prefix}bt_delayed_nu_fission_mean']
        nu[t, d, b] = 0.5 * de[t, d, b].sum()
        arr[f'{prefix}bt_nu_fission_std'] = P1.std_of(nu)
        m = arr[f'{prefix}nu_fission_mom_mean']
        m[0] = nu.sum(axis=0)
        arr[f'{prefix}nu_fission_mom_std'] = P1.std_of(m)
        arr[f'{prefix}birth_fraction'] = P1.birth_fraction(m[0])
        s, g, st, rel = P1.born_type_derived(nu, arr[f'{prefix}bt_prompt_nu_fission_mean'], de,
                                             P1.std_of(nu))
        arr[f'{prefix}bt_birth_fraction'] = s
        arr[f'{prefix}bt_transfer_nu_fission'] = g
        arr[f'{prefix}bt_column_status'] = st
        arr[f'{prefix}bt_column_rel_error'] = rel
    return fn


@pytest.fixture(scope='module')
def v3_export(tmp_path_factory):
    """A synthetic P3 export (P1 helpers) with a clipped negative prompt
    element on A and on R1; A carries the P1 status-3 column (family 5, bin
    6) and status-2 column."""
    tmp = tmp_path_factory.mktemp('v3')
    e = P1.make(tmp, 'p3', seed=1, build=P1.BUILD_2)
    e.rewrite(_negative_prompt_rewrite('', (2, 4, 3)))
    e.rewrite(_negative_prompt_rewrite('r1_', (3, 1, 2)))
    ds = tfm.open_artifact(e.root)
    return ds, P1.load_npz(e.npz)


def _eps_scaled(got, ref, mag):
    with np.errstate(invalid='ignore', divide='ignore'):
        e = np.where(mag > 0, np.abs(got - ref) / np.where(mag > 0, mag, 1.0),
                     np.abs(got - ref))
    return float(e.max())


@pytest.mark.parametrize('mesh', ['A', 'R1'])
def test_v3_production_and_grouped_operator_match_the_tools(v3_export, mesh):
    """production_by_type and grouped_operator (and the operator's own K0
    under normalization 'none') equal tools/tfm_b_p3.py to <= 4 eps of each
    element's summed input magnitude, on an export with a clipped negative
    prompt element (and, on A family, a status-3 column)."""
    ds, arr = v3_export
    p = {'A': '', 'R1': 'r1_'}[mesh]
    nu, de = arr[f'{p}bt_nu_fission_mean'], arr[f'{p}bt_delayed_nu_fission_mean']
    prod_t, s_t, neg_t = p3.production_by_type(arr, mesh)
    prod_m, s_m, neg_m = tfm.production_by_type(nu, de)
    assert neg_t < 0 and neg_m == neg_t
    mag = np.empty_like(prod_t)
    mag[0] = np.abs(nu) + np.abs(de).sum(axis=3)
    mag[1:] = np.moveaxis(np.abs(de), 3, 0)
    assert _eps_scaled(prod_m, prod_t, mag) <= 4 * EPS
    assert np.max(np.abs(s_m - s_t) / np.abs(s_t).max()) <= 4 * EPS
    statuses = set()
    for grouping, groups in p3.GROUPINGS.items():
        gt = p3.grouped_operator(prod_t, s_t, groups)
        gm = tfm.grouped_operator(prod_m, s_m, groups)
        assert np.array_equal(gt['status'], gm['status']) and gt['n_states'] == gm['n_states']
        magk = np.zeros_like(gt['K'])
        for g, gi in enumerate(groups):
            for h, hj in enumerate(groups):
                sm = np.abs(prod_t[np.ix_(gi, hj)]).sum(axis=(0, 1))
                magk[gt['off'][g]:gt['off'][g + 1], gt['off'][h]:gt['off'][h + 1]] = \
                    sm[np.ix_(gt['idx'][g], gt['idx'][h])] / gt['sg'][h][gt['idx'][h]][None, :]
        assert _eps_scaled(gm['K'], gt['K'], magk) <= 4 * EPS
        op = tfm.build_operator(ds, mesh, grouping=grouping, normalization='none',
                                kernel_policy='exponential', delayed_kernel='instantaneous')
        assert op.n_states == gt['n_states'] and np.array_equal(op.status, gt['status'])
        assert _eps_scaled(_dense(op.K0()), gt['K'], magk) <= 4 * EPS
        assert op.most_negative_prompt == neg_t
        statuses |= set(np.unique(gt['status']).tolist())
    assert {1, 2}.issubset(statuses) or mesh == 'R1'
    if mesh == 'A':
        assert 3 in statuses
    rows_t = p3.moment_rows(arr, mesh)
    dl = (arr['delayed_nu_fission_mom_mean'].sum(axis=2) if mesh == 'A'
          else arr['r1_delayed_nu_fission_rowmom_mean'])
    rows_m = tfm.moment_rows(arr[f'{p}nu_fission_mom_mean'], dl)
    assert _eps_scaled(rows_m, rows_t, np.abs(arr[f'{p}nu_fission_mom_mean']).sum(axis=2)[:, None]
                       + np.abs(dl).sum(axis=2)[:, None]) <= 4 * EPS


@pytest.mark.parametrize('seed', [0, 3])
def test_v3_tools_parity_on_random_systems(seed):
    """production_by_type / grouped_operator parity also on random arrays
    (status-3 bin, clipped prompt element) in every grouping."""
    nu, de, _, _ = random_system(seed, n=7)
    arr = {'bt_nu_fission_mean': nu, 'bt_delayed_nu_fission_mean': de}
    prod_t, s_t, neg_t = p3.production_by_type(arr, 'A')
    prod_m, s_m, neg_m = tfm.production_by_type(nu, de)
    assert neg_m == neg_t < 0
    mag = np.empty_like(prod_t)
    mag[0] = np.abs(nu) + np.abs(de).sum(axis=3)
    mag[1:] = np.moveaxis(np.abs(de), 3, 0)
    assert _eps_scaled(prod_m, prod_t, mag) <= 4 * EPS
    for groups in p3.GROUPINGS.values():
        gt = p3.grouped_operator(prod_t, s_t, groups)
        gm = tfm.grouped_operator(prod_m, s_m, groups)
        assert np.array_equal(gt['status'], gm['status']) and (gt['status'] == 3).any()
        scale = np.abs(gt['K']).max()
        assert np.max(np.abs(gm['K'] - gt['K'])) <= 4 * EPS * scale


@pytest.mark.parametrize('mesh', ['A', 'R1'])
@pytest.mark.parametrize('grouping', ['blind', 'pooled', 'family'])
def test_v3_p3_parameters_and_kinetics_matrix_match_the_tools(v3_export, mesh, grouping):
    """P3-convention beta_f, beta, Lambda_TFM and k equal
    tools/tfm_b_p3.resolved_parameters to <= 1e-12; with an exponential
    type-blind prompt kernel (prompt-nu-fission element moments) and
    delayed_kernel='instantaneous', K(s) at real s equals
    tfm_b.kinetics_matrix on the resolved_kinetics embedding to <= 1e-12."""
    ds, arr = v3_export
    prod_t, s_t, _ = p3.production_by_type(arr, mesh)
    gt = p3.grouped_operator(prod_t, s_t, p3.GROUPINGS[grouping])
    q = p3.resolved_parameters(gt, prod_t, p3.moment_rows(arr, mesh))
    op = tfm.build_operator(ds, mesh, grouping=grouping, kernel_policy='exponential',
                            delayed_kernel='instantaneous')
    pm = op.p3_parameters()
    assert np.max(np.abs(np.asarray(pm['beta_by_family']) / np.asarray(q['beta_by_family'])
                         - 1)) <= 1e-12
    assert abs(pm['beta'] / q['beta'] - 1) <= 1e-12
    assert abs(pm['Lambda_TFM_s'] / q['lambda_s'] - 1) <= 1e-12
    assert abs(op.k / q['k'] - 1) <= 1e-12
    assert op.k_over_sum_M_minus_1 == pytest.approx(q['k_over_sum_production_minus_1'],
                                                    abs=1e-12)
    assert op.parameters()['p3']['Lambda_TFM_s'] == pm['Lambda_TFM_s']
    mk = p3.resolved_kinetics(arr, mesh, grouping)
    assert abs(op.k / mk['k_kin'] - 1) <= 1e-12
    for s in (1e-6, 1e-3, 0.37, 12.0, 4.4e2, 7.7e3, 1e6):
        kt = B.kinetics_matrix(mk['op'], s, 0.0)
        assert _rel_absmax(_dense(op.K(s)), kt) <= 1e-12, s


def _indep_bin(w, lo, hi):
    """exp(-i w t_mid) sin(x)/x, x = w dt/2, per bin: sin(x)/x directly for
    |x| >= 0.5, its Taylor series (to x^20) below."""
    mid, dt = 0.5 * (lo + hi), hi - lo
    x = w * dt / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        direct = np.sin(x) / x
    x2 = x * x
    series = np.zeros_like(x)
    for k in range(10, -1, -1):
        series = series * x2 + (-1) ** k / math.factorial(2 * k + 1)
    return np.exp(-1j * w * mid) * np.where(np.abs(x) >= 0.5, direct, series)


def _indep_F(a, edges, w):
    """Per element sum_j W_j exp(-i w t_mid) sin(x)/x, exactly summed (fsum)."""
    lo, hi = edges[:-1], edges[1:]
    e = _indep_bin(w, lo, hi)
    wt = a / a.sum(axis=1, keepdims=True)
    return (np.array([math.fsum(x) for x in wt * e.real])
            + 1j * np.array([math.fsum(x) for x in wt * e.imag]))


def test_v3_binned_transform_against_independent_and_tool_forms():
    """The raw binned transform equals exp(-i w t_mid) sin(x)/x per bin,
    summed per element, to <= 1e-14 relative per element over 1e-2 .. 1e6
    rad/s (bins with omega dt < 1e-8 and > 1e3 included; histograms with
    mass in the early bins), each bin factor to <= 2 eps absolute, and
    tools/tfm_b.py binned_transfer_function to <= 1e-8 (its difference form
    carries cancellation error)."""
    rng = np.random.default_rng(12)
    edges = np.concatenate([[0.0], np.logspace(-8, -1, 71)])
    a = rng.uniform(0, 1, (40, 71)) * (rng.uniform(size=(40, 71)) > 0.3)
    a[:, 0] += 0.2
    a[:, -1] += 0.2
    kb = tfm.binned(a, edges)
    lo, hi = edges[:-1], edges[1:]
    omega = np.logspace(-2, 6, 33)
    wdt = np.outer(omega, hi - lo)
    assert wdt.min() < 1e-8 and wdt.max() > 1e3
    for wv in omega:
        e_mod, _, _ = kn.bin_factors(1j * wv, lo, hi)
        assert np.max(np.abs(e_mod - _indep_bin(wv, lo, hi))) <= 2 * EPS, wv
        ref = _indep_F(a, edges, wv)
        assert np.max(np.abs(kb.F(1j * wv) - ref) / np.abs(ref)) <= 1e-14, wv
    tool = np.stack([B.binned_transfer_function(a[i], edges, omega) for i in range(a.shape[0])])
    got = np.stack([kb.F(1j * wv) for wv in omega], axis=1)
    assert np.max(np.abs(got - tool) / np.abs(tool)) <= 1e-8


# The grid is fixed on purpose. On it the summation condition number
# sum_j |W_j e_j| / |F| is <= 43 per element, and the measured worst
# relative error is 1.7e-15 per element and 3.0e-16 per bin factor (548a243).
# The old sinhc, which formed 1 + (sinh(x)/x - 1), gives 3.8e-13 per element
# and 1.1e-12 per bin (49bb46a).
# The 1e-14 per-element target is close to the double-precision limit
# on denser grids. For some late-bin histograms on dense 1e4 .. 1e6 rad/s
# grids the package reaches 1.5e-14, and an exact fsum of correctly
# rounded bin factors reaches 1.7e-14 (implementer's numbers). Twenty seeds of
# six late-bin histograms on 201 points over 1e4 .. 1e6 rad/s reach 2.4e-14,
# with condition number ~195. That excess is summation conditioning, not a
# kernel error, so do not densify the grid or add elements without
# re-deriving the bound.
def test_v3_binned_transform_relative_accuracy_for_late_bin_mass():
    """Card V3 per-element <= 1e-14 also where the element's mass sits in
    bins with omega dt > 1e3 (|F| << 1): elements with mass from 1e-4 s,
    1e-3 s, 1e-2 s on, and in one late bin only, at 1e3 .. 1e6 rad/s; each
    bin factor relative to <= 1e-14."""
    rng = np.random.default_rng(3)
    edges = np.concatenate([[0.0], np.logspace(-8, -1, 71)])
    a = np.zeros((4, 71))
    a[0, 40:] = rng.uniform(0.5, 1.0, 31)
    a[1, 50:] = rng.uniform(0.5, 1.0, 21)
    a[2, 60:] = 1.0
    a[3, 65] = 1.0
    kb = tfm.binned(a, edges)
    lo, hi = edges[:-1], edges[1:]
    assert 1e6 * (hi - lo)[65] > 1e3 and 1e5 * (hi - lo)[65] > 1e2
    worst_el = worst_bin = 0.0
    for wv in np.logspace(3, 6, 13):
        e_ind = _indep_bin(wv, lo, hi)
        e_mod, _, _ = kn.bin_factors(1j * wv, lo, hi)
        worst_bin = max(worst_bin, float(np.max(np.abs(e_mod - e_ind) / np.abs(e_ind))))
        ref = _indep_F(a, edges, wv)
        worst_el = max(worst_el, float(np.max(np.abs(kb.F(1j * wv) - ref) / np.abs(ref))))
    assert worst_el <= 1e-14 and worst_bin <= 1e-14, (worst_el, worst_bin)


def test_binned_transform_at_large_real_s_is_overflow_free():
    """Real s with |s dt/2| > 300 (the overflow-free branch) against the
    log-space form -s t_mid + log(sinh(x)/x), with no RuntimeWarning
    (the sinh/cosh forms, 0 * inf there, are not evaluated on that branch)."""
    edges = np.array([0.0, 1e-6, 1e-4, 1e-2, 0.1])
    lo, hi = edges[:-1], edges[1:]
    for s in (1e3, 1e5, 1e7):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            e, om, _ = kn.bin_factors(s, lo, hi)
        runtime = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not runtime, (s, runtime)
        x = s * (hi - lo) / 2
        with np.errstate(over='ignore', invalid='ignore'):
            logsinhc = np.where(x > 20, x + np.log1p(-np.exp(-2 * x)) - np.log(2 * x),
                                np.log(np.sinh(x) / x))
        ref = np.exp(-s * 0.5 * (lo + hi) + logsinhc)
        assert np.all(np.isfinite(e)) and np.all(np.isfinite(om))
        ok = ref > 1e-300
        assert np.max(np.abs(e[ok] - ref[ok]) / ref[ok]) <= 1e-12, s
        assert np.max(np.abs(om - (1 - ref))) <= 1e-15


# ======================================================= source mode, detectors

def test_source_mode_detectors_and_output_layout():
    """Source mode: prompt-born x0 shape at unit birth rate (regional modes
    keep that shape and sum to the uniform mode); a per-bin shape on a bin
    without prompt-born states is refused. Births detector = 1 over the
    region's states; production detector = (1/k) sum_i G_i o F_i(s)
    (no H_i); 'own' divides by the steady value. K[omega, detector, mode]."""
    nu, de, lam, mom = random_system(2, n=6)
    for grouping in ('blind', 'pooled', 'family'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping)
        ref = _RefSystem(nu, de, lam, mom, grouping)
        s = 3.0j
        prompt = op.state_group == op.gmap[0]
        q = tfm.SourceMode().vector(op, s)
        assert abs(q.sum() - 1) <= 1e-14 and np.all(q[~prompt] == 0)
        assert np.max(np.abs(q[prompt] - op.x0[prompt] / op.x0[prompt].sum())) <= 1e-15
        regional = tfm.per_bin_sources(op)
        assert np.max(np.abs(sum(m.vector(op, s) for m in regional) - q)) <= 1e-15
        sh = np.zeros(op.n_bins)
        sh[op.state_bin[prompt][0]] = 2.0
        qs = tfm.SourceMode(shape=sh).vector(op, s)
        assert qs.sum() == 2.0 and qs[np.flatnonzero(prompt)[0]] == 2.0
        sh0 = np.zeros(op.n_bins)
        sh0[0] = 1.0                                   # bin 0: no births (status-3 bin)
        with pytest.raises(tfm.TFMDataError):
            tfm.SourceMode(shape=sh0).vector(op, s)
        region = [1, 3]
        rb = tfm.Detector('births', region).row(op, s)
        assert np.array_equal(rb, np.isin(op.state_bin, region).astype(complex))
        rp = tfm.Detector('production', region).row(op, s)
        kf = sum(ref.G[i] * ref.F(i, s, 'two_moment') for i in range(NF + 1)) / ref.k
        mask = np.isin(ref.state_bin, region)
        assert _rel_absmax(rp, kf[mask].sum(axis=0)) <= 1e-12
        steady = float(op.x0[np.isin(op.state_bin, region)].sum())
        own = tfm.Detector('births', region, normalize='own')
        assert _rel_absmax(own.row(op, s), rb / steady) <= 1e-14
        assert abs(tfm.Detector('production').steady(op) - 1) <= 1e-12
        modes = regional + [tfm.SourceMode()]
        dets = tfm.per_bin_detectors(op, 'births') + [tfm.Detector('births'),
                                                      tfm.Detector('production')]
        w = np.array([0.1, 10.0, 1e3])
        r = tfm.solve(op, w, modes, dets)
        assert r.K.shape == (3, len(dets), len(modes)) and r.axes == ('omega', 'detector', 'mode')
        assert r.modes == [m.name for m in modes] and r.detectors == [d.name for d in dets]
        assert np.array_equal(r.omega, w) and 'exp(+i omega t)' in r.convention
        # regional modes sum to the uniform mode; per-bin births detectors to the total
        assert _rel_absmax(r.K[:, :, :-1].sum(axis=2), r.K[:, :, -1], axis=1) <= 1e-13
        nb = len(dets) - 2
        assert _rel_absmax(r.K[:, :nb, :].sum(axis=1), r.K[:, nb, :], axis=1) <= 1e-13
        for wi, wv in enumerate(w):
            kk = ref.K(1j * wv)
            z = np.linalg.solve(np.eye(ref.nst) - kk, tfm.SourceMode().vector(op, 1j * wv))
            assert abs(r.K[wi, nb, -1] / z.sum() - 1) <= 1e-10
        rec = r.record()
        json.dumps(rec)
        assert rec['axes'] == ['omega', 'detector', 'mode'] and rec['omega']['unit'] == 'rad/s'
        assert len(rec['per_omega']['backward_error']) == 3


# ====================================================== fallback sensitivity

def _physical_m2(c2=0.6):
    """Rewrite the P1 index-coded M2 of every replica moment array to a
    physical c2 (index-coded M2 gives c2 slightly below 0, which two_moment
    refuses)."""
    def fn(arr):
        for key in ('nu_fission_mom_mean', 'prompt_nu_fission_mom_mean',
                    'delayed_nu_fission_mom_mean', 'r1_nu_fission_mom_mean',
                    'r1_prompt_nu_fission_mom_mean'):
            m = arr[key].copy()
            with np.errstate(divide='ignore', invalid='ignore'):
                m[2] = np.where(m[0] > 0, m[1] ** 2 / np.where(m[0] > 0, m[0], 1.0) * (1 + c2),
                                0.0)
            arr[key] = m
            arr[key.replace('_mean', '_std')] = P1.std_of(m)
    return fn


@pytest.fixture(scope='module')
def fallback_bindings(tmp_path_factory):
    """Two P3 replicas (build 2) bound to a P2 fixed-source kernel (build 1)
    through two gate records sharing one clean-base reference: one kernel
    without a tally on element (10, 10), one with full coverage."""
    tmp = tmp_path_factory.mktemp('fallback')
    reps = [P1.make(tmp, 'p3', seed=s, build=P1.BUILD_2) for s in (1, 2)]
    for r in reps:
        r.rewrite(_physical_m2())
    g3 = tfm.load_gate_record(*P1.write_gate_record(tmp, 'TFM-B P3', name='g3', exports=reps,
                                                    builds=(P1.BUILD_2,)))
    rds = [tfm.open_artifact(r.root) for r in reps]
    out, kernels = {}, {}
    for label, drop in (('dropped', [(10, 10)]), ('full', [])):
        k = P1.make_fs(tmp, name=f'fs_{label}', build=P1.BUILD_1, drop=drop)
        kernels[label] = k
        g2 = tfm.load_gate_record(*P1.write_gate_record(tmp, 'TFM-B P2', name=f'g2_{label}',
                                                        fixed_source=k, builds=(P1.BUILD_1,)))
        out[label] = tfm.bind_fixed_source(tfm.open_artifact(k.root), rds,
                                           gate_records=[g2, g3])
    return out, rds, kernels


def test_fallback_sensitivity_recorded_in_the_binding_record(fallback_bindings):
    """record_fallback_sensitivity replaces the P1 'not measured' entry of the
    binding record by the measured K(omega) change (two_moment -> exponential
    on the elements without a fixed-source tally): exactly 0 with full
    coverage, nonzero with a dropped element; the recorded value equals an
    independent recomputation (per omega max|dK|/max|K_ref| over detectors
    and modes, max over the reporting grid and the replicas), the fallback
    production share equals the binding's no-kernel share."""
    bindings, rds, _ = fallback_bindings
    b = bindings['dropped']
    before = b.record.checks['no_kernel_fallback']
    assert before['status'] == 'info'
    assert isinstance(before['values']['k_omega_sensitivity_to_exponential'], str)
    vals = tfm.record_fallback_sensitivity(b)
    rec = b.record.checks['no_kernel_fallback']
    assert rec['status'] == 'info' and not b.record.refused
    got = rec['values']['k_omega_sensitivity_to_exponential']
    assert isinstance(got, float) and got == vals['k_omega_sensitivity_to_exponential']
    assert 1e-9 < got < 1e-2
    assert rec['values']['omega_grid'] == {'min': 1e-2, 'max': 1e4, 'n': 61, 'unit': 'rad/s'}
    json.dumps(b.record.to_dict())
    worst = 0.0
    for ds in rds:
        kw = dict(grouping='pooled', binding=b)
        ref = tfm.build_operator(ds, 'A', kernel_policy='binned_moment>two_moment', **kw)
        alt = tfm.build_operator(ds, 'A', kernel_policy='binned_moment>exponential', **kw)
        kr = tfm.solve(ref, tfm.REPORTING_OMEGA).K
        ka = tfm.solve(alt, tfm.REPORTING_OMEGA).K
        per_w = np.abs(ka - kr).max(axis=(1, 2)) / np.abs(kr).max(axis=(1, 2))
        pr = vals['per_replica'][ds.label]
        assert pr['max_rel'] == pytest.approx(float(per_w.max()), rel=1e-9)
        worst = max(worst, float(per_w.max()))
        share = ref.form_shares()['share']
        assert set(share) == {'binned_moment', 'two_moment'}
        assert pr['fallback_production_share'] == pytest.approx(share['two_moment'], rel=1e-12)
        assert share['two_moment'] == pytest.approx(b.no_kernel_share[ds.label], rel=1e-9)
        assert pr['no_kernel_share_binding'] == b.no_kernel_share[ds.label] > 0
    assert got == pytest.approx(worst, rel=1e-9)
    full = bindings['full']
    v0 = tfm.record_fallback_sensitivity(full)
    assert v0['k_omega_sensitivity_to_exponential'] == 0.0
    assert full.record.checks['no_kernel_fallback']['values'][
        'k_omega_sensitivity_to_exponential'] == 0.0
    assert all(v['fallback_production_share'] == 0.0 for v in v0['per_replica'].values())


def test_binned_kernels_come_from_the_fixed_source_tally(fallback_bindings):
    """With a binding the default policy is binned_moment > two_moment; the
    binned elements of every production type (type-blind) carry the
    fixed-source histogram A[d, b, :] of that (dest, born) element and
    declare its tallied mean M1/M0 (the written arrays, (moment, dest,
    born)); the synthetic histogram's mean is the tallied one, so the tilt
    is 0. The element without a tally declares the eigenvalue two-moment
    mean."""
    bindings, rds, kernels = fallback_bindings
    b = bindings['dropped']
    op = tfm.build_operator(rds[0], 'A', binding=b)
    assert op.kernel_policy == 'binned_moment>two_moment'
    m = kernels['dropped'].arrays['M_mean']
    a = kernels['dropped'].arrays['A_mean']
    n = op.n_bins
    with np.errstate(divide='ignore', invalid='ignore'):
        tmean = m[1] / m[0]
    mom = tfm.moment_set(rds[0], 'A')
    n_binned = 0
    for blk in op.blocks:
        parts = blk.kernel.parts if hasattr(blk.kernel, 'parts') else [(blk.kernel,
                                                                        np.arange(blk.uelem.size))]
        for ker, pos in parts:
            d, bb = np.divmod(blk.uelem[pos], n)
            if ker.form == 'binned_moment':
                n_binned += pos.size
                assert np.max(np.abs(ker.mean / tmean[d, bb] - 1)) <= 1e-12
                assert np.max(np.abs(ker.W - a[d, bb] / a[d, bb].sum(axis=1)[:, None])) <= 1e-15
                assert np.max(np.abs(ker.tilt)) <= 1e-9
            else:
                assert ker.form == 'two_moment'
                assert {(int(x), int(y)) for x, y in zip(d, bb)} == {(10, 10)}
                mt, _ = mom.for_type(blk.i)
                assert np.max(np.abs(ker.mean / (mt[1, d, bb] / mt[0, d, bb]) - 1)) <= 1e-12
    assert n_binned > 0


# ============================================================ REV-20810df-01

def _v_output(commit):
    return lambda nm: nm['binary'].update(openmc_v_output=P1.openmc_v_output(commit))


def test_neutrality_manifest_without_printed_commit_warns_and_still_links(tmp_path):
    """REV-20810df-01: a cited neutrality manifest whose binary printed no
    commit hash records warn (commit not checked) instead of pass; its
    clean-base reference still links differing builds."""
    a = P1.make(tmp_path, 'p3', seed=1, build=P1.BUILD_1)
    b = P1.make(tmp_path, 'p3', seed=2, build=P1.BUILD_2)
    g1 = tfm.load_gate_record(*P1.write_gate_record(tmp_path, 'TFM-B P3', name='g1', exports=(a,),
                                                    builds=(P1.BUILD_1,),
                                                    neutrality_edit=_v_output(None)))
    chk = g1.record.checks['gate_record_neutrality_reference']
    assert chk['status'] == 'warn' and chk['refusal'] is False
    assert 'prints no commit hash' in chk['detail']
    assert chk['values']['commit_printed'] is None and chk['values']['commit_checked'] is False
    assert not g1.record.refused and g1.record.warnings == ['gate_record_neutrality_reference']
    assert g1.neutrality_reference == P1.CLEAN_BASE
    g2 = tfm.load_gate_record(*P1.write_gate_record(tmp_path, 'TFM-B P3', name='g2', exports=(b,),
                                                    builds=(P1.BUILD_2,)))
    c2 = g2.record.checks['gate_record_neutrality_reference']
    assert c2['status'] == 'pass' and c2['values']['commit_checked'] is True
    rec = tfm.check_replicas([tfm.open_artifact(a.root), tfm.open_artifact(b.root)],
                             gate_records=[g1, g2])
    assert not rec.refused
    assert rec.checks['compatibility_build']['values']['common_neutrality_reference'] == \
        P1.CLEAN_BASE
    # a record covering builds of two commits prints none: warn as well
    gb = tfm.load_gate_record(*P1.write_gate_record(tmp_path, 'TFM-B P3', name='gb',
                                                    exports=(a, b),
                                                    builds=(P1.BUILD_1, P1.BUILD_2)))
    assert gb.record.status('gate_record_neutrality_reference') == 'warn'


def test_neutrality_manifest_commit_is_matched_case_insensitively(tmp_path):
    """An upper-case printed commit is the covered build's commit (pass,
    checked); a different upper-case commit refuses."""
    up = P1.BUILD_1[1].upper()
    assert up != P1.BUILD_1[1]
    g = tfm.load_gate_record(*P1.write_gate_record(tmp_path, 'TFM-B P2', name='up',
                                                   builds=(P1.BUILD_1,),
                                                   neutrality_edit=_v_output(up)))
    chk = g.record.checks['gate_record_neutrality_reference']
    assert chk['status'] == 'pass' and chk['values']['commit_checked'] is True
    assert chk['values']['commit_printed'] == P1.BUILD_1[1]
    path, sha = P1.write_gate_record(tmp_path, 'TFM-B P2', name='other', builds=(P1.BUILD_1,),
                                     neutrality_edit=_v_output('C' * 40))
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.load_gate_record(path, sha)
    assert exc.value.record.refusals == ['gate_record_neutrality_reference']
    assert 'printed commits' in exc.value.record.checks['gate_record_neutrality_reference'][
        'detail']


# ================================================== moments and operator sources

def test_shape_moments_set_c2_while_t_and_weight_stay_the_replicas():
    """shape_source 'pooled': c2 (and with it the branch) comes from the
    supplied shape moments; T = M1/M0 and the element weight always from the
    replica's own moments. pool_moment_sets sums the replicas' moments."""
    nu, de, lam, mom_a = random_system(9, n=5)
    _, _, _, mom_b = random_system(10, n=5)
    pooled = tfm.pool_moment_sets([mom_a, mom_b])
    assert np.array_equal(pooled.prompt, mom_a.prompt + mom_b.prompt)
    assert np.array_equal(pooled.delayed, mom_a.delayed + mom_b.delayed)
    assert pooled.delayed_origin == 'tallied' and pooled.label == 'pooled(2)'
    own = tfm.TFMOperator.from_arrays(nu, de, lam, mom_a, grouping='pooled')
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom_a, grouping='pooled', shape_moments=pooled)
    assert own.shape_source == 'own' and op.shape_source == 'pooled'
    assert op.record()['shape_moments'] == 'pooled(2)'
    for blk, blk_own in zip(op.blocks, own.blocks):
        k = blk.kernel
        d, b = np.divmod(blk.uelem, op.n_bins)
        m = mom_a.prompt[:, d, b] if blk.i == 0 else mom_a.delayed[:, d, b, blk.i - 1]
        sm = pooled.prompt[:, d, b] if blk.i == 0 else pooled.delayed[:, d, b, blk.i - 1]
        assert np.array_equal(k.T, m[1] / m[0]) and np.array_equal(k.weight, m[0])
        assert np.max(np.abs(k.c2 - (sm[0] * sm[2] / sm[1] ** 2 - 1))) <= 1e-13
        assert np.max(np.abs(k.mean / (m[1] / m[0]) - 1)) <= 1e-12
        assert np.max(np.abs(blk_own.kernel.c2 - (m[0] * m[2] / m[1] ** 2 - 1))) <= 1e-13
    # Lambda_c follows the replica's own means: unchanged by the shape source
    assert abs(op.parameters()['operator']['Lambda_c_s']
               / own.parameters()['operator']['Lambda_c_s'] - 1) <= 1e-12
    assert _rel_absmax(_dense(op.K(1e3j)), _dense(own.K(1e3j))) > 1e-6


def test_derived_delayed_moments_of_r1_and_their_row_check(v3_export):
    """R1 has no per-family delayed element moments: every delayed type
    shares clip(M_total - M_prompt), with kappa = max_n M_total/M_derived
    (tau = 64 eps kappa); the derived rows are compared with
    r1_delayed_nu_fission_rowmom (recorded). Mesh A keeps its tallied
    per-family moments."""
    ds, arr = v3_export
    ms = tfm.moment_set(ds, 'R1')
    tot = arr['r1_nu_fission_mom_mean']
    pr = arr['r1_prompt_nu_fission_mom_mean']
    d = np.clip(tot - pr, 0.0, None)
    assert ms.delayed_origin == 'derived' and ms.shared_delayed()
    assert np.array_equal(ms.delayed, d) and np.array_equal(ms.total, tot)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(d > 0, tot / np.where(d > 0, d, 1.0), 1.0)
    kappa = np.maximum(ratio.max(axis=0), 1.0)
    assert np.array_equal(ms.delayed_kappa, kappa) and kappa.max() > 10
    for i in (1, 6):
        m, kap = ms.for_type(i)
        assert m is ms.delayed and kap is ms.delayed_kappa
    assert ms.for_type(0)[1] is None
    rm = arr['r1_delayed_nu_fission_rowmom_mean']
    chk = ms.derived_rows_check
    for m in range(3):
        got, ref = d[m].sum(axis=1), rm[m].sum(axis=1)
        assert chk[f'M{m}_rows_max_rel_absmax'] == pytest.approx(
            np.abs(got - ref).max() / np.abs(ref).max(), rel=1e-12)
    assert chk['kappa_max'] == kappa.max()
    ma = tfm.moment_set(ds, 'A')
    assert ma.delayed_origin == 'tallied' and ma.delayed.ndim == 4 and ma.delayed_kappa is None
    op = tfm.build_operator(ds, 'R1', grouping='family', kernel_policy='exponential')
    rec = op.record()['moments']
    assert rec['delayed_origin'] == 'derived' and rec['delayed_shared_by_families'] is True
    t = kn.two_moment(np.ones(1), [1e-4], [1e-8 * (1 - 100 * EPS)], kappa=[kappa.max()])
    assert t.branch[0] == kn.DELAY                  # -100 eps lies within 64 eps kappa


def test_build_operator_refuses_tfm_a_and_type_blind_exports_unless_allowed(tmp_path):
    """build_operator applies require_kinetics: TFM-A (no time moments) is
    refused; a type-blind P2 export only with allow_typeblind and grouping
    'blind'."""
    ds = tfm.open_artifact(P1.make(tmp_path, 'p2', seed=1).root)
    with pytest.raises(tfm.TFMDataError, match='type-blind'):
        tfm.build_operator(ds, 'A', kernel_policy='exponential')
    with pytest.raises(tfm.TFMDataError, match='blind'):
        tfm.build_operator(ds, 'A', grouping='pooled', kernel_policy='exponential',
                           allow_typeblind=True)
    op = tfm.build_operator(ds, 'A', grouping='blind', kernel_policy='exponential',
                            allow_typeblind=True)
    assert op.typeblind and op.n_states == int((ds.load('nu_fission_mom', 'A')[0]
                                                 .sum(axis=1) > 0).sum())
    a = tfm.open_artifact(P1.make(tmp_path, 'tfm_a').root)
    with pytest.raises(tfm.TFMDataError, match='time moments'):
        tfm.build_operator(a, 'A')


def test_fixed_source_data_refuses_an_unbound_replica_or_another_mesh(fallback_bindings,
                                                                     tmp_path):
    bindings, rds, _ = fallback_bindings
    other = P1.make(tmp_path, 'p3', seed=7, build=P1.BUILD_2)
    other.rewrite(_physical_m2())
    with pytest.raises(tfm.TFMDataError, match='not one of the bound replicas'):
        tfm.build_operator(tfm.open_artifact(other.root), 'A', binding=bindings['full'])
    with pytest.raises(tfm.TFMDataError, match='mesh'):
        tfm_op.fixed_source_data(bindings['full'], rds[0], 'R1')


@pytest.mark.parametrize('seed', [0, 4])
@pytest.mark.parametrize('dense', [True, False])
def test_v2_backward_error_with_tiny_delayed_components(seed, dense, monkeypatch):
    """Componentwise backward error <= 1e-12 (and forward == adjoint) also on
    a family-grouped system whose delayed families span four decades of
    production (tiny delayed-born components), on the dense and the sparse
    (splu) path."""
    nu, de, lam, mom = random_system(seed, n=8, k_target=1.37)
    de = de * np.array([1.0, 1e-3, 1.0, 1e-4, 1.0, 1e-2])
    with monkeypatch.context() as m:
        if not dense:
            m.setattr(tfm_op, 'DENSE_MAX_STATES', 3)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family')
    assert op.dense is dense
    w = np.logspace(-3, 4, 15)
    modes = tfm.per_bin_sources(op) + [tfm.SourceMode()]
    dets = tfm.per_bin_detectors(op, 'births') + tfm.per_bin_detectors(op, 'production')
    rf = tfm.solve(op, w, modes, dets, adjoint=False)
    ra = tfm.solve(op, w, modes, dets, adjoint=True)
    assert rf.backward_error.max() <= 1e-12 and ra.backward_error.max() <= 1e-12
    assert _rel_absmax(ra.K, rf.K, axis=(1, 2)) <= 1e-12


# ============================== REV-25010ba-02: paths the P2a review left unpinned

def test_elements_without_type_moments_use_the_total_moments():
    """An element whose own type moments lack a positive M0 and M1 takes its
    eigenvalue-moment kernel from the TOTAL moments (never the prompt's or
    another type's): T = M1/M0 and c2 of the total element moments, flagged
    in moment_fallback, and form_shares()['total_moment_fallback_share'] is
    the steady production share of those (type, element) entries computed
    here. K(s) equals the reference operator with those moments substituted.
    Without total moments the operator refuses."""
    nu, de, lam, mom = random_system(12, n=5, status3=False)
    ref0 = _RefSystem(nu, de, lam, mom, 'family')
    n = ref0.n
    p0 = ref0.prod[0].sum(axis=0)                       # (d, b) prompt production
    p3 = ref0.prod[3].sum(axis=0)                       # family-3 production (type 3)
    e0 = np.unravel_index(int(np.argmax(p0)), p0.shape)
    e3 = np.unravel_index(int(np.argmax(p3 * (np.arange(n)[:, None] != e0[0]))), p3.shape)
    assert p0[e0] > 0 and p3[e3] > 0 and e0 != e3
    pm, dm = mom.prompt.copy(), mom.delayed.copy()
    pm[:, e0[0], e0[1]] = 0.0
    dm[:, e3[0], e3[1], 2] = 0.0
    tot = mom.total
    holed = tfm.MomentSet(pm, dm, tot)
    # the reference: the total moments substituted on exactly those entries
    pm_ref, dm_ref = pm.copy(), dm.copy()
    pm_ref[:, e0[0], e0[1]] = tot[:, e0[0], e0[1]]
    dm_ref[:, e3[0], e3[1], 2] = tot[:, e3[0], e3[1]]
    ref = _RefSystem(nu, de, lam, tfm.MomentSet(pm_ref, dm_ref, tot), 'family')
    t_tot = tot[1][e0] / tot[0][e0], tot[1][e3] / tot[0][e3]
    assert abs(t_tot[0] / (mom.prompt[1][e0] / mom.prompt[0][e0]) - 1) > 1e-3
    assert abs(t_tot[1] / (mom.prompt[1][e3] / mom.prompt[0][e3]) - 1) > 1e-3
    for policy in ('two_moment', 'exponential', 'gamma'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, holed, grouping='family',
                                         kernel_policy=policy)
        for i, e, tt in ((0, e0, t_tot[0]), (3, e3, t_tot[1])):
            b = op.blocks[i]
            j = int(np.flatnonzero(b.uelem == e[0] * n + e[1])[0])
            assert b.moment_fallback[j] and b.moment_fallback.sum() == 1
            assert abs(b.kernel.mean[j] / tt - 1) <= 1e-12
            if policy != 'exponential':
                c2 = tot[0][e] * tot[2][e] / tot[1][e] ** 2 - 1
                assert abs(b.kernel.c2[j] - c2) <= 1e-13
        flow = 0.0
        for i, e in ((0, e0), (3, e3)):
            rows, cols = ref.state_bin == e[0], ref.state_bin == e[1]
            flow += float((ref.G[i][np.ix_(rows, cols)] @ ref.x0[cols]).sum())
        share = flow / float(sum(ref.G[i] @ ref.x0 for i in range(NF + 1)).sum())
        fs = op.form_shares()
        assert share > 1e-3 and abs(fs['total_moment_fallback_share'] / share - 1) <= 1e-12
        if policy != 'gamma':                       # ref_kernel has no gamma-everywhere form
            for w in (0.3, 30.0, 3e3):
                assert _rel_absmax(_dense(op.K(1j * w)), ref.K(1j * w, policy)) <= 1e-12, policy
    with pytest.raises(tfm.TFMDataError, match='total moments'):
        tfm.TFMOperator.from_arrays(nu, de, lam, tfm.MomentSet(pm, dm, None), grouping='family')


def test_derived_shape_moments_set_tau_from_the_shape_kappa():
    """shape_source 'pooled' with difference-derived (R1-type) delayed shape
    moments: c2 AND tau = 64 eps kappa follow the shape source (tau goes with
    the c2 it guards); T stays the replica's own. With the replica's own
    moments tau follows the replica's own kappa."""
    nu, de, lam, mom_a = random_system(9, n=5)
    _, _, _, mom_b = random_system(10, n=5)
    own_d, own_k = tfm.derive_delayed_moments(mom_a.total, mom_a.prompt)
    sh_d, sh_k = tfm.derive_delayed_moments(mom_b.total, mom_b.prompt)
    own = tfm.MomentSet(mom_a.prompt, own_d, mom_a.total, 'derived', own_k)
    shape = tfm.MomentSet(mom_b.prompt, sh_d, mom_b.total, 'derived', sh_k)
    ok = (own_d[0] > 0) & (own_d[1] > 0) & (sh_d[0] > 0) & (sh_d[1] > 0)
    assert ok.sum() >= 10 and np.max(np.abs(sh_k[ok] / own_k[ok] - 1)) > 1e-2
    op_own = tfm.TFMOperator.from_arrays(nu, de, lam, own, grouping='pooled')
    op_sh = tfm.TFMOperator.from_arrays(nu, de, lam, own, grouping='pooled', shape_moments=shape)
    n = op_sh.n_bins
    for b_own, b_sh in zip(op_own.blocks[1:], op_sh.blocks[1:]):
        d, b = np.divmod(b_sh.uelem, n)
        sel = ok[d, b]
        assert sel.sum() >= 5
        assert np.max(np.abs(b_sh.kernel.tau[sel] / (64 * EPS * np.maximum(sh_k[d, b][sel], 1))
                             - 1)) <= 1e-15
        assert np.max(np.abs(b_own.kernel.tau[sel]
                             / (64 * EPS * np.maximum(own_k[d, b][sel], 1)) - 1)) <= 1e-15
        c2_sh = sh_d[0] * sh_d[2] / sh_d[1] ** 2 - 1
        assert np.max(np.abs(b_sh.kernel.c2[sel] - c2_sh[d, b][sel])) <= 1e-13
        assert np.array_equal(b_sh.kernel.T[sel], (own_d[1] / own_d[0])[d, b][sel])
    # the prompt type is tallied: tau = 64 eps whatever the shape source
    assert np.all(op_sh.blocks[0].kernel.tau == 64 * EPS)


def test_tilt_term_on_the_overflow_free_branch():
    """bin_factors' tilt term o_j = exp(-s t_mid)(x cosh x - sinh x)/x^2 is
    -(1/dt) int_lo^hi u exp(-s t) dt with u = 2 (t - t_mid)/dt (the
    transform of the linear in-bin density, derived here): at real s with
    |s dt/2| > 300 (the overflow-free branch) it equals
    -exp(-s lo) [(2/X)(1 - e^-X (1 + X)) - (1 - e^-X)]/X, X = s dt, to
    <= 1e-12 relative; it is continuous across |x| = 300; and the tilted
    binned_moment kernel there equals the bin integrals by quadrature."""
    from scipy import integrate
    edges = np.array([0.0, 1e-6, 1e-4, 1e-2, 0.1])
    lo, hi = edges[:-1], edges[1:]
    for s in (1e5, 1e6, 1e7):
        _, _, o = kn.bin_factors(s, lo, hi)
        X = s * (hi - lo)
        with np.errstate(over='ignore', under='ignore'):
            ref = -np.exp(-s * lo) * ((2 / X) * (1 - np.exp(-X) * (1 + X))
                                      - (1 - np.exp(-X))) / X
        big = (X / 2 > 300) & (np.abs(ref) > 1e-290)
        assert big.any()
        assert np.max(np.abs(o[big] / ref[big] - 1)) <= 1e-12, s
        assert np.all(o[X / 2 > 300].real >= 0)       # = minus the u-weighted transform
    # continuity at the branch boundary |x| = 300 (lo = 0: o ~ (x - 1)/(2 x^2))
    dt = 1e-3
    for side in (1 - 1e-13, 1 + 1e-13):
        s = 2 * 300.0 * side / dt
        assert abs(kn.bin_factors(s, [0.0], [dt])[2][0]
                   / ((300.0 * side - 1) / (2 * (300.0 * side) ** 2)) - 1) <= 1e-12
    # the tilted kernel at large real s against quadrature of the bin integrals
    e2 = np.array([0.0, 2e-4, 5e-4, 1e-3])
    a = np.array([[1.0, 3.0, 2.0]])
    k = kn.binned_moment(a, e2, [6.0], [6.0 * 4.6e-4])
    assert not k.flags['clipped'][0] and k.tilt[0] != 0
    s = 4e6                                           # x = 400 in the first bin
    w = a[0] / a[0].sum()
    acc = 0.0
    for j in range(3):
        l_, h_ = e2[j], e2[j + 1]
        mid_, dt_ = 0.5 * (l_ + h_), h_ - l_
        val, _ = integrate.quad(lambda t: (1 + k.tilt[0] * 2 * (t - mid_) / dt_)
                                * np.exp(-s * (t - l_)), l_, h_, epsabs=0, epsrel=1e-13,
                                limit=200)
        acc += w[j] * np.exp(-s * l_) * val / dt_
    assert abs(k.F(s)[0] / acc - 1) <= 1e-10


def test_perron_root_is_the_two_sided_rayleigh_quotient(monkeypatch):
    """k is the two-sided Rayleigh quotient psi^T K0 x0 / psi^T x0 of the
    computed vectors, not the eigensolver's value: with LAPACK's eigenvalue
    perturbed by 1e-11 (relative), k is unchanged to <= 2e-15, the recorded
    k_eigensolver carries the perturbation, rayleigh_vs_eigensolver_rel
    records it, and the criticality defect psi^T (K0/k - I) x0 (long double)
    stays at rounding level. Unperturbed the two agree to <= 1e-13."""
    import scipy.linalg
    nu, de, lam, mom = random_system(3, n=6, k_target=1.37)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family')
    pr = op.perron
    assert pr['rayleigh_vs_eigensolver_rel'] == op.k / pr['k_eigensolver'] - 1.0
    assert abs(pr['rayleigh_vs_eigensolver_rel']) <= 1e-13
    real_eig = scipy.linalg.eig

    def shifted(a, *args, **kw):
        w, *rest = real_eig(a, *args, **kw)
        return (w * (1.0 + 1e-11), *rest)

    with monkeypatch.context() as m:
        m.setattr(scipy.linalg, 'eig', shifted)
        opp = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family')
    pp = opp.perron
    assert abs(pp['k_eigensolver'] / op.k - 1 - 1e-11) <= 1e-14
    assert abs(opp.k / op.k - 1) <= 2e-15
    assert abs(pp['rayleigh_vs_eigensolver_rel'] + 1e-11) <= 1e-14
    k0 = _dense(opp.K0()).astype(np.longdouble) * np.longdouble(opp.k)   # stored K0
    x, y = opp.x0.astype(np.longdouble), opp.psi.astype(np.longdouble)
    defect = float(abs(y @ (k0 @ x) / np.longdouble(opp.k) - y @ x))
    assert defect <= 1e-15


def test_residue_parts_under_normalization_none():
    """normalization 'none' (k_norm = 1, k = 1.37): residue() returns
    psi^T K1 x0 of the unnormalized K1 and its parts on the same scale,
    flight psi^T (sum_i G_i o T_i) x0 and delay sum_f psi^T G_f x0/lambda_f
    (independent values, <= 1e-12), summing to psi^T K1 x0; under 'critical'
    every part is that divided by k."""
    nu, de, lam, mom = random_system(4, n=5, k_target=1.37)
    for grouping in ('blind', 'pooled', 'family'):
        ref = _RefSystem(nu, de, lam, mom, grouping)
        flight = ref.lambda_c() * ref.k
        delay = float(np.sum(ref.beta_op() / ref.lam)) * ref.k
        for norm, scale in (('none', 1.0), ('critical', 1.0 / ref.k)):
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                             normalization=norm)
            res = op.residue()
            assert res['normalization'] == norm
            assert abs(res['flight_part_s'] / (flight * scale) - 1) <= 1e-12, (grouping, norm)
            assert abs(res['delay_part_s'] / (delay * scale) - 1) <= 1e-12, (grouping, norm)
            assert abs((res['flight_part_s'] + res['delay_part_s']) / res['psi_K1_x0_s']
                       - 1) <= 1e-12
            assert abs(res['psi_K1_x0_s'] / ((flight + delay) * scale) - 1) <= 1e-12
