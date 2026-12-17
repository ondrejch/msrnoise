"""TFM-C P8a: WP5 comparability -- the RAPID-comparable scalars, the
RAPID-slow variant and its partial flavors, the identities W1-W5 and the
consistency bound C1, the informative band, the overflow-bin sensitivity,
the ``reporting.wp5`` loader and schema rules and the run_tfm wiring
(msrnoise.tfm.wp5, msrnoise.config, msrnoise.workflows.run_tfm and
tfm_exports).

Card TASK-20261002-02, section "P8 -- WP5 comparability" (planner addendum
2026-10-10; Definitions, Checks on the reported numbers, P8a acceptance
A1-A3, mutants MW1-MW26) and the owner's OQ-P8 answers of 2026-10-11
(OQ-P8-5, not the default: the pooled-matrix k_d is the k_d of record where
it is resolved). Every expected value is derived here, with no msrnoise
call in the derivation:

* **Exact references.** The synthetic systems are built from raw born-type
  production arrays (``p[i][j][d, b]``: production of type i in bin d per
  source neutron by births of born type j in bin b; i = 0 prompt, i = f a
  delayed family; pooled grouping: born type 0 prompt-born, 1..C
  delayed-born). The references take the data as the operator receives it
  (prompt = nu - sum_f delayed, clipped) and work in exact rationals
  (``fractions.Fraction``, complex numbers as pairs; s = i omega with the
  double omega): birth fractions s_i[d] = sum_{j, b} p[i][j][d, b] / sum p,
  the pooled blocks ``A_pp[d, b] = p[0][0][d, b] / s_0[b]``, ``A_pd[d, b] =
  sum_{j >= 1} p[0][j][d, b] / s_d[b]`` (s_d = sum_f s_f),
  ``G_f^(p)[d, b] = p[f][0][d, b] / s_0[b]``, ``G_f^(d)[d, b] = sum_{j >= 1}
  p[f][j][d, b] / s_d[b]``. With every column active, ``K0 s = (sum p) s``,
  so the Perron root of K0 is k = sum p exactly and x0 = s on the states;
  psi is the exact left null vector of K0 - k I (psi^T x0 = 1).
* **One bin (2 states).** k = (a_pp + a_dd + sqrt((a_pp - a_dd)^2 + 4 a_pd
  a_dp))/2 (equal to sum p), k_p = a_pp, k_d = a_pd, l_eff = T_0 (the
  type-0 element mean), x0 ~ (a_pd, k - a_pp), psi ~ (a_dp, k - a_pp),
  beta^op = (k - a_pp)/(2k - a_pp - a_dd), so beta_prompt_method/beta^op =
  2 - (a_pp + a_dd)/k (C1). RAPID-slow: K_slow(s) = (1/k) [[a_pp f, a_pd],
  [sum_f H_f g_fp f, sum_f H_f g_fd]], f = 1/(1 + s l_eff), H_f = lambda_f /
  (lambda_f + s), solved by the explicit 2 x 2 inverse for the source mode
  (q = (1, 0)) and the nu mode (q = (x_p, sum_f H_f (g_fp x_p + g_fd
  x_d)/k), direct term 1 on production), births = sum z, production = R z
  (+ direct), R = ((a_pp + sum g_fp) f, a_pd + sum g_fd)/k. Its declared
  Lambda_c = l_eff (1 - beta^op) (W3c), K1 and residue.
* **Two bins (4 states), asymmetric.** k_p, k_d and the Perron vectors P,
  P* of the 2 x 2 blocks in closed form; l_eff (R-a) = P*^T (A_pp o T_0) P /
  P*^T A_pp P, R-b = k_p l_eff, R-c = P*^T T_0 P / P*^T P (outside the T_0
  range: MW5 breaks W2), Lambda_c^op = psi^T (sum_i G_i o T_i) x0 / k with
  distinct delayed means (MW7); every flavor's K[omega, det, mode] by exact
  Gaussian elimination of (I - K_flavor(s)) z = q.
* **Flavors.** rapid_slow_prompt_only equals the primary (to 1e-13) when
  every element kernel of every type is exponential with one common mean;
  the element/element flavor equals the primary to rounding (not bitwise:
  the split sub-blocks change the summation association); W4 (Lambda_c
  additivity) from the four declared Lambda_c.
* **k_d resolution flag** (PR(v) = (sum v)^2 / sum v^2; resolved when PR(D)
  >= 0.5 PR(P)): a 4-bin system whose delayed-born births produce prompt
  neutrons mostly in one bin (ratio 0.256: unresolved, and resolved under a
  0.05 threshold), a spread one (0.971), and a status-3 system whose
  delayed-born active bins differ from the prompt-born ones (k_d not
  defined; beta^op and beta_p3 differ by 3.8e-4 there, so W3c with beta_p3
  breaks).
* **The informative band**: the strict OD-3 rule on hand-built kernels
  (exactly representable |q| = 1.25 at a gain bound 0.25, phase atan2(1, 1)
  at that bound, a phase-only violation), the headline run anchored at 0.01
  rad/s by value; summarize on replicas whose K are replaced by constructed
  arrays (two replicas with different primaries: a shifted pairing, the
  first replica alone and the PK reference all give other masks).
* **OQ-P8-5**: ``scalars.k_d.of_record`` is the pooled-matrix value exactly
  when the pooled-matrix operator's flag holds; otherwise null with its
  ``of_record_basis`` (no pooled estimate; not defined; not resolved); the
  replica mean, the per-replica values and their flags beside it.
* **Overflow sensitivity**: tRAPID Eq. (36) midpoint means on our edges,
  the readings O0-O3 and the shares, from the histograms, P*, P and A_pp
  written here; the 1 ms edge located by value (an edge grid where it is
  edge 5, and the TRIGA-like 72-edge grid shifted by one edge).
* **Loader and schema**: the refusals (blind, family, normalization none,
  instantaneous delayed kernel, manufactured source, absorption mode or
  detector, production_kinetics detector, unknown ids, overflow_bin_s not
  increasing, schema shapes), no default key without ``reporting.wp5``,
  physics_sha256 equal with and without it. A2: the committed cases'
  sha256 and physics_sha256 are the values the 1437e08 loader gives
  (pinned; with 1437e08 in the repository also the resolved configs, and a
  P5-style synthetic exports case, against that loader run from a ``git
  archive``).
* **run_tfm** on the P5 synthetic exports case (four TFM-B P3 replicas, the
  P5 test module's builders) with and without ``reporting.wp5``: A3 (every
  non-``wp5_`` array bitwise, the manifests equal once the card's G4 keys
  and ``reporting.wp5`` are removed, the candidates equal), C3 (the
  record's k, beta^op, beta_p3, Lambda_c^op and Lambda_TFM_p3 per replica
  bitwise the manifest's primary operators), the pooled scalars from the
  pooled-matrix operator (the statistics record's pooled k, beta^op and
  Lambda_c^op), OQ-P8-5, the array axes; WP5 solves with a raised backward
  error leave the ``backward_error`` gate bitwise (MW26) and above the
  limit exit 2 with nothing written; a broken identity exits 2 (MW18), on
  the pooled-matrix operator too (on_pooled checks W1 and W2). The
  vs_pk_own spreads are recomputed from wp5_rapid_slow_K and wp5_pk_own_K.
* **run_tfm on a kernel-set case** (R1's shape: a CE kernel set of three on
  the source mesh, so per-kernel operators, the R1 cross mesh with its own
  set, the claim band; CE kernels from the P7b3 test module's builder) with
  and without ``reporting.wp5``: A3, the record's four replica labels, C3,
  the claim-band intersection recomputed, the overflow on the set's binding
  (REV-f661e86-01).
* **The library guard** (38abaf9, REV-2deb7d1-01): every entry point that
  takes a primary refuses a non-pooled, non-critical or instantaneous-delayed
  one with exactly a ValueError (not its TFMDataError or ConfigError
  subclasses), named by the entry and before any work; evaluate_replica
  refuses absorption modes and detectors and production_kinetics detectors
  the same way and accepts every other observable; informative_band refuses
  bounds that are not finite and > 0; each loader refusal with an operator
  counterpart is a ConfigError at load and a ValueError in the library; with
  6027e1c in the repository, valid inputs give bitwise the pre-guard
  results.

CI-runnable: no 00runs/ data, no OpenMC, no h5py. In-process run_tfm runs
git (run_tfm.repo_state): every GIT_* variable is removed for their
duration, and every git process started here gets an environment without
GIT_*.
"""
from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.tfm import wp5
from msrnoise.tfm.compare import band_mask
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm, tfm_exports

from p8a_refine import UNREFINED_SHIM, u2_arrays

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
PRE_P8 = '1437e08'               # master before P8a (merge of cap-p7c2)
LAM = np.array([0.08, 1.2])      # decay constants [1/s] (W3a truncation ~1e-14 at h = 1e-8)
OM = np.logspace(-2.0, 4.0, 13)  # rad/s; OM[0] == 0.01 exactly
OM7 = np.logspace(-2.0, 4.0, 7)
FLAVORS = ('rapid_slow', 'rapid_slow_prompt_only', 'rapid_slow_delayed_only')
K_RTOL = 1e-12                   # solver against the exact references (measured <= 7e-15)
S_RTOL = 1e-13                   # scalars against the closed forms (measured <= 2e-16)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# the P5 test module's synthetic-export builders and loader helpers
P5 = _load('_tfm_c_p5_helpers_for_p8', ROOT / 'tests' / 'test_tfm_c_p5.py')


def _git_env():
    """os.environ without any GIT_* key (every git process started here)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ============================================================ exact rationals

class Q:
    """An exact complex rational (re, im Fractions)."""
    __slots__ = ('re', 'im')

    def __init__(self, re, im=0):
        self.re = re if isinstance(re, Fraction) else Fraction(re)
        self.im = im if isinstance(im, Fraction) else Fraction(im)

    def __add__(self, o):
        o = _q(o)
        return Q(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __sub__(self, o):
        o = _q(o)
        return Q(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return _q(o) - self

    def __mul__(self, o):
        o = _q(o)
        return Q(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _q(o)
        d = o.re * o.re + o.im * o.im
        return Q((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)

    def __rtruediv__(self, o):
        return _q(o) / self

    def nonzero(self):
        return self.re != 0 or self.im != 0

    def c(self):
        return complex(float(self.re), float(self.im))


def _q(x):
    return x if isinstance(x, Q) else Q(x)


def fr(x):
    return Fraction(float(x))


def gauss(m, b):
    """Exact solve of m x = b (Gauss-Jordan on the first nonzero pivot)."""
    n = len(m)
    a = [[_q(m[i][j]) for j in range(n)] + [_q(b[i])] for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if a[r][c].nonzero())
        a[c], a[piv] = a[piv], a[c]
        for r in range(n):
            if r != c and a[r][c].nonzero():
                f = a[r][c] / a[c][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return [a[i][n] / a[i][i] for i in range(n)]


# ============================================================ synthetic systems

def raw_system(p0, pf, t0, tf, scale=1.0):
    """(nu_bt, de_bt, prompt moments, delayed moments, T_0, T_f) from p0[j]
    (prompt production by born type j, (n, n) dest x born) and pf[f][j]
    (family f + 1 by born type j); exponential-form moments (M0 = 1, M1 =
    T, M2 = 2 T^2) with element means t0 (prompt production) and tf[f]."""
    p0 = np.asarray(p0, dtype=float) * scale
    pf = np.asarray(pf, dtype=float) * scale
    c, n = pf.shape[0], p0.shape[1]
    de = np.moveaxis(pf, 0, -1).copy()                       # (T, n, n, C)
    nu = p0 + pf.sum(axis=0)
    t0 = np.asarray(t0, dtype=float) * np.ones((n, n))
    tf = np.asarray(tf, dtype=float).reshape(c, -1, 1) * np.ones((c, n, n)) \
        if np.ndim(tf) == 1 else np.asarray(tf, dtype=float) * np.ones((c, n, n))
    one = np.ones((n, n))
    pm = np.stack([one, t0, 2.0 * t0 * t0])
    dm = np.stack([np.moveaxis(np.broadcast_to(one, (c, n, n)), 0, -1),
                   np.moveaxis(tf, 0, -1), np.moveaxis(2.0 * tf * tf, 0, -1)])
    return {'nu': nu, 'de': de, 'pm': pm, 'dm': dm, 'T0': t0, 'Tf': tf}


def build(sysd, lam=LAM, policy='exponential', **kw):
    mom = tfm.MomentSet(sysd['pm'], sysd['dm'], sysd['pm'] + sysd['dm'].sum(axis=3))
    return tfm.TFMOperator.from_arrays(sysd['nu'], sysd['de'], lam, mom, kernel_policy=policy,
                                       **kw)


# one bin, two families (scale 1.37: k = 1.348 != 1); C1 = 7.3e-5
ONE_P0 = [[[0.97]], [[0.0040]], [[0.0030]]]
ONE_PF = [[[[0.0028]], [[1.5e-5]], [[1.0e-5]]], [[[0.0042]], [[1.2e-5]], [[1.3e-5]]]]
ONE_T0, ONE_TF = 5.5e-5, [8.0e-5, 1.2e-4]
# the same with 3 x the delayed production by delayed-born births: C1 = -1.4e-2
ONE_PF_C1 = [[[[0.0028]], [[4.5e-5]], [[3.0e-5]]], [[[0.0042]], [[3.6e-5]], [[3.9e-5]]]]
# two bins, asymmetric, distinct element means per type
TWO_P0 = [[[0.62, 0.21], [0.17, 0.58]], [[0.0021, 0.0004], [0.0009, 0.0016]],
          [[0.0013, 0.0007], [0.0003, 0.0019]]]
TWO_PF = [[[[0.0011, 0.0005], [0.0003, 0.0012]], [[6e-6, 2e-6], [1e-6, 5e-6]],
           [[4e-6, 1e-6], [3e-6, 4e-6]]],
          [[[0.0018, 0.0002], [0.0006, 0.0015]], [[5e-6, 3e-6], [2e-6, 6e-6]],
           [[7e-6, 1e-6], [2e-6, 3e-6]]]]
TWO_T0 = [[4.0e-5, 6.5e-5], [5.5e-5, 7.0e-5]]
TWO_TF = [[[9e-5, 1.1e-4], [8e-5, 1.3e-4]], [[1.5e-4, 1.2e-4], [1.4e-4, 1.6e-4]]]
LAM1 = np.array([0.08])


def one_bin(pf=ONE_PF, t0=ONE_T0, tf=ONE_TF):
    return raw_system(ONE_P0, pf, t0, tf, scale=1.37)


def two_bin(t0=TWO_T0, tf=TWO_TF):
    return raw_system(TWO_P0, TWO_PF, t0, tf, scale=1.37)


def localized(big, small):
    """4 bins, one family: prompt production by delayed-born births ``small``
    everywhere except ``big`` at (0, 0) (A_pd's Perron vector localizes on
    bin 0 when big >> small)."""
    n = 4
    base = 0.24 + 0.01 * np.arange(n)[:, None] - 0.005 * np.arange(n)[None, :]
    pd = np.full((n, n), small)
    pd[0, 0] = big
    return raw_system([base, pd], [[np.full((n, n), 0.0018), np.full((n, n), 1.2e-5)]],
                      5.5e-5, [9e-5])


def unequal_sets():
    """2 bins, one family, delayed production only into bin 0: the
    delayed-born state of bin 1 is inactive while its births produce
    (status 3), so the prompt-born and delayed-born bin sets differ."""
    return raw_system([[[0.6, 0.25], [0.2, 0.55]], [[0.004, 0.003], [0.002, 0.005]]],
                      [[[[0.0030, 0.0025], [0.0, 0.0]], [[2e-5, 3e-5], [0.0, 0.0]]]],
                      [[5e-5, 6e-5], [5.5e-5, 6.5e-5]], [9e-5])


def modes():
    return [tfm.SourceMode(), tfm.ProductionScalingMode()]


def dets():
    return [tfm.Detector('births'), tfm.Detector('production')]


# ============================================================ references

def blocks(sysd):
    """The pooled blocks of the data as the operator receives them (exact)."""
    nu, de = sysd['nu'], sysd['de']
    c, n = de.shape[3], nu.shape[1]
    prompt = np.clip(nu - de.sum(axis=3), 0.0, None)

    def p(i, j, d, b):
        return fr(prompt[j, d, b]) if i == 0 else fr(de[j, d, b, i - 1])
    row = [[sum(p(i, j, d, b) for j in range(c + 1) for b in range(n)) for d in range(n)]
           for i in range(c + 1)]
    tot = sum(sum(r) for r in row)
    s = [[x / tot for x in r] for r in row]
    sgp = s[0]
    sgd = [sum(s[f][d] for f in range(1, c + 1)) for d in range(n)]
    ip = [d for d in range(n) if sgp[d] > 0]
    idd = [d for d in range(n) if sgd[d] > 0]
    a = {'pp': [[p(0, 0, d, b) / sgp[b] for b in ip] for d in ip],
         'pd': [[sum(p(0, j, d, b) for j in range(1, c + 1)) / sgd[b] for b in idd] for d in ip],
         'dp_f': [[[p(f, 0, d, b) / sgp[b] for b in ip] for d in idd] for f in range(1, c + 1)],
         'dd_f': [[[sum(p(f, j, d, b) for j in range(1, c + 1)) / sgd[b] for b in idd]
                   for d in idd] for f in range(1, c + 1)]}
    a['dp'] = [[sum(a['dp_f'][f][r][q] for f in range(c)) for q in range(len(ip))]
               for r in range(len(idd))]
    a['dd'] = [[sum(a['dd_f'][f][r][q] for f in range(c)) for q in range(len(idd))]
               for r in range(len(idd))]
    a.update(tot=tot, sgp=sgp, sgd=sgd, ip=ip, idd=idd, C=c, n=n)
    return a


def k0_dense(a):
    npn, nd = len(a['ip']), len(a['idd'])
    k = [[Fraction(0)] * (npn + nd) for _ in range(npn + nd)]
    for r in range(npn):
        for q in range(npn):
            k[r][q] = a['pp'][r][q]
        for q in range(nd):
            k[r][npn + q] = a['pd'][r][q]
    for r in range(nd):
        for q in range(npn):
            k[npn + r][q] = a['dp'][r][q]
        for q in range(nd):
            k[npn + r][npn + q] = a['dd'][r][q]
    return k


def exact_pair(a):
    """k = sum p, x0 = s on the states, psi (psi^T x0 = 1), exact (every
    column active)."""
    k0 = k0_dense(a)
    n = len(k0)
    k = a['tot']
    x0 = [a['sgp'][d] for d in a['ip']] + [a['sgd'][d] for d in a['idd']]
    mt = [[k0[q][r] - (k if r == q else 0) for q in range(n)] for r in range(n)]
    sol = gauss([row[:-1] for row in mt[:-1]], [-row[-1] for row in mt[:-1]])
    psi = [x.re for x in sol] + [Fraction(1)]
    nrm = sum(u * v for u, v in zip(psi, x0))
    return k0, k, x0, [u / nrm for u in psi]


def element_means(sysd):
    """T_i[d, b] per production type (exponential: M1/M0 as the kernel reads it)."""
    out = [sysd['pm'][1] / sysd['pm'][0]]
    for f in range(sysd['dm'].shape[3]):
        out.append(sysd['dm'][1, ..., f] / sysd['dm'][0, ..., f])
    return out


def ref_K(sysd, l_eff, omega, flavor, lam=LAM):
    """K[omega, (births, production), (source, nu)] of a flavor, exact: per
    column born group F = 'slow' (1/(1 + s l), 1), 'prompt_only'
    (1/(1 + s l), element), 'delayed_only' (element, 1), 'primary' (element,
    element); element kernels exponential with the element means."""
    a = blocks(sysd)
    tel = element_means(sysd)
    k0, k, x0, psi = exact_pair(a)
    npn, nd, c = len(a['ip']), len(a['idd']), a['C']
    n = npn + nd
    bins = a['ip'] + a['idd']
    lamf = [fr(x) for x in lam]
    l = fr(l_eff) if l_eff is not None else None
    out = np.empty((len(omega), 2, 2), dtype=complex)
    for wi, om in enumerate(omega):
        s = Q(0, fr(om))
        h = [Q(x) / (Q(x) + s) for x in lamf]
        fexp = Q(1) / (Q(1) + s * l) if l is not None else None

        def fel(i, r, q):
            return Q(1) / (Q(1) + s * fr(tel[i][bins[r], bins[q]]))

        def F(i, r, q):
            prompt_col = q < npn
            if flavor == 'slow':
                return fexp if prompt_col else Q(1)
            if flavor == 'prompt_only':
                return fexp if prompt_col else fel(i, r, q)
            if flavor == 'delayed_only':
                return fel(i, r, q) if prompt_col else Q(1)
            return fel(i, r, q)
        kmat = [[Q(0)] * n for _ in range(n)]
        row = [Q(0)] * n
        for r in range(n):
            for q in range(n):
                if r < npn:
                    terms = [(0, k0[r][q], Q(1))]
                else:
                    terms = [(f + 1, a['dp_f'][f][r - npn][q] if q < npn
                              else a['dd_f'][f][r - npn][q - npn], h[f]) for f in range(c)]
                for i, g, hh in terms:
                    if g == 0:
                        continue
                    v = F(i, r, q) * g / k
                    kmat[r][q] = kmat[r][q] + hh * v
                    row[q] = row[q] + v
        a_mat = [[(Q(1) if r == q else Q(0)) - kmat[r][q] for q in range(n)] for r in range(n)]
        xp = sum(x0[:npn])
        q_src = [Q(x0[r] / xp) if r < npn else Q(0) for r in range(n)]
        q_nu = [Q(x0[r]) for r in range(npn)]
        for r in range(nd):
            acc = Q(0)
            for f in range(c):
                gx = sum(a['dp_f'][f][r][q] * x0[q] for q in range(npn)) + \
                    sum(a['dd_f'][f][r][q] * x0[npn + q] for q in range(nd))
                acc = acc + h[f] * gx / k
            q_nu.append(acc)
        for mi, (qv, direct) in enumerate(((q_src, 0), (q_nu, 1))):
            z = gauss(a_mat, qv)
            out[wi, 0, mi] = sum(z, Q(0)).c()
            out[wi, 1, mi] = (sum((row[q] * z[q] for q in range(n)), Q(0)) + direct).c()
    return out


def one_bin_slow_K(sysd, omega, lam=LAM):
    """rapid_slow on one bin by the explicit 2 x 2 inverse (exact; module
    docstring), l_eff = T_0."""
    a = blocks(sysd)
    app, apd = a['pp'][0][0], a['pd'][0][0]
    gp = [a['dp_f'][f][0][0] for f in range(a['C'])]
    gd = [a['dd_f'][f][0][0] for f in range(a['C'])]
    k = a['tot']
    xp, xd = apd / (apd + k - app), (k - app) / (apd + k - app)
    l = fr(element_means(sysd)[0][0, 0])
    out = np.empty((len(omega), 2, 2), dtype=complex)
    for wi, om in enumerate(omega):
        s = Q(0, fr(om))
        f = Q(1) / (Q(1) + s * l)
        h = [Q(fr(x)) / (Q(fr(x)) + s) for x in lam]
        k11 = f * app / k
        k12 = Q(apd / k)
        k21 = sum((hh * f * g / k for hh, g in zip(h, gp)), Q(0))
        k22 = sum((hh * g / k for hh, g in zip(h, gd)), Q(0))
        m11, m12, m21, m22 = Q(1) - k11, Q(0) - k12, Q(0) - k21, Q(1) - k22
        det = m11 * m22 - m12 * m21
        inv = ((m22 / det, (Q(0) - m12) / det), ((Q(0) - m21) / det, m11 / det))
        r_p = f * (app + sum(gp)) / k
        r_d = Q((apd + sum(gd)) / k)
        q_nu = (Q(xp), sum((hh * (gpf * xp + gdf * xd) / k
                            for hh, gpf, gdf in zip(h, gp, gd)), Q(0)))
        for mi, (q, direct) in enumerate((((Q(1), Q(0)), 0), (q_nu, 1))):
            zp = inv[0][0] * q[0] + inv[0][1] * q[1]
            zd = inv[1][0] * q[0] + inv[1][1] * q[1]
            out[wi, 0, mi] = (zp + zd).c()
            out[wi, 1, mi] = (r_p * zp + r_d * zd + direct).c()
    return out


def lambda_c_exact(sysd, l_eff, flavor):
    """Declared Lambda_c = psi^T (sum_i G_i o T_i^flavor) x0 / k, exact: T on
    prompt-born columns l_eff (slow, prompt_only) or the element means, on
    delayed-born columns 0 (slow, delayed_only) or the element means."""
    a = blocks(sysd)
    tel = element_means(sysd)
    k0, k, x0, psi = exact_pair(a)
    npn, nd = len(a['ip']), len(a['idd'])
    bins = a['ip'] + a['idd']
    l = fr(l_eff) if l_eff is not None else None
    tot = Fraction(0)
    for r in range(npn + nd):
        for q in range(npn + nd):
            prompt_col = q < npn
            if r < npn:
                terms = [(0, k0[r][q])]
            else:
                terms = [(f + 1, a['dp_f'][f][r - npn][q] if prompt_col
                          else a['dd_f'][f][r - npn][q - npn]) for f in range(a['C'])]
            for i, g in terms:
                el = fr(tel[i][bins[r], bins[q]])
                if flavor == 'slow':
                    t = l if prompt_col else Fraction(0)
                elif flavor == 'prompt_only':
                    t = l if prompt_col else el
                elif flavor == 'delayed_only':
                    t = el if prompt_col else Fraction(0)
                else:
                    t = el
                tot += psi[r] * g * t * x0[q]
    return float(tot / k)


def perron2(m):
    """Perron root, right and left vectors of a positive 2 x 2."""
    a, b, c, d = (float(m[0][0]), float(m[0][1]), float(m[1][0]), float(m[1][1]))
    lam = (a + d + math.sqrt((a - d) ** 2 + 4.0 * b * c)) / 2.0
    return lam, np.array([b, lam - a]), np.array([c, lam - a])


def pr(v):
    v = np.abs(np.real(np.asarray(v)))
    return float(v.sum() ** 2 / (v * v).sum())


def close(got, want, rtol=S_RTOL):
    return abs(got - want) <= rtol * abs(want)


def k_rel(got, ref):
    """Pointwise max |got - ref| / |ref| (abs denominators)."""
    return float(np.max(np.abs(np.asarray(got) - ref) / np.abs(ref)))


# ============================================================ A. scalars

def test_one_bin_scalars_against_the_closed_forms():
    """1 bin: k = (a_pp + a_dd + sqrt((a_pp - a_dd)^2 + 4 a_pd a_dp))/2 =
    sum p (k = 1.348, far from 1), k_p = a_pp, k_d = a_pd (not a_dp, a_dd),
    l_eff = T_0 in all three readings, beta_prompt_method = 1 - a_pp/k,
    beta^op = (k - a_pp)/(2k - a_pp - a_dd), Lambda_eff = l_eff/k_p (not
    /k), alpha = -beta_pm/Lambda_eff < 0, the 'beside' values in our
    conventions; W1 to rounding, W2 and C1 hold (7.3e-5 against 1e-3)."""
    sysd = one_bin()
    op = build(sysd)
    a = blocks(sysd)
    app, apd, adp, add = (a[x][0][0] for x in ('pp', 'pd', 'dp', 'dd'))
    k = a['tot']
    fa = [float(x) for x in (app, apd, adp, add)]
    k_cf = (fa[0] + fa[3] + math.sqrt((fa[0] - fa[3]) ** 2 + 4.0 * fa[1] * fa[2])) / 2.0
    assert close(k_cf, float(k), 1e-15) and close(op.k, float(k))
    assert abs(float(k) - 1.0) > 0.3
    sc = wp5.rapid_scalars(op)
    s = sc['scalars']
    t0 = float(sysd['T0'][0, 0])
    beta_pm = float(1 - app / k)
    beta_op = float((k - app) / (2 * k - app - add))
    lam_c = lambda_c_exact(sysd, None, 'primary')
    assert s['k'] == op.k
    assert close(s['k_p'], float(app)) and close(s['k_d'], float(apd))
    assert not close(s['k_d'], float(adp), 1e-3) and not close(s['k_d'], float(add), 1e-3)
    assert close(s['k_d_prompt_shape'], float(apd))
    assert close(s['l_eff_s'], t0)
    assert close(s['l_eff_eq20_production_weighted_s'], float(app) * t0)
    assert close(s['l_eff_eq37_as_printed_s'], t0)
    assert abs(s['beta_prompt_method'] - beta_pm) <= 1e-15
    assert abs(s['beta_op'] - beta_op) <= 1e-15
    assert close(s['Lambda_c_op_s'], lam_c)
    assert close(s['Lambda_eff_rapid_s'], t0 / float(app))
    assert close(s['Lambda_c_op_over_k_s'], lam_c / float(k))
    assert close(s['Lambda_c_op_over_k_p_s'], lam_c / float(app))
    assert s['alpha_rapid_per_s'] < 0 and close(s['alpha_rapid_per_s'],
                                                -beta_pm * float(app) / t0, 1e-12)
    assert close(s['alpha_op_per_s'], -beta_op * float(k) / lam_c, 1e-12)
    assert close(s['alpha_pk_per_s'], -beta_op / lam_c, 1e-12)
    assert close(s['k_over_k_p'], float(k / app))
    assert abs(s['k_over_k_p_times_one_minus_beta_op_minus_1']
               - float(k / app * (1 - Fraction(beta_op)) - 1)) <= 1e-14
    c1 = float(2 - (app + add) / k) - 1.0
    assert abs(s['beta_prompt_method_over_beta_op_minus_1'] - c1) <= 1e-13
    assert close(s['k_d_over_k_p'], float(apd / app)) and close(s['l_eff_over_Lambda_c_op'],
                                                                t0 / lam_c)
    assert s['k_combined_ifp'] is None and s['beta_ifp'] is None and s['alpha_ifp_per_s'] is None
    w1 = sc['identities']['W1']
    assert w1['holds'] and abs(w1['value']) <= 1e-14 and w1['limit'] == 1e-12
    assert sc['identities']['W2']['holds'] and all(sc['identities']['W2']['checks'].values())
    c1r = sc['consistency']['C1']
    assert 5e-5 < abs(c1) < 1e-4 and c1r['holds'] and c1r['limit'] == 1e-3
    assert abs(c1r['value'] - c1) <= 1e-13
    kd = sc['k_d_resolution']
    assert kd['defined'] and kd['resolved'] and close(kd['participation_ratio_P'], 1.0, 1e-15)
    assert sc['state_sets'] == {'n_prompt_born': 1, 'n_delayed_born': 1, 'equal_bin_sets': True}


def test_c1_is_recorded_not_raised_when_violated():
    """1 bin with 3 x the delayed production of delayed-born births:
    beta_pm/beta^op - 1 = 1 - (a_pp + a_dd)/k = -1.4e-2, 14 times the C1
    bound: C1 recorded with holds false, nothing raised (a consistency bound,
    not an identity)."""
    sysd = one_bin(pf=ONE_PF_C1)
    a = blocks(sysd)
    c1 = float(1 - (a['pp'][0][0] + a['dd'][0][0]) / a['tot'])
    assert 1e-2 < abs(c1) < 2e-2, c1
    sc = wp5.rapid_scalars(build(sysd))
    assert sc['consistency']['C1']['holds'] is False
    assert abs(sc['consistency']['C1']['value'] - c1) <= 1e-13
    assert not wp5.broken_identities(sc['identities'])


def test_two_bin_scalars_against_the_closed_forms():
    """2 bins, asymmetric, distinct element means: k_p, k_d and P, P* in
    closed form; l_eff = P*^T (A_pp o T_0) P / P*^T A_pp P (R-a), R-b =
    k_p l_eff, R-c = P*^T T_0 P / P*^T P outside the T_0 range (so l_eff as
    printed breaks W2, MW5); l_eff differs from Lambda_c^op (MW7) and from
    the (psi, x0)-weighted mean (MW6) by far more than rounding."""
    sysd = two_bin()
    op = build(sysd)
    a = blocks(sysd)
    app = np.array(a['pp'], dtype=float)
    apd = np.array(a['pd'], dtype=float)
    k_p, p, ps = perron2(a['pp'])
    k_d, dvec, _ = perron2(a['pd'])
    t0 = sysd['T0']
    l_eff = float(ps @ (app * t0) @ p / (ps @ app @ p))
    r_b = float(ps @ (app * t0) @ p / (ps @ p))
    r_c = float(ps @ t0 @ p / (ps @ p))
    kps = float(ps @ apd @ p / (ps @ p))
    _, k, x0, psi = exact_pair(a)
    x0f, psif = np.array([float(x) for x in x0]), np.array([float(x) for x in psi])
    l_psi = float(psif[:2] @ (app * t0) @ x0f[:2] / (psif[:2] @ app @ x0f[:2]))
    lam_c = lambda_c_exact(sysd, None, 'primary')
    sc = wp5.rapid_scalars(op)
    s = sc['scalars']
    assert close(s['k'], float(k)) and close(s['k_p'], k_p) and close(s['k_d'], k_d)
    assert close(s['l_eff_s'], l_eff) and close(s['l_eff_eq20_production_weighted_s'], r_b)
    assert close(s['l_eff_eq37_as_printed_s'], r_c) and close(s['k_d_prompt_shape'], kps)
    assert abs(s['beta_prompt_method'] - (1.0 - k_p / float(k))) <= 1e-15
    assert close(s['Lambda_eff_rapid_s'], l_eff / k_p) and close(s['Lambda_c_op_s'], lam_c)
    assert close(s['alpha_rapid_per_s'], -(1.0 - k_p / float(k)) * k_p / l_eff, 1e-12)
    # the readings and the mutants' values are far apart
    assert r_c > t0.max() * 1.5 and t0.min() < l_eff < t0.max()
    assert abs(l_eff / lam_c - 1) > 5e-3 and abs(l_eff / l_psi - 1) > 1e-5
    assert sc['identities']['W2']['T0_range_s'] == [float(t0.min()), float(t0.max())]
    assert sc['identities']['W2']['holds'] and abs(sc['identities']['W1']['value']) <= 1e-14
    # participation ratios of the Perron vectors
    kd = sc['k_d_resolution']
    assert close(kd['participation_ratio_P'], pr(p)) and close(kd['participation_ratio_D'],
                                                              pr(dvec))
    assert kd['resolved'] is (pr(dvec) >= 0.5 * pr(p))


def test_w1_ties_the_blocks_to_k_and_operator_blocks_are_k0():
    """operator_blocks are the exact K0 blocks (A_pd not transposed: the 2-bin
    A_pd is asymmetric); the Schur complement of the delayed-born block has
    Perron root k: a transposed A_pd gives a root off k by far more than the
    W1 limit (computed here), so W1 would break."""
    sysd = two_bin()
    op = build(sysd)
    a = blocks(sysd)
    blk = wp5.operator_blocks(op)
    for key in ('pp', 'pd', 'dp', 'dd'):
        want = np.array(a[key], dtype=float)
        assert np.max(np.abs(blk[f'A_{key}'] - want)) <= 1e-15 * np.abs(want).max(), key
    apd = np.array(a['pd'], dtype=float)
    assert abs(apd[0, 1] - apd[1, 0]) > 0.02 * abs(apd).max()
    k = op.k

    def schur(pd):
        m = blk['A_pp'] + pd @ np.linalg.solve(k * np.eye(2) - blk['A_dd'], blk['A_dp'])
        return float(np.max(np.linalg.eigvals(m).real))
    assert abs(schur(apd) / k - 1) <= 1e-14
    assert abs(schur(apd.T) / k - 1) > 1e-6
    w1 = wp5.rapid_scalars(op)['identities']['W1']
    assert abs(w1['rho_schur'] / k - 1) <= 1e-14 and w1['k'] == k


def test_k_d_resolution_flag_on_localized_and_spread_systems():
    """PR(v) = (sum v)^2 / sum v^2 (uniform v of length n: n). 4 bins: a
    localized A_pd (PR ratio 0.256: unresolved; 5 x above a 0.05 threshold,
    MW25) and a spread one (0.971: resolved); the ratios from numpy's
    eigenvectors."""
    assert wp5.participation_ratio(np.ones(5)) == 5.0
    assert wp5.participation_ratio([1.0, 0.0, 0.0]) == 1.0
    assert wp5.K_D_RESOLUTION_RATIO == 0.5
    for (big, small), want in (((0.006, 2e-5), False), ((0.0012, 5e-4), True)):
        sysd = localized(big, small)
        a = blocks(sysd)
        apd = np.array(a['pd'], dtype=float)
        app = np.array(a['pp'], dtype=float)
        w, v = np.linalg.eig(apd)
        dvec = v[:, np.argmax(w.real)]
        w2, v2 = np.linalg.eig(app)
        pvec = v2[:, np.argmax(w2.real)]
        ratio = pr(dvec) / pr(pvec)
        kd = wp5.rapid_scalars(build(sysd, LAM1))['k_d_resolution']
        assert close(kd['ratio'], ratio, 1e-12)
        assert kd['resolved'] is want
        if not want:
            assert 0.2 < ratio < 0.3
        else:
            assert ratio > 0.9


def test_k_d_not_defined_on_unequal_bin_sets():
    """Status-3 system (the delayed-born state of bin 1 inactive): k_d and its
    prompt-shape companion are not defined (None, defined False, resolved
    None, with the note); W1 and W2 still hold (A_pd rectangular)."""
    op = build(unequal_sets(), LAM1)
    assert [list(i) for i in op.idx] == [[0, 1], [0]] and (op.status == 3).any()
    sc = wp5.rapid_scalars(op)
    s, kd = sc['scalars'], sc['k_d_resolution']
    assert s['k_d'] is None and s['k_d_prompt_shape'] is None and s['k_d_over_k_p'] is None
    assert kd['defined'] is False and kd['resolved'] is None and 'not defined' in kd['note']
    assert sc['state_sets']['equal_bin_sets'] is False
    assert sc['identities']['W2']['checks']['k_d_positive'] is None
    assert sc['identities']['W1']['holds'] and sc['identities']['W2']['holds']


def test_ifp_values_beside_and_beta_prompt_method_uses_the_operator_k(monkeypatch):
    """A stubbed IFP record (k_combined 1.01, beta_IFP 0.0071, Lambda_IFP
    5.2e-5 s) is reported beside ours; beta_prompt_method stays 1 - k_p/k
    with the operator's k (MW19: not k_combined), alpha_ifp = -beta/Lambda."""
    class Stub:
        record = {'beta_IFP': 0.0071, 'Lambda_IFP_s': 5.2e-5, 'k_combined': 1.01}
    seen = []
    monkeypatch.setattr(wp5, 'pk_parameters_ifp', lambda ds: seen.append(ds) or Stub())
    sysd = one_bin()
    a = blocks(sysd)
    ds = object()
    s = wp5.rapid_scalars(build(sysd), ds)['scalars']
    assert seen == [ds]
    assert s['k_combined_ifp'] == 1.01 and s['beta_ifp'] == 0.0071 and s['Lambda_ifp_s'] == 5.2e-5
    assert s['alpha_ifp_per_s'] == -0.0071 / 5.2e-5
    assert abs(s['beta_prompt_method'] - float(1 - a['pp'][0][0] / a['tot'])) <= 1e-15


def test_scalars_refuse_non_pooled_and_derived_operators():
    """WP5 needs the pooled grouping and a primary: family and blind
    operators, a derived operator, bad flavor forms and l_eff are refused."""
    sysd = one_bin()
    for g in ('family', 'blind'):
        op = build(sysd, grouping=g)
        with pytest.raises(ValueError, match='pooled'):
            wp5.rapid_scalars(op)
        with pytest.raises(ValueError, match='pooled'):
            wp5.rapid_slow_operator(op, 1e-4)
    op = build(sysd)
    slow = wp5.rapid_slow_operator(op)
    for fn in (lambda: wp5.rapid_scalars(slow), lambda: wp5.rapid_slow_operator(slow),
               lambda: wp5.overflow_sensitivity(slow, None, [1e-3, 1.0])):
        with pytest.raises(ValueError, match='primary'):
            fn()
    with pytest.raises(TypeError):
        wp5.RapidSlowOperator()
    with pytest.raises(ValueError):
        wp5.rapid_slow_operator(op, prompt_born='instantaneous')
    with pytest.raises(ValueError):
        wp5.rapid_slow_operator(op, delayed_born='exponential')
    for bad in (0.0, -1e-5, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            wp5.rapid_slow_operator(op, bad)


def test_operator_blocks_refuse_above_the_dense_limit(monkeypatch):
    monkeypatch.setattr(wp5, 'K0_DENSE_MAX', 1)
    with pytest.raises(TFMDataError, match='dense'):
        wp5.operator_blocks(build(one_bin()))


# ============================================================ B. the RAPID-slow K

def test_one_bin_rapid_slow_by_the_explicit_inverse():
    """rapid_slow on one bin (prompt-born columns 1/(1 + s l_eff) for every
    production type, delayed-born columns 1; production at the fission
    instant through F^(h)) against the explicit 2 x 2 inverse, source and nu
    modes, births and production (MW8, MW9, MW12, MI1, MI3, MI18); the
    general exact solver agrees."""
    sysd = one_bin()
    op = build(sysd)
    slow = wp5.rapid_slow_operator(op)
    assert slow.l_eff == wp5.rapid_scalars(op)['scalars']['l_eff_s']
    assert close(slow.l_eff, float(sysd['T0'][0, 0]))
    ref = one_bin_slow_K(sysd, OM)
    assert k_rel(ref_K(sysd, sysd['T0'][0, 0], OM, 'slow'), ref) <= 1e-15
    got = tfm.solve(slow, OM, modes(), dets())
    assert k_rel(got.K, ref) <= K_RTOL
    assert got.backward_error.max() <= 1e-12


@pytest.mark.parametrize('flavor', ['slow', 'prompt_only', 'delayed_only', 'primary'])
def test_two_bin_flavors_against_the_exact_solve(flavor):
    """2 bins: every flavor's K (source and nu modes; births and production)
    against exact Gaussian elimination of (I - K_flavor(s)) z = q with
    l_eff from the closed form (MW6, MW7 through the default l_eff)."""
    sysd = two_bin()
    op = build(sysd)
    a = blocks(sysd)
    k_p, p, ps = perron2(a['pp'])
    app = np.array(a['pp'], dtype=float)
    l_eff = float(ps @ (app * sysd['T0']) @ p / (ps @ app @ p))
    ref = ref_K(sysd, l_eff, OM7, flavor)
    if flavor == 'primary':
        target = op
    else:
        name = {'slow': 'rapid_slow', 'prompt_only': 'rapid_slow_prompt_only',
                'delayed_only': 'rapid_slow_delayed_only'}[flavor]
        forms = wp5.RAPID_SLOW_FLAVORS[name]
        target = wp5.rapid_slow_operator(op, **forms)
        if forms['prompt_born'] == 'exponential':
            assert close(target.l_eff, l_eff)
    assert k_rel(tfm.solve(target, OM7, modes(), dets()).K, ref) <= K_RTOL


def test_flavor_definitions():
    assert wp5.RAPID_SLOW_FLAVORS == {
        'rapid_slow': {'prompt_born': 'exponential', 'delayed_born': 'instantaneous'},
        'rapid_slow_prompt_only': {'prompt_born': 'exponential', 'delayed_born': 'element'},
        'rapid_slow_delayed_only': {'prompt_born': 'element', 'delayed_born': 'instantaneous'}}
    op = build(one_bin())
    for name, forms in wp5.RAPID_SLOW_FLAVORS.items():
        slow = wp5.rapid_slow_operator(op, **forms)
        assert slow.flavor == name and slow.describe_variant()['flavor'] == name
        assert slow.record()['wp5']['flavor'] == name
    assert wp5.rapid_slow_operator(op, prompt_born='element',
                                   delayed_born='element').flavor == 'custom'


@pytest.mark.parametrize('which', ['one', 'two'])
def test_prompt_only_equals_the_primary_with_one_common_exponential_mean(which):
    """Every element kernel of every production type exponential with one
    common mean T: l_eff = T and rapid_slow_prompt_only reproduces the
    primary to 1e-13 (per point, abs-max denominator); the full rapid_slow
    does not (delayed-born columns instantaneous)."""
    t = 6.1e-5
    sysd = one_bin(t0=t, tf=[t, t]) if which == 'one' else two_bin(t0=t, tf=[t, t])
    op = build(sysd)
    assert close(wp5.rapid_scalars(op)['scalars']['l_eff_s'], t)
    kp = tfm.solve(op, OM, modes(), dets()).K
    ko = tfm.solve(wp5.rapid_slow_operator(op, delayed_born='element'), OM, modes(), dets()).K
    den = np.abs(kp).max(axis=(1, 2))
    assert float(np.max(np.abs(ko - kp).max(axis=(1, 2)) / den)) <= 1e-13
    ks = tfm.solve(wp5.rapid_slow_operator(op), OM, modes(), dets()).K
    assert float(np.max(np.abs(ks - kp).max(axis=(1, 2)) / den)) > 1e-6


@pytest.mark.parametrize('policy', ['exponential', 'two_moment'])
def test_element_element_flavor_equals_the_primary_to_rounding(policy):
    """The derived operator with the primary's element kernels on both born
    groups equals the primary to rounding (not bitwise: the split sub-blocks
    change the bincount association; MI2, MI21), on distinct element kernels
    (two_moment: H2 at c2 = 1)."""
    op = build(two_bin(), policy=policy)
    kp = tfm.solve(op, OM, modes(), dets()).K
    ee = wp5.rapid_slow_operator(op, prompt_born='element', delayed_born='element')
    ke = tfm.solve(ee, OM, modes(), dets()).K
    den = np.abs(kp).max(axis=(1, 2))
    assert float(np.max(np.abs(ke - kp).max(axis=(1, 2)) / den)) <= 1e-13
    assert ee.parameters()['operator']['Lambda_c_s'] == pytest.approx(
        op.parameters()['operator']['Lambda_c_s'], rel=1e-14)


def test_declared_parameters_k1_and_residue_of_the_slow_operator():
    """The derived operator's declared values (1 bin, exact): Lambda_c =
    l_eff (1 - beta^op) (W3c), beta^op the primary's bitwise (G_x0 shared),
    K1 = (1/k) [[a_pp l, 0], [sum_f g_fp (l + 1/lambda_f), sum_f
    g_fd/lambda_f]], residue = flight + delay with delay sum_f
    beta_f/lambda_f."""
    sysd = one_bin()
    op = build(sysd)
    slow = wp5.rapid_slow_operator(op)
    a = blocks(sysd)
    k = a['tot']
    l = fr(slow.l_eff)
    lamf = [fr(x) for x in LAM]
    beta_op = (k - a['pp'][0][0]) / (2 * k - a['pp'][0][0] - a['dd'][0][0])
    po, ps = op.parameters()['operator'], slow.parameters()['operator']
    assert ps['beta'] == po['beta'] and ps['beta_by_family'] == po['beta_by_family']
    assert close(ps['Lambda_c_s'], float(l * (1 - beta_op)))
    assert close(ps['Lambda_c_s'], lambda_c_exact(sysd, slow.l_eff, 'slow'))
    k1 = np.asarray(slow.K1())
    want = [[a['pp'][0][0] * l / k, Fraction(0)],
            [sum(a['dp_f'][f][0][0] * (l + 1 / lamf[f]) for f in range(2)) / k,
             sum(a['dd_f'][f][0][0] / lamf[f] for f in range(2)) / k]]
    for r in range(2):
        for q in range(2):
            w = float(want[r][q])
            assert abs(k1[r, q] - w) <= 1e-14 * max(abs(w), np.abs(k1).max() * 1e-3), (r, q)
    res = slow.residue()
    assert close(res['flight_part_s'], ps['Lambda_c_s'], 1e-14)
    assert close(res['delay_part_s'], float(sum(Fraction(b) / lf for b, lf in
                                                zip(po['beta_by_family'], lamf))), 1e-13)
    assert close(res['psi_K1_x0_s'], res['flight_part_s'] + res['delay_part_s'], 1e-13)


def test_the_slow_operator_shares_the_primary_and_never_modifies_it():
    """k, x0, psi, A0 and K0n are the primary's objects (MW13); G_x0 is the
    primary's bitwise, per production type (MI3); the derived operator has
    its own evaluation caches (MW10) and no absorption data (MI24); after
    deriving every flavor, solving them, evaluating them at the primary's
    cached s and running evaluate_replica, the primary's K, solve, records,
    blocks, kernel objects and evaluation cache are bitwise as before and as
    an untouched twin's (MW11)."""
    sysd = two_bin()
    op, twin = build(sysd), build(sysd)
    s0 = 0.37j
    k_s0 = op.K(s0).copy()
    cache0 = {key: v.copy() for key, v in op._eval_cache.items()}
    assert op._eval_s == s0
    blocks0 = [(b.i, b.rows.tobytes(), b.cols.tobytes(), b.vals.tobytes(), b.kidx.tobytes(),
                b.elem.tobytes(), b.uelem.tobytes(), b.flat.tobytes(), id(b.kernel))
               for b in op.blocks]
    par0 = json.dumps(op.parameters(), sort_keys=True)
    rec0 = json.dumps(op.record(), sort_keys=True, default=str)
    gx0 = [g.tobytes() for g in op.G_x0()]
    slows = [wp5.rapid_slow_operator(op, **f) for f in wp5.RAPID_SLOW_FLAVORS.values()]
    for slow in slows:
        assert slow.k is op.k and slow.x0 is op.x0 and slow.psi is op.psi
        assert slow._A0 is op._A0 and slow._K0n is op._K0n
        assert slow._eval_cache is not op._eval_cache and slow.blocks is not op.blocks
        assert [g.tobytes() for g in slow.G_x0()] == gx0 and len(slow.G_x0()) == 3
        assert slow.absorption is None
        slow.K(s0)
        tfm.solve(slow, OM7, modes(), dets())
    assert op._eval_s == s0 and set(op._eval_cache) == set(cache0)
    assert all(op._eval_cache[key].tobytes() == v.tobytes() for key, v in cache0.items())
    wp5.evaluate_replica(op, OM7, modes(), dets())
    assert op.K(s0).tobytes() == k_s0.tobytes() == twin.K(s0).tobytes()
    assert [(b.i, b.rows.tobytes(), b.cols.tobytes(), b.vals.tobytes(), b.kidx.tobytes(),
             b.elem.tobytes(), b.uelem.tobytes(), b.flat.tobytes(), id(b.kernel))
            for b in op.blocks] == blocks0
    assert json.dumps(op.parameters(), sort_keys=True) == par0
    assert json.dumps(op.record(), sort_keys=True, default=str) == rec0
    ra, rb = tfm.solve(op, OM7, modes(), dets()), tfm.solve(twin, OM7, modes(), dets())
    assert ra.K.tobytes() == rb.K.tobytes()
    assert ra.backward_error.tobytes() == rb.backward_error.tobytes()
    assert not op.x0.flags.writeable and not op.psi.flags.writeable


def test_absorption_is_refused_on_the_derived_operator():
    """A primary with born-type absorption moments: its absorption detector
    solves; on every derived flavor the absorption detector and the
    absorption mode are refused (no RAPID-slow absorption kernel; MI24)."""
    sysd = one_bin()
    m = np.zeros((3, 3, 1, 1))
    m[:, 0], m[:, 1], m[:, 2] = 0.5, 0.5 * 6e-5, 0.5 * 2 * 3.6e-9
    op = build(sysd, absorption=m)
    tfm.solve(op, OM7, [tfm.SourceMode()], [tfm.Detector('absorption')])
    for forms in wp5.RAPID_SLOW_FLAVORS.values():
        slow = wp5.rapid_slow_operator(op, **forms)
        with pytest.raises(TFMDataError, match='absorption'):
            tfm.solve(slow, OM7, [tfm.SourceMode()], [tfm.Detector('absorption')])
        with pytest.raises(TFMDataError):
            tfm.solve(slow, OM7, [tfm.AbsorptionMode()], [tfm.Detector('births')])


# ============================================================ B2. the library guard (38abaf9)

# the loader's reporting.wp5 primary rule (config._tfm_p5_blocks), as operator options
REFUSED_PRIMARIES = {'normalization_none': {'normalization': 'none'},
                     'delayed_instantaneous': {'delayed_kernel': 'instantaneous'},
                     'family': {'grouping': 'family'}, 'blind': {'grouping': 'blind'}}
ENTRIES = {
    'operator_blocks': lambda op: wp5.operator_blocks(op),
    'rapid_scalars': lambda op: wp5.rapid_scalars(op),
    'rapid_slow_operator': lambda op: wp5.rapid_slow_operator(op),
    'overflow_sensitivity': lambda op: wp5.overflow_sensitivity(op, None, [1e-3, 1.0]),
    'evaluate_replica': lambda op: wp5.evaluate_replica(op, OM7, modes(), dets())}


def _no_work(monkeypatch):
    """Make any WP5 solve, complex step or Perron pair fail: a refusal must
    come before them."""
    def fail(*a, **k):
        raise AssertionError('WP5 work ran before the refusal')
    for name in ('solve', 'complex_step_residue', 'perron'):
        monkeypatch.setattr(wp5, name, fail)


def _exact_value_error(fn):
    """The ValueError fn raises: exactly ValueError (not TFMDataError or
    ConfigError, which subclass it)."""
    with pytest.raises(ValueError) as exc:
        fn()
    assert type(exc.value) is ValueError, type(exc.value)
    return str(exc.value)


@pytest.mark.parametrize('entry', list(ENTRIES))
@pytest.mark.parametrize('cfg', list(REFUSED_PRIMARIES))
def test_library_refuses_a_primary_outside_the_wp5_rule(entry, cfg, monkeypatch):
    """REV-2deb7d1-01: every entry point that takes a primary refuses one that
    is not pooled, critical and delayed_kernel element (normalization 'none',
    an instantaneous delayed kernel, the family and blind groupings): a plain
    ValueError (MG4), raised by that entry itself (its name first: MG3a-e),
    naming the offending option (MG1, MG2, MG11) and the rule (MG12), before
    any Perron pair, solve or complex step (MG5)."""
    op = build(two_bin(), **REFUSED_PRIMARIES[cfg])
    _no_work(monkeypatch)
    msg = _exact_value_error(lambda: ENTRIES[entry](op))
    assert msg.startswith(f'{entry}: WP5 needs a pooled, critical, delayed_kernel element '
                          'primary (operator {'), msg
    (key, val), = REFUSED_PRIMARIES[cfg].items()
    assert f"'{key}': '{val}'" in msg and "normalization='critical'" in msg
    assert wp5.PRIMARY_RULE == (('grouping', 'pooled'), ('normalization', 'critical'),
                                ('delayed_kernel', 'element'))


@pytest.mark.parametrize('entry', ['rapid_scalars', 'rapid_slow_operator',
                                   'overflow_sensitivity', 'evaluate_replica'])
def test_library_refuses_a_derived_operator_where_it_takes_a_primary(entry, monkeypatch):
    slow = wp5.rapid_slow_operator(build(two_bin()))
    _no_work(monkeypatch)
    msg = _exact_value_error(lambda: ENTRIES[entry](slow))
    assert msg.startswith(f'{entry} takes a primary operator, not a derived'), msg


def test_operator_blocks_of_a_derived_operator_are_its_primarys():
    """operator_blocks accepts a derived operator (it inherits its primary's
    options; MG8) and gives its primary's K0 blocks bit for bit."""
    op = build(two_bin())
    ref = wp5.operator_blocks(op)
    for forms in wp5.RAPID_SLOW_FLAVORS.values():
        blk = wp5.operator_blocks(wp5.rapid_slow_operator(op, **forms))
        for key in ('A_pp', 'A_pd', 'A_dp', 'A_dd'):
            assert blk[key].tobytes() == ref[key].tobytes(), key
        assert blk['prompt_born'] == ref['prompt_born'] and \
            blk['delayed_born'] == ref['delayed_born']


OBS_REFUSED = {
    'absorption_mode': (lambda: [tfm.SourceMode(), tfm.AbsorptionMode()], dets,
                        "evaluate_replica: mode 'absorption' is an absorption mode (refused"),
    'absorption_detector': (modes, lambda: [tfm.Detector('births'), tfm.Detector('absorption')],
                            "evaluate_replica: detector 'absorption' is an absorption "
                            'detector (refused)'),
    'production_kinetics': (modes, lambda: [tfm.Detector('production',
                                                         delayed_production='kinetics')],
                            "evaluate_replica: detector 'production_kinetics' is a "
                            'production_kinetics detector (refused'),
}


def _absorbing_op():
    """The 1-bin primary with born-type absorption moments (its absorption mode
    and detector are defined on the primary)."""
    m = np.zeros((3, 3, 1, 1))
    m[:, 0], m[:, 1], m[:, 2] = 0.5, 0.5 * 6e-5, 0.5 * 2 * 3.6e-9
    return build(one_bin(), absorption=m)


@pytest.mark.parametrize('cid', list(OBS_REFUSED))
def test_evaluate_replica_refuses_the_loaders_observables(cid, monkeypatch):
    """Absorption modes and detectors and production_kinetics detectors are
    refused by evaluate_replica itself, before any work (MG6a-c): exactly a
    ValueError with the loader's reason, not the later TFMDataError of the
    derived solve; on a primary that does carry absorption data, so the
    refusal is the WP5 rule's."""
    op = _absorbing_op()
    tfm.solve(op, OM7, [tfm.SourceMode(), tfm.AbsorptionMode()],
              [tfm.Detector('absorption')])                   # defined on the primary
    mk, dk, want = OBS_REFUSED[cid]
    _no_work(monkeypatch)
    def no_scalars(*a, **k):
        raise AssertionError('rapid_scalars ran before the refusal')
    monkeypatch.setattr(wp5, 'rapid_scalars', no_scalars)
    msg = _exact_value_error(lambda: wp5.evaluate_replica(op, OM7, mk(), dk()))
    assert msg.startswith(want), msg


def test_evaluate_replica_accepts_every_other_observable():
    """The observable rule refuses only those three (MG7): production with
    delayed_production 'fission' (explicit or default) and 'own'
    normalization, regional births and modes, the delayed-types nu mode all
    run, and the explicit 'fission' detector gives the default one's K bit
    for bit."""
    op = build(two_bin())
    obs_m = [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.SourceMode(region=[1]),
             tfm.ProductionScalingMode(types='delayed')]
    obs_d = [tfm.Detector('births'), tfm.Detector('production'),
             tfm.Detector('production', delayed_production='fission'),
             tfm.Detector('production', normalize='own'), tfm.Detector('births', region=[0])]
    ev = wp5.evaluate_replica(op, OM7, obs_m, obs_d)
    k = ev['flavors']['rapid_slow']['K']
    assert k.shape == (OM7.size, 5, 4) and not wp5.broken_identities(ev['identities'])
    assert k[:, 1].tobytes() == k[:, 2].tobytes()
    assert ev['pk_own_K'] is None                         # regional observables: no PK form


def test_informative_band_refuses_bounds_that_are_not_finite_and_positive():
    """The schema's informative_rule in the library (MG9, MG10): each bound
    must be finite and > 0; the smallest positive double is accepted."""
    w = np.array([0.01, 0.1])
    for name in ('gain_max', 'phase_max'):
        for bad in (0.0, -0.02, float('nan'), float('inf'), -float('inf')):
            kw = {'gain_max': 0.02, 'phase_max': 0.02, name: bad}
            msg = _exact_value_error(lambda: _band([1.0, 1.0], [1.0, 1.0], w, **kw))
            assert msg.startswith(f'informative_band: {name} must be finite and > 0'), msg
        kw = {'gain_max': 0.02, 'phase_max': 0.02, name: 5e-324}
        assert _band([1.0, 1.0], [1.0, 1.0], w, **kw)['informative'].tolist() == [True, True]


def _lib_overflow(lo, hi):
    return lambda: wp5.overflow_sensitivity(_fs_op(fixed_source(EDGES_SHORT)[0])[0], None,
                                            [lo, hi])


AGREEMENT = {   # loader REFUSALS id -> the library call refusing the same thing
    'blind': lambda: ENTRIES['evaluate_replica'](build(two_bin(), grouping='blind')),
    'family': lambda: ENTRIES['evaluate_replica'](build(two_bin(), grouping='family')),
    'normalization_none': lambda: ENTRIES['evaluate_replica'](
        build(two_bin(), normalization='none')),
    'instantaneous': lambda: ENTRIES['evaluate_replica'](
        build(two_bin(), delayed_kernel='instantaneous')),
    'absorption_mode': lambda: wp5.evaluate_replica(_absorbing_op(), OM7, OBS_REFUSED[
        'absorption_mode'][0](), dets()),
    'absorption_detector': lambda: wp5.evaluate_replica(_absorbing_op(), OM7, modes(),
                                                        OBS_REFUSED['absorption_detector'][1]()),
    'overflow_reversed': _lib_overflow(1.0, 1e-3),
    'overflow_equal': _lib_overflow(1e-3, 1e-3),
    'schema_gain_zero': lambda: _band([1.0], [1.0], np.array([0.01]), gain_max=0.0),
    'schema_phase_negative': lambda: _band([1.0], [1.0], np.array([0.01]), phase_max=-0.02),
}


@pytest.mark.parametrize('cid', list(AGREEMENT))
def test_loader_and_library_refuse_alike(tmp_path, cid):
    """For each loader refusal of reporting.wp5 that has an operator-level
    counterpart, the loader raises ConfigError and the library a plain
    ValueError (REV-2deb7d1-01); the production_kinetics pair is in the next
    test. Case-level rules (unknown ids, a manufactured source, the schema's
    shapes) have no operator counterpart."""
    edits, wp, _ = REFUSALS[cid]
    with pytest.raises(config.ConfigError):
        P5._load_p5(tmp_path, _p5(tmp_path, wp=wp if wp is not None else True, **edits),
                    f'{cid}.yaml')
    _exact_value_error(AGREEMENT[cid])


def test_loader_and_library_refuse_a_production_kinetics_detector_alike(tmp_path):
    d = _p5(tmp_path, wp=_wp(detectors=['births', 'pk']))
    d['detectors'].append({'id': 'pk', 'kind': 'production', 'delayed_production': 'kinetics'})
    with pytest.raises(config.ConfigError, match='production_kinetics'):
        P5._load_p5(tmp_path, d, 'pkin.yaml')
    msg = _exact_value_error(lambda: wp5.evaluate_replica(
        build(two_bin()), OM7, modes(), OBS_REFUSED['production_kinetics'][1]()))
    assert 'production_kinetics detector' in msg


PRE_GUARD = '6027e1c'          # the P8a tip reviewed in round 1 (src = e271641's), before 38abaf9
_EVAL = ('import json, sys\n'
         'import numpy as np\n'
         'from msrnoise import tfm\n'
         'from msrnoise.tfm import wp5\n'
         'assert tfm.__file__.startswith(sys.argv[1]), tfm.__file__\n'
         'a = np.load(sys.argv[2])\n'
         'out = {}\n'
         'for pol in ("exponential", "two_moment"):\n'
         '    mom = tfm.MomentSet(a["pm"], a["dm"], a["pm"] + a["dm"].sum(axis=3))\n'
         '    op = tfm.TFMOperator.from_arrays(a["nu"], a["de"], a["lam"], mom, kernel_policy=pol)\n'
         '    ev = wp5.evaluate_replica(op, a["om"], [tfm.SourceMode(), tfm.ProductionScalingMode()],\n'
         '                              [tfm.Detector("births"), tfm.Detector("production")])\n'
         '    ev["label"] = pol\n'
         '    for n, f in ev["flavors"].items():\n'
         '        out[f"{pol}:{n}:K"] = f["K"]\n'
         '        out[f"{pol}:{n}:be"] = f["backward_error"]\n'
         '    out[f"{pol}:pk"] = ev["pk_own_K"]\n'
         '    s = ev["scalars"]["scalars"]\n'
         '    out[f"{pol}:scalars"] = np.array([np.nan if s[k] is None else s[k] for k in sorted(s)])\n'
         '    out[f"{pol}:ids"] = np.array([ev["identities"][k]["value"] for k in sorted(ev["identities"])])\n'
         '    kp = tfm.solve(op, a["om"], [tfm.SourceMode(), tfm.ProductionScalingMode()],\n'
         '                   [tfm.Detector("births"), tfm.Detector("production")]).K[None]\n'
         '    summ = wp5.summarize([ev], kp, a["om"], mode_ids=["src", "nu"],\n'
         '                         detector_ids=["births", "production"], gain_max=0.02, phase_max=0.02)\n'
         '    for k, v in summ["arrays"].items():\n'
         '        out[f"{pol}:summ:{k}"] = v\n'
         'np.savez(sys.argv[3], **out)\n')


@pytest.mark.skipif(not P5._git_has(PRE_GUARD), reason=f'commit {PRE_GUARD} not in this '
                                                      'repository (shallow CI checkout)')
def test_valid_inputs_are_bitwise_as_before_the_guard(tmp_path):
    """The guard changes no valid result: evaluate_replica and summarize on
    the 2-bin primary (exponential and two_moment kernels), run by this tree
    and by the 6027e1c tree (git archive, a child python), give bitwise equal
    flavor K, backward errors, PK, scalars, identity values and arrays.

    Retargeted at TASK-20261012-04 P8a (Q40): the bitwise claim is checked
    on this tree with P8a's Perron refinement switched off (p8a_refine);
    this tree as shipped is held to the card's U2 bounds against that run:
    flavor and PK K within K-relative 5e-12, backward errors <= 1e-12, the
    scalars within 1e-12 relative; identity values and summaries
    reported."""
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', PRE_GUARD, 'src'],
                         capture_output=True, timeout=120, check=True, env=_git_env()).stdout
    old = tmp_path / 'pre_guard'
    old.mkdir()
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(old, filter='data')
    sysd = two_bin()
    np.savez(tmp_path / 'sys.npz', nu=sysd['nu'], de=sysd['de'], pm=sysd['pm'], dm=sysd['dm'],
             lam=LAM, om=OM7)
    outs = []
    for tag, src, pre in (('old', old / 'src', ''), ('new', PKG.parent, UNREFINED_SHIM),
                          ('refined', PKG.parent, '')):
        env = dict(_git_env(), PYTHONPATH=str(src))
        p = subprocess.run([sys.executable, '-c', pre + _EVAL, str(src), str(tmp_path / 'sys.npz'),
                            str(tmp_path / f'{tag}.npz')], cwd=tmp_path, env=env,
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr
        outs.append(dict(np.load(tmp_path / f'{tag}.npz')))
    a, b, c = outs
    assert set(a) == set(b) and len(a) > 40
    differ = [k for k in a if not (a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                   and a[k].tobytes() == b[k].tobytes())]
    assert differ == []

    def kind(key):
        tail = key.split(':')[-1]
        return {'K': 'K', 'pk': 'K', 'be': 'be', 'scalars': 'param'}.get(tail, 'report')

    u2_arrays(c, b, n_omega=OM7.size, ignore=(), kind=kind)


# ============================================================ C. identities

def _trunc(op, h=wp5.COMPLEX_STEP_H):
    """The delay part's complex-step truncation -sum_f (beta_f/lambda_f)
    (h/lambda_f)^2/(1 + (h/lambda_f)^2) / sum_f beta_f/lambda_f."""
    b = np.asarray(op.parameters()['operator']['beta_by_family'])
    x = (h / op.lam) ** 2
    return float(-np.sum(b / op.lam * x / (1 + x)) / np.sum(b / op.lam))


@pytest.mark.parametrize('which', ['one', 'two', 'unequal'])
def test_evaluate_replica_identities_w3_w4_w5(which):
    """W3a (delay part against sum beta_f^op/lambda_f: its truncation), W3b,
    W3c (the slow Lambda_c against l_eff (1 - beta^op), closed form), W4 (the
    four declared Lambda_c, exact), W5 (the largest backward error of the
    three flavors' solves); every one holds far inside its limit. On the
    unequal-set system beta^op and beta_p3 differ by 3.8e-4 (x0 not the
    birth fraction), so a W3c on beta_p3 would break (MI13)."""
    sysd = {'one': one_bin, 'two': two_bin, 'unequal': unequal_sets}[which]()
    lam = LAM1 if which == 'unequal' else LAM
    op = build(sysd, lam)
    ev = wp5.evaluate_replica(op, OM7, modes(), dets())
    ids = ev['identities']
    assert set(ids) == {f'W3{x}:{n}' for x in 'ab' for n in FLAVORS} | {'W3c', 'W4', 'W5'}
    assert all(r['holds'] for r in ids.values())
    tr = _trunc(op)
    for n in FLAVORS:
        assert abs(ids[f'W3a:{n}']['value'] - tr) <= 2e-14 and ids[f'W3a:{n}']['limit'] == 1e-12
        assert abs(ids[f'W3b:{n}']['value']) <= 1e-14 and ids[f'W3b:{n}']['limit'] == 1e-10
    l_eff = ev['scalars']['scalars']['l_eff_s']
    lc = {n: ev['flavors'][n]['Lambda_c_s'] for n in FLAVORS}
    for n, key in (('rapid_slow', 'slow'), ('rapid_slow_prompt_only', 'prompt_only'),
                   ('rapid_slow_delayed_only', 'delayed_only')):
        if which != 'unequal':
            assert close(lc[n], lambda_c_exact(sysd, l_eff, key)), n
    beta_op = ev['scalars']['scalars']['beta_op']
    assert abs(ids['W3c']['value']) <= 1e-14 and close(lc['rapid_slow'],
                                                        l_eff * (1 - beta_op), 1e-14)
    assert abs(ids['W4']['value']) <= 1e-14
    lc_p = ev['scalars']['scalars']['Lambda_c_op_s']
    assert abs(lc_p + lc['rapid_slow'] - lc['rapid_slow_prompt_only']
               - lc['rapid_slow_delayed_only']) <= 1e-14 * lc_p
    be = max(float(ev['flavors'][n]['backward_error'].max()) for n in FLAVORS)
    assert ids['W5']['value'] == be and be <= 1e-13 and ids['W5']['limit'] == 1e-12
    if which == 'unequal':
        beta_p3 = ev['scalars']['scalars']['beta_p3']
        assert abs(beta_op / beta_p3 - 1) > 1e-4
        assert abs((1 - beta_op) / (1 - beta_p3) - 1) > 1e-6
    assert ev['pk_own_K'] is not None and ev['pk_note'] is None
    assert ev['overflow'] is None


def test_pk_reference_only_where_every_observable_has_a_pk_form():
    """A regional births detector among the wp5 observables: PK(tfm_own) is
    omitted with its note in the replica and in vs_pk_own (never a band)."""
    op = build(two_bin())
    ev = wp5.evaluate_replica(op, OM7, modes(), [tfm.Detector('births', region=[0]),
                                                 tfm.Detector('production')])
    assert ev['pk_own_K'] is None and ev['pk_note'].startswith('omitted')
    ev['label'] = 'r'
    out = wp5.summarize([ev], tfm.solve(op, OM7, modes(), [tfm.Detector('births', region=[0]),
                                                          tfm.Detector('production')]).K[None],
                        OM7, mode_ids=['src', 'nu'], detector_ids=['b0', 'production'],
                        gain_max=0.02, phase_max=0.02)
    assert out['record']['rapid_slow']['vs_pk_own'] == {'status': ev['pk_note']}
    assert 'wp5_pk_own_K' not in out['arrays']


def test_w5_breaks_and_names_itself():
    """A max_backward_error below the solves' backward errors breaks W5:
    TFMDataError naming W5 with its value and limit; check=False records
    holds false instead."""
    op = build(one_bin())
    with pytest.raises(TFMDataError, match=r'W5 \(value .*limit 1\.0e-20'):
        wp5.evaluate_replica(op, OM7, modes(), dets(), max_backward_error=1e-20)
    ev = wp5.evaluate_replica(op, OM7, modes(), dets(), max_backward_error=1e-20, check=False)
    assert ev['identities']['W5']['holds'] is False
    assert wp5.broken_identities(ev['identities']) == ['W5']


@pytest.mark.parametrize('value', [5e-12, -5e-12, float('nan')])
def test_a_broken_w3_raises_whatever_its_sign(monkeypatch, value):
    """The split complex step monkeypatched so the delay part of every flavor
    is off by +-5e-12 (or NaN), beyond the 1e-12 limit: evaluate_replica
    raises TFMDataError naming W3a (MW18; a signed compare would pass the
    negative value, MI20); with check=False it is recorded holds false and
    summarize reports all_hold false."""
    real = wp5.complex_step_residue

    def broken(op, h=wp5.COMPLEX_STEP_H):
        r = dict(real(op, h))
        r['delay_rel'] = value
        return r
    monkeypatch.setattr(wp5, 'complex_step_residue', broken)
    op = build(one_bin())
    with pytest.raises(TFMDataError, match='W3a:rapid_slow'):
        wp5.evaluate_replica(op, OM7, modes(), dets())
    ev = wp5.evaluate_replica(op, OM7, modes(), dets(), check=False)
    assert [n for n, r in ev['identities'].items() if not r['holds']] == \
        [f'W3a:{n}' for n in FLAVORS]
    ev['label'] = 'r'
    out = wp5.summarize([ev], tfm.solve(op, OM7, modes(), dets()).K[None], OM7,
                        mode_ids=['src', 'nu'], detector_ids=['births', 'production'],
                        gain_max=0.02, phase_max=0.02)
    assert out['record']['identities']['all_hold'] is False


def test_identity_records_and_check():
    """_identity: holds only for a finite |value| <= limit; check_identities
    names every broken identity with value and limit; W2 is broken by a
    failed check."""
    assert wp5._identity(1e-12, 1e-12, 'x')['holds'] is True
    for v in (1.0000001e-12, -1.0000001e-12, float('nan'), float('inf'), None):
        assert wp5._identity(v, 1e-12, 'x')['holds'] is False
    ids = {'W1': wp5._identity(3e-12, 1e-12, 'a'), 'W4': wp5._identity(0.0, 1e-12, 'b'),
           'W2': {'holds': False, 'value': 1, 'limit': 0, 'detail': 'l_eff_within_T0_range'}}
    assert wp5.broken_identities(ids) == ['W1', 'W2']
    with pytest.raises(TFMDataError) as exc:
        wp5.check_identities(ids, 'here')
    msg = str(exc.value)
    assert 'W1 (value 3.000e-12, limit 1.0e-12' in msg and 'l_eff_within_T0_range' in msg
    assert 'on here' in msg and 'W4' not in msg
    assert wp5.IDENTITY_LIMITS == {'W1': 1e-12, 'W2_bound_rtol': 1e-12, 'W3a': 1e-12,
                                   'W3b': 1e-10, 'W3c': 1e-12, 'W4': 1e-12}
    assert wp5.C1_LIMIT == 1e-3


def test_rapid_scalars_raise_on_a_broken_w2(monkeypatch):
    """l_eff outside its T_0 range (monkeypatched _pp_pair: 3 x the largest
    type-0 mean, as an unnormalized reading would give) breaks W2:
    TFMDataError, or the record with check=False."""
    real = wp5._pp_pair

    def shifted(op):
        out = dict(real(op))
        out['l_eff'] = 3.0 * float(np.max(out['t']))
        return out
    monkeypatch.setattr(wp5, '_pp_pair', shifted)
    op = build(two_bin())
    with pytest.raises(TFMDataError, match='W2'):
        wp5.rapid_scalars(op)
    sc = wp5.rapid_scalars(op, check=False)
    assert sc['identities']['W2']['checks']['l_eff_within_T0_range'] is False


# ============================================================ D. informative band

def _band(ks, kr, omega, **kw):
    kw = dict(dict(gain_max=0.02, phase_max=0.02, detectors=['d'], modes=['m']), **kw)
    return wp5.informative_band(np.asarray(ks, dtype=complex).reshape(len(omega), 1, 1),
                                np.asarray(kr, dtype=complex).reshape(len(omega), 1, 1),
                                omega, **kw)


def test_informative_rule_is_strict_and_on_gain_and_phase():
    """|q| = 1.25 at gain bound 0.25 and arg q = atan2(1, 1) at that phase
    bound are not informative (strict; MW14 '<='); a phase-only violation
    (q = exp(0.1 i), 0.02 rad) is not informative (MW14 gain only); every
    observable must pass."""
    w = np.array([0.01, 0.1, 1.0])
    b = _band([1.25, 1.2499, 1.0], [1.0, 1.0, 1.0], w, gain_max=0.25, phase_max=1.0)
    assert b['informative'].tolist() == [False, True, True]
    b = _band([1 + 1j, 1.0 * np.exp(0.78j), 1.0], [1.0, 1.0, 1.0], w, gain_max=0.5,
              phase_max=math.atan2(1.0, 1.0))
    assert b['informative'].tolist() == [False, True, True]
    b = _band([np.exp(0.1j), 1.0, 1.0], [1.0, 1.0, 1.0], w)
    assert b['informative'].tolist() == [False, True, True]
    ks = np.ones((3, 2, 2), dtype=complex)
    ks[1, 1, 0] = 1.5
    b = wp5.informative_band(ks, np.ones((3, 2, 2)), w, gain_max=0.02, phase_max=0.02,
                             detectors=['a', 'b'], modes=['x', 'y'])
    assert b['informative'].tolist() == [True, False, True]
    assert b['rule'].startswith('informative where')


def test_headline_is_the_run_containing_0p01_rad_s():
    """Runs [0.01, 0.1] and [1, 1000] (longer): the headline is the run
    containing 0.01 rad/s (MW16), the other is 'also within the rule'; 0.01
    not informative: 'no informative band at the low end'; a grid starting
    below 0.01 anchors by value, not at omega[0] (MI12); 0.01 off the grid:
    stated."""
    w = np.logspace(-2.0, 3.0, 11)
    ok = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1], dtype=bool)
    b = _band(np.where(ok, 1.0, 2.0), np.ones(11), w)
    assert b['headline']['run_rad_s'] == [0.01, float(w[2])] and b['headline']['n_points'] == 3
    assert b['also_within_rule_rad_s'] == [[1.0, 1000.0]]
    b = _band(np.where(~ok, 1.0, 2.0), np.ones(11), w)
    assert b['headline']['run_rad_s'] is None
    assert b['headline']['status'] == 'no informative band at the low end'
    w2 = np.logspace(-3.0, 1.0, 9)                     # 0.001 ... 10; 0.01 is index 2
    ok2 = np.array([1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
    b = _band(np.where(ok2, 1.0, 2.0), np.ones(9), w2)
    assert b['headline']['run_rad_s'] == [float(w2[2]), float(w2[3])]
    assert b['headline']['anchor_rad_s'] == 0.01
    head = wp5.anchored_run(np.ones(3, dtype=bool), np.array([0.02, 0.2, 2.0]))
    assert head['run_rad_s'] is None and 'not a grid point' in head['status']


def test_headline_extends_to_both_ends_of_the_grid():
    """A run informative to the end of the grid ends at its last point
    (REV-f661e86-03, VM3), and one informative from the start of a grid that
    begins below 0.01 rad/s starts at its first point (OG5): every point
    informative, the anchor in a run that reaches omega[-1], and in one that
    reaches omega[0]."""
    w = np.logspace(-2.0, 3.0, 11)
    b = _band(np.ones(11), np.ones(11), w)
    assert b['headline']['run_rad_s'] == [0.01, 1000.0] and b['headline']['n_points'] == 11
    assert b['headline']['index_range'] == [0, 10]
    w5 = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    head = wp5.anchored_run(np.array([0, 0, 1, 1, 1], dtype=bool), w5)
    assert head['run_rad_s'] == [0.01, 0.1] and head['index_range'] == [2, 4]
    head = wp5.anchored_run(np.array([1, 1, 1, 1, 0], dtype=bool), w5)
    assert head['run_rad_s'] == [1e-3, 3e-2] and head['index_range'] == [0, 3]
    assert head['n_points'] == 4



def _replicas(n_rep=2):
    """Replica evaluations of 1-bin primaries (T_0 5.5e-5 and 7.2e-5 s) on OM7
    and their primary K."""
    res, kp = [], []
    for r, t0 in enumerate((5.5e-5, 7.2e-5, 6.3e-5)[:n_rep]):
        op = build(one_bin(t0=t0))
        ev = wp5.evaluate_replica(op, OM7, modes(), dets())
        ev['label'] = f'rep{r}'
        res.append(ev)
        kp.append(tfm.solve(op, OM7, modes(), dets()).K)
    return res, np.array(kp)


def _mask(ks, kr, g=0.02, p=0.02):
    q = ks / kr
    return ((np.abs(np.abs(q) - 1) < g) & (np.abs(np.angle(q)) < p)).all(axis=(1, 2))


def test_summarize_bands_on_constructed_replicas():
    """Two replicas with primaries K = 1 and K = 2 (every observable) and
    slow K = the primary except x 1.5 at point 2 (replica 0) and point 4
    (replica 1); PK = 1.5 x the slow mean. The band is the strict rule on
    the replica means of rapid_slow against the primary (not PK, MW15; not
    replica 0 alone, MI11); per replica each slow K against its own primary
    (a shifted pairing fails everywhere, MI22); the counts per point; the
    flavors' bands; wp5_backward_error (flavor, replica, omega) (MI19)."""
    res, _ = _replicas()
    n = OM7.size
    kp = np.ones((2, n, 2, 2), dtype=complex)
    kp[1] *= 2.0
    slow = kp.copy()
    slow[0, 2] *= 1.5
    slow[1, 4] *= 1.5
    for r in range(2):
        for name in FLAVORS:
            res[r]['flavors'][name]['K'] = slow[r].copy()
        res[r]['pk_own_K'] = 1.5 * slow.mean(axis=0)
    out = wp5.summarize(res, kp, OM7, mode_ids=['src', 'nu'],
                        detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02)
    a, rec = out['arrays'], out['record']['rapid_slow']
    want = _mask(slow.mean(axis=0), kp.mean(axis=0))
    assert want.tolist() == [True, True, False, True, False, True, True]
    assert a['wp5_informative'].tolist() == want.tolist()
    assert np.array_equal(a['wp5_flavor_informative'], np.array([want] * 3))
    per = [_mask(slow[r], kp[r]) for r in range(2)]
    assert a['wp5_informative_n_replicas'].tolist() == (per[0].astype(int)
                                                       + per[1].astype(int)).tolist()
    assert a['wp5_informative_n_replicas'].tolist() == [2, 2, 1, 2, 1, 2, 2]
    band = rec['informative_band']
    assert band['per_replica']['rep0']['n_informative'] == 6
    assert band['per_replica']['rep1']['n_informative'] == 6
    assert band['headline']['run_rad_s'] == [0.01, float(OM7[1])]
    assert band['omega_where_some_replica_differs_from_the_mean_band_rad_s'] == \
        [float(OM7[2]), float(OM7[4])]
    assert rec['vs_pk_own']['n_informative'] == 0
    assert a['wp5_rapid_slow_K'].tobytes() == slow.tobytes()
    assert np.array_equal(a['wp5_pk_own_K'], np.array([r['pk_own_K'] for r in res]))
    assert a['wp5_backward_error'].shape == (3, 2, n)
    for i, name in enumerate(FLAVORS):
        for r in range(2):
            assert a['wp5_backward_error'][i, r].tobytes() == \
                res[r]['flavors'][name]['backward_error'].tobytes()
    assert list(a['wp5_flavors']) == list(FLAVORS)
    assert list(a['wp5_mode_ids']) == ['src', 'nu'] and list(a['wp5_detector_ids']) == [
        'births', 'production']
    assert all(k.startswith('wp5_') for k in a)


def test_summarize_intersection_with_the_claim_band():
    """With the case's claim mask the intersection is the pointwise AND, its
    run from 0.01 rad/s and its count; without one: not applicable."""
    res, kp = _replicas()
    claimed = np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)
    out = wp5.summarize(res, kp, OM7, mode_ids=['src', 'nu'],
                        detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02,
                        claimed=claimed)
    inf = out['arrays']['wp5_informative']
    assert inf.all()          # these 1-bin replicas: worst spread 1.6e-3, 12 x inside 0.02
    inter = out['record']['rapid_slow']['intersection_with_claim_band']
    both = inf & claimed
    assert inter['n_points'] == int(both.sum()) and inter['n_claimed'] == 5
    assert inter['omega_rad_s'] == OM7[both].tolist()
    assert inter['run_from_anchor']['run_rad_s'] == [0.01, float(OM7[1])]
    out = wp5.summarize(res, kp, OM7, mode_ids=['src', 'nu'],
                        detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02)
    assert 'not applicable' in out['record']['rapid_slow']['intersection_with_claim_band'][
        'status']


def _kd_summary(res, kp, pooled, note=None):
    return wp5.summarize(res, kp, OM7, mode_ids=['src', 'nu'],
                         detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02,
                         pooled=pooled, pooled_note=note)['record']


def test_k_d_of_record_is_the_pooled_value_only_where_resolved():
    """OQ-P8-5 (owner 2026-10-11, not the addendum default): of_record = the
    pooled-matrix k_d when the pooled-matrix operator's own flag holds (MI6:
    not the replica mean); null with of_record_basis when it is not
    resolved (MI7), not defined, or not computed; the replica mean, the
    per-replica values and their flags beside it (one localized replica:
    'localized in 1 of 2 replicas')."""
    r_res = wp5.evaluate_replica(build(localized(0.0012, 5e-4), LAM1), OM7, modes(), dets())
    r_loc = wp5.evaluate_replica(build(localized(0.006, 2e-5), LAM1), OM7, modes(), dets())
    r_res['label'], r_loc['label'] = 'spread', 'local'
    res = [r_res, r_loc]
    kp = np.array([r['flavors']['rapid_slow']['K'] for r in res])
    kds = [r['scalars']['scalars']['k_d'] for r in res]
    pooled_ok = wp5.rapid_scalars(build(one_bin()))
    rec = _kd_summary(res, kp, pooled_ok)
    kd = rec['scalars']['k_d']
    assert kd['of_record'] == pooled_ok['scalars']['k_d'] == kd['pooled']
    assert kd['of_record'] != kd['mean']
    assert kd['per_replica'] == kds and kd['mean'] == float(np.mean(kds))
    assert kd['per_replica_resolved'] == [True, False]
    assert kd['replica_mean_localization']['n_resolved'] == 1
    assert kd['replica_mean_localization']['flag'] == 'localized in 1 of 2 replicas'
    assert 'resolved on the pooled-matrix operator' in kd['of_record_basis']
    assert rec['k_d_resolution']['of_record'] == kd['of_record']
    assert rec['k_d_resolution']['pooled'] == pooled_ok['k_d_resolution']
    pooled_loc = wp5.rapid_scalars(build(localized(0.006, 2e-5), LAM1))
    assert pooled_loc['k_d_resolution']['resolved'] is False
    kd = _kd_summary(res, kp, pooled_loc)['scalars']['k_d']
    assert kd['of_record'] is None and kd['pooled'] == pooled_loc['scalars']['k_d']
    assert 'not resolved' in kd['of_record_basis'] and kd['mean'] == float(np.mean(kds))
    pooled_und = wp5.rapid_scalars(build(unequal_sets(), LAM1))
    kd = _kd_summary(res, kp, pooled_und)['scalars']['k_d']
    assert kd['of_record'] is None and 'not defined' in kd['of_record_basis']
    rec = _kd_summary(res, kp, None, 'no pooled estimate here')
    kd = rec['scalars']['k_d']
    assert kd['of_record'] is None and 'no pooled-matrix estimate' in kd['of_record_basis']
    assert 'no pooled estimate here' in kd['of_record_basis'] and 'pooled' not in kd
    assert rec['pooled'] == 'no pooled estimate here'


def test_summarize_scalar_statistics_and_records():
    """Per scalar: per-replica values, mean, sd (ddof 1), se = sd/sqrt(R),
    the pooled value; the paired ratios; the record's fixed texts."""
    res, kp = _replicas(3)
    pooled = wp5.rapid_scalars(build(one_bin(t0=6.0e-5)))
    rec = wp5.summarize(res, kp, OM7, mode_ids=['src', 'nu'],
                        detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02,
                        pooled=pooled)['record']
    v = np.array([r['scalars']['scalars']['l_eff_s'] for r in res])
    st = rec['scalars']['l_eff_s']
    assert st['per_replica'] == v.tolist() and st['mean'] == float(v.mean())
    assert st['sd'] == float(v.std(ddof=1)) and close(st['se'], float(v.std(ddof=1)) / 3 ** 0.5,
                                                      1e-15)
    assert st['pooled'] == pooled['scalars']['l_eff_s'] and st['point_estimate'] == 'replica mean'
    lc = np.array([r['scalars']['scalars']['Lambda_c_op_s'] for r in res])
    assert close(rec['scalars']['l_eff_s']['paired_ratios']['Lambda_c_op_s']['mean'],
                 float(np.mean(v / lc)), 1e-15)
    assert rec['used_by'] == wp5.USED_BY and 'reported only' in rec['used_by']
    assert rec['applicability'] == 'solid_fuel_workflow_verification'
    assert rec['rapid_slow']['l_eff_reading'] == 'R-a (Laureau Eq. (1))'
    assert rec['identities']['all_hold'] is True and rec['consistency']['all_hold'] is True
    assert set(rec['identities']['per_replica']['rep0']) == {'W1', 'W2', 'W3c', 'W4', 'W5'} | {
        f'W3{x}:{n}' for x in 'ab' for n in FLAVORS}
    assert rec['identities']['per_replica']['pooled'] == pooled['identities']
    lam_c = rec['rapid_slow']['declared_Lambda_c_s']
    assert lam_c['primary']['per_replica'] == lc.tolist()
    with pytest.raises(TFMDataError):
        wp5.summarize([], kp[:0], OM7, mode_ids=['src', 'nu'],
                      detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02)


def test_definitions_name_the_contract_and_the_locators():
    d = wp5.WP5_DEFINITIONS
    for key in ('k', 'k_p', 'k_d', 'beta_prompt_method', 'l_eff_s', 'Lambda_eff_rapid_s',
                'alpha_rapid_per_s', 'rapid_slow', 'rapid_slow_prompt_only',
                'rapid_slow_delayed_only', 'informative_band', 'overflow_sensitivity'):
        assert d[key]['definition'] and d[key]['locator'], key
    assert 'Eq. (13)' in d['k_p']['locator'] and 'Eq. (14)' in d['k_d']['locator']
    assert 'Eq. (19)' in d['beta_prompt_method']['locator']
    assert 'Laureau Eq. (1)' in d['l_eff_s']['locator']
    assert 'Eq. (21)' in d['Lambda_eff_rapid_s']['locator']
    assert 'Eq. (22)' in d['alpha_rapid_per_s']['locator']
    assert 'Eqs. (41)-(44)' in d['rapid_slow']['locator'] and 'PNE Eq. (5)' in d['rapid_slow'][
        'locator']
    assert 'OQ-P8-5' in d['k_d']['of_record']


# ============================================================ E. overflow

def fixed_source(edges, drop=(1, 0), tilt=0.2):
    """A 2-bin fixed-source kernel: positive histograms in every bin (element
    ``drop`` without one), tallied means hist_mean + tilt x the per-unit-tilt
    shift (so T_0 differs from the midpoint mean)."""
    edges = np.asarray(edges, dtype=float)
    nb = edges.size - 1
    j = np.arange(nb)
    a = np.empty((2, 2, nb))
    for d in range(2):
        for b in range(2):
            a[d, b] = (1.0 + 0.3 * d + 0.2 * b) * np.exp(-0.35 * j * (1 + 0.5 * d - 0.3 * b)) \
                + 0.01
    a[drop] = 0.0
    lo, hi = edges[:-1], edges[1:]
    mid, dt = 0.5 * (lo + hi), hi - lo
    tot = a.sum(axis=2)
    wn = a / np.where(tot > 0, tot, 1.0)[..., None]
    target = wn @ mid + tilt * (wn @ (dt / 6.0))
    m0 = tot
    return {'a': a, 'm': np.stack([m0, m0 * target, 2.0 * m0 * target * target]),
            'edges': edges}, target


def _fs_op(fs):
    sysd = two_bin()
    mom = tfm.MomentSet(sysd['pm'], sysd['dm'], sysd['pm'] + sysd['dm'].sum(axis=3))
    return tfm.TFMOperator.from_arrays(sysd['nu'], sysd['de'], LAM, mom,
                                       kernel_policy='binned_moment>exponential',
                                       fixed_source=fs), sysd


EDGES_SHORT = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]          # 1 ms = edge 5
EDGES_72 = np.concatenate([[0.0], np.logspace(-8.0, -1.0, 71)])        # 1 ms = edge 51
EDGES_73 = np.concatenate([[0.0, 5e-9], np.logspace(-8.0, -1.0, 71)])  # 1 ms = edge 52


@pytest.mark.parametrize('edges, jj', [(EDGES_SHORT, 5), (EDGES_72, 51), (EDGES_73, 52)])
def test_overflow_sensitivity_closed_form(edges, jj):
    """The readings O0-O3 of the bins at and above 1 ms (located by value:
    edge 5, 51 or 52; MW24), the mass and first-moment shares, from the
    histograms, P*, P and A_pp written here (MI8: O2 at the midpoint 0.5005
    s; MI9: O3 renormalized; MI10: weights P*_d A_pp,db P_b); element (1, 0)
    without a histogram keeps T_0 (exponential); the supplied kernel and
    the operator's own binding agree (MI25)."""
    fs, target = fixed_source(edges)
    op, sysd = _fs_op(fs)
    a = blocks(sysd)
    app = np.array(a['pp'], dtype=float)
    _, p, ps = perron2(a['pp'])
    w = ps[:, None] * app * p[None, :]
    t0 = np.where(fs['a'].sum(axis=2) > 0, target, sysd['T0'])
    l_eff = float((w * t0).sum() / w.sum())
    e = np.asarray(edges, dtype=float)
    assert abs(e[jj] / 1e-3 - 1) <= 1e-12
    mid = 0.5 * (e[:-1] + e[1:])
    hist = fs['a'] / np.where(fs['a'].sum(axis=2) > 0, fs['a'].sum(axis=2), 1.0)[..., None]
    t_lo, t_hi = hist[..., :jj] @ mid[:jj], hist[..., jj:] @ mid[jj:]
    m_lo, m_hi = hist[..., :jj].sum(axis=2), hist[..., jj:].sum(axis=2)
    has = fs['a'].sum(axis=2) > 0
    reads = {'O0': t_lo + t_hi, 'O1': t_lo + m_hi * 1e-3, 'O2': t_lo + m_hi * 0.5005,
             'O3': np.where(m_lo > 0, t_lo / np.where(m_lo > 0, m_lo, 1.0), t0)}
    r = wp5.overflow_sensitivity(op, None, [1e-3, 1.0])
    assert r['computable'] and r['edge_index'] == jj and r['n_bins_at_and_above'] == e.size - 1 - jj
    assert close(r['l_eff_s'], l_eff) and close(r['o2_time_s'], 0.5005, 1e-15)
    for key, tau in reads.items():
        le = float((w * np.where(has, tau, t0)).sum() / w.sum())
        assert close(r['readings'][key]['l_eff_s'], le, 1e-12), key
        assert close(r['readings'][key]['ratio_to_l_eff_s'], le / l_eff, 1e-12), key
    assert abs(r['readings']['O0']['ratio_to_l_eff_s'] - 1) > 1e-3
    assert close(r['mass_share_at_and_above'], float((w * m_hi)[has].sum() / w[has].sum()), 1e-12)
    assert close(r['first_moment_share_at_and_above'],
                 float((w * t_hi)[has].sum() / (w * (t_lo + t_hi))[has].sum()), 1e-12)
    assert r['n_histogram_entries'] == 3 and r['n_pp_entries'] == 4
    assert close(r['histogram_weight_share'], float(w[has].sum() / w.sum()), 1e-12)
    r2 = wp5.overflow_sensitivity(op, fs, [1e-3, 1.0])
    assert r2['readings'] == r['readings'] and r2['origin'] == 'the supplied fixed-source kernel'
    assert r['origin'] == "the operator's fixed-source binding"


def test_overflow_sensitivity_not_computable_and_refusals():
    """No edge at 1 ms, or no fixed-source binding: 'not computable' (never
    raised); overflow_bin_s must be two increasing positive numbers; a
    supplied kernel of another mesh is refused."""
    fs, _ = fixed_source([0.0, 1e-5, 1e-4, 2e-3, 1e-2])
    op, _ = _fs_op(fs)
    r = wp5.overflow_sensitivity(op, None, [1e-3, 1.0])
    assert r['computable'] is False and r['status'].startswith('not computable: no time edge')
    r = wp5.overflow_sensitivity(build(two_bin()), None, [1e-3, 1.0])
    assert r['computable'] is False and 'no fixed-source binding' in r['status']
    for bad in ([1.0, 1e-3], [1e-3, 1e-3], [0.0, 1.0], [-1e-3, 1.0], [1e-3, float('inf')]):
        with pytest.raises(ValueError):
            wp5.overflow_sensitivity(op, None, bad)
    with pytest.raises(TFMDataError, match='mesh'):
        wp5.overflow_sensitivity(op, {'a': np.ones((3, 3, 4)), 'm': np.ones((3, 3, 3)),
                                      'edges': np.arange(5.0)}, [1e-3, 1.0])
    ev = wp5.evaluate_replica(op, OM7, modes(), dets(), overflow_bin_s=[1e-3, 1.0])
    assert ev['overflow']['status'].startswith('not computable')


def test_overflow_edge_at_the_last_time_edge_is_not_computable():
    """overflow_bin_s[0] equal to the last time edge leaves no bin at and
    above it: not computable (REV-f661e86-03, VM10), never reported."""
    fs, _ = fixed_source([0.0, 1e-5, 1e-4, 1e-3])
    r = wp5.overflow_sensitivity(_fs_op(fs)[0], None, [1e-3, 1.0])
    assert r['computable'] is False and 'no bin above it' in r['status']
    assert r['n_time_bins'] == 3 and 'readings' not in r


def test_o3_entry_without_mass_below_the_edge_keeps_t0():
    """An element whose whole histogram lies at and above 1 ms has no mass
    below the edge: its O3 reading is T_0, its declared mean (REV-f661e86-03,
    VM11), counted in n_o3_without_mass_below; the other readings follow the
    closed form."""
    fs, target = fixed_source(EDGES_SHORT)
    fs['a'][0, 1, :5] = 0.0                         # element (0, 1): mass only from 1 ms
    hist = fs['a'][0, 1] / fs['a'][0, 1].sum()
    e = np.asarray(EDGES_SHORT)
    mid, dt = 0.5 * (e[:-1] + e[1:]), np.diff(e)
    target[0, 1] = hist @ mid + 0.2 * (hist @ (dt / 6.0))
    m0 = fs['a'][0, 1].sum()
    fs['m'][:, 0, 1] = [m0, m0 * target[0, 1], 2.0 * m0 * target[0, 1] ** 2]
    op, sysd = _fs_op(fs)
    a = blocks(sysd)
    app = np.array(a['pp'], dtype=float)
    _, p, ps = perron2(a['pp'])
    w = ps[:, None] * app * p[None, :]
    has = fs['a'].sum(axis=2) > 0
    t0 = np.where(has, target, sysd['T0'])
    h = fs['a'] / np.where(has, fs['a'].sum(axis=2), 1.0)[..., None]
    t_lo, m_lo = h[..., :5] @ mid[:5], h[..., :5].sum(axis=2)
    o3 = np.where(m_lo > 0, t_lo / np.where(m_lo > 0, m_lo, 1.0), t0)
    assert m_lo[0, 1] == 0.0 and o3[0, 1] == t0[0, 1]
    r = wp5.overflow_sensitivity(op, None, [1e-3, 1.0])
    assert r['computable'] and r['n_o3_without_mass_below'] == 1
    l_eff = float((w * t0).sum() / w.sum())
    le = float((w * np.where(has, o3, t0)).sum() / w.sum())
    assert close(r['l_eff_s'], l_eff) and close(r['readings']['O3']['l_eff_s'], le, 1e-12)
    # the entry's own share: with 0 instead of T_0 the reading would drop by its weight
    assert abs(le - float((w * np.where(has, np.where(m_lo > 0, o3, 0.0), t0)).sum() / w.sum())) \
        > 1e-3 * le



# ============================================================ F. loader and schema

WP5_BLOCK = {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
             'informative_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2},
             'overflow_bin_s': [1.0e-3, 1.0e+0]}


def _p5(tmp, wp=True, **edits):
    d = P5.p5_dict(tmp)
    if wp:
        d['reporting']['wp5'] = copy.deepcopy(WP5_BLOCK if wp is True else wp)
    for path, value in edits.items():
        cur = d
        keys = path.split('.')
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = value
    return d


def test_wp5_block_resolves_as_given_and_is_reporting_only(tmp_path):
    """The block resolves as given (no default key), physics_sha256 is that
    of the same case without it (MI16) and case sha256 differs; without it
    the resolved reporting has no wp5 key (MW23); overflow_bin_s optional."""
    with_ = P5._load_p5(tmp_path, _p5(tmp_path), 'w.yaml')
    without = P5._load_p5(tmp_path, _p5(tmp_path, wp=False), 'wo.yaml')
    assert with_['reporting']['wp5'] == WP5_BLOCK
    assert with_['resolved_config']['reporting']['wp5'] == WP5_BLOCK
    assert 'wp5' not in without['reporting'] and 'wp5' not in without['resolved_config'][
        'reporting']
    assert with_['physics_sha256'] == without['physics_sha256']
    assert with_['sha256'] != without['sha256']
    blk = {k: v for k, v in WP5_BLOCK.items() if k != 'overflow_bin_s'}
    c = P5._load_p5(tmp_path, _p5(tmp_path, wp=blk), 'no_ob.yaml')
    assert c['reporting']['wp5'] == blk and 'overflow_bin_s' not in c['reporting']['wp5']


def _wp(**kw):
    out = copy.deepcopy(WP5_BLOCK)
    for k, v in kw.items():
        if v is None:
            out.pop(k)
        else:
            out[k] = v
    return out


REFUSALS = {
    'blind': ({'operator.grouping': 'blind'}, None, 'pooled, critical'),
    'family': ({'operator.grouping': 'family'}, None, 'pooled, critical'),
    'normalization_none': ({'operator.normalization': 'none'}, None, 'pooled, critical'),
    'instantaneous': ({'operator.delayed_kernel': 'instantaneous',     # tm stays eigen-moment
                       'variants': [{'id': 'tm', 'kernel_policy': 'two_moment',
                                     'delayed_kernel': 'element'},
                                    {'id': 'expo', 'kernel_policy': 'exponential',
                                     'shape_source': 'own'}]}, None, 'pooled, critical'),
    'absorption_mode': ({}, _wp(modes=['nu', 'ab']), 'absorption mode'),
    'absorption_detector': ({}, _wp(detectors=['births', 'a']), 'absorption detector'),
    'unknown_mode': ({}, _wp(modes=['nu', 'nope']), 'unknown mode id'),
    'unknown_detector': ({}, _wp(detectors=['nope']), 'unknown detector id'),
    'overflow_reversed': ({}, _wp(overflow_bin_s=[1.0, 1.0e-3]), 'increasing'),
    'overflow_equal': ({}, _wp(overflow_bin_s=[1.0e-3, 1.0e-3]), 'increasing'),
    'schema_no_modes': ({}, _wp(modes=None), None),
    'schema_no_detectors': ({}, _wp(detectors=None), None),
    'schema_no_rule': ({}, _wp(informative_rule=None), None),
    'schema_extra_key': ({}, dict(_wp(), headline='R1'), None),
    'schema_rule_extra': ({}, _wp(informative_rule={'gain_max': 0.02, 'phase_max_rad': 0.02,
                                                    'k': 1}), None),
    'schema_gain_zero': ({}, _wp(informative_rule={'gain_max': 0.0, 'phase_max_rad': 0.02}),
                         None),
    'schema_phase_negative': ({}, _wp(informative_rule={'gain_max': 0.02,
                                                        'phase_max_rad': -0.02}), None),
    'schema_overflow_three': ({}, _wp(overflow_bin_s=[1e-3, 1e-1, 1.0]), None),
    'schema_overflow_negative': ({}, _wp(overflow_bin_s=[-1e-3, 1.0]), None),
    'schema_empty_modes': ({}, _wp(modes=[]), None),
    'schema_duplicate_ids': ({}, _wp(detectors=['births', 'births']), None),
}


@pytest.mark.parametrize('cid', list(REFUSALS))
def test_wp5_refusals_are_config_errors(tmp_path, cid):
    """Each refusal of the card (a primary that is not pooled, critical and
    delayed_kernel element, MW22; absorption modes and detectors; unknown
    ids; overflow_bin_s not increasing; the schema's shapes) is a
    ConfigError at load."""
    edits, wp, match = REFUSALS[cid]
    d = _p5(tmp_path, wp=wp if wp is not None else True, **edits)
    with pytest.raises(config.ConfigError, match=match):
        P5._load_p5(tmp_path, d, f'{cid}.yaml')


def test_production_kinetics_detector_and_manufactured_source_refused(tmp_path):
    d = _p5(tmp_path, wp=_wp(detectors=['births', 'pk']))
    d['detectors'].append({'id': 'pk', 'kind': 'production', 'delayed_production': 'kinetics'})
    with pytest.raises(config.ConfigError, match='production_kinetics'):
        P5._load_p5(tmp_path, d, 'pkin.yaml')
    cdir = ROOT / 'configs' / 'tfm'
    v5 = yaml.safe_load((cdir / 'v5_fv_manufactured_1g.yaml').read_text())
    for key in ('material', 'geometry'):
        v5['source'][key] = str((cdir / v5['source'][key]).resolve())
    ids_m = [m['id'] for m in v5['modes']][:1]
    ids_d = [x['id'] for x in v5['detectors'] if x['kind'] == 'births'][:1]
    v5['reporting'] = {'wp5': _wp(modes=ids_m, detectors=ids_d)}
    with pytest.raises(config.ConfigError, match='exports sources only'):
        config.load_tfm_case(P5.write_case(tmp_path / 'v5wp5.yaml', v5))


def test_wp5_refusal_exits_2_and_writes_nothing(tmp_path, capsys):
    d = _p5(tmp_path, **{'operator.grouping': 'blind'})
    case = P5.write_case(tmp_path / 'blind.yaml', d)
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists() and not (out / 'tfm_kernel.npz').exists()
    assert 'reporting.wp5' in capsys.readouterr().err


# ---------------------------------------------------------------- A2 hashes

# the 1437e08 loader's digests of the committed TFM cases (test author, 2026-10-11: the
# git archive of 1437e08 loading each file; equal to the e271641 loader's)
SHIPPED_1437E08 = {
    'v5_fv_manufactured_1g': ('2e910deed7bb21af43a4015db9e59f4a5a45a2feee87a8b45060ae698e10cf62',
                              'dcee11b9d18e49baf31c5e74f0d4d011770c1eb6249e93054ef308ea2e64d74d'),
    'triga_p3_A': ('a39ce04b076e964fba96b31d7e1f107e08b38a0e08478e4fc59439a81dbc562c',
                   '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'triga_p3_R1': ('22ebab499382ce7520eca33470975f2bfbc3292aadb3027414642fc1de061f9e',
                    '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524'),
}


# TFM-C P8b (4e80b65) adds reporting.wp5 to the committed TRIGA cases: A2 now reads
# them as at 1437e08 (git show, else the committed files minus the P8b block, either
# checked by its file sha256; tests/tfm_p8b_configs.py)
P8B = _load('_tfm_p8b_configs_for_p8', ROOT / 'tests' / 'tfm_p8b_configs.py')


def _a2_case_path(tmp_path, name):
    """The case file as at 1437e08: the committed V5 file, the TRIGA files
    before P8b."""
    if name.startswith('triga_p3_'):
        return P8B.write_pre_p8b(ROOT, tmp_path, name.split('_')[-1], PRE_P8)
    return ROOT / 'configs' / 'tfm' / f'{name}.yaml'


@pytest.mark.parametrize('name', list(SHIPPED_1437E08))
def test_committed_cases_hash_as_at_1437e08(name, tmp_path):
    """A2: without reporting.wp5 every TFM case's sha256 and physics_sha256
    are the 1437e08 loader's, and no wp5 key is resolved (the committed V5
    case; the TRIGA cases as at 1437e08). Since P8b the committed TRIGA
    cases opt in: physics_sha256 unchanged, and the resolved config without
    reporting.wp5 hashes to the 1437e08 sha256 (no other key inserted)."""
    case = config.load_tfm_case(_a2_case_path(tmp_path, name))
    assert (case['sha256'], case['physics_sha256']) == SHIPPED_1437E08[name]
    assert 'wp5' not in (case['reporting'] or {})
    assert 'wp5' not in (case['resolved_config'].get('reporting') or {})
    if name.startswith('triga_p3_'):
        head = config.load_tfm_case(ROOT / 'configs' / 'tfm' / f'{name}.yaml')
        assert head['physics_sha256'] == SHIPPED_1437E08[name][1]
        assert head['sha256'] != SHIPPED_1437E08[name][0]
        rc = copy.deepcopy(head['resolved_config'])
        assert rc['reporting'].pop('wp5') == P8B.WP5_RESOLVED
        assert config.config_hash(rc) == SHIPPED_1437E08[name][0]


def _old_loader(tmp_path):
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', PRE_P8, 'src'],
                         capture_output=True, timeout=120, check=True, env=_git_env()).stdout
    old = tmp_path / 'pre_p8'
    old.mkdir()
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(old, filter='data')
    return old / 'src'


_LOAD = ('import json, sys\n'
         'from msrnoise import config\n'
         'assert config.__file__.startswith(sys.argv[1]), config.__file__\n'
         'out = {}\n'
         'for p in sys.argv[2:]:\n'
         '    c = config.load_tfm_case(p)\n'
         '    out[p] = [c["sha256"], c["physics_sha256"],\n'
         '              json.dumps(c["resolved_config"], sort_keys=True, default=str)]\n'
         'print(json.dumps(out))\n')


def _hashes(src, paths, cwd):
    env = dict(_git_env(), PYTHONPATH=str(src))
    p = subprocess.run([sys.executable, '-c', _LOAD, str(src), *map(str, paths)], cwd=cwd,
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.mark.skipif(not P5._git_has(PRE_P8), reason=f'commit {PRE_P8} not in this repository '
                                                    '(shallow CI checkout)')
def test_resolved_configs_and_hashes_equal_the_1437e08_loader(tmp_path):
    """A2 against the 1437e08 loader (git archive, a child python): the
    TFM cases as at 1437e08 (the committed V5 case; the TRIGA cases before
    their P8b opt-in, git show 1437e08) and a P5-style synthetic exports
    case without reporting.wp5 resolve to the same config JSON, sha256 and
    physics_sha256; the committed TRIGA cases (P8b) resolve, without their
    reporting.wp5, to that loader's config JSON of the 1437e08 files."""
    old = _old_loader(tmp_path)
    syn = P5.write_case(tmp_path / 'syn' / 'p5.yaml', _p5(tmp_path / 'syn', wp=False))
    cases = {n: _a2_case_path(tmp_path / 'a2', n) for n in SHIPPED_1437E08}
    paths = list(cases.values()) + [syn]
    a = _hashes(old, paths, ROOT)
    b = _hashes(PKG.parent, paths, ROOT)
    assert a == b
    for n, path in cases.items():
        assert tuple(a[str(path)][:2]) == SHIPPED_1437E08[n]
    heads = [ROOT / 'configs' / 'tfm' / f'{n}.yaml' for n in cases if n.startswith('triga_p3_')]
    got = _hashes(PKG.parent, heads, ROOT)
    for n, head in zip([n for n in cases if n.startswith('triga_p3_')], heads):
        rc = json.loads(got[str(head)][2])
        assert rc['reporting'].pop('wp5') == P8B.WP5_RESOLVED
        assert json.dumps(rc, sort_keys=True, default=str) == a[str(cases[n])][2]
        assert got[str(head)][1] == SHIPPED_1437E08[n][1]


# ============================================================ G. run_tfm (synthetic exports)

@pytest.fixture(scope='module')
def wp5x(tmp_path_factory):
    """The P5 synthetic exports case (four TFM-B P3 replicas, P2 fixed-source
    kernel, gates_v2 record; the P5 test module's builders) run without and
    with reporting.wp5 (GIT_* removed for the in-process runs)."""
    p1, _ = P5._helpers()
    tmp = tmp_path_factory.mktemp('wp5x')
    heavy = dict(p1.MESHES, A=dict(p1.MESHES['A'], u={**p1.MESHES['A']['u'], 10: 0.35}))
    reps = [p1.make(tmp, 'p3', seed=s, build=p1.BUILD_2, meshes=heavy if s == 4 else None)
            for s in range(1, 5)]
    for r, f in zip(reps, P5.TIME_SCALES):
        r.rewrite(p1._physical_m2())
        if f != 1.0:
            r.rewrite(P5._time_scaled(f))
    g3 = P5.gate_record_with(tmp, 'g3', reps, P5.tool_analysis(reps))
    fs = p1.make_fs(tmp, name='fs', build=p1.BUILD_1, drop=[(10, 10)])
    g2 = p1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(p1.BUILD_1,))
    ex = {'tmp': tmp, 'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': p1.sha256}
    runs = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        for tag, edits in (('without', {}), ('with', {('reporting', 'wp5'): WP5_BLOCK})):
            case = P5.p5x_case(ex, tmp / tag, name='p8x', edits=copy.deepcopy(edits))
            rc, man, z = P5._run(case, tmp / tag / 'out')
            runs[tag] = {'rc': rc, 'man': man, 'z': z, 'case': case,
                         'resolved': json.loads((tmp / tag / 'out' / 'resolved_config.json')
                                                .read_text())}
    ex['runs'] = runs
    return ex


G4_KEYS = ('timestamp_utc', 'wall_time_s', 'peak_rss_bytes', 'repo', 'source_sha256',
           'case_sha256', 'artifacts_sha256')


def _g4(man):
    m = {k: v for k, v in copy.deepcopy(man).items() if k not in G4_KEYS}
    (m.get('reporting') or {}).pop('wp5', None)
    return m


def test_a3_with_and_without_wp5(wp5x):
    """A3: both runs exit 0; every npz array of the run without wp5 is
    bitwise equal in the run with it except case_sha256, and every added
    array starts with wp5_; the manifests are equal once the G4 keys and
    reporting.wp5 are removed (so the gates and verification_passed are
    equal); resolved_config.json equal once reporting.wp5 is removed; the
    candidates equal (MW17)."""
    a, b = wp5x['runs']['without'], wp5x['runs']['with']
    assert a['rc'] == 0 and b['rc'] == 0
    za, zb = a['z'], b['z']
    assert set(za) <= set(zb) and all(k.startswith('wp5_') for k in set(zb) - set(za))
    assert {'wp5_rapid_slow_K', 'wp5_rapid_slow_prompt_only_K', 'wp5_rapid_slow_delayed_only_K',
            'wp5_backward_error', 'wp5_informative', 'wp5_gain_spread', 'wp5_phase_spread',
            'wp5_mode_ids', 'wp5_detector_ids', 'wp5_flavors'} <= set(zb)
    differ = [k for k in za if not (za[k].dtype == zb[k].dtype and za[k].shape == zb[k].shape
                                    and za[k].tobytes() == zb[k].tobytes())]
    assert differ == ['case_sha256']
    assert _g4(a['man']) == _g4(b['man'])
    assert a['man']['verification'] == b['man']['verification']
    assert a['man']['physics_sha256'] == b['man']['physics_sha256']
    assert a['man']['reporting']['candidates'] == b['man']['reporting']['candidates']
    assert len(a['man']['reporting']['candidates']) > 0
    rb = copy.deepcopy(b['resolved'])
    assert rb['reporting'].pop('wp5') == WP5_BLOCK
    assert rb == a['resolved']


def test_c3_record_scalars_are_the_primary_operators(wp5x):
    """C3: per replica the record's k, beta^op, beta_p3, Lambda_c^op and
    Lambda_TFM_p3 are bitwise the manifest's operators.primary per-replica
    values (the same operator); wp5_l_eff_s is the record's l_eff."""
    man, z = wp5x['runs']['with']['man'], wp5x['runs']['with']['z']
    sc = man['reporting']['wp5']['scalars']
    per = man['operators']['primary']['per_replica']
    assert man['reporting']['wp5']['labels'] == [p['replica'] for p in per]
    for r, p in enumerate(per):
        par = p['parameters']
        assert sc['k']['per_replica'][r] == p['k']
        assert sc['beta_op']['per_replica'][r] == par['operator']['beta']
        assert sc['beta_p3']['per_replica'][r] == par['p3']['beta']
        assert sc['Lambda_c_op_s']['per_replica'][r] == par['operator']['Lambda_c_s']
        assert sc['Lambda_TFM_p3_s']['per_replica'][r] == par['p3']['Lambda_TFM_s']
    assert z['wp5_l_eff_s'].tolist() == sc['l_eff_s']['per_replica']


def test_pooled_scalars_come_from_the_pooled_matrix_operator(wp5x):
    """The pooled scalars are those of the primary's pooled-matrix operator:
    k, beta^op and Lambda_c^op pooled equal the statistics record's pooled
    values bitwise (not a leave-one-out operator's, MI17); the k_d of
    record (OQ-P8-5) is the pooled k_d, its flag resolved; the replica mean,
    the per-replica values and flags beside it; the axes of the arrays
    (flavor, replica, omega) with R = 4 (MI19); identities and C1 hold."""
    man, z = wp5x['runs']['with']['man'], wp5x['runs']['with']['z']
    w = man['reporting']['wp5']
    st = man['reporting']['statistics']['scalars']
    for name in ('k', 'beta_op', 'Lambda_c_op_s'):
        assert w['scalars'][name]['pooled'] == st[name]['pooled'], name
    kd = w['scalars']['k_d']
    assert w['k_d_resolution']['pooled']['resolved'] is True
    assert kd['of_record'] == kd['pooled'] == w['k_d_resolution']['of_record']
    assert 'pooled-matrix' in kd['of_record_basis']
    assert len(kd['per_replica']) == 4 and kd['mean'] == float(np.mean(kd['per_replica']))
    assert kd['per_replica_resolved'] == [w['k_d_resolution']['per_replica'][lab]['resolved']
                                          for lab in w['labels']]
    assert z['wp5_backward_error'].shape == (3, 4, 13)
    assert z['wp5_rapid_slow_K'].shape == (4, 13, 2, 2)
    assert z['wp5_gain_spread'].shape == (13, 2, 2) and z['wp5_informative'].shape == (13,)
    assert w['identities']['all_hold'] is True and w['consistency']['all_hold'] is True
    assert set(w['identities']['per_replica']) == set(w['labels']) | {'pooled'}
    assert w['used_by'] == wp5.USED_BY
    assert w['rapid_slow']['intersection_with_claim_band']['n_claimed'] == int(
        z['claim_claimed'].sum())
    ovf = w['overflow_sensitivity']
    assert set(ovf['per_replica']) == set(w['labels'])
    for key in ('O0', 'O1', 'O2', 'O3'):
        assert ovf['ratio_to_l_eff_s'][key]['per_replica'] == [
            ovf['per_replica'][lab]['readings'][key]['ratio_to_l_eff_s'] for lab in w['labels']]


def test_wp5_informative_band_recomputed_from_the_npz(wp5x):
    """The informative mask and the spreads, recomputed from the npz: the
    replica means of wp5_rapid_slow_K against the primary K on the wp5
    observables (strict 2 % / 0.02 rad)."""
    z = wp5x['runs']['with']['z']
    k = z['K']                                    # (R, omega, det, mode) of the case
    case_dets = [d['id'] for d in wp5x['runs']['with']['resolved']['detectors']]
    case_modes = [m['id'] for m in wp5x['runs']['with']['resolved']['modes']]
    jd = [case_dets.index(d) for d in WP5_BLOCK['detectors']]
    jm = [case_modes.index(m) for m in WP5_BLOCK['modes']]
    kp = k[:, :, jd][:, :, :, jm].mean(axis=0)
    ks = z['wp5_rapid_slow_K'].mean(axis=0)
    q = ks / kp
    gain, phase = np.abs(np.abs(q) - 1), np.abs(np.angle(q))
    assert np.max(np.abs(z['wp5_gain_spread'] - gain)) <= 1e-15
    assert np.max(np.abs(z['wp5_phase_spread'] - phase)) <= 1e-15
    # every point decided far from the bounds (no rounding-level decision)
    assert np.all(np.abs(gain.max(axis=(1, 2)) - 0.02) > 1e-9)
    assert np.all(np.abs(phase.max(axis=(1, 2)) - 0.02) > 1e-9)
    # the decisions of this configuration, pinned with their margins: informative from 0.01
    # to 10 rad/s (worst spread there 1.0e-2, the phase at 10 rad/s), not from 31.6 rad/s
    # (smallest worst spread 3.5e-2), in the replica means and in each of the four replicas
    worst = np.maximum(gain.max(axis=(1, 2)), phase.max(axis=(1, 2)))
    assert worst[:7].max() < 0.6 * 0.02 and worst[7:].min() > 1.5 * 0.02
    head = wp5x['runs']['with']['man']['reporting']['wp5']['rapid_slow']['informative_band'][
        'headline']
    assert head['run_rad_s'] == [0.01, 10.0] and head['n_points'] == 7
    assert z['wp5_informative_n_replicas'].tolist() == [4] * 7 + [0] * 6
    assert z['wp5_informative'].tolist() == ((gain < 0.02) & (phase < 0.02)).all(
        axis=(1, 2)).tolist()


def test_vs_pk_own_spreads_recomputed_from_the_npz(wp5x):
    """REV-f661e86-02: rapid_slow against PK(tfm_own), replica means of
    wp5_rapid_slow_K and wp5_pk_own_K: per observable the largest gain and
    phase spreads and where they are, per band and observable the maxima,
    and the rule's count, recomputed here; the primary's own spreads against
    PK differ (VM15 would report those)."""
    z, man = wp5x['runs']['with']['z'], wp5x['runs']['with']['man']
    vs = man['reporting']['wp5']['rapid_slow']['vs_pk_own']
    ks, pk = z['wp5_rapid_slow_K'].mean(axis=0), z['wp5_pk_own_K'].mean(axis=0)
    w = OM

    def spreads(a, b):
        q = a / b
        return np.abs(np.abs(q) - 1.0), np.abs(np.angle(q))
    gain, phase = spreads(ks, pk)
    for j, dn in enumerate(WP5_BLOCK['detectors']):
        for i, mn in enumerate(WP5_BLOCK['modes']):
            rec = vs['per_observable'][f'{dn}/{mn}']
            g, ph = gain[:, j, i], phase[:, j, i]
            assert abs(rec['gain_spread_max'] - g.max()) <= 1e-15
            assert abs(rec['phase_spread_max_rad'] - ph.max()) <= 1e-15
            assert rec['omega_at_gain_max'] == float(w[int(np.argmax(g))])
            assert rec['omega_at_phase_max'] == float(w[int(np.argmax(ph))])
            for lab, lo, hi in tfm_exports.BANDS:
                m = band_mask(w, lo, hi)
                got = vs['per_observable_per_band'][f'{dn}/{mn}'][lab]
                if not m.any():
                    assert got is None
                    continue
                assert abs(got['gain_spread_max'] - g[m].max()) <= 1e-15
                assert abs(got['phase_spread_max_rad'] - ph[m].max()) <= 1e-15
    assert np.all(np.abs(gain.max(axis=(1, 2)) - 0.02) > 1e-9)
    assert np.all(np.abs(phase.max(axis=(1, 2)) - 0.02) > 1e-9)
    assert vs['n_informative'] == int(((gain < 0.02) & (phase < 0.02)).all(axis=(1, 2)).sum())
    assert vs['operands'].startswith('replica means: rapid_slow against PK(tfm_own)')
    # the primary's spreads against PK are not these (the ones VM15 would report)
    case_dets = [d['id'] for d in wp5x['runs']['with']['resolved']['detectors']]
    case_modes = [m['id'] for m in wp5x['runs']['with']['resolved']['modes']]
    kp = z['K'][:, :, [case_dets.index(d) for d in WP5_BLOCK['detectors']]][
        :, :, :, [case_modes.index(m) for m in WP5_BLOCK['modes']]].mean(axis=0)
    gp, pp = spreads(kp, pk)
    assert np.max(np.abs(gp - gain)) > 1e-4 and np.max(np.abs(pp - phase)) > 1e-4


def _break_w2_for(target):
    """A _pp_pair whose l_eff is 3 x its largest type-0 mean (W2 broken) on the
    operators ``target(op)`` selects, unchanged on the others."""
    real = wp5._pp_pair

    def pp(op):
        out = dict(real(op))
        if target(op):
            out['l_eff'] = 3.0 * float(np.max(out['t']))
        return out
    return pp


def _is_pooled_matrix(op):
    prov = getattr(op, 'provenance', {}) or {}
    return 'pooled_replicas' in prov and 'left_out' not in prov


def test_on_pooled_checks_the_pooled_identities(monkeypatch):
    """ExportsEvaluation.on_pooled evaluates the pooled-matrix scalars with
    W1 and W2 checked (card: W1 per replica and pooled): a broken W2 raises
    TFMDataError (REV-f661e86-03, VM9); without reporting.wp5 nothing runs."""
    monkeypatch.setattr(wp5, '_pp_pair', _break_w2_for(lambda op: True))
    op = build(two_bin())
    ev = types.SimpleNamespace(wp5=dict(WP5_BLOCK), wp5_pooled=None)
    with pytest.raises(TFMDataError, match='W2'):
        tfm_exports.ExportsEvaluation.on_pooled(ev, op)
    ev = types.SimpleNamespace(wp5=None, wp5_pooled=None)
    tfm_exports.ExportsEvaluation.on_pooled(ev, op)
    assert ev.wp5_pooled is None


def test_a_broken_pooled_identity_exits_2(wp5x, tmp_path, monkeypatch, capsys):
    """W2 broken on the pooled-matrix operator only (the replica operators
    unchanged): run_tfm exits 2 with nothing written (VM9)."""
    monkeypatch.setattr(wp5, '_pp_pair', _break_w2_for(_is_pooled_matrix))
    rc, man, z = _run_patched(wp5x, tmp_path, monkeypatch, 'out')
    assert rc == 2 and man is None and z is None
    assert 'W2' in capsys.readouterr().err



def _run_patched(ex, tmp, monkeypatch, tag):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)
    case = P5.p5x_case(ex, tmp, name='p8x', edits={('reporting', 'wp5'): copy.deepcopy(WP5_BLOCK)})
    return P5._run(case, tmp / tag)


def test_wp5_solves_stay_out_of_the_backward_error_gate(wp5x, tmp_path, monkeypatch):
    """Every WP5 solve's backward error raised to 5e-13 (below the 1e-12
    limit, above every solve of the case): exit 0, W5 records 5e-13 and the
    backward_error gate is bitwise the run without wp5 (MW26); raised to
    5e-12: W5 broken, exit 2 and nothing written."""
    real = wp5.solve

    def raised(level):
        def fn(op, omega, m=None, d=None, **kw):
            r = real(op, omega, m, d, **kw)
            r.backward_error = np.maximum(r.backward_error, level)
            return r
        return fn
    monkeypatch.setattr(wp5, 'solve', raised(5e-13))
    rc, man, z = _run_patched(wp5x, tmp_path / 'lo', monkeypatch, 'out')
    ref = wp5x['runs']['without']['man']['verification']['gates']['backward_error']
    assert ref['max'] < 5e-13
    assert rc == 0 and man['verification']['gates']['backward_error'] == ref
    w5 = man['reporting']['wp5']['identities']['per_replica']
    assert all(v['W5']['value'] == 5e-13 and v['W5']['holds'] for k, v in w5.items()
               if k != 'pooled')
    monkeypatch.setattr(wp5, 'solve', raised(5e-12))
    rc, man, z = _run_patched(wp5x, tmp_path / 'hi', monkeypatch, 'out')
    assert rc == 2 and man is None and z is None


def test_a_broken_identity_exits_2_and_publishes_nothing(wp5x, tmp_path, monkeypatch, capsys):
    """The split complex step monkeypatched so W3a breaks: run_tfm exits 2,
    names the identity, and writes no manifest or npz (MW18)."""
    real = wp5.complex_step_residue

    def broken(op, h=wp5.COMPLEX_STEP_H):
        r = dict(real(op, h))
        r['delay_rel'] = -3e-12
        return r
    monkeypatch.setattr(wp5, 'complex_step_residue', broken)
    rc, man, z = _run_patched(wp5x, tmp_path, monkeypatch, 'out')
    assert rc == 2 and man is None and z is None
    assert 'W3a' in capsys.readouterr().err


def test_without_statistics_there_is_no_k_d_of_record(wp5x, tmp_path, monkeypatch):
    """Without reporting.statistics (no pooled-matrix estimate) the pooled
    scalars are omitted with a note and there is no k_d of record."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)
    case = P5.p5x_case(wp5x, tmp_path, name='p8x_nostats',
                       edits={('reporting', 'wp5'): copy.deepcopy(WP5_BLOCK)})
    d = yaml.safe_load(Path(case).read_text())
    del d['reporting']['statistics']
    case = P5.write_case(case, d)
    rc, man, z = P5._run(case, tmp_path / 'out')
    assert rc == 0
    w = man['reporting']['wp5']
    kd = w['scalars']['k_d']
    assert kd['of_record'] is None and 'no pooled-matrix estimate' in kd['of_record_basis']
    assert 'pooled' not in kd and 'pooled_estimate true' in w['pooled']
    assert 'pooled' not in w['identities']['per_replica']



# ============================================================ H. run_tfm on a kernel-set case

@pytest.fixture(scope='module')
def wp5ks(wp5x):
    """REV-f661e86-01: R1's shape on the synthetic exports. The replicas,
    gate records and P2 kernel of wp5x; source.fixed_source a CE kernel set
    of three on mesh A (seeds 721-723, two of them tilted), so the primary has
    per-kernel operators; the R1 cross mesh with its own CE set of two (seeds
    721, 722); the claim band; run without and with reporting.wp5 (GIT_*
    removed). CE kernels from the P7b3 test module's builder."""
    p7b3 = _load('_tfm_c_p7b3_helpers_for_p8', ROOT / 'tests' / 'test_tfm_c_p7b3.py')
    tmp = wp5x['tmp'] / 'ks'
    tmp.mkdir()
    ce = {'a1': p7b3.make_ce(tmp, key='A', seed=721),
          'a2': p7b3.make_ce(tmp, key='A', seed=722, wiggle=0.25, phase=0.4),
          'a3': p7b3.make_ce(tmp, key='A', seed=723, wiggle=-0.15, phase=0.9),
          'r1': p7b3.make_ce(tmp, key='R1', seed=721),
          'r2': p7b3.make_ce(tmp, key='R1', seed=722, wiggle=0.2, phase=0.6)}
    ex = dict({k: v for k, v in wp5x.items() if k != 'runs'}, ce=ce)
    edits = {('source', 'fixed_source'): p7b3._set_block(ex, 'ksA', ('a1', 'a2', 'a3')),
             ('reporting', 'cross_mesh', 'operator'): {'shape_source': 'pooled'},
             ('reporting', 'cross_mesh', 'fixed_source'): p7b3._set_block(ex, 'ksR1',
                                                                          ('r1', 'r2'))}
    runs = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        for tag, extra in (('without', {}), ('with', {('reporting', 'wp5'): WP5_BLOCK})):
            case = P5.p5x_case(ex, tmp / tag, name='p8ks',
                               edits=copy.deepcopy({**edits, **extra}))
            rc, man, z = P5._run(case, tmp / tag / 'out')
            res = tmp / tag / 'out' / 'resolved_config.json'
            runs[tag] = {'rc': rc, 'man': man, 'z': z,
                         'resolved': json.loads(res.read_text()) if res.exists() else None}
    return {'runs': runs, 'ex': ex}


def test_kernel_set_case_a3_labels_and_claim_band_intersection(wp5ks):
    """On the kernel-set case (per-kernel operators of the source set, the
    cross set, the claim band): both runs exit 0 (WP5 runs on the replica
    primaries only, not on the per-kernel ones: VM17); A3 (every pre-existing
    array bitwise except case_sha256, kernel_set_K among them; only wp5_
    arrays added; the manifests equal under G4; the candidates equal;
    resolved_config.json equal without reporting.wp5); the record's labels are
    the four replicas, as the primary operators'; per replica k bitwise the
    primary operator's (C3); identities hold; the intersection with the claim
    band, its count and its run from 0.01 rad/s recomputed from the npz; the
    overflow sensitivity on the set's binding agrees with its time edges."""
    a, b = wp5ks['runs']['without'], wp5ks['runs']['with']
    assert a['rc'] == 0 and b['rc'] == 0
    za, zb = a['z'], b['z']
    assert 'kernel_set_K' in za and list(za['kernel_set_ids']) == ['ka1', 'ka2', 'ka3']
    assert set(za) <= set(zb) and all(k.startswith('wp5_') for k in set(zb) - set(za))
    differ = [k for k in za if not (za[k].dtype == zb[k].dtype and za[k].shape == zb[k].shape
                                    and za[k].tobytes() == zb[k].tobytes())]
    assert differ == ['case_sha256']
    assert _g4(a['man']) == _g4(b['man'])
    assert a['man']['reporting']['candidates'] == b['man']['reporting']['candidates']
    rb = copy.deepcopy(b['resolved'])
    assert rb['reporting'].pop('wp5') == WP5_BLOCK and rb == a['resolved']
    w = b['man']['reporting']['wp5']
    per = b['man']['operators']['primary']['per_replica']
    labels = [p['replica'] for p in per]
    assert len(labels) == 4 and w['labels'] == labels == list(zb['replica_labels'])
    assert set(w['identities']['per_replica']) == set(labels) | {'pooled'}
    assert w['identities']['all_hold'] is True
    assert w['scalars']['k']['per_replica'] == [p['k'] for p in per]
    assert zb['wp5_rapid_slow_K'].shape == (4, OM.size, 2, 2)
    assert zb['wp5_backward_error'].shape == (3, 4, OM.size)
    inf, cl = zb['wp5_informative'], zb['claim_claimed']
    both = inf & cl
    inter = w['rapid_slow']['intersection_with_claim_band']
    assert inter['n_points'] == int(both.sum()) and inter['n_claimed'] == int(cl.sum())
    assert inter['n_informative'] == int(inf.sum()) and inter['omega_rad_s'] == OM[both].tolist()
    assert both[0] and int(cl.sum()) > 0           # 0.01 rad/s informative and claimed
    end = 0
    while end + 1 < OM.size and both[end + 1]:
        end += 1
    assert inter['run_from_anchor']['run_rad_s'] == [0.01, float(OM[end])]
    for lab in labels:               # the set's pooled kernel has the 1 ms edge (index 4)
        o = w['overflow_sensitivity']['per_replica'][lab]
        assert o['computable'] and o['status'] == 'computed' and o['edge_index'] == 4
        assert abs(o['edge_s'] / 1e-3 - 1) <= 1e-12
    assert w['k_d_resolution']['pooled']['resolved'] in (True, False)
    assert w['scalars']['k_d']['of_record'] == (w['scalars']['k_d']['pooled']
                                                if w['k_d_resolution']['pooled']['resolved']
                                                else None)
