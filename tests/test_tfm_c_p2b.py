"""TFM-C P2b (msrnoise.tfm): perturbation modes, detectors with their direct
terms, and the state-space realization.

Card TASK-20261002-02, phase P2b (V0b, V1, V4, the modes / detectors /
realization criteria) and the orchestrator's detector decision of
2026-10-03: the production detector measures production at the physical
fission instant by default (``delayed_production='fission'``, every type
through its flight kernel), and ``'kinetics'`` (the P2a birth-instant
counting under ``delayed_kernel='instantaneous'``) is an explicit opt-in.
Everything runs on synthetic data built here (and one synthetic P3 export
written by the P1 test helpers into pytest's tmp_path); no OpenMC, no h5py,
nothing committed as data.

Expected values are derived here, independently of the package:

* **One-bin closed forms (V0b).** One bin, k = 1, ``F = 1/(1 + sT)``,
  ``Lambda = T``, absorption per birth 1 with its own kernel
  ``F_a = 1/(1 + s T_a)``, ``N = 1 - sum_f beta_f s/(lambda_f + s)``,
  ``D = s Lambda + sum_f beta_f s/(lambda_f + s)``. With ``K = F N`` (element
  delayed kernel), real births ``z = q/(1 - K)``, closure-B fictitious births
  ``q_B = -1`` (real births ``K q_B``):

  ========================  ===================  ==================  ===================
  mode                      births               production          absorption
  ========================  ===================  ==================  ===================
  source                    (1 + s Lambda)/D     1/D                 F_a (1 + sT)/D
  production_scaling (nu)   N (1 + s Lambda)/D   (1 + s Lambda)/D    F_a N (1 + sT)/D
  absorption (closure B)    -N/D                 -1/D                1 - F_a (1 + sT)/D
  births_scaling_tfmb_step  (1 + sT)/D           1/D                 --
  kernel_scaled             F N (1 + sT)/D       F N/D               --
  ========================  ===================  ==================  ===================

  The nu mode's direct term on production is 1 (the extra production at
  the fission instant); closure B's fictitious births enter production and
  absorption as ``R q_B`` and the extra absorption 1 enters absorption.
  Under ``delayed_kernel='instantaneous'``: ``K_i = (1 - beta) F + sum_f
  beta_f H_f``, ``1 - K_i = (1 - beta) sT/(1 + sT) + sum_f beta_f
  s/(lambda_f + s)``; the default production row is still F, the opt-in
  'kinetics' row ``(1 - beta) F + beta``.
* **Negative tests (card):** births ``tfmb_step/nu = 1/N``,
  ``kernel_scaled/nu = F``; production ``1/(1 + s Lambda)`` and ``N F^2``.
* **Multi-bin reference.** ``_Ref`` (the P2a test's ``_RefSystem``, imported
  by path, plus absorption built here): ``Ab^(h)[d, (h, b)] = sum_{t in h}
  ab[t, 0, d, b]/s_h[b]``, ``A0^(h)[d] = sum_b Ab x0``, closure-B births
  ``q_B[(h, d)] = -w_d A0^(h)[d]`` (absent groups folded onto the present
  ones in proportion to their own absorption), entry kernels from the P2a
  ``ref_kernel``, nu-mode source ``sum_i H_i w o G_i x0/k``, detector rows
  (births: region mask; production: ``(1/k) sum_i sum_{rows in region} G_i o
  F_i``; absorption: ``sum_{d in region} Ab F_a``), and the response
  ``R (I - K)^-1 q + direct`` from a dense inverse (normalization 'none' at
  every omega; 'critical' from 1 rad/s up, where a dense inverse is a
  reference).
* **V1.** ``t1_infinite_medium_1g`` / ``msr_1g_baseline`` read through
  ``msrnoise.config``; the reference is ``analytical.g_uniform_1g * Sigma_a/
  phi0`` on the case's own frequency grid. The instantaneous-delayed-kernel
  closed form is ``-F/(1 - K_i)``; its deviation from the element form is
  ``(1 - F) sum_f beta_f H_f/(1 - K_i)`` (~ lambda T beta/(beta + lambda T
  (1 - beta)) = 3.544e-5 near DC); the 'kinetics' opt-in multiplies the
  production by exactly ``1 + beta s T``.
* **V4.** The realization ``C (sI - A)^-1 B + D`` against ``tfm.solve``
  (the resolvent), plus its structure: state counts from the reference G,
  null vectors ``A x_null = 0``, ``psi_null^T A = 0`` and ``psi_null^T x_null``
  = the residue, poles.

Tolerances are the card's (V0b 1e-12, regional sums 1e-13, scale
invariance 1e-13, V1 1e-10, V4 1e-10). The dense-inverse reference is
asserted at 1e-10 ('none') and 1e-10 from 1 rad/s up ('critical').
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from msrnoise import analytical, config, noise, tfm
from msrnoise.detector import electronics_response
from msrnoise.tfm import kernels as kn
from msrnoise.tfm import realization as tfm_rz

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# P2a test helpers (the module object only: no test names imported):
# random_system, one_bin, _RefSystem, ref_kernel; P1 synthetic exports
P2A = _load('_tfm_c_p2a_helpers_for_p2b', ROOT / 'tests' / 'test_tfm_c_p2a.py')
P1 = P2A.P1

NF = 6
BETA_F6, LAM6 = P2A.BETA_F6, P2A.LAM6
FAMILIES = P2A.FAMILIES
T_GEN = P2A.T_GEN                  # msr_1g_baseline 1/(v Sigma_a) [s]
TA_GEN = 2.7e-4                    # one-bin absorption kernel mean [s] (!= T: observable)
OMEGA_V0 = np.logspace(-3.0, 4.0, 71)
GROUPINGS = ('blind', 'pooled', 'family')
CASE_V1 = ROOT / 'configs' / 'cases' / 't1_infinite_medium_1g.yaml'


def _rel(got, ref):
    """Pointwise max |got/ref - 1| (references here never vanish)."""
    return float(np.max(np.abs(np.asarray(got) / np.asarray(ref) - 1)))


def _rel_absmax(got, ref, axis=None):
    """max |got - ref| / max |ref| (abs-max denominator; per omega with axis)."""
    got, ref = np.asarray(got), np.asarray(ref)
    if axis is None:
        return float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    den = np.abs(ref).max(axis=axis, keepdims=True)
    return float(np.max(np.abs(got - ref) / den))


# ===================================================== one-bin closed forms

def one_bin_abs(beta_f, T=T_GEN, Ta=TA_GEN, c2=1.0, c2a=1.0):
    """The V0a one-bin system (k = 1, production per birth w_i w_j) plus its
    born-type absorption moments: one absorption per birth, mean Ta, c2a."""
    nu, de, mom = P2A.one_bin(beta_f, T, c2)
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    ab = np.zeros((w.size, 3, 1, 1))
    ab[:, 0, 0, 0] = w
    ab[:, 1, 0, 0] = w * Ta
    ab[:, 2, 0, 0] = w * Ta * Ta * (1.0 + c2a)
    return nu, de, mom, ab


MODES_V0B = ('source', 'production_scaling', 'absorption', 'births_scaling_tfmb_step',
             'kernel_scaled')
DETS_V0B = ('births', 'production', 'production_kinetics', 'absorption')


def v0b_modes():
    return [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.AbsorptionMode(one_group=True),
            tfm.BirthsScalingTFMBStep(), tfm.KernelScaledMode()]


def v0b_detectors():
    return [tfm.Detector('births'), tfm.Detector('production'),
            tfm.Detector('production', delayed_production='kinetics'),
            tfm.Detector('absorption')]


def closed_v0b(beta_f, lam, s, delayed_kernel='element', T=T_GEN, Ta=TA_GEN):
    """{(detector, mode): K(s)} of the one-bin system (module docstring).
    The element forms are the card's literal V0b expressions; the generic
    derivation (z = q/(1 - K), rows and direct terms) gives them too and is
    used for the instantaneous delayed kernel and the other cells."""
    s = np.asarray(s, dtype=complex)
    F, Fa = 1.0 / (1.0 + s * T), 1.0 / (1.0 + s * Ta)
    beta = beta_f.sum()
    hs = np.sum(beta_f * s[:, None] / (lam + s[:, None]), axis=1)      # sum beta_f s/(l + s)
    bh = np.sum(beta_f * lam / (lam + s[:, None]), axis=1)             # sum beta_f H_f
    N = 1.0 - hs
    D = s * T + hs
    if delayed_kernel == 'element':
        K, omk = F * N, D / (1.0 + s * T)
        r_kin = F
    else:
        K = (1.0 - beta) * F + bh
        omk = (1.0 - beta) * s * T / (1.0 + s * T) + hs
        r_kin = (1.0 - beta) * F + beta
    rows = {'births': 1.0, 'production': F, 'production_kinetics': r_kin, 'absorption': Fa}
    # (real births q, fictitious q_B, direct production, direct absorption)
    src = {'source': (1.0, 0.0, 0.0, 0.0), 'production_scaling': (N, 0.0, 1.0, 0.0),
           'absorption': (-K, -1.0, 0.0, 1.0), 'births_scaling_tfmb_step': (1.0, 0.0, 0.0, 0.0),
           'kernel_scaled': (K, 0.0, 0.0, 0.0)}
    out = {}
    for m, (q, qb, dp, da) in src.items():
        z = q / omk
        out[('births', m)] = z * np.ones_like(s)
        for d in ('production', 'production_kinetics'):
            out[(d, m)] = rows[d] * (z + qb) + dp
        out[('absorption', m)] = Fa * (z + qb) + da
    if delayed_kernel == 'element':
        card = {('births', 'production_scaling'): N * (1 + s * T) / D,
                ('production', 'production_scaling'): (1 + s * T) / D,
                ('births', 'absorption'): -N / D,
                ('production', 'absorption'): -1.0 / D,
                ('births', 'source'): (1 + s * T) / D,
                ('production', 'source'): 1.0 / D,
                ('absorption', 'source'): Fa * (1 + s * T) / D,
                ('absorption', 'production_scaling'): Fa * N * (1 + s * T) / D,
                ('absorption', 'absorption'): 1.0 - Fa * (1 + s * T) / D}
        for key, val in card.items():
            assert _rel(out[key], val) <= 1e-13, key        # the derivation is the card's
            out[key] = val
        out[('production_kinetics', 'production_scaling')] = card[('production',
                                                                    'production_scaling')]
        out[('production_kinetics', 'absorption')] = card[('production', 'absorption')]
        out[('production_kinetics', 'source')] = card[('production', 'source')]
    return out, {'F': F, 'Fa': Fa, 'N': N, 'D': D, 'beta': beta}


def _check_v0b(r, ref, tol, where):
    assert r.detectors == list(DETS_V0B) and r.modes == list(MODES_V0B)
    for di, d in enumerate(DETS_V0B):
        for mi, m in enumerate(MODES_V0B):
            val = ref[(d, m)]
            assert _rel(r.K[:, di, mi], val) <= tol, (where, d, m, _rel(r.K[:, di, mi], val))


@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('grouping', GROUPINGS)
def test_v0b_one_bin_closed_forms_every_mode_and_detector(C, grouping):
    """V0b: the card's rows (nu births N(1 + s Lambda)/D, nu production
    (1 + s Lambda)/D, closure-B births -N/D, closure-B production -1/D) and
    every other (detector, mode) cell of the one-bin system (absorption
    detector, flagged variants, the 'kinetics' production opt-in) to <= 1e-12
    over 1e-3 .. 1e4 rad/s; production kernel forms exponential, two_moment
    and gamma (all 1/(1 + sT) at c2 = 1) with the same absorption kernel
    form; delayed_kernel element and instantaneous; forward and adjoint."""
    bf, lam = FAMILIES[C]
    nu, de, mom, ab = one_bin_abs(bf)
    s = 1j * OMEGA_V0
    for policy in ('exponential', 'two_moment', 'gamma'):
        for dk in ('element', 'instantaneous'):
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                             kernel_policy=policy, delayed_kernel=dk,
                                             absorption=ab, absorption_kernel=policy)
            assert abs(op.k - 1.0) <= 1e-14
            ref, _ = closed_v0b(bf, lam, s, dk)
            for adjoint in (False, True):
                r = tfm.solve(op, OMEGA_V0, v0b_modes(), v0b_detectors(), adjoint=adjoint)
                assert r.method['solve'] == ('adjoint' if adjoint else 'forward')
                _check_v0b(r, ref, 1e-12, (policy, dk, adjoint))
                assert r.backward_error.max() <= 1e-12
                assert r.method['flagged_modes'] == ['births_scaling_tfmb_step',
                                                     'kernel_scaled']


@pytest.mark.parametrize('C', [1, 6])
def test_v0b_nu_mode_type_variants_are_linear_and_closed_form(C):
    """The nu mode's 'prompt' and 'delayed' variants (and explicit type
    lists) sum to 'all'; prompt: births (1 - beta)/(1 - K), production
    F (1 - beta)/(1 - K) + (1 - beta); delayed: source sum_f beta_f H_f,
    direct beta (one bin, family grouping, <= 1e-12)."""
    bf, lam = FAMILIES[C]
    nu, de, mom, ab = one_bin_abs(bf)
    s = 1j * OMEGA_V0
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family', absorption=ab)
    modes = [tfm.ProductionScalingMode(), tfm.ProductionScalingMode('prompt'),
             tfm.ProductionScalingMode('delayed'), tfm.ProductionScalingMode([0]),
             tfm.ProductionScalingMode(list(range(1, C + 1)))]
    assert [m.name for m in modes] == ['production_scaling', 'production_scaling:prompt',
                                       'production_scaling:delayed', 'production_scaling:0',
                                       'production_scaling:' + ','.join(
                                           str(i) for i in range(1, C + 1))]
    dets = [tfm.Detector('births'), tfm.Detector('production')]
    r = tfm.solve(op, OMEGA_V0, modes, dets)
    _, c = closed_v0b(bf, lam, s)
    beta, F, D = c['beta'], c['F'], c['D']
    omk = D / (1 + s * T_GEN)
    assert _rel(r.K[:, 0, 1], (1 - beta) / omk) <= 1e-12
    assert _rel(r.K[:, 1, 1], F * (1 - beta) / omk + (1 - beta)) <= 1e-12
    bh = np.sum(bf * lam / (lam + s[:, None]), axis=1)
    assert _rel(r.K[:, 0, 2], bh / omk) <= 1e-12
    assert _rel(r.K[:, 1, 2], F * bh / omk + beta) <= 1e-12
    assert _rel_absmax(r.K[:, :, 1] + r.K[:, :, 2], r.K[:, :, 0], axis=1) <= 1e-13
    assert _rel(r.K[:, :, 3], r.K[:, :, 1]) <= 1e-14 and _rel(r.K[:, :, 4], r.K[:, :, 2]) <= 1e-14


@pytest.mark.parametrize('C', [1, 6])
@pytest.mark.parametrize('dk', ['element', 'instantaneous'])
def test_v0b_high_frequency_limit(C, dk):
    """High-frequency limit at omega T = 1e8 (and 1e6, 1e7): the solver
    matches the closed forms to <= 1e-12 in every cell (incl. the 1e-8-small
    closure-B births and the kernel-scaled rows), and the nu-mode births
    response tends to the prompt fraction, |K - (1 - beta)| <= 2/(omega T)."""
    bf, lam = FAMILIES[C]
    nu, de, mom, ab = one_bin_abs(bf)
    w = np.array([1e6, 1e7, 1e8]) / T_GEN
    for grouping in GROUPINGS:
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         delayed_kernel=dk, absorption=ab)
        ref, c = closed_v0b(bf, lam, 1j * w, dk)
        for adjoint in (False, True):
            r = tfm.solve(op, w, v0b_modes(), v0b_detectors(), adjoint=adjoint)
            _check_v0b(r, ref, 1e-12, (grouping, adjoint))
            nb = r.K[:, 0, 1]
            assert np.all(np.abs(nb - (1 - c['beta'])) <= 2.0 / (w * T_GEN)), (grouping, nb)
        # and the bound is not vacuous: the deviation is O(1/(omega T))
        assert np.all(np.abs(nb - (1 - c['beta'])) >= 0.1 / (w * T_GEN))
    assert np.max(np.abs(ref[('births', 'absorption')])) <= 2e-6       # O(1/(omega T))


def test_v0b_negative_tests_flagged_variants_against_the_nu_mode():
    """Negative tests (card): on births, births_scaling_tfmb_step / nu = 1/N(s)
    and kernel_scaled / nu = F(s); on production the ratios are 1/(1 + s
    Lambda) and N F^2 (no direct term), <= 1e-12 over 1e-3 .. 1e4 rad/s; the
    variants are flagged (describe, unit, method) and not physical kinds."""
    for C in (1, 6):
        bf, lam = FAMILIES[C]
        nu, de, mom, ab = one_bin_abs(bf)
        s = 1j * OMEGA_V0
        _, c = closed_v0b(bf, lam, s)
        F, N = c['F'], c['N']
        for grouping in GROUPINGS:
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, absorption=ab)
            modes = [tfm.ProductionScalingMode(), tfm.BirthsScalingTFMBStep(),
                     tfm.KernelScaledMode()]
            r = tfm.solve(op, OMEGA_V0, modes, [tfm.Detector('births'),
                                                 tfm.Detector('production')])
            assert _rel(r.K[:, 0, 1] / r.K[:, 0, 0], 1.0 / N) <= 1e-12
            assert _rel(r.K[:, 0, 2] / r.K[:, 0, 0], F) <= 1e-12
            assert _rel(r.K[:, 1, 1] / r.K[:, 1, 0], 1.0 / (1 + s * T_GEN)) <= 1e-12
            assert _rel(r.K[:, 1, 2] / r.K[:, 1, 0], N * F * F) <= 1e-12
            assert r.method['flagged_modes'] == ['births_scaling_tfmb_step', 'kernel_scaled']
            info = r.extra['mode_info']
            assert [m['flagged'] for m in info] == [False, True, True]
            assert all('flagged variant' in m['note'] for m in info[1:])
            assert all('flagged variant' in r.units['modes'][m] for m in r.modes[1:])
    assert set(tfm.FLAGGED_MODE_KINDS) == {'births_scaling_tfmb_step', 'kernel_scaled'}
    assert not set(tfm.FLAGGED_MODE_KINDS) & set(tfm.MODE_KINDS)
    assert set(tfm.MODE_KINDS) == {'source', 'production_scaling', 'absorption'}
    for kind in tfm.FLAGGED_MODE_KINDS:
        assert tfm.make_mode(kind).flagged
    for kind in tfm.MODE_KINDS:
        assert not tfm.make_mode(kind).flagged


# ======================================================= multi-bin reference

def absorbing_system(seed, n=5, k_target=1.37, status3=False, negative=True,
                     c2a=(0.4, 1.0, 2.5)):
    """P2a random born-type arrays plus born-type absorption moments
    ab (T, 3, n, n): per source neutron (the joint normalization), born type
    t in born bin b absorbs 0.98 neutrons, spread over dest bins at random
    (absorption also in bins without births), mean times 1e-5 .. 3e-4 s and
    c2 from c2a (gamma, exponential-like H2 at c2 = 1, H2)."""
    nu, de, lam, mom = P2A.random_system(seed, n=n, k_target=k_target, status3=status3,
                                         negative=negative)
    s = P2A._RefSystem(nu, de, lam, mom, 'family').s            # (born type, bin)
    rng = np.random.default_rng(1000 + seed)
    t = NF + 1
    p = rng.uniform(0.1, 1.0, (t, n, n)) * (rng.uniform(size=(t, n, n)) > 0.25)
    p[:, np.arange(n), np.arange(n)] += 0.1
    p = 0.98 * p / p.sum(axis=1, keepdims=True)                  # (t, dest, born)
    a0 = p * s[:, None, :]
    ta = 10 ** rng.uniform(-5.0, -3.5, (t, n, n))
    c2 = rng.choice(np.asarray(c2a), (t, n, n))
    ab = np.stack([a0, a0 * ta, a0 * ta * ta * (1.0 + c2)], axis=1)
    return nu, de, lam, mom, ab


class _AbsRef:
    """Absorption per birth on the reference states (module docstring)."""

    def __init__(self, ref, ab):
        n, nst = ref.n, ref.nst
        nt = ab.shape[0]
        self.ref = ref
        self.Ab = np.zeros((n, nst))
        self.m = np.zeros((3, n, nst))
        for k, (h, b) in enumerate(ref.states):
            mem = [t for t in ref.groups[h] if t < nt]
            m = ab[mem][:, :, :, b].sum(axis=0)                 # (3, dest)
            self.m[:, :, k] = m
            self.Ab[:, k] = m[0] / ref.sg[h, b]
        self.ng = len(ref.groups)
        self.A0g = np.zeros((self.ng, n))
        for k, (h, b) in enumerate(ref.states):
            self.A0g[h] += self.Ab[:, k] * ref.x0[k]
        self.A0 = self.A0g.sum(axis=0)
        self.pos = {st: k for k, st in enumerate(ref.states)}
        self.total_m0 = float(ab[:, 0].sum())

    def F(self, s, form='two_moment'):
        out = np.ones(self.Ab.shape, dtype=complex)
        nz = self.m[0] > 0
        if complex(s) != 0:
            out[nz] = P2A.ref_kernel(self.m[0][nz], self.m[1][nz], self.m[2][nz], s, form)
        return out

    def row(self, s, mask, form='two_moment'):
        return (np.asarray(mask, float)[:, None] * self.Ab * self.F(s, form)).sum(axis=0)

    def q_B(self, w):
        """Closure-B fictitious births -w_d A0^(h)[d] on (h, d); groups absent
        from bin d folded onto the present ones by their own absorption."""
        n = self.ref.n
        q = np.zeros(self.ref.nst, dtype=complex)
        moved_tot = 0.0
        for d in range(n):
            col = w[d] * self.A0g[:, d]
            if not np.any(col != 0):
                continue
            present = [h for h in range(self.ng) if (h, d) in self.pos]
            if not present:
                raise LookupError(f'bin {d} absorbs without births')
            moved = sum(col[h] for h in range(self.ng) if (h, d) not in self.pos)
            moved_tot += abs(moved)
            base = np.array([self.A0g[h, d] for h in present])
            for h, bh in zip(present, base):
                q[self.pos[(h, d)]] = -(col[h] + moved * bh / base.sum())
        return q, moved_tot


def _bins_mask(n, region):
    m = np.zeros(n, dtype=bool)
    if region is None:
        m[:] = True
    else:
        m[np.asarray(region, dtype=int)] = True
    return m


def _weights(n, mode):
    w = np.ones(n, dtype=complex) if mode.shape is None else np.asarray(mode.shape, complex)
    return w * _bins_mask(n, mode.region)


def ref_response(ref, aref, omega, modes, dets, form='two_moment', dk='element',
                 k_norm=None, aform='two_moment'):
    """K[omega, detector, mode] of the reference: R (I - K)^-1 q + direct."""
    k_norm = ref.k if k_norm is None else k_norm
    n, nst = ref.n, ref.nst
    sb = ref.state_bin
    x0 = ref.x0
    P = [ref.G[i] @ x0 / k_norm for i in range(ref.c + 1)]
    prompt = ref.state_group == ref.gof[0]

    def f_flight(i, s):
        return ref.F(i, s, form)

    def f_kin(i, s):
        return ref.F(i, s, form if (i == 0 or dk == 'element') else 'instantaneous')

    def det_row(d, s):
        mask = _bins_mask(n, d.region)
        if d.kind == 'births':
            r = mask[sb].astype(complex)
        elif d.kind == 'absorption':
            r = aref.row(s, mask, aform)
        else:
            fk = f_kin if d.delayed_production == 'kinetics' else f_flight
            r = sum(ref.G[i] * (fk(i, s) if complex(s) != 0 else 1.0)
                    for i in range(ref.c + 1)) / k_norm
            r = (mask[sb][:, None] * r).sum(axis=0)
        return r

    def own_scale(d):
        if d.normalize == 'absolute':
            return 1.0
        return 1.0 / float(np.real(det_row(d, 0.0) @ x0))

    out = np.zeros((len(omega), len(dets), len(modes)), dtype=complex)
    for wi, w_ in enumerate(omega):
        s = 1j * w_
        kk = ref.K(s, form, dk, k_norm)
        a = np.eye(nst) - kk
        hs = ref.H(s)
        rows = [det_row(d, s) for d in dets]
        for mi, m in enumerate(modes):
            w = _weights(n, m)
            qb = None
            extra_p = extra_a = None
            if m.kind == 'source':
                q = np.where(prompt, x0, 0.0) / x0[prompt].sum() * _bins_mask(n, m.region)[sb]
            elif m.kind == 'production_scaling':
                idx = {'all': list(range(ref.c + 1)), 'prompt': [0],
                       'delayed': list(range(1, ref.c + 1))}.get(m.types, m.types)
                q = sum(hs[i] * w[sb] * P[i] for i in idx)
                extra_p = sum(w[sb] * P[i] for i in idx)
            elif m.kind == 'absorption':
                qb, _ = aref.q_B(w)
                q = kk @ qb
                extra_a = w * aref.A0
            elif m.kind == 'births_scaling_tfmb_step':
                q = w[sb] * x0
            else:                                                   # kernel_scaled
                q = w[sb] * (kk @ x0)
            z = np.linalg.solve(a, q)
            for di, d in enumerate(dets):
                val = rows[di] @ z
                mask = _bins_mask(n, d.region)
                if d.kind != 'births' and qb is not None:
                    val += rows[di] @ qb
                if d.kind == 'production' and extra_p is not None:
                    val += mask[sb] @ extra_p
                if d.kind == 'absorption' and extra_a is not None:
                    val += mask @ extra_a
                e = 1.0 if d.electronics is None else electronics_response(
                    np.array([w_]), **d.electronics)[0]
                out[wi, di, mi] = val * own_scale(d) * e
    return out


def _mb_modes(n, rng):
    w = rng.uniform(0.5, 1.5, n) * np.exp(1j * rng.uniform(-1, 1, n))   # complex shape
    return [tfm.SourceMode(), tfm.SourceMode(region=[1, 3]),
            tfm.ProductionScalingMode(), tfm.ProductionScalingMode('delayed', shape=w),
            tfm.ProductionScalingMode([0, 2], region=[0, 2, 4]),
            tfm.AbsorptionMode(), tfm.AbsorptionMode(shape=w), tfm.AbsorptionMode(region=[2]),
            tfm.BirthsScalingTFMBStep(region=[1]), tfm.KernelScaledMode(shape=w)]


def _mb_dets():
    return [tfm.Detector('births'), tfm.Detector('births', [0, 3], normalize='own'),
            tfm.Detector('production'), tfm.Detector('production', [1, 2]),
            tfm.Detector('production', delayed_production='kinetics'),
            tfm.Detector('production', normalize='own'),
            tfm.Detector('absorption'), tfm.Detector('absorption', [4]),
            tfm.Detector('absorption', normalize='own'),
            tfm.Detector('production', [3], electronics={'gain': 2.0, 'time_constant_s': 1e-3,
                                                          'delay_s': 2e-4})]


@pytest.mark.parametrize('dk', ['element', 'instantaneous'])
@pytest.mark.parametrize('grouping', GROUPINGS)
def test_multibin_modes_and_detectors_against_the_dense_reference(grouping, dk):
    """Every mode (source, nu all/delayed with a complex shape/types with a
    region, closure B uniform/shaped/regional, both flagged variants) on
    every detector (births, production at the fission instant and the
    'kinetics' opt-in, absorption; regions, 'own' normalization,
    electronics) equals the independent reference R (I - K)^-1 q + direct:
    normalization 'none' (k = 0.7) at 1e-3 .. 1e4 rad/s and 'critical'
    (k = 1.37) from 1 rad/s up, <= 1e-10 (per-omega abs-max), forward and
    adjoint."""
    rng = np.random.default_rng(42)
    for norm, kt, w in (('none', 0.7, np.logspace(-3, 4, 8)),
                        ('critical', 1.37, np.logspace(0, 4, 5))):
        nu, de, lam, mom, ab = absorbing_system(21, n=5, k_target=kt)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         normalization=norm, delayed_kernel=dk, absorption=ab)
        ref = P2A._RefSystem(nu, de, lam, mom, grouping)
        aref = _AbsRef(ref, ab)
        modes, dets = _mb_modes(5, rng), _mb_dets()
        k_norm = 1.0 if norm == 'none' else ref.k
        want = ref_response(ref, aref, w, modes, dets, dk=dk, k_norm=k_norm)
        for adjoint in (False, True):
            r = tfm.solve(op, w, modes, dets, adjoint=adjoint)
            assert _rel_absmax(r.K, want, axis=(1, 2)) <= 1e-10, (norm, adjoint)
            assert r.backward_error.max() <= 1e-12
        # every cell carries signal (no vacuous column or row)
        assert np.all(np.abs(want).max(axis=0) > 1e-8)


def test_absorption_data_matches_the_reference_and_is_not_divided_by_k():
    """AbsorptionData: steady absorption per birth by group and bin
    (A0^(h)[d]) and the per-state rows equal the reference; not divided by
    k (normalization 'none' and 'critical' give the same rows, and scaling
    the production by 1.37 leaves them unchanged); record() JSON-ready with
    the totals; the closure-B fictitious births are -w A0 per (group, bin)."""
    nu, de, lam, mom, ab = absorbing_system(5, n=5)
    for grouping in GROUPINGS:
        ref = P2A._RefSystem(nu, de, lam, mom, grouping)
        aref = _AbsRef(ref, ab)
        ops = [tfm.TFMOperator.from_arrays(nu * c, de * c, lam, mom.scaled(c), grouping=grouping,
                                           normalization=norm, absorption=ab)
               for c, norm in ((1.0, 'critical'), (1.0, 'none'), (1.37, 'critical'))]
        for op in ops:
            a = op.absorption
            assert _rel_absmax(a.steady_by_group, aref.A0g) <= 1e-13
            assert _rel_absmax(a.steady, aref.A0) <= 1e-13
            for s in (0.0, 3j, 3e3j):
                mask = np.arange(5) % 2 == 0
                assert _rel_absmax(a.row(s, mask), aref.row(s, mask)) <= 1e-12, s
            q, _ = aref.q_B(np.ones(5))
            assert _rel_absmax(tfm.AbsorptionMode().fictitious(op), q) <= 1e-13
        rec = ops[0].record()['absorption']
        json.dumps(rec)
        assert abs(rec['steady_absorption_per_birth'] / aref.A0.sum() - 1) <= 1e-13
        assert 0.9 < rec['steady_absorption_per_birth'] < 1.0
        assert rec['bins_without_births'] == [] and rec['share_in_bins_without_births'] == 0.0
        assert rec['dropped_share'] == 0.0 and rec['n_entries'] == int((aref.Ab > 0).sum())
        assert ops[0].provenance.get('absorption') is None          # from_arrays: no dataset


@pytest.mark.parametrize('grouping', GROUPINGS)
def test_regional_modes_sum_to_the_uniform_mode(grouping):
    """Regional (per-bin) modes of every kind sum to the uniform mode
    (<= 1e-13, per-omega abs-max) on births, production (both observables)
    and absorption detectors, and per-bin detectors sum to the total ones;
    two shapes that add up give the sum of their responses."""
    nu, de, lam, mom, ab = absorbing_system(8, n=5, status3=False)
    w = np.logspace(-3, 4, 15)
    for dk in ('element', 'instantaneous'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, delayed_kernel=dk,
                                         absorption=ab)
        dets = (tfm.per_bin_detectors(op, 'births') + tfm.per_bin_detectors(op, 'production')
                + tfm.per_bin_detectors(op, 'production', delayed_production='kinetics')
                + tfm.per_bin_detectors(op, 'absorption')
                + [tfm.Detector('births'), tfm.Detector('production'),
                   tfm.Detector('production', delayed_production='kinetics'),
                   tfm.Detector('absorption')])
        nb = op.n_bins
        assert len(dets) == 4 * nb + 4
        cases = [('source', {}), ('production_scaling', {}),
                 ('production_scaling', {'types': 'prompt'}),
                 ('production_scaling', {'types': 'delayed'}),
                 ('production_scaling', {'types': [0, 3]}), ('absorption', {}),
                 ('births_scaling_tfmb_step', {}), ('kernel_scaled', {})]
        for kind, kw in cases:
            regional = tfm.per_bin_modes(op, kind, **kw)
            assert len(regional) == nb, kind
            uniform = tfm.make_mode(kind, **kw)
            r = tfm.solve(op, w, regional + [uniform], dets)
            tot = r.K[:, :, :-1].sum(axis=2)
            assert _rel_absmax(tot, r.K[:, :, -1], axis=1) <= 1e-13, (dk, kind, kw)
            for j in range(4):
                assert _rel_absmax(r.K[:, j * nb:(j + 1) * nb, :].sum(axis=1),
                                   r.K[:, 4 * nb + j, :], axis=1) <= 1e-13, (dk, kind, j)
        rng = np.random.default_rng(3)
        w1 = rng.uniform(0, 1, nb) + 1j * rng.uniform(0, 1, nb)
        w2 = rng.uniform(0, 1, nb) - 0.5j
        for kind in ('production_scaling', 'absorption', 'kernel_scaled'):
            mm = [tfm.make_mode(kind, shape=w1), tfm.make_mode(kind, shape=w2),
                  tfm.make_mode(kind, shape=w1 + w2)]
            r = tfm.solve(op, w, mm, dets[-4:])
            assert _rel_absmax(r.K[:, :, 0] + r.K[:, :, 1], r.K[:, :, 2], axis=1) <= 1e-13


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('grouping', GROUPINGS)
def test_scale_invariance_for_every_mode_and_detector(seed, grouping):
    """V2 scale invariance, every mode and detector (P2b): the production
    arrays and kernel moments times c = 1.37 (absorption per birth is a
    transport property and stays) leave K(omega) unchanged to <= 1e-13
    (per-omega abs-max) under 'critical', for both delayed kernels; under
    'none' K changes."""
    nu, de, lam, mom, ab = absorbing_system(30 + seed, n=5 + seed % 2,
                                            k_target=(0.7, 1.37, 2.1)[seed])
    c = 1.37
    n = nu.shape[1]
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.ProductionScalingMode('prompt'),
             tfm.ProductionScalingMode('delayed', region=[0, 1]), tfm.AbsorptionMode(),
             tfm.AbsorptionMode(region=[n - 1]), tfm.BirthsScalingTFMBStep(),
             tfm.KernelScaledMode()]
    dets = [tfm.Detector('births'), tfm.Detector('production'),
            tfm.Detector('production', delayed_production='kinetics'),
            tfm.Detector('absorption'), tfm.Detector('absorption', [1], normalize='own'),
            tfm.Detector('production', [2], normalize='own'),
            tfm.Detector('births', [0], normalize='own')]
    for dk in ('element', 'instantaneous'):
        r1 = tfm.solve(tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                                   delayed_kernel=dk, absorption=ab),
                       tfm.REPORTING_OMEGA, modes, dets)
        r2 = tfm.solve(tfm.TFMOperator.from_arrays(nu * c, de * c, lam, mom.scaled(c),
                                                   grouping=grouping, delayed_kernel=dk,
                                                   absorption=ab),
                       tfm.REPORTING_OMEGA, modes, dets)
        assert _rel_absmax(r2.K, r1.K, axis=(1, 2)) <= 1e-13, dk
        for mi in range(len(modes)):                     # also mode by mode
            assert _rel_absmax(r2.K[:, :, mi], r1.K[:, :, mi], axis=1) <= 1e-13, (dk, mi)
    w = np.array([1.0, 1e2])
    a = tfm.solve(tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                              normalization='none', absorption=ab), w, modes,
                  dets)
    b = tfm.solve(tfm.TFMOperator.from_arrays(nu * c, de * c, lam, mom.scaled(c),
                                              grouping=grouping, normalization='none',
                                              absorption=ab), w, modes, dets)
    assert _rel_absmax(b.K, a.K, axis=(1, 2)) > 1e-3


# ========================================================== V1: 1-G medium

def _v1_case():
    """msr_1g_baseline and the t1_infinite_medium_1g grid through the case
    loader (schema-validated), and the one-bin infinite medium built from
    the material: k_inf = nu Sigma_f / Sigma_a production per absorption,
    exponential flight/absorption kernel of mean T = 1/(v Sigma_a) (c2 = 1),
    one absorption per birth."""
    case = config.load_case(CASE_V1)
    mat = case['material']['config']
    med, prec = mat['medium'], mat['precursors']
    omega = noise.frequency_grid(case['noise_case']['config']['frequency'])
    v, sa, nsf = med['v'], med['sigma_a'], med['nu_sigma_f']
    T = 1.0 / (v * sa)
    kinf = nsf / sa
    bf = np.array([p['beta'] for p in prec])
    lam = np.array([p['lambda'] for p in prec])
    w = np.concatenate([[1.0 - bf.sum()], bf])                  # born-type birth fractions
    nu = kinf * w[:, None, None] * np.ones((1, 1, 1))
    de = nu[..., None] * bf
    pm0 = kinf * (1.0 - bf.sum()) * np.ones((1, 1))
    dm0 = kinf * np.ones((1, 1, 1)) * bf
    pm = np.stack([pm0, pm0 * T, 2 * pm0 * T * T])
    dm = np.stack([dm0, dm0 * T, 2 * dm0 * T * T])
    ab = np.zeros((w.size, 3, 1, 1))
    ab[:, 0, 0, 0], ab[:, 1, 0, 0], ab[:, 2, 0, 0] = w, w * T, 2 * w * T * T
    ref = analytical.g_uniform_1g(omega, 1.0, v, nsf, prec) * sa / 1.0   # phi0 = 1
    return dict(omega=omega, T=T, bf=bf, lam=lam, nu=nu, de=de,
                mom=tfm.MomentSet(pm, dm, pm + dm.sum(axis=3)), ab=ab, ref=ref, kinf=kinf)


def test_v1_case_inputs():
    c = _v1_case()
    assert c['omega'].size == 61 and c['omega'][0] == 1e-4 and c['omega'][-1] == 1e3
    assert abs(c['T'] - 4.545e-4) <= 1e-7 and c['kinf'] == 1.0
    assert c['bf'].size == 1 and abs(c['lam'][0] * c['T'] - 3.5636e-5) <= 1e-9


@pytest.mark.parametrize('grouping', GROUPINGS)
def test_v1_infinite_medium_production_equals_g_uniform(grouping):
    """V1: closure-B production per unit relative absorption equals
    analytical.g_uniform_1g * Sigma_a/phi0 to <= 1e-10 relative at every
    point of the t1_infinite_medium_1g grid (1e-4 .. 1e3 rad/s, 61 points),
    exponential and two_moment kernels, forward and adjoint, on the absolute
    and 'own' production detectors (steady production 1 at k_inf = 1); the
    births and absorption rows equal -N/D and (D - 1)/D. The mode is
    labeled exact (one_group=True), the default label approximate."""
    c = _v1_case()
    s = 1j * c['omega']
    hs = np.sum(c['bf'] * s[:, None] / (c['lam'] + s[:, None]), axis=1)
    D, N = s * c['T'] + hs, 1.0 - hs
    for policy in ('exponential', 'two_moment'):
        op = tfm.TFMOperator.from_arrays(c['nu'], c['de'], c['lam'], c['mom'], grouping=grouping,
                                         kernel_policy=policy, absorption=c['ab'],
                                         absorption_kernel=policy)
        assert abs(op.k - 1.0) <= 1e-14 and abs(op.absorption.steady.sum() - 1) <= 1e-14
        dets = [tfm.Detector('production'), tfm.Detector('production', normalize='own'),
                tfm.Detector('births'), tfm.Detector('absorption')]
        for adjoint in (False, True):
            r = tfm.solve(op, c['omega'], [tfm.AbsorptionMode(one_group=True)], dets,
                          adjoint=adjoint)
            assert _rel(r.K[:, 0, 0], c['ref']) <= 1e-10, (policy, adjoint)
            assert _rel(r.K[:, 1, 0], c['ref']) <= 1e-10
            assert _rel(r.K[:, 2, 0], -N / D) <= 1e-10
            assert _rel(r.K[:, 3, 0], (D - 1) / D) <= 1e-10
        info = r.extra['mode_info'][0]
        assert info['closure'] == 'B' and info['closure_status'].startswith('exact')
        assert tfm.AbsorptionMode().describe()['closure_status'].startswith('approximate')


@pytest.mark.parametrize('grouping', GROUPINGS)
def test_v1_instantaneous_deviation_and_the_kinetics_opt_in(grouping):
    """V1, delayed_kernel='instantaneous': with the default production
    detector (fission instant) the maximum relative deviation from
    g_uniform_1g * Sigma_a/phi0 over the grid lies in [0.5, 1.5] x lambda T
    (= 3.56e-5) and equals the closed form -F/(1 - K_i) (<= 1e-10 per point;
    its deviation max 3.544e-5 = 0.9945 lambda T). The 'kinetics' opt-in
    (recorded as production_kinetics) is the P2a observable: exactly
    (1 + beta s T) x the fission-instant production (<= 1e-12), a deviation
    of 2.9e-3 at 1e3 rad/s, far outside the V1 band."""
    c = _v1_case()
    s = 1j * c['omega']
    T, bf, lam = c['T'], c['bf'], c['lam']
    beta = bf.sum()
    F = 1.0 / (1.0 + s * T)
    hs = np.sum(bf * s[:, None] / (lam + s[:, None]), axis=1)
    omk = (1 - beta) * s * T / (1 + s * T) + hs                # 1 - K_i, cancellation-free
    closed = -F / omk
    dev_closed = np.abs(closed / c['ref'] - 1)
    lt = float(lam[0] * T)
    assert 0.99 * lt <= dev_closed.max() <= lt and abs(dev_closed.max() - 3.544e-5) <= 1e-8
    op = tfm.TFMOperator.from_arrays(c['nu'], c['de'], lam, c['mom'], grouping=grouping,
                                     kernel_policy='exponential', delayed_kernel='instantaneous',
                                     absorption=c['ab'])
    dets = [tfm.Detector('production'), tfm.Detector('production', delayed_production='kinetics')]
    r = tfm.solve(op, c['omega'], [tfm.AbsorptionMode(one_group=True)], dets)
    dev = np.abs(r.K[:, 0, 0] / c['ref'] - 1)
    assert 0.5 * lt <= dev.max() <= 1.5 * lt, dev.max() / lt
    assert _rel(r.K[:, 0, 0], closed) <= 1e-10
    assert abs(dev.max() / dev_closed.max() - 1) <= 1e-5
    assert r.detectors == ['production', 'production_kinetics']
    assert [d['delayed_production'] for d in r.extra['detector_info']] == ['fission', 'kinetics']
    kin = r.K[:, 1, 0]
    assert _rel(kin / r.K[:, 0, 0], 1 + beta * s * T) <= 1e-12
    dk_ = np.abs(kin / c['ref'] - 1)
    assert int(np.argmax(dk_)) == c['omega'].size - 1 and 2.8e-3 <= dk_.max() <= 3.0e-3
    # under the element kernel the two observables coincide
    ope = tfm.TFMOperator.from_arrays(c['nu'], c['de'], lam, c['mom'], grouping=grouping,
                                      kernel_policy='exponential', absorption=c['ab'])
    re = tfm.solve(ope, c['omega'], [tfm.AbsorptionMode(one_group=True)], dets)
    assert _rel(re.K[:, 1, 0], re.K[:, 0, 0]) <= 1e-14


# ================================================ V4: state-space realization

def pt_system(seed, C, n=3, c2=(1.5, 3.0, 8.0), k_target=1.2):
    """A random stationary born-type system with C families on n bins whose
    production and absorption moments all have c2 > 1 strictly (balanced
    H2 under two_moment; exponential under that policy)."""
    rng = np.random.default_rng(seed)
    t = C + 1
    beta_f = 0.0065 * (rng.dirichlet(np.ones(C)) if C > 1 else np.ones(1))
    lam = np.sort(rng.uniform(0.01, 3.0, C)) if C > 1 else np.array([0.08])
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = w[:, None, None] * rng.uniform(0.2, 1.0, (t, n, n)) * (rng.uniform(size=(t, n, n)) > 0.2)
    nu[0] += 0.05 * w[0]
    de = nu[..., None] * beta_f * rng.uniform(0.5, 1.5, (t, n, n, C))
    f = k_target / nu.sum()
    nu, de = nu * f, de * f
    ch = np.asarray(c2)
    pm = P2A._moments(rng, rng.uniform(0.5, 1.5, (n, n)), ch)
    dm = P2A._moments(rng, rng.uniform(0.5, 1.5, (n, n, C)), ch)
    mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
    s = P2A._RefSystem(nu, de, lam, mom, 'family').s
    p = rng.uniform(0.1, 1.0, (t, n, n))
    p = 0.98 * p / p.sum(axis=1, keepdims=True)
    a0 = p * s[:, None, :]
    ab = np.stack([a0, *P2A._moments(rng, a0, ch)[1:]], axis=1)
    return nu, de, lam, mom, ab


def _v4_modes():
    return [tfm.SourceMode(), tfm.ProductionScalingMode(),
            tfm.ProductionScalingMode('delayed', region=[1]), tfm.AbsorptionMode(),
            tfm.AbsorptionMode(region=[0]), tfm.BirthsScalingTFMBStep()]


def _v4_dets():
    # the regional absorption detector pins the realization's absorption
    # region mask (REV-b799bbb-01: unmasked, it equals the all-bins detector)
    return [tfm.Detector('births'), tfm.Detector('production'),
            tfm.Detector('production', delayed_production='kinetics'),
            tfm.Detector('absorption'), tfm.Detector('absorption', [0]),
            tfm.Detector('production', [2], normalize='own'),
            tfm.Detector('births', [1], electronics={'gain': 0.5, 'time_constant_s': 3e-3,
                                                     'delay_s': 1e-4})]


OMEGA_V4 = np.logspace(-4.0, 4.0, 17)


@pytest.mark.parametrize('form', ['exponential', 'h2'])
@pytest.mark.parametrize('C', [1, 6])
def test_v4_realization_equals_the_resolvent(C, form, monkeypatch):
    """V4: for exponential and H2 kernels on synthetic 3-bin systems with
    C = 1 and C = 6 (every grouping, both delayed kernels), the realization
    C (sI - A)^-1 B + D of every mode with an input structure (source, nu,
    regional nu, closure B, the TFM-B step variant) on every detector (incl.
    the 'kinetics' opt-in, absorption over all bins and over bin 0, 'own',
    electronics) equals tfm.solve to <= 1e-10 (per-omega abs-max) over
    1e-4 .. 1e4 rad/s, automatic and
    forced-deflated; the plain realization from 1 rad/s up. Both LU paths
    of the realization: the sparse splu path (forced, DENSE_MAX = 0) at
    every omega, the dense path at every omega up to 200 states and at
    1e-4, 1 and 1e4 rad/s above (up to 956 states here; the dense LU is the
    slow part). State counts follow the reference G: one flight state per
    (entry, phase), one precursor per (family, receiving state); under
    'instantaneous' delayed entries enter the precursors directly and
    observer flight states carry the fission-instant delayed production."""
    nu, de, lam, mom, ab = pt_system(7 + C, C)
    policy = 'exponential' if form == 'exponential' else 'two_moment'
    nph = 1 if form == 'exponential' else 2
    for grouping in GROUPINGS:
        for dk in ('element', 'instantaneous'):
            op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                             kernel_policy=policy, delayed_kernel=dk,
                                             absorption=ab, absorption_kernel=policy)
            if form == 'h2':
                tm = [b.kernel for b in op.blocks if isinstance(b.kernel, kn.TwoMoment)]
                assert len(tm) == (C + 1 if dk == 'element' else 1)
                assert all(np.all(k.branch == kn.H2) for k in tm)
            modes, dets = _v4_modes(), _v4_dets()
            rz = tfm.realize(op, modes, dets)
            r = tfm.solve(op, OMEGA_V4, modes, dets)
            dw = slice(None) if rz.n_x <= 200 else [0, 8, 16]          # dense path
            ev = rz.evaluate(OMEGA_V4[dw])
            assert ev['deflated'][0]                                   # 1e-4 rad/s: deflated
            assert _rel_absmax(ev['K'], r.K[dw], axis=(1, 2)) <= 1e-10, (grouping, dk)
            with monkeypatch.context() as m:
                m.setattr(tfm_rz, 'DENSE_MAX', 0)                     # sparse splu path
                k_auto = rz.frequency_response(OMEGA_V4)
                assert _rel_absmax(k_auto, r.K, axis=(1, 2)) <= 1e-10, (grouping, dk)
                ev = rz.evaluate(OMEGA_V4[::4], deflate=True)
                assert ev['deflated'].all()
                assert _rel_absmax(ev['K'], r.K[::4], axis=(1, 2)) <= 1e-10, (grouping, dk)
                hi = OMEGA_V4 >= 1.0
                plain = rz.evaluate(OMEGA_V4[hi][::2], deflate=False)
                assert not plain['deflated'].any()
                assert _rel_absmax(plain['K'], r.K[hi][::2], axis=(1, 2)) <= 1e-10
            assert rz.modes == r.modes and rz.detectors == r.detectors
            # ---- structure from the reference G and absorption entries
            ref = P2A._RefSystem(nu, de, lam, mom, grouping)
            nnz = [int(np.count_nonzero(ref.G[i])) for i in range(C + 1)]
            pre = sum(int(np.count_nonzero(ref.G[i].any(axis=1))) for i in range(1, C + 1))
            n_ab = int(np.count_nonzero(_AbsRef(ref, ab).Ab))
            bl = rz.blocks
            if dk == 'element':
                assert bl['flight'] == nph * sum(nnz) and bl['observer_flight'] == 0
                assert bl['instantaneous_delayed_entries'] == 0
            else:
                assert bl['flight'] == nph * nnz[0]
                assert bl['instantaneous_delayed_entries'] == sum(nnz[1:])
                assert bl['observer_flight'] == nph * sum(nnz[1:])
            assert bl['precursor'] == pre and bl['absorption_flight'] == nph * n_ab
            assert rz.n_x == sum(bl[k] for k in ('flight', 'precursor', 'absorption_flight',
                                                 'observer_flight'))


@pytest.mark.parametrize('dk', ['element', 'instantaneous'])
def test_v4_realization_null_vectors_poles_and_residue(dk):
    """Under critical normalization A is singular along the steady state:
    A x_null = 0 and psi_null^T A = 0 to rounding, x_null >= 0,
    psi_null^T x_null equals the operator's residue psi^T K1 x0 (<= 1e-12;
    an independent check of K1), one pole at 0 and every other pole in the
    open left half plane. Under normalization 'none' (k < 1) there are no
    null vectors, every pole is stable, forced deflation is refused and the
    plain realization matches the solver at every omega."""
    nu, de, lam, mom, ab = pt_system(3, 6, k_target=1.2)
    for grouping in GROUPINGS:
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, delayed_kernel=dk,
                                         kernel_policy='exponential', absorption=ab,
                                         absorption_kernel='exponential')
        rz = tfm.realize(op, _v4_modes(), _v4_dets())
        a = rz.A.toarray()
        x, y = rz.x_null, rz.psi_null
        assert np.all(x >= 0) and np.all(y >= 0)
        assert np.max(np.abs(a @ x)) <= 1e-13 * np.max(np.abs(a) @ x)
        assert np.max(np.abs(y @ a)) <= 1e-13 * np.max(y @ np.abs(a))
        res = op.residue()['psi_K1_x0_s']
        assert abs(float(y @ x) / res - 1) <= 1e-12, grouping
        assert abs(rz.record()['residue_s'] / res - 1) <= 1e-12
        json.dumps(rz.record())
        assert rz.null_defect() <= 1e-12
        ev = rz.poles()
        scale = np.abs(ev).max()
        zero = np.abs(ev) <= 1e-9 * scale
        assert zero.sum() == 1 and np.all(ev[~zero].real < 0)
        if grouping == 'blind':
            assert np.allclose(np.sort_complex(np.linalg.eigvals(a)), np.sort_complex(ev),
                               rtol=1e-10, atol=1e-12 * scale)
    nu2, de2 = nu / 1.2 * 0.8, de / 1.2 * 0.8                      # k = 0.8
    op = tfm.TFMOperator.from_arrays(nu2, de2, lam, mom, normalization='none',
                                     delayed_kernel=dk, absorption=ab)
    rz = tfm.realize(op, _v4_modes(), _v4_dets())
    assert rz.x_null is None and rz.psi_null is None and rz.record()['residue_s'] is None
    assert np.all(np.linalg.eigvals(rz.A.toarray()).real < 0)
    with pytest.raises(ValueError, match='null vectors'):
        rz.evaluate([1.0], deflate=True)
    r = tfm.solve(op, OMEGA_V4, _v4_modes(), _v4_dets())
    assert _rel_absmax(rz.frequency_response(OMEGA_V4), r.K, axis=(1, 2)) <= 1e-10


def test_v4_realization_refuses_non_phase_type_kernels_and_kernel_scaled_modes():
    """realize refuses (TFMDataError): two_moment elements on the gamma or
    pure-delay branch, binned and exact kernels, an instantaneous prompt
    kernel (algebraic loop), modes without a finite input structure
    (kernel_scaled), and an absorption detector whose absorption kernel is
    not phase-type (the same operator realizes without that detector)."""
    nu, de, lam, mom, ab = pt_system(5, 6)
    n = nu.shape[1]
    for c2 in (0.5, 0.0):                                      # gamma, pure delay
        pm = mom.prompt.copy()
        pm[2, 1, 1] = pm[1, 1, 1] ** 2 / pm[0, 1, 1] * (1 + c2)
        bad = tfm.MomentSet(pm, mom.delayed, pm + mom.delayed.sum(axis=3))
        op = tfm.TFMOperator.from_arrays(nu, de, lam, bad)
        with pytest.raises(tfm.TFMDataError, match='not phase-type'):
            tfm.realize(op)
    tt = np.full((n, n), 2e-4)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='exact',
                                     exact_kernels=kn.ExactField(lambda s: 1 / (1 + s * tt)))
    with pytest.raises(tfm.TFMDataError, match='not phase-type'):
        tfm.realize(op)
    edges = np.array([0.0, 1e-5, 1e-4, 1e-3, 1e-2])
    fs = {'a': np.ones((n, n, 4)), 'edges': edges, 'm': mom.total.copy()}
    fs['m'][1] = fs['m'][0] * 1.5e-3
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=fs,
                                     kernel_policy='binned>two_moment')
    with pytest.raises(tfm.TFMDataError, match='not phase-type'):
        tfm.realize(op)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='instantaneous')
    with pytest.raises(tfm.TFMDataError, match='algebraic loop'):
        tfm.realize(op)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, absorption=ab)
    with pytest.raises(tfm.TFMDataError, match='input structure'):
        tfm.realize(op, [tfm.KernelScaledMode()])
    tfm.realize(op, [tfm.SourceMode(), tfm.AbsorptionMode()])        # fine without it
    ab2 = ab.copy()
    ab2[:, 2] = ab2[:, 1] ** 2 / np.where(ab2[:, 0] > 0, ab2[:, 0], 1) * 1.5   # c2 = 0.5
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, absorption=ab2)
    with pytest.raises(tfm.TFMDataError, match='not phase-type'):
        tfm.realize(op, [tfm.AbsorptionMode()], [tfm.Detector('absorption')])
    rz = tfm.realize(op, [tfm.AbsorptionMode()], [tfm.Detector('births'),
                                                   tfm.Detector('production')])
    w = OMEGA_V4[::4]
    r = tfm.solve(op, w, [tfm.AbsorptionMode()], [tfm.Detector('births'),
                                                   tfm.Detector('production')])
    assert _rel_absmax(rz.frequency_response(w), r.K, axis=(1, 2)) <= 1e-10


# ================================================ closure B: refusals, fold

def test_closure_b_refused_where_absorption_lies_in_birthless_bins():
    """A synthetic system with no births in bin 0 (no production into it)
    that absorbs there: AbsorptionData records bin 0 and its share of the
    steady absorption (computed here); the uniform closure-B mode is refused
    before the first solve, as is any region or shape that touches bin 0;
    the regional modes on the birth bins are defined, sum to the mode on
    their union and equal the reference; the absorption detector over bin 0
    is defined (absorption happens there) while an 'own' births detector
    there is refused (steady value 0)."""
    nu, de, lam, mom, ab = absorbing_system(6, n=5, status3=True)
    for grouping in GROUPINGS:
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, absorption=ab)
        ref = P2A._RefSystem(nu, de, lam, mom, grouping)
        aref = _AbsRef(ref, ab)
        assert 0 not in ref.state_bin and aref.A0[0] > 0
        a = op.absorption
        assert a.bins_without_births.tolist() == [0]
        share = aref.A0[0] / aref.A0.sum()
        assert share > 1e-2 and abs(a.share_in_bins_without_births / share - 1) <= 1e-12
        assert op.record()['absorption']['bins_without_births'] == [0]
        w = np.array([1.0, 2.0])
        for bad in (tfm.AbsorptionMode(), tfm.AbsorptionMode(region=[0, 2]),
                    tfm.AbsorptionMode(shape=np.r_[1e-3, np.ones(4)])):
            with pytest.raises(tfm.TFMDataError, match='no births'):
                tfm.solve(op, w, [tfm.SourceMode(), bad])
        with pytest.raises(LookupError):
            aref.q_B(np.ones(5))
        regional = tfm.per_bin_modes(op, 'absorption')
        assert [m.region for m in regional] == [[1], [2], [3], [4]]
        union = tfm.AbsorptionMode(region=[1, 2, 3, 4])
        dets = [tfm.Detector('births'), tfm.Detector('production'), tfm.Detector('absorption'),
                tfm.Detector('absorption', [0])]
        wv = np.logspace(0, 4, 5)
        r = tfm.solve(op, wv, regional + [union], dets)
        assert _rel_absmax(r.K[:, :, :-1].sum(axis=2), r.K[:, :, -1], axis=1) <= 1e-13
        want = ref_response(ref, aref, wv, [union], dets)
        assert _rel_absmax(r.K[:, :, -1:], want, axis=(1, 2)) <= 1e-10
        assert np.all(np.abs(r.K[:, 3, -1]) > 0)
        assert [d.region for d in tfm.per_bin_detectors(op, 'absorption')] == [[0], [1], [2],
                                                                               [3], [4]]
        with pytest.raises(tfm.TFMDataError, match='not positive'):
            tfm.solve(op, w, [tfm.SourceMode()], [tfm.Detector('births', [0], normalize='own')])
        # absorption tallied on born columns without births (inactive) is dropped and recorded
        ab2 = ab.copy()
        ab2[:, :, :, 0] = ab[:, :, :, 1]
        a2 = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                         absorption=ab2).absorption
        drop = sum(ab2[[t for t in ref.groups[h] if t <= NF]][:, 0][:, :, ref.sg[h] == 0].sum()
                   for h in range(len(ref.groups)))
        assert drop > 0 and abs(a2.dropped_share / (drop / ab2[:, 0].sum()) - 1) <= 1e-12
        assert _rel_absmax(a2.steady_by_group, a.steady_by_group) <= 1e-15


def test_closure_b_folds_absent_born_type_groups_onto_the_present_ones():
    """Family grouping, no family-3 births in bin 2 (no type-3 production
    into it) while family-3-born neutrons absorb there: the share is moved
    to the bin's present groups in proportion to their own steady absorption
    (reference q_B), the total fictitious births stay -sum_d w_d A0[d]
    (conservation), folded_share is recorded (moved / total), and the
    response equals the reference."""
    nu, de_full, lam, mom, ab = absorbing_system(17, n=4, status3=False)
    de = de_full.copy()
    de[:, 2, :, 2] = 0.0                                   # no family-3 production into bin 2
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='family', absorption=ab)
    ref = P2A._RefSystem(nu, de, lam, mom, 'family')
    aref = _AbsRef(ref, ab)
    assert (3, 2) not in aref.pos and aref.A0g[3, 2] > 0
    w = np.array([1.0, 0.5, 2.0, 1.5])
    m = tfm.AbsorptionMode(shape=w)
    q_ref, moved = aref.q_B(w)
    q = m.fictitious(op)
    assert _rel_absmax(q, q_ref) <= 1e-13
    assert abs(q.sum() / -(w * aref.A0).sum() - 1) <= 1e-13
    assert moved > 0 and abs(m.folded_share / (moved / np.abs(w * aref.A0).sum()) - 1) <= 1e-12
    assert m.describe()['folded_share'] == m.folded_share
    # without the hole nothing is folded
    m0 = tfm.AbsorptionMode()
    tfm.solve(tfm.TFMOperator.from_arrays(nu, de_full, lam, mom, grouping='family',
                                          absorption=ab), [1.0], [m0])
    assert m0.folded_share == 0.0
    wv = np.logspace(0, 4, 5)
    dets = [tfm.Detector('births'), tfm.Detector('production'), tfm.Detector('absorption', [2])]
    want = ref_response(ref, aref, wv, [m], dets)
    assert _rel_absmax(tfm.solve(op, wv, [m], dets).K, want, axis=(1, 2)) <= 1e-10


# ======================================================== refusals, records

def test_mode_and_detector_refusals_fire_before_the_first_solve():
    """Refused: closure R (and any closure but B); absorption modes and
    detectors on an operator without born-type absorption tallies;
    delayed_production on births or absorption detectors and unknown values;
    unknown detector kinds / normalizations; nu-mode type sets outside
    0..C; regions and shapes of the wrong size or out of range; source shape
    with state vector; electronics with unknown keys, empty or invalid
    values; electronics off the imaginary axis; unknown mode kinds."""
    nu, de, mom, ab = one_bin_abs(BETA_F6)
    op = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom)                 # no absorption
    opa = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=ab)
    w = [1.0]
    for closure in ('R', 'A', None):
        with pytest.raises(ValueError, match='closure'):
            tfm.AbsorptionMode(closure=closure)
    assert op.absorption is None and op.record()['absorption'] is None
    with pytest.raises(tfm.TFMDataError, match='absorption'):
        tfm.solve(op, w, [tfm.AbsorptionMode()])
    with pytest.raises(tfm.TFMDataError, match='absorption'):
        tfm.solve(op, w, [tfm.SourceMode()], [tfm.Detector('absorption')])
    with pytest.raises(tfm.TFMDataError):
        tfm.per_bin_modes(op, 'absorption')
    with pytest.raises(tfm.TFMDataError):
        tfm.per_bin_detectors(op, 'absorption')
    for kind in ('births', 'absorption'):
        for dp in ('fission', 'kinetics'):
            with pytest.raises(ValueError, match='production detectors only'):
                tfm.Detector(kind, delayed_production=dp)
    with pytest.raises(ValueError, match='delayed_production'):
        tfm.Detector('production', delayed_production='birth')
    assert tfm.Detector('production').delayed_production == 'fission'
    assert tfm.Detector('births').delayed_production is None
    with pytest.raises(ValueError):
        tfm.Detector('flux')
    with pytest.raises(ValueError):
        tfm.Detector('births', normalize='peak')
    for types in ('bogus', [], [-1]):
        with pytest.raises(ValueError):
            tfm.ProductionScalingMode(types)
    with pytest.raises(ValueError, match='C = 6'):
        tfm.solve(op, w, [tfm.ProductionScalingMode([0, 7])])
    for mode in (tfm.ProductionScalingMode(region=[1]), tfm.AbsorptionMode(region=[-1]),
                 tfm.ProductionScalingMode(region=np.array([True, False])),
                 tfm.AbsorptionMode(shape=[1.0, 2.0]), tfm.KernelScaledMode(shape=[np.nan]),
                 tfm.SourceMode(shape=[1.0, 1.0])):
        with pytest.raises(ValueError):
            tfm.solve(opa, w, [mode])
    with pytest.raises(ValueError):
        tfm.SourceMode(shape=[1.0], state_vector=[1.0])
    for el in ({'gain': 1.0, 'bogus': 2.0}, {}, {'time_constant_s': -1.0}, [1.0]):
        with pytest.raises(ValueError):
            tfm.Detector('births', electronics=el)
    d = tfm.Detector('births', electronics={'gain': 2.0})
    with pytest.raises(ValueError, match='i omega'):
        d.electronics_factor(1.0 + 1j)
    with pytest.raises(ValueError):
        tfm.make_mode('flux')
    with pytest.raises(ValueError):
        tfm.per_bin_modes(opa, 'flux')
    with pytest.raises(ValueError):
        tfm.per_bin_modes(opa, 'source', types='prompt')


def test_default_production_detector_needs_the_delayed_flight_kernels():
    """Under delayed_kernel='instantaneous' the kinetics never builds the
    delayed types' element kernels, but the default production detector
    (fission instant) needs them: a delayed element whose two-moment kernel
    is refused (c2 < -tau) builds the operator, refuses the default
    production detector before the first solve (and the realization), and
    leaves the 'kinetics' opt-in and the births detector defined. Under the
    element kernel the operator itself is refused."""
    nu, de, lam, mom = P2A.random_system(5, n=4)
    dm = mom.delayed.copy()
    dm[2, 1, 2, 3] = dm[1, 1, 2, 3] ** 2 / dm[0, 1, 2, 3] * (1 - 1e-6)     # c2 = -1e-6
    bad = tfm.MomentSet(mom.prompt, dm, mom.prompt + dm.sum(axis=3))
    with pytest.raises(tfm.TFMDataError, match='refused'):
        tfm.TFMOperator.from_arrays(nu, de, lam, bad)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, bad, delayed_kernel='instantaneous')
    with pytest.raises(tfm.TFMDataError, match='refused'):
        tfm.solve(op, [1.0])                                 # default: births + production
    with pytest.raises(tfm.TFMDataError, match='refused'):
        tfm.solve(op, [1.0], [tfm.ProductionScalingMode()], [tfm.Detector('production', [1])])
    r = tfm.solve(op, [1.0, 10.0], [tfm.SourceMode(), tfm.ProductionScalingMode()],
                  [tfm.Detector('births'),
                   tfm.Detector('production', delayed_production='kinetics')])
    assert np.all(np.isfinite(r.K))


def test_electronics_multiply_the_whole_response_and_are_recorded():
    """Electronics (msrnoise.detector.electronics_response) multiply the
    detector's whole response, direct terms included, for every mode
    (<= 1e-14 against E(omega) x the plain detector); they are applied only
    when requested and recorded in the name, unit and description."""
    nu, de, lam, mom, ab = absorbing_system(2, n=5, status3=False)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, absorption=ab)
    el = {'gain': 3.0, 'time_constant_s': 2e-3, 'delay_s': 5e-4}
    modes = [tfm.SourceMode(), tfm.ProductionScalingMode(), tfm.AbsorptionMode(),
             tfm.BirthsScalingTFMBStep(), tfm.KernelScaledMode()]
    w = np.logspace(-2, 4, 13)
    e = electronics_response(w, **el)
    for kind in ('births', 'production', 'absorption'):
        for norm in ('absolute', 'own'):
            plain = tfm.Detector(kind, [1, 2], normalize=norm)
            withe = tfm.Detector(kind, [1, 2], normalize=norm, electronics=el)
            assert withe.name == plain.name + '+electronics'
            assert 'electronics_response(gain=3' in withe.unit and 'electronics' not in plain.unit
            assert withe.describe()['electronics'] == el and plain.describe()['electronics'] is None
            for adjoint in (False, True):
                r = tfm.solve(op, w, modes, [plain, withe], adjoint=adjoint)
                assert _rel(r.K[:, 1, :], e[:, None] * r.K[:, 0, :]) <= 1e-14, (kind, norm)


def test_build_operator_carries_absorption_on_mesh_a_only(tmp_path):
    """A synthetic TFM-B P3 export (P1 helpers): build_operator gives mesh A
    its born-type absorption data (bt_absorption_mom; provenance recorded),
    equal to from_arrays on the loaded arrays and to the reference; mesh A
    absorbs in bins without births, so the uniform closure-B mode is
    refused there while birth-bin modes and the absorption detector are
    defined; R1 carries no absorption tallies, so the absorption mode and
    detector are refused."""
    e = P1.make(tmp_path, 'p3', seed=1, build=P1.BUILD_2)
    ds = tfm.open_artifact(e.root)
    kw = dict(grouping='pooled', kernel_policy='exponential', absorption_kernel='exponential')
    op = tfm.build_operator(ds, 'A', **kw)
    assert op.provenance['absorption'] == 'bt_absorption_mom' and op.absorption is not None
    abm = ds.load('bt_absorption_mom', 'A')
    a = op.absorption
    ref_ab = np.clip(np.asarray(abm, float), 0.0, None)
    nu = ds.load('bt_nu_fission', 'A')
    assert ref_ab.shape == (NF + 1, 3, nu.shape[1], nu.shape[1])
    births = np.unique(op.state_bin)
    absorbing = np.flatnonzero(ref_ab[:, 0].sum(axis=(0, 2)) > 0)
    assert set(a.bins_without_births.tolist()) == set(absorbing) - set(births.tolist())
    assert a.bins_without_births.size > 0 and 0 < a.share_in_bins_without_births < 1
    # absorption per birth from the arrays: sum over born types in the group, / s_h[b]
    sg = op.sg
    want = np.zeros(op.n_bins)
    for k, (g, b) in enumerate(zip(op.state_group, op.state_bin)):
        mem = [t for t in op.groups[g] if t <= NF]
        want += ref_ab[mem][:, 0, :, b].sum(axis=0) / sg[g, b] * op.x0[k]
    assert _rel_absmax(a.steady, want) <= 1e-13
    with pytest.raises(tfm.TFMDataError, match='no births'):
        tfm.solve(op, [1.0], [tfm.AbsorptionMode()])
    modes = tfm.per_bin_modes(op, 'absorption')
    assert sorted(int(m.region[0]) for m in modes) == sorted(
        set(births.tolist()) & set(absorbing.tolist()))
    r = tfm.solve(op, [1.0, 100.0], modes, [tfm.Detector('production'),
                                             tfm.Detector('absorption')])
    assert np.all(np.isfinite(r.K)) and r.backward_error.max() <= 1e-12
    op1 = tfm.build_operator(ds, 'R1', **kw)
    assert op1.absorption is None and op1.provenance['absorption'] is None
    with pytest.raises(tfm.TFMDataError, match='absorption'):
        tfm.solve(op1, [1.0], [tfm.AbsorptionMode(region=[1])])
    with pytest.raises(tfm.TFMDataError, match='absorption'):
        tfm.solve(op1, [1.0], detectors=[tfm.Detector('absorption')])


def test_absorption_moment_validation():
    """bt_absorption_mom must be (T, 3, n, n), finite and nonnegative to
    -1e-12 x max (that roundoff is clipped to 0); the absorption kernel form
    is one of two_moment / gamma / exponential; an absorption kernel entry
    refused by two_moment refuses the absorption detector (not the
    absorption mode, which needs only M0)."""
    nu, de, mom, ab = one_bin_abs(BETA_F6)
    with pytest.raises(ValueError, match='shape'):
        tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=ab[:, :2])
    for bad in (np.nan, -1e-6):
        a2 = ab.copy()
        a2[1, 0, 0, 0] = bad
        with pytest.raises(tfm.TFMDataError):
            tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=a2)
    a2 = ab.copy()
    a2[2, 2, 0, 0] = -1e-14 * np.abs(ab).max()
    op = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=a2)
    assert op.absorption.moments.min() >= 0.0
    with pytest.raises(ValueError, match='absorption_kernel'):
        tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=ab, absorption_kernel='binned')
    a3 = ab.copy()
    a3[:, 2] = a3[:, 1] ** 2 / a3[:, 0] * (1 - 1e-6)                    # c2 = -1e-6
    op = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=a3)
    with pytest.raises(tfm.TFMDataError, match='absorption kernel'):
        tfm.solve(op, [1.0], [tfm.AbsorptionMode()], [tfm.Detector('absorption')])
    r = tfm.solve(op, [1.0], [tfm.AbsorptionMode()], [tfm.Detector('production')])
    assert np.isfinite(r.K).all()
    ope = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, absorption=a3,
                                      absorption_kernel='exponential')
    assert ope.absorption.kernel.valid.all()


def test_response_records_carry_modes_detectors_and_units():
    """Response.record() is JSON-ready with every mode's and detector's
    description (closure, folded share, flagged notes, delayed_production),
    the units per name, and the flagged modes in method; Mode and Detector
    names encode kind, types, region and the opt-ins."""
    nu, de, lam, mom, ab = absorbing_system(2, n=5, status3=False)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, absorption=ab)
    modes = [tfm.ProductionScalingMode('delayed', region=[1, 2]),
             tfm.AbsorptionMode(region=np.arange(5) == 3), tfm.KernelScaledMode(label='x'),
             tfm.SourceMode(shape=np.ones(5))]
    dets = [tfm.Detector('production', list(range(5)), delayed_production='kinetics'),
            tfm.Detector('absorption', label='core')]
    assert [m.name for m in modes] == ['production_scaling:delayed[1,2]', 'absorption[3]',
                                       'kernel_scaled[x]', 'source[shape]']
    assert [d.name for d in dets] == ['production_kinetics[5 bins]', 'absorption[core]']
    r = tfm.solve(op, [1.0, 10.0], modes, dets)
    rec = r.record()
    json.dumps(rec)
    assert rec['modes'] == r.modes and rec['detectors'] == r.detectors
    assert rec['method']['flagged_modes'] == ['kernel_scaled[x]']
    mi = rec['mode_info']
    assert mi[0]['types'] == 'delayed' and 'H_i(s)' in mi[0]['source']
    assert mi[1]['closure'] == 'B' and mi[1]['folded_share'] == 0.0
    assert mi[1]['closure_status'].startswith('approximate')
    assert rec['detector_info'][0]['delayed_production'] == 'kinetics'
    assert rec['detector_info'][1]['fictitious_births'].startswith('included')
    assert tfm.Detector('births').describe()['fictitious_births'].startswith('excluded')
    for name, m in zip(r.modes, modes):
        assert rec['units']['modes'][name] == m.unit
    assert 'delta Sigma_a / Sigma_a' in tfm.AbsorptionMode.unit
    assert 'fission instant' in tfm.ProductionScalingMode.unit
